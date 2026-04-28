"""
RetailIQ OCR Pipeline
Handles: Contract notes, balance sheet screenshots, second-opinion images, QR codes
Primary: OpenAI Vision API | Fallback: Tesseract
"""

import os
import base64
import re
import json
from io import BytesIO
from pathlib import Path
from typing import Optional
from enum import Enum

try:
    import openai
    OPENAI_AVAILABLE = True
except Exception:
    openai = None
    OPENAI_AVAILABLE = False

from PIL import Image

# Optional: Tesseract fallback
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

# Optional: QR code decoding
try:
    from pyzbar.pyzbar import decode as qr_decode
    QR_AVAILABLE = True
except ImportError:
    QR_AVAILABLE = False

# Verify tesseract executable is available (pytesseract may be installed
# but the system tesseract binary might not be on PATH on Windows).
TESSERACT_CMD_AVAILABLE = False
TESSERACT_CMD = None
if TESSERACT_AVAILABLE:
    from shutil import which
    # Prefer PATH lookup
    tcmd = which("tesseract")
    if tcmd:
        TESSERACT_CMD = tcmd
        TESSERACT_CMD_AVAILABLE = True
    else:
        # Common Windows install locations (Chocolatey / official installer)
        common_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files\Tesseract\tesseract.exe",
        ]
        for p in common_paths:
            if Path(p).exists():
                try:
                    pytesseract.pytesseract.tesseract_cmd = p
                    TESSERACT_CMD = p
                    TESSERACT_CMD_AVAILABLE = True
                    break
                except Exception:
                    # ignore and continue searching
                    pass


OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if OPENAI_AVAILABLE and OPENAI_API_KEY:
    openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)
else:
    openai_client = None


def _sanitize_error_message(message: str) -> str:
    """Redact sensitive key-like fragments from provider errors."""
    if not message:
        return message
    msg = str(message)
    msg = re.sub(r"(Incorrect API key provided:\s*)([^.\n]+)", r"\1[REDACTED]", msg)
    msg = re.sub(r"(api[_-]?key[=:]\s*)([^\s,;]+)", r"\1[REDACTED]", msg, flags=re.IGNORECASE)
    return msg


def _openai_vision_text(image: Image.Image, prompt: str, max_tokens: int = 800) -> str:
    """Run OpenAI vision prompt and return plain text output."""
    if openai_client is None:
        raise RuntimeError("OPENAI_API_KEY environment variable not set")

    b64, media_type = image_to_base64(image)
    data_url = f"data:{media_type};base64,{b64}"

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        max_tokens=max_tokens,
        temperature=0,
    )
    return (response.choices[0].message.content or "").strip()


class OCRMode(str, Enum):
    CONTRACT_NOTE = "contract_note"
    BALANCE_SHEET = "balance_sheet"
    SECOND_OPINION = "second_opinion"
    QR_CODE = "qr_code"
    AUTO = "auto"


# ─────────────────────────────────────────────
# PROMPTS per document type
# ─────────────────────────────────────────────

PROMPTS = {
    OCRMode.CONTRACT_NOTE: """
You are processing an Indian broker contract note / trade confirmation.
Extract all trade details and return ONLY valid JSON:

{
  "document_type": "contract_note",
  "broker_name": "",
  "trade_date": "",
  "settlement_date": "",
  "trades": [
    {
      "stock_name": "",
      "ticker_symbol": "",
      "exchange": "",
      "trade_type": "BUY or SELL",
      "quantity": 0,
      "price_per_unit": 0.0,
      "gross_amount": 0.0,
      "brokerage": 0.0,
      "stt": 0.0,
      "gst": 0.0,
      "net_amount": 0.0
    }
  ],
  "total_net_amount": 0.0,
  "currency": "INR",
  "confidence": "high | medium | low"
}

If a field is not visible, use null. Do not add commentary outside JSON.
""",

    OCRMode.BALANCE_SHEET: """
You are processing an Indian company financial statement / balance sheet image.
Extract all financial metrics and return ONLY valid JSON:

{
  "document_type": "balance_sheet",
  "company_name": "",
  "ticker_symbol": "",
  "exchange": "NSE or BSE",
  "period": "",
  "currency": "INR (Crores)",
  "income_statement": {
    "revenue": null,
    "operating_profit": null,
    "ebitda": null,
    "net_profit": null,
    "eps": null
  },
  "balance_sheet": {
    "total_assets": null,
    "total_liabilities": null,
    "equity": null,
    "debt": null,
    "cash": null
  },
  "ratios": {
    "pe_ratio": null,
    "pb_ratio": null,
    "debt_to_equity": null,
    "roe": null,
    "roce": null,
    "revenue_growth_yoy": null
  },
  "confidence": "high | medium | low"
}

Return only JSON. Use null for missing fields.
""",

    OCRMode.SECOND_OPINION: """
You are extracting investment claims from a screenshot of a financial analysis, 
social media post, or news article (e.g., Moneycontrol, ET Markets, fin-influencer post).

Extract all verifiable investment claims for cross-validation. Return ONLY valid JSON:

{
  "document_type": "second_opinion",
  "source_platform": "",
  "subject_stock": "",
  "ticker_symbol": "",
  "claims": [
    {
      "claim_text": "",
      "claim_type": "price_target | fundamentals | recommendation | sentiment | technical",
      "stated_value": "",
      "timeframe": ""
    }
  ],
  "overall_sentiment": "bullish | bearish | neutral",
  "recommendation": "buy | sell | hold | not_stated",
  "confidence": "high | medium | low"
}

Return only JSON.
""",
}

AUTO_DETECT_PROMPT = """
Look at this image and identify what type of financial document it is.
Return ONLY one of these strings: contract_note | balance_sheet | second_opinion | qr_code | unknown
"""


# ─────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────

def image_to_base64(image: Image.Image, fmt: str = "JPEG") -> tuple[str, str]:
    """Convert PIL Image to base64 string with media type."""
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    b64 = base64.standard_b64encode(buffer.getvalue()).decode("utf-8")
    media_type = f"image/{fmt.lower()}"
    return b64, media_type


def load_image(source) -> Image.Image:
    """Load image from file path, bytes, or BytesIO."""
    if isinstance(source, (str, Path)):
        return Image.open(source).convert("RGB")
    elif isinstance(source, bytes):
        return Image.open(BytesIO(source)).convert("RGB")
    elif isinstance(source, BytesIO):
        return Image.open(source).convert("RGB")
    elif isinstance(source, Image.Image):
        return source.convert("RGB")
    raise ValueError(f"Unsupported image source type: {type(source)}")


def auto_detect_document_type(image: Image.Image) -> OCRMode:
    """Auto-detect document type using OpenAI Vision if configured, else Tesseract heuristics."""
    if openai_client is None:
        if TESSERACT_CMD_AVAILABLE:
            text = pytesseract.image_to_string(image, lang="eng+hin").lower()
            if "contract" in text or "trade" in text or "broker" in text:
                return OCRMode.CONTRACT_NOTE
            if "balance" in text or "assets" in text or "liabilities" in text:
                return OCRMode.BALANCE_SHEET
            if QR_AVAILABLE and qr_decode(image):
                return OCRMode.QR_CODE
        return OCRMode.SECOND_OPINION

    try:
        detected = _openai_vision_text(image, AUTO_DETECT_PROMPT, max_tokens=60).lower()
    except Exception:
        return OCRMode.SECOND_OPINION

    # Be robust to outputs like "This looks like a balance_sheet"
    if "contract_note" in detected or "contract note" in detected:
        return OCRMode.CONTRACT_NOTE
    if "balance_sheet" in detected or "balance sheet" in detected:
        return OCRMode.BALANCE_SHEET
    if "qr_code" in detected or "qr code" in detected:
        return OCRMode.QR_CODE
    if "second_opinion" in detected or "second opinion" in detected:
        return OCRMode.SECOND_OPINION
    return OCRMode.SECOND_OPINION


def extract_with_openai_vision(image: Image.Image, mode: OCRMode) -> dict:
    """Primary OCR via OpenAI Vision API."""
    if openai_client is None:
        if TESSERACT_CMD_AVAILABLE:
            text = pytesseract.image_to_string(image, lang="eng+hin")
            return {"document_type": mode.value, "raw_text": text, "ocr_source": "tesseract_fallback", "parse_error": False}
        return {"document_type": mode.value, "raw_text": "", "ocr_source": "none", "parse_error": True}

    prompt = PROMPTS.get(mode, PROMPTS[OCRMode.SECOND_OPINION])

    try:
        raw = _openai_vision_text(image, prompt, max_tokens=2000)

        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"document_type": mode.value, "raw_text": raw, "parse_error": True}
    except Exception as e:
        safe_error = _sanitize_error_message(str(e))
        if TESSERACT_AVAILABLE:
            try:
                text = pytesseract.image_to_string(image, lang="eng+hin")
                return {"document_type": mode.value, "raw_text": text, "ocr_source": "tesseract_fallback", "parse_error": False, "error": safe_error}
            except Exception as tesseract_error:
                return {
                    "document_type": mode.value,
                    "raw_text": "",
                    "ocr_source": "none",
                    "parse_error": True,
                    "error": f"openai_error={safe_error}; tesseract_error={_sanitize_error_message(str(tesseract_error))}",
                }
        return {"document_type": mode.value, "raw_text": "", "ocr_source": "none", "parse_error": True, "error": safe_error}


def extract_with_tesseract(image: Image.Image) -> dict:
    """Fallback OCR via Tesseract (returns plain text, no structure)."""
    if not TESSERACT_CMD_AVAILABLE:
        return {"error": "Tesseract binary not found or not on PATH", "raw_text": ""}
    try:
        text = pytesseract.image_to_string(image, lang="eng+hin")
        return {"raw_text": text, "source": "tesseract"}
    except Exception as e:
        return {"error": str(e), "raw_text": "", "source": "tesseract"}


def decode_qr_code(image: Image.Image) -> dict:
    """Decode QR code from image (e.g., IPO prospectus SEBI QR). Uses pyzbar, then OpenAI Vision, then Tesseract heuristics."""
    if QR_AVAILABLE:
        decoded = qr_decode(image)
        if decoded:
            urls = [d.data.decode("utf-8") for d in decoded]
            return {
                "document_type": "qr_code",
                "decoded_urls": urls,
                "primary_url": urls[0] if urls else None,
                "is_sebi_filing": any("sebi.gov.in" in u or "bseindia.com" in u or "nseindia.com" in u for u in urls)
            }

    if openai_client is None:
        if TESSERACT_CMD_AVAILABLE:
            try:
                text = pytesseract.image_to_string(image, lang="eng+hin")
                urls = re.findall(r"https?://[\w\-\./?=&%]+", text)
                if urls:
                    return {"document_type": "qr_code", "decoded_urls": urls, "primary_url": urls[0], "is_sebi_filing": any("sebi.gov.in" in u for u in urls), "source": "tesseract_url_fallback"}
            except Exception:
                pass
        return {"document_type": "qr_code", "decoded_urls": [], "primary_url": None, "source": "unreadable"}

    try:
        url = _openai_vision_text(
            image,
            "Read the QR code in this image. Return only the URL or text encoded in the QR code. If you cannot read it, return 'unreadable'.",
            max_tokens=300,
        )
        return {
            "document_type": "qr_code",
            "decoded_urls": [url] if url and url != "unreadable" else [],
            "primary_url": url if url and url != "unreadable" else None,
            "source": "openai_vision_fallback"
        }
    except Exception:
        return {"document_type": "qr_code", "decoded_urls": [], "primary_url": None, "source": "unreadable"}


# ─────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────

def process_image(
    source,
    mode: OCRMode = OCRMode.AUTO,
    fallback_to_tesseract: bool = True
) -> dict:
    """
    Main OCR entry point. Accepts file path, bytes, BytesIO, or PIL Image.

    Returns structured dict ready for injection into the 6-layer ML pipeline.
    """
    image = load_image(source)

    # Auto-detect document type if not specified
    if mode == OCRMode.AUTO:
        mode = auto_detect_document_type(image)

    # QR code: special path
    if mode == OCRMode.QR_CODE:
        return decode_qr_code(image)

    # Primary: OpenAI Vision
    try:
        result = extract_with_openai_vision(image, mode)
        result["ocr_source"] = result.get("ocr_source", "openai_vision")

        # Do not return misleading success when both providers failed.
        if result.get("parse_error") and result.get("ocr_source") == "none" and not result.get("raw_text"):
            raise RuntimeError(result.get("error", "OCR failed: OpenAI Vision and Tesseract are unavailable"))

        return result
    except Exception as e:
        if fallback_to_tesseract:
            result = extract_with_tesseract(image)
            result["ocr_source"] = "tesseract_fallback"
            result["fallback_reason"] = str(e)
            return result
        raise


def extract_pipeline_query(ocr_result: dict) -> str:
    """
    Convert OCR output into a natural language query
    for injection into the RetailIQ 6-layer pipeline.
    """
    doc_type = ocr_result.get("document_type", "unknown")

    if doc_type == "contract_note":
        trades = ocr_result.get("trades", [])
        if trades:
            t = trades[0]
            return (
                f"Analyse {t.get('stock_name', 'this stock')} "
                f"({t.get('ticker_symbol', '')}) - "
                f"I {t.get('trade_type', 'traded')} {t.get('quantity')} units "
                f"at ₹{t.get('price_per_unit')}. "
                f"Is this a good position? What are the risks?"
            )

    elif doc_type == "balance_sheet":
        company = ocr_result.get("company_name", "this company")
        ratios = ocr_result.get("ratios", {})
        return (
            f"Analyse {company} based on these financials: "
            f"P/E {ratios.get('pe_ratio')}, "
            f"D/E {ratios.get('debt_to_equity')}, "
            f"ROE {ratios.get('roe')}. "
            f"What is your assessment?"
        )

    elif doc_type == "second_opinion":
        stock = ocr_result.get("subject_stock", "this stock")
        claims = ocr_result.get("claims", [])
        claim_text = "; ".join(c.get("claim_text", "") for c in claims[:3])
        return (
            f"Cross-validate these claims about {stock}: {claim_text}. "
            f"Are these claims accurate based on verified data?"
        )

    elif doc_type == "qr_code":
        url = ocr_result.get("primary_url", "")
        return f"Analyse the IPO/filing at this SEBI link: {url}"

    return f"Analyse the financial document content: {json.dumps(ocr_result)[:500]}"
