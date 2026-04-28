"""
RetailIQ — Post-OCR Field Extractor & Pipeline Bridge

After OCR extracts raw structured data, this module:
1. Validates and cleans the extracted fields
2. Maps contract note data to portfolio entries
3. Generates structured context for injection into the 6-layer ML pipeline
4. Handles conflict detection for second-opinion cross-validation
"""

import re
from typing import Optional
from datetime import datetime


# ─────────────────────────────────────────────
# CONTRACT NOTE → PORTFOLIO ENTRY
# ─────────────────────────────────────────────

def contract_note_to_portfolio_entry(ocr_result: dict) -> list[dict]:
    """
    Convert OCR-extracted contract note data into portfolio entries
    suitable for insertion into your PostgreSQL user_portfolio table.

    Returns list of trade dicts.
    """
    trades = ocr_result.get("trades", [])
    portfolio_entries = []

    for trade in trades:
        # Clean and validate fields
        ticker = clean_ticker(trade.get("ticker_symbol", ""))
        stock_name = trade.get("stock_name", "").strip()
        exchange = trade.get("exchange", "NSE").upper()
        trade_type = trade.get("trade_type", "BUY").upper()

        try:
            quantity = int(trade.get("quantity") or 0)
            price = float(trade.get("price_per_unit") or 0.0)
            net_amount = float(trade.get("net_amount") or trade.get("gross_amount") or 0.0)
        except (ValueError, TypeError):
            quantity, price, net_amount = 0, 0.0, 0.0

        if not stock_name or quantity == 0:
            continue  # Skip invalid rows

        portfolio_entries.append({
            "ticker": ticker,
            "stock_name": stock_name,
            "exchange": exchange,
            "trade_type": trade_type,  # BUY or SELL
            "quantity": quantity,
            "price_per_unit": price,
            "net_amount": net_amount,
            "trade_date": parse_date(trade.get("trade_date", "")),
            "settlement_date": parse_date(trade.get("settlement_date", "")),
            "broker": ocr_result.get("broker_name", ""),
            "source": "ocr_contract_note",
            "currency": ocr_result.get("currency", "INR"),
        })

    return portfolio_entries


def clean_ticker(ticker: str) -> str:
    """Normalise ticker symbols: remove spaces, uppercase."""
    if not ticker:
        return ""
    return re.sub(r"[^A-Z0-9&]", "", ticker.upper().strip())


def parse_date(date_str: str) -> Optional[str]:
    """Parse various Indian date formats to ISO format."""
    if not date_str:
        return None

    formats = [
        "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d %B %Y",
        "%Y-%m-%d", "%d/%m/%y", "%d-%m-%y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(date_str.strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return date_str  # Return as-is if we can't parse


# ─────────────────────────────────────────────
# BALANCE SHEET → PIPELINE CONTEXT
# ─────────────────────────────────────────────

def balance_sheet_to_pipeline_context(ocr_result: dict) -> dict:
    """
    Prepare balance sheet OCR output as structured context for RAG injection.
    This is the 'input' dict passed alongside the user query to Layer 1 (RAG).
    """
    company = ocr_result.get("company_name", "Unknown Company")
    ticker = ocr_result.get("ticker_symbol", "")
    period = ocr_result.get("period", "")
    ratios = ocr_result.get("ratios", {})
    income = ocr_result.get("income_statement", {})
    balance = ocr_result.get("balance_sheet", {})

    context_text = f"""
FINANCIAL DATA FROM IMAGE UPLOAD (Source: User-uploaded balance sheet)
Company: {company} ({ticker}) | Period: {period}

Income Statement:
- Revenue: ₹{income.get('revenue', 'N/A')} Cr
- EBITDA: ₹{income.get('ebitda', 'N/A')} Cr
- Net Profit: ₹{income.get('net_profit', 'N/A')} Cr
- EPS: ₹{income.get('eps', 'N/A')}

Balance Sheet:
- Total Assets: ₹{balance.get('total_assets', 'N/A')} Cr
- Total Debt: ₹{balance.get('debt', 'N/A')} Cr
- Cash: ₹{balance.get('cash', 'N/A')} Cr

Key Ratios:
- P/E: {ratios.get('pe_ratio', 'N/A')}
- P/B: {ratios.get('pb_ratio', 'N/A')}
- D/E: {ratios.get('debt_to_equity', 'N/A')}
- ROE: {ratios.get('roe', 'N/A')}%
- ROCE: {ratios.get('roce', 'N/A')}%
- Revenue Growth (YoY): {ratios.get('revenue_growth_yoy', 'N/A')}%

OCR Confidence: {ocr_result.get('confidence', 'unknown')}
Note: Data extracted from uploaded image. Cross-verify with official NSE/BSE filings.
""".strip()

    return {
        "ticker": ticker,
        "company_name": company,
        "period": period,
        "context_text": context_text,
        "ratios": ratios,
        "source_type": "ocr_balance_sheet",
    }


# ─────────────────────────────────────────────
# SECOND OPINION → DECISION GRAPH CROSS-VALIDATION
# ─────────────────────────────────────────────

def extract_claims_for_validation(ocr_result: dict) -> dict:
    """
    Format second-opinion claims for Decision Graph cross-validation.
    Returns a structured object compatible with the Decision Graph Engine.
    """
    claims = ocr_result.get("claims", [])
    stock = ocr_result.get("subject_stock", "")
    ticker = ocr_result.get("ticker_symbol", "")
    sentiment = ocr_result.get("overall_sentiment", "neutral")
    recommendation = ocr_result.get("recommendation", "not_stated")
    source = ocr_result.get("source_platform", "external_source")

    # Format for Decision Graph validation prompt
    claims_summary = "\n".join(
        f"- [{c.get('claim_type', 'unknown').upper()}] {c.get('claim_text', '')} "
        f"(stated: {c.get('stated_value', 'N/A')}, timeframe: {c.get('timeframe', 'N/A')})"
        for c in claims
    )

    return {
        "stock": stock,
        "ticker": ticker,
        "source": source,
        "external_sentiment": sentiment,
        "external_recommendation": recommendation,
        "claims": claims,
        "claims_summary": claims_summary,
        "validation_prompt": (
            f"Cross-validate these claims about {stock} ({ticker}) from {source}:\n"
            f"{claims_summary}\n\n"
            f"External source recommends: {recommendation} (sentiment: {sentiment})\n"
            f"Using verified data from NSE/BSE and financial filings, identify any inaccuracies, "
            f"missing risk disclosures, or conflicts with fundamental data."
        ),
        "source_type": "ocr_second_opinion",
    }


# ─────────────────────────────────────────────
# VOICE → PIPELINE CONTEXT ENRICHMENT
# ─────────────────────────────────────────────

def enrich_voice_query(
    transcription_result: dict,
    user_profile: Optional[dict] = None
) -> dict:
    """
    Enrich a transcribed voice query with user profile context
    before injection into the 6-layer pipeline.

    transcription_result: output from whisper_pipeline.transcribe_audio()
    user_profile: user's Financial DNA profile dict from DB (optional)
    """
    query = transcription_result.get("normalised_query", "")
    lang = transcription_result.get("detected_language", "en")
    lang_hint = transcription_result.get("language_hint", "en")

    enriched = {
        "query": query,
        "input_modality": "voice",
        "detected_language": lang,
        "language_hint": lang_hint,
        "original_transcript": transcription_result.get("original_transcript", query),
        "requires_translation": lang_hint == "hi" and lang == "hi",
    }

    # Inject user profile if available
    if user_profile:
        enriched["user_context"] = {
            "risk_level": user_profile.get("risk_level", "moderate"),
            "experience": user_profile.get("experience", "beginner"),
            "investment_horizon": user_profile.get("investment_horizon", "medium_term"),
            "detected_bias": user_profile.get("detected_bias", "null"),
        }

    return enriched


# ─────────────────────────────────────────────
# UNIVERSAL PIPELINE BRIDGE
# ─────────────────────────────────────────────

def prepare_for_pipeline(
    source_type: str,
    data: dict,
    user_profile: Optional[dict] = None
) -> dict:
    """
    Universal bridge between OCR/Voice outputs and the 6-layer ML pipeline.

    source_type: 'ocr_contract_note' | 'ocr_balance_sheet' | 'ocr_second_opinion'
                 | 'ocr_qr_code' | 'voice_query'

    Returns a standardised pipeline_input dict.
    """
    from ocr.ocr_pipeline import extract_pipeline_query

    if source_type == "voice_query":
        return enrich_voice_query(data, user_profile)

    elif source_type == "ocr_contract_note":
        portfolio_entries = contract_note_to_portfolio_entry(data)
        query = extract_pipeline_query(data)
        return {
            "query": query,
            "input_modality": "image_ocr",
            "document_type": "contract_note",
            "portfolio_entries": portfolio_entries,
            "context_text": f"User uploaded a contract note with {len(portfolio_entries)} trade(s).",
        }

    elif source_type == "ocr_balance_sheet":
        ctx = balance_sheet_to_pipeline_context(data)
        query = extract_pipeline_query(data)
        return {
            "query": query,
            "input_modality": "image_ocr",
            "document_type": "balance_sheet",
            "context_text": ctx["context_text"],
            "injected_financials": ctx,
        }

    elif source_type == "ocr_second_opinion":
        validation = extract_claims_for_validation(data)
        return {
            "query": validation["validation_prompt"],
            "input_modality": "image_ocr",
            "document_type": "second_opinion",
            "context_text": f"Cross-validation request for {validation['stock']} from {validation['source']}",
            "validation_context": validation,
        }

    elif source_type == "ocr_qr_code":
        url = data.get("primary_url", "")
        return {
            "query": f"Analyse the IPO/filing at: {url}",
            "input_modality": "qr_code",
            "document_type": "qr_code",
            "context_text": f"QR code decoded to: {url}",
            "decoded_url": url,
            "is_sebi_filing": data.get("is_sebi_filing", False),
        }

    # Fallback
    return {
        "query": extract_pipeline_query(data),
        "input_modality": "image_ocr",
        "document_type": "unknown",
        "context_text": str(data)[:500],
    }
