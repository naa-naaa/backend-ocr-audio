"""
RetailIQ — FastAPI Routes for OCR & Voice
Drop these routers into your existing FastAPI app instance.

Usage in main app:
    from api.ocr_voice_routes import ocr_router, voice_router
    app.include_router(ocr_router, prefix="/api/v1")
    app.include_router(voice_router, prefix="/api/v1")
"""

import io
import json
from typing import Optional, Annotated

from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ocr.ocr_pipeline import (
    process_image,
    extract_pipeline_query,
    OCRMode,
)
from voice.whisper_pipeline import (
    transcribe_bytes,
    WhisperBackend,
    WhisperModelSize,
)


# ─────────────────────────────────────────────
# OCR ROUTER
# ─────────────────────────────────────────────

ocr_router = APIRouter(prefix="/ocr", tags=["OCR"])


class OCRResponse(BaseModel):
    document_type: str
    ocr_source: str
    structured_data: dict
    pipeline_query: str
    parse_error: bool = False


@ocr_router.post("/scan", response_model=None)
async def scan_image(
    file: UploadFile = File(..., description="Image file: JPG, PNG, WEBP"),
    mode: Optional[str] = Form(
        default="auto",
        description="auto | contract_note | balance_sheet | second_opinion | qr_code"
    ),
    fallback_tesseract: bool = Form(default=True),
):
    """
    OCR endpoint. Accepts image upload and returns structured financial data
    ready for injection into the RetailIQ 6-layer pipeline.

    - contract_note: broker trade confirmations
    - balance_sheet: company financial statement images
    - second_opinion: screenshots from Moneycontrol, ET Markets, fin-influencers
    - qr_code: IPO prospectus QR codes (returns SEBI filing URL)
    - auto: Claude Vision auto-detects document type
    """
    # Validate file type
    allowed_types = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Use JPG, PNG, or WEBP."
        )

    # Validate mode
    try:
        ocr_mode = OCRMode(mode.lower())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode '{mode}'. Use: auto, contract_note, balance_sheet, second_opinion, qr_code"
        )

    # Read image bytes
    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=413, detail="Image too large. Max 10MB.")

    try:
        result = process_image(
            source=io.BytesIO(image_bytes),
            mode=ocr_mode,
            fallback_to_tesseract=fallback_tesseract,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")

    pipeline_query = extract_pipeline_query(result)

    return JSONResponse(content={
        "document_type": result.get("document_type", "unknown"),
        "ocr_source": result.get("ocr_source", "unknown"),
        "structured_data": result,
        "pipeline_query": pipeline_query,
        "parse_error": result.get("parse_error", False),
    })


@ocr_router.post("/scan/base64", response_model=None)
async def scan_image_base64(payload: dict):
    """
    OCR endpoint accepting base64-encoded image.
    Payload: { "image_b64": "...", "mode": "auto", "fallback_tesseract": true }
    """
    import base64

    image_b64 = payload.get("image_b64", "")
    mode = payload.get("mode", "auto")
    fallback = payload.get("fallback_tesseract", True)

    if not image_b64:
        raise HTTPException(status_code=400, detail="image_b64 is required")

    try:
        image_bytes = base64.b64decode(image_b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 encoding")

    try:
        ocr_mode = OCRMode(mode.lower())
    except ValueError:
        ocr_mode = OCRMode.AUTO

    try:
        result = process_image(
            source=io.BytesIO(image_bytes),
            mode=ocr_mode,
            fallback_to_tesseract=fallback,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")

    return JSONResponse(content={
        "document_type": result.get("document_type", "unknown"),
        "ocr_source": result.get("ocr_source", "unknown"),
        "structured_data": result,
        "pipeline_query": extract_pipeline_query(result),
        "parse_error": result.get("parse_error", False),
    })


# ─────────────────────────────────────────────
# VOICE ROUTER
# ─────────────────────────────────────────────

voice_router = APIRouter(prefix="/voice", tags=["Voice"])


class VoiceResponse(BaseModel):
    transcript: str
    normalised_query: str
    detected_language: str
    language_hint: str
    pipeline_ready: bool
    model: str
    duration_seconds: Optional[float] = None


@voice_router.post("/transcribe", response_model=None)
async def transcribe_voice(
    file: UploadFile = File(..., description="Audio file: WAV, MP3, M4A, WebM, OGG"),
    backend: Optional[str] = Form(
        default="auto",
        description="auto | local_gpu | local_cpu | openai_api"
    ),
    model_size: Optional[str] = Form(
        default="medium",
        description="small | medium | large (large only on GPU)"
    ),
):
    """
    Voice transcription endpoint. Accepts audio upload, transcribes with Whisper,
    normalises Hinglish, and returns query ready for the 6-layer ML pipeline.

    Recommended:
    - Mobile browser: send WebM from MediaRecorder API
    - Desktop: WAV or MP3
    - GPU machine: backend=local_gpu, model_size=medium
    - CPU machine: backend=local_cpu, model_size=small
    """
    allowed_types = {
        "audio/wav", "audio/wave", "audio/x-wav",
        "audio/mpeg", "audio/mp3",
        "audio/mp4", "audio/m4a",
        "audio/webm", "video/webm",
        "audio/ogg", "application/octet-stream"
    }
    # Be lenient with content type since browsers vary
    if file.content_type and file.content_type not in allowed_types:
        # Don't reject — just log; many browsers send wrong content-type for audio
        pass

    # Validate backend and model_size
    try:
        whisper_backend = WhisperBackend(backend.lower())
    except ValueError:
        whisper_backend = WhisperBackend.AUTO

    try:
        whisper_model = WhisperModelSize(model_size.lower())
    except ValueError:
        whisper_model = WhisperModelSize.MEDIUM

    audio_bytes = await file.read()
    if len(audio_bytes) > 25 * 1024 * 1024:  # 25MB limit
        raise HTTPException(status_code=413, detail="Audio too large. Max 25MB.")

    if len(audio_bytes) < 1000:
        raise HTTPException(status_code=400, detail="Audio too short or empty.")

    try:
        result = transcribe_bytes(
            audio_bytes=audio_bytes,
            model_size=whisper_model,
            backend=whisper_backend,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    return JSONResponse(content={
        "transcript": result.get("original_transcript", result.get("transcript", "")),
        "normalised_query": result.get("normalised_query", ""),
        "detected_language": result.get("detected_language", "unknown"),
        "language_hint": result.get("language_hint", "en"),
        "pipeline_ready": result.get("pipeline_ready", False),
        "model": result.get("model", "unknown"),
        "backend_used": result.get("backend_used", whisper_backend.value),
        "model_size_used": result.get("model_size_used", whisper_model.value),
        "duration_seconds": result.get("duration_seconds"),
    })


@voice_router.post("/transcribe/bytes", response_model=None)
async def transcribe_voice_raw(payload: dict):
    """
    Voice transcription accepting base64-encoded audio bytes.
    For frontend clients that can't use multipart/form-data.

    Payload: { "audio_b64": "...", "backend": "auto", "model_size": "medium" }
    """
    import base64

    audio_b64 = payload.get("audio_b64", "")
    if not audio_b64:
        raise HTTPException(status_code=400, detail="audio_b64 is required")

    try:
        audio_bytes = base64.b64decode(audio_b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 encoding")

    backend = payload.get("backend", "auto")
    model_size = payload.get("model_size", "medium")

    try:
        whisper_backend = WhisperBackend(backend)
        whisper_model = WhisperModelSize(model_size)
    except ValueError:
        whisper_backend = WhisperBackend.AUTO
        whisper_model = WhisperModelSize.MEDIUM

    try:
        result = transcribe_bytes(audio_bytes, whisper_model, whisper_backend)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    return JSONResponse(content={
        "transcript": result.get("original_transcript", result.get("transcript", "")),
        "normalised_query": result.get("normalised_query", ""),
        "detected_language": result.get("detected_language", "unknown"),
        "language_hint": result.get("language_hint", "en"),
        "pipeline_ready": result.get("pipeline_ready", False),
        "model": result.get("model", "unknown"),
        "backend_used": result.get("backend_used", whisper_backend.value),
        "model_size_used": result.get("model_size_used", whisper_model.value),
        "duration_seconds": result.get("duration_seconds"),
    })
