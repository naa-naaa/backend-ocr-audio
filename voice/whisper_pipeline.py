"""
RetailIQ Voice-to-Text Pipeline
Handles: Voice query transcription via faster-whisper (local GPU/CPU)
         with Hinglish normalisation for injection into the 6-layer ML pipeline.
"""

import os
import re
import tempfile
import logging
from pathlib import Path
from typing import Optional
from enum import Enum

from voice.audio_converter import convert_to_whisper_wav, detect_format, get_audio_info

logger = logging.getLogger(__name__)

# faster-whisper: pip install faster-whisper
try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    FASTER_WHISPER_AVAILABLE = False

# openai whisper API fallback: pip install openai
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class WhisperBackend(str, Enum):
    LOCAL_GPU = "local_gpu"      # faster-whisper on RTX 4050
    LOCAL_CPU = "local_cpu"      # faster-whisper on CPU
    OPENAI_API = "openai_api"    # OpenAI Whisper API (hosted)
    AUTO = "auto"                # Auto-select based on availability


class WhisperModelSize(str, Enum):
    SMALL = "small"      # Fast, English-dominant queries
    MEDIUM = "medium"    # Better Hinglish accuracy
    LARGE = "large-v3"   # Best quality (only for GPU)


# ─────────────────────────────────────────────
# MODEL LOADER (singleton pattern)
# ─────────────────────────────────────────────

_model_cache: dict = {}

def get_whisper_model(size: WhisperModelSize, device: str) -> "WhisperModel":
    """Load and cache WhisperModel to avoid reloading on each request."""
    key = f"{size.value}_{device}"
    if key not in _model_cache:
        if not FASTER_WHISPER_AVAILABLE:
            raise RuntimeError("faster-whisper not installed. Run: pip install faster-whisper")
        compute_type = "float16" if device == "cuda" else "int8"
        _model_cache[key] = WhisperModel(size.value, device=device, compute_type=compute_type)
    return _model_cache[key]


def _auto_select_backend() -> WhisperBackend:
    """Pick the fastest available backend without assuming CUDA exists."""
    try:
        import torch
        if torch.cuda.is_available():
            return WhisperBackend.LOCAL_GPU
    except ImportError:
        pass

    return WhisperBackend.LOCAL_CPU


def _select_fallback_backend(primary: WhisperBackend) -> WhisperBackend | None:
    """Choose a safe retry backend after a primary failure."""
    if primary == WhisperBackend.LOCAL_GPU:
        if OPENAI_AVAILABLE and os.environ.get("OPENAI_API_KEY"):
            return WhisperBackend.OPENAI_API
        return WhisperBackend.LOCAL_CPU
    if primary == WhisperBackend.LOCAL_CPU:
        if OPENAI_AVAILABLE and os.environ.get("OPENAI_API_KEY"):
            return WhisperBackend.OPENAI_API
        return None
    if primary == WhisperBackend.OPENAI_API:
        return WhisperBackend.LOCAL_CPU
    return None


def _auto_select_model_size(model_size: WhisperModelSize, backend: WhisperBackend) -> WhisperModelSize:
    """Keep AUTO snappy on CPU by preferring a smaller model unless the caller overrode it."""
    if backend == WhisperBackend.LOCAL_CPU and model_size == WhisperModelSize.MEDIUM:
        return WhisperModelSize.SMALL
    return model_size


# ─────────────────────────────────────────────
# LANGUAGE DETECTION
# ─────────────────────────────────────────────

HINGLISH_INDICATORS = [
    "kya", "hai", "ka", "ki", "ko", "mein", "se", "pe", "par",
    "accha", "theek", "batao", "lagta", "sochta", "share", "stock",
    "kab", "kyun", "kaise", "kitna", "kitne", "acha", "bhi", "nahi",
]

def detect_language_hint(text: str) -> str:
    """Heuristic language detection for routing. Returns 'hi' or 'en'."""
    text_lower = text.lower()
    hinglish_count = sum(1 for word in HINGLISH_INDICATORS if word in text_lower.split())
    return "hi" if hinglish_count >= 2 else "en"


# ─────────────────────────────────────────────
# QUERY NORMALISER
# ─────────────────────────────────────────────

# Common Hinglish → English financial term map
HINGLISH_FINANCIAL_MAP = {
    r"\bpe\s+ratio\s+kya\s+hai\b": "what is the P/E ratio of",
    r"\bkya\s+buy\s+karna\s+chahiye\b": "should I buy",
    r"\bkya\s+sell\s+karna\s+chahiye\b": "should I sell",
    r"\bkitna\s+return\s+milega\b": "what return can I expect",
    r"\baccha\s+investment\s+hai\b": "is this a good investment",
    r"\blong\s+term\s+ke\s+liye\b": "for long term",
    r"\bshort\s+term\s+ke\s+liye\b": "for short term",
    r"\bpaise\s+lagaun\b": "should I invest money",
    r"\bkhareedun\b": "should I buy",
    r"\bbechdun\b": "should I sell",
    r"\bnuqsan\b": "loss",
    r"\bfayda\b": "profit",
    r"\bbazaar\b": "market",
    r"\bhissa\b": "share",
}

def normalise_query(raw_transcript: str) -> str:
    """
    Normalise Hinglish transcription into clean English query
    suitable for the RetailIQ 6-layer ML pipeline.
    """
    normalised = raw_transcript.strip()

    # Apply Hinglish financial term replacements
    for pattern, replacement in HINGLISH_FINANCIAL_MAP.items():
        normalised = re.sub(pattern, replacement, normalised, flags=re.IGNORECASE)

    # Fix common ticker/stock name transcription issues
    normalised = re.sub(r"\binfosys\b", "Infosys", normalised, flags=re.IGNORECASE)
    normalised = re.sub(r"\breliance\b", "Reliance Industries", normalised, flags=re.IGNORECASE)
    normalised = re.sub(r"\bh d f c\b", "HDFC", normalised, flags=re.IGNORECASE)
    normalised = re.sub(r"\bt c s\b", "TCS", normalised, flags=re.IGNORECASE)
    normalised = re.sub(r"\bwipro\b", "Wipro", normalised, flags=re.IGNORECASE)

    # Capitalise sentence start
    if normalised:
        normalised = normalised[0].upper() + normalised[1:]

    # Ensure ends with question mark if it's a question
    question_starters = ("what", "is", "should", "how", "why", "when", "can", "will", "kya", "kab")
    if normalised.lower().startswith(question_starters) and not normalised.endswith("?"):
        normalised += "?"

    return normalised


# ─────────────────────────────────────────────
# TRANSCRIPTION CORE
# ─────────────────────────────────────────────

def transcribe_local(
    audio_path: str,
    model_size: WhisperModelSize = WhisperModelSize.MEDIUM,
    device: str = "auto"
) -> dict:
    """
    Transcribe audio using faster-whisper (local model).
    device: 'cuda' for RTX 4050, 'cpu' for CPU machine, 'auto' to detect.
    """
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    model = get_whisper_model(model_size, device)
    segments, info = model.transcribe(
        audio_path,
        beam_size=5,
        language=None,  # Auto-detect
        task="transcribe",
        vad_filter=True,         # Remove silence
        vad_parameters={"min_silence_duration_ms": 500}
    )

    full_text = " ".join(segment.text.strip() for segment in segments)
    return {
        "transcript": full_text,
        "detected_language": info.language,
        "language_probability": round(info.language_probability, 3),
        "duration_seconds": round(info.duration, 1),
        "model": f"faster-whisper-{model_size.value}",
        "device": device,
    }


def transcribe_openai_api(audio_path: str) -> dict:
    """Transcribe audio using OpenAI Whisper API (hosted, pay-per-use)."""
    if not OPENAI_AVAILABLE:
        raise RuntimeError("openai package not installed. Run: pip install openai")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable not set")

    client = openai.OpenAI(api_key=api_key)
    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="verbose_json",
        )

    return {
        "transcript": response.text,
        "detected_language": getattr(response, "language", "unknown"),
        "duration_seconds": getattr(response, "duration", None),
        "model": "openai-whisper-1",
        "device": "api",
    }


# ─────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────

def transcribe_audio(
    audio_source,
    backend: WhisperBackend = WhisperBackend.AUTO,
    model_size: WhisperModelSize = WhisperModelSize.MEDIUM,
    normalise: bool = True,
) -> dict:
    """
    Main voice transcription entry point.

    audio_source: file path (str/Path), or raw bytes (wav/mp3/m4a/webm).

    Returns dict with:
      - transcript: raw transcription
      - normalised_query: cleaned query ready for ML pipeline
      - detected_language: 'en', 'hi', etc.
      - pipeline_ready: True if query is ready to inject
    """
    # Auto-convert audio to 16kHz mono WAV for best Whisper accuracy.
    # Handles WebM (browser MediaRecorder), OGG, MP3, M4A, MP4, FLAC.
    tmp_path = None
    if isinstance(audio_source, (bytes, bytearray)):
        audio_bytes = bytes(audio_source)
        audio_path = convert_to_whisper_wav(audio_bytes)
        tmp_path = audio_path
    else:
        raw_path = str(audio_source)
        ext = Path(raw_path).suffix.lower()
        if ext != ".wav":
            with open(raw_path, "rb") as f:
                audio_bytes = f.read()
            audio_path = convert_to_whisper_wav(audio_bytes, source_ext=ext)
            tmp_path = audio_path
        else:
            audio_path = raw_path

    try:
        # Select backend
        if backend == WhisperBackend.AUTO:
            backend = _auto_select_backend()
            model_size = _auto_select_model_size(model_size, backend)

        attempted_backends: list[WhisperBackend] = [backend]
        while True:
            fallback_backend = _select_fallback_backend(attempted_backends[-1])
            if fallback_backend is None or fallback_backend in attempted_backends:
                break
            attempted_backends.append(fallback_backend)

        result = None
        last_error: Exception | None = None

        for attempt_backend in attempted_backends:
            try:
                if attempt_backend in (WhisperBackend.LOCAL_GPU, WhisperBackend.LOCAL_CPU):
                    if not FASTER_WHISPER_AVAILABLE:
                        raise RuntimeError("faster-whisper not installed. Run: pip install faster-whisper")
                    device = "cuda" if attempt_backend == WhisperBackend.LOCAL_GPU else "cpu"
                    if attempt_backend == WhisperBackend.LOCAL_GPU:
                        try:
                            import torch
                            if not torch.cuda.is_available():
                                device = "cpu"
                        except ImportError:
                            device = "cpu"

                    logger.info(
                        "Voice transcription using backend=%s model_size=%s device=%s",
                        attempt_backend.value,
                        model_size.value,
                        device,
                    )
                    result = transcribe_local(audio_path, model_size, device)
                    backend = attempt_backend if device == "cuda" else WhisperBackend.LOCAL_CPU
                    break

                if attempt_backend == WhisperBackend.OPENAI_API:
                    if not OPENAI_AVAILABLE:
                        raise RuntimeError("openai package not installed. Run: pip install openai")
                    logger.info("Voice transcription using backend=%s model_size=%s", attempt_backend.value, model_size.value)
                    result = transcribe_openai_api(audio_path)
                    backend = attempt_backend
                    break

                raise ValueError(f"Unknown backend: {attempt_backend}")
            except Exception as exc:
                last_error = exc
                logger.warning("Voice backend %s failed: %s", attempt_backend.value, exc)

        if result is None:
            raise last_error if last_error is not None else RuntimeError("No transcription backend available")

        transcript = result["transcript"]
        normalised = normalise_query(transcript) if normalise else transcript
        lang_hint = detect_language_hint(transcript)

        result.update({
            "normalised_query": normalised,
            "language_hint": lang_hint,
            "pipeline_ready": bool(normalised.strip()),
            "original_transcript": transcript,
            "backend_used": backend.value,
            "model_size_used": model_size.value,
            "fallback_used": backend != attempted_backends[0],
        })

        return result

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def transcribe_bytes(
    audio_bytes: bytes,
    model_size: WhisperModelSize = WhisperModelSize.MEDIUM,
    backend: WhisperBackend = WhisperBackend.AUTO,
) -> dict:
    """Convenience wrapper: transcribe raw audio bytes (from browser MediaRecorder)."""
    return transcribe_audio(audio_bytes, backend=backend, model_size=model_size)
