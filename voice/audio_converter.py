"""
RetailIQ — Audio Format Converter
Converts any browser audio format (WebM, OGG, MP4/M4A, Opus) to
16kHz mono WAV — the format Whisper performs best on.

Requires: pip install pydub
System:   sudo apt install ffmpeg   (Ubuntu/Debian)
          brew install ffmpeg       (macOS)
          choco install ffmpeg      (Windows)

Usage:
    from voice.audio_converter import convert_to_whisper_wav
    wav_path = convert_to_whisper_wav(audio_bytes, source_ext=".webm")
    # pass wav_path to whisper_pipeline.transcribe_audio()
    # cleanup: os.unlink(wav_path) after done
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


# ─────────────────────────────────────────────
# FORMAT DETECTION
# ─────────────────────────────────────────────

# Browser MediaRecorder codec → file extension map
MIME_TO_EXT = {
    "audio/webm":           ".webm",
    "audio/webm;codecs=opus": ".webm",
    "audio/webm;codecs=vp8":  ".webm",
    "video/webm":           ".webm",
    "audio/ogg":            ".ogg",
    "audio/ogg;codecs=opus": ".ogg",
    "audio/mp4":            ".mp4",
    "audio/m4a":            ".m4a",
    "audio/mpeg":           ".mp3",
    "audio/mp3":            ".mp3",
    "audio/wav":            ".wav",
    "audio/wave":           ".wav",
    "audio/x-wav":          ".wav",
    "application/octet-stream": ".webm",  # Default browser fallback
}

# Magic bytes for format sniffing (when no MIME given)
MAGIC_BYTES = [
    (b"\x1aE\xdf\xa3", ".webm"),     # WebM / Matroska
    (b"OggS",           ".ogg"),      # OGG
    (b"ftyp",           ".mp4"),      # MP4 (at offset 4)
    (b"\xff\xfb",       ".mp3"),      # MP3
    (b"\xff\xf3",       ".mp3"),
    (b"\xff\xf2",       ".mp3"),
    (b"ID3",            ".mp3"),      # MP3 with ID3 tag
    (b"RIFF",           ".wav"),      # WAV
    (b"fLaC",           ".flac"),     # FLAC
]


def detect_format(audio_bytes: bytes, mime_type: str = "") -> str:
    """
    Detect audio format extension from MIME type or magic bytes.
    Returns extension like '.webm', '.mp3', '.wav', etc.
    """
    # Try MIME type first (most reliable when browser sends it)
    if mime_type:
        clean_mime = mime_type.split(";")[0].strip().lower()
        if clean_mime in MIME_TO_EXT:
            return MIME_TO_EXT[clean_mime]

    # Fall back to magic bytes
    header = audio_bytes[:12]
    for magic, ext in MAGIC_BYTES:
        if header.startswith(magic):
            return ext
        # MP4 has 'ftyp' at offset 4
        if magic == b"ftyp" and header[4:8] == magic:
            return ext

    # Default: assume webm (most common from browser MediaRecorder)
    return ".webm"


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


# ─────────────────────────────────────────────
# FFMPEG CONVERTER (primary)
# ─────────────────────────────────────────────

def convert_with_ffmpeg(input_path: str, output_path: str) -> bool:
    """
    Convert any audio file to 16kHz mono WAV using ffmpeg.
    Returns True on success, False on failure.
    """
    cmd = [
        "ffmpeg",
        "-y",                  # Overwrite output without asking
        "-i", input_path,      # Input file
        "-ar", "16000",        # 16kHz sample rate (Whisper optimal)
        "-ac", "1",            # Mono channel
        "-c:a", "pcm_s16le",   # 16-bit PCM (standard WAV)
        "-vn",                 # No video stream
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=60)
    return result.returncode == 0


# ─────────────────────────────────────────────
# PYDUB CONVERTER (fallback, no ffmpeg binary needed)
# ─────────────────────────────────────────────

def convert_with_pydub(input_path: str, output_path: str, source_ext: str) -> bool:
    """
    Convert audio using pydub (requires ffmpeg internally but works via pip).
    Fallback when direct ffmpeg subprocess is unavailable.
    """
    try:
        from pydub import AudioSegment

        fmt = source_ext.lstrip(".").lower()
        # pydub uses 'ogg' for ogg files, 'webm' needs special handling
        if fmt == "webm":
            audio = AudioSegment.from_file(input_path, format="webm")
        elif fmt == "m4a":
            audio = AudioSegment.from_file(input_path, format="mp4")
        else:
            audio = AudioSegment.from_file(input_path, format=fmt)

        # Normalise: 16kHz, mono
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        audio.export(output_path, format="wav")
        return True

    except ImportError:
        return False
    except Exception:
        return False


# ─────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────

def convert_to_whisper_wav(
    audio_bytes: bytes,
    mime_type: str = "",
    source_ext: str = "",
) -> str:
    """
    Convert raw audio bytes to a 16kHz mono WAV temp file.

    Returns the path to the converted WAV file.
    IMPORTANT: Caller must delete the file after use:
        os.unlink(wav_path)

    Args:
        audio_bytes: Raw audio bytes from browser or upload
        mime_type:   MIME type string if known (e.g. "audio/webm")
        source_ext:  File extension if known (e.g. ".webm"), overrides mime detection

    Raises:
        RuntimeError: If conversion fails and no fallback available
    """
    # Already WAV — check if it's already 16kHz mono
    detected_ext = source_ext or detect_format(audio_bytes, mime_type)

    if detected_ext == ".wav":
        # Write to temp and return — Whisper handles WAV natively
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.write(audio_bytes)
        tmp.close()
        return tmp.name

    # Write source to temp file with correct extension
    src_tmp = tempfile.NamedTemporaryFile(suffix=detected_ext, delete=False)
    src_tmp.write(audio_bytes)
    src_tmp.close()

    # Create output temp file
    dst_tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    dst_tmp.close()
    dst_path = dst_tmp.name

    try:
        # Try ffmpeg first (fastest, most reliable)
        if check_ffmpeg():
            success = convert_with_ffmpeg(src_tmp.name, dst_path)
            if success:
                return dst_path

        # Fallback: pydub
        success = convert_with_pydub(src_tmp.name, dst_path, detected_ext)
        if success:
            return dst_path

        # Last resort: return original file path and let Whisper handle it
        # faster-whisper can sometimes decode directly via its internal ffmpeg
        return src_tmp.name

    finally:
        # Clean up source temp file (not the output)
        try:
            if os.path.exists(src_tmp.name) and src_tmp.name != dst_path:
                os.unlink(src_tmp.name)
        except OSError:
            pass


def get_audio_info(audio_bytes: bytes, mime_type: str = "") -> dict:
    """
    Return basic info about the audio without converting.
    Useful for validation before processing.
    """
    ext = detect_format(audio_bytes, mime_type)
    size_kb = round(len(audio_bytes) / 1024, 1)

    info = {
        "detected_format": ext,
        "size_kb": size_kb,
        "size_bytes": len(audio_bytes),
        "ffmpeg_available": check_ffmpeg(),
        "estimated_duration_seconds": None,
    }

    # Rough duration estimate (very approximate, format-dependent)
    if ext == ".wav" and len(audio_bytes) > 44:
        # WAV: (file_size - 44 header) / (sample_rate * channels * bit_depth/8)
        # Assume 16kHz mono 16-bit
        info["estimated_duration_seconds"] = round((len(audio_bytes) - 44) / (16000 * 1 * 2), 1)
    elif size_kb > 0:
        # Very rough: ~32KB per second for compressed audio at typical browser quality
        info["estimated_duration_seconds"] = round(size_kb / 32, 1)

    return info
