# RetailIQ — OCR & Voice Module

Drop-in backend module for image OCR and voice transcription.
Feeds directly into the existing 6-layer ML pipeline.

---

## Folder Structure

```
retailiq_backend/
├── ocr/
│   └── ocr_pipeline.py        # OpenAI Vision OCR + Tesseract fallback
├── voice/
│   └── whisper_pipeline.py    # GPU/CPU/OpenAI transcription + Hinglish normaliser
├── api/
│   └── ocr_voice_routes.py    # FastAPI routers — plug into your existing app
├── utils/
│   └── field_extractor.py     # Post-OCR parser & pipeline bridge
├── tests/
│   └── test_ocr_voice.py      # Pytest test suite
└── requirements.txt
```

---

## Integration — Add to Your Existing FastAPI App

```python
# In your main.py or app.py
from api.ocr_voice_routes import ocr_router, voice_router

app.include_router(ocr_router, prefix="/api/v1")
app.include_router(voice_router, prefix="/api/v1")
```

---

## Environment Variables Required

```bash
OPENAI_API_KEY=sk-...             # Optional for voice/OCR fallbacks using OpenAI APIs
```

---

## API Endpoints

### OCR

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/ocr/scan` | Multipart image upload |
| POST | `/api/v1/ocr/scan/base64` | Base64 JSON body |

**Modes:** `auto` \| `contract_note` \| `balance_sheet` \| `second_opinion` \| `qr_code`

**Example (curl):**
```bash
curl -X POST http://localhost:8000/api/v1/ocr/scan \
  -F "file=@contract_note.jpg" \
  -F "mode=contract_note"
```

**Response:**
```json
{
  "document_type": "contract_note",
  "ocr_source": "openai_vision",
  "structured_data": { "trades": [...], "broker_name": "Zerodha" },
  "pipeline_query": "Analyse Infosys (INFY) - I BUY 10 units at ₹1500.5...",
  "parse_error": false
}
```

---

### Voice

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/voice/transcribe` | Multipart audio upload |
| POST | `/api/v1/voice/transcribe/bytes` | Base64 JSON body |

**Backends:** `auto` \| `local_gpu` \| `local_cpu` \| `openai_api`  
**Model sizes:** `small` \| `medium` \| `large`

**Example (curl):**
```bash
curl -X POST http://localhost:8000/api/v1/voice/transcribe \
  -F "file=@query.webm" \
  -F "backend=local_gpu" \
  -F "model_size=medium"
```

**Response:**
```json
{
  "transcript": "reliance ka pe ratio kya hai",
  "normalised_query": "What is the P/E ratio of Reliance Industries?",
  "detected_language": "hi",
  "language_hint": "hi",
  "pipeline_ready": true,
  "model": "faster-whisper-medium",
  "backend_used": "local_cpu",
  "model_size_used": "small",
  "fallback_used": false,
  "duration_seconds": 3.2
}
```

---

## Hardware Recommendations

| Machine | OCR Config | Voice Config |
|---------|-----------|--------------|
| RTX 4050 (GPU) | OpenAI Vision + Tesseract fallback | `local_gpu` + `medium` model |
| CPU machine | OpenAI Vision + Tesseract fallback | `local_cpu` + `small` model |
| Production API | OpenAI Vision + Tesseract fallback | `openai_api` (hosted) |

---

## Pipeline Bridge Usage

After OCR/Voice, use `prepare_for_pipeline()` to format for the 6-layer pipeline:

```python
from utils.field_extractor import prepare_for_pipeline

# After OCR
pipeline_input = prepare_for_pipeline("ocr_contract_note", ocr_result)

# After Voice
pipeline_input = prepare_for_pipeline("voice_query", transcription_result, user_profile)

# pipeline_input["query"] → inject into Layer 0 (DistilBERT classifier)
# pipeline_input["context_text"] → inject as additional RAG context into Layer 1
```

---

## Run Tests

```bash
pytest tests/test_ocr_voice.py -v
```

Tests use mocks — no API keys needed for unit tests.

---

## System Dependencies

```bash
# Tesseract (OCR fallback)
sudo apt install tesseract-ocr tesseract-ocr-hin   # Ubuntu/Debian
brew install tesseract                              # macOS

# QR Code decoder
sudo apt install libzbar0                           # Ubuntu/Debian
brew install zbar                                   # macOS
```

---

## Teammate Runbook (Windows)

Use this section when sharing the project zip with another backend developer.

### 1) Clone/Unzip and Install

```powershell
cd C:\retailiq_backend

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

choco install tesseract -y
choco install ffmpeg -y
```

### 2) Verify Local Dependencies

```powershell
tesseract --version
ffmpeg -version
```

### 3) Set Secrets (Never Commit Keys)

```powershell
$env:OPENAI_API_KEY="sk-..."
```

Notes:
- Do not share real keys in zip/chat/screenshots.
- Rotate/revoke keys if accidentally exposed.

### 4) Run the API

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

If port 8000 is busy:

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8001
```

### 5) Swagger Quick Test

- Open `http://127.0.0.1:8000/docs` (or `8001`).
- Voice endpoint defaults for CPU demos:
  - `backend=auto`
  - `model_size=small`
- Inspect response fields:
  - `backend_used`
  - `model_size_used`
  - `fallback_used`

### 6) Voice Backend Behavior Summary

- `auto` picks `local_gpu` if CUDA is available, else `local_cpu`.
- If a backend fails, retry chain uses safe fallbacks (including OpenAI when key is present).
- OpenAI runs on cloud infra, so it works from both CPU and GPU laptops.
