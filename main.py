from fastapi import FastAPI
from api.ocr_voice_routes import ocr_router, voice_router

app = FastAPI(title="RetailIQ OCR & Voice")
app.include_router(ocr_router, prefix="/api/v1")
app.include_router(voice_router, prefix="/api/v1")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
