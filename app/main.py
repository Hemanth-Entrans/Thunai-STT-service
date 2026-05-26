"""
Production FastAPI server — Indic STT + Translation.

Single-worker, CPU-only, no diarization, no batch processing.
Designed for 6 GB RAM environments.
"""
from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import (
    LANGUAGE_CONFIG,
    MAX_AUDIO_DURATION_SECONDS,
    UPLOAD_CONFIG,
    UPLOAD_DIR,
)
from app.inference.pipeline import STTPipeline
from app.models import (
    HealthResponse,
    ComponentHealth,
    PipelineError,
    TranscriptionResponse,
    TranslationRequest,
    TranslationResponse,
)

logger = logging.getLogger(__name__)

# ── Globals ───────────────────────────────────────────────────────────────
pipeline: Optional[STTPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    print("🚀 Starting Indic STT server (CPU-only)...")
    pipeline = STTPipeline()
    UPLOAD_DIR.mkdir(exist_ok=True)
    yield
    print("🛑 Shutting down...")


app = FastAPI(
    title="Indic STT + Translation API",
    description=(
        "Speech-to-Text for code-mixed Indian language audio → pure English text. "
        "Supports Hindi, Kannada, Tamil, Telugu, and Malayalam mixed with English."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Root ──────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "service": "Indic STT + Translation API",
        "version": "2.0.0",
        "supported_languages": {
            code: info["name"] for code, info in LANGUAGE_CONFIG.items()
        },
        "models": {
            "asr": "AI4Bharat IndicConformer 600M (HuggingFace)",
            "translation": "AI4Bharat IndicTrans2 Indic→EN 200M",
        },
        "limits": {
            "max_audio_duration_seconds": MAX_AUDIO_DURATION_SECONDS,
            "max_file_size_mb": UPLOAD_CONFIG["max_file_size_mb"],
            "supported_formats": UPLOAD_CONFIG["supported_formats"],
        },
    }


# ── /process ──────────────────────────────────────────────────────────────

@app.post("/process", response_model=TranscriptionResponse)
async def process_audio(
    file: UploadFile = File(...),
    language: str = Query(default="hi", pattern="^(hi|kn|ta|te|ml)$"),
    file_id: Optional[str] = Query(default=None),
):
    """
    Process a single audio file: transcribe and translate to English.

    - **file**: Audio file (.wav .mp3 .m4a .ogg .flac .webm)
    - **language**: hi=Hindi  kn=Kannada  ta=Tamil  te=Telugu  ml=Malayalam
    - **file_id**: Optional custom identifier
    """
    # Validate format
    ext = Path(file.filename or "").suffix.lower()
    if ext not in UPLOAD_CONFIG["supported_formats"]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported format '{ext}'. "
                f"Supported: {UPLOAD_CONFIG['supported_formats']}"
            ),
        )

    # Read & size-check
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > UPLOAD_CONFIG["max_file_size_mb"]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"File too large ({size_mb:.1f} MB). "
                f"Max: {UPLOAD_CONFIG['max_file_size_mb']} MB"
            ),
        )

    file_id = file_id or str(uuid.uuid4())
    temp_path = UPLOAD_DIR / f"{file_id}{ext}"

    with open(temp_path, "wb") as f:
        f.write(content)

    try:
        result = pipeline.process(str(temp_path), language, file_id)
        return JSONResponse(content=result.to_dict())

    except PipelineError as exc:
        logger.error("Pipeline error [%s] for %s: %s", exc.step, file_id, exc)
        raise HTTPException(
            status_code=422,
            detail={
                "step":     exc.step,
                "message":  str(exc),
                "hint":     exc.hint,
                "file_id":  file_id,
                "language": language,
            },
        )
    except FileNotFoundError as exc:
        logger.error("File not found for %s: %s", file_id, exc)
        raise HTTPException(status_code=404, detail=str(exc))

    except Exception as exc:
        logger.exception("Unexpected error processing %s: %s", file_id, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Internal processing error: {exc!r}",
        )
    finally:
        if temp_path.exists():
            temp_path.unlink()


# ── /translate ────────────────────────────────────────────────────────────

@app.post("/translate", response_model=TranslationResponse)
async def translate_text(request: TranslationRequest):
    """Translate a single text from an Indic language to English."""
    try:
        translation = pipeline.translate_only(request.text, request.language)
    except Exception as exc:
        logger.error("Translation error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Translation failed: {exc!r}",
        )

    return TranslationResponse(
        original=request.text,
        language=request.language,
        translation=translation,
    )


# ── /health ───────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Return component health status."""
    asr_loaded = (
        pipeline is not None
        and getattr(pipeline, "asr", None) is not None
        and getattr(pipeline.asr, "model", None) is not None
    )
    trans_loaded = (
        pipeline is not None
        and getattr(pipeline, "translator", None) is not None
        and getattr(pipeline.translator, "model", None) is not None
    )

    components = {
        "asr": ComponentHealth(
            loaded=asr_loaded,
            device="cpu",
            details="IndicConformer 600M (HuggingFace)" if asr_loaded else "not loaded",
        ),
        "translation": ComponentHealth(
            loaded=trans_loaded,
            device="cpu",
            details="IndicTrans2 200M" if trans_loaded else "not loaded",
        ),
    }

    all_loaded = all(c.loaded for c in components.values())
    status = "healthy" if all_loaded else "degraded"

    return HealthResponse(
        status=status,
        gpu_available=False,
        components=components,
    )


# ── Dev runner ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
