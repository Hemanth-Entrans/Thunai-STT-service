"""
Pydantic schemas for request/response validation.
"""
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────

class LanguageCode(str, Enum):
    hindi     = "hi"
    kannada   = "kn"
    tamil     = "ta"
    telugu    = "te"
    malayalam = "ml"


# ─────────────────────────────────────────────
# /process  response
# ─────────────────────────────────────────────

class Segment(BaseModel):
    """A single transcribed + translated segment."""
    speaker: str = Field(..., description="Speaker label (always SPEAKER_00)")
    start_time: float = Field(..., ge=0, description="Segment start in seconds")
    end_time: float = Field(..., ge=0, description="Segment end in seconds")
    native_text: str = Field(..., description="Transcription in source language")
    english_text: str = Field(..., description="English translation")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score")


class SpeakerStats(BaseModel):
    """Per-speaker statistics."""
    utterances: int = Field(..., ge=0)
    total_duration: float = Field(..., ge=0, description="Total speaking time (s)")


class TranscriptionResponse(BaseModel):
    file_id: str
    language: str
    processing_time: float
    audio_duration: float
    segments: List[dict]
    full_transcript_native: str
    full_transcript_english: str
    speaker_stats: Dict[str, dict]

    class Config:
        json_schema_extra = {
            "example": {
                "file_id": "call_001",
                "language": "hi",
                "processing_time": 42.3,
                "audio_duration": 120.5,
                "segments": [
                    {
                        "speaker": "SPEAKER_00",
                        "start_time": 0.0,
                        "end_time": 5.3,
                        "native_text": "नमस्ते, how are you?",
                        "english_text": "Hello, how are you?",
                        "confidence": 1.0,
                    }
                ],
                "full_transcript_native": "नमस्ते, how are you?",
                "full_transcript_english": "Hello, how are you?",
                "speaker_stats": {
                    "SPEAKER_00": {"utterances": 12, "total_duration": 47.1}
                },
            }
        }


# ─────────────────────────────────────────────
# /translate  request & response
# ─────────────────────────────────────────────

class TranslationRequest(BaseModel):
    text: str = Field(..., min_length=1)
    language: str = "hi"


class TranslationResponse(BaseModel):
    original: str
    language: str
    translation: str


# ─────────────────────────────────────────────
# /health  response
# ─────────────────────────────────────────────

class ComponentHealth(BaseModel):
    loaded: bool
    device: str = "cpu"
    details: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    gpu_available: bool
    components: Dict[str, ComponentHealth]


# ─────────────────────────────────────────────
# Error wrapper
# ─────────────────────────────────────────────

class PipelineError(Exception):
    """Structured exception carrying step info."""
    def __init__(self, step: str, message: str, hint: str = ""):
        self.step = step
        self.hint = hint
        super().__init__(message)

    def to_dict(self):
        return {"step": self.step, "message": str(self), "hint": self.hint}
