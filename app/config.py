"""Production configuration for Indic STT Server (CPU-only, 6 GB RAM)."""
import os
from pathlib import Path
from typing import Dict

# Paths
BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "uploads"
MODEL_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

# ── Language Configuration ─────────────────────────────────────────────────
# nemo_code : language ID used by IndicConformer HF model
# trans_code: BCP-47 / FLORES-200 code used by IndicTrans2
LANGUAGE_CONFIG: Dict[str, dict] = {
    "hi": {"name": "Hindi",     "nemo_code": "hi", "trans_code": "hin_Deva"},
    "kn": {"name": "Kannada",   "nemo_code": "kn", "trans_code": "kan_Knda"},
    "ta": {"name": "Tamil",     "nemo_code": "ta", "trans_code": "tam_Taml"},
    "te": {"name": "Telugu",    "nemo_code": "te", "trans_code": "tel_Telu"},
    "ml": {"name": "Malayalam", "nemo_code": "ml", "trans_code": "mal_Mlym"},
}

# ── Audio Processing ───────────────────────────────────────────────────────
# Max audio duration: 10 minutes.
# On 6 GB RAM (CPU):
#   ASR model  ~2.4 GB  +  Translation model ~0.8 GB  +  OS ~1.5 GB
#   Leaves ~1.3 GB for audio buffers and processing overhead.
#   10 min @ 16 kHz mono float32 ≈ 38 MB raw + processing buffers.
MAX_AUDIO_DURATION_SECONDS = 600  # 10 minutes

AUDIO_CONFIG = {
    "target_sample_rate": 16000,
    "vad_aggressiveness": 2,           # 0-3, higher = more aggressive
    "min_speech_duration_ms": 250,
    "min_silence_duration_ms": 500,
    "noise_reduction_strength": 0.8,
    "normalization_db": -20.0,
    "chunk_duration_seconds": 30,      # Process in 30 s chunks
    "overlap_seconds": 2.0,            # Overlap for chunk continuity
}

# ── Upload Limits ──────────────────────────────────────────────────────────
UPLOAD_CONFIG = {
    "max_file_size_mb": 100,           # 100 MB ≈ ~10 min MP3 or ~5 min WAV
    "supported_formats": [".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"],
}

# HuggingFace Token (for gated models, if needed)
HF_TOKEN = os.getenv("HF_TOKEN", "")