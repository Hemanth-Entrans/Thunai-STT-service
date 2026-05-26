"""
IndicConformer ASR engine — HuggingFace Transformers + ONNX.

Uses the official ai4bharat/indic-conformer-600m-multilingual model
loaded via AutoModel.from_pretrained() with trust_remote_code=True.

The model's forward() signature:  model(audio_tensor, lang_code, decoder)
  - audio_tensor: [1, samples] float32 at 16 kHz
  - lang_code:    e.g. "hi", "kn", "ta", "te", "ml"
  - decoder:      "ctc" or "rnnt"

CPU-only: designed for low-RAM (6 GB) environments.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torchaudio

from app.config import HF_TOKEN, LANGUAGE_CONFIG

logger = logging.getLogger(__name__)


class IndicConformerEngine:
    """
    ASR engine using AI4Bharat IndicConformer 600M (HuggingFace).

    Loads the model once at startup, runs all inference on CPU in float32.
    Uses RNNT decoding by default (better for conversational audio).
    """

    MODEL_ID = "ai4bharat/indic-conformer-600m-multilingual"

    def __init__(self, decoder: str = "rnnt"):
        """
        Args:
            decoder: Decoding strategy — "rnnt" or "ctc".
                     RNNT is generally better for conversational speech.
        """
        self.decoder = decoder
        self.device = torch.device("cpu")
        self.model = None
        self._load_model()

    # ── Setup ──────────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        """Load the HuggingFace IndicConformer model."""
        from transformers import AutoModel

        print(f"🔄 Loading IndicConformer 600M from HuggingFace...")
        logger.info("Loading ASR model: %s", self.MODEL_ID)

        _token = HF_TOKEN or os.getenv("HF_TOKEN", None) or None

        self.model = AutoModel.from_pretrained(
            self.MODEL_ID,
            trust_remote_code=True,
            token=_token,
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"   ✅ IndicConformer loaded on {self.device} (decoder={self.decoder})")
        logger.info("ASR model loaded on %s", self.device)

    # ── Public API ─────────────────────────────────────────────────────────

    def transcribe(
        self,
        audio: torch.Tensor,
        language: str,
    ) -> str:
        """
        Transcribe audio to native script.

        Args:
            audio:    Audio tensor [channels, samples] or [samples] at 16 kHz.
            language: Language code (hi, kn, ta, te, ml).

        Returns:
            Transcribed text in native script, or "" on failure.
        """
        # ── Normalise tensor shape ──────────────────────────────────────
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)

        # ── Peak Normalization (ensure signal is audible) ──────────────
        max_val = torch.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.9  # Scale to 0.9 peak

        audio = audio.to(self.device)

        # Map to the language code the model expects
        lang_code = LANGUAGE_CONFIG.get(language, {}).get("nemo_code", language)

        # ── Run inference ───────────────────────────────────────────────
        try:
            with torch.no_grad():
                # Model card: model(audio, lang_code, decoder)
                result = self.model(audio, lang_code, self.decoder)
                
                if not result:
                    logger.debug("Model returned empty result for lang %s", language)
                else:
                    logger.debug("Model result type: %s, val: %s", type(result), result)
                    
        except Exception as exc:
            logger.error(
                "ASR inference failed for language %s: %s",
                language, exc, exc_info=True,
            )
            return ""

        return self._extract_text(result)

    def transcribe_batch(
        self,
        audio_segments: List[torch.Tensor],
        language: str,
    ) -> List[str]:
        """
        Transcribe multiple audio segments sequentially.

        On CPU with 6 GB RAM, true batching is not feasible.
        This processes segments one-by-one to keep memory predictable.
        """
        if not audio_segments:
            return []

        results: List[str] = []
        for seg in audio_segments:
            text = self.transcribe(seg, language)
            results.append(text)
        return results

    # ── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _extract_text(result) -> str:
        """
        Robustly extract a plain string from the model output.

        The HuggingFace model may return:
          - a plain string
          - a list of strings
          - a nested structure
        """
        if result is None:
            return ""

        if isinstance(result, str):
            return result.strip()

        if isinstance(result, (list, tuple)):
            if len(result) == 0:
                return ""
            first = result[0]
            if isinstance(first, str):
                return first.strip()
            if isinstance(first, (list, tuple)) and len(first) > 0:
                return str(first[0]).strip()
            if hasattr(first, "text"):
                return first.text.strip()
            if isinstance(first, dict):
                return first.get("text", "").strip()
            return str(first).strip()

        return str(result).strip()