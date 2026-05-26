"""
IndicTrans2 translation engine — Indic → English.

Uses IndicProcessor from IndicTransToolkit for proper preprocessing
and postprocessing.  This handles language-tag injection, script
normalisation, and entity restoration — eliminating the manual
prefix hacks that caused hallucinations.

Model : ai4bharat/indictrans2-indic-en-dist-200M
CPU   : float32, no autocast.
"""
from __future__ import annotations

import logging
import re
from typing import List

import os

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit import IndicProcessor

from app.config import HF_TOKEN, LANGUAGE_CONFIG

logger = logging.getLogger(__name__)


class IndicTranslationEngine:
    """
    Indic → English using IndicTrans2 200M with IndicProcessor.

    IndicProcessor.preprocess_batch() injects the correct src/tgt language
    tags into each sentence before tokenization, and postprocess_batch()
    cleans up the generated output — no manual token-ID hacks needed.
    """

    MODEL_NAME = "ai4bharat/indictrans2-indic-en-dist-200M"

    def __init__(self):
        self.device = torch.device("cpu")
        self.tokenizer = None
        self.model = None
        self.ip = None          # IndicProcessor instance
        self._load_model()

    # ── Setup ──────────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        print(f"🔄 Loading IndicTrans2 200M...")
        logger.info("Loading translation model: %s", self.MODEL_NAME)

        # Gated repo — requires HF_TOKEN with accepted license
        _token = HF_TOKEN or os.getenv("HF_TOKEN", None) or None

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.MODEL_NAME, trust_remote_code=True, token=_token,
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.MODEL_NAME,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            token=_token,
        ).to(self.device)
        self.model.eval()

        # IndicProcessor handles all language-tag injection and
        # script normalisation internally.
        self.ip = IndicProcessor(inference=True)

        print(f"   ✅ IndicTrans2 200M loaded on {self.device}")
        logger.info("Translation model loaded on %s", self.device)

    # ── Public API ─────────────────────────────────────────────────────────

    def translate(self, texts: List[str], language: str) -> List[str]:
        """
        Translate a list of Indic-language strings to English.

        Args:
            texts:    List of native-script sentences.
            language: Language code (hi, kn, ta, te, ml).

        Returns:
            List of English translations (same length as *texts*).
        """
        if not texts:
            return []

        src_lang = LANGUAGE_CONFIG[language]["trans_code"]   # e.g. "hin_Deva"
        tgt_lang = "eng_Latn"

        # ── Split long texts into sentences to avoid truncation ──────────
        SENT_PATTERN = re.compile(r'(?<=[.!?।])\s+')
        all_sentences: List[str] = []
        text_indices: List[int] = []

        for idx, text in enumerate(texts):
            if not text.strip():
                all_sentences.append(text)
                text_indices.append(idx)
                continue
            sentences = SENT_PATTERN.split(text)
            sentences = [s.strip() for s in sentences if s.strip()]
            if not sentences:
                sentences = [text.strip()]
            for sent in sentences:
                all_sentences.append(sent)
                text_indices.append(idx)

        try:
            # Step 1: IndicProcessor preprocessing
            #   - Unicode/script normalisation
            #   - Language-tag injection
            preprocessed = self.ip.preprocess_batch(
                all_sentences,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
            )

            # Step 2: Tokenize the PREPROCESSED text (not raw)
            inputs = self.tokenizer(
                preprocessed,
                truncation=True,
                padding="longest",
                return_tensors="pt",
                return_attention_mask=True,
                max_length=256,
            ).to(self.device)

            # Step 3: Generate — no forced_bos_token_id needed
            #   IndicProcessor already injected the correct target tags.
            with torch.no_grad():
                generated = self.model.generate(
                    **inputs,
                    use_cache=True,
                    min_length=0,
                    max_length=256,
                    num_beams=5,
                    num_return_sequences=1,
                )

            # Step 4: Decode token IDs back to text
            decoded = self.tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            # Step 5: IndicProcessor postprocessing
            #   - Entity restoration (numbers, named entities)
            #   - Cleanup
            translated_sentences = self.ip.postprocess_batch(
                decoded, lang=tgt_lang,
            )

        except Exception as exc:
            logger.error(
                "IndicTrans2 inference failed: %s", exc, exc_info=True,
            )
            return list(texts)   # fallback to originals

        # ── Recombine sentences back into per-text translations ──────────
        result: List[str] = []
        current_idx = -1
        current_parts: List[str] = []

        for idx, trans in zip(text_indices, translated_sentences):
            if idx != current_idx:
                if current_idx >= 0:
                    result.append(" ".join(current_parts))
                current_idx = idx
                current_parts = [trans]
            else:
                current_parts.append(trans)
        if current_parts:
            result.append(" ".join(current_parts))

        # Safety: ensure same length as input
        while len(result) < len(texts):
            result.append(texts[len(result)])
        return result[: len(texts)]

    def translate_single(self, text: str, language: str) -> str:
        """Translate a single string. Returns original on failure."""
        if not text.strip():
            return text
        results = self.translate([text], language)
        return results[0] if results else text