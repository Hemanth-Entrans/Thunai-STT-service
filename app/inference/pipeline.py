"""
End-to-end pipeline: Audio → ASR → Translation → English text.

Simplified for single-speaker, CPU-only, 6 GB RAM environments.
No diarization — all segments are attributed to SPEAKER_00.

Steps
-----
1. Preprocess  – denoise, normalise, VAD
2. Transcribe  – IndicConformer 600M (HuggingFace, RNNT decoder)
3. Detect      – skip translation for segments that are already English
4. Translate   – IndicTrans2 200M  native → English
5. Assemble    – structured output with timing info
"""
from __future__ import annotations

import logging
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

from app.config import AUDIO_CONFIG, MAX_AUDIO_DURATION_SECONDS
from app.core.audio_processor import AudioChunker, AudioPreprocessor
from app.core.translation import IndicTranslationEngine
from app.inference.indic_conformer import IndicConformerEngine
from app.models import PipelineError

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Output schema
# ─────────────────────────────────────────────

@dataclass
class ProcessingResult:
    """Final output structure."""
    file_id: str
    language: str
    processing_time: float
    audio_duration: float
    segments: List[Dict]
    full_transcript_native: str
    full_transcript_english: str
    speaker_stats: Dict

    def to_dict(self) -> Dict:
        return asdict(self)


# ─────────────────────────────────────────────
# English detection helpers
# ─────────────────────────────────────────────

# Pattern: contains at least one Indic Unicode block character
_INDIC_PATTERN = re.compile(
    r'[\u0900-\u097F'   # Devanagari (Hindi, Marathi, etc.)
    r'\u0C80-\u0CFF'    # Kannada
    r'\u0B80-\u0BFF'    # Tamil
    r'\u0C00-\u0C7F'    # Telugu
    r'\u0D00-\u0D7F'    # Malayalam
    r']'
)


def _is_mostly_english(text: str) -> bool:
    """
    Return True if the text is primarily Latin-script (English).

    Checks whether any Indic script characters are present.
    If none found, the text is already English and needs no translation.
    """
    if not text.strip():
        return True
    return _INDIC_PATTERN.search(text) is None


# ─────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────

class STTPipeline:
    """
    Production pipeline for audio processing.

    Single-speaker, CPU-only, sequential processing.
    """

    def __init__(self):
        self.preprocessor = AudioPreprocessor()
        self.chunker = AudioChunker(
            chunk_duration=AUDIO_CONFIG["chunk_duration_seconds"],
            overlap=AUDIO_CONFIG["overlap_seconds"],
        )
        self.asr = IndicConformerEngine(decoder="rnnt")
        self.translator = IndicTranslationEngine()
        print("✅ Pipeline initialised!")

    # ── Public entry-point ────────────────────────────────────────────────

    def process(
        self,
        audio_path: str,
        language: str,
        file_id: Optional[str] = None,
    ) -> ProcessingResult:
        """
        Process a single audio file through the full pipeline.

        Raises PipelineError with step context on failure.
        """
        start_time = time.time()
        file_id = file_id or Path(audio_path).stem

        if not Path(audio_path).exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        print(f"\n🔄 Processing {file_id} ({language})...")
        logger.info(
            "Pipeline start: file_id=%s language=%s path=%s",
            file_id, language, audio_path,
        )

        # ── Step 1: Preprocess ────────────────────────────────────────
        print("1️⃣  Preprocessing audio...")
        try:
            audio_tensor, speech_segments = self.preprocessor.process(audio_path)
        except Exception as exc:
            raise PipelineError(
                step="preprocessing",
                message=f"Audio preprocessing failed: {exc}",
                hint="Check that the file is a valid audio format and not corrupted.",
            ) from exc

        # Duration check
        audio_duration = audio_tensor.shape[-1] / 16000
        if audio_duration > MAX_AUDIO_DURATION_SECONDS:
            raise PipelineError(
                step="preprocessing",
                message=(
                    f"Audio too long: {audio_duration:.0f}s "
                    f"(max {MAX_AUDIO_DURATION_SECONDS}s / "
                    f"{MAX_AUDIO_DURATION_SECONDS // 60} min)."
                ),
                hint="Split the audio into shorter segments before uploading.",
            )

        logger.info(
            "Preprocessing done. duration=%.1fs speech_segments=%d",
            audio_duration, len(speech_segments or []),
        )
        if speech_segments:
            print(f"   Found {len(speech_segments)} speech segments ({audio_duration:.1f}s)")

        # ── Step 2: ASR Transcription ─────────────────────────────────
        print("2️⃣  Transcribing...")
        transcriptions = self._transcribe(audio_tensor, language, speech_segments)

        print(f"   Transcribed {len(transcriptions)} segments")
        logger.info("ASR done. segments=%d", len(transcriptions))

        if not transcriptions:
            raise PipelineError(
                step="transcription",
                message=(
                    "ASR produced no output. "
                    f"Language: {language}, Duration: {audio_duration:.1f}s."
                ),
                hint=(
                    "Possible causes: (1) audio too noisy, "
                    "(2) language mismatch, (3) no speech detected."
                ),
            )

        # ── Step 3: Build segments (single speaker) ───────────────────
        print("3️⃣  Building output segments...")
        aligned = [
            {
                "speaker": "SPEAKER_00",
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "confidence": 1.0,
            }
            for seg in transcriptions
        ]

        # ── Step 4: Smart translate (skip already-English text) ───────
        print("4️⃣  Translating to English...")
        native_texts = [seg["text"] for seg in aligned]
        english_texts = self._smart_translate(native_texts, language)

        # ── Step 5: Assemble final output ─────────────────────────────
        final_segments = [
            {
                "speaker":      seg["speaker"],
                "start_time":   round(seg["start"], 2),
                "end_time":     round(seg["end"], 2),
                "native_text":  seg["text"],
                "english_text": eng,
                "confidence":   seg["confidence"],
            }
            for seg, eng in zip(aligned, english_texts)
        ]

        full_native = " ".join(s["native_text"] for s in final_segments)
        full_english = " ".join(s["english_text"] for s in final_segments)
        speaker_stats = self._calculate_speaker_stats(final_segments)
        processing_time = time.time() - start_time

        result = ProcessingResult(
            file_id=file_id,
            language=language,
            processing_time=round(processing_time, 2),
            audio_duration=round(audio_duration, 2),
            segments=final_segments,
            full_transcript_native=full_native,
            full_transcript_english=full_english,
            speaker_stats=speaker_stats,
        )

        print(f"✅ Completed in {processing_time:.1f}s")
        logger.info(
            "Pipeline complete: file_id=%s time=%.1fs segments=%d",
            file_id, processing_time, len(final_segments),
        )
        return result

    # ── Translate-only endpoint ───────────────────────────────────────

    def translate_only(self, text: str, language: str) -> str:
        """Quick translation for plain text."""
        try:
            if _is_mostly_english(text):
                return text
            return self.translator.translate_single(text, language)
        except Exception as exc:
            logger.error("translate_only failed: %s", exc, exc_info=True)
            return text

    # ── Private helpers ───────────────────────────────────────────────

    def _transcribe(self, audio_tensor: torch.Tensor, language: str, speech_segments: Optional[List[Dict]] = None) -> List[Dict]:
        """
        Transcribe audio using VAD segments or fallback chunking.
        Returns list of {text, start, end} with non-empty text.
        """
        if not speech_segments:
            # Fallback to blind chunking if no VAD segments found
            duration = audio_tensor.shape[-1] / 16000
            if duration > AUDIO_CONFIG["chunk_duration_seconds"] * 1.5:
                chunks = self.chunker.chunk_audio(audio_tensor)
                results = []
                for i, (chunk_tensor, chunk_start, chunk_end) in enumerate(chunks):
                    text = self._safe_transcribe(chunk_tensor, language)
                    if text:
                        results.append({"text": text, "start": chunk_start, "end": chunk_end})
                return results
            else:
                text = self._safe_transcribe(audio_tensor, language)
                return [{"text": text, "start": 0.0, "end": duration}] if text else []

        # Process VAD segments
        results = []
        for i, seg in enumerate(speech_segments):
            start_samp = int(seg["start"] * 16000)
            end_samp = int(seg["end"] * 16000)
            segment_audio = audio_tensor[:, start_samp:end_samp]
            
            # If segment is too long, split it
            if segment_audio.shape[-1] > AUDIO_CONFIG["chunk_duration_seconds"] * 16000:
                logger.info("Splitting long segment %d (%.1fs)", i, seg["duration"])
                sub_chunks = self.chunker.chunk_audio(segment_audio)
                for chunk_tensor, sub_start, sub_end in sub_chunks:
                    text = self._safe_transcribe(chunk_tensor, language)
                    if text:
                        results.append({
                            "text": text, 
                            "start": seg["start"] + sub_start, 
                            "end": seg["start"] + sub_end
                        })
            else:
                text = self._safe_transcribe(segment_audio, language)
                if text:
                    results.append({"text": text, "start": seg["start"], "end": seg["end"]})
                    
        return results

    def _safe_transcribe(self, audio: torch.Tensor, language: str) -> str:
        """Call ASR and normalise output. Returns "" on failure."""
        try:
            raw = self.asr.transcribe(audio, language)
        except Exception as exc:
            logger.error("ASR raised: %s", exc, exc_info=True)
            return ""

        # Unwrap nested structures
        while isinstance(raw, (list, tuple)):
            raw = raw[0] if raw else ""
        if isinstance(raw, dict):
            raw = raw.get("text", "")
        if raw is None:
            return ""
        return str(raw).strip()

    def _smart_translate(self, texts: List[str], language: str) -> List[str]:
        """
        Translate only non-English text.
        Segments that are already in English (Latin script) are passed through.
        """
        to_translate: List[str] = []
        to_translate_idx: List[int] = []
        results: List[str] = [""] * len(texts)

        for i, text in enumerate(texts):
            if _is_mostly_english(text):
                results[i] = text
            else:
                to_translate.append(text)
                to_translate_idx.append(i)

        if to_translate:
            translated = self._translate_batch(to_translate, language)
            for idx, trans in zip(to_translate_idx, translated):
                results[idx] = trans

        return results

    def _translate_batch(self, texts: List[str], language: str) -> List[str]:
        """Translate in small batches to control memory on CPU."""
        batch_size = 4          # small batches for 6 GB RAM
        english: List[str] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                translated = self.translator.translate(batch, language)
                english.extend(translated)
            except Exception as exc:
                logger.error(
                    "Translation batch %d failed: %s",
                    i // batch_size, exc, exc_info=True,
                )
                english.extend(batch)

        while len(english) < len(texts):
            english.append(texts[len(english)])
        return english

    @staticmethod
    def _calculate_speaker_stats(segments: List[Dict]) -> Dict:
        stats: Dict[str, Dict] = {}
        for seg in segments:
            spk = seg["speaker"]
            if spk not in stats:
                stats[spk] = {"utterances": 0, "total_duration": 0.0}
            stats[spk]["utterances"] += 1
            stats[spk]["total_duration"] += round(
                seg["end_time"] - seg["start_time"], 2,
            )
        return stats
