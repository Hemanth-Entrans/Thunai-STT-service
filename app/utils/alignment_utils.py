"""
Text-audio alignment utilities.
Provides helpers used by DiarizationManager to align ASR output with speaker segments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


# ─────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────

@dataclass
class TimeSpan:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def overlap(self, other: "TimeSpan") -> float:
        """Return the duration of the overlapping interval (0 if none)."""
        lo = max(self.start, other.start)
        hi = min(self.end, other.end)
        return max(0.0, hi - lo)

    def iou(self, other: "TimeSpan") -> float:
        """Intersection-over-Union in the time domain."""
        intersection = self.overlap(other)
        union = self.duration + other.duration - intersection
        return intersection / union if union > 0 else 0.0


@dataclass
class AlignedSegment:
    speaker: str
    start: float
    end: float
    text: str
    confidence: float
    word_timestamps: List[Dict] = field(default_factory=list)


# ─────────────────────────────────────────────
# Core alignment
# ─────────────────────────────────────────────

def overlap_based_alignment(
    diar_segments: List[Dict],
    transcription_segments: List[Dict],
) -> List[AlignedSegment]:
    """
    Assign each transcription segment to the speaker who overlaps it the most.

    Args:
        diar_segments:          [{speaker, start, end, ...}, ...]
        transcription_segments: [{text, start, end}, ...]

    Returns:
        List of AlignedSegment (one per transcription segment).
    """
    aligned: List[AlignedSegment] = []

    for trans in transcription_segments:
        t_span = TimeSpan(trans.get("start", 0.0), trans.get("end", 0.0))
        text = trans.get("text", "")

        best_speaker = "UNKNOWN"
        max_overlap = 0.0

        for seg in diar_segments:
            d_span = TimeSpan(seg["start"], seg["end"])
            ov = t_span.overlap(d_span)
            if ov > max_overlap:
                max_overlap = ov
                best_speaker = seg["speaker"]

        confidence = (
            min(max_overlap / t_span.duration, 1.0) if t_span.duration > 0 else 0.0
        )

        aligned.append(
            AlignedSegment(
                speaker=best_speaker,
                start=t_span.start,
                end=t_span.end,
                text=text,
                confidence=round(confidence, 3),
            )
        )

    return aligned


def merge_consecutive_speaker_segments(
    segments: List[AlignedSegment],
    max_gap_s: float = 0.5,
) -> List[AlignedSegment]:
    """
    Merge adjacent segments from the same speaker when the silence gap
    between them is ≤ *max_gap_s* seconds.

    Args:
        segments:   Already-aligned segments in chronological order.
        max_gap_s:  Maximum silence gap (s) to allow merging across.

    Returns:
        Merged list.
    """
    if not segments:
        return []

    merged = [segments[0]]

    for current in segments[1:]:
        last = merged[-1]
        gap = current.start - last.end

        if current.speaker == last.speaker and gap <= max_gap_s:
            # Extend the last segment
            last.end = current.end
            last.text = (last.text + " " + current.text).strip()
            last.confidence = (last.confidence + current.confidence) / 2
            last.word_timestamps.extend(current.word_timestamps)
        else:
            merged.append(current)

    return merged


def estimate_word_timestamps(
    text: str,
    start: float,
    end: float,
) -> List[Dict]:
    """
    Distribute word timestamps evenly across [start, end].

    This is a lightweight fallback used when a dedicated forced-alignment
    model (MFA, CTC-aligner) is not available.  The timings are approximate
    but keep the total duration consistent.

    Args:
        text:  The transcribed sentence.
        start: Segment start time (seconds).
        end:   Segment end time (seconds).

    Returns:
        List of {word, start, end} dicts.
    """
    words = text.split()
    if not words:
        return []

    duration = max(0.0, end - start)
    # Weight each word proportionally to its character length
    char_lengths = np.array([max(len(w), 1) for w in words], dtype=float)
    weights = char_lengths / char_lengths.sum()
    durations = weights * duration

    timestamps = []
    current = start
    for word, dur in zip(words, durations):
        timestamps.append(
            {
                "word": word,
                "start": round(current, 3),
                "end": round(current + dur, 3),
            }
        )
        current += dur

    return timestamps


def compute_alignment_confidence(
    diar_segments: List[Dict],
    aligned: List[AlignedSegment],
) -> float:
    """
    Global alignment confidence: fraction of transcription time that has a
    confident speaker assignment (confidence ≥ 0.5).

    Returns a value in [0, 1].
    """
    if not aligned:
        return 0.0

    total_duration = sum(max(0, s.end - s.start) for s in aligned)
    confident_duration = sum(
        max(0, s.end - s.start)
        for s in aligned
        if s.confidence >= 0.5
    )

    return confident_duration / total_duration if total_duration > 0 else 0.0


def split_long_segment(
    segment: AlignedSegment,
    max_duration_s: float = 10.0,
) -> List[AlignedSegment]:
    """
    Break a very long segment into sub-segments of at most *max_duration_s*
    seconds, distributing the text proportionally.

    Useful as post-processing to avoid extremely long segments in the output.
    """
    duration = segment.end - segment.start
    if duration <= max_duration_s:
        return [segment]

    words = segment.text.split()
    if not words:
        return [segment]

    n_parts = int(np.ceil(duration / max_duration_s))
    words_per_part = max(1, len(words) // n_parts)
    part_duration = duration / n_parts

    result = []
    for i in range(n_parts):
        part_words = words[i * words_per_part: (i + 1) * words_per_part]
        if not part_words:
            break
        part_start = segment.start + i * part_duration
        part_end = min(segment.start + (i + 1) * part_duration, segment.end)
        result.append(
            AlignedSegment(
                speaker=segment.speaker,
                start=round(part_start, 3),
                end=round(part_end, 3),
                text=" ".join(part_words),
                confidence=segment.confidence,
            )
        )

    return result
