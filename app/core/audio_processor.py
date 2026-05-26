"""
Advanced audio preprocessing for call center audio.
Handles noise, compression artifacts, and uneven audio levels.
"""
import numpy as np
import torch
import torchaudio
import torchaudio.functional as F
import webrtcvad
from typing import Tuple, List
import tempfile
from pathlib import Path
from scipy.signal import wiener
import noisereduce as nr

from app.config import AUDIO_CONFIG


class AudioPreprocessor:
    """Call center audio preprocessor with noise reduction."""
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.vad = webrtcvad.Vad(AUDIO_CONFIG["vad_aggressiveness"])
        
    def process(self, audio_path: str) -> Tuple[torch.Tensor, List[dict]]:
        """
        Full preprocessing pipeline.
        Returns: (processed_audio, speech_segments)
        """
        # Load audio
        waveform, sr = torchaudio.load(audio_path)
        
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        # Convert to numpy for processing
        audio_np = waveform.squeeze().numpy()
        
        # Step 1: Noise reduction (spectral gating)
        audio_np = self._reduce_noise(audio_np)
        
        # Step 2: High-pass filter (remove low-frequency hum)
        audio_np = self._highpass_filter(audio_np)
        
        # Step 3: Volume normalization
        audio_np = self._normalize(audio_np)
        
        # Step 4: Voice Activity Detection
        speech_segments = self._detect_speech(audio_np)
        
        # Convert back to tensor
        processed = torch.from_numpy(audio_np).to(torch.float32).unsqueeze(0)
        
        return processed, speech_segments
    
    def _reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        """Reduce background noise using spectral gating."""
        # Use noise reduction library optimized for voice
        reduced = nr.reduce_noise(
            y=audio,
            sr=self.sample_rate,
            prop_decrease=AUDIO_CONFIG["noise_reduction_strength"],
            time_constant_s=2.0,
            freq_mask_smooth_hz=500,
            time_mask_smooth_ms=50
        )
        return reduced
    
    def _highpass_filter(self, audio: np.ndarray, cutoff: float = 80.0) -> np.ndarray:
        """Remove low frequency noise (AC hum, etc.)."""
        from scipy.signal import butter, filtfilt
        
        nyquist = self.sample_rate / 2.0
        normalized_cutoff = cutoff / nyquist
        b, a = butter(4, normalized_cutoff, btype='high', analog=False)
        filtered = filtfilt(b, a, audio)
        return filtered
    
    def _normalize(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to target dB."""
        current_db = 20 * np.log10(np.maximum(np.abs(audio).max(), 1e-10))
        gain_db = AUDIO_CONFIG["normalization_db"] - current_db
        gain_linear = 10 ** (gain_db / 20)
        return audio * gain_linear
    
    def _detect_speech(self, audio: np.ndarray) -> List[dict]:
        """
        Detect speech segments using WebRTC VAD.
        Returns list of {start, end} in seconds.
        """
        # Convert to PCM bytes
        pcm_bytes = (audio * 32767).astype(np.int16).tobytes()
        
        frames = []
        frame_duration_ms = 30  # WebRTC VAD requires 10, 20, or 30 ms
        frame_size = int(self.sample_rate * frame_duration_ms / 1000)
        bytes_per_frame = frame_size * 2  # int16
        
        # Chop into frames
        for i in range(0, len(pcm_bytes), bytes_per_frame):
            frame = pcm_bytes[i:i + bytes_per_frame]
            if len(frame) < bytes_per_frame:
                break
            frames.append(frame)
        
        # Run VAD
        segments = []
        in_speech = False
        start_frame = 0
        
        for i, frame in enumerate(frames):
            is_speech = self.vad.is_speech(frame, self.sample_rate)
            
            if is_speech and not in_speech:
                start_frame = i
                in_speech = True
            elif not is_speech and in_speech:
                duration_ms = (i - start_frame) * frame_duration_ms
                if duration_ms >= AUDIO_CONFIG["min_speech_duration_ms"]:
                    segments.append({
                        "start": start_frame * frame_duration_ms / 1000,
                        "end": i * frame_duration_ms / 1000,
                        "duration": duration_ms / 1000
                    })
                in_speech = False
        
        # Handle case where audio ends during speech
        if in_speech:
            duration_ms = (len(frames) - start_frame) * frame_duration_ms
            segments.append({
                "start": start_frame * frame_duration_ms / 1000,
                "end": len(frames) * frame_duration_ms / 1000,
                "duration": duration_ms / 1000
            })
        
        # Merge segments that are close together
        segments = self._merge_segments(segments)
        
        return segments
    
    def _merge_segments(self, segments: List[dict]) -> List[dict]:
        """Merge speech segments with short silence gaps."""
        if not segments:
            return []
        
        merged = [segments[0]]
        for current in segments[1:]:
            last = merged[-1]
            gap = current["start"] - last["end"]
            
            if gap < AUDIO_CONFIG["min_silence_duration_ms"] / 1000:
                last["end"] = current["end"]
                last["duration"] = last["end"] - last["start"]
            else:
                merged.append(current)
        
        return merged


class AudioChunker:
    """Split long audio into manageable chunks with overlap."""
    
    def __init__(self, chunk_duration: int = 30, overlap: float = 2.0):
        self.chunk_duration = chunk_duration
        self.overlap = overlap
        
    def chunk_audio(self, audio: torch.Tensor, sample_rate: int = 16000) -> List[tuple]:
        """
        Split audio into overlapping chunks.
        Returns: [(chunk_tensor, start_time, end_time), ...]
        """
        audio_len = audio.shape[-1]
        chunk_samples = int(self.chunk_duration * sample_rate)
        overlap_samples = int(self.overlap * sample_rate)
        step = chunk_samples - overlap_samples
        
        chunks = []
        start = 0
        
        while start < audio_len:
            end = min(start + chunk_samples, audio_len)
            chunk = audio[:, start:end]
            
            start_time = start / sample_rate
            end_time = end / sample_rate
            
            # Pad last chunk if needed
            if chunk.shape[-1] < chunk_samples:
                padding = torch.zeros(1, chunk_samples - chunk.shape[-1])
                chunk = torch.cat([chunk, padding], dim=-1)
            
            chunks.append((chunk, start_time, end_time))
            start += step
        
        return chunks