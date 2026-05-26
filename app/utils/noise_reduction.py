"""
Spectral gating and advanced noise reduction utilities.
Used as a complement to the noisereduce library in AudioPreprocessor.
"""
from __future__ import annotations

import numpy as np
from typing import Optional


# ─────────────────────────────────────────────
# Public entry-point
# ─────────────────────────────────────────────

def spectral_gate(
    audio: np.ndarray,
    sample_rate: int,
    *,
    noise_clip: Optional[np.ndarray] = None,
    n_fft: int = 512,
    hop_length: int = 128,
    threshold_db: float = -40.0,
    smoothing_frames: int = 5,
    prop_decrease: float = 1.0,
) -> np.ndarray:
    """
    Reduce stationary background noise via spectral gating.

    Args:
        audio:           1-D float32 waveform in [-1, 1].
        sample_rate:     Sample rate of *audio* (Hz).
        noise_clip:      Optional representative noise segment.  When ``None``
                         the first 0.5 s of *audio* is used as the noise profile.
        n_fft:           FFT size for STFT.
        hop_length:      STFT hop length.
        threshold_db:    Gate threshold relative to the noise floor.
                         Bins quieter than (noise_floor + threshold_db) are
                         suppressed.
        smoothing_frames: Temporal smoothing of the gain mask (frames).
        prop_decrease:   Proportion of reduction to apply (0–1).

    Returns:
        Denoised 1-D float32 array with the same length as *audio*.
    """
    audio = audio.astype(np.float32)

    # Build noise profile
    if noise_clip is None:
        noise_samples = int(0.5 * sample_rate)
        noise_clip = audio[:noise_samples] if len(audio) > noise_samples else audio

    noise_stft = _stft(noise_clip, n_fft, hop_length)
    noise_power = np.mean(np.abs(noise_stft) ** 2, axis=1, keepdims=True)  # (freq, 1)

    # Compute signal STFT
    sig_stft = _stft(audio, n_fft, hop_length)
    sig_power = np.abs(sig_stft) ** 2  # (freq, time)

    # Threshold = noise floor + threshold_db
    threshold_linear = noise_power * (10 ** (threshold_db / 10))

    # Soft gain mask: 1 where signal is strong, 0 where it is noise-like
    gain_mask = (sig_power > threshold_linear).astype(np.float32)

    # Smooth over time to avoid musical noise artefacts
    if smoothing_frames > 1:
        kernel = np.ones(smoothing_frames) / smoothing_frames
        gain_mask = np.apply_along_axis(
            lambda row: np.convolve(row, kernel, mode="same"), axis=1, arr=gain_mask
        )
        gain_mask = np.clip(gain_mask, 0.0, 1.0)

    # Blend: keep (1 - prop_decrease * (1 - gain)) of the original signal
    blended_mask = 1.0 - prop_decrease * (1.0 - gain_mask)

    # Apply to complex spectrum and reconstruct
    denoised_stft = sig_stft * blended_mask
    denoised = _istft(denoised_stft, n_fft, hop_length, length=len(audio))

    return denoised.astype(np.float32)


def adaptive_noise_reduction(
    audio: np.ndarray,
    sample_rate: int,
    *,
    n_fft: int = 512,
    hop_length: int = 128,
    window_seconds: float = 2.0,
    prop_decrease: float = 0.9,
) -> np.ndarray:
    """
    Non-stationary noise reduction: update the noise profile every
    *window_seconds* using the quietest frames in each window.

    Useful for telephone audio where background noise changes (e.g. hold
    music fading in/out).
    """
    audio = audio.astype(np.float32)
    window_samples = int(window_seconds * sample_rate)
    output = np.zeros_like(audio)
    pos = 0

    while pos < len(audio):
        segment = audio[pos: pos + window_samples]

        # Estimate noise from the 10 % of frames with lowest energy
        seg_stft = _stft(segment, n_fft, hop_length)
        frame_energies = np.sum(np.abs(seg_stft) ** 2, axis=0)
        quiet_idx = np.argsort(frame_energies)[: max(1, len(frame_energies) // 10)]
        noise_profile = np.mean(np.abs(seg_stft[:, quiet_idx]) ** 2, axis=1, keepdims=True)

        # Gate
        sig_power = np.abs(seg_stft) ** 2
        gain_mask = np.clip(sig_power / (noise_profile + 1e-10) - 1.0, 0.0, 1.0) ** 0.5
        blended = 1.0 - prop_decrease * (1.0 - gain_mask)
        denoised_seg = _istft(seg_stft * blended, n_fft, hop_length, length=len(segment))

        output[pos: pos + len(segment)] = denoised_seg
        pos += window_samples

    return output


def compute_snr(audio: np.ndarray, sample_rate: int, noise_duration_s: float = 0.5) -> float:
    """
    Estimate signal-to-noise ratio (dB) using the first *noise_duration_s*
    seconds as a noise reference.
    """
    noise_samples = int(noise_duration_s * sample_rate)
    noise_clip = audio[:noise_samples]
    noise_power = np.mean(noise_clip ** 2) + 1e-12
    signal_power = np.mean(audio ** 2) + 1e-12
    snr_db = 10 * np.log10(signal_power / noise_power)
    return float(snr_db)


# ─────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────

def _stft(audio: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    """Compute magnitude + phase STFT (returns complex array)."""
    window = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(audio) - n_fft) // hop_length
    if n_frames < 1:
        # Pad short signals
        pad = n_fft - len(audio)
        audio = np.pad(audio, (0, pad))
        n_frames = 1

    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(n_fft, n_frames),
        strides=(audio.strides[0], audio.strides[0] * hop_length),
    ).copy()
    windowed = frames * window[:, np.newaxis]
    return np.fft.rfft(windowed, axis=0)  # (n_fft//2+1, n_frames) complex


def _istft(stft: np.ndarray, n_fft: int, hop_length: int, length: int) -> np.ndarray:
    """Reconstruct waveform from complex STFT via overlap-add."""
    window = np.hanning(n_fft).astype(np.float32)
    n_frames = stft.shape[1]
    output_length = (n_frames - 1) * hop_length + n_fft
    output = np.zeros(output_length, dtype=np.float32)
    window_sum = np.zeros(output_length, dtype=np.float32)

    frames = np.fft.irfft(stft, n=n_fft, axis=0)  # (n_fft, n_frames)

    for i in range(n_frames):
        start = i * hop_length
        output[start: start + n_fft] += frames[:, i] * window
        window_sum[start: start + n_fft] += window ** 2

    # Normalize by window sum (avoid division by zero)
    mask = window_sum > 1e-8
    output[mask] /= window_sum[mask]

    # Trim or pad to requested length
    if len(output) >= length:
        return output[:length]
    return np.pad(output, (0, length - len(output)))
