"""Audio I/O and preprocessing utilities.

All audio is normalised to mono, 16 kHz, float32 in [-1, 1] which is the
format expected by Whisper / librosa / the TTS backends.
"""
from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
import librosa

TARGET_SR = 16000  # Whisper / MarianMT-compatible sampling rate


def load_audio(path: str | Path, sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    """Load any audio file and return (mono float32 waveform, sample_rate).

    If ``sr`` is None the audio is returned at its native sample rate.
    """
    y, orig_sr = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32), orig_sr if sr is None else sr


def resample_audio(y: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    """Resample a waveform to ``target_sr``."""
    if orig_sr == target_sr:
        return y, target_sr
    y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)
    return y.astype(np.float32), target_sr


def to_mono(y: np.ndarray) -> np.ndarray:
    """Collapse a multi-channel array to mono by averaging channels."""
    if y.ndim == 1:
        return y
    return y.mean(axis=tuple(range(1, y.ndim)))


def normalize_audio(y: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Peak-normalise the waveform to ``target_peak``."""
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-8:
        return y
    return (y / peak) * target_peak


def trim_silence(y: np.ndarray, sr: int, top_db: int = 30) -> np.ndarray:
    """Remove leading/trailing silence below ``top_db``."""
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed


def get_duration(y: np.ndarray, sr: int) -> float:
    """Duration in seconds."""
    return float(len(y)) / sr


def save_audio(y: np.ndarray, sr: int, path: str | Path) -> str:
    """Write a waveform to disk (wav). Returns the path."""
    sf.write(str(path), y, sr, subtype="PCM_16")
    return str(path)


def audio_to_bytes(y: np.ndarray, sr: int) -> bytes:
    """Encode a waveform to in-memory WAV bytes (for Streamlit playback)."""
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()


def read_wav_bytes(wav_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Decode WAV bytes (from microphone upload) -> (waveform, sr)."""
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        y = y[::n_channels]
    y, sr = resample_audio(y, sr, TARGET_SR)
    return y, sr
