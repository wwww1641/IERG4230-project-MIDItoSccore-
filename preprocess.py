"""Preprocessing & representation for AMT.

Audio  -> log-mel spectrogram  (model input representation)
MIDI   -> piano roll + onset roll  (training targets, 88-dim per frame)

Frame rate is fixed at FRAME_FPS so that audio frames and MIDI frames align.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np

from ..utils import (
    load_audio, resample_audio, to_mono, normalize_audio, trim_silence,
    midi_to_piano_roll, N_PITCHES, TARGET_SR,
)

SAMPLE_RATE = TARGET_SR          # 16000
HOP_LENGTH = 512                 # 16000/512 = 31.25 fps
N_FFT = 2048
N_MELS = 229                     # matches common piano-transcription configs
FRAME_FPS = SAMPLE_RATE / HOP_LENGTH   # ~31.25


def preprocess_audio_array(y: np.ndarray, sr: int,
                           target_sr: int = SAMPLE_RATE):
    """Full audio preprocessing on an in-memory waveform: mono + resample + normalise + trim."""
    y = to_mono(y)
    y, sr = resample_audio(y, sr, target_sr)
    y = normalize_audio(y)
    y = trim_silence(y, sr)
    return y.astype(np.float32), sr


def audio_to_mel(y: np.ndarray, sr: int = SAMPLE_RATE,
                 n_mels: int = N_MELS, hop: int = HOP_LENGTH,
                 n_fft: int = N_FFT) -> np.ndarray:
    """Waveform -> log-mel spectrogram (n_mels, T). Values in dB."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels,
        fmin=30.0, fmax=8000.0, htk=True,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # normalise to zero mean / unit-ish std for stable training
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    return log_mel.astype(np.float32)


def midi_to_targets(midi_path: str | Path, n_frames: int,
                    fps: float = FRAME_FPS) -> Tuple[np.ndarray, np.ndarray]:
    """MIDI -> (frame_roll, onset_roll), each (88, n_frames) binary.

    frame_roll : 1 while a note is sounding.
    onset_roll : 1 only at the frame where a note begins.
    """
    roll = midi_to_piano_roll(midi_path, fps=fps, velocity=False)  # (88, T_mid)
    T_mid = roll.shape[1]
    # align to n_frames (pad/truncate)
    if T_mid < n_frames:
        pad = np.zeros((N_PITCHES, n_frames - T_mid), dtype=np.float32)
        roll = np.concatenate([roll, pad], axis=1)
    else:
        roll = (roll[:, :n_frames] > 0).astype(np.float32)

    # onset = 1 at the first frame a note turns on (0 -> 1 transition)
    prev = np.zeros((N_PITCHES, 1), dtype=np.float32)
    onset = np.concatenate([prev, roll[:, :-1]], axis=1)
    onset = ((roll == 1) & (onset == 0)).astype(np.float32)
    return roll.astype(np.float32), onset


def build_training_sample(wav_path: str | Path, midi_path: str | Path,
                          seg_sec: float = 8.0
                          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build one (mel, frame_target, onset_target) sample.

    mel            : (N_MELS, T)  log-mel
    frame_target   : (88, T)      binary
    onset_target   : (88, T)      binary
    T = round(seg_sec * FRAME_FPS)
    """
    y, sr = load_audio(wav_path, sr=SAMPLE_RATE)
    y, sr = preprocess_audio_array(y, sr, SAMPLE_RATE)
    # ensure fixed length
    n_target = int(round(seg_sec * FRAME_FPS))
    n_samples = int(round(seg_sec * SAMPLE_RATE))
    if len(y) < n_samples:
        y = np.pad(y, (0, n_samples - len(y)))
    else:
        y = y[:n_samples]
    mel = audio_to_mel(y, sr)
    # mel frames may differ by 1 from n_target; align
    T = mel.shape[1]
    frame_t, onset_t = midi_to_targets(midi_path, n_frames=T)
    return mel, frame_t, onset_t
