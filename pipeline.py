"""Inference pipeline: audio -> MIDI -> sheet music.

Two transcription backends:
  * ``baseline`` : the from-scratch trained TranscriptionCNN.
  * ``pretrained``: Spotify Basic Pitch (ONNX, auto-downloaded weights).

After transcription the MIDI is rendered to:
  - a piano roll figure
  - a MusicXML / PNG sheet-music score (via music21 + MuseScore/LilyPond)

Every stage is timed for the evaluation / visualization modules.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..utils import (
    load_audio, save_audio, audio_to_bytes, save_midi,
    piano_roll_to_midi, N_PITCHES,
)
from ..preprocessing import audio_to_mel, preprocess_audio_array, FRAME_FPS, N_MELS, SAMPLE_RATE


@dataclass
class TranscriptionResult:
    audio: np.ndarray
    sr: int
    mel: np.ndarray                       
    onset_prob: np.ndarray                
    frame_prob: np.ndarray               
    piano_roll: np.ndarray               
    midi_path: Optional[str]
    musicxml_path: Optional[str]
    staff_pngs: list = field(default_factory=list)     
    jianpu_pngs: list = field(default_factory=list)    
    staff_pdf: Optional[str] = None
    jianpu_pdf: Optional[str] = None
    render_engine: str = "none"
    render_ok: bool = False
    n_notes: int = 0
    timings: dict = field(default_factory=dict)

    @property
    def total_latency(self) -> float:
        return self.timings.get("total", 0.0)


class TranscriptionPipeline:
    """End-to-end audio -> MIDI -> sheet music.

    Parameters
    ----------
    backend : "baseline" | "pretrained"
    baseline_ckpt : path to a trained TranscriptionCNN checkpoint (baseline only)
    onset_thresh / frame_thresh : thresholds to binarise probabilities.
    """

    def __init__(self, backend: str = "pretrained",
                 baseline_ckpt: str | None = None,
                 onset_thresh: float | None = None, frame_thresh: float | None = None,
                 device: str = "cpu", score_engine: str = "auto"):
        assert backend in ("baseline", "pretrained")
        self.backend = backend
        self.baseline_ckpt = baseline_ckpt
        # Baseline CNN outputs low-magnitude probabilities (peak ~0.13) because
        # it was trained on a tiny, highly imbalanced set; a 0.4 threshold
        # silences it completely. Basic Pitch is well-calibrated at 0.4.
        if onset_thresh is None:
            onset_thresh = 0.10 if backend == "baseline" else 0.4
        if frame_thresh is None:
            frame_thresh = 0.10 if backend == "baseline" else 0.4
        self.onset_thresh = onset_thresh
        self.frame_thresh = frame_thresh
        self.device = device
        self.score_engine = score_engine
        self._model = None
        self._basic_pitch = None

    def _load_baseline(self):
        import torch
        from .model import TranscriptionCNN
        if self._model is None:
            self._model = TranscriptionCNN().to(self.device)
            if self.baseline_ckpt and Path(self.baseline_ckpt).exists():
                sd = torch.load(self.baseline_ckpt, map_location=self.device)
                self._model.load_state_dict(sd, strict=False)
            self._model.eval()
        return self._model

    def _load_pretrained(self):
        """Lazy load the Basic Pitch TensorFlow model."""
        if self._basic_pitch is None:
            from basic_pitch.inference import Model
            from basic_pitch import ICASSP_2022_MODEL_PATH
            self._basic_pitch = Model(ICASSP_2022_MODEL_PATH)
        return self._basic_pitch

    def preprocess(self, y, sr) -> tuple[np.ndarray, int, np.ndarray, float]:
        t0 = time.perf_counter()
        y, sr = preprocess_audio_array(y, sr, SAMPLE_RATE)
        mel = audio_to_mel(y, sr)
        dt = time.perf_counter() - t0
        return y, sr, mel, dt

    def transcribe_baseline(self, mel) -> tuple[np.ndarray, np.ndarray, float]:
        import torch
        model = self._load_baseline()
        t0 = time.perf_counter()
        with torch.no_grad():
            onset_p, frame_p = model.predict(torch.from_numpy(mel).to(self.device))
        onset_p = onset_p.detach().cpu().numpy()
        frame_p = frame_p.detach().cpu().numpy()
        dt = time.perf_counter() - t0
        return onset_p, frame_p, dt

    def transcribe_pretrained(self, y, sr) -> tuple[np.ndarray, np.ndarray, float]:
        """Basic Pitch: write audio to temp file, run predict, extract probs."""
        import tempfile
        from basic_pitch.inference import predict as bp_predict
        
        t0 = time.perf_counter()
        
        model = self._load_pretrained()
        
        tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_wav.close()
        save_audio(y, sr, tmp_wav.name)
        
        data, estimated_midi, _ = bp_predict(
            tmp_wav.name,
            model_or_model_path=model,
            onset_threshold=0.4, 
            frame_threshold=0.4,
        )
        os.unlink(tmp_wav.name)
        
        onset_p = np.asarray(data["onset"], dtype=np.float32).T   
        frame_p = np.asarray(data["note"], dtype=np.float32).T    
        
        dt = time.perf_counter() - t0
        return onset_p, frame_p, dt

    @staticmethod
    def to_piano_roll(onset_p, frame_p, onset_thresh, frame_thresh):
        """Binarise -> piano roll, using onsets to start notes and frame to sustain."""
        on = (onset_p > onset_thresh).astype(np.float32)
        fr = (frame_p > frame_thresh).astype(np.float32)
        roll = np.maximum(fr, on)
        return roll

    def render_midi(self, roll, fps=FRAME_FPS) -> tuple[str, float]:
        t0 = time.perf_counter()
        import tempfile, os
        tmp = tempfile.NamedTemporaryFile(suffix=".mid", delete=False)
        tmp.close()
        pm = piano_roll_to_midi(roll, fps=fps)
        save_midi(pm, tmp.name)
        dt = time.perf_counter() - t0
        return tmp.name, dt

    def render_sheet(self, midi_path: str) -> tuple[dict, float]:
        """MIDI -> staff and jianpu PNG/PDF via the score renderer."""
        import tempfile
        from ..visualization.score_render import render_score_safe
        t0 = time.perf_counter()
        out_dir = tempfile.mkdtemp(prefix="score_")
        res = render_score_safe(midi_path, out_dir=out_dir, engine=self.score_engine)
        dt = time.perf_counter() - t0
        return res, dt

    def run(self, y, sr, render_sheet: bool = True) -> TranscriptionResult:
        t_total = time.perf_counter()
        y, sr, mel, t_pre = self.preprocess(y, sr)
        if self.backend == "baseline":
            onset_p, frame_p, t_tr = self.transcribe_baseline(mel)
            T = mel.shape[1]
        else:
            onset_p, frame_p, t_tr = self.transcribe_pretrained(y, sr)
            T = onset_p.shape[1]
            if mel.shape[1] != T:
                mel = mel[:, :T] if mel.shape[1] >= T else np.pad(mel, ((0,0),(0,T-mel.shape[1])))
        roll = self.to_piano_roll(onset_p, frame_p,
                                  self.onset_thresh, self.frame_thresh)
        midi_path, t_mid = self.render_midi(roll)
        
        import pretty_midi
        pm = pretty_midi.PrettyMIDI(midi_path)
        n_notes = sum(len(inst.notes) for inst in pm.instruments)
        sheet_res = {"musicxml": None, "staff_pngs": [], "jianpu_pngs": [],
                     "staff_pdf": None, "jianpu_pdf": None,
                     "engine": "none", "ok": False}
        t_sheet = 0.0
        if render_sheet:
            sheet_res, t_sheet = self.render_sheet(midi_path)
        total = time.perf_counter() - t_total
        timings = {"preprocess": t_pre, "transcribe": t_tr,
                   "midi": t_mid, "sheet": t_sheet, "total": total}
        return TranscriptionResult(
            audio=y, sr=sr, mel=mel,
            onset_prob=onset_p, frame_prob=frame_p, piano_roll=roll,
            midi_path=midi_path,
            musicxml_path=sheet_res.get("musicxml"),
            staff_pngs=sheet_res.get("staff_pngs", []),
            jianpu_pngs=sheet_res.get("jianpu_pngs", []),
            staff_pdf=sheet_res.get("staff_pdf"),
            jianpu_pdf=sheet_res.get("jianpu_pdf"),
            render_engine=sheet_res.get("engine", "none"),
            render_ok=sheet_res.get("ok", False),
            n_notes=n_notes, timings=timings,
        )

    def run_from_file(self, path, render_sheet: bool = True) -> TranscriptionResult:
        y, sr = load_audio(path, sr=None)
        return self.run(y, sr, render_sheet)


def build_pipeline(backend: str = "pretrained", **kwargs) -> TranscriptionPipeline:
    return TranscriptionPipeline(backend=backend, **kwargs)