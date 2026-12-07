"""Visualization functions (matplotlib figures).

Each function returns a ``matplotlib.figure.Figure`` so the Streamlit app can
embed it with ``st.pyplot(fig)`` and the report can save PNGs with ``fig.savefig``.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..utils import N_PITCHES, index_to_note
from ..preprocessing import FRAME_FPS

# Chinese-capable + consistent style
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
})
try:
    import matplotlib as mpl
    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def set_style(theme: str = "dark"):
    if theme == "dark":
        plt.rcParams.update({"figure.facecolor": "#1e1e1e",
                             "axes.facecolor": "#1e1e1e",
                             "axes.edgecolor": "#888",
                             "text.color": "#eee",
                             "axes.labelcolor": "#eee",
                             "xtick.color": "#ccc", "ytick.color": "#ccc",
                             "grid.color": "#444"})


def plot_waveform(y, sr, title="Waveform"):
    fig, ax = plt.subplots(figsize=(9, 2.2))
    t = np.arange(len(y)) / sr
    ax.plot(t, y, linewidth=0.5, color="#2e86de")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_spectrogram(y, sr, title="STFT Spectrogram"):
    import librosa
    fig, ax = plt.subplots(figsize=(9, 3))
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    db = librosa.amplitude_to_db(S, ref=np.max)
    img = ax.imshow(db, aspect="auto", origin="lower",
                    extent=[0, len(y)/sr, 0, sr//2], cmap="magma")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig


def plot_mel(mel, title="Log-Mel Spectrogram (model input)"):
    fig, ax = plt.subplots(figsize=(9, 3))
    img = ax.imshow(mel, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xlabel("Frame"); ax.set_ylabel("Mel bin")
    ax.set_title(title)
    fig.colorbar(img, ax=ax)
    fig.tight_layout()
    return fig


def plot_piano_roll_comparison(ref_roll, est_roll, title="Piano roll: GT vs Predicted"):
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True, sharey=True)
    T = min(ref_roll.shape[1], est_roll.shape[1])
    for ax, roll, name in zip(axes, [ref_roll[:, :T], est_roll[:, :T]],
                              ["Ground truth", "Predicted"]):
        ax.imshow(roll, aspect="auto", origin="lower", cmap="gray_r",
                  extent=[0, T/FRAME_FPS, 0, N_PITCHES])
        ax.set_ylabel("Pitch (idx)")
        ax.set_title(f"{name} ({roll.sum()} active frames)")
    axes[-1].set_xlabel("Time (s)")
    # y ticks at note names
    yt = [0, 22, 44, 66, 87]
    axes[0].set_yticks(yt)
    axes[0].set_yticklabels([index_to_note(i) for i in yt])
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_onset_heatmap(onset_prob, title="Onset activation probabilities"):
    fig, ax = plt.subplots(figsize=(9, 3))
    img = ax.imshow(onset_prob, aspect="auto", origin="lower", cmap="inferno",
                    vmin=0, vmax=1)
    ax.set_xlabel("Frame"); ax.set_ylabel("Pitch (idx)")
    ax.set_title(title)
    fig.colorbar(img, ax=ax, label="onset prob")
    fig.tight_layout()
    return fig


def plot_training_curves(history_json, title="Training curves"):
    with open(history_json) as f:
        h = json.load(f)
    fig, ax = plt.subplots(figsize=(7, 4))
    ep = range(1, len(h["train_loss"]) + 1)
    ax.plot(ep, h["train_loss"], "o-", label="train loss", color="#2e86de")
    ax.plot(ep, h["val_loss"], "s-", label="val loss", color="#e74c3c")
    ax.set_xlabel("Epoch"); ax.set_ylabel("BCE loss")
    ax.set_title(title); ax.legend()
    fig.tight_layout()
    return fig


def plot_latency_breakdown(timings: dict, title="Per-stage latency"):
    stages = ["preprocess", "transcribe", "midi", "sheet"]
    vals = [timings.get(s, 0) for s in stages]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(stages, vals, color=["#2e86de", "#e67e22", "#27ae60", "#9b59b6"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v, f"{v:.2f}s",
                ha="center", va="bottom")
    ax.set_ylabel("Seconds"); ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_model_comparison(baseline_csv=None, pretrained_csv=None,
                          title="Baseline vs Pretrained"):
    def _load(path):
        if not path or not Path(path).exists():
            return None
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None
        return {
            "note_f1": np.mean([float(r["note_f1"]) for r in rows]),
            "frame_f1": np.mean([float(r["frame_f1"]) for r in rows]),
            "latency": np.mean([float(r["latency_total"]) for r in rows]),
        }
    base, pre = _load(baseline_csv), _load(pretrained_csv)
    labels = ["Note F1", "Frame F1"]
    x = np.arange(len(labels)); w = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    if base:
        ax.bar(x - w/2, [base["note_f1"], base["frame_f1"]], w,
               label=f"Baseline (t={base['latency']:.2f}s)", color="#e67e22")
    if pre:
        ax.bar(x + w/2, [pre["note_f1"], pre["frame_f1"]], w,
               label=f"Pretrained (t={pre['latency']:.2f}s)", color="#2e86de")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1); ax.set_ylabel("Score")
    ax.set_title(title); ax.legend()
    fig.tight_layout()
    return fig


def plot_dataset_eda(segments_csv, title="Dataset EDA"):
    """Duration + note-count distribution from the prepared segments."""
    import pretty_midi
    from ..utils import load_pretty_midi
    durations, note_counts, pitches = [], [], []
    with open(segments_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            durations.append(float(r["duration"]))
            pm = load_pretty_midi(r["midi"])
            n = sum(len(i.notes) for i in pm.instruments)
            note_counts.append(n)
            for inst in pm.instruments:
                for note in inst.notes:
                    pitches.append(note.pitch)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    axes[0].hist(durations, bins=15, color="#2e86de")
    axes[0].set_title("Segment duration (s)"); axes[0].set_xlabel("seconds")
    axes[1].hist(note_counts, bins=15, color="#27ae60")
    axes[1].set_title("Notes per segment"); axes[1].set_xlabel("# notes")
    if pitches:
        axes[2].hist(pitches, bins=range(21, 109), color="#e74c3c")
        axes[2].set_title("Pitch distribution"); axes[2].set_xlabel("MIDI note")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
