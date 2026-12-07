"""Lightweight CNN for automatic music transcription.

Input  : log-mel spectrogram  (B, 1, N_MELS=229, T)
Output : two heads, each (B, 88, T)
   - onset_logits : probability a note begins at this frame
   - frame_logits : probability a note is sounding at this frame

Architecture: stacked Conv2d + BatchNorm + ReLU (frequency-pooling in later
layers), then a 1x1 conv per head projecting to 88 pitches.  Deliberately
small so it trains on CPU within minutes on a handful of segments - this is
the *from-scratch trained baseline* that demonstrates real model training.
The pretrained Basic Pitch model is used separately for the live app demo.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..preprocessing import N_MELS
from ..utils import N_PITCHES  # 88


@dataclass
class MODEL_CONFIG:
    n_mels: int = N_MELS
    n_pitches: int = N_PITCHES
    channels: tuple = (32, 64, 96, 128)
    dropout: float = 0.2


class ConvBNR(nn.Sequential):
    """Conv2d -> BatchNorm -> ReLU -> (optional Dropout)."""
    def __init__(self, cin, cout, k=3, p=1, dropout=0.0):
        layers = [
            nn.Conv2d(cin, cout, kernel_size=k, padding=p),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        super().__init__(*layers)


class TranscriptionCNN(nn.Module):
    """Onset + frame transcription CNN."""

    def __init__(self, cfg: MODEL_CONFIG = None):
        super().__init__()
        cfg = cfg or MODEL_CONFIG()
        ch = cfg.channels

        self.encoder = nn.Sequential(
            ConvBNR(1, ch[0], dropout=cfg.dropout),
            ConvBNR(ch[0], ch[0], dropout=cfg.dropout),
            nn.MaxPool2d(kernel_size=(2, 1)),          # freq /2
            ConvBNR(ch[0], ch[1], dropout=cfg.dropout),
            ConvBNR(ch[1], ch[1], dropout=cfg.dropout),
            nn.MaxPool2d(kernel_size=(2, 1)),          # freq /4
            ConvBNR(ch[1], ch[2], dropout=cfg.dropout),
            ConvBNR(ch[2], ch[2], dropout=cfg.dropout),
            nn.MaxPool2d(kernel_size=(2, 1)),          # freq /8
            ConvBNR(ch[2], ch[3], dropout=cfg.dropout),
        )

        # after 3x freq-pooling, mel dim = 229 -> ~29; flatten conv to 88
        # use 1x1 conv heads so the model is fully convolutional in time
        self.onset_head = nn.Conv2d(ch[3], cfg.n_pitches, kernel_size=1)
        self.frame_head = nn.Conv2d(ch[3], cfg.n_pitches, kernel_size=1)

        # learnable pitch-prior bias (helps sparse onsets)
        self.frame_bias = nn.Parameter(torch.zeros(cfg.n_pitches))
        self.onset_bias = nn.Parameter(torch.zeros(cfg.n_pitches))

    def forward(self, mel):
        """
        mel : (B, 1, N_MELS, T)
        returns onset_logits (B, 88, T), frame_logits (B, 88, T)
        """
        if mel.ndim == 3:
            mel = mel.unsqueeze(1)            # (B, T, M) -> (B, 1, M, T)? guard
        x = self.encoder(mel)                 # (B, C, M', T)  M'~28 after freq pooling
        # Collapse the remaining frequency dimension so each head outputs
        # (B, 88, T) — one logit per pitch per time frame.
        x = x.mean(dim=2, keepdim=True)      # (B, C, 1, T)
        onset = self.onset_head(x).squeeze(2) + self.onset_bias.view(1, -1, 1)
        frame = self.frame_head(x).squeeze(2) + self.frame_bias.view(1, -1, 1)
        return onset, frame

    @torch.no_grad()
    def predict(self, mel):
        """Return sigmoid probabilities (onset, frame), each (88, T)."""
        self.eval()
        if mel.ndim == 2:
            mel = mel.unsqueeze(0).unsqueeze(0)   # (1,1,M,T)
        onset, frame = self.forward(mel)
        return torch.sigmoid(onset)[0], torch.sigmoid(frame)[0]


def model_param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
