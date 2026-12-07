"""Train the from-scratch CNN transcription baseline.

Run:
    python -m source_code.training.train \
        --segments data/segments/segments.csv \
        --output models/amt-cnn-baseline \
        --epochs 10 --batch-size 8 --lr 1e-3

Outputs:
    models/amt-cnn-baseline/model.pt
    models/amt-cnn-baseline/history.json   (per-epoch train/val loss)
    models/amt-cnn-baseline/config.json
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from ..preprocessing import build_training_sample, N_MELS
from .model import TranscriptionCNN, MODEL_CONFIG, model_param_count


class AMTDataset(Dataset):
    """Loads (mel, frame, onset) samples on the fly from wav+midi pairs."""

    def __init__(self, segments_csv: str, split: str | None = None,
                 seg_sec: float = 8.0, max_items: int | None = None):
        self.items = []
        with open(segments_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if split and row["split"] != split:
                    continue
                self.items.append((row["wav"], row["midi"]))
        if max_items:
            self.items = self.items[:max_items]
        self.seg_sec = seg_sec

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        wav, midi = self.items[idx]
        mel, frame_t, onset_t = build_training_sample(wav, midi, self.seg_sec)
        return (
            torch.from_numpy(mel),           # (M, T)
            torch.from_numpy(frame_t),       # (88, T)
            torch.from_numpy(onset_t),       # (88, T)
        )


def collate(batch):
    """Stack a variable-T batch by truncating to the min time length."""
    mels, frames, onsets = zip(*batch)
    T = min(m.shape[-1] for m in mels)
    mel = torch.stack([m[:, :T] for m in mels]).unsqueeze(1)   # (B,1,M,T)
    fr = torch.stack([f[:, :T] for f in frames])               # (B,88,T)
    on = torch.stack([o[:, :T] for o in onsets])               # (B,88,T)
    return mel, fr, on


def train_one_epoch(model, loader, opt, device, bce, seg_weight=1.0):
    model.train()
    total, n = 0.0, 0
    for mel, fr, on in tqdm(loader, desc="train", leave=False):
        mel, fr, on = mel.to(device), fr.to(device), on.to(device)
        opt.zero_grad()
        onset_logit, frame_logit = model(mel)
        loss = bce(onset_logit, on) + seg_weight * bce(frame_logit, fr)
        loss.backward()
        opt.step()
        total += loss.item() * mel.size(0)
        n += mel.size(0)
    return total / max(n, 1)


@torch.no_grad()
def validate(model, loader, device, bce, seg_weight=1.0):
    model.eval()
    total, n = 0.0, 0
    for mel, fr, on in tqdm(loader, desc="val", leave=False):
        mel, fr, on = mel.to(device), fr.to(device), on.to(device)
        onset_logit, frame_logit = model(mel)
        loss = bce(onset_logit, on) + seg_weight * bce(frame_logit, fr)
        total += loss.item() * mel.size(0)
        n += mel.size(0)
    return total / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--segments", required=True)
    p.add_argument("--output", default="models/amt-cnn-baseline")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seg-sec", type=float, default=8.0)
    p.add_argument("--frame-weight", type=float, default=0.5)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = AMTDataset(args.segments, split="train", seg_sec=args.seg_sec,
                          max_items=args.max_train)
    val_ds = AMTDataset(args.segments, split="validation", seg_sec=args.seg_sec)
    if len(val_ds) == 0:                      # fall back: hold out some train
        n_hold = max(1, len(train_ds) // 5)
        val_ds.items = train_ds.items[-n_hold:]
        train_ds.items = train_ds.items[:-n_hold]
    print(f"[train] train={len(train_ds)} val={len(val_ds)} device={device}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=0)

    model = TranscriptionCNN().to(device)
    print(f"[train] model params: {model_param_count(model):,}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()

    history = {"train_loss": [], "val_loss": [], "epoch_time": []}
    best_val = float("inf")
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, opt, device, bce,
                             args.frame_weight)
        va = validate(model, val_loader, device, bce, args.frame_weight)
        dt = time.time() - t0
        history["train_loss"].append(tr)
        history["val_loss"].append(va)
        history["epoch_time"].append(dt)
        print(f"[train] epoch {ep:02d}/{args.epochs}  "
              f"train_loss={tr:.4f}  val_loss={va:.4f}  ({dt:.1f}s)")
        if va < best_val:
            best_val = va
            torch.save(model.state_dict(), out / "model.pt")

    # always keep the final model too
    torch.save(model.state_dict(), out / "model_final.pt")
    with open(out / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out / "config.json", "w") as f:
        json.dump({"model": "TranscriptionCNN",
                   "params": model_param_count(model),
                   "epochs": args.epochs, "lr": args.lr,
                   "batch_size": args.batch_size,
                   "frame_weight": args.frame_weight,
                   "seg_sec": args.seg_sec}, f, indent=2)
    print(f"[train] done. best_val={best_val:.4f}  saved -> {out}")


if __name__ == "__main__":
    main()
