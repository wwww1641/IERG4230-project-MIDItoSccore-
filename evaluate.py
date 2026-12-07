"""Evaluation: note-level & frame-level transcription metrics.

Note-level  (mir_eval.transcription): precision / recall / F-measure with an
            onset tolerance window (default 50 ms) and optional offset.
Frame-level : per-frame binary accuracy / precision / recall / F1 on the
            88-dim piano roll.
Latency     : per-stage timing breakdown, aggregated.

Run:
    python -m source_code.evaluation.evaluate \
        --segments data/segments/segments.csv \
        --backend pretrained --out results/eval_pretrained.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..utils import load_pretty_midi, midi_to_piano_roll, N_PITCHES
from ..preprocessing import FRAME_FPS


def _midi_to_note_arrays(midi_path, fps=FRAME_FPS):
    """Return (pitches, intervals) for mir_eval from a MIDI file.

    pitches : array of MIDI note numbers
    intervals : (N,2) array of [start, end] seconds
    """
    pm = load_pretty_midi(midi_path)
    pitches, intervals = [], []
    for inst in pm.instruments:
        for note in inst.notes:
            pitches.append(note.pitch)
            intervals.append([note.start, note.end])
    return np.array(pitches), np.array(intervals).reshape(-1, 2)


def note_level_metrics(ref_midi, est_midi, onset_tolerance=0.05,
                       offset_ratio=0.2):
    """Note-level P/R/F1 via mir_eval."""
    from mir_eval import transcription
    ref_p, ref_i = _midi_to_note_arrays(ref_midi)
    est_p, est_i = _midi_to_note_arrays(est_midi)
    if len(ref_p) == 0 or len(est_p) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "n_ref": len(ref_p), "n_est": len(est_p),
                "onset_tolerance": onset_tolerance}
    P, R, F, _ = transcription.precision_recall_f1_overlap(
        ref_i, ref_p, est_i, est_p,
        onset_tolerance=onset_tolerance, offset_ratio=offset_ratio,
    )
    return {"precision": float(P), "recall": float(R), "f1": float(F),
            "n_ref": int(len(ref_p)), "n_est": int(len(est_p)),
            "onset_tolerance": onset_tolerance}


def frame_level_metrics(ref_roll, est_roll):
    """Binary frame metrics on the piano roll (flattened)."""
    ref = (ref_roll > 0).astype(np.int32).ravel()
    est = (est_roll > 0).astype(np.int32).ravel()
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    tp = int(np.sum((ref == 1) & (est == 1)))
    fp = int(np.sum((ref == 0) & (est == 1)))
    fn = int(np.sum((ref == 1) & (est == 0)))
    tn = int(np.sum((ref == 0) & (est == 0)))
    acc = (tp + tn) / max(n, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"accuracy": float(acc), "precision": float(prec),
            "recall": float(rec), "f1": float(f1),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def evaluate_pipeline(pipeline, segments_csv: str,
                      out_csv: str | None = None) -> List[Dict]:
    """Run ``pipeline`` on each eval segment and compute metrics vs GT MIDI."""
    from ..training.pipeline import TranscriptionPipeline  # noqa (type hint)
    rows = []
    with open(segments_csv, encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    eval_items = [r for r in items if r["split"] == "validation"] or items
    for r in eval_items:
        wav, midi = r["wav"], r["midi"]
        try:
            res = pipeline.run_from_file(wav, render_sheet=False)
        except Exception as e:
            print(f"[eval] failed {r['id']}: {e}")
            continue
        note_m = note_level_metrics(midi, res.midi_path)
        # frame metrics at the same fps
        est_roll = res.piano_roll
        ref_roll = midi_to_piano_roll(midi, fps=FRAME_FPS, velocity=False)
        T = min(ref_roll.shape[1], est_roll.shape[1])
        frame_m = frame_level_metrics(ref_roll[:, :T], est_roll[:, :T])
        row = {
            "id": r["id"], "backend": pipeline.backend,
            "n_notes_ref": note_m["n_ref"], "n_notes_est": note_m["n_est"],
            "note_precision": note_m["precision"],
            "note_recall": note_m["recall"], "note_f1": note_m["f1"],
            "frame_accuracy": frame_m["accuracy"],
            "frame_precision": frame_m["precision"],
            "frame_recall": frame_m["recall"], "frame_f1": frame_m["f1"],
            "latency_preprocess": res.timings.get("preprocess", 0),
            "latency_transcribe": res.timings.get("transcribe", 0),
            "latency_midi": res.timings.get("midi", 0),
            "latency_total": res.timings.get("total", 0),
        }
        rows.append(row)
        print(f"[eval] {r['id']:>24s} backend={pipeline.backend:9s} "
              f"noteF1={row['note_f1']:.3f} frameF1={row['frame_f1']:.3f} "
              f"t={row['latency_total']:.2f}s")
    if out_csv and rows:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[eval] wrote {len(rows)} rows -> {out_csv}")
    return rows


def summarize(rows: List[Dict]) -> Dict:
    """Aggregate mean metrics over per-segment rows."""
    if not rows:
        return {}
    keys = ["note_precision", "note_recall", "note_f1",
            "frame_accuracy", "frame_precision", "frame_recall", "frame_f1",
            "latency_total"]
    out = {f"mean_{k}": float(np.mean([r[k] for r in rows])) for k in keys}
    out["n_samples"] = len(rows)
    out["backend"] = rows[0].get("backend", "?")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--segments", required=True)
    p.add_argument("--backend", choices=["baseline", "pretrained"], default="pretrained")
    p.add_argument("--ckpt", default=None, help="baseline checkpoint path")
    p.add_argument("--onset-thresh", type=float, default=0.4)
    p.add_argument("--frame-thresh", type=float, default=0.4)
    p.add_argument("--out", default="results/eval.csv")
    args = p.parse_args()
    from ..training.pipeline import build_pipeline
    pipe = build_pipeline(backend=args.backend,
                          baseline_ckpt=args.ckpt if args.backend == "baseline" else None,
                          onset_thresh=args.onset_thresh,
                          frame_thresh=args.frame_thresh)
    rows = evaluate_pipeline(pipe, args.segments, args.out)
    print("[eval] summary:", summarize(rows))
