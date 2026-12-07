"""Data collection for Automatic Music Transcription.

Strategy (reproducible + lightweight, no 120 GB download)
---------------------------------------------------------
1. Download the MAESTRO v3.0.0 **metadata JSON** (~100 KB) which lists every
   piece with its split, duration and individual MIDI file path.
2. Pick the N shortest pieces from the train / validation splits.
3. Download each MIDI file directly from the public GCS bucket (tens of KB
   each).  These are REAL MAESTRO MIDI scores (CC BY-NC-SA 4.0).
4. Synthesise matching audio from each MIDI with the dependency-free
   additive synthesizer (utils.midi_utils).  Because the audio is rendered
   FROM the MIDI, the MIDI is the exact ground-truth transcription - ideal
   for supervised training and evaluation.
5. Slice each (audio, midi) pair into fixed-length training segments and
   write a manifest CSV used by training / evaluation / visualization.

If no internet is available, ``generate_fallback_pieces`` creates a handful
of deterministic MIDI pieces so the whole pipeline still runs end-to-end.

NOTE: synthesised audio is cleaner than real piano recordings; ASR-style
optimism is discussed in the report (Challenges).  The pretrained model
(basic-pitch) is additionally evaluated on real recordings.

Run:  python -m source_code.data_collection.download_data --n-pieces 8
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import requests
from tqdm import tqdm

from ..utils import (
    load_pretty_midi, synthesize_audio_from_midi, midi_to_piano_roll,
    save_audio, save_midi, TARGET_SR,
)

MAESTRO_META_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/"
    "maestro-v3.0.0.json"
)
MAESTRO_BASE = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/"
)
# All MIDI files are bundled in this single zip (~58 MB); individual file URLs
# are not served by the bucket, so we download the archive once and extract.
MAESTRO_MIDI_ZIP = MAESTRO_BASE + "maestro-v3.0.0-midi.zip"

SEGMENT_SEC = 8.0          # training chunk length
SEGMENT_HOP_SEC = 4.0      # overlap hop
DEFAULT_N_PIECES = 8


def download_maestro_subset(out_dir: str | Path = "data/maestro",
                            n_train: int = 6, n_val: int = 2,
                            seed: int = 42) -> Dict:
    """Download short MAESTRO MIDI pieces (train+val) into ``out_dir``."""
    out_dir = Path(out_dir)
    midi_dir = out_dir / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)

    print(f"[data] fetching MAESTRO metadata ...")
    resp = requests.get(MAESTRO_META_URL, timeout=60)
    resp.raise_for_status()
    meta = resp.json()

    # MAESTRO v3.0.0 metadata is columnar: {field: {"0": v0, "1": v1, ...}, ...}
    # Transpose into a list of row dicts so we can iterate pieces directly.
    if isinstance(meta, dict) and all(isinstance(v, dict) for v in meta.values()):
        n_rows = len(next(iter(meta.values())))
        meta = [{col: meta[col][str(i)] for col in meta} for i in range(n_rows)]

    rng = random.Random(seed)
    by_split: Dict[str, list] = {"train": [], "validation": [], "test": []}
    for item in meta:
        split = item.get("split")
        if split in by_split and item.get("midi_filename"):
            by_split[split].append(item)

    picked: Dict[str, list] = {}
    for split, n in (("train", n_train), ("validation", n_val)):
        # shortest pieces first -> faster synth + train
        items = sorted(by_split[split], key=lambda x: x.get("duration", 1e9))
        # take a random subset among the 30 shortest to add variety
        pool = items[:30]
        rng.shuffle(pool)
        picked[split] = pool[:n]

    # Collect the set of MIDI filenames we actually need.
    wanted = {it["midi_filename"] for items in picked.values() for it in items}

    # Download the single MIDI archive (~58 MB) once and extract only the
    # wanted files.  Individual file URLs are not served by the bucket.
    zip_path = out_dir / "maestro-v3.0.0-midi.zip"
    need_dl = True
    if zip_path.exists() and zip_path.stat().st_size > 1_000_000:
        need_dl = False
        print(f"[data] reusing cached MIDI archive: {zip_path.name}")
    if need_dl:
        print(f"[data] downloading MIDI archive (~58 MB) ...")
        r = requests.get(MAESTRO_MIDI_ZIP, timeout=300, stream=True)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        print(f"[data] archive saved ({zip_path.stat().st_size // 1_000_000} MB)")

    import zipfile
    zf = zipfile.ZipFile(zip_path)
    # Map basename -> archive member name for robust matching.
    members = {}
    for name in zf.namelist():
        if name.endswith(".midi") or name.endswith(".mid"):
            members[Path(name).name] = name

    manifest_rows = []
    for split, items in picked.items():
        for it in items:
            fname = Path(it["midi_filename"]).name
            member = members.get(fname)
            if member is None:
                print(f"  [warn] {fname} not found in archive; skipped")
                continue
            local = midi_dir / fname
            try:
                local.write_bytes(zf.read(member))
            except Exception as e:
                print(f"  [warn] extract failed {fname}: {e}")
                continue
            manifest_rows.append({
                "split": split,
                "midi_path": str(local),
                "composer": it.get("canonical_composer", ""),
                "title": it.get("canonical_title", ""),
                "duration": it.get("duration", 0.0),
            })

    manifest = out_dir / "pieces.csv"
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "midi_path", "composer",
                                          "title", "duration"])
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"[data] downloaded {len(manifest_rows)} MAESTRO MIDI pieces -> {midi_dir}")
    return {"manifest": str(manifest), "midi_dir": str(midi_dir),
            "n_pieces": len(manifest_rows)}


def synthesize_segment_audio(pieces_csv: str | Path,
                             out_dir: str | Path = "data/segments",
                             sr: int = TARGET_SR) -> Dict:
    """Synthesise audio for each piece and slice into segments.

    Writes, per segment: <id>.wav and <id>.mid (a cropped MIDI).
    Also writes ``segments.csv`` (id, split, wav, midi, start, duration).
    """
    import pretty_midi
    out_dir = Path(out_dir)
    wav_dir = out_dir / "wav"
    mid_dir = out_dir / "midi"
    wav_dir.mkdir(parents=True, exist_ok=True)
    mid_dir.mkdir(parents=True, exist_ok=True)

    seg_len = SEGMENT_SEC
    hop = SEGMENT_HOP_SEC

    rows = []
    with open(pieces_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            midi_path = row["midi_path"]
            split = row["split"]
            try:
                audio, sr_out = synthesize_audio_from_midi(midi_path, sr=sr)
            except Exception as e:
                print(f"  [warn] synth failed {midi_path}: {e}")
                continue
            pm = load_pretty_midi(midi_path)
            total = len(audio) / sr
            n_segs = max(1, int((total - seg_len) / hop) + 1) if total > seg_len else 1
            for k in range(n_segs):
                t0 = k * hop
                t1 = min(t0 + seg_len, total)
                if t1 - t0 < 1.0:
                    break
                s0 = int(t0 * sr)
                s1 = int(t1 * sr)
                seg_audio = audio[s0:s1]
                if len(seg_audio) < int(0.5 * sr):
                    continue
                seg_id = f"{Path(midi_path).stem}_seg{k:03d}"
                wav_path = wav_dir / f"{seg_id}.wav"
                mid_path = mid_dir / f"{seg_id}.mid"
                save_audio(seg_audio, sr, wav_path)
                # crop MIDI to [t0, t1]
                seg_pm = pretty_midi.PrettyMIDI()
                for inst in pm.instruments:
                    new_inst = pretty_midi.Instrument(program=inst.program)
                    for note in inst.notes:
                        if note.start >= t0 and note.start < t1:
                            new_inst.notes.append(pretty_midi.Note(
                                velocity=note.velocity, pitch=note.pitch,
                                start=note.start - t0,
                                end=min(note.end, t1) - t0))
                    seg_pm.instruments.append(new_inst)
                save_midi(seg_pm, mid_path)
                rows.append({
                    "id": seg_id, "split": split,
                    "wav": str(wav_path), "midi": str(mid_path),
                    "start": t0, "duration": t1 - t0,
                })
    manifest = out_dir / "segments.csv"
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "split", "wav", "midi",
                                          "start", "duration"])
        w.writeheader()
        w.writerows(rows)
    print(f"[data] produced {len(rows)} segments -> {out_dir}")
    return {"manifest": str(manifest), "n_segments": len(rows),
            "wav_dir": str(wav_dir), "midi_dir": str(mid_dir)}


def build_segment_manifest(segments_csv: str | Path) -> List[Dict]:
    """Read segments.csv into a list of dicts."""
    with open(segments_csv, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_fallback_pieces(out_dir: str | Path = "data/fallback",
                             n_pieces: int = 5, seed: int = 7) -> Dict:
    """Create deterministic MIDI pieces (offline fallback)."""
    from ..utils.midi_utils import make_test_midi
    out_dir = Path(out_dir)
    mid_dir = out_dir / "midi"
    mid_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    # scale-ish pitch pools
    scales = {
        "C_major": [60, 62, 64, 65, 67, 69, 71, 72],
        "G_major": [67, 69, 71, 72, 74, 76, 78, 79],
        "pentatonic": [60, 62, 64, 67, 69, 72, 74, 76],
    }
    rows = []
    for i in range(n_pieces):
        scale = list(scales.values())[i % len(scales)]
        t = 0.0
        notes = []
        for _ in range(rng.randint(24, 40)):
            p = rng.choice(scale) + rng.choice([0, 12, -12])
            dur = rng.choice([0.25, 0.5, 0.5, 1.0])
            vel = rng.randint(60, 100)
            notes.append((p, t, t + dur, vel))
            # occasional chord
            if rng.random() < 0.2:
                p2 = min(p + rng.choice([3, 4, 7]), PITCH_MAX_FALLBACK)
                notes.append((p2, t, t + dur, vel - 10))
            t += dur
        mid_path = mid_dir / f"fallback_{i:02d}.mid"
        make_test_midi(notes, mid_path)
        rows.append({"split": "train" if i < n_pieces - 1 else "validation",
                     "midi_path": str(mid_path), "composer": "synthetic",
                     "title": f"fallback_{i:02d}", "duration": t})
    manifest = out_dir / "pieces.csv"
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "midi_path", "composer",
                                          "title", "duration"])
        w.writeheader()
        w.writerows(rows)
    print(f"[data] generated {n_pieces} fallback MIDI pieces -> {mid_dir}")
    return {"manifest": str(manifest), "midi_dir": str(mid_dir),
            "n_pieces": n_pieces}

PITCH_MAX_FALLBACK = 96


def prepare_dataset(out_root: str = "data", n_pieces: int = DEFAULT_N_PIECES,
                    use_fallback: bool = False) -> Dict:
    """End-to-end: download MAESTRO subset -> synthesise -> segment."""
    out_root = Path(out_root)
    if use_fallback:
        info = generate_fallback_pieces(out_root / "fallback", n_pieces=n_pieces)
        pieces_csv = info["manifest"]
    else:
        try:
            info = download_maestro_subset(out_root / "maestro",
                                           n_train=max(1, n_pieces - 2),
                                           n_val=min(2, n_pieces))
            pieces_csv = info["manifest"]
            if info["n_pieces"] == 0:
                raise RuntimeError("no pieces downloaded")
        except Exception as e:
            print(f"[data] MAESTRO download failed ({e}); using fallback pieces.")
            info = generate_fallback_pieces(out_root / "fallback", n_pieces=n_pieces)
            pieces_csv = info["manifest"]
    seg = synthesize_segment_audio(pieces_csv, out_root / "segments")
    return {"pieces": pieces_csv, "segments": seg["manifest"],
            "n_segments": seg["n_segments"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prepare the AMT dataset")
    p.add_argument("--n-pieces", type=int, default=DEFAULT_N_PIECES)
    p.add_argument("--out", default="data")
    p.add_argument("--fallback", action="store_true",
                   help="skip MAESTRO download, use synthetic pieces")
    args = p.parse_args()
    prepare_dataset(args.out, args.n_pieces, args.fallback)
