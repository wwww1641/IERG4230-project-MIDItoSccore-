# -*- coding: utf-8 -*-
"""midi2score — convert a MIDI file into 五线谱 (staff) and 简谱 (jianpu),
exporting both PNG and PDF, with lyrics aligned to notes.

Usage examples
--------------
    python midi2score.py all song.mid -o out/ -n MySong
    python midi2score.py staff song.mid -o out/ --lyrics-file lyrics.txt
    python midi2score.py jianpu song.mid -o out/
    python midi2score.py parse song.mid
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

# Ensure local scripts are importable when invoked from anywhere
sys.path.insert(0, str(Path(__file__).parent))

from music21 import converter, tempo, meter, key, note as m21note

import jianpu_render
import staff_render


# ----------------------------------------------------------------------------
# MIDI analysis
# ----------------------------------------------------------------------------

def pick_melody_part(score):
    """Pick the part with the most notes (and that contains any lyrics if possible)."""
    parts = list(score.parts)
    if not parts:
        return None
    def note_count(p):
        return sum(1 for n in p.recurse().notes if isinstance(n, m21note.Note))
    def has_lyrics(p):
        return any(n.lyric for n in p.recurse().notes if isinstance(n, m21note.Note))
    lyric_parts = [p for p in parts if has_lyrics(p)]
    if lyric_parts:
        return max(lyric_parts, key=note_count)
    return max(parts, key=note_count)


def analyze(midi_path: str) -> dict:
    score = converter.parse(midi_path)
    parts_info = []
    for p in score.parts:
        notes = [n for n in p.recurse().notes if isinstance(n, m21note.Note)]
        rests = [n for n in p.recurse().notes if isinstance(n, m21note.Rest)]
        lyrics = [n.lyric for n in notes if n.lyric]
        ks = p.keySignature
        ts = p.getTimeSignatures()[0] if p.getTimeSignatures() else None
        parts_info.append({
            "part_name": p.partName or "",
            "notes": len(notes),
            "rests": len(rests),
            "lyrics": len(lyrics),
            "key": str(ks) if ks else None,
            "time_signature": str(ts) if ts else None,
        })
    melody = pick_melody_part(score)
    melody_idx = list(score.parts).index(melody) if melody else None
    return {
        "path": os.path.abspath(midi_path),
        "parts": parts_info,
        "melody_part_index": melody_idx,
        "total_notes": sum(p["notes"] for p in parts_info),
        "total_lyric_syllables": sum(p["lyrics"] for p in parts_info),
    }


# ----------------------------------------------------------------------------
# Key / Time / Tempo extraction
# ----------------------------------------------------------------------------

def header_from_part(part, *, title: str | None, key_override: str | None) -> dict:
    ks = part.keySignature
    if key_override:
        try:
            ks = key.Key(key_override)
        except Exception:
            pass
    if ks is None:
        # fall back to music21 analysis (no corpus needed for simple cases)
        try:
            ks = part.analyze("key")
        except Exception:
            ks = key.Key("C")
    ts_list = part.getTimeSignatures()
    ts = ts_list[0] if ts_list else meter.TimeSignature("4/4")
    tempo_marks = list(part.recurse().getElementsByClass(tempo.MetronomeMark))
    if tempo_marks:
        tempo_text = f"\u2669={int(round(tempo_marks[0].number))}"
    else:
        tempo_text = ""
    tonic_name = ks.tonic.name
    mode = "minor" if ks.mode == "minor" else "major"
    # "1=C" style label
    if mode == "minor":
        key_label = f"1={tonic_name}  (minor)"
    else:
        key_label = f"1={tonic_name}"
    return {
        "title": title or Path(part.partName or "Score").stem if hasattr(part, "partName") else (title or "Score"),
        "key": key_label,
        "tonic_ps": ks.tonic.ps,
        "mode": mode,
        "time_sig": ts.ratioString,
        "tempo": tempo_text,
    }


# ----------------------------------------------------------------------------
# Token building for jianpu
# ----------------------------------------------------------------------------

def part_to_tokens(part, header: dict, lyrics_text: str | None = None) -> list[jianpu_render.Token]:
    """Convert a music21 Part to a list of jianpu_render.Token.

    lyrics_text: optional raw lyric string. If supplied and the MIDI carries no
    embedded lyrics, syllables are distributed one-per-note in order.
    """
    try:
        flat = list(part.flatten().notesAndRests)
    except AttributeError:  # music21 < 9
        flat = list(part.flat.notesAndRests)
    notes_only = [n for n in flat if isinstance(n, m21note.Note)]
    if lyrics_text and not any(n.lyric for n in notes_only):
        # Distribute external lyrics
        syllables = _split_syllables(lyrics_text)
        # One syllable per note (skip rests in assignment)
        i = 0
        for n in flat:
            if isinstance(n, m21note.Note) and i < len(syllables):
                n.lyric = syllables[i]
                i += 1
        # Track melisma as: extra notes without assigned lyric after the last lyric
        # — here we simply assign one syllable per note so melisma_continuation stays False.

    # Detect melisma: a lyric-bearing note followed by non-lyric notes before next lyric
    tokens: list[jianpu_render.Token] = []
    last_lyric_note_idx = -1
    note_positions = [i for i, n in enumerate(flat) if isinstance(n, m21note.Note)]
    next_lyric_idx = -1
    for idx, n in enumerate(flat):
        if isinstance(n, m21note.Rest):
            tok = jianpu_render.Token(kind="rest", duration_beats=jianpu_render.quantize_beats(float(n.quarterLength)))
            tokens.append(tok)
            continue
        degree, acc = jianpu_render.pitch_to_jianpu(n.pitch.ps, header["tonic_ps"], header["mode"])
        oct_diff = jianpu_render.scale_octave_diff(n.pitch.ps, header["tonic_ps"])
        tok = jianpu_render.Token(
            kind="note",
            degree=degree,
            accidental=acc,
            octave_dots=oct_diff,
            duration_beats=jianpu_render.quantize_beats(float(n.quarterLength)) or 0.25,
            lyric=n.lyric or "",
        )
        tokens.append(tok)

    # Mark melisma: note i that has a lyric, followed by notes without lyric until next-lyric note
    for i, t in enumerate(tokens):
        if t.kind == "rest":
            continue
        if t.lyric:
            last_lyric_note_idx = i
            continue
        if last_lyric_note_idx >= 0:
            # check if there's another note with lyric later — if not, this is melisma tail
            later_lyric = any(
                tok.kind == "note" and tok.lyric for tok in tokens[i + 1:]
            )
            if later_lyric:
                t.melisma_continuation = True
    return tokens


def _split_syllables(text: str) -> list[str]:
    """Split a lyric string into per-note syllables. Chinese = per character; Latin
    splits on whitespace and hyphens; underscores are melisma markers (one underscore
    per held note after the syllable)."""
    out: list[str] = []
    for word in re.split(r"\s+", text.strip()):
        if not word:
            continue
        for piece in word.split("-"):
            if not piece:
                continue
            # Strip underscores but count them as held notes
            stripped = piece.replace("_", "")
            if stripped:
                out.append(stripped)
    return out


# ----------------------------------------------------------------------------
# MusicXML export with lyrics
# ----------------------------------------------------------------------------

def export_musicxml(score, out_path: str) -> None:
    score.write("musicxml", fp=out_path)


# ----------------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------------

def cmd_parse(args):
    info = analyze(args.input)
    print(json.dumps(info, ensure_ascii=False, indent=2))


def _prepare_score(args, melody_only: bool = True):
    score = converter.parse(args.input)
    if melody_only:
        melody = pick_melody_part(score)
        if melody is None:
            raise SystemExit("No melody part found in MIDI.")
        # Build a single-part score for clean engraving
        from music21 import stream as m21stream
        new_score = m21stream.Score()
        new_score.append(melody)
        score = new_score
    return score


def cmd_staff(args):
    score = _prepare_score(args)
    melody = score.parts[0]
    header = header_from_part(melody, title=args.title, key_override=args.key)
    # Apply title override to MusicXML metadata so verovio renders the right title
    if header["title"]:
        from music21 import metadata as m21meta
        md = score.metadata or m21meta.Metadata()
        md.title = header["title"]
        score.metadata = md
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = os.path.join(tmp, "score.musicxml")
        export_musicxml(score, xml_path)
        out_dir = args.outdir or "."
        os.makedirs(out_dir, exist_ok=True)
        base = args.name or Path(args.input).stem
        result = staff_render.render_staff(
            xml_path, out_dir, base, engine=args.engine, title=header["title"],
        )
        print(json.dumps({"engine": result["engine"], "pdf": result.get("pdf"),
                          "pngs": result.get("pngs"), "header": header},
                         ensure_ascii=False, indent=2))


def _load_lyrics(args) -> str | None:
    """Resolve --lyrics (inline text) or --lyrics-file (UTF-8 file) into one string."""
    if args.lyrics:
        return args.lyrics
    if getattr(args, "lyrics_file", None):
        return Path(args.lyrics_file).read_text(encoding="utf-8")
    return None


def cmd_jianpu(args):
    score = _prepare_score(args)
    melody = score.parts[0]
    header = header_from_part(melody, title=args.title, key_override=args.key)
    tokens = part_to_tokens(melody, header, lyrics_text=_load_lyrics(args))
    out_dir = args.outdir or "."
    os.makedirs(out_dir, exist_ok=True)
    base = args.name or Path(args.input).stem
    out_png = os.path.join(out_dir, base + "_jianpu.png")
    out_pdf = os.path.join(out_dir, base + "_jianpu.pdf")
    result = jianpu_render.render_jianpu(
        header, tokens, out_png, out_pdf,
        page_width=args.page_width,
        measures_per_line=args.measures_per_line,
    )
    print(json.dumps({"pngs": result["pngs"], "pdf": result["pdf"],
                         "pages": result["pages"], "header": header},
                       ensure_ascii=False, indent=2))


def cmd_all(args):
    cmd_staff(args)
    print()
    cmd_jianpu(args)


# ----------------------------------------------------------------------------
# CLI plumbing
# ----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="midi2score", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("input", help="Input MIDI file (.mid / .midi)")
    common.add_argument("-o", "--outdir", default=".", help="Output directory")
    common.add_argument("-n", "--name", default=None, help="Output base name")
    common.add_argument("--title", default=None, help="Score title (overrides MIDI)")
    common.add_argument("--key", default=None, help="Force key signature (e.g. 'C', 'G', 'Am')")
    common.add_argument("--lyrics", default=None, help="Inline lyric text (used if MIDI has no lyrics)")
    common.add_argument("--lyrics-file", default=None, help="Path to a UTF-8 text file with lyrics")

    p_parse = sub.add_parser("parse", help="Print MIDI analysis as JSON", parents=[common])

    p_staff = sub.add_parser("staff", help="Render 五线谱 (staff notation) only",
                             parents=[common])
    p_staff.add_argument("--engine", choices=["auto", "edge", "muse"], default="auto",
                        help="Renderer engine (default: auto — prefer Edge; fall back to MuseScore)")

    p_jianpu = sub.add_parser("jianpu", help="Render 简谱 (numbered notation) only",
                              parents=[common])
    p_jianpu.add_argument("--page-width", type=int, default=1600,
                          help="PNG page width in pixels (default: 1600)")
    p_jianpu.add_argument("--measures-per-line", type=int, default=0,
                          help="Force this many measures per line (0 = auto)")

    p_all = sub.add_parser("all", help="Render both 五线谱 and 简谱",
                           parents=[common])
    p_all.add_argument("--engine", choices=["auto", "edge", "muse"], default="auto")
    p_all.add_argument("--page-width", type=int, default=1600)
    p_all.add_argument("--measures-per-line", type=int, default=0)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    fn = {"parse": cmd_parse, "staff": cmd_staff, "jianpu": cmd_jianpu, "all": cmd_all}[args.cmd]
    fn(args)


if __name__ == "__main__":
    main()
