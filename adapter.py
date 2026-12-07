"""Adapter that drives the midi-to-score renderer and returns file paths."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Optional


class ScoreRenderError(RuntimeError):
    """Raised when no staff renderer (Edge/MuseScore) is available."""


def _monophonize(part):
    """Reduce a (possibly polyphonic) music21 Part to a single-voice melody.

    Chords are replaced by their highest note; Notes and Rests are kept.
    This matches the single-voice scope of the jianpu/staff renderer.
    """
    from music21 import stream, note as m21note, chord as m21chord, duration as m21dur
    new_part = stream.Part()
    for el in part.flatten().notesAndRests:
        if isinstance(el, m21chord.Chord):
            top = max(el.pitches)
            n = m21note.Note(top)
            n.duration = el.duration
            new_part.append(n)
        else:
            new_part.append(el)
    return new_part


def _namespaces(input_path, out_dir, name, title, key, engine, lyrics,
                lyrics_file, page_width, measures_per_line):
    base = name or Path(input_path).stem
    common = dict(input=input_path, outdir=out_dir, name=base, title=title,
                  key=key, lyrics=lyrics, lyrics_file=lyrics_file)
    staff_ns = SimpleNamespace(engine=engine, **common)
    jianpu_ns = SimpleNamespace(page_width=page_width,
                                measures_per_line=measures_per_line, **common)
    return base, staff_ns, jianpu_ns


def render_score(midi_path: str, out_dir: str = ".",
                 name: Optional[str] = None, title: Optional[str] = None,
                 key: Optional[str] = None, engine: str = "auto",
                 lyrics: Optional[str] = None, lyrics_file: Optional[str] = None,
                 page_width: int = 1600, measures_per_line: Optional[int] = None,
                 render_staff: bool = True, render_jianpu: bool = True) -> dict:
    """Render a MIDI file to staff (五线谱) and/or jianpu (简谱) PNG/PDF.

    Returns a dict with the produced file paths.  Raises ScoreRenderError if
    the staff renderer is unavailable (caller should fall back to MusicXML).
    """
    from music21 import converter, stream as m21stream, metadata as m21meta
    # the three renderer modules use sibling `import jianpu_render` style;
    # make their directory importable before importing them.
    import sys as _sys
    _pkg = Path(__file__).resolve().parent
    if str(_pkg) not in _sys.path:
        _sys.path.insert(0, str(_pkg))
    import jianpu_render, staff_render, midi2score  # noqa

    os.makedirs(out_dir, exist_ok=True)
    base, staff_ns, jianpu_ns = _namespaces(
        midi_path, out_dir, name, title, key, engine, lyrics, lyrics_file,
        page_width, measures_per_line)

    score = converter.parse(midi_path)
    melody = midi2score.pick_melody_part(score)
    if melody is None:
        raise ScoreRenderError("No melody part found in MIDI.")
    # the renderer is single-voice; AMT output is polyphonic -> extract a
    # monophonic melody line (top note of each chord) so engraving stays clean.
    melody = _monophonize(melody)
    new_score = m21stream.Score()
    new_score.append(melody)
    score = new_score
    header = midi2score.header_from_part(melody, title=title, key_override=key)
    if header["title"]:
        md = score.metadata or m21meta.Metadata()
        md.title = header["title"]
        score.metadata = md

    # always export MusicXML (cheap, always works)
    xml_path = os.path.join(out_dir, base + ".musicxml")
    midi2score.export_musicxml(score, xml_path)

    result = {"musicxml": xml_path, "staff_pngs": [], "staff_pdf": None,
              "jianpu_pngs": [], "jianpu_pdf": None, "engine": "musicxml-only",
              "header": header}

    if render_staff:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_xml = os.path.join(tmp, "score.musicxml")
            midi2score.export_musicxml(score, tmp_xml)
            try:
                r = staff_render.render_staff(tmp_xml, out_dir, base + "_staff",
                                              engine=engine, title=header["title"])
                result["staff_pngs"] = r.get("pngs", [])
                result["staff_pdf"] = r.get("pdf")
                result["engine"] = r.get("engine", "verovio")
            except Exception as e:
                # Staff rendering depends on optional verovio/Edge/MuseScore.
                # Do NOT abort here: jianpu (Pillow-only) can still succeed and
                # is a valid deliverable. Record the failure and continue.
                result["staff_error"] = str(e)
                print(f"[adapter] staff render unavailable ({e}); continuing with jianpu.",
                      file=__import__("sys").stderr)

    if render_jianpu:
        tokens = midi2score.part_to_tokens(melody, header, lyrics_text=lyrics)
        out_png = os.path.join(out_dir, base + "_jianpu.png")
        out_pdf = os.path.join(out_dir, base + "_jianpu.pdf")
        r = jianpu_render.render_jianpu(
            header, tokens, out_png, out_pdf,
            page_width=page_width, measures_per_line=measures_per_line)
        result["jianpu_pngs"] = r.get("pngs") or [out_png]
        result["jianpu_pdf"] = r.get("pdf")
        if result["engine"] == "musicxml-only":
            result["engine"] = "jianpu"

    return result


def render_score_safe(midi_path: str, out_dir: str = ".", **kwargs) -> dict:
    """Like render_score but never raises: falls back to MusicXML-only.

    ``ok`` flag in the result indicates whether full rendering succeeded.
    """
    try:
        r = render_score(midi_path, out_dir, **kwargs)
        r["ok"] = True
        return r
    except ScoreRenderError as e:
        # MusicXML fallback
        from music21 import converter
        os.makedirs(out_dir, exist_ok=True)
        base = kwargs.get("name") or Path(midi_path).stem
        xml_path = os.path.join(out_dir, base + ".musicxml")
        try:
            converter.parse(midi_path).write("musicxml", fp=xml_path)
        except Exception:
            pass
        return {"musicxml": xml_path, "staff_pngs": [], "staff_pdf": None,
                "jianpu_pngs": [], "jianpu_pdf": None, "engine": "musicxml-fallback",
                "ok": False, "error": str(e)}
