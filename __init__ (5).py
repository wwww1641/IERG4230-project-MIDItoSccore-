"""Score rendering subpackage (reused from the author's prior midi-to-score tool).

Wraps the three modules extracted from the midi-to-score skill:
  - jianpu_render : 简谱 (numbered notation) via Pillow
  - staff_render  : 五线谱 (staff) via Verovio + Edge headless (or MuseScore)
  - midi2score    : MIDI parsing + CLI glue (music21)

This is the *output / rendering* stage of the AMT pipeline: it turns the
transcribed MIDI into printable staff + jianpu PNG/PDF.  It is the author's
existing work, reused here as one stage of a larger data-science pipeline
(see report: "Declaration for the use of prior work").

Public API:
    render_score(midi_path, out_dir, name=None, title=None, key=None,
                 engine="auto", lyrics=None) -> dict
        returns {"staff_png": [...], "staff_pdf": str|None,
                 "jianpu_png": [...], "jianpu_pdf": str|None,
                 "musicxml": str, "engine": str}
"""
from .adapter import render_score, render_score_safe, ScoreRenderError

__all__ = ["render_score", "render_score_safe", "ScoreRenderError"]
