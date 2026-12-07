
# -*- coding: utf-8 -*-
"""Jianpu (numbered notation / 简谱) renderer.

Pure Pillow, no external font dependencies (uses any installed system font for ASCII
digits; if Chinese lyrics are present, the renderer falls back through a list of Windows
CJK fonts until one loads).

Public API:
    tokens_from_midi(midi_path, key=None) -> (header_dict, [Token])
    render_jianpu(header, tokens, out_png, out_pdf=..., *, page_width=1600,
                  measures_per_line=None, font_num_path=None, font_lyric_path=None)
"""
from __future__ import annotations
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------------------
# Token model
# ----------------------------------------------------------------------------

@dataclass
class Token:
    kind: str = "note"        # 'note' | 'rest'
    degree: int | None = None # 1..7 for notes; None for rests
    accidental: str = ""      # '' | '#' | 'b'
    octave_dots: int = 0      # signed integer; positive = dots above number
    duration_beats: float = 1.0  # quarterLength
    lyric: str = ""           # may be empty
    melisma_continuation: bool = False  # if True, draw underline extending previous syllable
    width: float = 0.0        # computed during layout


@dataclass
class Measure:
    tokens: list[Token] = field(default_factory=list)
    width: float = 0.0


# ----------------------------------------------------------------------------
# MIDI parsing helpers (shared by main script)
# ----------------------------------------------------------------------------

# Diatonic semitone -> scale degree (in major or minor key)
_DEGREE_OF_SEMITONE_MAJOR = {0: 1, 2: 2, 4: 3, 5: 4, 7: 5, 9: 6, 11: 7}
_DEGREE_OF_SEMITONE_MINOR = {0: 1, 2: 2, 3: 3, 5: 4, 7: 5, 8: 6, 10: 7}


def scale_octave_diff(note_ps: int, tonic_ps: int) -> int:
    """Return signed integer octave dots for jianpu given a note's MIDI ps and tonic's ps."""
    lo, hi = sorted([note_ps, tonic_ps])
    count = 0
    t = lo + 12
    while t <= hi:
        count += 1
        t += 12
    return count if note_ps >= tonic_ps else -count


def pitch_to_jianpu(note_ps: int, tonic_ps: int, mode: str = "major") -> tuple[int, str]:
    """Return (degree 1..7, accidental '#'/'b'/'').

    Chromatic notes pick sharp (#) or flat (b) by the nearest diatonic
    neighbor. The previous implementation always returned '#', so flats
    were never produced.
    """
    rel = (note_ps - tonic_ps) % 12
    if mode.startswith("min"):
        dmap = _DEGREE_OF_SEMITONE_MINOR
    else:
        dmap = _DEGREE_OF_SEMITONE_MAJOR
    if rel in dmap:
        return dmap[rel], ""
    # Chromatic note: choose sharp (#) or flat (b) by nearest diatonic neighbor.
    diatonic_keys = sorted(dmap.keys())
    lo_candidates = [d for d in diatonic_keys if d < rel]
    hi_candidates = [d for d in diatonic_keys if d > rel]
    if lo_candidates and hi_candidates:
        base_lo = max(lo_candidates)
        base_hi = min(hi_candidates)
        # Prefer the closer neighbor; tie -> sharp (reads as #2/#3 etc.).
        if rel - base_lo <= base_hi - rel:
            return dmap[base_lo], "#"
        return dmap[base_hi], "b"
    if lo_candidates:
        return dmap[max(lo_candidates)], "#"
    if hi_candidates:
        return dmap[min(hi_candidates)], "b"
    return 1, ""


# Allowed "clean" jianpu durations (in quarter beats) for readable engraving.
_CLEAN_BEATS = [4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.375, 0.25, 0.125]


def quantize_beats(ql: float, grid: float = 0.125) -> float:
    """Snap a raw quarterLength to the nearest clean jianpu duration.

    MIDI from AMT or human input often carries tuplet-tainted durations
    (e.g. 0.1667 = 1/6 beat from a 3:2 tuplet). The renderer only draws
    clean flags/dashes for 0.125..1.0 beats, so unquantized values render
    as broken rhythm marks. This snaps to a 1/8-beat grid then to the
    nearest canonical duration.
    """
    if ql <= 0:
        return 0.0
    snapped = round(ql / grid) * grid
    if snapped <= 0:
        # preserve very short (e.g. grace) notes as the minimum grid instead
        # of collapsing them to zero, which drops their rhythm mark entirely.
        return grid
    best = min(_CLEAN_BEATS, key=lambda c: abs(c - snapped))
    if abs(best - snapped) <= grid:
        return best
    return snapped


# ----------------------------------------------------------------------------
# Font discovery
# ----------------------------------------------------------------------------

_FONT_CANDIDATES_NUM = [
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\DejaVuSans.ttf",
]
_FONT_CANDIDATES_CJK = [
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyh.ttc",       # TTC index 0 (regular)
    r"C:\Windows\Fonts\simkai.ttf",
    r"C:\Windows\Fonts\simfang.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
]


def _load_font(paths, size):
    for p in paths:
        if p and os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def load_fonts(num_size: int = 38, lyric_size: int = 26):
    num_font = _load_font(_FONT_CANDIDATES_NUM, num_size)
    lyric_font = _load_font(_FONT_CANDIDATES_CJK, lyric_size)
    small_font = _load_font(_FONT_CANDIDATES_NUM, max(20, num_size // 2))
    # Title font: prefer CJK-capable, fall back to numeric font
    title_font = _load_font(_FONT_CANDIDATES_CJK, num_size + 8) or num_font
    return num_font, lyric_font, small_font, title_font


# ----------------------------------------------------------------------------
# Layout constants
# ----------------------------------------------------------------------------

L_MARGIN = 60
R_MARGIN = 50
TOP_MARGIN = 70
BOTTOM_MARGIN = 60
BAR_WIDTH = 8
BASE_CELL_W = 30
ACC_W = 8
OCT_W = 9
DASH_PER_BEAT = 12
MEASURE_NUMBER_W = 22
OCT_DOT_R = 3
UNDERLINE_GAP = 4
DURATION_DOT_R = 3
LYRIC_GAP = 14    # gap between number baseline and lyric top
LINE_GAP = 36     # gap between systems
HEADER_GAP = 22   # gap below header row

# A jianpu tone well of vertical space (top of octave dots above number, to bottom of underline)
def system_height(num_size=38) -> int:
    # octave above: 22 (dot radius 3 + offset)
    # number: ~num_size
    # underlines (max 3): 3*4 + 4 = 16
    # lyric + lyric gap: 32 + LYRIC_GAP
    return 22 + num_size + 18 + 32 + LYRIC_GAP


# ----------------------------------------------------------------------------
# Per-token width computation
# ----------------------------------------------------------------------------

def compute_token_widths(tokens: list[Token], lyric_font) -> None:
    """Mutates tokens[i].width based on glyph / duration needs."""
    for t in tokens:
        w = BASE_CELL_W
        if t.accidental:
            w += ACC_W
        if t.octave_dots:
            w += OCT_W
        if t.duration_beats > 1.0:
            w += int(round(t.duration_beats - 1.0)) * DASH_PER_BEAT
        if t.lyric:
            try:
                lw = lyric_font.getlength(t.lyric)
            except Exception:
                lw = BASE_CELL_W
            w = max(w, lw + 6)
        t.width = w


# ----------------------------------------------------------------------------
# Measure splitting
# ----------------------------------------------------------------------------

def split_into_measures(tokens: Iterable[Token], beats_per_measure: float) -> list[Measure]:
    measures: list[Measure] = []
    cur = Measure()
    acc = 0.0
    eps = 1e-6
    for t in tokens:
        cur.tokens.append(t)
        acc += t.duration_beats
        if acc >= beats_per_measure - eps:
            measures.append(cur)
            cur = Measure()
            acc = 0.0
    if cur.tokens:
        # Final partial measure (e.g., anacrusis or extra notes) — keep as own measure
        measures.append(cur)
    return measures


# ----------------------------------------------------------------------------
# Line packing
# ----------------------------------------------------------------------------

def pack_lines(measures: list[Measure], usable_width: float) -> list[list[Measure]]:
    lines: list[list[Measure]] = []
    cur: list[Measure] = []
    cur_w = 0.0
    for m in measures:
        mw = sum(t.width for t in m.tokens) + BAR_WIDTH
        m.width = mw
        if not cur:
            cur.append(m)
            cur_w = mw
            continue
        if cur_w + mw > usable_width:
            lines.append(cur)
            cur = [m]
            cur_w = mw
        else:
            cur.append(m)
            cur_w += mw
    if cur:
        lines.append(cur)
    return lines


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------

def _is_chinese(ch: str) -> bool:
    if not ch:
        return False
    for c in ch:
        if '\u4e00' <= c <= '\u9fff' or '\u3040' <= c <= '\u309f' or '\u30a0' <= c <= '\u30ff':
            return True
    return False


def render_jianpu(header: dict, tokens: list[Token], out_png: str, out_pdf: str | None = None,
                  *, page_width: int = 1600, page_height: int = 2200,
                  measures_per_line: int | None = None,
                  font_num_path: str | None = None, font_lyric_path: str | None = None) -> dict:
    """Render jianpu to PNG (and optionally multi-page PDF).

    header keys: 'title', 'key' (e.g. '1=C'), 'time_sig' (e.g. '4/4'), 'tempo' (e.g. '♩=100').
    tokens: list of Token. Rests may be intermixed.
    """
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    num_font, lyric_font, small_font, title_font = load_fonts()

    beats_per_measure = _beats_from_time_sig(header.get("time_sig", "4/4"))
    measures = split_into_measures(tokens, beats_per_measure)
    compute_token_widths(tokens, lyric_font)

    usable_w = page_width - L_MARGIN - R_MARGIN
    if measures_per_line and measures_per_line > 0:
        # Pack by fixed count, but if a chunk exceeds the line width, allow it to flow
        lines = []
        for i in range(0, len(measures), measures_per_line):
            chunk = measures[i:i + measures_per_line]
            total = sum(sum(t.width for t in m.tokens) + BAR_WIDTH for m in chunk)
            if total <= usable_w:
                lines.append(chunk)
            else:
                # Chunk too wide — fall back to auto-pack just this slice
                lines.extend(pack_lines(chunk, usable_w))
    else:
        lines = pack_lines(measures, usable_w)

    # Compute page height per page (auto-tuned to content)
    sys_h = system_height()
    body_lines = max(1, len(lines))
    systems_per_page = 6 if body_lines <= 6 else 5
    if page_height_arg := os.environ.get("JIANPU_AUTO_HEIGHT"):
        page_height = int(page_height_arg)
    elif not lines:
        page_height = 400
    else:
        page_height = TOP_MARGIN + BOTTOM_MARGIN + 60 + systems_per_page * (sys_h + LINE_GAP)
    pages: list[list[list[Measure]]] = []
    cur_page: list[list[Measure]] = []
    cur_count = 0
    max_systems_per_page = max(1, (page_height - TOP_MARGIN - BOTTOM_MARGIN) // (sys_h + LINE_GAP))
    for line in lines:
        if cur_count + 1 > max_systems_per_page:
            pages.append(cur_page)
            cur_page = []
            cur_count = 0
        cur_page.append(line)
        cur_count += 1
    if cur_page:
        pages.append(cur_page)
    if not pages:
        pages = [[]]

    png_pages = []
    for page_idx, page_lines in enumerate(pages):
        img = Image.new("RGB", (page_width, page_height), "white")
        draw = ImageDraw.Draw(img)
        _draw_page(draw, img, page_lines, header, page_idx + 1,
                   page_width=page_width, page_height=page_height,
                   measure_offset=sum(len(p) for p in pages[:page_idx]),
                   num_font=num_font, lyric_font=lyric_font, small_font=small_font,
                   title_font=title_font)
        page_path = out_png if len(pages) == 1 else _suffix(out_png, f"_p{page_idx + 1}")
        img.save(page_path, "PNG")
        png_pages.append(page_path)

    if out_pdf:
        if len(png_pages) == 1:
            # Single-page PDF directly from the same image
            Image.open(png_pages[0]).save(out_pdf, "PDF", resolution=200.0)
        else:
            imgs = [Image.open(p).convert("RGB") for p in png_pages]
            imgs[0].save(out_pdf, "PDF", save_all=True, append_images=imgs[1:], resolution=200.0)

    return {"pngs": png_pages, "pdf": out_pdf, "pages": len(pages)}


def _suffix(path: str, sfx: str) -> str:
    base, ext = os.path.splitext(path)
    return base + sfx + ext


def _beats_from_time_sig(ts: str) -> float:
    m = re.match(r"(\d+)/(\d+)", ts)
    if not m:
        return 4.0
    return float(m.group(1))


def _draw_page(draw, img, lines, header, page_no, *, page_width, page_height,
               measure_offset, num_font, lyric_font, small_font, title_font):
    sys_h = system_height()
    # Header (only on page 1)
    if page_no == 1:
        y = TOP_MARGIN - 30
        title = header.get("title") or ""
        if title:
            try:
                tw = title_font.getlength(title)
            except Exception:
                tw = len(title) * 14
            draw.text(((page_width - tw) / 2, y - 10), title, fill="black", font=title_font)
        info_y = TOP_MARGIN + 5
        info_parts = []
        if header.get("key"):
            info_parts.append(header["key"])
        if header.get("time_sig"):
            info_parts.append(header["time_sig"])
        if header.get("tempo"):
            info_parts.append(header["tempo"])
        info = "   ".join(info_parts)
        try:
            iw = small_font.getlength(info)
        except Exception:
            iw = len(info) * 9
        draw.text((L_MARGIN, info_y), info, fill="black", font=small_font)
        # mark header zone ends here
        body_top = TOP_MARGIN + 5 + 30
    else:
        body_top = TOP_MARGIN - 10

    x_cursor_start = L_MARGIN
    y = body_top + 8
    for line_idx, line in enumerate(lines):
        # compute measure offsets to render measure numbers
        measure_no = measure_offset + 1
        x = x_cursor_start
        for m in line:
            # measure number above the first measure of each line (jianpu convention)
            if m is line[0]:
                mnum = str(measure_no)
                try:
                    mnum_w = small_font.getlength(mnum)
                except Exception:
                    mnum_w = len(mnum) * 6
                draw.text((x + 2, y - 18), mnum, fill="gray", font=small_font)
            _draw_measure(draw, x, y, m, num_font, lyric_font, small_font)
            x += m.width
            measure_no += 1
            # barline between measures
            _draw_bar(draw, x - BAR_WIDTH / 2, y)
            x += BAR_WIDTH - BAR_WIDTH  # bar drawn at boundary
        # final bar (double) at end of last measure on the line — only at end of piece
        y += sys_h + LINE_GAP

    # Page footer
    ftext = f"- {page_no} -"
    try:
        fw = small_font.getlength(ftext)
    except Exception:
        fw = len(ftext) * 6
    draw.text(((page_width - fw) / 2, page_height - BOTTOM_MARGIN + 10), ftext,
              fill="gray", font=small_font)


def _draw_bar(draw, x_center, y):
    sys_h = system_height()
    bar_h = 22 + 36 - 4
    draw.line([(x_center, y - 12), (x_center, y + bar_h)], fill="black", width=2)


def _draw_measure(draw, x0, y0, measure: Measure, num_font, lyric_font, small_font):
    """Draw a single measure starting at (x0, y0) using precomputed token widths."""
    x = x0
    num_size = 38
    num_baseline = y0 + 22 + num_size - 6  # baseline for number text

    # Pre-calc last note with lyric to support melisma drawing later (handled per-token below)
    for t in measure.tokens:
        cx = x + t.width / 2
        if t.kind == "rest":
            _draw_rest(draw, cx, num_baseline, t, num_font)
        else:
            _draw_note(draw, cx, num_baseline, t, num_font)
        if t.lyric:
            lx = x + t.width / 2
            try:
                lw = lyric_font.getlength(t.lyric)
            except Exception:
                lw = len(t.lyric) * 14
            draw.text((lx - lw / 2, num_baseline + LYRIC_GAP), t.lyric, fill="black", font=lyric_font)
            if t.melisma_continuation:
                # draw underline extending through this note's cell
                _draw_melisma_line(draw, x, num_baseline + LYRIC_GAP + 22, t.width)
        x += t.width


def _draw_note(draw, cx, baseline, t: Token, num_font):
    num_size = 38
    # Accidental (small, just left of the number)
    if t.accidental:
        # Draw accidentals as vector glyphs. Unicode ♯/♭ depend on font
        # support and arial.ttf renders them unreliably (the glyph overlaps
        # the adjacent number, producing the stray-mark artefact), so we
        # draw the shapes directly with lines/arcs.
        ax = cx - 17
        ay_top = baseline - num_size + 10
        ay_bot = baseline - 2
        if t.accidental == "#":
            # sharp: two vertical bars + two horizontal cross bars
            draw.line([(ax - 2, ay_top), (ax - 2, ay_bot)], fill="black", width=2)
            draw.line([(ax + 4, ay_top), (ax + 4, ay_bot)], fill="black", width=2)
            my = (ay_top + ay_bot) / 2
            draw.line([(ax - 5, my - 4), (ax + 7, my - 4)], fill="black", width=2)
            draw.line([(ax - 5, my + 4), (ax + 7, my + 4)], fill="black", width=2)
        else:  # flat
            # flat: vertical stem + lower-body loop
            draw.line([(ax + 1, ay_top), (ax + 1, ay_bot - 3)], fill="black", width=2)
            draw.arc([ax - 3, ay_bot - 9, ax + 6, ay_bot + 1], 200, 360, fill="black", width=2)
    # Number
    num = str(t.degree)
    try:
        nw = num_font.getlength(num)
    except Exception:
        nw = 18
    draw.text((cx - nw / 2, baseline - num_size + 4), num, fill="black", font=num_font)

    # Octave dots
    if t.octave_dots > 0:
        # above
        for i in range(min(t.octave_dots, 3)):
            yy = baseline - num_size + 4 - 8 - i * 7
            draw.ellipse([cx - OCT_DOT_R, yy - OCT_DOT_R, cx + OCT_DOT_R, yy + OCT_DOT_R],
                         fill="black")
    elif t.octave_dots < 0:
        # below (after underlines)
        for i in range(min(-t.octave_dots, 3)):
            yy = baseline + 6 + i * 7
            draw.ellipse([cx - OCT_DOT_R, yy - OCT_DOT_R, cx + OCT_DOT_R, yy + OCT_DOT_R],
                         fill="black")

    # Duration marks
    ql = t.duration_beats
    # Underlines (for ql < 1)
    try:
        nw2 = num_font.getlength(str(t.degree))
    except Exception:
        nw2 = 18
    if ql < 1.0:
        n_under = 1
        if abs(ql - 0.25) < 1e-6: n_under = 2
        elif abs(ql - 0.125) < 1e-6: n_under = 3
        for i in range(n_under):
            uy = baseline + 6 + i * UNDERLINE_GAP
            draw.line([(cx - nw2 / 2, uy), (cx + nw2 / 2, uy)], fill="black", width=2)
        if abs(ql - 0.75) < 1e-6:
            dot_y = baseline + 6 + n_under * UNDERLINE_GAP
            draw.ellipse([cx + nw2 / 2 + 4, dot_y - DURATION_DOT_R,
                          cx + nw2 / 2 + 4 + DURATION_DOT_R * 2, dot_y + DURATION_DOT_R],
                         fill="black")
    elif ql > 1.0:
        n_dash = int(round(ql)) - 1
        for i in range(n_dash):
            dx = cx + 8 + i * DASH_PER_BEAT
            draw.line([(dx, baseline - 6), (dx + 8, baseline - 6)], fill="black", width=2)
    # Dotted (e.g., dotted half = 1.5, dotted whole = 3.0)
    if abs((ql * 2) - round(ql * 2)) > 1e-6 and ql >= 1.0:
        dot_y = baseline + 4
        draw.ellipse([cx + nw2 / 2 + 3, dot_y, cx + nw2 / 2 + 3 + DURATION_DOT_R * 2,
                      dot_y + DURATION_DOT_R * 2], fill="black")


def _draw_rest(draw, cx, baseline, t: Token, num_font):
    num_size = 38
    num = "0"
    try:
        nw = num_font.getlength(num)
    except Exception:
        nw = 14
    draw.text((cx - nw / 2, baseline - num_size + 4), num, fill="black", font=num_font)
    # underline for ql < 1
    if abs(t.duration_beats - 0.5) < 1e-6:
        uy = baseline + 6
        draw.line([(cx - nw / 2, uy), (cx + nw / 2, uy)], fill="black", width=2)
    elif abs(t.duration_beats - 0.25) < 1e-6:
        for i in range(2):
            uy = baseline + 6 + i * UNDERLINE_GAP
            draw.line([(cx - nw / 2, uy), (cx + nw / 2, uy)], fill="black", width=2)
    elif t.duration_beats > 1.0:
        n_dash = int(round(t.duration_beats)) - 1
        for i in range(n_dash):
            dx = cx + 6 + i * DASH_PER_BEAT
            draw.line([(dx, baseline - 6), (dx + 8, baseline - 6)], fill="black", width=2)


def _draw_melisma_line(draw, x, y, width):
    draw.line([(x + 2, y), (x + width - 2, y)], fill="black", width=2)
