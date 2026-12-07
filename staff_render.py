# -*- coding: utf-8 -*-
"""Staff notation (五线谱) renderer.

Pipeline: MusicXML  ->  verovio (SVG per page)  ->  HTML wrapper  ->  Microsoft Edge headless  ->  PNG + PDF
Fallback chain when Edge is unavailable: raise with guidance; user may also use the MuseScore CLI
path exposed by midi2score.py.
"""
from __future__ import annotations
import os
import re
import sys
import shutil
import subprocess
import tempfile
import html
from pathlib import Path

# verovio is imported lazily inside musicxml_to_svgs() so that this module
# (and midi2score, which imports it) can be imported even when verovio is not
# installed — staff PNG rendering then simply falls back to MuseScore or
# raises a clear error at call time.

# --- Edge detection -------------------------------------------------------------

_EDGE_PATHS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe"),
]


def find_edge() -> str | None:
    for p in _EDGE_PATHS:
        if p and os.path.exists(p):
            return p
    # last-ditch: ask PATH
    return shutil.which("msedge") or shutil.which("msedge.exe")


def find_musescore() -> str | None:
    candidates = [
        os.path.expandvars(r"%ProgramFiles%\MuseScore 4\bin\MuseScore4.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\MuseScore 4\bin\MuseScore4.exe"),
        os.path.expandvars(r"%ProgramFiles%\MuseScore 3\bin\MuseScore3.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\MuseScore 3\bin\MuseScore3.exe"),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return shutil.which("mscore")


# --- Verovio -> SVG ------------------------------------------------------------

def musicxml_to_svgs(musicxml_path: str, scale: int = 40, page_w: int = 2100, page_h: int = 2970):
    """Return list of SVG strings, one per page."""
    import verovio  # lazy: heavy C++ binding, only needed for staff rendering
    tk = verovio.toolkit()
    tk.setOptions({
        "scale": scale,
        "pageWidth": page_w,
        "pageHeight": page_h,
        "adjustPageHeight": True,
        "breaks": "auto",
    })
    if not tk.loadFile(musicxml_path):
        raise RuntimeError(f"verovio failed to load {musicxml_path}")
    pages = tk.getPageCount()
    return [tk.renderToSVG(i) for i in range(1, pages + 1)]


# --- HTML wrapper --------------------------------------------------------------

_HTML_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>{title}</title>
<style>
  html,body{{margin:0;padding:0;background:#fff}}
  .page{{display:block}}
  .page + .page{{margin-top:8px;border-top:1px dashed #ccc}}
  @media print {{ .page + .page {{ page-break-before:always;margin-top:0;border-top:none }} }}
</style></head><body>
{body}
</body></html>"""


def wrap_svgs(svgs, title="Score") -> str:
    body = "\n".join(f'<div class="page">{_inject_title(s, title, i + 1, len(svgs))}</div>'
                     for i, s in enumerate(svgs))
    return _HTML_TEMPLATE.format(title=html.escape(title), body=body)


def _inject_title(svg: str, title: str, page_idx: int, total: int) -> str:
    """Replace any <title>…</title> in the SVG with our override; append page # for multi-page."""
    svg = re.sub(r"<title>[^<]*</title>", "", svg, count=1, flags=re.I)
    label = title if total == 1 else f"{title} ({page_idx}/{total})"
    m = re.search(r"(<svg\b[^>]*>)", svg, flags=re.I)
    if m:
        return svg[:m.end()] + f"<title>{html.escape(label)}</title>" + svg[m.end():]
    return svg


# --- Edge render ---------------------------------------------------------------

class EdgeError(RuntimeError):
    pass


def _crop_png_to_content(png_path: str, pad: int = 20) -> tuple[int, int]:
    """Crop a PNG to its non-white content bounds, in-place. Returns (w, h)."""
    from PIL import Image
    im = Image.open(png_path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    # diff from white background
    diff = im.getbbox()
    if not diff:
        return im.size
    # tighter bounding box of non-white pixels
    pixels = im.load()
    w, h = im.size
    min_x, min_y, max_x, max_y = w, h, 0, 0
    for y in range(0, h, 2):  # stride 2 for speed
        for x in range(0, w, 2):
            r, g, b = pixels[x, y]
            if (255 - r) + (255 - g) + (255 - b) > 30:  # non-white-ish
                if x < min_x: min_x = x
                if y < min_y: min_y = y
                if x > max_x: max_x = x
                if y > max_y: max_y = y
    if max_x <= min_x or max_y <= min_y:
        return im.size
    box = (max(0, min_x - pad), max(0, min_y - pad),
           min(w, max_x + pad), min(h, max_y + pad))
    cropped = im.crop(box)
    cropped.save(png_path, "PNG")
    return cropped.size


def edge_render(htm: str, out_png: str, out_pdf: str, *, page_px=(1800, 2600)) -> None:
    """Render an HTML document with embedded SVGs to PNG (first page) + PDF (all pages)."""
    edge = find_edge()
    if not edge:
        raise EdgeError(
            "Microsoft Edge not found. Install Edge (preinstalled on Windows 10/11) "
            "or pass --engine muse if MuseScore is available."
        )
    # Edge resolves output paths relative to ITS OWN working directory,
    # so always pass absolute paths.
    out_png = os.path.abspath(out_png)
    out_pdf = os.path.abspath(out_pdf)
    work = tempfile.mkdtemp(prefix="midi2score_")
    try:
        htm_path = os.path.join(work, "score.html")
        Path(htm_path).write_text(htm, encoding="utf-8")
        file_url = "file:///" + htm_path.replace("\\", "/")
        user_dir_png = os.path.join(work, "userdata_png")
        user_dir_pdf = os.path.join(work, "userdata_pdf")
        os.makedirs(user_dir_png, exist_ok=True)
        os.makedirs(user_dir_pdf, exist_ok=True)

        # PNG via headless=new (modern screenshot).
        # Extra flags keep this instance isolated from any already-running
        # Edge windows (common on desktops / during screen recording). A single
        # retry covers the transient "rc=0 but no file" case where an existing
        # Edge instance swallows the command.
        common_flags = [
            "--no-first-run", "--no-default-browser-check",
            "--disable-extensions", "--disable-background-networking",
        ]
        png_cmd = [
            edge, "--headless=new", "--disable-gpu", *common_flags,
            f"--user-data-dir={user_dir_png}",
            f"--window-size={page_px[0]},{page_px[1]}",
            "--default-background-color=FFFFFFFF",
            f"--screenshot={out_png}",
            file_url,
        ]
        r = subprocess.run(png_cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not os.path.exists(out_png):
            # retry once with a fresh profile dir
            retry_dir = user_dir_png + "_retry"
            os.makedirs(retry_dir, exist_ok=True)
            png_cmd = [
                edge, "--headless=new", "--disable-gpu", *common_flags,
                f"--user-data-dir={retry_dir}",
                f"--window-size={page_px[0]},{page_px[1]}",
                "--default-background-color=FFFFFFFF",
                f"--screenshot={out_png}",
                file_url,
            ]
            r = subprocess.run(png_cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not os.path.exists(out_png):
            raise EdgeError(f"Edge PNG render failed (rc={r.returncode}): {r.stderr or r.stdout}")
        # Crop PNG to content (short scores shouldn't leave huge white margins)
        try:
            _crop_png_to_content(out_png)
        except Exception:
            pass

        # PDF via legacy --headless (most reliable for print-to-pdf)
        pdf_cmd = [
            edge, "--headless", "--disable-gpu", *common_flags,
            f"--user-data-dir={user_dir_pdf}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            file_url,
        ]
        r = subprocess.run(pdf_cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not os.path.exists(out_pdf):
            retry_dir = user_dir_pdf + "_retry"
            os.makedirs(retry_dir, exist_ok=True)
            pdf_cmd = [
                edge, "--headless", "--disable-gpu", *common_flags,
                f"--user-data-dir={retry_dir}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf}",
                file_url,
            ]
            r = subprocess.run(pdf_cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not os.path.exists(out_pdf):
            raise EdgeError(f"Edge PDF render failed (rc={r.returncode}): {r.stderr or r.stdout}")
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


# --- MuseScore CLI fallback ----------------------------------------------------

def musescore_render(input_path: str, out_dir: str, base_name: str) -> dict:
    """Render MusicXML/MIDI via MuseScore CLI -> PDF + per-page PNG."""
    ms = find_musescore()
    if not ms:
        raise RuntimeError("MuseScore not found")
    pdf_out = os.path.join(out_dir, base_name + ".pdf")
    png_pattern = os.path.join(out_dir, base_name + "-page.png")
    # PDF
    r = subprocess.run([ms, "-o", pdf_out, input_path], capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or not os.path.exists(pdf_out):
        raise RuntimeError(f"MuseScore PDF failed: {r.stderr or r.stdout}")
    # PNG export (generates basename-1.png ... basename-N.png)
    r = subprocess.run(
        [ms, "-o", png_pattern, "--export-mode", "png", "-r", "300", input_path],
        capture_output=True, text=True, timeout=180,
    )
    pngs = sorted(str(p) for p in Path(out_dir).glob(base_name + "-*.png"))
    return {"pdf": pdf_out, "pngs": pngs, "stderr": r.stderr}


# --- Engine dispatcher ---------------------------------------------------------

def svg_render(svgs, out_dir: str, base_name: str) -> dict:
    """Render verovio SVGs to PDF + PNG without any browser (pure Python).

    Uses svglib + reportlab (SVG -> PDF) and pymupdf (PDF page -> PNG).
    Robust on desktops where many Edge windows are open, because it never
    launches a browser. Requires: pip install svglib reportlab pymupdf.
    """
    import io
    from svglib.svglib import svg2rlg
    from reportlab.graphics import renderPDF
    import pymupdf

    pdfs, pngs = [], []
    out_pdf = os.path.join(out_dir, base_name + "_staff.pdf")
    for idx, svg in enumerate(svgs, start=1):
        drawing = svg2rlg(io.BytesIO(svg.encode("utf-8")))
        if drawing is None:
            raise RuntimeError("svglib could not parse verovio SVG")
        page_pdf = out_pdf if idx == 1 else os.path.join(
            out_dir, base_name + f"_staff_p{idx}.pdf")
        renderPDF.drawToFile(drawing, page_pdf)
        doc = pymupdf.open(page_pdf)
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        page_png = os.path.join(
            out_dir, base_name + ("_staff_page1.png" if idx == 1 else f"_staff_page{idx}.png"))
        pix.save(page_png)
        doc.close()
        pdfs.append(page_pdf)
        pngs.append(page_png)
    return {"engine": "verovio+svglib", "pdf": pdfs[0], "pngs": pngs}


def render_staff(musicxml_path: str, out_dir: str, base_name: str, *, engine: str = "auto",
                 title: str | None = None) -> dict:
    """Render staff notation from a MusicXML file. Returns dict with 'pdf', 'pngs', 'engine'.

    Engines:
      auto  - pure-Python svglib first (no browser), then Edge, then MuseScore
      svg   - pure-Python only (svglib + reportlab + pymupdf)
      edge  - verovio + Edge headless
      muse  - MuseScore CLI
    """
    os.makedirs(out_dir, exist_ok=True)
    out_pdf = os.path.join(out_dir, base_name + "_staff.pdf")
    # Primary path: verovio -> pure-Python SVG rasterizer (no browser needed).
    if engine in ("auto", "svg"):
        try:
            svgs = musicxml_to_svgs(musicxml_path)
            if not svgs:
                raise RuntimeError("verovio produced 0 pages")
            return svg_render(svgs, out_dir, base_name)
        except Exception as e:
            if engine == "svg":
                raise EdgeError(f"SVG render failed: {e}") from e
            print(f"[staff] pure-Python SVG render failed ({e}); trying Edge...",
                  file=sys.stderr)
    # Secondary path: verovio -> Edge
    if engine in ("auto", "edge"):
        try:
            svgs = musicxml_to_svgs(musicxml_path)
            if not svgs:
                raise EdgeError("verovio produced 0 pages")
            htm = wrap_svgs(svgs, title=title or base_name)
            tmp_png = os.path.join(out_dir, base_name + "_staff_page1.png")
            edge_render(htm, tmp_png, out_pdf)
            pngs = [tmp_png]
            # also produce additional pages as PNG via direct screenshot of each SVG (rare multi-page)
            if len(svgs) > 1:
                # render subsequent pages by stripping earlier ones
                for idx, svg in enumerate(svgs[1:], start=2):
                    single = wrap_svgs([svg], title=f"{title or base_name} p{idx}")
                    p = os.path.join(out_dir, f"{base_name}_staff_page{idx}.png")
                    try:
                        edge_render(single, p, os.path.join(out_dir, base_name + f"_staff_p{idx}.pdf"))
                        pngs.append(p)
                    except EdgeError:
                        break
            return {"engine": "verovio+edge", "pdf": out_pdf, "pngs": pngs}
        except EdgeError as e:
            if engine == "edge":
                raise
            print(f"[staff] Edge pipeline failed ({e}); trying MuseScore...", file=sys.stderr)
    # Fallback: MuseScore
    if engine in ("auto", "muse"):
        try:
            res = musescore_render(musicxml_path, out_dir, base_name + "_staff")
            return {"engine": "musescore", **res}
        except RuntimeError as e:
            if engine == "muse":
                raise
            print(f"[staff] MuseScore failed ({e}); no engine available.", file=sys.stderr)
            raise EdgeError("Cannot render staff: install Edge or MuseScore.")
    raise EdgeError(f"Unknown engine: {engine}")
