"""pdf_applier.py -- apply edits to a PDF-only deck.

A PDF has no editable slide objects, so only one operation is possible:
INSERT_SLIDE_AFTER. Each new slide is drawn as a page the same size as
the deck's pages (reportlab) and inserted after its anchor page in a
COPY of the PDF (pypdfium2). The source file is never changed.

The page follows the deck where it can be measured from the PDF itself:
the banner text repeated on every page (e.g. the course name) is drawn
at the top as on the source pages, and the title and body sizes are
scaled from the page size. Fonts and colours of the original are not
reproduced; the new page is plainly styled so a reader can tell it was
added (a small footer says so).

APPEND_BULLETS and REPAIR_SLIDE need the .pptx: they are refused here,
and the checker refuses them earlier for PDF decks (see pdf_room_check).
"""
from __future__ import annotations

import io
import unicodedata
from pathlib import Path
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional, Union

from .schema import APPEND_BULLETS, INSERT_SLIDE_AFTER, AppliedEdit, SlideEdit

FOOTER = "Added slide: written to answer student questions"

# reportlab's built-in Helvetica only has the WinAnsi (cp1252) characters;
# anything else is drawn as a black box. The model often writes non-breaking
# hyphens and spaces ("propensity‑score"), so map those, and a few common
# symbols, to characters the font has before drawing.
_PLAIN = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "⁃": "-", "−": "-",
    " ": " ", " ": " ", " ": " ", " ": " ", " ": " ",
    "​": "", "‌": "", "‍": "", "⁠": "", "﻿": "",
    "→": "->", "←": "<-", "↔": "<->", "⇒": "=>",
    "≤": "<=", "≥": ">=", "≠": "!=", "≈": "~",
})


def drawable(text: str) -> str:
    """`text` with every character Helvetica cannot draw replaced: by a plain
    equivalent where there is one, else by its accent-stripped form, else '?'
    -- never a black box."""
    out = []
    for ch in text.translate(_PLAIN):
        try:
            ch.encode("cp1252")
            out.append(ch)
        except UnicodeEncodeError:
            plain = unicodedata.normalize("NFKD", ch).encode("cp1252", "ignore").decode("cp1252")
            out.append(plain or "?")
    return "".join(out)
PDF_ONLY_PROBLEM = ("this deck is a PDF: bullets cannot be added to an existing slide; "
                    "propose a new slide (insert_slide_after) instead")


def pdf_room_check(edit: SlideEdit) -> Optional[str]:
    """Same contract as applier.RoomChecker: a problem string or None."""
    if edit.operation != INSERT_SLIDE_AFTER:
        return PDF_ONLY_PROBLEM
    return None


@dataclass
class DeckStyle:
    """How the deck's own pages draw their header, measured from the PDF
    (pdfplumber character data): where and how the repeated banner and each
    page's title are drawn, and the logo repeated in the same place on most
    pages. Positions are pdfplumber "top" values, in points from the top."""

    banner_top: Optional[float] = None
    banner_size: Optional[float] = None
    banner_color: Optional[tuple] = None
    banner_bold: bool = False
    title_top: Optional[float] = None
    title_size: Optional[float] = None
    title_color: Optional[tuple] = None
    title_bold: bool = True
    logo_png: Optional[bytes] = field(default=None, repr=False)
    logo_box: Optional[tuple] = None  # (x0, top, x1, bottom)


def _rl_color(value, fallback):
    from reportlab.lib.colors import CMYKColor, Color, HexColor

    try:
        v = [float(x) for x in value]
    except (TypeError, ValueError):
        return HexColor(fallback)
    if len(v) == 1:
        return Color(v[0], v[0], v[0])
    if len(v) == 3:
        return Color(*v)
    if len(v) == 4:
        return CMYKColor(*v)
    return HexColor(fallback)


def _page_pdf(title: str, bullets: List[str], width: float, height: float, banner: Optional[str],
              style: Optional[DeckStyle] = None) -> bytes:
    from reportlab.lib.colors import HexColor
    from reportlab.lib.utils import ImageReader, simpleSplit
    from reportlab.pdfgen import canvas

    style = style or DeckStyle()
    title, bullets = drawable(title), [drawable(b) for b in bullets]
    banner = drawable(banner) if banner else banner
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(width, height))
    margin = width * 0.06
    right = width - margin
    if style.logo_png and style.logo_box:
        x0, top, x1, bottom = style.logo_box
        c.drawImage(ImageReader(io.BytesIO(style.logo_png)), x0, height - bottom, x1 - x0, bottom - top, mask="auto")
        right = min(right, x0 - width * 0.01)  # the title must not run under the logo
    title_size = style.title_size or max(16, height * 0.06)
    title_font = "Helvetica-Bold" if style.title_bold else "Helvetica"
    if style.title_top is not None:  # the deck's own header position (baseline ~0.8 of the size below "top")
        if banner and style.banner_top is not None:
            banner_size = style.banner_size or max(9, height * 0.022)
            c.setFont("Helvetica-Bold" if style.banner_bold else "Helvetica", banner_size)
            c.setFillColor(_rl_color(style.banner_color, "#555555"))
            c.drawString(margin, height - style.banner_top - banner_size * 0.8, banner)
        y = height - style.title_top - title_size * 0.8
    else:
        y = height - height * 0.07
        if banner:
            banner_size = max(9, height * 0.022)
            c.setFont("Helvetica", banner_size)
            c.setFillColor(HexColor("#555555"))
            c.drawString(margin, y, banner)
            # Next baseline one title height lower, plus room for the banner's
            # descenders: the title's capitals (~0.72 of its size) then clear it.
            y -= title_size + banner_size * 0.4
    title_color = _rl_color(style.title_color, "#111111")
    c.setFillColor(title_color)
    c.setFont(title_font, title_size)
    for line in simpleSplit(title, title_font, title_size, right - margin)[:2]:
        c.drawString(margin, y, line)
        y -= title_size * 1.2
    y -= height * 0.02
    c.setStrokeColor(title_color if style.title_color is not None else HexColor("#999999"))
    c.line(margin, y + title_size * 0.4, right, y + title_size * 0.4)

    bottom = height * 0.08
    body = max(10.0, height * 0.038)
    indent = body * 1.2
    while body > 9:  # shrink until every bullet fits, like the .pptx applier's font fitting
        lines = [simpleSplit(b, "Helvetica", body, right - margin - indent) for b in bullets]
        needed = sum(len(l) for l in lines) * body * 1.25 + len(bullets) * body * 0.5
        if y - needed >= bottom:
            break
        body -= 1
    c.setFillColor(HexColor("#111111"))
    c.setFont("Helvetica", body)
    for wrapped in lines:
        if not wrapped:
            continue
        c.drawString(margin, y - body, "•")
        for line in wrapped:
            y -= body * 1.25
            c.drawString(margin + indent, y, line)
        y -= body * 0.5
    c.setFont("Helvetica-Oblique", max(7, height * 0.016))
    c.setFillColor(HexColor("#777777"))
    c.drawString(margin, height * 0.03, FOOTER)
    c.showPage()
    c.save()
    return buf.getvalue()


def find_style(pdf_path: Union[str, Path], sample: int = 40, min_fraction: float = 0.5) -> DeckStyle:
    """The deck's header style, measured on its first `sample` pages; any
    part that is not consistent on at least `min_fraction` of them is left
    unset, and that part keeps the plain fallback style."""
    import collections

    import pdfplumber
    import pypdfium2

    banner_text = find_banner(pdf_path)
    banners, titles, logos, logo_page = [], [], collections.Counter(), {}
    with pdfplumber.open(str(pdf_path)) as pdf:
        pages = pdf.pages[:sample]
        height = float(pages[0].height) if pages else 0.0
        for index, page in enumerate(pages):
            for im in page.images:
                box = (round(im["x0"]), round(im["top"]), round(im["x1"]), round(im["bottom"]))
                if box[3] <= height * 0.35 and box[0] >= float(page.width) * 0.5:  # top-right corner
                    logos[box] += 1
                    logo_page.setdefault(box, index)
            rows = collections.defaultdict(list)
            for ch in page.chars:
                if ch["text"].strip():
                    rows[round(ch["top"])].append(ch)
            lines = [rows[t] for t in sorted(rows) if t < height * 0.3]
            # pdfplumber's chars carry no spaces: compare the banner without them.
            if banner_text and lines and "".join(ch["text"] for ch in lines[0]) == banner_text.replace(" ", ""):
                banners.append(lines.pop(0))
            if lines:
                titles.append(lines[0])
    n = len(pages) or 1

    def measured(found):
        if len(found) < min_fraction * n:
            return None
        key = collections.Counter((round(line[0]["top"]), round(line[0]["size"], 1), tuple(line[0].get("non_stroking_color") or ()),
                                   "bold" in line[0]["fontname"].lower()) for line in found)
        (top, size, color, bold), count = key.most_common(1)[0]
        return (top, size, color or None, bold) if count >= min_fraction * len(found) else None

    style = DeckStyle()
    b, t = measured(banners), measured(titles)
    if b:
        style.banner_top, style.banner_size, style.banner_color, style.banner_bold = b
    if t:
        style.title_top, style.title_size, style.title_color, style.title_bold = t
    if logos:
        box, count = logos.most_common(1)[0]
        if count >= min_fraction * n:
            scale = 2
            with pypdfium2.PdfDocument(str(pdf_path)) as doc:
                image = doc[logo_page[box]].render(scale=scale).to_pil()
            crop = image.crop(tuple(v * scale for v in box))
            out = io.BytesIO()
            crop.save(out, format="PNG")
            style.logo_png, style.logo_box = out.getvalue(), box
    return style


def deck_style(pdf_path: Union[str, Path]) -> DeckStyle:
    """find_style, measured once per file version (previews call this per slide)."""
    path = Path(pdf_path)
    try:
        return _cached_style(str(path.resolve()), path.stat().st_mtime)
    except Exception:  # an unreadable header must never block adding a slide
        return DeckStyle()


@lru_cache(maxsize=8)
def _cached_style(path: str, mtime: float) -> DeckStyle:
    return find_style(path)


def render_edit_page(source_pdf: Union[str, Path], edit: SlideEdit, banner: Optional[str] = None) -> bytes:
    """One new page as PDF bytes, sized like the anchor page."""
    import pypdfium2

    with pypdfium2.PdfDocument(str(source_pdf)) as pdf:
        anchor = min(max(edit.after_slide_id, 0), len(pdf) - 1)
        width, height = pdf[anchor].get_size()
    return _page_pdf(edit.title, list(edit.bullets), width, height, banner, deck_style(source_pdf))


def apply_edits_pdf(source_pdf: Union[str, Path], output_pdf: Union[str, Path], edits: List[SlideEdit],
                    deck=None, banner: Optional[str] = None) -> List[AppliedEdit]:
    import pypdfium2

    for e in edits:
        if e.operation != INSERT_SLIDE_AFTER:
            raise ValueError(f"{e.operation}: {PDF_ONLY_PROBLEM}")
    out = pypdfium2.PdfDocument(str(source_pdf))
    n = len(out)
    for e in edits:
        if not 0 <= e.after_slide_id < n:
            raise ValueError(f"after_slide_id {e.after_slide_id} is outside the deck (0..{n - 1})")
    # Insert from the back so earlier anchors keep their page numbers; edits on
    # the same anchor keep their given order.
    order = sorted(range(len(edits)), key=lambda i: (edits[i].after_slide_id, i), reverse=True)
    for i in order:
        e = edits[i]
        page = pypdfium2.PdfDocument(render_edit_page(source_pdf, e, banner))
        out.import_pages(page, index=e.after_slide_id + 1)
        page.close()
    Path(output_pdf).parent.mkdir(parents=True, exist_ok=True)
    out.save(str(output_pdf))
    out.close()
    # Final positions: an edit lands after its anchor, shifted by every
    # insertion at an earlier anchor (or the same anchor, earlier in the list).
    applied = []
    for i, e in enumerate(edits):
        before = sum(1 for j, o in enumerate(edits) if o.after_slide_id < e.after_slide_id
                     or (o.after_slide_id == e.after_slide_id and j < i))
        applied.append(AppliedEdit(edit=e, new_slide_positions=[e.after_slide_id + 1 + before],
                                   mirrored_after_slide_ids=[]))
    return applied


def find_banner(pdf_path: Union[str, Path], min_fraction: float = 0.5) -> Optional[str]:
    """The first text line shared by most pages (a course banner), if any."""
    import pdfplumber

    counts, n = {}, 0
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages[:60]:
            n += 1
            lines = [l.strip() for l in (page.extract_text() or "").splitlines() if l.strip()]
            if lines:
                counts[lines[0]] = counts.get(lines[0], 0) + 1
    if not counts:
        return None
    line, count = max(counts.items(), key=lambda kv: kv[1])
    return line if n and count / n >= min_fraction and len(line) <= 60 else None
