"""Export AI answers to PDF (fpdf2 + HarfBuzz shaping for correct Bangla) and Word (python-docx)."""

from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path

from .config import SETTINGS

# fpdf2 and python-docx are imported only when someone exports (saves ~30 MB of RAM at start-up)

_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITAL_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)|_(.+?)_")


def _clean_inline(text: str) -> str:
    text = _EMOJI_RE.sub("", text)
    text = _BOLD_RE.sub(r"\1", text)
    text = _ITAL_RE.sub(lambda m: m.group(1) or m.group(2) or "", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.strip()


def _blocks(markdown: str) -> list[tuple[str, str]]:
    """Very small Markdown parser: returns (kind, text) with kind in h1/h2/h3/bullet/number/para/blank."""
    out = []
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if not line.strip():
            out.append(("blank", ""))
        elif m := re.match(r"^(#{1,6})\s+(.*)", line):
            out.append((f"h{min(len(m.group(1)), 3)}", m.group(2)))
        elif m := re.match(r"^\s*[-*•]\s+(.*)", line):
            out.append(("bullet", m.group(1)))
        elif m := re.match(r"^\s*(\d+)[.)]\s+(.*)", line):
            out.append(("number", f"{m.group(1)}. {m.group(2)}"))
        elif re.match(r"^\s*\|", line):
            if not re.match(r"^\s*\|?\s*:?-{2,}", line):
                out.append(("para", " | ".join(c.strip() for c in line.strip().strip("|").split("|"))))
        else:
            out.append(("para", line))
    return out


# ----------------------------------------------------------------------------- PDF
def _font_candidates() -> list[tuple[str, Path, Path]]:
    fd = SETTINGS.fonts_dir
    return [
        # Merged Noto Sans Bengali + Noto Sans (Latin): one font covers both scripts
        ("NotoBengaliUI", fd / "NotoSansBengaliUI-Regular.ttf", fd / "NotoSansBengaliUI-Bold.ttf"),
        ("Nirmala", Path("C:/Windows/Fonts/Nirmala.ttf"), Path("C:/Windows/Fonts/NirmalaB.ttf")),
        ("NotoBengaliSys", Path("/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"),
         Path("/usr/share/fonts/truetype/noto/NotoSansBengali-Bold.ttf")),
    ]


def _make_pdf():
    from fpdf import FPDF

    class _PDF(FPDF):
        footer_text = ""

        def footer(self):
            self.set_y(-12)
            self.set_font(self.font_family, size=8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 6, f"{self.footer_text}   ·   {self.page_no()}", align="C")

    return _PDF(format="A4")


def to_pdf(markdown: str, title: str, meta: dict | None = None) -> bytes:
    pdf = _make_pdf()
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, margin=16)

    family = None
    for name, regular, bold in _font_candidates():
        if regular.exists():
            pdf.add_font(name, "", str(regular))
            pdf.add_font(name, "B", str(bold if bold.exists() else regular))
            family = name
            break
    if family is None:
        family = "Helvetica"  # last resort: Bangla will not render
        print("[export] No Bengali font found in data/fonts — Bangla text will be missing in the PDF")
    else:
        try:
            # Force Bengali shaping: otherwise lines that start with Latin text are shaped as Latin
            # and Bangla vowel signs end up in the wrong place. Latin text shapes fine under "beng".
            pdf.set_text_shaping(use_shaping_engine=True, script="beng", language="ben")
        except Exception as exc:  # pragma: no cover
            print(f"[export] text shaping unavailable ({exc}); Bangla may render incorrectly")

    pdf.footer_text = "Crop & Weather Advisor"
    pdf.add_page()
    w = pdf.epw

    def safe(t: str) -> str:
        if family == "Helvetica":
            return t.encode("latin-1", "replace").decode("latin-1")
        return t

    pdf.set_font(family, "B", 16)
    pdf.set_text_color(15, 110, 86)
    pdf.multi_cell(w, 9, safe(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(family, "", 9)
    pdf.set_text_color(110, 110, 110)
    m = meta or {}
    info = " · ".join(str(v) for v in [m.get("district"), m.get("crop"), m.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M"), m.get("model")] if v)
    pdf.multi_cell(w, 5, safe(info), new_x="LMARGIN", new_y="NEXT")
    if m.get("question"):
        pdf.ln(1)
        pdf.set_font(family, "B", 10)
        pdf.set_text_color(60, 52, 137)
        pdf.multi_cell(w, 6, safe("Q: " + m["question"]), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_draw_color(200, 200, 200)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + w, pdf.get_y())
    pdf.ln(3)

    pdf.set_text_color(30, 30, 30)
    for kind, text in _blocks(markdown):
        if kind == "blank":
            pdf.ln(2)
            continue
        clean = safe(_clean_inline(text))
        if not clean:
            continue
        if kind in ("h1", "h2", "h3"):
            pdf.ln(1)
            pdf.set_font(family, "B", {"h1": 14, "h2": 13, "h3": 12}[kind])
            pdf.multi_cell(w, 7, clean, new_x="LMARGIN", new_y="NEXT")
        elif kind == "bullet":
            pdf.set_font(family, "", 11)
            # draw the bullet as a dot (a separate text cell breaks HarfBuzz font fallback)
            y = pdf.get_y()
            pdf.set_fill_color(80, 80, 80)
            pdf.ellipse(pdf.l_margin + 1.2, y + 2.4, 1.6, 1.6, style="F")
            pdf.set_x(pdf.l_margin + 6)
            pdf.multi_cell(w - 6, 6.5, clean, new_x="LMARGIN", new_y="NEXT")
        else:
            bold = text.strip().startswith("**") and text.strip().endswith("**")
            pdf.set_font(family, "B" if bold else "", 11)
            pdf.multi_cell(w, 6.5, clean, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


# ----------------------------------------------------------------------------- Word
def _set_run_font(run, size: int | None = None, bold: bool | None = None, color=None) -> None:
    from docx.oxml.ns import qn
    from docx.shared import Pt

    run.font.name = "Nirmala UI"
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), "Nirmala UI")
    if size:
        run.font.size = Pt(size)
        szcs = rpr.makeelement(qn("w:szCs"), {qn("w:val"): str(size * 2)})
        rpr.append(szcs)
    if bold is not None:
        run.bold = bold
        if bold:
            rpr.append(rpr.makeelement(qn("w:bCs"), {}))
    if color is not None:
        run.font.color.rgb = color


def _add_rich(paragraph, text: str, size: int = 11) -> None:
    """Add text with **bold** segments preserved."""
    text = _EMOJI_RE.sub("", text)
    parts = re.split(r"(\*\*.+?\*\*)", text)
    for part in parts:
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        content = part[2:-2] if bold else part
        content = _ITAL_RE.sub(lambda m: m.group(1) or m.group(2) or "", content)
        run = paragraph.add_run(content)
        _set_run_font(run, size=size, bold=bold)


def to_docx(markdown: str, title: str, meta: dict | None = None) -> bytes:
    from docx import Document
    from docx.shared import Pt, RGBColor

    doc = Document()
    for section in doc.sections:
        section.left_margin = section.right_margin = Pt(60)
    h = doc.add_paragraph()
    _set_run_font(h.add_run(title), size=18, bold=True, color=RGBColor(0x0F, 0x6E, 0x56))
    m = meta or {}
    info = " · ".join(str(v) for v in [m.get("district"), m.get("crop"), m.get("created_at"), m.get("model")] if v)
    if info:
        _set_run_font(doc.add_paragraph().add_run(info), size=9, color=RGBColor(0x6E, 0x6E, 0x6E))
    if m.get("question"):
        _set_run_font(doc.add_paragraph().add_run("Q: " + m["question"]), size=11, bold=True, color=RGBColor(0x3C, 0x34, 0x89))

    for kind, text in _blocks(markdown):
        if kind == "blank":
            continue
        if kind in ("h1", "h2", "h3"):
            p = doc.add_paragraph()
            _set_run_font(p.add_run(_clean_inline(text)), size={"h1": 15, "h2": 14, "h3": 13}[kind], bold=True)
        elif kind == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            _add_rich(p, text)
        elif kind == "number":
            p = doc.add_paragraph(style="List Number")
            _add_rich(p, re.sub(r"^\d+\.\s*", "", text))
        else:
            _add_rich(doc.add_paragraph(), text)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
