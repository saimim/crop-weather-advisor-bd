"""Report export (Task C4): PDF (fpdf2 + HarfBuzz shaping for Bangla) and Word (python-docx).

Each exported report contains: dataset metadata, the applied filters, the question, the AI-generated
narrative, the chart as an image (drawn with matplotlib so it also works on servers without a browser),
the result table (styled in Word), and — for data questions — the generated pandas code.
"""

from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import SETTINGS

_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITAL_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)|_(.+?)_")
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def _clean_inline(text: str) -> str:
    text = _EMOJI_RE.sub("", text)
    text = _BOLD_RE.sub(r"\1", text)
    text = _ITAL_RE.sub(lambda m: m.group(1) or m.group(2) or "", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.strip()


def _blocks(markdown: str) -> list[tuple[str, str]]:
    """Small Markdown parser: (kind, text) with kind in h1/h2/h3/bullet/number/para/blank."""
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


# ----------------------------------------------------------------------------- chart image
def chart_png(df: pd.DataFrame | None, chart_type: str, title: str = "") -> bytes | None:
    """Static PNG of a result chart (bar / line / scatter) with matplotlib. None for tables or empty data."""
    if df is None or df.empty or chart_type not in ("bar", "line", "scatter"):
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .charts_analytics import _is_time

    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    time_cols = [c for c in df.columns if _is_time(c, df[c])]
    cat = [c for c in df.columns if c not in num and c not in time_cols]
    values = [c for c in num if c not in time_cols]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    try:
        if chart_type == "line":
            x = (time_cols or cat or [df.columns[0]])[0]
            color = cat[0] if cat and x not in cat and df[cat[0]].nunique() <= 8 else None
            if color:
                for i, (k, g) in enumerate(df.groupby(color)):
                    ax.plot(g[x], g[values[0]], marker="o", lw=2, color=PALETTE[i % 8], label=str(k))
                ax.set_ylabel(values[0])
            else:
                for i, c in enumerate((values or num)[:4]):
                    ax.plot(df[x], df[c], marker="o", lw=2, color=PALETTE[i % 8], label=c)
                ax.set_ylabel(", ".join((values or num)[:4]))
            ax.set_xlabel(x)
        elif chart_type == "bar":
            x = (cat or time_cols or [df.columns[0]])[0]
            d = df.head(25)
            ys = (values or num)[:3]
            width = 0.8 / len(ys)
            pos = range(len(d))
            for i, c in enumerate(ys):
                ax.bar([p + i * width for p in pos], d[c], width=width, color=PALETTE[i % 8], label=c, edgecolor="white")
            ax.set_xticks([p + width * (len(ys) - 1) / 2 for p in pos])
            ax.set_xticklabels(d[x].astype(str), rotation=45, ha="right", fontsize=8)
            ax.set_xlabel(x)
            ax.set_ylabel(", ".join(ys))
        else:
            if len(values) < 2:
                plt.close(fig)
                return None
            ax.scatter(df[values[0]], df[values[1]], s=28, color=PALETTE[0], alpha=0.8, edgecolor="white")
            ax.set_xlabel(values[0])
            ax.set_ylabel(values[1])
        if title:
            ax.set_title(title, fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ececec")
        if len(ax.get_legend_handles_labels()[0]) > 1:
            ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        return buf.getvalue()
    except Exception as exc:
        print(f"[export] chart image failed: {exc}")
        return None
    finally:
        plt.close(fig)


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
        main_family = "Helvetica"

        def footer(self):
            self.set_y(-12)
            self.set_font(self.main_family, size=8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 6, f"{self.footer_text}   ·   {self.page_no()}", align="C")

    return _PDF(format="A4")


def to_pdf(
    markdown: str,
    title: str,
    meta: dict | None = None,
    *,
    dataset: dict | None = None,
    filters: str | None = None,
    chart: bytes | None = None,
    caption: str | None = None,
    table: pd.DataFrame | None = None,
    code: str | None = None,
) -> bytes:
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
        family = "Helvetica"
        print("[export] No Bengali font found in data/fonts — Bangla text will be missing in the PDF")
    else:
        try:
            # Force Bengali shaping: lines starting with Latin text would otherwise misplace Bangla vowel signs
            pdf.set_text_shaping(use_shaping_engine=True, script="beng", language="ben")
        except Exception as exc:  # pragma: no cover
            print(f"[export] text shaping unavailable ({exc}); Bangla may render incorrectly")

    pdf.footer_text = "Crop & Weather Advisor"
    pdf.main_family = family
    pdf.add_page()
    w = pdf.epw

    def safe(t: str) -> str:
        return t.encode("latin-1", "replace").decode("latin-1") if family == "Helvetica" else t

    def heading(text: str, size: int = 12):
        pdf.ln(2)
        pdf.set_font(family, "B", size)
        pdf.set_text_color(25, 25, 25)
        pdf.multi_cell(w, 7, safe(text), new_x="LMARGIN", new_y="NEXT")

    def small(text: str):
        pdf.set_font(family, "", 9)
        pdf.set_text_color(90, 90, 90)
        pdf.multi_cell(w, 5, safe(text), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(family, "B", 16)
    pdf.set_text_color(15, 110, 86)
    pdf.multi_cell(w, 9, safe(title), new_x="LMARGIN", new_y="NEXT")
    m = meta or {}
    small(" · ".join(str(v) for v in [m.get("district"), m.get("crop"),
                                      m.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M"), m.get("model")] if v))

    if dataset:
        heading("Dataset", 11)
        for k, v in dataset.items():
            small(f"{k}: {v}")
    if filters:
        heading("Applied filters", 11)
        small(filters)
    if m.get("question"):
        heading("Question", 11)
        pdf.set_font(family, "", 10)
        pdf.set_text_color(30, 30, 30)
        pdf.multi_cell(w, 6, safe(m["question"]), new_x="LMARGIN", new_y="NEXT")

    heading("AI analysis", 11)
    pdf.set_text_color(30, 30, 30)
    for kind, text in _blocks(markdown):
        if kind == "blank":
            pdf.ln(1.5)
            continue
        clean = safe(_clean_inline(text))
        if not clean:
            continue
        if kind in ("h1", "h2", "h3"):
            pdf.set_font(family, "B", 11)
            pdf.multi_cell(w, 6.5, clean, new_x="LMARGIN", new_y="NEXT")
        elif kind == "bullet":
            pdf.set_font(family, "", 10.5)
            y = pdf.get_y()
            pdf.set_fill_color(80, 80, 80)
            pdf.ellipse(pdf.l_margin + 1.2, y + 2.3, 1.5, 1.5, style="F")  # dot (a text bullet breaks font fallback)
            pdf.set_x(pdf.l_margin + 6)
            pdf.multi_cell(w - 6, 6, clean, new_x="LMARGIN", new_y="NEXT")
        else:
            bold = text.strip().startswith("**") and text.strip().endswith("**")
            pdf.set_font(family, "B" if bold else "", 10.5)
            pdf.multi_cell(w, 6, clean, new_x="LMARGIN", new_y="NEXT")

    if chart:
        heading("Chart", 11)
        pdf.image(io.BytesIO(chart), w=w)
        if caption:
            small(caption)
    if table is not None and not table.empty:
        heading("Result table", 11)
        d = table.head(25)
        cols = list(d.columns)[:7]
        col_w = w / len(cols)
        pdf.set_font(family, "B", 8.5)
        pdf.set_fill_color(235, 235, 235)
        for c in cols:
            pdf.cell(col_w, 6, safe(str(c))[:22], border=1, fill=True)
        pdf.ln()
        pdf.set_font(family, "", 8.5)
        for row in d[cols].itertuples(index=False):
            for v in row:
                txt = f"{v:,.2f}" if isinstance(v, float) else str(v)
                pdf.cell(col_w, 5.5, safe(txt)[:22], border=1)
            pdf.ln()
    if code:
        heading("Generated pandas code (sandboxed)", 11)
        pdf.set_font("Courier", "", 8)
        pdf.set_text_color(40, 40, 40)
        for line in code.splitlines():
            pdf.multi_cell(w, 4.2, line.encode("latin-1", "replace").decode("latin-1") or " ", new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


# ----------------------------------------------------------------------------- Word
def _set_run_font(run, size: float | None = None, bold: bool | None = None, color=None, mono: bool = False) -> None:
    from docx.oxml.ns import qn
    from docx.shared import Pt

    face = "Consolas" if mono else "Nirmala UI"
    run.font.name = face
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), face)
    if size:
        run.font.size = Pt(size)
        rpr.append(rpr.makeelement(qn("w:szCs"), {qn("w:val"): str(int(size * 2))}))
    if bold is not None:
        run.bold = bold
        if bold:
            rpr.append(rpr.makeelement(qn("w:bCs"), {}))
    if color is not None:
        run.font.color.rgb = color


def _add_rich(paragraph, text: str, size: float = 11) -> None:
    text = _EMOJI_RE.sub("", text)
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        content = part[2:-2] if bold else part
        content = _ITAL_RE.sub(lambda m: m.group(1) or m.group(2) or "", content)
        _set_run_font(paragraph.add_run(content), size=size, bold=bold)


def to_docx(
    markdown: str,
    title: str,
    meta: dict | None = None,
    *,
    dataset: dict | None = None,
    filters: str | None = None,
    chart: bytes | None = None,
    caption: str | None = None,
    table: pd.DataFrame | None = None,
    code: str | None = None,
) -> bytes:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    for section in doc.sections:
        section.left_margin = section.right_margin = Pt(60)

    def heading(text: str, size: float = 13):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        _set_run_font(p.add_run(text), size=size, bold=True)

    def small(text: str):
        _set_run_font(doc.add_paragraph().add_run(text), size=9, color=RGBColor(0x55, 0x55, 0x55))

    _set_run_font(doc.add_paragraph().add_run(title), size=18, bold=True, color=RGBColor(0x0F, 0x6E, 0x56))
    m = meta or {}
    small(" · ".join(str(v) for v in [m.get("district"), m.get("crop"), m.get("created_at"), m.get("model")] if v))
    if dataset:
        heading("Dataset")
        for k, v in dataset.items():
            small(f"{k}: {v}")
    if filters:
        heading("Applied filters")
        small(filters)
    if m.get("question"):
        heading("Question")
        _add_rich(doc.add_paragraph(), m["question"])

    heading("AI analysis")
    for kind, text in _blocks(markdown):
        if kind == "blank":
            continue
        if kind in ("h1", "h2", "h3"):
            p = doc.add_paragraph()
            _set_run_font(p.add_run(_clean_inline(text)), size=12, bold=True)
        elif kind == "bullet":
            _add_rich(doc.add_paragraph(style="List Bullet"), text)
        elif kind == "number":
            _add_rich(doc.add_paragraph(style="List Number"), re.sub(r"^\d+\.\s*", "", text))
        else:
            _add_rich(doc.add_paragraph(), text)

    if chart:
        heading("Chart")
        doc.add_picture(io.BytesIO(chart), width=Inches(6.2))
        if caption:
            small(caption)
    if table is not None and not table.empty:
        heading("Result table")
        d = table.head(30)
        cols = list(d.columns)[:8]
        t = doc.add_table(rows=1, cols=len(cols))
        t.style = "Light Grid Accent 1"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, c in enumerate(cols):
            cell = t.rows[0].cells[i]
            cell.text = ""
            _set_run_font(cell.paragraphs[0].add_run(str(c)), size=9, bold=True)
            shade = OxmlElement("w:shd")
            shade.set(qn("w:val"), "clear")
            shade.set(qn("w:fill"), "E8F1FB")
            cell._tc.get_or_add_tcPr().append(shade)
        for row in d[cols].itertuples(index=False):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                txt = f"{v:,.2f}" if isinstance(v, float) else str(v)
                _set_run_font(cells[i].paragraphs[0].add_run(txt), size=9)
    if code:
        heading("Generated pandas code (sandboxed)")
        for line in code.splitlines():
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            _set_run_font(p.add_run(line or " "), size=8.5, mono=True)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
