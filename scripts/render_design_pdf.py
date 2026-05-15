#!/usr/bin/env python3
"""Render DESIGN.md to DESIGN.pdf with TIDE branding.

Handles the subset of Markdown used in DESIGN.md: H1/H2/H3 headings, paragraphs,
fenced code blocks, pipe tables, bullet lists, inline `code`, **bold**, *italic*.

Re-run after editing DESIGN.md.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
from fpdf import FPDF

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_MD = REPO_ROOT / "DESIGN.md"
DESIGN_PDF = REPO_ROOT / "DESIGN.pdf"

# DejaVu Sans is a Unicode-capable TTF that ships with matplotlib. Using it
# avoids the limited glyph coverage of fpdf2's built-in PDF core fonts.
_TTF_DIR = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
SANS_FONTS = {
    "": _TTF_DIR / "DejaVuSans.ttf",
    "B": _TTF_DIR / "DejaVuSans-Bold.ttf",
    "I": _TTF_DIR / "DejaVuSans-Oblique.ttf",
    "BI": _TTF_DIR / "DejaVuSans-BoldOblique.ttf",
}
MONO_FONTS = {
    "": _TTF_DIR / "DejaVuSansMono.ttf",
    "B": _TTF_DIR / "DejaVuSansMono-Bold.ttf",
}

ACCENT = (26, 58, 92)        # _ACCENT in tide/report.py
SUBTLE = (102, 102, 102)
BODY = (45, 45, 45)
CODE_BG = (244, 246, 248)
RULE = (204, 204, 204)
TABLE_BORDER = (180, 180, 180)


class TidePDF(FPDF):
    """A4-ish letter, with TIDE header + page-numbered footer."""

    def __init__(self) -> None:
        super().__init__(format="letter", unit="pt")
        self.set_auto_page_break(auto=True, margin=72)
        self.set_margins(left=64, top=86, right=64)
        for style, fname in SANS_FONTS.items():
            self.add_font("Sans", style=style, fname=str(fname))
        for style, fname in MONO_FONTS.items():
            self.add_font("Mono", style=style, fname=str(fname))
        self.toc_entries: list[tuple[int, str, int]] = []  # (level, title, page)

    # ----- header / footer -----

    def header(self) -> None:
        self.set_y(28)
        self.set_font("Sans", "B", 16)
        self.set_text_color(*ACCENT)
        self.cell(0, 14, "TIDE", new_x="LEFT", new_y="NEXT", align="L")
        self.set_y(46)
        self.set_font("Sans", "", 8)
        self.set_text_color(*SUBTLE)
        self.cell(0, 10, "Throughput x Interactivity Density Envelope",
                  new_x="LEFT", new_y="NEXT", align="L")
        # Right side: doc title
        self.set_y(28)
        self.set_font("Sans", "B", 12)
        self.set_text_color(*ACCENT)
        self.cell(0, 14, "Design & Methodology", new_x="LMARGIN", new_y="NEXT", align="R")
        # Rule
        self.set_draw_color(*RULE)
        self.set_line_width(0.5)
        self.line(64, 66, self.w - 64, 66)
        self.set_y(86)
        self.set_text_color(*BODY)

    def footer(self) -> None:
        self.set_y(-40)
        self.set_font("Sans", "", 8)
        self.set_text_color(*SUBTLE)
        self.cell(0, 10, "tide benchmark  -  apache-2.0", align="L")
        self.set_y(-40)
        self.cell(0, 10, f"Page {self.page_no()}", align="R")
        self.set_text_color(*BODY)

    # ----- semantic block renderers -----

    def heading(self, level: int, text: str) -> None:
        if level == 1:
            self.ln(8)
            self.set_font("Sans", "B", 22)
            self.set_text_color(*ACCENT)
            self.multi_cell(0, 26, _strip_md_inline(text), new_x="LMARGIN", new_y="NEXT")
            self.ln(2)
        elif level == 2:
            self.ln(14)
            self.set_font("Sans", "B", 14)
            self.set_text_color(*ACCENT)
            self.multi_cell(0, 18, _strip_md_inline(text), new_x="LMARGIN", new_y="NEXT")
            self.ln(2)
        else:  # level 3+
            self.ln(8)
            self.set_font("Sans", "B", 11)
            self.set_text_color(*BODY)
            self.multi_cell(0, 14, _strip_md_inline(text), new_x="LMARGIN", new_y="NEXT")
            self.ln(1)
        self.toc_entries.append((level, _strip_md_inline(text), self.page_no()))

    def paragraph(self, text: str) -> None:
        self.set_font("Sans", "", 10)
        self.set_text_color(*BODY)
        self.multi_cell(0, 14, _strip_md_inline(text),
                        new_x="LMARGIN", new_y="NEXT")
        self.ln(6)

    def bullet(self, text: str) -> None:
        self.set_font("Sans", "", 10)
        self.set_text_color(*BODY)
        x_start = self.get_x()
        y_start = self.get_y()
        # Bullet glyph
        self.cell(16, 14, "  •", new_x="RIGHT", new_y="TOP")
        # Body, indented, with wrapped width
        bullet_indent = 20
        avail = self.w - self.l_margin - self.r_margin - bullet_indent
        self.set_x(self.l_margin + bullet_indent)
        self.multi_cell(avail, 14, _strip_md_inline(text),
                        new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def code_block(self, code: str) -> None:
        self.ln(2)
        self.set_font("Mono", "", 9)
        lines = code.rstrip().split("\n")
        line_h = 12
        pad_x = 8
        pad_y = 6
        block_h = pad_y * 2 + line_h * len(lines)
        # background
        self.set_fill_color(*CODE_BG)
        self.set_draw_color(*CODE_BG)
        x0 = self.l_margin
        y0 = self.get_y()
        # Page break check
        if y0 + block_h > self.h - 40:
            self.add_page()
            y0 = self.get_y()
        block_w = self.w - self.l_margin - self.r_margin
        self.rect(x0, y0, block_w, block_h, style="F")
        self.set_text_color(*BODY)
        for i, line in enumerate(lines):
            self.set_xy(x0 + pad_x, y0 + pad_y + i * line_h)
            self.cell(block_w - 2 * pad_x, line_h, line)
        self.set_y(y0 + block_h)
        self.ln(8)

    def table(self, header: list[str], rows: list[list[str]]) -> None:
        self.ln(2)
        self.set_font("Sans", "", 9)
        n_cols = len(header)
        block_w = self.w - self.l_margin - self.r_margin
        # Compute column widths proportional to max content length
        widths = _column_widths(header, rows, block_w)
        row_h = 16
        # Header row
        self.set_fill_color(*ACCENT)
        self.set_text_color(255, 255, 255)
        self.set_font("Sans", "B", 9)
        for w, cell in zip(widths, header):
            self.cell(w, row_h, _strip_md_inline(cell), border=0, align="L", fill=True)
        self.ln(row_h)
        # Body rows
        self.set_font("Sans", "", 9)
        self.set_text_color(*BODY)
        self.set_draw_color(*TABLE_BORDER)
        for ri, row in enumerate(rows):
            fill = (ri % 2 == 1)
            if fill:
                self.set_fill_color(248, 250, 252)
            for w, cell in zip(widths, row):
                self.cell(w, row_h, _strip_md_inline(cell), border="B", align="L", fill=fill)
            self.ln(row_h)
        self.ln(8)


# ----- markdown helpers -----


_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_CODE = re.compile(r"`([^`]+)`")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def _strip_md_inline(text: str) -> str:
    """Strip inline markdown markers, keeping only the visible text."""
    text = _LINK.sub(r"\1", text)
    text = _BOLD.sub(r"\1", text)
    text = _ITALIC.sub(r"\1", text)
    text = _CODE.sub(r"\1", text)
    return text


def _column_widths(header: list[str], rows: list[list[str]], total: float) -> list[float]:
    """Proportional widths from max content length per column."""
    max_lens = [len(_strip_md_inline(h)) for h in header]
    for row in rows:
        for c, cell in enumerate(row):
            max_lens[c] = max(max_lens[c], len(_strip_md_inline(cell)))
    total_chars = sum(max_lens) or 1
    return [max(60.0, total * (n / total_chars)) for n in max_lens]


# ----- markdown parser -----


def _parse_markdown(md: str) -> list[tuple[str, object]]:
    """Parse into a sequence of (kind, payload) blocks.

    kinds: ("h", (level, text)), ("p", text), ("ul", text),
           ("code", code), ("table", (header, rows))
    """
    blocks: list[tuple[str, object]] = []
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        # Heading
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            blocks.append(("h", (level, m.group(2))))
            i += 1
            continue
        # Fenced code block
        if line.startswith("```"):
            j = i + 1
            code_lines = []
            while j < len(lines) and not lines[j].startswith("```"):
                code_lines.append(lines[j])
                j += 1
            blocks.append(("code", "\n".join(code_lines)))
            i = j + 1
            continue
        # Table (pipe-separated, with a divider row)
        if "|" in line and i + 1 < len(lines) and re.match(r"^\s*\|?[-:\s|]+\|?\s*$", lines[i + 1]):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            j = i + 2
            rows = []
            while j < len(lines) and "|" in lines[j]:
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            blocks.append(("table", (header, rows)))
            i = j
            continue
        # Bullet list (one item per block to keep it simple)
        if re.match(r"^\s*[-*]\s+", line):
            text = re.sub(r"^\s*[-*]\s+", "", line)
            # Continuation lines: indented or blank-separated
            j = i + 1
            while j < len(lines) and lines[j].startswith("  ") and not re.match(r"^\s*[-*]\s+", lines[j]):
                text += " " + lines[j].strip()
                j += 1
            blocks.append(("ul", text))
            i = j
            continue
        # Paragraph: accumulate until blank line, heading, list, code fence, or table
        para = [line]
        j = i + 1
        while j < len(lines):
            nxt = lines[j]
            if not nxt.strip():
                break
            if re.match(r"^#{1,6}\s+", nxt):
                break
            if nxt.startswith("```"):
                break
            if re.match(r"^\s*[-*]\s+", nxt):
                break
            if "|" in nxt and j + 1 < len(lines) and re.match(r"^\s*\|?[-:\s|]+\|?\s*$", lines[j + 1]):
                break
            para.append(nxt)
            j += 1
        blocks.append(("p", " ".join(p.strip() for p in para)))
        i = j

    return blocks


# ----- main -----


def main() -> int:
    if not DESIGN_MD.exists():
        print(f"DESIGN.md not found at {DESIGN_MD}", file=sys.stderr)
        return 1

    blocks = _parse_markdown(DESIGN_MD.read_text())
    pdf = TidePDF()
    pdf.add_page()

    for kind, payload in blocks:
        if kind == "h":
            level, text = payload
            pdf.heading(level, text)
        elif kind == "p":
            pdf.paragraph(payload)
        elif kind == "ul":
            pdf.bullet(payload)
        elif kind == "code":
            pdf.code_block(payload)
        elif kind == "table":
            header, rows = payload
            pdf.table(header, rows)

    pdf.output(str(DESIGN_PDF))
    size = DESIGN_PDF.stat().st_size
    print(f"Wrote {DESIGN_PDF} ({size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
