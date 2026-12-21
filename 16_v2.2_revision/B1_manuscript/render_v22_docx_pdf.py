"""Render CellPerturb-Audit v2.2 Markdown documents to full-black Times New Roman .docx and Word-exported .pdf.

Enforces clean academic formatting:
  - Font: Times New Roman throughout (body 11 pt, tables 8.5 pt, headings bold black)
  - Color: Strict pure black RGB(0, 0, 0) on all text, headings, legends, and borders
  - Margins: 0.85 in top/bottom, 0.85 in left/right (clean compact preprint layout)
  - Footer: Centered page number only (no header clutter)
  - Tables: Clean academic booktabs-style horizontal rules (top, header-bottom, bottom)
  - Embedded figures: Centered at 6.5 in width with bold+regular self-contained legend
  - PDF export: Direct Microsoft Word COM export (SaveAs FileFormat=17) for crisp vector text
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

BLACK = RGBColor(0x00, 0x00, 0x00)


def _set_run_tnr_black(run, size_pt: float | None = None, bold: bool | None = None, italic: bool | None = None) -> None:
    run.font.name = "Times New Roman"
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:cs"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.color.rgb = BLACK
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def _add_formatted_runs(para, text: str, base_pt: float = 10.5, base_bold: bool = False, base_italic: bool = False) -> None:
    """Render **bold**, *italic*, `code`, and ^sup^ cleanly in pure black Times New Roman (supports nested styles)."""
    pattern = r"(\*\*(?:(?!\*\*).)+\*\*|\*[^*]+\*|`[^`]+`|\^[^^]+\^)"
    for tok in re.split(pattern, text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            _add_formatted_runs(para, tok[2:-2], base_pt=base_pt, base_bold=True, base_italic=base_italic)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            _add_formatted_runs(para, tok[1:-1], base_pt=base_pt, base_bold=base_bold, base_italic=True)
        elif tok.startswith("`") and tok.endswith("`"):
            r = para.add_run(tok[1:-1])
            _set_run_tnr_black(r, size_pt=base_pt - 0.5, bold=base_bold, italic=base_italic)
        elif tok.startswith("^") and tok.endswith("^"):
            r = para.add_run(tok[1:-1])
            _set_run_tnr_black(r, size_pt=base_pt, bold=base_bold, italic=base_italic)
            r.font.superscript = True
        else:
            r = para.add_run(tok.replace(r"\*", "*"))
            _set_run_tnr_black(r, size_pt=base_pt, bold=base_bold, italic=base_italic)


def _add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r_pre = p.add_run()
    _set_run_tnr_black(r_pre, size_pt=9.5)
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    r_pre._r.extend([fld1, instr, fld2, fld3])


def _set_table_booktabs(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>"
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="none"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_row_bottom_border(row, sz: int = 6) -> None:
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            f"<w:tcBorders {nsdecls('w')}>"
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'
            "</w:tcBorders>"
        )
        tcPr.append(tcBorders)


def _set_cell_margins(cell, top: int = 50, bottom: int = 50, left: int = 65, right: int = 65) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f"<w:tcMar {nsdecls('w')}>"
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        "</w:tcMar>"
    )
    tcPr.append(tcMar)


def render_md_to_docx(md_path: Path, docx_path: Path, fig_dir: Path | None = None, embed_figures: bool = True) -> None:
    doc = Document()
    doc.core_properties.author = "Rashid Kadayil; Sivaranjani Chanemougame"
    doc.core_properties.title = (
        "CellPerturb-Audit: A Validated Four-Layer Framework and Reliability Audit "
        "of Cellular Perturbation Models Across External Human Perturb-seq Cohorts"
    )
    if "supplementary" in md_path.name.lower():
        doc.core_properties.title = "Supplementary Material — " + doc.core_properties.title
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        sec.different_first_page_header_footer = False
        _add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.space_after = Pt(4.5)
    normal.paragraph_format.line_spacing = 1.15

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        s = raw.strip()
        if not s or s == "---":
            i += 1
            continue

        if s == "<!-- PAGEBREAK -->":
            doc.add_page_break()
            i += 1
            continue

        # Embedded figure ![Caption](filename.png)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img and embed_figures:
            cap, fname = m_img.group(1), unquote(m_img.group(2))
            base_dir = fig_dir if fig_dir is not None else md_path.parent
            img_p = base_dir / Path(fname).name
            if not img_p.exists():
                img_p = md_path.parent / fname
            if img_p.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(8)
                p_img.paragraph_format.space_after = Pt(3)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(img_p), width=Inches(6.55))
                if cap:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p_cap.paragraph_format.space_after = Pt(9)
                    p_cap.paragraph_format.line_spacing = 1.08
                    _add_formatted_runs(p_cap, cap, base_pt=9.0)
            i += 1
            continue

        # Headings (always pure black TNR)
        if raw.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, raw[2:].strip(), base_pt=15.0, base_bold=True)
            i += 1
            continue
        if raw.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(11)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, raw[3:].strip(), base_pt=12.0, base_bold=True)
            i += 1
            continue
        if raw.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, raw[4:].strip(), base_pt=10.5, base_bold=True)
            i += 1
            continue

        # Tables
        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows = [[c.strip() for c in r.strip("|").split("|")] for r in tbl_lines]
            rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
            if rows:
                ncols = max(len(r) for r in rows)
                t = doc.add_table(rows=len(rows), cols=ncols)
                t.autofit = True
                _set_table_booktabs(t)
                for ri, rdata in enumerate(rows):
                    row = t.rows[ri]
                    # Prevent row split across pages
                    trPr = row._tr.get_or_add_trPr()
                    trPr.append(OxmlElement("w:cantSplit"))
                    if ri == 0:
                        trPr.append(OxmlElement("w:tblHeader"))
                    for ci in range(ncols):
                        val = rdata[ci] if ci < len(rdata) else ""
                        cell = row.cells[ci]
                        _set_cell_margins(cell, top=42, bottom=42, left=55, right=55)
                        cp = cell.paragraphs[0]
                        cp.paragraph_format.space_before = Pt(0)
                        cp.paragraph_format.space_after = Pt(0)
                        cp.paragraph_format.line_spacing = 1.05
                        _add_formatted_runs(cp, val, base_pt=8.0, base_bold=(ri == 0))
                    if ri == 0:
                        _set_row_bottom_border(row, sz=6)
                sp = doc.add_paragraph()
                sp.paragraph_format.space_after = Pt(4)
            continue

        # Bullets / numbered items
        if re.match(r"^[-*]\s+", s):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.14)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.12
            _add_formatted_runs(p, "•  " + re.sub(r"^[-*]\s+", "", s), base_pt=10.0)
            i += 1
            continue
        m_num = re.match(r"^(\d+\.)\s+(.*)$", s)
        if m_num:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.2)
            p.paragraph_format.space_after = Pt(3.5)
            p.paragraph_format.line_spacing = 1.12
            _add_formatted_runs(p, f"**{m_num.group(1)}** {m_num.group(2)}", base_pt=10.0)
            i += 1
            continue

        # Table captions & figure legends (compact, clean)
        if s.startswith("**Table ") or s.startswith("**Figure "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(3.5)
            p.paragraph_format.line_spacing = 1.08
            if s.startswith("**Table "):
                p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, s, base_pt=9.2)
            i += 1
            continue

        # Regular paragraph (justified academic body, or left-aligned references)
        p = doc.add_paragraph()
        if s.startswith("[") and re.match(r"^\[\d+\]\s", s):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Inches(0.32)
            p.paragraph_format.first_line_indent = Inches(-0.32)
            p.paragraph_format.space_after = Pt(2.6)
            p.paragraph_format.line_spacing = 1.05
            _add_formatted_runs(p, s, base_pt=8.8)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(4.5)
            p.paragraph_format.line_spacing = 1.14
            _add_formatted_runs(p, s, base_pt=10.3)
        i += 1

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))
    print(f"[DOCX] Saved {docx_path}")


def convert_docx_to_pdf_word(docx_path: Path, pdf_path: Path) -> None:
    """Convert .docx to .pdf using Microsoft Word COM (FileFormat=17 wdFormatPDF)."""
    import win32com.client  # type: ignore

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(docx_path.resolve()))
        doc.SaveAs(str(pdf_path.resolve()), FileFormat=17)
        doc.Close(False)
    finally:
        word.Quit()
    print(f"[PDF]  Saved {pdf_path}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python render_v22_docx_pdf.py <in.md> <out.docx> <out.pdf> [fig_dir]")
        sys.exit(2)
    in_md = Path(sys.argv[1])
    out_docx = Path(sys.argv[2])
    out_pdf = Path(sys.argv[3])
    fdir = Path(sys.argv[4]) if len(sys.argv) >= 5 else None
    render_md_to_docx(in_md, out_docx, fig_dir=fdir)
    convert_docx_to_pdf_word(out_docx, out_pdf)
