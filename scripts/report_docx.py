"""The report as Word and PDF in the submission format, with its page count.

    python scripts/report_docx.py [--pdf]

Converts docs/report_draft.md with pandoc into results/report_draft.docx:
Arial 12, 1.5 line spacing for the text (table cells single-spaced),
one-inch margins (the course's format), figures from results/figures/, a
linked list of contents on the first page and a page number on every page.
With --pdf, the script saves docs/report_draft.pdf and prints
page counts with and without references. The body must be 8 to 20 pages.
Needs pandoc and python-docx (and LibreOffice and pdftotext for --pdf);
none of them is part of setup.cmd. On the training PC: pandoc 3.12.1 and
LibreOffice 26.2.6 unpacked under %LOCALAPPDATA%\\Programs (put
pandoc-3.12.1 and LibreOffice-26.2.6\\program on PATH), python-docx in
.venv, pdftotext from Git Bash.
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "report_draft.md"
OUT = ROOT / "results" / "report_draft.docx"


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def arial(rpr) -> None:
    """Arial in every font slot of a run-properties element, and no theme font overriding it."""
    from docx.oxml import OxmlElement
    fonts = rpr.find(W + "rFonts")
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for k in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(W + k, None)
    for k in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(W + k, "Arial")


def reference_doc(path: Path) -> None:
    """pandoc's default styles, set to Arial 12, 1.5 spacing and one-inch margins."""
    from docx import Document
    from docx.shared import Inches, Pt

    subprocess.run(["pandoc", "-o", str(path), "--print-default-data-file", "reference.docx"], check=True)
    doc = Document(str(path))
    for style in doc.styles:
        if not hasattr(style, "font") or style.font is None:
            continue
        style.font.name = "Arial"
        arial(style.element.get_or_add_rPr())
        if style.name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text"):
            style.font.size = Pt(12)
        if hasattr(style, "paragraph_format") and not style.name.startswith(("Heading", "Title")):
            style.paragraph_format.line_spacing = 1.5
    defaults = doc.styles.element.find(W + "docDefaults")
    if defaults is not None and defaults.find(W + "rPrDefault") is not None:
        rpr = defaults.find(W + "rPrDefault").find(W + "rPr")
        if rpr is not None:
            arial(rpr)
    for section in doc.sections:
        section.top_margin = section.bottom_margin = Inches(1)
        section.left_margin = section.right_margin = Inches(1)
    doc.save(str(path))


def element(tag: str, **attributes):
    """A WordprocessingML element; its attributes are given without the ``w:`` prefix."""
    from docx.oxml import OxmlElement
    e = OxmlElement(tag)
    for name, value in attributes.items():
        e.set(W + name, str(value))
    return e


def add_field(par, instruction: str, size: int, bold: bool = False) -> None:
    """Append a field (PAGE or PAGEREF) that shows a page number."""
    from docx.shared import Pt
    for part in ("begin", "instruction", "separate", "shown", "end"):
        run = par.add_run("1" if part == "shown" else "")
        run.font.size, run.bold = Pt(size), bold
        if part == "instruction":
            text = element("w:instrText")
            text.text = f" {instruction} "
            text.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            run._r.append(text)
        elif part != "shown":
            run._r.append(element("w:fldChar", fldCharType=part))


def add_contents(doc) -> None:
    """List the sections with links and page numbers on the first page; section 1 starts on the next page."""
    from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
    from docx.shared import Inches, Pt, RGBColor
    heads = [p for p in doc.paragraphs if p.style.name in ("Heading 2", "Heading 3")]
    title = heads[0].insert_paragraph_before("", style="Body Text")
    run = title.add_run("Contents")
    run.bold, run.font.size, run.font.color.rgb = True, Pt(14), RGBColor(0x4F, 0x81, 0xBD)
    title.paragraph_format.space_before, title.paragraph_format.space_after = Pt(6), Pt(2)
    for k, head in enumerate(heads):
        mark, sub = f"_Toc9{k:03d}", head.style.name == "Heading 3"
        head._p.insert(0 if head._p.pPr is None else 1, element("w:bookmarkStart", id=9000 + k, name=mark))
        head._p.append(element("w:bookmarkEnd", id=9000 + k))
        line = heads[0].insert_paragraph_before("", style="Body Text")
        fmt = line.paragraph_format
        fmt.line_spacing, fmt.left_indent = 1.0, Inches(0.3 if sub else 0)
        fmt.space_before, fmt.space_after = Pt(0 if sub else 2), Pt(1)
        fmt.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        size = 10 if sub else 11
        run = line.add_run(head.text + "\t")
        run.font.size, run.bold = Pt(size), not sub
        add_field(line, f"PAGEREF {mark} \\h", size, not sub)
        link = element("w:hyperlink", anchor=mark, history=1)
        for r in line.runs:
            link.append(r._r)
        line._p.append(link)
    next(h for h in heads if h.text.startswith("1.")).paragraph_format.page_break_before = True


def add_page_numbers(doc) -> None:
    """The page number, centred at the bottom of every page."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches
    for section in doc.sections:
        section.footer_distance = Inches(0.5)
        par = section.footer.paragraphs[0]
        par.alignment, par.paragraph_format.line_spacing = WD_ALIGN_PARAGRAPH.CENTER, 1.0
        add_field(par, "PAGE", 11)


def fill_contents(path: Path, pdf: Path) -> None:
    """Write the PDF's page numbers into the contents, for Word, which does not update them when it opens a file."""
    from docx import Document
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    shown = dict(re.findall(r"^\s*(\S.*?)\s*\.{4,}\s*(\d+)\s*$", text.split("\f")[0], re.M))
    doc = Document(str(path))
    for link in doc.element.body.iter(W + "hyperlink"):
        if (link.get(W + "anchor") or "").startswith("_Toc9"):
            texts = list(link.iter(W + "t"))
            texts[-1].text = shown[" ".join(texts[0].text.split())]
    doc.save(str(path))


def format_report(path: Path) -> None:
    """Add the contents and page numbers; keep short tables, section openings and figure captions together."""
    from docx import Document
    doc = Document(str(path))
    add_contents(doc)
    add_page_numbers(doc)
    for par in doc.paragraphs:
        if par.style.name == "First Paragraph":
            par.paragraph_format.keep_together = True
        if par._p.xpath(".//w:drawing"):
            par.paragraph_format.keep_with_next = True
    for table in doc.tables:
        for i, row in enumerate(table.rows):
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.line_spacing = 1.0
                    par.paragraph_format.keep_with_next = i < len(table.rows) - 1
    doc.save(str(path))


def page_counts(pdf: Path) -> tuple[int, int | None, int]:
    """Total pages, the page on which the References heading starts, and the page on which the body ends."""
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    ref = next((i + 1 for i, p in enumerate(pages) if re.search(r"^\s*References\s*$", p, re.M)), None)
    if ref is None:
        return len(pages), None, len(pages)
    # Body text above the heading on its page means the body runs onto that page.
    above = re.split(r"^\s*References\s*$", pages[ref - 1], maxsplit=1, flags=re.M)[0]
    return len(pages), ref, ref if above.strip() else ref - 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", action="store_true", help="also write the PDF (LibreOffice) and count pages")
    a = ap.parse_args(argv)
    if not shutil.which("pandoc"):
        sys.exit("pandoc is not installed")
    with tempfile.TemporaryDirectory() as d:
        ref = Path(d) / "reference.docx"
        reference_doc(ref)
        # No implicit figures: the alt text stays alt text; the report writes its own captions.
        subprocess.run(["pandoc", str(SOURCE), "-f", "markdown-implicit_figures", "-o", str(OUT),
                        "--reference-doc", str(ref), "--resource-path", str(SOURCE.parent)], check=True)
    format_report(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")
    if a.pdf:
        office = shutil.which("soffice") or shutil.which("libreoffice")
        if not office:
            sys.exit("LibreOffice is not installed")
        subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", str(SOURCE.parent), str(OUT)],
                       check=True, capture_output=True)
        pdf = SOURCE.with_suffix(".pdf")
        fill_contents(OUT, pdf)
        total, ref_page, end = page_counts(pdf)
        body = (ref_page - 1) if ref_page else total
        print(f"wrote {pdf.relative_to(ROOT)}: {total} pages; {body} before the references page, and the body "
              f"ends on page {end} (the limit is 8 to 20 pages without the references)")


if __name__ == "__main__":
    main()
