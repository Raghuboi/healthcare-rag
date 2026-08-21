"""Build the submission Word document from the reviewed Markdown memo."""

from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Inches, Pt


def _add_table(document: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    width = max(len(row) for row in rows)
    table = document.add_table(rows=1, cols=width, style="Table Grid")
    for index, value in enumerate(rows[0]):
        table.rows[0].cells[index].text = value
        for run in table.rows[0].cells[index].paragraphs[0].runs:
            run.bold = True
    has_separator = len(rows) > 1 and all(
        not cell.replace("-", "").replace(":", "").strip() for cell in rows[1]
    )
    for row in rows[2:] if has_separator else rows[1:]:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = value


def build_document(source: Path, target: Path) -> None:
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    styles = document.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(10.5)
    for heading in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        styles[heading].font.name = "Aptos Display"

    lines = source.read_text().splitlines()
    table_rows: list[list[str]] = []

    def flush_table() -> None:
        nonlocal table_rows
        _add_table(document, table_rows)
        table_rows = []

    for raw in lines:
        line = raw.strip()
        if line.startswith("|") and line.endswith("|"):
            table_rows.append([cell.strip() for cell in line.strip("|").split("|")])
            continue
        flush_table()
        if not line:
            continue
        if line.startswith("# "):
            document.add_heading(line[2:], 0)
        elif line.startswith("## "):
            document.add_heading(line[3:], 1)
        elif line.startswith("### "):
            document.add_heading(line[4:], 2)
        elif line.startswith("#### "):
            document.add_heading(line[5:], 3)
        elif line.startswith("- "):
            document.add_paragraph(line[2:], style="List Bullet")
        elif len(line) > 3 and line[0].isdigit() and ". " in line[:4]:
            document.add_paragraph(line.split(". ", 1)[1], style="List Number")
        elif line.startswith("```"):
            continue
        else:
            paragraph = document.add_paragraph()
            parts = line.split("**")
            for index, part in enumerate(parts):
                run = paragraph.add_run(part.replace("`", ""))
                run.bold = index % 2 == 1
    flush_table()

    footer = section.footer.paragraphs[0]
    footer.alignment = 2
    footer.add_run("Healthcare RAG technical write-up")
    footer.add_run().add_break(WD_BREAK.LINE)

    target.parent.mkdir(parents=True, exist_ok=True)
    document.save(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    build_document(args.source, args.target)


if __name__ == "__main__":
    main()
