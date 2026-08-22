"""Submission document generator tests."""

from docx import Document

from scripts.build_submission_docx import _add_table


def test_table_without_markdown_separator_keeps_first_data_row() -> None:
    document = Document()
    _add_table(document, [["Header"], ["Only data row"]])
    assert len(document.tables[0].rows) == 2
    assert document.tables[0].rows[1].cells[0].text == "Only data row"


def test_table_with_markdown_separator_omits_separator() -> None:
    document = Document()
    _add_table(document, [["Header"], ["---"], ["Data"]])
    assert len(document.tables[0].rows) == 2
    assert document.tables[0].rows[1].cells[0].text == "Data"
