
import os
import re
import csv
import pymupdf

from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table
from pptx import Presentation
from openpyxl import load_workbook


def clean_text(text):
    """Clean text without removing paragraph boundaries."""
    if not text:
        return ""

    lines = []

    for line in str(text).splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            lines.append(line)

    return "\n".join(lines).strip()


# ---------------- PDF ----------------

def extract_pdf(file_path):
    pages = []

    with pymupdf.open(file_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = clean_text(page.get_text("text"))

            if text:
                pages.append({
                    "text": text,
                    "page": page_number
                })

    return pages


# ---------------- DOCX ----------------

def extract_docx(file_path):
    document = Document(file_path)
    text_parts = []

    # Preserve the original order of paragraphs and tables.
    for element in document.element.body:

        if element.tag.endswith("}p"):
            paragraph = Paragraph(element, document)
            text = clean_text(paragraph.text)

            if text:
                text_parts.append(text)

        elif element.tag.endswith("}tbl"):
            table = Table(element, document)

            for row in table.rows:
                values = []

                for cell in row.cells:
                    value = clean_text(cell.text)
                    if value:
                        values.append(value)

                if values:
                    text_parts.append(" | ".join(values))

    full_text = "\n\n".join(text_parts)

    return [{"text": full_text, "page": 1}] if full_text else []


# ---------------- TXT ----------------

def extract_txt(file_path):
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with open(file_path, "r", encoding=encoding) as file:
                text = clean_text(file.read())

            return [{"text": text, "page": 1}] if text else []

        except UnicodeDecodeError:
            continue

    return []


# ---------------- PPTX ----------------

def extract_pptx(file_path):
    presentation = Presentation(file_path)
    pages = []

    for slide_number, slide in enumerate(presentation.slides, start=1):
        slide_parts = []

        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text = clean_text(shape.text)

                if text:
                    slide_parts.append(text)

        text = "\n".join(slide_parts)

        if text:
            pages.append({
                "text": text,
                "page": slide_number
            })

    return pages


# ---------------- XLSX ----------------

def extract_xlsx(file_path):
    workbook = load_workbook(
        file_path,
        read_only=True,
        data_only=True
    )

    pages = []

    try:
        for sheet_number, sheet in enumerate(workbook.worksheets, start=1):
            rows = []

            for row in sheet.iter_rows(values_only=True):
                values = [
                    str(value).strip()
                    for value in row
                    if value is not None and str(value).strip()
                ]

                if values:
                    rows.append(" | ".join(values))

            if rows:
                pages.append({
                    "text": "\n".join(rows),
                    "page": sheet_number
                })
    finally:
        workbook.close()

    return pages


# ---------------- CSV ----------------

def extract_csv(file_path):
    rows = []

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with open(
                file_path,
                "r",
                encoding=encoding,
                newline=""
            ) as file:
                reader = csv.reader(file)

                for row in reader:
                    values = [
                        str(value).strip()
                        for value in row
                        if str(value).strip()
                    ]

                    if values:
                        rows.append(" | ".join(values))

            break

        except UnicodeDecodeError:
            rows = []

    text = "\n".join(rows)

    return [{"text": text, "page": 1}] if text else []


# ---------------- MARKDOWN ----------------

def extract_md(file_path):
    with open(file_path, "r", encoding="utf-8-sig") as file:
        text = file.read()

    # Preserve headings and paragraph structure.
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^\s*[-*+]\s+", "- ", text, flags=re.MULTILINE)

    text = clean_text(text)

    return [{"text": text, "page": 1}] if text else []


# ---------------- MAIN EXTRACTOR ----------------

def extract_text_from_file(file_path):
    extension = os.path.splitext(file_path)[1].lower()

    extractors = {
        ".pdf": extract_pdf,
        ".docx": extract_docx,
        ".txt": extract_txt,
        ".pptx": extract_pptx,
        ".xlsx": extract_xlsx,
        ".csv": extract_csv,
        ".md": extract_md
    }

    extractor = extractors.get(extension)

    if not extractor:
        raise ValueError(f"Unsupported file type: {extension}")

    return extractor(file_path)


# Backward compatibility for older test scripts.
def extract_text_from_pdf(file_path):
    return extract_text_from_file(file_path)