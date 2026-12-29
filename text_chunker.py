
import re


def is_heading(text):
    """Identify likely document headings."""
    text = text.strip()

    if not text or len(text) > 100:
        return False

    if text.startswith("#"):
        return True

    if re.match(
        r"^(chapter|unit|module|section)\s+[\w.-]+",
        text,
        re.IGNORECASE
    ):
        return True

    if text.endswith(":") and len(text.split()) <= 12:
        return True

    if text.isupper() and len(text.split()) <= 12:
        return True

    return False


def split_long_paragraph(paragraph, chunk_size):
    """Split long paragraphs near sentence boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())

    parts = []
    current = ""

    for sentence in sentences:
        if not sentence:
            continue

        if len(sentence) > chunk_size:
            if current:
                parts.append(current)
                current = ""

            for start in range(0, len(sentence), chunk_size):
                parts.append(sentence[start:start + chunk_size])

        elif not current:
            current = sentence

        elif len(current) + len(sentence) + 1 <= chunk_size:
            current += " " + sentence

        else:
            parts.append(current)
            current = sentence

    if current:
        parts.append(current)

    return parts


def create_chunks(pages, chunk_size=1500, overlap=100):
    """
    Create paragraph-aware chunks.

    Retains page and section metadata.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size.")

    chunks = []

    for page in pages:
        text = page.get("text", "")
        page_number = page.get("page", "Unknown")

        if not text.strip():
            continue

        paragraphs = [
            p.strip()
            for p in re.split(r"\n\s*\n|\n", text)
            if p.strip()
        ]

        current_parts = []
        current_length = 0
        current_section = "General"

        def save_chunk():
            nonlocal current_parts, current_length

            if not current_parts:
                return

            chunk_text = "\n".join(current_parts).strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page_number,
                    "section": current_section
                })

            current_parts = []
            current_length = 0

        for paragraph in paragraphs:

            if is_heading(paragraph):
                save_chunk()
                current_section = paragraph.strip()

            pieces = split_long_paragraph(
                paragraph,
                chunk_size
            )

            for piece in pieces:

                required = len(piece) + (
                    1 if current_parts else 0
                )

                if current_parts and current_length + required > chunk_size:
                    previous_text = "\n".join(current_parts)

                    save_chunk()

                    # Keep a small overlap from the previous chunk.
                    overlap_text = previous_text[-overlap:].strip()

                    if overlap_text:
                        current_parts = [overlap_text]
                        current_length = len(overlap_text)

                current_parts.append(piece)
                current_length += len(piece) + 1

        save_chunk()

    return chunks


if __name__ == "__main__":
    from pdf_processor import extract_text_from_file

    file_path = r"C:\Users\hp\OneDrive\Desktop\SQL NOTES.docx"

    pages = extract_text_from_file(file_path)
    chunks = create_chunks(pages)

    print("Pages / sections:", len(pages))
    print("Chunks:", len(chunks))

    for i, chunk in enumerate(chunks[:5], start=1):
        print("\n------------------------------")
        print("Chunk:", i)
        print("Page:", chunk["page"])
        print("Section:", chunk["section"])
        print(chunk["text"])
