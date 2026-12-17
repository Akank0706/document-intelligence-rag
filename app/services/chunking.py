
import re
from typing import List, Dict


TARGET_WORDS = 300
OVERLAP_WORDS = 40


def count_words(text: str) -> int:
    """Count whitespace-separated words."""
    return len(text.split())


def split_large_text(text: str) -> List[str]:
    """Split oversized text while maintaining a small word overlap."""

    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + TARGET_WORDS, len(words))

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end == len(words):
            break

        start = end - OVERLAP_WORDS

    return chunks


def split_into_sections(page_text: str) -> List[str]:
    """
    Split page content at question headings.
    Keep paragraphs and table rows within their sections.
    """

    lines = page_text.splitlines()

    sections = []
    current_section = []

    question_pattern = re.compile(
        r"^\s*Q(?:uestion\s*)?\d{1,3}[.)]\s+",
        re.IGNORECASE
    )

    for line in lines:

        if question_pattern.match(line):

            if current_section:
                sections.append("\n".join(current_section).strip())

            current_section = [line]

        else:
            current_section.append(line)

    if current_section:
        sections.append("\n".join(current_section).strip())

    return [section for section in sections if section]


def chunk_document(extracted_text: str) -> List[Dict]:
    """
    Create structure-aware chunks from extracted document text.

    Each chunk contains:
    - chunk_id
    - page_number
    - section_number
    - text
    - word_count
    """

    page_pattern = re.compile(
        r"--- Page (\d+) ---"
    )

    page_parts = page_pattern.split(extracted_text)

    chunks = []
    chunk_counter = 1

    # Split result:
    # [text_before_first_page, page_number, page_text, ...]

    for index in range(1, len(page_parts), 2):

        page_number = int(page_parts[index])
        page_text = page_parts[index + 1].strip()

        sections = split_into_sections(page_text)

        for section_number, section in enumerate(sections, start=1):

            smaller_chunks = split_large_text(section)

            for chunk_text in smaller_chunks:

                chunks.append({
                    "chunk_id": chunk_counter,
                    "page_number": page_number,
                    "section_number": section_number,
                    "text": chunk_text,
                    "word_count": count_words(chunk_text)
                })

                chunk_counter += 1

    return chunks
