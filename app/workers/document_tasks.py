
import json
from pathlib import Path

from celery import shared_task
from pypdf import PdfReader
from sqlalchemy import text

from app.core.celery_app import celery_app
from app.core.database import engine
from app.services.chunking import chunk_document


BASE_DIR = Path(__file__).resolve().parents[2]

EXTRACTED_DIR = BASE_DIR / "data" / "extracted"
CHUNKS_DIR = BASE_DIR / "data" / "chunks"

EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)


@celery_app.task(name="process_document")
def process_document(document_id: str):

    try:
        # 1. Fetch document metadata
        with engine.connect() as connection:
            document = connection.execute(
                text("""
                    SELECT file_path, filename
                    FROM documents
                    WHERE document_id = :document_id
                """),
                {"document_id": document_id}
            ).mappings().first()

        if not document:
            raise ValueError("Document not found in database.")

        file_path = Path(document["file_path"])

        if not file_path.exists():
            raise FileNotFoundError(
                f"Document file not found: {file_path}"
            )

        # 2. Mark document as processing
        with engine.begin() as connection:
            connection.execute(
                text("""
                    UPDATE documents
                    SET status = 'processing',
                        error_message = NULL
                    WHERE document_id = :document_id
                """),
                {"document_id": document_id}
            )

        # 3. Extract PDF text
        if file_path.suffix.lower() != ".pdf":
            raise ValueError(
                "Currently, only PDF extraction is implemented."
            )

        reader = PdfReader(str(file_path))

        extracted_pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""

            extracted_pages.append(
                f"\n--- Page {page_number} ---\n{page_text}"
            )

        extracted_text = "\n".join(extracted_pages).strip()

        if not extracted_text:
            raise ValueError(
                "No extractable text found in the PDF."
            )

        # 4. Save extracted text
        extracted_file = EXTRACTED_DIR / f"{document_id}.txt"

        extracted_file.write_text(
            extracted_text,
            encoding="utf-8"
        )

        # 5. Generate chunks
        chunks = chunk_document(extracted_text)

        if not chunks:
            raise ValueError("No chunks were generated.")

        # 6. Save chunks as JSON
        chunks_file = CHUNKS_DIR / f"{document_id}.json"

        chunks_file.write_text(
            json.dumps(chunks, ensure_ascii=False, indent=4),
            encoding="utf-8"
        )

        # 7. Store chunks in PostgreSQL
        with engine.begin() as connection:

            # Remove previous chunks if this document is reprocessed
            connection.execute(
                text("""
                    DELETE FROM document_chunks
                    WHERE document_id = :document_id
                """),
                {"document_id": document_id}
            )

            for chunk in chunks:
                connection.execute(
                    text("""
                        INSERT INTO document_chunks (
                            document_id,
                            chunk_number,
                            page_number,
                            section_number,
                            chunk_text,
                            word_count
                        )
                        VALUES (
                            :document_id,
                            :chunk_number,
                            :page_number,
                            :section_number,
                            :chunk_text,
                            :word_count
                        )
                    """),
                    {
                        "document_id": document_id,
                        "chunk_number": chunk["chunk_id"],
                        "page_number": chunk["page_number"],
                        "section_number": chunk["section_number"],
                        "chunk_text": chunk["text"],
                        "word_count": chunk["word_count"]
                    }
                )

            # 8. Mark document as completed
            connection.execute(
                text("""
                    UPDATE documents
                    SET status = 'completed'
                    WHERE document_id = :document_id
                """),
                {"document_id": document_id}
            )

        return {
            "document_id": document_id,
            "status": "completed",
            "total_pages": len(reader.pages),
            "characters_extracted": len(extracted_text),
            "total_chunks": len(chunks),
            "chunks_stored_in_postgresql": len(chunks),
            "extracted_file": str(extracted_file),
            "chunks_file": str(chunks_file)
        }

    except Exception as error:

        with engine.begin() as connection:
            connection.execute(
                text("""
                    UPDATE documents
                    SET status = 'failed',
                        error_message = :error_message
                    WHERE document_id = :document_id
                """),
                {
                    "document_id": document_id,
                    "error_message": str(error)[:2000]
                }
            )

        raise
