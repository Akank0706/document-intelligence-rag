from pathlib import Path
from uuid import uuid4
import hashlib
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.core.database import engine
from app.workers.document_tasks import process_document
from app.services.retrieval import search_similar_chunks


app = FastAPI(
    title="Document Intelligence System",
    description="Backend API for the RAG-based document intelligence system",
    version="1.0.0"
)


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx"}


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    limit: int = Field(default=5, ge=1, le=20)
    document_id: Optional[str] = None


@app.get("/")
def home():
    return {
        "message": "Document Intelligence System Backend is running!",
        "status": "success"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    original_filename = Path(file.filename or "").name
    extension = Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are allowed."
        )

    document_id = str(uuid4())
    stored_filename = f"{document_id}{extension}"

    temp_path = UPLOAD_DIR / f"{document_id}.uploading"
    file_path = UPLOAD_DIR / stored_filename

    sha256_hash = hashlib.sha256()
    total_size = 0

    try:
        # 1. Save temporarily and calculate SHA-256
        with open(temp_path, "wb") as output_file:

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 25 MB upload limit."
                    )

                sha256_hash.update(chunk)
                output_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        file_hash = sha256_hash.hexdigest()

        # 2. Check for duplicate documents
        with engine.connect() as connection:
            existing_document = connection.execute(
                text("""
                    SELECT document_id
                    FROM documents
                    WHERE sha256 = :sha256
                """),
                {"sha256": file_hash}
            ).first()

        if existing_document:
            raise HTTPException(
                status_code=409,
                detail="This document has already been uploaded."
            )

        # 3. Move file to permanent storage
        temp_path.replace(file_path)

        # 4. Store metadata in PostgreSQL
        with engine.begin() as connection:
            connection.execute(
                text("""
                    INSERT INTO documents (
                        document_id,
                        filename,
                        stored_filename,
                        file_path,
                        sha256,
                        size_bytes,
                        status
                    )
                    VALUES (
                        :document_id,
                        :filename,
                        :stored_filename,
                        :file_path,
                        :sha256,
                        :size_bytes,
                        :status
                    )
                """),
                {
                    "document_id": document_id,
                    "filename": original_filename,
                    "stored_filename": stored_filename,
                    "file_path": str(file_path.resolve()),
                    "sha256": file_hash,
                    "size_bytes": total_size,
                    "status": "uploaded"
                }
            )

        # 5. Update status before submitting the task
        with engine.begin() as connection:
            connection.execute(
                text("""
                    UPDATE documents
                    SET status = 'queued'
                    WHERE document_id = :document_id
                """),
                {"document_id": document_id}
            )

    except IntegrityError:
        temp_path.unlink(missing_ok=True)
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=409,
            detail="This document has already been uploaded."
        )

    except HTTPException:
        temp_path.unlink(missing_ok=True)
        raise

    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    finally:
        await file.close()

    # 6. Submit document processing task to Celery
    try:
        task = process_document.delay(document_id)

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

        raise HTTPException(
            status_code=503,
            detail="Document uploaded, but background processing could not be queued."
        )

    return {
        "message": "Document uploaded and queued for processing",
        "document_id": document_id,
        "filename": original_filename,
        "stored_filename": stored_filename,
        "size_bytes": total_size,
        "sha256": file_hash,
        "status": "queued",
        "task_id": task.id
    }


@app.post("/api/query")
def query_documents(request: QueryRequest):
    """Retrieve relevant document passages for a user's question."""

    try:
        results = search_similar_chunks(
            question=request.question,
            limit=request.limit,
            document_id=request.document_id
        )

        return {
            "question": request.question,
            "total_results": len(results),
            "results": results
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=502,
            detail=str(error)
        )
