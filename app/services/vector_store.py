import json
import uuid
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from sqlalchemy import text

from app.core.database import engine
from app.services.embedding import generate_embeddings


QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "rag_documents"
BATCH_SIZE = 8


def qdrant_request(method, endpoint, body=None):
    """Send an HTTP request to Qdrant using Python's standard library."""

    url = f"{QDRANT_URL}{endpoint}"

    data = None
    headers = {}

    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(
        url,
        data=data,
        headers=headers,
        method=method
    )

    try:
        with urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    except HTTPError as error:
        error_body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Qdrant HTTP error {error.code}: {error_body}"
        ) from error

    except URLError as error:
        raise RuntimeError(
            f"Could not connect to Qdrant: {error}"
        ) from error


def index_document(document_id: str):
    """Generate embeddings and store document chunks in Qdrant."""

    # 1. Fetch document chunks and filename from PostgreSQL
    with engine.connect() as connection:
        rows = connection.execute(
            text("""
                SELECT
                    dc.chunk_number,
                    dc.page_number,
                    dc.section_number,
                    dc.chunk_text,
                    dc.word_count,
                    d.filename
                FROM document_chunks dc
                JOIN documents d
                    ON dc.document_id = d.document_id
                WHERE dc.document_id = :document_id
                ORDER BY dc.chunk_number
            """),
            {"document_id": document_id}
        ).mappings().all()

    if not rows:
        raise ValueError(
            f"No chunks found for document: {document_id}"
        )

    total_inserted = 0

    # 2. Process chunks in batches
    for start in range(0, len(rows), BATCH_SIZE):

        batch = rows[start:start + BATCH_SIZE]

        texts = [row["chunk_text"] for row in batch]

        # 3. Generate dense embeddings
        embeddings = generate_embeddings(texts)

        points = []

        for row, embedding in zip(batch, embeddings):

            # Stable ID: rerunning indexing updates the same point
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{document_id}:{row['chunk_number']}"
                )
            )

            points.append({
                "id": point_id,
                "vector": {
                    "dense": embedding
                },
                "payload": {
                    "document_id": document_id,
                    "filename": row["filename"],
                    "chunk_number": row["chunk_number"],
                    "page_number": row["page_number"],
                    "section_number": row["section_number"],
                    "text": row["chunk_text"],
                    "word_count": row["word_count"]
                }
            })

        # 4. Insert batch into Qdrant
        result = qdrant_request(
            "PUT",
            f"/collections/{COLLECTION_NAME}/points?wait=true",
            {"points": points}
        )

        if result.get("status") != "ok":
            raise RuntimeError(
                f"Qdrant insertion failed: {result}"
            )

        total_inserted += len(points)

        print(
            f"Indexed {total_inserted}/{len(rows)} chunks"
        )

    return {
        "document_id": document_id,
        "total_chunks": len(rows),
        "indexed_points": total_inserted,
        "status": "success"
    }
