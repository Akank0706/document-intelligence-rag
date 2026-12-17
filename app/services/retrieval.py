from typing import List, Dict, Optional

from app.services.embedding import generate_embedding
from app.services.vector_store import qdrant_request


COLLECTION_NAME = "rag_documents"


def search_similar_chunks(
    question: str,
    limit: int = 5,
    document_id: Optional[str] = None
) -> List[Dict]:
    """Find semantically similar chunks, optionally within one document."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if limit < 1 or limit > 100:
        raise ValueError("Limit must be between 1 and 100.")

    query_embedding = generate_embedding(question)

    search_body = {
        "query": query_embedding,
        "using": "dense",
        "limit": limit,
        "with_payload": True
    }

    # Restrict search to a particular document when requested
    if document_id:
        search_body["filter"] = {
            "must": [
                {
                    "key": "document_id",
                    "match": {
                        "value": document_id
                    }
                }
            ]
        }

    response = qdrant_request(
        "POST",
        f"/collections/{COLLECTION_NAME}/points/query",
        search_body
    )

    if response.get("status") != "ok":
        raise RuntimeError(f"Qdrant search failed: {response}")

    points = response.get("result", {}).get("points", [])

    results = []

    for point in points:
        payload = point.get("payload", {})

        results.append({
            "score": point.get("score"),
            "document_id": payload.get("document_id"),
            "filename": payload.get("filename"),
            "page_number": payload.get("page_number"),
            "chunk_number": payload.get("chunk_number"),
            "text": payload.get("text")
        })

    return results
