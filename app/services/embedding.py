from sentence_transformers import SentenceTransformer
from typing import List
import torch


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

_model = None

torch.set_num_threads(2)


def get_embedding_model():
    """Load the embedding model once and reuse it."""

    global _model

    if _model is None:
        _model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

    return _model


def generate_embedding(text: str) -> List[float]:
    """Generate a normalized dense embedding for one text."""

    if not text or not text.strip():
        raise ValueError("Cannot generate an embedding for empty text.")

    model = get_embedding_model()

    embedding = model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embedding.tolist()


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate normalized dense embeddings for multiple texts."""

    if not texts:
        return []

    if any(not text or not text.strip() for text in texts):
        raise ValueError("Input contains empty text.")

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=8,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    return embeddings.tolist()
