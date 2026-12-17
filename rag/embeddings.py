"""Step 4 - Embeddings (Sentence Transformers, multilingual-e5-small, 384 dims)."""
from functools import lru_cache

from rag import config


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed_passages(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Embed document chunks (E5 models expect the 'passage: ' prefix)."""
    model = get_model()
    vectors = model.encode(
        [f"passage: {t}" for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(question: str) -> list[float]:
    """Embed the user question (E5 models expect the 'query: ' prefix)."""
    model = get_model()
    vector = model.encode(f"query: {question}", normalize_embeddings=True)
    return vector.tolist()
