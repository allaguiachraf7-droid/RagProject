"""Step 4 - Embeddings (Sentence Transformers, multilingual-e5-small, 384 dims)."""
from functools import lru_cache

from rag import config


@lru_cache(maxsize=2)
def get_model(model_name: str | None = None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name or config.EMBEDDING_MODEL)


@lru_cache(maxsize=128)
def _embed_query(question: str, model_name: str) -> tuple[float, ...]:
    model = get_model(model_name)
    vector = model.encode(f"query: {question}", normalize_embeddings=True)
    return tuple(float(value) for value in vector)


def embed_passages(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Embed document chunks (E5 models expect the 'passage: ' prefix)."""
    model = get_model(config.EMBEDDING_MODEL)
    vectors = model.encode(
        [f"passage: {t}" for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(question: str) -> list[float]:
    """Embed a question, reusing recent vectors for repeated queries."""
    return list(_embed_query(question, config.EMBEDDING_MODEL))
