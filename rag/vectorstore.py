"""Step 5 - Indexing & storage (ChromaDB, persistent, cosine / HNSW index)."""
from functools import lru_cache

import chromadb

from rag import config


@lru_cache(maxsize=4)
def _client_for_path(path: str):
    return chromadb.PersistentClient(path=path)


def get_client():
    return _client_for_path(str(config.CHROMA_DIR.resolve()))


def get_collection(create: bool = True):
    client = get_client()
    if create:
        return client.get_or_create_collection(
            config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
    return client.get_collection(config.COLLECTION_NAME)


def build_index(chunks: list[dict], vectors: list[list[float]], rebuild: bool = True) -> int:
    """Store chunks + vectors + metadata. Returns the number of vectors indexed."""
    client = get_client()
    if rebuild:
        try:
            client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    batch = 500
    for i in range(0, len(chunks), batch):
        part = chunks[i : i + batch]
        collection.add(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            metadatas=[c["metadata"] for c in part],
            embeddings=vectors[i : i + batch],
        )
    return collection.count()


def index_count() -> int:
    try:
        return get_collection(create=False).count()
    except Exception:
        return 0


def index_stats() -> dict:
    """Number of vectors, vector dimension and index type (for the report)."""
    collection = get_collection(create=False)
    sample = collection.get(limit=1, include=["embeddings"])
    dim = len(sample["embeddings"][0]) if len(sample["ids"]) else 0
    return {
        "vectors": collection.count(),
        "dimension": dim,
        "index_type": "HNSW (cosine)",
        "store": "ChromaDB (persistent)",
    }
