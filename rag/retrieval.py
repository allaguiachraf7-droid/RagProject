"""Step 6 - Retrieval: vectorise the question and fetch the Top-k chunks."""
from rag import config, embeddings, vectorstore


def retrieve(question: str, k: int | None = None) -> list[dict]:
    """Return the Top-k most similar chunks with source, page and cosine similarity."""
    k = k or config.TOP_K
    collection = vectorstore.get_collection(create=False)
    query_vector = embeddings.embed_query(question)
    res = collection.query(
        query_embeddings=[query_vector],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    results = []
    for rank, (text, meta, dist) in enumerate(
        zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1
    ):
        results.append(
            {
                "rank": rank,
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
                "chunk_id": meta["chunk_id"],
                "score": round(1.0 - dist, 4),
            }
        )
    return results
