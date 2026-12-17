"""Orchestration of the whole RAG pipeline (ingestion + question answering)."""
from rag import config, embeddings, vectorstore
from rag.agent import agentic_answer
from rag.chunking import chunk_documents
from rag.generation import cited_ranks, is_refusal
from rag.loader import load_documents
from rag.preprocess import preprocess_documents

REFUSAL_MESSAGE = (
    "Information insuffisante : le corpus ne permet pas de répondre à cette question. "
    "(Insufficient information in the corpus.)"
)


def ingest(corpus_dir=None, rebuild: bool = True) -> dict:
    """Steps 1 to 5: load -> clean -> chunk -> embed -> index."""
    documents = load_documents(corpus_dir or config.CORPUS_DIR)
    if not documents:
        raise FileNotFoundError(
            "No document found in corpus/. Run `python scripts/download_corpus.py` first."
        )
    documents = preprocess_documents(documents)
    chunks = chunk_documents(documents)
    vectors = embeddings.embed_passages([c["text"] for c in chunks])
    n_vectors = vectorstore.build_index(chunks, vectors, rebuild=rebuild)
    return {
        "documents": documents,
        "chunks": chunks,
        "n_vectors": n_vectors,
        "dimension": len(vectors[0]) if vectors else 0,
    }


def ask(question: str, k: int | None = None, api_key: str | None = None) -> dict:
    """Steps 6 to 8: retrieve evidence, let the agent choose, and answer."""
    result = agentic_answer(question, k, api_key)
    chunks = result["chunks"]
    agent_trace = result["agent_trace"]
    best = max((chunk["score"] for chunk in chunks), default=0.0)
    if not chunks or best < config.MIN_SCORE:
        return {"answer": REFUSAL_MESSAGE, "refused": True, "chunks": chunks,
                "sources": [], "prompt": "", "agent_trace": agent_trace}

    answer, prompt = result["answer"], result["prompt"]
    if is_refusal(answer):
        return {"answer": REFUSAL_MESSAGE, "refused": True, "chunks": chunks,
                "sources": [], "prompt": prompt, "agent_trace": agent_trace}

    ranks = cited_ranks(answer)
    used = [c for c in chunks if c["rank"] in ranks] or chunks
    sources = sorted({(c["source"], c["page"]) for c in used})
    return {"answer": answer, "refused": False, "chunks": chunks,
            "sources": sources, "prompt": prompt, "agent_trace": agent_trace}
