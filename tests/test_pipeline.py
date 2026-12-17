"""Offline tests: the real embedding model is replaced by a tiny hashing embedder."""
import hashlib
import math
import re

import pymupdf as fitz
import pytest

from rag import agent, config, embeddings
from rag.chunking import chunk_documents
from rag.generation import build_prompt, cited_ranks, is_refusal
from rag.loader import load_documents
from rag.pipeline import ingest
from rag.preprocess import clean_text, preprocess_documents
from rag.retrieval import retrieve
from rag import vectorstore

DIM = 128


def fake_vec(text: str) -> list[float]:
    v = [0.0] * DIM
    for w in re.findall(r"[a-z0-9]+", text.lower().replace("passage:", "").replace("query:", "")):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    docs = tmp_path / "corpus"
    docs.mkdir()
    pdf = fitz.open()
    for body in [
        "Penguins live in the southern hemisphere and eat fish and krill every day. " * 12,
        "Quantum computers use qubits and superposition to solve some problems faster. " * 12,
    ]:
        page = pdf.new_page()
        page.insert_textbox(fitz.Rect(40, 40, 550, 800), body, fontsize=11)
    pdf.save(docs / "demo.pdf")
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(embeddings, "embed_passages", lambda ts, batch_size=32: [fake_vec(t) for t in ts])
    monkeypatch.setattr(embeddings, "embed_query", fake_vec)
    return docs


def test_clean_text():
    raw = "The trans-\nformer uses ﬁne atten-\ntion.\n12\nNext line\ncontinues."
    out = clean_text(raw)
    assert "transformer" in out and "fine" in out and "attention" in out
    assert "\n12\n" not in out and "12" not in out.split()


def test_loading_chunking_metadata(corpus):
    docs = preprocess_documents(load_documents(corpus))
    assert docs[0]["n_pages"] == 2
    chunks = chunk_documents(docs)
    assert len(chunks) >= 2
    assert all(c["metadata"]["source"] == "demo.pdf" for c in chunks)
    assert {c["metadata"]["page"] for c in chunks} == {1, 2}


def test_ingest_and_retrieval(corpus):
    res = ingest(corpus)
    assert res["n_vectors"] == len(res["chunks"]) and res["dimension"] == DIM
    assert vectorstore.index_stats()["vectors"] == res["n_vectors"]
    top = retrieve("What do penguins eat?", k=2)
    assert top[0]["page"] == 1 and top[0]["source"] == "demo.pdf"
    top = retrieve("How do qubits use superposition?", k=2)
    assert top[0]["page"] == 2


def test_prompt_and_refusal_helpers():
    chunks = [{"rank": 1, "source": "a.pdf", "page": 3, "text": "Some text."}]
    prompt = build_prompt("Q?", chunks)
    assert "[1] (source: a.pdf, page 3)" in prompt and "Question: Q?" in prompt
    assert is_refusal("NO_ANSWER")
    assert is_refusal("NO_ANSWER.") and not is_refusal("The answer is 8 [1].")
    assert cited_ranks("See [1] and [3][3].") == {1, 3}


def test_agent_retries_with_refined_query_and_deduplicates(monkeypatch):
    first = [
        {"rank": 1, "source": "a.pdf", "page": 1, "chunk_id": "a1",
         "text": "first", "score": 0.8},
        {"rank": 2, "source": "a.pdf", "page": 2, "chunk_id": "a2",
         "text": "second", "score": 0.7},
    ]
    retry = [
        {"rank": 1, "source": "a.pdf", "page": 1, "chunk_id": "a1",
         "text": "first", "score": 0.9},
        {"rank": 2, "source": "b.pdf", "page": 4, "chunk_id": "b4",
         "text": "third", "score": 0.75},
    ]
    calls = []

    def fake_retrieve(query, k):
        calls.append(query)
        return first if len(calls) == 1 else retry

    monkeypatch.setattr(agent, "retrieve", fake_retrieve)
    monkeypatch.setattr(
        agent,
        "decide_retrieval_action",
        lambda question, chunks, api_key: {
            "action": "search_again",
            "query": "focused query",
            "reason": "The passages are incomplete.",
        },
    )

    chunks, trace = agent.retrieve_with_agent("original question", k=2)

    assert calls == ["original question", "focused query"]
    assert [chunk["chunk_id"] for chunk in chunks] == ["a1", "b4", "a2"]
    assert [chunk["rank"] for chunk in chunks] == [1, 2, 3]
    assert len(trace) == 3 and trace[-1]["query"] == "focused query"


def test_agent_can_continue_without_retry(monkeypatch):
    chunks = [
        {"rank": 1, "source": "a.pdf", "page": 1, "chunk_id": "a1",
         "text": "evidence", "score": 0.8},
    ]
    calls = []
    monkeypatch.setattr(
        agent, "retrieve", lambda query, k: calls.append(query) or chunks
    )
    monkeypatch.setattr(
        agent,
        "decide_retrieval_action",
        lambda question, chunks, api_key: {
            "action": "answer",
            "reason": "Evidence found.",
        },
    )

    result, trace = agent.retrieve_with_agent("question", k=1)

    assert calls == ["question"]
    assert result[0]["rank"] == 1
    assert trace[-1]["action"] == "answer"
