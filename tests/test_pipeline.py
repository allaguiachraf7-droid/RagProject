"""Use deterministic fake embeddings so the tests run without network access."""
import hashlib
import json
import math
import re
from types import SimpleNamespace

import pymupdf as fitz
import pytest

from rag import agent, config, embeddings, pipeline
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

    def fake_embed_passages(texts, batch_size=32):
        assert batch_size == 32
        return [fake_vec(text) for text in texts]

    monkeypatch.setattr(
        embeddings,
        "embed_passages",
        fake_embed_passages,
    )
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


def test_agent_answers_from_first_search_in_one_model_call(monkeypatch):
    first = [
        {"rank": 1, "source": "a.pdf", "page": 1, "chunk_id": "a1",
         "text": "Eight heads.", "score": 0.8},
    ]
    requests = []

    def fake_create(**kwargs):
        requests.append(kwargs)
        message = SimpleNamespace(content="Eight [1].", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    def fake_retrieve(query, k):
        assert (query, k) == ("question", 1)
        return first

    def fake_client(api_key):
        assert api_key == "test-key"
        return client

    monkeypatch.setattr(agent, "retrieve", fake_retrieve)
    monkeypatch.setattr(agent, "_client", fake_client)

    result = agent.agentic_answer("question", k=1, api_key="test-key")

    assert len(requests) == 1
    assert requests[0]["tools"][0]["function"]["name"] == "search_corpus"
    assert result["answer"] == "Eight [1]."
    assert result["agent_trace"][-1]["action"] == "answer"


def test_agent_retries_once_and_keeps_citation_ranks_stable(monkeypatch):
    first = [
        {"rank": 1, "source": "a.pdf", "page": 1, "chunk_id": "a1",
         "text": "first evidence", "score": 0.8},
    ]
    retry = [
        {"rank": 1, "source": "b.pdf", "page": 4, "chunk_id": "b4",
         "text": "new evidence", "score": 0.75},
    ]
    queries = []
    requests = []
    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(
            name="search_corpus",
            arguments='{"query":"focused query"}',
        ),
    )
    messages = [
        SimpleNamespace(content=None, tool_calls=[tool_call]),
        SimpleNamespace(content="Answer [2].", tool_calls=None),
    ]

    def fake_create(**kwargs):
        requests.append(kwargs)
        message = messages.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    def fake_retrieve(query, k):
        assert k == 1
        queries.append(query)
        return first if len(queries) == 1 else retry

    def fake_client(api_key):
        assert api_key == "test-key"
        return client

    monkeypatch.setattr(agent, "retrieve", fake_retrieve)
    monkeypatch.setattr(agent, "_client", fake_client)

    result = agent.agentic_answer("question", k=1, api_key="test-key")

    assert queries == ["question", "focused query"]
    assert len(requests) == 2 and "tools" not in requests[1]
    assert [chunk["rank"] for chunk in result["chunks"]] == [1, 2]
    tool_result = json.loads(requests[1]["messages"][-1]["content"])
    assert [chunk["rank"] for chunk in tool_result["results"]] == [1, 2]
    assert result["answer"] == "Answer [2]."
    assert result["agent_trace"][-1]["action"] == "answer"


def test_pipeline_shows_the_source_cited_by_the_agent(monkeypatch):
    chunks = [
        {
            "rank": 1,
            "source": "attention_is_all_you_need.pdf",
            "page": 5,
            "chunk_id": "paper-page-five",
            "text": "The base model uses eight heads.",
            "score": 0.99,
        }
    ]
    def fake_agentic_answer(question, k, api_key):
        assert (question, k, api_key) == ("How many heads?", 1, "test-key")
        return {
            "answer": "It uses eight heads [1].",
            "chunks": chunks,
            "agent_trace": [{"action": "answer"}],
            "prompt": "diagnostic",
        }

    monkeypatch.setattr(pipeline, "agentic_answer", fake_agentic_answer)

    result = pipeline.ask("How many heads?", k=1, api_key="test-key")

    assert result["answer"] == "It uses eight heads [1]."
    assert result["sources"] == [("attention_is_all_you_need.pdf", 5)]
    assert result["agent_trace"] == [{"action": "answer"}]


def test_query_embedding_is_reused(monkeypatch):
    class FakeModel:
        calls = 0

        def encode(self, text, normalize_embeddings):
            assert text == "query: repeated performance test question"
            assert normalize_embeddings
            self.calls += 1
            return [0.25, 0.75]

    model = FakeModel()

    def fake_get_model(model_name=None):
        assert model_name == config.EMBEDDING_MODEL
        return model

    monkeypatch.setattr(embeddings, "get_model", fake_get_model)

    first = embeddings.embed_query("repeated performance test question")
    second = embeddings.embed_query("repeated performance test question")

    assert first == second == [0.25, 0.75]
    assert model.calls == 1
