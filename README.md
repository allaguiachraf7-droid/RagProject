# RAG Documentary Assistant

Question-answering app based on Retrieval-Augmented Generation (RAG) over a small
corpus of public NLP papers (Transformer, Sentence-BERT, Dense Passage Retrieval).
Module: Prompt Engineering & Agentic IA - Polytechnique Sousse, 2026/2027.

## Pipeline and where it is implemented

| Step | File | Function |
|---|---|---|
| 1. Loading | `rag/loader.py` | `load_documents`, `load_pdf` |
| 2. Parsing & preprocessing | `rag/loader.py`, `rag/preprocess.py` | `load_pdf`, `clean_text`, `preprocess_documents` |
| 3. Chunking & metadata | `rag/chunking.py` | `chunk_documents` |
| 4. Embeddings | `rag/embeddings.py` | `embed_passages`, `embed_query` |
| 5. Indexing & storage | `rag/vectorstore.py` | `build_index`, `index_stats` |
| 6. Retrieval | `rag/retrieval.py` | `retrieve` |
| 7. Context augmentation | `rag/generation.py` | `build_prompt` (`SYSTEM_PROMPT`, `USER_TEMPLATE`) |
| 8. Answer generation | `rag/generation.py`, `rag/pipeline.py` | `generate_answer`, `ask` |
| Agentic layer | `rag/agent.py` | `decide_retrieval_action`, `retrieve_with_agent` |
| Orchestration | `rag/pipeline.py` | `ingest`, `ask` |
| Interface | `app.py` | Streamlit app |

## Technology choices

- **PyMuPDF**: fast, reliable text extraction with page numbers and paragraph blocks.
- **LangChain `RecursiveCharacterTextSplitter`**: splits on paragraphs, then sentences, then words (1000 chars, 150 overlap).
- **`intfloat/multilingual-e5-small`** (Sentence Transformers, 384 dims): small, free, multilingual (French questions over English papers).
- **ChromaDB** (persistent, HNSW cosine index): simple local vector store with metadata.
- **Groq API** (`openai/gpt-oss-20b`, configurable): fast LLM with JSON mode for agent decisions.
- **Streamlit**: quick chat interface.

## Agentic retrieval layer

The assistant now has a bounded agentic retrieval loop. After the first vector search,
a Groq controller examines the question and retrieved passages. It chooses either to
continue to answer generation or to call the corpus search once more with a focused,
reformulated query. Results from both searches are deduplicated and ranked by similarity
before the answer LLM receives them. The diagnostic mode shows the agent's decision
trace. This is a retrieval controller, not an unrestricted autonomous agent; it can
make at most two corpus searches per question and cannot modify files or external data.
It uses an additional Groq request to make the retrieval decision, so answering
questions requires a configured Groq API key.

## Installation

```bash
git clone <this repository>
cd <repository>
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your GROQ_API_KEY inside (never commit .env)
python scripts/download_corpus.py   # only if corpus/*.pdf is missing
```

Get a free Groq key at https://console.groq.com/keys.

## Usage

```bash
python ingest.py            # builds the index and prints stats (documents, chunks, vectors, dimension)
streamlit run app.py        # launches the app (the index is also built automatically on first run)
python evaluate.py          # runs the 5 tests of tests.json -> tests_results.md
python -m pytest -q         # offline unit tests (no API key / model download needed)
```

In the app: type a question, read the answer and its sources (file + page). Tick
**Diagnostic mode** to see the retrieved chunks, their similarity scores and the exact
prompt sent to the LLM. If the corpus cannot answer, the app says so instead of inventing
an answer. The chat history is kept for the session (sidebar button to clear it).

## Design notes

- Insufficient information: the prompt forces the LLM to reply `NO_ANSWER` when the
  passages do not contain the answer; the app then shows a refusal and no sources. An
  optional similarity gate exists (`MIN_SCORE` in `.env`, disabled by default).
- Cited sources shown in the UI are the chunks the LLM cites as `[n]`.
- Known limit: dense retrieval only (no hybrid search / reranking), and chunking is
  character-based, so tables and equations in PDFs are extracted imperfectly.

## Corpus

See `corpus/SOURCES.md` (public arXiv papers with their URLs).
