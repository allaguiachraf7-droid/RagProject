# Research Paper Assistant (RAG)

This project lets you ask questions about three public papers on NLP and information
retrieval. It searches the papers first, then uses a language model to write an answer
with page references. If the papers do not contain the answer, the assistant says so.

The project was built for the Prompt Engineering & Agentic AI module at Polytechnique
Sousse (2026/2027).

## What happens when you ask a question?

1. PyMuPDF extracts text and page numbers from the PDFs.
2. The text is cleaned and split into overlapping passages. Each passage keeps its
   source file and page.
3. Sentence Transformers creates multilingual embeddings, which are stored in a local
   ChromaDB index.
4. The question is embedded and the closest passages are retrieved.
5. The agent can answer from those passages or use the `search_corpus` tool once with a
   more focused query. It then writes an answer using the evidence it found.

The first search and the agent's answer normally happen in one Groq request. A second
request is made only when the agent needs to search again. The diagnostic option in the
app shows the agent's steps and retrieved passages.

For repeated questions, the app reuses recent query embeddings. It also keeps the
embedding model and local ChromaDB client warm while the app is running.

## The document collection

The corpus contains three public, text-based research papers (39 pages in total):

- *Attention Is All You Need*
- *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*
- *Dense Passage Retrieval for Open-Domain Question Answering*

Their download links and references are listed in [`corpus/SOURCES.md`](corpus/SOURCES.md).
The PDFs are included in this repository.

## Why these tools?

- **PyMuPDF** reads the PDFs and keeps page numbers for citations.
- **LangChain Text Splitters** splits the text into overlapping passages while
  preserving each passage's page metadata.
- **Sentence Transformers** runs `intfloat/multilingual-e5-small` locally, so English
  papers can be searched with questions in French.
- **ChromaDB** stores the vectors on disk and finds similar passages using cosine
  similarity.
- **Groq** runs `openai/gpt-oss-20b` and lets the agent call the corpus search tool.
- **Streamlit** provides the chat interface and a view of the agent's work.

## Set up on Windows

Open PowerShell and run:

```powershell
git clone https://github.com/allaguiachraf7-droid/RagProject.git
cd RagProject
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and add your Groq key, or paste it into the password field in the app.
Create a key at [Groq Console](https://console.groq.com/keys). Keep the key private:
never add `.env` to GitHub.
The app uses `openai/gpt-oss-20b` by default. To use another model, set `GROQ_MODEL` in
your local `.env` file.

The PDFs are already included. If you need to download them again, run:

```powershell
python scripts\download_corpus.py
```

## Run the app

Build the local vector index and launch the interface:

```powershell
python ingest.py
streamlit run app.py
```

The app also builds the index automatically the first time it starts. Ask a question
about the papers, then check the answer's citations and source pages. Turn on
**Show agent steps and retrieved passages** to inspect the search and agent decisions.

## Run the checks

The unit tests run offline and do not need a Groq key:

```powershell
python -m pytest -q
```

The evaluation script sends the five questions in `tests.json` to Groq and writes a
`tests_results.md` table, so it needs a working key and an indexed corpus:

```powershell
python evaluate.py
```

## Limitations

The agent can make at most one refined search per question. Retrieval uses dense vectors
only; there is no hybrid search or reranker. PDF tables and equations may not extract as
cleanly as regular text.
