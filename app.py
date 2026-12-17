"""Streamlit interface. Run with: streamlit run app.py"""
import os

import streamlit as st

from rag import config
from rag.pipeline import ask, ingest
from rag.vectorstore import index_count, index_stats

st.set_page_config(page_title="Agentic RAG documentary assistant", page_icon="📚", layout="wide")
st.title("📚 Documentary assistant (Agentic RAG)")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Groq API key", type="password") or os.getenv("GROQ_API_KEY", "")
    top_k = st.slider("Top-k chunks", 1, 10, config.TOP_K)
    diagnostic = st.checkbox(
        "Diagnostic mode (agent decisions, retrieved chunks + prompt)", value=False
    )
    if st.button("Rebuild index"):
        with st.spinner("Indexing the corpus..."):
            ingest(rebuild=True)
        st.success("Index rebuilt.")
    if st.button("Clear history"):
        st.session_state.history = []
    st.caption(f"LLM: {config.GROQ_MODEL}\n\nEmbeddings: {config.EMBEDDING_MODEL}")

# ---------------- Index (built automatically on first run) ----------------
if index_count() == 0:
    with st.spinner("First run: building the vector index..."):
        try:
            ingest(rebuild=True)
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()
stats = index_stats()
st.caption(f"Index: {stats['vectors']} vectors · dim {stats['dimension']} · {stats['index_type']}")

# ---------------- Session history ----------------
if "history" not in st.session_state:
    st.session_state.history = []


def render_chunks(chunks, prompt=None):
    for c in chunks:
        st.markdown(f"**#{c['rank']} · {c['source']} · page {c['page']} · score {c['score']}**")
        st.text(c["text"])
    if prompt:
        with st.expander("Prompt sent to the LLM"):
            st.code(prompt)


def render_turn(turn, diagnostic_on):
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        if turn["refused"]:
            st.warning(turn["answer"])
        else:
            st.write(turn["answer"])
            st.markdown("**Sources:** " + " · ".join(f"{s} (p. {p})" for s, p in turn["sources"]))
        if diagnostic_on:
            with st.expander("Agent decisions"):
                for step in turn.get("agent_trace", []):
                    st.write(step)
            with st.expander("Retrieved chunks (diagnostic)"):
                render_chunks(turn["chunks"], turn["prompt"])


for turn in st.session_state.history:
    render_turn(turn, diagnostic)

question = st.chat_input("Ask a question about the corpus...")
if question:
    with st.spinner("Retrieving and generating..."):
        try:
            result = ask(question, k=top_k, api_key=api_key)
        except RuntimeError as exc:
            st.error(str(exc))
            st.stop()
        except Exception as exc:  # network / API errors
            st.error(f"Error while answering: {exc}")
            st.stop()
    turn = {"question": question, **result}
    st.session_state.history.append(turn)
    render_turn(turn, diagnostic)
