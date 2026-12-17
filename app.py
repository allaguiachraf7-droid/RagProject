"""Streamlit chat interface for the research-paper assistant."""
import os

import streamlit as st

from rag import config
from rag.pipeline import ask, ingest
from rag.vectorstore import index_count, index_stats

st.set_page_config(page_title="Research Paper Assistant", page_icon="📚", layout="wide")
st.title("📚 Ask the research papers")
st.caption("Answers are based on the indexed papers and include page references.")

with st.sidebar:
    st.header("Assistant settings")
    api_key = st.text_input(
        "Groq API key",
        type="password",
        placeholder="Paste your key here",
        help="You can also set GROQ_API_KEY in a local .env file. Never commit that file.",
    ) or os.getenv("GROQ_API_KEY", "")
    top_k = st.slider("Passages to retrieve", 1, 10, config.TOP_K)
    diagnostic = st.checkbox(
        "Show agent steps and retrieved passages", value=False
    )
    if st.button("Rebuild index"):
        with st.spinner("Rebuilding the document index..."):
            ingest(rebuild=True)
        st.success("The document index is ready.")
    if st.button("Clear chat"):
        st.session_state.history = []
    st.caption(f"LLM: {config.GROQ_MODEL}\n\nEmbeddings: {config.EMBEDDING_MODEL}")

if index_count() == 0:
    with st.spinner("Preparing the paper index for its first use..."):
        try:
            ingest(rebuild=True)
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()
stats = index_stats()
st.caption(
    f"Ready: {stats['vectors']} passages · {stats['dimension']} dimensions · "
    f"{stats['index_type']}"
)

if "history" not in st.session_state:
    st.session_state.history = []


def render_chunks(chunks, prompt=None):
    for c in chunks:
        st.markdown(
            f"**Passage {c['rank']} · {c['source']} · page {c['page']} · "
            f"similarity {c['score']}**"
        )
        st.text(c["text"])
    if prompt:
        with st.expander("Messages sent to the model"):
            st.code(prompt)


def render_turn(turn, diagnostic_on):
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        if turn["refused"]:
            st.warning(turn["answer"])
        else:
            st.write(turn["answer"])
            st.markdown(
                "**Sources:** "
                + " · ".join(f"{source} (p. {page})" for source, page in turn["sources"])
            )
        if diagnostic_on:
            with st.expander("What the agent did"):
                for step in turn.get("agent_trace", []):
                    st.write(step)
            with st.expander("Passages found"):
                render_chunks(turn["chunks"], turn["prompt"])


for turn in st.session_state.history:
    render_turn(turn, diagnostic)

question = st.chat_input("Ask a question about the corpus...")
if question:
    with st.spinner("Searching the papers and preparing an answer..."):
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
