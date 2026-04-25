"""Streamlit UI for the Thesis RAG agent.

Run with:
    streamlit run app/streamlit_app.py
or just:
    python launch.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

from config import PDF_DIR, GROQ_MODEL, EMBED_MODEL, TOP_K
from retrieve.retriever import Retriever
from retrieve.generator import answer_stream


st.set_page_config(
    page_title="Thesis RAG",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading embedding model and index...")
def get_retriever() -> Retriever:
    return Retriever()


def sidebar() -> None:
    with st.sidebar:
        st.markdown("### Thesis RAG")
        st.caption(
            "Semantic Q&A over a folder of PDFs. "
            "Citations point at the file and page range."
        )
        st.markdown("---")

        retriever = get_retriever()
        st.metric("Chunks indexed", retriever.collection.count())

        with st.expander("Configuration", expanded=False):
            st.text(f"PDFs: {PDF_DIR}")
            st.text(f"Embed: {EMBED_MODEL.split('/')[-1]}")
            st.text(f"LLM:   {GROQ_MODEL}")
            st.text(f"Top-K: {TOP_K}")

        with st.expander("Add or update PDFs", expanded=False):
            st.markdown(
                f"1. Drop PDFs into `{PDF_DIR}`\n"
                "2. Run in a terminal:\n"
                "```\npython -m ingest.indexer\n```\n"
                "3. Refresh this page."
            )

        st.markdown("---")
        st.caption(
            "Path A build: token chunking + dense retrieval. "
            "Structure-aware upgrade planned."
        )


def render_sources(chunks) -> None:
    if not chunks:
        return
    st.markdown("##### Sources")
    for i, c in enumerate(chunks, start=1):
        with st.expander(f"[{i}] {c.citation}  ·  similarity {1 - c.distance:.2f}"):
            st.write(c.text)


def main() -> None:
    sidebar()

    st.title("Ask your papers")

    retriever = get_retriever()
    if retriever.collection.count() == 0:
        st.warning(
            f"No documents indexed yet.\n\n"
            f"1. Drop PDFs into `{PDF_DIR}`\n"
            f"2. Run `python -m ingest.indexer`\n"
            f"3. Refresh this page."
        )
        return

    # Initialize chat history
    if "history" not in st.session_state:
        st.session_state.history = []  # list[dict(role, content, sources?)]

    # Replay history
    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                render_sources(msg["sources"])

    query = st.chat_input("Ask a question about your papers...")
    if not query:
        return

    # User turn
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Retrieve
    with st.spinner("Searching..."):
        chunks = retriever.search(query, k=TOP_K)

    # Generate (streamed)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full = ""
        for token in answer_stream(query, chunks):
            full += token
            placeholder.markdown(full + "▌")
        placeholder.markdown(full)
        render_sources(chunks)

    st.session_state.history.append({
        "role": "assistant",
        "content": full,
        "sources": chunks,
    })


if __name__ == "__main__":
    main()
