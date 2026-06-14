"""Streamlit Q&A app for Apple 10-Q RAG pipeline."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from pipeline.embed import Embedder
from pipeline.retrieve import hybrid_search
from pipeline.rerank import Reranker
from pipeline.answer import generate_answer
from pipeline.index import get_es

st.set_page_config(page_title="Apple 10-Q Search", page_icon="🍎", layout="wide")
st.title("🍎 Apple 10-Q Filing Q&A")
st.caption("97 quarterly filings (1994 – 2026) · Hybrid search · Neural rerank · Answered by Hermes3")


@st.cache_resource(show_spinner="Loading models…")
def load_resources():
    return Embedder(), Reranker(), get_es()


embedder, reranker, es = load_resources()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Passages sent to LLM", 1, 10, 5)
    fetch_k = st.slider("Candidates before rerank", 10, 50, 20)
    content_filter = st.selectbox("Content type", ["all", "text", "table", "image"])
    date_from = st.text_input("Filed from (YYYY-MM-DD)", "")
    date_to   = st.text_input("Filed to (YYYY-MM-DD)", "")

# ── Main ──────────────────────────────────────────────────────────────────────
question = st.text_input(
    "Ask a question:",
    placeholder="e.g. What was Apple's gross margin in 2023?",
)

if question:
    with st.spinner("Searching and reranking…"):
        candidates = hybrid_search(
            question, embedder, es, top_k=fetch_k,
            content_type=None if content_filter == "all" else content_filter,
            filing_date_from=date_from or None,
            filing_date_to=date_to or None,
        )

    if not candidates:
        st.warning("No results found. Try a different query.")
    else:
        results = reranker.rerank(question, candidates, top_k=top_k)

        with st.spinner("Generating answer…"):
            out = generate_answer(question, results)

        # ── Answer ────────────────────────────────────────────────────────────
        st.subheader("Answer")
        st.info(out["answer"])

        # ── Citations ─────────────────────────────────────────────────────────
        st.subheader(f"Sources ({len(results)} passages)")
        for c in out["sources"]:
            label = (
                f"[{c['num']}] {c['source_file']}  ·  "
                f"page {c['page_number']}  ·  filed {c['filing_date']}  ·  {c['content_type']}"
            )
            with st.expander(label):
                r = next(r for r in results if r["source_file"] == c["source_file"]
                         and r.get("page_number") == c["page_number"])
                st.text(r["content"])
                if c.get("saved_path"):
                    st.caption(f"File on disk: {c['saved_path']}")
