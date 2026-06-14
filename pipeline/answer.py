"""Stage 7 — Answering: grounded answer via local Ollama + cited passages."""

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "hermes3:8b"

_SYSTEM = (
    "You are a financial analyst assistant specializing in Apple Inc. SEC 10-Q filings. "
    "Answer the user's question using ONLY the numbered context passages provided. "
    "Cite every factual claim with its passage number in brackets, e.g. [1] or [2][3]. "
    "Be concise and precise with figures, dates, and fiscal periods. "
    "If the context is insufficient, say so explicitly."
)


def _build_context(results: list[dict]) -> tuple[str, list[dict]]:
    parts = []
    sources = []
    for i, r in enumerate(results, start=1):
        header = (
            f"[{i}] {r['content_type'].upper()} | "
            f"{r['source_file']} | "
            f"page {r.get('page_number', '?')} | "
            f"filed {r.get('filing_date', '?')}"
        )
        parts.append(f"{header}\n{r['content']}")
        sources.append({
            "num":          i,
            "source_file":  r["source_file"],
            "filing_date":  r.get("filing_date", ""),
            "page_number":  r.get("page_number", ""),
            "content_type": r["content_type"],
            "saved_path":   r.get("saved_path"),
        })
    return "\n\n---\n\n".join(parts), sources


def generate_answer(question: str, results: list[dict]) -> dict:
    """Generate a grounded answer with inline citations using a local Ollama model."""
    context, sources = _build_context(results)

    user_prompt = (
        f"Context passages:\n\n{context}\n\n"
        f"---\n\nQuestion: {question}\n\n"
        "Answer with inline citations (e.g. [1], [2]):"
    )

    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user",   "content": user_prompt},
            ],
            "stream": False,
        },
        timeout=120,
    )
    resp.raise_for_status()
    answer_text = resp.json()["message"]["content"].strip()

    return {
        "question": question,
        "answer":   answer_text,
        "sources":  sources,
    }
