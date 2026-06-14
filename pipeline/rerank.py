"""Stage 6 — Reranking: cross-encoder neural reranker on top of hybrid retrieval."""


class Reranker:
    """Cross-encoder that scores (query, passage) pairs for precise relevance ordering."""

    MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self):
        from sentence_transformers import CrossEncoder
        self._model = CrossEncoder(self.MODEL)

    def rerank(self, query: str, results: list[dict], top_k: int = 5) -> list[dict]:
        """Re-score results and return top_k sorted by cross-encoder score (descending)."""
        if not results:
            return []
        pairs = [(query, r["content"]) for r in results]
        scores = self._model.predict(pairs)
        ranked = sorted(
            zip(scores.tolist(), results),
            key=lambda x: x[0],
            reverse=True,
        )
        out = []
        for score, r in ranked[:top_k]:
            r = dict(r)
            r["rerank_score"] = round(float(score), 4)
            out.append(r)
        return out
