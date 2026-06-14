"""Stage 5 — Retrieval: hybrid BM25 + kNN search with RRF ranking."""

from elasticsearch import Elasticsearch
from pipeline.embed import Embedder
from pipeline.index import INDEX, get_es


def hybrid_search(
    query: str,
    embedder: Embedder,
    es: Elasticsearch | None = None,
    top_k: int = 10,
    content_type: str | None = None,
    filing_date_from: str | None = None,
    filing_date_to: str | None = None,
) -> list[dict]:
    """Return top-k chunks via BM25 + kNN with Reciprocal Rank Fusion (ES 9.x retriever API)."""
    if es is None:
        es = get_es()

    q_vec = embedder.embed(query)

    filters: list[dict] = []
    if content_type:
        filters.append({"term": {"content_type": content_type}})
    if filing_date_from or filing_date_to:
        rng: dict = {}
        if filing_date_from:
            rng["gte"] = filing_date_from
        if filing_date_to:
            rng["lte"] = filing_date_to
        filters.append({"range": {"filing_date": rng}})

    # Build per-retriever query (filters applied to both legs)
    bm25_query: dict = {"match": {"content": {"query": query}}}
    if filters:
        bm25_query = {"bool": {"must": bm25_query, "filter": filters}}

    knn_leg: dict = {
        "knn": {
            "field": "embedding",
            "query_vector": q_vec,
            "k": top_k,
            "num_candidates": top_k * 10,
        }
    }
    if filters:
        knn_leg["knn"]["filter"] = filters

    body: dict = {
        "retriever": {
            "rrf": {
                "retrievers": [
                    {"standard": {"query": bm25_query}},
                    knn_leg,
                ],
                "rank_constant": 60,
                "rank_window_size": top_k * 2,
            }
        },
        "size": top_k,
        "_source": {"excludes": ["embedding"]},
    }

    res = es.search(index=INDEX, body=body)
    return [
        {
            "score":        hit["_score"],
            "content":      hit["_source"]["content"],
            "content_type": hit["_source"]["content_type"],
            "source_file":  hit["_source"]["source_file"],
            "filing_date":  hit["_source"].get("filing_date"),
            "page_number":  hit["_source"].get("page_number"),
        }
        for hit in res["hits"]["hits"]
    ]
