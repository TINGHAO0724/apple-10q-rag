"""Stage 4 — Indexing: create ES index and bulk-insert chunks."""

from elasticsearch import Elasticsearch, helpers

INDEX = "apple_10q_rag"


def get_es() -> Elasticsearch:
    return Elasticsearch(
        "http://localhost:9200",
        basic_auth=("elastic", "fk1YCiSI"),
        request_timeout=60,
    )


def create_index(es: Elasticsearch, dims: int) -> None:
    if es.indices.exists(index=INDEX):
        print(f"Index '{INDEX}' already exists — skipping creation.")
        return

    es.indices.create(
        index=INDEX,
        body={
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
            },
            "mappings": {
                "properties": {
                    "content":       {"type": "text", "analyzer": "english"},
                    "content_type":  {"type": "keyword"},
                    "embedding":     {"type": "dense_vector", "dims": dims,
                                      "index": True, "similarity": "cosine"},
                    "source_file":   {"type": "keyword"},
                    "ticker":        {"type": "keyword"},
                    "filing_date":   {"type": "keyword"},
                    "form_type":     {"type": "keyword"},
                    "page_number":   {"type": "integer"},
                    "chunk_index":   {"type": "integer"},
                    "table_index":   {"type": "integer"},
                    "image_index":   {"type": "integer"},
                    "saved_path":    {"type": "keyword"},
                }
            },
        },
    )
    print(f"Created index '{INDEX}' ({dims}-dim dense_vector, cosine).")


def get_indexed_files(es: Elasticsearch) -> set[str]:
    if not es.indices.exists(index=INDEX):
        return set()
    res = es.search(
        index=INDEX,
        body={"size": 0, "aggs": {"files": {"terms": {"field": "source_file", "size": 10000}}}},
    )
    return {b["key"] for b in res["aggregations"]["files"]["buckets"]}


def bulk_index(es: Elasticsearch, docs: list[dict]) -> int:
    actions = [{"_index": INDEX, "_source": d} for d in docs]
    ok, errors = helpers.bulk(es, actions, chunk_size=200, raise_on_error=False)
    if errors:
        print(f"  {len(errors)} bulk errors")
    return ok
