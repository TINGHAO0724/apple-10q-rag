"""
Multi-modal RAG pipeline for Apple 10-Q filings.

Commands:
  python run_pipeline.py ingest [--limit N] [--no-captions]
  python run_pipeline.py search "<query>" [--top-k N]
  python run_pipeline.py stats
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pipeline.ingest import extract_pdf
from pipeline.chunk import chunk_pdf
from pipeline.embed import Embedder, caption_image
from pipeline.index import create_index, get_es, get_indexed_files, bulk_index
from pipeline.retrieve import hybrid_search

PDF_DIR = Path(__file__).parent / "AAPL_10Q"
EXTRACT_DIR = Path(__file__).parent / "extracted"


def run_ingest(limit: int | None = None, caption_images: bool = True) -> None:
    print("Initializing embedder (downloading model on first run)…")
    embedder = Embedder()
    print(f"  Model: {embedder.MODEL_NAME}  dims={embedder.dims}")

    es = get_es()
    create_index(es, dims=embedder.dims)

    already_done = get_indexed_files(es)
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    pdfs = [p for p in pdfs if p.name not in already_done]
    if limit:
        pdfs = pdfs[:limit]

    print(f"Already indexed: {len(already_done)} files")
    print(f"To process:      {len(pdfs)} files\n")

    if not pdfs:
        print("Nothing to do — all files already indexed.")
        return

    anthropic_client = None
    if caption_images:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if api_key:
            import anthropic
            anthropic_client = anthropic.Anthropic(api_key=api_key)
            print("Image captioning: enabled (claude-haiku-4-5)\n")
        else:
            print("ANTHROPIC_API_KEY not set — skipping image captions.\n")

    total = 0
    for i, pdf_path in enumerate(pdfs, start=1):
        print(f"[{i}/{len(pdfs)}] {pdf_path.name}")

        try:
            # Stage 1 — Ingest (saves images + tables to extracted/<stem>/)
            content = extract_pdf(pdf_path, extract_dir=EXTRACT_DIR)
            print(f"  pages={len(content.pages)}  tables={len(content.tables)}  images={len(content.images)}")

            # Stage 2 — Chunk
            chunks = chunk_pdf(content)
            txt = sum(1 for c in chunks if c.content_type == "text")
            tbl = sum(1 for c in chunks if c.content_type == "table")
            img = sum(1 for c in chunks if c.content_type == "image")
            print(f"  chunks: {txt} text  {tbl} table  {img} image")

            # Stage 3 — Caption images with Claude
            if anthropic_client:
                img_chunks = [c for c in chunks if c.content_type == "image" and c.image_data]
                if img_chunks:
                    print(f"  Captioning {len(img_chunks)} images…", end=" ", flush=True)
                    for ch in img_chunks:
                        ch.content = (
                            f"Image (page {ch.page_number}): "
                            + caption_image(ch.image_data, ch.image_ext or "png", anthropic_client)
                        )
                    print("done")
                    time.sleep(0.3)  # light API rate-limit courtesy

            # Stage 3 — Embed all chunks
            texts = [c.content for c in chunks]
            print(f"  Embedding {len(texts)} chunks…", end=" ", flush=True)
            embeddings = embedder.embed_batch(texts)
            print("done")

            # Stage 4 — Index
            docs = [
                {
                    "content":      ch.content,
                    "content_type": ch.content_type,
                    "embedding":    emb,
                    "source_file":  ch.source_file,
                    "ticker":       ch.ticker,
                    "filing_date":  ch.filing_date,
                    "form_type":    ch.form_type,
                    "page_number":  ch.page_number,
                    "chunk_index":  ch.chunk_index,
                    "table_index":  ch.table_index,
                    "image_index":  ch.image_index,
                    "saved_path":   ch.saved_path,
                }
                for ch, emb in zip(chunks, embeddings)
            ]
            n = bulk_index(es, docs)
            print(f"  Indexed {n} docs  ✓\n")
            total += n

        except Exception as exc:
            import traceback
            print(f"  ERROR: {exc}")
            traceback.print_exc()
            print()

    print(f"Pipeline complete — {total} total documents indexed.")


def run_search(query: str, top_k: int = 5) -> None:
    embedder = Embedder()
    es = get_es()
    results = hybrid_search(query, embedder, es, top_k=top_k)

    if not results:
        print("No results found.")
        return

    print(f"\nTop {len(results)} results for: \"{query}\"\n" + "─" * 60)
    for i, r in enumerate(results, start=1):
        print(f"[{i}] {r['content_type'].upper():6}  {r['source_file']}  p.{r['page_number']}  score={r['score']:.3f}")
        print(f"     Filing: {r['filing_date']}")
        snippet = r["content"].replace("\n", " ")[:300]
        print(f"     {snippet}…\n")


def run_ask(question: str, top_k: int = 5, no_rerank: bool = False) -> None:
    from pipeline.rerank import Reranker
    from pipeline.answer import generate_answer, format_answer

    embedder = Embedder()
    es = get_es()

    # Retrieve a wider candidate set so the reranker has room to work
    fetch_k = top_k * 4 if not no_rerank else top_k
    print(f"Retrieving {fetch_k} candidates via hybrid search…")
    candidates = hybrid_search(question, embedder, es, top_k=fetch_k)

    if not candidates:
        print("No results found in index.")
        return

    # Neural rerank → keep top_k
    if not no_rerank:
        print(f"Reranking with cross-encoder → keeping top {top_k}…\n")
        reranker = Reranker()
        results = reranker.rerank(question, candidates, top_k=top_k)
    else:
        results = candidates[:top_k]

    out = generate_answer(question, results)
    print(format_answer(out))


def run_stats() -> None:
    from pipeline.index import INDEX
    es = get_es()
    if not es.indices.exists(index=INDEX):
        print(f"Index '{INDEX}' does not exist. Run: python run_pipeline.py ingest")
        return
    count = es.count(index=INDEX)["count"]
    files = get_indexed_files(es)
    type_agg = es.search(
        index=INDEX,
        body={"size": 0, "aggs": {"types": {"terms": {"field": "content_type"}}}},
    )
    type_counts = {b["key"]: b["doc_count"] for b in type_agg["aggregations"]["types"]["buckets"]}
    print(f"Index '{INDEX}'")
    print(f"  Total docs : {count}")
    print(f"  Source files: {len(files)}")
    for ct, n in sorted(type_counts.items()):
        print(f"  {ct:8}: {n}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apple 10-Q multi-modal RAG pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest PDFs into Elasticsearch")
    p_ingest.add_argument("--limit", type=int, help="Max PDFs to process this run")
    p_ingest.add_argument("--no-captions", action="store_true", help="Skip image captioning")

    p_search = sub.add_parser("search", help="Run a hybrid search query")
    p_search.add_argument("query", help="Natural-language search query")
    p_search.add_argument("--top-k", type=int, default=5)

    sub.add_parser("stats", help="Show index statistics")

    p_ask = sub.add_parser("ask", help="Ask a question — retrieve, rerank, then answer with Claude")
    p_ask.add_argument("question", help="Natural-language question")
    p_ask.add_argument("--top-k", type=int, default=5, help="Final passages sent to Claude (default 5)")
    p_ask.add_argument("--no-rerank", action="store_true", help="Skip neural reranking")

    args = parser.parse_args()

    if args.cmd == "ingest":
        run_ingest(limit=args.limit, caption_images=not args.no_captions)
    elif args.cmd == "search":
        run_search(args.query, top_k=args.top_k)
    elif args.cmd == "stats":
        run_stats()
    elif args.cmd == "ask":
        run_ask(args.question, top_k=args.top_k, no_rerank=args.no_rerank)
