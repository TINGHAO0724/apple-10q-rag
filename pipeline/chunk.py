"""Stage 2 — Chunking: split text and tables into retrievable units."""

from dataclasses import dataclass
from pipeline.ingest import PDFContent


@dataclass
class Chunk:
    content: str
    content_type: str          # "text" | "table" | "image"
    source_file: str
    ticker: str
    filing_date: str
    form_type: str
    page_number: int | None
    chunk_index: int
    table_index: int | None = None
    image_index: int | None = None
    image_data: bytes | None = None
    image_ext: str | None = None
    saved_path: str | None = None   # path to saved image or table file on disk


def _split_text(text: str, max_chars: int = 2000, overlap: int = 200) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current = (current + "\n\n" + para).strip() if current else para
        else:
            if current:
                chunks.append(current)
            if len(para) > max_chars:
                lines = para.split("\n")
                sub = ""
                for line in lines:
                    if len(sub) + len(line) + 1 <= max_chars:
                        sub = (sub + "\n" + line).strip() if sub else line
                    else:
                        if sub:
                            chunks.append(sub)
                        sub = line[:max_chars]
                current = sub
            else:
                tail = chunks[-1][-overlap:] if chunks else ""
                current = (tail + "\n\n" + para).strip() if tail else para

    if current:
        chunks.append(current)
    return chunks


def chunk_pdf(content: PDFContent) -> list[Chunk]:
    chunks: list[Chunk] = []
    idx = 0
    base = {
        "source_file": content.source_file,
        "ticker": content.ticker,
        "filing_date": content.filing_date,
        "form_type": content.form_type,
    }

    for page in content.pages:
        for sub in _split_text(page.text):
            chunks.append(Chunk(
                content=sub,
                content_type="text",
                page_number=page.page_num,
                chunk_index=idx,
                **base,
            ))
            idx += 1

    for tbl in content.tables:
        chunks.append(Chunk(
            content=f"Financial table (page {tbl.page_num}):\n{tbl.markdown}",
            content_type="table",
            page_number=tbl.page_num,
            chunk_index=idx,
            table_index=tbl.table_idx,
            saved_path=tbl.saved_path,
            **base,
        ))
        idx += 1

    for img in content.images:
        chunks.append(Chunk(
            content=f"[Image from page {img.page_num}, {img.width}×{img.height}px]",
            content_type="image",
            page_number=img.page_num,
            chunk_index=idx,
            image_index=img.img_idx,
            image_data=img.data,
            image_ext=img.ext,
            saved_path=img.saved_path,
            **base,
        ))
        idx += 1

    return chunks
