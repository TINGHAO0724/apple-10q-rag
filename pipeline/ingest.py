"""Stage 1 — PDF Ingestion: extract text, tables, and images from each PDF."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PageText:
    page_num: int
    text: str


@dataclass
class Table:
    page_num: int
    table_idx: int
    markdown: str
    raw_rows: list
    saved_path: str | None = None   # relative path to saved .md file


@dataclass
class Image:
    page_num: int
    img_idx: int
    data: bytes
    width: int
    height: int
    ext: str = "png"
    saved_path: str | None = None   # relative path to saved image file


@dataclass
class PDFContent:
    source_file: str
    ticker: str
    filing_date: str
    form_type: str
    pages: list[PageText] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    images: list[Image] = field(default_factory=list)


def _parse_filename(filename: str) -> dict:
    stem = Path(filename).stem
    parts = stem.split("_", 2)
    return {
        "form_type": parts[0] if parts else "",
        "filing_date": parts[1] if len(parts) > 1 else "",
        "ticker": "AAPL",
    }


def _table_to_markdown(rows: list) -> str:
    if not rows:
        return ""
    cleaned = [[str(c or "").strip() for c in row] for row in rows]
    cleaned = [r for r in cleaned if any(c for c in r)]
    if not cleaned:
        return ""
    cols = max(len(r) for r in cleaned)
    cleaned = [r + [""] * (cols - len(r)) for r in cleaned]
    lines = [
        "| " + " | ".join(cleaned[0]) + " |",
        "| " + " | ".join(["---"] * cols) + " |",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in cleaned[1:]]
    return "\n".join(lines)


def extract_pdf(
    pdf_path: Path,
    extract_dir: Path | None = None,
    min_image_px: int = 80,
) -> PDFContent:
    """Extract text, tables, and images from a PDF.

    If extract_dir is given, images are saved as:
      <extract_dir>/<pdf_stem>/images/p<page>_i<idx>.<ext>
    and tables as:
      <extract_dir>/<pdf_stem>/tables/p<page>_t<idx>.md
    """
    import fitz

    meta = _parse_filename(pdf_path.name)
    content = PDFContent(**meta, source_file=pdf_path.name)

    img_dir = tbl_dir = None
    if extract_dir is not None:
        stem = pdf_path.stem
        img_dir = extract_dir / stem / "images"
        tbl_dir = extract_dir / stem / "tables"
        img_dir.mkdir(parents=True, exist_ok=True)
        tbl_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            content.pages.append(PageText(page_num=page_num, text=text))

        for img_idx, img_info in enumerate(page.get_images(full=True)):
            xref = img_info[0]
            try:
                base_img = doc.extract_image(xref)
                w, h = base_img["width"], base_img["height"]
                if w < min_image_px or h < min_image_px:
                    continue
                ext = base_img["ext"]
                img = Image(
                    page_num=page_num,
                    img_idx=img_idx,
                    data=base_img["image"],
                    width=w,
                    height=h,
                    ext=ext,
                )
                if img_dir is not None:
                    fname = f"p{page_num}_i{img_idx}.{ext}"
                    fpath = img_dir / fname
                    fpath.write_bytes(base_img["image"])
                    img.saved_path = str(fpath.relative_to(extract_dir.parent))
                content.images.append(img)
            except Exception:
                pass
    doc.close()

    try:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                for tbl_idx, rows in enumerate(page.extract_tables() or []):
                    md = _table_to_markdown(rows)
                    if not md:
                        continue
                    tbl = Table(
                        page_num=page_num,
                        table_idx=tbl_idx,
                        markdown=md,
                        raw_rows=rows,
                    )
                    if tbl_dir is not None:
                        fname = f"p{page_num}_t{tbl_idx}.md"
                        fpath = tbl_dir / fname
                        fpath.write_text(md, encoding="utf-8")
                        tbl.saved_path = str(fpath.relative_to(extract_dir.parent))
                    content.tables.append(tbl)
    except Exception:
        pass

    return content
