"""
SEC EDGAR Filing Downloader
Usage examples:
  python download_sec_filings.py --ticker AAPL --form 10-Q --format pdf
  python download_sec_filings.py --ticker MSFT --form 10-K --start 2020-01-01 --end 2024-12-31 --format pdf
  python download_sec_filings.py --ticker TSLA --form 10-Q --start 2022-01-01 --limit 8
  python download_sec_filings.py --ticker AAPL --form 10-Q --dry-run
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import requests

EDGAR_DATA_URL = "https://data.sec.gov"
EDGAR_ARCHIVE_URL = "https://www.sec.gov"
HEADERS = {"User-Agent": "Research Script tinghao@example.com"}


def resolve_cik(ticker: str) -> tuple[str, str]:
    """Return (zero-padded CIK, company name) for a ticker symbol."""
    resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=HEADERS)
    resp.raise_for_status()
    ticker_upper = ticker.upper()
    for entry in resp.json().values():
        if entry["ticker"].upper() == ticker_upper:
            return str(entry["cik_str"]).zfill(10), entry["title"]
    sys.exit(f"Ticker '{ticker}' not found in SEC EDGAR.")


def get_filings(cik: str, form_type: str) -> list[dict]:
    """Return all filings of the given form type for a CIK."""
    resp = requests.get(f"{EDGAR_DATA_URL}/submissions/CIK{cik}.json", headers=HEADERS)
    resp.raise_for_status()
    data = resp.json()

    filings = []

    def extract(batch):
        forms = batch["form"]
        for i, form in enumerate(forms):
            if form.upper() == form_type.upper():
                filings.append({
                    "accessionNumber": batch["accessionNumber"][i],
                    "filingDate": batch["filingDate"][i],
                    "primaryDocument": batch["primaryDocument"][i],
                    "reportDate": batch.get("reportDate", [""] * len(forms))[i],
                    "form": form,
                })

    extract(data["filings"]["recent"])
    for extra in data["filings"].get("files", []):
        resp = requests.get(f"{EDGAR_DATA_URL}/submissions/{extra['name']}", headers=HEADERS)
        resp.raise_for_status()
        extract(resp.json())
        time.sleep(0.15)

    return filings


def filter_filings(
    filings: list[dict],
    start: Optional[str],
    end: Optional[str],
    limit: Optional[int],
) -> list[dict]:
    filtered = filings
    if start:
        filtered = [f for f in filtered if f["filingDate"] >= start]
    if end:
        filtered = [f for f in filtered if f["filingDate"] <= end]
    filtered.sort(key=lambda f: f["filingDate"])
    if limit:
        filtered = filtered[-limit:]
    return filtered


def get_filing_documents(cik_plain: str, accession_number: str) -> list[dict]:
    """Fetch the filing index and return list of {name, type} documents."""
    accession_clean = accession_number.replace("-", "")
    url = f"{EDGAR_ARCHIVE_URL}/Archives/edgar/data/{cik_plain}/{accession_clean}/{accession_number}-index.json"
    resp = requests.get(url, headers=HEADERS)
    if resp.status_code != 200:
        return []
    try:
        return resp.json().get("documents", [])
    except Exception:
        return []


def find_pdf_in_documents(documents: list[dict]) -> Optional[str]:
    """Return the filename of the primary PDF in the filing, if any."""
    for doc in documents:
        name = doc.get("name", "")
        doc_type = doc.get("type", "")
        # Prefer the primary form document (not exhibits)
        if name.lower().endswith(".pdf") and doc_type not in ("EX-31.1", "EX-31.2", "EX-32.1", "EX-32.2"):
            return name
    return None


def html_to_pdf(html_content: bytes, output_path: Path) -> bool:
    """Convert HTML bytes to PDF using a headless Chromium browser. Returns True on success."""
    try:
        from playwright.sync_api import sync_playwright
        html_str = html_content.decode("utf-8", errors="replace")
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.set_content(html_str, wait_until="load")
            page.pdf(path=str(output_path), format="Letter", print_background=True)
            browser.close()
        return True
    except Exception as e:
        print(f"  PDF conversion failed: {e}")
        return False


def download_filing(filing: dict, cik: str, output_dir: Path, fmt: str) -> None:
    accession = filing["accessionNumber"]
    accession_clean = accession.replace("-", "")
    filing_date = filing["filingDate"]
    cik_plain = str(int(cik))
    form_slug = filing["form"].replace("-", "")
    base_name = f"{form_slug}_{filing_date}_{accession}"

    if fmt == "pdf":
        pdf_path = output_dir / f"{base_name}.pdf"
        if pdf_path.exists():
            print(f"  Already exists: {pdf_path.name}")
            return

        # 1. Try to find a native PDF in the filing index
        documents = get_filing_documents(cik_plain, accession)
        pdf_doc = find_pdf_in_documents(documents)

        if pdf_doc:
            url = f"{EDGAR_ARCHIVE_URL}/Archives/edgar/data/{cik_plain}/{accession_clean}/{pdf_doc}"
            resp = requests.get(url, headers=HEADERS)
            resp.raise_for_status()
            pdf_path.write_bytes(resp.content)
            print(f"  Saved (native PDF): {pdf_path.name}  ({len(resp.content) / 1024:.0f} KB)")
            return

        # 2. Fall back: download HTML and convert to PDF
        primary_doc = filing["primaryDocument"]
        url = f"{EDGAR_ARCHIVE_URL}/Archives/edgar/data/{cik_plain}/{accession_clean}/{primary_doc}"
        resp = requests.get(url, headers=HEADERS)
        resp.raise_for_status()

        print(f"  Converting HTML → PDF ...", end=" ", flush=True)
        if html_to_pdf(resp.content, pdf_path):
            print(f"saved {pdf_path.name}  ({pdf_path.stat().st_size / 1024:.0f} KB)")
        else:
            # Last resort: save as HTML
            htm_path = output_dir / f"{base_name}.htm"
            htm_path.write_bytes(resp.content)
            print(f"  Saved as HTML (no PDF available): {htm_path.name}")

    else:
        # Original HTML/text download
        primary_doc = filing["primaryDocument"]
        ext = Path(primary_doc).suffix or ".htm"
        out_path = output_dir / f"{base_name}{ext}"
        if out_path.exists():
            print(f"  Already exists: {out_path.name}")
            return
        url = f"{EDGAR_ARCHIVE_URL}/Archives/edgar/data/{cik_plain}/{accession_clean}/{primary_doc}"
        resp = requests.get(url, headers=HEADERS)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        print(f"  Saved: {out_path.name}  ({len(resp.content) / 1024:.0f} KB)")


def main():
    parser = argparse.ArgumentParser(
        description="Download SEC EDGAR filings for any public company."
    )
    parser.add_argument("--ticker", required=True, help="Stock ticker (e.g. AAPL)")
    parser.add_argument(
        "--form", default="10-Q",
        help="SEC form type (default: 10-Q). E.g. 10-K, 8-K, 20-F"
    )
    parser.add_argument("--start", help="Start date filter YYYY-MM-DD (inclusive)")
    parser.add_argument("--end", help="End date filter YYYY-MM-DD (inclusive)")
    parser.add_argument("--limit", type=int, help="Max number of most-recent filings to download")
    parser.add_argument(
        "--format", dest="fmt", choices=["pdf", "htm"], default="htm",
        help="Output file format: pdf or htm (default: htm)"
    )
    parser.add_argument("--out", help="Output directory (default: ./<TICKER>_<FORM>/)")
    parser.add_argument("--dry-run", action="store_true", help="List filings without downloading")
    args = parser.parse_args()

    print(f"Resolving ticker {args.ticker}...")
    cik, company_name = resolve_cik(args.ticker)
    print(f"  {company_name}  (CIK: {cik})")

    print(f"Fetching {args.form} filings...")
    all_filings = get_filings(cik, args.form)
    filings = filter_filings(all_filings, args.start, args.end, args.limit)
    print(f"Found {len(all_filings)} total {args.form} filings, {len(filings)} match filters.\n")

    if not filings:
        print("No filings match the given filters.")
        return

    output_dir = Path(args.out or f"{args.ticker.upper()}_{args.form.replace('-', '')}")
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, filing in enumerate(filings, 1):
        print(f"[{i}/{len(filings)}] {filing['form']}  filed {filing['filingDate']}  period {filing['reportDate']}")
        if args.dry_run:
            continue
        try:
            download_filing(filing, cik, output_dir, args.fmt)
        except Exception as e:
            print(f"  ERROR: {e}")
        time.sleep(0.15)

    if not args.dry_run:
        manifest = output_dir / "manifest.json"
        manifest.write_text(json.dumps(filings, indent=2))
        print(f"\nDone. {len(filings)} filings saved to: {output_dir}/")
        print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
