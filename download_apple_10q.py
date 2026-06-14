import requests
import time
import json
from pathlib import Path

CIK = "0000320193"
EDGAR_DATA_URL = "https://data.sec.gov"
EDGAR_ARCHIVE_URL = "https://www.sec.gov"

# SEC requires a descriptive User-Agent with contact info
HEADERS_DATA = {
    "User-Agent": "Research Script tinghao@example.com",
    "Accept-Encoding": "gzip, deflate",
}

HEADERS_ARCHIVE = {
    "User-Agent": "Research Script tinghao@example.com",
    "Accept-Encoding": "gzip, deflate",
}


def get_all_10q_filings():
    """Fetch all 10-Q filings from EDGAR submissions API, including paginated history."""
    url = f"{EDGAR_DATA_URL}/submissions/CIK{CIK}.json"
    resp = requests.get(url, headers=HEADERS_DATA)
    resp.raise_for_status()
    data = resp.json()

    print(f"Company: {data['name']}")

    filings = []

    def extract_10q(batch):
        forms = batch["form"]
        for i, form in enumerate(forms):
            if form == "10-Q":
                filings.append({
                    "accessionNumber": batch["accessionNumber"][i],
                    "filingDate": batch["filingDate"][i],
                    "primaryDocument": batch["primaryDocument"][i],
                    "reportDate": batch.get("reportDate", [""] * len(forms))[i],
                })

    extract_10q(data["filings"]["recent"])

    # Older filings are paginated into separate files
    for extra_file in data["filings"].get("files", []):
        url = f"{EDGAR_DATA_URL}/submissions/{extra_file['name']}"
        resp = requests.get(url, headers=HEADERS_DATA)
        resp.raise_for_status()
        extract_10q(resp.json())
        time.sleep(0.2)

    return filings


def download_filing(filing, output_dir: Path):
    accession_clean = filing["accessionNumber"].replace("-", "")
    primary_doc = filing["primaryDocument"]
    filing_date = filing["filingDate"]
    cik_plain = str(int(CIK))  # strip leading zeros for archive URL

    url = f"{EDGAR_ARCHIVE_URL}/Archives/edgar/data/{cik_plain}/{accession_clean}/{primary_doc}"

    ext = Path(primary_doc).suffix or ".htm"
    filename = f"10Q_{filing_date}_{filing['accessionNumber']}{ext}"
    filepath = output_dir / filename

    if filepath.exists():
        print(f"  Already exists: {filename}")
        return

    resp = requests.get(url, headers=HEADERS_ARCHIVE)
    resp.raise_for_status()

    filepath.write_bytes(resp.content)
    size_kb = len(resp.content) / 1024
    print(f"  Saved: {filename}  ({size_kb:.0f} KB)")


def main():
    output_dir = Path(__file__).parent / "apple_10q"
    output_dir.mkdir(exist_ok=True)

    print("Fetching Apple 10-Q filing list from SEC EDGAR...")
    filings = get_all_10q_filings()
    filings.sort(key=lambda f: f["filingDate"])
    print(f"Found {len(filings)} 10-Q filings\n")

    for i, filing in enumerate(filings, 1):
        print(f"[{i}/{len(filings)}] {filing['filingDate']}")
        try:
            download_filing(filing, output_dir)
        except Exception as e:
            print(f"  ERROR: {e}")
        time.sleep(0.15)  # respect SEC rate limit (~10 req/s)

    print(f"\nDone. Files saved to: {output_dir}")

    # Save a manifest of all filings
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(filings, indent=2))
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
