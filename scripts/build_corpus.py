import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from sec_rag.ingestion import download_corpus
from sec_rag.parsing import parse_filing


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    records = json.loads(Path("data/filings.json").read_text(encoding="utf-8"))

    if not records:
        raise ValueError("Empty filing selection")

    accessions = {record["Accession"] for record in records}

    if len(accessions) != len(records):
        raise ValueError("Duplicate filing accessions")

    raw_dir = Path("data/raw")
    corpus_dir = Path("data/corpus")
    corpus_dir.mkdir(parents=True, exist_ok=True)

    download_corpus(records, raw_dir)

    manifest = []
    parser_version = version("sec2md")

    for number, record in enumerate(records, start=1):
        accession = record["Accession"]
        cik = record["CIK"]
        fiscal_year = record["FiscalYear"]

        raw = raw_dir / accession / record["Document"]
        parsed = corpus_dir / accession / f"{raw.stem}.json"
        parsed.parent.mkdir(parents=True, exist_ok=True)

        print(
            f"[{number}/{len(records)}] Parsing {record['Ticker']} FY{fiscal_year}",
            flush=True,
        )

        result = parse_filing(raw)

        if not result["text"].strip() or not result["elements"]:
            raise ValueError(f"Empty parsed filing: {accession}")

        result["metadata"] = {
            **record,
            "FilingType": "10-K",
        }

        parsed.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        manifest.append(
            {
                "ticker": record["Ticker"],
                "company": record["Company"],
                "sector": record["Sector"],
                "fiscal_year": fiscal_year,
                "period_end": record["PeriodEnd"],
                "filing_date": record["Filed"],
                "filing_type": "10-K",
                "accession": accession,
                "source_url": (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{cik}/{accession.replace('-', '')}/{raw.name}"
                ),
                "raw_path": raw.as_posix(),
                "parsed_path": parsed.as_posix(),
                "raw_sha256": sha256(raw),
                "parsed_sha256": sha256(parsed),
                "parser_version": parser_version,
            }
        )

        print(f"Parsed: {raw.name}", flush=True)

    Path("data/manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Corpus built: {len(manifest)} filings")


if __name__ == "__main__":
    main()
