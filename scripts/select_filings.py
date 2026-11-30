import json
from collections import Counter
from pathlib import Path

from lxml import html

from sec_rag.ingestion import download_filing, fetch

SECTORS = {
    "technology": (
        "AAPL",
        "MSFT",
        "NVDA",
        "GOOGL",
        "AVGO",
        "AMD",
        "INTC",
        "CSCO",
        "ORCL",
        "CRM",
        "ADBE",
        "QCOM",
    ),
    "financial_services": (
        "JPM",
        "BAC",
        "PNC",
        "C",
        "GS",
        "MS",
        "AXP",
        "V",
        "MA",
        "TROW",
        "SCHW",
        "COF",
    ),
    "healthcare": (
        "UNH",
        "JNJ",
        "PFE",
        "MRK",
        "ABBV",
        "LLY",
        "BMY",
        "AMGN",
        "GILD",
        "CVS",
        "ABT",
    ),
}

YEARS = (2023, 2024, 2025)
CACHE = Path("data/raw")

# Salesforce FY2026 carries an incorrect XBRL fiscal-year label.
FISCAL_YEAR_CORRECTIONS = {
    "0001108524-26-000060": 2026,
}


def reported_fiscal_year(path: Path) -> int:
    document = html.parse(str(path))

    elements = document.xpath("//*[@name='dei:DocumentFiscalYearFocus']")

    years = {int(element.text_content().strip()) for element in elements}

    if len(years) != 1:
        raise ValueError(
            f"{path.name}: expected one reported fiscal year, found {years}"
        )

    return years.pop()


def select_filings(ticker, cik, company, sector):
    url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    submissions = json.loads(fetch(url))
    candidates = {}

    def collect(history):
        for i, form in enumerate(history["form"]):
            if form != "10-K":
                continue

            period = history["reportDate"][i]

            if not period or not ("2022-07-01" <= period <= "2026-06-30"):
                continue

            accession = history["accessionNumber"][i]

            candidates[accession] = {
                "Ticker": ticker,
                "Company": company,
                "CIK": cik,
                "Sector": sector,
                "PeriodEnd": period,
                "Filed": history["filingDate"][i],
                "Accession": accession,
                "Document": history["primaryDocument"][i],
            }

    collect(submissions["filings"]["recent"])

    for archive in submissions["filings"]["files"]:
        if archive["filingTo"] < "2022-07-01":
            continue

        history = json.loads(
            fetch("https://data.sec.gov/submissions/" + archive["name"])
        )
        collect(history)

    selected = {}
    errors = []

    for accession, record in candidates.items():
        document = record["Document"]

        if not document:
            errors.append(f"Missing document: {accession}")
            continue

        corrected_year = FISCAL_YEAR_CORRECTIONS.get(accession)

        if corrected_year is not None and corrected_year not in YEARS:
            print(
                f"{ticker}: excluded {accession} (verified FY{corrected_year})",
                flush=True,
            )
            continue

        path = CACHE / accession / document

        if not path.exists() or path.stat().st_size == 0:
            url = (
                "https://www.sec.gov/Archives/edgar/data/"
                f"{cik}/{accession.replace('-', '')}/{document}"
            )
            download_filing(url, path)

        try:
            year = (
                corrected_year
                if corrected_year is not None
                else reported_fiscal_year(path)
            )
        except (ValueError, html.etree.LxmlError) as exc:
            errors.append(f"{accession}: {exc}")
            continue

        if year not in YEARS:
            continue

        if year in selected:
            previous = selected[year]["Accession"]
            errors.append(f"Duplicate FY{year}: {previous}, {accession}")
            continue

        record["FiscalYear"] = year
        selected[year] = record

    if set(selected) != set(YEARS):
        errors.append(f"Expected {YEARS}, found {sorted(selected)}")

    return list(selected.values()), errors


def main():
    companies = json.loads(fetch("https://www.sec.gov/files/company_tickers.json"))

    lookup = {record["ticker"]: record for record in companies.values()}

    records = []
    failures = {}

    for sector, tickers in SECTORS.items():
        for ticker in tickers:
            company = lookup[ticker]

            selected, errors = select_filings(
                ticker,
                company["cik_str"],
                company["title"],
                sector,
            )

            if errors:
                failures[ticker] = errors
                print(
                    f"{ticker}: validation failed",
                    flush=True,
                )
                continue

            records.extend(selected)
            print(
                f"{ticker}: FY2023-FY2025 verified",
                flush=True,
            )

    if failures:
        print("\nSelection discrepancies:")

        for ticker, errors in failures.items():
            for error in errors:
                print(f"{ticker}: {error}")

        raise RuntimeError(
            f"Selection failed for {len(failures)} companies. "
            "Existing filings.json was not modified."
        )

    if len(records) != 105:
        raise ValueError("Expected exactly 105 filings.")

    if len({r["Accession"] for r in records}) != 105:
        raise ValueError("Duplicate accession detected.")

    records.sort(key=lambda r: (r["Ticker"], r["FiscalYear"]))

    Path("data/filings.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nFilings by sector:")
    for sector, count in Counter(r["Sector"] for r in records).items():
        print(f"{sector}: {count}")

    print("\nFilings by fiscal year:")
    for year, count in sorted(Counter(r["FiscalYear"] for r in records).items()):
        print(f"{year}: {count}")

    print(f"\nSelected {len(records)} unique filings.")


if __name__ == "__main__":
    main()
