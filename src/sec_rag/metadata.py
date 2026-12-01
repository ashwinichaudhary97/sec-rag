import re

COMPANY_ALIASES = {
    "AAPL": ("Apple", "Apple Inc"),
    "ABBV": ("AbbVie",),
    "ABT": ("Abbott", "Abbott Laboratories"),
    "ADBE": ("Adobe",),
    "AMD": ("Advanced Micro Devices",),
    "AMGN": ("Amgen",),
    "AVGO": ("Broadcom",),
    "AXP": ("American Express",),
    "BAC": ("Bank of America",),
    "BMY": ("Bristol Myers Squibb", "Bristol-Myers Squibb"),
    "C": ("Citigroup", "Citi"),
    "COF": ("Capital One",),
    "CRM": ("Salesforce",),
    "CSCO": ("Cisco", "Cisco Systems"),
    "CVS": ("CVS Health",),
    "GILD": ("Gilead", "Gilead Sciences"),
    "GOOGL": ("Alphabet", "Google", "GOOG"),
    "GS": ("Goldman Sachs",),
    "INTC": ("Intel",),
    "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "J&J"),
    "JPM": ("JPMorgan Chase", "JPMorgan", "JP Morgan"),
    "LLY": ("Eli Lilly", "Lilly"),
    "MA": ("Mastercard",),
    "MRK": ("Merck",),
    "MS": ("Morgan Stanley",),
    "MSFT": ("Microsoft", "Microsoft Corporation"),
    "NVDA": ("NVIDIA", "NVIDIA Corporation"),
    "ORCL": ("Oracle",),
    "PFE": ("Pfizer",),
    "PNC": ("PNC Financial Services",),
    "QCOM": ("Qualcomm",),
    "SCHW": ("Charles Schwab", "Schwab"),
    "TROW": ("T. Rowe Price", "T Rowe Price", "Price T Rowe Group"),
    "UNH": ("UnitedHealth Group", "UnitedHealth"),
    "V": ("Visa",),
    "AMZN": ("Amazon", "Amazon.com"),
}

AMBIGUOUS_TICKERS = {"C", "V", "MA", "MS"}

COMPANY_PATTERNS = {
    ticker: re.compile(
        r"\b(?:"
        + "|".join(
            re.escape(alias)
            for alias in sorted(
                (*aliases, ticker) if ticker not in AMBIGUOUS_TICKERS else aliases,
                key=len,
                reverse=True,
            )
        )
        + r")\b",
        re.IGNORECASE,
    )
    for ticker, aliases in COMPANY_ALIASES.items()
}

EXPLICIT_TICKER_PATTERNS = {
    ticker: re.compile(
        rf"(?:\${ticker}\b|\({ticker}\)|"
        rf"\b(?:ticker|NYSE|NASDAQ)\s*:?\s*{ticker}\b)"
    )
    for ticker in AMBIGUOUS_TICKERS
}

YEAR = r"(?:19|20)\d{2}"
YEAR_REFERENCE = rf"(?:FY\s*|fiscal\s+year\s+)?{YEAR}"
YEAR_LIST = (
    rf"{YEAR_REFERENCE}"
    rf"(?:\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)"
    rf"{YEAR_REFERENCE})*"
)

FILING_REFERENCE = r"(?:Form\s+)?(?:10-Ks?|annual\s+reports?|filings?)"

FILING_YEAR_PATTERNS = (
    re.compile(
        rf"\b({YEAR_LIST})\s+{FILING_REFERENCE}\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{FILING_REFERENCE}\s+(?:for\s+)?({YEAR_LIST})\b",
        re.IGNORECASE,
    ),
)


def extract_constraints(question: str) -> dict:
    tickers = {
        ticker
        for ticker, pattern in COMPANY_PATTERNS.items()
        if pattern.search(question)
    }

    tickers.update(
        ticker
        for ticker, pattern in EXPLICIT_TICKER_PATTERNS.items()
        if pattern.search(question)
    )

    filing_years = sorted(
        {
            int(year)
            for pattern in FILING_YEAR_PATTERNS
            for match in pattern.finditer(question)
            for year in re.findall(YEAR, match.group(1))
        }
    )

    return {
        "tickers": sorted(tickers),
        "filing_years": filing_years,
    }


def eligible_positions(
    chunks: list[dict],
    constraints: dict,
) -> list[int]:
    tickers = set(constraints["tickers"])
    years = set(constraints["filing_years"])

    return [
        position
        for position, chunk in enumerate(chunks)
        if (not tickers or chunk["ticker"] in tickers)
        and (not years or chunk["filing_year"] in years)
    ]
