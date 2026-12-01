import pytest

from sec_rag.metadata import extract_constraints


@pytest.mark.parametrize(
    ("question", "expected_years"),
    [
        ("Compare Oracle's FY2023 and FY2024 10-Ks.", [2023, 2024]),
        ("Review Intel's annual reports for 2023 and 2025.", [2023, 2025]),
        ("Compare Adobe's 2023, 2024, and 2025 filings.", [2023, 2024, 2025]),
        ("Review Pfizer's FY2024 Form 10-K.", [2024]),
        ("Compare Visa's 2023 and 2024 revenue.", []),
        ("What was Oracle's 2023 revenue in its FY2025 10-K?", [2025]),
        ("Review Cisco's annual report.", []),
    ],
)
def test_filing_year_references(question, expected_years):
    assert extract_constraints(question)["filing_years"] == expected_years
