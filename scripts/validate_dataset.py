"""Read-only validation of the frozen SEC 10-K evaluation pool and optional split."""

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

MANIFEST_HASH = "46d00832cb28310c00c5c311f349ef9daf4bca572f1141d8cd050247beb287fc"
POOL_HASH = "96035ca4ac43b00413b7174b007483120db9a5afb42f83fa1e1c92555ad53ee1"
TOTAL = dict(
    single_hop=35, exact_term=20, multi_hop=30, table_lookup=35, adversarial=30
)
DEV = dict(single_hop=25, exact_term=15, multi_hop=20, table_lookup=25, adversarial=15)
HELDOUT = dict(
    single_hop=10, exact_term=5, multi_hop=10, table_lookup=10, adversarial=15
)
FIELDS = set(
    (
        "question_id question category adversarial_subtype answerable "
        "reference_answer gold_evidence expected_constraints annotation_note"
    ).split()
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def normalized(value):
    return "".join(
        c
        for c in unicodedata.normalize("NFKC", value).casefold()
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def load_records(path):
    raw = path.read_bytes()
    records = {}
    for line in raw.splitlines():
        record = json.loads(line)
        require(
            isinstance(record, dict) and set(record) == FIELDS, "Invalid record schema"
        )
        qid = record["question_id"]
        require(nonempty(qid) and qid not in records, f"Invalid or duplicate ID: {qid}")
        records[qid] = record
    return raw, records


def validate_pool(records, filings, texts):
    require(len(records) == 150, "Expected 150 questions")
    require(
        Counter(r["category"] for r in records.values()) == TOTAL,
        "Category counts differ",
    )
    require(
        Counter(r["adversarial_subtype"] for r in records.values())
        == {None: 120, "answerable_near_miss": 10, "unanswerable": 20},
        "Subtype counts differ",
    )
    questions, companies, accessions = set(), set(), set()
    units = locations = answerable = 0
    for qid, r in records.items():

        def check(ok, message):
            require(ok, f"{qid}: {message}")

        check(nonempty(r["question"]), "Missing question")
        check(isinstance(r["annotation_note"], str), "Invalid annotation note type")
        check(
            r["answerable"] is not False or nonempty(r["annotation_note"]),
            "Missing unanswerability rationale",
        )
        q = normalized(r["question"])
        check(q and q not in questions, "Duplicate normalized question")
        questions.add(q)
        a, subtype = r["answerable"], r["adversarial_subtype"]
        check(type(a) is bool, "Invalid answerability")
        check(
            (r["category"] == "adversarial") == (subtype is not None), "Invalid subtype"
        )
        check(a == (subtype != "unanswerable"), "Subtype/answerability mismatch")
        check(
            nonempty(r["reference_answer"]) if a else r["reference_answer"] is None,
            "Invalid answer",
        )
        evidence = r["gold_evidence"]
        check(
            isinstance(evidence, list) and bool(evidence) == a,
            "Invalid evidence presence",
        )
        constraints = r["expected_constraints"]
        check(
            isinstance(constraints, dict)
            and set(constraints) == {"tickers", "filing_years"},
            "Invalid constraints",
        )
        tickers, years = constraints["tickers"], constraints["filing_years"]
        check(
            isinstance(tickers, list)
            and bool(tickers)
            and all(nonempty(t) for t in tickers),
            "Invalid tickers",
        )
        check(
            isinstance(years, list)
            and all(type(y) is int and y in (2023, 2024, 2025) for y in years),
            "Invalid years",
        )
        check(
            len(set(tickers)) == len(tickers) and len(set(years)) == len(years),
            "Duplicate constraints",
        )
        check(
            all(
                any(
                    f["ticker"] == t and (not years or f["fiscal_year"] in years)
                    for f in filings.values()
                )
                for t in tickers
            ),
            "Unknown company/year constraint",
        )
        companies.update(tickers)
        answerable += a
        seen_units = set()
        for unit in evidence:
            check(
                isinstance(unit, dict) and set(unit) == {"unit_id", "locations"},
                "Invalid unit schema",
            )
            uid = unit["unit_id"]
            check(
                nonempty(uid) and uid not in seen_units, "Invalid or duplicate unit ID"
            )
            seen_units.add(uid)
            check(
                isinstance(unit["locations"], list) and bool(unit["locations"]),
                "Empty locations",
            )
            units += 1
            seen_locations = set()
            for loc in unit["locations"]:
                check(
                    isinstance(loc, dict)
                    and set(loc) == {"accession", "start", "end", "text"},
                    "Invalid location schema",
                )
                acc, start, end = loc["accession"], loc["start"], loc["end"]
                check(acc in filings, "Unknown accession")
                f, text = filings[acc], texts[acc]
                check(
                    f["ticker"] in tickers and (not years or f["fiscal_year"] in years),
                    "Evidence outside constraints",
                )
                check(
                    type(start) is int
                    and type(end) is int
                    and 0 <= start < end <= len(text),
                    "Invalid offsets",
                )
                check(
                    nonempty(loc["text"]) and text[start:end] == loc["text"],
                    f"Canonical text mismatch: {acc}:{start}-{end}",
                )
                check((acc, start, end) not in seen_locations, "Duplicate location")
                seen_locations.add((acc, start, end))
                accessions.add(acc)
                locations += 1
    require(
        (answerable, units, locations, len(companies), len(accessions))
        == (130, 164, 271, 35, 102),
        "Frozen aggregate counts differ",
    )
    print(
        f"PASS: {len(records)} questions; {answerable} answerable; "
        f"{units} units; {locations} exact locations; "
        f"{len(companies)} companies; {len(accessions)} evidence filings"
    )


def load_corpus(root):
    raw = (root / "data/manifest.json").read_bytes()
    require(digest(raw) == MANIFEST_HASH, "Manifest fingerprint mismatch")
    manifest = json.loads(raw)
    require(
        isinstance(manifest, list) and len(manifest) == 105,
        "Expected 105 manifest entries",
    )
    filings, texts = {}, {}
    for f in manifest:
        acc = f["accession"]
        require(acc not in filings, f"Duplicate accession: {acc}")
        raw = (root / f["parsed_path"]).read_bytes()
        require(digest(raw) == f["parsed_sha256"], f"Parsed hash mismatch: {acc}")
        doc = json.loads(raw)
        m = doc["metadata"]
        for mk, fk in [
            ("Ticker", "ticker"),
            ("Accession", "accession"),
            ("FiscalYear", "fiscal_year"),
            ("PeriodEnd", "period_end"),
            ("FilingType", "filing_type"),
        ]:
            require(m[mk] == f[fk], f"Metadata mismatch: {acc} {mk}")
        require(nonempty(doc["text"]), f"Empty canonical text: {acc}")
        filings[acc], texts[acc] = f, doc["text"]
    print("PASS: frozen manifest and 105 parsed filing hashes and metadata")
    return filings, texts


def validate_split(pool, dev_path, heldout_path):
    for path, counts in [(dev_path, DEV), (heldout_path, HELDOUT)]:
        raw, records = load_records(path)
        require(
            Counter(r["category"] for r in records.values()) == counts,
            f"Category allocation mismatch: {path}",
        )
        require(
            Counter(
                r["adversarial_subtype"]
                for r in records.values()
                if r["category"] == "adversarial"
            )
            == {"answerable_near_miss": 5, "unanswerable": 10},
            f"Subtype allocation mismatch: {path}",
        )
        require(
            all(pool.get(qid) == r for qid, r in records.items()),
            f"Changed or unknown record: {path}",
        )
        print(f"PASS: {path.name}: {len(records)} records; SHA256 {digest(raw)}")
        if path == dev_path:
            dev_ids = set(records)
        else:
            require(
                not dev_ids.intersection(records)
                and dev_ids.union(records) == set(pool),
                "Split overlap or missing records",
            )
    print("PASS: disjoint and complete split")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--heldout", type=Path)
    args = parser.parse_args()
    try:
        require(
            bool(args.dev) == bool(args.heldout), "Supply both split files or neither"
        )
        raw, pool = load_records(args.pool)
        require(digest(raw) == POOL_HASH, "Pool fingerprint mismatch")
        print(f"PASS: pool SHA256 {digest(raw)}")
        filings, texts = load_corpus(args.root)
        validate_pool(pool, filings, texts)
        if args.dev:
            validate_split(pool, args.dev, args.heldout)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print("PASS: all requested deterministic checks; semantic correctness not tested")
    return 0


if __name__ == "__main__":
    sys.exit(main())
