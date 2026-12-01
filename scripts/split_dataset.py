"""Deterministic constrained split. Python 3, numpy, scipy (tested scipy 1.17.0)."""

import argparse
import hashlib
import json
import random
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

SEED = 42
INPUT = "96035ca4ac43b00413b7174b007483120db9a5afb42f83fa1e1c92555ad53ee1"
CORPUS = "9873511405ae0786cb060bb56ac7c80eeaf92fa79c8ab221a3fe381ab0bb624a"
MANIFEST = "46d00832cb28310c00c5c311f349ef9daf4bca572f1141d8cd050247beb287fc"
# Conservative grouping of related Adobe AI cost disclosures from prior review.
GROUPS = [("B04-Q17", "B04-Q20")]
TARGET = {
    "single_hop": 10,
    "exact_term": 5,
    "multi_hop": 10,
    "table_lookup": 10,
    "adversarial": 15,
}
SECTORS = {"technology": 20, "financial_services": 20, "healthcare": 10}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def norm(s):
    return "".join(
        c
        for c in unicodedata.normalize("NFKC", s).casefold()
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("all_questions.jsonl"))
    p.add_argument("--corpus", type=Path, default=Path("corpus(3).zip"))
    p.add_argument("--output", type=Path, default=Path("."))
    a = p.parse_args()
    raw = a.input.read_bytes()
    assert sha(raw) == INPUT
    assert sha(a.corpus.read_bytes()) == CORPUS
    lines = raw.splitlines(keepends=True)
    r = list(map(json.loads, lines))
    n = len(r)
    ids = [q["question_id"] for q in r]
    assert n == len(set(ids)) == 150
    with zipfile.ZipFile(a.corpus) as z:
        b = z.read("data/manifest.json")
        assert sha(b) == MANIFEST
        m = json.loads(b)
        assert len(m) == 105
        for f in m:
            assert sha(z.read(f["parsed_path"])) == f["parsed_sha256"]
    meta = {f["accession"]: f for f in m}
    sectors = {f["ticker"]: f["sector"] for f in m}
    companies = sorted(sectors)
    tick = [set(q["expected_constraints"]["tickers"]) for q in r]
    sec = [{sectors[t] for t in ts} for ts in tick]
    assert all(len(s) == 1 for s in sec)
    years = [tuple(sorted(q["expected_constraints"]["filing_years"])) for q in r]
    loc = [
        [location for u in q["gold_evidence"] for location in u["locations"]] for q in r
    ]
    groups = list(GROUPS)
    # Also group any intersecting canonical evidence spans, regardless of prior review.
    for i in range(n):
        for j in range(i):
            if any(
                x["accession"] == y["accession"]
                and max(x["start"], y["start"]) < min(x["end"], y["end"])
                for x in loc[i]
                for y in loc[j]
            ):
                groups.append((ids[i], ids[j]))
    assert len({q["question"] for q in r}) == len({norm(q["question"]) for q in r}) == n
    # Binary heldout membership; soft constraints use nonnegative deviation variables.
    rows = []
    lo = []
    hi = []
    cost = [0.0] * n

    def add(v, lower, h):
        rows.append(dict(v))
        lo.append(lower)
        hi.append(h)

    def mask(fn):
        return {i: 1 for i in range(n) if fn(i)}

    def soft(v, target, weight):
        j = len(cost)
        cost.extend([weight, weight])
        add({**v, j: 1, j + 1: -1}, target, target)

    add(mask(lambda i: True), 50, 50)
    for k, v in TARGET.items():
        add(mask(lambda i: r[i]["category"] == k), v, v)
    for k, v in [("answerable_near_miss", 5), ("unanswerable", 10)]:
        add(mask(lambda i: r[i]["adversarial_subtype"] == k), v, v)
    for x, y in groups:
        add({ids.index(x): 1, ids.index(y): -1}, 0, 0)
    for s, v in SECTORS.items():
        soft(mask(lambda i: s in sec[i]), v, 1000)
    # Company representation is soft, with large penalty for absence in either split.
    for t in companies:
        v = mask(lambda i: t in tick[i])
        j = len(cost)
        cost.extend([100, 100])
        add({**v, j: 1}, 1, np.inf)
        add({**v, j + 1: -1}, -np.inf, len(v) - 1)
    for y in sorted(set(years)):
        v = mask(lambda i: years[i] == y)
        soft(v, len(v) / 3, 1)
    rng = random.Random(SEED)
    for i in range(n):
        cost[i] = rng.random() * 0.0001
    A = np.zeros((len(rows), len(cost)))
    for j, row in enumerate(rows):
        for i, v in row.items():
            A[j, i] = v
    res = milp(
        np.array(cost),
        integrality=np.r_[np.ones(n), np.zeros(len(cost) - n)],
        bounds=Bounds(
            np.zeros(len(cost)), np.r_[np.ones(n), np.full(len(cost) - n, np.inf)]
        ),
        constraints=LinearConstraint(A, lo, hi),
        options={"mip_rel_gap": 0.0001, "time_limit": 120},
    )
    if not res.success:
        raise RuntimeError(f"Split not certified: {res.message}")
    h = {i for i in range(n) if res.x[i] > 0.5}
    d = set(range(n)) - h
    assert len(h) == 50 and len(d) == 100 and not h & d and h | d == set(range(n))
    assert Counter(r[i]["category"] for i in h) == TARGET
    assert Counter(r[i]["category"] for i in d) == {
        "single_hop": 25,
        "exact_term": 15,
        "multi_hop": 20,
        "table_lookup": 25,
        "adversarial": 15,
    }
    for ix in [d, h]:
        assert Counter(
            r[i]["adversarial_subtype"] for i in ix if r[i]["category"] == "adversarial"
        ) == {"answerable_near_miss": 5, "unanswerable": 10}
        assert sum(not r[i]["answerable"] for i in ix) == 10
    for x, y in groups:
        assert (ids.index(x) in h) == (ids.index(y) in h)
    assert not {norm(r[i]["question"]) for i in h} & {norm(r[i]["question"]) for i in d}
    a.output.mkdir(parents=True, exist_ok=True)
    for name, ix in [("dev", d), ("heldout", h)]:
        out = a.output / (name + ".jsonl")
        out.write_bytes(b"".join(lines[i] for i in sorted(ix)))
        assert out.read_bytes().splitlines(keepends=True) == [
            lines[i] for i in sorted(ix)
        ]
        acc = {location["accession"] for i in ix for location in loc[i]}
        cc = Counter(t for i in ix for t in tick[i])
        print(
            name,
            json.dumps(
                dict(
                    sha256=sha(out.read_bytes()),
                    count=len(ix),
                    category=Counter(r[i]["category"] for i in ix),
                    sector=Counter(next(iter(sec[i])) for i in ix),
                    companies=len(cc),
                    company_counts=cc,
                    missing=sorted(set(companies) - set(cc)),
                    temporal=Counter(str(years[i]) for i in ix),
                    evidence_filings=len(acc),
                    evidence_years=Counter(meta[x]["fiscal_year"] for x in acc),
                    units=sum(len(r[i]["gold_evidence"]) for i in ix),
                    locations=sum(len(loc[i]) for i in ix),
                ),
                sort_keys=True,
            ),
        )
    assert sha(a.input.read_bytes()) == INPUT and sha(a.corpus.read_bytes()) == CORPUS
    print("PASS; groups:", groups, "solver:", res.message)


if __name__ == "__main__":
    main()
