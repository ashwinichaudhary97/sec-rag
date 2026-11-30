import json

import pytest

from sec_rag.generation import answer_question, pack_evidence, validate_response


@pytest.mark.parametrize(
    "raw",
    [
        "{invalid",
        "[]",
        "{}",
        '{"answer":"x","abstained":false,"citations":["E99"]}',
        '{"answer":"x","abstained":false,"citations":[]}',
        '{"answer":"x","abstained":false,"citations":["E1","E1"]}',
        '{"answer":"x","abstained":true,"citations":[]}',
        '{"answer":null,"abstained":false,"citations":["E1"]}',
        '{"answer":"x","abstained":"false","citations":["E1"]}',
        '{"answer":"x","abstained":false,"citations":[1]}',
    ],
)
def test_invalid_response(raw):
    with pytest.raises(ValueError):
        validate_response(raw, {"E1": {}})


class FakeGenerator:
    def __init__(self, raw):
        self.raw = raw
        self.calls = 0

    def count_tokens(self, text):
        return len(text.split())

    def generate(self, question, evidence):
        self.calls += 1
        return dict(
            raw_output=self.raw,
            input_tokens=20,
            output_tokens=10,
            seconds=0.1,
            peak_gpu_gib=None,
        )


@pytest.fixture
def inputs():
    chunk = dict(
        chunk_id="c1",
        accession="a",
        ticker="X",
        company="Example",
        filing_year=2025,
        section="Revenue",
        text="Revenue was $50 billion.",
        source_spans=[{"start": 0, "end": 24}],
    )
    return (
        [{"chunk_id": "c1"}],
        {"c1": chunk},
        {"a": {"source_url": "https://example.com"}},
    )


def test_packing(inputs):
    hits, chunks, manifest = inputs
    count = FakeGenerator("").count_tokens
    packed = pack_evidence(hits + hits, chunks, manifest, count)
    assert list(packed["citations"]) == ["E1"]
    assert packed == pack_evidence(hits, chunks, manifest, count)
    skipped = pack_evidence(hits, chunks, manifest, count, 1)
    assert skipped["skipped_chunk_ids"] == ["c1"]
    assert skipped["evidence_tokens"] == 0


def test_success(inputs):
    generator = FakeGenerator(
        json.dumps(dict(answer="$50 billion", abstained=False, citations=["E1"]))
    )
    result = answer_question("Revenue?", *inputs, generator)
    assert result["status"] == "ok"
    assert result["answer"] == "$50 billion"
    assert result["citations"][0]["source_url"] == "https://example.com"
    assert generator.calls == 1


def test_empty(inputs):
    _, chunks, manifest = inputs
    generator = FakeGenerator("")
    result = answer_question("Revenue?", [], chunks, manifest, generator)
    assert result["abstained"] is True
    assert generator.calls == 0


def test_invalid_generation(inputs):
    result = answer_question("Revenue?", *inputs, FakeGenerator("invalid"))
    assert result["status"] == "invalid_response"
    assert result["abstained"] is None


def test_model_abstention(inputs):
    generator = FakeGenerator('{"answer":null,"abstained":true,"citations":[]}')
    result = answer_question("Revenue?", *inputs, generator)
    assert result["abstention_reason"] == "insufficient_evidence"
