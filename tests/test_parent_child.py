import pytest
from test_chunking import TOKENIZER

from sec_rag.chunking import render_spans, token_count
from sec_rag.parent_child import (
    build_offset_mapping,
    chunk_parent_child,
    map_source_spans,
)


def make_document(text, kind="text"):
    return {
        "text": text,
        "metadata": {
            "Accession": "0000000000-25-000001",
            "Ticker": "TEST",
            "Company": "Test Company",
            "FiscalYear": 2025,
            "PeriodEnd": "2025-12-31",
            "FilingType": "10-K",
        },
        "elements": [
            {
                "id": "E1",
                "kind": kind,
                "start": 0,
                "end": len(text),
            }
        ],
        "sections": [{"element_id": "E1", "item": "Item 8"}],
    }


def assert_relationships(document, parents, children, parent_limit, child_limit):
    source = document["text"]
    parent_lookup = {parent["chunk_id"]: parent for parent in parents}

    assert parents
    assert children
    assert len(parent_lookup) == len(parents)

    all_ids = [chunk["chunk_id"] for chunk in parents + children]

    assert len(set(all_ids)) == len(all_ids)

    covered = bytearray(len(source))
    children_by_parent = {parent_id: [] for parent_id in parent_lookup}

    for parent in parents:
        assert token_count(parent["text"], TOKENIZER) <= parent_limit

    for child in children:
        parent = parent_lookup[child["parent_id"]]
        children_by_parent[child["parent_id"]].append(child)

        assert child["accession"] == parent["accession"]
        assert child["section"] == parent["section"]
        assert child["kind"] == parent["kind"]
        assert child["ticker"] == parent["ticker"]
        assert child["filing_year"] == parent["filing_year"]
        assert token_count(child["text"], TOKENIZER) <= child_limit

        spans = [(span["start"], span["end"]) for span in child["source_spans"]]

        assert render_spans(source, spans) == child["text"]

        for start, end in spans:
            assert 0 <= start < end <= len(source)

            assert any(
                span["start"] <= start and end <= span["end"]
                for span in parent["source_spans"]
            )

            covered[start:end] = b"\x01" * (end - start)

    assert all(char.isspace() or covered[index] for index, char in enumerate(source))

    for parent_id, parent_children in children_by_parent.items():
        assert parent_children

        parent = parent_lookup[parent_id]
        child_spans = [
            span for child in parent_children for span in child["source_spans"]
        ]

        for span in parent["source_spans"]:
            for position in range(span["start"], span["end"]):
                if not source[position].isspace():
                    assert any(
                        child_span["start"] <= position < child_span["end"]
                        for child_span in child_spans
                    )


def test_discontinuous_offset_mapping():
    source = "Header\nOmitted row\nSelected row"
    selected = source.index("Selected")

    rendered, mapping = build_offset_mapping(
        source,
        [
            {"start": 0, "end": 6},
            {"start": selected, "end": len(source)},
        ],
    )

    assert rendered == "Header\nSelected row"

    assert map_source_spans([(0, len(rendered))], mapping) == [
        (0, 6),
        (selected, len(source)),
    ]


def test_text_parent_child_coverage():
    text = " ".join(["Revenue increased during the fiscal year."] * 40)

    document = make_document(text)

    parents, children = chunk_parent_child(
        document, TOKENIZER, parent_limit=80, child_limit=30
    )

    assert len(children) > len(parents)

    assert_relationships(document, parents, children, 80, 30)


def test_table_parent_child_coverage():
    header = "| Metric | Amount |"

    text = (
        header
        + "\n| --- | --- |\n"
        + "\n".join(f"| Product {i} | 100 |" for i in range(30))
    )

    document = make_document(text, kind="table")

    parents, children = chunk_parent_child(
        document, TOKENIZER, parent_limit=80, child_limit=40
    )

    assert len(parents) > 1
    assert len(children) > len(parents)

    assert_relationships(document, parents, children, 80, 40)

    for child in children:
        assert header in child["text"]


def test_small_parent_has_single_child():
    document = make_document("Revenue increased.")

    parents, children = chunk_parent_child(
        document, TOKENIZER, parent_limit=80, child_limit=30
    )

    assert len(parents) == len(children) == 1
    assert parents[0]["text"] == children[0]["text"]

    assert_relationships(document, parents, children, 80, 30)


def test_children_preserve_section_boundaries():
    first = "Revenue increased."
    second = "Operating expenses declined."
    text = first + "\n\n" + second

    document = make_document(text)

    document["elements"] = [
        {
            "id": "E1",
            "kind": "text",
            "start": 0,
            "end": len(first),
        },
        {
            "id": "E2",
            "kind": "text",
            "start": len(first) + 2,
            "end": len(text),
        },
    ]

    document["sections"] = [
        {"element_id": "E1", "item": "Item 7"},
        {"element_id": "E2", "item": "Item 8"},
    ]

    parents, children = chunk_parent_child(
        document, TOKENIZER, parent_limit=80, child_limit=30
    )

    assert len(parents) == len(children) == 2

    assert [child["section"] for child in children] == [
        "Item 7",
        "Item 8",
    ]

    assert_relationships(document, parents, children, 80, 30)


@pytest.mark.parametrize(
    "parent_limit,child_limit",
    [(128, 128), (128, 256), (128, 2)],
)
def test_invalid_limits(parent_limit, child_limit):
    with pytest.raises(ValueError, match="Invalid"):
        chunk_parent_child(
            make_document("Revenue increased."),
            TOKENIZER,
            parent_limit=parent_limit,
            child_limit=child_limit,
        )
