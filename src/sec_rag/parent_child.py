from sec_rag.chunking import (
    chunk_document,
    normalize_spans,
    render_spans,
    split_table,
    split_text,
    token_count,
)


def build_offset_mapping(source, spans):
    """Map rendered parent offsets to original filing offsets."""
    mapping = []
    position = 0

    for span in spans:
        start = span["start"]
        end = span["end"]
        length = end - start

        mapping.append((position, position + length, start))
        position += length + 1

    rendered = "\n".join(source[span["start"] : span["end"]] for span in spans)

    return rendered, mapping


def map_source_spans(local_spans, mapping):
    """Translate child spans into original filing coordinates."""
    source_spans = []

    for start, end in local_spans:
        for local_start, local_end, source_start in mapping:
            left = max(start, local_start)
            right = min(end, local_end)

            if left < right:
                source_spans.append(
                    (
                        source_start + left - local_start,
                        source_start + right - local_start,
                    )
                )

    return source_spans


def split_parent(source, parent, tokenizer, limit):
    rendered, mapping = build_offset_mapping(source, parent["source_spans"])

    if rendered != parent["text"]:
        raise ValueError("Parent text and source spans do not match")

    if token_count(rendered, tokenizer) <= limit:
        groups = [[(0, len(rendered))]]
    elif parent["kind"] == "table":
        groups = split_table(rendered, 0, len(rendered), tokenizer, limit)
    else:
        groups = (
            [span] for span in split_text(rendered, 0, len(rendered), tokenizer, limit)
        )

    for number, group in enumerate(groups, start=1):
        spans = normalize_spans(source, map_source_spans(group, mapping))

        content = render_spans(source, spans)
        count = token_count(content, tokenizer)

        if not content or count > limit:
            raise ValueError("Invalid child content or token count")

        yield {
            **parent,
            "chunk_id": f"{parent['chunk_id']}:C{number:04d}",
            "parent_id": parent["chunk_id"],
            "text": content,
            "source_spans": [{"start": start, "end": end} for start, end in spans],
            "token_count": count,
        }


def chunk_parent_child(
    document,
    tokenizer,
    parent_limit=512,
    child_limit=128,
):
    """Create parents and their independently indexed children."""
    minimum = tokenizer.num_special_tokens_to_add(pair=False)

    if not minimum < child_limit < parent_limit:
        raise ValueError("Invalid parent or child token limit")

    source = document["text"]
    parents = []
    children = []

    for chunk in chunk_document(document, tokenizer, parent_limit):
        parent = {
            **chunk,
            "chunk_id": f"{chunk['chunk_id']}:P",
        }

        parent_children = list(split_parent(source, parent, tokenizer, child_limit))

        if not parent_children:
            raise ValueError("Parent has no children")

        parents.append(parent)
        children.extend(parent_children)

    return parents, children
