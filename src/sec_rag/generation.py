"""Evidence packing and validated generation responses."""

import json
from time import perf_counter


def render_evidence(evidence_id, chunk):
    return (
        f"[{evidence_id}]\n"
        f"Company: {chunk['company']}\n"
        f"Ticker: {chunk['ticker']}\n"
        f"Filing year: {chunk['filing_year']}\n"
        f"Section: {chunk['section']}\n"
        f"{chunk['text']}"
    )


def pack_evidence(hits, chunks, manifest, count_tokens, token_budget=2048):
    if token_budget <= 0:
        raise ValueError("Token budget must be positive")
    blocks, citations, skipped, seen = [], {}, [], set()
    for hit in hits:
        chunk_id = hit["chunk_id"]
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunk = chunks[chunk_id]
        evidence_id = f"E{len(blocks) + 1}"
        block = render_evidence(evidence_id, chunk)
        if count_tokens("\n\n".join(blocks + [block])) > token_budget:
            skipped.append(chunk_id)
            continue
        blocks.append(block)
        citations[evidence_id] = {
            key: chunk[key]
            for key in (
                "chunk_id",
                "accession",
                "ticker",
                "company",
                "filing_year",
                "section",
                "source_spans",
                "text",
            )
        }
        citations[evidence_id]["source_url"] = manifest[chunk["accession"]][
            "source_url"
        ]
    evidence = "\n\n".join(blocks)
    return {
        "evidence": evidence,
        "evidence_tokens": count_tokens(evidence),
        "citations": citations,
        "skipped_chunk_ids": skipped,
    }


def validate_response(raw_output, available_citations):
    try:
        response = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON response") from exc
    if not isinstance(response, dict) or set(response) != {
        "answer",
        "abstained",
        "citations",
    }:
        raise ValueError("Unexpected response structure")
    answer, abstained, ids = (
        response["answer"],
        response["abstained"],
        response["citations"],
    )
    if type(abstained) is not bool:
        raise ValueError("Invalid abstention flag")
    if not isinstance(ids, list) or not all(isinstance(cid, str) for cid in ids):
        raise ValueError("Invalid citations")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate citation IDs")
    if abstained:
        if answer is not None or ids:
            raise ValueError("Inconsistent abstention response")
    elif not isinstance(answer, str) or not answer.strip() or not ids:
        raise ValueError("Missing answer or citations")
    if set(ids) - set(available_citations):
        raise ValueError("Unknown citation IDs")
    return {
        "answer": answer,
        "abstained": abstained,
        "citations": [{"evidence_id": cid, **available_citations[cid]} for cid in ids],
    }


def answer_question(question, hits, chunks, manifest, generator, token_budget=2048):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty")
    started = perf_counter()
    packed = pack_evidence(hits, chunks, manifest, generator.count_tokens, token_budget)
    result = {
        "question": question,
        "status": "ok",
        "answer": None,
        "abstained": None,
        "citations": [],
        "abstention_reason": None,
        "error": None,
        "raw_output": None,
        "evidence_tokens": packed["evidence_tokens"],
        "packed_chunk_ids": [c["chunk_id"] for c in packed["citations"].values()],
        "skipped_chunk_ids": packed["skipped_chunk_ids"],
        "input_tokens": 0,
        "output_tokens": 0,
        "generation_seconds": 0.0,
        "peak_gpu_gib": None,
        "model_invoked": False,
    }
    if not packed["citations"]:
        result.update(abstained=True, abstention_reason="no_evidence")
    else:
        result["model_invoked"] = True
        generated = generator.generate(question, packed["evidence"])
        result.update(
            {
                "raw_output": generated["raw_output"],
                "input_tokens": generated["input_tokens"],
                "output_tokens": generated["output_tokens"],
                "generation_seconds": generated["seconds"],
                "peak_gpu_gib": generated["peak_gpu_gib"],
            }
        )
        try:
            result.update(
                validate_response(generated["raw_output"], packed["citations"])
            )
            if result["abstained"]:
                result["abstention_reason"] = "insufficient_evidence"
        except ValueError as exc:
            result.update(status="invalid_response", error=str(exc))
    result["pipeline_seconds"] = round(perf_counter() - started, 3)
    return result
