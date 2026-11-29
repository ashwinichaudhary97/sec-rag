import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import faiss
import yaml
from sentence_transformers import SentenceTransformer

from sec_rag.chunking import chunk_document, token_count
from sec_rag.parent_child import chunk_parent_child
from sec_rag.retrieval import build_dense_index


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/baseline.yaml",
    )
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    settings = config["embedding"]
    limit = config["chunking"]["max_tokens"]
    parent_limit = config["chunking"].get("parent_max_tokens")

    model = SentenceTransformer(
        settings["model_id"],
        revision=settings["revision"],
        device=settings["device"],
    )

    if model.default_prompt_name is not None:
        raise ValueError("Document embeddings must not use a default prompt")

    if limit > model.max_seq_length:
        raise ValueError("Chunk limit exceeds model sequence length")

    manifest = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))

    source_experiment = config["chunking"].get("reuse_from")
    if source_experiment and (
        parent_limit is not None or source_experiment == config["experiment_id"]
    ):
        raise ValueError("Invalid direct chunk reuse configuration")

    chunks = []
    parents = []

    for record in manifest:
        path = Path(record["parsed_path"])
        content = path.read_bytes()

        if hashlib.sha256(content).hexdigest() != record["parsed_sha256"]:
            raise ValueError(f"Corpus hash mismatch: {path}")

        if source_experiment:
            continue

        document = json.loads(content.decode("utf-8"))

        if parent_limit is not None:
            document_parents, document_children = chunk_parent_child(
                document,
                model.tokenizer,
                parent_limit=parent_limit,
                child_limit=limit,
            )

            parents.extend(document_parents)
            chunks.extend(document_children)
        else:
            chunks.extend(chunk_document(document, model.tokenizer, limit))

    if source_experiment:
        source_path = Path("data/indexes") / source_experiment / "chunks.jsonl"
        source_bytes = source_path.read_bytes()
        chunks = [
            json.loads(line) for line in source_bytes.decode("utf-8").splitlines()
        ]
        if {chunk["accession"] for chunk in chunks} != {
            record["accession"] for record in manifest
        }:
            raise ValueError("Reused chunks do not match corpus accessions")
        if any("parent_id" in chunk for chunk in chunks):
            raise ValueError("Expected direct chunks")

    if any(token_count(chunk["text"], model.tokenizer) > limit for chunk in chunks):
        raise ValueError("Chunk exceeds embedding token limit")

    chunk_ids = {chunk["chunk_id"] for chunk in chunks}

    if len(chunk_ids) != len(chunks):
        raise ValueError("Duplicate chunk IDs")

    if parent_limit is not None:
        parent_ids = {parent["chunk_id"] for parent in parents}

        if len(parent_ids) != len(parents):
            raise ValueError("Duplicate parent IDs")

        if chunk_ids & parent_ids:
            raise ValueError("Parent and child ID collision")

        linked_ids = {chunk["parent_id"] for chunk in chunks}

        if linked_ids != parent_ids:
            raise ValueError("Invalid parent-child relationships")

        if any(
            token_count(parent["text"], model.tokenizer) > parent_limit
            for parent in parents
        ):
            raise ValueError("Parent exceeds configured token limit")

    print("Experiment:", config["experiment_id"], flush=True)
    print("Indexed chunks:", len(chunks), flush=True)

    if parent_limit is not None:
        print("Parents:", len(parents), flush=True)

    print("Device:", model.device, flush=True)

    started = perf_counter()

    index = build_dense_index(
        chunks,
        model,
        batch_size=settings["batch_size"],
    )

    elapsed = perf_counter() - started

    if index.ntotal != len(chunks):
        raise ValueError("FAISS index and chunk count mismatch")

    output = Path("data/indexes") / config["experiment_id"]
    output.mkdir(parents=True, exist_ok=True)

    chunks_path = output / "chunks.jsonl"
    index_path = output / "index.faiss"

    if source_experiment:
        chunks_path.write_bytes(source_bytes)
    else:
        write_jsonl(chunks_path, chunks)

    if parent_limit is not None:
        parents_path = output / "parents.jsonl"
        write_jsonl(parents_path, parents)

    faiss.write_index(index, str(index_path))

    restored = faiss.read_index(str(index_path))

    if restored.ntotal != len(chunks) or restored.d != index.d:
        raise ValueError("Saved index verification failed")

    print("\nIndex build summary")
    print("Indexed chunks:", restored.ntotal)
    print("Dimensions:", restored.d)
    print("Index type:", type(restored).__name__)
    print("Embedding and indexing seconds:", round(elapsed, 2))
    print("Index size MiB:", round(index_path.stat().st_size / 2**20, 2))
    print("Saved index:", index_path)
    print("Saved chunks:", chunks_path)

    if parent_limit is not None:
        print("Saved parents:", parents_path)

    print("Index build: PASS")


if __name__ == "__main__":
    main()
