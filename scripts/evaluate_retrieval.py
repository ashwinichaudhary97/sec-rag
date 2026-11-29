import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import yaml
from sentence_transformers import CrossEncoder, SentenceTransformer

from sec_rag.evaluation import evidence_recall_at_k, ndcg_at_k
from sec_rag.filtered_retrieval import filtered_hybrid_search, load_embeddings
from sec_rag.hybrid import build_bm25, hybrid_search
from sec_rag.metadata import extract_constraints
from sec_rag.reranking import rerank
from sec_rag.retrieval import dense_search


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def compare_constraints(predicted, expected):
    return all(
        set(predicted[key]) == set(expected[key]) for key in ("tickers", "filing_years")
    )


def summarize(results):
    answerable = [r for r in results if r["answerable"]]

    summary = {
        "questions": len(results),
        "answerable_questions": len(answerable),
        "p95_retrieval_ms": float(
            np.percentile([r["retrieval_ms"] for r in results], 95)
        ),
    }

    for metric in (
        "recall_at_5",
        "recall_at_10",
        "ndcg_at_5",
        "ndcg_at_10",
    ):
        summary[metric] = (
            float(np.mean([r[metric] for r in answerable])) if answerable else None
        )

    if "constraints_correct" in results[0]:
        summary["constraint_accuracy"] = float(
            np.mean([r["constraints_correct"] for r in results])
        )

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    experiment_id = config["experiment_id"]
    settings = config["embedding"]
    retrieval = config["retrieval"]
    reranking = config.get("reranking")
    method = retrieval.get("method", "dense")

    dev_path = Path("data/eval/dev.jsonl")
    dataset_hash = hashlib.sha256(dev_path.read_bytes()).hexdigest()

    if dataset_hash != (
        "09977be282f26ade4595b0444424780093f0afb84cf719b1972c59198ea00238"
    ):
        raise ValueError("Development dataset hash mismatch")

    questions = load_jsonl(dev_path)

    index_experiment = config.get("index_experiment", experiment_id)
    directory = Path("data/indexes") / index_experiment

    chunks = load_jsonl(directory / "chunks.jsonl")
    index = faiss.read_index(str(directory / "index.faiss"))

    if index.ntotal != len(chunks):
        raise ValueError("Index and chunk count mismatch")

    query_prompt = settings.get("query_prompt")
    prompt_options = (
        {"prompts": {"query": query_prompt}, "default_prompt_name": "query"}
        if query_prompt
        else {}
    )

    model = SentenceTransformer(
        settings["model_id"],
        revision=settings["revision"],
        device=settings["device"],
        **prompt_options,
    )

    if query_prompt:
        for question in questions:
            encoded = model.tokenizer(
                query_prompt + question["question"],
                add_special_tokens=True,
                truncation=False,
            )
            if len(encoded["input_ids"]) > model.max_seq_length:
                raise ValueError("Query exceeds embedding token limit")

    candidate_k = retrieval["candidate_k"]
    final_k = retrieval["final_k"]

    if method in ("hybrid", "filtered_hybrid"):
        print("Building BM25 index...", flush=True)
        bm25 = build_bm25(chunks)

    if method == "filtered_hybrid":
        embeddings = load_embeddings(index, chunks)

        def search(question):
            return filtered_hybrid_search(
                question,
                model,
                index,
                embeddings,
                bm25,
                chunks,
                k=candidate_k,
                rrf_constant=retrieval["rrf_constant"],
            )

    elif method == "hybrid":

        def search(question):
            return hybrid_search(
                question,
                model,
                index,
                bm25,
                chunks,
                k=candidate_k,
                rrf_constant=retrieval["rrf_constant"],
            )

    elif method == "dense":

        def search(question):
            return dense_search(
                question,
                model,
                index,
                chunks,
                k=candidate_k,
            )

    else:
        raise ValueError(f"Unknown retrieval method: {method}")

    if reranking:
        print("Loading cross-encoder...", flush=True)

        reranker = CrossEncoder(
            reranking["model_id"],
            revision=reranking["revision"],
            device=reranking["device"],
        )

    def retrieve(question):
        candidates = search(question)

        if reranking:
            return rerank(
                question,
                candidates,
                reranker,
                k=final_k,
                batch_size=reranking["batch_size"],
            )

        return candidates[:final_k]

    print("Experiment:", experiment_id)
    print("Retrieval method:", method)
    print("Reranking:", bool(reranking))
    print("Indexed chunks:", len(chunks))

    retrieve("What does a company disclose in its annual report?")

    if method == "filtered_hybrid":
        retrieve("What does Microsoft disclose in its FY2025 10-K?")

    results = []
    by_category = defaultdict(list)

    for number, question in enumerate(questions, start=1):
        started = perf_counter()

        retrieved = retrieve(question["question"])

        latency_ms = (perf_counter() - started) * 1000

        retrieved_chunks = []

        for chunk in retrieved:
            item = {
                "chunk_id": chunk["chunk_id"],
                "score": chunk["score"],
            }

            if reranking:
                item["retrieval_score"] = chunk["retrieval_score"]

            retrieved_chunks.append(item)

        result = {
            "question_id": question["question_id"],
            "category": question["category"],
            "answerable": question["answerable"],
            "retrieval_ms": latency_ms,
            "retrieved_chunks": retrieved_chunks,
        }

        if method == "filtered_hybrid":
            predicted = extract_constraints(question["question"])
            expected = question["expected_constraints"]

            result["extracted_constraints"] = predicted
            result["expected_constraints"] = expected
            result["constraints_correct"] = compare_constraints(predicted, expected)

        if question["answerable"]:
            gold = question["gold_evidence"]

            for k in (5, 10):
                result[f"recall_at_{k}"] = evidence_recall_at_k(retrieved, gold, k)

                result[f"ndcg_at_{k}"] = ndcg_at_k(retrieved, chunks, gold, k)

        results.append(result)
        by_category[question["category"]].append(result)

        print(
            f"[{number}/{len(questions)}] "
            f"{question['question_id']} {latency_ms:.1f} ms",
            flush=True,
        )

    summary = {
        "experiment_id": experiment_id,
        "split": "dev",
        "dataset_sha256": dataset_hash,
        "config": config,
        "indexed_chunks": len(chunks),
        "overall": summarize(results),
        "by_category": {
            category: summarize(items)
            for category, items in sorted(by_category.items())
        },
    }

    output = Path("results") / experiment_id
    output.mkdir(parents=True, exist_ok=True)

    (output / "retrieval_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    with (output / "retrieval_details.jsonl").open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\nRetrieval evaluation summary")
    print(json.dumps(summary["overall"], indent=2))

    print("\nResults by category")
    print(json.dumps(summary["by_category"], indent=2))

    if method == "filtered_hybrid":
        mismatches = [r for r in results if not r["constraints_correct"]]

        print("\nConstraint mismatches:", len(mismatches))

        for result in mismatches:
            print(
                result["question_id"],
                "expected:",
                result["expected_constraints"],
                "extracted:",
                result["extracted_constraints"],
            )

    print("\nResults saved to:", output)
    print(f"{experiment_id} retrieval evaluation: PASS")


if __name__ == "__main__":
    main()
