import numpy as np
from sentence_transformers import CrossEncoder


def rerank(
    question: str,
    candidates: list[dict],
    model: CrossEncoder,
    k: int = 10,
    batch_size: int = 8,
) -> list[dict]:
    if not question.strip():
        raise ValueError("Question must not be empty")

    if k <= 0 or batch_size <= 0:
        raise ValueError("k and batch_size must be positive")

    if not candidates:
        return []

    texts = [chunk["text"] for chunk in candidates]
    questions = [question] * len(texts)

    encoded = model.tokenizer(
        questions,
        texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_attention_mask=False,
    )

    for position, ids in enumerate(encoded["input_ids"]):
        if len(ids) <= model.max_seq_length:
            continue

        passage = model.tokenizer(
            texts[position],
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )

        excess = len(ids) - model.max_seq_length
        keep = len(passage["input_ids"]) - excess

        if keep <= 0:
            raise ValueError("Question leaves no room for passage")

        end = passage["offset_mapping"][keep - 1][1]
        texts[position] = texts[position][:end]

    verified = model.tokenizer(
        questions,
        texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_attention_mask=False,
    )

    if any(len(ids) > model.max_seq_length for ids in verified["input_ids"]):
        raise ValueError("Question-chunk pair exceeds cross-encoder limit")

    pairs = list(zip(questions, texts))

    scores = np.asarray(
        model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )
    )

    if scores.shape != (len(candidates),):
        raise ValueError("Unexpected cross-encoder score shape")

    if not np.isfinite(scores).all():
        raise ValueError("Cross-encoder returned non-finite scores")

    ranking = np.argsort(-scores, kind="stable")[:k]

    return [
        {
            **candidates[int(position)],
            "retrieval_score": candidates[int(position)]["score"],
            "score": float(scores[position]),
        }
        for position in ranking
    ]
