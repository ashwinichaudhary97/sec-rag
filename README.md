# SEC 10-K Financial RAG

Evidence-grounded financial question answering using SEC 10-K filings.

## Corpus

The corpus contains 105 original Form 10-K filings from 35 companies
covering fiscal years 2023-2025.

| Sector | Companies | Filings |
|---|---:|---:|
| Technology | 12 | 36 |
| Financial services | 12 | 36 |
| Healthcare | 11 | 33 |
| Total | 35 | 105 |

Filings were obtained from SEC EDGAR and parsed using sec2md 0.1.25,
producing 66,917 text elements and 14,740 table elements.

### Provenance and verification

Filing identities are recorded in `data/filings.json`. Source URLs,
parser versions and SHA-256 hashes are recorded in `data/manifest.json`.

All 105 filings passed metadata, hash and structural offset validation.

Frozen manifest SHA-256:

`46d00832cb28310c00c5c311f349ef9daf4bca572f1141d8cd050247beb287fc`

### Limitations

- Corpus ingestion is restricted to single-document annual reports.
- Nine filings had no extracted sections, and 25 lacked a recognized
  Item 8 section. The chunking implementation processes elements
  independently of section assignment.
- Structural integrity was verified, but semantic completeness was
  not exhaustively assessed.

See [FAILURE_LOG.md](FAILURE_LOG.md) for observed failures and resolutions.

### E00 - Dense retrieval baseline

The baseline used all-MiniLM-L6-v2 with a 224-token chunk budget
and normalized embeddings indexed using FAISS IndexFlatIP.
The 105 filings produced 98,833 chunks.

Evaluation used 100 frozen development questions, including
90 answerable questions. Recall@5 was the primary retrieval metric.

| Metric | Result |
|---|---:|
| **Recall@5** | **32.78%** |
| nDCG@5 | 0.2762 |
| Recall@10 | 41.11% |
| nDCG@10 | 0.3065 |
| p95 latency | 64.15 ms |

### E01 - BGE-base dense retrieval

BGE-base-en-v1.5 with a 448-token chunk budget produced
50,618 chunks using normalized embeddings and FAISS IndexFlatIP.
Evaluation used the same frozen development dataset as E00.

| Metric | Result |
|---|---:|
| **Recall@5** | **39.63%** |
| nDCG@5 | 0.2858 |
| Recall@10 | 46.85% |
| nDCG@10 | 0.3257 |
| p95 latency | 156.80 ms |

Evidence availability increased from 78.76% to 87.61%.
Table lookup remained the weakest category despite improved
evidence coverage.

### E02 - Hybrid retrieval

BM25 and dense retrieval were combined using Reciprocal Rank
Fusion (constant 60), with 20 candidates per retriever and
10 final results. The E01 dense index was reused.

| Metric | Result |
|---|---:|
| **Recall@5** | **52.78%** |
| nDCG@5 | 0.3992 |
| Recall@10 | 61.67% |
| nDCG@10 | 0.4383 |
| p95 latency | 1477.81 ms |

Multi-hop retrieval showed the largest improvement in Recall@5.
Table lookup recall remained unchanged, while retrieval latency
increased substantially.

### E03 - Filtered hybrid retrieval

Company and filing-year constraints were extracted using
rule-based metadata matching and applied before retrieval.
The E02 hybrid configuration was retained.

| Metric | Result |
|---|---:|
| **Recall@5** | **69.44%** |
| nDCG@5 | 0.5995 |
| Recall@10 | 77.22% |
| nDCG@10 | 0.6365 |
| p95 latency | 172.92 ms |
| Constraint accuracy | 99.00% |

Metadata filtering improved retrieval quality and reduced latency.
Table lookup showed the largest improvement but remained the
weakest category. One multi-year filing constraint was not extracted.

### E04 - Cross-encoder reranking

The E03 retrieval pipeline was extended with
cross-encoder/ms-marco-MiniLM-L-6-v2, reranking 20 candidates
before selecting the final 10.

| Metric | Result |
|---|---:|
| **Recall@5** | **65.37%** |
| nDCG@5 | 0.5689 |
| Recall@10 | 71.11% |
| nDCG@10 | 0.6069 |
| p95 latency | 4225.46 ms |
| Constraint accuracy | 99.00% |

Reranking reduced aggregate retrieval quality and increased
p95 latency by 24.44 times. E03 was retained as the retrieval
configuration.
