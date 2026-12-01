# Failure Log

## Corpus construction

### XML fiscal-year extraction

Streaming XML extraction failed to preserve nested fiscal-year
content. Switching to lxml HTML extraction resolved the failure.

### sec2md section recognition

sec2md 0.1.25 produced no section assignments for nine of 105
filings. Twenty-five filings lacked a recognized Item 8 section.

The chunking implementation processes all parsed elements
independently of section assignment. The parser was retained.
The retrieval impact remains unmeasured.

### Cross-encoder input length incompatibility

The initial E04 evaluation failed when a query-chunk pair
contained 515 tokens, exceeding the cross-encoder's 512-token
limit despite the 448-token embedding chunk budget.

Oversized passages were shortened for reranking while preserving
the query, original chunk text and source spans. All 12 reranking
tests passed, and the subsequent evaluation completed successfully.

The effect of passage truncation on ranking quality was not
measured separately.
