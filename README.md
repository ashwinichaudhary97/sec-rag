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
