# Changelog

## 0.3.0 (2026-12-19)

- `nocrag context` also compares smaller contexts: the best passage of each
  occupation, the top k and top 3k passages ranked on their own, and every
  passage of each occupation (what `ask` sends), by how often the answering
  passage is sent and how many characters are sent (`compare_contexts`).
- Result: with BM25 only whole occupations send all 30 answering passages
  (11,574 characters on average); its nine best passages send 17 and are
  longer. `ask` keeps sending whole occupations.

## 0.2.0 (2026-12-11)

- `nocrag serve`: an HTTP API (FastAPI) with `GET /health`, `GET /search` and
  `POST /ask`, returning the same JSON as `search --json` and `ask --json`.
  An answer whose citations do not trace to the passages sent is refused with
  502. Optional `api` extra.
- Docker image with the NOC 2021 files baked in and BM25 retrieval, built and
  called on every push in CI.
- `ask --json` and `search --json` share their output code with the API.

## 0.1.0 (not tagged)

Everything up to 2026-12-09:

- NOC 2021 reader for the English and French Statistics Canada files, and
  `nocrag download`.
- Overview, duties and requirements passages per occupation.
- BM25, dense (multilingual E5) and hybrid retrieval with weighted reciprocal
  rank fusion, and `nocrag search`.
- A retrieval benchmark built from employer job titles in Job Bank postings,
  with `benchmark`, `evaluate`, `compare` (exact McNemar test) and `tune`.
- `nocrag ask`: cited answers from Claude over the retrieved passages, with
  each citation checked against the passages sent, and `nocrag context` to
  measure how often a question's occupation reaches Claude.
