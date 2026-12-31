# Changelog

## 0.7.0 (2026-12-31)

- `benchmark --months` builds a benchmark from chosen monthly files only.
- `nocrag holm` applies Holm's correction to several `compare` results tested
  together (`evaluate.holm`).
- Two confirmation benchmarks from November 2026 (1,000 general and 300 tech
  employer titles), sharing no title with the test or development sets; a
  test checks that every committed benchmark file is disjoint and labelled.
- Result: the final settings were scored once on them, following a plan
  committed beforehand. Confirmed on general titles: the tuned hybrid over
  BM25 (0.440 to 0.476) and BM25 with example titles over BM25 (0.440 to
  0.498). Not confirmed: titles on top of the hybrid (0.476 to 0.511, Holm
  p = 0.06), the bge reranker (0.511 to 0.510) and every tech comparison.

## 0.6.0 (2026-12-26)

- `tune --rerank --first-stage-titles` chooses the reranker's weight over a
  first stage that includes the example-title search (at `--titles-weight`).
- `compare --baseline-titles` adds the title search to the baseline, to test a
  change on top of it.
- Result: the bge reranker on the e5-base hybrid with titles raises general
  hit@1 from 0.473 to 0.492 (exact McNemar p = 0.003), the best so far; tech
  titles do not move detectably (0.302 to 0.306, p = 0.85).

## 0.5.0 (2026-12-26)

- `--titles` on `search`, `evaluate`, `ask`, `serve` and `context`: the NOC's
  example job titles are also searched one entry each (58,734 with each
  group's own title), every occupation is ranked by its best title with the
  same retriever, and that ranking is fused with the passages' by weighted
  RRF (`--titles-weight`, default 0.5). A hit cites the occupation's overview
  in the matched title's language (`nocrag.titles`).
- `compare --candidate-titles` and `tune --titles` measure the title search and
  choose its weight on a development benchmark.
- The Docker image serves BM25 with titles, still without torch or a model.
- Result: the tuned e5-base hybrid with titles raises general hit@1 from
  0.443 to 0.473 (exact McNemar p = 0.002), above the bge reranker, with no
  change detected on tech titles. BM25 with titles, no model at all, raises
  BM25 from 0.419 to 0.460 and from 0.252 to 0.292 on tech titles, level with
  the tuned hybrid.

## 0.4.0 (2026-12-23)

- `--rerank` on `search` and `evaluate`: a cross-encoder reorders the first
  stage's best occupations (`--rerank-depth`, default 20) by their overview
  passage in the query's language (`--rerank-languages match`), fused with
  the first stage's order by weighted RRF (`--rerank-weight`). Scores are
  batched and cached under `data/rerank` (`nocrag.rerank`).
- `compare --candidate-rerank` and `tune --rerank` measure the reranker and
  choose its weight on a development benchmark; `tuning.tune_fusion_weight`
  is the general form of the weight search.
- Result: bge-reranker-v2-m3 on the tuned e5-base hybrid raises general
  hit@1 from 0.443 to 0.467 (exact McNemar p = 0.006); on tech titles hit@1
  does not change detectably (0.296 to 0.302) while hit@5 rises to 0.536.
  The smaller mMiniLM reranker lowers hit@1 and is not recommended.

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
