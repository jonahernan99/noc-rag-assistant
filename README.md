# NOC RAG Assistant

[![CI](https://github.com/jonahernan99/noc-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/jonahernan99/noc-rag-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Ask questions about Canadian occupations and get answers that cite the
official National Occupational Classification (NOC) 2021.**

> **Status: work in progress.** The NOC reader, passage splitting and a BM25
> keyword retriever work and are tested. Next: measure retrieval against real
> job postings, add semantic retrieval, then generate cited answers.

The NOC describes all 516 occupation groups used in Canada's labour statistics,
immigration programs and job postings: what each occupation does, what it
requires and which job titles it covers. This project builds a
retrieval-augmented assistant on top of it, with an emphasis on measuring
retrieval before generating anything: an answer can only be as good as the
passages it is given.

## Try it

```bash
pip install -e .
nocrag download          # the two NOC 2021 CSV files from Statistics Canada (about 5 MB)
nocrag search "what does a data engineer do" -k 3
```

```text
1. 21211 Data scientists (TEER 1, score 11.50)
   [overview] Data scientists. Data scientists use advanced analytics technologies, including machine learning and predictive modelling, to support the identification of...
2. 21311 Computer engineers (except software engineers and designers) (TEER 1, score 10.44)
   [overview] Computer engineers (except software engineers and designers). Computer engineers (except software engineers and designers) research, plan, design, develop,...
3. 21331 Geological engineers (TEER 1, score 9.92)
   [overview] Geological engineers. Geological engineers conduct geological and geotechnical studies to assess suitability of locations for civil engineering, mining and...
```

"Data engineer" is one of the official example titles of unit group 21211,
which is why it ranks first. `--json` prints the full cited passages.

## How it works

1. **Read the classification** (`nocrag.noc`). Statistics Canada publishes the
   NOC as two CSV files: the class structure and the *elements* that describe
   each unit group (main duties, employment requirements, 27,935 example job
   titles, inclusions and exclusions). They are joined into one record per
   unit group, with its TEER category (the training, education, experience and
   responsibilities level encoded in the code's second digit).
2. **Split into citable passages** (`nocrag.chunks`). Each occupation gives an
   *overview* (title, definition, example titles), its *duties* and its
   *requirements*, so an answer can say which part of the NOC it relies on.
   Exclusions are kept out of the searchable text: they name the occupations a
   unit group does *not* cover, and indexing them would make it match exactly
   those queries.
3. **Retrieve** (`nocrag.bm25`). An Okapi BM25 index, written from scratch and
   tested against the formula, scores the 1,548 passages; each occupation is
   then ranked by its best passage. BM25 is the baseline that semantic and
   hybrid retrieval will have to beat.

## Roadmap

- [x] NOC 2021 reader and download command
- [x] Citable passages per occupation
- [x] BM25 retrieval and a search command
- [ ] Retrieval benchmark from real job postings: Job Bank titles with the NOC
      code the employer chose (top-1 and top-5 accuracy, MRR)
- [ ] Semantic retrieval with sentence embeddings, and a hybrid of both
- [ ] Answers generated from retrieved passages, with citations and a
      faithfulness check
- [ ] HTTP API (FastAPI) and Docker image

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest --cov=nocrag
```

Tests use small CSV files in the real format, so they run without downloading
anything.

## Data source and license

Data: [National Occupational Classification (NOC) 2021 Version 1.0](https://open.canada.ca/data/en/dataset/1feee3b5-8068-4dbb-b361-180875837593),
Statistics Canada.

Contains information licensed under the
[Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada).

The code in this repository is released under the [MIT License](LICENSE). The
source CSV files are downloaded, not stored in the repository.
