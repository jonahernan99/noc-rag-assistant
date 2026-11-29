# NOC RAG Assistant

[![CI](https://github.com/jonahernan99/noc-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/jonahernan99/noc-rag-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Ask questions about Canadian occupations and get answers that cite the
official National Occupational Classification (NOC) 2021.**

> **Status: work in progress.** Retrieval is measured on 2,500 real employer job
> titles from Job Bank. The BM25 baseline ranks the right occupation first for
> 38% of English titles but only 4% of French ones, since the indexed NOC text
> is English. Next: a bilingual index, semantic retrieval, then cited answers.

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

## Measuring retrieval on real job titles

Before generating answers, the retriever has to find the right occupation.
To test that without writing questions by hand, the benchmark uses Job Bank
postings: each one has the title the employer wrote and the NOC code it was
classified under. Given the title, the retriever should rank that occupation
first ([details and limits](benchmarks/README.md)).

```bash
nocrag benchmark --jobbank path/to/jobbank --out benchmarks/jobbank_titles.csv --sample 2000
nocrag evaluate --benchmark benchmarks/jobbank_titles.csv --out results/bm25_jobbank_titles.json
```

**BM25 baseline** ([general](results/bm25_jobbank_titles.json),
[tech](results/bm25_jobbank_tech_titles.json)):

| Benchmark (cases) | hit@1 | hit@5 | MRR@10 | right minor group @1 |
| --- | ---: | ---: | ---: | ---: |
| All titles (2,000) | 0.279 | 0.449 | 0.352 | 0.316 |
| English-looking titles (1,399) | 0.382 | 0.601 | 0.476 | 0.430 |
| French-looking titles (601) | 0.038 | 0.095 | 0.065 | 0.050 |
| Tech titles (500) | 0.218 | 0.444 | 0.320 | 0.356 |

What the numbers say:

- **Language is the first problem.** Job Bank mixes English and French, and
  30% of the sampled titles look French ("analyste financier analyste
  financière", "représentant(e) commercial"). An English-only index almost
  never finds them. Statistics Canada publishes the NOC in French too, with the
  same codes, so a bilingual index is the next step.
- **English titles are better but far from solved.** Employer titles carry
  noise the NOC never uses: locations ("administrative assistant - moncton,
  nb"), schedules ("full time kitchen staff"), internal levels ("concession
  worker 1"). Keyword matching cannot tell that "kitchen staff" are kitchen
  helpers.
- **Tech titles are harder than average for BM25** (hit@1 0.218), because
  neighbouring tech occupations share most of their vocabulary; the right
  minor group is found more often than the exact unit group.
- **The labels set a ceiling.** Postings with the same title share the
  majority code 94% of the time, and some labels look wrong, so no retriever
  can reach 1.0.

## Roadmap

- [x] NOC 2021 reader and download command
- [x] Citable passages per occupation
- [x] BM25 retrieval and a search command
- [x] Retrieval benchmark from real job postings: employer titles with the NOC
      code their postings were classified under (hit@1, hit@5, MRR@10)
- [ ] Bilingual index with the French NOC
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
