# NOC RAG Assistant

[![CI](https://github.com/jonahernan99/noc-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/jonahernan99/noc-rag-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Ask questions about Canadian occupations and get answers that cite the
official National Occupational Classification (NOC) 2021.**

> **Status: work in progress.** Retrieval is measured on 2,500 real employer job
> titles from Job Bank. Indexing the NOC in both official languages raised
> hit@1 from 0.279 to 0.419, and from 0.038 to 0.469 on French titles. Adding
> multilingual embeddings in a hybrid, with the fusion weight tuned on separate
> titles, beats keyword search overall (0.419 to 0.443) and on tech titles
> (0.252 to 0.296), both differences tested on paired cases. Reranking its top
> 20 occupations with a multilingual cross-encoder raises the general score
> again, to 0.467 (p = 0.006); matching the NOC's 58,734 example titles one by
> one does better without a cross-encoder (0.473, p = 0.002), and with BM25
> alone, no model at all, reaches 0.460. Reranking on top of the titles scored
> 0.492 (p = 0.003), but that gain did not hold on 1,300 new titles from
> November 2026, scored once with a plan written beforehand: there the hybrid
> and BM25 with titles were confirmed on general titles, the reranker added
> nothing, and no gain on tech titles was confirmed
> ([details](#confirming-on-new-titles)). `nocrag ask` now
> sends the retrieved passages to Claude and returns an answer whose citations
> are checked against them, also served over HTTP from a Docker image. The
> answers themselves are not evaluated: see [Limitations](#limitations).

The NOC describes all 516 occupation groups used in Canada's labour statistics,
immigration programs and job postings: what each occupation does, what it
requires and which job titles it covers. This project builds a
retrieval-augmented assistant on top of it, with an emphasis on measuring
retrieval before generating anything: an answer can only be as good as the
passages it is given.

## Try it

```bash
pip install -e .
nocrag download          # the NOC 2021 CSV files in English and French (about 14 MB)
nocrag search "what does a data engineer do" -k 3
nocrag search "analyste financière" -k 2
```

Semantic and hybrid retrieval need sentence-transformers and download an
embedding model (about 470 MB); the first run encodes the 3,096 passages once
and caches them:

```bash
pip install -e ".[embeddings]"
nocrag search "it support level 1-2" --retriever hybrid
```

```text
1. 21211 Data scientists (TEER 1, score 14.52)
   [overview, en] Data scientists. Data scientists use advanced analytics technologies, including machine learning and predictive modelling, to support the identification of...
2. 21311 Computer engineers (except software engineers and designers) (TEER 1, score 13.29)
   [overview, en] Computer engineers (except software engineers and designers). Computer engineers (except software engineers and designers) research, plan, design, develop,...
3. 21331 Geological engineers (TEER 1, score 12.58)
   [overview, en] Geological engineers. Geological engineers conduct geological and geotechnical studies to assess suitability of locations for civil engineering, mining and...

1. 11101 Analystes financiers/analystes financières et analystes en placements (TEER 1, score 18.18)
   [overview, fr] Analystes financiers/analystes financières et analystes en placements. Les analystes financiers et les analystes en placements rassemblent et analysent de...
2. 11102 Conseillers financiers/conseillères financières (TEER 1, score 13.42)
   [overview, fr] Conseillers financiers/conseillères financières. Les conseillers financiers fournissent des recommandations sur certaines décisions financières personnelles...
```

"Data engineer" is one of the official example titles of unit group 21211,
which is why it ranks first. A French query is answered from the French text
of the same unit groups. `--json` prints the full cited passages, and
`--languages en` limits the index to English.

`--titles` also matches the query against the NOC's example titles one by
one and fuses that ranking with the passages' (no extra model; `--titles-weight`
sets its share, 0.5 by default):

```bash
nocrag search "kitchen staff" -k 3 --titles
```

`--rerank` reorders the first stage's 20 best occupations with a
cross-encoder, which reads the query and each occupation's overview together
(same extra; the default model downloads about 470 MB, and scores are cached
under `data/rerank`). A cross-encoder is slow on a CPU, a few pairs per second
for long passages, so a GPU is needed to score whole benchmarks:

```bash
nocrag search "journeyman plumber gasfitter" --retriever hybrid --rerank \
  --reranker BAAI/bge-reranker-v2-m3 --rerank-weight 0.7
```

`--rerank-weight` sets how much the reranker's order counts against the first
stage's (1 by default: its order alone), `--rerank-depth` how many occupations
it reads, and `--rerank-languages` whether it scores only the overview in the
query's language (`match`, the default) or every language. The occupation keeps
the passage the first stage chose to cite.

### Cited answers

`nocrag ask` retrieves the best occupations for a question and has Claude
answer from their NOC passages only. It needs the `answers` extra and Claude
API credentials (`ant auth login`, or `ANTHROPIC_API_KEY`):

```bash
pip install -e ".[answers]"
nocrag ask "What education does a data scientist need?" --dry-run   # the request, no API call
nocrag ask "What education does a data scientist need?" --retriever hybrid
```

The answer comes back with a numbered marker after each cited part, then the
sources with the exact sentences cited, and the share of the answer that
carries a citation. `--json` gives the same as data, `-k` sets how many
occupations Claude reads (default 3) and `--effort` how much it reasons
(default `low`: the answers are short and the passages are given).

Three occupations are sent because the right one is often not first. On 30
hand-written questions with the occupation that answers each
([benchmarks/questions.csv](benchmarks/questions.csv)), it is in the context
this often (`nocrag context`):

| Retriever | k = 1 | k = 3 (sent by `ask`) | k = 5 |
|---|---:|---:|---:|
| BM25 | 24/30 | **30/30** | 30/30 |
| Hybrid, E5 base, BM25 weight 0.9 | 24/30 | **30/30** | 30/30 |
| Dense, E5 small | 19/30 | 27/30 | 28/30 |

At k = 1 the misses are neighbours: industrial electricians for an electrician
apprenticeship question, chefs for cooks, web developers for software
developers. Sending three occupations covers them, and Claude reads the
passages to tell them apart. The questions name the occupation, which makes
them easier than real job titles; the benchmark below measures that harder
case.

Sending whole occupations costs context: nine passages, about 11,600
characters per question, of which one answers it. Smaller contexts were
tested on the same questions, counting how often the *answering passage*
(the labelled section of the labelled occupation) is among those sent:

| Context sent (k = 3) | BM25: answered | characters | Dense, E5 small: answered | characters |
|---|---:|---:|---:|---:|
| Best passage of each occupation | 6/30 | 4,873 | 17/30 | 2,647 |
| Top 3 passages | 12/30 | 4,857 | 22/30 | 2,727 |
| Top 9 passages | 17/30 | 13,225 | 27/30 | 8,078 |
| **Every passage of each occupation (sent by `ask`)** | **30/30** | 11,574 | 27/30 | 10,705 |

Ranked on their own, passages lose the answer: BM25 puts an occupation's
overview first, because it repeats the job titles the question names, while
the answer to "what does a bookkeeper do?" is in the duties. Its nine best
passages are longer than three whole occupations and hold the answer for
only 17 questions. Embeddings rank passages better (27/30 with nine
passages), but no smaller context matches whole occupations from BM25, so
`ask` keeps sending them. Character counts are a proxy for tokens; the
hybrid ranks occupations only, so it has no passage row
([`results/context_bm25_questions.json`](results/context_bm25_questions.json),
[`results/context_dense_e5small_questions.json`](results/context_dense_e5small_questions.json)).

### HTTP API and Docker

`nocrag serve` loads the passages and builds the index once, then serves the
same results over HTTP, with interactive docs at `/docs`:

```bash
pip install -e ".[api,answers]"
nocrag serve                      # http://127.0.0.1:8000
curl "http://127.0.0.1:8000/search?q=machine+learning+engineer&k=3"
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What education does a data scientist need?", "k": 3}'
```

| Endpoint | Returns |
|---|---|
| `GET /health` | `{"status": "ok", "passages": 3096, "occupations": 516, "retriever": "bm25", "answers": true}` |
| `GET /search?q=...&k=5` | The ranked occupations with the passage to cite, as `search --json` prints them |
| `POST /ask` | The cited answer, as `ask --json` prints it; `"dry_run": true` returns the API request instead |

An answer whose citations do not all trace to the passages sent is refused
with 502 and the list of problems, rather than returned as if it were cited.
Without credentials, `/ask` answers 502 with how to sign in; without the
`answers` extra it serves only dry runs (503 otherwise).

The Docker image bakes in the NOC files and serves BM25 with the example-title
search (`--titles --titles-weight 0.5`), so it needs neither torch nor an
embedding model:

```bash
docker build -t noc-rag-assistant .
docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY noc-rag-assistant
```

CI builds the image on every push, starts it and calls each endpoint.

## How it works

1. **Read the classification** (`nocrag.noc`). Statistics Canada publishes the
   NOC as two CSV files, in English and in French: the class structure and the
   *elements* that describe each unit group (main duties, employment
   requirements, 27,935 English and 29,767 French example job titles,
   inclusions and exclusions). A schema per language maps the different column
   names and labels, and the files are joined into one record per unit group,
   with its TEER category (the training, education, experience and
   responsibilities level encoded in the code's second digit).
2. **Split into citable passages** (`nocrag.chunks`). Each occupation gives an
   *overview* (title, definition, example titles), its *duties* and its
   *requirements*, in each language, so an answer can say which part of the
   NOC it relies on.
   Exclusions are kept out of the searchable text: they name the occupations a
   unit group does *not* cover, and indexing them would make it match exactly
   those queries.
3. **Retrieve** (`nocrag.bm25`). An Okapi BM25 index, written from scratch and
   tested against the formula, scores the 3,096 passages; each occupation is
   then ranked by its best passage, in whichever language matched. Tokens are
   lowercased with accents removed, so "financière" and "financiere" match, and
   English and French stopwords are dropped. BM25 is the baseline that
   every other retriever has to beat.
4. **Retrieve by meaning, or both** (`nocrag.dense`, `nocrag.retrievers`).
   `--retriever dense` encodes passages and queries with
   [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small)
   and ranks by cosine similarity, so wording that shares no word with the NOC
   can still match. `--retriever hybrid` fuses the BM25 and dense occupation
   rankings with reciprocal rank fusion (RRF), which uses ranks only, so the
   two kinds of scores need no calibration. The RRF constant is the
   published default (60), not tuned on the benchmark.
5. **Match the example titles** (`nocrag.titles`). `--titles` also indexes
   the 58,734 example titles one entry each, ranks every occupation by its
   best title with the same retriever, and fuses that ranking with the
   passages' by weighted RRF; the hit cites the occupation's overview.
6. **Answer with citations** (`nocrag.answer`). Every passage of the top
   occupations, not only the one that matched, goes to Claude as a
   [search result](https://platform.claude.com/docs/en/build-with-claude/search-results)
   block: a question about education can match an occupation through its
   overview while the answer sits in its requirements. Passages are split into
   one block per sentence, the smallest unit a citation can point to, so a
   citation names the duty or requirement it relies on. The API attaches the
   citations; the command still checks that each one names a passage that was
   sent and contains the cited text, and exits with an error if one does not.
   The system prompt asks Claude to say so when the passages do not answer the
   question rather than fill the gap from general knowledge.

## Measuring retrieval on real job titles

Before generating answers, the retriever has to find the right occupation.
To test that without writing questions by hand, the benchmark uses Job Bank
postings: each one has the title the employer wrote and the NOC code it was
classified under. Given the title, the retriever should rank that occupation
first ([details and limits](benchmarks/README.md)).

```bash
nocrag benchmark --jobbank path/to/jobbank --out benchmarks/jobbank_titles.csv --sample 2000
nocrag evaluate --benchmark benchmarks/jobbank_titles.csv --languages en --out results/bm25_en_jobbank_titles.json
nocrag evaluate --benchmark benchmarks/jobbank_titles.csv --out results/bm25_en_fr_jobbank_titles.json
```

**BM25, English-only vs. bilingual index** (hit@1, with hit@5 in brackets;
results: [English](results/bm25_en_jobbank_titles.json) and
[bilingual](results/bm25_en_fr_jobbank_titles.json) for the general set,
[English](results/bm25_en_jobbank_tech_titles.json) and
[bilingual](results/bm25_en_fr_jobbank_tech_titles.json) for tech titles):

| Benchmark (cases) | First baseline | English index | **English + French index** |
| --- | ---: | ---: | ---: |
| All titles (2,000) | 0.279 (0.449) | 0.291 (0.466) | **0.419 (0.650)** |
| French-looking titles (601) | 0.038 (0.095) | 0.078 (0.143) | **0.469 (0.704)** |
| English-looking titles (1,399) | 0.382 (0.601) | 0.383 (0.604) | **0.397 (0.627)** |
| Tech titles (500) | 0.218 (0.444) | 0.216 (0.446) | **0.252 (0.494)** |

The first baseline is the English index before accent folding; MRR@10 and
minor-group accuracy are in the JSON files.

What the numbers say:

- **Language was the first problem, and the French NOC solves most of it.**
  Job Bank mixes English and French, and 30% of the sampled titles look French
  ("analyste financier analyste financière", "représentant(e) commercial").
  Folding accents alone helps a little, since some French titles share words
  with the English text. Indexing the French NOC, which has the same codes,
  takes French titles from 0.038 to 0.469 hit@1. English titles do not suffer
  from the extra passages; they gain slightly, as some mix in French words.
- **English titles are better but far from solved.** Employer titles carry
  noise the NOC never uses: locations ("administrative assistant - moncton,
  nb"), schedules ("full time kitchen staff"), internal levels ("concession
  worker 1"). Keyword matching cannot tell that "kitchen staff" are kitchen
  helpers.
- **Tech titles are harder than average for BM25** (hit@1 0.252), because
  neighbouring tech occupations share most of their vocabulary; the right
  minor group is found more often than the exact unit group.
- **The labels set a ceiling.** Postings with the same title share the
  majority code 94% of the time, and some labels look wrong, so no retriever
  can reach 1.0.

### Keywords, embeddings or both

```bash
nocrag evaluate --benchmark benchmarks/jobbank_titles.csv --retriever hybrid --out results/hybrid_e5small_en_fr_jobbank_titles.json
nocrag compare --benchmark benchmarks/jobbank_titles.csv --baseline bm25 --candidate hybrid
```

hit@1 (hit@5 in brackets), all with the bilingual index:

| Benchmark (cases) | BM25 | Dense (E5 small) | Hybrid (RRF) |
| --- | ---: | ---: | ---: |
| All titles (2,000) | **0.419** (0.650) | 0.314 (0.558) | 0.397 (**0.672**) |
| French-looking titles (601) | **0.469 (0.704)** | 0.301 (0.554) | 0.383 (0.694) |
| English-looking titles (1,399) | 0.397 (0.627) | 0.319 (0.560) | **0.403 (0.663)** |
| Tech titles (500) | 0.252 (0.494) | 0.244 (0.456) | **0.282 (0.504)** |

Results: [dense](results/dense_e5small_en_fr_jobbank_titles.json) and
[hybrid](results/hybrid_e5small_en_fr_jobbank_titles.json) on the general set,
[dense](results/dense_e5small_en_fr_jobbank_tech_titles.json) and
[hybrid](results/hybrid_e5small_en_fr_jobbank_tech_titles.json) on tech titles.
`nocrag compare` tests the hit@1 difference with an exact McNemar test on the
cases where only one retriever is right, since both answer the same titles:

| Benchmark | Right only with BM25 | Right only with hybrid | p |
| --- | ---: | ---: | ---: |
| All titles | 194 | 150 | 0.020 |
| Tech titles | 18 | 33 | 0.049 |

([general](results/compare_bm25_hybrid_e5small_jobbank_titles.json),
[tech](results/compare_bm25_hybrid_e5small_jobbank_tech_titles.json))

- **Embeddings alone are worse than BM25 here.** Many employer titles contain
  an exact NOC example title ("sr data engineer" is an example of 21211 Data
  scientists), which BM25 matches word for word while the small model drifts
  to a neighbour (21311 Computer engineers).
- **The two are right on different titles.** On the general set, 351 titles
  are right only with BM25 and 140 only with dense retrieval; picking the
  right one each time would give 0.489. Dense retrieval wins on paraphrases
  ("outside sales representative - uncapped commissions" to sales and account
  representatives in wholesale trade, "it operations analyst iii" to
  information systems specialists).
- **The hybrid helps where BM25 is weakest.** On tech titles, where
  neighbouring occupations share vocabulary, it raises hit@1 from 0.252 to
  0.282 (p = 0.049). On the general set it raises hit@5 but lowers hit@1,
  mostly on French titles (0.469 to 0.383), where the small model is much
  weaker than the French NOC matched word for word.
- Both p-values are close to 0.05 and come from one model and one fusion
  setting, so they are evidence, not a final verdict.

### Tuning the fusion on separate titles

Plain RRF trusts BM25 and embeddings equally, but BM25 is the stronger of the
two here. Weighted RRF gives BM25 a weight `w` and embeddings `1 - w`. Picking
`w` on the test benchmarks would overstate the result, so it is chosen on two
**development samples** drawn with another seed and sharing no title with the
test sets (1,000 general and 300 tech titles,
[`benchmarks/`](benchmarks/README.md)):

```bash
nocrag benchmark --jobbank path/to/jobbank --out benchmarks/jobbank_titles_dev.csv --sample 1000 --seed 1 \
  --exclude benchmarks/jobbank_titles.csv benchmarks/jobbank_tech_titles.csv
nocrag tune --benchmark benchmarks/jobbank_titles_dev.csv
nocrag evaluate --benchmark benchmarks/jobbank_titles.csv --retriever hybrid --bm25-weight 0.8
```

On both development samples hit@1 peaks at **`w = 0.8`**
([general](results/tune_e5small_jobbank_titles_dev.json),
[tech](results/tune_e5small_jobbank_tech_titles_dev.json)); on the general
sample it rises from 0.426 with plain RRF to 0.463. Scored once on the test
benchmarks (hit@1, hit@5 in brackets):

| Benchmark | BM25 | Hybrid, plain RRF | **Hybrid, `w = 0.8`** | Right only with BM25 / tuned hybrid, p |
| --- | ---: | ---: | ---: | ---: |
| All titles (2,000) | 0.419 (0.650) | 0.397 (0.672) | **0.431 (0.672)** | 69 / 93, p = 0.070 |
| French-looking titles (601) | 0.469 (0.704) | 0.383 (0.694) | 0.456 (**0.707**) | |
| English-looking titles (1,399) | 0.397 (0.627) | 0.403 (0.663) | **0.420** (0.658) | |
| Tech titles (500) | 0.252 (0.494) | 0.282 (0.504) | 0.280 (**0.508**) | 6 / 20, p = 0.009 |

([general](results/hybrid_w08_e5small_en_fr_jobbank_titles.json),
[tech](results/hybrid_w08_e5small_en_fr_jobbank_tech_titles.json); McNemar:
[general](results/compare_bm25_hybrid_w08_e5small_jobbank_titles.json),
[tech](results/compare_bm25_hybrid_w08_e5small_jobbank_tech_titles.json))

- **The tuned hybrid no longer loses to BM25 anywhere.** Plain RRF gave up
  hit@1 on French titles (0.469 to 0.383); with BM25 weighted 0.8 the loss is
  small (0.456), and the general set gains instead of losing (0.431 against
  0.419), though that gain is not significant (p = 0.070).
- **Tech titles keep the hybrid's gain** (0.252 to 0.280), now with a clearer
  test (20 titles right only with the hybrid, 6 only with BM25, p = 0.009).
- The weight was chosen once, on titles the test sets do not contain, and
  both development samples agreed on it.

### A larger embedding model

[`multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base)
has about 2.4 times the parameters of the small model (278 M vs. 118 M) and
took about 25 minutes, model download included, instead of about 10 to encode
the 3,096 passages on a laptop CPU (cached afterwards). Each test set uses the weight its own
development sample chose, as above: 0.9 for the general sample, 0.5 for tech
titles ([general](results/tune_e5base_jobbank_titles_dev.json),
[tech](results/tune_e5base_jobbank_tech_titles_dev.json)).

```bash
nocrag tune --benchmark benchmarks/jobbank_titles_dev.csv --model intfloat/multilingual-e5-base
nocrag compare --benchmark benchmarks/jobbank_titles.csv --baseline hybrid --candidate hybrid \
  --bm25-weight 0.8 --candidate-model intfloat/multilingual-e5-base --candidate-bm25-weight 0.9
```

hit@1, with the exact McNemar p-value of each paired comparison:

| Benchmark | Dense small | Dense base | Hybrid small (`w = 0.8`) | **Hybrid base** (tuned `w`) | Hybrid base vs. BM25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All titles (2,000) | 0.314 | 0.323 (p = 0.33) | 0.431 | **0.443** (p = 0.050) | 0.419 to 0.443, p < 0.001 |
| French-looking titles (601) | 0.301 | 0.314 | 0.456 | **0.484** | 0.469 to 0.484 |
| Tech titles (500) | 0.244 | 0.232 (p = 0.56) | 0.280 | **0.296** (p = 0.29) | 0.252 to 0.296, p = 0.005 |

(p-values in the base columns compare with the small model on the same
titles; results: [dense](results/dense_e5base_en_fr_jobbank_titles.json),
[hybrid](results/hybrid_w09_e5base_en_fr_jobbank_titles.json),
[tech dense](results/dense_e5base_en_fr_jobbank_tech_titles.json),
[tech hybrid](results/hybrid_w05_e5base_en_fr_jobbank_tech_titles.json), and the
`compare_*e5base*` files in [`results/`](results/))

- **On its own, the larger model is not detectably better.** Dense retrieval
  gains 0.009 on the general set and loses 0.012 on tech titles, both well
  within chance (p = 0.33 and 0.56).
- **In the tuned hybrid it helps a little.** It reaches the best scores so
  far, 0.443 on all titles and 0.296 on tech titles, and is the first
  configuration to beat BM25 on French titles (0.484 vs. 0.469). Against the
  tuned small hybrid the gain is borderline on the general set (p = 0.050) and
  not significant on tech titles (p = 0.29). The two hybrids also differ in
  weight, so this compares configurations, not models alone.
- **Against BM25 the evidence is now strong**: 64 titles are right only with
  the base hybrid and 16 only with BM25 on the general set (p < 0.001), and 39
  against 17 on tech titles (p = 0.005).
- **Most of the gain came from tuning, not size.** Weighting the fusion took
  the small hybrid from 0.397 to 0.431 on the general set; the larger model
  added 0.012 more at 2.4 times the encoding cost. The two tech development
  picks (0.8 for small, 0.5 for base) come from only 300 titles, so the tech
  weight is the least certain setting here.

### Reranking with a cross-encoder

BM25 and the embedding model score the title and each passage separately. A
cross-encoder reads the two together and outputs one relevance score, usually
more accurate and far slower, so it only reorders the tuned hybrid's 20 best
occupations. It reads each occupation's overview (title, definition and
example titles) in the title's language, and its order is fused with the
hybrid's by weighted RRF ([`nocrag.rerank`](src/nocrag/rerank.py)). As
before, the weight is chosen on the development samples and each test set is
scored once.

```bash
nocrag tune --rerank --reranker BAAI/bge-reranker-v2-m3 --benchmark benchmarks/jobbank_titles_dev.csv \
  --model intfloat/multilingual-e5-base --bm25-weight 0.9
nocrag compare --benchmark benchmarks/jobbank_titles.csv --baseline hybrid --candidate hybrid \
  --model intfloat/multilingual-e5-base --bm25-weight 0.9 \
  --candidate-rerank --reranker BAAI/bge-reranker-v2-m3 --rerank-weight 0.7
```

Two multilingual cross-encoders were tried. On the development samples
(hit@1; the hybrid alone scores 0.459 on the general sample and 0.353 on the
tech one):

| Reranker | General: reranker alone | General: best weight | Tech: reranker alone | Tech: best weight |
| --- | ---: | ---: | ---: | ---: |
| mMiniLM (118 M), best of both languages | 0.255 | 0.0 (0.459) | 0.193 | 0.1 (0.357) |
| mMiniLM, title's language only | 0.295 | 0.1 (0.459) | 0.207 | 0.2 (0.363) |
| **bge-reranker-v2-m3** (568 M), title's language only | 0.445 | **0.7 (0.474)** | 0.367 | **0.6 (0.393)** |

([`tune_rerank_*`](results/) files). Scored once on the test sets, at the
weights their development samples chose (hit@1, hit@5 in brackets):

| Benchmark | Tuned hybrid (e5-base) | + mMiniLM | **+ bge** | Right only without / with bge, p |
| --- | ---: | ---: | ---: | ---: |
| All titles (2,000) | 0.443 (0.670) | 0.445 | **0.467 (0.691)** | 119 / 166, p = 0.006 |
| French-looking titles (601) | 0.484 (0.710) | | **0.511 (0.737)** | |
| English-looking titles (1,399) | 0.425 (0.652) | | **0.447 (0.671)** | |
| Tech titles (500) | 0.296 (0.486) | 0.286 | 0.302 (**0.536**) | 20 / 23, p = 0.76 |

([general](results/hybrid_w09_e5base_rerank_bgem3_w07_en_fr_jobbank_titles.json),
[tech](results/hybrid_w05_e5base_rerank_bgem3_w06_en_fr_jobbank_tech_titles.json),
and the `compare_*rerank*` files in [`results/`](results/))

- **bge-reranker-v2-m3 gives the best general result so far**, 0.443 to 0.467,
  with 166 titles right only after reranking and 119 only before (p = 0.006).
  It helps on both French and English titles.
- **On tech titles it moves hit@5, not hit@1.** hit@1 stays within chance
  (0.296 to 0.302, p = 0.76) while hit@5 rises from 0.486 to 0.536 (not
  tested; the paired test here is on hit@1). The +0.040 the 300-title tech
  sample showed did not carry over, the same caution as for its fusion weight.
- **The first model was the wrong one.** mMiniLM, trained on web search
  questions, pushes correct answers down: on the general development sample,
  250 titles the hybrid ranked first lost that place and 46 gained it. Part of
  the damage came from mixing languages: its scores are not comparable across
  English and French, and for "advanced bartender" the French overview of food
  and beverage servers outscored the English overview of bartenders. Scoring
  only the title's language helped (0.255 to 0.295 alone) but not enough. At
  its development weights it changes neither test set detectably (p = 0.61
  and 0.27).
- **It costs a GPU.** bge scores about 16 pairs a second at 512 tokens on a
  laptop RTX 5060, and the general test set (about 40,000 pairs) took around
  two hours; on a CPU mMiniLM alone managed about 7. Reranking is therefore an
  option (`--rerank`), not the default, and the Docker image does not include
  it.

### Matching the example titles

Each unit group lists the job titles it covers: 27,935 in English and 29,767
in French. The passages already contain them, but inside the overview, where a
short employer title competes with the definition and dozens of other titles,
and where one embedding stands for all of them. `--titles` also searches the
titles one entry at a time (58,734 entries with each group's own title), ranks
each occupation by its best-matching title and fuses that ranking with the
passages' by weighted RRF ([`nocrag.titles`](src/nocrag/titles.py)). The title
search uses the same retriever as the passages; the hit still cites the
occupation's overview in the matched title's language. Only 1% of the
benchmark titles are literally a NOC example title, so this is not an exact
lookup. The weight was chosen on the development samples and each test set
scored once, as before:

```bash
nocrag tune --titles --first-stage bm25 --benchmark benchmarks/jobbank_titles_dev.csv
nocrag compare --benchmark benchmarks/jobbank_titles.csv --baseline bm25 --candidate bm25 \
  --candidate-titles --titles-weight 0.5
```

| Development sample (hit@1) | Passages only | Best titles weight | Titles only |
| --- | ---: | ---: | ---: |
| General, BM25 | 0.440 | **0.5 (0.487)** | 0.460 |
| Tech, BM25 | 0.300 | **0.6 (0.330)** | 0.290 |
| General, tuned hybrid (e5-base) | 0.459 | **1.0 (0.507)** | 0.507 |
| Tech, tuned hybrid (e5-base) | 0.353 | **0.5 (0.373)** | 0.340 |

([`tune_titles_*`](results/) files). On the test sets (hit@1, hit@5 in brackets):

| Benchmark | BM25 | **BM25 + titles** | Tuned hybrid | **Hybrid + titles** | + bge reranker (above) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All titles (2,000) | 0.419 (0.650) | **0.460 (0.675)** | 0.443 (0.670) | **0.473 (0.691)** | 0.467 (0.691) |
| French-looking titles (601) | 0.469 (0.704) | 0.486 (0.725) | 0.484 (0.710) | **0.522 (0.757)** | 0.511 (0.737) |
| English-looking titles (1,399) | 0.397 (0.627) | 0.449 (0.653) | 0.425 (0.652) | **0.452 (0.662)** | 0.447 (0.671) |
| Tech titles (500) | 0.252 (0.494) | **0.292 (0.522)** | 0.296 (0.486) | 0.302 (0.520) | 0.302 (0.536) |

| Paired test on hit@1 (exact McNemar) | All titles | Tech titles |
| --- | ---: | ---: |
| BM25 + titles vs. BM25 | 153 / 71, p < 0.001 | 47 / 27, p = 0.03 |
| Hybrid + titles vs. tuned hybrid | 220 / 160, p = 0.002 | 15 / 12, p = 0.70 |
| BM25 + titles vs. tuned hybrid | 134 / 100, p = 0.03 | 33 / 35, p = 0.90 |

(right only with the first / only with the second; the `compare_*titles*` files in [`results/`](results/))

- **Titles beat the reranker on general titles, at a fraction of the cost.** The
  hybrid with titles reaches 0.473 (p = 0.002 against the hybrid alone),
  slightly above the bge reranker's 0.467, without a cross-encoder. Encoding
  the 58,734 titles took 43 seconds on the laptop GPU, once; a query then costs
  one embedding, as before. Most of the gain is on French titles (0.484 to
  0.522).
- **No model is needed for most of it.** BM25 with titles beats BM25 on both
  test sets and scores as well as the tuned embedding hybrid: 0.460 against
  0.443 on all titles and 0.292 against 0.296 on tech titles. That is the
  third test on each set, so its p = 0.03 is suggestive rather than
  conclusive. The Docker image now serves BM25 with titles: still no torch, no
  model download, and about one second more to start.
- **Why it works, and where it fails.** From a random sample of the titles it
  changed: "kitchen cabinet installer & helpers" went to kitchen helpers
  through the overview and goes to installers through the titles; "dietary
  aide" now reaches food counter attendants and kitchen helpers, and
  "materials testing technician" civil engineering technologists. It also
  breaks cases: "technicien.ne mécanique automobile" matches mechanical
  engineering technologists instead of automotive mechanics, and "secrétaire
  dentaire" matches denturists. Some changes only swap one doubtful label for
  another: "hotel housekeeper" is labelled executive housekeeper and now
  matches light duty cleaners.
- **Tech titles gain little beyond BM25.** With embeddings the tech result does
  not move detectably (p = 0.70); neighbouring tech occupations share their
  example titles' words as much as their passages'.

**Titles and the reranker together.** The bge reranker can also reorder the
top 20 occupations of the hybrid with titles. Its weight was chosen on the
development samples over that first stage (`tune --rerank --first-stage-titles`):
0.4 for general titles, where it barely moved the development score (0.507 to
0.512), and 0.5 for tech titles (0.373 to 0.407). Each test set was then scored
once against the hybrid with titles (`compare --baseline-titles`):

| Benchmark (hit@1, hit@5 in brackets) | Hybrid + titles | **+ bge reranker** | Paired test |
| --- | ---: | ---: | ---: |
| All titles (2,000) | 0.473 (0.691) | **0.492 (0.711)** | 58 / 96, p = 0.003 |
| French-looking titles (601) | 0.522 (0.757) | **0.541 (0.775)** | |
| English-looking titles (1,399) | 0.452 (0.662) | **0.471 (0.683)** | |
| Tech titles (500) | 0.302 (0.520) | 0.306 (0.554) | 13 / 15, p = 0.85 |

The two add up on general titles: 0.492 was the best test result, against
0.443 for the hybrid alone, with the same gain in both languages. The test
gain is larger than the development sample suggested, so its exact size is
less certain than its direction. This is the eleventh paired comparison on the
general test set; a Bonferroni correction for all eleven still leaves
p = 0.03. Tech titles still do not move detectably at hit@1. The
reranker needs a GPU to be practical, so the Docker image keeps BM25 with
titles. The gain did not repeat on new titles (next section).

### Confirming on new titles

By this point the general test set had been scored in 11 comparisons and
every setting had been chosen with earlier test results in view, so the best
test scores are likely to flatter. Two new files of employer titles from
November 2026, a month no other file used and sharing no title with them
(1,000 general and 300 tech titles,
[`benchmarks/`](benchmarks/README.md#confirmation-sets-november-2026)), were
scored once with the settings already chosen. The eight comparisons and the
rule for calling one confirmed (same direction, Holm-adjusted p below 0.05
over all eight) were committed before either file was scored
([`2388e72`](https://github.com/jonahernan99/noc-rag-assistant/commit/2388e72)).

```bash
nocrag benchmark --jobbank path/to/jobbank --months 2026-11 --out benchmarks/jobbank_titles_2026_11.csv \
  --sample 1000 --seed 2 --exclude benchmarks/jobbank_titles.csv benchmarks/jobbank_tech_titles.csv \
  benchmarks/jobbank_titles_dev.csv benchmarks/jobbank_tech_titles_dev.csv
nocrag compare --benchmark benchmarks/jobbank_titles_2026_11.csv --baseline bm25 --candidate bm25 \
  --candidate-titles --titles-weight 0.5 --out results/compare_bm25_titles_w05_jobbank_titles_2026_11.json
nocrag holm results/compare_*_2026_11.json
```

| November 2026 (hit@1, hit@5 in brackets) | BM25 | BM25 + titles | Tuned hybrid | Hybrid + titles | + bge reranker |
| --- | ---: | ---: | ---: | ---: | ---: |
| All titles (1,000) | 0.440 (0.664) | 0.498 (0.692) | 0.476 (0.694) | **0.511** (0.714) | 0.510 (**0.730**) |
| French-looking titles (263) | 0.418 (0.639) | 0.456 (0.688) | 0.456 (0.688) | **0.490** (0.726) | 0.483 (**0.745**) |
| English-looking titles (737) | 0.448 (0.673) | 0.513 (0.693) | 0.483 (0.696) | 0.518 (0.710) | **0.520 (0.725)** |
| Tech titles (300) | 0.287 (**0.520**) | 0.293 (0.497) | 0.303 (0.503) | 0.310 (0.500) | **0.317** (0.513) |

| Planned comparison (hit@1) | All titles | Holm p | Tech titles | Holm p | Confirmed |
| --- | ---: | ---: | ---: | ---: | --- |
| Tuned hybrid vs. BM25 | 7 / 43, p < 0.001 | < 0.001 | 9 / 14, p = 0.41 | 1 | general only |
| Hybrid + titles vs. tuned hybrid | 70 / 105, p = 0.010 | 0.060 | 8 / 10, p = 0.82 | 1 | no |
| + bge reranker vs. hybrid + titles | 30 / 29, p = 1 | 1 | 10 / 12, p = 0.83 | 1 | no |
| BM25 + titles vs. BM25 | 30 / 88, p < 0.001 | < 0.001 | 14 / 16, p = 0.86 | 1 | general only |

(right only with the first / only with the second; the `*_2026_11.json` files in
[`results/`](results/), Holm's correction in
[`holm_confirmation_2026_11.json`](results/holm_confirmation_2026_11.json))

- **Two results hold on general titles.** Embeddings in the tuned hybrid beat
  BM25 (0.440 to 0.476), and the example titles beat BM25 without any model
  (0.440 to 0.498), both with adjusted p below 0.001.
- **Titles on top of the hybrid: same gain, not confirmed.** Hit@1 rises by
  3.5 points (0.476 to 0.511), close to the test set's 3.0, but with half as
  many titles the adjusted p is 0.06: probably real, not yet shown.
- **The reranker's gain did not repeat.** On top of the hybrid with titles it
  was right 29 times where the first stage was wrong, and wrong 30 times where
  it was right (0.511 to 0.510). It had barely moved the development sample
  either (0.507 to 0.512); the larger test gain (0.473 to 0.492) was most
  likely the luck of a heavily reused test set. Its hit@5 is higher here
  (0.714 to 0.730), but that was not a planned comparison.
- **No tech result is confirmed**, including the hybrid's gain over BM25 that
  was clear on the test set (p = 0.005). The set was too small for modest
  gains: with as many disagreements as on the test set, even a five-point
  gain would give p of about 0.01 before the correction, and every tech
  difference here is under three points. Tech titles stay near 0.3 hit@1
  with any retriever.
- **What this means in practice.** BM25 with titles, which the Docker image
  serves with no model, is within 1.3 points of the best configuration on new
  general titles (0.498 against 0.511); the cross-encoder is not worth a GPU
  for hit@1.

## Limitations

- **Answer quality is not measured.** Generating answers calls the Claude
  API, which is billed per token, and this project is kept at no cost. The
  answer code is tested against hand-built replies in the API's shape, but no
  live answers have been generated or evaluated here. What is measured is
  retrieval: whether the passages that answer a question reach the model
  (30/30 questions at k = 3).
- **The citation check is structural.** It confirms that every citation
  points to a passage that was sent and quotes it, not that the passage
  supports the claim. Measuring that (faithfulness) needs live answers and a
  judgement of each cited claim; `nocrag ask --json` produces the input such
  an evaluation would need.
- **The 30 questions name their occupation**, which makes them easier than
  real job titles; the Job Bank benchmark measures the harder case.

## Roadmap

- [x] NOC 2021 reader and download command
- [x] Citable passages per occupation
- [x] BM25 retrieval and a search command
- [x] Retrieval benchmark from real job postings: employer titles with the NOC
      code their postings were classified under (hit@1, hit@5, MRR@10)
- [x] Bilingual index with the French NOC
- [x] Semantic retrieval with sentence embeddings, and a hybrid of both
- [x] Paired comparison of two retrievers (`nocrag compare`)
- [x] Larger embedding model and a fusion weight tuned on a separate sample
- [x] Answers generated from retrieved passages, with citations checked
      against the passages sent (`nocrag ask`)
- [x] HTTP API (FastAPI) and Docker image, smoke-tested in CI
- [x] Cross-encoder reranking, its weight tuned on the development samples
- [x] Example-title search fused with the passages, its weight tuned on the
      development samples, served by the Docker image
- [x] Final settings confirmed once on new titles from a later month, with a
      plan committed beforehand and Holm's correction (`nocrag holm`)
- [ ] Faithfulness measured on a set of questions: is each cited claim
      supported by the sentence it cites? Out of scope while the project
      runs at no cost (see [Limitations](#limitations))

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest --cov=nocrag
```

Tests use small CSV files in the real format, a deterministic stand-in for
the embedding model and hand-built replies in the shape of the Claude API's,
so they run without downloading anything or calling the API.

## Data source and license

Data: [National Occupational Classification (NOC) 2021 Version 1.0](https://open.canada.ca/data/en/dataset/1feee3b5-8068-4dbb-b361-180875837593),
Statistics Canada.

Contains information licensed under the
[Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada).

The code in this repository is released under the [MIT License](LICENSE). The
source CSV files are downloaded, not stored in the repository.
