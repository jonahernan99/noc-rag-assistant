# Job Bank title benchmarks

Each file is a set of retrieval queries with known answers, built with
`nocrag benchmark` from the 12 Job Bank monthly files of November 2025 to
October 2026 (222,348 postings with an employer title, 86,472 distinct titles).

| File | Cases | Sampled from |
| --- | ---: | --- |
| `jobbank_titles.csv` | 2,000 | all distinct employer titles (seed 0) |
| `jobbank_tech_titles.csv` | 500 | titles whose majority code is one of the 15 tech unit groups (seed 0) |
| `jobbank_titles_dev.csv` | 1,000 | all distinct employer titles not in the two files above (seed 1) |
| `jobbank_tech_titles_dev.csv` | 300 | tech titles not in the two files above (seed 1) |

The first two files are **test sets**: results in the main README are
reported on them. The two `_dev` files are **development sets** for choosing
settings, such as the hybrid's fusion weight. They share no title with the
test sets, so a setting tuned on them is not tuned on the titles it is
scored on.

```bash
nocrag benchmark --jobbank path/to/jobbank --out benchmarks/jobbank_titles.csv --sample 2000
nocrag benchmark --jobbank path/to/jobbank --out benchmarks/jobbank_tech_titles.csv --sample 500 --tech
nocrag benchmark --jobbank path/to/jobbank --out benchmarks/jobbank_titles_dev.csv --sample 1000 --seed 1   --exclude benchmarks/jobbank_titles.csv benchmarks/jobbank_tech_titles.csv
nocrag benchmark --jobbank path/to/jobbank --out benchmarks/jobbank_tech_titles_dev.csv --sample 300 --seed 1 --tech   --exclude benchmarks/jobbank_titles.csv benchmarks/jobbank_tech_titles.csv
```

## Columns

| Column | Meaning |
| --- | --- |
| `title` | The employer's title (`Original Job Title`), lowercased, HTML entities unescaped |
| `code` | The NOC 2021 unit group most of the title's postings were classified under |
| `postings` | Postings with this title (one row per posting and location) |
| `agreement` | Share of those postings classified under `code` |
| `in_noc_examples` | 1 if the title is literally one of the NOC's example titles, in English or French |

## Why employer titles

Job Bank gives every posting two titles. `Job Title` is a standard title from
the NOC index: 74% of them are NOC example titles, so retrieving their
occupation is a lookup, not a test. `Original Job Title` is what the employer
wrote ("General Operator - Valley Farms", "Administrative Assistant - Head of
Integrated Risk Management"); only 1% of those (23 of the 2,000 cases) are NOC
example titles in English or French.

## Known limits

- **Label noise.** The code comes from how each posting was classified, and
  postings with the same title do not always agree: among titles with at least
  two postings, 94% of postings share the majority code on average (92% in the
  tech set). Some labels look wrong ("life enrichment worker" under logging and
  forestry labourers), so no retriever can reach 100%.
- **Two languages.** About 30% of the titles in the general set look French
  (`nocrag.benchmark.looks_french`, a rough heuristic). Scores are reported for
  both groups, so the effect of indexing the French NOC can be measured.
- **Uniform over titles.** Each distinct title counts once, however many
  postings use it, so rare and messy titles weigh as much as common ones.

## Questions for cited answers

`questions.csv` holds 30 questions written by hand for `nocrag ask` (25 in
English, 5 in French), each with the unit group and the section (overview,
duties or requirements) that answers it, checked against the NOC text.
Questions avoid occupations the NOC splits ambiguously: a "social worker" is
41300 and a "community service worker" 42201, so only the second is asked.
`nocrag context --questions benchmarks/questions.csv` measures how often the
labelled occupation is among those `ask` sends. The set is small and the
questions name the occupation, so it checks retrieval for answering, not the
messy wording of real titles that the benchmark above covers.

Contains information licensed under the
[Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada).
Source: [Job Postings Advertised on Canada's National Job Bank Website](https://open.canada.ca/data/en/dataset/ea639e28-c0fc-48bf-b5dd-b8899bd43072),
Employment and Social Development Canada.
