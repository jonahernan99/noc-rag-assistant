# NOC RAG Assistant

[![CI](https://github.com/jonahernan99/noc-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/jonahernan99/noc-rag-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Ask questions about Canadian occupations and get answers that cite the
official National Occupational Classification (NOC) 2021.**

> **Status: just started.** A NOC data reader, retrieval, its evaluation and
> cited answers come next.

The NOC describes all 516 occupation groups used in Canada's labour statistics,
immigration programs and job postings: what each occupation does, what it
requires and which job titles it covers. This project builds a
retrieval-augmented assistant on top of it, with an emphasis on measuring
retrieval before generating anything.

## Data source and license

Data: [National Occupational Classification (NOC) 2021 Version 1.0](https://open.canada.ca/data/en/dataset/1feee3b5-8068-4dbb-b361-180875837593),
Statistics Canada.

Contains information licensed under the
[Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada).

The code in this repository is released under the [MIT License](LICENSE). The
source CSV files are downloaded, not stored in the repository.
