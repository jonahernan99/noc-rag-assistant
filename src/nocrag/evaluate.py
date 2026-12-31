"""Score a retriever on benchmark cases.

A retriever takes a query and ``k`` and returns up to ``k`` NOC codes, best
first. Each case's correct code is the occupation its postings were classified
under. Reported per subset:

- ``hit@1`` and ``hit@5``: share of cases whose code is ranked first, or in the
  top five;
- ``mrr@10``: mean reciprocal rank of the code within the top ten (0 if absent);
- ``minor_group@1``: share whose first result is in the right NOC minor group
  (first four digits), partial credit for a near miss such as a software
  developer ranked as a software engineer.

Subsets: all cases, tech occupations only, cases whose title is not literally
a NOC example title (the harder, more realistic part), and titles that look
French or English (``benchmark.looks_french``), since Job Bank mixes both.

``compare`` tests whether two retrievers differ in hit@1 on the same cases with
an exact McNemar test, which looks only at the cases where exactly one of them
is right; comparing two separate proportions would ignore that the cases are
shared. ``holm`` adjusts the p-values of several such tests run together, so
that the chance of any false positive among them stays at the chosen level.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from nocrag.benchmark import TECH_CODES, Case, looks_french
from nocrag.bm25 import BM25Index
from nocrag.retrievers import Searcher, index_searcher

Retriever = Callable[[str, int], list[str]]
TOP_K = 10


@dataclass(frozen=True)
class Scores:
    cases: int
    hit_at_1: float
    hit_at_5: float
    mrr_at_10: float
    minor_group_at_1: float


def score(cases: Sequence[Case], rankings: Sequence[Sequence[str]]) -> Scores:
    """Scores for cases and their rankings (lists of codes, best first)."""
    if len(cases) != len(rankings):
        raise ValueError("Need one ranking per case")
    if not cases:
        return Scores(0, 0.0, 0.0, 0.0, 0.0)
    hit1 = hit5 = minor = reciprocal = 0.0
    for case, ranking in zip(cases, rankings, strict=True):
        top = list(ranking[:TOP_K])
        if top and top[0] == case.code:
            hit1 += 1
        if case.code in top[:5]:
            hit5 += 1
        if case.code in top:
            reciprocal += 1 / (top.index(case.code) + 1)
        if top and top[0][:4] == case.code[:4]:
            minor += 1
    n = len(cases)
    return Scores(n, hit1 / n, hit5 / n, reciprocal / n, minor / n)


SUBSETS: dict[str, Callable[[Case], bool]] = {
    "all": lambda case: True,
    "tech": lambda case: case.code in TECH_CODES,
    "not_noc_example": lambda case: not case.in_noc_examples,
    "french": lambda case: looks_french(case.title),
    "english": lambda case: not looks_french(case.title),
}


def evaluate(cases: Sequence[Case], retrieve: Retriever) -> dict[str, Scores]:
    """Run ``retrieve`` on every case and score each subset."""
    rankings = [retrieve(case.title, TOP_K) for case in cases]
    results = {}
    for name, keep in SUBSETS.items():
        pairs = [
            (case, ranking) for case, ranking in zip(cases, rankings, strict=True) if keep(case)
        ]
        results[name] = score([c for c, _ in pairs], [r for _, r in pairs])
    return results


@dataclass(frozen=True)
class Comparison:
    """hit@1 of two retrievers on the same cases, with an exact McNemar test."""

    cases: int
    baseline_hit_at_1: float
    candidate_hit_at_1: float
    only_baseline: int
    """Cases only the baseline ranks right first."""
    only_candidate: int
    p_value: float
    """Two-sided exact McNemar p-value: the chance of a split of the disagreements at
    least this uneven if both retrievers were equally good."""


def mcnemar_p(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar test: a binomial test on the cases where two systems disagree."""
    if only_first < 0 or only_second < 0:
        raise ValueError("Counts must be non-negative")
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2**n)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the order given.

    The smallest of m p-values is multiplied by m, the next by m - 1 and so on;
    each adjusted value is at least the one before it in that order, and at most
    1. Rejecting every test whose adjusted p is below alpha keeps the chance of
    any false rejection at alpha, without assuming the tests are independent.
    """
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must be between 0 and 1")
    m = len(p_values)
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(sorted(range(m), key=lambda i: p_values[i])):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def compare(cases: Sequence[Case], baseline: Retriever, candidate: Retriever) -> Comparison:
    """Paired hit@1 comparison: both retrievers answer every case."""
    if not cases:
        raise ValueError("Need at least one case to compare")
    first = [baseline(case.title, 1)[:1] == [case.code] for case in cases]
    second = [candidate(case.title, 1)[:1] == [case.code] for case in cases]
    only_first = sum(a and not b for a, b in zip(first, second, strict=True))
    only_second = sum(b and not a for a, b in zip(first, second, strict=True))
    n = len(cases)
    return Comparison(
        n,
        sum(first) / n,
        sum(second) / n,
        only_first,
        only_second,
        mcnemar_p(only_first, only_second),
    )


def as_dict(results: dict[str, Scores]) -> dict[str, dict]:
    return {name: asdict(scores) for name, scores in results.items()}


def codes(search: Searcher) -> Retriever:
    """A retriever returning the codes of a searcher's occupations."""

    def retrieve(query: str, k: int) -> list[str]:
        return [hit.code for hit in search(query, k)]

    return retrieve


def bm25_retriever(index: BM25Index) -> Retriever:
    """Rank occupations by their best BM25 passage."""
    return codes(index_searcher(index))
