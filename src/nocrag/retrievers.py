"""Occupation search on top of the passage indexes, and a hybrid of several.

A *searcher* takes a query and ``k`` and returns the ``k`` best occupations,
each with the passage to cite. Each index is searched for many passages so
that every occupation is ranked by its best one.

The hybrid combines rankings with reciprocal rank fusion (RRF; Cormack,
Clarke and Buettcher, 2009): an occupation scores ``1 / (rrf_k + rank)`` in
every list it appears in, and the scores are summed. RRF uses ranks only, so
BM25 scores (unbounded) and cosine similarities (at most 1) need no
calibration against each other, and an occupation that both retrievers place
fairly high beats one that only one of them places first. ``rrf_k = 60`` is
the value from the original paper, not tuned on this benchmark.

Weighted RRF multiplies each list's contribution by a weight, so one
retriever can count more than the other. Equal weights give plain RRF; the
weight is a setting to choose on a development sample (``nocrag.tuning``),
never on the benchmark that reports the result.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from nocrag.bm25 import BM25Index, Hit, OccupationHit, rank_occupations

Searcher = Callable[[str, int], list[OccupationHit]]

#: Passages searched per occupation requested.
PASSAGES_PER_OCCUPATION = 50
RRF_K = 60


class PassageIndex(Protocol):
    def search(self, query: str, k: int = 10) -> list[Hit]: ...


def index_searcher(index: PassageIndex | BM25Index) -> Searcher:
    """Occupations ranked by their best passage in ``index`` (BM25 or dense)."""

    def search(query: str, k: int) -> list[OccupationHit]:
        return rank_occupations(index.search(query, k=PASSAGES_PER_OCCUPATION * k), k=k)

    return search


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[OccupationHit]],
    *,
    rrf_k: int = RRF_K,
    weights: Sequence[float] | None = None,
) -> list[OccupationHit]:
    """Fuse occupation rankings; each result keeps the passage from its best-ranked list.

    ``weights`` (one per ranking, default all 1) scale each list's
    contribution. Ties are broken by the best rank in any list, then by code.
    """
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings) or any(w < 0 for w in weights):
        raise ValueError("Need one non-negative weight per ranking")
    scores: dict[str, float] = {}
    best: dict[str, tuple[int, OccupationHit]] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.code] = scores.get(hit.code, 0.0) + weight / (rrf_k + rank)
            if hit.code not in best or rank < best[hit.code][0]:
                best[hit.code] = (rank, hit)
    order = sorted(scores, key=lambda code: (-scores[code], best[code][0], code))
    return [
        OccupationHit(code, best[code][1].title, scores[code], best[code][1].best) for code in order
    ]


def hybrid_searcher(
    searchers: Sequence[Searcher],
    *,
    depth: int = 50,
    rrf_k: int = RRF_K,
    weights: Sequence[float] | None = None,
) -> Searcher:
    """Fuse the top ``depth`` occupations of every searcher with (weighted) RRF."""
    if not searchers:
        raise ValueError("A hybrid needs at least one searcher")
    if weights is not None and len(weights) != len(searchers):
        raise ValueError("Need one weight per searcher")

    def search(query: str, k: int) -> list[OccupationHit]:
        rankings = [searcher(query, max(depth, k)) for searcher in searchers]
        return reciprocal_rank_fusion(rankings, rrf_k=rrf_k, weights=weights)[:k]

    return search
