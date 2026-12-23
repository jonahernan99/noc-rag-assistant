"""Choose the hybrid's fusion weight on a development sample.

The hybrid fuses a BM25 ranking and a dense ranking with weighted reciprocal
rank fusion: BM25 counts ``w`` and dense retrieval ``1 - w``. ``w = 0.5`` is
plain RRF, ``w = 1`` is BM25 alone and ``w = 0`` dense retrieval alone (the
other list then only orders what the first one misses).

Both rankings are computed once per title and fused for every weight on the
grid, so a grid costs one pass of each retriever. The weight with the best
hit@1 wins; ties go to the weight closest to 0.5, so the untuned default is
kept unless another weight is strictly better. The choice is only fair if
the sample shares no title with the benchmark the result is reported on (see
``nocrag benchmark --exclude``).

``tune_fusion_weight`` is the general form, also used to choose how much the
reranker's order counts against the first stage's (``nocrag.rerank``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from nocrag.benchmark import Case
from nocrag.evaluate import TOP_K, Scores, score
from nocrag.retrievers import RRF_K, Searcher, reciprocal_rank_fusion

#: BM25 weights tried by default: 0, 0.1, ..., 1.
WEIGHT_GRID = tuple(round(step / 10, 1) for step in range(11))
DEFAULT_BM25_WEIGHT = 0.5


@dataclass(frozen=True)
class Tuning:
    """Scores of the hybrid at each BM25 weight, and the weight chosen."""

    scores: dict[float, Scores]
    best_weight: float


def tune_fusion_weight(
    cases: Sequence[Case],
    first: Searcher,
    second: Searcher,
    *,
    weights: Sequence[float] = WEIGHT_GRID,
    depth: int = 50,
    rrf_k: int = RRF_K,
    prefer: float = DEFAULT_BM25_WEIGHT,
) -> Tuning:
    """Fuse two rankings at every weight of the first in ``weights``; pick the best hit@1.

    Each searcher runs once per case. Ties go to the weight closest to
    ``prefer``, then to the lower weight.
    """
    if not cases:
        raise ValueError("Need at least one case to tune on")
    if not weights or any(not 0 <= w <= 1 for w in weights):
        raise ValueError("Weights must be between 0 and 1")
    rankings = [(first(case.title, depth), second(case.title, depth)) for case in cases]
    results = {}
    for weight in weights:
        fused = [
            [
                hit.code
                for hit in reciprocal_rank_fusion(pair, rrf_k=rrf_k, weights=(weight, 1 - weight))[
                    :TOP_K
                ]
            ]
            for pair in rankings
        ]
        results[weight] = score(cases, fused)
    best = max(results, key=lambda w: (results[w].hit_at_1, -abs(w - prefer), -w))
    return Tuning(results, best)


def tune_bm25_weight(
    cases: Sequence[Case],
    bm25: Searcher,
    dense: Searcher,
    *,
    weights: Sequence[float] = WEIGHT_GRID,
    depth: int = 50,
    rrf_k: int = RRF_K,
) -> Tuning:
    """Score the hybrid at every BM25 weight in ``weights`` and pick the best hit@1."""
    return tune_fusion_weight(
        cases, bm25, dense, weights=weights, depth=depth, rrf_k=rrf_k, prefer=DEFAULT_BM25_WEIGHT
    )
