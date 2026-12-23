import pytest

from nocrag.benchmark import Case
from nocrag.bm25 import OccupationHit
from nocrag.chunks import Chunk
from nocrag.tuning import WEIGHT_GRID, tune_bm25_weight, tune_fusion_weight


def searcher(answers):
    """A searcher that returns fixed codes per query."""

    def search(query, k):
        return [
            OccupationHit(code, code, 1.0, Chunk(code, code, "overview", "text"))
            for code in answers[query][:k]
        ]

    return search


def case(title, code):
    return Case(title, code, 1, 1.0, False)


def test_grid_runs_from_dense_only_to_bm25_only():
    assert WEIGHT_GRID[0] == 0.0 and WEIGHT_GRID[-1] == 1.0 and len(WEIGHT_GRID) == 11


def test_the_weight_follows_the_retriever_that_is_right():
    # Plain RRF ties both codes and breaks the tie by code, against BM25's answer.
    cases = [case("q1", "b"), case("q2", "d")]
    bm25 = searcher({"q1": ["b", "a"], "q2": ["d", "c"]})
    dense = searcher({"q1": ["a", "b"], "q2": ["c", "d"]})
    tuning = tune_bm25_weight(cases, bm25, dense)
    assert tuning.scores[1.0].hit_at_1 == 1.0 and tuning.scores[0.0].hit_at_1 == 0.0
    assert tuning.best_weight > 0.5
    reverse = tune_bm25_weight(cases, dense, bm25)
    assert reverse.best_weight < 0.5


def test_ties_keep_plain_rrf():
    cases = [case("q", "a")]
    both = searcher({"q": ["a", "b"]})
    assert tune_bm25_weight(cases, both, both).best_weight == 0.5


def test_bad_input_is_rejected():
    both = searcher({"q": ["a"]})
    with pytest.raises(ValueError):
        tune_bm25_weight([], both, both)
    with pytest.raises(ValueError):
        tune_bm25_weight([case("q", "a")], both, both, weights=[1.5])


def test_ties_go_to_the_preferred_weight():
    # Both retrievers agree, so every weight scores the same.
    cases = [case("q1", "a")]
    both = searcher({"q1": ["a", "b"]})
    assert tune_fusion_weight(cases, both, both).best_weight == 0.5
    assert tune_fusion_weight(cases, both, both, prefer=1.0).best_weight == 1.0
    assert tune_fusion_weight(cases, both, both, prefer=0.0).best_weight == 0.0
