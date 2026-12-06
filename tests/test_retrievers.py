import pytest

from nocrag.bm25 import BM25Index, OccupationHit
from nocrag.chunks import Chunk, build_chunks
from nocrag.dense import DenseIndex
from nocrag.evaluate import codes
from nocrag.noc import load_noc
from nocrag.retrievers import hybrid_searcher, index_searcher, reciprocal_rank_fusion


def ranking(*codes_, section="overview"):
    return [
        OccupationHit(code, f"title {code}", 1.0, Chunk(code, f"title {code}", section, "text"))
        for code in codes_
    ]


def test_rrf_sums_reciprocal_ranks():
    fused = reciprocal_rank_fusion([ranking("a", "b", "c"), ranking("b", "c", "d")], rrf_k=0)
    assert [hit.code for hit in fused] == ["b", "a", "c", "d"]
    assert fused[0].score == pytest.approx(1 / 2 + 1 / 1)
    assert fused[1].score == pytest.approx(1.0)


def test_rrf_prefers_agreement_with_the_paper_constant():
    # With rrf_k = 60, second place in both lists beats first place in one.
    fused = reciprocal_rank_fusion([ranking("a", "b"), ranking("c", "b")])
    assert fused[0].code == "b"


def test_rrf_breaks_ties_by_best_rank_then_code_and_keeps_best_passage():
    first = ranking("x", "y", section="duties")
    second = ranking("y", "x", section="overview")
    fused = reciprocal_rank_fusion([first, second])
    assert [hit.code for hit in fused] == ["x", "y"]  # equal scores, equal best rank: code
    assert fused[0].best.section == "duties"  # x ranked first in the first list
    assert fused[1].best.section == "overview"  # y ranked first in the second list
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([first], rrf_k=-1)
    assert reciprocal_rank_fusion([]) == []


@pytest.fixture
def chunks(noc_files):
    return build_chunks(load_noc(*noc_files).values())


def test_index_searcher_collapses_passages_to_occupations(chunks, word_encoder):
    for index in (BM25Index(chunks), DenseIndex(chunks, word_encoder)):
        hits = index_searcher(index)("software code programmer", 2)
        assert hits[0].code == "21232"
        assert len({hit.code for hit in hits}) == len(hits) <= 2


def test_hybrid_finds_what_either_retriever_finds(chunks, word_encoder):
    bm25 = index_searcher(BM25Index(chunks))
    dense = index_searcher(DenseIndex(chunks, word_encoder))
    hybrid = codes(hybrid_searcher([bm25, dense]))
    assert bm25("staff", 1) == []  # no shared word
    assert hybrid("staff", 1) == ["65201"]  # found through the dense side
    assert hybrid("machine learning engineer", 1) == ["21211"]
    assert len(hybrid("data", 2)) == 2
    with pytest.raises(ValueError):
        hybrid_searcher([])


def test_weighted_rrf_scales_each_list():
    first, second = ranking("a", "b"), ranking("b", "a")
    assert [h.code for h in reciprocal_rank_fusion([first, second], weights=(1, 1))][0] == "a"
    assert [h.code for h in reciprocal_rank_fusion([first, second], weights=(0.2, 0.8))][0] == "b"
    fused = reciprocal_rank_fusion([first, second], rrf_k=0, weights=(0.25, 0.75))
    assert fused[0].score == pytest.approx(0.25 / 2 + 0.75 / 1)
    # Equal weights order results exactly like plain RRF.
    plain = reciprocal_rank_fusion([ranking("a", "b", "c"), ranking("c", "d")])
    equal = reciprocal_rank_fusion([ranking("a", "b", "c"), ranking("c", "d")], weights=(0.5, 0.5))
    assert [h.code for h in plain] == [h.code for h in equal]
    for bad in [(1.0,), (1.0, -0.1)]:
        with pytest.raises(ValueError):
            reciprocal_rank_fusion([first, second], weights=bad)


def test_hybrid_weights_can_follow_one_retriever(chunks, word_encoder):
    bm25 = index_searcher(BM25Index(chunks))
    dense = index_searcher(DenseIndex(chunks, word_encoder))
    for weights in [(1.0, 0.0), (0.0, 1.0)]:
        follow = bm25 if weights[0] else dense
        hybrid = hybrid_searcher([bm25, dense], weights=weights)
        for query in ("software code programmer", "machine learning", "food"):
            expected = [hit.code for hit in follow(query, 50)]
            assert [hit.code for hit in hybrid(query, 50)][: len(expected)] == expected
    with pytest.raises(ValueError):
        hybrid_searcher([bm25, dense], weights=(1.0,))
