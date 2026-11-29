import pytest

from nocrag.benchmark import Case
from nocrag.bm25 import BM25Index
from nocrag.chunks import build_chunks
from nocrag.evaluate import Scores, as_dict, bm25_retriever, evaluate, score
from nocrag.noc import load_noc


def case(code, title="x", in_noc=False):
    return Case(title, code, 1, 1.0, in_noc)


def test_scores_count_hits_ranks_and_near_misses():
    cases = [case("21211"), case("21232"), case("65201"), case("21231")]
    rankings = [
        ["21211", "21232"],  # right first
        ["21231", "21232"],  # right second; first is in the same minor group (2123)
        ["21211"] * 5 + ["65201"],  # right sixth: outside the top five
        [],  # nothing retrieved
    ]
    scores = score(cases, rankings)
    assert scores.cases == 4
    assert scores.hit_at_1 == 0.25
    assert scores.hit_at_5 == 0.5
    assert scores.mrr_at_10 == pytest.approx((1 + 1 / 2 + 1 / 6) / 4)
    assert scores.minor_group_at_1 == 0.5


def test_only_the_top_ten_count():
    assert score([case("1")], [["0"] * 10 + ["1"]]).mrr_at_10 == 0.0


def test_score_checks_lengths_and_handles_no_cases():
    with pytest.raises(ValueError):
        score([case("1")], [])
    assert score([], []) == Scores(0, 0.0, 0.0, 0.0, 0.0)


def test_evaluate_reports_each_subset():
    cases = [case("21211", "a"), case("65201", "b", in_noc=True)]
    answers = {"a": ["21211"], "b": ["21211"]}
    results = evaluate(cases, lambda query, k: answers[query])
    assert results["all"].hit_at_1 == 0.5
    assert (results["tech"].cases, results["tech"].hit_at_1) == (1, 1.0)
    assert (results["not_noc_example"].cases, results["not_noc_example"].hit_at_1) == (1, 1.0)
    assert as_dict(results)["all"]["cases"] == 2


def test_bm25_retriever_returns_codes(noc_files):
    retrieve = bm25_retriever(BM25Index(build_chunks(load_noc(*noc_files).values())))
    assert retrieve("machine learning engineer", 2)[0] == "21211"
    assert len(retrieve("programmer", 1)) == 1


def test_language_subsets_split_french_and_english_titles():
    cases = [case("21211", "data engineer"), case("13110", "adjointe administrative")]
    results = evaluate(cases, lambda query, k: ["21211"])
    assert (results["english"].cases, results["english"].hit_at_1) == (1, 1.0)
    assert (results["french"].cases, results["french"].hit_at_1) == (1, 0.0)
