import pytest

from nocrag.benchmark import Case
from nocrag.bm25 import BM25Index
from nocrag.chunks import build_chunks
from nocrag.evaluate import (
    Scores,
    as_dict,
    bm25_retriever,
    compare,
    evaluate,
    holm,
    mcnemar_p,
    score,
)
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


def test_mcnemar_matches_the_exact_binomial_test():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == 1.0
    assert mcnemar_p(0, 5) == pytest.approx(2 / 32)
    assert mcnemar_p(1, 9) == pytest.approx(2 * 11 / 1024)
    assert mcnemar_p(9, 1) == mcnemar_p(1, 9)
    with pytest.raises(ValueError):
        mcnemar_p(-1, 3)


def test_compare_counts_the_cases_each_retriever_gets_right():
    cases = [case("1", "a"), case("2", "b"), case("3", "c"), case("4", "d")]
    baseline = {"a": ["1"], "b": ["2"], "c": ["x"], "d": ["x"]}
    candidate = {"a": ["1"], "b": ["x", "2"], "c": ["3"], "d": ["4"]}
    result = compare(cases, lambda q, k: baseline[q][:k], lambda q, k: candidate[q][:k])
    assert (result.cases, result.only_baseline, result.only_candidate) == (4, 1, 2)
    assert (result.baseline_hit_at_1, result.candidate_hit_at_1) == (0.5, 0.75)
    assert result.p_value == 1.0
    with pytest.raises(ValueError):
        compare([], baseline.get, candidate.get)


def test_holm_multiplies_by_the_tests_left_and_keeps_the_order():
    # Sorted: 0.01 x 4, 0.02 x 3, 0.03 x 2, 0.5 x 1; then made non-decreasing.
    assert holm([0.03, 0.01, 0.5, 0.02]) == pytest.approx([0.06, 0.04, 0.5, 0.06])
    assert holm([0.01, 0.011]) == pytest.approx([0.02, 0.02])
    assert holm([0.4, 0.9]) == pytest.approx([0.8, 0.9])
    assert holm([0.6, 0.7]) == [1.0, 1.0]
    assert holm([]) == []


def test_holm_rejects_values_that_are_not_p_values():
    with pytest.raises(ValueError):
        holm([0.5, 1.5])
