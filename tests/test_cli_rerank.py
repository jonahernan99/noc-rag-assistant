"""The reranking options of the commands, with a stand-in for the cross-encoder."""

import json

import pytest

from nocrag import cli
from nocrag.cli import EXIT_OK, main
from nocrag.rerank import DEFAULT_RERANKER


class SoftwareFirst:
    """Prefers any passage that mentions software, whatever the query; counts pairs scored."""

    name = "test/software-first"

    def __init__(self) -> None:
        self.pairs = 0

    def score(self, pairs):
        self.pairs += len(pairs)
        return [1.0 if "software" in passage.lower() else 0.0 for _, passage in pairs]


@pytest.fixture
def fake_reranker(monkeypatch):
    """Replace the cross-encoder, recording the model names asked for."""
    asked = []
    scorer = SoftwareFirst()

    def make_scorer(model):
        asked.append(model)
        return scorer

    monkeypatch.setattr(cli, "make_scorer", make_scorer)
    return asked, scorer


BENCH = (
    "title,code,postings,agreement,in_noc_examples\n"
    "machine learning engineer programmer,21211,2,1.0,0\napplication programmer,21232,2,1.0,1\n"
)


def test_search_reranks_and_caches_the_scores(data_dir, fake_reranker, capsys):
    asked, scorer = fake_reranker
    query = ["search", "machine learning engineer programmer", "--data", str(data_dir), "-k", "3"]
    assert main(query) == EXIT_OK
    assert capsys.readouterr().out.startswith("1. 21211 Data scientists")
    assert main([*query, "--rerank"]) == EXIT_OK
    out = capsys.readouterr().out
    assert out.startswith("1. 21232 Software developers")
    # The reranker reorders; the cited passage is still the first stage's.
    assert "[overview, en] Software developers and programmers" in out
    assert asked == [DEFAULT_RERANKER]
    assert len(list((data_dir / "rerank").glob("test_software-first-*.json"))) == 1
    scored = scorer.pairs
    assert main([*query, "--rerank", "--rerank-weight", "0"]) == EXIT_OK
    assert capsys.readouterr().out.startswith("1. 21211 Data scientists")
    assert scorer.pairs == scored  # read from the cache


def test_evaluate_records_the_rerank_settings(data_dir, fake_reranker, tmp_path, capsys):
    bench = tmp_path / "bench.csv"
    bench.write_text(BENCH, encoding="utf-8")
    report = tmp_path / "scores.json"
    args = ["evaluate", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    assert main([*args, "--rerank", "--rerank-depth", "5"]) == EXIT_OK
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert (saved["reranker"], saved["rerank_depth"], saved["rerank_weight"]) == (
        DEFAULT_RERANKER,
        5,
        1.0,
    )
    assert saved["all"]["hit_at_1"] == 0.5  # software first: the programmer only
    assert main(args) == EXIT_OK
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert "reranker" not in saved and saved["all"]["hit_at_1"] == 1.0


def test_compare_reranks_only_the_candidate(data_dir, fake_reranker, tmp_path, capsys):
    bench = tmp_path / "bench.csv"
    bench.write_text(BENCH, encoding="utf-8")
    report = tmp_path / "compare.json"
    args = ["compare", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    assert main([*args, "--candidate", "bm25", "--candidate-rerank"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "bm25 hit@1 1.000" in out
    assert "bm25 + rerank w=1.0 hit@1 0.500" in out
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["candidate_rerank"]["reranker"] == DEFAULT_RERANKER
    assert (saved["only_baseline"], saved["only_candidate"]) == (1, 0)


def test_tune_chooses_the_rerank_weight(data_dir, fake_reranker, tmp_path, capsys):
    bench = tmp_path / "dev.csv"
    bench.write_text(BENCH, encoding="utf-8")
    report = tmp_path / "tune.json"
    args = ["tune", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    assert main([*args, "--rerank", "--first-stage", "bm25"]) == EXIT_OK
    out = capsys.readouterr().out
    assert out.splitlines()[0].split() == ["rerank", "weight", "hit@1", "hit@5", "mrr@10"]
    assert "Best rerank weight: " in out
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["first_stage"] == "bm25" and "model" not in saved
    assert saved["reranker"] == DEFAULT_RERANKER and saved["rerank_depth"] == 20
    assert saved["rerank_languages"] == "match"
    by_weight = {row["rerank_weight"]: row["hit_at_1"] for row in saved["by_weight"]}
    # The stand-in reranker is wrong on the data scientist, so the first stage must count.
    assert by_weight[0.0] == 1.0 and by_weight[1.0] == 0.5
    # Ties go to the weight closest to 1: the most the reranker can count while still right.
    assert saved["best_rerank_weight"] == max(w for w, hit in by_weight.items() if hit == 1.0)
    assert saved["best_rerank_weight"] < 1.0
