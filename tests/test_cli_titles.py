"""The example-title options of the commands, with a stand-in title search."""

import json

import pytest

from nocrag import cli
from nocrag.bm25 import OccupationHit
from nocrag.cli import EXIT_ERROR, EXIT_OK, main

BENCH = (
    "title,code,postings,agreement,in_noc_examples\n"
    "machine learning engineer,21211,2,1.0,1\napplication programmer,21232,2,1.0,1\n"
)


@pytest.fixture
def kitchen_titles(monkeypatch):
    """Title search that ranks kitchen helpers first for any query; records the entries given."""
    built = []
    real = cli.title_searcher

    def title_searcher(index, passages):
        built.append(index)
        search = real(index, passages)

        def kitchen_first(query, k):
            hits = search("kitchen helper", k)
            return [*hits, *(h for h in search(query, k) if h.code != hits[0].code)][:k]

        return kitchen_first

    monkeypatch.setattr(cli, "title_searcher", title_searcher)
    return built


def first_line(capsys):
    return capsys.readouterr().out.splitlines()[0]


def test_titles_join_the_fusion_with_their_weight(data_dir, kitchen_titles, capsys):
    query = ["search", "machine learning engineer", "--data", str(data_dir), "-k", "2"]
    assert main(query) == EXIT_OK
    assert first_line(capsys).startswith("1. 21211 Data scientists")
    assert kitchen_titles == []  # no title index without --titles
    assert main([*query, "--titles", "--titles-weight", "1"]) == EXIT_OK
    assert first_line(capsys).startswith("1. 65201 Food counter attendants")
    assert main([*query, "--titles", "--titles-weight", "0"]) == EXIT_OK
    assert first_line(capsys).startswith("1. 21211 Data scientists")
    # One BM25 title index per run, over both languages' titles.
    entries = kitchen_titles[0].chunks
    assert {e.section for e in entries} == {"title"}
    assert {e.language for e in entries} == {"en", "fr"}


def test_a_title_match_cites_the_overview(data_dir, capsys):
    args = ["search", "application programmer", "--data", str(data_dir), "-k", "1"]
    assert main([*args, "--titles", "--titles-weight", "1", "--json"]) == EXIT_OK
    (hit,) = json.loads(capsys.readouterr().out)
    assert hit["code"] == "21232"
    assert hit["section"] == "overview"


def test_evaluate_and_compare_record_the_titles_weight(data_dir, kitchen_titles, tmp_path, capsys):
    bench = tmp_path / "bench.csv"
    bench.write_text(BENCH, encoding="utf-8")
    report = tmp_path / "scores.json"
    common = ["--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    assert main(["evaluate", *common, "--titles", "--titles-weight", "0.8"]) == EXIT_OK
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["titles_weight"] == 0.8
    # Kitchen helpers lead the titles, but BM25 never finds them in the passages, while
    # the right occupation is second in titles and first in passages: it still wins.
    assert saved["all"]["hit_at_1"] == 1.0
    assert main(["evaluate", *common, "--titles", "--titles-weight", "1"]) == EXIT_OK
    assert json.loads(report.read_text(encoding="utf-8"))["all"]["hit_at_1"] == 0.0
    assert main(["evaluate", *common]) == EXIT_OK
    assert "titles_weight" not in json.loads(report.read_text(encoding="utf-8"))

    compare = ["compare", *common, "--baseline", "bm25", "--candidate", "bm25"]
    assert main([*compare, "--candidate-titles", "--titles-weight", "1"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "bm25 + titles w=1.0 hit@1 0.000" in out
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["candidate_titles_weight"] == 1.0
    assert (saved["baseline_hit_at_1"], saved["only_baseline"]) == (1.0, 2)


def test_compare_can_give_the_baseline_titles(data_dir, kitchen_titles, tmp_path, capsys):
    bench = tmp_path / "bench.csv"
    bench.write_text(BENCH, encoding="utf-8")
    report = tmp_path / "compare.json"
    args = ["compare", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    args += ["--baseline", "bm25", "--candidate", "bm25", "--baseline-titles"]
    assert main([*args, "--titles-weight", "1"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "bm25 + titles w=1.0 hit@1 0.000" in out
    assert "bm25 hit@1 1.000" in out
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["baseline_titles_weight"] == 1.0 and "candidate_titles_weight" not in saved
    assert (saved["only_baseline"], saved["only_candidate"]) == (0, 2)


def test_tune_chooses_the_titles_weight(data_dir, kitchen_titles, tmp_path, capsys):
    bench = tmp_path / "bench.csv"
    bench.write_text(BENCH, encoding="utf-8")
    report = tmp_path / "tune.json"
    args = ["tune", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    assert main([*args, "--titles", "--first-stage", "bm25"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "titles weight" in out and "Best titles weight" in out
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["first_stage"] == "bm25" and "model" not in saved
    # Titles that always rank kitchen helpers first can only lose: the lowest weight wins
    # among the ties, after the one nearest the 0.5 default.
    by_weight = {row["titles_weight"]: row["hit_at_1"] for row in saved["by_weight"]}
    assert by_weight[0.0] == 1.0 and by_weight[1.0] == 0.0
    assert by_weight[saved["best_titles_weight"]] == 1.0


def test_tune_takes_one_weight_at_a_time(data_dir, tmp_path, capsys):
    bench = tmp_path / "bench.csv"
    bench.write_text(BENCH, encoding="utf-8")
    args = ["tune", "--benchmark", str(bench), "--data", str(data_dir), "--titles", "--rerank"]
    assert main(args) == EXIT_ERROR
    assert "one weight at a time" in capsys.readouterr().err


def test_tune_reranks_a_first_stage_with_titles(
    data_dir, kitchen_titles, monkeypatch, tmp_path, capsys
):
    class Indifferent:
        name = "test/indifferent"

        def score(self, pairs):
            return [0.0 for _ in pairs]

    monkeypatch.setattr(cli, "make_scorer", lambda model: Indifferent())
    bench = tmp_path / "bench.csv"
    bench.write_text(BENCH, encoding="utf-8")
    report = tmp_path / "tune.json"
    args = ["tune", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    args += ["--rerank", "--first-stage", "bm25", "--first-stage-titles", "--titles-weight", "1"]
    assert main(args) == EXIT_OK
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["first_stage"] == "bm25" and saved["titles_weight"] == 1.0
    # The first stage is the title search alone, which puts kitchen helpers first.
    by_weight = {row["rerank_weight"]: row["hit_at_1"] for row in saved["by_weight"]}
    assert by_weight[0.0] == 0.0
    assert len(kitchen_titles) == 1


def test_first_stage_titles_needs_rerank(data_dir, tmp_path, capsys):
    bench = tmp_path / "bench.csv"
    bench.write_text(BENCH, encoding="utf-8")
    args = ["tune", "--benchmark", str(bench), "--data", str(data_dir), "--first-stage-titles"]
    assert main(args) == EXIT_ERROR
    assert "needs --rerank" in capsys.readouterr().err


def test_titles_stage_hits_are_occupation_hits(data_dir):
    entries = cli.load_titles(data_dir, ["en"])
    assert entries and all(e.language == "en" for e in entries)
    _, passages = cli.load_passages(data_dir, ["en"])
    from nocrag.bm25 import BM25Index

    hits = cli.title_searcher(BM25Index(entries), passages)("kitchen helper", 1)
    assert isinstance(hits[0], OccupationHit) and hits[0].code == "65201"
