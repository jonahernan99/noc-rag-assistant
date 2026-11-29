import json
import shutil

import pytest

from nocrag import noc
from nocrag.cli import EXIT_ERROR, EXIT_OK, main


@pytest.fixture
def data_dir(tmp_path, noc_files):
    data = tmp_path / "data"
    data.mkdir()
    structure, elements = noc_files
    shutil.copy(structure, data / noc.STRUCTURE_FILE)
    shutil.copy(elements, data / noc.ELEMENTS_FILE)
    return data


def test_search_prints_ranked_occupations_with_the_cited_passage(data_dir, capsys):
    assert main(["search", "machine learning engineer", "--data", str(data_dir)]) == EXIT_OK
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("1. 21211 Data scientists (TEER 1, score ")
    assert "[overview] Data scientists. Data scientists use advanced analytics" in out


def test_search_json_output(data_dir, capsys):
    code = main(["search", "kitchen helper", "--data", str(data_dir), "-k", "1", "--json"])
    assert code == EXIT_OK
    (result,) = json.loads(capsys.readouterr().out)
    assert (result["code"], result["teer"], result["section"]) == ("65201", 5, "overview")
    assert result["passage"].startswith("Food counter attendants")


def test_search_without_matches(data_dir, capsys):
    assert main(["search", "astronaut", "--data", str(data_dir)]) == EXIT_OK
    assert "No occupation shares a term" in capsys.readouterr().out


def test_search_without_data_is_an_error(tmp_path, capsys):
    assert main(["search", "nurse", "--data", str(tmp_path)]) == EXIT_ERROR
    assert "run `nocrag download` first" in capsys.readouterr().err


def test_download_prints_the_files(tmp_path, monkeypatch, capsys):
    paths = (tmp_path / "a.csv", tmp_path / "b.csv")
    monkeypatch.setattr(noc, "download", lambda data, overwrite: paths)
    assert main(["download", "--data", str(tmp_path)]) == EXIT_OK
    assert capsys.readouterr().out.split() == [str(p) for p in paths]


def test_k_must_be_positive(capsys):
    with pytest.raises(SystemExit):
        main(["search", "nurse", "-k", "0"])
    assert "must be at least 1" in capsys.readouterr().err


def test_benchmark_then_evaluate(data_dir, tmp_path, capsys):
    from test_benchmark import write_month

    jobbank = tmp_path / "jobbank"
    jobbank.mkdir()
    write_month(
        jobbank / "2026-10.csv",
        [
            ["data scientist", "Senior Machine Learning Engineer", "21211", "Ontario"],
            ["data scientist", "Senior Machine Learning Engineer", "21211", "Quebec"],
            ["web programmer", "Application Programmer", "21232", "Ontario"],
            ["kitchen helper", "Kitchen Helper", "65201", "Ontario"],
        ],
    )
    bench = tmp_path / "bench.csv"
    args = ["benchmark", "--jobbank", str(jobbank), "--data", str(data_dir), "--out", str(bench)]
    assert main(args) == EXIT_OK
    out = capsys.readouterr().out
    assert "Read 4 postings with 3 distinct employer titles" in out
    assert "Wrote 3 cases" in out

    tech = tmp_path / "tech.csv"
    assert main([*args[:-1], str(tech), "--tech"]) == EXIT_OK
    assert "Wrote 2 cases" in capsys.readouterr().out

    report = tmp_path / "scores.json"
    code = main(
        ["evaluate", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    )
    assert code == EXIT_OK
    table = capsys.readouterr().out
    assert table.splitlines()[0].split() == [
        "subset",
        "cases",
        "hit@1",
        "hit@5",
        "mrr@10",
        "minor@1",
    ]
    assert table.splitlines()[1].split()[:3] == ["all", "3", "1.000"]
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["retriever"] == "bm25" and saved["tech"]["cases"] == 2


def test_benchmark_without_files_is_an_error(data_dir, tmp_path, capsys):
    empty = tmp_path / "no-files"
    empty.mkdir()
    args = ["benchmark", "--jobbank", str(empty), "--data", str(data_dir), "--out", "x.csv"]
    assert main(args) == EXIT_ERROR
    assert "No CSV files" in capsys.readouterr().err


def test_evaluate_with_an_empty_benchmark_is_an_error(data_dir, tmp_path, capsys):
    empty = tmp_path / "empty.csv"
    empty.write_text("title,code,postings,agreement,in_noc_examples", encoding="utf-8")
    assert main(["evaluate", "--benchmark", str(empty), "--data", str(data_dir)]) == EXIT_ERROR
    assert "No cases" in capsys.readouterr().err
