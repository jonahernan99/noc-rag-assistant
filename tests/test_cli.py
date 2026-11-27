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
