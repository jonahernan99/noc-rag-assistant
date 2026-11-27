import pytest
from conftest import STRUCTURE_HEADER, write_csv

from nocrag import noc
from nocrag.noc import TEER_LABELS, clean, load_noc


def test_loads_unit_groups_in_code_order(noc_files):
    occupations = load_noc(*noc_files)
    assert list(occupations) == ["21211", "21232", "65201"]
    scientists = occupations["21211"]
    assert scientists.title == "Data scientists"
    assert scientists.definition.startswith("Data scientists use advanced analytics")
    assert scientists.broad_category == "Natural and applied sciences and related occupations"
    assert scientists.teer == 1
    assert occupations["65201"].teer == 5


def test_elements_are_cleaned_and_grouped(noc_files):
    scientists = load_noc(*noc_files)["21211"]
    # The introductory "following duties:" line is not a duty.
    assert scientists.duties == (
        "Create advanced machine learning algorithms such as regression and clustering",
        "Prepare and extract data using programming language",
    )
    assert scientists.examples[1] == "machine learning engineer"
    assert scientists.illustrative_examples == ("data scientist", "machine learning engineer")
    assert scientists.inclusions == ("artificial intelligence (AI) consultant",)
    assert scientists.exclusions == (
        "Software engineers and designers (See 21231 Software engineers and designers)",
    )
    assert scientists.related_codes == ("21231",)
    assert scientists.requirements[0].startswith("A master's or doctoral degree")


def test_missing_elements_default_to_empty(noc_files):
    developers = load_noc(*noc_files)["21232"]
    assert developers.inclusions == () and developers.related_codes == ()
    assert developers.additional_information == (
        "Progression to senior positions is possible with experience.",
    )


def test_structure_without_unit_groups_is_an_error(tmp_path, noc_files):
    empty = write_csv(
        tmp_path / "empty.csv", STRUCTURE_HEADER, [["1", "Broad Category", "2", "x", ""]]
    )
    with pytest.raises(ValueError, match="No unit groups"):
        load_noc(empty, noc_files[1])


def test_clean_collapses_whitespace():
    assert clean("  a  b\n c ") == "a b c"


def test_every_teer_category_has_a_label():
    assert sorted(TEER_LABELS) == [0, 1, 2, 3, 4, 5]


def test_download_fetches_both_files_once(tmp_path, monkeypatch):
    requested = []

    class Response:
        def __init__(self, url):
            self.url = url

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return f"data from {self.url}".encode()

    def fake_urlopen(request, timeout):
        requested.append(request.full_url)
        return Response(request.full_url)

    monkeypatch.setattr(noc.urllib.request, "urlopen", fake_urlopen)
    structure, elements = noc.download(tmp_path / "data")
    assert structure.name == noc.STRUCTURE_FILE and elements.name == noc.ELEMENTS_FILE
    assert structure.read_text().startswith("data from https://www.statcan.gc.ca/")
    assert len(requested) == 2

    noc.download(tmp_path / "data")  # already there: nothing fetched
    assert len(requested) == 2
    noc.download(tmp_path / "data", overwrite=True)
    assert len(requested) == 4
