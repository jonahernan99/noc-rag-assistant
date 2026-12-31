"""Checks on the committed benchmark files: sizes, labels and that their titles do not overlap."""

from pathlib import Path

import pytest

from nocrag.benchmark import TECH_CODES, normalize_title, read_cases

BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"

SIZES = {
    "jobbank_titles.csv": 2000,
    "jobbank_tech_titles.csv": 500,
    "jobbank_titles_dev.csv": 1000,
    "jobbank_tech_titles_dev.csv": 300,
    "jobbank_titles_2026_11.csv": 1000,
    "jobbank_tech_titles_2026_11.csv": 300,
}
TEST = ("jobbank_titles.csv", "jobbank_tech_titles.csv")
DEV = ("jobbank_titles_dev.csv", "jobbank_tech_titles_dev.csv")
CONFIRMATION = ("jobbank_titles_2026_11.csv", "jobbank_tech_titles_2026_11.csv")


def titles(*names: str) -> set[str]:
    return {case.title for name in names for case in read_cases(BENCHMARKS / name)}


def test_every_benchmark_file_is_listed():
    assert {path.name for path in BENCHMARKS.glob("jobbank*.csv")} == set(SIZES)


@pytest.mark.parametrize("name", sorted(SIZES))
def test_cases_are_distinct_normalized_and_labelled(name):
    cases = read_cases(BENCHMARKS / name)
    assert len(cases) == SIZES[name]
    assert len({case.title for case in cases}) == len(cases)
    assert [case.title for case in cases] == sorted(case.title for case in cases)
    for case in cases:
        assert case.title == normalize_title(case.title)
        assert len(case.code) == 5 and case.code.isdigit()
        assert case.postings >= 1 and 0 < case.agreement <= 1
    if "tech" in name:
        assert {case.code for case in cases} <= TECH_CODES


def test_development_sets_share_no_title_with_the_test_sets():
    assert not titles(*DEV) & titles(*TEST)


def test_confirmation_sets_share_no_title_with_any_earlier_file():
    assert not titles(*CONFIRMATION) & titles(*TEST, *DEV)
