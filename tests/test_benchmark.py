from collections import Counter

from nocrag.benchmark import (
    TECH_CODES,
    Case,
    build_cases,
    normalize_title,
    read_cases,
    read_jobbank,
    write_cases,
)
from nocrag.noc import load_noc

JOBBANK_HEADER = ["Job Title", "Original Job Title", "NOC21 Code", "Province/Territory"]


def write_month(path, rows):
    lines = ["\t".join(JOBBANK_HEADER)] + ["\t".join(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-16")
    return path


def test_normalize_title_unescapes_twice_escaped_entities():
    assert normalize_title("Consultant &amp;ndash; Organisational  Development") == (
        "consultant – organisational development"
    )
    assert normalize_title("  NA ") == ""
    assert normalize_title("Data Scientist (Full-Time)") == "data scientist (full-time)"


def test_read_jobbank_counts_employer_titles_and_skips_blanks(tmp_path):
    month = write_month(
        tmp_path / "2026-10.csv",
        [
            ["data scientist", "ML Engineer", "21211", "Ontario"],
            ["data scientist", "ml engineer", "21211", "Quebec"],
            ["cook", "NA", "63200", "Ontario"],
            ["cook", "Line Cook", "", "Ontario"],
        ],
    )
    assert read_jobbank([month]) == Counter({("ml engineer", "21211"): 2})


def test_cases_use_the_majority_code_and_measure_agreement(noc_files):
    occupations = load_noc(*noc_files)
    counts = {
        ("ml engineer", "21211"): 3,
        ("ml engineer", "21232"): 1,
        ("web programmer", "21232"): 2,
        ("tie", "21232"): 1,
        ("tie", "21211"): 1,
        ("unknown occupation", "99999"): 5,
    }
    cases = build_cases(counts, occupations, sample=None)
    assert cases == [
        Case("ml engineer", "21211", 4, 0.75, False),
        Case("tie", "21211", 2, 0.5, False),
        Case("web programmer", "21232", 2, 1.0, True),
    ]


def test_cases_can_be_limited_to_some_codes(noc_files):
    occupations = load_noc(*noc_files)
    counts = {("ml engineer", "21211"): 1, ("kitchen helper", "65201"): 1}
    cases = build_cases(counts, occupations, sample=None, codes=TECH_CODES)
    assert [case.title for case in cases] == ["ml engineer"]


def test_sampling_is_reproducible_and_sorted(noc_files):
    occupations = load_noc(*noc_files)
    counts = {(f"title {i:02d}", "21211"): 1 for i in range(30)}
    first = build_cases(counts, occupations, sample=10, seed=3)
    assert first == build_cases(counts, occupations, sample=10, seed=3)
    assert first != build_cases(counts, occupations, sample=10, seed=4)
    assert [case.title for case in first] == sorted(case.title for case in first)
    assert len(build_cases(counts, occupations, sample=100)) == 30


def test_excluded_titles_are_dropped_before_sampling(noc_files):
    occupations = load_noc(*noc_files)
    counts = {(f"title {i:02d}", "21211"): 1 for i in range(30)}
    test_set = build_cases(counts, occupations, sample=10, seed=0)
    dev_set = build_cases(
        counts, occupations, sample=10, seed=1, exclude=[case.title.upper() for case in test_set]
    )
    assert len(dev_set) == 10
    assert not {case.title for case in dev_set} & {case.title for case in test_set}
    rest = build_cases(counts, occupations, sample=None, exclude=[c.title for c in test_set])
    assert len(rest) == 20


def test_cases_round_trip_through_csv(tmp_path):
    cases = [Case("ml engineer", "21211", 4, 0.75, False), Case("cook", "63200", 1, 1.0, True)]
    path = tmp_path / "bench" / "cases.csv"
    write_cases(cases, path)
    assert read_cases(path) == cases
    assert path.read_text(encoding="utf-8").splitlines()[0] == (
        "title,code,postings,agreement,in_noc_examples"
    )


def test_tech_codes_are_fifteen_unit_groups():
    assert len(TECH_CODES) == 15 and all(len(code) == 5 for code in TECH_CODES)


def test_looks_french_flags_accents_and_french_words():
    from nocrag.benchmark import looks_french

    assert looks_french("analyste financière")
    assert looks_french("commis aux comptes")
    assert looks_french("ouvrier de maintenance")
    assert not looks_french("senior data engineer")
    assert not looks_french("lead developer, payments")  # "le" only as a whole word


def test_easy_cases_can_use_examples_from_both_languages(noc_files):
    occupations = load_noc(*noc_files)
    counts = {("scientifique de données", "21211"): 1}
    (default,) = build_cases(counts, occupations, sample=None)
    (bilingual,) = build_cases(
        counts, occupations, sample=None, examples=["Scientifique de données "]
    )
    assert (default.in_noc_examples, bilingual.in_noc_examples) == (False, True)
