from nocrag.bm25 import BM25Index
from nocrag.chunks import build_chunks
from nocrag.cli import load_occupations
from nocrag.dense import DenseIndex
from nocrag.titles import SECTION, title_entries, title_searcher


def entries_and_passages(data_dir):
    by_language = load_occupations(data_dir, ["en", "fr"])
    occupations = [o for language in by_language.values() for o in language.values()]
    return title_entries(occupations), build_chunks(occupations)


def test_each_distinct_title_is_one_entry_led_by_the_occupation_title(data_dir):
    entries, _ = entries_and_passages(data_dir)
    data_en = [e.text for e in entries if e.code == "21211" and e.language == "en"]
    # "data scientist" is listed twice in the file (illustrative and all examples).
    assert data_en == [
        "Data scientists",
        "data scientist",
        "machine learning engineer",
        "artificial intelligence (AI) consultant",
    ]
    assert {e.section for e in entries} == {SECTION}
    assert {e.language for e in entries} == {"en", "fr"}


def test_an_occupation_is_ranked_by_its_best_title_and_cites_its_overview(data_dir):
    entries, passages = entries_and_passages(data_dir)
    search = title_searcher(BM25Index(entries), passages)
    hits = search("machine learning engineer", 2)
    assert hits[0].code == "21211"
    assert hits[0].best.section == "overview"
    assert hits[0].best.language == "en"


def test_a_french_title_cites_the_french_overview(data_dir):
    entries, passages = entries_and_passages(data_dir)
    search = title_searcher(BM25Index(entries), passages)
    (hit,) = search("programmeur d'applications", 1)
    assert hit.code == "21232"
    assert (hit.best.section, hit.best.language) == ("overview", "fr")


def test_an_occupation_without_an_overview_in_that_language_falls_back(data_dir):
    entries, passages = entries_and_passages(data_dir)
    english_only = [p for p in passages if p.language == "en"]
    search = title_searcher(BM25Index(entries), english_only)
    (hit,) = search("programmeur d'applications", 1)
    assert (hit.best.section, hit.best.language) == ("overview", "en")


def test_dense_titles_match_meaning(data_dir, word_encoder):
    entries, passages = entries_and_passages(data_dir)
    search = title_searcher(DenseIndex(entries, word_encoder), passages)
    assert search("data scientist", 1)[0].code == "21211"
