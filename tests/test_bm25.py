import math

import pytest

from nocrag.bm25 import BM25Index, Hit, rank_occupations, stem, tokenize
from nocrag.chunks import Chunk, build_chunks
from nocrag.noc import load_noc


def chunk(code, text, section="overview"):
    return Chunk(code, f"Occupation {code}", section, text)


def test_tokenize_lowercases_drops_stopwords_and_strips_plurals():
    assert tokenize("The Data Scientists and their Algorithms") == [
        "data",
        "scientist",
        "algorithm",
    ]
    assert [stem(t) for t in ("companies", "business", "analysis", "status", "bus")] == [
        "company",
        "business",
        "analysis",
        "status",
        "bus",
    ]


def test_score_matches_the_bm25_formula():
    index = BM25Index([chunk("1", "nurse nurse care"), chunk("2", "care home"), chunk("3", "x y")])
    (hit,) = index.search("nurse")
    n, df, k1, b = 3, 1, 1.5, 0.75
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    norm = 1 - b + b * 3 / ((3 + 2 + 2) / 3)
    assert hit.chunk.code == "1"
    assert hit.score == pytest.approx(idf * 2 * (k1 + 1) / (2 + k1 * norm))


def test_rarer_terms_weigh_more_and_unmatched_passages_are_dropped():
    index = BM25Index(
        [
            chunk("1", "data analyst reports"),
            chunk("2", "data engineer pipelines"),
            chunk("3", "chef"),
        ]
    )
    hits = index.search("data engineer")
    assert [hit.chunk.code for hit in hits] == ["2", "1"]
    assert index.search("astronaut") == []
    assert len(index.search("data", k=1)) == 1


def test_noc_queries_find_the_right_occupation(noc_files):
    index = BM25Index(build_chunks(load_noc(*noc_files).values()))
    top = rank_occupations(index.search("machine learning engineer"), k=1)[0]
    assert (top.code, top.best.section) == ("21211", "overview")
    assert rank_occupations(index.search("kitchen helper"))[0].code == "65201"
    assert rank_occupations(index.search("test software code"))[0].best.id == "21232:duties:en"


def test_rank_occupations_keeps_each_occupation_once_with_its_best_passage():
    a1, a2, b1 = chunk("a", "x"), chunk("a", "y", "duties"), chunk("b", "z")
    ranked = rank_occupations([Hit(a1, 1.0), Hit(b1, 2.0), Hit(a2, 3.0)])
    assert [(r.code, r.score, r.best.section) for r in ranked] == [
        ("a", 3.0, "duties"),
        ("b", 2.0, "overview"),
    ]
    assert len(rank_occupations([Hit(a1, 1.0), Hit(b1, 2.0)], k=1)) == 1


def test_empty_index_is_an_error():
    with pytest.raises(ValueError, match="empty"):
        BM25Index([])


def test_tokenize_removes_accents_and_french_stopwords():
    assert tokenize("Analyste financière à Montréal") == ["analyste", "financiere", "montreal"]
    assert tokenize("Programmeur/programmeuse d'applications") == [
        "programmeur",
        "programmeuse",
        "application",
    ]
    assert tokenize("Mettre en œuvre des outils") == ["mettre", "oeuvre", "outil"]


def test_accented_and_plain_spellings_find_the_same_passage():
    index = BM25Index([chunk("1", "ingénieur en données"), chunk("2", "cuisinier")])
    assert index.search("ingenieur donnees")[0].chunk.code == "1"
    assert index.search("Ingénieur")[0].chunk.code == "1"
