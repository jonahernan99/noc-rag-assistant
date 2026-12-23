from __future__ import annotations

import json

import pytest

from nocrag.bm25 import OccupationHit
from nocrag.chunks import Chunk
from nocrag.rerank import Reranker, prime_reranker, rerank_searcher


class OverlapScorer:
    """Scores a pair by the words the query and the passage share; records every call."""

    name = "test/overlap"

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def score(self, pairs):
        self.calls.append(list(pairs))
        return [float(len(set(q.lower().split()) & set(p.lower().split()))) for q, p in pairs]


CHUNKS = [
    Chunk("111", "Cooks", "overview", "Cooks. Prepare meals. Example job titles: line cook"),
    Chunk("111", "Cooks", "duties", "Cook data pipelines for the kitchen"),
    Chunk("111", "Cuisiniers", "overview", "Cuisiniers. Exemples: cuisinier", "fr"),
    Chunk(
        "222", "Data scientists", "overview", "Data scientists. Example job titles: data analyst"
    ),
    Chunk("222", "Data scientists", "duties", "Build models on data"),
    Chunk("333", "Bakers", "overview", "Bakers. Example job titles: baker, pastry cook"),
]
BY_CODE = {chunk.code: chunk for chunk in CHUNKS if chunk.section == "duties"}


def hit(code: str, score: float) -> OccupationHit:
    chunk = BY_CODE.get(code) or next(c for c in CHUNKS if c.code == code)
    return OccupationHit(code, chunk.title, score, chunk)


def first_stage(order: list[str]):
    """A searcher that always returns ``order``, whatever the query."""

    def search(query: str, k: int) -> list[OccupationHit]:
        return [hit(code, 1.0 / (rank + 1)) for rank, code in enumerate(order)][:k]

    return search


def test_rerank_orders_occupations_by_their_best_overview_passage():
    reranker = Reranker(OverlapScorer(), CHUNKS)
    hits = [hit("111", 3), hit("333", 2), hit("222", 1)]
    ranked = reranker.rerank("data analyst", hits)
    assert [h.code for h in ranked] == ["222", "111", "333"]
    # Duties are not scored: "data" appears in the cooks' duties but not their overviews.
    assert ranked[0].score == 2.0 and ranked[1].score == 0.0


def test_only_the_passage_in_the_querys_language_is_scored_by_default():
    scorer = OverlapScorer()
    reranker = Reranker(scorer, CHUNKS)
    # "de" marks a French title: the French overview of the cooks is scored.
    ranked = reranker.rerank("cuisinier de ligne", [hit("333", 2), hit("111", 1)])
    assert [h.code for h in ranked] == ["111", "333"]
    # An English title scores the English overviews only.
    english = reranker.rerank("cuisinier", [hit("333", 2), hit("111", 1)])
    assert [h.code for h in english] == ["333", "111"]  # a tie at 0 keeps the order
    scored = [passage for call in scorer.calls for _, passage in call]
    assert "Cuisiniers. Exemples: cuisinier" not in scored[-2:]


def test_occupations_without_a_passage_in_the_querys_language_use_any_language():
    english_only = [c for c in CHUNKS if c.language == "en"]
    reranker = Reranker(OverlapScorer(), english_only)
    assert [c.language for c in reranker.scored_passages("cuisinier de ligne", "111")] == ["en"]


def test_all_languages_can_be_scored_and_the_best_one_counts():
    reranker = Reranker(OverlapScorer(), CHUNKS, languages="all")
    ranked = reranker.rerank("cuisinier", [hit("333", 2), hit("111", 1)])
    assert [h.code for h in ranked] == ["111", "333"]
    with pytest.raises(ValueError):
        Reranker(OverlapScorer(), CHUNKS, languages="fr")


def test_reranking_keeps_the_passage_the_first_stage_chose_to_cite():
    reranker = Reranker(OverlapScorer(), CHUNKS)
    ranked = reranker.rerank("data analyst", [hit("222", 1)])
    assert ranked[0].best.section == "duties"


def test_ties_and_occupations_without_an_overview_keep_the_first_stage_order():
    chunks = [c for c in CHUNKS if c.code != "333" or c.section != "overview"]
    reranker = Reranker(OverlapScorer(), chunks)
    ranked = reranker.rerank("unrelated words", [hit("333", 3), hit("222", 2), hit("111", 1)])
    assert [h.code for h in ranked] == ["222", "111", "333"]


def test_weight_one_keeps_the_rerankers_order_and_weight_zero_the_first_stages():
    reranker = Reranker(OverlapScorer(), CHUNKS)
    order = ["111", "333", "222"]
    reranked = rerank_searcher(first_stage(order), reranker, depth=3, weight=1.0)
    assert [h.code for h in reranked("data analyst", 3)] == ["222", "111", "333"]
    unchanged = rerank_searcher(first_stage(order), reranker, depth=3, weight=0.0)
    assert [h.code for h in unchanged("data analyst", 3)] == order


def test_only_the_top_depth_occupations_are_reranked():
    scorer = OverlapScorer()
    reranker = Reranker(scorer, CHUNKS)
    search = rerank_searcher(first_stage(["111", "333", "222"]), reranker, depth=2)
    # "222" matches best but lies beyond the depth, so it stays last.
    assert [h.code for h in search("data analyst pastry", 3)] == ["333", "111", "222"]
    assert {pair[1].split(".")[0] for call in scorer.calls for pair in call} == {"Cooks", "Bakers"}


def test_scores_are_cached_and_primed_in_one_batch(tmp_path):
    scorer = OverlapScorer()
    reranker = Reranker(scorer, CHUNKS, cache_dir=tmp_path)
    search = first_stage(["111", "222", "333"])
    # Two English queries, three English overviews each.
    assert prime_reranker(reranker, search, ["data analyst", "baker", "baker"], depth=3) == 6
    assert len(scorer.calls) == 1
    rerank_searcher(search, reranker, depth=3)("baker", 3)
    assert len(scorer.calls) == 1  # nothing left to score

    # A new reranker over the same passages and model reads the scores from disk.
    files = list(tmp_path.glob("test_overlap-*.json"))
    assert len(files) == 1 and len(json.loads(files[0].read_text(encoding="utf-8"))) == 6
    fresh = OverlapScorer()
    again = Reranker(fresh, CHUNKS, cache_dir=tmp_path)
    assert prime_reranker(again, search, ["data analyst"], depth=3) == 0
    assert fresh.calls == []


def test_changed_passages_do_not_reuse_the_cache(tmp_path):
    Reranker(OverlapScorer(), CHUNKS, cache_dir=tmp_path).prime([("baker", ["333"])])
    changed = [*CHUNKS[:-1], Chunk("333", "Bakers", "overview", "Bakers and pastry chefs")]
    scorer = OverlapScorer()
    assert Reranker(scorer, changed, cache_dir=tmp_path).prime([("baker", ["333"])]) == 1


@pytest.mark.parametrize("settings", [{"depth": 0}, {"weight": 1.5}, {"weight": -0.1}])
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        rerank_searcher(first_stage(["111"]), Reranker(OverlapScorer(), CHUNKS), **settings)
