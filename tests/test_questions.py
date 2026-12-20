from pathlib import Path

import pytest

from nocrag.bm25 import Hit, OccupationHit
from nocrag.chunks import Chunk
from nocrag.questions import (
    Question,
    answers,
    compare_contexts,
    context_recall,
    read_questions,
)

HEADER = "question,code,section,language\n"


def test_read_questions(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text(HEADER + "What do cooks do?,63200,duties,en\n", encoding="utf-8")
    assert read_questions(path) == [Question("What do cooks do?", "63200", "duties", "en")]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("Cooks?,6320,duties,en", "five digits"),
        ("Cooks?,63200,salary,en", "unknown section"),
        ("Cooks?,63200,duties,de", "en or fr"),
    ],
)
def test_read_questions_rejects_bad_rows(tmp_path, row, message):
    path = tmp_path / "q.csv"
    path.write_text(HEADER + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_questions(path)


def test_the_published_questions_are_valid():
    questions = read_questions(Path(__file__).parents[1] / "benchmarks" / "questions.csv")
    assert len(questions) == 30
    assert len({question.text for question in questions}) == 30
    assert {question.language for question in questions} == {"en", "fr"}


def _hit(code):
    return OccupationHit(code, code, 1.0, Chunk(code, code, "overview", "text"))


def test_context_recall_counts_questions_whose_occupation_is_in_the_top_k():
    rankings = {"cooks?": ["62200", "63200"], "chefs?": ["11111", "22222"]}

    def search(query, k):
        return [_hit(code) for code in rankings[query][:k]]

    questions = [
        Question("cooks?", "63200", "duties", "en"),
        Question("chefs?", "62200", "duties", "en"),
    ]
    at_1 = context_recall(questions, search, 1)
    assert (at_1.found, at_1.questions, at_1.recall) == (0, 2, 0.0)
    at_2 = context_recall(questions, search, 2)
    assert at_2.recall == 0.5
    (miss,) = at_2.misses
    assert (miss.question, miss.code, miss.retrieved) == ("chefs?", "62200", ("11111", "22222"))


def test_contexts_are_scored_by_whether_the_answering_passage_is_sent():
    # Two occupations with three passages each. Passage ranking puts the overviews first,
    # as BM25 does when a question names the occupation; the answer is in the duties.
    chunks = [
        Chunk(code, code, section, f"{code} {section} " + "x" * size)
        for code in ("63200", "62200")
        for section, size in (("overview", 10), ("duties", 20), ("requirements", 30))
    ]
    by_id = {chunk.id: chunk for chunk in chunks}

    class Index:
        def search(self, query, k=10):
            order = ["63200:overview:en", "62200:overview:en", "63200:duties:en"]
            return [Hit(by_id[i], 1.0) for i in order][:k]

    def search(query, k):
        return [OccupationHit(c, c, 1.0, by_id[f"{c}:overview:en"]) for c in ("63200", "62200")][:k]

    question = Question("What do cooks do?", "63200", "duties", "en")
    options = compare_contexts([question], search, Index(), chunks, k=1)
    assert [(o.name, o.answered) for o in options] == [
        ("best passage of each of the top 1 occupations", 0),
        ("top 1 passages", 0),
        ("top 3 passages", 1),
        ("every passage of the top 1 occupations (sent by ask)", 1),
    ]
    whole = options[-1]
    assert whole.mean_characters == sum(len(c.text) for c in chunks if c.code == "63200")
    with pytest.raises(ValueError, match="k"):
        compare_contexts([question], search, Index(), chunks, k=0)


def test_the_answering_passage_may_be_in_either_language():
    question = Question("Que fait un cuisinier?", "63200", "duties", "fr")
    assert answers(question, Chunk("63200", "Cuisiniers", "duties", "...", "fr"))
    assert answers(question, Chunk("63200", "Cooks", "duties", "...", "en"))
    assert not answers(question, Chunk("63200", "Cooks", "overview", "...", "en"))
    assert not answers(question, Chunk("62200", "Chefs", "duties", "...", "en"))
