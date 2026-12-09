from pathlib import Path

import pytest

from nocrag.bm25 import OccupationHit
from nocrag.chunks import Chunk
from nocrag.questions import Question, context_recall, read_questions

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
