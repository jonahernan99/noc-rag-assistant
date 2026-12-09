"""Questions with the occupation and section that answer them.

A cited answer can only be right if the passage that answers the question
reaches Claude. ``nocrag ask`` sends every passage of the top ``k``
occupations, so the passage is in the context exactly when the question's
occupation is among them: *context recall at k* is the share of questions
for which it is. It is measured here without calling the API, and the same
questions are meant for judging the answers themselves later.

The set in ``benchmarks/questions.csv`` was written by hand: each question is
answered by the named section of one unit group, checked against the NOC
text. Questions avoid occupations the NOC splits ambiguously (a "social
worker" is 41300, a "community service worker" 42201), so a miss means the
retriever ranked the wrong occupation, not that the label is debatable.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nocrag.chunks import SECTIONS
from nocrag.retrievers import Searcher


@dataclass(frozen=True)
class Question:
    text: str
    code: str
    section: str
    language: str


@dataclass(frozen=True)
class Miss:
    question: str
    code: str
    retrieved: tuple[str, ...]


@dataclass(frozen=True)
class ContextRecall:
    k: int
    questions: int
    found: int
    misses: tuple[Miss, ...]

    @property
    def recall(self) -> float:
        return self.found / self.questions if self.questions else 0.0


def read_questions(path: str | Path) -> list[Question]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        questions = [
            Question(row["question"], row["code"], row["section"], row["language"])
            for row in csv.DictReader(handle)
        ]
    for line, question in enumerate(questions, start=2):
        if not (len(question.code) == 5 and question.code.isdigit()):
            raise ValueError(f"{path}:{line}: code must be five digits, got {question.code!r}")
        if question.section not in SECTIONS:
            raise ValueError(f"{path}:{line}: unknown section {question.section!r}")
        if question.language not in ("en", "fr"):
            raise ValueError(f"{path}:{line}: language must be en or fr")
    return questions


def context_recall(questions: Sequence[Question], search: Searcher, k: int) -> ContextRecall:
    """How many questions have their occupation among the ``k`` that Claude would read."""
    misses = []
    for question in questions:
        retrieved = tuple(hit.code for hit in search(question.text, k))
        if question.code not in retrieved:
            misses.append(Miss(question.text, question.code, retrieved))
    return ContextRecall(k, len(questions), len(questions) - len(misses), tuple(misses))
