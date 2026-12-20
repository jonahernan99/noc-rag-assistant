"""Questions with the occupation and section that answer them.

A cited answer can only be right if the passage that answers the question
reaches Claude. ``nocrag ask`` sends every passage of the top ``k``
occupations, so the passage is in the context exactly when the question's
occupation is among them: *context recall at k* is the share of questions
for which it is. It is measured here without calling the API, and the same
questions are meant for judging the answers themselves later.

``compare_contexts`` asks whether a smaller context would do: each
question's *answering passage* is the named section of its occupation, and
each option is scored by how often that passage is sent and how many
characters it sends. Ranking passages directly favours an occupation's
overview, which repeats its job titles, while the answer is usually in its
duties or requirements; that is why ``ask`` sends whole occupations.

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

from nocrag.answer import context_passages
from nocrag.chunks import SECTIONS, Chunk
from nocrag.retrievers import PassageIndex, Searcher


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


@dataclass(frozen=True)
class ContextOption:
    """One way of choosing the passages sent with a question."""

    name: str
    questions: int
    answered: int
    """Questions whose answering passage is among those sent."""
    mean_characters: float
    """Average length of what is sent, a proxy for its tokens."""


def answers(question: Question, chunk: Chunk) -> bool:
    """Whether ``chunk`` is the question's answering passage, in either language."""
    return chunk.code == question.code and chunk.section == question.section


def compare_contexts(
    questions: Sequence[Question],
    search: Searcher,
    index: PassageIndex,
    chunks: Sequence[Chunk],
    k: int,
) -> list[ContextOption]:
    """Score four contexts of increasing size per question.

    - the best passage of each of the top ``k`` occupations (the cited one);
    - the top ``k`` and top ``3 * k`` passages ranked on their own, the latter
      as many passages as whole occupations give;
    - every passage of the top ``k`` occupations, what ``ask`` sends.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    options: dict[str, list[list[Chunk]]] = {
        f"best passage of each of the top {k} occupations": [],
        f"top {k} passages": [],
        f"top {3 * k} passages": [],
        f"every passage of the top {k} occupations (sent by ask)": [],
    }
    lists = list(options.values())
    for question in questions:
        ranked = search(question.text, k)
        passages = [hit.chunk for hit in index.search(question.text, k=3 * k)]
        lists[0].append([hit.best for hit in ranked])
        lists[1].append(passages[:k])
        lists[2].append(passages)
        lists[3].append(context_passages(ranked, chunks))
    return [
        ContextOption(
            name,
            len(questions),
            sum(
                any(answers(q, chunk) for chunk in sent)
                for q, sent in zip(questions, contexts, strict=True)
            ),
            sum(sum(len(chunk.text) for chunk in sent) for sent in contexts)
            / max(len(questions), 1),
        )
        for name, contexts in options.items()
    ]
