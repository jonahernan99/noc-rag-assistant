"""Okapi BM25 keyword retrieval over NOC passages.

BM25 is the baseline every other retriever in this project is compared with:
it needs no model, is fast, and is strong on job titles, which are mostly
exact terms. Scores follow the usual formula with ``k1 = 1.5`` and ``b = 0.75``
and the non-negative IDF ``ln(1 + (N - df + 0.5) / (df + 0.5))``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from nocrag.chunks import Chunk

ENGLISH_STOPWORDS = frozenset(
    [
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "has",
        "have", "how", "i", "in", "is", "it", "its", "may", "of", "on", "or", "such", "that",
        "the", "their", "them", "they", "this", "to", "usually", "what", "which", "who", "will",
        "with", "work", "works",
    ]
)  # fmt: skip

#: Accent-free, as tokens are compared after accents are removed. The single
#: letters are elisions such as d' and l'.
FRENCH_STOPWORDS = frozenset(
    [
        "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle", "en", "est", "et",
        "il", "la", "le", "les", "leur", "leurs", "lui", "mais", "ne", "nos", "notre", "nous",
        "ou", "par", "pas", "pour", "qu", "que", "qui", "sa", "se", "ses", "son", "sont", "sur",
        "un", "une", "vos", "votre", "vous", "c", "d", "j", "l", "m", "n", "s", "t",
    ]
)  # fmt: skip

STOPWORDS = ENGLISH_STOPWORDS | FRENCH_STOPWORDS


def fold(text: str) -> str:
    """Lowercase and remove accents, so "financière" and "financiere" match."""
    decomposed = unicodedata.normalize("NFKD", text.lower().replace("œ", "oe").replace("æ", "ae"))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def stem(token: str) -> str:
    """Light plural stripping, applied identically to passages and queries."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Accent-free alphanumeric terms without English or French stopwords, lightly stemmed."""
    return [stem(t) for t in re.findall(r"[a-z0-9]+", fold(text)) if t not in STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class BM25Index:
    """An inverted index over passages, searched with BM25."""

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty list of passages")
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.lengths = []
        for index, chunk in enumerate(self.chunks):
            counts = Counter(tokenize(chunk.text))
            self.lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                self.postings.setdefault(term, []).append((index, frequency))
        self.average_length = sum(self.lengths) / len(self.lengths)

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """The ``k`` best passages for ``query``; passages sharing no term are not returned."""
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for index, frequency in self.postings.get(term, ()):
                norm = 1 - self.b + self.b * self.lengths[index] / self.average_length
                gain = frequency * (self.k1 + 1) / (frequency + self.k1 * norm)
                scores[index] = scores.get(index, 0.0) + idf * gain
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [Hit(self.chunks[index], score) for index, score in ranked]


@dataclass(frozen=True)
class OccupationHit:
    code: str
    title: str
    score: float
    best: Chunk
    """The occupation's highest-scoring passage, the one to cite."""


def rank_occupations(hits: Sequence[Hit], k: int = 5) -> list[OccupationHit]:
    """Collapse passage hits to occupations, each scored by its best passage."""
    best: dict[str, Hit] = {}
    for hit in hits:
        if hit.chunk.code not in best or hit.score > best[hit.chunk.code].score:
            best[hit.chunk.code] = hit
    ranked = sorted(best.values(), key=lambda hit: (-hit.score, hit.chunk.code))[:k]
    return [OccupationHit(h.chunk.code, h.chunk.title, h.score, h.chunk) for h in ranked]
