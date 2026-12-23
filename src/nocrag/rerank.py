"""Rerank the first stage's occupations with a cross-encoder.

BM25 and the embedding model score a query and a passage separately, then
compare them; a cross-encoder reads the query and the passage together and
outputs one relevance score, which is usually more accurate and far slower.
So it only reorders the first stage's best few occupations (``depth``).

Each occupation is scored by its ``overview`` passage (title, definition and
example job titles): a job title is matched by an occupation's name and
examples, not its duties. By default only the passage in the query's language
is scored (French if ``benchmark.looks_french``, English otherwise, any
language if the occupation has no passage in it): a multilingual
cross-encoder's scores are not comparable across languages, so taking the best
of an English and a French passage rewards whichever language the model happens
to score higher. ``languages="all"`` scores every language and keeps the best.
Passages longer than the model's limit (512 tokens) are cut, so very long lists
of example titles are only partly read.

The reranked order is fused with the first stage's order by weighted
reciprocal rank fusion, as the hybrid fuses BM25 and embeddings: weight 1
keeps the reranker's order (the first stage only orders what lies beyond
``depth``), lower weights let the first stage count too. The weight is chosen
on a development sample, never on the benchmark that reports the result.

The reranker changes the order only: each occupation keeps the passage the
first stage chose to cite.

Scores are cached in memory and, given a folder, in a JSON file named after
the model and a hash of the passages, since a cross-encoder needs a GPU to
score a whole benchmark in minutes rather than hours.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

from nocrag.benchmark import looks_french
from nocrag.bm25 import OccupationHit
from nocrag.chunks import Chunk
from nocrag.retrievers import RRF_K, Searcher, reciprocal_rank_fusion

DEFAULT_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
#: First-stage occupations the reranker reorders.
DEFAULT_DEPTH = 20
#: Weight of the reranker's order in the fusion; the first stage gets the rest.
DEFAULT_RERANK_WEIGHT = 1.0
SECTION = "overview"
#: Which overview passages are scored: the query's language only, or every language.
LANGUAGE_MODES = ("match", "all")
DEFAULT_LANGUAGES = "match"


class PairScorer(Protocol):
    """Scores (query, passage) pairs; higher means more relevant."""

    name: str

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


class CrossEncoderScorer:
    """A sentence-transformers cross-encoder (install the ``embeddings`` extra)."""

    def __init__(
        self,
        model: str = DEFAULT_RERANKER,
        *,
        max_length: int = 512,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "Reranking needs sentence-transformers: pip install -e '.[embeddings]'"
            ) from exc
        self.name = model
        self.batch_size = batch_size
        self.model = CrossEncoder(model, max_length=max_length, device=device)

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        scores = self.model.predict(
            [list(pair) for pair in pairs], batch_size=self.batch_size, show_progress_bar=False
        )
        return [float(value) for value in scores]


def _fingerprint(chunks: Sequence[Chunk], model: str) -> str:
    digest = hashlib.sha256(model.encode("utf-8"))
    for chunk in chunks:
        digest.update(b"\0" + chunk.id.encode("utf-8") + b"\0" + chunk.text.encode("utf-8"))
    return digest.hexdigest()


class Reranker:
    """Scores occupations for a query by their best overview passage."""

    def __init__(
        self,
        scorer: PairScorer,
        chunks: Sequence[Chunk],
        *,
        cache_dir: Path | None = None,
        languages: str = DEFAULT_LANGUAGES,
    ) -> None:
        if languages not in LANGUAGE_MODES:
            raise ValueError(f"languages must be one of {LANGUAGE_MODES}")
        self.scorer = scorer
        self.languages = languages
        self.passages: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            if chunk.section == SECTION:
                self.passages.setdefault(chunk.code, []).append(chunk)
        overviews = [chunk for group in self.passages.values() for chunk in group]
        self.path: Path | None = None
        self._scores: dict[str, float] = {}
        if cache_dir is not None:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", scorer.name)
            name = f"{slug}-{_fingerprint(overviews, scorer.name)[:16]}.json"
            self.path = Path(cache_dir) / name
            if self.path.exists():
                self._scores = json.loads(self.path.read_text(encoding="utf-8"))

    @staticmethod
    def _key(query: str, chunk: Chunk) -> str:
        return f"{query}\t{chunk.id}"

    def scored_passages(self, query: str, code: str) -> list[Chunk]:
        """The overview passages of ``code`` that are scored for ``query``."""
        chunks = self.passages.get(code, [])
        if self.languages == "all":
            return chunks
        language = "fr" if looks_french(query) else "en"
        return [chunk for chunk in chunks if chunk.language == language] or chunks

    def prime(self, items: Iterable[tuple[str, Sequence[str]]]) -> int:
        """Score every (query, occupation codes) item not yet cached, in one batch.

        Returns the number of pairs scored; the cache file is rewritten if any were.
        """
        pending: dict[str, tuple[str, str]] = {}
        for query, codes in items:
            for code in codes:
                for chunk in self.scored_passages(query, code):
                    key = self._key(query, chunk)
                    if key not in self._scores and key not in pending:
                        pending[key] = (query, chunk.text)
        if not pending:
            return 0
        scores = self.scorer.score(list(pending.values()))
        if len(scores) != len(pending):
            raise ValueError(f"Got {len(scores)} scores for {len(pending)} pairs")
        self._scores.update(zip(pending, scores, strict=True))
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.path.with_suffix(".partial")
            partial.write_text(json.dumps(self._scores), encoding="utf-8")
            partial.replace(self.path)
        return len(pending)

    def rerank(self, query: str, hits: Sequence[OccupationHit]) -> list[OccupationHit]:
        """``hits`` reordered by the reranker; occupations without an overview go last."""
        self.prime([(query, [hit.code for hit in hits])])
        scored = []
        for position, hit in enumerate(hits):
            chunks = self.scored_passages(query, hit.code)
            best = max((self._scores[self._key(query, c)] for c in chunks), default=None)
            scored.append((best is None, -(best or 0.0), position, hit, best))
        scored.sort(key=lambda item: item[:3])
        return [
            OccupationHit(
                hit.code, hit.title, best if best is not None else float("-inf"), hit.best
            )
            for *_, hit, best in scored
        ]


def rerank_searcher(
    first_stage: Searcher,
    reranker: Reranker,
    *,
    depth: int = DEFAULT_DEPTH,
    weight: float = DEFAULT_RERANK_WEIGHT,
    rrf_k: int = RRF_K,
) -> Searcher:
    """The first stage's top ``depth`` occupations reranked, fused with its own order."""
    if depth < 1:
        raise ValueError("depth must be at least 1")
    if not 0 <= weight <= 1:
        raise ValueError("weight must be between 0 and 1")

    def search(query: str, k: int) -> list[OccupationHit]:
        candidates = first_stage(query, max(depth, k))
        reranked = reranker.rerank(query, candidates[:depth])
        fused = reciprocal_rank_fusion(
            [reranked, candidates], rrf_k=rrf_k, weights=(weight, 1 - weight)
        )
        return fused[:k]

    return search


def prime_reranker(
    reranker: Reranker, first_stage: Searcher, queries: Sequence[str], *, depth: int = DEFAULT_DEPTH
) -> int:
    """Score the reranker on every query's first-stage candidates in one batch."""
    items = [
        (query, [hit.code for hit in first_stage(query, depth)]) for query in dict.fromkeys(queries)
    ]
    return reranker.prime(items)
