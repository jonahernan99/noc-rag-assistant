"""Dense retrieval: passages and queries compared as sentence embeddings.

BM25 only matches shared words, so "kitchen staff" never reaches "kitchen
helpers" unless both words appear. An embedding model maps texts with similar
meaning to nearby vectors, across wording and, for a multilingual model,
across English and French. Passages are encoded once; a query is encoded and
compared with every passage by cosine similarity (a dot product of unit
vectors), which is fast enough for the NOC's few thousand passages without an
approximate index. Passage embeddings can be cached on disk, keyed by the
model and a hash of the passages.

The encoder is pluggable (``Encoder``), so tests use a small deterministic
one and the model can be swapped and compared on the benchmark. The default,
``E5Encoder``, runs ``intfloat/multilingual-e5-small`` through
sentence-transformers (install the ``embeddings`` extra).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from nocrag.bm25 import Hit
from nocrag.chunks import Chunk

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class Encoder(Protocol):
    """Turns texts into one embedding per row; queries and passages may be encoded differently."""

    name: str

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...


class E5Encoder:
    """A multilingual E5 model through sentence-transformers.

    E5 models were trained with ``"query: "`` and ``"passage: "`` prefixes and
    expect them at search time too; leaving them out lowers retrieval quality.
    """

    def __init__(
        self, model: str = DEFAULT_MODEL, *, batch_size: int = 64, device: str | None = None
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Dense retrieval needs sentence-transformers: pip install -e '.[embeddings]'"
            ) from exc
        self.name = model
        self.batch_size = batch_size
        self.model = SentenceTransformer(model, device=device)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([f"query: {text}" for text in texts])

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([f"passage: {text}" for text in texts])


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length (zero rows stay zero), as float32."""
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D array of embeddings, got shape {array.shape}")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.where(norms == 0, 1, norms)


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` highest scores, best first; ties go to the lower index."""
    k = min(k, scores.shape[0])
    if k <= 0:
        return np.empty(0, dtype=int)
    candidates = np.argpartition(-scores, k - 1)[:k]
    return candidates[np.lexsort((candidates, -scores[candidates]))]


def fingerprint(chunks: Sequence[Chunk], model: str) -> str:
    """A hash of the model name and every passage's id and text.

    Any change to the passages (a new NOC version, a different split) or to the
    model gives a different fingerprint, so a stale cache is never reused.
    """
    digest = hashlib.sha256(model.encode("utf-8"))
    for chunk in chunks:
        digest.update(b"\0" + chunk.id.encode("utf-8") + b"\0" + chunk.text.encode("utf-8"))
    return digest.hexdigest()


def cached_embeddings(chunks: Sequence[Chunk], encoder: Encoder, cache_dir: Path) -> np.ndarray:
    """Passage embeddings from ``cache_dir``, encoding and saving them on a miss."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", encoder.name)
    path = Path(cache_dir) / f"{slug}-{fingerprint(chunks, encoder.name)[:16]}.npy"
    if path.exists():
        embeddings = np.load(path)
        if embeddings.shape[0] == len(chunks):
            return embeddings
    embeddings = normalize(encoder.encode_passages([chunk.text for chunk in chunks]))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("wb") as handle:
        np.save(handle, embeddings)
    partial.replace(path)
    return embeddings


class DenseIndex:
    """Passage embeddings searched by cosine similarity."""

    @classmethod
    def build(
        cls, chunks: Sequence[Chunk], encoder: Encoder, *, cache_dir: Path | None = None
    ) -> DenseIndex:
        """An index over ``chunks``, reusing embeddings cached in ``cache_dir`` if given."""
        if cache_dir is None or not chunks:
            return cls(chunks, encoder)
        return cls(chunks, encoder, embeddings=cached_embeddings(chunks, encoder, cache_dir))

    def __init__(
        self,
        chunks: Sequence[Chunk],
        encoder: Encoder,
        *,
        embeddings: np.ndarray | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty list of passages")
        self.chunks = list(chunks)
        self.encoder = encoder
        if embeddings is None:
            embeddings = encoder.encode_passages([chunk.text for chunk in self.chunks])
        self.embeddings = normalize(embeddings)
        if self.embeddings.shape[0] != len(self.chunks):
            raise ValueError(
                f"Got {self.embeddings.shape[0]} embeddings for {len(self.chunks)} passages"
            )
        self._queries: dict[str, np.ndarray] = {}

    def precompute_queries(self, queries: Sequence[str]) -> None:
        """Encode queries in batches ahead of time, so later searches for them skip the model.

        Used by evaluation, where every query is known in advance: one batch is
        about ten times faster on a CPU than encoding the queries one by one.
        """
        new = [query for query in dict.fromkeys(queries) if query not in self._queries]
        if new:
            vectors = normalize(self.encoder.encode_queries(new))
            self._queries.update(zip(new, vectors, strict=True))

    def _query_vectors(self, queries: Sequence[str]) -> np.ndarray:
        missing = [query for query in dict.fromkeys(queries) if query not in self._queries]
        fresh = {}
        if missing:
            fresh = dict(zip(missing, normalize(self.encoder.encode_queries(missing)), strict=True))
        return np.stack([self._queries[q] if q in self._queries else fresh[q] for q in queries])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """The ``k`` passages most similar to ``query``, best first."""
        return self.search_many([query], k)[0]

    def search_many(self, queries: Sequence[str], k: int = 10) -> list[list[Hit]]:
        """``search`` for several queries, encoded in one batch."""
        if not queries:
            return []
        scores = self._query_vectors(list(queries)) @ self.embeddings.T
        return [
            [Hit(self.chunks[index], float(row[index])) for index in top_k(row, k)]
            for row in scores
        ]
