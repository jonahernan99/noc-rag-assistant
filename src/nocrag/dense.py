"""Dense retrieval: passages and queries compared as sentence embeddings.

BM25 only matches shared words, so "kitchen staff" never reaches "kitchen
helpers" unless both words appear. An embedding model maps texts with similar
meaning to nearby vectors, across wording and, for a multilingual model,
across English and French. Passages are encoded once; a query is encoded and
compared with every passage by cosine similarity (a dot product of unit
vectors), which is fast enough for the NOC's few thousand passages without an
approximate index.

The encoder is pluggable (``Encoder``), so tests use a small deterministic
one and the model can be swapped and compared on the benchmark. The default,
``E5Encoder``, runs ``intfloat/multilingual-e5-small`` through
sentence-transformers (install the ``embeddings`` extra).
"""

from __future__ import annotations

from collections.abc import Sequence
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


class DenseIndex:
    """Passage embeddings searched by cosine similarity."""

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

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """The ``k`` passages most similar to ``query``, best first."""
        return self.search_many([query], k)[0]

    def search_many(self, queries: Sequence[str], k: int = 10) -> list[list[Hit]]:
        """``search`` for several queries, encoded in one batch."""
        if not queries:
            return []
        scores = normalize(self.encoder.encode_queries(list(queries))) @ self.embeddings.T
        return [
            [Hit(self.chunks[index], float(row[index])) for index in top_k(row, k)]
            for row in scores
        ]
