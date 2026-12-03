from dataclasses import replace

import numpy as np
import pytest

from nocrag.bm25 import BM25Index
from nocrag.chunks import build_chunks
from nocrag.dense import DenseIndex, fingerprint, normalize, top_k
from nocrag.noc import load_noc


@pytest.fixture
def chunks(noc_files):
    return build_chunks(load_noc(*noc_files).values())


def test_normalize_makes_unit_rows_and_keeps_zero_rows():
    vectors = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(vectors, [[0.6, 0.8], [0.0, 0.0]])
    with pytest.raises(ValueError):
        normalize(np.zeros(3))


def test_top_k_orders_by_score_then_index():
    scores = np.array([0.1, 0.9, 0.5, 0.9, 0.2])
    assert top_k(scores, 3).tolist() == [1, 3, 2]
    assert top_k(scores, 10).tolist() == [1, 3, 2, 4, 0]
    assert top_k(scores, 0).tolist() == []


def test_search_ranks_by_cosine_similarity(chunks, word_encoder):
    index = DenseIndex(chunks, word_encoder)
    hits = index.search("machine learning engineer", k=3)
    assert hits[0].chunk.code == "21211"
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    assert len(index.search("anything", k=100)) == len(chunks)


def test_search_matches_meaning_beyond_shared_words(chunks, word_encoder):
    # "staff" appears nowhere in the NOC text, so BM25 finds nothing; the encoder
    # treats it as "helper", as a model would place the two words close together.
    assert BM25Index(chunks).search("staff") == []
    hit = DenseIndex(chunks, word_encoder).search("staff", k=1)[0]
    assert hit.chunk.code == "65201"


def test_passages_are_encoded_once_and_queries_in_batches(chunks, word_encoder):
    index = DenseIndex(chunks, word_encoder)
    results = index.search_many(["programmer", "kitchen helper"], k=1)
    assert [hits[0].chunk.code for hits in results] == ["21232", "65201"]
    assert (word_encoder.passage_calls, word_encoder.query_calls) == (1, 1)
    assert index.search_many([], k=1) == []


def test_precomputed_embeddings_skip_encoding_and_are_checked(chunks, word_encoder):
    embeddings = word_encoder.encode_passages([chunk.text for chunk in chunks])
    word_encoder.passage_calls = 0
    DenseIndex(chunks, word_encoder, embeddings=embeddings)
    assert word_encoder.passage_calls == 0
    with pytest.raises(ValueError, match="embeddings for"):
        DenseIndex(chunks, word_encoder, embeddings=embeddings[:-1])
    with pytest.raises(ValueError, match="empty"):
        DenseIndex([], word_encoder)


def test_cache_encodes_passages_once_across_indexes(chunks, word_encoder, tmp_path):
    first = DenseIndex.build(chunks, word_encoder, cache_dir=tmp_path)
    second = DenseIndex.build(chunks, word_encoder, cache_dir=tmp_path)
    assert word_encoder.passage_calls == 1
    np.testing.assert_array_equal(first.embeddings, second.embeddings)
    (cached,) = tmp_path.glob("*.npy")
    assert cached.name.startswith("test_word-encoder-")
    assert not list(tmp_path.glob("*.partial"))


def test_cache_misses_when_passages_or_model_change(chunks, word_encoder, tmp_path):
    DenseIndex.build(chunks, word_encoder, cache_dir=tmp_path)
    DenseIndex.build(chunks[:-1], word_encoder, cache_dir=tmp_path)
    word_encoder.name = "test/another-model"
    DenseIndex.build(chunks, word_encoder, cache_dir=tmp_path)
    assert word_encoder.passage_calls == 3
    assert len(list(tmp_path.glob("*.npy"))) == 3


def test_fingerprint_depends_on_text_ids_and_model(chunks):
    base = fingerprint(chunks, "m")
    edited = [replace(chunks[0], text=chunks[0].text + " more"), *chunks[1:]]
    relabelled = [replace(chunks[0], language="fr"), *chunks[1:]]
    assert fingerprint(chunks, "m") == base
    assert len({base, fingerprint(edited, "m"), fingerprint(relabelled, "m")}) == 3
    assert fingerprint(chunks, "other") != base


def test_build_without_cache_dir_encodes_directly(chunks, word_encoder):
    DenseIndex.build(chunks, word_encoder)
    assert word_encoder.passage_calls == 1


def test_precomputed_queries_skip_the_encoder_and_give_the_same_hits(chunks, word_encoder):
    index = DenseIndex(chunks, word_encoder)
    before = index.search("software programmer", k=3)
    calls = word_encoder.query_calls
    index.precompute_queries(["software programmer", "kitchen helper", "software programmer"])
    assert word_encoder.query_calls == calls + 1
    assert index.search("software programmer", k=3) == before
    index.search_many(["kitchen helper", "software programmer"], k=1)
    assert word_encoder.query_calls == calls + 1  # both were precomputed
    index.precompute_queries(["kitchen helper"])  # nothing new to encode
    assert word_encoder.query_calls == calls + 1
    index.search_many(["kitchen helper", "data", "data"], k=1)  # "data" encoded once
    assert word_encoder.query_calls == calls + 2
