import numpy as np
import pytest

from soundfinder.similarity import SearchError, SimilaritySearcher, VectorIndex, normalize_rows
from soundfinder.storage import SampleDatabase, SampleRecord


def _random_index(n: int = 50, dim: int = 8, seed: int = 0) -> tuple[VectorIndex, np.ndarray]:
    vectors = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return VectorIndex(list(range(100, 100 + n)), vectors), vectors


def test_normalize_rows_gives_unit_norms_and_keeps_null_rows():
    matrix = np.array([[3.0, 4.0], [0.0, 0.0]])
    normalized = normalize_rows(matrix)
    np.testing.assert_allclose(normalized, [[0.6, 0.8], [0.0, 0.0]])


def test_a_stored_vector_finds_itself_first():
    index, vectors = _random_index()
    hits = index.search(vectors[7], k=5)
    assert hits[0].sample_id == 107
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert hits[0].rank == 1


def test_results_are_sorted_by_decreasing_score_and_match_brute_force():
    index, vectors = _random_index(n=200, dim=16, seed=1)
    query = np.random.default_rng(2).normal(size=16)
    hits = index.search(query, k=10)

    normalized = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    expected = np.argsort(-(normalized @ (query / np.linalg.norm(query))))[:10] + 100
    assert [hit.sample_id for hit in hits] == expected.tolist()
    assert [hit.rank for hit in hits] == list(range(1, 11))
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_scale_does_not_change_the_cosine_score():
    index, vectors = _random_index()
    assert index.search(vectors[3] * 10.0, k=1)[0].score == pytest.approx(1.0, abs=1e-6)


def test_ties_are_broken_by_smallest_identifier():
    index = VectorIndex([30, 10, 20], np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    hits = index.search(np.array([1.0, 0.0]), k=3)
    assert [hit.sample_id for hit in hits] == [10, 30, 20]


def test_k_larger_than_the_index_returns_every_sample():
    index, vectors = _random_index(n=4)
    assert len(index.search(vectors[0], k=10)) == 4


def test_empty_index_returns_no_result():
    index = VectorIndex([], np.empty((0, 0), dtype=np.float32))
    assert len(index) == 0
    assert index.search(np.ones(8), k=5) == []


@pytest.mark.parametrize(
    "query",
    [np.ones(7), np.zeros(8), np.array([np.nan] + [1.0] * 7), np.ones((2, 8))],
    ids=["wrong_dimension", "null_vector", "nan", "not_1d"],
)
def test_invalid_queries_are_rejected(query):
    index, _ = _random_index()
    with pytest.raises(SearchError):
        index.search(query, k=5)


def test_k_must_be_positive():
    index, vectors = _random_index()
    with pytest.raises(SearchError):
        index.search(vectors[0], k=0)


def test_identifiers_and_matrix_must_match():
    with pytest.raises(SearchError):
        VectorIndex([1, 2, 3], np.ones((2, 4)))


def _add_sample(db: SampleDatabase, name: str, instrument: str, vector: list[float]) -> int:
    sample_id = db.upsert_sample(
        SampleRecord(
            file_path=f"/banque/{name}.wav",
            file_size=1000,
            mtime_ns=1,
            format="wav",
            instrument_class=instrument,
        )
    )
    db.upsert_vector(sample_id, np.array(vector, dtype=np.float32), "dsp_v1")
    return sample_id


def test_searcher_filters_by_class_and_returns_records_in_rank_order():
    with SampleDatabase(":memory:") as db:
        kick_a = _add_sample(db, "kick_a", "kick", [1.0, 0.0, 0.0])
        kick_b = _add_sample(db, "kick_b", "kick", [0.8, 0.6, 0.0])
        _add_sample(db, "snare", "snare", [1.0, 0.01, 0.0])
        searcher = SimilaritySearcher(db)

        results = searcher.search_records(np.array([0.9, 0.3, 0.0]), "dsp_v1", "kick", k=5)

        assert [hit.sample_id for hit, _ in results] == [kick_a, kick_b]
        assert results[0][1].file_path.endswith("kick_a.wav")
        assert all(record.instrument_class == "kick" for _, record in results)


def test_searcher_reads_the_database_again_after_clear_cache():
    with SampleDatabase(":memory:") as db:
        _add_sample(db, "kick_a", "kick", [1.0, 0.0])
        searcher = SimilaritySearcher(db)
        assert len(searcher.search(np.array([1.0, 0.0]), "dsp_v1")) == 1

        _add_sample(db, "kick_b", "kick", [0.0, 1.0])
        assert len(searcher.search(np.array([1.0, 0.0]), "dsp_v1")) == 1
        searcher.clear_cache()
        assert len(searcher.search(np.array([1.0, 0.0]), "dsp_v1")) == 2
