from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from soundfinder.storage import SampleDatabase, SampleRecord


def test_upsert_and_get_sample_with_path_normalization() -> None:
    with SampleDatabase(":memory:") as db:
        raw_path = "/samples/kicks/kick_01.wav"
        record = SampleRecord(
            file_path=raw_path,
            file_size=48000,
            mtime_ns=1_700_000_000,
            format="wav",
            sample_rate=44100,
            channels=1,
            duration_sec=0.54,
            instrument_class="kick",
            class_confidence=0.92,
            classifier_version="clf_v1",
        )
        first_id = db.upsert_sample(record)
        second_id = db.upsert_sample(record)
        assert first_id == second_id

        loaded = db.get_sample_by_path(Path(raw_path))
        assert loaded is not None
        assert loaded.id == first_id
        assert loaded.file_path == str(Path(raw_path).resolve())
        assert loaded.end_sec is None
        assert loaded.instrument_class == "kick"
        assert loaded.classifier_version == "clf_v1"


def test_multi_version_vectors_and_nan_rejection() -> None:
    with SampleDatabase(":memory:") as db:
        kick_id = db.upsert_sample(
            SampleRecord(
                file_path="/samples/kick.wav",
                file_size=1024,
                mtime_ns=100,
                format="wav",
                instrument_class="kick",
            )
        )
        v_dsp = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        v_embed = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], dtype=np.float32)

        db.upsert_vector(kick_id, v_dsp, feature_version="dsp_v1")
        db.upsert_vector(kick_id, v_embed, feature_version="embed_v1")

        ids_dsp, mat_dsp = db.fetch_vectors("dsp_v1", instrument_class="kick")
        ids_emb, mat_emb = db.fetch_vectors("embed_v1", instrument_class="kick")

        assert ids_dsp == [kick_id]
        assert mat_dsp.shape == (1, 4)
        np.testing.assert_allclose(mat_dsp[0], v_dsp)

        assert ids_emb == [kick_id]
        assert mat_emb.shape == (1, 6)
        np.testing.assert_allclose(mat_emb[0], v_embed)

        with pytest.raises(ValueError, match="Vecteur invalide"):
            db.upsert_vector(
                kick_id,
                np.array([0.1, np.nan], dtype=np.float32),
                feature_version="dsp_v1",
            )


def test_update_classification_and_ordered_hydration() -> None:
    with SampleDatabase(":memory:") as db:
        id_1 = db.upsert_sample(
            SampleRecord(
                file_path="/samples/s1.wav",
                file_size=1000,
                mtime_ns=10,
                format="wav",
            )
        )
        id_2 = db.upsert_sample(
            SampleRecord(
                file_path="/samples/s2.wav",
                file_size=2000,
                mtime_ns=20,
                format="wav",
            )
        )

        db.update_classification(
            sample_id=id_2,
            instrument_class="snare",
            class_confidence=0.88,
            classifier_version="clf_v2",
        )

        ordered = db.get_samples_by_ids([id_2, id_1])
        assert [s.id for s in ordered] == [id_2, id_1]
        assert ordered[0].instrument_class == "snare"
        assert ordered[0].class_confidence == pytest.approx(0.88)
        assert ordered[0].classifier_version == "clf_v2"
        assert ordered[1].instrument_class is None


def test_delete_missing_paths_cascades_all_vector_versions() -> None:
    with SampleDatabase(":memory:") as db:
        id_keep = db.upsert_sample(
            SampleRecord(
                file_path="/samples/keep.wav",
                file_size=1000,
                mtime_ns=10,
                format="wav",
            )
        )
        id_drop = db.upsert_sample(
            SampleRecord(
                file_path="/samples/drop.wav",
                file_size=1000,
                mtime_ns=20,
                format="wav",
            )
        )
        vec = np.ones(8, dtype=np.float32)
        db.upsert_vector(id_keep, vec, feature_version="dsp_v1")
        db.upsert_vector(id_drop, vec, feature_version="dsp_v1")
        db.upsert_vector(id_drop, vec, feature_version="embed_v1")

        deleted_count = db.delete_missing_paths(["/samples/keep.wav"])
        assert deleted_count == 1
        assert db.get_sample_by_path("/samples/drop.wav") is None

        ids, matrix = db.fetch_vectors(feature_version="dsp_v1")
        assert ids == [id_keep]
        assert matrix.shape == (1, 8)


def test_delete_missing_paths_handles_more_than_sqlite_variable_limit(
    tmp_path: Path,
) -> None:
    root = tmp_path / "huge_pack"
    rows = [
        (str((root / f"sample_{i}.wav").resolve()), 1024, 1, "wav", "indexed")
        for i in range(35_000)
    ]
    with SampleDatabase(":memory:") as db:
        with db.conn:
            db.conn.executemany(
                """
                INSERT INTO samples (file_path, file_size, mtime_ns, format, status)
                VALUES (?, ?, ?, ?, ?);
                """,
                rows,
            )

        deleted = db.delete_missing_paths([], root=root)
        assert deleted == 35_000