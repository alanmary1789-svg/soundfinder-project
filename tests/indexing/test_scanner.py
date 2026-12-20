from __future__ import annotations

import os
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from soundfinder.indexing import LibraryIndexer, create_library_indexer, stub_classify
from soundfinder.indexing.contracts import stub_encode, stub_load_audio
from soundfinder.storage import SampleDatabase


def _write_test_wav(
    path: Path,
    freq: float = 440.0,
    duration_sec: float = 0.1,
    sample_rate: int = 44_100,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(sample_rate * duration_sec)
    t = np.linspace(0.0, duration_sec, num=n_samples, endpoint=False)
    signal = (0.5 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(signal.tobytes())


def test_create_library_indexer_accepts_explicit_decoder_and_encoder() -> None:
    with SampleDatabase(":memory:") as db:
        indexer = create_library_indexer(
            db=db,
            decoder=stub_load_audio,
            encoder=stub_encode,
            classifier=stub_classify,
        )

        assert isinstance(indexer, LibraryIndexer)
        assert indexer.db is db
        assert indexer.decoder is stub_load_audio
        assert indexer.encoder is stub_encode
        assert indexer.classifier is stub_classify


def test_index_directory_scans_recursively_and_stores_vectors(tmp_path: Path) -> None:
    _write_test_wav(tmp_path / "kicks" / "kick_01.wav", freq=60.0)
    _write_test_wav(tmp_path / "snares" / "snare_01.wav", freq=220.0)
    (tmp_path / "notes.txt").write_text("ignored file", encoding="utf-8")

    with SampleDatabase(":memory:") as db:
        indexer = LibraryIndexer(db=db, decoder=stub_load_audio, encoder=stub_encode, classifier=stub_classify)
        report = indexer.index_directory(tmp_path, feature_version="dsp_v1")

        assert report.scanned == 2
        assert report.indexed == 2
        assert report.skipped == 0
        assert report.errors == 0
        assert report.deleted == 0
        assert report.elapsed_seconds >= 0.0
        assert report.discovery_seconds >= 0.0
        assert report.decode_seconds >= 0.0
        assert report.encode_seconds >= 0.0
        assert report.classification_seconds >= 0.0
        assert report.storage_seconds >= 0.0
        assert report.cleanup_seconds >= 0.0

        ids, matrix = db.fetch_vectors(feature_version="dsp_v1")
        assert len(ids) == 2
        assert matrix.shape == (2, 8)
        assert np.all(np.isfinite(matrix))

        kick_rec = db.get_sample_by_path(tmp_path / "kicks" / "kick_01.wav")
        assert kick_rec is not None
        assert kick_rec.channels == 1
        assert kick_rec.duration_sec == pytest.approx(0.1)
        assert kick_rec.instrument_class == "unclassified"
        assert kick_rec.classifier_version == "stub_v0"


def test_incremental_scan_skips_unchanged_and_updates_modified(tmp_path: Path) -> None:
    wav_1 = tmp_path / "s1.wav"
    wav_2 = tmp_path / "s2.wav"
    _write_test_wav(wav_1, freq=110.0)
    _write_test_wav(wav_2, freq=330.0)

    with SampleDatabase(":memory:") as db:
        indexer = LibraryIndexer(db=db, decoder=stub_load_audio, encoder=stub_encode, classifier=stub_classify)
        first = indexer.index_directory(tmp_path)
        assert (first.indexed, first.skipped) == (2, 0)

        second = indexer.index_directory(tmp_path)
        assert (second.indexed, second.skipped) == (0, 2)

        _write_test_wav(wav_2, freq=440.0, duration_sec=0.25)
        future_ns = time.time_ns() + 1_000_000_000
        os.utime(wav_2, ns=(future_ns, future_ns))

        third = indexer.index_directory(tmp_path)
        assert (third.indexed, third.skipped) == (1, 1)

        forced = indexer.index_directory(tmp_path, force_reindex=True)
        assert (forced.indexed, forced.skipped) == (2, 0)


def test_corrupted_and_too_long_files_are_isolated(tmp_path: Path) -> None:
    valid_wav = tmp_path / "valid.wav"
    corrupt_wav = tmp_path / "corrupt.wav"
    long_wav = tmp_path / "full_track.wav"
    _write_test_wav(valid_wav, duration_sec=0.2)
    corrupt_wav.write_bytes(b"CORRUPT_HEADER_DATA")
    _write_test_wav(long_wav, duration_sec=5.0)

    with SampleDatabase(":memory:") as db:
        indexer = LibraryIndexer(db=db, decoder=stub_load_audio, encoder=stub_encode)
        report = indexer.index_directory(tmp_path)

        assert report.scanned == 3
        assert report.indexed == 1
        assert report.errors == 2

        err_corrupt = db.get_sample_by_path(corrupt_wav)
        assert err_corrupt is not None
        assert err_corrupt.status == "error"

        err_long = db.get_sample_by_path(long_wav)
        assert err_long is not None
        assert err_long.status == "error"
        assert err_long.error_message is not None
        assert "4.0s" in err_long.error_message


def test_cleanup_missing_removes_deleted_files(tmp_path: Path) -> None:
    keep_wav = tmp_path / "keep.wav"
    drop_wav = tmp_path / "drop.wav"
    _write_test_wav(keep_wav)
    _write_test_wav(drop_wav)

    with SampleDatabase(":memory:") as db:
        indexer = LibraryIndexer(db=db, decoder=stub_load_audio, encoder=stub_encode)
        indexer.index_directory(tmp_path)

        drop_wav.unlink()
        report = indexer.index_directory(tmp_path)

        assert report.scanned == 1
        assert report.skipped == 1
        assert report.deleted == 1
        assert db.get_sample_by_path(drop_wav) is None


def test_progress_callback_and_invalid_directory(tmp_path: Path) -> None:
    _write_test_wav(tmp_path / "a.wav")
    _write_test_wav(tmp_path / "b.wav")
    seen: list[tuple[int, int, str]] = []

    with SampleDatabase(":memory:") as db:
        indexer = LibraryIndexer(db=db, decoder=stub_load_audio, encoder=stub_encode)
        indexer.index_directory(
            tmp_path,
            progress_callback=lambda cur, tot, p: seen.append((cur, tot, p.name)),
        )
        assert seen == [(1, 2, "a.wav"), (2, 2, "b.wav")]

        with pytest.raises(FileNotFoundError):
            indexer.index_directory(tmp_path / "does_not_exist")


def test_index_two_directories_preserves_previous_folder(tmp_path: Path) -> None:
    dir_a = tmp_path / "pack_a"
    dir_b = tmp_path / "pack_b"
    wav_a = dir_a / "kick_a.wav"
    wav_b = dir_b / "snare_b.wav"
    _write_test_wav(wav_a)
    _write_test_wav(wav_b)

    with SampleDatabase(":memory:") as db:
        indexer = LibraryIndexer(
            db=db, decoder=stub_load_audio, encoder=stub_encode
        )
        rep_a = indexer.index_directory(dir_a)
        rep_b = indexer.index_directory(dir_b)

        assert rep_a.indexed == 1
        assert rep_b.indexed == 1
        assert rep_b.deleted == 0
        assert db.get_sample_by_path(wav_a) is not None
        assert db.get_sample_by_path(wav_b) is not None