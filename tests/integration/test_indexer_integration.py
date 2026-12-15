from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from soundfinder.indexing import create_library_indexer
from soundfinder.indexing.contracts import stub_encode, stub_load_audio
from soundfinder.storage import SampleDatabase


def _write_test_wav(
    path: Path,
    *,
    channels: int = 1,
    freq: float = 440.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 44_100
    duration_sec = 0.1
    sample_count = int(sample_rate * duration_sec)
    time = np.arange(sample_count, dtype=np.float64) / sample_rate
    mono = (0.5 * np.sin(2 * np.pi * freq * time) * 32767).astype(np.int16)
    frames = (
        mono
        if channels == 1
        else np.column_stack((mono, mono)).reshape(-1).astype(np.int16)
    )

    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(frames.tobytes())


def test_library_indexer_indexes_valid_files_and_isolates_corrupt_file(
    tmp_path: Path,
) -> None:
    mono_wav = tmp_path / "mono.wav"
    stereo_wav = tmp_path / "stereo.wav"
    corrupt_wav = tmp_path / "corrupt.wav"
    _write_test_wav(mono_wav, channels=1)
    _write_test_wav(stereo_wav, channels=2, freq=220.0)
    corrupt_wav.write_bytes(b"CORRUPT_HEADER_DATA")

    with SampleDatabase(":memory:") as db:
        indexer = create_library_indexer(
            db=db,
            decoder=stub_load_audio,
            encoder=stub_encode,
        )

        report = indexer.index_directory(tmp_path, feature_version="dsp_v1")

        assert report.scanned == 3
        assert report.indexed == 2
        assert report.skipped == 0
        assert report.errors == 1
        assert report.deleted == 0

        mono_record = db.get_sample_by_path(mono_wav)
        assert mono_record is not None
        assert mono_record.status == "indexed"
        assert mono_record.channels == 1
        assert mono_record.duration_sec is not None
        assert np.isclose(mono_record.duration_sec, 0.1)

        stereo_record = db.get_sample_by_path(stereo_wav)
        assert stereo_record is not None
        assert stereo_record.status == "indexed"
        assert stereo_record.channels == 1

        corrupt_record = db.get_sample_by_path(corrupt_wav)
        assert corrupt_record is not None
        assert corrupt_record.status == "error"
        assert corrupt_record.error_message is not None

        ids, matrix = db.fetch_vectors(feature_version="dsp_v1")
        assert len(ids) == 2
        assert matrix.shape == (2, 8)
        assert np.all(np.isfinite(matrix))