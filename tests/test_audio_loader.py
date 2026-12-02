import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from soundfinder.audio import (
    TARGET_SAMPLE_RATE,
    AudioValidationError,
    load_audio,
)


def _write_wav(path: Path, duration: float, sample_rate: int, channels: int = 1) -> None:
    sample_count = int(duration * sample_rate)
    samples = np.zeros((sample_count, channels), dtype=np.float32)
    sf.write(path, samples, sample_rate)


def _encode_mp3(path: Path, bitrate: str) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to generate MP3 test files")

    encoders = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if "libmp3lame" not in encoders.stdout + encoders.stderr:
        pytest.skip("ffmpeg with the libmp3lame encoder is required for MP3 tests")

    source = path.with_suffix(".wav")
    _write_wav(source, duration=1, sample_rate=TARGET_SAMPLE_RATE)
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return path


def test_load_audio_normalizes_stereo_and_sample_rate(tmp_path: Path):
    path = tmp_path / "sample.wav"
    _write_wav(path, duration=1, sample_rate=22_050, channels=2)

    audio = load_audio(path)

    assert audio.sample_rate == TARGET_SAMPLE_RATE
    assert audio.samples.dtype == np.float32
    assert audio.samples.ndim == 1
    assert audio.samples.shape[0] == TARGET_SAMPLE_RATE


def test_load_audio_rejects_audio_longer_than_four_seconds(tmp_path: Path):
    path = tmp_path / "long.wav"
    _write_wav(path, duration=4.1, sample_rate=44_100)

    with pytest.raises(AudioValidationError, match="maximum is 4.0s"):
        load_audio(path)


def test_load_audio_rejects_unsupported_format(tmp_path: Path):
    path = tmp_path / "sample.ogg"
    path.write_bytes(b"not audio")

    with pytest.raises(AudioValidationError, match="Unsupported audio format"):
        load_audio(path)


def test_load_audio_accepts_real_320_kbps_mp3(tmp_path: Path):
    path = _encode_mp3(tmp_path / "sample.mp3", "320k")

    audio = load_audio(path)

    assert audio.sample_rate == TARGET_SAMPLE_RATE
    assert audio.samples.dtype == np.float32
    assert audio.samples.ndim == 1
    assert 0 < audio.duration <= 4


def test_load_audio_rejects_mp3_with_a_different_bitrate(tmp_path: Path):
    path = _encode_mp3(tmp_path / "sample.mp3", "128k")

    with pytest.raises(AudioValidationError, match="constant bitrate of 320 kb/s"):
        load_audio(path)


@pytest.mark.parametrize("suffix", [".wav", ".mp3"])
def test_load_audio_rejects_corrupted_audio(tmp_path: Path, suffix: str):
    path = tmp_path / f"corrupted{suffix}"
    path.write_bytes(b"not a valid audio file")

    with pytest.raises(AudioValidationError, match="Could not read"):
        load_audio(path)


def test_load_audio_rejects_missing_file(tmp_path: Path):
    path = tmp_path / "missing.wav"

    with pytest.raises(FileNotFoundError, match="Audio file not found"):
        load_audio(path)


def test_load_audio_accepts_wav_exactly_four_seconds(tmp_path: Path):
    path = tmp_path / "four_seconds.wav"
    _write_wav(path, duration=4, sample_rate=TARGET_SAMPLE_RATE)

    audio = load_audio(path)

    assert audio.duration == 4
    assert audio.samples.shape[0] == 4 * TARGET_SAMPLE_RATE


@pytest.mark.parametrize("subtype", ["PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"])
def test_load_audio_accepts_wav_subtypes_as_float32(tmp_path: Path, subtype: str):
    path = tmp_path / f"{subtype}.wav"
    sf.write(path, np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32), TARGET_SAMPLE_RATE, subtype=subtype)

    audio = load_audio(path)

    assert audio.samples.dtype == np.float32
    assert audio.samples.shape == (TARGET_SAMPLE_RATE,)
