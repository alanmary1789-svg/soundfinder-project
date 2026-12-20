from __future__ import annotations

import numpy as np
import pytest

from soundfinder.indexing.contracts import AudioData


@pytest.mark.parametrize(
    ("samples", "expected_duration"),
    [
        (np.zeros(4_410, dtype=np.float32), 0.1),
        (np.zeros((2, 4_410), dtype=np.float32), 0.1),
    ],
)
def test_audio_data_duration_supports_mono_and_stereo(
    samples: np.ndarray,
    expected_duration: float,
) -> None:
    audio = AudioData(samples=samples, sample_rate=44_100)

    assert audio.duration == pytest.approx(expected_duration)


def test_audio_data_rejects_empty_samples() -> None:
    with pytest.raises(ValueError, match="empty"):
        AudioData(samples=np.empty(0, dtype=np.float32), sample_rate=44_100)


@pytest.mark.parametrize("sample_rate", [0, -44_100])
def test_audio_data_rejects_non_positive_sample_rate(sample_rate: int) -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        AudioData(samples=np.zeros(441, dtype=np.float32), sample_rate=sample_rate)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_audio_data_rejects_non_finite_samples(invalid_value: float) -> None:
    samples = np.zeros(441, dtype=np.float32)
    samples[0] = invalid_value

    with pytest.raises(ValueError, match="finite"):
        AudioData(samples=samples, sample_rate=44_100)


@pytest.mark.parametrize(
    "samples",
    [
        np.zeros((2, 3, 441), dtype=np.float32),
        np.zeros((1, 441, 2), dtype=np.float32),
    ],
)
def test_audio_data_rejects_samples_outside_mono_or_channel_first_shapes(
    samples: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="1-D or 2-D"):
        AudioData(samples=samples, sample_rate=44_100)
