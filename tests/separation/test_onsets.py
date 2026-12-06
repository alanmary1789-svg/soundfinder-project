import numpy as np
import pytest

from soundfinder.separation import SeparationError, detect_and_segment, detect_onsets

SAMPLE_RATE = 22_050
EXPECTED_ONSETS = np.array([0.25, 0.75, 1.25, 1.75])


def _percussive_clicks(stereo: bool = False) -> np.ndarray:
    signal = np.zeros(2 * SAMPLE_RATE, dtype=np.float32)
    click_time = np.arange(int(0.03 * SAMPLE_RATE)) / SAMPLE_RATE
    click = np.exp(-click_time * 120) * np.sin(2 * np.pi * 1200 * click_time)

    for onset in EXPECTED_ONSETS:
        start = int(onset * SAMPLE_RATE)
        signal[start : start + len(click)] = click

    if stereo:
        return np.stack([signal, np.zeros_like(signal)])
    return signal


def test_detect_onsets_finds_synthetic_percussive_attacks():
    onsets = detect_onsets(_percussive_clicks(), SAMPLE_RATE)

    assert len(onsets) == len(EXPECTED_ONSETS)
    assert np.allclose(onsets, EXPECTED_ONSETS, atol=0.03)


def test_detect_onsets_downmixes_stereo_signal():
    onsets = detect_onsets(_percussive_clicks(stereo=True), SAMPLE_RATE)

    assert len(onsets) == len(EXPECTED_ONSETS)
    assert np.allclose(onsets, EXPECTED_ONSETS, atol=0.03)


def test_detect_onsets_returns_empty_array_for_silence():
    onsets = detect_onsets(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)

    assert onsets.size == 0


def test_detect_and_segment_splits_signal_at_detected_onsets():
    segments = detect_and_segment(_percussive_clicks(), SAMPLE_RATE)

    assert len(segments) == len(EXPECTED_ONSETS)
    assert np.allclose(
        [segment.onset_time for segment in segments],
        EXPECTED_ONSETS,
        atol=0.03,
    )
    assert all(segment.start_time <= segment.onset_time for segment in segments)
    assert segments[-1].end_time == 2.0


@pytest.mark.parametrize(
    ("samples", "sample_rate"),
    [
        (np.ones(10, dtype=np.float32), 0),
        (np.array([], dtype=np.float32), SAMPLE_RATE),
    ],
)
def test_detect_onsets_rejects_invalid_input(samples: np.ndarray, sample_rate: int):
    with pytest.raises(SeparationError):
        detect_onsets(samples, sample_rate)
