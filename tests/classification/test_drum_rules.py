import numpy as np
import pytest

from soundfinder.classification import (
    ClassificationError,
    DrumInstrument,
    classify_drum_hit,
    extract_drum_features,
)

SAMPLE_RATE = 22_050
DURATION_SECONDS = 0.3
SAMPLE_COUNT = int(SAMPLE_RATE * DURATION_SECONDS)


def _kick() -> np.ndarray:
    time = np.arange(SAMPLE_COUNT) / SAMPLE_RATE
    envelope = np.exp(-time * 18)
    return (envelope * np.sin(2 * np.pi * 60 * time)).astype(np.float32)


def _band_limited_noise(low_hz: float, high_hz: float) -> np.ndarray:
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(SAMPLE_COUNT)
    frequencies = np.fft.rfftfreq(SAMPLE_COUNT, d=1 / SAMPLE_RATE)
    spectrum = np.fft.rfft(noise)
    spectrum[(frequencies < low_hz) | (frequencies > high_hz)] = 0
    time = np.arange(SAMPLE_COUNT) / SAMPLE_RATE
    envelope = np.exp(-time * 18)
    return (np.fft.irfft(spectrum, n=SAMPLE_COUNT) * envelope).astype(np.float32)


def test_classifies_low_frequency_hit_as_kick():
    assert classify_drum_hit(_kick(), SAMPLE_RATE) is DrumInstrument.KICK


def test_classifies_high_frequency_noise_hit_as_closed_hihat():
    hihat = _band_limited_noise(6_000, 10_000)

    assert classify_drum_hit(hihat, SAMPLE_RATE) is DrumInstrument.CLOSED_HIHAT


def test_classifies_mid_frequency_noise_hit_as_snare():
    snare = _band_limited_noise(200, 3_500)

    assert classify_drum_hit(snare, SAMPLE_RATE) is DrumInstrument.SNARE


def test_classifies_silence_as_unknown():
    assert (
        classify_drum_hit(np.zeros(SAMPLE_COUNT, dtype=np.float32), SAMPLE_RATE)
        is DrumInstrument.UNKNOWN
    )


def test_extracts_features_for_channel_first_stereo():
    stereo = np.stack([_kick(), _kick()])

    features = extract_drum_features(stereo, SAMPLE_RATE)

    assert features.rms > 0
    assert features.low_frequency_ratio > 0.55
    assert 0 <= features.mid_band_spectral_flatness <= 1


@pytest.mark.parametrize(
    ("samples", "sample_rate"),
    [
        (_kick(), 0),
        (np.array([], dtype=np.float32), SAMPLE_RATE),
        (np.array([[1.0], [np.nan]], dtype=np.float32), SAMPLE_RATE),
        (np.empty((0, 10), dtype=np.float32), SAMPLE_RATE),
    ],
)
def test_rejects_invalid_audio(samples: np.ndarray, sample_rate: int):
    with pytest.raises(ClassificationError):
        classify_drum_hit(samples, sample_rate)
