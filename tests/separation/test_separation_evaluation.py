import numpy as np
import pytest

from soundfinder.separation import SeparationError, Stem
from soundfinder.separation.evaluation import align, sdr

RNG = np.random.default_rng(0)
REFERENCE = RNG.standard_normal((2, 10_000)).astype(np.float32)


def test_perfect_estimate_has_a_very_high_sdr():
    assert sdr(REFERENCE, REFERENCE) > 60


def test_silent_estimate_has_an_sdr_of_zero():
    assert sdr(REFERENCE, np.zeros_like(REFERENCE)) == pytest.approx(0.0, abs=1e-6)


def test_error_ten_times_weaker_gives_ten_db():
    # Erreur d'énergie 10 fois plus faible que le signal -> 10 dB.
    error = REFERENCE * np.sqrt(0.1)
    assert sdr(REFERENCE, REFERENCE + error) == pytest.approx(10.0, abs=1e-3)


def test_shapes_must_match():
    with pytest.raises(SeparationError, match="shapes differ"):
        sdr(REFERENCE, REFERENCE[:, :5_000])


def test_align_resamples_and_trims_to_the_reference():
    reference = np.zeros((2, 22_050), dtype=np.float32)
    stem = Stem(name="drums", samples=np.zeros((2, 44_200), np.float32), sample_rate=44_100)

    estimate, reference_aligned = align(stem, reference, reference_rate=22_050)

    assert estimate.shape == reference_aligned.shape == (2, 22_050)


def test_align_compares_mono_and_stereo_on_their_average():
    reference = np.ones(1_000, dtype=np.float32)
    stem = Stem(name="drums", samples=np.ones((2, 1_000), np.float32), sample_rate=8_000)

    estimate, reference_aligned = align(stem, reference, reference_rate=8_000)

    assert estimate.shape == reference_aligned.shape == (1, 1_000)