import numpy as np
import pytest

from soundfinder.separation import SeparationError, subtract_template

SAMPLE_RATE = 22_050


def _hihat_template(length: int = 6_000) -> np.ndarray:
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(length)
    frequencies = np.fft.rfftfreq(length, d=1 / SAMPLE_RATE)
    spectrum = np.fft.rfft(noise)
    spectrum[frequencies < 6_000] = 0
    time = np.arange(length) / SAMPLE_RATE
    return (np.fft.irfft(spectrum, n=length) * np.exp(-time * 18)).astype(np.float32)


def test_aligns_and_subtracts_scaled_template_from_mixed_hit():
    template = _hihat_template()
    offset = 80
    gain = 0.75
    target = np.zeros(offset + len(template) + 500, dtype=np.float32)
    target[offset : offset + len(template)] = gain * template
    time = np.arange(len(target)) / SAMPLE_RATE
    kick = (0.25 * np.exp(-time * 12) * np.sin(2 * np.pi * 60 * time)).astype(np.float32)
    target += kick

    result = subtract_template(target, template, SAMPLE_RATE)

    assert result.lag_samples == offset
    assert result.gain == pytest.approx(gain, abs=0.01)
    assert result.correlation > 0.99
    residual_error = result.samples[0] - kick
    assert np.sqrt(np.mean(residual_error**2)) < 2e-4
    assert np.allclose(
        result.samples + result.subtracted_samples,
        target[np.newaxis, :],
        atol=1e-7,
    )
    assert np.sqrt(
        np.mean(
            (
                result.subtracted_samples[0, offset : offset + len(template)]
                - gain * template
            )
            ** 2
        )
    ) < 2e-4


def test_preserves_stereo_template_subtraction():
    template = np.stack([_hihat_template(), _hihat_template() * 0.5])
    target = np.zeros((2, template.shape[1]), dtype=np.float32)
    target[:, 25:] = template[:, :-25]

    result = subtract_template(target, template, SAMPLE_RATE)

    assert result.samples.shape == target.shape
    assert result.subtracted_samples.shape == target.shape
    assert result.lag_samples == 25
    assert np.max(np.abs(result.samples)) < 0.002
    assert np.allclose(result.samples + result.subtracted_samples, target, atol=1e-7)


def test_aligns_template_that_starts_before_target_window():
    template = _hihat_template()
    offset = 25
    target = template[offset:]

    result = subtract_template(target, template, SAMPLE_RATE)

    assert result.lag_samples == -offset
    assert np.max(np.abs(result.samples)) < 0.002


def test_rejects_unrelated_template():
    target = _hihat_template()
    unrelated = np.random.default_rng(99).standard_normal(len(target)).astype(np.float32)

    with pytest.raises(SeparationError, match="No matching template"):
        subtract_template(target, unrelated, SAMPLE_RATE, min_correlation=0.95)


def test_rejects_channel_mismatch():
    target = np.zeros((2, 1_000), dtype=np.float32)
    template = np.zeros((1, 1_000), dtype=np.float32)

    with pytest.raises(SeparationError, match="same number of channels"):
        subtract_template(target, template, SAMPLE_RATE)
