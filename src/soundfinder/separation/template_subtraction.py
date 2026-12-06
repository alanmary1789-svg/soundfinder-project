"""Template subtraction for repeated, synchronized percussion samples."""

from dataclasses import dataclass

import numpy as np

from .base import SeparationError, to_channels_first


class TemplateMismatchError(SeparationError):
    """Raised when a template does not sufficiently match the target signal."""


@dataclass(frozen=True)
class TemplateSubtractionResult:
    """Residual, extracted template component, and alignment diagnostics."""

    samples: np.ndarray
    sample_rate: int
    lag_samples: int
    gain: float
    correlation: float
    subtracted_samples: np.ndarray

    @property
    def lag_seconds(self) -> float:
        """Return the template offset relative to the target in seconds."""
        return self.lag_samples / self.sample_rate


def subtract_template(
    target: np.ndarray,
    template: np.ndarray,
    sample_rate: int,
    *,
    max_shift_seconds: float = 0.05,
    alignment_min_frequency_hz: float = 4_000.0,
    min_correlation: float = 0.3,
) -> TemplateSubtractionResult:
    """Align a repeated hit template to a mix and subtract its estimated signal.

    Alignment uses high-frequency content to avoid a low-frequency kick
    dominating the match. The template is then scaled using least squares on
    that band and subtracted from the full-band target. A weak match is
    rejected rather than returning a potentially misleading residual.
    """
    if sample_rate <= 0:
        raise SeparationError(f"Invalid sample rate: {sample_rate}.")
    if not np.isfinite(max_shift_seconds) or max_shift_seconds < 0:
        raise SeparationError("Maximum alignment shift must be finite and non-negative.")
    if not np.isfinite(min_correlation) or not 0 <= min_correlation <= 1:
        raise SeparationError("Minimum correlation must be between 0 and 1.")
    if (
        not np.isfinite(alignment_min_frequency_hz)
        or alignment_min_frequency_hz <= 0
        or alignment_min_frequency_hz >= sample_rate / 2
    ):
        raise SeparationError("Alignment frequency must be between 0 and the Nyquist frequency.")

    target_audio = to_channels_first(target)
    template_audio = to_channels_first(template)
    if target_audio.shape[0] != template_audio.shape[0]:
        raise SeparationError("Target and template must have the same number of channels.")

    target_length = target_audio.shape[1]
    template_length = template_audio.shape[1]
    max_lag = min(
        round(max_shift_seconds * sample_rate),
        min(target_length, template_length) - 1,
    )
    target_high = _high_pass(target_audio, sample_rate, alignment_min_frequency_hz)
    template_high = _high_pass(template_audio, sample_rate, alignment_min_frequency_hz)
    correlation_values, lags = _normalized_correlations(
        target_high,
        template_high,
        max_lag,
    )

    best_index = int(np.argmax(np.abs(correlation_values)))
    correlation = float(correlation_values[best_index])
    if abs(correlation) < min_correlation:
        raise TemplateMismatchError(
            f"No matching template found: correlation {correlation:.3f} "
            f"is below {min_correlation:.3f}."
        )

    lag = int(lags[best_index])
    target_start = max(lag, 0)
    template_start = max(-lag, 0)
    overlap = min(target_length - target_start, template_length - template_start)
    target_slice = slice(target_start, target_start + overlap)
    template_slice = slice(template_start, template_start + overlap)

    target_overlap = target_high[:, target_slice].astype(np.float64)
    template_overlap = template_high[:, template_slice].astype(np.float64)
    template_energy = float(np.sum(template_overlap**2))
    if template_energy == 0:
        raise SeparationError("Cannot subtract a silent template.")
    gain = float(np.sum(target_overlap * template_overlap) / template_energy)

    subtracted = np.zeros_like(target_audio, dtype=np.float64)
    subtracted[:, target_slice] = gain * template_audio[:, template_slice]
    residual = target_audio.astype(np.float64)
    residual -= subtracted
    return TemplateSubtractionResult(
        samples=residual.astype(np.float32),
        sample_rate=sample_rate,
        lag_samples=lag,
        gain=gain,
        correlation=correlation,
        subtracted_samples=subtracted.astype(np.float32),
    )


def _high_pass(samples: np.ndarray, sample_rate: int, cutoff_hz: float) -> np.ndarray:
    pad_samples = min(samples.shape[1] - 1, round(0.02 * sample_rate))
    padded = np.pad(samples, ((0, 0), (pad_samples, pad_samples)), mode="reflect")
    spectrum = np.fft.rfft(padded, axis=1)
    frequencies = np.fft.rfftfreq(padded.shape[1], d=1 / sample_rate)
    spectrum[:, frequencies < cutoff_hz] = 0
    filtered = np.fft.irfft(spectrum, n=padded.shape[1], axis=1)
    return filtered[:, pad_samples : pad_samples + samples.shape[1]]


def _normalized_correlations(
    target: np.ndarray,
    template: np.ndarray,
    max_lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    target_length = target.shape[1]
    template_length = template.shape[1]
    correlation_length = target_length + template_length - 1
    fft_length = 1 << (correlation_length - 1).bit_length()

    target_spectrum = np.fft.rfft(target, n=fft_length, axis=1)
    template_spectrum = np.fft.rfft(template, n=fft_length, axis=1)
    circular_correlation = np.fft.irfft(
        np.sum(target_spectrum * np.conj(template_spectrum), axis=0),
        n=fft_length,
    )
    full_correlation = np.concatenate(
        (circular_correlation[fft_length - template_length + 1 :], circular_correlation[:target_length])
    )

    lags = np.arange(-max_lag, max_lag + 1)
    target_energy = np.sum(target**2, axis=0)
    template_energy = np.sum(template**2, axis=0)
    target_cumulative = np.concatenate(([0.0], np.cumsum(target_energy)))
    template_cumulative = np.concatenate(([0.0], np.cumsum(template_energy)))
    correlations = np.zeros(lags.shape, dtype=np.float64)

    for index, lag in enumerate(lags):
        target_start = max(int(lag), 0)
        template_start = max(-int(lag), 0)
        overlap = min(target_length - target_start, template_length - template_start)
        target_stop = target_start + overlap
        template_stop = template_start + overlap
        target_power = target_cumulative[target_stop] - target_cumulative[target_start]
        template_power = (
            template_cumulative[template_stop] - template_cumulative[template_start]
        )
        denominator = np.sqrt(target_power * template_power)
        if denominator > 0:
            correlation_index = int(lag) + template_length - 1
            correlations[index] = full_correlation[correlation_index] / denominator

    return np.clip(correlations, -1.0, 1.0), lags
