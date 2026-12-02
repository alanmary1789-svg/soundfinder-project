"""Split audio into segments using detected onset times."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .base import SeparationError, to_channels_first
from .onsets import detect_onsets

SEGMENT_DURATION_SECONDS = 0.3


@dataclass(frozen=True)
class AudioSegment:
    """A fixed-duration channel-first audio window after an onset."""

    samples: np.ndarray
    sample_rate: int
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        """Return the segment duration in seconds."""
        return self.samples.shape[1] / self.sample_rate


def segment_by_onsets(
    samples: np.ndarray,
    sample_rate: int,
    onset_times: Iterable[float],
) -> list[AudioSegment]:
    """Extract a 0.3-second window after each onset, clipping at end of audio.

    Windows may overlap when onsets are less than 0.3 seconds apart. Audio
    before the first onset is omitted. Returned samples use (channels,
    samples) layout, matching the separation API.
    """
    if sample_rate <= 0:
        raise SeparationError(f"Invalid sample rate: {sample_rate}.")

    audio = to_channels_first(samples)
    try:
        times = np.asarray(tuple(onset_times), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise SeparationError("Onset times must be a one-dimensional sequence of numbers.") from error

    if times.ndim != 1:
        raise SeparationError("Onset times must be one-dimensional.")
    if times.size == 0:
        return []
    if not np.all(np.isfinite(times)):
        raise SeparationError("Onset times must be finite.")

    duration = audio.shape[1] / sample_rate
    if np.any(times < 0) or np.any(times >= duration):
        raise SeparationError(f"Onset times must fall within the audio duration ({duration:.3f}s).")
    if np.any(np.diff(times) <= 0):
        raise SeparationError("Onset times must be strictly increasing.")

    starts = np.rint(times * sample_rate).astype(np.int64)
    if np.any(np.diff(starts) <= 0):
        raise SeparationError("Onset times must map to distinct audio samples.")
    if starts[-1] >= audio.shape[1]:
        raise SeparationError("Onset time falls beyond the final audio sample.")

    window_samples = max(1, round(SEGMENT_DURATION_SECONDS * sample_rate))
    ends = np.minimum(starts + window_samples, audio.shape[1])
    return [
        AudioSegment(
            samples=audio[:, start:end].copy(),
            sample_rate=sample_rate,
            start_time=float(start / sample_rate),
            end_time=float(end / sample_rate),
        )
        for start, end in zip(starts, ends, strict=True)
    ]


def detect_and_segment(samples: np.ndarray, sample_rate: int) -> list[AudioSegment]:
    """Detect onsets in an isolated stem and extract a window after each one."""
    onset_times = detect_onsets(samples, sample_rate)
    return segment_by_onsets(samples, sample_rate, onset_times)
