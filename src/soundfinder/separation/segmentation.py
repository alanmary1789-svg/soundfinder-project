"""Split audio into segments using detected onset times."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .base import SeparationError, to_channels_first
from .onsets import detect_onsets

SEGMENT_DURATION_SECONDS = 0.3
PRE_ONSET_SECONDS = 0.005
ONSET_GUARD_SECONDS = 0.005


@dataclass(frozen=True)
class AudioSegment:
    """A channel-first audio window with its crop start and detected onset."""

    samples: np.ndarray
    sample_rate: int
    start_time: float
    end_time: float
    onset_time: float | None = None

    @property
    def duration(self) -> float:
        """Return the segment duration in seconds."""
        return self.samples.shape[1] / self.sample_rate

    @property
    def duration_after_onset(self) -> float:
        """Return the captured duration from the onset to the window end."""
        onset_time = self.start_time if self.onset_time is None else self.onset_time
        return max(0.0, self.end_time - onset_time)


def segment_by_onsets(
    samples: np.ndarray,
    sample_rate: int,
    onset_times: Iterable[float],
) -> list[AudioSegment]:
    """Keep 5 ms before each onset and up to 0.3 seconds after it.

    A window ends early, with a small guard before the next onset, if that
    onset occurs within 0.3 seconds. Pre-onset context is clipped at the start
    of the track. Returned samples use (channels, samples) layout.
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

    onset_samples = np.rint(times * sample_rate).astype(np.int64)
    if np.any(np.diff(onset_samples) <= 0):
        raise SeparationError("Onset times must map to distinct audio samples.")
    if onset_samples[-1] >= audio.shape[1]:
        raise SeparationError("Onset time falls beyond the final audio sample.")

    window_samples = max(1, round(SEGMENT_DURATION_SECONDS * sample_rate))
    starts = np.maximum(
        onset_samples - round(PRE_ONSET_SECONDS * sample_rate),
        0,
    )
    ends = np.minimum(onset_samples + window_samples, audio.shape[1])
    overlaps_next_onset = onset_samples[1:] < onset_samples[:-1] + window_samples
    guarded_ends = onset_samples[1:] - round(ONSET_GUARD_SECONDS * sample_rate)
    ends[:-1] = np.where(
        overlaps_next_onset,
        np.minimum(ends[:-1], np.maximum(starts[:-1] + 1, guarded_ends)),
        ends[:-1],
    )
    return [
        AudioSegment(
            samples=audio[:, start:end].copy(),
            sample_rate=sample_rate,
            start_time=float(start / sample_rate),
            end_time=float(end / sample_rate),
            onset_time=float(onset_sample / sample_rate),
        )
        for start, end, onset_sample in zip(starts, ends, onset_samples, strict=True)
    ]


def detect_and_segment(samples: np.ndarray, sample_rate: int) -> list[AudioSegment]:
    """Detect onsets in an isolated stem and extract a window after each one."""
    onset_times = detect_onsets(samples, sample_rate)
    return segment_by_onsets(samples, sample_rate, onset_times)
