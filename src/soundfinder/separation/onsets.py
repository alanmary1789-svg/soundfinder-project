"""Onset detection for percussive audio signals."""

import librosa
import numpy as np

from .base import SeparationError, to_channels_first


def detect_onsets(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return onset times in seconds for an audio signal.

    Stereo signals are downmixed to mono. For best results, pass a percussive
    or drums stem rather than a full mix.
    """
    if sample_rate <= 0:
        raise SeparationError(f"Invalid sample rate: {sample_rate}.")

    channels_first = to_channels_first(samples)
    mono = librosa.to_mono(channels_first)
    return librosa.onset.onset_detect(y=mono, sr=sample_rate, units="time")
