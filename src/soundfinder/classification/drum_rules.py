"""Rule-based baseline for classifying isolated drum hits."""

from dataclasses import dataclass
from enum import Enum

import numpy as np


class ClassificationError(ValueError):
    """Raised when an audio hit cannot be analyzed."""


class DrumInstrument(str, Enum):
    """Drum classes supported by the initial heuristic classifier."""

    KICK = "kick"
    SNARE = "snare"
    CLOSED_HIHAT = "closed_hihat"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class DrumFeatures:
    """Simple spectral features used by the drum classification rules."""

    rms: float
    low_frequency_ratio: float
    mid_frequency_ratio: float
    high_frequency_ratio: float
    spectral_centroid_hz: float
    mid_band_spectral_flatness: float


def extract_drum_features(samples: np.ndarray, sample_rate: int) -> DrumFeatures:
    """Extract basic spectral features from mono or channel-first audio."""
    if sample_rate <= 0:
        raise ClassificationError(f"Invalid sample rate: {sample_rate}.")

    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        mono = audio
    elif audio.ndim == 2 and audio.shape[0] > 0:
        mono = np.mean(audio, axis=0)
    else:
        raise ClassificationError("Expected a non-empty 1-D or channel-first 2-D signal.")

    if mono.size == 0:
        raise ClassificationError("Cannot classify an empty audio signal.")
    if not np.all(np.isfinite(mono)):
        raise ClassificationError("Audio signal contains NaN or infinite values.")

    rms = float(np.sqrt(np.mean(mono**2)))
    if rms == 0:
        return DrumFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    window = np.hanning(mono.size) if mono.size > 1 else np.ones(1)
    spectrum = np.abs(np.fft.rfft(mono * window)) ** 2
    frequencies = np.fft.rfftfreq(mono.size, d=1 / sample_rate)
    total_energy = float(np.sum(spectrum))
    if total_energy == 0:
        return DrumFeatures(rms, 0.0, 0.0, 0.0, 0.0, 0.0)

    low_energy = float(np.sum(spectrum[(frequencies >= 20) & (frequencies < 150)]))
    mid_band = (frequencies >= 150) & (frequencies < 4_000)
    mid_spectrum = spectrum[mid_band]
    mid_energy = float(np.sum(mid_spectrum))
    high_energy = float(np.sum(spectrum[frequencies >= 4_000]))
    centroid = float(np.sum(frequencies * spectrum) / total_energy)

    if mid_spectrum.size and np.max(mid_spectrum) > 0:
        active_mid_spectrum = mid_spectrum[mid_spectrum > np.max(mid_spectrum) * 1e-9]
        mid_flatness = float(
            np.exp(np.mean(np.log(active_mid_spectrum))) / np.mean(active_mid_spectrum)
        )
    else:
        mid_flatness = 0.0

    return DrumFeatures(
        rms=rms,
        low_frequency_ratio=low_energy / total_energy,
        mid_frequency_ratio=mid_energy / total_energy,
        high_frequency_ratio=high_energy / total_energy,
        spectral_centroid_hz=centroid,
        mid_band_spectral_flatness=mid_flatness,
    )


def classify_drum_hit(samples: np.ndarray, sample_rate: int) -> DrumInstrument:
    """Classify a short isolated drum hit using hand-written spectral rules.

    This is a deliberately simple baseline, not a trained model. Results
    should be validated and thresholds tuned using real drum samples.
    """
    features = extract_drum_features(samples, sample_rate)
    if features.rms < 1e-8:
        return DrumInstrument.UNKNOWN

    if (
        features.low_frequency_ratio >= 0.55
        and features.spectral_centroid_hz < 1_500
    ):
        return DrumInstrument.KICK

    if (
        features.high_frequency_ratio >= 0.55
        and features.spectral_centroid_hz >= 5_000
        and features.low_frequency_ratio < 0.15
    ):
        return DrumInstrument.CLOSED_HIHAT

    if (
        features.mid_frequency_ratio >= 0.25
        and features.mid_band_spectral_flatness >= 0.05
    ):
        return DrumInstrument.SNARE

    return DrumInstrument.UNKNOWN
