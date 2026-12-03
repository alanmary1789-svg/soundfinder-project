"""Mesures objectives de la qualité d'une séparation."""

import librosa
import numpy as np

from .base import SeparationError, Stem, to_channels_first


def sdr(reference: np.ndarray, estimate: np.ndarray, eps: float = 1e-8) -> float:
    """Signal-to-Distortion Ratio en dB (version simple, utilisée par le challenge MDX).

    SDR = 10 * log10( énergie(référence) / énergie(référence - estimation) ).
    Plus il est élevé, meilleure est la séparation : 0 dB signifie que l'erreur
    est aussi forte que le signal recherché ; +10 dB, qu'elle est 10 fois plus faible.
    """
    reference = to_channels_first(reference)
    estimate = to_channels_first(estimate)
    if reference.shape != estimate.shape:
        raise SeparationError(
            f"Reference and estimate shapes differ: {reference.shape} vs {estimate.shape}."
        )
    signal_energy = np.sum(reference.astype(np.float64) ** 2)
    error_energy = np.sum((reference.astype(np.float64) - estimate) ** 2)
    return float(10 * np.log10((signal_energy + eps) / (error_energy + eps)))


def align(
    stem: Stem, reference: np.ndarray, reference_rate: int
) -> tuple[np.ndarray, np.ndarray]:
    """Ramène une estimation et sa référence au même format (fréquence, canaux, longueur).

    Renvoie le couple (estimation, référence), prêt à être passé à `sdr`.
    """
    reference = to_channels_first(reference)
    estimate = stem.samples
    if stem.sample_rate != reference_rate:
        estimate = librosa.resample(estimate, orig_sr=stem.sample_rate, target_sr=reference_rate)
    if estimate.shape[0] != reference.shape[0]:
        # Différence de canaux (mono / stéréo) : on compare sur la moyenne des canaux.
        estimate = estimate.mean(axis=0, keepdims=True)
        reference = reference.mean(axis=0, keepdims=True)
    length = min(estimate.shape[1], reference.shape[1])
    return estimate[:, :length].astype(np.float32), reference[:, :length]