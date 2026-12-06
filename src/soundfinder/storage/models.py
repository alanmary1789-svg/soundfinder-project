from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class SampleRecord:
    """Métadonnées d'un sample audio (fichier complet ou segment) indexé."""

    file_path: str
    file_size: int
    mtime_ns: int
    format: str
    start_sec: float = 0.0
    end_sec: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    duration_sec: float | None = None
    instrument_class: str | None = None
    class_confidence: float | None = None
    classifier_version: str | None = None
    status: str = "indexed"
    error_message: str | None = None
    id: int | None = None
    updated_at: str | None = None


@dataclass(slots=True)
class VectorRecord:
    """Représentation vectorielle associée à un sample et une version de features."""

    sample_id: int
    feature_version: str
    vector: NDArray[np.float32]