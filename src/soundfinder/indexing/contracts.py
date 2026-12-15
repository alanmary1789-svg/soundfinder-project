from __future__ import annotations

import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

TARGET_SAMPLE_RATE = 44_100
MAX_DURATION_SECONDS = 4.0


@dataclass(frozen=True)
class AudioData:
    """Miroir exact de soundfinder.audio.AudioData (Membre 1)."""

    samples: NDArray[np.float32]
    sample_rate: int

    def __post_init__(self) -> None:
        try:
            samples = np.asarray(self.samples)
            samples = samples.astype(np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("samples must be a numeric 1-D or 2-D array.") from exc

        if samples.ndim not in (1, 2):
            raise ValueError("samples must be a 1-D or 2-D array.")
        if samples.size == 0:
            raise ValueError("samples must not be empty.")
        if not np.all(np.isfinite(samples)):
            raise ValueError("samples must contain only finite values.")
        if (
            isinstance(self.sample_rate, (bool, np.bool_))
            or not isinstance(self.sample_rate, (int, np.integer))
            or int(self.sample_rate) <= 0
        ):
            raise ValueError("sample_rate must be a positive integer.")

        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "sample_rate", int(self.sample_rate))

    @property
    def duration(self) -> float:
        """Durée du signal normalisé en secondes."""
        if self.samples.size == 0:
            return 0.0
        return float(self.samples.shape[-1]) / float(self.sample_rate)


@dataclass(frozen=True)
class InstrumentPrediction:
    """Résultat attendu du module classification (Membre 3)."""

    instrument_class: str
    confidence: float
    classifier_version: str


AudioDecoder = Callable[[str | Path], AudioData]
FeatureEncoder = Callable[[AudioData], NDArray[np.float32]]
InstrumentClassifier = Callable[[AudioData, NDArray[np.float32]], InstrumentPrediction]


def stub_load_audio(path: str | Path) -> AudioData:
    """Bouchon reproduisant le contrat de soundfinder.audio.load_audio."""
    audio_path = Path(path)
    suffix = audio_path.suffix.lower()

    if suffix not in {".wav", ".mp3"}:
        raise ValueError(f"Format non supporté : {suffix or '<aucun>'}")
    if not audio_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {audio_path}")
    if audio_path.stat().st_size == 0:
        raise ValueError(f"Fichier audio vide : {audio_path}")

    if audio_path.read_bytes()[:7].startswith(b"CORRUPT"):
        raise ValueError(f"Flux audio corrompu : {audio_path}")

    if suffix == ".wav":
        with wave.open(str(audio_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if sample_rate <= 0 or n_frames == 0:
            raise ValueError(f"WAV invalide sans échantillons : {audio_path}")

        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1)

        audio = AudioData(samples=pcm.astype(np.float32), sample_rate=sample_rate)
    else:
        n_samples = max(441, min(audio_path.stat().st_size // 4, TARGET_SAMPLE_RATE * 2))
        t = np.linspace(0.0, 1.0, num=n_samples, dtype=np.float32)
        synthetic = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        audio = AudioData(samples=synthetic, sample_rate=TARGET_SAMPLE_RATE)

    if audio.duration > MAX_DURATION_SECONDS:
        raise ValueError(
            f"Durée audio {audio.duration:.3f}s supérieure au maximum "
            f"({MAX_DURATION_SECONDS:.1f}s)."
        )
    return audio


def stub_encode(audio: AudioData) -> NDArray[np.float32]:
    """Bouchon de features (M4) produisant un vecteur L2-normalisé de dimension 8."""
    arr = np.asarray(audio.samples, dtype=np.float32).ravel()
    if arr.size == 0:
        raise ValueError("Impossible d'encoder un signal vide")

    rms = float(np.sqrt(np.mean(np.square(arr))))
    peak = float(np.max(np.abs(arr)))
    mean_abs = float(np.mean(np.abs(arr)))
    std_val = float(np.std(arr))
    zcr = float(np.mean(np.diff(np.signbit(arr)) != 0)) if arr.size > 1 else 0.0
    channels = 1 if audio.samples.ndim == 1 else int(audio.samples.shape[0])

    raw_vec = np.array(
        [
            rms,
            peak,
            mean_abs,
            std_val,
            zcr,
            min(audio.duration, MAX_DURATION_SECONDS) / MAX_DURATION_SECONDS,
            float(channels) / 2.0,
            float(audio.sample_rate) / 48_000.0,
        ],
        dtype=np.float32,
    )
    norm = float(np.linalg.norm(raw_vec))
    if norm == 0.0:
        raw_vec[0] = 1.0
        return raw_vec
    return (raw_vec / norm).astype(np.float32)


def stub_classify(
    audio: AudioData, features: NDArray[np.float32]
) -> InstrumentPrediction:
    """Bouchon de classification (M3) renvoyant une prédiction neutre."""
    return InstrumentPrediction(
        instrument_class="unclassified",
        confidence=0.0,
        classifier_version="stub_v0",
    )