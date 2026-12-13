"""Embedding audio pré-entraîné `embed_v1` : CLAP (LAION), 512 dimensions.

Le modèle `laion/clap-htsat-unfused` transforme un one-shot en un vecteur de 512
valeurs, normalisé en norme L2 : deux sons qui se ressemblent ont des vecteurs
proches au sens du cosinus. Choix justifié par l'exploration de l'Issue #27
(`scripts/explore_embeddings.py`) : sur 99 one-shots étiquetés, le plus proche
voisin est de la même classe dans 84 % des cas, contre 54 % pour des MFCC.

Le modèle demande PyTorch et `transformers`, déclarés comme dépendance optionnelle :
    python -m pip install -e ".[embeddings]"
Ses poids (environ 600 Mo) sont téléchargés depuis Hugging Face au premier usage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import librosa
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from soundfinder.indexing.contracts import AudioData

CLAP_MODEL_NAME = "laion/clap-htsat-unfused"
FEATURE_VERSION = "embed_v1"
EMBEDDING_DIM = 512
CLAP_SAMPLE_RATE = 48_000
# CLAP traite au plus 10 s ; on coupe nous-mêmes pour garder un résultat reproductible
# (au-delà, le modèle tirerait un extrait au hasard).
MAX_DURATION_SECONDS = 10.0
PADDING_MODES = ("repeatpad", "repeat", "pad")


class EmbeddingError(ValueError):
    """Erreur de calcul d'embedding : entrée invalide ou dépendance manquante."""


def to_mono(samples: NDArray[np.floating]) -> NDArray[np.float32]:
    """Ramène un signal `(n,)` ou `(canaux, n)` à une seule voie `(n,)`."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=0)
    elif audio.ndim != 1:
        raise EmbeddingError(f"Expected a (n,) or (channels, n) signal, got shape {audio.shape}.")
    return audio


def resolve_device(torch, device: str) -> str:
    """auto : carte NVIDIA (cuda), sinon puce graphique d'un Mac (mps), sinon processeur."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ClapEncoder:
    """Encodeur `embed_v1` : un one-shot devient un vecteur CLAP normalisé de 512 valeurs.

    Une instance s'appelle comme une fonction sur un `AudioData` : c'est le
    `FeatureEncoder` attendu par l'indexeur (`indexing/contracts.py`).
    """

    feature_version = FEATURE_VERSION
    dim = EMBEDDING_DIM
    sample_rate = CLAP_SAMPLE_RATE

    def __init__(
        self,
        device: str = "auto",
        padding: str = "repeatpad",
        model=None,
        feature_extractor=None,
    ) -> None:
        if padding not in PADDING_MODES:
            raise EmbeddingError(f"Unknown padding {padding!r}; expected one of {PADDING_MODES}.")
        try:
            import torch
            from transformers import ClapFeatureExtractor, ClapModel
        except ImportError as error:
            raise EmbeddingError(
                'CLAP needs the optional dependencies: python -m pip install -e ".[embeddings]"'
            ) from error

        self._torch = torch
        self.padding = padding
        self.device = resolve_device(torch, device)
        self.feature_extractor = feature_extractor or ClapFeatureExtractor.from_pretrained(
            CLAP_MODEL_NAME
        )
        model = model or ClapModel.from_pretrained(CLAP_MODEL_NAME)
        self.model = model.to(self.device).eval()

    def encode_array(self, samples: NDArray[np.floating], sample_rate: int) -> NDArray[np.float32]:
        """Embedding d'un signal `(n,)` ou `(canaux, n)` de fréquence quelconque."""
        if sample_rate <= 0:
            raise EmbeddingError(f"Invalid sample rate: {sample_rate}.")
        audio = to_mono(samples)
        if audio.size == 0:
            raise EmbeddingError("The signal is empty.")
        if not np.all(np.isfinite(audio)):
            raise EmbeddingError("The signal contains NaN or infinite values.")
        if sample_rate != self.sample_rate:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.sample_rate)
        audio = audio[: round(MAX_DURATION_SECONDS * self.sample_rate)]

        # Modèle « unfused » : une seule vue du spectrogramme ; les sons courts sont
        # complétés jusqu'à 10 s selon `padding` (répétition par défaut, comme à
        # l'entraînement de CLAP).
        inputs = self.feature_extractor(
            audio,
            sampling_rate=self.sample_rate,
            padding=self.padding,
            truncation="rand_trunc",
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self._torch.inference_mode():
            output = self.model.get_audio_features(**inputs)
        # Selon la version de transformers : un tenseur, ou une sortie avec `pooler_output`.
        features = output if isinstance(output, self._torch.Tensor) else output.pooler_output
        vector = features[0].float().cpu().numpy()

        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm == 0.0:
            raise EmbeddingError("The model returned a null or invalid embedding.")
        return (vector / norm).astype(np.float32)

    def encode(self, audio: AudioData) -> NDArray[np.float32]:
        """Embedding d'un `AudioData` (signal et fréquence d'échantillonnage)."""
        return self.encode_array(audio.samples, audio.sample_rate)

    def __call__(self, audio: AudioData) -> NDArray[np.float32]:
        return self.encode(audio)
