"""Recherche des samples les plus proches par similarité cosinus (Top-K).

Le moteur travaille sur les vecteurs déjà enregistrés par l'indexeur dans
`SampleDatabase`. Pour une version de features (`dsp_v1`, `embed_v1`...) et,
éventuellement, une classe d'instrument, il charge une fois la matrice des
vecteurs, la normalise, puis répond à chaque requête par un produit matriciel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from soundfinder.storage import SampleDatabase, SampleRecord


class SearchError(ValueError):
    """Erreur de recherche : requête invalide ou dimensions incompatibles."""


@dataclass(frozen=True)
class SearchHit:
    """Un résultat de recherche : identifiant du sample, score et rang (1 = meilleur)."""

    sample_id: int
    score: float
    rank: int


def normalize_rows(vectors: NDArray[np.floating]) -> NDArray[np.float32]:
    """Normalise chaque ligne en norme L2 ; une ligne nulle reste nulle (score 0)."""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2:
        raise SearchError(f"Expected a 2D matrix, got shape {matrix.shape}.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


def _prepare_query(query: NDArray[np.floating], dim: int) -> NDArray[np.float32]:
    """Vérifie la requête (1D, finie, non nulle, bonne dimension) et la normalise."""
    vector = np.asarray(query, dtype=np.float32)
    if vector.ndim != 1:
        raise SearchError(f"The query must be a 1D vector, got shape {vector.shape}.")
    if vector.shape[0] != dim:
        raise SearchError(f"Query dimension {vector.shape[0]} differs from index dimension {dim}.")
    if not np.all(np.isfinite(vector)):
        raise SearchError("The query contains NaN or infinite values.")
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise SearchError("The query vector is null: its cosine similarity is undefined.")
    return vector / norm


class VectorIndex:
    """Matrice de vecteurs normalisés, prête pour des recherches répétées.

    `sample_ids[i]` est l'identifiant du sample dont le vecteur est la ligne `i`.
    """

    def __init__(self, sample_ids: list[int], vectors: NDArray[np.floating]) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if not sample_ids:
            matrix = np.empty((0, 0), dtype=np.float32)
        elif matrix.ndim != 2 or matrix.shape[0] != len(sample_ids):
            raise SearchError(
                f"{len(sample_ids)} identifiers for a matrix of shape {matrix.shape}."
            )
        elif not np.all(np.isfinite(matrix)):
            raise SearchError("The index contains NaN or infinite values.")
        self.sample_ids = np.asarray(sample_ids, dtype=np.int64)
        self.matrix = normalize_rows(matrix) if matrix.size else matrix

    @classmethod
    def from_database(
        cls,
        db: SampleDatabase,
        feature_version: str,
        instrument_class: str | None = None,
    ) -> VectorIndex:
        """Charge les vecteurs d'une version (et d'une classe) depuis la base."""
        sample_ids, vectors = db.fetch_vectors(feature_version, instrument_class)
        return cls(sample_ids, vectors)

    def __len__(self) -> int:
        return int(self.sample_ids.shape[0])

    @property
    def dim(self) -> int:
        """Dimension des vecteurs (0 pour un index vide)."""
        return int(self.matrix.shape[1]) if len(self) else 0

    def search(self, query: NDArray[np.floating], k: int = 10) -> list[SearchHit]:
        """Renvoie les `k` samples les plus proches, du meilleur au moins bon.

        À score égal, le plus petit identifiant passe en premier : le résultat est
        reproductible.
        """
        if k <= 0:
            raise SearchError(f"k must be positive, got {k}.")
        if len(self) == 0:
            return []
        vector = _prepare_query(query, self.dim)
        scores = self.matrix @ vector
        k = min(k, len(self))
        # argpartition isole les k meilleurs en O(N), sans trier toute la matrice.
        candidates = np.argpartition(-scores, k - 1)[:k]
        # Tri final des k candidats : score décroissant, puis identifiant croissant.
        order = np.lexsort((self.sample_ids[candidates], -scores[candidates]))
        best = candidates[order]
        return [
            SearchHit(sample_id=int(self.sample_ids[i]), score=float(scores[i]), rank=rank)
            for rank, i in enumerate(best, start=1)
        ]


class SimilaritySearcher:
    """Moteur de recherche branché sur la base de samples.

    Les index sont chargés à la première recherche, puis gardés en mémoire par
    couple (version de features, classe). Après une réindexation, appeler
    `clear_cache()` pour relire la base.
    """

    def __init__(self, db: SampleDatabase) -> None:
        self.db = db
        self._indexes: dict[tuple[str, str | None], VectorIndex] = {}

    def index(self, feature_version: str, instrument_class: str | None = None) -> VectorIndex:
        """Renvoie l'index d'une version et d'une classe, en le chargeant si besoin."""
        key = (feature_version, instrument_class)
        if key not in self._indexes:
            self._indexes[key] = VectorIndex.from_database(
                self.db, feature_version, instrument_class
            )
        return self._indexes[key]

    def clear_cache(self) -> None:
        """Oublie les index chargés (à appeler après une réindexation)."""
        self._indexes.clear()

    def search(
        self,
        query: NDArray[np.floating],
        feature_version: str,
        instrument_class: str | None = None,
        k: int = 10,
    ) -> list[SearchHit]:
        """Top-K des samples indexés les plus proches de `query`."""
        return self.index(feature_version, instrument_class).search(query, k)

    def search_records(
        self,
        query: NDArray[np.floating],
        feature_version: str,
        instrument_class: str | None = None,
        k: int = 10,
    ) -> list[tuple[SearchHit, SampleRecord]]:
        """Comme `search`, avec les métadonnées de chaque sample (chemin, classe...)."""
        hits = self.search(query, feature_version, instrument_class, k)
        records = {
            record.id: record
            for record in self.db.get_samples_by_ids([hit.sample_id for hit in hits])
        }
        return [(hit, records[hit.sample_id]) for hit in hits if hit.sample_id in records]
