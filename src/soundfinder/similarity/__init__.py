"""Recherche de samples similaires (Top-K par similarité cosinus)."""

from soundfinder.similarity.search import (
    SearchError,
    SearchHit,
    SimilaritySearcher,
    VectorIndex,
    normalize_rows,
)

__all__ = [
    "SearchError",
    "SearchHit",
    "SimilaritySearcher",
    "VectorIndex",
    "normalize_rows",
]
