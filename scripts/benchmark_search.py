"""Mesure le temps de la recherche Top-K sur une banque simulée.

Objectif du System Design : un Top-10 en moins de 1 s sur 10 000 samples.

Les vecteurs sont aléatoires (la qualité des résultats n'est pas mesurée ici,
seulement le temps). Deux mesures par dimension :
    - « index » : recherche sur la matrice déjà en mémoire (`VectorIndex.search`) ;
    - « base » : chaîne complète sur une base SQLite en mémoire, avec chargement de
      l'index à la première requête et relecture des métadonnées
      (`SimilaritySearcher.search_records`).

Exemples :
    python scripts/benchmark_search.py
    python scripts/benchmark_search.py --samples 10000 --dims 32 512 2048 --queries 200
"""

import argparse
import time

import numpy as np

from soundfinder.similarity import SimilaritySearcher, VectorIndex
from soundfinder.storage import SampleDatabase, SampleRecord

BUDGET_SECONDS = 1.0
CLASSES = ("kick", "snare", "closed_hihat", "unknown")


def percentiles_ms(durations: list[float]) -> str:
    """Résume une liste de durées (s) : médiane, p95 et maximum, en millisecondes."""
    values = np.asarray(durations) * 1000.0
    return (
        f"médiane {np.median(values):7.2f} ms | p95 {np.percentile(values, 95):7.2f} ms"
        f" | max {values.max():7.2f} ms"
    )


def fill_database(db: SampleDatabase, vectors: np.ndarray, version: str) -> None:
    """Enregistre un sample fictif et son vecteur pour chaque ligne de `vectors`."""
    for i, vector in enumerate(vectors):
        sample_id = db.upsert_sample(
            SampleRecord(
                file_path=f"/banque/sample_{i:05d}.wav",
                file_size=1000,
                mtime_ns=1,
                format="wav",
                instrument_class=CLASSES[i % len(CLASSES)],
            )
        )
        db.upsert_vector(sample_id, vector, version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mesure le temps de la recherche Top-K.")
    parser.add_argument("--samples", type=int, default=10_000, help="Taille de la banque.")
    parser.add_argument(
        "--dims", type=int, nargs="+", default=[32, 512], help="Dimensions des vecteurs."
    )
    parser.add_argument("--queries", type=int, default=100, help="Nombre de requêtes.")
    parser.add_argument("--k", type=int, default=10, help="Nombre de résultats par requête.")
    parser.add_argument("--seed", type=int, default=0, help="Graine du générateur aléatoire.")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    print(
        f"Banque simulée : {args.samples} samples, {args.queries} requêtes, Top-{args.k}, "
        f"budget {BUDGET_SECONDS:.0f} s par recherche\n"
    )

    verdicts = []
    for dim in args.dims:
        version = f"bench_{dim}"
        vectors = rng.normal(size=(args.samples, dim)).astype(np.float32)
        queries = rng.normal(size=(args.queries, dim)).astype(np.float32)
        print(f"== Dimension {dim}")

        # 1. Recherche sur la matrice déjà en mémoire.
        start = time.perf_counter()
        index = VectorIndex(list(range(1, args.samples + 1)), vectors)
        print(f"  construction de l'index : {(time.perf_counter() - start) * 1000:7.2f} ms")
        durations = []
        for query in queries:
            start = time.perf_counter()
            index.search(query, args.k)
            durations.append(time.perf_counter() - start)
        print(f"  recherche (index)       : {percentiles_ms(durations)}")

        # 2. Chaîne complète sur une base SQLite en mémoire.
        with SampleDatabase(":memory:") as db:
            start = time.perf_counter()
            fill_database(db, vectors, version)
            print(f"  remplissage de la base  : {time.perf_counter() - start:7.2f} s (hors budget)")
            searcher = SimilaritySearcher(db)

            start = time.perf_counter()
            searcher.index(version)
            print(f"  chargement de l'index   : {(time.perf_counter() - start) * 1000:7.2f} ms")
            searcher.clear_cache()

            durations = []
            for query in queries:
                start = time.perf_counter()
                searcher.search_records(query, version, k=args.k)
                durations.append(time.perf_counter() - start)
            first = durations[0]
            print(f"  1re requête (chargement): {first * 1000:7.2f} ms")
            print(f"  recherche (base)        : {percentiles_ms(durations[1:] or durations)}")

            start = time.perf_counter()
            searcher.search_records(queries[0], version, instrument_class="kick", k=args.k)
            print(
                f"  avec filtre de classe   : {(time.perf_counter() - start) * 1000:7.2f} ms "
                "(1re requête, chargement compris)"
            )

        worst = max(first, float(np.percentile(durations, 95)))
        verdicts.append((dim, worst))
        print()

    print("Bilan (pire cas entre la 1re requête et le p95) :")
    for dim, worst in verdicts:
        status = "OK" if worst < BUDGET_SECONDS else "HORS BUDGET"
        print(f"  dimension {dim:5d} : {worst * 1000:8.2f} ms -> {status}")


if __name__ == "__main__":
    main()
