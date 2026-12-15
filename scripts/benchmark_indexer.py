"""Mesure l'indexation d'une banque locale et extrapole le temps à 10 000 samples.

Ce script utilise les implementations temporaires des bouchons tant que le
decodeur et l'encodeur de production ne sont pas raccordes.
"""

import argparse
import platform
from pathlib import Path

from soundfinder.indexing import create_library_indexer
from soundfinder.indexing.contracts import stub_encode, stub_load_audio
from soundfinder.storage import SampleDatabase

SAMPLE_TARGET = 10_000


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark l'indexation locale.")
    parser.add_argument("library", type=Path, help="Dossier contenant les samples.")
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("workspace/indexer_benchmark.sqlite"),
        help="Base SQLite temporaire ou persistante.",
    )
    args = parser.parse_args()

    args.database.parent.mkdir(parents=True, exist_ok=True)
    with SampleDatabase(args.database) as db:
        indexer = create_library_indexer(
            db=db,
            decoder=stub_load_audio,
            encoder=stub_encode,
        )
        report = indexer.index_directory(args.library)

    print(f"Machine : {platform.platform()}")
    print(f"Echantillon reel : {report.scanned} fichier(s)")
    print(f"Indexes : {report.indexed}")
    print(f"Deja a jour : {report.skipped}")
    print(f"Erreurs : {report.errors}")
    print(f"Temps total : {report.elapsed_seconds:.3f} s")
    print(f"  decouverte : {report.discovery_seconds:.3f} s")
    print(f"  decodage : {report.decode_seconds:.3f} s")
    print(f"  encodage : {report.encode_seconds:.3f} s")
    print(f"  classification : {report.classification_seconds:.3f} s")
    print(f"  stockage : {report.storage_seconds:.3f} s")
    print(f"  nettoyage : {report.cleanup_seconds:.3f} s")

    if report.scanned:
        estimate = report.elapsed_seconds * SAMPLE_TARGET / report.scanned
        print(
            f"Extrapolation lineaire a {SAMPLE_TARGET} samples : "
            f"{estimate:.1f} s"
        )
    else:
        print(f"Extrapolation a {SAMPLE_TARGET} samples impossible : corpus vide.")


if __name__ == "__main__":
    main()
