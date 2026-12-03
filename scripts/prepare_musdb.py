"""Prépare les morceaux de test de MUSDB18 pour `evaluate_separation.py`.

Télécharge si besoin la version d'extraits de 7 s de MUSDB18 (environ 140 Mo),
puis écrit, pour chaque morceau de la partie test :
    data/eval/musdb18-test/<morceau>/mixture.wav
    data/eval/musdb18-test/<morceau>/drums.wav

Seule la partie "test" est utilisée : le modèle htdemucs a été entraîné sur la
partie "train", l'évaluer dessus surestimerait ses performances.

Exemple :
    python scripts/prepare_musdb.py
"""

import argparse
from pathlib import Path

import musdb
import numpy as np
import soundfile as sf

# En dessous de ce niveau (RMS), la batterie est considérée comme absente :
# le SDR n'aurait pas de sens sur une référence silencieuse.
MIN_DRUMS_RMS = 1e-3


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporte la partie test de MUSDB18 en WAV.")
    parser.add_argument(
        "--musdb-root",
        type=Path,
        default=Path("data/MUSDB18-7"),
        help="Dossier du jeu de données (téléchargé ici s'il est absent).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/musdb18-test"),
        help="Dossier de sortie (un sous-dossier par morceau).",
    )
    args = parser.parse_args()

    database = musdb.DB(root=str(args.musdb_root), download=True, subsets="test")
    print(f"{len(database)} morceaux dans la partie test.")

    exported, skipped = 0, 0
    for track in database:
        drums = track.targets["drums"].audio
        if np.sqrt(np.mean(drums**2)) < MIN_DRUMS_RMS:
            print(f"  ignoré (batterie absente) : {track.name}")
            skipped += 1
            continue

        folder = args.output / track.name
        folder.mkdir(parents=True, exist_ok=True)
        # musdb fournit des tableaux (échantillons, canaux), le format attendu par soundfile.
        sf.write(folder / "mixture.wav", track.audio, track.rate, subtype="FLOAT")
        sf.write(folder / "drums.wav", drums, track.rate, subtype="FLOAT")
        exported += 1

    print(f"{exported} morceaux exportés dans {args.output} ({skipped} ignorés).")


if __name__ == "__main__":
    main()