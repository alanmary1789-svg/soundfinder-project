"""Compare HPSS et Demucs sur des morceaux dont on connaît la vraie piste batterie.

Organisation attendue des données (ignorées par Git) :
    data/eval/<morceau>/mixture.wav   le morceau complet
    data/eval/<morceau>/drums.wav     la batterie seule (référence)

Exemple :
    python scripts/evaluate_separation.py data/eval
"""

import argparse
import csv
import time
from pathlib import Path

from soundfinder.separation import DemucsSeparator, HPSSSeparator, load_track
from soundfinder.separation.evaluation import align, sdr

# Pour chaque méthode : le nom de la source qui joue le rôle de "batterie".
DRUM_STEM = {"hpss": "percussive", "demucs": "drums"}


def find_tracks(root: Path) -> list[Path]:
    """Dossiers contenant à la fois un mélange et une référence batterie."""
    return sorted(
        folder
        for folder in root.iterdir()
        if (folder / "mixture.wav").is_file() and (folder / "drums.wav").is_file()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Évalue la séparation de la batterie (SDR).")
    parser.add_argument("root", type=Path, help="Dossier contenant un sous-dossier par morceau.")
    parser.add_argument("--margin", type=float, default=1.0, help="HPSS : sévérité (>= 1).")
    parser.add_argument("--model", default="htdemucs", help="Demucs : nom du modèle.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("workspace/evaluation/separation.csv"),
        help="Fichier CSV des résultats (ignoré par Git).",
    )
    args = parser.parse_args()

    tracks = find_tracks(args.root)
    if not tracks:
        parser.error(f"No folder with mixture.wav and drums.wav found in {args.root}")

    separators = {
        "hpss": HPSSSeparator(margin=args.margin),
        "demucs": DemucsSeparator(model_name=args.model),
    }

    rows = []
    for folder in tracks:
        mixture, rate = load_track(folder / "mixture.wav")
        reference, reference_rate = load_track(folder / "drums.wav")
        for method, separator in separators.items():
            start = time.perf_counter()
            stems = {stem.name: stem for stem in separator.separate(mixture, rate)}
            elapsed = time.perf_counter() - start
            estimate, target = align(stems[DRUM_STEM[method]], reference, reference_rate)
            score = sdr(target, estimate)
            rows.append(
                {"track": folder.name, "method": method, "sdr_db": score, "seconds": elapsed}
            )
            print(f"{folder.name:<30} {method:<7} SDR = {score:6.2f} dB   ({elapsed:.1f} s)")

    print("\nMoyennes :")
    for method in separators:
        scores = [row["sdr_db"] for row in rows if row["method"] == method]
        mean = sum(scores) / len(scores)
        print(f"  {method:<7} SDR moyen = {mean:6.2f} dB sur {len(scores)} morceau(x)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["track", "method", "sdr_db", "seconds"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nRésultats détaillés : {args.output}")


if __name__ == "__main__":
    main()