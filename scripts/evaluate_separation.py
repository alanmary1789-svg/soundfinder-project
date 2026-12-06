"""Compare HPSS et Demucs sur des morceaux dont on connaît la vraie piste batterie.

Organisation attendue des données (ignorées par Git) :
    data/eval/<morceau>/mixture.wav   le morceau complet
    data/eval/<morceau>/drums.wav     la batterie seule (référence)

Exemples :
    python scripts/evaluate_separation.py data/eval
    python scripts/evaluate_separation.py data/eval --methods demucs --device mps
    python scripts/evaluate_separation.py data/eval --methods demucs --model htdemucs_ft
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
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["hpss", "demucs"],
        default=["hpss", "demucs"],
        help="Méthodes à évaluer.",
    )
    parser.add_argument("--margin", type=float, default=1.0, help="HPSS : sévérité (>= 1).")
    parser.add_argument("--model", default="htdemucs", help="Demucs : nom du modèle.")
    parser.add_argument("--device", default="auto", help="Demucs : auto, cpu, mps ou cuda.")
    parser.add_argument("--shifts", type=int, default=0, help="Demucs : décalages moyennés.")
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

    # Pour chaque méthode : le séparateur et une description de son réglage.
    separators = {}
    if "hpss" in args.methods:
        separators["hpss"] = (HPSSSeparator(margin=args.margin), f"margin={args.margin:g}")
    if "demucs" in args.methods:
        demucs = DemucsSeparator(model_name=args.model, device=args.device, shifts=args.shifts)
        # demucs.device indique le matériel réellement utilisé (utile avec "auto").
        separators["demucs"] = (demucs, f"{args.model}/{demucs.device}/shifts={args.shifts}")

    rows = []
    for folder in tracks:
        mixture, rate = load_track(folder / "mixture.wav")
        reference, reference_rate = load_track(folder / "drums.wav")
        for method, (separator, config) in separators.items():
            start = time.perf_counter()
            stems = {stem.name: stem for stem in separator.separate(mixture, rate)}
            elapsed = time.perf_counter() - start
            estimate, target = align(stems[DRUM_STEM[method]], reference, reference_rate)
            score = sdr(target, estimate)
            rows.append(
                {
                    "track": folder.name,
                    "method": method,
                    "config": config,
                    "sdr_db": score,
                    "seconds": elapsed,
                }
            )
            print(f"{folder.name:<30} {method:<7} SDR = {score:6.2f} dB   ({elapsed:.1f} s)")

    print("\nMoyennes :")
    for method, (_, config) in separators.items():
        scores = [row["sdr_db"] for row in rows if row["method"] == method]
        times = [row["seconds"] for row in rows if row["method"] == method]
        print(
            f"  {method:<7} [{config}] SDR moyen = {sum(scores) / len(scores):6.2f} dB, "
            f"temps moyen = {sum(times) / len(times):.1f} s, sur {len(scores)} morceau(x)"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        fieldnames = ["track", "method", "config", "sdr_db", "seconds"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nRésultats détaillés : {args.output}")


if __name__ == "__main__":
    main()