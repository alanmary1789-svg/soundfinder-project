"""Cherche un indice qui distingue les vrais coups de batterie des fuites.

Hypothèse : un faux onset vient d'un autre instrument dont une partie a fui dans
la piste drums. Ce même instrument reste présent dans le reste du morceau
(no_drums = mélange - batterie séparée). Au moment d'un faux onset, la batterie
séparée devrait donc ressembler au reste du morceau ; pour un vrai coup, beaucoup
moins.

Pour chaque onset de la batterie séparée (fichier produit par
evaluate_segmentation.py), on calcule sur une courte fenêtre :
    - wave_corr : corrélation des formes d'onde (batterie séparée / reste) ;
    - spectral_sim : similarité des spectres d'amplitude (cosinus) ;
    - drums_ratio : part de l'énergie du mélange portée par la batterie séparée.
Puis on mesure, pour chaque indice, s'il sépare les onsets retrouvés des faux
onsets (AUC : 0,5 = aucun pouvoir de séparation, 1 = séparation parfaite).

Exemple :
    python scripts/analyze_leaks.py data/eval/musdb18-test
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from soundfinder.separation import load_track, to_channels_first

FEATURES = ["wave_corr", "spectral_sim", "drums_ratio"]


def window_features(drums: np.ndarray, rest: np.ndarray) -> dict[str, float]:
    """Calcule les trois indices sur une fenêtre (signaux mono de même longueur)."""
    eps = 1e-12
    wave_corr = abs(np.sum(drums * rest)) / np.sqrt(np.sum(drums**2) * np.sum(rest**2) + eps)
    taper = np.hanning(drums.size)
    drums_spectrum = np.abs(np.fft.rfft(drums * taper))
    rest_spectrum = np.abs(np.fft.rfft(rest * taper))
    spectral_sim = np.sum(drums_spectrum * rest_spectrum) / (
        np.linalg.norm(drums_spectrum) * np.linalg.norm(rest_spectrum) + eps
    )
    drums_energy = np.sum(drums**2)
    drums_ratio = drums_energy / (drums_energy + np.sum(rest**2) + eps)
    return {
        "wave_corr": float(wave_corr),
        "spectral_sim": float(spectral_sim),
        "drums_ratio": float(drums_ratio),
    }


def auc(positives: list[float], negatives: list[float]) -> float:
    """Probabilité qu'un faux onset ait un indice plus élevé qu'un onset retrouvé."""
    pos = np.asarray(positives)[:, None]
    neg = np.asarray(negatives)[None, :]
    return float(np.mean(pos > neg) + 0.5 * np.mean(pos == neg))


def main() -> None:
    parser = argparse.ArgumentParser(description="Indices de fuite sur les onsets de la batterie.")
    parser.add_argument("root", type=Path, help="Dossier contenant un sous-dossier par morceau.")
    parser.add_argument(
        "--onsets",
        type=Path,
        default=Path("workspace/evaluation/segmentation_onsets.csv"),
        help="CSV des onsets produit par evaluate_segmentation.py.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("workspace/evaluation/drums_estimates"),
        help="Batteries séparées (même dossier que pour evaluate_segmentation.py).",
    )
    parser.add_argument("--window", type=float, default=0.1, help="Durée de la fenêtre (s).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("workspace/evaluation/leak_features.csv"),
        help="CSV des indices calculés pour chaque onset.",
    )
    args = parser.parse_args()

    onsets_by_track = defaultdict(list)
    with args.onsets.open() as file:
        for row in csv.DictReader(file):
            onsets_by_track[row["track"]].append(row)

    rows = []
    for track, onsets in sorted(onsets_by_track.items()):
        mixture, rate = load_track(args.root / track / "mixture.wav")
        drums, drums_rate = load_track(args.cache / f"{track}.wav")
        if drums_rate != rate:
            raise ValueError(f"Sample rates differ for {track}: {rate} vs {drums_rate}")
        # Moyenne des canaux : les indices sont calculés en mono.
        mixture = to_channels_first(mixture).mean(axis=0)
        drums = to_channels_first(drums).mean(axis=0)
        length = min(mixture.size, drums.size)
        mixture, drums = mixture[:length], drums[:length]
        rest = mixture - drums
        size = int(args.window * rate)
        for onset in onsets:
            start = int(float(onset["time_s"]) * rate)
            if start + size > length:
                continue
            features = window_features(drums[start : start + size], rest[start : start + size])
            rows.append(
                {
                    "track": track,
                    "time_s": onset["time_s"],
                    "matched": onset["matched"] == "True",
                    "estimated_class": onset["estimated_class"],
                    **features,
                }
            )

    true_rows = [r for r in rows if r["matched"]]
    false_rows = [r for r in rows if not r["matched"]]
    print(f"{len(true_rows)} onsets retrouvés, {len(false_rows)} faux onsets\n")
    print(f"{'indice':<14}{'médiane vrais':>15}{'médiane faux':>15}{'AUC':>8}")
    for name in FEATURES:
        true_values = [r[name] for r in true_rows]
        false_values = [r[name] for r in false_rows]
        print(
            f"{name:<14}{np.median(true_values):>15.3f}{np.median(false_values):>15.3f}"
            f"{auc(false_values, true_values):>8.2f}"
        )
    print("\nAUC > 0,5 : l'indice est plus élevé pour les faux onsets ;")
    print("AUC < 0,5 : il est plus élevé pour les vrais coups (lire alors 1 - AUC).")

    print("\nSeuil choisi pour ne perdre qu'une petite part des vrais coups :")
    for name in FEATURES:
        true_values = np.array([r[name] for r in true_rows])
        false_values = np.array([r[name] for r in false_rows])
        # Sens du rejet : du côté où se trouvent les faux onsets.
        flip = auc(list(false_values), list(true_values)) < 0.5
        print(f"  {name}")
        for lost in (0.01, 0.02, 0.05, 0.10):
            threshold = np.quantile(true_values, lost if flip else 1 - lost)
            removed = false_values < threshold if flip else false_values > threshold
            sign = "<" if flip else ">"
            print(
                f"    rejet si {sign} {threshold:6.3f} : {lost:4.0%} des vrais coups perdus, "
                f"{np.mean(removed):6.1%} des faux onsets rejetés"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nIndices par onset : {args.output}")


if __name__ == "__main__":
    main()
