"""Mesure l'effet de la séparation sur la segmentation et la classification des coups.

Pour chaque morceau, on compare les onsets détectés sur la batterie séparée par
Demucs à ceux détectés sur la vraie batterie (référence MUSDB18) :
    - onset retrouvé : un onset de la référence existe à moins de --tolerance ;
    - faux onset : onset de la batterie séparée sans équivalent dans la référence
      (fuite d'un autre instrument ou artefact de séparation) ;
    - onset manqué : onset de la référence absent de la batterie séparée.
Chaque coup est ensuite classé par les règles acoustiques (kick, snare, hi-hat,
unknown), pour savoir en quoi se transforment les faux onsets.

Remarque : la référence n'est pas annotée à la main ; ses onsets sont détectés
par la même fonction. On mesure donc ce que la séparation change, pas la
qualité absolue de la détection d'onsets.

Organisation attendue (comme pour evaluate_separation.py) :
    data/eval/musdb18-test/<morceau>/mixture.wav
    data/eval/musdb18-test/<morceau>/drums.wav

Exemples :
    python scripts/evaluate_segmentation.py data/eval/musdb18-test
    python scripts/evaluate_segmentation.py data/eval/musdb18-test --export-false
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from soundfinder.classification import classify_drum_hit
from soundfinder.classification.drum_pipeline import MIN_CLASSIFICATION_DURATION_SECONDS
from soundfinder.separation import (
    DemucsSeparator,
    detect_onsets,
    load_track,
    segment_by_onsets,
    to_channels_first,
)

# Classes possibles d'un coup ; "short" = fenêtre trop courte pour être classée.
CLASSES = ["kick", "snare", "closed_hihat", "unknown", "short"]


def find_tracks(root: Path) -> list[Path]:
    """Dossiers contenant à la fois un mélange et une référence batterie."""
    return sorted(
        folder
        for folder in root.iterdir()
        if (folder / "mixture.wav").is_file() and (folder / "drums.wav").is_file()
    )


def estimated_drums(
    folder: Path, cache_dir: Path, separator: DemucsSeparator | None
) -> tuple[np.ndarray, int]:
    """Renvoie la batterie séparée par Demucs, en la mettant en cache sur le disque."""
    cached = cache_dir / f"{folder.name}.wav"
    if cached.is_file():
        return load_track(cached)
    if separator is None:
        raise FileNotFoundError(f"No cached estimate for {folder.name} and Demucs is disabled.")
    mixture, rate = load_track(folder / "mixture.wav")
    stems = {stem.name: stem for stem in separator.separate(mixture, rate)}
    drums = stems["drums"]
    cached.parent.mkdir(parents=True, exist_ok=True)
    sf.write(cached, drums.samples.T, drums.sample_rate, subtype="FLOAT")
    return drums.samples, drums.sample_rate


def onsets_and_classes(samples: np.ndarray, rate: int) -> tuple[np.ndarray, list[str]]:
    """Détecte les onsets, découpe une fenêtre après chacun et la classe."""
    audio = to_channels_first(samples)
    # np.unique trie et retire les doublons éventuels (segment_by_onsets les refuse).
    times = np.unique(detect_onsets(audio, rate))
    times = times[times < audio.shape[1] / rate]
    classes = []
    for segment in segment_by_onsets(audio, rate, times):
        if segment.duration_after_onset < MIN_CLASSIFICATION_DURATION_SECONDS:
            classes.append("short")
        else:
            classes.append(classify_drum_hit(segment.samples, rate).value)
    return times, classes


def match_onsets(reference: np.ndarray, estimate: np.ndarray, tolerance: float) -> dict[int, int]:
    """Associe chaque onset estimé à au plus un onset de référence (le plus proche d'abord).

    Renvoie {indice estimé: indice référence} pour les paires à moins de `tolerance` s.
    """
    pairs = sorted(
        (abs(e - r), i, j)
        for i, e in enumerate(estimate)
        for j, r in enumerate(reference)
        if abs(e - r) <= tolerance
    )
    matched: dict[int, int] = {}
    used_reference: set[int] = set()
    for _, i, j in pairs:
        if i not in matched and j not in used_reference:
            matched[i] = j
            used_reference.add(j)
    return matched


def ratio(numerator: int, denominator: int) -> float:
    """Division qui renvoie 0 au lieu d'échouer sur un dénominateur nul."""
    return numerator / denominator if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évalue la segmentation et la classification sur la batterie séparée."
    )
    parser.add_argument("root", type=Path, help="Dossier contenant un sous-dossier par morceau.")
    parser.add_argument("--model", default="htdemucs", help="Demucs : nom du modèle.")
    parser.add_argument("--device", default="auto", help="Demucs : auto, cpu, mps ou cuda.")
    parser.add_argument(
        "--tolerance", type=float, default=0.05, help="Écart maximal entre deux onsets (s)."
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("workspace/evaluation/drums_estimates"),
        help="Dossier des batteries séparées, réutilisées d'une exécution à l'autre.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("workspace/evaluation/segmentation.csv"),
        help="CSV des résultats par morceau (un second CSV liste chaque onset).",
    )
    parser.add_argument(
        "--export-false",
        action="store_true",
        help="Écrit chaque faux onset en WAV dans workspace/evaluation/false_onsets/.",
    )
    args = parser.parse_args()

    tracks = find_tracks(args.root)
    if not tracks:
        parser.error(f"No folder with mixture.wav and drums.wav found in {args.root}")

    # Demucs n'est chargé que si une batterie séparée manque dans le cache.
    missing = [t for t in tracks if not (args.cache / f"{t.name}.wav").is_file()]
    separator = DemucsSeparator(model_name=args.model, device=args.device) if missing else None

    track_rows, onset_rows = [], []
    for folder in tracks:
        reference, reference_rate = load_track(folder / "drums.wav")
        estimate, estimate_rate = estimated_drums(folder, args.cache, separator)

        reference_times, reference_classes = onsets_and_classes(reference, reference_rate)
        estimate_times, estimate_classes = onsets_and_classes(estimate, estimate_rate)
        matched = match_onsets(reference_times, estimate_times, args.tolerance)

        true_positives = len(matched)
        false_positives = len(estimate_times) - true_positives
        false_negatives = len(reference_times) - true_positives
        precision = ratio(true_positives, len(estimate_times))
        recall = ratio(true_positives, len(reference_times))
        f1 = ratio(2 * precision * recall, precision + recall)
        same_class = sum(estimate_classes[i] == reference_classes[j] for i, j in matched.items())
        false_classes = Counter(
            estimate_classes[i] for i in range(len(estimate_times)) if i not in matched
        )

        row = {
            "track": folder.name,
            "reference_onsets": len(reference_times),
            "estimated_onsets": len(estimate_times),
            "matched": true_positives,
            "false_onsets": false_positives,
            "missed_onsets": false_negatives,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "same_class_ratio": ratio(same_class, true_positives),
        }
        row.update({f"false_{name}": false_classes.get(name, 0) for name in CLASSES})
        track_rows.append(row)

        for i, time in enumerate(estimate_times):
            onset_rows.append(
                {
                    "track": folder.name,
                    "time_s": round(float(time), 4),
                    "matched": i in matched,
                    "estimated_class": estimate_classes[i],
                    "reference_class": reference_classes[matched[i]] if i in matched else "",
                }
            )

        if args.export_false and false_positives:
            export_dir = args.output.parent / "false_onsets" / folder.name
            export_dir.mkdir(parents=True, exist_ok=True)
            audio = to_channels_first(estimate)
            false_times = [t for i, t in enumerate(estimate_times) if i not in matched]
            false_labels = [c for i, c in enumerate(estimate_classes) if i not in matched]
            segments = segment_by_onsets(audio, estimate_rate, estimate_times)
            false_segments = [s for i, s in enumerate(segments) if i not in matched]
            for time, label, segment in zip(false_times, false_labels, false_segments, strict=True):
                path = export_dir / f"{time:07.3f}s_{label}.wav"
                sf.write(path, segment.samples.T, estimate_rate, subtype="FLOAT")

        print(
            f"{folder.name:<45} onsets réf. {len(reference_times):3d}  "
            f"estimés {len(estimate_times):3d}  faux {false_positives:3d}  "
            f"manqués {false_negatives:3d}  F1 = {f1:.2f}"
        )

    # Totaux sur tous les morceaux (chaque onset compte autant).
    counts = [key for key in track_rows[0] if key not in {"track", "precision", "recall", "f1"}]
    counts.remove("same_class_ratio")
    total = {key: sum(row[key] for row in track_rows) for key in counts}
    precision = ratio(total["matched"], total["estimated_onsets"])
    recall = ratio(total["matched"], total["reference_onsets"])
    f1 = ratio(2 * precision * recall, precision + recall)
    same_class = sum(row["same_class_ratio"] * row["matched"] for row in track_rows)
    print(f"\nSur {len(track_rows)} morceaux (tolérance {args.tolerance * 1000:.0f} ms) :")
    print(f"  onsets de référence : {total['reference_onsets']}")
    print(f"  onsets estimés      : {total['estimated_onsets']}")
    print(f"  précision = {precision:.3f}, rappel = {recall:.3f}, F1 = {f1:.3f}")
    print(f"  même classe sur les onsets retrouvés : {ratio(same_class, total['matched']):.1%}")
    print("  classes des faux onsets :")
    for name in CLASSES:
        count = total[f"false_{name}"]
        print(f"    {name:<13} {count:5d}  ({ratio(count, total['false_onsets']):.1%})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(track_rows[0]))
        writer.writeheader()
        writer.writerows(track_rows)
    onsets_path = args.output.with_name(args.output.stem + "_onsets.csv")
    with onsets_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(onset_rows[0]))
        writer.writeheader()
        writer.writerows(onset_rows)
    print(f"\nRésultats : {args.output} et {onsets_path}")


if __name__ == "__main__":
    main()
