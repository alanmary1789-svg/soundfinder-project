"""Export classified drum one-shots and their analysis metadata."""

import csv
from collections.abc import Sequence
from pathlib import Path

import soundfile as sf

from .drum_pipeline import DrumHitAnalysis


def save_drum_analyses(
    analyses: Sequence[DrumHitAnalysis],
    output_dir: str | Path,
) -> Path:
    """Save every analyzed one-shot and a CSV catalog, returning the catalog path.

    Filenames identify numbered hi-hat variants and, for cleaned percussion,
    which variant was subtracted.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    catalog_path = directory / "one_shots.csv"
    fieldnames = [
        "event_number",
        "start_time_seconds",
        "instrument",
        "classification_note",
        "hihat_type_id",
        "subtracted_hihat_type_id",
        "template_event_number",
        "correlation",
        "gain",
        "lag_ms",
        "original_filename",
        "cleaned_filename",
    ]

    with catalog_path.open("w", newline="", encoding="utf-8") as catalog_file:
        writer = csv.DictWriter(catalog_file, fieldnames=fieldnames)
        writer.writeheader()
        for event_number, analysis in enumerate(analyses, start=1):
            segment = analysis.segment
            filename_parts = [
                f"{event_number:03d}",
                f"{segment.start_time:07.3f}s",
                analysis.instrument.value,
            ]
            if analysis.hihat_type_id is not None:
                filename_parts[-1] += f"_type_{analysis.hihat_type_id:02d}"
            original_filename = "_".join(filename_parts) + ".wav"
            sf.write(
                directory / original_filename,
                segment.samples.T,
                segment.sample_rate,
                subtype="FLOAT",
            )
            subtraction = analysis.subtraction
            cleaned_filename = ""
            if analysis.subtracted_hihat_type_id is not None:
                cleaned_filename = (
                    f"{'_'.join(filename_parts)}_minus_hihat_type_"
                    f"{analysis.subtracted_hihat_type_id:02d}.wav"
                )
                sf.write(
                    directory / cleaned_filename,
                    analysis.samples.T,
                    segment.sample_rate,
                    subtype="FLOAT",
                )
            writer.writerow(
                {
                    "event_number": event_number,
                    "start_time_seconds": f"{segment.start_time:.3f}",
                    "instrument": analysis.instrument.value,
                    "classification_note": analysis.classification_note or "",
                    "hihat_type_id": analysis.hihat_type_id or "",
                    "subtracted_hihat_type_id": analysis.subtracted_hihat_type_id or "",
                    "template_event_number": (
                        analysis.hihat_template_index + 1
                        if analysis.hihat_template_index is not None
                        else ""
                    ),
                    "correlation": (
                        f"{subtraction.correlation:.6f}" if subtraction is not None else ""
                    ),
                    "gain": f"{subtraction.gain:.6f}" if subtraction is not None else "",
                    "lag_ms": (
                        f"{subtraction.lag_seconds * 1000:.3f}"
                        if subtraction is not None
                        else ""
                    ),
                    "original_filename": original_filename,
                    "cleaned_filename": cleaned_filename,
                }
            )

    return catalog_path
