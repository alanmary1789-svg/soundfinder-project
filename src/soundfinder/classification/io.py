"""Export classified drum one-shots and their analysis metadata."""

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import soundfile as sf

from soundfinder.separation import SeparationError, to_channels_first

from .drum_pipeline import DrumHitAnalysis
from .drum_rules import DrumInstrument


def save_drum_analyses(
    analyses: Sequence[DrumHitAnalysis],
    output_dir: str | Path,
) -> Path:
    """Save every analyzed one-shot and a CSV catalog, returning the catalog path.

    Filenames identify numbered kick, snare, and hi-hat types and, for cleaned
    percussion, which hi-hat variant was subtracted. Also export an audible
    representative one-shot and summary for each detected type.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    catalog_path = directory / "one_shots.csv"
    fieldnames = [
        "event_number",
        "start_time_seconds",
        "segment_start_time_seconds",
        "instrument",
        "classification_note",
        "kick_type_id",
        "snare_type_id",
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
            onset_time = (
                segment.start_time if segment.onset_time is None else segment.onset_time
            )
            filename_parts = [
                f"{event_number:03d}",
                f"{onset_time:07.3f}s",
                analysis.instrument.value,
            ]
            type_id = {
                DrumInstrument.KICK: analysis.kick_type_id,
                DrumInstrument.SNARE: analysis.snare_type_id,
                DrumInstrument.CLOSED_HIHAT: analysis.hihat_type_id,
            }.get(analysis.instrument)
            if type_id is not None:
                filename_parts[-1] += f"_type_{type_id:02d}"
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
                    "start_time_seconds": f"{onset_time:.3f}",
                    "segment_start_time_seconds": f"{segment.start_time:.3f}",
                    "instrument": analysis.instrument.value,
                    "classification_note": analysis.classification_note or "",
                    "kick_type_id": analysis.kick_type_id or "",
                    "snare_type_id": analysis.snare_type_id or "",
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

    save_drum_type_representatives(analyses, directory)
    return catalog_path


def save_drum_type_representatives(
    analyses: Sequence[DrumHitAnalysis],
    output_dir: str | Path,
) -> list[Path]:
    """Save a normalized representative hit and summary for each sound type."""
    instrument_details = {
        DrumInstrument.KICK: ("kick", "Le kick du morceau est :"),
        DrumInstrument.SNARE: ("snare", "La snare du morceau est :"),
        DrumInstrument.CLOSED_HIHAT: ("hihat", "Le hi-hat du morceau est :"),
    }
    groups: dict[tuple[DrumInstrument, int], list[tuple[int, DrumHitAnalysis]]] = {}
    for event_number, analysis in enumerate(analyses, start=1):
        type_id = {
            DrumInstrument.KICK: analysis.kick_type_id,
            DrumInstrument.SNARE: analysis.snare_type_id,
            DrumInstrument.CLOSED_HIHAT: analysis.hihat_type_id,
        }.get(analysis.instrument)
        if type_id is not None:
            groups.setdefault((analysis.instrument, type_id), []).append(
                (event_number, analysis)
            )

    directory = Path(output_dir)
    representative_dir = directory / "type_representatives"
    representative_dir.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "sound_types.csv"
    report_path = directory / "sound_types.txt"
    fieldnames = [
        "instrument",
        "type_id",
        "hit_count",
        "representative_event_number",
        "start_time_seconds",
        "filename",
    ]
    report_sections = []
    paths = []
    with summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        writer.writeheader()
        for instrument, (stem_name, heading) in instrument_details.items():
            type_ids = sorted(
                type_id for grouped_instrument, type_id in groups
                if grouped_instrument is instrument
            )
            lines = [heading]
            if not type_ids:
                lines.append("  Aucun type détecté.")
            for type_id in type_ids:
                hits = groups[(instrument, type_id)]
                event_number, analysis = hits[0]
                segment = analysis.segment
                filename = f"{stem_name}_type_{type_id:02d}.wav"
                relative_path = Path("type_representatives") / filename
                audio = to_channels_first(analysis.samples).astype(np.float64)
                peak = float(np.max(np.abs(audio)))
                if not np.isfinite(peak) or peak <= 0:
                    raise SeparationError(
                        f"Cannot export a silent or invalid representative: {filename}"
                    )
                audio *= (10 ** (-1 / 20)) / peak
                path = representative_dir / filename
                sf.write(path, audio.T, segment.sample_rate, subtype="FLOAT")
                paths.append(path)
                writer.writerow(
                    {
                        "instrument": instrument.value,
                        "type_id": type_id,
                        "hit_count": len(hits),
                        "representative_event_number": event_number,
                        "start_time_seconds": (
                            segment.start_time
                            if segment.onset_time is None
                            else segment.onset_time
                        ),
                        "filename": relative_path.as_posix(),
                    }
                )
                hit_label = "coup" if len(hits) == 1 else "coups"
                lines.append(
                    f"  Type {type_id} ({len(hits)} {hit_label}) : "
                    f"{relative_path.as_posix()}"
                )
            report_sections.append("\n".join(lines))
    report_path.write_text("\n\n".join(report_sections) + "\n", encoding="utf-8")
    return paths


def save_drum_stems(
    analyses: Sequence[DrumHitAnalysis],
    track_samples: np.ndarray,
    sample_rate: int,
    output_dir: str | Path,
) -> list[Path]:
    """Reassemble aligned instrument and hi-hat-type tracks from one-shots.

    The output tracks retain the source audio's channel count and sample
    length. Subtracted percussion uses its cleaned residual, and the estimated
    hi-hat component is added to the matching hi-hat type track.
    """
    if sample_rate <= 0:
        raise SeparationError(f"Invalid sample rate: {sample_rate}.")
    source = to_channels_first(track_samples)
    if not analyses:
        return []

    stem_samples: dict[str, np.ndarray] = {}

    def add_to_stem(stem_name: str, samples: np.ndarray, start: int) -> None:
        audio = to_channels_first(samples)
        end = start + audio.shape[1]
        if end > source.shape[1]:
            raise SeparationError("A segment extends beyond the source track.")
        if audio.shape[0] != source.shape[0]:
            raise SeparationError("Segments must have the same number of channels as the source.")
        if stem_name not in stem_samples:
            stem_samples[stem_name] = np.zeros_like(source, dtype=np.float32)
        stem_samples[stem_name][:, start:end] += audio

    for analysis in analyses:
        segment = analysis.segment
        if segment.sample_rate != sample_rate:
            raise SeparationError("All segments must use the source sample rate.")
        if not np.isfinite(segment.start_time) or segment.start_time < 0:
            raise SeparationError("Segment start times must be finite and non-negative.")
        start = round(segment.start_time * sample_rate)

        if analysis.instrument is DrumInstrument.CLOSED_HIHAT:
            stem_name = (
                f"hihat_type_{analysis.hihat_type_id:02d}"
                if analysis.hihat_type_id is not None
                else "closed_hihat"
            )
        elif analysis.instrument is DrumInstrument.KICK:
            stem_name = (
                f"kick_type_{analysis.kick_type_id:02d}"
                if analysis.kick_type_id is not None
                else "kick"
            )
        elif analysis.instrument is DrumInstrument.SNARE:
            stem_name = (
                f"snare_type_{analysis.snare_type_id:02d}"
                if analysis.snare_type_id is not None
                else "snare"
            )
        else:
            stem_name = analysis.instrument.value

        add_to_stem(stem_name, analysis.samples, start)
        if analysis.subtraction is not None:
            if analysis.subtracted_hihat_type_id is None:
                raise SeparationError("Subtracted hi-hat is missing its type identifier.")
            add_to_stem(
                f"hihat_type_{analysis.subtracted_hihat_type_id:02d}",
                analysis.subtraction.subtracted_samples,
                start,
            )

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for stem_name, samples in sorted(stem_samples.items()):
        path = directory / f"{stem_name}.wav"
        sf.write(path, samples.T, sample_rate, subtype="FLOAT")
        paths.append(path)
    return paths
