"""Classify drum-hit windows and remove a repeated hi-hat template."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from soundfinder.separation import (
    AudioSegment,
    SeparationError,
    TemplateMismatchError,
    TemplateSubtractionResult,
    subtract_template,
)

from .drum_rules import DrumInstrument, classify_drum_hit

MIN_CLASSIFICATION_DURATION_SECONDS = 0.08


@dataclass(frozen=True)
class DrumHitAnalysis:
    """Classification and optional hi-hat subtraction result for one segment."""

    segment: AudioSegment
    instrument: DrumInstrument
    kick_type_id: int | None = None
    snare_type_id: int | None = None
    hihat_template_index: int | None = None
    subtraction: TemplateSubtractionResult | None = None
    hihat_type_id: int | None = None
    subtracted_hihat_type_id: int | None = None
    classification_note: str | None = None

    @property
    def samples(self) -> np.ndarray:
        """Return the residual when cleaned, otherwise the original segment."""
        if self.subtraction is not None:
            return self.subtraction.samples
        return self.segment.samples


def classify_and_subtract_hihats(
    segments: Sequence[AudioSegment],
    *,
    ignore_initial_onsets: int = 0,
    max_shift_seconds: float = 0.05,
    min_correlation: float = 0.3,
    hihat_type_similarity: float = 0.8,
    drum_type_similarity: float = 0.8,
) -> list[DrumHitAnalysis]:
    """Classify hits, group repeated drum samples, and subtract hi-hat templates.

    Every segment classified as a closed hi-hat after `ignore_initial_onsets`
    is treated as a clean template. Kick and snare segments are compared with
    each template, and the strongest match is subtracted. A target that does not
    match any template remains unchanged. Repeated kicks and snares are assigned
    type IDs independently using full-band waveform similarity.
    """
    if (
        isinstance(ignore_initial_onsets, bool)
        or not isinstance(ignore_initial_onsets, int)
        or ignore_initial_onsets < 0
    ):
        raise SeparationError("Number of initial onsets to ignore must be a non-negative integer.")
    if not np.isfinite(hihat_type_similarity) or not 0 <= hihat_type_similarity <= 1:
        raise SeparationError("Hi-hat type similarity must be between 0 and 1.")
    if not np.isfinite(drum_type_similarity) or not 0 <= drum_type_similarity <= 1:
        raise SeparationError("Drum type similarity must be between 0 and 1.")

    classifications = []
    classification_notes = []
    for segment in segments:
        if segment.duration_after_onset < MIN_CLASSIFICATION_DURATION_SECONDS:
            classifications.append(DrumInstrument.UNKNOWN)
            classification_notes.append("segment_too_short_for_reliable_classification")
        else:
            classifications.append(
                classify_drum_hit(segment.samples, segment.sample_rate)
            )
            classification_notes.append(None)
    type_ids_by_instrument = {
        DrumInstrument.CLOSED_HIHAT: _assign_type_ids(
            segments,
            classifications,
            target_instrument=DrumInstrument.CLOSED_HIHAT,
            max_shift_seconds=max_shift_seconds,
            min_similarity=hihat_type_similarity,
        ),
        DrumInstrument.KICK: _assign_type_ids(
            segments,
            classifications,
            target_instrument=DrumInstrument.KICK,
            max_shift_seconds=max_shift_seconds,
            min_similarity=drum_type_similarity,
            alignment_min_frequency_hz=20.0,
        ),
        DrumInstrument.SNARE: _assign_type_ids(
            segments,
            classifications,
            target_instrument=DrumInstrument.SNARE,
            max_shift_seconds=max_shift_seconds,
            min_similarity=drum_type_similarity,
            alignment_min_frequency_hz=20.0,
        ),
    }
    template_indices = [
        index
        for index, instrument in enumerate(classifications)
        if index >= ignore_initial_onsets and instrument is DrumInstrument.CLOSED_HIHAT
    ]
    target_indices = [
        index
        for index, instrument in enumerate(classifications)
        if instrument in {DrumInstrument.KICK, DrumInstrument.SNARE}
    ]

    if target_indices and not template_indices:
        raise SeparationError("Cannot subtract hi-hats: no pure hi-hat template was identified.")

    if not template_indices:
        return [
            DrumHitAnalysis(
                segment=segment,
                instrument=instrument,
                kick_type_id=type_ids_by_instrument[DrumInstrument.KICK].get(index),
                snare_type_id=type_ids_by_instrument[DrumInstrument.SNARE].get(index),
                hihat_type_id=type_ids_by_instrument[DrumInstrument.CLOSED_HIHAT].get(index),
                classification_note=classification_notes[index],
            )
            for index, (segment, instrument) in enumerate(
                zip(segments, classifications, strict=True)
            )
        ]

    results = []
    for index, (segment, instrument) in enumerate(
        zip(segments, classifications, strict=True)
    ):
        if instrument not in {DrumInstrument.KICK, DrumInstrument.SNARE}:
            results.append(
                DrumHitAnalysis(
                    segment=segment,
                    instrument=instrument,
                    kick_type_id=type_ids_by_instrument[DrumInstrument.KICK].get(index),
                    snare_type_id=type_ids_by_instrument[DrumInstrument.SNARE].get(index),
                    hihat_type_id=type_ids_by_instrument[DrumInstrument.CLOSED_HIHAT].get(index),
                    classification_note=classification_notes[index],
                )
            )
            continue

        best_template_index: int | None = None
        best_subtraction: TemplateSubtractionResult | None = None
        for candidate_index in template_indices:
            template = segments[candidate_index]
            if segment.sample_rate != template.sample_rate:
                raise SeparationError(
                    "Hi-hat template and target must use the same sample rate."
                )
            try:
                subtraction = subtract_template(
                    segment.samples,
                    template.samples,
                    segment.sample_rate,
                    max_shift_seconds=max_shift_seconds,
                    min_correlation=min_correlation,
                )
            except TemplateMismatchError:
                continue
            if (
                best_subtraction is None
                or abs(subtraction.correlation) > abs(best_subtraction.correlation)
            ):
                best_template_index = candidate_index
                best_subtraction = subtraction

        if best_subtraction is None:
            results.append(
                DrumHitAnalysis(
                    segment=segment,
                    instrument=instrument,
                    kick_type_id=type_ids_by_instrument[DrumInstrument.KICK].get(index),
                    snare_type_id=type_ids_by_instrument[DrumInstrument.SNARE].get(index),
                )
            )
        else:
            results.append(
                DrumHitAnalysis(
                    segment=segment,
                    instrument=instrument,
                    kick_type_id=type_ids_by_instrument[DrumInstrument.KICK].get(index),
                    snare_type_id=type_ids_by_instrument[DrumInstrument.SNARE].get(index),
                    hihat_template_index=best_template_index,
                    subtraction=best_subtraction,
                    subtracted_hihat_type_id=type_ids_by_instrument[
                        DrumInstrument.CLOSED_HIHAT
                    ][best_template_index],
                )
            )

    return results


def _assign_type_ids(
    segments: Sequence[AudioSegment],
    classifications: Sequence[DrumInstrument],
    *,
    target_instrument: DrumInstrument,
    max_shift_seconds: float,
    min_similarity: float,
    alignment_min_frequency_hz: float = 4_000.0,
) -> dict[int, int]:
    """Group similar hits of one instrument into types by first occurrence."""
    type_ids: dict[int, int] = {}
    representatives: list[tuple[int, int]] = []

    for index, hit_instrument in enumerate(classifications):
        if hit_instrument is not target_instrument:
            continue

        best_type_id: int | None = None
        best_similarity = min_similarity
        segment = segments[index]
        for representative_index, type_id in representatives:
            representative = segments[representative_index]
            if segment.sample_rate != representative.sample_rate:
                raise SeparationError("Hits being compared must use the same sample rate.")
            try:
                comparison = subtract_template(
                    segment.samples,
                    representative.samples,
                    segment.sample_rate,
                    max_shift_seconds=max_shift_seconds,
                    alignment_min_frequency_hz=alignment_min_frequency_hz,
                    min_correlation=min_similarity,
                )
            except TemplateMismatchError:
                continue
            similarity = abs(comparison.correlation)
            if similarity > best_similarity:
                best_type_id = type_id
                best_similarity = similarity

        if best_type_id is None:
            best_type_id = len(representatives) + 1
            representatives.append((index, best_type_id))
        type_ids[index] = best_type_id

    return type_ids
