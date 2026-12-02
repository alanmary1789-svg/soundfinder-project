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


@dataclass(frozen=True)
class DrumHitAnalysis:
    """Classification and optional hi-hat subtraction result for one segment."""

    segment: AudioSegment
    instrument: DrumInstrument
    hihat_template_index: int | None = None
    subtraction: TemplateSubtractionResult | None = None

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
) -> list[DrumHitAnalysis]:
    """Classify segments and subtract the first pure hi-hat template from hits.

    The first segment classified as a closed hi-hat is assumed to be a clean
    template after `ignore_initial_onsets`. It is compared only with kick and
    snare segments. A target that does not match the template remains unchanged.
    """
    if (
        isinstance(ignore_initial_onsets, bool)
        or not isinstance(ignore_initial_onsets, int)
        or ignore_initial_onsets < 0
    ):
        raise SeparationError("Number of initial onsets to ignore must be a non-negative integer.")

    classifications = [
        classify_drum_hit(segment.samples, segment.sample_rate) for segment in segments
    ]
    template_index = next(
        (
            index
            for index, instrument in enumerate(classifications)
            if index >= ignore_initial_onsets and instrument is DrumInstrument.CLOSED_HIHAT
        ),
        None,
    )
    target_indices = [
        index
        for index, instrument in enumerate(classifications)
        if instrument in {DrumInstrument.KICK, DrumInstrument.SNARE}
    ]

    if target_indices and template_index is None:
        raise SeparationError("Cannot subtract hi-hats: no pure hi-hat template was identified.")

    if template_index is None:
        return [
            DrumHitAnalysis(segment=segment, instrument=instrument)
            for segment, instrument in zip(segments, classifications, strict=True)
        ]

    template = segments[template_index]
    results = []
    for index, (segment, instrument) in enumerate(
        zip(segments, classifications, strict=True)
    ):
        if instrument not in {DrumInstrument.KICK, DrumInstrument.SNARE}:
            results.append(DrumHitAnalysis(segment=segment, instrument=instrument))
            continue
        if segment.sample_rate != template.sample_rate:
            raise SeparationError("Hi-hat template and target must use the same sample rate.")

        try:
            subtraction = subtract_template(
                segment.samples,
                template.samples,
                segment.sample_rate,
                max_shift_seconds=max_shift_seconds,
                min_correlation=min_correlation,
            )
        except TemplateMismatchError:
            results.append(DrumHitAnalysis(segment=segment, instrument=instrument))
        else:
            results.append(
                DrumHitAnalysis(
                    segment=segment,
                    instrument=instrument,
                    hihat_template_index=template_index,
                    subtraction=subtraction,
                )
            )

    return results
