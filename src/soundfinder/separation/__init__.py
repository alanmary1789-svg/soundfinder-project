from .base import SeparationError, Separator, Stem, to_channels_first
from .demucs_separator import DemucsSeparator
from .hpss import HPSSSeparator
from .io import load_track, save_stems
from .onsets import detect_onsets
from .segmentation import AudioSegment, detect_and_segment, segment_by_onsets
from .template_subtraction import (
    TemplateMismatchError,
    TemplateSubtractionResult,
    subtract_template,
)

__all__ = [
    "AudioSegment",
    "DemucsSeparator",
    "HPSSSeparator",
    "SeparationError",
    "Separator",
    "Stem",
    "TemplateMismatchError",
    "TemplateSubtractionResult",
    "detect_and_segment",
    "detect_onsets",
    "load_track",
    "save_stems",
    "segment_by_onsets",
    "subtract_template",
    "to_channels_first",
]