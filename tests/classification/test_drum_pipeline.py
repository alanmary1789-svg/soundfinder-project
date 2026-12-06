import numpy as np
import pytest

from soundfinder.classification import (
    DrumInstrument,
    classify_and_subtract_hihats,
)
from soundfinder.separation import AudioSegment, SeparationError

SAMPLE_RATE = 22_050
SAMPLE_COUNT = int(0.3 * SAMPLE_RATE)


def _hihat(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(SAMPLE_COUNT)
    frequencies = np.fft.rfftfreq(SAMPLE_COUNT, d=1 / SAMPLE_RATE)
    spectrum = np.fft.rfft(noise)
    spectrum[frequencies < 6_000] = 0
    time = np.arange(SAMPLE_COUNT) / SAMPLE_RATE
    return (np.fft.irfft(spectrum, n=SAMPLE_COUNT) * np.exp(-time * 18)).astype(np.float32)


def _kick(frequency: float = 60.0) -> np.ndarray:
    time = np.arange(SAMPLE_COUNT) / SAMPLE_RATE
    return (
        0.25 * np.exp(-time * 12) * np.sin(2 * np.pi * frequency * time)
    ).astype(np.float32)


def _snare(seed: int = 10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(SAMPLE_COUNT)
    frequencies = np.fft.rfftfreq(SAMPLE_COUNT, d=1 / SAMPLE_RATE)
    spectrum = np.fft.rfft(noise)
    spectrum[(frequencies < 200) | (frequencies > 3_500)] = 0
    time = np.arange(SAMPLE_COUNT) / SAMPLE_RATE
    return (np.fft.irfft(spectrum, n=SAMPLE_COUNT) * np.exp(-time * 18)).astype(np.float32)


def _segment(samples: np.ndarray, index: int) -> AudioSegment:
    return AudioSegment(
        samples=samples[np.newaxis, :],
        sample_rate=SAMPLE_RATE,
        start_time=index * 0.3,
        end_time=(index + 1) * 0.3,
    )


@pytest.mark.parametrize(
    ("drum", "expected_instrument"),
    [
        (_kick(), DrumInstrument.KICK),
        (_snare(), DrumInstrument.SNARE),
    ],
)
def test_subtracts_hihat_template_from_kick_and_snare(
    drum: np.ndarray,
    expected_instrument: DrumInstrument,
):
    hihat = _hihat()
    offset = 40
    target = drum.copy()
    target[offset:] += 0.05 * hihat[:-offset]
    segments = [_segment(hihat, 0), _segment(target, 1)]

    results = classify_and_subtract_hihats(segments)

    assert results[0].instrument is DrumInstrument.CLOSED_HIHAT
    assert results[0].subtraction is None
    assert results[1].instrument is expected_instrument
    assert results[1].subtraction is not None
    assert results[1].hihat_template_index == 0
    assert results[1].subtraction.correlation > 0.9
    assert np.sqrt(np.mean((results[1].samples[0] - drum) ** 2)) < 2e-4


def test_keeps_target_unchanged_when_template_is_not_present():
    hihat = _hihat()
    kick = _kick()
    results = classify_and_subtract_hihats([_segment(hihat, 0), _segment(kick, 1)])

    assert results[1].instrument is DrumInstrument.KICK
    assert results[1].subtraction is None
    assert np.array_equal(results[1].samples[0], kick)


@pytest.mark.parametrize(
    ("instrument", "first_hit", "different_hit", "type_attribute"),
    [
        (DrumInstrument.KICK, _kick(), _kick(frequency=110), "kick_type_id"),
        (DrumInstrument.SNARE, _snare(), _snare(seed=11), "snare_type_id"),
    ],
)
def test_groups_same_drum_sample_across_volume_changes(
    instrument: DrumInstrument,
    first_hit: np.ndarray,
    different_hit: np.ndarray,
    type_attribute: str,
):
    segments = [
        _segment(_hihat(), 0),
        _segment(first_hit, 1),
        _segment(first_hit * 0.25, 2),
        _segment(different_hit, 3),
    ]

    results = classify_and_subtract_hihats(segments)

    assert results[1].instrument is instrument
    assert results[2].instrument is instrument
    assert getattr(results[1], type_attribute) == 1
    assert getattr(results[2], type_attribute) == 1
    assert getattr(results[3], type_attribute) == 2


def test_marks_short_segments_ambiguous_and_does_not_subtract_them():
    hihat = _segment(_hihat(), 0)
    short_kick_samples = _kick()[: int(0.05 * SAMPLE_RATE)]
    short_kick = AudioSegment(
        samples=short_kick_samples[np.newaxis, :],
        sample_rate=SAMPLE_RATE,
        start_time=0.3,
        end_time=0.35,
    )

    results = classify_and_subtract_hihats([hihat, short_kick])

    assert results[1].instrument is DrumInstrument.UNKNOWN
    assert results[1].classification_note == "segment_too_short_for_reliable_classification"
    assert results[1].subtraction is None


def test_uses_best_matching_hihat_variant_for_subtraction():
    first_variant = _hihat(seed=1)
    repeated_first_variant = _hihat(seed=1)
    matching_variant = _hihat(seed=42)
    kick = _kick()
    offset = 40
    target = kick.copy()
    target[offset:] += 0.05 * matching_variant[:-offset]
    segments = [
        _segment(first_variant, 0),
        _segment(repeated_first_variant, 1),
        _segment(matching_variant, 2),
        _segment(target, 3),
    ]

    results = classify_and_subtract_hihats(segments)

    assert results[0].hihat_type_id == 1
    assert results[1].hihat_type_id == 1
    assert results[2].hihat_type_id == 2
    assert results[3].instrument is DrumInstrument.KICK
    assert results[3].hihat_template_index == 2
    assert results[3].subtracted_hihat_type_id == 2
    assert results[3].subtraction is not None
    assert results[3].subtraction.correlation > 0.9
    assert np.sqrt(np.mean((results[3].samples[0] - kick) ** 2)) < 2e-4


def test_requires_a_hihat_template_when_kick_or_snare_is_present():
    with pytest.raises(SeparationError, match="no pure hi-hat template"):
        classify_and_subtract_hihats([_segment(_kick(), 0)])


def test_can_ignore_initial_onsets_when_selecting_template():
    first_hihat = _hihat(seed=1)
    template = _hihat(seed=42)
    target = _kick().copy()
    offset = 40
    target[offset:] += 0.05 * template[:-offset]
    segments = [
        _segment(_kick(), 0),
        _segment(_snare(), 1),
        _segment(_kick(), 2),
        _segment(_snare(), 3),
        _segment(first_hihat, 4),
        _segment(_kick(), 5),
        _segment(template, 6),
        _segment(target, 7),
    ]

    results = classify_and_subtract_hihats(segments, ignore_initial_onsets=5)

    assert results[4].instrument is DrumInstrument.CLOSED_HIHAT
    assert results[4].subtraction is None
    assert results[6].instrument is DrumInstrument.CLOSED_HIHAT
    assert results[7].hihat_template_index == 6
    assert results[7].subtraction is not None
    assert results[7].subtraction.correlation > 0.9


def test_rejects_negative_initial_onset_skip():
    with pytest.raises(SeparationError, match="non-negative integer"):
        classify_and_subtract_hihats([], ignore_initial_onsets=-1)


def test_rejects_invalid_drum_type_similarity():
    with pytest.raises(SeparationError, match="Drum type similarity"):
        classify_and_subtract_hihats([], drum_type_similarity=1.1)
