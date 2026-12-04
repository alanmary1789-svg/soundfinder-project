import csv

import numpy as np
import soundfile as sf

from soundfinder.classification import classify_and_subtract_hihats, save_drum_analyses
from soundfinder.separation import AudioSegment

SAMPLE_RATE = 22_050
SAMPLE_COUNT = int(0.3 * SAMPLE_RATE)


def _hihat(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(SAMPLE_COUNT)
    frequencies = np.fft.rfftfreq(SAMPLE_COUNT, d=1 / SAMPLE_RATE)
    spectrum = np.fft.rfft(noise)
    spectrum[frequencies < 6_000] = 0
    time = np.arange(SAMPLE_COUNT) / SAMPLE_RATE
    return (np.fft.irfft(spectrum, n=SAMPLE_COUNT) * np.exp(-time * 18)).astype(np.float32)


def _kick() -> np.ndarray:
    time = np.arange(SAMPLE_COUNT) / SAMPLE_RATE
    return (0.25 * np.exp(-time * 12) * np.sin(2 * np.pi * 60 * time)).astype(np.float32)


def _segment(samples: np.ndarray, index: int) -> AudioSegment:
    return AudioSegment(
        samples=samples[np.newaxis, :],
        sample_rate=SAMPLE_RATE,
        start_time=index * 0.3,
        end_time=(index + 1) * 0.3,
    )


def test_saves_numbered_hihat_types_and_subtraction_details(tmp_path):
    first_variant = _hihat(seed=1)
    repeated_first_variant = _hihat(seed=1)
    matching_variant = _hihat(seed=42)
    kick = _kick()
    target = kick.copy()
    offset = 40
    target[offset:] += 0.05 * matching_variant[:-offset]
    segments = [
        _segment(first_variant, 0),
        _segment(repeated_first_variant, 1),
        _segment(matching_variant, 2),
        _segment(target, 3),
    ]

    analyses = classify_and_subtract_hihats(segments)
    catalog_path = save_drum_analyses(analyses, tmp_path)

    with catalog_path.open(newline="", encoding="utf-8") as catalog_file:
        rows = list(csv.DictReader(catalog_file))

    assert len(rows) == 4
    assert rows[0]["hihat_type_id"] == "1"
    assert rows[1]["hihat_type_id"] == "1"
    assert rows[2]["hihat_type_id"] == "2"
    assert rows[2]["original_filename"] == "003_000.600s_closed_hihat_type_02.wav"
    assert rows[3]["subtracted_hihat_type_id"] == "2"
    assert rows[3]["template_event_number"] == "3"
    assert rows[3]["original_filename"] == "004_000.900s_kick.wav"
    assert rows[3]["cleaned_filename"] == "004_000.900s_kick_minus_hihat_type_02.wav"
    original_audio, sample_rate = sf.read(
        tmp_path / rows[3]["original_filename"],
        dtype="float32",
    )
    saved_audio, cleaned_sample_rate = sf.read(
        tmp_path / rows[3]["cleaned_filename"],
        dtype="float32",
    )
    assert sample_rate == SAMPLE_RATE
    assert cleaned_sample_rate == SAMPLE_RATE
    assert original_audio.shape == (SAMPLE_COUNT,)
    assert saved_audio.shape == (SAMPLE_COUNT,)
