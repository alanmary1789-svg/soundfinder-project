import csv

import numpy as np
import soundfile as sf

from soundfinder.classification import (
    classify_and_subtract_hihats,
    save_drum_analyses,
    save_drum_stems,
)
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
    assert rows[3]["kick_type_id"] == "1"
    assert rows[3]["subtracted_hihat_type_id"] == "2"
    assert rows[3]["template_event_number"] == "3"
    assert rows[3]["original_filename"] == "004_000.900s_kick_type_01.wav"
    assert (
        rows[3]["cleaned_filename"]
        == "004_000.900s_kick_type_01_minus_hihat_type_02.wav"
    )
    with (tmp_path / "sound_types.csv").open(newline="", encoding="utf-8") as summary_file:
        type_rows = list(csv.DictReader(summary_file))
    assert {(row["instrument"], row["type_id"]) for row in type_rows} == {
        ("closed_hihat", "1"),
        ("closed_hihat", "2"),
        ("kick", "1"),
    }
    kick_type = next(row for row in type_rows if row["instrument"] == "kick")
    assert kick_type["hit_count"] == "1"
    assert kick_type["representative_event_number"] == "4"
    assert kick_type["filename"] == "type_representatives/kick_type_01.wav"
    report = (tmp_path / "sound_types.txt").read_text(encoding="utf-8")
    assert "Le kick du morceau est :" in report
    assert "Type 1 (1 coup) : type_representatives/kick_type_01.wav" in report
    representative, representative_rate = sf.read(
        tmp_path / kick_type["filename"],
        dtype="float32",
    )
    assert representative_rate == SAMPLE_RATE
    assert representative.shape == (SAMPLE_COUNT,)
    assert np.max(np.abs(representative)) == np.float32(10 ** (-1 / 20))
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


def test_reassembles_full_length_instrument_and_hihat_type_tracks(tmp_path):
    first_hihat = np.stack([_hihat(seed=1), _hihat(seed=1)])
    repeated_hihat = first_hihat.copy()
    second_hihat = np.stack([_hihat(seed=42), _hihat(seed=42)])
    kick = np.stack([_kick(), _kick()])
    target = kick.copy()
    offset = 40
    target[:, offset:] += 0.05 * second_hihat[:, :-offset]
    segments = [
        AudioSegment(first_hihat, SAMPLE_RATE, 0.0, 0.3),
        AudioSegment(repeated_hihat, SAMPLE_RATE, 0.3, 0.6),
        AudioSegment(second_hihat, SAMPLE_RATE, 0.6, 0.9),
        AudioSegment(target, SAMPLE_RATE, 0.9, 1.2),
    ]
    source = np.zeros((2, SAMPLE_COUNT * 4), dtype=np.float32)
    for segment in segments:
        start = round(segment.start_time * SAMPLE_RATE)
        source[:, start : start + segment.samples.shape[1]] = segment.samples

    analyses = classify_and_subtract_hihats(segments)
    paths = save_drum_stems(analyses, source, SAMPLE_RATE, tmp_path / "stems")
    stems = {path.stem: sf.read(path, dtype="float32", always_2d=True)[0].T for path in paths}

    assert set(stems) == {"hihat_type_01", "hihat_type_02", "kick_type_01"}
    assert all(stem.shape == source.shape for stem in stems.values())
    assert np.allclose(stems["hihat_type_01"][:, : SAMPLE_COUNT * 2], np.concatenate(
        (first_hihat, repeated_hihat), axis=1
    ))
    assert np.allclose(
        stems["hihat_type_02"][:, SAMPLE_COUNT * 2 : SAMPLE_COUNT * 3],
        second_hihat,
    )
    assert np.allclose(
        stems["kick_type_01"][:, SAMPLE_COUNT * 3 :],
        kick,
        atol=2e-4,
    )
    expected_recovered_hihat = np.zeros_like(kick)
    expected_recovered_hihat[:, offset:] = 0.05 * second_hihat[:, :-offset]
    assert np.allclose(
        stems["hihat_type_02"][:, SAMPLE_COUNT * 3 :],
        expected_recovered_hihat,
        atol=2e-4,
    )
    assert np.max(np.abs(stems["kick_type_01"][:, : SAMPLE_COUNT * 3])) == 0


def test_exports_separate_numbered_kick_and_snare_stems(tmp_path):
    segments = [
        _segment(_hihat(seed=42), 0),
        _segment(_kick(), 1),
        _segment(_kick() * 0.25, 2),
        _segment(_kick(frequency=110), 3),
        _segment(_snare(), 4),
        _segment(_snare() * 0.4, 5),
        _segment(_snare(seed=11), 6),
    ]
    source = np.concatenate([segment.samples[0] for segment in segments])

    analyses = classify_and_subtract_hihats(segments)
    paths = save_drum_stems(analyses, source, SAMPLE_RATE, tmp_path / "stems")
    stems = {
        path.stem: sf.read(path, dtype="float32", always_2d=True)[0][:, 0]
        for path in paths
    }

    assert set(stems) == {
        "hihat_type_01",
        "kick_type_01",
        "kick_type_02",
        "snare_type_01",
        "snare_type_02",
    }
    assert "kick" not in stems
    assert "snare" not in stems
    assert np.allclose(stems["kick_type_01"][SAMPLE_COUNT : SAMPLE_COUNT * 2], _kick())
    assert np.allclose(
        stems["kick_type_01"][SAMPLE_COUNT * 2 : SAMPLE_COUNT * 3],
        _kick() * 0.25,
    )
    assert np.allclose(
        stems["kick_type_02"][SAMPLE_COUNT * 3 : SAMPLE_COUNT * 4],
        _kick(frequency=110),
    )
    assert np.allclose(stems["snare_type_01"][SAMPLE_COUNT * 4 : SAMPLE_COUNT * 5], _snare())
    assert np.allclose(
        stems["snare_type_01"][SAMPLE_COUNT * 5 : SAMPLE_COUNT * 6],
        _snare() * 0.4,
    )
    assert np.allclose(
        stems["snare_type_02"][SAMPLE_COUNT * 6 : SAMPLE_COUNT * 7],
        _snare(seed=11),
    )
