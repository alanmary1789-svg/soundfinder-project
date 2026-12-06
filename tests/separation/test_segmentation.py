import numpy as np
import pytest

from soundfinder.separation import AudioSegment, SeparationError, segment_by_onsets


def test_extracts_fixed_duration_windows_after_each_onset():
    sample_rate = 10
    samples = np.arange(100, dtype=np.float32)

    segments = segment_by_onsets(samples, sample_rate, [2.0, 5.0])

    assert len(segments) == 2
    assert all(isinstance(segment, AudioSegment) for segment in segments)
    assert segments[0].start_time == 2.0
    assert segments[0].onset_time == 2.0
    assert segments[0].end_time == 2.3
    assert segments[0].duration == 0.3
    assert np.array_equal(segments[0].samples[0], samples[20:23])
    assert segments[1].start_time == 5.0
    assert segments[1].onset_time == 5.0
    assert segments[1].end_time == 5.3
    assert np.array_equal(segments[1].samples[0], samples[50:53])


def test_truncates_a_window_at_the_next_onset_and_keeps_0_3_seconds_after_it():
    sample_rate = 10
    samples = np.arange(100, dtype=np.float32)

    segments = segment_by_onsets(samples, sample_rate, [1.0, 1.2])

    assert segments[0].start_time == 1.0
    assert segments[0].end_time == 1.2
    assert segments[0].duration == 0.2
    assert np.array_equal(segments[0].samples[0], samples[10:12])
    assert segments[1].start_time == 1.2
    assert segments[1].end_time == 1.5
    assert segments[1].duration == 0.3
    assert np.array_equal(segments[1].samples[0], samples[12:15])


def test_each_close_onset_truncates_the_previous_window():
    sample_rate = 100
    samples = np.arange(300, dtype=np.float32)

    segments = segment_by_onsets(samples, sample_rate, [1.0, 1.2, 1.35])

    assert [segment.duration for segment in segments] == [0.2, 0.15, 0.3]
    assert [segment.end_time for segment in segments] == [1.2, 1.35, 1.65]
    assert np.array_equal(segments[0].samples[0], samples[100:120])
    assert np.array_equal(segments[1].samples[0], samples[120:135])
    assert np.array_equal(segments[2].samples[0], samples[135:165])


def test_keeps_pre_onset_context_and_guard_without_overlapping_segments():
    sample_rate = 1_000
    samples = np.arange(2_000, dtype=np.float32)

    segments = segment_by_onsets(samples, sample_rate, [1.0, 1.2])

    assert segments[0].start_time == 0.995
    assert segments[0].onset_time == 1.0
    assert segments[0].end_time == 1.195
    assert segments[0].duration_after_onset == pytest.approx(0.195)
    assert segments[1].start_time == 1.195
    assert segments[1].onset_time == 1.2
    assert segments[1].end_time == 1.5
    assert segments[1].duration_after_onset == pytest.approx(0.3)
    assert segments[0].end_time == segments[1].start_time
    assert np.array_equal(segments[0].samples[0], samples[995:1195])
    assert np.array_equal(segments[1].samples[0], samples[1195:1500])


def test_keeps_five_milliseconds_of_pre_onset_audio_for_isolated_hit():
    sample_rate = 1_000
    samples = np.arange(1_000, dtype=np.float32)

    segment = segment_by_onsets(samples, sample_rate, [0.5])[0]

    assert segment.start_time == 0.495
    assert segment.onset_time == 0.5
    assert segment.end_time == 0.8
    assert segment.duration == 0.305
    assert np.array_equal(segment.samples[0], samples[495:800])


def test_segments_preserve_stereo_channels():
    sample_rate = 10
    samples = np.stack(
        [np.arange(100, dtype=np.float32), -np.arange(100, dtype=np.float32)]
    )

    segments = segment_by_onsets(samples, sample_rate, [1.0])

    assert segments[0].samples.shape == (2, 3)
    assert np.array_equal(segments[0].samples, samples[:, 10:13])


def test_shortens_window_when_it_reaches_end_of_audio():
    sample_rate = 10
    samples = np.arange(10, dtype=np.float32)

    segments = segment_by_onsets(samples, sample_rate, [0.8])

    assert segments[0].start_time == 0.8
    assert segments[0].end_time == 1.0
    assert segments[0].duration == 0.2
    assert np.array_equal(segments[0].samples[0], samples[8:])


def test_returns_no_segments_when_there_are_no_onsets():
    segments = segment_by_onsets(np.ones(10, dtype=np.float32), 10, [])

    assert segments == []


@pytest.mark.parametrize(
    "onset_times",
    [
        [0.5, 0.2],
        [0.5, 0.5],
        [-0.1],
        [1.0],
        [float("nan")],
    ],
)
def test_rejects_invalid_onset_times(onset_times: list[float]):
    with pytest.raises(SeparationError):
        segment_by_onsets(np.ones(10, dtype=np.float32), 10, onset_times)


def test_rejects_invalid_sample_rate():
    with pytest.raises(SeparationError, match="Invalid sample rate"):
        segment_by_onsets(np.ones(10, dtype=np.float32), 0, [0.5])
