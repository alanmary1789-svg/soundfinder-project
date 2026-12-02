import numpy as np
import pytest

from soundfinder.separation import AudioSegment, SeparationError, segment_by_onsets


def test_segments_between_onsets_and_ends_last_at_end_of_audio():
    sample_rate = 10
    samples = np.arange(100, dtype=np.float32)

    segments = segment_by_onsets(samples, sample_rate, [2.0, 5.0])

    assert len(segments) == 2
    assert all(isinstance(segment, AudioSegment) for segment in segments)
    assert segments[0].start_time == 2.0
    assert segments[0].end_time == 5.0
    assert segments[0].duration == 3.0
    assert np.array_equal(segments[0].samples[0], samples[20:50])
    assert segments[1].start_time == 5.0
    assert segments[1].end_time == 10.0
    assert np.array_equal(segments[1].samples[0], samples[50:])


def test_segments_preserve_stereo_channels():
    sample_rate = 10
    samples = np.stack(
        [np.arange(100, dtype=np.float32), -np.arange(100, dtype=np.float32)]
    )

    segments = segment_by_onsets(samples, sample_rate, [1.0])

    assert segments[0].samples.shape == (2, 90)
    assert np.array_equal(segments[0].samples, samples[:, 10:])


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
