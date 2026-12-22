"""Tests of ``creek.framing``."""

import sys

import pytest

from creek import frame_count, frame_signal

np = pytest.importorskip("numpy")


@pytest.mark.parametrize("center", [True, False])
def test_frames_and_count_match_a_reference_loop(center):
    for n in range(0, 14):
        for frame_length in range(1, 7):
            for hop in range(1, 8):
                x = np.arange(1, n + 1)
                half = frame_length // 2 if center else 0
                padded = np.pad(x, half)
                expected = [
                    padded[i : i + frame_length]
                    for i in range(0, len(padded) - frame_length + 1, hop)
                    if n
                ]
                assert frame_count(n, frame_length, hop, center=center) == len(expected)
                if expected:
                    got = frame_signal(x, frame_length, hop, center=center)
                    np.testing.assert_array_equal(got, np.stack(expected))


@pytest.mark.parametrize("frame_length", [8, 9])
def test_centred_frames_are_centred_on_multiples_of_hop(frame_length):
    x = np.arange(100, 150)
    frames = frame_signal(x, frame_length, 5)
    # the last frame may be centred just past the end, on padding
    np.testing.assert_array_equal(frames[: len(x[::5]), frame_length // 2], x[::5])


def test_uncentred_frames_are_a_read_only_view_of_the_input():
    x = np.arange(10.0)
    frames = frame_signal(x, 4, 3, center=False)
    assert np.shares_memory(frames, x)
    assert x.flags.writeable
    with pytest.raises(ValueError):
        frames[0, 0] = 99


@pytest.mark.parametrize("center", [True, False])
def test_frames_are_read_only(center):
    assert not frame_signal(np.arange(10), 4, 2, center=center).flags.writeable


@pytest.mark.parametrize(
    "x, frame_length, hop, message",
    [
        (np.zeros((2, 8)), 4, 2, "1-D"),
        (5, 4, 2, "1-D"),
        ((i for i in range(8)), 4, 2, "creek.chunking"),
        ([], 4, 2, "too short"),
        ([1, 2, 3], 8, 2, "frame_length=8"),
        (np.arange(8), 0, 2, "frame_length"),
        (np.arange(8), 4, 0, "hop"),
        (np.arange(8), 4, 1.5, "hop"),
    ],
)
def test_bad_arguments_raise_informative_errors(x, frame_length, hop, message):
    with pytest.raises(ValueError, match=message):
        frame_signal(x, frame_length, hop, center=False)


def test_integral_floats_are_accepted():
    assert frame_signal(np.arange(8), 4.0, 2.0).shape == (5, 4)


@pytest.mark.parametrize("cast", [np.float16, np.float32, np.float64, np.longdouble])
def test_integral_numpy_floats_of_any_width_are_accepted(cast):
    assert frame_signal(np.arange(8), cast(4), cast(2)).shape == (5, 4)
    assert frame_count(cast(8), 4, 2) == 5


@pytest.mark.parametrize(
    "value",
    [True, np.True_, np.array(True), np.float32(4.5), np.float32("nan")]
    + [np.float16("inf"), float("nan"), float("inf")],
)
def test_booleans_and_non_integral_values_are_rejected(value):
    with pytest.raises(ValueError, match="hop should be an integer"):
        frame_count(8, 4, value)


def test_without_numpy_counting_works_and_framing_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert frame_count(16000, 400, 160) == 101
    with pytest.raises(ImportError, match=r"creek\[numpy\]"):
        frame_signal([1, 2, 3, 4], 2, 1)
