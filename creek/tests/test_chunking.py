"""Tests for creek.chunking: the documented cases, and a brute-force reference."""

import itertools

import pytest

from creek.chunking import chunk_indices, fixed_step_chunker, simple_chunker


def _reference(data, size, step, start, stop, tail):
    """Windows by slicing a list: the definition the streaming code must match."""
    data = list(data)[start:stop]
    windows = [data[s : s + size] for s in range(0, len(data), step)]
    return [w for w in windows if len(w) == size or (tail and w)]


@pytest.mark.parametrize("size", [1, 2, 3, 5])
@pytest.mark.parametrize("step", [None, 1, 2, 3, 4, 7])
@pytest.mark.parametrize("bounds", [(None, None), (2, 9), (0, 4), (3, None)])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("n", [0, 1, 6, 16])
def test_matches_the_reference_for_lists_and_iterators(size, step, bounds, tail, n):
    start, stop = bounds
    if start is not None and stop is not None and stop <= start:
        return
    data = list(range(n))
    expected = _reference(data, size, step or size, start or 0, stop, tail)
    kwargs = dict(chk_step=step, start_at=start, stop_at=stop, return_tail=tail)
    assert list(fixed_step_chunker(data, size, **kwargs)) == expected
    assert list(fixed_step_chunker(iter(data), size, **kwargs)) == expected


def test_start_and_stop_are_honoured_when_step_equals_size():
    """The old copies skipped them on the no-overlap fast path."""
    assert list(fixed_step_chunker(range(20), 3, start_at=2, stop_at=9)) == [
        [2, 3, 4],
        [5, 6, 7],
    ]


def test_stop_at_infinity_means_the_end():
    assert list(fixed_step_chunker(range(5), 2, stop_at=float("inf"))) == [
        [0, 1],
        [2, 3],
    ]


def test_it_is_lazy_over_an_infinite_stream():
    chunks = fixed_step_chunker(itertools.count(), 3, 2)
    assert list(itertools.islice(chunks, 3)) == [[0, 1, 2], [2, 3, 4], [4, 5, 6]]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(chk_size=0),
        dict(chk_size=2.5),
        dict(chk_size=2, chk_step=0),
        dict(chk_size=2, start_at=-1),
        dict(chk_size=2, start_at=3, stop_at=3),
        dict(chk_size=2, stop_at=2.5),
        dict(chk_size=True),
    ],
)
def test_bad_arguments_raise_value_error_even_before_iteration(kwargs):
    with pytest.raises(ValueError):
        list(fixed_step_chunker(range(5), **kwargs))


def test_simple_chunker():
    assert list(simple_chunker(range(7), 3)) == [(0, 1, 2), (3, 4, 5)]
    with pytest.raises(ValueError):
        simple_chunker(range(3), 0)


def test_chunk_indices():
    assert list(chunk_indices(5, 3, 0, 15)) == [(0, 5), (3, 8), (6, 11), (9, 14)]
    assert list(chunk_indices(5, end_idx=3)) == []  # an old copy gave [(0, 5)]
    assert list(chunk_indices(5, end_idx=5)) == [(0, 5)]
    assert list(chunk_indices(2, 5, start_idx=1, end_idx=12)) == [(1, 3), (6, 8)]
    assert list(itertools.islice(chunk_indices(2, 1), 3)) == [(0, 2), (1, 3), (2, 4)]


def test_chunk_indices_agree_with_the_chunker():
    n, size, step = 23, 4, 3
    data = list(range(n))
    spans = list(chunk_indices(size, step, 0, n))
    assert [data[b:t] for b, t in spans] == list(fixed_step_chunker(data, size, step))
