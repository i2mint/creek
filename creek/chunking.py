"""Fixed-size, fixed-step chunks of a stream: the shared chunkers.

- ``fixed_step_chunker``: sliding windows of ``chk_size`` items every ``chk_step`` items
  of an iterable, with ``start_at`` / ``stop_at`` like slice indices and optional tail
  chunks.
- ``simple_chunker``: non-overlapping chunks of ``chk_size`` (the fast special case).
- ``chunk_indices``: the ``(bt, tt)`` bounds of those chunks, without any data.

>>> list(fixed_step_chunker(range(7), 3))
[[0, 1, 2], [3, 4, 5]]
>>> list(fixed_step_chunker(range(7), 3, 2))
[[0, 1, 2], [2, 3, 4], [4, 5, 6]]
>>> list(chunk_indices(3, 2, end_idx=7))
[(0, 3), (2, 5), (4, 7)]
"""

import math
import numbers
import operator
from itertools import count, islice
from typing import Iterable, Iterator, Optional

inf = float("inf")


def _as_int(value, name: str) -> int:
    """``value`` as a plain int: ints and numpy integers, and integral floats (``9.0``)."""
    # dtype kind "b" is how numpy booleans are told apart without importing numpy
    is_bool = isinstance(value, bool) or (
        getattr(getattr(value, "dtype", None), "kind", None) == "b"
    )
    if not is_bool:
        try:
            return operator.index(value)
        except TypeError:
            # floats of any width: np.float32 is a Real but not a float subclass
            is_float = isinstance(value, numbers.Real) and not isinstance(
                value, numbers.Rational
            )
            if is_float and math.isfinite(value) and int(value) == value:
                return int(value)
    raise ValueError(f"{name} should be an integer, got {value!r}")


def _check_positive_int(value, name: str) -> int:
    value = _as_int(value, name)
    if value <= 0:
        raise ValueError(f"{name} should be a positive integer, got {value!r}")
    return value


def _check_chunking_args(chk_size, chk_step, start_at, stop_at):
    """Validate ``(chk_size, chk_step, start_at, stop_at)``; ``stop_at=inf`` is None."""
    chk_size = _check_positive_int(chk_size, "chk_size")
    chk_step = (
        chk_size if chk_step is None else _check_positive_int(chk_step, "chk_step")
    )
    start_at = 0 if start_at is None else _as_int(start_at, "start_at")
    if start_at < 0:
        raise ValueError(f"start_at should be a non negative integer, got {start_at!r}")
    if stop_at is not None and stop_at == inf:
        stop_at = None
    if stop_at is not None:
        stop_at = _as_int(stop_at, "stop_at")
        if stop_at <= start_at:
            raise ValueError("stop_at should be larger than start_at")
    return chk_size, chk_step, start_at, stop_at


def simple_chunker(a: Iterable, chk_size: int) -> Iterator[tuple]:
    """Fixed-size, non-overlapping chunks (tuples) of ``a``; an incomplete tail is dropped.

    >>> list(simple_chunker(range(7), 3))
    [(0, 1, 2), (3, 4, 5)]
    >>> from functools import partial
    >>> list(partial(simple_chunker, chk_size=2)(range(5)))
    [(0, 1), (2, 3)]
    """
    chk_size = _check_positive_int(chk_size, "chk_size")
    return zip(*([iter(a)] * chk_size))


def fixed_step_chunker(
    it: Iterable,
    chk_size: int,
    chk_step: Optional[int] = None,
    start_at: Optional[int] = None,
    stop_at: Optional[int] = None,
    return_tail: bool = False,
) -> Iterator[list]:
    """Windows (lists) of ``chk_size`` items taken every ``chk_step`` items of ``it``.

    :param it: Any iterable (an iterator is consumed once, lazily).
    :param chk_size: Length of the chunks.
    :param chk_step: Distance between the starts of consecutive chunks (default
        ``chk_size``: no overlap, no gap). Smaller than ``chk_size`` overlaps; larger
        leaves gaps.
    :param start_at: Index of the first item used (inclusive, like a slice).
    :param stop_at: Index at which to stop (exclusive; ``None`` or ``inf``: the end).
    :param return_tail: Also yield the incomplete chunks that start inside the data
        (shorter than ``chk_size``), instead of dropping them.

    >>> list(fixed_step_chunker(range(1, 17), 3, 1, start_at=2, stop_at=5))
    [[3, 4, 5]]
    >>> list(fixed_step_chunker(range(1, 17), 3, 1, start_at=2, stop_at=5, return_tail=True))
    [[3, 4, 5], [4, 5], [5]]

    No overlap (``chk_step == chk_size``), honouring ``start_at`` and ``stop_at``:

    >>> list(fixed_step_chunker(range(1, 17), 3, start_at=1, stop_at=7))
    [[2, 3, 4], [5, 6, 7]]

    A gap (``chk_step > chk_size``), with and without the tail:

    >>> list(fixed_step_chunker(range(1, 19), 3, 4))
    [[1, 2, 3], [5, 6, 7], [9, 10, 11], [13, 14, 15]]
    >>> list(fixed_step_chunker(range(1, 19), 3, 4, return_tail=True))
    [[1, 2, 3], [5, 6, 7], [9, 10, 11], [13, 14, 15], [17, 18]]

    More chunk than data:

    >>> list(fixed_step_chunker(range(5), 8))
    []
    >>> list(fixed_step_chunker(range(5), 8, return_tail=True))
    [[0, 1, 2, 3, 4]]
    """
    chk_size, chk_step, start_at, stop_at = _check_chunking_args(
        chk_size, chk_step, start_at, stop_at
    )
    if start_at != 0 or stop_at is not None:
        it = islice(it, start_at, stop_at)
    return _chunks(iter(it), chk_size, chk_step, return_tail)


def _chunks(it, chk_size: int, chk_step: int, return_tail: bool) -> Iterator[list]:
    """The windows of the (already sliced) iterator ``it``: see fixed_step_chunker."""
    if chk_step == chk_size and not return_tail:
        yield from map(list, zip(*([it] * chk_size)))
        return
    if chk_step == chk_size:
        chk = list(islice(it, chk_size))
        while len(chk) == chk_size:
            yield chk
            chk = list(islice(it, chk_size))
    elif chk_step < chk_size:
        chk = list(islice(it, chk_size))
        while len(chk) == chk_size:
            yield chk
            chk = chk[chk_step:] + list(islice(it, chk_step))
    else:
        gap = chk_step - chk_size
        chk = list(islice(it, chk_size))
        while len(chk) == chk_size:
            yield chk
            chk = list(islice(it, gap, gap + chk_size))

    if return_tail:
        while chk:
            yield chk
            chk = chk[chk_step:]


def chunk_indices(
    chk_size: int,
    chk_step: Optional[int] = None,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
) -> Iterator[tuple]:
    """The ``(bt, tt)`` bounds of fixed-size, fixed-step chunks (``tt`` excluded).

    With ``end_idx`` only the chunks that end at or before it are given; without, the
    sequence is infinite.

    >>> it = chunk_indices(5)
    >>> next(it), next(it)
    ((0, 5), (5, 10))
    >>> list(chunk_indices(chk_size=5, chk_step=3, start_idx=0, end_idx=15))
    [(0, 5), (3, 8), (6, 11), (9, 14)]
    >>> list(chunk_indices(5, end_idx=3))  # not even one whole chunk fits
    []
    """
    chk_size = _check_positive_int(chk_size, "chk_size")
    chk_step = (
        chk_size if chk_step is None else _check_positive_int(chk_step, "chk_step")
    )
    start_idx = _as_int(start_idx, "start_idx")
    bounds = zip(count(start_idx, chk_step), count(start_idx + chk_size, chk_step))
    if end_idx is None or end_idx == inf:
        return bounds
    end_idx = _as_int(end_idx, "end_idx")
    n_chunks = max(0, (end_idx - start_idx - chk_size) // chk_step + 1)
    return islice(bounds, n_chunks)
