"""Cut a 1-D array (a waveform, say) into overlapping frames, as a read-only view.

- ``frame_signal``: ``(n_frames, frame_length)`` frames, one every ``hop`` samples;
  with ``center=True`` frame ``t`` is centred on sample ``t * hop``.
- ``frame_count``: how many frames that gives, from the signal's length alone.

For an iterable or a stream, without centring, see ``creek.chunking``.

Needs numpy, which creek does not install: ``pip install "creek[numpy]"``.

>>> frame_signal(range(6), 4, 2, center=False)
array([[0, 1, 2, 3],
       [2, 3, 4, 5]])
>>> frame_signal([1, 2, 3, 4], 4, 2)
array([[0, 0, 1, 2],
       [1, 2, 3, 4],
       [3, 4, 0, 0]])
"""

from creek.chunking import _as_int, _check_positive_int


def frame_count(
    signal_length: int, frame_length: int, hop: int, *, center: bool = True
) -> int:
    """The number of frames ``frame_signal`` cuts from ``signal_length`` samples.

    0 if the signal is empty, or too short to hold one frame (after the padding of
    ``frame_length // 2`` samples on each side, when ``center`` is true).

    >>> frame_count(16000, 400, 160)
    101
    >>> frame_count(16000, 400, 160, center=False)
    98
    >>> frame_count(3, 4, 2, center=False)
    0
    """
    signal_length = _as_int(signal_length, "signal_length")
    if signal_length < 0:
        raise ValueError(f"signal_length should be >= 0, got {signal_length}")
    frame_length = _check_positive_int(frame_length, "frame_length")
    hop = _check_positive_int(hop, "hop")
    framed_length = signal_length + (2 * (frame_length // 2) if center else 0)
    if signal_length == 0 or framed_length < frame_length:
        return 0
    return 1 + (framed_length - frame_length) // hop


def frame_signal(
    x, frame_length: int, hop: int, *, center: bool = True, pad_mode: str = "constant"
):
    """Frames of the 1-D ``x``: a read-only ``(n_frames, frame_length)`` array.

    With ``center=False``, frame ``t`` starts at sample ``t * hop``. With
    ``center=True`` (the convention of common STFT code) ``x`` is first padded by
    ``frame_length // 2`` on both sides, so that sample ``t * hop`` sits at index
    ``frame_length // 2`` of frame ``t``. Samples left over after the last whole
    frame are dropped.

    :param x: A 1-D array, or anything ``numpy.asarray`` turns into one. The mask
        of a masked array is dropped (use ``x.filled(...)`` to replace masked values).
    :param frame_length: Number of samples per frame.
    :param hop: Number of samples between the starts of consecutive frames.
    :param center: Pad so that frames are centred on multiples of ``hop``.
    :param pad_mode: The ``mode`` of ``numpy.pad`` used when ``center`` is true
        (``"constant"`` pads with zeros; ``"reflect"``, ``"edge"``, ...). Ignored
        when ``center`` is false.

    The result is a strided view: of ``x`` itself when ``center`` is false, of the
    padded copy otherwise. It is read-only, because frames share samples; ``copy()``
    it to modify it.

    >>> frames = frame_signal(range(5), 3, 2, pad_mode="edge")
    >>> frames
    array([[0, 0, 1],
           [1, 2, 3],
           [3, 4, 4]])
    >>> frames.flags.writeable
    False
    >>> frame_signal([1, 2], 4, 1, center=False)
    Traceback (most recent call last):
      ...
    ValueError: signal too short for one frame: 2 samples, frame_length=4, center=False
    """
    try:
        import numpy as np
        from numpy.lib.stride_tricks import sliding_window_view
    except ImportError as e:
        raise ImportError(
            'frame_signal needs numpy >= 1.20: pip install "creek[numpy]"'
        ) from e

    x = np.asarray(x)
    if x.ndim == 0:
        raise ValueError(
            "x should be 1-D: pass an array or a sequence, not a scalar or an "
            "iterator (for iterators, see creek.chunking)"
        )
    if x.ndim != 1:
        raise ValueError(
            f"x should be 1-D, got shape {x.shape}; frame one channel at a time"
        )
    if frame_count(len(x), frame_length, hop, center=center) == 0:
        raise ValueError(
            f"signal too short for one frame: {len(x)} samples, "
            f"frame_length={frame_length}, center={center}"
        )
    frame_length, hop = int(frame_length), int(hop)
    if center:
        x = np.pad(x, frame_length // 2, mode=pad_mode)
    return sliding_window_view(x, frame_length)[::hop]
