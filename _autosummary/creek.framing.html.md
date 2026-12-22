# creek.framing

Cut a 1-D array (a waveform, say) into overlapping frames, as a read-only view.

- `frame_signal`: `(n_frames, frame_length)` frames, one every `hop` samples;
  with `center=True` frame `t` is centred on sample `t * hop`.
- `frame_count`: how many frames that gives, from the signal’s length alone.

For an iterable or a stream, without centring, see `creek.chunking`.

Needs numpy, which creek does not install: `pip install "creek[numpy]"`.

```pycon
>>> frame_signal(range(6), 4, 2, center=False)
array([[0, 1, 2, 3],
       [2, 3, 4, 5]])
>>> frame_signal([1, 2, 3, 4], 4, 2)
array([[0, 0, 1, 2],
       [1, 2, 3, 4],
       [3, 4, 0, 0]])
```

### Functions

| [`frame_count`](#creek.framing.frame_count)(signal_length, frame_length, hop, \*)   | The number of frames `frame_signal` cuts from `signal_length` samples.   |
|------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------|
| [`frame_signal`](#creek.framing.frame_signal)(x, frame_length, hop, \*[, ...])       | Frames of the 1-D `x`: a read-only `(n_frames, frame_length)` array.     |

### creek.framing.frame_count(signal_length, frame_length, hop, `*`, center=True)

The number of frames `frame_signal` cuts from `signal_length` samples.

0 if the signal is empty, or too short to hold one frame (after the padding of
`frame_length // 2` samples on each side, when `center` is true).

```pycon
>>> frame_count(16000, 400, 160)
101
>>> frame_count(16000, 400, 160, center=False)
98
>>> frame_count(3, 4, 2, center=False)
0
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### creek.framing.frame_signal(x, frame_length, hop, `*`, center=True, pad_mode='constant')

Frames of the 1-D `x`: a read-only `(n_frames, frame_length)` array.

With `center=False`, frame `t` starts at sample `t * hop`. With
`center=True` (the convention of common STFT code) `x` is first padded by
`frame_length // 2` on both sides, so that sample `t * hop` sits at index
`frame_length // 2` of frame `t`. Samples left over after the last whole
frame are dropped.

* **Parameters:**
  * **x** – A 1-D array, or anything `numpy.asarray` turns into one. The mask
    of a masked array is dropped (use `x.filled(...)` to replace masked values).
  * **frame_length** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of samples per frame.
  * **hop** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of samples between the starts of consecutive frames.
  * **center** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Pad so that frames are centred on multiples of `hop`.
  * **pad_mode** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The `mode` of `numpy.pad` used when `center` is true
    (`"constant"` pads with zeros; `"reflect"`, `"edge"`, …). Ignored
    when `center` is false.

The result is a strided view: of `x` itself when `center` is false, of the
padded copy otherwise. It is read-only, because frames share samples; `copy()`
it to modify it.

```pycon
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
```
