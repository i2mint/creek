# creek.chunking

Fixed-size, fixed-step chunks of a stream: the shared chunkers.

- `fixed_step_chunker`: sliding windows of `chk_size` items every `chk_step` items
  of an iterable, with `start_at` / `stop_at` like slice indices and optional tail
  chunks.
- `simple_chunker`: non-overlapping chunks of `chk_size` (the fast special case).
- `chunk_indices`: the `(bt, tt)` bounds of those chunks, without any data.

```pycon
>>> list(fixed_step_chunker(range(7), 3))
[[0, 1, 2], [3, 4, 5]]
>>> list(fixed_step_chunker(range(7), 3, 2))
[[0, 1, 2], [2, 3, 4], [4, 5, 6]]
>>> list(chunk_indices(3, 2, end_idx=7))
[(0, 3), (2, 5), (4, 7)]
```

### Functions

| [`chunk_indices`](#creek.chunking.chunk_indices)(chk_size[, chk_step, ...])          | The `(bt, tt)` bounds of fixed-size, fixed-step chunks (`tt` excluded).            |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| [`fixed_step_chunker`](#creek.chunking.fixed_step_chunker)(it, chk_size[, chk_step, ...]) | Windows (lists) of `chk_size` items taken every `chk_step` items of `it`.          |
| [`simple_chunker`](#creek.chunking.simple_chunker)(a, chk_size)                       | Fixed-size, non-overlapping chunks (tuples) of `a`; an incomplete tail is dropped. |

### creek.chunking.chunk_indices(chk_size, chk_step=None, start_idx=0, end_idx=None)

The `(bt, tt)` bounds of fixed-size, fixed-step chunks (`tt` excluded).

With `end_idx` only the chunks that end at or before it are given; without, the
sequence is infinite.

```pycon
>>> it = chunk_indices(5)
>>> next(it), next(it)
((0, 5), (5, 10))
>>> list(chunk_indices(chk_size=5, chk_step=3, start_idx=0, end_idx=15))
[(0, 5), (3, 8), (6, 11), (9, 14)]
>>> list(chunk_indices(5, end_idx=3))  # not even one whole chunk fits
[]
```

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)]

### creek.chunking.fixed_step_chunker(it, chk_size, chk_step=None, start_at=None, stop_at=None, return_tail=False)

Windows (lists) of `chk_size` items taken every `chk_step` items of `it`.

* **Parameters:**
  * **it** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)) – Any iterable (an iterator is consumed once, lazily).
  * **chk_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Length of the chunks.
  * **chk_step** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Distance between the starts of consecutive chunks (default
    `chk_size`: no overlap, no gap). Smaller than `chk_size` overlaps; larger
    leaves gaps.
  * **start_at** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Index of the first item used (inclusive, like a slice).
  * **stop_at** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Index at which to stop (exclusive; `None` or `inf`: the end).
  * **return_tail** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Also yield the incomplete chunks that start inside the data
    (shorter than `chk_size`), instead of dropping them.
* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)]

```pycon
>>> list(fixed_step_chunker(range(1, 17), 3, 1, start_at=2, stop_at=5))
[[3, 4, 5]]
>>> list(fixed_step_chunker(range(1, 17), 3, 1, start_at=2, stop_at=5, return_tail=True))
[[3, 4, 5], [4, 5], [5]]
```

No overlap (`chk_step == chk_size`), honouring `start_at` and `stop_at`:

```pycon
>>> list(fixed_step_chunker(range(1, 17), 3, start_at=1, stop_at=7))
[[2, 3, 4], [5, 6, 7]]
```

A gap (`chk_step > chk_size`), with and without the tail:

```pycon
>>> list(fixed_step_chunker(range(1, 19), 3, 4))
[[1, 2, 3], [5, 6, 7], [9, 10, 11], [13, 14, 15]]
>>> list(fixed_step_chunker(range(1, 19), 3, 4, return_tail=True))
[[1, 2, 3], [5, 6, 7], [9, 10, 11], [13, 14, 15], [17, 18]]
```

More chunk than data:

```pycon
>>> list(fixed_step_chunker(range(5), 8))
[]
>>> list(fixed_step_chunker(range(5), 8, return_tail=True))
[[0, 1, 2, 3, 4]]
```

### creek.chunking.simple_chunker(a, chk_size)

Fixed-size, non-overlapping chunks (tuples) of `a`; an incomplete tail is dropped.

```pycon
>>> list(simple_chunker(range(7), 3))
[(0, 1, 2), (3, 4, 5)]
>>> from functools import partial
>>> list(partial(simple_chunker, chk_size=2)(range(5)))
[(0, 1), (2, 3)]
```

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)]
