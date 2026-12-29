> built 2026-12-29 19:04 UTC from ed82f84 (master) · creek 0.1.41. Details: build_info.json

# index.html.md

# creek

A simple facade for streams: wrap an iterable, layer transformations on it, and read unbounded streams as if they were lists.

To install: `pip install creek`

The smallest complete example: a `Creek` subclass that parses each line of a file-like stream.

```python
>>> from io import StringIO
>>> from creek import Creek
>>> class CsvCreek(Creek):
...     def data_to_obj(self, line):
...         return [x.strip() for x in line.strip().split(',')]
>>> stream = CsvCreek(StringIO('a, b, c\n1,2, 3\n'))
>>> list(stream)
[['a', 'b', 'c'], ['1', '2', '3']]

```

## For AI agents

`creek` ships tooling for coding agents. If you are one, start here.

**The documentation, machine-readable**: [`llms.txt`](https://i2mint.github.io/creek/llms.txt) indexes every page; [`creek.md`](https://i2mint.github.io/creek/creek.md) is the whole documentation in one file; every page has a `.md` twin; [`objects.inv`](https://i2mint.github.io/creek/objects.inv) maps symbols to URLs.

If you are a control freak, the rest of this README is written for you, starting at [The Creek layers]().

## The Creek layers

The `Creek` base class offers a layer-able wrap of the stream interface. There are three layering methods, `pre_iter`, `data_to_obj` and `post_iter`, each the identity by default. Iterating over a creek is exactly:

```python
yield from self.post_iter(map(self.data_to_obj, self.pre_iter(self.stream)))
```

- `pre_iter(stream)`: prepare and/or filter the raw stream (skip a header, enumerate lines, …)
- `data_to_obj(item)`: transform each item the stream yields
- `post_iter(objs)`: further process or filter the transformed objects

Everything else (`seek`, `close`, the context manager protocol, …) is delegated to the wrapped stream:

```python
>>> src = StringIO(
... '''a, b, c
... 1,2, 3
... 4, 5,6
... '''
... )
>>> class MyCreek(Creek):
...     def data_to_obj(self, line):
...         return [x.strip() for x in line.strip().split(',')]
...
>>> stream = MyCreek(src)
>>> list(stream)
[['a', 'b', 'c'], ['1', '2', '3'], ['4', '5', '6']]
>>> stream.seek(0)  # oh!... but we consumed the stream already, so let's go back to the beginning
0
>>> list(stream)
[['a', 'b', 'c'], ['1', '2', '3'], ['4', '5', '6']]
>>> stream.seek(0)  # rewind again
0
>>> next(stream)
['a', 'b', 'c']
>>> next(stream)
['1', '2', '3']

```

Let’s add a filter! There are two kinds you can use: one applied to the line before the data is transformed by `data_to_obj` (in `pre_iter`), and one applied after, to the objects (in `post_iter`).

```python
>>> src = StringIO(
...     '''a, b, c
... 1,2, 3
... 4, 5,6
... ''')
>>> class MyFilteredCreek(MyCreek):
...     def post_iter(self, objs):
...         yield from filter(lambda obj: str.isnumeric(obj[0]), objs)
>>>
>>> s = MyFilteredCreek(src)
>>> list(s)
[['1', '2', '3'], ['4', '5', '6']]
>>> s.seek(0)
0
>>> list(s)
[['1', '2', '3'], ['4', '5', '6']]
>>> s.seek(0)
0
>>> next(s)
['1', '2', '3']

```

Recipes:

- `pre_iter`: `itertools.islice` to skip header lines
- `pre_iter`: `enumerate` to get line indices in the stream iterator
- `pre_iter = functools.partial(map, line_pre_proc_func)` to preprocess all lines with `line_pre_proc_func`
- `pre_iter`: `functools.partial(filter, condition)` to filter before `data_to_obj`
- `post_iter`: `itertools.chain.from_iterable` to flatten a chunked/segmented stream
- `post_iter`: `functools.partial(filter, condition)` to filter the yielded objects

## Chunking

`creek.chunking` has the shared fixed-size, fixed-step chunkers: `fixed_step_chunker(it, chk_size, chk_step=None, start_at=None, stop_at=None, return_tail=False)` (sliding windows over any iterable, lazily), `simple_chunker(a, chk_size)` (non-overlapping tuples) and `chunk_indices(chk_size, chk_step, start_idx, end_idx)` (the `(bt, tt)` bounds of those chunks).

```python
>>> from creek import fixed_step_chunker
>>> list(fixed_step_chunker(range(7), 3, 2))
[[0, 1, 2], [2, 3, 4], [4, 5, 6]]

```

To cut a 1-D array (a waveform, say) into overlapping frames as a read-only view, use `frame_signal(x, frame_length, hop, center=True)` from `creek.framing`; `frame_count` gives the number of frames from the length alone. Framing needs numpy: `pip install "creek[numpy]"`.

## Beyond Creek

- `InfiniteSeq` and `IndexedBuffer` (`creek.infinite_sequence`): list-like `s[i:j]` access to an unbounded stream, through a bounded buffer.
- `BufferStats` and `Segmenter` (`creek.tools`): rolling-window statistics and segmentation of a stream.
- `dynamically_index` and `filter_and_index_stream` (`creek.tools`): `enumerate` with a custom index rule, and filtered indexing.

## Documentation

- Rendered docs: https://i2mint.github.io/creek/
- The whole API in one Markdown file: https://i2mint.github.io/creek/creek.md


# api.html.md

# API reference

| [`creek`](_autosummary/creek.html.md#module-creek)   | creek: a simple facade for streams.   |
|-----------------------------------------------------------------------|---------------------------------------|


# _autosummary/creek.html.md

# creek

creek: a simple facade for streams.

Wrap a stream in a `Creek` and override `pre_iter`, `data_to_obj` or
`post_iter` to layer transformations on it; read an unbounded stream as if it
were a list with `InfiniteSeq`; index, window and segment streams with the
functions and classes of `creek.tools`.

Main entry points:

- `Creek`: the layer-able stream wrapper (`creek.base`)
- `InfiniteSeq, IndexedBuffer`: list-like views of unbounded streams (`creek.infinite_sequence`)
- `BufferStats, Segmenter`: rolling-window statistics and segmentation (`creek.tools`)
- `dynamically_index, filter_and_index_stream`: indexing streams (`creek.tools`)
- `fixed_step_chunker, simple_chunker, chunk_indices`: fixed-size, fixed-step chunks (`creek.chunking`)
- `frame_signal, frame_count`: overlapping frames of a 1-D array, as a view (`creek.framing`; needs numpy)

```pycon
>>> from creek import Creek
>>> class Doubler(Creek):
...     def data_to_obj(self, x):
...         return x * 2
>>> list(Doubler([1, 2, 3]))
[2, 4, 6]
```

### Modules

| [`automatas`](_autosummary/creek.automatas.html.md#module-creek.automatas)                 | Automatas (finite state machines): step a state through a stream of symbols.    |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`base`](_autosummary/creek.base.html.md#module-creek.base)                           | The `Creek` base class: a layer-able wrapper around a stream.                   |
| [`chunking`](_autosummary/creek.chunking.html.md#module-creek.chunking)                   | Fixed-size, fixed-step chunks of a stream: the shared chunkers.                 |
| [`framing`](_autosummary/creek.framing.html.md#module-creek.framing)                     | Cut a 1-D array (a waveform, say) into overlapping frames, as a read-only view. |
| [`infinite_sequence`](_autosummary/creek.infinite_sequence.html.md#module-creek.infinite_sequence) | List-like read access to an unbounded stream, through a bounded buffer.         |
| [`labeling`](_autosummary/creek.labeling.html.md#module-creek.labeling)                   | Tools to label/annotate stream elements                                         |
| [`multi_streams`](_autosummary/creek.multi_streams.html.md#module-creek.multi_streams)         | Merge several sorted streams into one stream of `(stream_id, item)` pairs.      |
| [`tools`](_autosummary/creek.tools.html.md#module-creek.tools)                         | Tools to index, window and segment streams.                                     |
| [`util`](_autosummary/creek.util.html.md#module-creek.util)                           | Iterator, cursor and function-composition utilities used across creek.          |


# _autosummary/creek.automatas.html.md

# creek.automatas

Automatas (finite state machines): step a state through a stream of symbols.

Main entry points:

- `mapping_to_transition_func`: a transition function from a `{(state, symbol): next_state}` mapping
- `basic_automata`: `basic_automata(transition_func, state)(symbols)` yields the state after each symbol
- `BasicAutomata`: the same as a stateful, resettable object

```pycon
>>> from creek.automatas import mapping_to_transition_func, basic_automata
>>> step = mapping_to_transition_func({('a', 1): 'b', ('b', 1): 'a'})
>>> list(basic_automata(step, 'a')([1, 1, 1]))
['b', 'a', 'b']
```

### Functions

| [`automata`](_autosummary/creek.automatas.html.md#creek.automatas.automata)(transition_func, state)              | Make an automata: `basic_automata(f, state)(symbols)` yields the state after each symbol.   |
|------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| [`basic_automata`](_autosummary/creek.automatas.html.md#creek.automatas.basic_automata)(transition_func, state)        | Make an automata: `basic_automata(f, state)(symbols)` yields the state after each symbol.   |
| [`mapping_to_transition_func`](_autosummary/creek.automatas.html.md#creek.automatas.mapping_to_transition_func)(mapping[, strict]) | Make a transition function from a `{(state, symbol): next_state}` mapping.                  |

### Classes

| [`BasicAutomata`](_autosummary/creek.automatas.html.md#creek.automatas.BasicAutomata)(transition_func[, state])   | Stateful automata: `automata(state, symbols)` yields the state after each symbol; `reset` restores the initial one.   |
|--------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| [`MappingTransitionFunc`](_autosummary/creek.automatas.html.md#creek.automatas.MappingTransitionFunc)(mapping[, strict])  | Class form of `mapping_to_transition_func`: a callable `(state, symbol) -> next_state`.                               |

### *class* creek.automatas.BasicAutomata(transition_func, state=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Stateful automata: `automata(state, symbols)` yields the state after each symbol; `reset` restores the initial one.

#### reset()

Reset state to initial state and return self.

#### transition(symbol)

Apply one `symbol` to the current state and return the new state.

* **Return type:**
  `State`

### *class* creek.automatas.MappingTransitionFunc(mapping, strict=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Class form of `mapping_to_transition_func`: a callable `(state, symbol) -> next_state`.

#### map_states(state_mapper)

Return a new MappingTransitionFunc with the same mapping but with
state_mapper applied to the states.

* **Return type:**
  [`MappingTransitionFunc`](_autosummary/creek.automatas.html.md#creek.automatas.MappingTransitionFunc)

### creek.automatas.automata(transition_func, state)

Make an automata: `basic_automata(f, state)(symbols)` yields the state after each symbol.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`State`, [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[`Symbol`]], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[`State`]]

### creek.automatas.basic_automata(transition_func, state)

Make an automata: `basic_automata(f, state)(symbols)` yields the state after each symbol.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`State`, [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[`Symbol`]], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[`State`]]

### creek.automatas.mapping_to_transition_func(mapping, strict=True)

Make a transition function from a `{(state, symbol): next_state}` mapping.

* **Parameters:**
  * **mapping** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`State`, `Symbol`], `State`]) – The transitions.
  * **strict** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If true (the default), an unmapped `(state, symbol)` pair is a
    lookup error (`KeyError` for a `dict`); if false, the state is left
    unchanged.
* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`State`, `Symbol`], `State`]


# _autosummary/creek.base.html.md

# creek.base

The `Creek` base class: a layer-able wrapper around a stream.

Main entry points:

- `Creek`: subclass it and override `pre_iter`, `data_to_obj` and/or `post_iter`
- `Creek.wrap`: wrap a stream class (or instance) so that you get creeks out of it

```pycon
>>> from creek.base import Creek
>>> class Doubler(Creek):
...     def data_to_obj(self, x):
...         return x * 2
>>> list(Doubler([1, 2, 3]))
[2, 4, 6]
```

### Classes

| [`Creek`](_autosummary/creek.base.html.md#creek.base.Creek)(stream)   | A layer-able version of the stream interface.   |
|------------------------------------------------------------------|-------------------------------------------------|

### *class* creek.base.Creek(stream)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A layer-able version of the stream interface.

A `Creek` wraps a stream (any iterable, typically a file-like object) and
delegates attribute access to it, so it can be used where the stream was.
Iteration goes through three layering methods, each the identity by default:

- `pre_iter(stream)`: prepare and/or filter the raw stream
- `data_to_obj(item)`: transform each item the stream yields
- `post_iter(objs)`: further process or filter the transformed objects

That is, `iter(creek)` is `post_iter(map(data_to_obj, pre_iter(stream)))`.

* **Parameters:**
  **stream** – The wrapped stream. Attributes not defined on the creek
  (`seek`, `close`…) are looked up on it.

```pycon
>>> from io import StringIO
>>>
>>> src = StringIO(
... '''a, b, c
... 1,2, 3
... 4, 5,6
... '''
... )
>>>
>>> from creek.base import Creek
>>>
>>> class MyCreek(Creek):
...     def data_to_obj(self, line):
...         return [x.strip() for x in line.strip().split(',')]
...
>>> stream = MyCreek(src)
>>>
>>> list(stream)
[['a', 'b', 'c'], ['1', '2', '3'], ['4', '5', '6']]
```

If we try that again, we’ll get an empty list since the cursor is at the end.

```pycon
>>> list(stream)
[]
```

But if the underlying stream has a seek, so does the creek, so we can “rewind”

```pycon
>>> stream.seek(0)
0
```

```pycon
>>> list(stream)
[['a', 'b', 'c'], ['1', '2', '3'], ['4', '5', '6']]
```

You can also use `next` to get stream items one by one

```pycon
>>> stream.seek(0)  # rewind again to get back to the beginning
0
>>> next(stream)
['a', 'b', 'c']
>>> next(stream)
['1', '2', '3']
```

Let’s add a filter! There’s two kinds you can use.
One that is applied to the line before the data is transformed by data_to_obj,
and the other that is applied after (to the obj).

```pycon
>>> from creek.base import Creek
>>> from io import StringIO
>>>
>>> src = StringIO(
...     '''a, b, c
... 1,2, 3
... 4, 5,6
... ''')
>>> class MyFilteredCreek(MyCreek):
...     def post_iter(self, objs):
...         yield from filter(lambda obj: str.isnumeric(obj[0]), objs)
>>>
>>> s = MyFilteredCreek(src)
>>>
```

```pycon
>>> list(s)
[['1', '2', '3'], ['4', '5', '6']]
>>> s.seek(0)
0
>>> next(s)
['1', '2', '3']
>>> next(s)
['4', '5', '6']
```

Recipes:

- `pre_iter`: involving `itertools.islice` to skip header lines
- `pre_iter`: involving enumerate to get line indices in stream iterator
- `pre_iter = functools.partial(map, pre_proc_func)` to preprocess all stream
  items with `pre_proc_func`
- `pre_iter`: include filter before obj
- `post_iter`: `chain.from_iterable` to flatten a chunked/segmented stream
- `post_iter`: `functools.partial(filter, condition)` to filter yielded objs

#### *static* data_to_obj(x)

Return `x` unchanged.

#### *static* post_iter(x)

Return `x` unchanged.

#### *static* pre_iter(x)

Return `x` unchanged.

#### *classmethod* wrap(obj)

Wrap `obj` in `cls`: a subclass wrapping instances at construction if `obj` is a class, else `cls(obj)`.


# _autosummary/creek.chunking.html.md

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

| [`chunk_indices`](_autosummary/creek.chunking.html.md#creek.chunking.chunk_indices)(chk_size[, chk_step, ...])          | The `(bt, tt)` bounds of fixed-size, fixed-step chunks (`tt` excluded).            |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| [`fixed_step_chunker`](_autosummary/creek.chunking.html.md#creek.chunking.fixed_step_chunker)(it, chk_size[, chk_step, ...]) | Windows (lists) of `chk_size` items taken every `chk_step` items of `it`.          |
| [`simple_chunker`](_autosummary/creek.chunking.html.md#creek.chunking.simple_chunker)(a, chk_size)                       | Fixed-size, non-overlapping chunks (tuples) of `a`; an incomplete tail is dropped. |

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


# _autosummary/creek.framing.html.md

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

| [`frame_count`](_autosummary/creek.framing.html.md#creek.framing.frame_count)(signal_length, frame_length, hop, \*)   | The number of frames `frame_signal` cuts from `signal_length` samples.   |
|------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------|
| [`frame_signal`](_autosummary/creek.framing.html.md#creek.framing.frame_signal)(x, frame_length, hop, \*[, ...])       | Frames of the 1-D `x`: a read-only `(n_frames, frame_length)` array.     |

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


# _autosummary/creek.infinite_sequence.html.md

# creek.infinite_sequence

List-like read access to an unbounded stream, through a bounded buffer.

An `IndexedBuffer` keeps the last `buffer_len` items of a stream and lets you
index them with the positions they had in the stream. An `InfiniteSeq` pairs such
a buffer with an iterator, pulling items on demand, so that `s[i:j]` behaves as
if the whole stream were a list, as long as queries move forward and fit in the
buffer.

Main entry points:

- `InfiniteSeq`: an iterator plus a buffer, sliced like a list
- `IndexedBuffer`: the buffer alone, fed with `append` / `extend`
- `BufferedGetter`: a buffer queried with a filter function instead of indices

```pycon
>>> from itertools import count
>>> from creek.infinite_sequence import InfiniteSeq
>>> s = InfiniteSeq(count(), buffer_len=5)
>>> s[3:6]
[3, 4, 5]
```

### Functions

| [`absolute_item`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.absolute_item)(item, max_idx)              | Returns an item with absolute references: i.e. with negative indices idx resolved to max_idx + idx.   |
|--------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|
| [`asis`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.asis)(obj)                                 | Return `obj` unchanged (the default transform).                                                       |
| [`consume`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.consume)(gen, n)                           | Consume n iterations of generator (without returning elements)                                        |
| [`new_type`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.new_type)(name, typ[, doc])                | Make a `typing.NewType` called `name` with `doc` as its docstring (`typ` is currently ignored).       |
| [`none_safe_addition`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.none_safe_addition)(x, y)                  | Adds the two numbers if x is not None, or return None if not                                          |
| [`shift_slice`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.shift_slice)(slice_obj, shift)             | Return `slice_obj` with `start` and `stop` shifted by `shift` (`None` bounds stay `None`).            |
| [`simple_interval_relationship`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.simple_interval_relationship)(x, y[, ...]) | Get the simple relationship between intervals x and y.                                                |
| [`slice_args`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.slice_args)(slice_obj)                     | Return the `(start, stop, step)` of a slice.                                                          |
| [`validate_interval`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.validate_interval)(interval)               | Asserts that input is a valid interval, raising a ValueError if not                                   |

### Classes

| [`BufferedGetter`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.BufferedGetter)(buffer_len[, prefill, ...])       | `BufferedGetter` is intended to be a more general (but not optimized) class that offers a query-interface to a buffer, intended to be used when the buffer is being filled by a (possibly live) stream of data items.   |
|---------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ExceptionRaiserCallbackMixin`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.ExceptionRaiserCallbackMixin)(\*args, \*\*kwargs) | Make the instance callable and have the effect of raising the instance.                                                                                                                                                 |
| [`IndexedBuffer`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.IndexedBuffer)(buffer_len[, prefill, ...])        | A list-like object that gives a limited-past read view of an unbounded stream.                                                                                                                                          |
| [`InfiniteSeq`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.InfiniteSeq)(iterator, buffer_len)                | A list-like (read) view of an unbounded sequence/stream.                                                                                                                                                                |
| [`Relations`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.Relations)(\*values)                              | Point-interval and interval-interval relations.                                                                                                                                                                         |

### Exceptions

| [`NotDuringError`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.NotDuringError)(\*args, \*\*kwargs)      | IndexError that indicates that there was an attempt to index some data that is not contained in the buffer (i.e. is that a part of the request is NO LONGER, or NOT YET covered by the buffer).   |
|------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`OverlapsFutureError`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.OverlapsFutureError)(\*args, \*\*kwargs) | IndexError that indicates that there was an attempt to index some data that is in the FUTURE (i.e. is NOT YET completely covered by the buffer).                                                  |
| [`OverlapsPastError`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.OverlapsPastError)(\*args, \*\*kwargs)   | IndexError that indicates that there was an attempt to index some data that is in the PAST (i.e. is NO LONGER completely covered by the buffer).                                                  |
| [`RelationNotHandledError`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.RelationNotHandledError)                 | TypeError that indicates that a relation is either not a valid one, or not handled by conditional clause.                                                                                         |

### *class* creek.infinite_sequence.BufferedGetter(buffer_len, prefill=(), input_data_trans=<function asis>, query_trans=<function asis>, slice_get_postproc=<class 'list'>)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

`BufferedGetter` is intended to be a more general (but not optimized) class that
offers a query-interface to a buffer, intended to be used when the buffer is
being filled by a (possibly live) stream of data items.

By contrast…
The `IndexedBuffer` is a particular case where the queries are slices and the index
that is sliced on is an enumeration one.
The `InfiniteSeq` is a class combining `IndexedBuffer` with a data source it can
pull data from (according to the demands of the query).

```pycon
>>> from creek.infinite_sequence import BufferedGetter
>>>
>>>
>>> b = BufferedGetter(20)
>>> b.extend([
...     (1, 3, 'completely before'),
...     (2, 4, 'still completely before (upper bounds are strict)'),
...     (3, 6, 'partially before, but overlaps bottom'),
...     (4, 5, 'totally', 'inside'),  # <- note this tuple has 4 elements
...     (5, 8),  # <- note this tuple has only the minimum (2) elements,
...     (7, 10, 'partially after, but overlaps top'),
...     (8, 11, 'completely after (strict upper bound)'),
...     (100, 101, 'completely after (obviously)')
... ])
>>> b[lambda x: 3 < x[0] < 8]
[(4, 5, 'totally', 'inside'),
 (5, 8),
 (7, 10, 'partially after, but overlaps top')]
```

#### append(x)

Transform `x` with `input_data_trans` and add it to the buffer.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### clear()

Empty the buffer.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### extend(iterable)

Append each item of `iterable`.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### filter(filt)

Iterate over the buffer items for which `filt` is true.

#### ingress(x)

Return `x` unchanged.

* **Return type:**
  `BufferItem` ([`type`](https://docs.python.org/3/builtins/functions.html#type))

### *class* creek.infinite_sequence.ExceptionRaiserCallbackMixin(\*args, \*\*kwargs)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Make the instance callable and have the effect of raising the instance.
Meant to add to an exception class so that instances of this class can be used as callbacks that raise the error

### *class* creek.infinite_sequence.IndexedBuffer(buffer_len, prefill=(), if_overlaps_past=OverlapsPastError('Some of the data requested was in the past or in the future'), if_overlaps_future=OverlapsFutureError('Some of the data requested was in the past or in the future'), slice_get_postproc=<class 'list'>)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A list-like object that gives a limited-past read view of an unbounded stream.

For example, say we had the stream of increasing integers 0, 1, 2, …
that is being fed to an `IndexedBuffer`.

What `IndexedBuffer(buffer_len=4)` offers is access to the buffer’s contents,
but using the indices that the stream (if it were one big list in memory) would
use, instead of the buffer’s own indices:

```default
0 1 2 3 [4 5 6 7] 8 9
```

`IndexedBuffer` uses `collections.deque`, exposing the `append`, `extend`
and `clear` methods, updating the index reference under a lock.

* **Parameters:**
  * **buffer_len** – How many of the most recent items are kept.
  * **prefill** – Items the buffer starts with (`max_idx` still starts at 0).
  * **if_overlaps_past** – Stored as an attribute; not consulted by item access,
    which always raises `OverlapsPastError`.
  * **if_overlaps_future** – Stored as an attribute; not consulted by item access,
    which always raises `OverlapsFutureError`.
  * **slice_get_postproc** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – Applied to the `islice` of the buffer that a slice
    request selects; `list` by default.
* **Raises:**
  * [**OverlapsPastError**](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.OverlapsPastError) – On `s[item]` when some of the requested range is no
        longer in the buffer.
  * [**OverlapsFutureError**](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.OverlapsFutureError) – On `s[item]` when some of the requested range is not
        yet in the buffer.

```pycon
>>> s = IndexedBuffer(buffer_len=4)
>>> s.extend(range(4))  # adding 4 elements in bulk (filling the buffer completely)
>>> list(s)
[0, 1, 2, 3]
>>> s[2]
2
>>> s[1:2]
[1]
>>> s[1:1]
[]
```

Let’s add two more elements (using append this time), making the buffer “shift”

```pycon
>>> s.append(4)
>>> s.append(5)
>>> list(s)
[2, 3, 4, 5]
>>> s[2]
2
>>> s[5]
5
>>> s[2:5]
[2, 3, 4]
>>> s[3:6]
[3, 4, 5]
>>> assert s[2:6] == list(range(2, 6))
```

You can slice with step:

```pycon
>>> s[2:6:2]
[2, 4]
```

You can slice with negatives

```pycon
>>> s[2:-2]
[2, 3]
```

On the other hand, if you ask for something that is not in the buffer (anymore, or yet), you’ll get an
error that tells you so:

```pycon
>>> # element for idx 1 is missing in [2, 3, 4, 5]
>>> s[1:4]
Traceback (most recent call last):
    ...
OverlapsPastError: You asked for slice(1, 4, None), but the buffer only contains the index range: 2:6
```

```pycon
>>> # elements for 0:2 are missing (as well as 6:9, but OverlapsPastError trumps OverlapsFutureError
>>> s[0:9]
Traceback (most recent call last):
    ...
OverlapsPastError: You asked for slice(0, 9, None), but the buffer only contains the index range: 2:6
```

```pycon
>>> # element for 6:9 are missing in [2, 3, 4, 5]
>>> s[4:9]
Traceback (most recent call last):
    ...
OverlapsFutureError: You asked for slice(4, 9, None), but the buffer only contains the index range: 2:6
```

#### append(x)

Add one item, advancing `max_idx` by 1.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### clear()

Empty the buffer and reset `max_idx` to 0.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### extend(iterable)

Extend buffer with an iterable of items

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* min_idx

The stream index of the oldest item still in the buffer.

#### outer_to_buffer_idx(idx)

Translate a stream index (int, slice, or iterable of ints) into the buffer’s own index.

### *class* creek.infinite_sequence.InfiniteSeq(iterator, buffer_len)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A list-like (read) view of an unbounded sequence/stream.

It is the combination of `IndexedBuffer` and an iterator that will be used to
source the buffer according to the slices that are requested.

If a slice is requested whose data is “in the future”, the iterator will be
consumed until the buffer can satisfy that request.
If the requested slice has any part of it that is “in the past”, that is,
has already been iterated through and is not in the buffer anymore, a
`OverlapsPastError` will be raised.

Therefore, `InfiniteSeq` is meant for ordered slice queries of size no more than
the buffer size.
If these conditions are satisfied, an `InfiniteSeq` will behave (with `i:j`
queries) as if it were one long list in memory.

Can be used with a live stream of data as long as the buffer size is big enough
to handle the data production and query rates.

* **Parameters:**
  * **iterator** ([`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)) – The source of items; consumed forward only, as far as queries
    require.
  * **buffer_len** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – How many of the most recent items stay available.
* **Raises:**
  [**OverlapsPastError**](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.OverlapsPastError) – On `s[item]` if some of the requested range has already
      left the buffer.

For example, take an iterator that cycles from 0 to 99 forever:

```pycon
>>> from itertools import cycle
>>> iterator = cycle(range(100))
```

Let’s make an `InfiniteSeq` instance for this stream, accomodating for a view of
up to 11 items.

```pycon
>>> s = InfiniteSeq(iterator, buffer_len=11)
```

Let’s ask for element 15 (which is the (15 + 1)th element (and should have a value of 15).

```pycon
>>> s[15]
15
```

Now, to get this value, the iterator will move forward up to that point;
that is, until the buffer’s head (i.e. most recent) item contains that requested (15 + 1)th element.
But the buffer is of size 11, so we still have access to a few previous elements:

```pycon
>>> s[11]
11
>>> s[5:15]
[5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
```

But if we asked for anything before index 5…

```pycon
>>> s[2:7]
Traceback (most recent call last):
    ...
OverlapsPastError: You asked for slice(2, 7, None), but the buffer only contains the index range: 5:16
```

So we can’t go backwards. But we can always go forwards:

```pycon
>>> s[95:105]
[95, 96, 97, 98, 99, 0, 1, 2, 3, 4]
```

You can also use slices with step and with negative integers (referencing the head of the buffer)

```pycon
>>> s[120:130:2]
[20, 22, 24, 26, 28]
>>> s[120:130]
[20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
>>> s[-8:-2]
[22, 23, 24, 25, 26, 27]
```

but you cannot slice farther back than the buffer

```pycon
>>> try:
...     s[-20:-2]
... except OverlapsPastError as e:
...     msg_text = str(e)
>>> print(msg_text)
You asked for slice(110, 128, None), but the buffer only contains the index range: 119:130
```

Sometimes the source provides data in chunks. Sometimes these chunks are not even of fixed size.
In those situations, you can use `itertools.chain` to “flatten” the iterator as in the following example:

```pycon
>>> from creek.infinite_sequence import InfiniteSeq
>>> from typing import Mapping
>>>
>>> class Source(Mapping):
...     n = 100
...
...     __len__ = lambda self: self.n
...
...     def __iter__(self):
...         yield from range(self.n)
...
...     def __getitem__(self, k):
...         print(f"Asking for {k}")
...         return list(range(k * 10, (k + 1) * 10))
...
>>>
>>> source = Source()
>>>
```

See that when we ask for a chunk of data, there’s a print notification about it.

```pycon
>>> assert source[3] == [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
Asking for 3
```

Now let’s make an iterator of the data and an InfiniteSeq (with buffer length 10) on top of it.

```pycon
>>> from itertools import chain
>>> iterator = chain.from_iterable(source.values())
>>> s = InfiniteSeq(iterator, 10)
```

See that when you ask for :5, you see that chunk 0 is requested.

```pycon
>>> s[:5]
Asking for 0
[0, 1, 2, 3, 4]
```

If you ask for something that’s already in the buffer, you won’t see the print notification though.

```pycon
>>> s[4:8]
[4, 5, 6, 7]
```

The following shows you how InfiniteSeq “hits” the data source as it’s getting the data it needs for the request.

```pycon
>>> s[8:12]
Asking for 1
[8, 9, 10, 11]
>>>
>>> s[40:42]
Asking for 2
Asking for 3
Asking for 4
[40, 41]
```

### *exception* creek.infinite_sequence.NotDuringError(\*args, \*\*kwargs)

Bases: [`ExceptionRaiserCallbackMixin`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.ExceptionRaiserCallbackMixin), [`IndexError`](https://docs.python.org/3/builtins/exceptions.html#IndexError)

IndexError that indicates that there was an attempt to index some data that is not contained in the buffer
(i.e. is that a part of the request is NO LONGER, or NOT YET covered by the buffer)

### *exception* creek.infinite_sequence.OverlapsFutureError(\*args, \*\*kwargs)

Bases: [`NotDuringError`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.NotDuringError)

IndexError that indicates that there was an attempt to index some data that is in the FUTURE
(i.e. is NOT YET completely covered by the buffer)

### *exception* creek.infinite_sequence.OverlapsPastError(\*args, \*\*kwargs)

Bases: [`NotDuringError`](_autosummary/creek.infinite_sequence.html.md#creek.infinite_sequence.NotDuringError)

IndexError that indicates that there was an attempt to index some data that is in the PAST
(i.e. is NO LONGER completely covered by the buffer)

### *exception* creek.infinite_sequence.RelationNotHandledError

Bases: [`TypeError`](https://docs.python.org/3/builtins/exceptions.html#TypeError)

TypeError that indicates that a relation is either not a valid one, or not handled by conditional clause.

### *class* creek.infinite_sequence.Relations(\*values)

Bases: [`Enum`](https://docs.python.org/3/library/enum.html#enum.Enum)

Point-interval and interval-interval relations.

See Allen’s interval algebra for (some of the) interval relations
([https://en.wikipedia.org/wiki/Allen%27s_interval_algebra](https://en.wikipedia.org/wiki/Allen%27s_interval_algebra)).

### creek.infinite_sequence.absolute_item(item, max_idx)

Returns an item with absolute references: i.e. with negative indices idx
resolved to max_idx + idx

```pycon
>>> absolute_item(-1, 10)
9
>>> absolute_item(slice(-4, -2, 2), 10)
slice(6, 8, 2)
```

But anything else that’s not a slice or int will be left untouched
(and will probably result in errors if you use with IndexedBuffer)

```pycon
>>> absolute_item((-7, -2), 10)
(-7, -2)
```

### creek.infinite_sequence.asis(obj)

Return `obj` unchanged (the default transform).

### creek.infinite_sequence.consume(gen, n)

Consume n iterations of generator (without returning elements)

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### creek.infinite_sequence.new_type(name, typ, doc=None)

Make a `typing.NewType` called `name` with `doc` as its docstring (`typ` is currently ignored).

### creek.infinite_sequence.none_safe_addition(x, y)

Adds the two numbers if x is not None, or return None if not

### creek.infinite_sequence.shift_slice(slice_obj, shift)

Return `slice_obj` with `start` and `stop` shifted by `shift` (`None` bounds stay `None`).

### creek.infinite_sequence.simple_interval_relationship(x, y, above_bt=<built-in function ge>, below_tt=<built-in function lt>)

Get the simple relationship between intervals x and y.

* **Parameters:**
  * **x** ([`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float)], [`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float)]]) – A point (a number), an interval (a 2-tuple of numbers), or a slice.
  * **y** ([`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float)], [`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float)]]) – An interval; a 2-tuple of numbers.
  * **above_bt** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – `above_bt(x_bt, y_bt)` boolean function (`ge` or `gt`)
    deciding if x starts after y does.
  * **below_tt** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – `below_tt(x_tt, y_tt)` boolean function (`lt` or `le`)
    deciding if x ends before y does.
* **Returns:**
  One of three relations:
  `Relations.BEFORE` if some of x is below y,
  `Relations.AFTER` if some of x is after y,
  `Relations.DURING` if x is entirely within y
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If `y` (or an interval `x`) is not a 2-tuple with `bt <= tt`.

The target `y` interval is expressed only by its bounds, but we don’t know if
these are inclusive or not. The `above_bt` and `below_tt` arguments let us
express that, by defining what “below the lowest (bt) bound” and “above the
highest (tt) bound” mean.

The function is meant to be curried (partial), for example:

```pycon
>>> from functools import partial
>>> from operator import le, lt, ge, gt
>>> default = simple_interval_relationship  # uses above_bt=ge, below_tt=lt
>>> including_bounds = partial(simple_interval_relationship, above_bt=ge, below_tt=le)
>>> excluding_bounds = partial(simple_interval_relationship, above_bt=gt, below_tt=lt)
```

Take `(4, 8)` as the target interval, and want to query the relationship of other
points and intervals with it.
No matter what the function is, they will always agree on any intervals that don’t
share any bounds.

```pycon
>>> for relation_func in (default, including_bounds, excluding_bounds):
...     print (
...         relation_func(3, (4, 8)),
...         relation_func(5, (4, 8)),
...         relation_func(9, (4, 8)),
...         relation_func((3, 7), (4, 8)),
...         relation_func((5, 7), (4, 8)),
...         relation_func((7, 9), (4, 8))
... )
Relations.BEFORE Relations.DURING Relations.AFTER Relations.BEFORE Relations.DURING Relations.AFTER
Relations.BEFORE Relations.DURING Relations.AFTER Relations.BEFORE Relations.DURING Relations.AFTER
Relations.BEFORE Relations.DURING Relations.AFTER Relations.BEFORE Relations.DURING Relations.AFTER
```

But if the two intervals share some bounds, these functions will diverge.

```pycon
>>> for relation_func in (default, including_bounds, excluding_bounds):
...     print (
...         relation_func(4, (4, 8)),
...         relation_func(8, (4, 8)),
...         relation_func((4, 7), (4, 8)),
...         relation_func((4, 8), (4, 8)),
...         relation_func((5, 8), (4, 8))
... )
Relations.DURING Relations.AFTER Relations.DURING Relations.AFTER Relations.AFTER
Relations.DURING Relations.DURING Relations.DURING Relations.DURING Relations.DURING
Relations.BEFORE Relations.AFTER Relations.BEFORE Relations.BEFORE Relations.AFTER
```

The function can be used with the FIRST argument being a slice object as well.
This can then be used to enable [i:j] access.

```pycon
>>> for relation_func in (default, including_bounds, excluding_bounds):
...     print (
...         relation_func(slice(4, 7), (4, 8)),
...         relation_func(slice(4, 8), (4, 8)),
...         relation_func(slice(5, 8), (4, 8))
... )
Relations.DURING Relations.AFTER Relations.AFTER
Relations.DURING Relations.DURING Relations.DURING
Relations.BEFORE Relations.BEFORE Relations.AFTER
```

### creek.infinite_sequence.slice_args(slice_obj)

Return the `(start, stop, step)` of a slice.

### creek.infinite_sequence.validate_interval(interval)

Asserts that input is a valid interval, raising a ValueError if not


# _autosummary/creek.labeling.html.md

# creek.labeling

Tools to label/annotate stream elements

The motivating example is the case of an incoming stream
that we need to segment, according to the detection of an event.

For example, take a stream of integers and detect the event “multiple of 5”:

```python
1->2->3->4->'multiple of 5'->6->7->...
```

When the stream is “live”, we don’t want to process it immediately, but instead
we prefer to annotate it on the fly, by adding some metadata to it.

The simplest addition of metadata information could look like:

```python
3->4->('multiple of 5', 5) -> 6 -> ...
```

One critique of using  tuples to contain both annotated (here, `5`) and annotation (here, `'multiple of 5'`)
is that the semantics aren’t explicit.
The fact that the original element was annotated the distinction of annotation and annotated is based on an
implicit convention.
This is not too much of a problem here, but becomes unwieldy in more complex situations, for example,
if we want to accommodate for multiple labels.

A `LabeledElement` `x` has an attribute `x.element`,
and a container of labels `x.labels` (list, set or dict).

Multiple labels can be used to segment streams into overlapping segments.

```python
(group0)->(group0)->(group0, group1)->(group0, group1)-> (group1)->(group1)->...
```

### Functions

| [`label_element`](_autosummary/creek.labeling.html.md#creek.labeling.label_element)(elem, label, labeled_element_cls)   | Label `element` with `label` (or add this label to the existing labels).   |
|----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------|

### Classes

| [`DictLabeledElement`](_autosummary/creek.labeling.html.md#creek.labeling.DictLabeledElement)(element)   | A LabeledElement that uses a `dict` as the labels container.                        |
|--------------------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| [`LabeledElement`](_autosummary/creek.labeling.html.md#creek.labeling.LabeledElement)(element)       | Abstract class to label elements -- that is, associate some metadata to an element. |
| [`ListLabeledElement`](_autosummary/creek.labeling.html.md#creek.labeling.ListLabeledElement)(element)   | A LabeledElement that uses a `list` as the labels container.                        |
| [`SetLabeledElement`](_autosummary/creek.labeling.html.md#creek.labeling.SetLabeledElement)(element)    | A LabeledElement that uses a `set` as the labels container.                         |

### *class* creek.labeling.DictLabeledElement(element)

Bases: [`LabeledElement`](_autosummary/creek.labeling.html.md#creek.labeling.LabeledElement)

A LabeledElement that uses a `dict` as the labels container.
Use this when you need to keep labels classified and have quick access to the
a specific class of labels.
Note that when adding a label, you need to specify it as a `{key: val, ...}`
`dict`, the keys being the (hashable) label kinds,
and the vals being the values for those kinds.

```pycon
>>> x = DictLabeledElement(42).add_label({'string': 'forty-two'})
>>> x.element
42
>>> x.labels
{'string': 'forty-two'}
>>> x.add_label({'type': 'number', 'prime': False})
DictLabeledElement(42)
>>> x.element
42
>>> assert x.labels == {'string': 'forty-two', 'type': 'number', 'prime': False}
```

#### *static* add_new_label(labels, label)

Merge the `label` dict into `labels`.

#### mk_new_labels_container

alias of [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### *class* creek.labeling.LabeledElement(element)

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Abstract class to label elements – that is, associate some metadata to an element.

To make a concrete LabeledElement, one must subclass LabeledElement and provide

- a `mk_new_labels_container`, a `LabelFactory`, which is a callable that takes
  no input and returns a new empty labels container
- an `add_new_label`, an `AddLabel`, a `(Labels, Label)` callable that adds
  a single label to the labels container.

#### add_label(label)

Add `label` to this element’s labels and return `self`.

#### *abstractmethod static* add_new_label(labels, label)

Add `label` to `labels` in place.

#### *abstractmethod static* mk_new_labels_container(self)

Return a new, empty labels container.

* **Return type:**
  [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[`Label` ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any))]

### *class* creek.labeling.ListLabeledElement(element)

Bases: [`LabeledElement`](_autosummary/creek.labeling.html.md#creek.labeling.LabeledElement)

A LabeledElement that uses a `list` as the labels container.
Use this when you need to use unhashable labels, or label insertion order matters,
or don’t need fast `label in labels` checks or label deduplication.

```pycon
>>> x = ListLabeledElement(42).add_label('forty-two')
>>> x.element
42
>>> x.labels
['forty-two']
>>> x.add_label('number')
ListLabeledElement(42)
>>> x.element
42
>>> assert x.labels == ['forty-two', 'number']
```

#### *static* add_new_label(self, object, `/`)

Append object to the end of the list.

#### mk_new_labels_container

alias of [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

### *class* creek.labeling.SetLabeledElement(element)

Bases: [`LabeledElement`](_autosummary/creek.labeling.html.md#creek.labeling.LabeledElement)

A LabeledElement that uses a `set` as the labels container.
Use this when you want to get fast `label in labels` check and/or maintain the
labels unduplicated.
Note that since `set` is the container, the labels will have to be hashable.

```pycon
>>> x = SetLabeledElement(42).add_label('forty-two')
>>> x.element
42
>>> x.labels
{'forty-two'}
>>> x.add_label('number')
SetLabeledElement(42)
>>> x.element
42
>>> assert x.labels == {'forty-two', 'number'}
```

#### *static* add_new_label()

Add an element to a set.

This has no effect if the element is already present.

#### mk_new_labels_container

alias of [`set`](https://docs.python.org/3/builtins/stdtypes.html#set)

### creek.labeling.label_element(elem, label, labeled_element_cls)

Label `element` with `label` (or add this label to the existing labels).

The `labeled_element_cls`, the `LabeledElement` class to use to label the element,
is meant to be “partialized out”, like this:

```pycon
>>> from functools import partial
>>> from creek.labeling import DictLabeledElement
>>> my_label_element = partial(label_element, labeled_element_cls=DictLabeledElement)
>>> # and then just use my_label_element(elem, label) to label elem
```

You’ll probably often want to use `DictLabeledElement`, because, for example:

```text
{'n_channels': 2, 'phase', 2, 'session': 16987485}
```

is a lot easier (and less dangerous) to use then, say:

```text
[2, 2, 16987485]
```

But there are cases where, say:

```pycon
>>> from creek.labeling import SetLabeledElement
>>> my_label_element = partial(label_element, labeled_element_cls=SetLabeledElement)
>>> x = my_label_element(42, 'divisible_by_seven')
>>> _ = my_label_element(x, 'is_a_number')
>>> 'divisible_by_seven' in x  # equivalent to 'divisible_by_seven' in x.labels
True
>>> x.labels.issuperset({'is_a_number', 'divisible_by_seven'})
True
```

is more convenient to use then using a dict with boolean values to do the same

* **Parameters:**
  * **elem** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[`Element` ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)), [`LabeledElement`](_autosummary/creek.labeling.html.md#creek.labeling.LabeledElement)]) – The element that is being labeled
  * **label** (`Label` ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any))) – The label to add to the element
  * **labeled_element_cls** – The `LabeledElement` class to use to label the element
* **Return type:**
  [`LabeledElement`](_autosummary/creek.labeling.html.md#creek.labeling.LabeledElement)
* **Returns:**
  The labeled element: a new `labeled_element_cls` wrapping `elem`, or
  `elem` itself (with the label added) if it already is a `labeled_element_cls`.


# _autosummary/creek.multi_streams.html.md

# creek.multi_streams

Merge several sorted streams into one stream of `(stream_id, item)` pairs.

Main entry points:

- `MergedStreams`: the merge, driven by `heapq.merge` on a sort key of the items
- `multi_stream_items`: tag each stream’s items with its id, one iterable per stream

```pycon
>>> from creek.multi_streams import MergedStreams
>>> list(MergedStreams({'a': [1, 3], 'b': [2]}))
[('a', 1), ('b', 2), ('a', 3)]
```

### Functions

| [`multi_stream_items`](_autosummary/creek.multi_streams.html.md#creek.multi_streams.multi_stream_items)(streams_map)        | Provides a iterable of (k1, v1_1), (k1, v1_2), ...   |
|-----------------------------------------------------------------------------------------|------------------------------------------------------|
| [`transform_methods`](_autosummary/creek.multi_streams.html.md#creek.multi_streams.transform_methods)(cls[, method_trans]) | Applies method_trans to all the methods of `cls`     |

### Classes

| [`MergedStreams`](_autosummary/creek.multi_streams.html.md#creek.multi_streams.MergedStreams)(streams_map[, sort_key])   | Creates an iterable of `(stream_id, stream_item)` pairs from a stream Mapping, that is, `{stream_id: stream, ...}`: A sort of "flattening" of the Mapping.   |
|-------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`SortKeys`](_autosummary/creek.multi_streams.html.md#creek.multi_streams.SortKeys)()                               | A few `itemgetter` sort keys, exposed as staticmethods.                                                                                                      |

### *class* creek.multi_streams.MergedStreams(streams_map, sort_key=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Creates an iterable of `(stream_id, stream_item)` pairs from a stream Mapping,
that is, `{stream_id: stream, ...}`: A sort of “flattening” of the Mapping.

This can be useful, for instance, if you want to make “slabs” of data, gathering
together all the data for a given time period, from multiple streams.

The `stream_item` will be yielded in sorted order.
Sort behavior can be modified by the `sort_key` argument which behaves like `key`
arguments of built-in like `sorted`, `heapq.merge`, `itertools.groupby`, etc.

If given, the `sort_key` function applies to `stream_item` (not to `stream_id`).

#### IMPORTANT
To function as expected, the streams should be already sorted (according
to the `sort_key` order).

The cannonical use case of this function is to “flatten”, or “weave together”
multiple streams of timestamped data. We’re given several streams that provide
`(timestamp, data)` items (where timestamps arrive in order within each stream)
and we get a single stream of `(stream_id, (timestamp, data))` items where
the `timestamp` values are yielded in sorted order.

The following example uses a dict pointing to a fixed-size list as the `stream_map`
but in general the `stream_map` will be a `Mapping` (not necessarily a dict)
whose values are potentially bound-less streams.

```pycon
>>> streams_map = {
...     'hello': [(2, 'two'), (3, 'three'), (5, 'five')],
...     'world': [(0, 'zero'), (1, 'one'), (3, 'three'), (6, 'six')]
... }
>>> streams_items = MergedStreams(streams_map)
>>> it = iter(streams_items)
>>> list(it)
[('world', (0, 'zero')),
 ('world', (1, 'one')),
 ('hello', (2, 'two')),
 ('hello', (3, 'three')),
 ('world', (3, 'three')),
 ('hello', (5, 'five')),
 ('world', (6, 'six'))]
```

### *class* creek.multi_streams.SortKeys

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A few `itemgetter` sort keys, exposed as staticmethods.

### creek.multi_streams.multi_stream_items(streams_map)

Provides a iterable of (k1, v1_1), (k1, v1_2), …

```pycon
>>> streams_map = {'hello': 'abc', 'world': [1, 2]}
>>> hello_items, world_items = multi_stream_items(streams_map)
>>> list(hello_items)
[('hello', 'a'), ('hello', 'b'), ('hello', 'c')]
>>> list(world_items)
[('world', 1), ('world', 2)]
```

### creek.multi_streams.staticmethods(cls, \*, method_trans=<class 'staticmethod'>)

Applies method_trans to all the methods of `cls`

```pycon
>>> from functools import partial
>>> staticmethods = partial(transform_methods, method_trans=staticmethod)
```

Now staticmethods is a class decorator that can be used to make all methods
be defined as staticmethods in bulk

```pycon
>>> @staticmethods
... class C:
...     foo = lambda x: x + 1
...     bar = lambda y: y * 2
>>> c = C()
>>> c.foo(6)
7
>>> c.bar(6)
12
```

### creek.multi_streams.transform_methods(cls, method_trans=<class 'staticmethod'>)

Applies method_trans to all the methods of `cls`

```pycon
>>> from functools import partial
>>> staticmethods = partial(transform_methods, method_trans=staticmethod)
```

Now staticmethods is a class decorator that can be used to make all methods
be defined as staticmethods in bulk

```pycon
>>> @staticmethods
... class C:
...     foo = lambda x: x + 1
...     bar = lambda y: y * 2
>>> c = C()
>>> c.foo(6)
7
>>> c.bar(6)
12
```


# _autosummary/creek.tools.html.md

# creek.tools

Tools to index, window and segment streams.

Everything here is a plain function or a small callable class that you compose
with `map`, `filter` and `functools.partial`; nothing depends on `Creek`.

Main entry points:

- `filter_and_index_stream`: index a stream (`enumerate` by default) and filter on the items
- `dynamically_index / DynamicIndexer`: `enumerate` where you choose how the index advances
- `BufferStats`: a fixed-size buffer that returns a statistic of its contents each time it is fed
- `segment_indices`: group a stream’s items by the interval containing their index
- `Segmenter`: feed a `BufferStats` and hand its contents to a callback after each value

```pycon
>>> from creek.tools import BufferStats
>>> list(map(BufferStats(maxlen=3, func=sum), range(5)))
[0, 1, 3, 6, 9]
```

### Functions

| [`alt_dynamically_index`](_autosummary/creek.tools.html.md#creek.tools.alt_dynamically_index)([idx_updater, start])       | Alternative to dynamically_index using itertools and partial                                                                                                                                                                          |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`always_true`](_autosummary/creek.tools.html.md#creek.tools.always_true)(x)                                    | Return `True`, whatever `x` is.                                                                                                                                                                                                       |
| [`apply_and_fanout`](_autosummary/creek.tools.html.md#creek.tools.apply_and_fanout)(seq, func, idx)                  | Apply function (that returns an Iterable) to an element of a sequence and fanout (broadcast) the resulting items, to produce an iterable of tuples each containing one of these items along with 'a copy' of the other tuple elements |
| [`apply_func_to_index`](_autosummary/creek.tools.html.md#creek.tools.apply_func_to_index)(seq, apply_to_idx, func)      | Apply `func` to the element at `apply_to_idx` of `seq`, returning a tuple.                                                                                                                                                            |
| [`count_increments`](_autosummary/creek.tools.html.md#creek.tools.count_increments)(current_idx, obj[, step])        | Index updater that ignores `obj` and advances the index by `step`.                                                                                                                                                                    |
| [`current_time`](_autosummary/creek.tools.html.md#creek.tools.current_time)(current_idx, obj)                    | Doesn't even look at current_idx or obj.                                                                                                                                                                                              |
| [`dynamically_index`](_autosummary/creek.tools.html.md#creek.tools.dynamically_index)(iterable[, start, idx_updater]) | Generalization of `enumerate(iterable)` that allows one to specify how the indices should be updated.                                                                                                                                 |
| [`fanout_and_flatten`](_autosummary/creek.tools.html.md#creek.tools.fanout_and_flatten)(iterable_of_seqs, func, idx)   | Apply apply_and_fanout to an iterable of sequences.                                                                                                                                                                                   |
| [`fanout_and_flatten_dicts`](_autosummary/creek.tools.html.md#creek.tools.fanout_and_flatten_dicts)(iterable_of_dicts, ...)  | Apply apply_and_fanout to an iterable of dicts.                                                                                                                                                                                       |
| [`filter_and_index_stream`](_autosummary/creek.tools.html.md#creek.tools.filter_and_index_stream)(stream, data_item_filt)   | Index a stream and filter it (based only on the data items).                                                                                                                                                                          |
| [`is_not_none`](_autosummary/creek.tools.html.md#creek.tools.is_not_none)(x)                                    | Return `True` if `x` is not `None`.                                                                                                                                                                                                   |
| [`return_buffer_on_stats_condition`](_autosummary/creek.tools.html.md#creek.tools.return_buffer_on_stats_condition)(stats, buffer)   | Return `buffer` if `cond(stats)` holds, else `else_val`.                                                                                                                                                                              |
| [`segment_indices`](_autosummary/creek.tools.html.md#creek.tools.segment_indices)(items, intervals, \*[, key])      | Group `items` by the `(bt, tt)` interval that contains their index.                                                                                                                                                                   |
| [`segment_overlaps`](_autosummary/creek.tools.html.md#creek.tools.segment_overlaps)(bt_tt_segment, query_bt, ...)    | Returns True if, and only if, bt_tt_segment overlaps query interval.                                                                                                                                                                  |
| [`size_increments`](_autosummary/creek.tools.html.md#creek.tools.size_increments)(current_idx, obj[, size_func])    | Index updater that advances the index by `size_func(obj)`, `len` by default.                                                                                                                                                          |

### Classes

| [`BufferStats`](_autosummary/creek.tools.html.md#creek.tools.BufferStats)([values, maxlen, func, add_new_val])   | A callable, fixed-size (fifo) buffer returning a statistic of its contents on every call.   |
|-----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| [`DynamicIndexer`](_autosummary/creek.tools.html.md#creek.tools.DynamicIndexer)([start, idx_updater])               | Turn data items into `(index, item)` pairs, with a pluggable index update rule.             |
| [`Segmenter`](_autosummary/creek.tools.html.md#creek.tools.Segmenter)(buffer[, stats_buffer_callback])         | Feed values to a `BufferStats` and hand its contents to a callback after each one.          |

### *class* creek.tools.BufferStats(values=(), maxlen=<object object>, func=<built-in function sum>, add_new_val=<method 'append' of 'collections.deque' objects>)

Bases: [`deque`](https://docs.python.org/3/library/collections.html#collections.deque)

A callable, fixed-size (fifo) buffer returning a statistic of its contents on every call.

Each call adds the input to the buffer (`deque.append` by default, configurable
through `add_new_val`) and returns `func` applied to the buffer’s contents.
Use it with `map` to get rolling-window statistics of a stream.

* **Parameters:**
  * **values** – Initial contents of the buffer.
  * **maxlen** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Size of the buffer. Required.
  * **func** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – The function computed on the buffer contents and returned on each
    call; `sum` by default.
  * **add_new_val** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – The `(buffer, new_val)` function that adds a value to the
    buffer: a `deque` method (`deque.append` by default, `deque.extend`,
    `deque.appendleft`…), its name as a string, or any function with that
    signature.
* **Raises:**
  [**TypeError**](https://docs.python.org/3/builtins/exceptions.html#TypeError) – If `maxlen` is not given, or is not an `int`.

```pycon
>>> bs = BufferStats(maxlen=4, func=sum)
>>> list(map(bs, range(7)))
[0, 1, 3, 6, 10, 14, 18]
```

See what happens when you feed the same sequence again:

```pycon
>>> list(map(bs, range(7)))
[15, 12, 9, 6, 10, 14, 18]
```

More examples:

```pycon
>>> list(map(BufferStats(maxlen=4, func=''.join), 'abcdefgh'))
['a', 'ab', 'abc', 'abcd', 'bcde', 'cdef', 'defg', 'efgh']
```

```pycon
>>> from math import prod
>>> list(map(BufferStats(maxlen=4, func=prod), range(7)))
[0, 0, 0, 0, 24, 120, 360]
```

With a different `add_new_val` choice.

```pycon
>>> bs = BufferStats(maxlen=4, func=''.join, add_new_val=deque.appendleft)
>>> list(map(bs, 'abcdefgh'))
['a', 'ba', 'cba', 'dcba', 'edcb', 'fedc', 'gfed', 'hgfe']
```

With `add_new_val=deque.extend`, data can be fed in chunks.
In the following, also see how we use iterize to get a function that
takes an iterator and returns an iterator

```pycon
>>> from creek.util import iterize
>>> window_stats = iterize(BufferStats(
...     maxlen=4, func=''.join, add_new_val=deque.extend)
... )
>>> chks = ['a', 'bc', 'def', 'gh']
>>> for x in window_stats(chks):
...     print(x)
a
abc
cdef
efgh
```

#### NOTE
To those who might think that they can optimize this for special
cases: Yes you can.
But SHOULD you? Is it worth the increase in complexity and reduction in
flexibility?
See [https://github.com/thorwhalen/umpyre/blob/master/misc/performance_of_rolling_window_stats.md](https://github.com/thorwhalen/umpyre/blob/master/misc/performance_of_rolling_window_stats.md)

### *class* creek.tools.DynamicIndexer(start=0, idx_updater=<function count_increments>)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Turn data items into `(index, item)` pairs, with a pluggable index update rule.

* **Parameters:**
  * **start** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – The index to start at (the first data item will have this index)
  * **idx_updater** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), `DataItem`], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – The `(current_idx, data_item) -> next_idx` function
    computing the index the next data item will get

Let’s take a finite stream of finite iterables (strings here):

```pycon
>>> stream = ['stream', 'of', 'different', 'sized', 'chunks']
```

The default `DynamicIndexer` just does what `enumerate` does:

```pycon
>>> counter_index = DynamicIndexer()
>>> list(map(counter_index, stream))
[(0, 'stream'), (1, 'of'), (2, 'different'), (3, 'sized'), (4, 'chunks')]
```

That’s because it uses the default `idx_updater` function just increments by one.
This function, DynamicIndexer.count_increments, is shown below

```pycon
>>> def count_increments(current_idx, data_item, step=1):
...     return current_idx + step
```

To get the index starting at 10, we can specify `start=10`, and to step the
index by 3 we can partialize `count_increments`:

```pycon
>>> from functools import partial
>>> step3 = partial(count_increments, step=3)
>>> list(map(DynamicIndexer(start=10, idx_updater=step3), stream))
[(10, 'stream'), (13, 'of'), (16, 'different'), (19, 'sized'), (22, 'chunks')]
```

You can specify any custom `idx_updater` you want: The requirements being that
this function should take `(current_idx, data_item)` as the input, and
return the next “current index”, that is, what the index of the next data item will
be.
Note that `count_increments` ignored the `data_item` completely, but sometimes
you want to take the data item into account.
For example, your data item may contain several elements, and you want your
index to index these elements, therefore you should update your index by
incrementing it with the number of elements.

We have `DynamicIndexer.size_increments` for that, the code is shown below:

```pycon
>>> def size_increments(current_idx, data_item, size_func=len):
...     return current_idx + size_func(data_item)
>>> size_index = DynamicIndexer(idx_updater=DynamicIndexer.size_increments)
>>> list(map(size_index, stream))
[(0, 'stream'), (6, 'of'), (8, 'different'), (17, 'sized'), (22, 'chunks')]
```

Q: What if I want the index of a data item to be a function of the data item itself?

A: Then you would use that function to make the `(idxof(data_item), data_item)`
pairs directly. `DynamicIndexer` is for the use case where the index of an item
depends on the (number of, sizes of, etc.) items that came before it.

#### *static* count_increments(current_idx, obj, step=1)

Index updater that ignores `obj` and advances the index by `step`.

```pycon
>>> count_increments(10, 'whatever')
11
>>> count_increments(10, 'whatever', step=5)
15
```

#### idx_updater(obj, step=1)

Index updater that ignores `obj` and advances the index by `step`.

```pycon
>>> count_increments(10, 'whatever')
11
>>> count_increments(10, 'whatever', step=5)
15
```

#### *static* size_increments(current_idx, obj, size_func=<built-in function len>)

Index updater that advances the index by `size_func(obj)`, `len` by default.

```pycon
>>> size_increments(10, 'abc')
13
```

### *class* creek.tools.Segmenter(buffer, stats_buffer_callback=<function return_buffer_on_stats_condition>)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Feed values to a `BufferStats` and hand its contents to a callback after each one.

Each call `seg(new_val)` adds `new_val` to `buffer` (which returns its
statistic), then returns `stats_buffer_callback(stats, list(buffer))`.
With the default callback that is the buffer contents when the statistic is
not `None`, and `None` otherwise.

* **Parameters:**
  * **buffer** ([`BufferStats`](_autosummary/creek.tools.html.md#creek.tools.BufferStats)) – The `BufferStats` instance that stores values and computes the
    statistic.
  * **stats_buffer_callback** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – `(stats, buffer_contents) -> result`;
    `return_buffer_on_stats_condition` by default.

```pycon
>>> gen = iter(range(200))
>>> bs = BufferStats(maxlen=10, func=sum)
>>> return_if_stats_is_odd = partial(
...     return_buffer_on_stats_condition,
...     cond=lambda x: x%2 == 1, else_val='The sum is not odd!'
... )
>>> seg = Segmenter(buffer=bs, stats_buffer_callback=return_if_stats_is_odd)
```

Since the sum of the values in the buffer [1] is odd, the buffer is returned:

```pycon
>>> seg(new_val=1)
[1]
```

Adding `1 + 2` is still odd so:

```pycon
>>> seg(new_val=2)
[1, 2]
```

Now since `1 + 2 + 5` is even, the `else_val` of `return_if_stats_is_odd`
is returned instead

```pycon
>>> seg(new_val=5)
'The sum is not odd!'
```

#### stats_buffer_callback(buffer, cond=<function is_not_none>, else_val=None)

Return `buffer` if `cond(stats)` holds, else `else_val`.

The default `stats_buffer_callback` of `Segmenter`; partialize `cond` and
`else_val` to make your own.

```pycon
>>> return_buffer_on_stats_condition(
... stats=3, buffer=[1,2,3,4], cond=lambda x: x%2 == 1
... )
[1, 2, 3, 4]
>>> return_buffer_on_stats_condition(
... stats=3, buffer=[1,2,3,4], cond=lambda x: x%2 == 0, else_val='3 is not even!'
... )
'3 is not even!'
```

### creek.tools.alt_dynamically_index(idx_updater=<function count_increments>, start=0)

Alternative to dynamically_index using itertools and partial

```pycon
>>> def size_increments(current_idx, data_item, size_func=len):
...     return current_idx + size_func(data_item)
...
>>> stream = ['stream', 'of', 'different', 'sized', 'chunks']
>>> indexer = alt_dynamically_index(size_increments)
>>> t = list(indexer(stream))
>>> assert t == [(0, 'stream'), (6, 'of'), (8, 'different'), (17, 'sized'),
...              (22, 'chunks')]
```

### creek.tools.always_true(x)

Return `True`, whatever `x` is.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### creek.tools.apply_and_fanout(seq, func, idx)

Apply function (that returns an Iterable) to an element of a sequence
and fanout (broadcast) the resulting items, to produce an iterable of tuples each
containing
one of these items along with ‘a copy’ of the other tuple elements

```pycon
>>> list(apply_and_fanout([1, 'abc', 3], iter, 1))
[(1, 'a', 3), (1, 'b', 3), (1, 'c', 3)]
>>> list(apply_and_fanout(['bob', 'alice', 2], lambda x: x * ['hi'], 2))
[('bob', 'alice', 'hi'), ('bob', 'alice', 'hi')]
>>> list(apply_and_fanout(["bob", "alice", 2], lambda x: x.upper(), 1))
[('bob', 'A', 2), ('bob', 'L', 2), ('bob', 'I', 2), ('bob', 'C', 2), ('bob', 'E', 2)]
```

#### SEE ALSO
`fanout_and_flatten` and `fanout_and_flatten_dicts`

* **Return type:**
  [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)]

### creek.tools.apply_func_to_index(seq, apply_to_idx, func)

Apply `func` to the element at `apply_to_idx` of `seq`, returning a tuple.

```pycon
>>> apply_func_to_index([1, 2, 3], 1, lambda x: x * 10)
(1, 20, 3)
```

If you’re going to apply the same function to the same index, you might
want to partialize `apply_func_to_index` to be able to reuse it simply:

```pycon
>>> from functools import partial
>>> f = partial(apply_func_to_index, apply_to_idx=0, func=str.upper)
>>> list(map(f, ['abc', 'defgh']))
[('A', 'b', 'c'), ('D', 'e', 'f', 'g', 'h')]
```

### creek.tools.count_increments(current_idx, obj, step=1)

Index updater that ignores `obj` and advances the index by `step`.

```pycon
>>> count_increments(10, 'whatever')
11
>>> count_increments(10, 'whatever', step=5)
15
```

### creek.tools.current_time(current_idx, obj)

Doesn’t even look at current_idx or obj. Just gives the current time

### creek.tools.dynamically_index(iterable, start=0, idx_updater=<function count_increments>)

Generalization of `enumerate(iterable)` that allows one to specify how the
indices should be updated.

The default is the same behavior as `enumerate`: Starts with 0 and increments by 1.

* **Parameters:**
  * **iterable** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)) – The items to index.
  * **start** – The index of the first item.
  * **idx_updater** – `(current_idx, item) -> next_idx`; `count_increments`
    (add 1) by default, `size_increments` adds `len(item)`.
* **Returns:**
  An iterator of `(index, item)` pairs.

#### SEE ALSO
`DynamicIndexer`, the callable doing the work, when you want to apply the
same indexing rule to several streams or keep the current index around.

```pycon
>>> stream = ['stream', 'of', 'different', 'sized', 'chunks']
>>> assert (list(dynamically_index(stream, start=2))
...     == list(enumerate(stream, start=2))
...     == [(2, 'stream'), (3, 'of'), (4, 'different'), (5, 'sized'), (6, 'chunks')]
... )
```

Say we wanted to increment the indices according to the size of the last item
instead of just incrementing by 1 at every iteration tick…

```pycon
>>> def size_increments(current_idx, data_item, size_func=len):
...     return current_idx + size_func(data_item)
>>> size_index = DynamicIndexer(idx_updater=DynamicIndexer.size_increments)
>>> list(map(size_index, stream))
[(0, 'stream'), (6, 'of'), (8, 'different'), (17, 'sized'), (22, 'chunks')]
```

### creek.tools.fanout_and_flatten(iterable_of_seqs, func, idx, aggregator=<built-in method from_iterable of type object>)

Apply apply_and_fanout to an iterable of sequences.

```pycon
>>> seq_iterable = [('abcdef', 'first'), ('ghij', 'second')]
>>> func = lambda a: zip(*([iter(a)] * 2))  # func is a chunker
>>> assert list(fanout_and_flatten(seq_iterable, func, 0)) == [
...     (('a', 'b'), 'first'),
...     (('c', 'd'), 'first'),
...     (('e', 'f'), 'first'),
...     (('g', 'h'), 'second'),
...     (('i', 'j'), 'second')
... ]
```

### creek.tools.fanout_and_flatten_dicts(iterable_of_dicts, func, fields, idx_field, aggregator=<built-in method from_iterable of type object>)

Apply apply_and_fanout to an iterable of dicts.

```pycon
>>> iterable_of_dicts = [
...     {'wf': 'abcdef', 'tag': 'first'}, {'wf': 'ghij', 'tag': 'second'}
... ]
>>> func = lambda a: zip(*([iter(a)] * 2))  # func is a chunker
>>> fields = ['wf', 'tag']
>>> idx_field = 'wf'
>>> assert list(
...     fanout_and_flatten_dicts(iterable_of_dicts, func, fields, idx_field)) == [
...         {'wf': ('a', 'b'), 'tag': 'first'},
...         {'wf': ('c', 'd'), 'tag': 'first'},
...         {'wf': ('e', 'f'), 'tag': 'first'},
...         {'wf': ('g', 'h'), 'tag': 'second'},
...         {'wf': ('i', 'j'), 'tag': 'second'}
... ]
```

### creek.tools.filter_and_index_stream(stream, data_item_filt, timestamper=<class 'enumerate'>)

Index a stream and filter it (based only on the data items).

* **Parameters:**
  * **stream** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)) – The items to index and filter.
  * **data_item_filt** – A predicate on the data item, or a non-callable value:
    items equal to that value are then dropped.
  * **timestamper** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`DataItem`], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), `DataItem`]]) – Turns the stream into `(index, item)` pairs; `enumerate`
    by default.
* **Returns:**
  An iterator of `(index, item)` pairs for the items that pass the filter.

```pycon
>>> assert (
... list(filter_and_index_stream('this  is   a   stream', data_item_filt=' ')) == [
... (0, 't'),
... (1, 'h'),
... (2, 'i'),
... (3, 's'),
... (6, 'i'),
... (7, 's'),
... (11, 'a'),
... (15, 's'),
... (16, 't'),
... (17, 'r'),
... (18, 'e'),
... (19, 'a'),
... (20, 'm')
... ])
```

```pycon
>>> list(filter_and_index_stream(
...     [1, 2, 3, 4, 5, 6, 7, 8],
...     data_item_filt=lambda x: x % 2))
[(0, 1), (2, 3), (4, 5), (6, 7)]
```

### creek.tools.is_not_none(x)

Return `True` if `x` is not `None`.

### creek.tools.return_buffer_on_stats_condition(stats, buffer, cond=<function is_not_none>, else_val=None)

Return `buffer` if `cond(stats)` holds, else `else_val`.

The default `stats_buffer_callback` of `Segmenter`; partialize `cond` and
`else_val` to make your own.

```pycon
>>> return_buffer_on_stats_condition(
... stats=3, buffer=[1,2,3,4], cond=lambda x: x%2 == 1
... )
[1, 2, 3, 4]
>>> return_buffer_on_stats_condition(
... stats=3, buffer=[1,2,3,4], cond=lambda x: x%2 == 0, else_val='3 is not even!'
... )
'3 is not even!'
```

### creek.tools.segment_indices(items, intervals, `*`, key=None)

Group `items` by the `(bt, tt)` interval that contains their index.

Both iterables are consumed once, lazily, in step: `items` must be in
non-decreasing index order, `intervals` sorted and non-overlapping, each half-open
(`bt <= index < tt`, as in `segment_overlaps`). One list is yielded per interval,
empty if no item fell in it; items outside every interval are dropped. Intervals after
the last one that received an item are not yielded (so `intervals` may be infinite).

`key` extracts the index from an item (default: the item is its own index).

```pycon
>>> list(segment_indices(range(7), [(0, 2), (2, 4), (4, 6)]))
[[0, 1], [2, 3], [4, 5]]
>>> list(segment_indices([0, 1, 5, 6], [(0, 2), (2, 4), (4, 7)]))
[[0, 1], [], [5, 6]]
```

The target use case, slabs from a flattened multi-stream:

```pycon
>>> from creek.multi_streams import MergedStreams
>>> flat = MergedStreams({'hello': [(2, 'two'), (3, 'three')], 'world': [(0, 'zero'), (3, 'three')]})
>>> [[name for name, _ in slab] for slab in
...  segment_indices(flat, [(0, 2), (2, 4)], key=lambda x: x[1][0])]
[['world'], ['hello', 'hello', 'world']]
```

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)]

### creek.tools.segment_overlaps(bt_tt_segment, query_bt, query_tt)

Returns True if, and only if, bt_tt_segment overlaps query interval.

A `bt_tt_segment` will need to be of the `(bt, tt, *data)` format.
That is, an iterable of at least two elements (the `bt` and `tt`) followed with
more elements (the actual segment data).

This function is made to be curried, as shown in the following example:

```pycon
>>> from functools import partial
>>> overlapping_segments_filt = partial(segment_overlaps, query_bt=4, query_tt=8)
>>>
>>> list(filter(overlapping_segments_filt, [
...     (1, 3, 'completely before'),
...     (2, 4, 'still completely before (upper bounds are strict)'),
...     (3, 6, 'partially before, but overlaps bottom'),
...     (4, 5, 'totally', 'inside'),  # <- note this tuple has 4 elements
...     (5, 8),  # <- note this tuple has only the minimum (2) elements,
...     (7, 10, 'partially after, but overlaps top'),
...     (1, 10, 'contains the query'),
...     (8, 11, 'completely after (strict upper bound)'),
...     (100, 101, 'completely after (obviously)')
... ]))
[(3, 6, 'partially before, but overlaps bottom'),
(4, 5, 'totally', 'inside'),
(5, 8),
(7, 10, 'partially after, but overlaps top'),
(1, 10, 'contains the query')]
```

### creek.tools.size_increments(current_idx, obj, size_func=<built-in function len>)

Index updater that advances the index by `size_func(obj)`, `len` by default.

```pycon
>>> size_increments(10, 'abc')
13
```


# _autosummary/creek.util.html.md

# creek.util

Iterator, cursor and function-composition utilities used across creek.

Main entry points:

- `iterize`: turn an `In -> Out` function into an `Iterator[In] -> Iterator[Out]` one
- `Pipe`: compose functions into one callable
- `iterate_skipping_errors`: iterate, skipping (and optionally reporting) exceptions
- `to_iterator, cursor_to_iterator, iterator_to_cursor`: convert between iterables, iterators and argument-less “cursor” functions

```pycon
>>> from creek.util import iterize
>>> list(iterize(str.upper)(['a', 'b']))
['A', 'B']
```

### Functions

| [`cls_wrap`](_autosummary/creek.util.html.md#creek.util.cls_wrap)(cls, obj)                                | Wrap `obj` in `cls`: a subclass wrapping instances at construction if `obj` is a class, else `cls(obj)`.   |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| [`cursor_to_iterator`](_autosummary/creek.util.html.md#creek.util.cursor_to_iterator)(cursor[, sentinel])            | Get an iterator from a cursor function.                                                                    |
| [`identity_func`](_autosummary/creek.util.html.md#creek.util.identity_func)(x)                                  | Return `x` unchanged.                                                                                      |
| [`iterable_to_cursor`](_autosummary/creek.util.html.md#creek.util.iterable_to_cursor)(iterable)                      | Get a cursor function from an iterable.                                                                    |
| [`iterable_to_iterator`](_autosummary/creek.util.html.md#creek.util.iterable_to_iterator)(iterable[, sentinel])        | Return `iter(iterable)`, or, given a sentinel, an iterator stopping just before that value.                |
| [`iterate_skipping_errors`](_autosummary/creek.util.html.md#creek.util.iterate_skipping_errors)(g[, error_callback, ...]) | Iterate over a generator, skipping errors and calling an error callback if provided.                       |
| [`iterate_until_exception`](_autosummary/creek.util.html.md#creek.util.iterate_until_exception)(iterator[, ...])          | Call `next` on `iterator` until one of `interrupt_exceptions` is raised, then print `ending`.              |
| [`iterator_to_cursor`](_autosummary/creek.util.html.md#creek.util.iterator_to_cursor)(iterator[, default])           | Get a cursor function for the input iterator.                                                              |
| [`iterize`](_autosummary/creek.util.html.md#creek.util.iterize)(func[, name])                             | From an In->Out function, makes a Iterator[In]->Itertor[Out] function.                                     |
| [`static_identity_method`](_autosummary/creek.util.html.md#creek.util.static_identity_method)(x)                         | Return `x` unchanged.                                                                                      |
| [`to_iterator`](_autosummary/creek.util.html.md#creek.util.to_iterator)()                                     | Get an iterator from an iterable or a cursor function                                                      |

### Classes

| [`CursorFunc`](_autosummary/creek.util.html.md#creek.util.CursorFunc)(\*args, \*\*kwargs)   | An argument-less function returning an iterator's values                     |
|-----------------------------------------------------------------------------------|------------------------------------------------------------------------------|
| [`IterableType`](_autosummary/creek.util.html.md#creek.util.IterableType)(\*args, \*\*kwargs) | An iterable type that can actually be used in singledispatch                 |
| [`IteratorType`](_autosummary/creek.util.html.md#creek.util.IteratorType)(\*args, \*\*kwargs) | An iterator type that can actually be used in singledispatch                 |
| [`Pipe`](_autosummary/creek.util.html.md#creek.util.Pipe)(\*funcs, \*\*named_funcs)   | Simple function composition.                                                 |
| [`PreIter`](_autosummary/creek.util.html.md#creek.util.PreIter)()                        | Namespace holding `skip_items`, a `pre_iter` that skips the first `n` items. |
| [`stream_util`](_autosummary/creek.util.html.md#creek.util.stream_util)()                    | A namespace of small stream helpers.                                         |

### Exceptions

| [`IteratorExit`](_autosummary/creek.util.html.md#creek.util.IteratorExit)   | Raised when an iterator should quit being iterated on, signaling this event any process that cares to catch the signal.   |
|-----------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------|

### *class* creek.util.CursorFunc(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

An argument-less function returning an iterator’s values

### *class* creek.util.IterableType(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

An iterable type that can actually be used in singledispatch

```pycon
>>> assert isinstance([1, 2, 3], IterableType)
>>> assert not isinstance(2, IterableType)
```

### *exception* creek.util.IteratorExit

Bases: [`BaseException`](https://docs.python.org/3/builtins/exceptions.html#BaseException)

Raised when an iterator should quit being iterated on, signaling this event
any process that cares to catch the signal.
We chose to inherit directly from `BaseException` instead of `Exception`
for the same reason that `GeneratorExit` does: Because it’s not technically
an error.

See: [https://docs.python.org/3/library/exceptions.html#GeneratorExit](https://docs.python.org/3/library/exceptions.html#GeneratorExit)

### *class* creek.util.IteratorType(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

An iterator type that can actually be used in singledispatch

```pycon
>>> assert isinstance(iter([1, 2, 3]), IteratorType)
>>> assert not isinstance([1, 2, 3], IteratorType)
```

### *class* creek.util.Pipe(\*funcs, \*\*named_funcs)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Simple function composition. That is, gives you a callable that implements input -> f_1 -> … -> f_n -> output.

```pycon
>>> def foo(a, b=2):
...     return a + b
>>> f = Pipe(foo, lambda x: print(f"x: {x}"))
>>> f(3)
x: 5
>>> len(f)
2
```

You can name functions, but this would just be for documentation purposes.
The names are completely ignored.

```pycon
>>> g = Pipe(
...     add_numbers = lambda x, y: x + y,
...     multiply_by_2 = lambda x: x * 2,
...     stringify = str
... )
>>> g(2, 3)
'10'
>>> len(g)
3
```

### Notes

- Pipe instances don’t have a \_\_name_\_ etc. So some expectations of normal functions are not met.
- Pipe instance are pickalable (as long as the functions that compose them are)

You can specify a single functions:

```pycon
>>> Pipe(lambda x: x + 1)(2)
3
```

but

```pycon
>>> Pipe()
Traceback (most recent call last):
  ...
ValueError: You need to specify at least one function!
```

You can specify an instance name and/or doc with the special (reserved) argument
names `__name__` and `__doc__` (which therefore can’t be used as function names):

```pycon
>>> f = Pipe(map, add_it=sum, __name__='map_and_sum', __doc__='Apply func and add')
>>> f(lambda x: x * 10, [1, 2, 3])
60
>>> f.__name__
'map_and_sum'
>>> f.__doc__
'Apply func and add'
```

### *class* creek.util.PreIter

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Namespace holding `skip_items`, a `pre_iter` that skips the first `n` items.

#### skip_items(instance, n)

Skip the first `n` items of `instance`.

### creek.util.cls_wrap(cls, obj)

Wrap `obj` in `cls`: a subclass wrapping instances at construction if `obj` is a class, else `cls(obj)`.

### creek.util.cursor_to_iterator(cursor, sentinel=<creek.util.no_sentinel object>)

Get an iterator from a cursor function.

A cursor function is a callable that you call (without arguments) to get items of
data one by one.

Sometimes, especially in live io contexts, that’s the kind interface you’re given
to consume a stream.

```pycon
>>> cursor = iter([1, 2, 3]).__next__
>>> assert not isinstance(cursor, Iterator)
>>> assert not isinstance(cursor, Iterable)
>>> assert callable(cursor)
```

If you want to consume your stream as an iterator instead, use `cursor_to_iterator`.

```pycon
>>> iterator = cursor_to_iterator(cursor)
>>> assert isinstance(iterator, Iterator)
>>> list(iterator)
[1, 2, 3]
```

If you want your iterator to stop (without a fuss) as soon as the cursor returns a
particular element (called a sentinel), say it:

```pycon
>>> cursor = iter([1, 2, None, None, 3]).__next__
>>> iterator = cursor_to_iterator(cursor, sentinel=None)
>>> list(iterator)
[1, 2]
```

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)

### creek.util.identity_func(x)

Return `x` unchanged.

### creek.util.iterable_to_cursor(iterable)

Get a cursor function from an iterable.

* **Return type:**
  [`CursorFunc`](_autosummary/creek.util.html.md#creek.util.CursorFunc)

### creek.util.iterable_to_iterator(iterable, sentinel=<creek.util.no_sentinel object>)

Return `iter(iterable)`, or, given a sentinel, an iterator stopping just before that value.

```pycon
>>> iterable = [1, 2, 3]
>>> iterator = iterable_to_iterator(iterable)
>>> assert isinstance(iterator, Iterator)
>>> assert list(iterator) == iterable
```

You can also specify a sentinel, which will result in the iterator stoping just
before it encounters that sentinel value

```pycon
>>> iterable = [1, 2, 3, 4, None, None, 7]
>>> iterator = iterable_to_iterator(iterable, None)
>>> assert isinstance(iterator, Iterator)
>>> list(iterator)
[1, 2, 3, 4]
```

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)

### creek.util.iterate_skipping_errors(g, error_callback=None, caught_exceptions=(<class 'Exception'>, ))

Iterate over a generator, skipping errors and calling an error callback if provided.

* **Parameters:**
  * **g** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)) – The generator to iterate over
  * **error_callback** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`BaseException`](https://docs.python.org/3/builtins/exceptions.html#BaseException)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A callback to call when an error is encountered.
  * **caught_exceptions** ([`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`BaseException`](https://docs.python.org/3/builtins/exceptions.html#BaseException)]) – The exceptions to catch and skip.
* **Return type:**
  [`Generator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Generator)
* **Returns:**
  A generator that yields the values of the original generator,
  skipping errors.

```pycon
>>> list(iterate_skipping_errors(map(lambda x: 1 / x, [1, 0, 2])))
[1.0, 0.5]
>>> list(iterate_skipping_errors(map(lambda x: 1 / x, [1, 0, 2]), print))
division by zero
[1.0, 0.5]
```

See [https://github.com/i2mint/creek/issues/6](https://github.com/i2mint/creek/issues/6) for more info.

### creek.util.iterate_until_exception(iterator, interrupt_exceptions=(<class 'StopIteration'>, <class 'creek.util.IteratorExit'>, <class 'KeyboardInterrupt'>))

Call `next` on `iterator` until one of `interrupt_exceptions` is raised, then print `ending`.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### creek.util.iterator_to_cursor(iterator, default=<creek.util.no_default object>)

Get a cursor function for the input iterator.

```pycon
>>> iterator = iter([1, 2, 3])
>>> cursor = iterator_to_cursor(iterator)
>>> assert callable(cursor)
>>> assert cursor() == 1
>>> assert list(cursor_to_iterator(cursor)) == [2, 3]
```

Note how we consumed the cursor till the end; by using cursor_to_iterator.
Indeed, `list(iter(cursor))` wouldn’t have worked since a cursor isn’t a iterator,
but a callable to get the items an the iterator would give you.

You can specify a default. The default has the same role that it has for the
`next` function: It makes the cursor function return that default when the iterator
has been “consumed” (i.e. would raise a `StopIteration`).

```pycon
>>> iterator = iter([1, 2])
>>> cursor = iterator_to_cursor(iterator, None)
>>> assert callable(cursor)
>>> cursor()
1
>>> cursor()
2
```

And then…

```pycon
>>> assert cursor() is None
>>> assert cursor() is None
```

forever.

* **Return type:**
  [`CursorFunc`](_autosummary/creek.util.html.md#creek.util.CursorFunc)

### creek.util.iterize(func, name=None)

From an In->Out function, makes a Iterator[In]->Itertor[Out] function.

```pycon
>>> f = lambda x: x * 10
>>> f(2)
20
>>> iterized_f = iterize(f)
>>> list(iterized_f(iter([1,2,3])))
[10, 20, 30]
```

### creek.util.static_identity_method(x)

Return `x` unchanged.

### *class* creek.util.stream_util

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A namespace of small stream helpers.

#### always_true(\*\*kwargs)

Return `True`.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

#### do_nothing(\*\*kwargs)

Return `None`.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### rewind(instance)

Seek `instance` back to 0.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### skip_lines(instance, n_lines_to_skip=0)

Seek `instance` back to 0 (`n_lines_to_skip` is currently ignored).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### creek.util.to_iterator(x, sentinel=<creek.util.no_sentinel object>)

### creek.util.to_iterator(x, sentinel=<creek.util.no_sentinel object>)

### creek.util.to_iterator(x, sentinel=<creek.util.no_sentinel object>)

Get an iterator from an iterable or a cursor function

```pycon
>>> from typing import Iterator
>>> it = to_iterator([1, 2, 3])
>>> assert isinstance(it, Iterator)
>>> list(it)
[1, 2, 3]
>>> list(it)
[]
```

```pycon
>>> cursor = iter([1, 2, 3]).__next__
>>> assert isinstance(cursor, CursorFunc)
>>> it = to_iterator(cursor)
>>> assert isinstance(it, Iterator)
>>> list(it)
[1, 2, 3]
>>> list(it)
[]
```

You can use sentinels too

```pycon
>>> list(to_iterator([1, 2, None, 4], sentinel=None))
[1, 2]
>>> cursor = iter([1, 2, 3, 4, 5]).__next__
>>> list(to_iterator(cursor, sentinel=4))
[1, 2, 3]
```


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-29 19:04 UTC** from commit ed82f84 on branch master, for **creek 0.1.41** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.41) is behind the latest release on PyPI (0.1.42): `pip install creek` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | ed82f8428a6ad6d2e356fd86aec624adc47824a6 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/creek          |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/creek                                                                  |
| Run          | 52592103793                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | ed82f8428a6ad6d2e356fd86aec624adc47824a6 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #006e57                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.1.42, newer than the documented version (0.1.41).

## Reproduce

```bash
git clone https://github.com/i2mint/creek && cd creek
git checkout ed82f8428a6ad6d2e356fd86aec624adc47824a6
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


