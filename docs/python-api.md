# Python API

The module `admiral` transforms numpy arrays. The engine reads and writes the memory of the arrays.
The section "Copies" lists the cases that need extra memory.

## Install

The wheels need Python 3.10 or newer on Linux (x86-64, arm64; glibc and musl), macOS (arm64, x86-64) or Windows (x86-64). The arm64 macOS wheel has one engine. Each other wheel selects the engine for the CPU at run time.

```bash
pip install pyadmiral
```

This command builds the module from the source tree. It needs a compiler from [Install and use](install.md).

```bash
pip install .
```

That module targets the CPU of the build machine.
This command makes a module that selects the engine for the CPU at run time:

```bash
pip install . -C cmake.define.ADM_TARGET_ARCH=x86-64 -C cmake.define.ADM_DISPATCH=ON
```

## Plan

A plan holds one transform. Use it when a shape repeats.

```{literalinclude} ../examples/python/api.py
:start-after: [doc:plan]
:end-before: [doc:plan-end]
:language: python
```

`admiral.Plan(shape, dtype, *, axes=None, nthreads=0, effort='estimate', pin_threads=False)`

| Argument | Meaning |
|----------|---------|
| `shape` | Shape of the array before `forward`, with the batch dimensions. |
| `dtype` | dtype of the array before `forward`: `float32`, `float64`, `longdouble` or the complex type of one of them. A real dtype gives a real transform. |
| `axes` | The axes to transform. The default is all axes. The spectrum of a real transform has `n // 2 + 1` points on the last one in this list. |
| `nthreads` | `0` selects the threads from the size. `1` runs serially. |
| `effort` | `'fast'` makes the plan in the shortest time. `'measure'` also times the close candidates. |
| `pin_threads` | Binds each thread to a CPU. |

| Method | Meaning |
|--------|---------|
| `forward(x, out=None, fct=None)` | Transforms `x` into `out` and returns `out`. `fct` multiplies the result. Its default is 1. |
| `inverse(x, out=None, fct=None, *, overwrite_x=False)` | Inverse transform. The default `fct` is 1 divided by the number of points, so `inverse(forward(x))` gives `x`. |

A plan has the attributes `shape`, `dtype`, `axes`, `spectrum_shape` and `spectrum_dtype`.
A plan accepts arrays of any strides. The first call with new strides takes more time than the next ones. A plan keeps the last two layouts.
Without `out`, the result is a new array. With `out=x`, a complex transform runs in place.
The data of a new array of 32 KiB or more starts on a cache line. A complex transform of several axes takes up to 1.3 times longer in an `out` that does not.

## Real transforms

```{literalinclude} ../examples/python/api.py
:start-after: [doc:real]
:end-before: [doc:real-end]
:language: python
```

A real transform also runs in place. The real array and the spectrum must start at the same address.
The last transformed axis must be contiguous in both arrays. The strides of the other axes must be equal.

```{literalinclude} ../examples/python/api.py
:start-after: [doc:real-in-place]
:end-before: [doc:real-in-place-end]
:language: python
```

## Functions

The Fourier transforms have the names and the first arguments of `numpy.fft`. The cosine and sine transforms have those of `scipy.fft`.

| Functions | Arguments | Transform |
|-----------|-----------|-----------|
| `fft`, `ifft`, `rfft`, `irfft`, `hfft`, `ihfft` | `x, n=None, axis=-1, norm=None` | One axis |
| `fft2`, `ifft2`, `rfft2`, `irfft2` | `x, s=None, axes=(-2, -1), norm=None` | Two axes |
| `fftn`, `ifftn`, `rfftn`, `irfftn` | `x, s=None, axes=None, norm=None` | The `axes`, or all |
| `dct`, `idct`, `dst`, `idst` | `x, type=2, n=None, axis=-1, norm=None` | One axis |
| `dctn`, `idctn`, `dstn`, `idstn` | `x, type=2, s=None, axes=None, norm=None` | The `axes`, or all |

```{literalinclude} ../examples/python/api.py
:start-after: [doc:functions]
:end-before: [doc:functions-end]
:language: python
```

Each function also takes the keywords `out`, `nthreads` and `overwrite_x`.
`n` or `s` gives the length of each transformed axis. The function cuts a longer axis and pads a shorter one with zeros.
`next_fast_len(target)` gives the next length that has a fast transform. Set `real=True` for the length of a real transform.

The cosine and sine transforms have the types 1 to 4, for real arrays in single or double precision. They have no `Plan`.
`norm="ortho"` makes each of them orthogonal.

`complex64` and `float32` stay in single precision. `float16` gives single precision, and integers give double precision.
`x` can be a list or any other object that `numpy.asarray` accepts. A `Plan` takes only arrays of its own dtype and shape.

The module keeps the last plans of these calls and their threads, for the next call with the same shape, dtype,
axes and `nthreads`. It keeps four plans at most, for 32 MiB of arrays in total. A `Plan` has no such limits.
Each thread also keeps up to 64 MiB of work memory for its next transform. The thread frees it when it ends.

## Examples

These programs are in [examples/python](https://github.com/DiamonDinoia/admiral/tree/master/examples/python).

| Program | Shows |
|---------|-------|
| `spectrogram.py` | Real transforms of overlapping frames, without a copy of a frame |
| `blur.py` | A filter on images, in one buffer |
| `poisson.py` | A 3-D partial differential equation |
| `threads.py` | One plan in several Python threads |
| `api.py` | The code on this page |

```{literalinclude} ../examples/python/poisson.py
:language: python
```

## Copies

A complex transform copies no array. These transforms use extra memory:

- A function copies `x` if it pads or converts `x`: `fft`, `ifft` and their variants copy a complex `x` into the result, and the other transforms use a temporary array. `hfft` always does.
- `fft`, `ifft` and their variants do not convert a real `x` to complex. They run the real transform in the result and fill the other half.
- A real inverse of two axes or more works inside the spectrum. It makes one copy of `x`, unless `overwrite_x` is true or the transform runs in place. A `longdouble` inverse of one axis does the same.
- A real transform of an axis that is not contiguous goes through a buffer of about 128 KiB for each thread. A real transform in place does the same.
- A cosine or sine transform works in the result. An axis that is not contiguous goes through a buffer of about 128 KiB for each thread.
- An axis goes through a buffer of one line if its stride is negative or not a multiple of the item size. Strided `longdouble` lines do the same.

## Threads

Threads start at 2^15 points. One real line runs on one thread, and so do complex lines of some lengths.
A call releases the GIL for arrays of 1024 elements or more.
A later `os.sched_setaffinity` does not move the threads of a plan.
Several Python threads can use one plan at the same time.
One-off calls and separate plans in several Python threads do not divide the CPUs among them.
With `k` such threads, set `nthreads` to the number of CPUs divided by `k`.
The module also runs on free-threaded Python and does not enable the GIL there.
A plan works in the child after `os.fork()`. `pickle` and `copy` make a new plan with the same arguments.
