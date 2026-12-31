# Python module

The module `admiral` computes discrete Fourier, cosine and sine transforms of NumPy arrays.
[Installation](install.md#python-module) explains how to install it.

The functions for Fourier transforms have the same names, arguments and results as those of `numpy.fft`, and the functions for cosine and sine transforms follow `scipy.fft`.
The class `Plan` is intended for repeated transforms of arrays with the same shape.

## Basic usage

For a single transform, call one of the functions.

```{literalinclude} ../examples/python/api.py
:start-after: [doc:functions]
:end-before: [doc:functions-end]
:language: python
```

If you transform many arrays of the same shape and type, create a plan and execute it for each array.
The plan can write the result to an existing array, including the input array itself.

```{literalinclude} ../examples/python/api.py
:start-after: [doc:plan]
:end-before: [doc:plan-end]
:language: python
```

A plan for a real data type computes real transforms.

```{literalinclude} ../examples/python/api.py
:start-after: [doc:real]
:end-before: [doc:real-end]
:language: python
```

## Standard FFTs

```{eval-rst}
.. currentmodule:: admiral
.. autosummary::
   :toctree: generated/

   fft
   ifft
   fft2
   ifft2
   fftn
   ifftn
```

## Real FFTs

```{eval-rst}
.. currentmodule:: admiral
.. autosummary::
   :toctree: generated/

   rfft
   irfft
   rfft2
   irfft2
   rfftn
   irfftn
```

## Hermitian FFTs

```{eval-rst}
.. currentmodule:: admiral
.. autosummary::
   :toctree: generated/

   hfft
   ihfft
```

## Discrete cosine and sine transforms

```{eval-rst}
.. currentmodule:: admiral
.. autosummary::
   :toctree: generated/

   dct
   idct
   dctn
   idctn
   dst
   idst
   dstn
   idstn
```

## Plans

```{eval-rst}
.. currentmodule:: admiral
.. autoclass:: Plan
   :members:
```

## Helper routines

```{eval-rst}
.. currentmodule:: admiral
.. autosummary::
   :toctree: generated/

   next_fast_len
```

The module has no equivalent of `fftfreq`, `rfftfreq`, `fftshift` and `ifftshift`.
The functions of `numpy.fft` with these names also work with the results of Admiral.

## Type promotion

The precision of the result follows that of the input.

| Input | Calculation and result |
|-------|------------------------|
| `float16`, `float32`, `complex64` | single precision |
| `float64`, `complex128`, integers and `bool` | double precision |
| `longdouble`, `clongdouble` | extended precision |

The cosine and sine transforms do not support extended precision.
The functions accept any object that `numpy.asarray` converts to an array.
A plan accepts only arrays with its own shape and data type, and raises an exception for all others.

## Normalization

By default, the forward transforms are not scaled and the inverse transforms are divided by the number of points.
The argument `norm` of the functions changes this.
It can be `"backward"` (the default), `"ortho"` or `"forward"`, as in `numpy.fft`.

A plan has the argument `fct` instead.
It is the factor by which the result is multiplied, and it can have any value.

## Output arrays and in-place transforms

All functions, and both methods of a plan, have an argument `out` for the array that receives the result.
It must have the shape and the data type of the result, and it must be writable, aligned and in native byte order.
The strides are arbitrary.

A complex transform is computed in place if `out` is the input array.
More generally, the input and the output can share memory only if they start at the same address and have the same strides.

A real transform can also be computed in place, but it needs an array with room for the spectrum.
The last transformed axis must be contiguous in both arrays, and the strides of the other axes must be the same.

```{literalinclude} ../examples/python/api.py
:start-after: [doc:real-in-place]
:end-before: [doc:real-in-place-end]
:language: python
```

## Memory use

Complex transforms work directly on the memory of the arrays, whatever their strides are.
Additional memory is needed in the following cases.

* If the function has to pad or convert the input, it makes a copy. Complex transforms use the output array for this and need no additional memory. `hfft` always copies its input.
* The inverse real transforms over two or more axes use the spectrum as workspace. They make a copy of it, unless `overwrite_x` is True or the transform is in place.
* Real, cosine and sine transforms over an axis that is not contiguous use a buffer of about 128 KiB for each thread. Real transforms in place use the same buffer.
* A stride that is negative, or that is not a multiple of the size of an element, needs a buffer for one line of the array.

The module keeps the plans of the last four function calls, provided that their arrays have no more than 32 MiB in total.
Each thread also keeps up to 64 MiB of workspace until it ends.

A new array of 32 KiB or more is aligned to a cache line.
If you allocate the output of a complex transform over several axes yourself, align it as well, because the transform can otherwise take up to 1.3 times longer.

## Multi-threading

Transforms with $2^{15}$ or more points use several threads by default.
The argument `nthreads` sets the number, and a value of 1 disables multi-threading.
A real transform of a single line always runs on one thread, and so do complex transforms of single lines for some lengths.

The global interpreter lock is released during transforms of 1024 or more elements, so other Python threads can run at the same time.
They can also share a plan.
If `k` Python threads call the module at the same time, set `nthreads` to the number of processors divided by `k`.
Each call would otherwise use all the processors.

The module supports the free-threaded builds of Python.
Plans can still be used in the child process after `os.fork()`.
The threads of a plan do not follow later changes made with `os.sched_setaffinity`.

## Examples

The directory [examples/python](https://github.com/DiamonDinoia/admiral/tree/master/examples/python) contains complete programs.

* `spectrogram.py` computes a spectrogram from overlapping frames of a signal without copying the frames.
* `blur.py` applies a filter to a set of images in place.
* `poisson.py` solves the Poisson equation in three dimensions.
* `threads.py` executes one plan in several Python threads.
* `api.py` contains the examples of this chapter.

The Poisson solver is reproduced here.

```{literalinclude} ../examples/python/poisson.py
:language: python
```
