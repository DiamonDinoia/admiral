# pyadmiral

`pyadmiral` is the Python module of [Admiral](https://github.com/DiamonDinoia/admiral), a C++ library for computing discrete Fourier transforms.
It transforms NumPy arrays without copying them where possible.

```bash
pip install pyadmiral
```

The module is imported as `admiral`.
Its functions have the same names, arguments and results as those of `numpy.fft`, and the discrete cosine and sine transforms follow `scipy.fft`.
If you transform many arrays of the same shape, you can create a plan and execute it for each array.

```python
import numpy as np

import admiral

x = np.random.default_rng(0).random((100, 512))

y = admiral.rfft(x)  # the same as numpy.fft.rfft(x)
z = admiral.irfft(y)

plan = admiral.Plan(x.shape, x.dtype, axes=1)
plan.forward(x, y)   # writes the result to y
plan.inverse(y, z)
```

Transforms can have any size, including large primes, and any number of dimensions.
Single precision input gives single precision results.
Large transforms use several threads.

## Performance

We compared 16 transforms on one core of a Xeon w5-3435X.
They were 1.3 to 12 times faster than with `numpy.fft` 2.6.0, and 1.4 to 10 times faster than with `scipy.fft` 1.18.1.
Executing a plan of 16 points takes 0.06 µs, and calling `admiral.fft` for the same array takes 0.32 µs.

## Requirements

The module needs NumPy 1.25 or later.
There are binary packages for Python 3.10 to 3.15, including the free-threaded builds of 3.14 and 3.15, on Linux (x86-64 and arm64, glibc and musl), macOS (x86-64 and arm64) and Windows (x86-64).

## Documentation

The functions are described in the [manual](https://diamondinoia.com/admiral/python-api.html).
The directory [examples/python](https://github.com/DiamonDinoia/admiral/tree/master/examples/python) contains complete programs.
