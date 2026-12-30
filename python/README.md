# pyadmiral

The Python module of [admiral](https://github.com/DiamonDinoia/admiral), a C++ library for fast Fourier transforms. It works directly on numpy arrays.

```bash
pip install pyadmiral
```

```python
import admiral
import numpy as np

x = np.random.default_rng(0).normal(size=1024) + 0j
y = admiral.fft(x)                       # as numpy.fft.fft(x)

plan = admiral.Plan(x.shape, x.dtype)    # for many transforms of one shape
plan.forward(x, y)                       # into the memory of y
```

- **Works with numpy.** The function names, the arguments and the results are those of `numpy.fft`. The cosine and sine transforms are those of `scipy.fft`. `complex64` stays `complex64`. Slices, Fortran order, transposed arrays and memory maps work as they are.
- **One-off calls.** On one core of a Xeon w5-3435X, 16 test cases run 1.6 to 6.5 times faster than `numpy.fft` 2.5.5, and 1.3 to 5.5 times faster than `scipy.fft` 1.18.1.
- **Repeated calls.** A plan transforms 16 points in 0.06 µs, against 0.67 µs for a one-off call. There are no wisdom files.
- **Any size.** Primes do not fall back to an `O(n^2)` method. The tests compare the results with `long double` references.
- **Threads.** Large transforms use several threads. Free-threaded Python works.

Wheels: Python 3.10 to 3.15, 3.14t and 3.15t, on Linux (x86_64, arm64; glibc and musl), macOS (arm64, x86_64) and Windows x86_64. The module needs numpy 1.25 or newer.

The [Python API](https://diamondinoia.com/admiral/python-api.html) lists all arguments.
The [examples](https://github.com/DiamonDinoia/admiral/tree/master/examples/python) are complete programs.
