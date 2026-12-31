# Admiral

[![CI](https://github.com/DiamonDinoia/admiral/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/DiamonDinoia/admiral/actions/workflows/ci.yml)
[![Docs](https://github.com/DiamonDinoia/admiral/actions/workflows/docs.yml/badge.svg?branch=master)](https://diamondinoia.com/admiral/)
[![codecov](https://codecov.io/gh/DiamonDinoia/admiral/graph/badge.svg)](https://codecov.io/gh/DiamonDinoia/admiral)

Admiral is a C++ library for computing discrete Fourier transforms (DFTs) of complex and real data, and discrete cosine and sine transforms.
It provides:

- complex and real transforms in any number of dimensions
- cosine and sine transforms of types I to IV
- transforms of any size in O(n log n) operations, including large primes
- single, double and long double precision
- SIMD instructions and multi-threading
- interfaces for C++, C and Python, and a library that implements part of the FFTW 3 interface

The manual is at <https://diamondinoia.com/admiral/>.

## Usage

### C++

The following code computes the transform of `n` complex numbers and then transforms the result back.
The header is `<admiral/admiral.hpp>`.

```cpp
const std::size_t n = 1024;
std::vector<std::complex<double>> x(n), y(n);
admiral::plan<double> p(n);

for (std::size_t j = 0; j < n; ++j)
    x[j] = {std::cos(0.1 * double(j)), 0.0};

p.forward(x.data(), y.data());
p.inverse(y, 1.0 / double(n));
```

Transforms are unnormalized, and the last argument of `forward` and `inverse` is a scale factor for the result.
The [tutorial](https://diamondinoia.com/admiral/tutorial.html) continues with multi-dimensional, real, cosine and sine transforms.

### Python

The functions have the same names and arguments as those of `numpy.fft` and `scipy.fft`.
A plan is faster if you transform many arrays of the same shape.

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

The directory [examples](examples/) contains complete programs for all the interfaces.

## Installation

The Python module is available from PyPI.

```bash
pip install pyadmiral
```

The C++ library requires CMake 3.25 or later and a C++20 compiler.
C++17 is also possible, see [Build options](docs/build-options.md).
CMake downloads the dependencies, which are xsimd, poet and snmalloc.
The following commands build the library and install it in `$PREFIX`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib \
      -DADM_BUILD_TESTS=OFF -DADM_BUILD_BENCHMARKS=OFF -DADM_BUILD_EXAMPLES=OFF
cmake --build build --config Release
cmake --install build --prefix "$PREFIX" --config Release
```

Your own CMake project can then use `find_package(admiral)` and link with `admiral::admiral`.
[Installation](docs/install.md) describes the other CMake targets and how to include Admiral with FetchContent or CPM.

By default the library is compiled for the processor of the build machine and may not run on other machines.
Set the option `ADM_TARGET_ARCH` to change this.

## Warning

This project was not originally intended to be a library or something that others
would use. This was originally a collection of homeworks and kernels written
in asm, c and c++ with the sole purpose of learning how to write performing code.
Why FFT? Because FFTW and MKL are hard to beat, so the baseline to compare
against is meaningful. In the end, I asked Claude to see if by using `poet` and
`xsimd` it is possible to match the inline assembly and instantiate codelets up
to size 64. Claude also tuned my handcrafted cost model to decompose large
transforms and route the best kernel. I also asked Claude to refine the
interface into something usable, though for this I gave specifications so that
it resembles something I like. Is this the best FFT? Probably not. Do I claim I
have the fastest FFT out there? I don't think so. But it was a fun exercise and
since I found it useful I decided to allow others to see it. Am I proud of
everything you see in here? No. Any constructive feedback is welcome. I tried to
remove all AI slop from this project, but I do not like writing good
documentation, and sometimes AI parsed some rough notes in code comments, and
the code is likely more verbose than it should. If you have any good
suggestions, feel free to improve the project.

If it takes a long time to compile, just wait, it will compile eventually.
Use a recent compiler if you don't want to leave performance on the table.

## Performance

The following table compares Admiral with ducc0 (commit `3b3e09c`) on a Xeon w5-3435X with 16 physical cores and AVX-512.
The numbers are the time of ducc0 divided by the time of Admiral for out-of-place forward transforms, as geometric means over the shapes.

| Shapes | Precision | 1 thread | 16 threads |
|--------|-----------|----------|------------|
| 8 shapes in 2-D | double | 1.54 | 1.49 |
| | single | 1.36 | 1.47 |
| 3 shapes in 3-D and 4-D | double | 1.87 | 1.97 |
| | single | 1.83 | 2.29 |

With one thread, Admiral is faster than ducc0 for all of these shapes, and the smallest ratio is 1.06 (1024 by 1024 in single precision).
With 16 threads, a forward transform followed by an in-place inverse transform gives ratios between 0.87 and 3.1.
ducc0 is faster in this case for 512 by 512 and 1024 by 1024, and in double precision also for 64 by 64 by 64 and 1024 by 64.

[benchmark/README.md](benchmark/README.md) explains how to run the measurements.

## License

Admiral is distributed under the BSD 3-Clause Attribution License (SPDX identifier `BSD-3-Clause-Attribution`), see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Redistributions must retain the acknowledgment that names the Admiral FFT library.

## Why the name

An admiral is a butterfly. The FFT decomposes one large transform into repeated
two-term combines, and the signal-flow diagram of each combine is called a
butterfly: two inputs enter, two scaled sums leave, and the crossing edges draw
a pair of wings. The small kernels in this library carry the same name. One
butterfly for the algorithm, one admiral for the library.
