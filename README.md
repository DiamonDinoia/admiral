# Admiral

[![CI](https://github.com/DiamonDinoia/admiral/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/DiamonDinoia/admiral/actions/workflows/ci.yml)
[![Docs](https://github.com/DiamonDinoia/admiral/actions/workflows/docs.yml/badge.svg?branch=master)](https://diamondinoia.com/admiral/)
[![codecov](https://codecov.io/gh/DiamonDinoia/admiral/graph/badge.svg)](https://codecov.io/gh/DiamonDinoia/admiral)

A C++20 FFT library, buildable at C++17. It has complex and real transforms of any size, in 1-D and N-D, for `float`, `double` and `long double`, with optional multithreading. One compiled engine serves four interfaces: C++, C, Python and a drop-in FFTW subset.

- Any size and rank. Compiled codelets cover sizes 2 to 64, and 65, 85, 100, 120, 143 and 360. Sanitizer builds compile only 2 to 16 and 45. Primes and awkward composites use the same engine as powers of two.
- Each plan picks its route. `effort::estimate` uses a cost model. A serial plan above 2 MiB of complex f64 data (4 MiB for f32) also runs a timing probe, once per process. The probe answer picks the large route up to 32 MiB (64 MiB for f32). `effort::measure` also times the close candidates at plan time. There are no wisdom files.
- FFTW code recompiles against `<admiral/fftw3.h>` with the same calls and flags.
- Plans run serially below 2^15 elements. With `nthreads = 0`, the pool width grows with the transform size.

## Quick start

```cpp
#include <admiral/admiral.hpp>

#include <complex>
#include <vector>

int main() {
    std::vector<std::complex<double>> x(1024, {1, 0});
    admiral::forward<double>(x, x);   // one-shot, in place

    admiral::plan<double> p(x.size());
    p.forward(x);   // a plan keeps its route
}
```

A one-shot plans and frees on every call. A `plan` is faster when a size repeats.

```bash
cmake --preset release           # benchmarks on, tests off
cmake --build --preset release
ctest --test-dir build/release   # runs the examples
```

The `dev` preset builds the tests instead of the benchmarks. `ctest --preset dev` runs them.
From Python, `pip install pyadmiral` installs a module that transforms numpy arrays in their own memory:

```python
import admiral
import numpy as np

x = np.ones((100, 1024), np.complex64)
plan = admiral.Plan(x.shape, x.dtype, axes=1)
plan.forward(x, x)       # in place
y = admiral.ifft(x)      # one-shot, into a new array
```

[docs/python-api.md](docs/python-api.md) lists the Python API.

Data is contiguous row-major, last axis fastest. In C++, `forward` and `inverse` multiply the result by `fct`, which is 1 by default. For a round trip, give `1.0 / n` to the inverse. The C API inverse divides by the element count.

[examples/](examples/) has runnable programs for real transforms, DCT and DST, per-axis and strided transforms, C and the FFTW drop-in. [docs/cpp-api.md](docs/cpp-api.md) lists the C++ API and [docs/fftw.md](docs/fftw.md) lists what the FFTW shim implements. <https://diamondinoia.com/admiral/> renders the docs.

## Requirements

CMake 3.25 or newer and a C++20 compiler. [docs/install.md](docs/install.md) lists the supported compilers. [docs/build-options.md](docs/build-options.md) lists the CMake options, including `ADM_CXX_STANDARD=17` and `ADM_TARGET_ARCH`.

- CPM fetches xsimd, poet and snmalloc. These are the only dependencies of the library. Catch2 (`ADM_BUILD_TESTS`) and ducc0 with nanobench (`ADM_BUILD_BENCHMARKS`) are for the tests and the benchmarks.
- The default `-march=native` makes binaries that may not run on other machines.
- At C++17, the `{.nthreads = 8}` form of `options` is a compiler extension in GCC and Clang. Other compilers need the fields in order.
- If ninja fails with `fatal: unknown placeholder`, run `unset NINJA_STATUS`.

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

Measured on a Xeon w5-3435X (16 physical cores, AVX-512, `-march=native`). Speedup is the reference time divided by the Admiral time, so a value above 1 means Admiral is faster. [benchmark/](benchmark/README.md) shows how to rerun the measurement.

Against ducc0 (`3b3e09c`), over 11 N-D shapes per precision, geometric mean of the forward transform out of place:

| | 1 thread | 16 threads |
|-|----------|------------|
| 2-D (8 shapes) | 1.54× (f64), 1.36× (f32) | 1.49× / 1.47× |
| 3-D and 4-D (3 shapes) | 1.87× (f64), 1.83× (f32) | 1.97× / 2.29× |

On 1 thread, no shape is slower than ducc0. The least speedup is 1.06× (f32, 1024×1024). On 16 threads, a forward transform followed by an in-place backward transform runs at 0.87× to 3.1× the speed of ducc0. The shapes below 1 are 512×512 and 1024×1024, and for f64 also 64×64×64 and 1024×64.

1-D threading starts at 2^15 elements.

## Interfaces

| Interface | Header | Link |
|-----------|--------|------|
| C++ | `<admiral/admiral.hpp>` | `admiral::admiral` or `admiral::admiral_static` |
| C | `<admiral/admiral.h>` | `admiral::admiral_c` or `admiral::admiral_c_static` |
| FFTW | `<admiral/fftw3.h>` | `admiral::fftw` or `admiral::fftw_static` |
| Python | `import admiral` | `pip install pyadmiral` |

[docs/install.md](docs/install.md) shows how to install the library and link it from CMake.

- The C++ header declares the engine. It includes no SIMD header, only small Admiral headers and the standard library.
- The C++ API ships for `std::complex<float>`, `std::complex<double>` and `std::complex<long double>`. `axis_plan`, `strides_plan` and `plan_r2r` support `float` and `double` only.
- On a host with an x87 80-bit `long double` and FMA, `long double` transforms run a double-double engine on SIMD doubles. Other targets run a scalar backend.
- The C++17 and C++20 builds are not link-compatible. Every span in the API is `admiral::span`: `std::span` at C++20 and a polyfill of the same shape at C++17.
- The static archives are C++ behind a C API. A C-only project that links one must enable C++: `project(app C CXX)`.

## License

BSD 3-Clause Attribution License (SPDX `BSD-3-Clause-Attribution`), see
[LICENSE](LICENSE). Permissive, with an attribution clause: redistributions must
retain the acknowledgment naming the Admiral FFT library. See also
[NOTICE](NOTICE).

## Why the name

An admiral is a butterfly. The FFT decomposes one large transform into repeated
two-term combines, and the signal-flow diagram of each combine is called a
butterfly: two inputs enter, two scaled sums leave, and the crossing edges draw
a pair of wings. The small kernels in this library carry the same name. One
butterfly for the algorithm, one admiral for the library.
