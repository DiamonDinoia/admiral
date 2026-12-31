# FFTW interface

Admiral includes a library that implements part of the FFTW 3 interface.
A program written for FFTW can use it either by recompiling against a different header, or, on Linux, without recompiling at all.

The complete list of functions is in [Supported functions](#supported-functions).
They have the same arguments and the same meaning as in FFTW, so the [FFTW manual](https://www.fftw.org/fftw3_doc/) also describes them.
The [last section](#differences-from-fftw) of this chapter explains the differences.

## Compiling a program against Admiral

Replace `#include <fftw3.h>` with

```c
#include <admiral/fftw3.h>
```

and link the program against the CMake target `admiral::fftw`, or `admiral::fftw_static` for the static library.
Both come with `find_package(admiral)`, see [Installation](install.md).
The program [examples/fftw_dropin.c](https://github.com/DiamonDinoia/admiral/blob/master/examples/fftw_dropin.c) is a complete example.

## Using Admiral with an existing binary

On Linux, you can load Admiral in front of the FFTW library that a program is already linked with.
If Admiral is installed in the directory `$PREFIX`, run the program as follows.

```{literalinclude} ../test/preload/run.sh
:start-after: [doc:ld-preload]
:end-before: [doc:ld-preload-end]
```

The name of the library directory can be `lib64` on some distributions.
The option `-DCMAKE_INSTALL_LIBDIR=lib` selects `lib` when you configure Admiral.

The functions that Admiral implements then replace those of FFTW, and all others still come from FFTW.
A program can therefore mix plans of both libraries, with one restriction.
A plan that Admiral created can only be passed to the functions listed below.
Functions such as `fftw_print_plan` or `fftw_flops` crash if they are given such a plan.
Conversely, `fftw_execute`, `fftw_execute_dft` and `fftw_destroy_plan` recognize a plan that FFTW created and pass it on to FFTW.

The Fortran interface of FFTW may or may not work in this way, because it depends on how the FFTW library was built.
It works with the FFTW 3.3.10 package of Ubuntu 24.04 but not with the FFTW 3.3.8 package of RHEL 9.

## Supported functions

This section lists the double-precision functions.
For each of them there is a single-precision function with the prefix `fftwf_`, which uses `float` and `fftwf_complex`.

### Complex DFTs

```c
fftw_plan fftw_plan_dft_1d(int n0, fftw_complex* in, fftw_complex* out, int sign,
                           unsigned flags);
fftw_plan fftw_plan_dft_2d(int n0, int n1, fftw_complex* in, fftw_complex* out, int sign,
                           unsigned flags);
fftw_plan fftw_plan_dft_3d(int n0, int n1, int n2, fftw_complex* in, fftw_complex* out,
                           int sign, unsigned flags);
fftw_plan fftw_plan_dft(int rank, const int* n, fftw_complex* in, fftw_complex* out,
                        int sign, unsigned flags);
```

### Real-data DFTs

```c
fftw_plan fftw_plan_dft_r2c_1d(int n0, double* in, fftw_complex* out, unsigned flags);
fftw_plan fftw_plan_dft_r2c_2d(int n0, int n1, double* in, fftw_complex* out,
                               unsigned flags);
fftw_plan fftw_plan_dft_r2c_3d(int n0, int n1, int n2, double* in, fftw_complex* out,
                               unsigned flags);
fftw_plan fftw_plan_dft_r2c(int rank, const int* n, double* in, fftw_complex* out,
                            unsigned flags);
fftw_plan fftw_plan_many_dft_r2c(int rank, const int* n, int howmany, double* in,
                                 const int* inembed, int istride, int idist,
                                 fftw_complex* out, const int* onembed, int ostride,
                                 int odist, unsigned flags);

fftw_plan fftw_plan_dft_c2r_1d(int n0, fftw_complex* in, double* out, unsigned flags);
fftw_plan fftw_plan_dft_c2r_2d(int n0, int n1, fftw_complex* in, double* out,
                               unsigned flags);
fftw_plan fftw_plan_dft_c2r_3d(int n0, int n1, int n2, fftw_complex* in, double* out,
                               unsigned flags);
fftw_plan fftw_plan_dft_c2r(int rank, const int* n, fftw_complex* in, double* out,
                            unsigned flags);
fftw_plan fftw_plan_many_dft_c2r(int rank, const int* n, int howmany, fftw_complex* in,
                                 const int* inembed, int istride, int idist, double* out,
                                 const int* onembed, int ostride, int odist,
                                 unsigned flags);
```

For an in-place transform, the last dimension of the real array must be padded to `2 * (n / 2 + 1)` elements, as in FFTW.

### Real-to-real transforms

```c
fftw_plan fftw_plan_r2r_1d(int n0, double* in, double* out, fftw_r2r_kind kind,
                           unsigned flags);
fftw_plan fftw_plan_many_r2r(int rank, const int* n, int howmany, double* in,
                             const int* inembed, int istride, int idist, double* out,
                             const int* onembed, int ostride, int odist,
                             const fftw_r2r_kind* kind, unsigned flags);
```

The rank must be 1.
The supported kinds are `FFTW_REDFT00`, `FFTW_REDFT10`, `FFTW_REDFT01` and `FFTW_REDFT11` (cosine transforms) and `FFTW_RODFT00`, `FFTW_RODFT10`, `FFTW_RODFT01` and `FFTW_RODFT11` (sine transforms).
[Cosine and sine transforms](definitions.md#cosine-and-sine-transforms) gives their definitions.

The following code computes a DCT-I in place, and then its inverse.

```{literalinclude} ../examples/fftw_dropin.c
:start-after: [doc:r2r]
:end-before: [doc:r2r-end]
:language: c
:dedent:
```

### Executing and destroying plans

```c
void fftw_execute(const fftw_plan p);
void fftw_execute_dft(const fftw_plan p, fftw_complex* in, fftw_complex* out);
void fftw_execute_dft_r2c(const fftw_plan p, double* in, fftw_complex* out);
void fftw_execute_dft_c2r(const fftw_plan p, fftw_complex* in, double* out);
void fftw_execute_r2r(const fftw_plan p, double* in, double* out);
void fftw_destroy_plan(fftw_plan p);
void fftw_cleanup(void);
```

### Memory allocation

```c
void* fftw_malloc(size_t n);
double* fftw_alloc_real(size_t n);
fftw_complex* fftw_alloc_complex(size_t n);
void fftw_free(void* p);
```

## Differences from FFTW

The guru interface, wisdom, `fftw_plan_many_dft`, the halfcomplex and Hartley transforms, real-to-real transforms of more than one dimension, long double precision and the functions for multi-threading are not implemented.
If the program is also linked with FFTW, the planners for real data and for real-to-real transforms pass a request that Admiral does not support on to FFTW.
Otherwise they return `NULL`.

The plans always run on a single thread.
Use the [C++](cpp-api.md) or the [C interface](c-api.md) for multi-threaded transforms.

The planner never reads or writes the arrays, whatever the flags are.
With `FFTW_ESTIMATE` the algorithm is selected from a cost model.
With the other planning modes some algorithms are timed, and this takes place when the plan is executed for the first time and not in the planner.

`FFTW_PRESERVE_INPUT` has the same effect as in FFTW, and the planner for an out-of-place complex-to-real transform of two or more dimensions returns `NULL` if it is set.
The remaining flags, such as `FFTW_UNALIGNED` and `FFTW_DESTROY_INPUT`, are accepted and ignored.

Real transforms that are in place, or that have strides or padding, are computed on contiguous copies of the data.
They need more memory and time than out-of-place transforms of contiguous arrays.

If `fftw_execute` or `fftw_destroy_plan` receives a plan that Admiral did not create, and no FFTW library is loaded, the program prints a message and stops.
On Windows this is always the case.
