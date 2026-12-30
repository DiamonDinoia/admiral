# C++ API

This page lists the public C++ types and their member functions.
The error types are in `admiral/errors.hpp`. All other types are in `admiral/admiral.hpp`.

## Types

| Name | Description |
|------|-------------|
| `plan<T>` | Complex transform of any rank. `T` is `float`, `double` or `long double`. |
| `plan_r2c<T>` | Real-to-complex transform in FFTW's packed layout. The last axis shrinks to `n/2 + 1`. |
| `plan_r2r<T>` | DCT and DST of one kind, on lines or along the middle axis of a 3-D array. `float` and `double` only. |
| `axis_plan<T>` | Transform of one axis, optionally inside a sub-box. `float` and `double` only. |
| `strides_plan<T>` | Out-of-place transform of `nbatch` strided lines. `float` and `double` only. |
| `options` | Holds `nthreads`, `eff` and `pin_threads`. Each plan and each one-shot accepts it. |
| `effort` | Selects how the plan chooses its route. The values are `estimate`, `measure` and `fast`. `fast` also prices the plan build, for a plan that runs once. |
| `r2r_kind` | Transform kind. The values are `dct1`, `dct2`, `dct3`, `dct4`, `dst1`, `dst2`, `dst3` and `dst4`. |

## plan

| Signature | Description |
|------|---------|
| `plan(size_t n, const options& = {})` | 1-D plan of `n` elements. |
| `plan(span<const size_t> shape, const options& = {})` | N-D plan. The last axis is the fastest. A braced list also works. |
| `forward(span<complex<T>> x, T fct = 1)` | In-place forward transform. Throws `size_error` on a size mismatch. |
| `inverse(span<complex<T>> x, T fct = 1)` | In-place inverse transform. It does not divide by `size()`. |
| `forward(complex<T>* x, T fct = 1)` | Pointer overload. Reads and writes `size()` elements without a check. |
| `inverse(complex<T>* x, T fct = 1)` | Pointer overload of the inverse. |
| `forward(const complex<T>* src, complex<T>* dst, T fct = 1)` | Out-of-place forward transform. |
| `inverse(const complex<T>* src, complex<T>* dst, T fct = 1)` | Out-of-place inverse transform. |
| `size()` | Element count the plan expects. |

Each call multiplies its result by `fct`. The default is 1 in both directions. For a round trip, give `1 / size()` to the inverse.

## One-shots

| Signature | Description |
|------|---------|
| `forward(span<const complex<T>> in, span<complex<T>> out, const options& = {}, T fct = 1)` | 1-D complex transform without a plan. `in` and `out` can be the same array. |
| `inverse(span<const complex<T>> in, span<complex<T>> out, const options& = {}, T fct = 1)` | 1-D complex inverse without a plan. |
| `forward(complex<T>* x, span<const size_t> shape, const options& = {}, T fct = 1)` | N-D in-place transform without a plan. |
| `inverse(complex<T>* x, span<const size_t> shape, const options& = {}, T fct = 1)` | N-D in-place inverse without a plan. |
| `forward(const T* in, complex<T>* out, span<const size_t> shape, const options& = {}, T fct = 1)` | Real-to-complex transform without a plan. |
| `inverse(complex<T>* spec, T* out, span<const size_t> shape, const options& = {}, T fct = 1)` | Complex-to-real inverse without a plan. Overwrites `spec` at rank 2 or more. |

A one-shot builds a plan, runs it once and frees it. `fct` works as in a plan. The default is 1 in both directions, so the inverse does not divide by the size. The 1-D overload throws `size_error` when `in` and `out` differ in size. The N-D and real overloads also accept a braced shape.

## plan_r2c

| Signature | Description |
|------|---------|
| `plan_r2c(span<const size_t> shape, const options& = {})` | Plan for a real array of the given shape. A size or a braced list also works. |
| `plan_r2c(span<const size_t> shape, size_t howmany, size_t real_dist, size_t cplx_dist, const options& = {})` | Plan for a batch with FFTW's `plan_many` layout at unit stride. `forward` and `inverse` run `howmany` transforms. Transform t is at `t * real_dist` in the real buffer and at `t * cplx_dist` in the complex buffer. A size also works. The result bits of transform t depend on the plan and on t, never on the buffer address. With `howmany > 1`, a `real_dist` below `real_size()` or a `cplx_dist` below `cplx_size()` throws `size_error`. The spans hold the whole batch. |
| `forward(span<const T> in, span<complex<T>> out, T fct = 1)` | Real to half spectrum. |
| `inverse(span<complex<T>> spec, span<T> out, T fct = 1)` | Half spectrum to real. It does not divide by the real element count. Overwrites `spec` at rank 2 or more. At rank 1, only long double can overwrite it, and for float and double the imaginary parts of the DC and (even size) Nyquist bins do not change the output. |
| `forward(const T* in, complex<T>* out, T fct = 1)` | Pointer overload. No size check. |
| `inverse(complex<T>* spec, T* out, T fct = 1)` | Pointer overload. No size check. Same rules for `spec` as the span overload. |
| `real_size()` | Length of the real buffer of one transform. |
| `cplx_size()` | Length of the complex buffer of one transform. |

## plan_r2r

| Signature | Description |
|------|---------|
| `plan_r2r(size_t n, r2r_kind kind, size_t rows = 1, const options& = {}, size_t cols = 1)` | Plan for the middle axis of a row-major `rows x n x cols` array. With `cols = 1` these are `rows` contiguous lines. `dct1` needs `n >= 2`. |
| `forward(span<const T> in, span<T> out, T fct = 1)` | Applies the unnormalized kind, multiplied by `fct`. |
| `inverse(span<const T> in, span<T> out, T fct = 1)` | Applies the unnormalized inverse kind, multiplied by `fct`. For a round trip, use the `fct` of the table below. |
| `forward(const T* in, T* out, T fct = 1)` | Pointer overload. No size check. |
| `inverse(const T* in, T* out, T fct = 1)` | Pointer overload. No size check. |
| `size()` | Element count the plan expects. |

The kinds are unnormalized, as in FFTW and in `scipy.fft` without a `norm` argument.

For axis `a` of a row-major array, `rows` is the product of the extents before `a`, and `cols` is the product of the extents after `a`. `in` can equal `out`. The columns are independent. A NaN or a large value in one column does not change another column.

| `forward` kind | FFTW kind | `inverse` kind | Round-trip `fct` |
|------|------|------|------|
| `dct1` | `REDFT00` | `dct1` | `1/(2(n-1))` |
| `dct2` | `REDFT10` | `dct3` | `1/(2n)` |
| `dct3` | `REDFT01` | `dct2` | `1/(2n)` |
| `dct4` | `REDFT11` | `dct4` | `1/(2n)` |
| `dst1` | `RODFT00` | `dst1` | `1/(2(n+1))` |
| `dst2` | `RODFT10` | `dst3` | `1/(2n)` |
| `dst3` | `RODFT01` | `dst2` | `1/(2n)` |
| `dst4` | `RODFT11` | `dst4` | `1/(2n)` |

## axis_plan

| Signature | Description |
|------|---------|
| `axis_plan(span<const size_t> shape, size_t axis, bool forward, const options& = {})` | Plan for one axis of a tensor of the given shape. |
| `execute(complex<T>* data, span<const size_t> lo, span<const size_t> hi, T fct = 1)` | Transforms the sub-box `[lo, hi)`. Empty bounds mean the full extent. |

## strides_plan

| Signature | Description |
|------|---------|
| `strides_plan(size_t len, size_t nbatch, size_t in_stride, size_t in_dist, size_t out_stride, size_t out_dist, const options& = {})` | Plan for `nbatch` lines of `len` elements with FFTW's `plan_many` geometry. |
| `forward(const complex<T>* src, complex<T>* dst, T fct = 1)` | Forward transform. `src == dst` needs equal layouts. |
| `inverse(const complex<T>* src, complex<T>* dst, T fct = 1)` | Inverse transform. |
| `size()` | Element count the plan expects. |

## options

| Field | Default | Description |
|-------|---------|---------|
| `nthreads` | `0` | Worker threads. `0` selects automatically, `1` forces serial, `n` forces `n`. With `0` and effort `estimate` or `fast`, the first transform of a direction of a `float` or `double` `plan<T>` threads only if the start and the join of the pool pay in that one transform. The second transform takes the width of a reused pool. The two can take different routes, so their results can differ in the last bits. The complex one-shot functions price their pool as a first transform does. The other plan types do so under `fast` only. |
| `eff` | `effort::estimate` | Route selection of the plan classes. `measure` times the route that `estimate` picks against its candidate routes and radix chains for the length, and keeps the fastest. One-shots always use `estimate`. |
| `pin_threads` | `false` | Binds each pool worker to one physical core. Linux only. |

## Errors

| Name | Description |
|------|---------|
| `error` | Base class. Derives from `std::runtime_error`. |
| `size_error` | Causes include a zero extent, a size mismatch, an axis out of range and invalid strides or sub-boxes. |
| `unsupported_error` | The cause is a forced route that the size does not allow. |
| `internal_error` | The cause is a broken invariant, not a bad argument. |
