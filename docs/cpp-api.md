# C++ reference

This chapter describes every public class and function of the C++ interface.
For an introduction, see the [Tutorial](tutorial.md).

All names are in the namespace `admiral` and are declared in the header `<admiral/admiral.hpp>`.
Link the program against the CMake target `admiral::admiral`, or `admiral::admiral_static` for the static library.

The declarations below leave out the namespaces `std` and `admiral`, the attribute `[[nodiscard]]` and the export macros.
The type `span` is `std::span` in C++20 and an equivalent class in C++17.

## Conventions

The following rules hold for all the classes and functions, unless their description says otherwise.

- The template parameter `T` is the real type. It can be `float`, `double` or `long double`.
- Arrays are contiguous and in row-major order. No alignment is required.
- The argument `fct` is a scale factor that multiplies the result. The default is 1 for the forward and for the inverse transform, so you have to pass the inverse of the number of points to one of them if you want a round trip to return the original data.
- Functions that take a `span` compare its length with the length that the plan expects, and throw `size_error` if they differ. Functions that take pointers perform no check.
- Plans can be moved but not copied.
- A plan can be executed from several threads at the same time.

The transforms themselves are defined in [What Admiral computes](definitions.md).

## Complex transforms

```cpp
template<typename T> class plan;
```

A plan for the complex transform of an array of any rank.

### Constructors

```cpp
explicit plan(size_t size, const options& opts = {});
explicit plan(span<const size_t> shape, const options& opts = {});
plan(initializer_list<size_t> shape, const options& opts = {});
```

Create a plan for a one-dimensional transform of `size` points, or for a multi-dimensional transform.

Parameters:

- `size` is the number of points.
- `shape` contains the extent of each dimension. The last dimension is contiguous in memory.
- `opts` selects the number of threads and the planning effort, see [`options`](#options).

Throws `size_error` if an extent is zero or if the number of elements does not fit in `size_t`.

The constructor itself takes little time.
The library chooses the algorithm and computes its tables when the plan is executed for the first time in each direction, so the first `forward` and the first `inverse` take longer than the following ones.
This is also true for the other classes of plans.

### Forward and inverse transforms

```cpp
void forward(span<complex<T>> data, T fct = T(1)) const;
void forward(complex<T>* data, T fct = T(1)) const;
void inverse(span<complex<T>> data, T fct = T(1)) const;
void inverse(complex<T>* data, T fct = T(1)) const;
```

Compute the forward or the inverse transform in place.

Parameters:

- `data` is the array to transform. It has `size()` elements and is replaced by the result.
- `fct` is the scale factor.

```cpp
void forward(const complex<T>* src, complex<T>* dst, T fct = T(1)) const;
void inverse(const complex<T>* src, complex<T>* dst, T fct = T(1)) const;
```

Compute the forward or the inverse transform out of place.

Parameters:

- `src` is the input array. It is not modified.
- `dst` is the output array. It can be equal to `src`, in which case the transform is computed in place. Otherwise the two arrays must not overlap.
- `fct` is the scale factor.

### Size

```cpp
size_t size() const noexcept;
```

Returns the number of elements of the array, which is the product of the extents.

## Real transforms

```cpp
template<typename T> class plan_r2c;
```

A plan for the forward transform of real data and for the corresponding inverse transform.
The last dimension of the complex array has `n / 2 + 1` elements, where `n` is the last extent of the real array.
The format is described in [Real transforms](definitions.md#real-transforms).

### Constructors

```cpp
explicit plan_r2c(size_t size, const options& opts = {});
explicit plan_r2c(span<const size_t> shape, const options& opts = {});
plan_r2c(initializer_list<size_t> shape, const options& opts = {});
```

Create a plan for a single transform.

Parameters:

- `size` is the number of real points.
- `shape` contains the extents of the real array.
- `opts` contains the [options](#options).

Throws `size_error` if an extent is zero or if the number of elements does not fit in `size_t`.

```cpp
plan_r2c(size_t size, size_t howmany, size_t real_dist, size_t cplx_dist,
         const options& opts = {});
plan_r2c(span<const size_t> shape, size_t howmany, size_t real_dist, size_t cplx_dist,
         const options& opts = {});
```

Create a plan for several transforms of the same shape.
Both `forward` and `inverse` then compute all of them.

Parameters:

- `size` or `shape` describes one real array.
- `howmany` is the number of transforms.
- `real_dist` is the distance between the first elements of consecutive real arrays, in units of `T`.
- `cplx_dist` is the distance between the first elements of consecutive complex arrays, in units of `complex<T>`.
- `opts` contains the [options](#options).

Throws `size_error` in the cases above, and also if `howmany` is greater than 1 and `real_dist` is less than `real_size()` or `cplx_dist` is less than `cplx_size()`.

### Forward transform

```cpp
void forward(span<const T> in, span<complex<T>> out, T fct = T(1)) const;
void forward(const T* in, complex<T>* out, T fct = T(1)) const;
```

Computes the transform of a real array.

Parameters:

- `in` is the real input array. It is not modified.
- `out` is the complex output array. It must not overlap `in`.
- `fct` is the scale factor.

### Inverse transform

```cpp
void inverse(span<complex<T>> spec, span<T> out, T fct = T(1)) const;
void inverse(complex<T>* spec, T* out, T fct = T(1)) const;
```

Computes the inverse transform, with a real result.

Parameters:

- `spec` is the complex input array. A transform of two or more dimensions destroys its contents, and so can a one-dimensional transform in `long double` precision. One-dimensional transforms in single and double precision preserve it.
- `out` is the real output array. It must not overlap `spec`.
- `fct` is the scale factor.

### Array lengths

```cpp
size_t real_size() const noexcept;
size_t cplx_size() const noexcept;
```

Return the number of elements of the real and of the complex array of *one* transform.

If the plan computes `howmany` transforms, a `span` that you pass to it must cover all of them.
Its length is `(howmany - 1) * real_dist + real_size()` for the real array and `(howmany - 1) * cplx_dist + cplx_size()` for the complex array.

## Cosine and sine transforms

```cpp
template<typename T> class plan_r2r;
enum class r2r_kind { dct2, dct3, dst2, dst3, dct1, dst1, dct4, dst4 };
```

A plan for the discrete cosine and sine transforms, where `T` is `float` or `double`.
The transform is applied to the middle dimension of an array of `rows` by `size` by `cols` elements.

### Constructor

```cpp
plan_r2r(size_t size, r2r_kind kind, size_t rows = 1, const options& opts = {},
         size_t cols = 1);
```

Parameters:

- `size` is the number of points of one transform.
- `kind` is the type of the transform, as listed in [Cosine and sine transforms](definitions.md#cosine-and-sine-transforms).
- `rows` is the product of the extents before the transformed dimension.
- `opts` contains the [options](#options).
- `cols` is the product of the extents after the transformed dimension. With the default value of 1, the plan transforms `rows` contiguous lines.

Throws `size_error` if an extent is zero, if the number of elements does not fit in `size_t`, or if `kind` is `dct1` and `size` is less than 2.

### Forward and inverse transforms

```cpp
void forward(span<const T> in, span<T> out, T fct = T(1)) const;
void forward(const T* in, T* out, T fct = T(1)) const;
void inverse(span<const T> in, span<T> out, T fct = T(1)) const;
void inverse(const T* in, T* out, T fct = T(1)) const;
```

The function `forward` computes the transform given by `kind`, and `inverse` computes the inverse transform.
Both are unnormalized.
The factor that makes a round trip return the original data depends on the type and is given in [the same table](definitions.md#cosine-and-sine-transforms).

Parameters:

- `in` is the input array, with `size()` elements.
- `out` is the output array, with `size()` elements. It can be equal to `in`. Otherwise the two arrays must not overlap.
- `fct` is the scale factor.

### Size

```cpp
size_t size() const noexcept;
```

Returns the number of elements of the array, `rows * size * cols`.

## Transforms of one dimension

```cpp
template<typename T> class axis_plan;
```

A plan for the complex transform of a single dimension of an array, where `T` is `float` or `double`.

### Constructors

```cpp
axis_plan(span<const size_t> shape, size_t axis, bool forward, const options& opts = {});
axis_plan(initializer_list<size_t> shape, size_t axis, bool forward,
          const options& opts = {});
```

Parameters:

- `shape` contains the extents of the array.
- `axis` is the index of the dimension to transform. It starts from 0.
- `forward` is `true` for the forward transform and `false` for the inverse transform.
- `opts` contains the [options](#options).

Throws `size_error` if an extent is zero, if the number of elements does not fit in `size_t`, or if `axis` is not less than the rank.

### Execution

```cpp
void execute(complex<T>* data, span<const size_t> lo, span<const size_t> hi,
             T fct = T(1)) const;
```

Transforms the array, or a sub-box of it, in place.

Parameters:

- `data` points to the first element of the whole array, also when only a part of it is transformed.
- `lo` and `hi` are the bounds of the sub-box. It contains the elements whose indices satisfy `lo[d] <= i[d] < hi[d]` for every dimension `d`. If both are empty, the whole array is transformed.
- `fct` is the scale factor.

Elements outside the sub-box are not modified.
The sub-box must include the full extent of the transformed dimension.

Throws `size_error` if the bounds do not have one entry for each dimension, if they are outside the array, or if they cut the transformed dimension.

## Strided transforms

```cpp
template<typename T> class strides_plan;
```

A plan for a set of one-dimensional complex transforms with arbitrary strides, where `T` is `float` or `double`.

### Constructor

```cpp
strides_plan(size_t len, size_t nbatch, size_t in_stride, size_t in_dist, size_t out_stride,
             size_t out_dist, const options& opts = {});
```

Parameters:

- `len` is the number of points of each transform.
- `nbatch` is the number of transforms.
- `in_stride` is the distance between consecutive elements of one transform in the input array.
- `in_dist` is the distance between the first elements of consecutive transforms in the input array.
- `out_stride` and `out_dist` are the corresponding distances in the output array.
- `opts` contains the [options](#options).

All distances are in units of `complex<T>`.
Element `j` of transform `t` is at position `t * in_dist + j * in_stride` of the input array.

Throws `size_error` if `len`, `nbatch` or a stride is zero, if a distance is zero and `nbatch` is greater than 1, or if the number of elements does not fit in `size_t`.

### Forward and inverse transforms

```cpp
void forward(const complex<T>* src, complex<T>* dst, T fct = T(1)) const;
void inverse(const complex<T>* src, complex<T>* dst, T fct = T(1)) const;
```

Parameters:

- `src` is the input array.
- `dst` is the output array. It can be equal to `src` if the strides and the distances of the input and the output are the same.
- `fct` is the scale factor.

Throws `size_error` if `src` is equal to `dst` and the two layouts differ.

### Size

```cpp
size_t size() const noexcept;
```

Returns the total number of elements of all the transforms, `len * nbatch`.

## Transforms without a plan

These functions create a plan, execute it once and destroy it.
If you compute several transforms of the same shape, it is faster to create the plan yourself.

```cpp
template<typename T>
void forward(span<const complex<T>> input, span<complex<T>> output,
             const options& opts = {}, T fct = T(1));
template<typename T>
void inverse(span<const complex<T>> input, span<complex<T>> output,
             const options& opts = {}, T fct = T(1));
```

Compute a one-dimensional complex transform.
The spans `input` and `output` must have the same length, and they can refer to the same array.
The template parameter cannot be deduced from a `std::vector`, so it has to be written explicitly, as in `admiral::forward<double>(x, y)`.

```cpp
template<typename T>
void forward(complex<T>* data, span<const size_t> shape, const options& opts = {},
             T fct = T(1));
template<typename T>
void forward(complex<T>* data, initializer_list<size_t> shape, const options& opts = {},
             T fct = T(1));
template<typename T>
void inverse(complex<T>* data, span<const size_t> shape, const options& opts = {},
             T fct = T(1));
template<typename T>
void inverse(complex<T>* data, initializer_list<size_t> shape, const options& opts = {},
             T fct = T(1));
```

Compute a multi-dimensional complex transform in place.

```cpp
template<typename T>
void forward(const T* in, complex<T>* out, span<const size_t> shape,
             const options& opts = {}, T fct = T(1));
template<typename T>
void forward(const T* in, complex<T>* out, initializer_list<size_t> shape,
             const options& opts = {}, T fct = T(1));
template<typename T>
void inverse(complex<T>* spec, T* out, span<const size_t> shape, const options& opts = {},
             T fct = T(1));
template<typename T>
void inverse(complex<T>* spec, T* out, initializer_list<size_t> shape,
             const options& opts = {}, T fct = T(1));
```

Compute a real transform or its inverse.
The argument `shape` contains the extents of the real array.
As with `plan_r2c`, the inverse transform of two or more dimensions destroys the contents of `spec`.

All these functions throw `size_error` in the same cases as the constructors of the plans.
They ignore the field `eff` of the options and always use `effort::estimate`.

## Options

```cpp
struct options {
    size_t nthreads = 0;
    effort eff = effort::estimate;
    bool pin_threads = false;
};
```

- `nthreads` is the number of threads. With the value 0 the library chooses the number from the size of the transform, up to the number of physical cores that the process is allowed to use, and it uses a single thread below $2^{15}$ elements. With the value 1 the transform is serial.
- `eff` is the planning effort described below.
- `pin_threads` binds each worker thread to one physical core. It has an effect only on Linux.

In C++20 you can write `admiral::plan<double> p(n, {.nthreads = 8});`.
In C++17, list the fields in order, as in `{8}`, or assign them one by one.

When `nthreads` is 0, the first transform that a `plan<float>` or `plan<double>` computes in each direction can use fewer threads than the following ones.
The threads are started by the first transform that needs them, and for a single transform this does not always pay off.
The two transforms can use different algorithms, in which case their results differ by rounding errors.
Set `nthreads` to a fixed number if you need the first result to be identical to the others.

### Planning effort

```cpp
enum class effort { estimate, measure, fast };
```

- `estimate` selects the algorithm with a cost model. There is one exception. The first serial transform whose size is a multiple of $2^{19}$ in double precision, or $2^{20}$ in single precision, also makes a measurement that takes a few tenths of a second. The result is kept until the process ends.
- `measure` also times the algorithms that the model ranks highest and selects the fastest. The measurements take place during the first execution in each direction and do not use your arrays. Two plans for the same shape can select different algorithms, and their results can then differ by rounding errors.
- `fast` minimizes the sum of the planning time and the time of one execution.

## Exceptions

```cpp
class error : public runtime_error;
class size_error : public error;
class unsupported_error : public error;
class internal_error : public error;
```

These classes are declared in `<admiral/errors.hpp>`, which `<admiral/admiral.hpp>` includes.

- `error` is the base class of all the exceptions of the library.
- `size_error` reports an invalid argument, such as an extent of zero, an array of the wrong length, an axis out of range or strides that are not valid.
- `unsupported_error` reports a request for an algorithm that cannot handle the given size. Only the internal functions that the tests use can make such a request.
- `internal_error` reports a bug in the library.

Creating or executing a plan can also throw `std::bad_alloc`, if the memory is exhausted.
