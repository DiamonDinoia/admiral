# Tutorial

This chapter describes the basic usage of Admiral in C++.
It assumes that you already have the library installed and know how to link against it (see [Installation](install.md)), and that you are familiar with the discrete Fourier transform.
The precise definition of each transform is given in [What Admiral computes](definitions.md).

The examples are excerpts from the programs in the [examples](https://github.com/DiamonDinoia/admiral/tree/master/examples) directory of the source code.
All of them start with

```cpp
#include <admiral/admiral.hpp>
```

## Complex one-dimensional DFTs

The following code computes the DFT of `n` complex numbers and then transforms the result back.

```{literalinclude} ../examples/quickstart.cpp
:start-after: [doc:quickstart]
:end-before: [doc:quickstart-end]
:dedent:
:language: cpp
```

The data are ordinary arrays of `std::complex<double>`.
They can come from a `std::vector`, from `new` or from any other allocator, and they need no special alignment.

Next, you create a *plan*, an object that contains everything the library needs to compute the transform.
The template parameter is the precision, which can be `float`, `double` or `long double`, and the argument is the number of points.
Creating a plan does not read or write your data, so you can fill the input before or after planning.

The call `p.forward(x.data(), y.data())` computes the transform of `x` and stores it in `y`.
The input is preserved.
If you pass a single array, as in the call to `p.inverse`, the transform is computed in place and the result replaces the input.
You can execute the same plan as many times as you want, on different arrays of the same size.

Admiral computes unnormalized transforms by default.
A forward transform followed by an inverse transform therefore multiplies the data by `n`.
The last argument of `forward` and `inverse` is a scale factor for the result, and passing `1.0 / n` to the inverse gives back the original data, as in this example.

The plan is destroyed when it goes out of scope.
Plans can be moved but not copied.

If you compute a transform only once, you do not need to create a plan yourself.
The functions `admiral::forward` and `admiral::inverse` create a plan, execute it and destroy it.

```{literalinclude} ../examples/quickstart.cpp
:start-after: [doc:one-shot]
:end-before: [doc:one-shot-end]
:dedent:
:language: cpp
```

For repeated transforms of the same size, a plan is faster.

## Complex multi-dimensional DFTs

Multi-dimensional transforms work in the same way.
Instead of a number of points, you give the plan the list of the dimensions.

```{literalinclude} ../examples/quickstart.cpp
:start-after: [doc:multi-dimensional]
:end-before: [doc:multi-dimensional-end]
:dedent:
:language: cpp
```

Arrays are stored contiguously in row-major order, which is the order of C arrays.
The last dimension varies fastest, so the element `(i, j)` of an `n0` by `n1` array is at position `i * n1 + j`.
If your data are in column-major (Fortran) order, pass the dimensions in reverse.

The rank is not limited to two or three.
When the shape is only known at run time, pass a `std::vector<std::size_t>` or a `std::span<const std::size_t>`.

## One-dimensional DFTs of real data

The DFT of `n` real numbers has Hermitian symmetry, which means that the output element `k` is the complex conjugate of the output element `n - k`.
Roughly half of the output is redundant, and the class `plan_r2c` takes advantage of this to save time and memory.

```{literalinclude} ../examples/real_transforms.cpp
:start-after: [doc:real]
:end-before: [doc:real-end]
:dedent:
:language: cpp
```

The forward transform reads `n` real numbers and writes the `n / 2 + 1` complex numbers that are not redundant (the division is rounded down).
The inverse transform goes in the other direction.
The member functions `real_size` and `cplx_size` return the two array lengths.

The real and the complex array must not overlap.

## Multi-dimensional DFTs of real data

A multi-dimensional real transform stores only half of the *last* dimension.
For an `n0` by `n1` real array, the output is an `n0` by `n1 / 2 + 1` complex array.

```{literalinclude} ../examples/real_transforms.cpp
:start-after: [doc:real-multi-dimensional]
:end-before: [doc:real-multi-dimensional-end]
:dedent:
:language: cpp
```

The inverse transform of two or more dimensions uses its input array as workspace and destroys the contents.
If you still need the complex data afterwards, make a copy before the call.

To transform several real arrays of the same shape, give the plan the number of transforms and the distance between consecutive ones, in the real array and in the complex array.

```{literalinclude} ../examples/real_transforms.cpp
:start-after: [doc:real-batch]
:end-before: [doc:real-batch-end]
:dedent:
:language: cpp
```

## Cosine and sine transforms

The class `plan_r2r` computes the discrete cosine and sine transforms of types I to IV, in single and double precision.
The second argument selects the transform.

```{literalinclude} ../examples/r2r_dct.cpp
:start-after: [doc:dct]
:end-before: [doc:dct-end]
:dedent:
:language: cpp
```

These transforms are also unnormalized.
For the type II transform used here, the inverse needs the factor `1 / (2n)`.
Type I has a different factor, and [the table of the cosine and sine transforms](definitions.md#cosine-and-sine-transforms) lists all of them.
The input and the output can be the same array.

A `plan_r2r` transforms one dimension.
To transform the middle dimension of a `rows` by `n` by `cols` array, pass the two other extents as well.

```{literalinclude} ../examples/r2r_dct.cpp
:start-after: [doc:dct-axis]
:end-before: [doc:dct-axis-end]
:dedent:
:language: cpp
```

A multi-dimensional cosine transform is computed with one such plan for each dimension.

## Transforms of one dimension and strided data

An `axis_plan` transforms a single dimension of a complex array.
Its third argument is `true` for a forward transform and `false` for an inverse transform.
The example below transforms the columns and then the rows of a matrix, which is equivalent to a two-dimensional transform.

```{literalinclude} ../examples/axis_transform.cpp
:start-after: [doc:axis]
:end-before: [doc:axis-end]
:dedent:
:language: cpp
```

The two empty arguments of `execute` are the lower and upper bounds of a sub-box.
You can use them to transform only part of the array, for example when most of the columns are known to be zero.

```{literalinclude} ../examples/axis_transform.cpp
:start-after: [doc:box]
:end-before: [doc:box-end]
:dedent:
:language: cpp
```

For other layouts, `strides_plan` computes a set of transforms with arbitrary strides.
Element `j` of transform `t` is read from position `t * in_dist + j * in_stride` and written to position `t * out_dist + j * out_stride`.
Here the columns of a matrix are transformed and stored as the rows of another.

```{literalinclude} ../examples/strided_lines.cpp
:start-after: [doc:strides]
:end-before: [doc:strides-end]
:dedent:
:language: cpp
```

## Multi-threaded transforms

By default, Admiral chooses the number of threads from the size of the transform.
Transforms of fewer than $2^{15}$ elements always run on the calling thread, because starting threads would cost more than it saves.
You can set the number of threads when you create the plan.

```{literalinclude} ../examples/quickstart.cpp
:start-after: [doc:threads]
:end-before: [doc:threads-end]
:dedent:
:language: cpp
```

A value of 1 makes the transform serial, and 0 is the default behavior.
More threads do not always make a transform faster.
If the number of threads matters for your application, time a few values on your own machine.

### Thread safety

It is safe to create, execute and destroy different plans from different threads.
It is also safe to execute one plan from several threads at the same time, as long as each call works on its own data.

A plan that uses several threads runs one transform at a time, so simultaneous calls wait for each other.
If your program already runs its own threads, create the plans with `nthreads = 1` and let each thread execute its own transforms.
Otherwise, programs that call Admiral from `k` threads can end up with `k` times more threads than processors.

## Choosing the size of the transform

Admiral is most efficient for sizes that factor into small primes.
Sizes with large prime factors, and prime sizes, are also computed in $O(n \log n)$ time, but they take about two to seven times longer than the next favorable size.
If you are free to choose the size, for example because you pad the data with zeros, prefer a product of powers of 2, 3, 5, 7 and 11.
In Python, the function `next_fast_len` finds such a size for you.

## Planning effort

The library has several algorithms, and it selects one for each plan.
The field `eff` of `options` controls how it does so.

- `effort::estimate` is the default. It selects the algorithm from a model of its cost.
- `effort::measure` also times the algorithms that the model ranks highest and selects the fastest. The choice can differ between runs.
- `effort::fast` includes the cost of planning in the model. It is meant for plans that are executed once.

It is worth trying `effort::measure` when the same plan is executed many times.

Most of the planning takes place during the first execution of the plan in each direction.
If you time your program, or if it must respond within a fixed time, execute the plan once before the part that matters.

## Errors

Admiral reports errors by throwing exceptions derived from `admiral::error`.
A plan with an invalid shape throws `admiral::size_error`, and so does a call with a `std::vector` or a `std::span` of the wrong length.
The functions that take pointers cannot check the length of the arrays, so passing an array that is too short is undefined behavior.
