# What Admiral computes

This chapter defines the transforms that Admiral computes, with their signs, scale factors and storage order.
The definitions apply to all the interfaces.
Only the default scale factor differs, and [Scaling](#scaling) lists it for each interface.

## Complex transforms

The forward transform of an array $x$ of $n$ complex numbers is the array $y$ defined by

$$
y_k = \sigma \sum_{j=0}^{n-1} x_j \, e^{-2 \pi i \, j k / n}, \qquad k = 0, \ldots, n-1,
$$

and the inverse transform is defined by

$$
y_k = \sigma \sum_{j=0}^{n-1} x_j \, e^{+2 \pi i \, j k / n}, \qquad k = 0, \ldots, n-1,
$$

where $\sigma$ is a real scale factor.
FFTW calls the second transform the backward transform.

The output is in the standard order.
The element $y_0$ is the zero-frequency term.
The elements with $k < n/2$ belong to the frequencies $k/n$, in increasing order, and the element $n - k$ belongs to the frequency $-k/n$.
If $n$ is even, $y_{n/2}$ represents both the positive and the negative Nyquist frequency.

A transform of $d$ dimensions with the extents $n_1, \ldots, n_d$ is the composition of one-dimensional transforms along each dimension:

$$
y_{k_1, \ldots, k_d} = \sigma \sum_{j_1=0}^{n_1-1} \cdots \sum_{j_d=0}^{n_d-1} x_{j_1, \ldots, j_d} \,
e^{\mp 2 \pi i \left( j_1 k_1 / n_1 + \cdots + j_d k_d / n_d \right)}.
$$

Arrays are stored in row-major order, in which the last index varies fastest.

## Real transforms

If the input $x$ is real, the output of the forward transform has Hermitian symmetry,

$$
y_{k_1, \ldots, k_d} = \overline{y_{n_1 - k_1, \ldots, n_d - k_d}},
$$

where the indices on the right are taken modulo the extents.
The real-to-complex transform stores only the elements with $k_d = 0, \ldots, \lfloor n_d / 2 \rfloor$, which determine the others.
The output array has the extents $n_1, \ldots, n_{d-1}, \lfloor n_d / 2 \rfloor + 1$.
This is the format that FFTW and NumPy use.

The complex-to-real transform takes an array in this format and computes the inverse transform of the complete Hermitian array.
The size $n_d$ of the last dimension of the real array cannot be derived from the size of the complex array, because $2m$ and $2m + 1$ give the same number of stored elements.
It is therefore always the real shape that defines the transform.

The symmetry requires that some of the stored elements are real.
In one dimension these are $y_0$ and, if $n$ is even, $y_{n/2}$.
The one-dimensional transforms in single and double precision ignore the imaginary parts of these two elements.
In the other cases, the result is unspecified if the input does not have the symmetry.

## Cosine and sine transforms

The cosine and sine transforms act on real data.
For an input $x$ of $n$ elements, the output $y$ for $k = 0, \ldots, n-1$ is defined as follows.
All the formulas are multiplied by the scale factor $\sigma$, which is omitted here.

DCT-I, for $n \ge 2$:

$$
y_k = x_0 + (-1)^k x_{n-1} + 2 \sum_{j=1}^{n-2} x_j \cos \frac{\pi j k}{n-1}
$$

DCT-II, often called "the" DCT:

$$
y_k = 2 \sum_{j=0}^{n-1} x_j \cos \frac{\pi (j + 1/2) k}{n}
$$

DCT-III, often called "the" inverse DCT:

$$
y_k = x_0 + 2 \sum_{j=1}^{n-1} x_j \cos \frac{\pi j (k + 1/2)}{n}
$$

DCT-IV:

$$
y_k = 2 \sum_{j=0}^{n-1} x_j \cos \frac{\pi (j + 1/2)(k + 1/2)}{n}
$$

DST-I:

$$
y_k = 2 \sum_{j=0}^{n-1} x_j \sin \frac{\pi (j + 1)(k + 1)}{n + 1}
$$

DST-II:

$$
y_k = 2 \sum_{j=0}^{n-1} x_j \sin \frac{\pi (j + 1/2)(k + 1)}{n}
$$

DST-III:

$$
y_k = (-1)^k x_{n-1} + 2 \sum_{j=0}^{n-2} x_j \sin \frac{\pi (j + 1)(k + 1/2)}{n}
$$

DST-IV:

$$
y_k = 2 \sum_{j=0}^{n-1} x_j \sin \frac{\pi (j + 1/2)(k + 1/2)}{n}
$$

Types II and III are the inverses of each other up to a scale factor, and types I and IV are their own inverses.
The following table gives the names used by the C++ and FFTW interfaces, the transform that the `inverse` function computes, and the scale factor that makes the inverse exact.

| Transform | C++ | FFTW | Inverse | Factor |
|-----------|-----|------|---------|--------|
| DCT-I | `dct1` | `FFTW_REDFT00` | DCT-I | $1 / (2(n-1))$ |
| DCT-II | `dct2` | `FFTW_REDFT10` | DCT-III | $1 / (2n)$ |
| DCT-III | `dct3` | `FFTW_REDFT01` | DCT-II | $1 / (2n)$ |
| DCT-IV | `dct4` | `FFTW_REDFT11` | DCT-IV | $1 / (2n)$ |
| DST-I | `dst1` | `FFTW_RODFT00` | DST-I | $1 / (2(n+1))$ |
| DST-II | `dst2` | `FFTW_RODFT10` | DST-III | $1 / (2n)$ |
| DST-III | `dst3` | `FFTW_RODFT01` | DST-II | $1 / (2n)$ |
| DST-IV | `dst4` | `FFTW_RODFT11` | DST-IV | $1 / (2n)$ |

## Scaling

In the formulas above, $N$ stands for the total number of points, that is, the product of the extents of the (real) array.
For a cosine or sine transform it is the inverse of the factor in the table.

| Interface | Forward | Inverse | How to change it |
|-----------|---------|---------|------------------|
| C++ | 1 | 1 | The argument `fct` |
| C | 1 | $1/N$ | Not possible |
| FFTW | 1 | 1 | Not possible |
| Python | 1 | $1/N$ | The argument `norm` of a function, or `fct` of a plan |

## Precision

The C++ interface and the Python module compute complex and real transforms in single, double and long double precision.
Cosine and sine transforms, transforms of one dimension with `axis_plan` and strided transforms with `strides_plan` exist in single and double precision.
The C and FFTW interfaces support single and double precision.

The format of `long double` depends on the platform.
On x86-64 processors with FMA instructions, where it has 80 bits (all common platforms except Windows), the calculations are done in double-double arithmetic with SIMD instructions.
On other platforms the library uses scalar `long double` operations.
