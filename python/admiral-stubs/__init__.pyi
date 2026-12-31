"""Discrete Fourier, cosine and sine transforms of NumPy arrays."""

from collections.abc import Sequence
from typing import Any, Literal, SupportsIndex, TypeAlias, final

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

__version__: str

_Array: TypeAlias = NDArray[Any]
_Integers: TypeAlias = SupportsIndex | Sequence[SupportsIndex]
_Norm: TypeAlias = Literal["backward", "ortho", "forward"] | None

@final
class Plan:
    """Plan for repeated transforms of arrays with the same shape and dtype.

    The functions of this module create a plan for each call, or look for one
    that they have kept from an earlier call. If you compute many transforms of
    the same kind, it is faster to create the plan yourself.

    Parameters
    ----------
    shape : int or sequence of int
        Shape of the arrays that are passed to `forward`.
    dtype : dtype
        Data type of the arrays that are passed to `forward`. It can be
        float32, float64, longdouble or the corresponding complex type. With a
        real type, the plan computes real transforms as `rfftn` and `irfftn`
        do.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is all axes. For
        a real transform, the last of these axes is the one that has
        ``n // 2 + 1`` points in the spectrum.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    effort : {"estimate", "measure", "fast"}, optional
        How to select the algorithm. With "estimate", the default, it is
        selected from a cost model. With "measure", the best candidates of the
        model are also timed. With "fast", the model includes the time for
        planning, which is best for a plan that is used only once.
    pin_threads : bool, optional
        If True, bind each thread to one processor. This has an effect on Linux
        only. The default is False.

    See Also
    --------
    fftn : Transform of complex input without a plan.
    rfftn : Transform of real input without a plan.

    Notes
    -----
    Most of the planning takes place when the plan is executed for the first
    time in each direction, so this execution takes longer than the following
    ones.

    The arrays can have any strides. A plan keeps the information about the
    last two memory layouts that it was used with.

    Several Python threads can use the same plan at the same time. A plan can
    be pickled and copied, and the copy is a new plan with the same arguments.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.array([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=np.complex128)
    >>> plan = admiral.Plan(x.shape, x.dtype, axes=1)
    >>> y = plan.forward(x)
    >>> y
    array([[10.+0.j, -2.+2.j, -2.+0.j, -2.-2.j],
           [10.+0.j,  2.-2.j,  2.+0.j,  2.+2.j]])
    >>> plan.inverse(y, out=y)
    array([[1.+0.j, 2.+0.j, 3.+0.j, 4.+0.j],
           [4.+0.j, 3.+0.j, 2.+0.j, 1.+0.j]])
    """

    def __new__(
        cls,
        shape: _Integers,
        dtype: DTypeLike,
        *,
        axes: _Integers | None = None,
        nthreads: SupportsIndex = 0,
        effort: Literal["estimate", "measure", "fast"] = "estimate",
        pin_threads: bool = False,
    ) -> Plan: ...
    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the arrays that are passed to `forward`."""

    @property
    def dtype(self) -> np.dtype[Any]:
        """Data type of the arrays that are passed to `forward`."""

    @property
    def axes(self) -> tuple[int, ...]:
        """Axes over which the transform is computed."""

    @property
    def spectrum_shape(self) -> tuple[int, ...]:
        """Shape of the arrays that `forward` returns."""

    @property
    def spectrum_dtype(self) -> np.dtype[Any]:
        """Data type of the arrays that `forward` returns."""

    def forward(self, x: _Array, out: _Array | None = None, fct: float | None = None) -> _Array:
        """Compute the forward transform.

        Parameters
        ----------
        x : ndarray
            Input array. It must have the `shape` and the `dtype` of the plan.
        out : ndarray, optional
            Array in which to store the result, with the shape `spectrum_shape` and
            the dtype `spectrum_dtype`. A complex transform is computed in place if
            `out` is `x`. By default, a new array is allocated.
        fct : float, optional
            Factor by which the result is multiplied. The default is 1.

        Returns
        -------
        out : ndarray
            The transformed array.

        Examples
        --------
        >>> import numpy as np
        >>> import admiral
        >>> x = np.array([1.0, 2.0, 3.0, 4.0])
        >>> plan = admiral.Plan(x.shape, x.dtype)
        >>> plan.forward(x)
        array([10.+0.j, -2.+2.j, -2.+0.j])
        >>> plan.forward(x, fct=0.25)
        array([ 2.5+0.j , -0.5+0.5j, -0.5+0.j ])
        """

    def inverse(
        self,
        x: _Array,
        out: _Array | None = None,
        fct: float | None = None,
        *,
        overwrite_x: bool = False,
    ) -> _Array:
        """Compute the inverse transform.

        Parameters
        ----------
        x : ndarray
            Input array. It must have the shape `spectrum_shape` and the dtype
            `spectrum_dtype`.
        out : ndarray, optional
            Array in which to store the result, with the `shape` and the `dtype` of
            the plan. A complex transform is computed in place if `out` is `x`. By
            default, a new array is allocated.
        fct : float, optional
            Factor by which the result is multiplied. The default is 1 divided by
            the number of points, so that ``inverse(forward(x))`` is equal to
            ``x``.
        overwrite_x : bool, optional
            If True, the contents of `x` can be destroyed. This avoids a copy in
            the real transforms over two or more axes and in extended precision.
            The default is False.

        Returns
        -------
        out : ndarray
            The transformed array.

        Examples
        --------
        >>> import numpy as np
        >>> import admiral
        >>> x = np.array([1.0, 2.0, 3.0, 4.0])
        >>> plan = admiral.Plan(x.shape, x.dtype)
        >>> y = plan.forward(x)
        >>> plan.inverse(y)
        array([1., 2., 3., 4.])
        >>> plan.inverse(y, fct=1)
        array([ 4.,  8., 12., 16.])
        """

    def __getnewargs_ex__(self) -> tuple[tuple[Any, ...], dict[str, Any]]: ...

def fft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the one-dimensional discrete Fourier transform.

    If the input has more than one dimension, the transform is computed
    independently for each one-dimensional slice along `axis`.

    Parameters
    ----------
    x : array_like
        Input array, which can be complex.
    n : int, optional
        Length of the transform. If `n` is smaller than the length of `x` along
        `axis`, the input is cropped. If it is larger, the input is padded with
        zeros. By default, the length of `x` along `axis` is used.
    axis : int, optional
        Axis over which to compute the transform. The default is the last axis.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is complex.

    See Also
    --------
    ifft : The inverse of `fft`.
    fftn : Transform over several axes.
    rfft : Transform of real input, which needs half the storage.
    Plan : Repeated transforms of arrays with the same shape.

    Notes
    -----
    The transform of a sequence of length ``n`` is ::

        y[k] = sum(x[j] * exp(-2j * pi * j * k / n) for j in range(n))

    The zero-frequency term is ``y[0]``. For even ``n``, ``y[1:n/2]`` contains
    the positive frequencies, ``y[n/2]`` the Nyquist frequency and
    ``y[n/2+1:]`` the negative frequencies in increasing order. The function
    `numpy.fft.fftfreq` returns the frequency of each element.

    All lengths are computed in ``O(n log n)`` time. The transform is fastest
    if ``n`` is a product of small primes, see `next_fast_len`.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> admiral.fft([1, 2, 3, 4])
    array([10.+0.j, -2.+2.j, -2.+0.j, -2.-2.j])
    >>> x = np.exp(2j * np.pi * 3 * np.arange(8) / 8)
    >>> np.abs(admiral.fft(x)).round(6)
    array([0., 0., 0., 8., 0., 0., 0., 0.])
    """

def ifft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the one-dimensional inverse discrete Fourier transform.

    This is the inverse of `fft`, so ``ifft(fft(x))`` is equal to ``x`` within
    numerical accuracy. The input must be in the order in which `fft` returns
    it, with the zero-frequency term first.

    Parameters
    ----------
    x : array_like
        Input array, which can be complex.
    n : int, optional
        Length of the transform. If `n` is smaller than the length of `x` along
        `axis`, the input is cropped. If it is larger, the input is padded with
        zeros. By default, the length of `x` along `axis` is used.
    axis : int, optional
        Axis over which to compute the transform. The default is the last axis.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is complex.

    See Also
    --------
    fft : The forward transform, which also describes the order of the elements.
    ifftn : Inverse transform over several axes.
    irfft : Inverse transform with real output.

    Notes
    -----
    The transform of a sequence of length ``n`` is ::

        y[j] = sum(x[k] * exp(2j * pi * j * k / n) for k in range(n)) / n

    If you pad the spectrum with zeros by means of `n`, the zeros are added at
    the end, that is, after the negative frequencies. To interpolate a signal,
    insert the zeros in the middle of the spectrum before you call this
    function.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> y = admiral.fft([1, 2, 3, 4])
    >>> admiral.ifft(y)
    array([1.+0.j, 2.+0.j, 3.+0.j, 4.+0.j])
    """

def rfft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the one-dimensional discrete Fourier transform of real input.

    The transform of real input has Hermitian symmetry, so the terms with
    negative frequencies are the complex conjugates of those with positive
    frequencies. This function returns only the zero-frequency term and the
    positive frequencies. It takes about half the time and memory of `fft`.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    n : int, optional
        Length of the transform. If `n` is smaller than the length of `x` along
        `axis`, the input is cropped. If it is larger, the input is padded with
        zeros. By default, the length of `x` along `axis` is used.
    axis : int, optional
        Axis over which to compute the transform. The default is the last axis.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is complex. Its length along `axis` is
        ``n // 2 + 1``.

    Raises
    ------
    TypeError
        If `x` is complex.

    See Also
    --------
    irfft : The inverse of `rfft`.
    fft : Transform of complex input.
    rfftn : Transform of real input over several axes.
    Plan : Repeated transforms of arrays with the same shape.

    Notes
    -----
    The result is equal to the first ``n // 2 + 1`` elements of ``fft(x)``. The
    imaginary part of the first element is zero. If ``n`` is even, the last
    element belongs to the Nyquist frequency and its imaginary part is also
    zero.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> admiral.rfft([1, 2, 3, 4])
    array([10.+0.j, -2.+2.j, -2.+0.j])
    >>> admiral.fft([1, 2, 3, 4])
    array([10.+0.j, -2.+2.j, -2.+0.j, -2.-2.j])
    """

def irfft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the inverse of `rfft`.

    The input contains the zero-frequency term and the positive frequencies of
    a spectrum with Hermitian symmetry, and the output is real. The call
    ``irfft(rfft(x), len(x))`` returns ``x`` within numerical accuracy.

    Parameters
    ----------
    x : array_like
        Input array, which can be complex.
    n : int, optional
        Length of the output along `axis`. The transform uses ``n // 2 + 1``
        points of the input, which is cropped or padded with zeros if it has a
        different length. The default is ``2 * (m - 1)``, where ``m`` is the
        length of `x` along `axis`.
    axis : int, optional
        Axis over which to compute the transform. The default is the last axis.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        If True, the contents of `x` can be destroyed. This avoids a copy in
        extended precision and has no effect otherwise. The default is False.

    Returns
    -------
    out : ndarray
        The transformed array, which is real.

    See Also
    --------
    rfft : The forward transform.
    ifft : Inverse transform with complex output.
    irfftn : Inverse transform with real output over several axes.

    Notes
    -----
    The length of the original data cannot be found from the length of the
    spectrum, because ``2 * m`` and ``2 * m + 1`` real points have the same
    number of non-negative frequencies. If the length is odd, it must be given
    in `n`.

    The imaginary part of the first element should be zero, and so should that
    of the last element if ``n`` is even.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> y = admiral.rfft([1, 2, 3, 4, 5])
    >>> admiral.irfft(y, 5)
    array([1., 2., 3., 4., 5.])
    >>> admiral.irfft(y).shape
    (4,)
    """

def hfft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the discrete Fourier transform of a signal with Hermitian symmetry.

    The input contains the first half of a sequence whose element ``n - j`` is
    the complex conjugate of the element ``j``. The transform of such a
    sequence is real.

    Parameters
    ----------
    x : array_like
        Input array, which can be complex.
    n : int, optional
        Length of the output along `axis`. The transform uses ``n // 2 + 1``
        points of the input, which is cropped or padded with zeros if it has a
        different length. The default is ``2 * (m - 1)``, where ``m`` is the
        length of `x` along `axis`.
    axis : int, optional
        Axis over which to compute the transform. The default is the last axis.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is real.

    See Also
    --------
    ihfft : The inverse of `hfft`.
    rfft : Transform of real input.

    Notes
    -----
    The functions `hfft` and `ihfft` correspond to `irfft` and `rfft` with the
    opposite sign of the exponent and the opposite normalization. The input is
    a signal in the time domain, and the output is its real spectrum. As with
    `irfft`, an odd length must be given in `n`.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> admiral.hfft([1, 2, 3])
    array([ 8., -2.,  0., -2.])
    >>> admiral.fft([1, 2, 3, 2])
    array([ 8.+0.j, -2.+0.j,  0.+0.j, -2.-0.j])
    """

def ihfft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the inverse of `hfft`.

    The input is a real spectrum, and the output is the first half of a signal
    with Hermitian symmetry.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    n : int, optional
        Length of the transform. If `n` is smaller than the length of `x` along
        `axis`, the input is cropped. If it is larger, the input is padded with
        zeros. By default, the length of `x` along `axis` is used.
    axis : int, optional
        Axis over which to compute the transform. The default is the last axis.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is complex. Its length along `axis` is
        ``n // 2 + 1``.

    Raises
    ------
    TypeError
        If `x` is complex.

    See Also
    --------
    hfft : The forward transform.
    irfft : Inverse transform with real output.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> y = admiral.hfft([1, 2, 3])
    >>> admiral.ihfft(y)
    array([1.-0.j, 2.-0.j, 3.-0.j])
    """

def fft2(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = (-2, -1),
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the two-dimensional discrete Fourier transform.

    By default, the transform is computed over the last two axes. This is
    `fftn` with a different default for `axes`.

    Parameters
    ----------
    x : array_like
        Input array, which can be complex.
    s : int or sequence of int, optional
        Length of the transform along each of the `axes`. The input is cropped
        or padded with zeros to these lengths. A value of -1 stands for the
        length of `x` along that axis. By default, the shape of `x` is used.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last two
        axes.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is complex.

    See Also
    --------
    ifft2 : The inverse of `fft2`.
    fft : One-dimensional transform, with the definition and the order of the elements.
    rfft2 : Transform of real input.
    fftn : Transform over any number of axes.

    Notes
    -----
    A multi-dimensional transform is equal to one-dimensional transforms over
    each of the axes in turn. The order of the output along each axis is that
    of `fft`, so the zero-frequency term is in the first element of the array.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> admiral.fft2([[1, 2], [3, 4]])
    array([[10.+0.j, -2.+0.j],
           [-4.+0.j,  0.+0.j]])
    """

def ifft2(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = (-2, -1),
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the two-dimensional inverse discrete Fourier transform.

    This is the inverse of `fft2`, so ``ifft2(fft2(x))`` is equal to ``x``
    within numerical accuracy.

    Parameters
    ----------
    x : array_like
        Input array, which can be complex.
    s : int or sequence of int, optional
        Length of the transform along each of the `axes`. The input is cropped
        or padded with zeros to these lengths. A value of -1 stands for the
        length of `x` along that axis. By default, the shape of `x` is used.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last two
        axes.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is complex.

    See Also
    --------
    fft2 : The forward transform.
    ifft : One-dimensional inverse transform.
    irfft2 : Inverse transform with real output.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> y = admiral.fft2([[1, 2], [3, 4]])
    >>> admiral.ifft2(y)
    array([[1.+0.j, 2.-0.j],
           [3.-0.j, 4.-0.j]])
    """

def rfft2(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = (-2, -1),
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the two-dimensional discrete Fourier transform of real input.

    The output contains only the non-negative frequencies of the last
    transformed axis. The other axes contain all frequencies.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    s : int or sequence of int, optional
        Length of the transform along each of the `axes`. The input is cropped
        or padded with zeros to these lengths. A value of -1 stands for the
        length of `x` along that axis. By default, the shape of `x` is used.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last two
        axes.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is complex. The last of the `axes` has the
        length ``n // 2 + 1``, where ``n`` is the length of the transform along
        that axis.

    Raises
    ------
    TypeError
        If `x` is complex.

    See Also
    --------
    irfft2 : The inverse of `rfft2`.
    rfft : One-dimensional transform of real input.
    fft2 : Transform of complex input.
    rfftn : Transform of real input over any number of axes.

    Notes
    -----
    The transform is `rfft` over the last of the `axes`, followed by `fft` over
    the others.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 1.0, 0.0]])
    >>> admiral.rfft2(x)
    array([[12.+0.j, -2.+2.j,  0.+0.j],
           [ 8.+0.j, -2.+2.j, -4.+0.j]])
    """

def irfft2(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = (-2, -1),
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the inverse of `rfft2`.

    The call ``irfft2(rfft2(x), x.shape)`` returns ``x`` within numerical
    accuracy if ``x`` has two dimensions. The shape is needed because the
    length of the last axis cannot be found from the spectrum if it is odd.

    Parameters
    ----------
    x : array_like
        Input array, which can be complex.
    s : int or sequence of int, optional
        Length of the output along each of the `axes`. The input is cropped or
        padded with zeros to these lengths, except for the last axis, where
        ``s[-1] // 2 + 1`` points are used. By default, the shape of `x` is
        used, with a length of ``2 * (m - 1)`` for the last axis, where ``m``
        is the length of `x` along that axis.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last two
        axes.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        If True, the contents of `x` can be destroyed, which avoids a copy. The
        default is False.

    Returns
    -------
    out : ndarray
        The transformed array, which is real.

    See Also
    --------
    rfft2 : The forward transform.
    irfft : One-dimensional inverse transform with real output.
    ifft2 : Inverse transform with complex output.

    Notes
    -----
    The transform uses its input as workspace. Unless `overwrite_x` is True, it
    works on a copy of `x`.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    >>> admiral.irfft2(admiral.rfft2(x), x.shape)
    array([[1., 2., 3.],
           [4., 5., 6.]])
    """

def fftn(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the multi-dimensional discrete Fourier transform.

    By default, the transform is computed over all axes of an array, or over
    those given in `axes`.

    Parameters
    ----------
    x : array_like
        Input array, which can be complex.
    s : int or sequence of int, optional
        Length of the transform along each of the `axes`. The input is cropped
        or padded with zeros to these lengths. A value of -1 stands for the
        length of `x` along that axis. By default, the shape of `x` is used.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last
        ``len(s)`` axes, or all axes if `s` is not given either.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is complex.

    See Also
    --------
    ifftn : The inverse of `fftn`.
    fft : One-dimensional transform, with the definition and the order of the elements.
    rfftn : Transform of real input.
    Plan : Repeated transforms of arrays with the same shape.

    Notes
    -----
    A multi-dimensional transform is equal to one-dimensional transforms over
    each of the axes in turn. The order of the output along each axis is that
    of `fft`, so the zero-frequency term is in the first element of the array.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.arange(24.0).reshape(2, 3, 4)
    >>> y = admiral.fftn(x)
    >>> y.shape
    (2, 3, 4)
    >>> np.allclose(y, admiral.fft(admiral.fft(admiral.fft(x, axis=2), axis=1), axis=0))
    True
    """

def ifftn(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the multi-dimensional inverse discrete Fourier transform.

    This is the inverse of `fftn`, so ``ifftn(fftn(x))`` is equal to ``x``
    within numerical accuracy.

    Parameters
    ----------
    x : array_like
        Input array, which can be complex.
    s : int or sequence of int, optional
        Length of the transform along each of the `axes`. The input is cropped
        or padded with zeros to these lengths. A value of -1 stands for the
        length of `x` along that axis. By default, the shape of `x` is used.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last
        ``len(s)`` axes, or all axes if `s` is not given either.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is complex.

    See Also
    --------
    fftn : The forward transform.
    ifft : One-dimensional inverse transform.
    irfftn : Inverse transform with real output.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.arange(24.0).reshape(2, 3, 4)
    >>> np.allclose(admiral.ifftn(admiral.fftn(x)), x)
    True
    """

def rfftn(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the multi-dimensional discrete Fourier transform of real input.

    The output contains only the non-negative frequencies of the last
    transformed axis. The other axes contain all frequencies.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    s : int or sequence of int, optional
        Length of the transform along each of the `axes`. The input is cropped
        or padded with zeros to these lengths. A value of -1 stands for the
        length of `x` along that axis. By default, the shape of `x` is used.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last
        ``len(s)`` axes, or all axes if `s` is not given either.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is complex. The last of the `axes` has the
        length ``n // 2 + 1``, where ``n`` is the length of the transform along
        that axis.

    Raises
    ------
    TypeError
        If `x` is complex.

    See Also
    --------
    irfftn : The inverse of `rfftn`.
    rfft : One-dimensional transform of real input.
    fftn : Transform of complex input.
    Plan : Repeated transforms of arrays with the same shape.

    Notes
    -----
    The transform is `rfft` over the last of the `axes`, followed by `fft` over
    the others.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.ones((2, 3, 8))
    >>> admiral.rfftn(x).shape
    (2, 3, 5)
    >>> admiral.rfftn(x, axes=(2, 0)).shape
    (2, 3, 8)
    """

def irfftn(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the inverse of `rfftn`.

    The call ``irfftn(rfftn(x), x.shape)`` returns ``x`` within numerical
    accuracy. The shape is needed because the length of the last axis cannot be
    found from the spectrum if it is odd.

    Parameters
    ----------
    x : array_like
        Input array, which can be complex.
    s : int or sequence of int, optional
        Length of the output along each of the `axes`. The input is cropped or
        padded with zeros to these lengths, except for the last axis, where
        ``s[-1] // 2 + 1`` points are used. By default, the shape of `x` is
        used, with a length of ``2 * (m - 1)`` for the last axis, where ``m``
        is the length of `x` along that axis.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last
        ``len(s)`` axes, or all axes if `s` is not given either.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, the inverse transform
        is divided by the number of points. With "forward", the forward
        transform is divided instead. With "ortho", both are divided by the
        square root of the number of points.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        If True, the contents of `x` can be destroyed, which avoids a copy. The
        default is False.

    Returns
    -------
    out : ndarray
        The transformed array, which is real.

    See Also
    --------
    rfftn : The forward transform.
    irfft : One-dimensional inverse transform with real output.
    ifftn : Inverse transform with complex output.

    Notes
    -----
    The transform uses its input as workspace. Unless `overwrite_x` is True, it
    works on a copy of `x`.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.arange(24.0).reshape(2, 4, 3)
    >>> np.allclose(admiral.irfftn(admiral.rfftn(x), x.shape), x)
    True
    """

def dct(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the one-dimensional discrete cosine transform.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    type : {1, 2, 3, 4}, optional
        Type of the DCT. The default is 2.
    n : int, optional
        Length of the transform. If `n` is smaller than the length of `x` along
        `axis`, the input is cropped. If it is larger, the input is padded with
        zeros. By default, the length of `x` along `axis` is used.
    axis : int, optional
        Axis over which to compute the transform. The default is the last axis.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, `dct` is not scaled
        and `idct` contains the factor that makes it the inverse of `dct`. With
        "forward", `dct` contains this factor instead. With "ortho", the
        transform is orthogonal.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is real and has the length `n` along
        `axis`.

    Raises
    ------
    TypeError
        If `x` is complex or in extended precision.

    See Also
    --------
    idct : The inverse of `dct`.
    dctn : Transform over several axes.
    dst : Discrete sine transform.

    Notes
    -----
    These are the definitions of `scipy.fft.dct`, for a sequence of length
    ``n`` and without normalization.

    Type 1, which needs at least two points, is ::

        y[k] = (x[0] + (-1)**k * x[n-1]
                + 2 * sum(x[j] * cos(pi * j * k / (n - 1)) for j in range(1, n - 1)))

    Type 2 is ::

        y[k] = 2 * sum(x[j] * cos(pi * (2 * j + 1) * k / (2 * n)) for j in range(n))

    Type 3 is ::

        y[k] = x[0] + 2 * sum(x[j] * cos(pi * j * (2 * k + 1) / (2 * n))
                             for j in range(1, n))

    Type 4 is ::

        y[k] = 2 * sum(x[j] * cos(pi * (2 * j + 1) * (2 * k + 1) / (4 * n))
                      for j in range(n))

    Types 1 and 4 are their own inverses and types 2 and 3 are the inverses of
    each other, up to a factor. The factor in `idct` is ``1 / (2 * (n - 1))``
    for type 1 and ``1 / (2 * n)`` for the other types. With ``norm="ortho"``,
    the elements ``x[0]`` (types 1 and 3), ``x[n-1]`` (type 1), ``y[0]`` (types
    1 and 2) and ``y[n-1]`` (type 1) also get a factor of ``sqrt(2)`` or
    ``1 / sqrt(2)``, which makes the transform matrix orthogonal.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> admiral.dct([1.0, 2.0, 3.0, 4.0])
    array([20.        , -6.30864406,  0.        , -0.44834153])
    >>> admiral.dct([1.0, 2.0, 3.0], type=1)
    array([ 8., -2.,  0.])
    """

def idct(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the one-dimensional inverse discrete cosine transform.

    This is the inverse of `dct` with the same `type`, so
    ``idct(dct(x, type), type)`` is equal to ``x`` within numerical accuracy.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    type : {1, 2, 3, 4}, optional
        Type of the DCT. The default is 2.
    n : int, optional
        Length of the transform. If `n` is smaller than the length of `x` along
        `axis`, the input is cropped. If it is larger, the input is padded with
        zeros. By default, the length of `x` along `axis` is used.
    axis : int, optional
        Axis over which to compute the transform. The default is the last axis.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, `dct` is not scaled
        and `idct` contains the factor that makes it the inverse of `dct`. With
        "forward", `dct` contains this factor instead. With "ortho", the
        transform is orthogonal.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is real and has the length `n` along
        `axis`.

    Raises
    ------
    TypeError
        If `x` is complex or in extended precision.

    See Also
    --------
    dct : The forward transform, with the definition of each type.
    idctn : Inverse transform over several axes.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> y = admiral.dct([1.0, 2.0, 3.0, 4.0])
    >>> admiral.idct(y)
    array([1., 2., 3., 4.])
    """

def dst(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the one-dimensional discrete sine transform.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    type : {1, 2, 3, 4}, optional
        Type of the DST. The default is 2.
    n : int, optional
        Length of the transform. If `n` is smaller than the length of `x` along
        `axis`, the input is cropped. If it is larger, the input is padded with
        zeros. By default, the length of `x` along `axis` is used.
    axis : int, optional
        Axis over which to compute the transform. The default is the last axis.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, `dst` is not scaled
        and `idst` contains the factor that makes it the inverse of `dst`. With
        "forward", `dst` contains this factor instead. With "ortho", the
        transform is orthogonal.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is real and has the length `n` along
        `axis`.

    Raises
    ------
    TypeError
        If `x` is complex or in extended precision.

    See Also
    --------
    idst : The inverse of `dst`.
    dstn : Transform over several axes.
    dct : Discrete cosine transform.

    Notes
    -----
    These are the definitions of `scipy.fft.dst`, for a sequence of length
    ``n`` and without normalization.

    Type 1 is ::

        y[k] = 2 * sum(x[j] * sin(pi * (j + 1) * (k + 1) / (n + 1)) for j in range(n))

    Type 2 is ::

        y[k] = 2 * sum(x[j] * sin(pi * (2 * j + 1) * (k + 1) / (2 * n)) for j in range(n))

    Type 3 is ::

        y[k] = ((-1)**k * x[n-1]
                + 2 * sum(x[j] * sin(pi * (j + 1) * (2 * k + 1) / (2 * n)) for j in range(n - 1)))

    Type 4 is ::

        y[k] = 2 * sum(x[j] * sin(pi * (2 * j + 1) * (2 * k + 1) / (4 * n))
                      for j in range(n))

    Types 1 and 4 are their own inverses and types 2 and 3 are the inverses of
    each other, up to a factor. The factor in `idst` is ``1 / (2 * (n + 1))``
    for type 1 and ``1 / (2 * n)`` for the other types. With ``norm="ortho"``,
    the element ``x[n-1]`` (type 3) or ``y[n-1]`` (type 2) also gets a factor
    of ``sqrt(2)`` or ``1 / sqrt(2)``, which makes the transform matrix
    orthogonal.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> admiral.dst([1.0, 2.0, 3.0, 4.0])
    array([13.06562965, -5.65685425,  5.411961  , -4.        ])
    >>> admiral.dst([1.0, 2.0, 3.0], type=1)
    array([ 9.65685425, -4.        ,  1.65685425])
    """

def idst(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the one-dimensional inverse discrete sine transform.

    This is the inverse of `dst` with the same `type`, so
    ``idst(dst(x, type), type)`` is equal to ``x`` within numerical accuracy.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    type : {1, 2, 3, 4}, optional
        Type of the DST. The default is 2.
    n : int, optional
        Length of the transform. If `n` is smaller than the length of `x` along
        `axis`, the input is cropped. If it is larger, the input is padded with
        zeros. By default, the length of `x` along `axis` is used.
    axis : int, optional
        Axis over which to compute the transform. The default is the last axis.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, `dst` is not scaled
        and `idst` contains the factor that makes it the inverse of `dst`. With
        "forward", `dst` contains this factor instead. With "ortho", the
        transform is orthogonal.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is real and has the length `n` along
        `axis`.

    Raises
    ------
    TypeError
        If `x` is complex or in extended precision.

    See Also
    --------
    dst : The forward transform, with the definition of each type.
    idstn : Inverse transform over several axes.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> y = admiral.dst([1.0, 2.0, 3.0, 4.0])
    >>> admiral.idst(y)
    array([1., 2., 3., 4.])
    """

def dctn(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the multi-dimensional discrete cosine transform.

    The result is equal to that of `dct` over each of the `axes` in turn.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    type : {1, 2, 3, 4}, optional
        Type of the DCT. The default is 2.
    s : int or sequence of int, optional
        Length of the transform along each of the `axes`. The input is cropped
        or padded with zeros to these lengths. A value of -1 stands for the
        length of `x` along that axis. By default, the shape of `x` is used.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last
        ``len(s)`` axes, or all axes if `s` is not given either.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, `dctn` is not scaled
        and `idctn` contains the factor that makes it the inverse of `dctn`.
        With "forward", `dctn` contains this factor instead. With "ortho", the
        transform is orthogonal.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is real.

    Raises
    ------
    TypeError
        If `x` is complex or in extended precision.

    See Also
    --------
    idctn : The inverse of `dctn`.
    dct : One-dimensional transform, with the definition of each type.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.arange(12.0).reshape(3, 4)
    >>> np.allclose(admiral.dctn(x), admiral.dct(admiral.dct(x, axis=1), axis=0))
    True
    """

def idctn(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the multi-dimensional inverse discrete cosine transform.

    This is the inverse of `dctn` with the same `type`.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    type : {1, 2, 3, 4}, optional
        Type of the DCT. The default is 2.
    s : int or sequence of int, optional
        Length of the transform along each of the `axes`. The input is cropped
        or padded with zeros to these lengths. A value of -1 stands for the
        length of `x` along that axis. By default, the shape of `x` is used.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last
        ``len(s)`` axes, or all axes if `s` is not given either.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, `dctn` is not scaled
        and `idctn` contains the factor that makes it the inverse of `dctn`.
        With "forward", `dctn` contains this factor instead. With "ortho", the
        transform is orthogonal.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is real.

    Raises
    ------
    TypeError
        If `x` is complex or in extended precision.

    See Also
    --------
    dctn : The forward transform.
    idct : One-dimensional inverse transform.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.arange(12.0).reshape(3, 4)
    >>> np.allclose(admiral.idctn(admiral.dctn(x)), x)
    True
    """

def dstn(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the multi-dimensional discrete sine transform.

    The result is equal to that of `dst` over each of the `axes` in turn.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    type : {1, 2, 3, 4}, optional
        Type of the DST. The default is 2.
    s : int or sequence of int, optional
        Length of the transform along each of the `axes`. The input is cropped
        or padded with zeros to these lengths. A value of -1 stands for the
        length of `x` along that axis. By default, the shape of `x` is used.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last
        ``len(s)`` axes, or all axes if `s` is not given either.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, `dstn` is not scaled
        and `idstn` contains the factor that makes it the inverse of `dstn`.
        With "forward", `dstn` contains this factor instead. With "ortho", the
        transform is orthogonal.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is real.

    Raises
    ------
    TypeError
        If `x` is complex or in extended precision.

    See Also
    --------
    idstn : The inverse of `dstn`.
    dst : One-dimensional transform, with the definition of each type.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.arange(12.0).reshape(3, 4)
    >>> np.allclose(admiral.dstn(x), admiral.dst(admiral.dst(x, axis=1), axis=0))
    True
    """

def idstn(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array:
    """Compute the multi-dimensional inverse discrete sine transform.

    This is the inverse of `dstn` with the same `type`.

    Parameters
    ----------
    x : array_like
        Input array. It must be real.
    type : {1, 2, 3, 4}, optional
        Type of the DST. The default is 2.
    s : int or sequence of int, optional
        Length of the transform along each of the `axes`. The input is cropped
        or padded with zeros to these lengths. A value of -1 stands for the
        length of `x` along that axis. By default, the shape of `x` is used.
    axes : int or sequence of int, optional
        Axes over which to compute the transform. The default is the last
        ``len(s)`` axes, or all axes if `s` is not given either.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode. With "backward", the default, `dstn` is not scaled
        and `idstn` contains the factor that makes it the inverse of `dstn`.
        With "forward", `dstn` contains this factor instead. With "ortho", the
        transform is orthogonal.
    out : ndarray, optional
        Array in which to store the result. It must have the shape and the
        dtype of the result. By default, a new array is allocated.
    nthreads : int, optional
        Number of threads. The default value 0 selects the number from the size
        of the transform.
    overwrite_x : bool, optional
        Accepted for compatibility with `scipy.fft`. It has no effect here.

    Returns
    -------
    out : ndarray
        The transformed array, which is real.

    Raises
    ------
    TypeError
        If `x` is complex or in extended precision.

    See Also
    --------
    dstn : The forward transform.
    idst : One-dimensional inverse transform.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> x = np.arange(12.0).reshape(3, 4)
    >>> np.allclose(admiral.idstn(admiral.dstn(x)), x)
    True
    """

def next_fast_len(target: SupportsIndex, real: bool = False) -> int:
    """Find the next length for which the transform is fast.

    Zero-padding the data to this length usually makes a transform faster, in
    particular if `target` has a large prime factor.

    Parameters
    ----------
    target : int
        Length to start from. It must be between 1 and ``2**60``.
    real : bool, optional
        If True, find a length for a real transform. The default is False.

    Returns
    -------
    n : int
        The smallest suitable length that is not less than `target`.

    See Also
    --------
    fft : Its argument `n` pads the input.

    Notes
    -----
    The result has no prime factor larger than 11. From 512 on, it is also a
    multiple of 32. With ``real=True``, smaller lengths are even.

    Examples
    --------
    >>> import numpy as np
    >>> import admiral
    >>> admiral.next_fast_len(263)
    264
    >>> admiral.next_fast_len(1031)
    1056
    >>> x = np.ones(1031)
    >>> admiral.rfft(x, admiral.next_fast_len(len(x), real=True)).shape
    (529,)
    """

