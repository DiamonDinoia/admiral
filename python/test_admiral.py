import copy
import doctest
import functools
import gc
import importlib.metadata
import importlib.util
import itertools
import os
import pathlib
import pickle
import re
import subprocess
import sys
import sysconfig
import threading
import time

import numpy as np
import pytest

import admiral

COMPLEX = [np.complex64, np.complex128, np.clongdouble]
REAL = [np.float32, np.float64, np.longdouble]
RNG = np.random.default_rng(1)
# numpy.fft computes in long double since NumPy 2, and scipy.fft since the first release.
NUMPY_2 = np.lib.NumpyVersion(np.__version__) >= "2.0.0"
reference = np.fft if NUMPY_2 else importlib.import_module("scipy.fft")


def spectrum_shape(shape, axes):
    s = list(shape)
    s[axes[-1]] = s[axes[-1]] // 2 + 1
    return tuple(s)


def noise(shape, dtype):
    x = RNG.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        x = x + 1j * RNG.standard_normal(shape)
    return np.asarray(x, dtype)


def assert_close(got, want, points):
    """The normwise bound of the accuracy tests of the library."""
    eps = np.finfo(got.dtype).eps
    error = np.linalg.norm((got - want).ravel()) / np.linalg.norm(want.ravel())
    assert error <= 4 * eps * np.sqrt(max(np.log2(points), 1))


def long(x):
    return x.astype(np.clongdouble if np.iscomplexobj(x) else np.longdouble)


# Each layout makes an array of any shape with a different memory order.
def c_order(shape, dtype):
    return np.zeros(shape, dtype)


def f_order(shape, dtype):
    return np.zeros(shape, dtype, order="F")


def rolled(shape, dtype):
    return np.moveaxis(np.zeros(shape[1:] + shape[:1], dtype), -1, 0)


def stepped(shape, dtype):
    return np.zeros([2 * n for n in shape], dtype)[(slice(None, None, 2),) * len(shape)]


def padded(shape, dtype):
    return np.zeros([n + 3 for n in shape], dtype)[tuple(slice(1, n + 1) for n in shape)]


def reversed_(shape, dtype):
    return np.zeros(shape, dtype)[(slice(None, None, -1),) * len(shape)]


def field(shape, dtype):
    """A stride that is no multiple of the item size."""
    part = np.empty(0, dtype).real.dtype
    record = np.dtype([("pad", part), ("x", dtype)])
    a = np.zeros(shape, record)["x"]
    assert a.flags.aligned
    return a


LAYOUTS = [c_order, f_order, rolled, stepped, padded, reversed_, field]
CASES = [
    ((16,), (0,)),
    ((7,), (0,)),
    ((1,), (0,)),
    ((97,), (0,)),
    ((5, 12), (1,)),
    ((5, 12), (0,)),
    ((6, 5), (0, 1)),
    ((6, 5), (1, 0)),
    ((4, 1, 6), (1,)),
    ((4, 1, 6), (0, 1, 2)),
    ((3, 8, 5), (1,)),
    ((3, 8, 5), (0, 2)),
    ((3, 8, 5), (0, 1, 2)),
    ((2, 3, 4, 5), (1, 2)),
    ((2, 3, 4, 5), (3, 1)),
]


def fill(layout, x):
    a = layout(x.shape, x.dtype)
    a[...] = x
    return a


@pytest.mark.parametrize("dtype", COMPLEX)
@pytest.mark.parametrize("shape,axes", CASES)
def test_complex_layouts(shape, axes, dtype):
    x = noise(shape, dtype)
    points = np.prod([shape[a] for a in axes])
    forward = reference.fftn(long(x), axes=axes)
    inverse = reference.ifftn(long(x), axes=axes)
    plan = admiral.Plan(shape, dtype, axes=axes)
    for source, target in itertools.product(LAYOUTS, LAYOUTS):
        a, b = fill(source, x), target(shape, dtype)
        assert plan.forward(a, b) is b
        assert_close(b, forward, points)
        assert plan.inverse(a, b) is b
        assert_close(b, inverse, points)
        assert np.array_equal(a, x)
    for layout in LAYOUTS:
        a = fill(layout, x)
        assert plan.forward(a, a) is a
        assert_close(a, forward, points)
        assert plan.inverse(a, a) is a
        assert_close(a, x, points**2)


@pytest.mark.parametrize("dtype", REAL)
@pytest.mark.parametrize("shape,axes", CASES)
def test_real_layouts(shape, axes, dtype):
    x = noise(shape, dtype)
    points = np.prod([shape[a] for a in axes])
    forward = reference.rfftn(long(x), axes=axes)
    plan = admiral.Plan(shape, dtype, axes=axes)
    spectrum = forward.astype(plan.spectrum_dtype)
    assert plan.spectrum_shape == spectrum.shape
    for source, target in itertools.product(LAYOUTS, LAYOUTS):
        a, b = fill(source, x), target(spectrum.shape, spectrum.dtype)
        assert plan.forward(a, b) is b
        assert_close(b, forward, points)
        assert np.array_equal(a, x)
        b, a = fill(source, spectrum), target(shape, dtype)
        assert plan.inverse(b, a) is a
        assert_close(a, x, points**2)
        assert np.array_equal(b, spectrum)
        a[...] = 0
        plan.inverse(b, a, overwrite_x=True)
        assert_close(a, x, points**2)


@pytest.mark.parametrize("dtype", REAL)
@pytest.mark.parametrize("shape", [(8,), (7,), (3, 9), (4, 5, 6)])
def test_real_in_place(shape, dtype):
    """The usual padded layout: the real array lies inside the spectrum."""
    x = noise(shape, dtype)
    for axes in [(len(shape) - 1,), tuple(range(len(shape)))]:
        plan = admiral.Plan(shape, dtype, axes=axes)
        b = np.zeros(plan.spectrum_shape, plan.spectrum_dtype)
        a = b.view(dtype)[..., : shape[-1]]
        a[...] = x
        points = np.prod([shape[i] for i in axes])
        assert plan.forward(a, b) is b
        assert_close(b, reference.rfftn(long(x), axes=axes), points)
        assert plan.inverse(b, a) is a
        assert_close(a, x, points**2)


@pytest.mark.parametrize("n", [2, 3, 64, 125, 1009, 4096, 30030, 2**17])
@pytest.mark.parametrize("nthreads", [0, 1, 3])
def test_sizes(n, nthreads):
    for dtype in (np.complex64, np.complex128):
        x = noise(n, dtype)
        plan = admiral.Plan(n, dtype, nthreads=nthreads)
        assert_close(plan.forward(x), reference.fft(long(x)), n)
        r = x.real.copy()
        plan = admiral.Plan(n, r.dtype, nthreads=nthreads)
        assert_close(plan.forward(r), reference.rfft(long(r)), n)
        assert_close(plan.inverse(plan.forward(r)), r, n**2)


@pytest.mark.parametrize("effort", ["fast", "estimate", "measure"])
def test_effort(effort):
    x = noise((3, 60), np.complex128)
    plan = admiral.Plan(x.shape, x.dtype, axes=1, effort=effort)
    assert_close(plan.forward(x), reference.fft(long(x)), 60)


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
@pytest.mark.parametrize("pin", [False, True])
def test_pin_threads(pin):
    def one_cpu_threads():
        return sum(len(os.sched_getaffinity(int(t))) == 1 for t in os.listdir("/proc/self/task"))

    if len(os.sched_getaffinity(0)) < 4:
        pytest.skip("needs 4 CPUs")
    x = noise((64, 1024), np.complex128)
    before = one_cpu_threads()
    plan = admiral.Plan(x.shape, x.dtype, axes=1, nthreads=2, pin_threads=pin)
    assert_close(plan.forward(x), reference.fft(long(x)), 1024)
    assert one_cpu_threads() - before == pin


@pytest.mark.parametrize("order", [c_order, f_order, stepped])
@pytest.mark.parametrize("lines", [1, 700, 2000])
def test_many_lines(order, lines):
    """More lines than one block of the strided real path holds."""
    x = fill(order, noise((100, lines), np.float64))
    plan = admiral.Plan(x.shape, x.dtype, axes=0)
    y = plan.forward(x)
    assert_close(y, reference.rfft(long(x), axis=0), 100)
    assert_close(plan.inverse(y), x, 100**2)


@pytest.mark.parametrize("nthreads", [1, 3])
@pytest.mark.parametrize(
    "shape,axes",
    [
        ((60, 70, 17), (0,)),
        ((60, 70, 17), (1,)),
        ((60, 70, 17), (2,)),
        ((60, 70, 17), (0, 2)),
        ((60, 70, 17), (1, 2)),
        ((60, 70, 17), (0, 1, 2)),
        ((2, 40000), (1,)),
        ((2, 40000), (0, 1)),
    ],
)
def test_threads_of_a_plan(shape, axes, nthreads):
    """Shapes above the size where a plan starts its threads."""
    x = noise(shape, np.complex128)
    points = np.prod([shape[a] for a in axes])
    want = reference.fftn(long(x), axes=axes)
    want_real = reference.rfftn(long(x.real), axes=axes)
    plan = admiral.Plan(shape, x.dtype, axes=axes, nthreads=nthreads)
    real = admiral.Plan(shape, np.float64, axes=axes, nthreads=nthreads)
    for layout in (c_order, f_order, stepped, reversed_):
        a = fill(layout, x)
        b = plan.forward(a, layout(shape, x.dtype))
        assert_close(b, want, points)
        assert_close(plan.inverse(b, b), x, points**2)
        r = fill(layout, x.real)
        b = real.forward(r, layout(real.spectrum_shape, x.dtype))
        assert_close(b, want_real, points)
        assert_close(real.inverse(b), r, points**2)


def test_overlapping_lines_of_x():
    windows = np.lib.stride_tricks.sliding_window_view
    x = noise(200, np.complex128)
    for frames in (windows(x, 32)[::8], windows(x, 32)[::40], windows(x, 32)[:16]):
        assert_close(admiral.fft(frames), reference.fft(long(frames)), 32)
        assert_close(admiral.rfft(frames.real), reference.rfft(long(frames.real)), 32)
    r = noise((9, 8), np.float64)
    blocks = windows(r, (4, 8))[:, 0]
    assert_close(admiral.rfftn(blocks, axes=(1, 2)), reference.rfftn(long(blocks), axes=(1, 2)), 32)


def test_broadcast_input():
    x = np.broadcast_to(noise(12, np.complex128), (5, 12))
    assert_close(admiral.fft(x), reference.fft(long(x)), 12)
    assert_close(admiral.fft(x, axis=0)[:1], 5 * long(x[:1]), 5)
    r = np.broadcast_to(noise(12, np.float64), (5, 12))
    assert_close(admiral.rfft(r), reference.rfft(long(r)), 12)


def test_element_alignment():
    raw = np.zeros(2 * 24 + 1, np.float64)
    x = raw[1:].view(np.complex128)
    x[...] = noise(24, np.complex128)
    assert_close(admiral.fft(x), reference.fft(long(x)), 24)


@pytest.mark.parametrize("norm", [None, "backward", "ortho", "forward"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_functions(norm, dtype):
    r = noise((4, 6, 10), dtype)
    c = r.astype(np.result_type(dtype, np.complex64))
    c.imag = noise(c.shape, dtype)
    for name, x, options in [
        ("fft", c, {}),
        ("fft", c, {"axis": 0}),
        ("fft2", c, {}),
        ("ifft2", c, {"axes": (0, 1)}),
        ("rfft2", r, {}),
        ("ihfft", r, {}),
        ("ihfft", r, {"axis": 0}),
        ("ifft", c, {"axis": 1}),
        ("rfft", r, {}),
        ("rfft", r, {"axis": -2}),
        ("fftn", c, {}),
        ("fftn", c, {"axes": (0, 2)}),
        ("ifftn", c, {"axes": (-1, 0)}),
        ("rfftn", r, {}),
        ("rfftn", r, {"axes": (2, 1)}),
    ]:
        want = getattr(reference, name)(long(x), norm=norm, **options)
        got = getattr(admiral, name)(x, norm=norm, **options)
        assert got.dtype == c.dtype
        assert_close(got, want, x.size)
        out = np.empty_like(got)
        assert getattr(admiral, name)(x, out=out, norm=norm, nthreads=1, **options) is out
        assert np.array_equal(out, got)
    y = np.fft.rfft(r, norm=norm)
    assert_close(admiral.irfft(y, norm=norm), r, r.size**2)
    assert_close(admiral.irfft2(np.fft.rfft2(r, norm=norm), norm=norm), r, r.size**2)
    y = np.fft.ihfft(r, norm=norm)
    kept = y.copy()
    assert_close(admiral.hfft(y, norm=norm), r, r.size**2)
    assert np.array_equal(y, kept)
    y = np.fft.rfftn(r, norm=norm)
    kept = y.copy()
    assert_close(admiral.irfftn(y, norm=norm), r, r.size**2)
    assert np.array_equal(y, kept)
    assert_close(admiral.irfftn(y, norm=norm, overwrite_x=True), r, r.size**2)


@pytest.mark.parametrize("n", [1, 2, 9, 10])
def test_irfft_length(n):
    x = noise((3, n), np.float64)
    assert_close(admiral.irfft(admiral.rfft(x), n=n), x, max(n, 2) ** 2)
    assert_close(admiral.hfft(admiral.ihfft(x), n=n), x, max(n, 2) ** 2)
    assert_close(admiral.irfftn(admiral.rfftn(x), s=(3, n)), x, max(3 * n, 2) ** 2)


FUNCTIONS = "fft ifft rfft irfft hfft ihfft fft2 ifft2 rfft2 irfft2 fftn ifftn rfftn irfftn".split()
NEEDS_REAL = ("rfft", "ihfft", "rfft2", "rfftn")


def check_against_numpy(name, x, *args, **options):
    """Compares a call with numpy, with a new array and with `out`, for each function."""
    kept = np.array(x, copy=True)
    want = getattr(reference, name)(long(np.asarray(x)), *args, **options)
    got = getattr(admiral, name)(x, *args, **options)
    assert got.shape == want.shape
    assert_close(got, want, max(want.size, 2) ** 2)
    out = np.full_like(got, np.nan)
    assert getattr(admiral, name)(x, *args, out=out, **options) is out
    assert np.array_equal(out, got)
    assert np.array_equal(x, kept)
    return got


@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("layout", [c_order, f_order, stepped, reversed_])
def test_lengths(name, layout):
    x = fill(layout, noise((4, 5, 6), np.float32 if name in NEEDS_REAL else np.complex64))
    if name in ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft"):
        for n, axis in itertools.product((1, 2, 3, 4, 5, 6, 7, 11, 16), (0, 1, -1)):
            check_against_numpy(name, x, n, axis)
        check_against_numpy(name, x, 8, 0, "ortho")
        return
    for lengths in [(4, 6), (3, 9), (9, 3), (7, 8), (2, 2)] + [(-1, 6)] * NUMPY_2:
        check_against_numpy(name, x, lengths, (0, 2))
        check_against_numpy(name, x, lengths, (-1, 0), "forward")
    call = getattr(admiral, name)
    assert np.array_equal(call(x, (3, 7)), call(x, (3, 7), (1, 2)))  # as scipy.fft


def test_padding_in_the_memory_of_out():
    x = noise(12, np.complex128)
    buffer = np.full(20, 7 + 7j)
    buffer[3:15] = x
    want = reference.fft(long(x), 20)
    assert_close(admiral.fft(buffer[3:15], 20, out=buffer), want, 20)


@pytest.mark.parametrize(
    "dtype,result",
    [("?", "D"), ("i1", "D"), ("i8", "D"), ("u4", "D"), ("e", "F"), ("f", "F"), ("d", "D")]
    + [("g", "G"), ("F", "F"), ("D", "D"), ("G", "G"), (">f4", "F"), (">c16", "D"), (">i2", "D")],
)
@pytest.mark.parametrize("name", FUNCTIONS)
def test_converted_input(name, dtype, result):
    """The dtype of the result is that of scipy.fft. numpy.fft gives float16 from irfft."""
    x = 5 * RNG.random((4, 6))
    x = (x + 1j * x[::-1] if np.dtype(dtype).kind == "c" else x).astype(dtype)
    if np.iscomplexobj(x) and name in NEEDS_REAL:
        with pytest.raises(TypeError, match="needs a real array"):
            getattr(admiral, name)(x)
        return
    got = check_against_numpy(name, x)
    real = name in ("irfft", "hfft", "irfft2", "irfftn")
    assert got.dtype == (result.lower() if real else result)
    record = np.zeros(x.shape, np.dtype([("pad", "u1"), ("x", dtype)]))["x"]  # unaligned
    record[...] = x
    check_against_numpy(name, record)


@pytest.mark.parametrize("dtype", REAL)
@pytest.mark.parametrize("shape,axes", CASES)
@pytest.mark.parametrize("name", ["fftn", "ifftn"])
def test_real_input_of_the_complex_functions(name, shape, axes, dtype):
    call = getattr(admiral, name)
    x = noise(shape, dtype)
    want = getattr(reference, name)(long(x), axes=axes)
    for layout, out_layout in itertools.product(LAYOUTS, LAYOUTS):
        out = out_layout(shape, want.astype(np.result_type(dtype, 1j)).dtype)
        assert call(fill(layout, x), axes=axes, out=out) is out
        assert_close(out, want, max(want.size, 2) ** 2)
    both = np.zeros(shape, out.dtype)
    both.real = x
    call(both.real, axes=axes, out=both)
    assert_close(both, want, max(want.size, 2) ** 2)


def cos_sin(sine, k, j, half_period):
    """cos or sin of pi * k * j / half_period, from an exact reduction to one period."""
    turns = np.outer(k, j) % (2 * half_period)
    angle = 4 * np.arctan(np.longdouble(1)) * turns / np.longdouble(half_period)
    return np.sin(angle) if sine else np.cos(angle)


def trigonometric_matrix(sine, type, n, ortho):
    """The DCT or DST from its definition, in long double."""
    i = np.arange(n)
    whole, half = (i + 1 if sine else i), 2 * i + 1
    # The points with half the weight of the others.
    ends = [n - 1] if sine else [0]
    if type == 1:
        period = 2 * (n + 1 if sine else n - 1)
        m = cos_sin(sine, whole, whole, period // 2)
        ends = [] if sine else [0, n - 1]
    elif type == 4:
        period = 2 * n
        m = cos_sin(sine, half, half, 4 * n)
        ends = []
    else:
        period = 2 * n
        m = cos_sin(sine, whole, half, 2 * n)
    root = np.sqrt(np.longdouble(0.5))
    if ortho:
        m = m * 2 / np.sqrt(np.longdouble(period))
        m[ends] *= root
        if type == 1:
            m[:, ends] *= root
        return m.T if type == 3 else m
    m = 2 * m
    if type == 3:
        m[ends] /= 2
        return m.T
    if type == 1:
        m[:, ends] /= 2
    return m


def trigonometric(name, x, type, axes, norm):
    """The result of `name` from the matrices."""
    inverse, sine = name.startswith("i"), "dst" in name
    for axis in axes:
        n = x.shape[axis]
        period = 2 * (n if type != 1 else n + 1 if sine else n - 1)
        used = {2: 3, 3: 2}.get(type, type) if inverse else type
        m = trigonometric_matrix(sine, used, n, norm == "ortho")
        if norm != "ortho" and inverse != (norm == "forward"):
            m = m / period
        x = np.moveaxis(np.tensordot(m, long(x), (1, axis)), 0, axis)
    return x


@pytest.mark.parametrize("sine", [False, True])
@pytest.mark.parametrize("type", [1, 2, 3, 4])
def test_trigonometric_matrices(sine, type):
    """The reference: the ortho matrices are orthogonal, and the inverse matrix is the inverse."""
    n = 12
    atol = n * np.finfo(np.longdouble).eps  # long double is double on Windows and macOS arm64
    m = trigonometric_matrix(sine, type, n, True)
    assert np.allclose(m @ m.T, np.eye(n), atol=atol, rtol=0)
    name = "dst" if sine else "dct"
    x = np.eye(n, dtype=np.longdouble)
    there = trigonometric(name, x, type, (0,), None)
    assert np.allclose(trigonometric("i" + name, there, type, (0,), None), x, atol=atol, rtol=0)


@pytest.mark.parametrize("norm", [None, "backward", "ortho", "forward"])
@pytest.mark.parametrize("type", [1, 2, 3, 4])
@pytest.mark.parametrize("name", ["dct", "idct", "dst", "idst"])
def test_trigonometric_functions(name, type, norm):
    function, each = getattr(admiral, name), getattr(admiral, name + "n")
    for dtype in (np.float32, np.float64):
        for n in (2, 3, 5, 8, 16, 17, 60, 97, 256):
            x = noise(n, dtype)
            got = function(x, type, norm=norm)
            assert got.dtype == dtype
            assert_close(got, trigonometric(name, x, type, (0,), norm), n)
        x = noise((3, 40, 5), dtype)
        got = function(x, type, axis=1, norm=norm)
        assert_close(got, trigonometric(name, x, type, (1,), norm), 40)
        assert_close(each(x, type, norm=norm), trigonometric(name, x, type, (0, 1, 2), norm), 600)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape,axes", CASES)
def test_trigonometric_layouts(shape, axes, dtype):
    x = noise(shape, dtype)
    points = np.prod([shape[a] for a in axes])
    for name, type in [("dctn", 2), ("idctn", 2), ("dstn", 1), ("idstn", 4)]:
        function = getattr(admiral, name)
        want = trigonometric(name, x, type, axes, "ortho")
        options = {"axes": axes, "norm": "ortho"}
        for source, target in itertools.product(LAYOUTS, LAYOUTS):
            a, b = fill(source, x), target(shape, dtype)
            assert function(a, type, out=b, **options) is b
            assert_close(b, want, points)
            assert np.array_equal(a, x)
        for layout in LAYOUTS:
            a = fill(layout, x)
            assert function(a, type, out=a, **options) is a
            assert_close(a, want, points)


def test_trigonometric_arguments():
    x = noise((4, 9), np.float64)
    for n in (5, 9, 14):
        cut = np.zeros((4, n))
        cut[:, :9] = x[:, :n]
        assert np.array_equal(admiral.dct(x, 2, n), admiral.dct(cut))
        assert np.array_equal(admiral.dctn(x, s=(4, n), axes=(0, 1)), admiral.dctn(cut))
    assert np.array_equal(admiral.dst(x, axis=0, type=3), admiral.dst(x, 3, None, 0))
    whole = np.arange(9)
    assert np.array_equal(admiral.dct(whole), admiral.dct(whole.astype(float)))
    assert admiral.dct(whole.astype(np.float16)).dtype == np.float32
    assert np.array_equal(admiral.dct(x.astype(">f8")), admiral.dct(x))
    # One shape and dtype, so the stored plans must also differ by the kind and the norm.
    want = {(f, t, norm): trigonometric(f, x, t, (1,), norm)
            for f in ("dct", "dst") for t in (1, 2) for norm in (None, "ortho")}
    for _ in range(2):
        for (f, t, norm), y in want.items():
            assert_close(getattr(admiral, f)(x, t, norm=norm), y, 9)
        assert_close(admiral.rfft(x), reference.rfft(long(x)), 9)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axis", [0, 1])
def test_lines_are_independent(axis, dtype):
    """A line of NaN or of large values changes no digit of the other lines."""
    calls = [(f, ()) for f in ("fft", "ifft", "rfft", "irfft")]
    calls += [(f, (t,)) for f in ("dct", "idct", "dst", "idst") for t in (1, 2, 3, 4)]
    for (name, args), n, m in itertools.product(calls, (8, 9, 101, 128), (2, 3, 8, 33)):
        x = np.moveaxis(noise((n, m), dtype), 0, axis)
        if name in ("fft", "ifft", "irfft"):
            x = x.astype(np.result_type(dtype, 1j))
        transform = functools.partial(getattr(admiral, name), axis=axis)
        want = np.moveaxis(transform(x, *args), axis, 0)
        for bad in (np.nan, 1e18):
            y = np.moveaxis(x.copy(), axis, 0)
            y[:, m // 2] *= bad
            got = np.moveaxis(transform(np.moveaxis(y, 0, axis), *args), axis, 0)
            for line in set(range(m)) - {m // 2}:
                assert_close(got[:, line], want[:, line], n)


def test_array_like_input():
    assert np.allclose(admiral.fft([1, 2, 3]), np.fft.fft([1, 2, 3]))
    assert np.allclose(admiral.rfft2([[1, 2], [3, 4]]), np.fft.rfft2([[1, 2], [3, 4]]))
    assert type(admiral.fft(np.eye(2).view(np.recarray))) is np.ndarray
    assert admiral.fftn(3.0) == 3


@pytest.mark.parametrize("layout", [c_order, f_order, stepped, reversed_])
def test_no_axes(layout):
    x = fill(layout, noise((4, 6), np.complex128))
    y = admiral.fftn(x, axes=())
    assert y is not x and np.array_equal(y, x)
    out = np.empty_like(x)
    assert admiral.Plan(x.shape, x.dtype, axes=()).forward(x, out, 2) is out
    assert np.array_equal(out, 2 * x)


def test_next_fast_len():
    def smooth(n):
        for p in (2, 3, 5, 7, 11):
            while n % p == 0:
                n //= p
        return n == 1

    for target, real in itertools.product([*range(1, 700), 10007, 2**20 + 1], [False, True]):
        step = 32 if target >= 512 else 2 if real else 1
        n = admiral.next_fast_len(target, real=real)
        assert n == next(m for m in itertools.count(target) if m % step == 0 and smooth(m))
    assert admiral.next_fast_len(2**60) == 2**60
    for bad in (0, -1, 2**60 + 1):
        with pytest.raises(ValueError, match="from 1 to"):
            admiral.next_fast_len(bad)


def test_plan_pickle_and_copy():
    plan = admiral.Plan((4, 6), "f4", axes=(1, 0), nthreads=2, effort="fast", pin_threads=True)
    x = noise((4, 6), np.float32)
    for other in (pickle.loads(pickle.dumps(plan)), copy.copy(plan), copy.deepcopy(plan)):
        assert other.__getnewargs_ex__() == plan.__getnewargs_ex__()
        assert np.array_equal(other.forward(x), plan.forward(x))
    assert plan.__getnewargs_ex__() == (
        ((4, 6), np.dtype("f4")),
        {"axes": (1, 0), "nthreads": 2, "effort": "fast", "pin_threads": True},
    )


def test_version():
    project = pathlib.Path(__file__).parents[1] / "pyproject.toml"
    assert admiral.__version__ == re.search('^version = "(.*)"', project.read_text(), re.M)[1]


def test_package_holds_the_licenses_of_the_compiled_in_libraries():
    licenses = [f for f in importlib.metadata.files("pyadmiral") if f.name == "LICENSE"]
    texts = {f.parent.name: f.read_text() for f in licenses}
    assert "Redistributions in binary form" in texts["xsimd"]
    assert "MIT License" in texts["poet"] and "MIT License" in texts["snmalloc"]


def test_fct():
    x = noise(16, np.complex128)
    plan = admiral.Plan(16, x.dtype)
    assert_close(plan.forward(x, fct=0.5), reference.fft(long(x)) / 2, 16)
    assert_close(plan.inverse(x, None, 1), reference.ifft(long(x)) * 16, 16)
    third = np.longdouble(1) / 3
    wide = admiral.Plan(1, np.clongdouble).forward(np.ones(1, np.clongdouble), fct=third)
    assert wide[0] == third
    r = admiral.Plan(16, np.float64)
    assert_close(r.inverse(r.forward(x.real), fct=2 / 16), 2 * x.real, 16**2)


def test_new_array_keeps_the_memory_order():
    x = f_order((4, 5, 6), np.complex128)
    r = f_order((4, 5, 6), np.float64)
    assert admiral.fftn(x).flags.f_contiguous
    assert admiral.rfftn(r).flags.f_contiguous
    assert admiral.rfftn(r.T).flags.c_contiguous


@pytest.mark.parametrize("order", "CF")
@pytest.mark.parametrize("shape", [(64, 64), (65, 63), (17, 16, 19)])
def test_large_new_arrays_start_on_a_cache_line(shape, order):
    x, r = np.ones(shape, np.complex128, order=order), np.ones(shape, order=order)
    for y in (admiral.fftn(x), admiral.rfftn(r), admiral.Plan(shape, x.dtype).forward(x)):
        assert y.ctypes.data % 64 == 0
        assert y.flags.writeable and y.flags.aligned and y.flags[f"{order}_CONTIGUOUS"]
        assert np.shares_memory(y, y.base) and y.base.nbytes == y.nbytes + 64


def test_plan_attributes():
    plan = admiral.Plan((4, 6), "f4", axes=(-1, 0))
    assert (plan.shape, plan.dtype, plan.axes) == ((4, 6), np.float32, (1, 0))
    assert (plan.spectrum_shape, plan.spectrum_dtype) == ((3, 6), np.complex64)
    assert admiral.Plan(8, complex).shape == (8,)
    with pytest.raises(AttributeError):
        plan.shape = (1,)


def test_empty_batch():
    assert admiral.fft(np.zeros((0, 4), complex)).shape == (0, 4)
    assert admiral.rfft(np.zeros((0, 4))).shape == (0, 3)
    assert admiral.irfft(np.zeros((0, 3), complex)).shape == (0, 4)


C = np.zeros((4, 6), np.complex128)
R = np.zeros((4, 6), np.float64)


def read_only():
    a = np.zeros((4, 6), np.complex128)
    a.flags.writeable = False
    return a


def unaligned():
    return np.zeros(4 * 6 * 16 + 1, np.uint8)[1:].view(np.complex128).reshape(4, 6)


PLAN = admiral.Plan((4, 6), np.complex128)
REAL_PLAN = admiral.Plan((4, 6), np.float64)


@pytest.mark.parametrize(
    "call,error,text",
    [
        (lambda: PLAN.forward([1, 2]), TypeError, "x must be a numpy.ndarray, not list"),
        (lambda: PLAN.forward(R), TypeError, "x has dtype float64, expected complex128"),
        (lambda: PLAN.forward(C, R), TypeError, "out has dtype float64, expected complex128"),
        (lambda: PLAN.forward(C.T), ValueError, r"x has shape \(6, 4\), expected \(4, 6\)"),
        (lambda: PLAN.forward(C[0]), ValueError, r"x has shape \(6,\), expected \(4, 6\)"),
        (lambda: PLAN.forward(C, read_only()), ValueError, "out is read-only"),
        (lambda: PLAN.forward(unaligned()), ValueError, "x must be aligned"),
        (lambda: PLAN.forward(C.astype(">c16")), ValueError, "native byte order"),
        (lambda: PLAN.forward(), TypeError, "needs the argument 'x'"),
        (lambda: PLAN.forward(C, None, 1, 2), TypeError, "takes 3 positional"),
        (lambda: PLAN.forward(C, x=C), TypeError, "multiple values for argument 'x'"),
        (lambda: PLAN.forward(C, y=C), TypeError, "unexpected keyword argument 'y'"),
        (lambda: PLAN.forward(C, fct="a"), TypeError, "real number"),
        (lambda: PLAN.forward(C, overwrite_x=True), TypeError, "overwrite_x"),
        (lambda: REAL_PLAN.inverse(C), ValueError, r"expected \(4, 4\)"),
        (
            lambda: REAL_PLAN.inverse(read_only()[:, :4], overwrite_x=True),
            ValueError,
            "x is read-only",
        ),
        (lambda: admiral.Plan((4, 6), int), TypeError, "not dtype"),
        (lambda: admiral.Plan((4, 6), ">c16"), TypeError, "not dtype"),
        (lambda: admiral.Plan((4, 6), complex, axes=2), ValueError, "axis 2 is out of range"),
        (lambda: admiral.Plan((4, 6), complex, axes=(0, -2)), ValueError, "axis 0 occurs twice"),
        (lambda: admiral.Plan((4, 6), float, axes=()), ValueError, "one axis or more"),
        (lambda: admiral.Plan((), float), ValueError, "one axis or more"),
        (lambda: admiral.Plan((4, 0), complex), ValueError, "axis 1 has 0 points"),
        (lambda: admiral.Plan((4, -1), complex), ValueError, "negative"),
        (lambda: admiral.Plan(4, complex, nthreads=-1), ValueError, "nthreads"),
        (lambda: admiral.Plan(4, complex, effort="best"), ValueError, "effort"),
        (lambda: admiral.rfftn(C), TypeError, r"rfftn\(\) needs a real array"),
        (lambda: admiral.fft(C, None, 1, None, C), TypeError, "takes 4 positional"),
        (lambda: admiral.fft("text"), TypeError, "needs numbers"),
        (lambda: admiral.fft(np.array([1, None])), TypeError, "needs numbers"),
        (lambda: admiral.fft(C, 1.5), TypeError, "integer"),
        (lambda: admiral.fft(C, (4, 6)), TypeError, "n must be one integer"),
        (lambda: admiral.fft(C, 0), ValueError, "axis 1 has 0 points"),
        (lambda: admiral.fft(C, -1), ValueError, "axis 1 has -1 points"),
        (lambda: admiral.fftn(C, (4, 6), 0), ValueError, "s has 2 lengths for 1 axes"),
        (lambda: admiral.fftn(C, (4, 6, 2)), ValueError, "axis -3 is out of range"),
        (lambda: admiral.fft2(C[0]), ValueError, "axis -2 is out of range"),
        (lambda: admiral.fftn(C, axes=[0] * 100), ValueError, "100 integers"),
        (lambda: admiral.fft(R, out=R), TypeError, "out has dtype float64, expected complex128"),
        (lambda: admiral.fft(C, 8, out=C), ValueError, "out has shape"),
        (lambda: admiral.fft(C, axis=(0, 1)), TypeError, "axis must be one integer"),
        (lambda: admiral.fft(C, axis=2), ValueError, "axis 2 is out of range"),
        (lambda: admiral.fft(C, norm="other"), ValueError, "norm must be"),
        (lambda: admiral.fft(C, s=4), TypeError, "'s'"),
        (lambda: admiral.irfft(C[:, :1]), ValueError, "axis 1 has 0 points"),
        (lambda: admiral.fft(np.zeros((), complex)), ValueError, "out of range"),
        (lambda: admiral.dct(C), TypeError, r"dct\(\) needs a real array"),
        (lambda: admiral.dst(R.astype(np.longdouble)), TypeError, "no longdouble"),
        (lambda: admiral.dct(R, 5), ValueError, "types 1 to 4"),
        (lambda: admiral.dct(R, (1, 2)), ValueError, "types 1 to 4"),
        (lambda: admiral.dct(R[:, :1], 1), ValueError, "two points"),
        (lambda: admiral.dctn(R, out=C), TypeError, "out has dtype complex128, expected float64"),
        (lambda: admiral.dct(R, 2, None, 1, None, R), TypeError, "takes 5 positional"),
    ],
)
def test_errors(call, error, text):
    with pytest.raises(error, match=text):
        call()


def test_overlap():
    raw = noise(40, np.complex128)
    plan = admiral.Plan(16, np.complex128)
    with pytest.raises(ValueError, match="overlap"):
        plan.forward(raw[:16], raw[1:17])
    with pytest.raises(ValueError, match="overlap"):
        plan.forward(raw[:16], raw[:32:2])
    with pytest.raises(ValueError, match="overlap"):
        plan.forward(raw[:16], raw[15::-1])
    kept = raw.copy()
    y = plan.forward(raw[:32:2], raw[1:33:2])
    assert_close(y, reference.fft(long(kept[:32:2])), 16)
    real = admiral.Plan((3, 8), np.float64)
    spectrum = np.zeros((3, 5), complex)
    with pytest.raises(ValueError, match="overlap"):
        real.forward(spectrum.view(float).ravel()[:24].reshape(3, 8), spectrum)


def test_uses_the_memory_of_the_arrays():
    """A transform of a large array allocates far less than one array."""
    tracemalloc = pytest.importorskip("tracemalloc")
    n = 1 << 18
    x, y = noise(n, np.complex128), np.empty(n, np.complex128)
    plan = admiral.Plan(n, x.dtype)
    plan.forward(x, y)
    tracemalloc.start()
    plan.forward(x, y)
    peak = tracemalloc.get_traced_memory()[1]
    plan.forward(x)
    peak_new = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1000
    assert x.nbytes <= peak_new < x.nbytes + 1000


def test_threads_share_a_plan():
    shape = (32, 33, 34)
    plan = admiral.Plan(shape, np.complex128, nthreads=2)
    inputs = [fill(layout, noise(shape, np.complex128)) for layout in LAYOUTS]
    wants = [reference.fftn(long(x)) for x in inputs]
    errors = []

    def work(x, want):
        try:
            for _ in range(20):
                assert_close(plan.forward(x), want, x.size)
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=a) for a in zip(inputs, wants)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def threads():
    time.sleep(0.05)  # a thread that ended can stay in /proc for a moment
    return set(os.listdir("/proc/self/task"))


reads_proc = pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")


@reads_proc
@pytest.mark.parametrize("function", [admiral.fft, admiral.fftn, admiral.rfftn])
def test_one_off_calls_keep_their_plans(function):
    dtype = np.float64 if function is admiral.rfftn else np.complex128
    for n in range(4):  # no other test has these plans
        function(noise((64, 1024 + n), dtype), nthreads=1)
    base = threads()
    kept = []
    for n in range(6):
        function(noise((256, 256 + n), dtype), nthreads=3)
        kept.append(threads() - base)
        function(noise((256, 256 + n), dtype), nthreads=3)
        assert threads() - base == kept[-1]
    assert [len(k) for k in kept] == [2, 4, 6, 8, 8, 8]
    function(noise((256, 258), dtype), nthreads=3)  # the oldest one, now the newest
    function(noise((256, 270), dtype), nthreads=3)
    assert kept[2] - kept[1] <= threads()
    assert not (kept[3] - kept[2]) & threads()
    before = threads()
    function(noise((2048, 2 * 2049), dtype), nthreads=3)
    assert threads() == before  # too large
    with pytest.raises(ValueError):
        function(noise((256, 270), dtype), out=np.empty(3, np.complex128), nthreads=3)
    assert threads() == before
    function(noise((256, 270), dtype), nthreads=4)
    assert len(threads() - before) == 3


@reads_proc
def test_stored_plans_have_a_total_size():
    for n in range(4):  # no other test has these plans
        admiral.fft(noise((64, 1024 + n), np.complex128), nthreads=1)
    base = threads()
    counts = []
    for n in range(4):
        admiral.fft(noise((1024, 512 + n), np.complex128), nthreads=3)  # 8 MiB and more
        counts.append(len(threads() - base))
    assert counts == [2, 4, 6, 6]


def test_one_off_calls_take_the_right_plan():
    x = noise((8, 8, 8), np.complex128)
    y = noise((8, 8, 5), np.complex128)
    y[..., 0] = y[..., 0].real
    calls = [
        lambda: (admiral.fftn(x), np.fft.fftn(x)),
        lambda: (admiral.fftn(x, axes=(0, 1)), np.fft.fftn(x, axes=(0, 1))),
        lambda: (admiral.fftn(x[:4]), np.fft.fftn(x[:4])),
        lambda: (admiral.rfftn(x.real), np.fft.rfftn(x.real)),
        lambda: (admiral.fftn(x.astype(np.complex64)), np.fft.fftn(x.astype(np.complex64))),
        lambda: (admiral.ifftn(x), np.fft.ifftn(x)),
        lambda: (admiral.irfft(y, n=8), np.fft.irfft(y, n=8)),
        lambda: (admiral.irfft(y, n=9), np.fft.irfft(y, n=9)),
        lambda: (admiral.fftn(x[::2]), np.fft.fftn(x[::2])),
    ]
    for a, b in itertools.product(calls, repeat=2):
        for call in (a, b, a):
            got, want = call()
            assert got.shape == want.shape
            assert np.abs(got - want).max() < (1e-4 if got.dtype.char in "fF" else 1e-12)


def cpu_clock():
    """The CPU seconds of the process."""
    # Windows samples process_time at ticks of 16 ms: 200 calls with one thread read 125 ms of
    # idle CPU, the cycle counter 12 ms.
    if sys.platform != "win32":
        return time.process_time
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.QueryProcessCycleTime.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]

    def cycles():
        n = ctypes.c_uint64()
        assert kernel32.QueryProcessCycleTime(kernel32.GetCurrentProcess(), ctypes.byref(n))
        return n.value

    start, until = cycles(), time.perf_counter() + 0.1
    while time.perf_counter() < until:
        pass
    per_second = (cycles() - start) * 10
    return lambda: cycles() / per_second


def test_one_off_calls_give_the_cpus_back():
    x = noise((256, 256), np.complex128)
    time.sleep(0.2)  # the BLAS threads of numpy spin for 30 ms after the import
    clock = cpu_clock()
    spent = 0
    for _ in range(20):
        admiral.fftn(x, nthreads=2)
        start = clock()
        time.sleep(0.003)
        spent += clock() - start
    assert spent < 0.01  # a worker that spins for 1 ms takes 0.02


@reads_proc
def test_automatic_calls_keep_no_threads_next_to_another(monkeypatch):
    if len(os.sched_getaffinity(0)) < 4:
        pytest.skip("needs four cpus")
    x, y = noise((1000, 1024), np.complex128), noise((256, 512), np.complex128)
    kept = []

    def shares_memory(a, b):  # fftn has its plan when it calls this for the odd and even columns
        before = threads()
        admiral.fftn(x)
        kept.append(threads() - before)
        return False

    monkeypatch.setattr(np, "shares_memory", shares_memory)
    admiral.fftn(y[:, ::2], out=y[:, 1::2], nthreads=1)
    assert kept == [set()]
    before = threads()
    admiral.fftn(x)
    assert threads() - before


def test_one_off_calls_in_threads():
    x = noise((256, 256), np.complex128)
    want, real = reference.fft(long(x)), reference.rfftn(long(x.real))
    errors = []

    def work(nthreads):
        try:
            for _ in range(20):
                assert_close(admiral.fft(x, nthreads=nthreads), want, x.size)
                assert_close(admiral.rfftn(x.real, nthreads=nthreads), real, x.size)
        except BaseException as e:
            errors.append(e)

    workers = [threading.Thread(target=work, args=(n,)) for n in (0, 2, 3, 3, 4)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()
    assert not errors


@reads_proc
def test_the_module_object_owns_the_plans():
    base = threads()
    spec = importlib.util.spec_from_file_location("admiral", admiral.__file__)
    other = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(other)
    other.fftn(noise((256, 256), np.complex128), nthreads=3)
    assert len(threads() - base) == 2
    del spec, other
    gc.collect()
    assert threads() <= base


def test_releases_the_gil():
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        assert not sys._is_gil_enabled()  # an import can turn it on
        return
    x = noise(1 << 20, np.complex128)
    plan = admiral.Plan(x.size, x.dtype, nthreads=1)
    steps = []

    def work():
        steps.append("start")
        plan.forward(x, x)
        steps.append("end")

    interval = sys.getswitchinterval()
    sys.setswitchinterval(100)
    try:
        # Only a release inside forward lets this thread run between the two steps.
        for _ in range(20):
            steps.clear()
            worker = threading.Thread(target=work)
            worker.start()
            while not steps:
                time.sleep(0)
            seen = list(steps)
            worker.join()
            if seen == ["start"]:
                return
    finally:
        sys.setswitchinterval(interval)
    pytest.fail("no other Python thread ran during forward")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_plan_after_fork():
    x = noise(1 << 20, np.complex128)
    plan = admiral.Plan(x.size, x.dtype, nthreads=3)
    want = plan.forward(x)
    lines = noise((256, 256), np.complex128)
    want_lines = admiral.fftn(lines, nthreads=3)
    child = os.fork()
    if child == 0:
        import signal

        signal.alarm(20)
        same = np.array_equal(plan.forward(x), want)
        for n in range(5):  # the last calls free the plans of the parent
            same = same and np.array_equal(admiral.fftn(lines, nthreads=3), want_lines)
            admiral.fftn(lines[n:], nthreads=3)
        del plan
        os._exit(0 if same else 1)
    assert os.waitpid(child, 0)[1] == 0
    assert np.array_equal(plan.forward(x), want)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
# A new plan, a small plan that the child shares, and a length that measures the two large routes.
@pytest.mark.parametrize("shape", [(512, 512), (128, 128), (1 << 19,)])
def test_fork_during_the_first_transform(shape):
    """The child must not wait for work that another thread of the parent began."""
    code = f"""
import os, signal, threading
import numpy as np, admiral
x = np.ones({shape}, complex)
plan = admiral.Plan(x.shape, x.dtype, nthreads=1)
worker = threading.Thread(target=plan.forward, args=(x,))
worker.start()
child = os.fork()
if child == 0:
    signal.alarm(10)
    plan.forward(x)
    os._exit(0)
worker.join()
os._exit(os.waitpid(child, 0)[1] != 0)
"""
    command = [sys.executable, "-W", "ignore", "-c", code]
    for _ in range(20):
        assert subprocess.run(command, check=False).returncode == 0


def test_no_leak():
    x = noise((4, 6), np.complex128)
    plan = admiral.Plan(x.shape, x.dtype)
    dtype, before = x.dtype, None
    # The stable ABI of Python 3.10 also counts on an immortal object, whose count has no meaning.
    immortal = getattr(sys, "_is_immortal", lambda o: False)
    counted = [o for o in (x, plan, dtype) if not immortal(o)]
    for _ in range(3):
        for _ in range(100):
            plan.forward(x)
            plan.forward(x, x)
            admiral.fft(x)
            admiral.irfftn(x)
            admiral.fft(x, 3)
            admiral.fft(x.real, 8)
            admiral.hfft(x, 5)
            admiral.ihfft(x.real)
            assert plan.shape == (4, 6) and plan.dtype == dtype
            with pytest.raises(TypeError):
                plan.forward(x.real)
        gc.collect()
        now = [sys.getrefcount(o) for o in counted]
        assert before is None or now == before
        before = now


class NumericChecker(doctest.OutputChecker):
    """Accepts another rounding of the numbers in the expected output."""

    def check_output(self, want, got, optionflags):
        if super().check_output(want, got, optionflags):
            return True
        try:
            values = [eval(text, {"array": np.array}) for text in (want, got)]
        except (NameError, SyntaxError):
            return False
        return np.shape(values[0]) == np.shape(values[1]) and np.allclose(*values)


def test_docstring_examples():
    tests = [t for t in doctest.DocTestFinder().find(admiral) if t.examples]
    functions = {f"admiral.{name}" for name in dir(admiral) if not name.startswith("_")}
    assert {t.name for t in tests} == functions | {"admiral.Plan.forward", "admiral.Plan.inverse"}
    runner = doctest.DocTestRunner(NumericChecker())
    for test in tests:
        assert runner.run(test).failed == 0, test.name
