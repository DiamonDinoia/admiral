import gc
import importlib.util
import itertools
import os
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
    forward = np.fft.fftn(long(x), axes=axes)
    inverse = np.fft.ifftn(long(x), axes=axes)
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
    forward = np.fft.rfftn(long(x), axes=axes)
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
        assert_close(b, np.fft.rfftn(long(x), axes=axes), points)
        assert plan.inverse(b, a) is a
        assert_close(a, x, points**2)


@pytest.mark.parametrize("n", [2, 3, 64, 125, 1009, 4096, 30030, 2**17])
@pytest.mark.parametrize("nthreads", [0, 1, 3])
def test_sizes(n, nthreads):
    for dtype in (np.complex64, np.complex128):
        x = noise(n, dtype)
        plan = admiral.Plan(n, dtype, nthreads=nthreads)
        assert_close(plan.forward(x), np.fft.fft(long(x)), n)
        r = x.real.copy()
        plan = admiral.Plan(n, r.dtype, nthreads=nthreads)
        assert_close(plan.forward(r), np.fft.rfft(long(r)), n)
        assert_close(plan.inverse(plan.forward(r)), r, n**2)


@pytest.mark.parametrize("effort", ["fast", "estimate", "measure"])
def test_effort(effort):
    x = noise((3, 60), np.complex128)
    plan = admiral.Plan(x.shape, x.dtype, axes=1, effort=effort)
    assert_close(plan.forward(x), np.fft.fft(long(x)), 60)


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
    assert_close(plan.forward(x), np.fft.fft(long(x)), 1024)
    assert one_cpu_threads() - before == pin


@pytest.mark.parametrize("order", [c_order, f_order, stepped])
@pytest.mark.parametrize("lines", [1, 700, 2000])
def test_many_lines(order, lines):
    """More lines than one block of the strided real path holds."""
    x = fill(order, noise((100, lines), np.float64))
    plan = admiral.Plan(x.shape, x.dtype, axes=0)
    y = plan.forward(x)
    assert_close(y, np.fft.rfft(long(x), axis=0), 100)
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
    want = np.fft.fftn(long(x), axes=axes)
    want_real = np.fft.rfftn(long(x.real), axes=axes)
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
        assert_close(admiral.fft(frames), np.fft.fft(long(frames)), 32)
        assert_close(admiral.rfft(frames.real), np.fft.rfft(long(frames.real)), 32)
    r = noise((9, 8), np.float64)
    blocks = windows(r, (4, 8))[:, 0]
    assert_close(admiral.rfftn(blocks, axes=(1, 2)), np.fft.rfftn(long(blocks), axes=(1, 2)), 32)


def test_broadcast_input():
    x = np.broadcast_to(noise(12, np.complex128), (5, 12))
    assert_close(admiral.fft(x), np.fft.fft(long(x)), 12)
    assert_close(admiral.fft(x, axis=0)[:1], 5 * long(x[:1]), 5)
    r = np.broadcast_to(noise(12, np.float64), (5, 12))
    assert_close(admiral.rfft(r), np.fft.rfft(long(r)), 12)


def test_element_alignment():
    raw = np.zeros(2 * 24 + 1, np.float64)
    x = raw[1:].view(np.complex128)
    x[...] = noise(24, np.complex128)
    assert_close(admiral.fft(x), np.fft.fft(long(x)), 24)


@pytest.mark.parametrize("norm", [None, "backward", "ortho", "forward"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_functions(norm, dtype):
    r = noise((4, 6, 10), dtype)
    c = r.astype(np.result_type(dtype, np.complex64))
    c.imag = noise(c.shape, dtype)
    for name, x, options in [
        ("fft", c, {}),
        ("fft", c, {"axis": 0}),
        ("ifft", c, {"axis": 1}),
        ("rfft", r, {}),
        ("rfft", r, {"axis": -2}),
        ("fftn", c, {}),
        ("fftn", c, {"axes": (0, 2)}),
        ("ifftn", c, {"axes": (-1, 0)}),
        ("rfftn", r, {}),
        ("rfftn", r, {"axes": (2, 1)}),
    ]:
        want = getattr(np.fft, name)(long(x), norm=norm, **options)
        got = getattr(admiral, name)(x, norm=norm, **options)
        assert got.dtype == c.dtype
        assert_close(got, want, x.size)
        out = np.empty_like(got)
        assert getattr(admiral, name)(x, out=out, norm=norm, nthreads=1, **options) is out
        assert np.array_equal(out, got)
    y = np.fft.rfft(r, norm=norm)
    assert_close(admiral.irfft(y, norm=norm), r, r.size**2)
    y = np.fft.rfftn(r, norm=norm)
    kept = y.copy()
    assert_close(admiral.irfftn(y, norm=norm), r, r.size**2)
    assert np.array_equal(y, kept)
    assert_close(admiral.irfftn(y, norm=norm, overwrite_x=True), r, r.size**2)


@pytest.mark.parametrize("n", [1, 2, 9, 10])
def test_irfft_length(n):
    x = noise((3, n), np.float64)
    assert_close(admiral.irfft(admiral.rfft(x), n=n), x, max(n, 2) ** 2)
    assert_close(admiral.irfftn(admiral.rfftn(x), n=n), x, max(3 * n, 2) ** 2)


def test_fct():
    x = noise(16, np.complex128)
    plan = admiral.Plan(16, x.dtype)
    assert_close(plan.forward(x, fct=0.5), np.fft.fft(long(x)) / 2, 16)
    assert_close(plan.inverse(x, None, 1), np.fft.ifft(long(x)) * 16, 16)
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
        (lambda: admiral.Plan((4, 6), complex, axes=()), ValueError, "one axis or more"),
        (lambda: admiral.Plan((), complex), ValueError, "one axis or more"),
        (lambda: admiral.Plan((4, 0), complex), ValueError, "axis 1 has 0 points"),
        (lambda: admiral.Plan((4, -1), complex), ValueError, "negative"),
        (lambda: admiral.Plan(4, complex, nthreads=-1), ValueError, "nthreads"),
        (lambda: admiral.Plan(4, complex, effort="best"), ValueError, "effort"),
        (lambda: admiral.fft(R), TypeError, r"fft\(\) needs a complex array"),
        (lambda: admiral.rfftn(C), TypeError, r"rfftn\(\) needs a real array"),
        (lambda: admiral.fft(C, 1), TypeError, "takes 1 positional"),
        (lambda: admiral.fft(C, axis=(0, 1)), TypeError, "axis must be one integer"),
        (lambda: admiral.fft(C, axis=2), ValueError, "axis 2 is out of range"),
        (lambda: admiral.fft(C, norm="other"), ValueError, "norm must be"),
        (lambda: admiral.fft(C, n=4), TypeError, "'n'"),
        (lambda: admiral.irfft(C, n=9), ValueError, "n=9 does not fit"),
        (lambda: admiral.irfft(C[:, :1]), ValueError, "axis 1 has 0 points"),
        (lambda: admiral.fft(np.zeros((), complex)), ValueError, "out of range"),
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
    assert_close(y, np.fft.fft(long(kept[:32:2])), 16)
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
    wants = [np.fft.fftn(long(x)) for x in inputs]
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
    function(noise((2048, 2049), dtype), nthreads=3)
    assert threads() == before  # too large
    with pytest.raises(ValueError):
        function(noise((256, 270), dtype), out=np.empty(3, np.complex128), nthreads=3)
    assert threads() == before
    function(noise((256, 270), dtype), nthreads=4)
    assert len(threads() - before) == 3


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


def test_one_off_calls_give_the_cpus_back():
    x = noise((256, 256), np.complex128)
    time.sleep(0.2)  # the BLAS threads of numpy spin for 30 ms after the import
    spent = 0
    for _ in range(20):
        admiral.fftn(x, nthreads=2)
        start = time.process_time()
        time.sleep(0.003)
        spent += time.process_time() - start
    assert spent < 0.01  # a worker that spins for 1 ms takes 0.02


@reads_proc
def test_automatic_calls_keep_no_threads_next_to_another():
    if len(os.sched_getaffinity(0)) < 4:
        pytest.skip("needs four cpus")
    x, y = noise((1000, 1024), np.complex128), noise((256, 256), np.complex128)
    kept = []

    class Flag:
        def __bool__(self):  # irfftn has its plan when it reads overwrite_x
            before = threads()
            admiral.fftn(x)
            kept.append(threads() - before)
            return False

    admiral.irfftn(y, nthreads=1, overwrite_x=Flag())
    assert kept == [set()]
    before = threads()
    admiral.fftn(x)
    assert threads() - before


def test_one_off_calls_in_threads():
    x = noise((256, 256), np.complex128)
    want, real = np.fft.fft(long(x)), np.fft.rfftn(long(x.real))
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


def test_no_leak():
    x = noise((4, 6), np.complex128)
    plan = admiral.Plan(x.shape, x.dtype)
    dtype, before = x.dtype, None
    for _ in range(3):
        for _ in range(100):
            plan.forward(x)
            plan.forward(x, x)
            admiral.fft(x)
            admiral.irfftn(x)
            assert plan.shape == (4, 6) and plan.dtype == dtype
            with pytest.raises(TypeError):
                plan.forward(x.real)
        gc.collect()
        now = (sys.getrefcount(x), sys.getrefcount(plan), sys.getrefcount(dtype))
        assert before is None or now == before
        before = now
