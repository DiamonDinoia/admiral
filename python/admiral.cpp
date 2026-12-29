// The Python module `admiral`, on the CPython and numpy C APIs directly to keep the cost of a call
// low. The engine reads and writes the memory of the numpy arrays.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_1_22_API_VERSION
#include <numpy/arrayobject.h>

#include <admiral/admiral.hpp>
#include <admiral/detail/thread_pool.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(_WIN32)
    #include <unistd.h>
#endif

namespace {

// One array dimension: the extent and the byte stride on each side of the transform. Side `a`
// is the source and side `b` the destination. A real transform has the real array on side `a` and
// the spectrum on side `b` in both directions.
struct dim {
    npy_intp n, a, b;
    bool fft;
};
using dims = std::vector<dim>;

// The engine takes strides as positive whole numbers of elements.
bool whole(npy_intp stride, npy_intp elem) {
    return stride > 0 && stride % elem == 0;
}

// Longest stride first, no extent of 1, and adjacent batch dimensions joined.
dims simplify(dims ds) {
    std::stable_sort(ds.begin(), ds.end(),
                     [](const dim& l, const dim& r) { return std::abs(l.b) > std::abs(r.b); });
    dims out;
    for (const dim& d : ds) {
        if (d.n == 1)
            continue;
        if (!out.empty() && !d.fft && !out.back().fft && out.back().a == d.a * d.n &&
            out.back().b == d.b * d.n)
            out.back() = {out.back().n * d.n, d.a, d.b, false};
        else
            out.push_back(d);
    }
    return out;
}

// The transformed extents, if these dimensions are the innermost ones and contiguous on both
// sides around an item of `a` and `b` bytes.
std::optional<std::vector<std::size_t>> packed(const dims& ds, npy_intp a, npy_intp b) {
    const auto first = std::find_if(ds.begin(), ds.end(), [](const dim& d) { return d.fft; });
    std::vector<std::size_t> shape;
    for (auto it = ds.end(); it != first;) {
        --it;
        if (!it->fft || it->a != a || it->b != b)
            return std::nullopt;
        a *= it->n;
        b *= it->n;
        shape.insert(shape.begin(), static_cast<std::size_t>(it->n));
    }
    return shape;
}

// Removes and returns the dimension of the shortest stride that `ok` accepts, else one line.
template<typename F>
dim take_batch(dims& ds, F ok) {
    for (auto it = ds.end(); it != ds.begin();)
        if (--it; ok(*it)) {
            const dim d = *it;
            ds.erase(it);
            return d;
        }
    return {1, 0, 0, false};
}

npy_intp repeats(const dims& loops) {
    npy_intp n = 1;
    for (const dim& d : loops)
        n *= d.n;
    return n;
}

// Copies m lines of n elements. `across` tells that the array has a shorter stride across the lines
// than along them, so the inner loop goes across.
template<typename E>
void copy_lines(const char* src, npy_intp src_line, npy_intp src_elem, char* dst, npy_intp dst_line,
                npy_intp dst_elem, npy_intp m, npy_intp n, bool across) {
    if (across) {
        std::swap(src_line, src_elem);
        std::swap(dst_line, dst_elem);
        std::swap(m, n);
    }
    for (npy_intp i = 0; i < m; ++i)
        for (npy_intp j = 0; j < n; ++j)
            *reinterpret_cast<E*>(dst + i * dst_line + j * dst_elem) =
                *reinterpret_cast<const E*>(src + i * src_line + j * src_elem);
}

// The engine plans that transform arrays of one memory layout. Each pass is an engine plan inside
// loops over the dimensions that the plan does not hold.
template<typename T>
class passes {
    using C = std::complex<T>;
    using shape_span = admiral::span<const std::size_t>;
    static constexpr npy_intp cs = sizeof(C), rs = sizeof(T);

    // `run` transforms m lines, where m is `block`, or less for the last block of `lines`. The
    // last of the loops counts the blocks.
    struct pass {
        std::function<void(char* a, char* b, npy_intp m, bool forward, T fct)> run;
        dims loops;
        npy_intp lines, block;
        admiral::detail::thread_pool* pool;

        void operator()(char* a, char* b, bool forward, T fct) const {
            const std::size_t count = u(repeats(loops));
            if (count == 1)
                run(a, b, lines, forward, fct);
            else if (pool == nullptr)
                part(a, b, forward, fct, 0, count);
            else
                pool->parallel_for(count, [&](std::size_t begin, std::size_t end, std::size_t) {
                    part(a, b, forward, fct, begin, end);
                });
        }

        void part(char* a, char* b, bool forward, T fct, std::size_t begin, std::size_t end) const {
            npy_intp at[NPY_MAXDIMS + 1];
            auto rest = static_cast<npy_intp>(begin);
            for (std::size_t d = loops.size(); d-- > 0; rest /= loops[d].n) {
                at[d] = rest % loops[d].n;
                a += at[d] * loops[d].a;
                b += at[d] * loops[d].b;
            }
            for (; begin < end; ++begin) {
                run(a, b, std::min(block, lines - at[loops.size() - 1] * block), forward, fct);
                for (std::size_t d = loops.size(); d-- > 0;) {
                    a += loops[d].a;
                    b += loops[d].b;
                    if (++at[d] < loops[d].n)
                        break;
                    a -= loops[d].n * loops[d].a;
                    b -= loops[d].n * loops[d].b;
                    at[d] = 0;
                }
            }
        }
    };

public:
    // `halved` is the axis of a real transform that the spectrum halves, or -1. `shared` tells
    // that both sides of a real transform start at the same address.
    passes(dims ds, int halved, bool shared, const admiral::options& opts)
        : opts_(opts), real_(halved >= 0) {
        set_width(ds, halved);
        if (!real_) {
            add_complex(std::move(ds));
            return;
        }
        const dim t = ds[static_cast<std::size_t>(halved)];
        ds.erase(ds.begin() + halved);
        add_real(std::move(ds), t, shared);
    }

    void run(char* a, char* b, bool forward, T fct) const {
        // The other passes work in b. A real inverse reads their result last.
        const bool last = real_ && !forward;
        if (!last)
            list_[0](a, b, forward, fct);
        for (std::size_t i = 1; i < list_.size(); ++i)
            list_[i](b, b, forward, T(1));
        if (last)
            list_[0](a, b, forward, fct);
    }

private:
    static C* c(char* p) { return reinterpret_cast<C*>(p); }
    static T* r(char* p) { return reinterpret_cast<T*>(p); }
    static std::size_t u(npy_intp n) { return static_cast<std::size_t>(n); }

    // The threads for the whole transform, from the thread law of the engine.
    void set_width(const dims& ds, int halved) {
        const auto points = [&](std::size_t i) {
            return u(static_cast<int>(i) == halved ? ds[i].n / 2 + 1 : ds[i].n);
        };
        std::size_t total = 1;
        for (std::size_t i = 0; i < ds.size(); ++i)
            total *= points(i);
        if (total < admiral::detail::kThreadMinElems)
            opts_.nthreads = 1;
        if (opts_.nthreads != 0) {
            width_ = static_cast<npy_intp>(opts_.nthreads);
            return;
        }
        admiral::detail::batch_work<T> work;
        for (std::size_t i = 0; i < ds.size(); ++i)
            if (ds[i].fft)
                work.add(static_cast<double>(total / points(i)), points(i));
        width_ = static_cast<npy_intp>(admiral::detail::batch_thread_width(
            total, work, work.passes, cold() ? total * sizeof(C) : 0));
    }
    [[nodiscard]] bool cold() const { return opts_.eff == admiral::effort::fast; }

    // Adds the pass that transforms `lines` inside the loops over `outer`, in blocks of `most`
    // lines or less. `make(m, options)` gives the function that transforms m lines. The pool runs
    // the blocks if there is one for each thread, else the engine plan uses the threads.
    template<typename F>
    void add_pass(dims outer, const dim& lines, npy_intp most, F make) {
        const npy_intp loops = repeats(outer);
        npy_intp block = std::min(lines.n, most);
        admiral::options opts = opts_;
        const bool threaded = width_ > 1 && loops * lines.n >= width_;
        if (threaded) {
            if (!pool_)
                pool_ = std::make_unique<admiral::detail::thread_pool>(u(width_), opts.pin_threads,
                                                                       cold());
            const npy_intp parts = (width_ + loops - 1) / loops,
                           share = (lines.n + parts - 1) / parts;
            npy_intp group = kLineGroup;
            while (group > share)
                group /= 2;
            block = std::min(block, (share + group - 1) / group * group);
            opts.nthreads = 1;
        }
        const npy_intp blocks = (lines.n + block - 1) / block;
        outer.push_back({blocks, block * lines.a, block * lines.b, false});
        const auto full = make(block, opts);
        const npy_intp rest = lines.n - (blocks - 1) * block;
        const auto last = rest == block ? full : make(rest, opts);
        list_.push_back({[full, last, block](char* a, char* b, npy_intp m, bool forward, T fct) {
                             (m == block ? full : last)(a, b, forward, fct);
                         },
                         std::move(outer), lines.n, block, threaded ? pool_.get() : nullptr});
    }

    void add_complex(dims ds) {
        ds = simplify(std::move(ds));
        if (std::none_of(ds.begin(), ds.end(), [](const dim& d) { return d.fft; }))
            ds.push_back({1, cs, cs, true});
        const auto shape = packed(ds, cs, cs);
        if (shape && (shape->size() > 1 || ds.size() == 1)) {
            ds.resize(ds.size() - shape->size());
            add_pass(std::move(ds), kOneLine, 1, [&](npy_intp, const admiral::options& opts) {
                auto p = std::make_shared<admiral::plan<T>>(shape_span(*shape), opts);
                return [p](char* a, char* b, bool forward, T fct) {
                    if (a == b)
                        forward ? p->forward(c(b), fct) : p->inverse(c(b), fct);
                    else
                        forward ? p->forward(c(a), c(b), fct) : p->inverse(c(a), c(b), fct);
                };
            });
            return;
        }
        // One pass for each transformed dimension. The first one goes from a to b, and the others
        // run in place on b.
        for (std::size_t i = ds.size(); i-- > 0;) {
            if (!ds[i].fft)
                continue;
            dims others = ds;
            others.erase(others.begin() + static_cast<std::ptrdiff_t>(i));
            add_complex_lines(std::move(others), ds[i]);
            for (dim& d : ds)
                d.a = d.b;
        }
    }

    void add_complex_lines(dims others, const dim& t) {
        const auto ok = [](const dim& d) { return whole(d.a, cs) && whole(d.b, cs); };
        if constexpr (!std::is_same_v<T, long double>) {
            if (ok(t)) {
                const dim v = take_batch(others, ok);
                add_pass(std::move(others), v, v.n, [&](npy_intp m, const admiral::options& opts) {
                    auto p = std::make_shared<admiral::strides_plan<T>>(
                        u(t.n), u(m), u(t.a / cs), u(v.a / cs), u(t.b / cs), u(v.b / cs), opts);
                    return [p](char* a, char* b, bool forward, T fct) {
                        forward ? p->forward(c(a), c(b), fct) : p->inverse(c(a), c(b), fct);
                    };
                });
                return;
            }
        }
        add_pass(std::move(others), kOneLine, 1, [&](npy_intp, const admiral::options& opts) {
            auto p = std::make_shared<admiral::plan<T>>(u(t.n), opts);
            return [p, t](char* a, char* b, bool forward, T fct) {
                std::vector<C> line(p->size());
                char* const l = reinterpret_cast<char*>(line.data());
                copy_lines<C>(a, 0, t.a, l, 0, cs, 1, t.n, false);
                forward ? p->forward(line.data(), fct) : p->inverse(line.data(), fct);
                copy_lines<C>(l, 0, cs, b, 0, t.b, 1, t.n, false);
            };
        });
    }

    void add_real(dims ds, const dim& t, bool shared) {
        const npy_intp nc = t.n / 2 + 1;
        const bool unit = !shared && (t.n == 1 || t.a == rs) && (nc == 1 || t.b == cs);
        ds = simplify(std::move(ds));
        if (auto shape = unit ? packed(ds, t.n * rs, nc * cs) : std::nullopt) {
            dims outer(ds.begin(), ds.end() - static_cast<std::ptrdiff_t>(shape->size()));
            // One N-D plan runs its rows on one thread for some lengths. Separate passes thread
            // them, so the N-D plan needs a batch that uses all threads.
            if (shape->empty() || width_ == 1 || repeats(outer) >= width_) {
                shape->push_back(u(t.n));
                return add_real_contiguous(std::move(outer), *shape);
            }
        }
        dims lines = ds;
        for (dim& d : lines)
            d.fft = false;
        lines = simplify(std::move(lines));
        if (unit)
            add_real_contiguous(std::move(lines), {u(t.n)});
        else
            add_real_strided(std::move(lines), t);
        if (std::none_of(ds.begin(), ds.end(), [](const dim& d) { return d.fft; }))
            return;
        for (dim& d : ds)
            d.a = d.b;
        ds.push_back({nc, t.b, t.b, false});
        add_complex(std::move(ds));
    }

    void add_real_contiguous(dims others, const std::vector<std::size_t>& shape) {
        npy_intp na = rs, nc = cs;
        for (const std::size_t n : shape) {
            na *= static_cast<npy_intp>(n);
            nc *= static_cast<npy_intp>(&n == &shape.back() ? n / 2 + 1 : n);
        }
        const dim v = take_batch(others, [&](const dim& d) {
            return whole(d.a, rs) && whole(d.b, cs) && d.a >= na && d.b >= nc;
        });
        add_pass(std::move(others), v, v.n, [&](npy_intp m, const admiral::options& opts) {
            auto p = std::make_shared<admiral::plan_r2c<T>>(shape_span(shape), u(m), u(v.a / rs),
                                                            u(v.b / cs), opts);
            return [p](char* a, char* b, bool forward, T fct) {
                forward ? p->forward(r(a), c(b), fct) : p->inverse(c(b), r(a), fct);
            };
        });
    }

    // The engine takes real lines at unit stride only, so blocks of lines go through a buffer. A
    // block is read whole before a write, so both sides can share their memory.
    void add_real_strided(dims others, const dim& t) {
        // The extra cache line keeps the same element of all lines out of one cache set.
        const npy_intp nc = t.n / 2 + 1, da = t.n + kCacheLine / rs, db = nc + kCacheLine / cs;
        const dim v = take_batch(others, [](const dim&) { return true; });
        const bool across = std::abs(v.b) < std::abs(t.b);
        const npy_intp most = std::max(kBlockBytes / (db * cs), kCacheLine / rs);
        add_pass(std::move(others), v, most, [&](npy_intp m, const admiral::options& opts) {
            auto p = std::make_shared<admiral::plan_r2c<T>>(u(t.n), u(m), u(da), u(db), opts);
            return [=](char* a, char* b, bool forward, T fct) {
                const auto real = std::make_unique<T[]>(u(m * da));
                const auto spec = std::make_unique<C[]>(u(m * db));
                char* const re = reinterpret_cast<char*>(real.get());
                char* const sp = reinterpret_cast<char*>(spec.get());
                if (forward) {
                    copy_lines<T>(a, v.a, t.a, re, da * rs, rs, m, t.n, across);
                    p->forward(real.get(), spec.get(), fct);
                    copy_lines<C>(sp, db * cs, cs, b, v.b, t.b, m, nc, across);
                } else {
                    copy_lines<C>(b, v.b, t.b, sp, db * cs, cs, m, nc, across);
                    p->inverse(spec.get(), real.get(), fct);
                    copy_lines<T>(re, da * rs, rs, a, v.a, t.a, m, t.n, across);
                }
            };
        });
    }

    static constexpr dim kOneLine{1, 0, 0, false};
    static constexpr npy_intp kCacheLine = 64, kBlockBytes = npy_intp{1} << 17;
    // The lines of one vector of the engine, and the elements of a cache line, divide this.
    static constexpr npy_intp kLineGroup = 16;

    admiral::options opts_;
    bool real_;
    npy_intp width_ = 1;
    std::unique_ptr<admiral::detail::thread_pool> pool_;
    std::vector<pass> list_;
};

// `passes` of any precision.
using route = std::function<void(char* a, char* b, bool forward, long double fct)>;

template<typename T>
route make_route(dims ds, int halved, bool shared, const admiral::options& opts) {
    auto p = std::make_shared<const passes<T>>(std::move(ds), halved, shared, opts);
    return [p](char* a, char* b, bool forward, long double fct) {
        p->run(a, b, forward, static_cast<T>(fct));
    };
}

// This process, or 0 on Windows, which has no fork.
int process_id() {
#if defined(_WIN32)
    return 0;
#else
    return getpid();
#endif
}

// A forked child has no pool threads, so it must not run or destroy a route that its parent made.
// pid: the process that made the route, 0 for a route without threads.
bool usable(int pid) {
    return pid == 0 || pid == process_id();
}

enum class precision { f, d, ld };

struct numpy_types {
    int real, complex;
};
constexpr numpy_types kTypes[] = {
    {NPY_FLOAT, NPY_CFLOAT}, {NPY_DOUBLE, NPY_CDOUBLE}, {NPY_LONGDOUBLE, NPY_CLONGDOUBLE}};

// A transform of one shape, on arrays of any memory layout.
struct transform {
    std::vector<npy_intp> shape, spectrum; // the arrays before and after `forward`
    std::vector<npy_intp> axes;
    bool real = false;
    precision prec = precision::d;
    admiral::options opts;
    long double inv_points = 1;

    [[nodiscard]] int spectrum_type() const { return kTypes[int(prec)].complex; }
    [[nodiscard]] int type() const { return real ? kTypes[int(prec)].real : spectrum_type(); }

    // The route for the byte strides of both sides. The last two layouts stay in the cache.
    std::shared_ptr<const route> find(const npy_intp* a, const npy_intp* b, bool shared) {
        const std::size_t nd = shape.size();
        const auto hit = [&](const entry& e) {
            return e.run && e.shared == shared && usable(e.pid) &&
                   std::equal(a, a + nd, e.strides.begin()) &&
                   std::equal(b, b + nd, e.strides.begin() + static_cast<std::ptrdiff_t>(nd));
        };
        if (hit(cache_[0]))
            return cache_[0].run;
        if (!hit(cache_[1])) {
            entry e{{a, a + nd}, shared, 0, nullptr};
            e.strides.insert(e.strides.end(), b, b + nd);
            dims ds(nd);
            for (std::size_t i = 0; i < nd; ++i)
                ds[i] = {shape[i], a[i], b[i], false};
            for (const npy_intp ax : axes)
                ds[static_cast<std::size_t>(ax)].fft = true;
            if (static_cast<std::size_t>(repeats(ds)) >= admiral::detail::kThreadMinElems)
                e.pid = process_id();
            const auto make = prec == precision::f   ? make_route<float>
                              : prec == precision::d ? make_route<double>
                                                     : make_route<long double>;
            e.run = std::shared_ptr<const route>(
                new route(make(std::move(ds), real ? int(axes.back()) : -1, shared, opts)),
                [pid = e.pid](const route* p) {
                    if (usable(pid))
                        delete p;
                });
            cache_[1] = std::move(e);
        }
        std::swap(cache_[0], cache_[1]);
        return cache_[0].run;
    }

private:
    struct entry {
        std::vector<npy_intp> strides;
        bool shared = false;
        int pid = 0;
        std::shared_ptr<const route> run;
    };
    entry cache_[2];
};

// ---- Python objects ----

struct py_error {}; // a Python exception is set

struct decref {
    void operator()(void* o) const { Py_XDECREF(static_cast<PyObject*>(o)); }
};
template<typename T = PyObject>
using ref = std::unique_ptr<T, decref>;

template<typename T = PyObject>
ref<T> own(PyObject* o) {
    if (o == nullptr)
        throw py_error{};
    return ref<T>(reinterpret_cast<T*>(o));
}

template<typename... A>
[[noreturn]] void fail(PyObject* type, const char* format, A... args) {
    PyErr_Format(type, format, args...);
    throw py_error{};
}

// Runs `f` and turns each C++ exception into a Python one.
template<typename F>
PyObject* guarded(F f) noexcept {
    try {
        return f();
    } catch (const py_error&) {
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
    } catch (const admiral::size_error& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    }
    return nullptr;
}

ref<> tuple(const std::vector<npy_intp>& v) {
    auto t = own(PyTuple_New(static_cast<Py_ssize_t>(v.size())));
    for (std::size_t i = 0; i < v.size(); ++i)
        PyTuple_SET_ITEM(t.get(), static_cast<Py_ssize_t>(i),
                         own(PyLong_FromSsize_t(v[i])).release());
    return t;
}

std::vector<npy_intp> integers(PyObject* o) {
    PyArray_Dims d{nullptr, 0};
    if (!PyArray_IntpConverter(o, &d))
        throw py_error{};
    std::vector<npy_intp> v(d.ptr, d.ptr + d.len);
    PyDimMem_FREE(d.ptr);
    return v;
}

bool given(PyObject* o) {
    return o != nullptr && o != Py_None;
}

std::size_t thread_count(PyObject* o) {
    const Py_ssize_t n = o ? PyLong_AsSsize_t(o) : 0;
    if (n == -1 && PyErr_Occurred())
        throw py_error{};
    if (n < 0)
        fail(PyExc_ValueError, "nthreads must be 0 (automatic) or more, not %zd", n);
    return static_cast<std::size_t>(n);
}

void set_dtype(transform& t, PyArray_Descr* descr) {
    if (PyDataType_ISNOTSWAPPED(descr))
        for (const precision p : {precision::f, precision::d, precision::ld}) {
            t.prec = p;
            t.real = descr->type_num == kTypes[int(p)].real;
            if (t.real || descr->type_num == t.spectrum_type())
                return;
        }
    fail(PyExc_TypeError,
         "admiral transforms float32, float64, longdouble and their complex types, not %R", descr);
}

// Sets the axes and the values that follow from the shape and the axes.
void set_axes(transform& t, std::vector<npy_intp> axes) {
    const auto nd = static_cast<npy_intp>(t.shape.size());
    std::vector<bool> used(t.shape.size());
    if (axes.empty())
        fail(PyExc_ValueError, "a transform needs one axis or more");
    for (npy_intp& ax : axes) {
        if (ax < -nd || ax >= nd)
            fail(PyExc_ValueError, "axis %zd is out of range for %zd dimensions", ax, nd);
        if (ax < 0)
            ax += nd;
        const auto i = static_cast<std::size_t>(ax);
        if (used[i])
            fail(PyExc_ValueError, "axis %zd occurs twice", ax);
        used[i] = true;
        if (t.shape[i] < 1)
            fail(PyExc_ValueError, "axis %zd has %zd points", ax, t.shape[i]);
        t.inv_points /= static_cast<long double>(t.shape[i]);
    }
    t.spectrum = t.shape;
    if (t.real) {
        npy_intp& n = t.spectrum[static_cast<std::size_t>(axes.back())];
        n = n / 2 + 1;
    }
    t.axes = std::move(axes);
}

std::vector<npy_intp> all_axes(std::size_t nd) {
    std::vector<npy_intp> v(nd);
    for (std::size_t i = 0; i < nd; ++i)
        v[i] = static_cast<npy_intp>(i);
    return v;
}

PyArrayObject* checked_array(PyObject* o, const char* name, const std::vector<npy_intp>& shape,
                             int type, bool write) {
    if (!PyArray_Check(o))
        fail(PyExc_TypeError, "%s must be a numpy.ndarray, not %s: numpy.asarray makes one", name,
             Py_TYPE(o)->tp_name);
    auto* a = reinterpret_cast<PyArrayObject*>(o);
    if (PyArray_TYPE(a) != type)
        fail(PyExc_TypeError, "%s has dtype %S, expected %S", name, PyArray_DESCR(a),
             own(reinterpret_cast<PyObject*>(PyArray_DescrFromType(type))).get());
    if (static_cast<std::size_t>(PyArray_NDIM(a)) != shape.size() ||
        !std::equal(shape.begin(), shape.end(), PyArray_DIMS(a)))
        fail(PyExc_ValueError, "%s has shape %S, expected %S", name,
             own(PyObject_GetAttrString(o, "shape")).get(), tuple(shape).get());
    if (!PyArray_ISALIGNED(a) || !PyArray_ISNOTSWAPPED(a))
        fail(PyExc_ValueError, "%s must be aligned and in native byte order", name);
    if (write && !PyArray_ISWRITEABLE(a))
        fail(PyExc_ValueError, "%s is read-only", name);
    return a;
}

std::pair<const char*, const char*> memory_bounds(PyArrayObject* a) {
    const char *lo = PyArray_BYTES(a), *hi = lo + PyArray_ITEMSIZE(a);
    for (int i = 0; i < PyArray_NDIM(a); ++i) {
        const npy_intp span = (PyArray_DIM(a, i) - 1) * PyArray_STRIDE(a, i);
        (span < 0 ? lo : hi) += span;
    }
    return {lo, hi};
}

// Whether each element of side a lies at the start of its element or line of side b, so that the
// transform can run in place. An array that overlaps in another way is an error.
bool in_place(const transform& t, PyArrayObject* a, PyArrayObject* b) {
    if (PyArray_BYTES(a) == PyArray_BYTES(b)) {
        bool same = true;
        for (int i = 0; i < PyArray_NDIM(a); ++i) {
            const npy_intp sa = PyArray_STRIDE(a, i), sb = PyArray_STRIDE(b, i);
            if (t.real && i == t.axes.back())
                same &= PyArray_DIM(a, i) == 1 ||
                        (sa == PyArray_ITEMSIZE(a) && sb == PyArray_ITEMSIZE(b));
            else
                same &= PyArray_DIM(a, i) == 1 || sa == sb;
        }
        if (same)
            return true;
    }
    const auto ma = memory_bounds(a), mb = memory_bounds(b);
    if (ma.first < mb.second && mb.first < ma.second) {
        const auto np = own(PyImport_ImportModule("numpy"));
        const auto shares = own(PyObject_CallMethod(np.get(), "shares_memory", "OO", a, b));
        if (shares.get() == Py_True)
            fail(PyExc_ValueError, "x and out overlap but do not have the same layout");
    }
    return false;
}

// Locks a Python object. The GIL does this where there is one.
struct object_lock {
#if defined(Py_GIL_DISABLED)
    PyCriticalSection section;
    explicit object_lock(PyObject* o) { PyCriticalSection_Begin(&section, o); }
    ~object_lock() { PyCriticalSection_End(&section); }
#else
    explicit object_lock(PyObject*) {}
#endif
};

struct gil_release {
    PyThreadState* state = PyEval_SaveThread();
    ~gil_release() { PyEval_RestoreThread(state); }
};

// Below this many elements a transform is shorter than a few GIL switches, so it keeps the GIL.
constexpr npy_intp kReleaseGil = 1024;

// Transforms x into out, or into a new array. The lock of `guard` protects the route cache.
PyObject* execute(transform& t, PyObject* guard, PyObject* x, PyObject* out, bool forward,
                  long double fct, bool overwrite_x) {
    const bool c2r = t.real && !forward;
    auto* in = checked_array(x, "x", forward ? t.shape : t.spectrum,
                             forward ? t.type() : t.spectrum_type(), c2r && overwrite_x);
    const auto& out_shape = forward ? t.spectrum : t.shape;
    const int out_type = forward ? t.spectrum_type() : t.type();
    ref<PyArrayObject> result, spare;
    if (given(out)) {
        checked_array(out, "out", out_shape, out_type, true);
        result = own<PyArrayObject>(Py_NewRef(out));
    } else if (t.real) {
        result = own<PyArrayObject>(PyArray_EMPTY(
            static_cast<int>(out_shape.size()), out_shape.data(), out_type, PyArray_ISFORTRAN(in)));
    } else {
        result = own<PyArrayObject>(PyArray_NewLikeArray(in, NPY_KEEPORDER, nullptr, 0));
    }
    if (PyArray_SIZE(result.get()) == 0)
        return reinterpret_cast<PyObject*>(result.release());

    const bool shared = given(out) && in_place(t, c2r ? result.get() : in, c2r ? in : result.get());
    // The engine works inside the spectrum of these inverses.
    if (c2r && !shared && !overwrite_x && (t.axes.size() > 1 || t.prec == precision::ld)) {
        spare = own<PyArrayObject>(PyArray_NewCopy(in, NPY_KEEPORDER));
        in = spare.get();
    }
    PyArrayObject* const a = c2r ? result.get() : in;
    PyArrayObject* const b = c2r ? in : result.get();

    const auto run = [&] {
        const object_lock lock(guard);
        return t.find(PyArray_STRIDES(a), PyArray_STRIDES(b), t.real && shared);
    }();
    std::optional<gil_release> released;
    if (PyArray_SIZE(a) >= kReleaseGil)
        released.emplace();
    (*run)(PyArray_BYTES(a), PyArray_BYTES(b), forward, fct);
    return reinterpret_cast<PyObject*>(result.release());
}

// Binds the arguments of a vectorcall to `names`. The first `required` must be there, and the first
// `positional` can come without their name.
template<std::size_t N>
void bind(const char* function, const char* const (&names)[N], std::size_t required,
          std::size_t positional, PyObject* const* args, Py_ssize_t nargs, PyObject* keywords,
          PyObject* (&values)[N]) {
    if (static_cast<std::size_t>(nargs) > positional)
        fail(PyExc_TypeError, "%s() takes %zu positional arguments but %zd were given", function,
             positional, nargs);
    std::copy(args, args + nargs, values);
    const Py_ssize_t nkeywords = keywords ? PyTuple_GET_SIZE(keywords) : 0;
    for (Py_ssize_t k = 0; k < nkeywords; ++k) {
        PyObject* const key = PyTuple_GET_ITEM(keywords, k);
        std::size_t i = 0;
        while (i < N && PyUnicode_CompareWithASCIIString(key, names[i]) != 0)
            ++i;
        if (i == N)
            fail(PyExc_TypeError, "%s() got an unexpected keyword argument '%U'", function, key);
        if (values[i] != nullptr)
            fail(PyExc_TypeError, "%s() got multiple values for argument '%U'", function, key);
        values[i] = args[nargs + k];
    }
    for (std::size_t i = 0; i < required; ++i)
        if (values[i] == nullptr)
            fail(PyExc_TypeError, "%s() needs the argument '%s'", function, names[i]);
}

bool truth(PyObject* o) {
    const int v = o ? PyObject_IsTrue(o) : 0;
    if (v < 0)
        throw py_error{};
    return v != 0;
}

// ---- admiral.Plan ----

struct plan_object {
    PyObject_HEAD transform* t;
};

transform& plan_of(PyObject* self) {
    return *reinterpret_cast<plan_object*>(self)->t;
}

PyObject* plan_new(PyTypeObject* type, PyObject* args, PyObject* kwargs) {
    return guarded([&]() -> PyObject* {
        static const char* names[] = {"shape",  "dtype",       "axes", "nthreads",
                                      "effort", "pin_threads", nullptr};
        PyObject *shape = nullptr, *axes = nullptr, *nthreads = nullptr;
        PyArray_Descr* descr = nullptr;
        const char* effort = "estimate";
        int pin = 0;
        const int parsed = PyArg_ParseTupleAndKeywords(
            args, kwargs, "OO&|$OOsp:Plan", const_cast<char**>(names), &shape,
            PyArray_DescrConverter, &descr, &axes, &nthreads, &effort, &pin);
        const ref<PyArray_Descr> held(descr);
        if (!parsed)
            throw py_error{};
        auto t = std::make_unique<transform>();
        t->shape = integers(shape);
        for (const npy_intp n : t->shape)
            if (n < 0)
                fail(PyExc_ValueError, "a shape has no negative extent");
        set_dtype(*t, descr);
        set_axes(*t, given(axes) ? integers(axes) : all_axes(t->shape.size()));
        t->opts.nthreads = thread_count(nthreads);
        t->opts.pin_threads = pin != 0;
        const std::string_view e = effort;
        if (e == "measure")
            t->opts.eff = admiral::effort::measure;
        else if (e == "fast")
            t->opts.eff = admiral::effort::fast;
        else if (e != "estimate")
            fail(PyExc_ValueError, "effort must be 'estimate', 'measure' or 'fast', not '%s'",
                 effort);
        auto self = own(type->tp_alloc(type, 0));
        reinterpret_cast<plan_object*>(self.get())->t = t.release();
        return self.release();
    });
}

void plan_dealloc(PyObject* self) {
    PyTypeObject* const type = Py_TYPE(self);
    delete reinterpret_cast<plan_object*>(self)->t;
    type->tp_free(self);
    Py_DECREF(type);
}

PyObject* plan_execute(PyObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* keywords,
                       bool forward) {
    return guarded([&] {
        static constexpr const char* names[] = {"x", "out", "fct", "overwrite_x"};
        PyObject* v[4] = {};
        transform& t = plan_of(self);
        bind(forward ? "forward" : "inverse", names, 1, 3, args, nargs, keywords, v);
        if (forward && v[3] != nullptr)
            fail(PyExc_TypeError, "forward() never overwrites x, so it has no overwrite_x");
        long double fct = forward ? 1 : t.inv_points;
        if (given(v[2]) && PyArray_IsScalar(v[2], LongDouble)) {
            PyArray_ScalarAsCtype(v[2], &fct);
        } else if (given(v[2])) {
            fct = PyFloat_AsDouble(v[2]);
            if (fct == -1 && PyErr_Occurred())
                throw py_error{};
        }
        return execute(t, self, v[0], v[1], forward, fct, truth(v[3]));
    });
}

PyObject* plan_forward(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    return plan_execute(self, args, n, keywords, true);
}
PyObject* plan_inverse(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    return plan_execute(self, args, n, keywords, false);
}

template<std::vector<npy_intp> transform::* field>
PyObject* get_tuple(PyObject* self, void*) {
    return guarded([&] { return tuple(plan_of(self).*field).release(); });
}
template<int (transform::*type)() const>
PyObject* get_dtype(PyObject* self, void*) {
    return reinterpret_cast<PyObject*>(PyArray_DescrFromType((plan_of(self).*type)()));
}

PyGetSetDef plan_fields[] = {
    {"shape", get_tuple<&transform::shape>, nullptr, "Shape of the array before forward.", nullptr},
    {"dtype", get_dtype<&transform::type>, nullptr, "dtype of the array before forward.", nullptr},
    {"axes", get_tuple<&transform::axes>, nullptr, "The transformed axes.", nullptr},
    {"spectrum_shape", get_tuple<&transform::spectrum>, nullptr,
     "Shape of the array after forward.", nullptr},
    {"spectrum_dtype", get_dtype<&transform::spectrum_type>, nullptr,
     "dtype of the array after forward.", nullptr},
    {}};

template<typename F>
PyCFunction method(F* f) {
    return reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(f));
}

PyMethodDef plan_methods[] = {
    {"forward", method(plan_forward), METH_FASTCALL | METH_KEYWORDS,
     "forward($self, /, x, out=None, fct=None)\n--\n\n"
     "Forward transform of x into out, multiplied by fct (default 1). Returns out.\n\n"
     "Without out, the result is a new array. With out=x, the transform runs in place."},
    {"inverse", method(plan_inverse), METH_FASTCALL | METH_KEYWORDS,
     "inverse($self, /, x, out=None, fct=None, *, overwrite_x=False)\n--\n\n"
     "Inverse transform of x into out, multiplied by fct. Returns out.\n\n"
     "The default fct is 1 / (number of points), so inverse(forward(x)) gives x.\n"
     "A real plan of two axes or more works inside x. It works on a copy of x unless\n"
     "overwrite_x is true."},
    {}};

PyType_Slot plan_slots[] = {
    {Py_tp_new, reinterpret_cast<void*>(plan_new)},
    {Py_tp_dealloc, reinterpret_cast<void*>(plan_dealloc)},
    {Py_tp_methods, plan_methods},
    {Py_tp_getset, plan_fields},
    {Py_tp_doc,
     const_cast<char*>(
         "Plan(shape, dtype, *, axes=None, nthreads=0, effort='estimate', "
         "pin_threads=False)\n--\n\n"
         "A reusable transform. shape and dtype describe the array before forward.\n\n"
         "A complex dtype gives a complex transform. A real dtype gives a real transform, and its\n"
         "spectrum has n // 2 + 1 points on the last of the axes. The default is all axes.\n"
         "nthreads=0 selects the threads from the size, 1 runs serially.\n"
         "effort is 'estimate', 'measure' or 'fast'.\n\n"
         "A plan accepts arrays of any strides and can run in several threads at the same time.")},
    {0, nullptr}};

PyType_Spec plan_spec = {"admiral.Plan", sizeof(plan_object), 0,
                         Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE, plan_slots};

// ---- The numpy.fft functions ----

enum class kind { c2c_forward, c2c_inverse, r2c, c2r };

// The tables of a plan can take twice the memory of its array, and a new plan costs a larger
// transform 10% to 30%.
constexpr npy_intp kStoredBytes = npy_intp{1} << 25;

// The state of the module object.
struct module_state {
    std::array<std::unique_ptr<transform>, 4> plans; // of one-off calls, the newest last
    int running = 0;                                 // the one-off calls that can have threads
};

module_state& state_of(PyObject* module) {
    return **static_cast<module_state**>(PyModule_GetState(module));
}

// The plan of a one-off call for the transform `t`. The call takes it out of the module, so no
// other call runs it at the same time.
class one_off_plan {
public:
    one_off_plan(PyObject* module, transform&& t, PyArrayObject* x)
        : module_(module),
          threads_(PyArray_SIZE(x) >= static_cast<npy_intp>(admiral::detail::kThreadMinElems)) {
        const object_lock lock(module);
        module_state& state = state_of(module);
        // Next to another call, a new plan with nthreads=0 takes fewer threads than a stored one.
        const bool alone = state.running == 0;
        store_ = PyArray_NBYTES(x) <= kStoredBytes && (alone || !threads_ || t.opts.nthreads != 0);
        const auto it = std::find_if(state.plans.begin(), state.plans.end(), [&](const auto& p) {
            return p && p->shape == t.shape && p->axes == t.axes && p->real == t.real &&
                   p->prec == t.prec && p->opts.nthreads == t.opts.nthreads;
        });
        if (store_ && it != state.plans.end()) {
            plan_ = std::move(*it);
            std::rotate(state.plans.begin(), it, it + 1);
        } else {
            plan_ = std::make_unique<transform>(std::move(t));
        }
        state.running += threads_;
    }
    one_off_plan(const one_off_plan&) = delete;
    one_off_plan& operator=(const one_off_plan&) = delete;
    ~one_off_plan() {
        if (threads_) // else its workers spin for 1 ms and slow the next work of the caller
            admiral::detail::rest_pools_of_caller();
        const object_lock lock(module_);
        module_state& state = state_of(module_);
        state.running -= threads_;
        if (store_) {
            std::rotate(state.plans.begin(), state.plans.begin() + 1, state.plans.end());
            std::swap(state.plans.back(), plan_); // the oldest ends its threads after the lock
        }
    }

    [[nodiscard]] transform& operator*() const { return *plan_; }

private:
    PyObject* module_;
    bool threads_, store_;
    std::unique_ptr<transform> plan_;
};

template<kind K, bool many>
PyObject* one_shot(PyObject* module, PyObject* const* args, Py_ssize_t nargs, PyObject* keywords) {
    return guarded([&] {
        static constexpr bool forward = K == kind::c2c_forward || K == kind::r2c;
        static constexpr const char* function = K == kind::c2c_forward   ? (many ? "fftn" : "fft")
                                                : K == kind::c2c_inverse ? (many ? "ifftn" : "ifft")
                                                : K == kind::r2c         ? (many ? "rfftn" : "rfft")
                                                                 : (many ? "irfftn" : "irfft");
        static constexpr const char* names[] = {
            "x", many ? "axes" : "axis", "out", "norm", "nthreads", "n", "overwrite_x"};
        PyObject* v[7] = {};
        bind(function, names, 1, 1, args, nargs, keywords, v);
        if (K != kind::c2r && (v[5] || v[6]))
            fail(PyExc_TypeError, "only irfft() and irfftn() have the argument '%s'",
                 names[v[5] ? 5 : 6]);
        if (!PyArray_Check(v[0]))
            fail(PyExc_TypeError, "x must be a numpy.ndarray, not %s: numpy.asarray makes one",
                 Py_TYPE(v[0])->tp_name);
        auto* x = reinterpret_cast<PyArrayObject*>(v[0]);

        transform t;
        set_dtype(t, PyArray_DESCR(x));
        if (t.real != (K == kind::r2c))
            fail(PyExc_TypeError, "%s() needs a %s array, not %S", function,
                 K == kind::r2c ? "real" : "complex", PyArray_DESCR(x));
        t.real = K == kind::r2c || K == kind::c2r;
        t.shape.assign(PyArray_DIMS(x), PyArray_DIMS(x) + PyArray_NDIM(x));
        auto axes = given(v[1]) ? integers(v[1])
                    : many      ? all_axes(t.shape.size())
                                : std::vector<npy_intp>{-1};
        if (!many && axes.size() != 1)
            fail(PyExc_TypeError, "axis must be one integer");
        if (K == kind::c2r && !axes.empty()) {
            const auto nd = static_cast<npy_intp>(t.shape.size());
            const npy_intp last = axes.back() + (axes.back() < 0 ? nd : 0);
            if (last >= 0 && last < nd) {
                npy_intp& n = t.shape[static_cast<std::size_t>(last)];
                const npy_intp points = n;
                n = 2 * (points - 1);
                if (given(v[5])) {
                    n = PyLong_AsSsize_t(v[5]);
                    if (n == -1 && PyErr_Occurred())
                        throw py_error{};
                    if (n < 1 || n / 2 + 1 != points)
                        fail(PyExc_ValueError, "n=%zd does not fit an axis of %zd points", n,
                             points);
                }
            }
        }
        set_axes(t, std::move(axes));
        t.opts.nthreads = thread_count(v[4]);
        t.opts.eff = admiral::effort::fast;

        long double fct = forward ? 1 : t.inv_points;
        if (given(v[3])) {
            const auto is = [&](const char* s) {
                return PyUnicode_Check(v[3]) && PyUnicode_CompareWithASCIIString(v[3], s) == 0;
            };
            if (is("ortho"))
                fct = std::sqrt(t.inv_points);
            else if (is("forward"))
                fct = forward ? t.inv_points : 1;
            else if (!is("backward"))
                fail(PyExc_ValueError, "norm must be 'backward', 'ortho' or 'forward', not %R",
                     v[3]);
        }
        const one_off_plan plan(module, std::move(t), x);
        return execute(*plan, v[0], v[0], v[2], forward, fct, truth(v[6]));
    });
}

#define ADM_FFT_DOC(name, axis, more, text)                                                        \
    name "(x, *, " axis ", out=None, norm=None, nthreads=0" more ")\n--\n\n" text                  \
         "\n\nThe result goes to out, or to a new array. norm is as in numpy.fft.\n"               \
         "The module keeps the last four plans. An admiral.Plan is faster still."
#define ADM_C2R_DOC                                                                                \
    "\n\nn is the real length of the last axis, 2 * (points - 1) by default. A transform of two\n" \
    "axes or more works on a copy of x unless overwrite_x is true."

PyMethodDef functions[] = {
    {"fft", method(one_shot<kind::c2c_forward, false>), METH_FASTCALL | METH_KEYWORDS,
     ADM_FFT_DOC("fft", "axis=-1", "", "Complex forward transform of one axis.")},
    {"ifft", method(one_shot<kind::c2c_inverse, false>), METH_FASTCALL | METH_KEYWORDS,
     ADM_FFT_DOC("ifft", "axis=-1", "", "Complex inverse transform of one axis.")},
    {"rfft", method(one_shot<kind::r2c, false>), METH_FASTCALL | METH_KEYWORDS,
     ADM_FFT_DOC("rfft", "axis=-1", "", "Forward transform of one axis of a real array.")},
    {"irfft", method(one_shot<kind::c2r, false>), METH_FASTCALL | METH_KEYWORDS,
     ADM_FFT_DOC("irfft", "axis=-1", ", n=None, overwrite_x=False",
                 "Inverse of rfft, with a real result." ADM_C2R_DOC)},
    {"fftn", method(one_shot<kind::c2c_forward, true>), METH_FASTCALL | METH_KEYWORDS,
     ADM_FFT_DOC("fftn", "axes=None", "",
                 "Complex forward transform of the axes, or of all axes.")},
    {"ifftn", method(one_shot<kind::c2c_inverse, true>), METH_FASTCALL | METH_KEYWORDS,
     ADM_FFT_DOC("ifftn", "axes=None", "",
                 "Complex inverse transform of the axes, or of all axes.")},
    {"rfftn", method(one_shot<kind::r2c, true>), METH_FASTCALL | METH_KEYWORDS,
     ADM_FFT_DOC("rfftn", "axes=None", "",
                 "Forward transform of the axes, or of all axes, of a real array.")},
    {"irfftn", method(one_shot<kind::c2r, true>), METH_FASTCALL | METH_KEYWORDS,
     ADM_FFT_DOC("irfftn", "axes=None", ", n=None, overwrite_x=False",
                 "Inverse of rfftn, with a real result." ADM_C2R_DOC)},
    {}};

void module_free(void* m) {
    delete *static_cast<module_state**>(PyModule_GetState(static_cast<PyObject*>(m)));
}

int module_exec(PyObject* m) {
    if (PyArray_ImportNumPyAPI() < 0)
        return -1;
    auto* const state = new (std::nothrow) module_state;
    if (state == nullptr) {
        PyErr_NoMemory();
        return -1;
    }
    *static_cast<module_state**>(PyModule_GetState(m)) = state;
    PyObject* const type = PyType_FromModuleAndSpec(m, &plan_spec, nullptr);
    const int status = PyModule_AddObjectRef(m, "Plan", type);
    Py_XDECREF(type);
    return status;
}

PyModuleDef_Slot module_slots[] = {
    {Py_mod_exec, reinterpret_cast<void*>(module_exec)},
#if PY_VERSION_HEX >= 0x030C0000
    {Py_mod_multiple_interpreters, Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED},
#endif
#if PY_VERSION_HEX >= 0x030D0000
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, nullptr}};

PyModuleDef module_def = {PyModuleDef_HEAD_INIT,
                          "admiral",
                          "Fast Fourier transforms in the memory of numpy arrays.",
                          sizeof(module_state*),
                          functions,
                          module_slots,
                          nullptr,
                          nullptr,
                          module_free};

} // namespace

PyMODINIT_FUNC PyInit_admiral() {
    return PyModuleDef_Init(&module_def);
}
