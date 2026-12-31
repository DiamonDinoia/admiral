// The Python module `admiral`, on the CPython and numpy C APIs directly to keep the cost of a call
// low. The engine reads and writes the memory of the numpy arrays.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_1_22_API_VERSION
#include <numpy/arrayobject.h>

#include <admiral/admiral.hpp>
#include <admiral/detail/scratch.hpp>
#include <admiral/detail/thread_pool.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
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

std::size_t u(npy_intp n) {
    return static_cast<std::size_t>(n);
}

// The engine takes strides as positive whole numbers of elements.
bool whole(npy_intp stride, npy_intp elem) {
    return stride > 0 && stride % elem == 0;
}

// Longest stride first, no batch extent of 1, and adjacent batch dimensions joined.
dims simplify(dims ds) {
    std::stable_sort(ds.begin(), ds.end(),
                     [](const dim& l, const dim& r) { return std::abs(l.b) > std::abs(r.b); });
    dims out;
    for (const dim& d : ds) {
        if (d.n == 1 && !d.fft)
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
        using std::swap;
        swap(src_line, src_elem);
        swap(dst_line, dst_elem);
        swap(m, n);
    }
    for (npy_intp i = 0; i < m; ++i)
        for (npy_intp j = 0; j < n; ++j)
            *reinterpret_cast<E*>(dst + i * dst_line + j * dst_elem) =
                *reinterpret_cast<const E*>(src + i * src_line + j * src_elem);
}

// A DCT or DST of type 1 to 4. `ortho` scales the first or last points of a line, so that the
// matrix of the transform is orthogonal.
struct trigonometric {
    bool sine = false, ortho = false;
    int type = 0; // 0: a Fourier transform

    bool operator==(const trigonometric& o) const {
        return sine == o.sine && ortho == o.ortho && type == o.type;
    }
    // The period of the signal that a line of n points stands for.
    [[nodiscard]] npy_intp period(npy_intp n) const {
        return 2 * (type != 1 ? n : sine ? n + 1 : n - 1);
    }
    // The factors for the ends of a line before and after the transform.
    [[nodiscard]] std::pair<double, double> ends(bool forward) const {
        // The inverse of type 2 is type 3.
        const int t = forward || type % 3 == 1 ? type : 5 - type;
        if (!ortho || t == 4 || (sine && t == 1))
            return {1.0, 1.0};
        return {t != 2 ? std::sqrt(2.0) : 1.0, t != 3 ? std::sqrt(0.5) : 1.0};
    }
    // Scales the ends of m lines of n points.
    template<typename T>
    void scale_ends(T* x, npy_intp line, npy_intp elem, npy_intp m, npy_intp n, double by) const {
        if (by == 1.0)
            return;
        for (npy_intp i = 0; i < m; ++i, x += line) {
            if (!sine)
                x[0] *= static_cast<T>(by);
            if (sine || type == 1)
                x[(n - 1) * elem] *= static_cast<T>(by);
        }
    }
};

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

    passes(dims ds, const trigonometric& kind, const admiral::options& opts)
        : opts_(opts), real_(false) {
        set_width(ds, -1);
        ds = simplify(std::move(ds));
        for (std::size_t i = ds.size(); i-- > 0;) {
            if (!ds[i].fft)
                continue;
            dims others = ds;
            others.erase(others.begin() + static_cast<std::ptrdiff_t>(i));
            add_trigonometric(std::move(others), ds[i], kind);
            for (dim& d : ds)
                d.a = d.b;
        }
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
        const auto n = static_cast<npy_intp>(shape.back());
        npy_intp na = n * rs, nc = (n / 2 + 1) * cs;
        for (std::size_t i = 0; i + 1 < shape.size(); ++i) {
            na *= static_cast<npy_intp>(shape[i]);
            nc *= static_cast<npy_intp>(shape[i]);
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
        // Each line starts on a cache line. An odd number of cache lines keeps the same element of
        // all lines out of one cache set.
        const auto dist = [](npy_intp n, npy_intp elem) {
            return ((n * elem + kCacheLine - 1) / kCacheLine | 1) * kCacheLine / elem;
        };
        const npy_intp nc = t.n / 2 + 1, da = dist(t.n, rs), db = dist(nc, cs);
        const dim v = take_batch(others, [](const dim&) { return true; });
        const bool across = std::abs(v.b) < std::abs(t.b);
        const npy_intp most = std::max(kBlockBytes / (db * cs), kCacheLine / rs);
        add_pass(std::move(others), v, most, [&](npy_intp m, const admiral::options& opts) {
            auto p = std::make_shared<admiral::plan_r2c<T>>(u(t.n), u(m), u(da), u(db), opts);
            return [=](char* a, char* b, bool forward, T fct) {
                const auto real = admiral::detail::make_aligned_buffer<T>(u(m * da));
                const auto spec = admiral::detail::make_aligned_buffer<C>(u(m * db));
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

    // The engine transforms the middle axis of a contiguous array directly. For another layout, it
    // works in place on blocks of contiguous lines, in b or in a buffer.
    void add_trigonometric(dims others, const dim& t, const trigonometric& kind) {
        using admiral::r2r_kind;
        static constexpr r2r_kind kinds[2][4] = {
            {r2r_kind::dct1, r2r_kind::dct2, r2r_kind::dct3, r2r_kind::dct4},
            {r2r_kind::dst1, r2r_kind::dst2, r2r_kind::dst3, r2r_kind::dst4}};
        const r2r_kind id = kinds[kind.sine][kind.type - 1];
        const dim cols = take_batch(others, [&](const dim& d) {
            return d.a == rs && d.b == rs && t.a == d.n * rs && t.b == d.n * rs;
        });
        if (cols.n > 1) {
            const npy_intp plane = t.n * t.b;
            const dim rows =
                take_batch(others, [&](const dim& d) { return d.a == plane && d.b == plane; });
            add_pass(std::move(others), kOneLine, 1, [&](npy_intp, const admiral::options& opts) {
                auto p =
                    std::make_shared<admiral::plan_r2r<T>>(u(t.n), id, u(rows.n), opts, u(cols.n));
                return [=](char* a, char* b, bool forward, T fct) {
                    const auto [before, after] = kind.ends(forward);
                    if (before != 1.0 && a != b) {
                        std::memcpy(b, a, u(rows.n * plane));
                        a = b;
                    }
                    const auto scale = [&](double by) {
                        for (npy_intp i = 0; i < rows.n; ++i)
                            kind.scale_ends(r(b + i * plane), 1, cols.n, cols.n, t.n, by);
                    };
                    scale(before);
                    forward ? p->forward(r(a), r(b), fct) : p->inverse(r(a), r(b), fct);
                    scale(after);
                };
            });
            return;
        }
        const npy_intp nb = t.n * rs;
        const dim v = take_batch(others, [](const dim&) { return true; });
        const bool in_b = (t.n == 1 || t.b == rs) && (v.n == 1 || v.b == nb);
        const bool across = std::abs(v.b) < std::abs(t.b);
        const npy_intp most = std::max(kBlockBytes / nb, kCacheLine / rs);
        add_pass(std::move(others), v, most, [&](npy_intp m, const admiral::options& opts) {
            auto p = std::make_shared<admiral::plan_r2r<T>>(u(t.n), id, u(m), opts);
            return [=](char* a, char* b, bool forward, T fct) {
                const auto buffer =
                    in_b ? nullptr : admiral::detail::make_aligned_buffer<T>(u(m * t.n));
                T* const lines = in_b ? r(b) : buffer.get();
                char* const l = reinterpret_cast<char*>(lines);
                const auto [before, after] = kind.ends(forward);
                if (l != a)
                    copy_lines<T>(a, v.a, t.a, l, nb, rs, m, t.n, across);
                kind.scale_ends(lines, t.n, 1, m, t.n, before);
                forward ? p->forward(lines, lines, fct) : p->inverse(lines, lines, fct);
                kind.scale_ends(lines, t.n, 1, m, t.n, after);
                if (l != b)
                    copy_lines<T>(l, nb, rs, b, v.b, t.b, m, t.n, across);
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

// Does what the engine does once per process under a lock: it reads the caches and the cores, and
// its allocator installs the fork handlers. A plan calls this before it releases the GIL: a fork by
// another thread would copy a closed lock to the child.
void read_machine(const admiral::options& opts) {
    (void)admiral::detail::make_aligned_buffer<char>(1);
    (void)admiral::detail::cpu_cache();
    if (opts.nthreads == 1)
        return;
    (void)admiral::detail::resolve_nthreads(0);
    (void)admiral::detail::cores_per_socket();
    (void)admiral::detail::host_cores_per_socket();
    (void)admiral::detail::pool_pin_cpus();
}

// `passes` of any precision.
using passes_run = std::function<void(char* a, char* b, bool forward, long double fct)>;

template<typename T>
passes_run make_run(dims ds, int halved, bool shared, const trigonometric& trig,
                    const admiral::options& opts) {
    std::shared_ptr<const passes<T>> p;
    if (trig.type == 0)
        p = std::make_shared<const passes<T>>(std::move(ds), halved, shared, opts);
    else if constexpr (!std::is_same_v<T, long double>)
        p = std::make_shared<const passes<T>>(std::move(ds), trig, opts);
    return [p](char* a, char* b, bool forward, long double fct) {
        p->run(a, b, forward, static_cast<T>(fct));
    };
}

// This process, or 1 on Windows, which has no fork.
int process_id() {
#if defined(_WIN32)
    return 1;
#else
    return getpid();
#endif
}

struct route {
    passes_run run;
    int pid; // the process that made the route, 0 for a small route, which has no threads
    // The directions that have run. The first run builds the engine plans under a lock.
    mutable std::atomic<bool> built[2]{};

    // A forked child has no pool threads, so it must not run or destroy a route of its parent.
    [[nodiscard]] bool usable() const { return pid == 0 || pid == process_id(); }

    // A child can use a small route, so no fork may happen in the first run of one.
    [[nodiscard]] bool keeps_gil(bool forward) const { return pid == 0 && !built[forward]; }

    void operator()(char* a, char* b, bool forward, long double fct) const {
        run(a, b, forward, fct);
        built[forward] = true;
    }
};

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
    bool real = false; // the spectrum is complex and has one half of the last axis
    trigonometric trig;
    precision prec = precision::d;
    admiral::options opts;
    long double inv_points = 1;

    [[nodiscard]] int spectrum_type() const {
        return trig.type != 0 ? kTypes[int(prec)].real : kTypes[int(prec)].complex;
    }
    [[nodiscard]] int type() const { return real ? kTypes[int(prec)].real : spectrum_type(); }

    [[nodiscard]] npy_intp bytes() const { // of the spectrum
        npy_intp n = prec == precision::f ? 4 : prec == precision::d ? 8 : sizeof(long double);
        if (trig.type == 0)
            n *= 2;
        for (const npy_intp m : spectrum)
            n *= m;
        return n;
    }

    // The route for the byte strides of both sides. The last two layouts stay in the cache.
    std::shared_ptr<const route> find(const npy_intp* a, const npy_intp* b, bool shared) {
        const std::size_t nd = shape.size();
        const auto hit = [&](const entry& e) {
            return e.run && e.shared == shared && e.run->usable() &&
                   std::equal(a, a + nd, e.strides.begin()) &&
                   std::equal(b, b + nd, e.strides.begin() + static_cast<std::ptrdiff_t>(nd));
        };
        if (hit(cache_[0]))
            return cache_[0].run;
        if (!hit(cache_[1])) {
            entry e{{a, a + nd}, shared, nullptr};
            e.strides.insert(e.strides.end(), b, b + nd);
            dims ds(nd);
            for (std::size_t i = 0; i < nd; ++i)
                ds[i] = {shape[i], a[i], b[i], false};
            for (const npy_intp ax : axes)
                ds[u(ax)].fft = shape[u(ax)] != 1 || trig.type != 0; // a DFT of one point: a copy
            const bool small =
                static_cast<std::size_t>(repeats(ds)) < admiral::detail::kThreadMinElems;
            const auto make = prec == precision::f   ? make_run<float>
                              : prec == precision::d ? make_run<double>
                                                     : make_run<long double>;
            read_machine(opts);
            e.run = std::shared_ptr<const route>(
                new route{make(std::move(ds), real ? int(axes.back()) : -1, shared, trig, opts),
                          small ? 0 : process_id()},
                [](const route* p) {
                    if (p->usable())
                        delete p;
                });
            cache_[1] = std::move(e);
        }
        using std::swap;
        swap(cache_[0], cache_[1]);
        return cache_[0].run;
    }

private:
    struct entry {
        std::vector<npy_intp> strides;
        bool shared = false;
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
        PyTuple_SetItem(t.get(), static_cast<Py_ssize_t>(i),
                        own(PyLong_FromSsize_t(v[i])).release());
    return t;
}

std::vector<npy_intp> integers(PyObject* o) {
    npy_intp v[NPY_MAXDIMS];
    const int n = PyArray_IntpFromSequence(o, v, NPY_MAXDIMS);
    if (n < 0)
        throw py_error{};
    if (n > NPY_MAXDIMS)
        fail(PyExc_ValueError, "%d integers are more than the %d axes of an array", n, NPY_MAXDIMS);
    return {v, v + n};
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

// Sets the axes, counted from the first dimension.
void set_axes(transform& t, std::vector<npy_intp> axes) {
    const auto nd = static_cast<npy_intp>(t.shape.size());
    std::vector<bool> used(t.shape.size());
    if (axes.empty() && t.real)
        fail(PyExc_ValueError, "a real transform needs one axis or more");
    for (npy_intp& ax : axes) {
        if (ax < -nd || ax >= nd)
            fail(PyExc_ValueError, "axis %zd is out of range for %zd dimensions", ax, nd);
        if (ax < 0)
            ax += nd;
        if (used[u(ax)])
            fail(PyExc_ValueError, "axis %zd occurs twice", ax);
        used[u(ax)] = true;
    }
    t.axes = std::move(axes);
}

// Sets the values that follow from the shape and the axes.
void set_points(transform& t) {
    for (const npy_intp ax : t.axes) {
        const npy_intp n = t.shape[u(ax)];
        if (n < 1)
            fail(PyExc_ValueError, "axis %zd has %zd points", ax, n);
        const npy_intp points = t.trig.type != 0 ? t.trig.period(n) : n;
        if (points == 0)
            fail(PyExc_ValueError, "a DCT of type 1 needs two points or more");
        t.inv_points /= static_cast<long double>(points);
    }
    t.spectrum = t.shape;
    if (t.real)
        t.spectrum[u(t.axes.back())] = t.shape[u(t.axes.back())] / 2 + 1;
}

std::vector<npy_intp> last_axes(std::size_t count) {
    std::vector<npy_intp> v(count);
    for (std::size_t i = 0; i < count; ++i)
        v[i] = static_cast<npy_intp>(i) - static_cast<npy_intp>(count);
    return v;
}

PyArrayObject* checked_array(PyObject* o, const char* name, const std::vector<npy_intp>& shape,
                             int type, bool write) {
    if (!PyArray_Check(o))
        fail(PyExc_TypeError, "%s must be a numpy.ndarray, not %S: numpy.asarray makes one", name,
             own(PyObject_GetAttrString(reinterpret_cast<PyObject*>(Py_TYPE(o)), "__name__")).get());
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

bool overlap(PyArrayObject* a, PyArrayObject* b) {
    const auto ma = memory_bounds(a), mb = memory_bounds(b);
    return ma.first < mb.second && mb.first < ma.second;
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
    if (overlap(a, b)) {
        const auto np = own(PyImport_ImportModule("numpy"));
        const auto shares = own(PyObject_CallMethod(np.get(), "shares_memory", "OO", a, b));
        if (shares.get() == Py_True)
            fail(PyExc_ValueError, "x and out overlap but do not have the same layout");
    }
    return false;
}

std::vector<npy_intp> extents(PyArrayObject* a) {
    return {PyArray_DIMS(a), PyArray_DIMS(a) + PyArray_NDIM(a)};
}

// A new C or Fortran contiguous array. Numpy starts the data at any multiple of 16 bytes. The data
// of a large array starts on a cache line here, because the engine passes over its columns are up
// to 1.3 times faster there.
ref<PyArrayObject> new_array(const std::vector<npy_intp>& shape, int type, bool fortran) {
    constexpr npy_intp line = 64, large = npy_intp{1} << 15;
    const int rank = static_cast<int>(shape.size());
    auto descr = own<PyArray_Descr>(reinterpret_cast<PyObject*>(PyArray_DescrFromType(type)));
    const npy_intp item = PyDataType_ELSIZE(descr.get()),
                   n = PyArray_OverflowMultiplyList(shape.data(), rank);
    // Numpy reports a size that is too large.
    if (n < large / item || n > (NPY_MAX_INTP - line) / item)
        return own<PyArrayObject>(PyArray_EMPTY(rank, shape.data(), type, fortran));
    const npy_intp bytes = n * item + line;
    auto memory = own<PyArrayObject>(PyArray_EMPTY(1, &bytes, NPY_BYTE, 0));
    char* const data = PyArray_BYTES(memory.get());
    const auto past = static_cast<npy_intp>(reinterpret_cast<std::uintptr_t>(data) % line);
    auto result = own<PyArrayObject>(PyArray_NewFromDescr(
        &PyArray_Type, descr.release(), rank, shape.data(), nullptr, data + (line - past) % line,
        fortran ? NPY_ARRAY_FARRAY : NPY_ARRAY_CARRAY, nullptr));
    if (PyArray_SetBaseObject(result.get(), reinterpret_cast<PyObject*>(memory.release())) < 0)
        throw py_error{};
    return result;
}

// A view of `a` that starts at the index `start` and has the shape `shape`.
ref<PyArrayObject> window(PyArrayObject* a, const std::vector<npy_intp>& start,
                          const std::vector<npy_intp>& shape) {
    char* data = PyArray_BYTES(a);
    for (std::size_t i = 0; i < start.size(); ++i)
        data += start[i] * PyArray_STRIDES(a)[i];
    PyArray_Descr* const descr = PyArray_DESCR(a);
    Py_INCREF(descr);
    auto view = own<PyArrayObject>(PyArray_NewFromDescr(
        &PyArray_Type, descr, PyArray_NDIM(a), shape.data(), PyArray_STRIDES(a), data,
        PyArray_FLAGS(a) & NPY_ARRAY_WRITEABLE, nullptr));
    if (PyArray_SetBaseObject(view.get(), Py_NewRef(reinterpret_cast<PyObject*>(a))) < 0)
        throw py_error{};
    return view;
}

// Copies x with a cast into the start of `to`, then sets the rest of `to` to zero.
void copy_and_pad(PyArrayObject* to, PyArrayObject* x) {
    std::vector<npy_intp> start(u(PyArray_NDIM(to))), shape = extents(to);
    const std::vector<npy_intp> n = extents(x);
    if (PyArray_CopyInto(window(to, start, n).get(), x) < 0)
        throw py_error{};
    const auto zero = own(PyLong_FromLong(0));
    for (std::size_t i = 0; i < n.size(); ++i) {
        start[i] = n[i];
        shape[i] -= n[i];
        if (shape[i] != 0 && PyArray_FillWithScalar(window(to, start, shape).get(), zero.get()) < 0)
            throw py_error{};
        start[i] = 0;
        shape[i] = n[i];
    }
}

// Conjugates the elements of `a` in place.
void conjugate(PyArrayObject* a) {
    own(PyArray_Conjugate(a, a));
}

struct mirror_dim {
    npy_intp points, stride, first;
    bool transformed;
};

// Sets the elements from `first` on, with the element at -k as the source of the one at k on a
// transformed axis. `sign` multiplies the imaginary parts.
template<typename T>
void mirror(const std::vector<mirror_dim>& ds, std::size_t i, char* to, const char* from, T sign) {
    const auto [n, stride, first, transformed] = ds[i];
    if (i + 1 < ds.size()) {
        for (npy_intp k = first; k < n; ++k)
            mirror(ds, i + 1, to + k * stride, from + (transformed && k != 0 ? n - k : k) * stride,
                   sign);
        return;
    }
    const auto line = [&, n = n, first = first, transformed = transformed](auto step) {
        const auto set = [&](npy_intp k, npy_intp source) {
            const auto* a = reinterpret_cast<const T*>(from + source * step);
            auto* b = reinterpret_cast<T*>(to + k * step);
            b[0] = a[0];
            b[1] = sign * a[1];
        };
        npy_intp k = first;
        if (!transformed)
            for (; k < n; ++k)
                set(k, k);
        else if (k == 0 && n > 0)
            set(k++, 0);
        for (; k < n; ++k)
            set(k, n - k);
    };
    constexpr auto element = static_cast<npy_intp>(2 * sizeof(T));
    if (stride == element)
        line(std::integral_constant<npy_intp, element>{});
    else
        line(stride);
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
    object_lock(const object_lock&) = delete;
    object_lock& operator=(const object_lock&) = delete;
};

struct gil_release {
    PyThreadState* state = PyEval_SaveThread();
    gil_release() = default;
    ~gil_release() { PyEval_RestoreThread(state); }
    gil_release(const gil_release&) = delete;
    gil_release& operator=(const gil_release&) = delete;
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
    } else if (t.real || PyArray_ISCONTIGUOUS(in) || PyArray_ISFORTRAN(in)) {
        result = new_array(out_shape, out_type, PyArray_ISFORTRAN(in));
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
    if (PyArray_SIZE(a) >= kReleaseGil && !run->keeps_gil(forward))
        released.emplace();
    (*run)(PyArray_BYTES(a), PyArray_BYTES(b), forward, fct);
    return reinterpret_cast<PyObject*>(result.release());
}

// Binds the arguments of a vectorcall to `names`. The first `required` must be there, and the first
// `positional` can come without their name.
template<std::size_t N>
void bind(const char* function, const char* const (&names)[N], std::size_t required,
          std::size_t positional, PyObject* const* args, Py_ssize_t nargs, PyObject* keywords,
          PyObject** values) {
    if (static_cast<std::size_t>(nargs) > positional)
        fail(PyExc_TypeError, "%s() takes %zu positional arguments but %zd were given", function,
             positional, nargs);
    std::copy(args, args + nargs, values);
    const Py_ssize_t nkeywords = keywords ? PyTuple_Size(keywords) : 0;
    for (Py_ssize_t k = 0; k < nkeywords; ++k) {
        PyObject* const key = PyTuple_GetItem(keywords, k);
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
        set_axes(*t, given(axes) ? integers(axes) : last_axes(t->shape.size()));
        set_points(*t);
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
        auto self = own(PyType_GenericAlloc(type, 0));
        reinterpret_cast<plan_object*>(self.get())->t = t.release();
        return self.release();
    });
}

void plan_dealloc(PyObject* self) {
    PyTypeObject* const type = Py_TYPE(self);
    delete reinterpret_cast<plan_object*>(self)->t;
    PyObject_Free(self);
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

// For pickle and copy: the arguments of the plan.
PyObject* plan_getnewargs(PyObject* self, PyObject*) {
    return guarded([&] {
        const transform& t = plan_of(self);
        const char* const effort = t.opts.eff == admiral::effort::measure ? "measure"
                                   : t.opts.eff == admiral::effort::fast  ? "fast"
                                                                          : "estimate";
        return own(Py_BuildValue("(NN){s:N,s:n,s:s,s:O}", tuple(t.shape).release(),
                                 PyArray_DescrFromType(t.type()), "axes", tuple(t.axes).release(),
                                 "nthreads", static_cast<Py_ssize_t>(t.opts.nthreads), "effort",
                                 effort, "pin_threads", t.opts.pin_threads ? Py_True : Py_False))
            .release();
    });
}

PyMethodDef plan_methods[] = {
    {"__getnewargs_ex__", plan_getnewargs, METH_NOARGS, nullptr},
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

enum class kind { fft, ifft, rfft, irfft, hfft, ihfft, dct, idct, dst, idst };
enum class dimensions { one, two, all };

// The precision that numpy.fft uses for a dtype.
precision precision_of(PyArray_Descr* descr) {
    switch (const int type = descr->type_num) {
        case NPY_HALF:
        case NPY_FLOAT:
        case NPY_CFLOAT:
            return precision::f;
        case NPY_LONGDOUBLE:
        case NPY_CLONGDOUBLE:
            return precision::ld;
        default:
            if (!PyTypeNum_ISBOOL(type) && !PyTypeNum_ISNUMBER(type))
                fail(PyExc_TypeError, "a transform needs numbers, not %S", descr);
            return precision::d;
    }
}

// The bytes of the arrays of all stored plans. The tables of a plan can take four times the memory
// of its array, and a new plan costs a larger transform 10% to 30%.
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
        store_ = t.bytes() <= kStoredBytes && (alone || !threads_ || t.opts.nthreads != 0);
        const auto it = std::find_if(state.plans.begin(), state.plans.end(), [&](const auto& p) {
            return p && p->shape == t.shape && p->axes == t.axes && p->real == t.real &&
                   p->trig == t.trig && p->prec == t.prec && p->opts.nthreads == t.opts.nthreads;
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
        std::unique_ptr<transform> old[4]; // these end their threads after the lock
        const object_lock lock(module_);
        module_state& state = state_of(module_);
        state.running -= threads_;
        if (!store_)
            return;
        std::rotate(state.plans.begin(), state.plans.begin() + 1, state.plans.end());
        using std::swap;
        swap(state.plans.back(), plan_);
        npy_intp bytes = 0;
        for (std::size_t i = state.plans.size(); i-- > 0;)
            if (state.plans[i] && (bytes += state.plans[i]->bytes()) > kStoredBytes)
                old[i] = std::move(state.plans[i]);
    }

    [[nodiscard]] transform& operator*() const { return *plan_; }

private:
    PyObject* module_;
    bool threads_, store_;
    std::unique_ptr<transform> plan_;
};

// The lengths and the axes of a call, from the arguments `n` or `s`, and `axis` or `axes`. The
// lengths are empty without the argument.
std::pair<std::vector<npy_intp>, std::vector<npy_intp>>
lengths_and_axes(dimensions d, PyObject* n, PyObject* axes, std::size_t nd) {
    std::vector<npy_intp> lengths, ax;
    if (given(n))
        lengths = integers(n);
    if (given(axes))
        ax = integers(axes);
    else
        ax = last_axes(d == dimensions::one   ? 1
                       : d == dimensions::two ? 2
                       : given(n)             ? lengths.size()
                                              : nd);
    if (d == dimensions::one && (ax.size() != 1 || lengths.size() > 1))
        fail(PyExc_TypeError, "%s must be one integer", ax.size() != 1 ? "axis" : "n");
    if (given(n) && lengths.size() != ax.size())
        fail(PyExc_ValueError, "s has %zu lengths for %zu axes", lengths.size(), ax.size());
    return {std::move(lengths), std::move(ax)};
}

// Makes the spectrum `a` of a real array complete. `t` set the first half of its last axis. For an
// inverse the spectrum is the conjugate.
void complete(PyArrayObject* a, PyArrayObject* half, const transform& t, bool inverse) {
    std::vector<mirror_dim> ds(t.shape.size());
    for (std::size_t i = 0; i < ds.size(); ++i)
        ds[i] = {t.shape[i], PyArray_STRIDE(a, int(i)), 0, false};
    for (const npy_intp ax : t.axes)
        ds[u(ax)].transformed = true;
    ds[u(t.axes.back())].first = t.spectrum[u(t.axes.back())];
    std::sort(ds.begin(), ds.end(), [](const mirror_dim& x, const mirror_dim& y) {
        return std::abs(x.stride) > std::abs(y.stride);
    });
    char* const data = PyArray_BYTES(a);
    {
        std::optional<gil_release> released;
        if (PyArray_SIZE(a) >= kReleaseGil)
            released.emplace();
        const int sign = inverse ? 1 : -1;
        if (t.prec == precision::f)
            mirror<float>(ds, 0, data, data, float(sign));
        else if (t.prec == precision::d)
            mirror<double>(ds, 0, data, data, sign);
        else
            mirror<long double>(ds, 0, data, data, sign);
    }
    if (inverse)
        conjugate(half);
}

// The type of a DCT or DST.
int trigonometric_type(PyObject* o, const char* function) {
    if (!given(o))
        return 2;
    const std::vector<npy_intp> type = integers(o);
    if (type.size() != 1 || type[0] < 1 || type[0] > 4)
        fail(PyExc_ValueError, "%s() has the types 1 to 4, not %R", function, o);
    return static_cast<int>(type[0]);
}

bool is_text(PyObject* o, const char* text) {
    return PyUnicode_Check(o) && PyUnicode_CompareWithASCIIString(o, text) == 0;
}

// The factor of a transform for the argument `norm`. `scaled` tells that the default has a factor.
long double norm_factor(PyObject* norm, long double inv_points, bool scaled) {
    if (!given(norm) || is_text(norm, "backward"))
        return scaled ? inv_points : 1;
    if (is_text(norm, "forward"))
        return scaled ? 1 : inv_points;
    if (!is_text(norm, "ortho"))
        fail(PyExc_ValueError, "norm must be 'backward', 'ortho' or 'forward', not %R", norm);
    return std::sqrt(inv_points);
}

// `out`, or a new array in the memory order of `like`.
ref<PyArrayObject> result_array(PyObject* out, PyArrayObject* like,
                                const std::vector<npy_intp>& shape, int type) {
    if (!given(out))
        return new_array(shape, type, PyArray_ISFORTRAN(like));
    checked_array(out, "out", shape, type, true);
    return own<PyArrayObject>(Py_NewRef(out));
}

PyObject* one_shot(kind k, dimensions d, PyObject* module, PyObject* const* args, Py_ssize_t nargs,
                   PyObject* keywords) {
    static constexpr const char* functions[][3] = {{"fft", "fft2", "fftn"},
                                                   {"ifft", "ifft2", "ifftn"},
                                                   {"rfft", "rfft2", "rfftn"},
                                                   {"irfft", "irfft2", "irfftn"},
                                                   {"hfft"},
                                                   {"ihfft"},
                                                   {"dct", nullptr, "dctn"},
                                                   {"idct", nullptr, "idctn"},
                                                   {"dst", nullptr, "dstn"},
                                                   {"idst", nullptr, "idstn"}};
    const char* const name = functions[int(k)][int(d)];
    const bool one = d == dimensions::one;
    const char *const length = one ? "n" : "s", *const axis = one ? "axis" : "axes";
    const bool complex = k == kind::fft || k == kind::ifft, trig = k >= kind::dct;
    // hfft(x) is irfft(conj(x)) without the scale, and ihfft(x) is conj(rfft(x)) with it.
    const bool to_real = k == kind::irfft || k == kind::hfft;
    const bool scaled = k == kind::ifft || k == kind::irfft || k == kind::ihfft ||
                        k == kind::idct || k == kind::idst;
    PyObject* v[8] = {}; // x, the length, the axis, norm, out, nthreads, overwrite_x, the type
    if (trig) {
        const char* const names[] = {"x",    "type", length,     axis,
                                     "norm", "out",  "nthreads", "overwrite_x"};
        bind(name, names, 1, 5, args, nargs, keywords, v);
        std::rotate(v + 1, v + 2, v + 8);
    } else {
        const char* const names[] = {"x", length, axis, "norm", "out", "nthreads", "overwrite_x"};
        bind(name, names, 1, 4, args, nargs, keywords, v);
    }
    const auto held = own<PyArrayObject>(PyArray_FROM_O(v[0]));
    PyArrayObject* x = held.get();
    PyObject* out = v[4];

    transform t;
    t.prec = precision_of(PyArray_DESCR(x));
    if (!complex && !to_real && PyArray_ISCOMPLEX(x))
        fail(PyExc_TypeError, "%s() needs a real array, not %S", name, PyArray_DESCR(x));
    if (trig && t.prec == precision::ld)
        fail(PyExc_TypeError, "%s() has no longdouble precision", name);
    if (trig)
        t.trig = {k == kind::dst || k == kind::idst, given(v[3]) && is_text(v[3], "ortho"),
                  trigonometric_type(v[7], name)};
    t.real = !complex && !trig;
    t.shape = extents(x);
    auto [lengths, axes] = lengths_and_axes(d, v[1], v[2], t.shape.size());
    set_axes(t, std::move(axes));
    if (to_real && lengths.empty()) {
        npy_intp& n = t.shape[u(t.axes.back())];
        n = 2 * (n - 1);
    }
    for (std::size_t i = 0; i < lengths.size(); ++i)
        if (one || lengths[i] != -1) // numpy: -1 keeps the length of x
            t.shape[u(t.axes[i])] = lengths[i];
    // A real x takes a real transform over a contiguous axis, and complete() then makes the other
    // half of the result. Of one axis, only an even length gains.
    const auto unit = std::find_if(t.axes.begin(), t.axes.end(), [&](npy_intp ax) {
        return PyArray_STRIDE(x, int(ax)) == PyArray_ITEMSIZE(x);
    });
    const bool halved =
        complex && !PyArray_ISCOMPLEX(x) && unit != t.axes.end() &&
        (t.axes.size() > 1 || t.shape[u(*unit)] % 2 == 0) &&
        (!given(out) || (PyArray_Check(out) && !overlap(x, reinterpret_cast<PyArrayObject*>(out))));
    if (halved) {
        t.real = true;
        std::iter_swap(unit, t.axes.end() - 1);
    }
    set_points(t);
    t.opts.nthreads = thread_count(v[5]);
    t.opts.eff = admiral::effort::fast;
    const long double fct = norm_factor(v[3], t.inv_points, scaled);

    // A longer axis of x is cut without a copy. Any other difference from the input of the engine
    // needs a copy: in the result, or in a temporary for a real transform.
    const bool forward = halved || k == kind::ihfft || (!scaled && !to_real);
    const std::vector<npy_intp> want = forward ? t.shape : t.spectrum;
    const int type = forward ? t.type() : t.spectrum_type();
    std::vector<npy_intp> cut = extents(x);
    for (std::size_t i = 0; i < cut.size(); ++i)
        cut[i] = std::min(cut[i], want[i]);
    ref<PyArrayObject> view, copy, full, half;
    if (cut != extents(x))
        x = (view = window(x, std::vector<npy_intp>(cut.size()), cut)).get();
    bool overwrite_x = truth(v[6]);
    if (k == kind::hfft || cut != want || PyArray_TYPE(x) != type || !PyArray_ISALIGNED(x) ||
        !PyArray_ISNOTSWAPPED(x)) {
        copy = result_array(t.real ? nullptr : out, x, want, type);
        copy_and_pad(copy.get(), x);
        if (k == kind::hfft)
            conjugate(copy.get());
        x = copy.get();
        if (!t.real)
            out = reinterpret_cast<PyObject*>(x);
        overwrite_x = true;
    }
    if (halved) {
        full = result_array(out, x, t.shape, t.spectrum_type());
        half = window(full.get(), std::vector<npy_intp>(t.shape.size()), t.spectrum);
        out = reinterpret_cast<PyObject*>(half.get());
    }
    const one_off_plan plan(module, std::move(t), x);
    auto result =
        own<PyArrayObject>(execute(*plan, reinterpret_cast<PyObject*>(x),
                                   reinterpret_cast<PyObject*>(x), out, forward, fct, overwrite_x));
    if (halved) {
        complete(full.get(), half.get(), *plan, k == kind::ifft);
        result = std::move(full);
    }
    if (k == kind::ihfft)
        conjugate(result.get());
    return reinterpret_cast<PyObject*>(result.release());
}

template<kind K, dimensions D>
PyObject* one_shot(PyObject* module, PyObject* const* args, Py_ssize_t nargs, PyObject* keywords) {
    return guarded([&] { return one_shot(K, D, module, args, nargs, keywords); });
}

// The smallest length from n on that has no prime factor above 11.
std::size_t next_smooth(std::size_t n) {
    std::size_t best = std::numeric_limits<std::size_t>::max();
    for (std::size_t a = 1; a < best; a *= 11)
        for (std::size_t b = a; b < best; b *= 7)
            for (std::size_t c = b; c < best; c *= 5)
                for (std::size_t d = c; d < best; d *= 3) {
                    std::size_t m = d;
                    while (m < n)
                        m *= 2;
                    best = std::min(best, m);
                }
    return best;
}

PyObject* next_fast_len(PyObject*, PyObject* const* args, Py_ssize_t nargs, PyObject* keywords) {
    return guarded([&] {
        static constexpr const char* names[] = {"target", "real"};
        PyObject* v[2] = {};
        bind("next_fast_len", names, 1, 2, args, nargs, keywords, v);
        const auto number = own(PyNumber_Index(v[0]));
        const Py_ssize_t n = PyLong_AsSsize_t(number.get());
        if (n == -1 && PyErr_Occurred())
            throw py_error{};
        if (n < 1 || n > Py_ssize_t{1} << 60) // the products of next_smooth stay in range
            fail(PyExc_ValueError, "next_fast_len() needs a target from 1 to 2^60, not %zd", n);
        // Whole vectors, and an even length for the half-length route of a real transform.
        // measured: Xeon w5-3435X, f64, 60 random lengths from 16 to 2^17, 2026-12-30, mean time
        // over that of the best length up to 1.15 times the target: complex 1.06 and real 1.05,
        // against 1.16 and 1.25 for the next smooth length.
        const std::size_t step = n >= 512 ? 32 : truth(v[1]) ? 2 : 1;
        return PyLong_FromSize_t(step * next_smooth((u(n) + step - 1) / step));
    });
}

#define ADM_FFT(name, K, D, arguments, text)                                                       \
    {name, method(one_shot<kind::K, dimensions::D>), METH_FASTCALL | METH_KEYWORDS,                \
     name "(x, " arguments ", norm=None, *, out=None, nthreads=0, overwrite_x=False)\n--\n\n" text \
          "\n\nThe arguments are as in numpy.fft. The result goes to out, or to a new array."}
#define ADM_TRIG(name, K, D, arguments, text)                                                      \
    {name, method(one_shot<kind::K, dimensions::D>), METH_FASTCALL | METH_KEYWORDS,                \
     name "(x, type=2, " arguments                                                                 \
          ", norm=None, *, out=None, nthreads=0, overwrite_x=False)\n--\n\n" text                  \
          "\n\nThe arguments are as in scipy.fft. The result goes to out, or to a new array."}
#define ADM_ONE "n=None, axis=-1"
#define ADM_TWO "s=None, axes=(-2, -1)"
#define ADM_ALL "s=None, axes=None"
#define ADM_WORKS_IN_X "\n\nA real inverse of two axes or more works in x if overwrite_x is true."

PyMethodDef functions[] = {
    ADM_FFT("fft", fft, one, ADM_ONE, "Complex forward transform of one axis."),
    ADM_FFT("ifft", ifft, one, ADM_ONE, "Complex inverse transform of one axis."),
    ADM_FFT("rfft", rfft, one, ADM_ONE, "Forward transform of one axis of a real array."),
    ADM_FFT("irfft", irfft, one, ADM_ONE, "Inverse of rfft, with a real result."),
    ADM_FFT("hfft", hfft, one, ADM_ONE,
            "Forward transform of one axis with Hermitian symmetry, with a real result."),
    ADM_FFT("ihfft", ihfft, one, ADM_ONE, "Inverse of hfft."),
    ADM_FFT("fft2", fft, two, ADM_TWO, "Complex forward transform of two axes."),
    ADM_FFT("ifft2", ifft, two, ADM_TWO, "Complex inverse transform of two axes."),
    ADM_FFT("rfft2", rfft, two, ADM_TWO, "Forward transform of two axes of a real array."),
    ADM_FFT("irfft2", irfft, two, ADM_TWO, "Inverse of rfft2, with a real result." ADM_WORKS_IN_X),
    ADM_FFT("fftn", fft, all, ADM_ALL, "Complex forward transform of the axes, or of all axes."),
    ADM_FFT("ifftn", ifft, all, ADM_ALL, "Complex inverse transform of the axes, or of all axes."),
    ADM_FFT("rfftn", rfft, all, ADM_ALL,
            "Forward transform of the axes, or of all axes, of a real array."),
    ADM_FFT("irfftn", irfft, all, ADM_ALL, "Inverse of rfftn, with a real result." ADM_WORKS_IN_X),
    ADM_TRIG("dct", dct, one, ADM_ONE, "Discrete cosine transform of type 1 to 4 of one axis."),
    ADM_TRIG("idct", idct, one, ADM_ONE, "Inverse of dct."),
    ADM_TRIG("dst", dst, one, ADM_ONE, "Discrete sine transform of type 1 to 4 of one axis."),
    ADM_TRIG("idst", idst, one, ADM_ONE, "Inverse of dst."),
    ADM_TRIG("dctn", dct, all, ADM_ALL,
             "Discrete cosine transform of type 1 to 4 of the axes, or of all axes."),
    ADM_TRIG("idctn", idct, all, ADM_ALL, "Inverse of dctn."),
    ADM_TRIG("dstn", dst, all, ADM_ALL,
             "Discrete sine transform of type 1 to 4 of the axes, or of all axes."),
    ADM_TRIG("idstn", idst, all, ADM_ALL, "Inverse of dstn."),
    {"next_fast_len", method(next_fast_len), METH_FASTCALL | METH_KEYWORDS,
     "next_fast_len(target, real=False)\n--\n\n"
     "The next length from target on that has a fast transform: it has no prime factor above 11,\n"
     "and from 512 on it is a multiple of 32."},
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
    return status < 0 ? status : PyModule_AddStringConstant(m, "__version__", ADM_PYTHON_VERSION);
}

PyModuleDef_Slot module_slots[] = {
    {Py_mod_exec, reinterpret_cast<void*>(module_exec)},
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_LIMITED_API)
    {Py_mod_multiple_interpreters, Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED},
#endif
#if PY_VERSION_HEX >= 0x030D0000 && !defined(Py_LIMITED_API)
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
