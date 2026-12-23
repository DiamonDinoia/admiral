#pragma once

// The engine half of the public API. Under ADM_DISPATCH this header carries one engine tier:
// the states derive from the abstract bases of api_tier.hpp and the tier entry builds the
// dispatch table. Without ADM_DISPATCH it carries the concrete states and the public
// API itself, so an OFF build keeps its codegen and exports.

#ifdef ADM_DISPATCH
#include "api_tier.hpp"
#else
#include "admiral/admiral.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#include "admiral/detail/cxx_compat.hpp"
#include "admiral/detail/dd_fft.hpp"
#include "admiral/detail/nd_plan.hpp"
#include "admiral/detail/scratch.hpp"
#include "admiral/detail/plan.hpp"
#include "admiral/detail/r2r.hpp"
#include "admiral/detail/real_fft.hpp"
#include "admiral/detail/scalar_fft.hpp"
#include "admiral/detail/thread_pool.hpp"

#include "admiral/detail/macros.hpp"

namespace admiral {

namespace detail {

template<typename T>
inline std::size_t split_batch_threads(std::size_t requested, std::size_t total,
                                       std::size_t lines, std::size_t len,
                                       std::unique_ptr<thread_pool>& pool, bool pin,
                                       bool price_build) {
    if (lines >= 2 && total >= kThreadMinElems) {
        const std::size_t nthreads =
            resolve_nthreads(requested, total, 1, double(lines) * line_work_cyc<T>(len), 1,
                             price_build ? sat_elems(total, sizeof(std::complex<T>)) : 0);
        if (nthreads > 1) pool = std::make_unique<thread_pool>(nthreads, pin);
        return 1;
    }
    return requested;
}

// One lazy plan half. The acquire load is the hot path. The factory runs under the mutex
// only while the slot is unset. The release store publishes the built state. A build that
// throws leaves the slot unset, and the next call retries it. The state lives on the heap:
// two inline halves made the plan object larger than glibc's tcache limit (1032 bytes), and
// numpy, which runs one half per plan, paid the slow malloc path on each call.
template<typename T>
class lazy_slot {
public:
    // The built state with no builder materialised. The hot path of lazy_dir() calls this:
    // the builder's capture frame costs stores on every call and only the first call needs it.
    [[nodiscard]] const T* try_get() const {
        return ready.load(std::memory_order_acquire) ? st.get() : nullptr;
    }

    template<typename F>
    const T& get(F&& build) const {
        if (!ready.load(std::memory_order_acquire)) ADM_UNLIKELY return build_once(build);
        return *st;
    }

private:
    // Out of line, so that the hot path of get() keeps no mutex frame.
    template<typename F>
    ADM_NOINLINE ADM_COLD const T& build_once(F& build) const {
        std::lock_guard<std::mutex> lock(mtx);
        if (!ready.load(std::memory_order_relaxed)) {
            st.reset(new T(build()));  // from the prvalue: no move, as make_unique makes
            ready.store(true, std::memory_order_release);
        }
        if (!st) throw internal_error("lazy state not built");
        return *st;
    }

    mutable std::unique_ptr<T> st;
    mutable std::atomic<bool> ready{false};
    mutable std::mutex mtx;
};

template<typename T>
struct plan_body {
    std::vector<std::size_t> shape;
    std::size_t total = 0;
    std::size_t nthreads;
    admiral::effort eff;
    bool pin_threads;

    // Both halves build on first use, not in the constructor: one numpy call runs one
    // direction, so an eager twin was half the small-N plan cost. The tables the deferred
    // build fills are the same values the eager one filled, so outputs stay bit-identical.
    const nd_runtime_plan<T>& lazy_dir(bool is_forward) const {
        const lazy_slot<nd_runtime_plan<T>>& sl = is_forward ? fwd : inv;
        // The hot path takes the built half with no builder materialised: the builder's
        // capture frame costs stores on every call and only the first call needs it.
        if (const nd_runtime_plan<T>* p = sl.try_get()) return *p;
        return sl.get([&] {
            // The other direction, if built, lends its scratch arena.
            const nd_runtime_plan<T>* twin = (is_forward ? inv : fwd).try_get();
            return nd_runtime_plan<T>(shape, is_forward, nthreads, eff, pin_threads, nullptr, true,
                                      twin ? twin->ws_arena() : nullptr);
        });
    }

    plan_body(span<const std::size_t> shape_, const admiral::options& opts)
        : shape(shape_.begin(), shape_.end()), nthreads(opts.nthreads), eff(opts.eff),
          pin_threads(opts.pin_threads) {
        // The size check the eager build raised lives here; allocation failure surfaces at
        // the first call that needs a half.
        const auto elems = extent_product(shape);
        if (!elems) ADM_UNLIKELY
            throw size_error("Plan size must be greater than 0");
        total = *elems;
    }

    [[nodiscard]] std::size_t size() const noexcept { return total; }
    void run(bool is_forward, std::complex<T>* data, T fct) const {
        lazy_dir(is_forward).execute(data, fct);
    }
    void run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst, T fct) const {
        lazy_dir(is_forward).execute(src, dst, fct);
    }

private:
    mutable lazy_slot<nd_runtime_plan<T>> fwd, inv;
};

template<typename T>
struct axis_body {
    std::vector<std::size_t> shape;
    std::vector<std::size_t> stride;
    std::vector<std::size_t> bd;
    std::size_t axis;
    bool forward;
    bool innermost;
    nd_axis_state<T> st;
    std::unique_ptr<thread_pool> pool;

    axis_body(span<const std::size_t> extents, std::size_t ax, bool fwd,
              const admiral::options& opts)
        : shape(extents.begin(), extents.end()), stride(extents.size()), axis(ax), forward(fwd),
          innermost(ax + 1 == extents.size()) {
        if (shape.empty() || axis >= shape.size()) ADM_UNLIKELY
            throw size_error("axis_plan: axis out of range");
        const auto total = extent_product(shape);
        if (!total) ADM_UNLIKELY
            throw size_error("axis_plan: extents must be > 0 and their product must fit");
        std::size_t s = 1;
        for (std::size_t di = 0; di < shape.size(); ++di) {
            const std::size_t d = shape.size() - 1 - di;
            stride[d] = s;
            s *= shape[d];
        }
        for (std::size_t d = 0; d < shape.size(); ++d)
            if (d != axis && (innermost || d + 1 != shape.size())) bd.push_back(d);
        st = make_nd_axis_state<T>(shape[axis], stride[axis], forward, innermost,
                                   split_batch_threads<T>(opts.nthreads, *total,
                                                          *total / shape[axis], shape[axis],
                                                          pool, opts.pin_threads,
                                                          opts.eff == admiral::effort::fast),
                                   opts.eff, opts.pin_threads);
    }

    void execute(std::complex<T>* data, span<const std::size_t> lo, span<const std::size_t> hi,
                 T fct) const;
};

template<typename T>
struct strides_body {
    std::size_t axis_threads;
    admiral::effort eff;
    bool pin_threads;
    std::size_t len, nbatch;
    std::size_t in_stride, in_dist, out_stride, out_dist;
    bool lanes = false;
    std::unique_ptr<thread_pool> pool;

    // Both axis states build on first use, not in the constructor (numpy runs one direction
    // per plan). ponytail: effort::measure could elect differing routes per direction; then
    // the pool stays at the forward width, a resize, not an error.
    const nd_axis_state<T>& lazy_dir(bool is_forward) const {
        const lazy_slot<nd_axis_state<T>>& sl = is_forward ? fwd : inv;
        if (const nd_axis_state<T>* p = sl.try_get()) return *p;
        return sl.get([&] {
            nd_axis_state<T> st = make_nd_axis_state<T>(len, in_stride, is_forward, false,
                                                        axis_threads, eff, pin_threads, nullptr,
                                                        in_stride != 1);
            // The lane route's chain table. st.dif stays false: no column route.
            if (lanes) {
                const dif_factor_plan r4 = build_radix4_plan(len);
                st.dtw = build_dif_twiddle_set<T>(len, &r4, false, nullptr, false, false);
            }
            return st;
        });
    }

    strides_body(std::size_t len_, std::size_t n, std::size_t istride, std::size_t idist,
                 std::size_t ostride, std::size_t odist, const admiral::options& opts)
        : axis_threads(0), eff(opts.eff), pin_threads(opts.pin_threads), len(len_), nbatch(n),
          in_stride(istride), in_dist(idist), out_stride(ostride), out_dist(odist) {
        if (istride == 0 || ostride == 0 || (n > 1 && (idist == 0 || odist == 0)))
            ADM_UNLIKELY
            throw size_error("strides_plan: strides must be nonzero");
        const std::size_t dims[2] = {len_, n};
        const auto total = extent_product(span<const std::size_t>(dims, 2));
        if (!total) ADM_UNLIKELY
            throw size_error("strides_plan: len and nbatch must be > 0 and their"
                             " product must fit");
        axis_threads =
            split_batch_threads<T>(opts.nthreads, *total, n, len_, pool, opts.pin_threads,
                                   opts.eff == admiral::effort::fast);
        lanes = istride == 1 && ostride != 1 && odist == 1 && lane_route_wanted<T>(len_, n);
        // The pool is immutable after this constructor (run() reads it unsynchronised), so
        // the slab width is decided here. Route election is direction-independent
        // (choose_line_route reads dif alone), so the check probes the dif flag the lazy
        // build would set instead of a built state.
        nd_axis_state<T> probe;
        probe.dif = axis_dif_wanted(len_, false, istride != 1);
        const bool need_slab = (len_ > 1 && istride != 1 && idist == 1 && odist != 1 &&
                                slab_route(probe));
        if (need_slab && pool && opts.nthreads == 0) {
            const std::size_t n1 =
                resolve_nthreads(0, *total, 2, double(n) * line_work_cyc<T>(len_), 1,
                                 opts.eff == admiral::effort::fast
                                     ? sat_elems(*total, sizeof(std::complex<T>))
                                     : 0);
            if (n1 > 1 && n1 != pool->size())
                pool = std::make_unique<thread_pool>(n1, opts.pin_threads);
        }
    }

    [[nodiscard]] bool slab_route(const nd_axis_state<T>& st) const {
        return choose_line_route<T>(st, len, in_stride, nbatch, pool_size(pool.get())) ==
               line_route::col_dif;
    }

private:
    mutable lazy_slot<nd_axis_state<T>> fwd, inv;

public:
    [[nodiscard]] std::size_t size() const noexcept { return len * nbatch; }

    void run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst, T fct) const {
        const nd_axis_state<T>& st = lazy_dir(is_forward);
        if (src == dst && (in_stride != out_stride || in_dist != out_dist)) ADM_UNLIKELY
            throw size_error("strides_plan: in place requires matching in/out strides");
        if (len <= 1) {
            for (std::size_t l = 0; l < nbatch; ++l)
                *dst = *src * fct, src += in_dist, dst += out_dist;
            return;
        }
        if (in_stride == 1) {
            if (out_stride == 1) {
                parallel_for(pool.get(), nbatch, len * nbatch,
                             [&](std::size_t b, std::size_t e, std::size_t) {
                                 for (std::size_t r = b; r < e; ++r)
                                     st.plan->execute(src + r * in_dist, dst + r * out_dist, fct);
                             });
                return;
            }
            // A group of lines per scatter pass: with out_dist 1 each output row gets the
            // group's elements as one contiguous run. One line per pass wrote a column, and a
            // power-of-two out_stride put each of its elements on the same L1 set.
            constexpr std::size_t kGroup = 2 * kCacheLine / sizeof(std::complex<T>);
            const std::size_t pitch = st.pitch;
            const std::size_t group = std::clamp<std::size_t>(
                cpu_cache().l2 / 2 / (pitch * sizeof(std::complex<T>)), 1, kGroup);
            // The lane route takes the whole W-line groups, the per-line plan the rest.
            const std::size_t r_lo =
                lanes ? apply_lines_lanes<T>(src, in_dist, dst, out_stride, len, nbatch, is_forward,
                                             st.dtw, fct, pool.get())
                      : 0;
            if (r_lo == nbatch) return;
            parallel_for(pool.get(), nbatch - r_lo, len * (nbatch - r_lo),
                         [&](std::size_t b, std::size_t e, std::size_t) {
                             b += r_lo, e += r_lo;
                             const std::size_t gmax = std::min(group, e - b);
                             detail::soa_scratch<std::complex<T>, 1> scratch(gmax * pitch);
                             std::complex<T>* const rows = scratch.buf(0);
                             for (std::size_t r0 = b; r0 < e; r0 += gmax) {
                                 const std::size_t gw = std::min(gmax, e - r0);
                                 for (std::size_t g = 0; g < gw; ++g)
                                     st.plan->execute(src + (r0 + g) * in_dist, rows + g * pitch,
                                                      fct);
                                 for (std::size_t p = 0; p < len; ++p)
                                     for (std::size_t g = 0; g < gw; ++g)
                                         dst[p * out_stride + (r0 + g) * out_dist] =
                                             rows[g * pitch + p];
                             }
                         });
            return;
        }
        if (in_dist == 1 && out_dist != 1 && slab_route(st)) {
            detail::soa_scratch<std::complex<T>, 1> slab_sc(len * nbatch);
            std::complex<T>* const slab = slab_sc.buf(0);
            apply_lines_strided_oop<T>(src, in_stride, in_dist, slab, nbatch,
                                       1, len, is_forward, st, fct,
                                       pool.get(), 1, nbatch, len * nbatch,
                                       [](std::size_t) { return std::size_t{0}; },
                                       [](std::size_t) { return std::size_t{0}; });
            parallel_for(pool.get(), nbatch, len * nbatch,
                         [&](std::size_t b, std::size_t e, std::size_t) {
                             for (std::size_t l = b; l < e; ++l)
                                 for (std::size_t p = 0; p < len; ++p)
                                     dst[p * out_stride + l * out_dist] = slab[p * nbatch + l];
                         });
            return;
        }
        apply_lines_strided_oop<T>(src, in_stride, in_dist, dst, out_stride, out_dist, len,
                                   is_forward, st, fct, pool.get(), 1, nbatch,
                                   len * nbatch, [](std::size_t) { return std::size_t{0}; },
                                   [](std::size_t) { return std::size_t{0}; });
    }
};

template<typename T>
struct real_body {
    nd_real_plan<T> plan;

    real_body(span<const std::size_t> shape, const admiral::options& opts)
        : plan{shape, opts.nthreads, opts.eff, opts.pin_threads} {}

    void forward(const T* in, std::complex<T>* out, T fct) const { plan.forward(in, out, fct); }
    void inverse(std::complex<T>* spec, T* out, T fct) const { plan.inverse(spec, out, fct); }
    void forward_many(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                      std::size_t howmany, T fct) const {
        plan.forward_many(in, idist, out, odist, howmany, fct);
    }
    void inverse_many(std::complex<T>* spec, std::size_t idist, T* out, std::size_t odist,
                      std::size_t howmany, T fct) const {
        plan.inverse_many(spec, idist, out, odist, howmany, fct);
    }
    [[nodiscard]] std::size_t real_size() const noexcept { return plan.real_size(); }
    [[nodiscard]] std::size_t cplx_size() const noexcept { return plan.cplx_size(); }
};

template<typename T>
struct r2r_body : r2r_plan<T> {
    r2r_body(std::size_t N, r2r_kind kind, std::size_t rows, const admiral::options& opts)
        : r2r_plan<T>{
              N,
              kind,
              rows,
              opts.eff,
              resolve_nthreads(
                  opts.nthreads, sat_elems(N, rows), 1, double(rows) * line_work_cyc<T>(N), 1,
                  opts.eff == admiral::effort::fast ? sat_elems(sat_elems(N, rows), sizeof(T)) : 0),
              opts.pin_threads} {}
};

template<typename T>
void axis_body<T>::execute(std::complex<T>* data, span<const std::size_t> lo,
                           span<const std::size_t> hi, T fct) const {
    const std::size_t ndim = shape.size();
    const std::size_t len = shape[axis];
    const std::size_t inner = stride[axis];

    if ((!lo.empty() && lo.size() != ndim) || (!hi.empty() && hi.size() != ndim)) ADM_UNLIKELY
        throw size_error("axis_plan: box rank must match shape");
    const auto blo = [&](std::size_t d) { return lo.empty() ? std::size_t{0} : lo[d]; };
    const auto bhi = [&](std::size_t d) { return hi.empty() ? shape[d] : hi[d]; };
    bool empty_box = false;
    for (std::size_t d = 0; d < ndim; ++d) {
        if (bhi(d) > shape[d] || blo(d) > bhi(d)) ADM_UNLIKELY
            throw size_error("axis_plan: box out of range");
        empty_box |= (blo(d) == bhi(d));
    }
    if (blo(axis) != 0 || bhi(axis) != len) ADM_UNLIKELY
        throw size_error("axis_plan: transformed axis must be full");
    if (empty_box || len <= 1)
        return;

    thread_pool* tp = pool.get();

    std::size_t nbatch = 1;
    for (const std::size_t d : bd)
        nbatch *= bhi(d) - blo(d);
    const auto base_of = [&](std::size_t i) {
        std::size_t off = 0;
        for (std::size_t k = bd.size(); k-- > 0;) {
            const std::size_t d = bd[k];
            const std::size_t e = bhi(d) - blo(d);
            off += (blo(d) + i % e) * stride[d];
            i /= e;
        }
        return off;
    };

    if (innermost) {
        bool dense = true;
        for (std::size_t k = 1; k < bd.size(); ++k)
            dense &= blo(bd[k]) == 0 && bhi(bd[k]) == shape[bd[k]];
        apply_lines_contiguous<T>(data, len, st, fct, tp, nbatch, nbatch * len, base_of,
                                  dense ? len : 0);
        return;
    }
    const std::size_t last = ndim - 1;
    const std::size_t c_lo = blo(last);
    apply_lines_strided<T>(data, len, inner, forward, st, fct, tp, nbatch, bhi(last) - c_lo,
                           nbatch * len * (bhi(last) - c_lo),
                           [&](std::size_t r) { return base_of(r) + c_lo; });
}

#ifdef ADM_DISPATCH

// One tier state: the virtual interface of api_tier.hpp over the shared body.
template<typename T>
struct plan_state_impl final : plan_state<T>, plan_body<T> {
    using plan_body<T>::plan_body;
    [[nodiscard]] std::size_t size() const noexcept override { return plan_body<T>::size(); }
    void run(bool is_forward, std::complex<T>* data, T fct) const override {
        plan_body<T>::run(is_forward, data, fct);
    }
    void run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst,
             T fct) const override {
        plan_body<T>::run(is_forward, src, dst, fct);
    }
};

template<>
struct plan_state_impl<long double> final : plan_state<long double> {
    scalar_plan_state<long double, ld_c2c_t<long double>> s;
    // Members defined in inst_api_ld.cpp, the one TU built without fast math (dd_fft.hpp).
    plan_state_impl(span<const std::size_t> shape, const admiral::options& opts);
    [[nodiscard]] std::size_t size() const noexcept override;
    void run(bool is_forward, std::complex<long double>* data, long double fct) const override;
    void run(bool is_forward, const std::complex<long double>* src, std::complex<long double>* dst,
             long double fct) const override;
};

template<typename T>
struct axis_state_impl final : axis_state<T>, axis_body<T> {
    using axis_body<T>::axis_body;
    void execute(std::complex<T>* data, span<const std::size_t> lo, span<const std::size_t> hi,
                 T fct) const override {
        axis_body<T>::execute(data, lo, hi, fct);
    }
};

template<typename T>
struct strides_state_impl final : strides_state<T>, strides_body<T> {
    using strides_body<T>::strides_body;
    [[nodiscard]] std::size_t size() const noexcept override { return strides_body<T>::size(); }
    void run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst,
             T fct) const override {
        strides_body<T>::run(is_forward, src, dst, fct);
    }
};

template<typename T>
struct real_state_impl final : real_state<T>, real_body<T> {
    using real_body<T>::real_body;
    void forward(const T* in, std::complex<T>* out, T fct) const override {
        real_body<T>::forward(in, out, fct);
    }
    void inverse(std::complex<T>* spec, T* out, T fct) const override {
        real_body<T>::inverse(spec, out, fct);
    }
    void forward_many(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                      std::size_t howmany, T fct) const override {
        real_body<T>::forward_many(in, idist, out, odist, howmany, fct);
    }
    void inverse_many(std::complex<T>* spec, std::size_t idist, T* out, std::size_t odist,
                      std::size_t howmany, T fct) const override {
        real_body<T>::inverse_many(spec, idist, out, odist, howmany, fct);
    }
    [[nodiscard]] std::size_t real_size() const noexcept override {
        return real_body<T>::real_size();
    }
    [[nodiscard]] std::size_t cplx_size() const noexcept override {
        return real_body<T>::cplx_size();
    }
};

template<>
struct real_state_impl<long double> final : real_state<long double> {
    scalar_real_state<long double, ld_c2c_t<long double>, ld_r2c_t<long double>> s;
    // Members defined in inst_api_ld.cpp, the one TU built without fast math (dd_fft.hpp).
    real_state_impl(span<const std::size_t> shape, const admiral::options& opts);
    [[nodiscard]] std::size_t real_size() const noexcept override;
    [[nodiscard]] std::size_t cplx_size() const noexcept override;
    void forward(const long double* in, std::complex<long double>* out,
                 long double fct) const override;
    void inverse(std::complex<long double>* spec, long double* out, long double fct) const override;
};

template<typename T>
struct r2r_state_impl final : r2r_state<T>, r2r_body<T> {
    using r2r_body<T>::r2r_body;
    [[nodiscard]] std::size_t size() const noexcept override { return r2r_body<T>::size(); }
    void forward(const T* in, T* out, T fct) const override { r2r_body<T>::forward(in, out, fct); }
    void inverse(const T* in, T* out, T fct) const override { r2r_body<T>::inverse(in, out, fct); }
};

#else // !ADM_DISPATCH: the states are the bodies

template<typename T>
struct plan_state : plan_body<T> {
    using plan_body<T>::plan_body;
};
template<>
struct plan_state<long double> : scalar_plan_state<long double, ld_c2c_t<long double>> {
    // Defined in inst_api_ld.cpp, the one TU built without fast math (dd_fft.hpp).
    plan_state(span<const std::size_t> shape, const admiral::options& opts);
};

template<typename T>
struct axis_state : axis_body<T> {
    using axis_body<T>::axis_body;
};

template<typename T>
struct strides_state : strides_body<T> {
    using strides_body<T>::strides_body;
};

template<typename T>
struct real_state : real_body<T> {
    using real_body<T>::real_body;
};

template<>
struct real_state<long double>
    : scalar_real_state<long double, ld_c2c_t<long double>, ld_r2c_t<long double>> {
    // Defined in inst_api_ld.cpp, the one TU built without fast math (dd_fft.hpp).
    real_state(span<const std::size_t> shape, const admiral::options& opts);
};

template<typename T>
struct r2r_state : r2r_body<T> {
    using r2r_body<T>::r2r_body;
};

#endif  // ADM_DISPATCH

// The one-shots build the engine plan on the stack and route with effort::estimate. A public plan
// adds a heap state to each call, the complex one also a shape vector and a lock, and at small n
// these cost more than the transform.
#ifdef ADM_DISPATCH
template<typename T>
using c2c_state = plan_state_impl<T>;
template<typename T>
using r2c_state = real_state_impl<T>;
#else
template<typename T>
using c2c_state = plan_state<T>;
template<typename T>
using r2c_state = real_state<T>;
#endif

inline admiral::options one_shot_options(admiral::options opts) {
    opts.eff = admiral::effort::estimate;
    return opts;
}

template<typename T>
void one_shot_1d(const std::complex<T>* in, std::complex<T>* out, std::size_t n, bool is_forward,
                 const admiral::options& opts, T fct) {
    if constexpr (is_simd_precision_v<T>)
        plan_impl<T>(n, is_forward, opts.nthreads, nullptr, admiral::effort::estimate,
                     opts.pin_threads)
            .execute(in, out, fct);
    else
        c2c_state<T>(span<const std::size_t>(&n, 1), one_shot_options(opts))
            .run(is_forward, in, out, fct);
}

template<typename T>
void one_shot_nd(std::complex<T>* data, span<const std::size_t> shape, bool is_forward,
                 const admiral::options& opts, T fct) {
    if constexpr (is_simd_precision_v<T>)
        nd_runtime_plan<T>(shape, is_forward, opts.nthreads, admiral::effort::estimate,
                           opts.pin_threads)
            .execute(data, fct);
    else
        c2c_state<T>(shape, one_shot_options(opts)).run(is_forward, data, fct);
}

template<typename T>
void one_shot_r2c(const T* in, std::complex<T>* out, span<const std::size_t> shape,
                  const admiral::options& opts, T fct) {
    r2c_state<T>(shape, one_shot_options(opts)).forward(in, out, fct);
}

template<typename T>
void one_shot_c2r(std::complex<T>* spec, T* out, span<const std::size_t> shape,
                  const admiral::options& opts, T fct) {
    r2c_state<T>(shape, one_shot_options(opts)).inverse(spec, out, fct);
}
}

#ifdef ADM_DISPATCH

namespace detail {

template<class Base, class Impl, class... A>
std::unique_ptr<Base> make_state(A... a) {
    return std::make_unique<Impl>(a...);
}

template<class Arch, typename T>
const tier_ops<T>* tier_entry::operator()(Arch, T*) const noexcept {
    static const tier_ops<T> ops = [] {
        using S = span<const std::size_t>;
        using std::size_t;
        tier_ops<T> t{};
        t.plan = &make_state<plan_state<T>, plan_state_impl<T>, S, const options&>;
        t.real = &make_state<real_state<T>, real_state_impl<T>, S, const options&>;
        if constexpr (is_simd_precision_v<T>) {
            t.axis = &make_state<axis_state<T>, axis_state_impl<T>, S, size_t, bool,
                                 const options&>;
            t.strides = &make_state<strides_state<T>, strides_state_impl<T>, size_t, size_t,
                                    size_t, size_t, size_t, size_t, const options&>;
            t.r2r = &make_state<r2r_state<T>, r2r_state_impl<T>, size_t, r2r_kind, size_t,
                                const options&>;
        }
        t.one_1d = &one_shot_1d<T>;
        t.one_nd = &one_shot_nd<T>;
        t.one_r2c = &one_shot_r2c<T>;
        t.one_c2r = &one_shot_c2r<T>;
        return t;
    }();
    return &ops;
}

}

#else  // !ADM_DISPATCH: the public API definitions

// The calls of api_members.hpp bound straight to this build's states.
template<typename T>
struct direct_ops {
    template<class... A>
    static auto plan(A&&... a) {
        return std::make_unique<detail::plan_state<T>>(std::forward<A>(a)...);
    }
    template<class... A>
    static auto real(A&&... a) {
        return std::make_unique<detail::real_state<T>>(std::forward<A>(a)...);
    }
    template<class... A>
    static auto axis(A&&... a) {
        return std::make_unique<detail::axis_state<T>>(std::forward<A>(a)...);
    }
    template<class... A>
    static auto strides(A&&... a) {
        return std::make_unique<detail::strides_state<T>>(std::forward<A>(a)...);
    }
    template<class... A>
    static auto r2r(A&&... a) {
        return std::make_unique<detail::r2r_state<T>>(std::forward<A>(a)...);
    }
    template<class... A>
    static void one_1d(A&&... a) {
        detail::one_shot_1d<T>(std::forward<A>(a)...);
    }
    template<class... A>
    static void one_nd(A&&... a) {
        detail::one_shot_nd<T>(std::forward<A>(a)...);
    }
    template<class... A>
    static void one_r2c(A&&... a) {
        detail::one_shot_r2c<T>(std::forward<A>(a)...);
    }
    template<class... A>
    static void one_c2r(A&&... a) {
        detail::one_shot_c2r<T>(std::forward<A>(a)...);
    }
};

template<typename T>
direct_ops<T> ops() {
    return {};
}

    #include "api_members.hpp"

#endif  // ADM_DISPATCH

}

#include "admiral/detail/undef_macros.hpp"
