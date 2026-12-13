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
#include <optional>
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
[[nodiscard]] std::optional<T> as_optional(const T* p) {
    return p ? std::optional<T>{*p} : std::nullopt;
}

template<typename T>
inline std::size_t split_batch_threads(std::size_t requested, std::size_t total,
                                       std::size_t lines, std::size_t len,
                                       std::unique_ptr<thread_pool>& pool, bool pin,
                                       bool price_build) {
    if (lines >= 2 && total >= kThreadMinElems) {
        const std::size_t nthreads =
            resolve_nthreads(requested, total, 1, double(lines) * line_work_cyc<T>(len), 1,
                             price_build ? sat_elems(total, sizeof(std::complex<T>)) : 0);
        if (nthreads > 1) pool = std::make_unique<thread_pool>(nthreads, pin, price_build);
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

// One plan half that follows the state of its pool. The first run has no pool, so it builds
// the cold form (pool_price::cold). A later run shows that the plan is reused: it asks the cold
// form for a warm form of another width or route, builds it if so, and each run after it takes
// that form. Only a reused plan pays the question, which routes the plan again. The two
// forms can take different routes, so the first run and the later runs can differ in the last
// bits. `staged` false (a set width, or a measured effort) builds the warm form only. The
// cold form lives as long as the plan: a caller can still run on it, and a cold form with a
// pool keeps its idle workers. These sleep before the warm build starts its own pool
// (thread_pool::rest). A warm build that throws leaves the next run to try it again.
template<typename T>
class staged_slot {
public:
    // The form that each later run takes, else null. The hot path of lazy_dir() calls this.
    [[nodiscard]] const T* try_get() const { return last.load(std::memory_order_acquire); }

    // The cold form, if built: its scratch arena serves the other forms.
    [[nodiscard]] const T* built() const { return cold.try_get(); }

    // make(pool_price) builds one form.
    template<typename F>
    ADM_NOINLINE const T& get(bool staged, F&& make) const {
        const T* c = cold.try_get();
        if (c == nullptr) {
            c = &cold.get([&] { return make(staged ? pool_price::cold : pool_price::warm); });
            if (staged) return *c;
            last.store(c, std::memory_order_release);
            return *c;
        }
        const T* form = c;
        if (c->wants_warm())
            form = &warm.get([&] {
                c->rest();
                return make(pool_price::warm);
            });
        last.store(form, std::memory_order_release);
        return *form;
    }

private:
    lazy_slot<T> cold, warm;
    mutable std::atomic<const T*> last{nullptr};
};

#ifdef ADM_DISPATCH

template<typename T>
struct plan_state_impl final : plan_state<T> {
    std::vector<std::size_t> shape;
    std::size_t total = 0;
    std::size_t nthreads;
    admiral::effort eff;
    bool pin_threads;
    unsigned debug;

    // Both halves build on first use, not in the constructor: one numpy call runs one
    // direction, so an eager twin was half the small-N plan cost. The tables the deferred
    // build fills are the same values the eager one filled, so outputs stay bit-identical.
    const nd_runtime_plan<T>& lazy_dir(bool is_forward) const {
        const staged_slot<nd_runtime_plan<T>>& sl = is_forward ? fwd : inv;
        // The hot path takes the built half with no builder materialised: the builder's
        // capture frame costs stores on every call and only the first call needs it.
        if (const nd_runtime_plan<T>* p = sl.try_get()) return *p;
        const bool staged = nthreads == 0 && (eff == admiral::effort::estimate ||
                                              eff == admiral::effort::fast);
        return sl.get(staged, [&](pool_price pp) {
            // The cold form, or the other direction, if built, lends its scratch arena.
            const nd_runtime_plan<T>* twin = sl.built();
            if (twin == nullptr) twin = (is_forward ? inv : fwd).built();
            return nd_runtime_plan<T>(shape, is_forward, nthreads, eff, pin_threads, nullptr,
                                      debug, true, twin ? twin->ws_arena() : nullptr, pp);
        });
    }

    plan_state_impl(span<const std::size_t> shape_, const admiral::options& opts)
        : shape(shape_.begin(), shape_.end()), nthreads(opts.nthreads), eff(opts.eff),
          pin_threads(opts.pin_threads), debug(opts.debug) {
        // The size check the eager build raised lives here; allocation failure surfaces at
        // the first call that needs a half.
        const auto elems = extent_product(shape);
        if (!elems) ADM_UNLIKELY
            throw size_error("Plan size must be greater than 0");
        total = *elems;
    }

    [[nodiscard]] std::size_t size() const noexcept override { return total; }
    void run(bool is_forward, std::complex<T>* data, const T* fct) const override {
        lazy_dir(is_forward).execute(data, fct);
    }
    void run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst,
             const T* fct) const override {
        lazy_dir(is_forward).execute(src, dst, fct);
    }

private:
    mutable staged_slot<nd_runtime_plan<T>> fwd, inv;
};

template<>
struct plan_state_impl<long double> final : plan_state<long double> {
    scalar_plan_state<long double, ld_c2c_t<long double>> s;
    // Members defined in inst_api_ld.cpp, the one TU built without fast math (dd_fft.hpp).
    plan_state_impl(span<const std::size_t> shape, const admiral::options& opts);
    [[nodiscard]] std::size_t size() const noexcept override;
    void run(bool is_forward, std::complex<long double>* data,
             const long double* fct) const override;
    void run(bool is_forward, const std::complex<long double>* src,
             std::complex<long double>* dst, const long double* fct) const override;
};

template<typename T>
struct axis_state_impl final : axis_state<T> {
    std::vector<std::size_t> shape;
    std::vector<std::size_t> stride;
    std::vector<std::size_t> bd;
    std::size_t axis;
    bool forward;
    bool innermost;
    nd_axis_state<T> st;
    std::unique_ptr<thread_pool> pool;
    unsigned debug;

    axis_state_impl(span<const std::size_t> extents, std::size_t ax, bool fwd,
                    const admiral::options& opts)
        : shape(extents.begin(), extents.end()), stride(extents.size()), axis(ax), forward(fwd),
          innermost(ax + 1 == extents.size()), debug(opts.debug) {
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

    void execute_bands(std::complex<T>* data, span<const std::size_t> lo,
                       span<const std::size_t> hi, std::size_t lo2_last, std::size_t hi2_last,
                       std::optional<T> fct) const override;
};

template<typename T>
struct strides_state_impl final : strides_state<T> {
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

    strides_state_impl(std::size_t len_, std::size_t n, std::size_t istride, std::size_t idist,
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
                pool = std::make_unique<thread_pool>(n1, opts.pin_threads,
                                                     opts.eff == admiral::effort::fast);
        }
    }

    [[nodiscard]] bool slab_route(const nd_axis_state<T>& st) const {
        return choose_line_route<T>(st, len, in_stride, nbatch, pool_size(pool.get())) ==
               line_route::col_dif;
    }

private:
    mutable lazy_slot<nd_axis_state<T>> fwd, inv;

public:

    [[nodiscard]] std::size_t size() const noexcept override { return len * nbatch; }

    void run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst,
             std::optional<T> fct) const override {
        const nd_axis_state<T>& st = lazy_dir(is_forward);
        if (src == dst && (in_stride != out_stride || in_dist != out_dist)) ADM_UNLIKELY
            throw size_error("strides_plan: in place requires matching in/out strides");
        if (len <= 1) {
            const T scale = fct.value_or(T(1));
            for (std::size_t l = 0; l < nbatch; ++l)
                *dst = *src * scale, src += in_dist, dst += out_dist;
            return;
        }
        if (in_stride == 1) {
            const exec_options<T> opts{fct};
            if (out_stride == 1) {
                parallel_for(pool.get(), nbatch, len * nbatch,
                             [&](std::size_t b, std::size_t e, std::size_t) {
                                 for (std::size_t r = b; r < e; ++r)
                                     st.plan->execute(src + r * in_dist, dst + r * out_dist,
                                                      opts);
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
                lanes ? apply_lines_lanes<T>(src, in_dist, dst, out_stride, len, nbatch,
                                             is_forward, st.dtw,
                                             fct.value_or(is_forward ? T(1)
                                                                     : inv_extent<T>(len)),
                                             pool.get())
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
                                                      opts);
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
struct real_state_impl final : real_state<T> {
    nd_real_plan<T> plan;

    real_state_impl(span<const std::size_t> shape, const admiral::options& opts)
        : plan{shape, opts.nthreads, opts.eff, opts.pin_threads, opts.debug} {}

    void forward(const T* in, std::complex<T>* out, std::optional<T> fct) const override {
        plan.forward(in, out, fct);
    }
    void inverse(std::complex<T>* spec, T* out, std::optional<T> fct) const override {
        plan.inverse(spec, out, fct);
    }
    void forward_many(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                      std::size_t howmany, std::optional<T> fct, bool batch) const override {
        plan.forward_many(in, idist, out, odist, howmany, fct, batch);
    }
    void inverse_many(std::complex<T>* spec, std::size_t idist, T* out, std::size_t odist,
                      std::size_t howmany, std::optional<T> fct, bool batch) const override {
        plan.inverse_many(spec, idist, out, odist, howmany, fct, batch);
    }
    [[nodiscard]] std::size_t real_size() const noexcept override { return plan.real_size(); }
    [[nodiscard]] std::size_t cplx_size() const noexcept override { return plan.cplx_size(); }
};

template<>
struct real_state_impl<long double> final : real_state<long double> {
    scalar_real_state<long double, ld_c2c_t<long double>, ld_r2c_t<long double>> s;
    // Members defined in inst_api_ld.cpp, the one TU built without fast math (dd_fft.hpp).
    real_state_impl(span<const std::size_t> shape, const admiral::options& opts);
    [[nodiscard]] std::size_t real_size() const noexcept override;
    [[nodiscard]] std::size_t cplx_size() const noexcept override;
    void forward(const long double* in, std::complex<long double>* out,
                 std::optional<long double> fct) const override;
    void inverse(std::complex<long double>* spec, long double* out,
                 std::optional<long double> fct) const override;
};

template<typename T>
struct r2r_state_impl final : r2r_state<T> {
    r2r_plan<T> plan;

    r2r_state_impl(std::size_t N, r2r_kind kind, std::size_t rows, const admiral::options& opts)
        : plan{N, kind, rows, opts.eff,
               resolve_nthreads(opts.nthreads, sat_elems(N, rows), 1,
                                double(rows) * line_work_cyc<T>(N), 1,
                                opts.eff == admiral::effort::fast
                                    ? sat_elems(sat_elems(N, rows), sizeof(T))
                                    : 0),
               opts.pin_threads} {}

    [[nodiscard]] std::size_t size() const noexcept override { return plan.size(); }
    void forward(const T* in, T* out, std::optional<T> fct) const override {
        plan.forward(in, out, fct);
    }
    void inverse(const T* in, T* out, std::optional<T> fct) const override {
        plan.inverse(in, out, fct);
    }
};

#else  // !ADM_DISPATCH: the concrete states

template<typename T>
struct plan_state {
    std::vector<std::size_t> shape;
    std::size_t total = 0;
    std::size_t nthreads;
    admiral::effort eff;
    bool pin_threads;
    unsigned debug;

    // Both halves build on first use, not in the constructor: one numpy call runs one
    // direction, so an eager twin was half the small-N plan cost. The tables the deferred
    // build fills are the same values the eager one filled, so outputs stay bit-identical.
    const nd_runtime_plan<T>& lazy_dir(bool is_forward) const {
        const staged_slot<nd_runtime_plan<T>>& sl = is_forward ? fwd : inv;
        // The hot path takes the built half with no builder materialised: the builder's
        // capture frame costs stores on every call and only the first call needs it.
        if (const nd_runtime_plan<T>* p = sl.try_get()) return *p;
        const bool staged = nthreads == 0 && (eff == admiral::effort::estimate ||
                                              eff == admiral::effort::fast);
        return sl.get(staged, [&](pool_price pp) {
            // The cold form, or the other direction, if built, lends its scratch arena.
            const nd_runtime_plan<T>* twin = sl.built();
            if (twin == nullptr) twin = (is_forward ? inv : fwd).built();
            return nd_runtime_plan<T>(shape, is_forward, nthreads, eff, pin_threads, nullptr,
                                      debug, true, twin ? twin->ws_arena() : nullptr, pp);
        });
    }

    plan_state(span<const std::size_t> shape_, const admiral::options& opts)
        : shape(shape_.begin(), shape_.end()), nthreads(opts.nthreads), eff(opts.eff),
          pin_threads(opts.pin_threads), debug(opts.debug) {
        // The size check the eager build raised lives here; allocation failure surfaces at
        // the first call that needs a half.
        const auto elems = extent_product(shape);
        if (!elems) ADM_UNLIKELY
            throw size_error("Plan size must be greater than 0");
        total = *elems;
    }

    [[nodiscard]] std::size_t size() const noexcept { return total; }
    void run(bool is_forward, std::complex<T>* data, const T* fct) const {
        lazy_dir(is_forward).execute(data, fct);
    }
    void run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst,
             const T* fct) const {
        lazy_dir(is_forward).execute(src, dst, fct);
    }

private:
    mutable staged_slot<nd_runtime_plan<T>> fwd, inv;
};

template<>
struct plan_state<long double> : scalar_plan_state<long double, ld_c2c_t<long double>> {
    // Defined in inst_api_ld.cpp, the one TU built without fast math (dd_fft.hpp).
    plan_state(span<const std::size_t> shape, const admiral::options& opts);
};

template<typename T>
struct axis_state {
    std::vector<std::size_t> shape;
    std::vector<std::size_t> stride;
    std::vector<std::size_t> bd;
    std::size_t axis;
    bool forward;
    bool innermost;
    nd_axis_state<T> st;
    std::unique_ptr<thread_pool> pool;
    unsigned debug;

    axis_state(span<const std::size_t> extents, std::size_t ax, bool fwd,
               const admiral::options& opts)
        : shape(extents.begin(), extents.end()), stride(extents.size()), axis(ax), forward(fwd),
          innermost(ax + 1 == extents.size()), debug(opts.debug) {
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
};

template<typename T>
struct strides_state {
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

    strides_state(std::size_t len_, std::size_t n, std::size_t istride, std::size_t idist,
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
                pool = std::make_unique<thread_pool>(n1, opts.pin_threads,
                                                     opts.eff == admiral::effort::fast);
        }
    }

    [[nodiscard]] bool slab_route(const nd_axis_state<T>& st) const {
        return choose_line_route<T>(st, len, in_stride, nbatch, pool_size(pool.get())) ==
               line_route::col_dif;
    }

private:
    mutable lazy_slot<nd_axis_state<T>> fwd, inv;

public:

    void run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst,
             std::optional<T> fct) const {
        const nd_axis_state<T>& st = lazy_dir(is_forward);
        if (src == dst && (in_stride != out_stride || in_dist != out_dist)) ADM_UNLIKELY
            throw size_error("strides_plan: in place requires matching in/out strides");
        if (len <= 1) {
            const T scale = fct.value_or(T(1));
            for (std::size_t l = 0; l < nbatch; ++l)
                *dst = *src * scale, src += in_dist, dst += out_dist;
            return;
        }
        if (in_stride == 1) {
            const exec_options<T> opts{fct};
            if (out_stride == 1) {
                parallel_for(pool.get(), nbatch, len * nbatch,
                             [&](std::size_t b, std::size_t e, std::size_t) {
                                 for (std::size_t r = b; r < e; ++r)
                                     st.plan->execute(src + r * in_dist, dst + r * out_dist,
                                                      opts);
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
                lanes ? apply_lines_lanes<T>(src, in_dist, dst, out_stride, len, nbatch,
                                             is_forward, st.dtw,
                                             fct.value_or(is_forward ? T(1)
                                                                     : inv_extent<T>(len)),
                                             pool.get())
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
                                                      opts);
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
struct real_state {
    nd_real_plan<T> plan;

    real_state(span<const std::size_t> shape, const admiral::options& opts)
        : plan{shape, opts.nthreads, opts.eff, opts.pin_threads, opts.debug} {}

    void forward(const T* in, std::complex<T>* out, std::optional<T> fct) const {
        plan.forward(in, out, fct);
    }
    void inverse(std::complex<T>* spec, T* out, std::optional<T> fct) const {
        plan.inverse(spec, out, fct);
    }
    void forward_many(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                      std::size_t howmany, std::optional<T> fct, bool batch) const {
        plan.forward_many(in, idist, out, odist, howmany, fct, batch);
    }
    void inverse_many(std::complex<T>* spec, std::size_t idist, T* out, std::size_t odist,
                      std::size_t howmany, std::optional<T> fct, bool batch) const {
        plan.inverse_many(spec, idist, out, odist, howmany, fct, batch);
    }
    [[nodiscard]] std::size_t real_size() const noexcept { return plan.real_size(); }
    [[nodiscard]] std::size_t cplx_size() const noexcept { return plan.cplx_size(); }
};

template<>
struct real_state<long double>
    : scalar_real_state<long double, ld_c2c_t<long double>, ld_r2c_t<long double>> {
    // Defined in inst_api_ld.cpp, the one TU built without fast math (dd_fft.hpp).
    real_state(span<const std::size_t> shape, const admiral::options& opts);
};

template<typename T>
struct r2r_state {
    r2r_plan<T> plan;

    r2r_state(std::size_t N, r2r_kind kind, std::size_t rows, const admiral::options& opts)
        : plan{N, kind, rows, opts.eff,
               resolve_nthreads(opts.nthreads, sat_elems(N, rows), 1,
                                double(rows) * line_work_cyc<T>(N), 1,
                                opts.eff == admiral::effort::fast
                                    ? sat_elems(sat_elems(N, rows), sizeof(T))
                                    : 0),
               opts.pin_threads} {}
};

#endif  // ADM_DISPATCH

}

namespace {

template<typename T>
void one_shot_1d(span<const std::complex<T>> input, span<std::complex<T>> output,
                 bool is_forward, const options& opts, std::optional<T> fct) {
    if (input.size() != output.size()) ADM_UNLIKELY
        throw size_error("Input and output sizes must match");
    if (input.empty()) ADM_UNLIKELY return;
    if constexpr (std::is_same_v<T, long double>) {
        const std::size_t n = output.size();
#ifdef ADM_DISPATCH
        detail::plan_state_impl<T>(span<const std::size_t>(&n, 1), opts)
#else
        detail::plan_state<T>(span<const std::size_t>(&n, 1), opts)
#endif
            .run(is_forward, input.data(), output.data(), fct ? &*fct : nullptr);
    } else {
        detail::plan_impl<T>(output.size(), is_forward, opts.nthreads, nullptr,
                             effort::estimate, opts.pin_threads, nullptr,
                             detail::pool_price::cold)
            .execute(input.data(), output.data(), {fct, opts.debug});
    }
}

template<typename T>
void one_shot_nd(std::complex<T>* data, span<const std::size_t> shape, bool is_forward,
                 const options& opts, std::optional<T> fct) {
    if constexpr (std::is_same_v<T, long double>) {
#ifdef ADM_DISPATCH
        detail::plan_state_impl<T>(shape, opts).run(is_forward, data, fct ? &*fct : nullptr);
#else
        detail::plan_state<T>(shape, opts).run(is_forward, data, fct ? &*fct : nullptr);
#endif
    } else {
        detail::nd_runtime_plan<T>(shape, is_forward, opts.nthreads, effort::estimate,
                                   opts.pin_threads, nullptr, opts.debug, true, nullptr,
                                   detail::pool_price::cold)
            .execute(data, fct ? &*fct : nullptr);
    }
}

#ifdef ADM_DISPATCH

template<typename T>
void one_shot_r2c(const T* in, std::complex<T>* out, span<const std::size_t> shape,
                  const options& opts, std::optional<T> fct) {
    if constexpr (std::is_same_v<T, long double>) {
        detail::real_state_impl<T>(shape, opts).forward(in, out, fct);
    } else {
        detail::nd_real_plan<T>(shape, opts.nthreads, effort::estimate, opts.pin_threads,
                                opts.debug)
            .forward(in, out, fct);
    }
}

template<typename T>
void one_shot_c2r(std::complex<T>* spec, T* out, span<const std::size_t> shape,
                  const options& opts, std::optional<T> fct) {
    if constexpr (std::is_same_v<T, long double>) {
        detail::real_state_impl<T>(shape, opts).inverse(spec, out, fct);
    } else {
        detail::nd_real_plan<T>(shape, opts.nthreads, effort::estimate, opts.pin_threads,
                                opts.debug)
            .inverse(spec, out, fct);
    }
}

// The row-batched real entries (admiral_r2c_rows_* / admiral_c2r_rows_*): one plan
// built per call, one execute over all rows, no state kept between calls.
template<typename T>
void rows_batch_r2c(const T* in, std::complex<T>* out, std::size_t rows, std::size_t n) {
    detail::real_adm_plan<T>(n, effort::estimate).r2c(in, out, rows, nullptr);
}

template<typename T>
void rows_batch_c2r(const std::complex<T>* in, T* out, std::size_t rows, std::size_t n) {
    detail::real_adm_plan<T>(n, effort::estimate).c2r(in, out, rows, nullptr);
}

#endif  // ADM_DISPATCH

}

#ifdef ADM_DISPATCH

template<typename T>
void detail::axis_state_impl<T>::execute_bands(std::complex<T>* data,
                                               span<const std::size_t> lo,
                                               span<const std::size_t> hi,
                                               std::size_t lo2_last,
                                               std::size_t hi2_last,
                                               std::optional<T> fct) const {
    const axis_state_impl* const m = this;
    const std::size_t ndim = m->shape.size();
    const std::size_t len = m->shape[m->axis];
    const std::size_t inner = m->stride[m->axis];

    if ((!lo.empty() && lo.size() != ndim) || (!hi.empty() && hi.size() != ndim)) ADM_UNLIKELY
        throw size_error("axis_plan: box rank must match shape");
    const auto blo = [&](std::size_t d) { return lo.empty() ? std::size_t{0} : lo[d]; };
    const auto bhi = [&](std::size_t d) { return hi.empty() ? m->shape[d] : hi[d]; };
    bool empty_box = false;
    for (std::size_t d = 0; d < ndim; ++d) {
        if (bhi(d) > m->shape[d] || blo(d) > bhi(d)) ADM_UNLIKELY
            throw size_error("axis_plan: box out of range");
        empty_box |= (blo(d) == bhi(d));
    }
    if (blo(m->axis) != 0 || bhi(m->axis) != len) ADM_UNLIKELY
        throw size_error("axis_plan: transformed axis must be full");
    if (lo2_last != hi2_last) {
        const std::size_t last = ndim - 1;
        if (hi2_last > m->shape[last] || lo2_last > hi2_last || m->axis == last || empty_box)
            ADM_UNLIKELY
            throw size_error("axis_plan: second band out of range");
        if (lo2_last < bhi(last) && blo(last) < hi2_last) ADM_UNLIKELY
            throw size_error("axis_plan: bands overlap");
    }
    if (empty_box || len <= 1) return;

    detail::thread_pool* tp = m->pool.get();

    std::size_t nbatch = 1;
    for (const std::size_t d : m->bd) nbatch *= bhi(d) - blo(d);
    const auto base_of = [&](std::size_t i) {
        std::size_t off = 0;
        for (std::size_t k = m->bd.size(); k-- > 0;) {
            const std::size_t d = m->bd[k];
            const std::size_t e = bhi(d) - blo(d);
            off += (blo(d) + i % e) * m->stride[d];
            i /= e;
        }
        return off;
    };

    if (m->innermost) {
        bool dense = true;
        for (std::size_t k = 1; k < m->bd.size(); ++k)
            dense &= blo(m->bd[k]) == 0 && bhi(m->bd[k]) == m->shape[m->bd[k]];
        detail::apply_lines_contiguous<T>(data, len, m->st, fct, tp, nbatch, nbatch * len,
                                          base_of, dense ? len : 0);
        return;
    }
    const std::size_t last = ndim - 1;
    const std::size_t band = bhi(last) - blo(last);
    const std::size_t c_lo = blo(last);
    const std::size_t w1 = hi2_last - lo2_last;

    switch (detail::choose_band_form(m->st.dif, m->st.dtw.radices.size(), band, w1,
                                     xsimd::batch<T>::size)) {
    case detail::band_form::packed:
        detail::apply_bands_strided_packed<T>(
            data, len, inner, m->forward, m->st, fct, tp, nbatch, band, w1,
            nbatch * len * (band + w1), [&](std::size_t r) {
                const std::size_t off = base_of(r);
                return std::array<std::size_t, 2>{off + c_lo, off + lo2_last};
            });
        return;

    case detail::band_form::merged:
        detail::apply_lines_strided<T>(
            data, len, inner, m->forward, m->st, fct, tp, 2 * nbatch, band,
            2 * nbatch * len * band,
            [&](std::size_t r) { return base_of(r / 2) + (r % 2 == 0 ? c_lo : lo2_last); });
        return;

    case detail::band_form::split:
        detail::apply_lines_strided<T>(data, len, inner, m->forward, m->st, fct, tp, nbatch,
                                       band, nbatch * len * band,
                                       [&](std::size_t r) { return base_of(r) + c_lo; });
        if (w1 != 0)
            detail::apply_lines_strided<T>(data, len, inner, m->forward, m->st, fct, tp, nbatch,
                                           w1, nbatch * len * w1,
                                           [&](std::size_t r) { return base_of(r) + lo2_last; });
        return;
    }
}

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
            t.r2c_rows = &rows_batch_r2c<T>;
            t.c2r_rows = &rows_batch_c2r<T>;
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

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
forward(detail::type_identity_t<span<const std::complex<T>>> input,
        span<std::complex<T>> output, const options& opts, std::optional<T> fct) {
    one_shot_1d<T>(input, output, true, opts, fct);
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
inverse(detail::type_identity_t<span<const std::complex<T>>> input,
        span<std::complex<T>> output, const options& opts, std::optional<T> fct) {
    one_shot_1d<T>(input, output, false, opts, fct);
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
forward(std::complex<T>* data, span<const std::size_t> shape, const options& opts,
        std::optional<T> fct) {
    one_shot_nd<T>(data, shape, true, opts, fct);
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
inverse(std::complex<T>* data, span<const std::size_t> shape, const options& opts,
        std::optional<T> fct) {
    one_shot_nd<T>(data, shape, false, opts, fct);
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
forward(const T* in, std::complex<T>* out, span<const std::size_t> shape,
        const options& opts, std::optional<T> fct) {
    if constexpr (std::is_same_v<T, long double>) {
        detail::real_state<T>(shape, opts).forward(in, out, fct);
    } else {
        detail::nd_real_plan<T>(shape, opts.nthreads, effort::estimate, opts.pin_threads,
                                opts.debug)
            .forward(in, out, fct);
    }
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
inverse(std::complex<T>* spec, T* out, span<const std::size_t> shape,
        const options& opts, std::optional<T> fct) {
    if constexpr (std::is_same_v<T, long double>) {
        detail::real_state<T>(shape, opts).inverse(spec, out, fct);
    } else {
        detail::nd_real_plan<T>(shape, opts.nthreads, effort::estimate, opts.pin_threads,
                                opts.debug)
            .inverse(spec, out, fct);
    }
}

template<typename T>
plan<T>::plan(span<const std::size_t> shape, const options& opts)
    : m{std::make_unique<detail::plan_state<T>>(shape, opts)} {}

template<typename T>
plan<T>::~plan() = default;
template<typename T>
plan<T>::plan(plan&&) noexcept = default;
template<typename T>
plan<T>& plan<T>::operator=(plan&&) noexcept = default;

template<typename T>
std::size_t plan<T>::size() const noexcept {
    return m->size();
}

template<typename T>
void plan<T>::run(bool is_forward, std::complex<T>* data, const T* fct) const {
    m->run(is_forward, data, fct);
}

template<typename T>
void plan<T>::run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst,
                  const T* fct) const {
    m->run(is_forward, src, dst, fct);
}

template<typename T>
axis_plan<T>::axis_plan(span<const std::size_t> shape, std::size_t axis, bool forward,
                        const options& opts)
    : m{std::make_unique<detail::axis_state<T>>(shape, axis, forward, opts)} {}

template<typename T>
axis_plan<T>::~axis_plan() = default;
template<typename T>
axis_plan<T>::axis_plan(axis_plan&&) noexcept = default;
template<typename T>
axis_plan<T>& axis_plan<T>::operator=(axis_plan&&) noexcept = default;

template<typename T>
void axis_plan<T>::execute(std::complex<T>* data, span<const std::size_t> lo,
                           span<const std::size_t> hi, std::optional<T> fct) const {
    execute_bands(data, lo, hi, 0, 0, fct);
}

template<typename T>
void axis_plan<T>::execute_bands(std::complex<T>* data, span<const std::size_t> lo,
                                 span<const std::size_t> hi, std::size_t lo2_last,
                                 std::size_t hi2_last, std::optional<T> fct) const {
    const std::size_t ndim = m->shape.size();
    const std::size_t len = m->shape[m->axis];
    const std::size_t inner = m->stride[m->axis];

    if ((!lo.empty() && lo.size() != ndim) || (!hi.empty() && hi.size() != ndim)) ADM_UNLIKELY
        throw size_error("axis_plan: box rank must match shape");
    const auto blo = [&](std::size_t d) { return lo.empty() ? std::size_t{0} : lo[d]; };
    const auto bhi = [&](std::size_t d) { return hi.empty() ? m->shape[d] : hi[d]; };
    bool empty_box = false;
    for (std::size_t d = 0; d < ndim; ++d) {
        if (bhi(d) > m->shape[d] || blo(d) > bhi(d)) ADM_UNLIKELY
            throw size_error("axis_plan: box out of range");
        empty_box |= (blo(d) == bhi(d));
    }
    if (blo(m->axis) != 0 || bhi(m->axis) != len) ADM_UNLIKELY
        throw size_error("axis_plan: transformed axis must be full");
    if (lo2_last != hi2_last) {
        const std::size_t last = ndim - 1;
        if (hi2_last > m->shape[last] || lo2_last > hi2_last || m->axis == last || empty_box)
            ADM_UNLIKELY
            throw size_error("axis_plan: second band out of range");
        if (lo2_last < bhi(last) && blo(last) < hi2_last) ADM_UNLIKELY
            throw size_error("axis_plan: bands overlap");
    }
    if (empty_box || len <= 1) return;

    detail::thread_pool* pool = m->pool.get();

    std::size_t nbatch = 1;
    for (const std::size_t d : m->bd) nbatch *= bhi(d) - blo(d);
    const auto base_of = [&](std::size_t i) {
        std::size_t off = 0;
        for (std::size_t k = m->bd.size(); k-- > 0;) {
            const std::size_t d = m->bd[k];
            const std::size_t e = bhi(d) - blo(d);
            off += (blo(d) + i % e) * m->stride[d];
            i /= e;
        }
        return off;
    };

    if (m->innermost) {
        bool dense = true;
        for (std::size_t k = 1; k < m->bd.size(); ++k)
            dense &= blo(m->bd[k]) == 0 && bhi(m->bd[k]) == m->shape[m->bd[k]];
        detail::apply_lines_contiguous<T>(data, len, m->st, fct, pool, nbatch, nbatch * len,
                                          base_of, dense ? len : 0);
        return;
    }
    const std::size_t last = ndim - 1;
    const std::size_t band = bhi(last) - blo(last);
    const std::size_t c_lo = blo(last);
    const std::size_t w1 = hi2_last - lo2_last;

    switch (detail::choose_band_form(m->st.dif, m->st.dtw.radices.size(), band, w1,
                                     xsimd::batch<T>::size)) {
    case detail::band_form::packed:
        detail::apply_bands_strided_packed<T>(
            data, len, inner, m->forward, m->st, fct, pool, nbatch, band, w1,
            nbatch * len * (band + w1), [&](std::size_t r) {
                const std::size_t off = base_of(r);
                return std::array<std::size_t, 2>{off + c_lo, off + lo2_last};
            });
        return;

    case detail::band_form::merged:
        detail::apply_lines_strided<T>(
            data, len, inner, m->forward, m->st, fct, pool, 2 * nbatch, band,
            2 * nbatch * len * band,
            [&](std::size_t r) { return base_of(r / 2) + (r % 2 == 0 ? c_lo : lo2_last); });
        return;

    case detail::band_form::split:
        detail::apply_lines_strided<T>(data, len, inner, m->forward, m->st, fct, pool, nbatch,
                                       band, nbatch * len * band,
                                       [&](std::size_t r) { return base_of(r) + c_lo; });
        if (w1 != 0)
            detail::apply_lines_strided<T>(data, len, inner, m->forward, m->st, fct, pool, nbatch,
                                           w1, nbatch * len * w1,
                                           [&](std::size_t r) { return base_of(r) + lo2_last; });
        return;
    }
}

template<typename T>
strides_plan<T>::strides_plan(std::size_t len, std::size_t nbatch, std::size_t in_stride,
                              std::size_t in_dist, std::size_t out_stride,
                              std::size_t out_dist, const options& opts)
    : m{std::make_unique<detail::strides_state<T>>(len, nbatch, in_stride, in_dist,
                                                   out_stride, out_dist, opts)} {}

template<typename T>
strides_plan<T>::~strides_plan() = default;
template<typename T>
strides_plan<T>::strides_plan(strides_plan&&) noexcept = default;
template<typename T>
strides_plan<T>& strides_plan<T>::operator=(strides_plan&&) noexcept = default;

template<typename T>
void strides_plan<T>::forward(const std::complex<T>* src, std::complex<T>* dst,
                            std::optional<T> fct) const {
    m->run(true, src, dst, fct);
}

template<typename T>
void strides_plan<T>::inverse(const std::complex<T>* src, std::complex<T>* dst,
                            std::optional<T> fct) const {
    m->run(false, src, dst, fct);
}

template<typename T>
std::size_t strides_plan<T>::size() const noexcept {
    return m->len * m->nbatch;
}

template<typename T>
plan_r2c<T>::plan_r2c(span<const std::size_t> shape, const options& opts)
    : m{std::make_unique<detail::real_state<T>>(shape, opts)} {}

template<typename T>
plan_r2c<T>::~plan_r2c() = default;
template<typename T>
plan_r2c<T>::plan_r2c(plan_r2c&&) noexcept = default;
template<typename T>
plan_r2c<T>& plan_r2c<T>::operator=(plan_r2c&&) noexcept = default;

template<typename T>
plan_r2c<T>::plan_r2c(span<const std::size_t> shape, std::size_t howmany, std::size_t real_dist,
                      std::size_t cplx_dist, const options& opts)
    : plan_r2c(shape, opts) {
    check_dist(real_dist, real_size(), howmany);
    check_dist(cplx_dist, cplx_size(), howmany);
    howmany_ = howmany;
    rdist_ = real_dist;
    cdist_ = cplx_dist;
}

template<typename T>
void plan_r2c<T>::forward(const T* in, std::complex<T>* out, std::optional<T> fct) const {
    if (howmany_ == 1) m->forward(in, out, fct);
    else m->forward_many(in, rdist_, out, cdist_, howmany_, fct, true);
}

template<typename T>
void plan_r2c<T>::inverse(std::complex<T>* spec, T* out, std::optional<T> fct) const {
    if (howmany_ == 1) m->inverse(spec, out, fct);
    else m->inverse_many(spec, cdist_, out, rdist_, howmany_, fct, true);
}

template<typename T>
void plan_r2c<T>::forward_many(const T* in, std::size_t idist, std::complex<T>* out,
                               std::size_t odist, std::size_t howmany,
                               std::optional<T> fct) const {
    check_dist(odist, cplx_size(), howmany);
    m->forward_many(in, idist, out, odist, howmany, fct, false);
}

template<typename T>
void plan_r2c<T>::inverse_many(std::complex<T>* spec, std::size_t idist, T* out,
                               std::size_t odist, std::size_t howmany,
                               std::optional<T> fct) const {
    check_dist(idist, cplx_size(), howmany);
    check_dist(odist, real_size(), howmany);
    m->inverse_many(spec, idist, out, odist, howmany, fct, false);
}

template<typename T>
std::size_t plan_r2c<T>::real_size() const noexcept {
    return m->real_size();
}

template<typename T>
std::size_t plan_r2c<T>::cplx_size() const noexcept {
    return m->cplx_size();
}

template<typename T>
plan_r2r<T>::plan_r2r(std::size_t size, r2r_kind kind, std::size_t rows, const options& opts)
    : m{std::make_unique<detail::r2r_state<T>>(size, kind, rows, opts)} {}

template<typename T>
plan_r2r<T>::~plan_r2r() = default;
template<typename T>
plan_r2r<T>::plan_r2r(plan_r2r&&) noexcept = default;
template<typename T>
plan_r2r<T>& plan_r2r<T>::operator=(plan_r2r&&) noexcept = default;

template<typename T>
void plan_r2r<T>::forward(const T* in, T* out, std::optional<T> fct) const {
    m->plan.forward(in, out, fct);
}

template<typename T>
void plan_r2r<T>::inverse(const T* in, T* out, std::optional<T> fct) const {
    m->plan.inverse(in, out, fct);
}

template<typename T>
std::size_t plan_r2r<T>::size() const noexcept {
    return m->plan.size();
}

#endif  // ADM_DISPATCH

}

#include "admiral/detail/undef_macros.hpp"
