#pragma once

// Routing, from the public constructor down. First match wins at every node.
//
// plan_impl ctor -> route_plan
//   R1  forced dif chain            -> iterative_dif
//       Why: a test hook that pins one chain for A/B runs.
//   R2  explicit nthreads           -> elect(nthreads)
//       Why: an explicit request overrides the thread law.
//   R3  estimate at the core count is not four_step_large -> serial route
//       Why: only four_step_large has a threaded engine, so every other route runs serial.
//   R4  four_step_large             -> width from resolve_nthreads. A cold pool (is_cold) first
//                                      has to beat the serial line route, then takes the cap of
//                                      large_route_pool_cap
//       Why: a pool that lives for one transform pays its start, its cold wake and its join, and
//       more workers than the memory of the caller can feed do not pay.
//   R5  effort::measure             -> measure_route races the candidates of R6
//       Why: a timed answer costs plan time, so only effort::measure pays it.
//   R6  candidates                  -> the pick, then the chain, Rader and Bluestein
//       Why: a smooth length outside the catalog has one candidate, its chain (R8).
//   R7  tail race                   -> four_step_large against dif, challenger must win by a ratio
//       Why: a tie stays on the fallback, so timing noise does not flip the route.
//   R8  chain race                  -> race_dif_chains times the best chains of the election
//       Why: the chain prices are a model.
//
// select_route(size, nt):
//   S1  good_thomas_available       -> good_thomas
//       Why: nine sizes run faster as Good-Thomas than as the catalog codelet.
//   S2  cost_node_cell              -> cost_node (codelet loses to Bluestein on these cells)
//       Why: the catalog has a codelet there, and it is slower than Bluestein.
//   S3  is_codelet_catalog          -> codelet
//       Why: the catalog has one generated kernel per size.
//   S4  large_route_admits          -> four_step_large
//       Why: a large size is memory bound and the six-step split wins.
//   S5  is_11_smooth                -> iterative_dif, chain from dif_elected_chain
//       Why: the dif radix set covers 2, 3, 5, 7 and 11.
//   S6  otherwise                   -> cost_node
//       Why: the dif radix set does not cover a prime factor above 11, so the prices choose.
//
// large_route_admits(size, nt, cold_pool):
//   L1  nt > 1: bytes above large_route_threaded_bytes, large_shape_ok, and with a cold pool
//       per_call_pool_pays (not fits_l2_half)
//       Why: the pool wake needs work per thread, and a cold pool on an L2-resident array loses.
//   L2  nt == 1: bytes above large_route_serial_bytes (probe), large_shape_ok
//       Why: the line is a host property. effort::fast takes the middle rung, because the probe
//       costs more than a one-shot transform.
//   L3  large_shape_ok: serial needs a large power of two in the length, threaded a balanced
//       split, n1 | n2
//       Why: the strides of a large power of two collide in the cache sets of the dif chain. The
//       chain is faster without them.
//
// cost_node(n):
//   C1  cheapest of                 -> the elected dif chain, Rader (primes), Bluestein
//       Why: each engine has a closed-form price, and kConvCyc sets the chain against the others.
//   C2  price_build                 -> each price includes the build of the plan
//       Why: a one-shot plan pays its build once for each transform.
//   C3  line_dft::split_pays        -> lane_split in place of Bluestein
//       Why: two passes of full vectors do less work than two transforms of the pad.
//
// Engines:
//   B1  bluestein pad               -> bluestein_choose_pad (smooth, a multiple of 32)
//       Why: more passes of its chain then run whole vectors.
//   B2  pad inner transform         -> large_route_admits(pad, 1), else the dif chain
//       Why: the inner transform is a serial transform of the pad length.
//   F1  four_step_large split       -> large_plan_split (fused if n1 % W == 0 and n1 | n2, else
//                                      balanced)
//       Why: the fused shape skips one transpose.
//   D1  dif chain                   -> baked row, else live election
//       Why: a baked row skips the search at plan time.
//   K1  codelet radix               -> codelet_radix_for, peel from kernel_peel_radix
//       Why: a spilling butterfly loses, and a few lengths are measured exceptions.
//
// Threads (thread_pool.hpp):
//   T1  total below kThreadMinElems -> serial
//       Why: below that size the dispatch cost dominates.
//   T2  otherwise                   -> resolve_nthreads minimises modelled time
//       Why: a worker start costs a wake, so more threads is not always faster.
//   T3  nd, real, scalar, r2r and batch plans -> batch_thread_width, gate and lines from the caller
//       Why: one thread law serves every plan type, and the caller knows its own gate and lines.
//
// N-D (nd_plan.hpp):
//   N1  axis_dif_wanted             -> column dif candidate, else transposed
//       Why: a column pass avoids a transpose.
//   N2  col_codelet                 -> col_codelet_pays, catalog, len <= e2 cap, inner <= 64
//       Why: lengths 5, 6 and 7 do not pay, and the chain is faster on scalar columns.
//   N3  choose_line_route           -> col_dif if a tile fills half a vector and the run
//       has no scalar columns that a row codelet or the transpose beats, else transposed
//       Why: a narrower tile leaves most of each register empty.
//   N4  lane_route_wanted           -> lane route for narrow-register hosts
//       Why: the W-line chain skips the scatter, but 32 registers keep the per-line kernel fast.
//   N5  fuse_planes                 -> rank >= 3, no pool, plane in L2, array above L2
//       Why: below L2 the unfused chain stays resident.
//   N6  fast1d / fast2d / fast3d    -> bind a codelet or good_thomas kernel once
//       Why: the choice does not change between executes, so one bind serves them all.
//
// Real and r2r plans reuse R1..S6 through their c2c plans. long double plans take the scalar or
// dd engine (scalar_fft.hpp, dd_fft.hpp).

#include <admiral/admiral.hpp>

#include <admiral/detail/config.hpp>

#include "cxx_compat.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <variant>
#include <vector>

#include "bluestein.hpp"
#include "dif_driver.hpp"
#include "four_step_large.hpp"
#include "good_thomas.hpp"
#include "math.hpp"
#include "rader.hpp"
#include "scratch.hpp"
#include "thread_pool.hpp"
#include "twiddles.hpp"
#include "vecpass.hpp"

#include "macros.hpp"

namespace admiral::detail {

// True when the pool of a plan lives for one transform, so its start and join are in its price.
[[nodiscard]] constexpr bool is_cold(pool_price pp, admiral::effort eff) {
    return pp == pool_price::cold || (pp == pool_price::by_effort && eff == admiral::effort::fast);
}

template<typename T>
class plan_impl {
    friend struct route_census_access; // test/transforms/test_route_census.cpp reads route_plan

public:
    enum class route_kind {
        codelet,
        iterative_dif,
        four_step_large,
        rader,
        bluestein,
        good_thomas,
        lane_split
    };

    struct measured_choice {
        route_kind route;
        dif_factor_plan dif_chain;
    };

    // Dispatches. derived: four_step_large_plan runs two parallel loops.
    static constexpr std::size_t kLargeDispatches = 2;

    static constexpr bool good_thomas_available(std::size_t n) noexcept {
        return good_thomas_catalog::available<T>(n);
    }

    static constexpr bool route_available(route_kind rk, std::size_t size) {
        switch (rk) {
        case route_kind::codelet:           return is_codelet_catalog(size);
        case route_kind::good_thomas:       return good_thomas_available(size);
        case route_kind::iterative_dif:
            return dif_chain_supported(size);
        case route_kind::four_step_large:   return choose_large_split(size).valid();
        case route_kind::rader:             return rader_supported(size);
        // Pad 2N-1 makes N == 2 a radix-3 inner transform, not bit-exact where codelet and
        // iterative_dif are, and nothing needs it there: codelet covers 2, the dif chain covers 1.
        case route_kind::bluestein:         return size > 2;
        case route_kind::lane_split:
            return line_dft<T>::split(size) != 0;
        }
        ADM_UNREACHABLE();
    }

private:
    struct codelet_state {};
    struct good_thomas_state {};
    struct dif_state {
        dif_twiddle_set<T> tw;
    };
    // The largest route states live on the heap. Inline, bluestein_plan would set the
    // size of every plan_impl, and a per-call plan above glibc's tcache limit (1032 bytes)
    // takes the slow malloc path on each numpy call.
    using four_step_large_box = std::unique_ptr<four_step_large_plan<T>>;
    using rader_box = std::unique_ptr<rader_plan<T>>;
    using bluestein_box = std::unique_ptr<bluestein_plan<T>>;
    using lane_split_box = std::unique_ptr<line_dft<T>>;
    using route_state = std::variant<codelet_state, good_thomas_state, dif_state,
                                     four_step_large_box, rader_box, bluestein_box, lane_split_box>;

    struct M {
        std::size_t size;
        bool is_forward;
        route_kind route;
        route_state st;
        std::unique_ptr<thread_pool> pool;
        // Per-call dispatch bound at build: the route and the direction never change after
        // construction, so the variant visit, the direction branch and the runtime codelet
        // jump table move to plan time (codelet_fn is the same idiom as nd's fast1d).
        codelet_fn_t<T> codelet = nullptr;
        // The inverse codelet with the scale on its loads, else null.
        codelet_scaled_fn_t<T> codelet_s = nullptr;
        void (*run)(const plan_impl&, const std::complex<T>*, std::complex<T>*, T,
                    std::complex<T>*) = nullptr;
        void (*run_many)(const plan_impl&, std::complex<T>*, std::size_t, std::size_t,
                         T) = nullptr;
        // A cold pool price on a width the plan chose (nthreads 0), at a size that can thread.
        bool staged_cold = false;
        admiral::effort eff = admiral::effort::estimate;
    } m;

    [[nodiscard]] static std::unique_ptr<thread_pool> make_route_pool(std::size_t nthreads,
                                                                      std::size_t size,
                                                                      route_kind rk, bool pin,
                                                                      bool cold = false) {
        return (nthreads > 1 && size > 1 && rk == route_kind::four_step_large)
                   ? std::make_unique<thread_pool>(nthreads, pin, cold)
                   : nullptr;
    }

public:

    plan_impl(std::size_t size, bool is_forward, route_kind forced, std::size_t nthreads = 1,
              bool pin = false);

    // race_rows: the lines, one after the other, that effort::measure times each candidate on.
    plan_impl(std::size_t size, bool is_forward, std::size_t nthreads = 1,
              const dif_factor_plan* dif_override = nullptr,
              admiral::effort eff = admiral::effort::estimate, bool pin = false,
              portable_trig::turns_memo* memo = nullptr, pool_price pp = pool_price::by_effort,
              std::size_t race_rows = 1);

    // True for a plan with a cold pool price whose warm form has another width or route. It
    // routes the plan again, so the caller asks it only once the plan runs a second time.
    [[nodiscard]] bool wants_warm() const {
        if (!m.staged_cold)
            return false;
        const routed_plan w = route_plan(m.size, m.is_forward, 0, nullptr, m.eff, false);
        return w.ch.route != m.route || w.nthreads != pool_size(m.pool.get());
    }

    // Puts the idle workers of the pool to sleep (thread_pool::rest).
    void rest() const {
        if (m.pool)
            m.pool->rest();
    }

private:
    struct routed_plan {
        measured_choice ch;
        std::size_t nthreads;
        const dif_factor_plan* dif_override;
    };

    plan_impl(std::size_t size, bool is_forward, routed_plan rp, bool pin,
              portable_trig::turns_memo* memo = nullptr, bool cold = false);
    plan_impl(std::size_t size, bool is_forward, std::size_t nthreads,
              const dif_factor_plan* dif_override, measured_choice choice)
        : plan_impl(size, is_forward, routed_plan{choice, nthreads, dif_override}, false) {}

public:
    static double large_work_cyc(std::size_t size) {
        const large_split sp = choose_large_split(size);
        return sp.valid() ? double(sp.n1) * line_work_cyc<T>(sp.n2) +
                                double(sp.n2) * line_work_cyc<T>(sp.n1)
                          : line_work_cyc<T>(size);
    }

    // The width of the large route on a reused pool. Its first pass has one work item for each W
    // rows of n1, so at f32 2^17 with 16 lanes it has work for 16 threads only.
    static std::size_t large_width(std::size_t size, double worker_cyc = 0.0) {
        constexpr std::size_t W = xsimd::batch<T>::size;
        return resolve_nthreads(0, size, kLargeDispatches, large_work_cyc(size), 0, 0, 0.0,
                                worker_cyc, (large_plan_split<T>(size).n1 + W - 1) / W);
    }

    // The large work that the verdict of a cold pool prices against the line work. A buffer of
    // less than the L2 keeps the line route in its L2, and there the transposes and the workspace
    // of the large route cost about as much as its leaves. Ratio. measured: Rome, Genoa, Icelake,
    // 2026-12-13: 1.3 to 3.7 times the work of the line route, where large_work_cyc gives 1.13.
    static double cold_work_cyc(std::size_t size) {
        const bool in_l2 = size * sizeof(std::complex<T>) < cpu_cache().l2;
        return (in_l2 ? 2.0 : 1.0) * large_work_cyc(size);
    }

private:
    static routed_plan route_plan(std::size_t size, bool is_forward, std::size_t nthreads,
                                  const dif_factor_plan* dif_override, admiral::effort eff,
                                  bool cold, std::size_t race_rows = 1) {
        const bool measured_eff = eff == admiral::effort::measure;
        const bool price_build = eff == admiral::effort::fast;
        if (size == 0) ADM_UNLIKELY return {measured_choice{}, 1, dif_override};
        if (dif_override) return {measured_choice{route_kind::iterative_dif, {}}, nthreads, dif_override};
        const auto estimate = [&](std::size_t nt) {
            measured_choice ch{};
            ch.route = select_route(size, nt, &ch.dif_chain, price_build, cold);
            if (ch.route == route_kind::iterative_dif && ch.dif_chain.count == 0)
                ch.dif_chain = detail::dif_elected_chain<T>(size);
            return ch;
        };
        const auto elect = [&](std::size_t nt) {
            return measured_eff ? measure_route(size, is_forward, nt, race_rows) : estimate(nt);
        };
        if (nthreads != 0) return {elect(nthreads), nthreads, dif_override};
        const std::size_t P = resolve_nthreads(0);
        const measured_choice route_est = estimate(P);
        if (route_est.route != route_kind::four_step_large) {
            // Auto resolved to serial, so elect at that width. Returning the P-wide estimate
            // would downgrade effort::measure to effort::estimate on every non-large route.
            return {measured_eff ? elect(1) : route_est, 1, dif_override};
        }
        // A cold pool has its start, its cold first dispatch and its join in the price of the
        // verdict: threads or serial. Serial is the line route, so the line work is the time to
        // beat, not the serial large route. The width is that of the warm law plus
        // kPerCallWorkerCyc for each worker. The priced law gives too narrow a width: the cold
        // streaming of a first transform, which the in-cache work model omits, falls with nt
        // faster than the price of the pool grows. The cap takes one buffer.
        std::size_t nt = large_width(size, cold ? kPerCallWorkerCyc : 0.0);
        if (cold) {
            const std::size_t bytes = size * sizeof(std::complex<T>);
            nt = resolve_nthreads(0, size, kLargeDispatches, cold_work_cyc(size), 0, bytes,
                                  line_work_cyc<T>(size)) > 1
                     ? large_route_pool_cap(bytes, nt)
                     : 1;
        }
        const measured_choice ch = elect(nt);
        if (ch.route != route_kind::four_step_large)
            return {ch, 1, dif_override};
        return {ch, nt, dif_override};
    }

    void emplace_route_state(std::size_t size, bool is_forward, const dif_factor_plan* dif_override,
                             portable_trig::turns_memo* memo = nullptr) {
        switch (m.route) {
        case route_kind::codelet:
            m.codelet = is_forward ? codelet_fn<T, true>(size) : codelet_fn<T, false>(size);
            if (!is_forward) m.codelet_s = codelet_scaled_fn<T>(size);
            break;
        case route_kind::good_thomas:
            m.st.template emplace<good_thomas_state>();
            break;
        case route_kind::iterative_dif:
            m.st.template emplace<dif_state>(dif_state{
                build_dif_twiddle_set<T>(size, dif_override, true, memo, is_forward, !is_forward)});
            break;
        case route_kind::four_step_large:
            m.st = std::make_unique<four_step_large_plan<T>>(size, is_forward);
            break;
        case route_kind::rader:
            m.st = std::make_unique<rader_plan<T>>(size, is_forward);
            break;
        case route_kind::bluestein:
            m.st = std::make_unique<bluestein_plan<T>>(size, is_forward);
            break;
        case route_kind::lane_split:
            m.st = std::make_unique<line_dft<T>>(size);
            break;
        }
        // One plan-time visit per build replaces the per-call visit and direction branch.
        // The codelet route never reaches m.run: execute and execute_many return before it.
        m.run = std::visit([&](const auto& st) -> decltype(m.run) {
            using S = std::decay_t<decltype(st)>;
            if constexpr (std::is_same_v<S, codelet_state>)
                return nullptr;
            else
                return is_forward ? &run_route<S, true> : &run_route<S, false>;
        }, m.st);
        m.run_many = std::visit([&](const auto& st) -> decltype(m.run_many) {
            using S = std::decay_t<decltype(st)>;
            if constexpr (std::is_same_v<S, codelet_state>)
                return nullptr;
            else
                return is_forward ? &run_route_many<S, true> : &run_route_many<S, false>;
        }, m.st);
    }

public:
    void execute(span<std::complex<T>> data, T fct = T(1)) const;

    // ws: ws_elems() elements of workspace, else null and the threaded large route allocates its
    // own. The nd plan that owns this plan lends its arena, so a reused plan allocates nothing.
    void execute(const std::complex<T>* src, std::complex<T>* dst, T fct = T(1),
                 std::complex<T>* ws = nullptr) const;

    void execute_many(std::complex<T>* data, std::size_t n, std::size_t stride, T fct = T(1)) const;

private:
    // Plan-time-bound route entries (the variant alternative and the direction are template
    // parameters, so each bound pointer is one direct dispatch with no per-call visit).
    template<typename S, bool Forward>
    static void run_route(const plan_impl& p, const std::complex<T>* in, std::complex<T>* out,
                          T fct, std::complex<T>* ws) {
        if constexpr (std::is_same_v<S, four_step_large_box>)
            p.execute_route<Forward>(std::get<S>(p.m.st), in, out, fct, p.m.pool.get(), ws);
        else
            p.execute_route<Forward>(std::get<S>(p.m.st), in, out, fct);
    }

    template<typename S, bool Forward>
    static void run_route_many(const plan_impl& p, std::complex<T>* data, std::size_t n,
                               std::size_t stride, T fct) {
        for (std::size_t r = 0; r < n; ++r) {
            std::complex<T>* q = data + r * stride;
            if constexpr (std::is_same_v<S, four_step_large_box>)
                p.execute_route<Forward>(std::get<S>(p.m.st), q, q, fct, p.m.pool.get());
            else
                p.execute_route<Forward>(std::get<S>(p.m.st), q, q, fct);
        }
    }

public:

    [[nodiscard]] std::size_t size() const noexcept { return m.size; }
    [[nodiscard]] bool is_forward() const noexcept { return m.is_forward; }
    [[nodiscard]] route_kind route() const noexcept { return m.route; }
    // Elements of the workspace that execute takes as `ws` or allocates, else 0.
    [[nodiscard]] std::size_t ws_elems() const noexcept {
        return m.route == route_kind::four_step_large && fsl_ws_engaged(m.pool.get()) ? m.size : 0;
    }

    [[nodiscard]] const char* route_name() const noexcept {
        switch (m.route) {
        case route_kind::good_thomas:               return "good_thomas";
        case route_kind::codelet:           return "codelet";
        case route_kind::iterative_dif:
            return "iterative_dif";
        case route_kind::four_step_large:   return "four_step_large";
        case route_kind::rader:             return "rader";
        case route_kind::bluestein:         return "bluestein";
        case route_kind::lane_split:
            return "lane_split";
        }
        ADM_UNREACHABLE();
    }

private:
    struct race_list {
        route_kind route[4];
        std::size_t count = 0;
        bool tail = false;
    };

    static race_list race_routes(std::size_t size, std::size_t nthreads, route_kind fallback);

    static measured_choice measure_route(std::size_t size, bool is_forward, std::size_t nthreads,
                                         std::size_t rows);

    template<typename TimePlan>
    static void race_dif_chains(std::size_t size, bool is_forward, std::size_t nthreads,
                                const dif_chain_list& chain_cands, measured_choice& pick,
                                TimePlan& time_plan, std::size_t& raced);

    friend class bluestein_plan<T>; // reads large_route_admits for the inner transform

    // The serial line is measured, not constant: large_route_serial_bytes resolves the
    // injected override (tests), then the cached probe answer, running the probe once per
    // process on first consultation. The probe makes this nt-variant and admits-variant
    // non-constexpr; route_available never consults the line, so no constant-evaluated
    // call site moves.
    static std::size_t large_route_serial_bytes(bool price_build = false) {
        // The middle rung costs 1.03 of the probed route on the mean, and the probe 150 ms.
        if (price_build)
            return detail::large_route_serial_line(1);
        constexpr std::size_t elem = sizeof(std::complex<T>);
        if (const std::size_t ov = detail::large_route_serial_override(elem)) return ov;
        // No guard of a static here: a fork by another thread would copy it to the child closed.
        static std::atomic<std::size_t> line{0};
        std::size_t v = line.load(std::memory_order_relaxed);
        if (v == 0) ADM_UNLIKELY {
            const std::size_t probed = probe_large_route_serial();
            // Two threads can probe at the same time. All calls return the first answer.
            if (line.compare_exchange_strong(v, probed, std::memory_order_relaxed))
                v = probed;
        }
        return v;
    }

    static std::size_t large_route_bytes(std::size_t nthreads) {
        if (nthreads > 1)
            return large_route_threaded_bytes(sizeof(std::complex<T>), nthreads,
                                              resolve_nthreads(0));
        return large_route_serial_bytes();
    }

    // The shapes four_step_large wins on. Serial: the power of two in the length holds at least the
    // lowest rung of the probe. Threaded: a balanced split with n1 | n2. measured: Rome, Icelake,
    // Genoa, 2026-12-25, serial, 267 lengths from 2 to 512 MiB, four loads of the node: this shape
    // and the probed line take 1.010 of the time of the better route on the mean and 1.53 at most.
    // The mean is 1.014 with half the factor, 1.009 with twice the factor, 1.014 with powers of two
    // alone and 1.016 with the dif chain alone.
    static bool large_shape_ok(std::size_t size, std::size_t nthreads) {
        constexpr std::size_t elem = sizeof(std::complex<T>);
        if (nthreads <= 1)
            return (size & (~size + 1)) * elem > detail::kLargeRouteSerialMinBytes &&
                   is_11_smooth(size);
        const large_split sp = choose_large_split(size);
        return sp.valid() && sp.n2 % sp.n1 == 0;
    }

    static bool large_route_admits(std::size_t size, std::size_t nthreads, bool cold_pool = false,
                                   bool price_build = false) {
        const std::size_t bytes = size * sizeof(std::complex<T>);
        // The threaded line needs no probe, so it rejects a small length before the split.
        if (nthreads > 1)
            return bytes > large_route_bytes(nthreads) && large_shape_ok(size, nthreads) &&
                   (!cold_pool || per_call_pool_pays(bytes));
        // The shape test comes first, so only a length that can take the route runs the probe. No
        // plan below the probe floor does.
        return large_shape_ok(size, 1) && bytes > large_route_serial_bytes(price_build);
    }

    // Runs the serial dif-vs-four_step_large ladder on this host. The probe is bounded by
    // construction (3 rungs, kLargeRouteProbeRuns runs per arm per rung). Public as
    // the probe's test entry point; the lazy path goes through large_route_serial_bytes.
public:
    ADM_NOINLINE static std::size_t probe_large_route_serial();
private:
    // Capability, not policy: any chain the tape can run (the election policy lives in
    // select_route), so forced chains stay testable at admitted sizes.
    [[nodiscard]] static bool dif_chain_supported(std::size_t size) {
        return is_11_smooth(size) ||
               detail::dif_chain_shape_ok<T>(size, detail::dif_elected_chain<T>(size));
    }

    // Data, not a rule: the codelet loses to Bluestein on these prime lengths, so they take the
    // cost node. The lengths are in route_data.hpp.
    static constexpr bool cost_node_cell(std::size_t size) {
        if constexpr (sizeof(T) == 4)
            return size == kF32CostNodeAny ||
                   (size == kF32CostNodeAtWidth && xsimd::batch<T>::size == kF32CostNodeWidth);
        return false;
    }

    // The route of a length with a prime factor above 11: the cheapest of Bluestein, Rader and the
    // dif chain. Where Bluestein wins, a cheaper lane split takes its place. With price_build
    // each price includes the build of the plan. When the chain wins, *dif_out gets it.
    static route_kind cost_node(std::size_t size, dif_factor_plan* dif_out, bool price_build) {
        route_kind best = route_kind::bluestein;
        double cost = bluestein_cost<T>(size, price_build);
        const auto cheaper = [&](double c, route_kind rk) {
            if (c >= cost)
                return false;
            cost = c;
            best = rk;
            return true;
        };
        if (rader_supported(size))
            cheaper(rader_cost<T>(size, price_build), route_kind::rader);
        const dif_factor_plan chain = detail::dif_elected_chain<T>(size);
        if (detail::dif_chain_shape_ok<T>(size, chain) &&
            cheaper(detail::dif_chain_cost<T>(size, chain, price_build),
                    route_kind::iterative_dif) &&
            dif_out != nullptr)
            *dif_out = chain;
        if (best == route_kind::bluestein && line_dft<T>::split_pays(size))
            return route_kind::lane_split;
        return best;
    }

    // The route of one length, one decision list for every n: the first rule that matches wins.
    static route_kind select_route(std::size_t size, std::size_t nthreads,
                                   dif_factor_plan* dif_out = nullptr, bool price_build = false,
                                   bool cold_pool = false) {
        // Input (sizeof T, W, regs): the length is a registered Good-Thomas shape.
        if (good_thomas_available(size))
            return route_kind::good_thomas;
        if (cost_node_cell(size))
            return cost_node(size, dif_out, price_build);
        // Input: the codelet catalog, one straight-line pass.
        if (is_codelet_catalog(size))
            return route_kind::codelet;
        // Input: the probed serial line, or L2 and the pool width threaded. The catalog
        // sizes above sit far under every line, so they skip this test.
        if (large_route_admits(size, nthreads, cold_pool, price_build))
            return route_kind::four_step_large;
        // Input (sizeof T, W, regs): an 11-smooth length takes the elected chain, baked or
        // from the DP.
        if (is_11_smooth(size)) {
            if (dif_out != nullptr)
                *dif_out = detail::dif_elected_chain<T>(size);
            return route_kind::iterative_dif;
        }
        return cost_node(size, dif_out, price_build);
    }

    template<bool Forward>
    void execute_route(const good_thomas_state&, const std::complex<T>* in,
                       std::complex<T>* out, T fct) const {
        // The inverse gather takes the scale: a scale < 1 after the transform lets a finite
        // output overflow inside it.
        if constexpr (!Forward) {
            if (fct != T(1)) return good_thomas_run<T, false>(in, out, m.size, fct);
        }
        good_thomas_run<T, Forward>(in, out, m.size);
        apply_scale(out, fct);
    }

    template<bool Forward>
    void execute_route(const dif_state& st, const std::complex<T>* in,
                       std::complex<T>* out, T fct) const {
        dif_execute_in_place<T, Forward>(in, out, m.size, st.tw, fct);
    }

    template<bool Forward>
    void execute_route(const four_step_large_box& fsl, const std::complex<T>* in,
                       std::complex<T>* out, T fct, thread_pool* pool = nullptr,
                       std::complex<T>* ws = nullptr) const {
        fsl->execute(in, out, fct, pool, ws);
    }

    template<bool Forward>
    void execute_route(const rader_box& rp, const std::complex<T>* in,
                       std::complex<T>* out, T fct) const {
        rp->execute(in, out);
        apply_scale(out, fct);
    }

    template<bool Forward>
    void execute_route(const bluestein_box& bp, const std::complex<T>* in,
                       std::complex<T>* out, T fct) const {
        bp->execute(in, out, fct);
    }

    template<bool Forward>
    void execute_route(const lane_split_box& ls, const std::complex<T>* in, std::complex<T>* out,
                       T fct) const {
        ls->template execute<Forward>(in, out, fct);
    }

    void apply_scale(std::complex<T>* out, T fct) const {
        if (fct != T(1)) scale_inplace(out, m.size, fct);
    }
};

template<typename T>
plan_impl<T>::plan_impl(std::size_t size, bool is_forward, route_kind forced,
                        std::size_t nthreads, bool pin)
    : m{size, is_forward, forced, {},
        make_route_pool(nthreads, size, forced, pin)}
{
    if (size == 0) ADM_UNLIKELY
        throw size_error("Plan size must be greater than 0");
    if (!route_available(forced, size)) ADM_UNLIKELY
        throw unsupported_error("force-route: kernel unavailable for this size/precision");
    emplace_route_state(size, is_forward, nullptr);
}

template<typename T>
plan_impl<T>::plan_impl(std::size_t size, bool is_forward, std::size_t nthreads,
                        const dif_factor_plan* dif_override, admiral::effort eff, bool pin,
                        portable_trig::turns_memo* memo, pool_price pp, std::size_t race_rows)
    : plan_impl(size, is_forward,
                route_plan(size, is_forward, nthreads, dif_override, eff, is_cold(pp, eff),
                           race_rows),
                pin, memo, is_cold(pp, eff)) {
    // Less than kThreadMinElems is serial at each price. A forced chain has no warm form.
    m.staged_cold = pp == pool_price::cold && nthreads == 0 && size >= kThreadMinElems &&
                    dif_override == nullptr;
    m.eff = eff;
}

template<typename T>
plan_impl<T>::plan_impl(std::size_t size, bool is_forward, routed_plan rp, bool pin,
                        portable_trig::turns_memo* memo, bool cold)
    : m{size,
        is_forward,
        rp.ch.route,
        {},
        make_route_pool(rp.nthreads, size, rp.ch.route, pin, cold)} {
    if (size == 0) ADM_UNLIKELY {
        throw size_error("Plan size must be greater than 0");
    }
    if (rp.dif_override) {
        std::size_t cover = 1;
        for (std::size_t p = 0; p < rp.dif_override->count; ++p) {
            const std::size_t r = (*rp.dif_override)[p];
            if (r == 0 || cover > size / r) ADM_UNLIKELY
                throw unsupported_error("forced dif: chain overflows or does not multiply to size");
            cover *= r;
        }
        if (cover != size) ADM_UNLIKELY
            throw unsupported_error("forced dif: chain does not multiply to size");
    }
    const dif_factor_plan* chain =
        rp.dif_override != nullptr        ? rp.dif_override
        : rp.ch.dif_chain.count != 0 ? &rp.ch.dif_chain
                                     : nullptr;
    emplace_route_state(size, is_forward, chain, memo);
}

// Repetitions. measured: Rome, Icelake, 2026-12-22. 1 to 10 tie.
inline constexpr std::size_t kMeasureReps = 5;
// Ns. derived: the clock resolution floor, about the cost of one steady_clock::now().
inline constexpr std::chrono::nanoseconds::rep kMeasureMinNs = 50;
// Ns. measured: Rome, Icelake, 2026-12-22. 500 to 16000 tie.
inline constexpr std::chrono::nanoseconds::rep kMeasureSampleNs = 4000;
// Ns. measured: Rome, Icelake, 2026-12-22. 0.2 ms to 20 ms tie.
inline constexpr std::chrono::nanoseconds::rep kMeasureLongNs = 2'000'000;
[[nodiscard]] constexpr std::size_t measure_batch(std::chrono::nanoseconds::rep one_ns) {
    if (one_ns >= kMeasureSampleNs) return 1;
    return std::size_t(kMeasureSampleNs / (std::max)(one_ns, std::chrono::nanoseconds::rep{1})) + 1;
}
// Ratio. measured: Rome, Icelake, 2026-12-22. 1.1 to 2 tie in the pick. No early stop costs up to
// 35% of the build.
inline constexpr double kMeasureRejectRatio = 1.25;
// A core that starts wide vector code runs it at about a third of its speed until its power control
// allows more. measured: Icelake, 2026-12-24, the first 50 to 80 us.
inline constexpr std::chrono::microseconds kMeasureWarm{200};
inline constexpr double kMeasureInf = 1e300;

template<typename T>
typename plan_impl<T>::race_list plan_impl<T>::race_routes(std::size_t size, std::size_t nthreads,
                                                           route_kind fallback) {
    race_list out;
    const auto offer = [&](route_kind rk) {
        route_kind* const end = out.route + out.count;
        if (route_available(rk, size) && std::find(out.route, end, rk) == end)
            out.route[out.count++] = rk;
    };
    offer(fallback);
    // The other side of the large node, raced with a margin: the line only gates. Serially
    // that is dif wherever the probed line admitted four_step_large; below the line racing
    // would only charge the dif arm its per-call scratch faults and elect four_step_large
    // where the chain wins. Threaded it is every length outside the catalog whose split runs
    // threaded: the threaded law has known misses on both sides that the race recovers
    // (four_step_large.hpp).
    const bool catalog = is_codelet_catalog(size) || good_thomas_available(size);
    out.tail = nthreads > 1 ? !catalog && large_shape_ok(size, nthreads)
                            : fallback == route_kind::four_step_large;
    if (out.tail) {
        offer(fallback == route_kind::four_step_large ? route_kind::iterative_dif
                                                      : route_kind::four_step_large);
    } else if (catalog || !is_11_smooth(size)) {
        offer(route_kind::iterative_dif);
        offer(route_kind::rader);
        offer(route_kind::bluestein);
        offer(route_kind::lane_split);
    }
    return out;
}

template<typename T>
typename plan_impl<T>::measured_choice
plan_impl<T>::measure_route(std::size_t size, bool is_forward, std::size_t nthreads,
                            std::size_t rows) {
    const route_kind fallback = select_route(size, nthreads);
    using clock = std::chrono::steady_clock;

    measured_choice pick{fallback, {}};
    const race_list race = race_routes(size, nthreads, fallback);
    const std::size_t nc = race.count;
    const route_kind* const cands = race.route;
    const bool tail_race = race.tail;

    const dif_chain_list chain_cands =
        fallback == route_kind::iterative_dif ? dif_chain_candidates<T>(size) : dif_chain_list{};
    bool race_chains = false;
    for (std::size_t i = 0; i < chain_cands.count && !race_chains; ++i)
        race_chains = detail::dif_chain_shape_ok<T>(size, chain_cands[i]);

    if (nc < 2 && !race_chains) return pick;

    // dif_execute_in_place takes two scratch buffers where out is span_align aligned, else four,
    // and the fastest chain differs between the two forms. The race times the first form.
    std::vector<std::complex<T>, xsimd::aligned_allocator<std::complex<T>, span_align<T>>> in(
        size * rows), out(size * rows);
    for (std::size_t i = 0; i < in.size(); ++i)
        in[i] = {T(0.5 * int(i % 7) - 1), T(0.25 * int(i % 5) - 0.5)};

    double unit = kMeasureInf;
    std::size_t raced = 0;
    const auto have_budget = [&] { return raced < kDifCandidates; };

    double best_ns = kMeasureInf;
    // The trials run at the scale that numpy passes: 1 forward, 1 / size inverse.
    const T scale = default_transform_fct<T>(is_forward, size);
    const auto run = [&](const plan_impl<T>& trial) {
        for (std::size_t at = 0; at < in.size(); at += size)
            trial.execute(in.data() + at, out.data() + at, scale);
    };
    clock::time_point warm{}; // the first trial runs until this time before its first probe
    const auto time_plan = [&](plan_impl<T>& trial) {
        if (warm == clock::time_point{})
            warm = clock::now() + kMeasureWarm;
        do
            run(trial);
        while (clock::now() < warm);
        const auto probe = [&] {
            const auto a = clock::now();
            run(trial);
            return std::chrono::nanoseconds(clock::now() - a).count();
        };
        // One execute of a large length costs milliseconds, so a warm-up plus five
        // reps is seconds of plan time per candidate at 2^24. Past kMeasureLongNs the probe IS
        // the sample: the routes there differ by more than their own spread. Below it the loop
        // runs one warm-up and one probe before the reps.
        auto one_ns = probe();
        const bool cheap = one_ns < kMeasureLongNs;
        if (cheap)
            one_ns = probe();
        const std::size_t inner = measure_batch(one_ns);
        const double u = unit;
        double best = cheap ? kMeasureInf : double((std::max)(one_ns, kMeasureMinNs));
        unit = (std::min)(unit, best);
        for (std::size_t r = 0; cheap && r < kMeasureReps; ++r) {
            const auto a = clock::now();
            for (std::size_t k = 0; k < inner; ++k)
                run(trial);
            const auto span = std::chrono::nanoseconds(clock::now() - a).count();
            best = (std::min)(best, double((std::max)(span, kMeasureMinNs)) / double(inner));
            unit = (std::min)(unit, best);
            if (r > 0 && best > u * kMeasureRejectRatio)
                break;
        }
        ++raced;
        return best;
    };

    for (std::size_t c = 0; nc > 1 && c < nc && have_budget(); ++c) {
        plan_impl<T> trial(size, is_forward, cands[c], nthreads);
        const double ns = time_plan(trial);
        // The tail race re-checks the probed line; it does not re-open the election. The
        // challenger takes the line's answer only by kMeasureRejectRatio, the bar the rep
        // loop's early break already uses: a bare argmin flips to the dif arm on one noisy
        // sample past the serial line.
        const bool better = tail_race ? ns * kMeasureRejectRatio < best_ns : ns < best_ns;
        if (better) { best_ns = ns; pick.route = cands[c]; }
    }

    if (pick.route == route_kind::iterative_dif && race_chains)
        race_dif_chains(size, is_forward, nthreads, chain_cands, pick, time_plan, raced);
    return pick;
}

// The dif-chain race past the route race: candidates, rotations, permutations of
// pick.dif_chain, each timed through the same probe/budget protocol as the route race.
template<typename T>
template<typename TimePlan>
ADM_ALWAYS_INLINE void plan_impl<T>::race_dif_chains(std::size_t size, bool is_forward, std::size_t nthreads,
                                   const dif_chain_list& chain_cands, measured_choice& pick,
                                   TimePlan& time_plan, std::size_t& raced) {
    const auto have_budget = [&] { return raced < kDifCandidates; };
    raced = 0;
    double chain_best = kMeasureInf;
    // A rotation or permutation can equal a chain that was timed already.
    std::vector<dif_factor_plan> timed;
    const auto race = [&](const dif_factor_plan& chain) {
        if (!detail::dif_chain_shape_ok<T>(size, chain)) return;
        for (const dif_factor_plan& t : timed)
            if (t.count == chain.count &&
                std::equal(t.radices.begin(),
                           t.radices.begin() + static_cast<std::ptrdiff_t>(t.count),
                           chain.radices.begin()))
                return;
        timed.push_back(chain);
        plan_impl<T> trial(size, is_forward, nthreads, nullptr,
                           measured_choice{route_kind::iterative_dif, chain});
        const double ns = time_plan(trial);
        if (ns < chain_best) {
            chain_best = ns;
            pick.dif_chain = chain;
        }
    };
    for (std::size_t i = 0; i < chain_cands.count && have_budget(); ++i)
        race(chain_cands[i]);
    raced = 0;
    dif_factor_plan perm = pick.dif_chain;
    for (std::size_t s = 1; s < perm.count && have_budget(); ++s) {
        std::rotate(perm.radices.begin(), perm.radices.begin() + 1,
                    perm.radices.begin() + static_cast<std::ptrdiff_t>(perm.count));
        race(perm);
    }
    std::sort(perm.radices.begin(),
              perm.radices.begin() + static_cast<std::ptrdiff_t>(perm.count));
    while (have_budget() &&
           std::next_permutation(
               perm.radices.begin(),
               perm.radices.begin() + static_cast<std::ptrdiff_t>(perm.count)))
        race(perm);
}

// The serial-line probe: finds the byte count above which serial four_step_large beats the dif
// chain on this host. Input: none. Output: the line in bytes.
// Needed by large_route_serial_bytes, which runs it once per process and precision.
// large_route_first_fs picks the rungs, at most two. Per rung: build both forced plans once, then
// kLargeRouteProbeRuns runs per arm, min per arm. An arm that throws leaves the ladder to dif.
template<typename T>
std::size_t plan_impl<T>::probe_large_route_serial() {
    constexpr std::size_t elem = sizeof(std::complex<T>);
    const auto dif_side = [&](std::size_t rung) {
        const std::size_t n = detail::kLargeRouteProbeLadder[rung] / elem;
        // Each run is one transform out of place and one in place, because the input is one more
        // array in the cache and can turn the winner. measured: Icelake, 2026-12-25, four_step over
        // dif at 16 MiB f64: 1.09 out of place and 0.90 in place. Zeros stay zero in repeated
        // passes, so no FP flag reaches the caller. Both arrays sit 16 bytes after an aligned
        // address, as glibc returns a large array. The offset picks the winner near the line too.
        // measured: SPR, 2026-12-24, four_step over dif at 8 MiB: f32 0.86 aligned and 1.24 here,
        // f64 0.98 and 1.16.
        std::vector<std::complex<T>, xsimd::aligned_allocator<std::complex<T>, span_align<T>>>
            store(2 * n + 16 / elem);
        const std::complex<T>* const in = store.data() + 16 / elem;
        std::complex<T>* const out = store.data() + 16 / elem + n;
        plan_impl<T> dif(n, true, route_kind::iterative_dif, 1);
        plan_impl<T> fs(n, true, route_kind::four_step_large, 1);
        const auto time = [&](const plan_impl<T>& p) {
            const auto t0 = std::chrono::steady_clock::now();
            p.execute(in, out);
            p.execute(out, out);
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        double bd = time(dif), bf = time(fs);
        for (int run = 1; run < detail::kLargeRouteProbeRuns; ++run) {
            bd = (std::min)(bd, time(dif));
            bf = (std::min)(bf, time(fs));
        }
        // No tie band: a wrong pick at a true tie costs nothing, and a band keeps the slower route.
        // measured: Rome, 2026-12-24, f32 at 8 MiB: the probe reads 0.94 to 0.96, the plans 0.83.
        return bf >= bd;
    };
    std::size_t first_fs = detail::kLargeRouteProbeLadder.size();
    try {
        first_fs = detail::large_route_first_fs(dif_side);
    } catch (...) {
        // No memory for the probe: dif keeps all lengths.
    }
    return detail::large_route_serial_line(first_fs);
}

template<typename T>
void plan_impl<T>::execute(span<std::complex<T>> data, T fct) const {
    if (data.size() != m.size) ADM_UNLIKELY {
        throw size_error("Data size doesn't match plan size");
    }
    execute(data.data(), data.data(), fct);
}

template<typename T>
ADM_HOT void plan_impl<T>::execute(const std::complex<T>* src, std::complex<T>* dst, T fct,
                                   std::complex<T>* ws) const {
    if (m.size == 1) ADM_UNLIKELY { *dst = *src * fct; return; }
    // The codelet route, with the dispatch already bound at build (m.codelet).
    if (m.route == route_kind::codelet) {
        run_codelet(m.codelet, m.codelet_s, src, dst, m.size, fct);
        return;
    }
    m.run(*this, src, dst, fct, ws);
}

template<typename T>
void plan_impl<T>::execute_many(std::complex<T>* data, std::size_t n, std::size_t stride,
                                T fct) const {
    if (m.size == 1) ADM_UNLIKELY {
        for (std::size_t r = 0; r < n; ++r) data[r * stride] *= fct;
        return;
    }
    if (batch_takes_codelet(m.size)) {
        if (m.is_forward) codelet_dispatch_many<T, true >(data, n, stride, m.size, fct);
        else              codelet_dispatch_many<T, false>(data, n, stride, m.size, fct);
        return;
    }
    m.run_many(*this, data, n, stride, fct);
}

extern template class plan_impl<float>;
extern template class plan_impl<double>;

}

#include "undef_macros.hpp"
