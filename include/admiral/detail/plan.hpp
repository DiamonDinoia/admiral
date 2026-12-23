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
//   R4  four_step_large             -> width from resolve_nthreads, capped to the L3 or NUMA
//                                      domain under effort::fast
//       Why: a cold pool that crosses an L3 domain loses to one that stays inside it.
//   R5  effort::measure             -> measure_route races the candidates of R6
//       Why: a timed answer costs plan time, so only effort::measure pays it.
//   R6  candidates                  -> fallback plus forms priced near it (n <= BASE_MODEL_NMAX)
//       Why: a form priced far above the fallback won in no receipt, so it is not timed.
//   R7  tail race                   -> four_step_large against dif, challenger must win by a ratio
//       Why: a tie stays on the fallback, so timing noise does not flip the route.
//
// select_route(size, nt):
//   S1  good_thomas_available       -> good_thomas
//       Why: nine sizes run faster as Good-Thomas than as the catalog codelet.
//   S2  cost_node_cell              -> cost_node (codelet loses to Bluestein on these cells)
//       Why: the cost model mispredicts these cells, so the table lists them as data.
//   S3  is_codelet_catalog          -> codelet
//       Why: the catalog has one generated kernel per size.
//   S4  large_route_admits          -> four_step_large
//       Why: a large size is memory bound and the six-step split wins.
//   S5  is_11_smooth                -> iterative_dif, chain from dif_elected_chain
//       Why: the dif radix set covers 2, 3, 5, 7 and 11.
//   S6  otherwise                   -> cost_node
//       Why: a prime factor above 11 needs Rader or Bluestein.
//
// large_route_admits(size, nt, price_build):
//   L1  nt > 1: bytes above large_route_threaded_bytes, large_shape_ok, and under price_build
//       per_call_pool_pays (not fits_l2_half)
//       Why: the pool wake needs work per thread, and a cold pool on an L2-resident array loses.
//   L2  nt == 1: bytes above the serial minimum and above large_route_serial_bytes (probe)
//       Why: the line is a host property, and below the first probe rung no line value admits.
//   L3  large_shape_ok: serial needs a fused split, threaded needs a balanced split, n1 | n2
//       Why: the engine needs an n1 x n2 split, and each engine needs its own shape.
//
// cost_node(n):
//   C1  n > BASE_MODEL_NMAX         -> strict_dif, else gate_rank
//       Why: the fitted model has no data above BASE_MODEL_NMAX, so the gates take over.
//   C2  gate_rank                   -> seated relaxed dif chain, else rader, bluestein
//       Why: the gates stand in for the model, and the seat keeps other sizes on their base route.
//   C3  n <= BASE_MODEL_NMAX        -> walk base_route_ranking
//       Why: the fitted model ranks measured receipts.
//   C4  a ranked form is skipped unless route_available (and strict_dif for dif)
//       Why: a form with no valid engine at this size cannot run.
//   C5  price_build                 -> rader also needs rader_beats_bluestein
//       Why: under one-shot pricing a Rader that loses the build gate costs more than Bluestein.
//   C6  nothing admitted            -> bluestein
//       Why: Bluestein runs at every size above 2.
//
// Engines:
//   B1  bluestein pad               -> bluestein_pick_pad
//       Why: a smooth pad is shorter but can run a worse chain. The fitted Bluestein form
//       prices bluestein_choose_pad, the pad that its receipts ran.
//   B2  pad inner transform         -> bluestein_inner_six_step_admits (probe or hardware band)
//       Why: inside the band the hardware decides, not the probe.
//   F1  four_step split             -> route (n <= 512): balanced_split
//                                      Rader inner: choose_four_step_split_exec
//       Why: each split is the one that its price reads, the fitted form or rader_inner_cyc.
//   F2  four_step_large split       -> large_plan_split (fused if n1 % W == 0 and n1 | n2, else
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
//   N2  col_codelet                 -> len_ok, catalog, len <= e2 cap, inner <= 64
//       Why: lengths 5, 6 and 7 do not pay as a column codelet.
//   N3  choose_line_route           -> col_dif or transposed from the cache budget
//       Why: the column route flips at a budget block of 2 W.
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
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <variant>
#include <vector>

#include "base_cost_model.hpp"
#include "bluestein.hpp"
#include "dif_driver.hpp"
#include "four_step.hpp"
#include "four_step_large.hpp"
#include "good_thomas.hpp"
#include "math.hpp"
#include "rader.hpp"
#include "scratch.hpp"
#include "thread_pool.hpp"
#include "twiddles.hpp"

#include "macros.hpp"

namespace admiral {
namespace detail {

// Routes. guess: no sweep.
inline constexpr std::size_t kMeasureMaxCandidates = 4;

template<typename T>
class plan_impl {
    friend struct route_census_access; // test/transforms/test_route_census.cpp reads route_plan

public:
    enum class route_kind {
        codelet,
        iterative_dif,
        four_step,
        four_step_large,
        rader,
        bluestein,
        good_thomas
    };

    struct measured_choice {
        route_kind route;
        dif_factor_plan dif_chain;
    };

    // Dispatches. measured: CPU not recorded, 2026-08-31. The wake law is fitted with it.
    static constexpr std::size_t kLargeDispatches = 5;

    static constexpr bool good_thomas_available(std::size_t n) noexcept {
        return good_thomas_catalog::available<T>(n);
    }

    static constexpr bool route_available(route_kind rk, std::size_t size) {
        switch (rk) {
        case route_kind::codelet:           return is_codelet_catalog(size);
        case route_kind::good_thomas:       return good_thomas_available(size);
        case route_kind::iterative_dif:     return dif_chain_supported(size);
        case route_kind::four_step:
            return four_step_supported(size);
        case route_kind::four_step_large:   return choose_large_split(size).valid();
        case route_kind::rader:             return rader_supported(size);
        // Pad 2N-1 makes N == 2 a radix-3 inner transform, not bit-exact where codelet and
        // iterative_dif are, and nothing needs it there: codelet covers 2, the dif chain covers 1.
        case route_kind::bluestein:         return size > 2;
        }
        ADM_UNREACHABLE();
    }

private:
    struct codelet_state {};
    struct good_thomas_state {};
    struct dif_state { dif_twiddle_set<T> tw; };
    struct four_step_state {
        four_step_split split;
        std::vector<std::complex<T>> tw;
    };
    // The three largest route states live on the heap. Inline, bluestein_plan would set the
    // size of every plan_impl, and a per-call plan above glibc's tcache limit (1032 bytes)
    // takes the slow malloc path on each numpy call.
    using four_step_large_box = std::unique_ptr<four_step_large_plan<T>>;
    using rader_box = std::unique_ptr<rader_plan<T>>;
    using bluestein_box = std::unique_ptr<bluestein_plan<T>>;
    using route_state = std::variant<codelet_state, good_thomas_state, dif_state, four_step_state,
                                     four_step_large_box, rader_box, bluestein_box>;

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
        void (*run)(const plan_impl&, const std::complex<T>*, std::complex<T>*, T) = nullptr;
        void (*run_many)(const plan_impl&, std::complex<T>*, std::size_t, std::size_t,
                         T) = nullptr;
    } m;

    [[nodiscard]] static std::unique_ptr<thread_pool> make_route_pool(std::size_t nthreads,
                                                                      std::size_t size,
                                                                      route_kind rk, bool pin) {
        return (nthreads > 1 && size > 1 && rk == route_kind::four_step_large)
                   ? std::make_unique<thread_pool>(nthreads, pin)
                   : nullptr;
    }

public:

    plan_impl(std::size_t size, bool is_forward, route_kind forced, std::size_t nthreads = 1,
              bool pin = false);

    plan_impl(std::size_t size, bool is_forward, std::size_t nthreads = 1,
              const dif_factor_plan* dif_override = nullptr,
              admiral::effort eff = admiral::effort::estimate, bool pin = false,
              portable_trig::turns_memo* memo = nullptr);

private:
    struct routed_plan {
        measured_choice ch;
        std::size_t nthreads;
        const dif_factor_plan* dif_override;
    };

    plan_impl(std::size_t size, bool is_forward, routed_plan rp, bool pin,
              portable_trig::turns_memo* memo = nullptr);
    plan_impl(std::size_t size, bool is_forward, std::size_t nthreads,
              const dif_factor_plan* dif_override, measured_choice choice)
        : plan_impl(size, is_forward, routed_plan{choice, nthreads, dif_override}, false) {}

public:
    static double large_work_cyc(std::size_t size) {
        const large_split sp = choose_large_split(size);
        const double cyc =
            sp.valid() ? kFourStepOverhead * (double(sp.n1) * line_work_cyc<T>(sp.n2) +
                                              double(sp.n2) * line_work_cyc<T>(sp.n1))
                       : line_work_cyc<T>(size);
        return cyc;
    }

private:
    static routed_plan route_plan(std::size_t size, bool is_forward, std::size_t nthreads,
                                  const dif_factor_plan* dif_override, admiral::effort eff) {
        const bool measured_eff = eff == admiral::effort::measure;
        const bool price_build = eff == admiral::effort::fast;
        if (size == 0) ADM_UNLIKELY return {measured_choice{}, 1, dif_override};
        if (dif_override) return {measured_choice{route_kind::iterative_dif, {}}, nthreads, dif_override};
        const auto estimate = [&](std::size_t nt) {
            measured_choice ch{};
            ch.route = select_route(size, nt, &ch.dif_chain, price_build);
            if (ch.route == route_kind::iterative_dif && ch.dif_chain.count == 0)
                ch.dif_chain = detail::dif_elected_chain<T>(size);
            return ch;
        };
        const auto elect = [&](std::size_t nt) {
            return measured_eff ? measure_route(size, is_forward, nt) : estimate(nt);
        };
        if (nthreads != 0) return {elect(nthreads), nthreads, dif_override};
        const std::size_t P = resolve_nthreads(0);
        const measured_choice route_est = estimate(P);
        if (route_est.route != route_kind::four_step_large) {
            // Auto resolved to serial, so elect at that width. Returning the P-wide estimate
            // would downgrade effort::measure to effort::estimate on every non-large route.
            return {measured_eff ? elect(1) : route_est, 1, dif_override};
        }
        // Unpriced width even under price_build: large_route_admits keeps a per-call pool off
        // L2-resident sizes. Above them, the cold streaming of a per-call plan, which the in-cache
        // work model omits, falls with nt faster than the pool start grows. The cap holds, on
        // the two live buffers of each stage: in and ws, then ws and out.
        std::size_t nt = resolve_nthreads(0, size, kLargeDispatches, large_work_cyc(size), 0, 0);
        if (price_build) nt = per_call_pool_cap(2 * size * sizeof(std::complex<T>), nt);
        measured_choice ch = elect(nt);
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
        case route_kind::four_step: {
            const auto [n1, n2] = balanced_split(size);
            const four_step_split split{n1, n2};
            m.st.template emplace<four_step_state>(four_step_state{
                split, is_forward
                    ? build_four_step_twiddles<T, true>(split.n1, split.n2)
                    : build_four_step_twiddles<T, false>(split.n1, split.n2)});
            break;
        }
        case route_kind::four_step_large:
            m.st = std::make_unique<four_step_large_plan<T>>(size, is_forward);
            break;
        case route_kind::rader:
            m.st = std::make_unique<rader_plan<T>>(size, is_forward);
            break;
        case route_kind::bluestein:
            m.st = std::make_unique<bluestein_plan<T>>(size, is_forward);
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

    void execute(const std::complex<T>* src, std::complex<T>* dst, T fct = T(1)) const;

    void execute_many(std::complex<T>* data, std::size_t n, std::size_t stride, T fct = T(1)) const;

private:
    // Plan-time-bound route entries (the variant alternative and the direction are template
    // parameters, so each bound pointer is one direct dispatch with no per-call visit).
    template<typename S, bool Forward>
    static void run_route(const plan_impl& p, const std::complex<T>* in, std::complex<T>* out,
                          T fct) {
        if constexpr (std::is_same_v<S, four_step_large_box>)
            p.execute_route<Forward>(std::get<S>(p.m.st), in, out, fct, p.m.pool.get());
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

    [[nodiscard]] const char* route_name() const noexcept {
        switch (m.route) {
        case route_kind::good_thomas:               return "good_thomas";
        case route_kind::codelet:           return "codelet";
        case route_kind::iterative_dif:     return "iterative_dif";
        case route_kind::four_step:
            return "four_step";
        case route_kind::four_step_large:   return "four_step_large";
        case route_kind::rader:             return "rader";
        case route_kind::bluestein:         return "bluestein";
        }
        ADM_UNREACHABLE();
    }
    [[nodiscard]] four_step_split four_step_split_used() const noexcept {
        const auto* fs = std::get_if<four_step_state>(&m.st);
        return fs ? fs->split : four_step_split{};
    }

private:
    static constexpr route_kind form_to_route(base_form f) {
        switch (f) {
            case base_form::iterative_dif:
                return route_kind::iterative_dif;
            case base_form::four_step:
                return route_kind::four_step;
            case base_form::rader:
                return route_kind::rader;
            case base_form::bluestein:
                return route_kind::bluestein;
        }
        ADM_UNREACHABLE();
    }

    struct race_list {
        route_kind route[kMeasureMaxCandidates];
        std::size_t count = 0;
        bool tail = false;
    };

    static race_list race_routes(std::size_t size, std::size_t nthreads, route_kind fallback);

    static measured_choice measure_route(std::size_t size, bool is_forward, std::size_t nthreads);

    template<typename TimePlan>
    static void race_dif_chains(std::size_t size, bool is_forward, std::size_t nthreads,
                                const dif_chain_list& chain_cands, measured_choice& pick,
                                TimePlan& time_plan, std::size_t& raced);

    // The Bluestein inner gate (bluestein.hpp) reads the same decision.
    template<typename U>
    friend bool bluestein_inner_six_step_admits(std::size_t, const cache_bytes&);

    // The serial line is measured, not constant: large_route_serial_bytes resolves the
    // injected override (tests), then the cached probe answer, running the probe once per
    // process on first consultation. The probe makes this nt-variant and admits-variant
    // non-constexpr; route_available never consults the line, so no constant-evaluated
    // call site moves.
    static std::size_t large_route_serial_bytes() {
        constexpr std::size_t elem = sizeof(std::complex<T>);
        if (const std::size_t ov = detail::large_route_serial_override(elem)) return ov;
        static const std::size_t line = probe_large_route_serial();
        return line;
    }

    static std::size_t large_route_bytes(std::size_t nthreads) {
        if (nthreads > 1)
            return large_route_threaded_bytes(sizeof(std::complex<T>), nthreads,
                                              resolve_nthreads(0));
        return large_route_serial_bytes();
    }

    // The shapes four_step_large wins on: serially the fused split, threaded a balanced
    // split with n1 | n2. The balanced test is the measured regime; any fused split admits
    // thousands of skewed smooth lengths (8 x 3080) that no sweep has timed.
    static bool large_shape_ok(std::size_t size, std::size_t nthreads) {
        if (nthreads <= 1)
            return choose_fused_large_split<T>(size).valid();
        const large_split sp = choose_large_split(size);
        return sp.valid() && sp.n2 % sp.n1 == 0;
    }

    static bool large_route_admits(std::size_t size, std::size_t nthreads,
                                   bool price_build = false) {
        const std::size_t bytes = size * sizeof(std::complex<T>);
        // The threaded line needs no probe, so it rejects a small length before the split.
        if (nthreads > 1)
            return bytes > large_route_bytes(nthreads) && large_shape_ok(size, nthreads) &&
                   (!price_build || per_call_pool_pays(bytes));
        // Below the probe floor no line value admits, and a length with no admitted shape
        // cannot take the route, so neither consults the probe: the digest (largest case
        // 192 KiB, >= 3 octaves under the floor) and every small plan stay probe-free.
        return bytes > detail::large_route_serial_min_bytes(sizeof(std::complex<T>)) &&
               large_shape_ok(size, 1) && bytes > large_route_serial_bytes();
    }

    // Runs the serial dif-vs-four_step_large ladder on this host. The probe is bounded by
    // construction (3 rungs, <= 4 timed rounds per arm per rung, one warmup each). Public as
    // the probe's test entry point; the lazy path goes through large_route_serial_bytes. Any
    // build or allocation failure yields the fallback.
public:
    ADM_NOINLINE static std::size_t probe_large_route_serial();
private:

    [[nodiscard]] static bool dif_chain_supported(std::size_t size) {
        if (is_11_smooth(size))
            return true;
        // Capability, not policy: any chain the tape can run (the election policy lives
        // in select_route), so forced chains stay testable at admitted sizes.
        return detail::dif_chain_shape_ok<T>(size, detail::dif_elected_chain_relaxed<T>(size));
    }

    // Data, not a rule: the codelet loses to Bluestein on these prime lengths, so they take the
    // cost node. The lengths are in route_data.hpp.
    static constexpr bool cost_node_cell(std::size_t size) {
        if constexpr (sizeof(T) == 4)
            return size == kF32CostNodeAny ||
                   (size == kF32CostNodeAtWidth && build_width<T> == kF32CostNodeWidth);
        return false;
    }

    // Node C ranks dif, four_step, rader and bluestein for a non-smooth length. Inside its
    // domain (n <= 512) the fitted model ranks them; no receipt reaches past it, so there the
    // closed-form gates rank them. Under one-shot pricing a rader route must also win the
    // build gate.
    static route_kind cost_node(std::size_t size, dif_factor_plan* dif_out, bool price_build) {
        // A strict chain opens on a non-generic dif_radix_set radix, which divides size.
        const auto strict_dif = [&] {
            if (!divides_any(dif_radix_set{}, size))
                return false;
            const dif_factor_plan chain = detail::dif_elected_chain<T>(size);
            if (!detail::dif_chain_shape_strict_ok<T>(size, chain))
                return false;
            if (dif_out != nullptr)
                *dif_out = chain;
            return true;
        };
        if (size > BASE_MODEL_NMAX)
            return strict_dif() ? route_kind::iterative_dif : gate_rank(size, dif_out, price_build);
        const auto& ranking = base_route_ranking<T>(size);
        for (std::size_t i = 0; i < ranking.count; ++i) {
            const route_kind rk = form_to_route(ranking.form[i]);
            if (rk == route_kind::iterative_dif) {
                if (strict_dif())
                    return rk;
                continue;
            }
            if (!route_available(rk, size))
                continue;
            if (price_build && rk == route_kind::rader &&
                !rader_beats_bluestein<T>(size, price_build))
                continue;
            return rk;
        }
        return route_kind::bluestein;
    }

    // Node C past the model domain, after the strict chain: the closed-form gates.
    static route_kind gate_rank(std::size_t size, dif_factor_plan* dif_out, bool price_build) {
        const bool rad = rader_supported(size) && rader_beats_bluestein<T>(size, price_build);
        // The relaxed generic-end chain is the odd-prime class. Admit it only where the
        // base route has no dedicated engine: that is what keeps codelet/rader/good_thomas
        // sizes on the route the base elected. Under one-shot pricing a rader loss on build
        // cost is not "no engine": only an engine-less size may hand the seat to the chain.
        // four_step has no arm here. A length with a four-step split is composite and its
        // primes are at most 61, so the chain always takes it.
        const bool chain_seat = price_build ? !rader_supported(size) : !rad;
        if (chain_seat) {
            const dif_factor_plan chain = detail::dif_elected_chain_relaxed<T>(size);
            if (detail::dif_chain_shape_ok<T>(size, chain)) {
                if (dif_out != nullptr) *dif_out = chain;
                return route_kind::iterative_dif;
            }
        }
        if (rad) return route_kind::rader;
        return route_kind::bluestein;
    }

    // The route of one length, one decision list for every n: the first rule that matches wins.
    static route_kind select_route(std::size_t size, std::size_t nthreads,
                                   dif_factor_plan* dif_out = nullptr, bool price_build = false) {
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
        if (large_route_admits(size, nthreads, price_build))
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
    void execute_route(const four_step_state& st, const std::complex<T>* in,
                       std::complex<T>* out, T fct) const {
        soa_scratch<T, 1> scratch(2 * m.size);
        four_step_execute<T, Forward>(in, out, st.split.n1, st.split.n2, st.tw.data(),
                                      reinterpret_cast<std::complex<T>*>(scratch.buf(0)));
        apply_scale(out, fct);
    }

    template<bool Forward>
    void execute_route(const four_step_large_box& fsl, const std::complex<T>* in,
                       std::complex<T>* out, T fct, thread_pool* pool = nullptr) const {
        fsl->execute(in, out, fct, pool);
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
                        portable_trig::turns_memo* memo)
    : plan_impl(size, is_forward, route_plan(size, is_forward, nthreads, dif_override, eff), pin,
                memo) {}

template<typename T>
plan_impl<T>::plan_impl(std::size_t size, bool is_forward, routed_plan rp, bool pin,
                        portable_trig::turns_memo* memo)
    : m{size, is_forward,
        rp.ch.route,
        {},
        make_route_pool(rp.nthreads, size, rp.ch.route, pin)}
{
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

// Plans. guess: no fit.
inline constexpr std::size_t kMeasureCandidates = 8;
// Repetitions. guess: no sweep.
inline constexpr std::size_t kMeasureReps = 5;
// Ns. derived: the clock resolution floor, about the cost of one steady_clock::now().
inline constexpr std::chrono::nanoseconds::rep kMeasureMinNs = 50;
// Ns. guess: no sweep.
inline constexpr std::chrono::nanoseconds::rep kMeasureSampleNs = 4000;
// Ns. guess: no sweep.
inline constexpr std::chrono::nanoseconds::rep kMeasureLongNs = 2'000'000;
[[nodiscard]] constexpr std::size_t measure_batch(std::chrono::nanoseconds::rep one_ns) {
    if (one_ns >= kMeasureSampleNs) return 1;
    return std::size_t(kMeasureSampleNs / (std::max)(one_ns, std::chrono::nanoseconds::rep{1})) + 1;
}
// Ratio. measured: CPU not recorded, 2026-09-21.
inline constexpr double kMeasureRejectRatio = 1.25;
inline constexpr double kMeasureInf = 1e300;
// Log ratio, ln 4. measured: SPR, Rome, Genoa, 2026-12-16.
inline constexpr double kMeasureModelMargin = 1.3862943611198906;

template<typename T>
typename plan_impl<T>::race_list plan_impl<T>::race_routes(std::size_t size, std::size_t nthreads,
                                                           route_kind fallback) {
    race_list out;
    const auto offer = [&](route_kind rk) {
        if (out.count >= kMeasureMaxCandidates || !route_available(rk, size))
            return;
        for (std::size_t i = 0; i < out.count; ++i)
            if (out.route[i] == rk)
                return;
        out.route[out.count++] = rk;
    };
    if (size >= BASE_MODEL_NMIN && size <= BASE_MODEL_NMAX) {
        offer(fallback);
        // A form that the model prices kMeasureModelMargin or more above the tree answer is
        // not raced. A catalog answer (codelet, good_thomas) has no model price: every form races.
        const auto& ranking = base_route_ranking<T>(size);
        double ceiling = kMeasureInf;
        for (std::size_t i = 0; i < ranking.count; ++i)
            if (form_to_route(ranking.form[i]) == fallback)
                ceiling = double(ranking.log_cyc[i]) + kMeasureModelMargin;
        for (std::size_t i = 0; i < ranking.count && out.count + 1 < kMeasureMaxCandidates; ++i)
            if (double(ranking.log_cyc[i]) <= ceiling)
                offer(form_to_route(ranking.form[i]));
    }

    // The other side of the large node, raced with a margin: the line only gates. Serially
    // that is dif wherever the probed line admitted four_step_large; below the line racing
    // would only charge the dif arm its per-call scratch faults and elect four_step_large
    // where the chain wins. Threaded it is every length past the model domain whose split
    // runs threaded: the threaded law has known misses on both sides that the race recovers
    // (four_step_large.hpp).
    out.tail = nthreads > 1 ? size > BASE_MODEL_NMAX && large_shape_ok(size, nthreads)
                            : fallback == route_kind::four_step_large;
    if (out.tail) {
        offer(fallback);
        offer(fallback == route_kind::four_step_large ? route_kind::iterative_dif
                                                      : route_kind::four_step_large);
    }
    return out;
}

template<typename T>
typename plan_impl<T>::measured_choice
plan_impl<T>::measure_route(std::size_t size, bool is_forward, std::size_t nthreads) {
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

    std::vector<std::complex<T>> in(size), out(size);
    for (std::size_t i = 0; i < size; ++i)
        in[i] = {T(0.5 * int(i % 7) - 1), T(0.25 * int(i % 5) - 0.5)};

    double unit = kMeasureInf;
    std::size_t raced = 0;
    const auto have_budget = [&] { return raced < kMeasureCandidates; };

    double best_ns = kMeasureInf;
    // The trials run at the scale that numpy passes: 1 forward, 1 / size inverse.
    const T scale = default_transform_fct<T>(is_forward, size);
    const auto time_plan = [&](plan_impl<T>& trial) {
        trial.execute(in.data(), out.data(), scale);
        const auto probe = [&] {
            const auto a = clock::now();
            trial.execute(in.data(), out.data(), scale);
            return std::chrono::nanoseconds(clock::now() - a).count();
        };
        // One execute past the cost model's domain costs milliseconds, so a warm-up plus five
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
                trial.execute(in.data(), out.data(), scale);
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
    const auto have_budget = [&] { return raced < kMeasureCandidates; };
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

// Bytes. guess: no receipt.
inline constexpr std::size_t kProbeSmallRungMaxBytes = std::size_t{8} << 20;
// Rounds. guess: no receipt.
inline constexpr std::size_t kProbeRoundsSmallRung = 3;
inline constexpr std::size_t kProbeRoundsLargeRung = 1;

// The serial-line probe: finds the byte count above which serial four_step_large beats the dif
// chain on this host. Input: none, the ladder follows sizeof(T). Output: the line in bytes, or
// the fallback constants when an arm fails (allocation, route construction). Needed by
// large_route_serial_bytes, which runs it once per process and precision.
// The walk starts at the rung nearest the prior (log2, ties lower): dif-side at the start walks
// UP, four_step-side walks DOWN, stopping at the first side flip or the ladder edge, so it
// visits two rungs on every measured class (three on an all-one-side host). Per rung: build
// both forced plans once, one untimed warmup per arm, then interleaved timed rounds with min
// per arm -- kProbeRoundsSmallRung rounds at or below kProbeSmallRungMaxBytes,
// kProbeRoundsLargeRung above -- plus one re-sample round when the ratio lands inside
// 1 +- kLargeRouteProbeAmbigTol.
template<typename T>
std::size_t plan_impl<T>::probe_large_route_serial() {
    constexpr std::size_t elem = sizeof(std::complex<T>);
    // Not constexpr: cl (C2326) denies the nested `sample` lambda a constexpr local read at a
    // runtime index.
    const std::size_t* const ladder =
        elem == 16 ? detail::kLargeRouteProbeLadderF64 : detail::kLargeRouteProbeLadderF32;
    constexpr std::size_t count = detail::kLargeRouteProbeLadderCount;
    const std::size_t top_n = ladder[count - 1] / elem;
    try {
        using clock = std::chrono::steady_clock;
        // Value-init pays the pages once, up front. The arms run unnormalized in place on buf,
        // and two forward passes scale the data by n, so nonzero data overflows float after
        // about a dozen passes: the flags reach the caller (numpy warns). Zeros stay zero, and
        // the kernels run the same instructions.
        std::vector<std::complex<T>> buf(top_n);

        const auto sample = [&](std::size_t i) {
            const std::size_t n = ladder[i] / elem;
            plan_impl<T> dif(n, true, route_kind::iterative_dif, 1);
            plan_impl<T> fs(n, true, route_kind::four_step_large, 1);
            dif.execute(buf.data(), buf.data());  // one untimed warmup per arm
            fs.execute(buf.data(), buf.data());
            double bd = kMeasureInf, bf = kMeasureInf;
            const std::size_t base_rounds = ladder[i] <= kProbeSmallRungMaxBytes
                                                ? kProbeRoundsSmallRung
                                                : kProbeRoundsLargeRung;
            double ratio = 1.0;
            for (std::size_t round = 0, total = base_rounds; round < total; ++round) {
                const auto a = clock::now();
                dif.execute(buf.data(), buf.data());
                const double d =
                    std::chrono::duration<double, std::nano>(clock::now() - a).count();
                const auto b = clock::now();
                fs.execute(buf.data(), buf.data());
                const double f =
                    std::chrono::duration<double, std::nano>(clock::now() - b).count();
                bd = (std::min)(bd, d);
                bf = (std::min)(bf, f);
                ratio = bf / bd;
                if (round + 1 == total && total == base_rounds &&
                    std::abs(ratio - 1.0) <= detail::kLargeRouteProbeAmbigTol)
                    ++total;  // ONE re-sample round, min-accumulated, then decide
            }
            return ratio;
        };
        // start: rung nearest the prior in log2, ties lower (strict < keeps the first)
        std::size_t start = 0;
        double best = 1e300;
        const double prior = double(detail::large_route_serial_fallback(elem));
        for (std::size_t i = 0; i < count; ++i) {
            const double d = std::abs(std::log2(double(ladder[i]) / prior));
            if (d < best) { best = d; start = i; }
        }
        bool dif_side[count] = {};
        const bool start_dif = detail::large_route_rung_dif_side(sample(start));
        dif_side[start] = start_dif;
        std::size_t lo = start, hi = start;
        if (start_dif) {
            for (std::size_t i = start + 1; i < count; ++i) {  // bracket [i-1, i] or top
                hi = i;
                dif_side[i] = detail::large_route_rung_dif_side(sample(i));
                if (!dif_side[i]) break;
            }
        } else {
            for (std::size_t i = start; i-- > 0;) {  // bracket [i, i+1] or bottom
                lo = i;
                dif_side[i] = detail::large_route_rung_dif_side(sample(i));
                if (dif_side[i]) break;
            }
        }
        return large_route_serial_from_ladder(ladder + lo, dif_side + lo, hi - lo + 1);
    } catch (...) {
        return detail::large_route_serial_fallback(elem);
    }
}

template<typename T>
void plan_impl<T>::execute(span<std::complex<T>> data, T fct) const {
    if (data.size() != m.size) ADM_UNLIKELY {
        throw size_error("Data size doesn't match plan size");
    }
    execute(data.data(), data.data(), fct);
}

template<typename T>
ADM_HOT void plan_impl<T>::execute(const std::complex<T>* src, std::complex<T>* dst, T fct) const {
    if (m.size == 1) ADM_UNLIKELY { *dst = *src * fct; return; }
    // The codelet route, with the dispatch already bound at build (m.codelet).
    if (m.route == route_kind::codelet) {
        run_codelet(m.codelet, m.codelet_s, src, dst, m.size, fct);
        return;
    }
    m.run(*this, src, dst, fct);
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
}

#include "undef_macros.hpp"
