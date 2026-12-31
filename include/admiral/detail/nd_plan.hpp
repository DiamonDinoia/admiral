#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
#include "cxx_compat.hpp"

#include <admiral/errors.hpp>

#include <admiral/detail/api.h>

#include "simd.hpp"

#include "simd_swizzle.hpp"

#include "dif_col_driver.hpp"
#include "cache.hpp"
#include "granule_codelet.hpp"
#include "math.hpp"
#include "plan.hpp"
#include "scratch.hpp"
#include "thread_pool.hpp"
#include "twiddles.hpp"
#include "vecpass.hpp"
#include "macros.hpp"

namespace admiral::detail {

enum class line_route : std::uint8_t {
    col_dif,
    transposed,
};

// Line pitch of the strip buffer. A power-of-two pitch puts every gathered column on one
// L1 set; one batch of padding breaks that without moving the FFTs off contiguous lines.
template<typename T>
[[nodiscard]] inline std::size_t transpose_pitch(std::size_t len) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t critical = 4096 / sizeof(std::complex<T>);
    return len % critical == 0 ? len + W : len;
}

template<typename T>
struct nd_axis_state {
    std::size_t length = 0;
    bool dif = false;
    bool col_codelet = false;
    dif_twiddle_set<T> dtw;
    std::optional<plan_impl<T>> plan;
    // Set if the lines run W at a time in the lanes of a vector. It then replaces the line route,
    // and `plan` does the lines that are too few for a tile.
    std::unique_ptr<const lane_dft<T>> lanes;
    bool forward = true;
    std::size_t pitch = 0;

    // Line-route plan for a non-innermost axis: which chain the axis takes and its tile/group
    // width, cached only when (len, inner, run_len, nruns, nthreads) are fixed for the plan's
    // whole life. nd_runtime_plan's constructor is the only place that sets route_cached: its
    // pool is immutable post-construction and its per-axis (inner, nruns) are shape-derived, so
    // the cached values stay valid for every future execute(). The axis state reuses this
    // same struct across axis_plan::execute() calls whose caller-supplied box changes run_len/nruns
    // per call, so it never sets route_cached and apply_lines_strided[_oop] fall back to
    // computing live.
    bool route_cached = false;
    line_route route = line_route::transposed;
    std::size_t tile = 0;   // col_dif: Bt.  transposed: post pool-adjustment group width.
    std::size_t units = 0;  // col_dif: ntiles.  transposed: ngroups.
    // The dispatch count the cache was built for. nd_col_block reads nruns only through its L3
    // floor, so a wrong nruns is invisible in tile/units until the array crosses L3; the assert
    // in resolve_line_plan compares this directly instead of waiting for that.
    std::size_t plan_nruns = 0;
};

[[nodiscard]] inline dif_factor_plan build_radix4_plan(std::size_t n) {
    dif_factor_plan p;
    while (n % 4 == 0) { p.push(4); n /= 4; }
    if (n == 2) p.push(2);
    return p;
}

// Bytes. measured: three SMT-off hosts, 2026-09-13.
inline constexpr std::size_t kE2Len64MinL3PerCoreBytes = std::size_t{2} << 20;

[[nodiscard]] constexpr std::size_t e2_len_cap_by_l3(std::size_t l3_per_core_bytes) {
    return l3_per_core_bytes >= kE2Len64MinL3PerCoreBytes ? std::size_t{64} : std::size_t{32};
}

// Per PHYSICAL core, not per logical cpu. The threshold above was measured on SMT-off hosts,
// where the two counts coincide. Dividing by SMT siblings halves the slice and caps an SMT
// host at 32 against its own measurement.
// Takes the whole probed view rather than a bytes-per-core number the caller already divided:
// WHICH count is the divisor is the decision under test, and no test can pin that on a machine
// whose own two counts are equal unless it can hand this function a synthetic SMT topology.
[[nodiscard]] constexpr std::size_t e2_len_cap_of(const cache_bytes& cc) {
    if (cc.l3_phys_cores == 0 || cc.l3 == 0) return 32;
    return e2_len_cap_by_l3(cc.l3 / cc.l3_phys_cores);
}

[[nodiscard]] inline std::size_t e2_len_cap() { return e2_len_cap_of(cpu_cache()); }

// The dif gate of make_nd_axis_state.
[[nodiscard]] constexpr bool axis_dif_wanted(std::size_t length, bool innermost, bool col_ok) {
    return !innermost && col_ok && is_11_smooth(length);
}

// True if a column codelet beats the column chain on a run of `cols` columns. A codelet copies the
// columns after its last vector value by value, and the chain loads them with a mask. So the chain
// takes a run with such columns, except at the short lengths and at a granule length from 24
// columns on. A granule codelet leaves a rest modulo 2.
// Columns. measured: SPR, Icelake, Rome, Genoa, Neoverse N2, 2026-12-24, 2 to 64 columns.
template<typename T>
[[nodiscard]] constexpr bool col_codelet_pays(std::size_t length, std::size_t cols) {
    const bool granule = kGranuleFmaddsub && granule_listed<T>(kGranuleCols, length);
    const bool whole = cols % (granule ? 2 : min_sized_tail_width<T>()) == 0;
    if (length < kColCodeletFrom)
        return whole && length <= kColCodeletBlockMax;
    return whole || length <= kColCodeletRestMax || (granule && cols >= 24);
}

// A tile of the lane DFT costs the same at any count of lines, and the plan of one line fills
// about half of a vector.
template<typename T>
[[nodiscard]] constexpr bool lane_tile_pays(std::size_t lines) {
    return 2 * lines >= xsimd::batch<T>::size;
}

// True if the chain of one line of N points loses fewer cycles to empty lanes than a tile of
// contiguous lines needs for its two copies, which move 4 * sizeof(T) bytes for each point.
// measured: Xeon w5-3435X, 16 real lines, 2026-12-30: the copies take 1 cycle for 16 bytes with
// lanes of 16, 32 and 64 bytes. A line also needs 80 cycles that a tile shares, and larger primes
// than kLinePrimeMax run faster in a tile. With 32 registers a power of two fills the lanes from
// 4 vectors on. A tile of any other catalog length up to kColCodeletMax runs a codelet and wins on
// the mean. The rule takes 1.01 to 1.03 of the time of the better route on the mean.
template<typename T>
[[nodiscard]] inline bool line_fills_lanes(std::size_t N) {
    constexpr bool regs32 = poet::vector_register_count() >= 32;
    constexpr unsigned kLinePrimeMax = regs32 ? 17 : 11;
    constexpr double kLineCycles = 80.0;
    if (regs32 && has_single_bit(N))
        return N >= 4 * xsimd::batch<T>::size;
    if (!is_smooth<kLinePrimeMax>(N) || (N <= kColCodeletMax && is_codelet_catalog(N)))
        return false;
    const dif_factor_plan chain = dif_elected_chain<T>(N);
    double waste = kLineCycles;
    for (std::size_t i = 0, n = N; i < chain.count; n /= chain[i++])
        waste +=
            dif_stage_cost<T>(N, n, chain[i]) * (1.0 - 1.0 / dif_lane_waste<T>(N, n, chain[i]));
    return waste <= double(N * sizeof(T)) / 4.0;
}

// True if `lines` columns fill one cache line and the rows of a power of two exceed the L1. The
// rows that a wide radix reads then share one set of the L1. A tile copies them to padded planes,
// two cache lines for each row, and the L2 must hold both.
template<typename T>
[[nodiscard]] inline bool line_rows_collide(std::size_t length, std::size_t lines) {
    return has_single_bit(length) && lines * sizeof(std::complex<T>) == kCacheLine &&
           length * kCacheLine > cpu_cache().l1d && 3 * length * kCacheLine <= cpu_cache().l2;
}

// True for an axis of `lines` lines whose column chain is absent or collides, and for contiguous
// lines no tile codelet and no full lanes in the chain of one line. The planes of a tile must fit
// the L2.
template<typename T>
[[nodiscard]] inline bool lane_dft_wanted(const plan_impl<T>& plan, std::size_t lines,
                                          bool contiguous) {
    const std::size_t length = plan.size();
    return (!is_11_smooth(length) || (!contiguous && line_rows_collide<T>(length, lines))) &&
           lane_tile_pays<T>(lines) && 4 * length * sizeof(xsimd::batch<T>) <= cpu_cache().l2 &&
           !(contiguous && ((length <= kColCodeletMax && is_codelet_catalog(length)) ||
                            line_fills_lanes<T>(length)));
}

// nthreads runs the plan of one line, col_threads share the columns of the axis.
template<typename T>
[[nodiscard]] inline nd_axis_state<T>
make_nd_axis_state(std::size_t length, std::size_t inner, bool is_forward, bool innermost,
                   std::size_t nthreads = 1, std::size_t col_threads = 1,
                   admiral::effort eff = admiral::effort::estimate, bool pin = false,
                   portable_trig::turns_memo* memo = nullptr, bool col_ok = true,
                   pool_price pp = pool_price::by_effort, std::size_t race_rows = 1) {
    nd_axis_state<T> st;
    st.length = length;
    st.forward = is_forward;
    st.pitch = transpose_pitch<T>(length);
    std::optional<portable_trig::turns_memo> local_memo;
    if (memo == nullptr) {
        local_memo.emplace();
        memo = &*local_memo;
    }
    if (length <= 1) {
        st.plan.emplace(length, is_forward, nthreads, nullptr, eff, pin, memo, pp);
        return st;
    }
    // col_ok=false: the caller always dispatches by line strides (strides_plan with
    // istride == 1 runs only the per-line plan arms), so the column twiddle set is dead.
    if (axis_dif_wanted(length, innermost, col_ok)) {
        st.dif = true;
        const std::size_t e2_cap = std::min(e2_len_cap(), kColCodeletMax);
        st.col_codelet = col_codelet_pays<T>(length, inner) && length <= e2_cap &&
                         is_codelet_catalog(length) && inner <= 64;
        // NEON keeps the chain of a line. measured: Neoverse N2, 2026-12-24: the column chain loses
        // 0.3% to 1% on the mean of 352 lengths and 24% at 480.
        dif_factor_plan chain = XSIMD_WITH_NEON
                                    ? dif_elected_chain<T>(length)
                                    : dif_column_chain<T>(length, cpu_cache().l2_ways, col_threads);
        // 32 vector registers hold a radix 8, and one pass of radix 16 replaces two of radix 4.
        if constexpr (sizeof(T) == 4 && poet::vector_register_count() < 32) {
            constexpr std::size_t W = xsimd::batch<T>::size;
            const bool small_inner =
                (nd_col_block<T>(length, inner, nthreads, 1, !st.col_codelet, true) / W) < 4
                || (inner % W) != 0;
            const bool pow2 = detail::has_single_bit(length);
            if (small_inner && pow2) chain = build_radix4_plan(length);
        }
        st.dtw = build_dif_twiddle_set<T>(length, &chain, false, memo, is_forward, !is_forward);
    }
    st.plan.emplace(length, is_forward, nthreads, nullptr, eff, pin, memo, pp, race_rows);
    if (lane_dft_wanted(*st.plan, innermost ? race_rows : inner, innermost || !col_ok)) {
        auto lanes = std::make_unique<const lane_dft<T>>(length);
        if (lanes->supported())
            st.lanes = std::move(lanes);
    }
    return st;
}

template<typename T, typename LineBase>
ADM_ALWAYS_INLINE void apply_lines_contiguous(std::complex<T>* data, std::size_t len,
                                              const nd_axis_state<T>& st, T fct, thread_pool* pool,
                                              std::size_t nrows, std::size_t total_elems,
                                              LineBase line_base, std::size_t row_stride = 0) {
    parallel_for(pool, nrows, total_elems, [&](std::size_t b, std::size_t e, std::size_t) {
        if (row_stride) {
            st.plan->execute_many(data + line_base(b), e - b, row_stride, fct);
            return;
        }
        for (std::size_t r = b; r < e; ++r)
            st.plan->execute(span<std::complex<T>>(data + line_base(r), len), fct);
    });
}

// Bytes. derived: the L2 streamer stops at a page boundary.
inline constexpr std::size_t kPageBytes = 4096;

template<typename T>
[[nodiscard]] inline std::size_t transpose_group(std::size_t len, std::size_t run_len,
                                                 std::size_t inner) {
    // Elements. derived: two cache lines of complex values.
    constexpr std::size_t kTwoLines = 2 * kCacheLine / sizeof(std::complex<T>);
    // The L2 streamer stops at a page boundary, so a strip row longer than one page buys no
    // further run-ahead; the LLC the core owns is what caps it when len makes a page too wide.
    if (len != 0 && inner * sizeof(std::complex<T>) >= kPageBytes) {
        constexpr std::size_t W = xsimd::batch<T>::size;
        // Columns. derived: one page of complex values.
        constexpr std::size_t kPageCols = kPageBytes / sizeof(std::complex<T>);
        const std::size_t cap =
            (cpu_cache().l3 * 3 / 4 / (len * sizeof(std::complex<T>))) & ~(W - 1);
        // The strip buffer is 2 * pitch * group complex. Sizing only against L3 let it outgrow
        // the L2, so every execute_many pass re-streamed it through L2.
        const std::size_t l2cap =
            (cpu_cache().l2 / 2 / (2 * (len + W) * sizeof(std::complex<T>))) & ~(W - 1);
        return std::min(run_len, std::max(kTwoLines, std::min({kPageCols, cap, l2cap})));
    }
    return std::min<std::size_t>(run_len, kTwoLines);
}

template<typename T>
[[nodiscard]] inline line_route choose_line_route(const nd_axis_state<T>& st, std::size_t len,
                                                  std::size_t run_len) {
    // A run below 8 columns that leaves a rest modulo the narrowest vector tail has scalar columns.
    // The row codelets beat a column codelet there. A granule codelet has a tail of 2 columns.
    // Without a codelet the scalar columns pay from 4 on, and 2 or 3 pay to a length that falls
    // with the vector width. At 16 lanes 2 do not pay. On NEON 2 or 3 pay at each length for
    // double, and for float only a run of 5 columns pays.
    // Columns. measured: Rome, Icelake, Genoa, SPR, Neoverse N2, 2026-12-24, lengths to 200000.
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t kTail = min_sized_tail_width<T>();
    const bool granule = kGranuleFmaddsub && st.col_codelet && granule_listed<T>(kGranuleCols, len);
    const bool scalar_rest = run_len < 8 && run_len % (granule ? 2 : kTail) != 0;
    constexpr std::size_t kScalarLen = XSIMD_WITH_NEON ? SIZE_MAX : 3072 / W;
    constexpr std::size_t kFewCols = W < 16 ? 2 : 3;
    const bool rest_pays = !st.col_codelet && (XSIMD_WITH_NEON && sizeof(T) == 4
                                                   ? run_len == 5
                                                   : run_len >= (len <= kScalarLen ? kFewCols : 4));
    // The columns that fill L2 must fill half a vector. Below 8 columns two classes need two
    // vectors: 5 columns, the least gain of a run that pays, and the powers of two, whose column
    // pass is slow for the length.
    // Columns. measured: Rome, Icelake, Genoa, SPR, Neoverse N2, 2026-12-24.
    const bool weak = run_len == 5 || (run_len < 8 && has_single_bit(len));
    const std::size_t min_block = weak ? 2 * W : std::max(W / 2, kTail);
    if (!st.dif || (scalar_rest && !rest_pays) || col_budget_block<T>(len) < min_block)
        return line_route::transposed;
    return line_route::col_dif;
}

struct line_plan {
    line_route route;
    std::size_t tile;   // col_dif: Bt.  transposed: post pool-adjustment group width.
    std::size_t units;  // col_dif: ntiles.  transposed: ngroups.

    [[nodiscard]] bool same_as(line_route r, std::size_t t, std::size_t u) const {
        return route == r && tile == t && units == u;
    }
};

// Elements the axis's per-body soa_scratch takes from the heap arm, per the cached route;
// 0 when its scratch stays on the stack or the route is not plan-cached.
template<typename T>
[[nodiscard]] inline std::size_t nd_ws_need(const nd_axis_state<T>& st) noexcept {
    std::size_t n;
    if (st.lanes) {
        n = 2 * st.lanes->extent() * xsimd::batch<T>::size;
        return n > SBO_MAX ? soa_scratch<T, 2>::heap_elems(n) : 0;
    }
    if (!st.route_cached) return 0;
    if (st.route == line_route::col_dif) {
        if (st.col_codelet) return 0;
        n = st.length * st.tile;
        return n > SBO_MAX ? soa_scratch<T, 4>::heap_elems(n) : 0;
    }
    n = 2 * st.pitch * st.tile;
    return n > SBO_MAX ? soa_scratch<T, 1>::heap_elems(n) : 0;
}

// The strided-line scratch of a plan: one slice of the largest axis need for each pool thread.
// The two directions of one plan share it, so a forward-inverse loop keeps one arena in cache.
// An execute holds it through `busy`. A concurrent execute finds it held and allocates its own
// buffer, so no two executes share a slice.
template<typename T>
struct nd_ws_arena {
    aligned_buffer<T> buf;
    std::size_t elems = 0;
    std::atomic<bool> busy{false};
};

// The scratch of one execute: the plan arena if no other execute holds it, else a new buffer.
template<typename T>
class nd_ws_lease {
public:
    explicit nd_ws_lease(nd_ws_arena<T>* a)
        : a_(a != nullptr && !a->busy.exchange(true, std::memory_order_acquire) ? a : nullptr),
          own_(a != nullptr && a_ == nullptr ? make_aligned_buffer<T>(a->elems)
                                             : aligned_buffer<T>{}) {}
    nd_ws_lease(const nd_ws_lease&) = delete;
    nd_ws_lease& operator=(const nd_ws_lease&) = delete;
    ~nd_ws_lease() {
        if (a_ != nullptr) a_->busy.store(false, std::memory_order_release);
    }
    [[nodiscard]] T* get() const noexcept { return a_ != nullptr ? a_->buf.get() : own_.get(); }

private:
    nd_ws_arena<T>* a_;
    aligned_buffer<T> own_;
};

// The live route/tile/unit-count decision, from the dispatch's own (len, inner, run_len, nruns,
// nthreads, in_place). resolve_line_plan() below is what callers use.
template<typename T>
[[nodiscard]] inline line_plan live_line_plan(const nd_axis_state<T>& st, std::size_t len,
                                              std::size_t inner, std::size_t run_len,
                                              std::size_t nruns, std::size_t nthreads,
                                              bool in_place, bool has_pool, bool allow_col_dif) {
    const line_route route =
        allow_col_dif ? choose_line_route<T>(st, len, run_len) : line_route::transposed;
    if (route == line_route::col_dif) {
        const std::size_t Bt =
            nd_col_block<T>(len, run_len, nthreads, nruns, !st.col_codelet, in_place);
        return {route, Bt, (run_len + Bt - 1) / Bt};
    }
    std::size_t group = transpose_group<T>(len, run_len, inner);
    if (has_pool && nruns * ((run_len + group - 1) / group) < 2 * nthreads) {
        // Elements. derived: one cache line of complex values.
        constexpr std::size_t kLine = kCacheLine / sizeof(std::complex<T>);
        const std::size_t target =
            ((run_len + 2 * nthreads - 1) / (2 * nthreads) + kLine - 1) / kLine * kLine;
        group = std::min(group, std::max(kLine, target));
    }
    return {route, group, (run_len + group - 1) / group};
}

// Resolves the route/tile/unit-count for one dispatch of a non-innermost axis. Reads the
// nd_runtime_plan-populated cache when present (st.route_cached); the axis state's execute()
// varies run_len/nruns per call on the same nd_axis_state, so it never sets route_cached and
// always falls through to the live computation below. `allow_col_dif` is the
// src_batch/dst_batch == 1 gate of apply_lines_strided_oop, threaded through so a batch
// mismatch still forces the transposed group computation (with its pool adjustment) instead
// of ever considering col_dif.
template<typename T>
[[nodiscard]] inline line_plan resolve_line_plan(const nd_axis_state<T>& st, std::size_t len,
                                                 std::size_t inner, std::size_t run_len,
                                                 std::size_t nruns, std::size_t nthreads,
                                                 bool in_place, bool has_pool,
                                                 bool allow_col_dif = true) {
    if (st.route_cached && (allow_col_dif || st.route != line_route::col_dif)) {
        // The cache is only valid while the dispatch's inputs stay what the constructor assumed.
        assert(nruns == st.plan_nruns);
        assert(live_line_plan<T>(st, len, inner, run_len, nruns, nthreads, in_place, has_pool,
                                 allow_col_dif)
                   .same_as(st.route, st.tile, st.units));
        return {st.route, st.tile, st.units};
    }
    return live_line_plan<T>(st, len, inner, run_len, nruns, nthreads, in_place, has_pool,
                             allow_col_dif);
}

// The strided side of a move: a gather reads it, a scatter writes it.
template<bool Gather, typename T>
using move_line_t = std::conditional_t<Gather, const std::complex<T>, std::complex<T>>;

// Tile the strip gather/scatter with the tree's own W x W complex blocks
// (four_step_tile_transpose). Pure data movement: bits cannot change. The p tail and
// the last gw % W lines keep the scalar loops.
template<bool Gather, typename T>
void move_run_scalar(move_line_t<Gather, T>* line, std::size_t inner, std::size_t p_lo,
                     std::size_t len, std::size_t gw, std::complex<T>* buf, std::size_t pitch) {
    for (std::size_t p = p_lo; p < len; ++p)
        for (std::size_t g = 0; g < gw; ++g) {
            if constexpr (Gather) buf[g * pitch + p] = line[p * inner + g];
            else line[p * inner + g] = buf[g * pitch + p];
        }
}

template<bool Gather, typename T>
void move_run_tiled(move_line_t<Gather, T>* line, std::size_t inner, std::size_t len,
                    std::size_t gw, std::complex<T>* buf, std::size_t pitch) {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size;
    const std::size_t pfull = len - len % W;
    for (std::size_t p0 = 0; p0 < pfull; p0 += W) {
        for (std::size_t g0 = 0; g0 < gw; g0 += W) {
            auto* const tile = line + p0 * inner + g0;
            auto* const strip = buf + g0 * pitch + p0;
            if constexpr (Gather)
                four_step_tile_transpose<T>(tile, inner, strip, pitch);
            else
                four_step_tile_transpose<T>(strip, pitch, tile, inner);
        }
    }
    move_run_scalar<Gather, T>(line, inner, pfull, len, gw, buf, pitch);
}

template<bool Gather, typename T>
void move_run(move_line_t<Gather, T>* line, std::size_t inner, std::size_t len, std::size_t gw,
              std::complex<T>* buf, std::size_t pitch) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    const std::size_t gfull = len >= W ? gw - gw % W : 0;
    if (gfull)
        move_run_tiled<Gather, T>(line, inner, len, gfull, buf, pitch);
    move_run_scalar<Gather, T>(line + gfull, inner, 0, len, gw - gfull, buf + gfull * pitch, pitch);
}

// move_run for lines at any distance `batch`. Lines that are not neighbours move one at a time:
// at a critical distance the elements of a group share one L1 set.
template<bool Gather, typename T>
void move_lines(move_line_t<Gather, T>* line, std::size_t inner, std::size_t batch, std::size_t len,
                std::size_t gw, std::complex<T>* buf, std::size_t pitch) {
    if (batch == 1) {
        move_run<Gather, T>(line, inner, len, gw, buf, pitch);
        return;
    }
    for (std::size_t g = 0; g < gw; ++g)
        for (std::size_t p = 0; p < len; ++p) {
            if constexpr (Gather)
                buf[g * pitch + p] = line[p * inner + g * batch];
            else
                line[p * inner + g * batch] = buf[g * pitch + p];
        }
}

// True if a tile of rows of `len` values of U runs prefetch_rows: the input and output of one
// thread, `elems` values each, fill the L2, and a row is at most a page.
// measured: Xeon w5-3435X, 2026-12-30: 1.0 to 1.9 times the speed. Data below the L2 has 0.77 to 1,
// rows of 16 KiB or more 0.79 to 1.
template<typename U>
[[nodiscard]] inline bool tiles_fetch_ahead(std::size_t len, std::size_t elems,
                                            const thread_pool* pool) {
    return len * sizeof(U) <= 4096 && 2 * elems * sizeof(U) / pool_size(pool) >= cpu_cache().l2;
}

// The lines of an axis with a lane DFT, W to a unit. The unit does not depend on the thread count
// or on the output layout, so the bits do not either.
template<typename T, typename SrcBase, typename DstBase>
void apply_lines_lane_dft(const nd_axis_state<T>& st, const std::complex<T>* src,
                          std::size_t src_line, std::size_t src_batch, std::complex<T>* dst,
                          std::size_t dst_line, std::size_t dst_batch, T fct, thread_pool* pool,
                          std::size_t nruns, std::size_t run_len, std::size_t total_elems,
                          SrcBase src_base, DstBase dst_base, T* ws = nullptr) {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size;
    const std::size_t len = st.length, ntiles = (run_len + W - 1) / W;
    const std::size_t ws_elems = ws ? nd_ws_need(st) : 0;
    const bool fetch = tiles_fetch_ahead<std::complex<T>>(len, total_elems, pool);
    parallel_for(
        pool, nruns * ntiles, total_elems, [&](std::size_t b, std::size_t e, std::size_t tid) {
            soa_scratch<T, 2> sc(2 * st.lanes->extent() * W,
                                 ws_elems ? ws + tid * ws_elems : nullptr, ws_elems);
            for (std::size_t u = b; u < e; ++u) {
                const std::size_t c0 = (u % ntiles) * W, cols = std::min(W, run_len - c0);
                const bool ahead = fetch && c0 + 2 * W <= run_len;
                const std::complex<T>* const s = src + src_base(u / ntiles) + c0 * src_batch;
                std::complex<T>* const d = dst + dst_base(u / ntiles) + c0 * dst_batch;
                if (!lane_tile_pays<T>(cols)) {
                    auto* const line = reinterpret_cast<std::complex<T>*>(sc.buf(0));
                    for (std::size_t g = 0; g < cols; ++g) {
                        move_run<true, T>(s + g * src_batch, src_line, len, 1, line, len);
                        st.plan->execute(span<std::complex<T>>(line, len), fct);
                        move_run<false, T>(d + g * dst_batch, dst_line, len, 1, line, len);
                    }
                    continue;
                }
                with_lanes<T>(cols, [&](auto v) {
                    using L = decltype(v);
                    const vp::lane_planes<L> planes(reinterpret_cast<L*>(sc.buf(0)),
                                                    reinterpret_cast<L*>(sc.buf(1)));
                    load_lines<T>(s, src_line, src_batch, cols, len, planes.re, planes.im, ahead);
                    const auto [re, im] =
                        st.forward ? st.lanes->run(planes) : st.lanes->run_inverse(planes);
                    store_lines<T>(d, dst_line, dst_batch, cols, len, re, im, fct, ahead);
                });
            }
        });
}

// Lines per lane-route slab: a slab row is 4 cache lines of output, so the row copy writes
// whole lines at any out stride. Lines. measured: Rome, Icelake, 2026-12-22.
template<typename T>
[[nodiscard]] constexpr std::size_t lane_slab_lines() {
    return std::max(xsimd::batch<T>::size, 4 * kCacheLine / sizeof(std::complex<T>));
}

// The lane route of a strided batch with contiguous lines in and rows out (in_stride 1,
// out_dist 1, out_stride != 1): the radix-4 column chain runs W lines at a time, lane g = line g,
// in place of the per-line plan and its scatter. Its bits are not the per-line plan's, so these
// batches do not match the same input written to another output layout. Contract: the chain
// scratch (4 planes of len * W) fits L1, len is below kColdifDietMinLen (no staged last pass),
// and the ISA has fewer than 32 vector registers (with 32, the per-line kernel keeps its
// radix-8/16 steps in registers). A batch fills one slab.
template<typename T>
[[nodiscard]] inline bool lane_route_wanted(std::size_t len, std::size_t nbatch) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    return poet::vector_register_count() < 32 && detail::has_single_bit(len) && len >= 4 * W &&
           len < kColdifDietMinLen && nbatch >= lane_slab_lines<T>() &&
           fits_l1(4 * sizeof(T) * len * W);
}

// Runs the first nbatch - nbatch % W lines through the lane route (out_dist 1) and returns that
// count. Each slab of up to lane_slab_lines lines collects whole output rows, then one copy per
// row moves them to out.
template<typename T>
std::size_t apply_lines_lanes(const std::complex<T>* src, std::size_t in_dist,
                              std::complex<T>* dst, std::size_t out_stride, std::size_t len,
                              std::size_t nbatch, bool forward, const dif_twiddle_set<T>& tw,
                              T scale, thread_pool* pool) {
    using batch = xsimd::batch<T>;
    constexpr std::size_t W = batch::size;
    constexpr std::size_t KW = lane_slab_lines<T>();
    const std::size_t nl = nbatch - nbatch % W;
    parallel_for(pool, (nl + KW - 1) / KW, len * nl,
                 [&](std::size_t b, std::size_t e, std::size_t) {
        soa_scratch<T, 4> sc(len * W);
        soa_scratch<std::complex<T>, 1> slab_sc(len * KW);
        std::complex<T>* const slab = slab_sc.buf(0);
        for (std::size_t r0 = b * KW; r0 < std::min(e * KW, nl); r0 += KW) {
            const std::size_t gw = std::min(KW, nl - r0);
            for (std::size_t k = 0; k < gw; k += W)
                col_dif_dispatch<T>(forward, slab + k, len, gw, W, sc.buf(0), sc.buf(1),
                                    sc.buf(2), sc.buf(3), tw, scale, src + (r0 + k) * in_dist,
                                    in_dist, true);
            for (std::size_t p = 0; p < len; ++p) {
                const T* s = reinterpret_cast<const T*>(slab + p * gw);
                T* d = reinterpret_cast<T*>(dst + p * out_stride + r0);
                for (std::size_t q = 0; q < 2 * gw; q += W)
                    batch::load_unaligned(s + q).store_unaligned(d + q);
            }
        }
    });
    return nl;
}

// Tile-advance loop shared by the four col-route lambda arms in apply_lines_strided{,_oop}
// (codelet and col_dif dispatch, in-place and out): walk units [b, e) as (run, tile),
// dispatch on the tile run [c0, c0 + bc) and rebase the line pointer(s) when the tile
// wraps. The NTTP Arm selects the arm: 0 ip codelet, 1 ip col_dif, 2 oop codelet,
// 3 oop col_dif; unused per-arm parameters are inert. The one_tile fast arm stays outside:
// it is a different loop shape with no tile bookkeeping.
template<int Arm, typename T, typename LineBase, typename SrcBase, typename DstBase>
ADM_ALWAYS_INLINE void col_tile_loop4(
    std::size_t b, std::size_t e, std::size_t Bt, std::size_t run_len, std::size_t ntiles,
    std::size_t& run, std::size_t& tile, bool forward, std::size_t len,
    [[maybe_unused]] std::size_t inner, T scale, [[maybe_unused]] std::complex<T>* data,
    [[maybe_unused]] LineBase&& line_base, [[maybe_unused]] const std::complex<T>* src,
    [[maybe_unused]] SrcBase&& src_base, [[maybe_unused]] std::complex<T>* dst,
    [[maybe_unused]] DstBase&& dst_base, std::size_t src_line, std::size_t dst_line,
    [[maybe_unused]] std::complex<T>*& line, [[maybe_unused]] const std::complex<T>*& sline,
    [[maybe_unused]] std::complex<T>*& dline, [[maybe_unused]] soa_scratch<T, 4>* sc,
    [[maybe_unused]] const dif_twiddle_set<T>& dtw) {
    for (std::size_t u = b; u < e; ++u) {
        const std::size_t c0 = tile * Bt;
        const std::size_t bc = std::min(Bt, run_len - c0);
        if constexpr (Arm == 0) {
            col_codelet_dispatch<T>(forward, line + c0, inner, line + c0, inner, bc, len,
                                    scale);
        } else if constexpr (Arm == 1) {
            col_dif_dispatch<T>(forward, line + c0, len, inner, bc, sc->buf(0), sc->buf(1),
                                sc->buf(2), sc->buf(3), dtw, scale);
        } else if constexpr (Arm == 2) {
            col_codelet_dispatch<T>(forward, sline + c0, src_line, dline + c0, dst_line, bc,
                                    len, scale);
        } else {
            col_dif_dispatch<T>(forward, dline + c0, len, dst_line, bc, sc->buf(0),
                                sc->buf(1), sc->buf(2), sc->buf(3), dtw, scale, sline + c0,
                                src_line);
        }
        if (++tile == ntiles) {
            tile = 0;
            if constexpr (Arm < 2) {
                line = data + line_base(++run);
            } else {
                sline = src + src_base(++run);
                dline = dst + dst_base(run);
            }
        }
    }
}

template<typename T, typename LineBase>
ADM_ALWAYS_INLINE void
apply_lines_strided(std::complex<T>* data, std::size_t len, std::size_t inner, bool forward,
                    const nd_axis_state<T>& st, T fct, thread_pool* pool, std::size_t nruns,
                    std::size_t run_len, std::size_t total_elems, LineBase line_base,
                    T* ws = nullptr) {
    if (st.lanes) {
        apply_lines_lane_dft<T>(st, data, inner, 1, data, inner, 1, fct, pool, nruns, run_len,
                                total_elems, line_base, line_base, ws);
        return;
    }
    const std::size_t nthreads = pool_size(pool);
    const line_plan lp = resolve_line_plan<T>(st, len, inner, run_len, nruns, nthreads, true,
                                              pool != nullptr);
    if (lp.route == line_route::col_dif) {
        const std::size_t Bt = lp.tile, ntiles = lp.units;
        const std::size_t nunits = nruns * ntiles;
        // nd_col_block caps Bt at run_len, so ntiles == 1 means the tile covers the whole run and
        // tile/c0/bc are loop-invariant. Naming that case drops six live values from a loop that
        // already spills its induction variables around the non-inlined kernel call.
        const bool one_tile = ntiles == 1;
        assert(!one_tile || Bt == run_len);
        const std::size_t ws_elems = ws ? nd_ws_need(st) : 0;
        parallel_for(pool, nunits, total_elems, [&](std::size_t b, std::size_t e, std::size_t tid) {
            std::size_t run = b / ntiles, tile = b % ntiles;
            auto* line = data + line_base(run);
            if (st.col_codelet) {
                if (one_tile) {
                    for (std::size_t r = b; r < e; ++r)
                        col_codelet_dispatch<T>(forward, data + line_base(r), inner,
                                                data + line_base(r), inner, run_len, len, fct);
                    return;
                }
                const std::complex<T>* unused_sline = nullptr;
                std::complex<T>* unused_dline = nullptr;
                col_tile_loop4<0, T>(b, e, Bt, run_len, ntiles, run, tile, forward, len, inner, fct,
                                     data, line_base, nullptr, line_base, nullptr, line_base,
                                     std::size_t{0}, std::size_t{0}, line, unused_sline,
                                     unused_dline, nullptr, st.dtw);
                return;
            }
            soa_scratch<T, 4> sc(len * Bt, ws_elems ? ws + tid * ws_elems : nullptr, ws_elems);
            if (one_tile) {
                for (std::size_t r = b; r < e; ++r)
                    col_dif_dispatch<T>(forward, data + line_base(r), len, inner, run_len,
                                        sc.buf(0), sc.buf(1), sc.buf(2), sc.buf(3), st.dtw, fct);
                return;
            }
            const std::complex<T>* unused_sline = nullptr;
            std::complex<T>* unused_dline = nullptr;
            col_tile_loop4<1, T>(b, e, Bt, run_len, ntiles, run, tile, forward, len, inner, fct,
                                 data, line_base, nullptr, line_base, nullptr, line_base,
                                 std::size_t{0}, std::size_t{0}, line, unused_sline, unused_dline,
                                 &sc, st.dtw);
        });
        return;
    }
    const std::size_t group = lp.tile;
    const std::size_t ngroups = lp.units;
    const std::size_t nunits = nruns * ngroups;
    const std::size_t pitch = st.pitch;
    const std::size_t ws_elems = ws ? nd_ws_need(st) : 0;
    parallel_for(pool, nunits, total_elems, [&](std::size_t b, std::size_t e, std::size_t tid) {
        soa_scratch<T, 1> scratch(2 * pitch * group, ws_elems ? ws + tid * ws_elems : nullptr,
                                  ws_elems);
        auto* const buf = reinterpret_cast<std::complex<T>*>(scratch.buf(0));
        for (std::size_t u = b; u < e; ++u) {
            const std::size_t c0 = (u % ngroups) * group;
            const std::size_t gw = std::min(group, run_len - c0);
            auto* const line = data + line_base(u / ngroups) + c0;
            move_run<true, T>(line, inner, len, gw, buf, pitch);
            st.plan->execute_many(buf, gw, pitch, fct);
            move_run<false, T>(line, inner, len, gw, buf, pitch);
        }
    });
}

template<typename T, typename SrcBase, typename DstBase>
ADM_ALWAYS_INLINE void
apply_lines_strided_oop(const std::complex<T>* src, std::size_t src_line, std::size_t src_batch,
                        std::complex<T>* dst, std::size_t dst_line, std::size_t dst_batch,
                        std::size_t len, bool forward, const nd_axis_state<T>& st, T fct,
                        thread_pool* pool, std::size_t nruns, std::size_t run_len,
                        std::size_t total_elems, SrcBase src_base, DstBase dst_base) {
    if (st.lanes) {
        apply_lines_lane_dft<T>(st, src, src_line, src_batch, dst, dst_line, dst_batch, fct, pool,
                                nruns, run_len, total_elems, src_base, dst_base);
        return;
    }
    const std::size_t nthreads = pool_size(pool);
    // The source geometry alone picks the route, so the bits do not depend on the output layout.
    const line_plan lp = resolve_line_plan<T>(st, len, src_line, run_len, nruns, nthreads,
                                              src == dst, pool != nullptr, src_batch == 1);
    if (lp.route == line_route::col_dif) {
        const std::size_t Bt = lp.tile, ntiles = lp.units;
        const std::size_t nunits = nruns * ntiles;
        if (dst_batch != 1) {
            constexpr std::size_t W = xsimd::batch<T>::size;
            parallel_for(pool, nunits, total_elems, [&](std::size_t b, std::size_t e, std::size_t) {
                soa_scratch<T, 4> sc(st.col_codelet ? 0 : len * Bt);
                soa_scratch<std::complex<T>, 1> rows(len * Bt);
                for (std::size_t u = b; u < e; ++u) {
                    const std::size_t c0 = (u % ntiles) * Bt;
                    const std::size_t bc = std::min(Bt, run_len - c0);
                    const std::complex<T>* const sline = src + src_base(u / ntiles) + c0;
                    std::complex<T>* const dline = dst + dst_base(u / ntiles) + c0 * dst_batch;
                    if (st.col_codelet)
                        col_codelet_dispatch<T>(forward, sline, src_line, rows.buf(0), bc, bc, len,
                                                fct);
                    else
                        col_dif_dispatch<T>(forward, rows.buf(0), len, bc, bc, sc.buf(0), sc.buf(1),
                                            sc.buf(2), sc.buf(3), st.dtw, fct, sline, src_line);
                    if (dst_line == 1) {
                        // W whole lines at a time: the lines of dst can share one L1 set.
                        for (std::size_t g = 0; g < bc; g += W)
                            move_run<true, T>(rows.buf(0) + g, bc, len, std::min(W, bc - g),
                                              dline + g * dst_batch, dst_batch);
                        continue;
                    }
                    for (std::size_t g = 0; g < bc; ++g)
                        for (std::size_t p = 0; p < len; ++p)
                            dline[p * dst_line + g * dst_batch] = rows.buf(0)[p * bc + g];
                }
            });
            return;
        }
        parallel_for(pool, nunits, total_elems, [&](std::size_t b, std::size_t e, std::size_t) {
            std::size_t run = b / ntiles, tile = b % ntiles;
            const std::complex<T>* sline = src + src_base(run);
            std::complex<T>* dline = dst + dst_base(run);
            if (st.col_codelet) {
                std::complex<T>* unused_line = nullptr;
                col_tile_loop4<2, T>(b, e, Bt, run_len, ntiles, run, tile, forward, len, dst_line,
                                     fct, nullptr, src_base, src, src_base, dst, dst_base, src_line,
                                     dst_line, unused_line, sline, dline, nullptr, st.dtw);
                return;
            }
            soa_scratch<T, 4> sc(len * Bt);
            std::complex<T>* unused_line = nullptr;
            col_tile_loop4<3, T>(b, e, Bt, run_len, ntiles, run, tile, forward, len, dst_line, fct,
                                 nullptr, src_base, src, src_base, dst, dst_base, src_line,
                                 dst_line, unused_line, sline, dline, &sc, st.dtw);
        });
        return;
    }
    const std::size_t group = lp.tile;
    const std::size_t ngroups = lp.units;
    const std::size_t nunits = nruns * ngroups;
    // Contiguous output lines: each group moves straight to its place in dst and transforms there.
    const bool rows_out = dst_line == 1;
    const std::size_t pitch = rows_out ? dst_batch : st.pitch;
    parallel_for(pool, nunits, total_elems, [&](std::size_t b, std::size_t e, std::size_t) {
        soa_scratch<T, 1> scratch(rows_out ? 0 : 2 * pitch * group);
        for (std::size_t u = b; u < e; ++u) {
            const std::size_t c0 = (u % ngroups) * group;
            const std::size_t gw = std::min(group, run_len - c0);
            const std::size_t r = u / ngroups;
            const std::complex<T>* const sline = src + src_base(r) + c0 * src_batch;
            std::complex<T>* const dline = dst + dst_base(r) + c0 * dst_batch;
            std::complex<T>* const buf =
                rows_out ? dline : reinterpret_cast<std::complex<T>*>(scratch.buf(0));
            move_lines<true, T>(sline, src_line, src_batch, len, gw, buf, pitch);
            st.plan->execute_many(buf, gw, pitch, fct);
            if (!rows_out)
                move_lines<false, T>(dline, dst_line, dst_batch, len, gw, buf, pitch);
        }
    });
}

template<typename T>
void nd_apply_axis(std::complex<T>* data, std::size_t total, std::size_t len, std::size_t inner,
                   bool innermost, bool is_forward, const nd_axis_state<T>& st, T axis_fct,
                   thread_pool* pool = nullptr, T* ws = nullptr) {
    if (len <= 1) return;
    const std::size_t outer = st.plan_nruns;
    const auto zero = [](std::size_t) { return std::size_t{0}; };
    if (innermost && st.lanes)
        apply_lines_lane_dft<T>(st, data, 1, len, data, 1, len, axis_fct, pool, 1, outer, total,
                                zero, zero, ws);
    else if (innermost)
        apply_lines_contiguous<T>(data, len, st, axis_fct, pool, outer, total,
                                  [len](std::size_t r) { return r * len; }, len);
    else
        apply_lines_strided<T>(data, len, inner, is_forward, st, axis_fct, pool, outer, inner,
                               total, [len, inner](std::size_t r) { return r * (len * inner); },
                               ws);
}

template<typename T>
class nd_runtime_plan {
    friend struct route_census_access; // test/transforms/test_route_census.cpp reads the pool
    struct scale_plan {
        bool custom;
        T fct;
        std::size_t scale_axis;
    };

    struct M {
        std::vector<std::size_t> shape;
        bool is_forward = false;
        std::size_t total = 0;
        std::vector<nd_axis_state<T>> axes;
        std::unique_ptr<thread_pool> pool;
        // Null when every axis scratch fits the stack.
        std::shared_ptr<nd_ws_arena<T>> ws;
        bool fuse_planes = false;
        bool fast2d = false;
        bool fast3d = false;
        // Rank 1, serial, codelet or good_thomas route: the kernel itself, else null.
        codelet_fn_t<T> fast1d = nullptr;
        // The inverse kernel with the scale on its loads, else null.
        codelet_scaled_fn_t<T> fast1d_s = nullptr;
        // The per-call entry decision, fixed at build. fast_run_s replaces fast_run when
        // fast1d_s is bound, so the forward entry is the same.
        bool fast_run = false;
        bool fast_run_s = false;
        // default_transform_fct of the whole plan: the factor the axes apply with no extra pass.
        T def_fct = T(1);
        // A cold pool price on the batch pool, whose warm width differs.
        bool batch_warm = false;
    } m;

public:
    nd_runtime_plan() = default;
    // allow_fast2d = false keeps a rank-2 plan on the general path, so a test can compare both.
    // The plan uses `ws_share` (the arena of the other direction) if it holds the scratch need.
    nd_runtime_plan(span<const std::size_t> shape, bool is_forward, std::size_t nthreads = 1,
                    admiral::effort eff = admiral::effort::estimate, bool pin = false,
                    portable_trig::turns_memo* memo = nullptr, bool allow_fast2d = true,
                    std::shared_ptr<nd_ws_arena<T>> ws_share = nullptr,
                    pool_price pp = pool_price::by_effort);
    // True for a plan with a cold pool price whose warm form has another width or route. The
    // axis plans route again for it, so the caller asks it only at a second run.
    [[nodiscard]] bool wants_warm() const {
        return m.batch_warm ||
               std::any_of(m.axes.begin(), m.axes.end(), [](const nd_axis_state<T>& a) {
                   return a.plan && a.plan->wants_warm();
               });
    }
    // Puts the idle workers of each pool of the plan to sleep (thread_pool::rest).
    void rest() const {
        if (m.pool)
            m.pool->rest();
        for (const nd_axis_state<T>& a : m.axes)
            if (a.plan)
                a.plan->rest();
    }
    // Inline, so that a caller reaches the fast1d codelet with no call between.
    void execute(std::complex<T>* data, T fct = T(1)) const {
        if (m.fast_run)
            run_fast1d(data, data, fct);
        else if (m.fast_run_s)
            run_fast1d_s(data, data, fct);
        else
            execute_routes(data, fct);
    }
    // The codelets load the whole line before the first store, so fast1d runs in place too.
    void execute(const std::complex<T>* src, std::complex<T>* dst, T fct = T(1)) const {
        if (m.fast_run)
            run_fast1d(src, dst, fct);
        else if (m.fast_run_s)
            run_fast1d_s(src, dst, fct);
        else
            execute_routes(src, dst, fct);
    }

    [[nodiscard]] std::size_t size() const noexcept { return m.total; }
    [[nodiscard]] bool uses_fast2d() const noexcept { return m.fast2d; }
    [[nodiscard]] bool uses_fast3d() const noexcept { return m.fast3d; }
    [[nodiscard]] const std::shared_ptr<nd_ws_arena<T>>& ws_arena() const noexcept { return m.ws; }

private:
    // Rank-2 in-place fast path: the two axis bodies, called directly. No scale_plan, no
    // per-axis loop, no apply_lines_* , no parallel_for, no line-plan resolve.
    ADM_ALWAYS_INLINE void execute_fast2d(std::complex<T>* data, T f) const {
        const std::size_t n0 = m.shape[0];
        const std::size_t n1 = m.shape[1];
        // make_scale_plan puts a custom factor on the innermost axis of extent > 1, which under
        // this gate is axis 1; the default factor is the product 1/n1 * 1/n0 the two axes apply.
        const bool custom = f != m.def_fct;
        const T rowf = custom ? f : (m.is_forward ? T(1) : inv_extent<T>(n1));
        const T colf = custom ? T(1) : (m.is_forward ? T(1) : inv_extent<T>(n0));
        if (m.is_forward) codelet_dispatch_many<T, true >(data, n0, n1, n1, rowf);
        else              codelet_dispatch_many<T, false>(data, n0, n1, n1, rowf);
        col_codelet_dispatch<T>(m.is_forward, data, n1, data, n1, n1, n0, colf);
    }

    // Rank-3 cube fast path: the admission gate runs once in the constructor and
    // execute() only tests the flag. One driver call covers all three axes
    // (src/granule_cube.hpp), with the whole factor folded into the driver's innermost
    // pass. Below the granule dialect's ISA the admit predicate is compile-time false and the
    // cube templates never instantiate.
    template<unsigned N>
    ADM_ALWAYS_INLINE void fast3d_n(const std::complex<T>* src, std::complex<T>* dst,
                                    T f) const {
        if constexpr (granule_cube_admit_v<N, T> && is_codelet_catalog(N)) {
            if (m.is_forward) granule_cube_apply<N, T, true >(src, dst, f);
            else              granule_cube_apply<N, T, false>(src, dst, f);
        } else ADM_UNREACHABLE();
    }

    ADM_ALWAYS_INLINE void execute_fast3d(const std::complex<T>* src, std::complex<T>* dst,
                                          T f) const {
        // m.fast3d implies shape[0] in {4, 8}: the gate proves what the dispatch assumes.
        if (m.shape[0] == 4) fast3d_n<4>(src, dst, f);
        else               fast3d_n<8>(src, dst, f);
    }

    // execute() keeps only the fast1d call inline, so that path pays no frame setup of the
    // other routes.
    ADM_NOINLINE void execute_routes(std::complex<T>* data, T fct) const;
    ADM_NOINLINE void execute_routes(const std::complex<T>* src, std::complex<T>* dst, T fct) const;
    ADM_ALWAYS_INLINE void run_fast1d(const std::complex<T>* src, std::complex<T>* dst,
                                      T fct) const {
        m.fast1d(src, dst);
        if (fct != T(1))
            scale_inplace(dst, m.total, fct);
    }
    // Not inline: an indirect tail call in execute() adds a stack realignment to the forward entry.
    ADM_NOINLINE void run_fast1d_s(const std::complex<T>* src, std::complex<T>* dst, T fct) const {
        m.fast1d_s(src, dst, fct);
    }
    ADM_NOINLINE void execute_nd(std::complex<T>* data, T fct) const;
    ADM_NOINLINE void execute_nd(const std::complex<T>* src, std::complex<T>* dst, T fct) const;
    [[nodiscard]] scale_plan make_scale_plan(T f) const {
        const bool custom = f != m.def_fct;
        std::size_t axis = m.shape.size();
        if (custom)
            for (std::size_t di = 0; di < m.shape.size(); ++di) {
                const std::size_t d = m.shape.size() - 1 - di;
                if (m.shape[d] > 1) { axis = d; break; }
            }
        return {custom, f, axis};
    }
    // Without a custom factor, each axis applies its own default factor.
    [[nodiscard]] T axis_fct(const scale_plan& sp, std::size_t d) const {
        if (!sp.custom)
            return default_transform_fct<T>(m.is_forward, m.shape[d]);
        return d == sp.scale_axis ? sp.fct : T(1);
    }
};

template<typename T>
nd_runtime_plan<T>::nd_runtime_plan(span<const std::size_t> shape, bool is_forward,
                                    std::size_t nthreads, admiral::effort eff, bool pin,
                                    portable_trig::turns_memo* memo, bool allow_fast2d,
                                    std::shared_ptr<nd_ws_arena<T>> ws_share, pool_price pp) {
    m.shape.assign(shape.begin(), shape.end());
    m.is_forward = is_forward;
    const auto total = extent_product(m.shape);
    if (!total) ADM_UNLIKELY throw size_error("Plan size must be greater than 0");
    m.total = *total;
    bool batch_threadable = false;
    for (const std::size_t d : m.shape) {
        if (d == 0) continue;
        const std::size_t units = m.total / d;
        batch_threadable |= units >= 2 && m.total >= kThreadMinElems && d > 1;
    }
    bool cold_pool = false;
    if (nthreads == 0 && batch_threadable) {
        batch_work<T> w;
        for (const std::size_t d : m.shape)
            if (d > 1)
                w.add(double(m.total / d), d);
        cold_pool = is_cold(pp, eff);
        nthreads = batch_thread_width(m.total, w, m.shape.size(),
                                      cold_pool ? sat_elems(m.total, sizeof(std::complex<T>)) : 0);
        m.batch_warm =
            pp == pool_price::cold && batch_thread_width(m.total, w, m.shape.size(), 0) != nthreads;
    }
    if (nthreads > 1 && batch_threadable)
        m.pool = std::make_unique<thread_pool>(
            nthreads, pin, cold_pool,
            m.shape.size() != 2 || m.total <= kNearNodes2dMaxBytes / sizeof(std::complex<T>));
    // Run the last two axes plane by plane when the plane fits L2 and the array does not: below
    // that the unfused chain is cache-resident end to end, above it the plane itself spills L2.
    // Bytes. derived: the plane fits the L2 and the array does not.
    if (m.shape.size() >= 3 && m.pool == nullptr) {
        const std::size_t ndim = m.shape.size();
        const std::size_t plane = m.shape[ndim - 1] * m.shape[ndim - 2];
        const cache_bytes& cc = cpu_cache();
        m.fuse_planes = cc.l2 != 0 && plane * sizeof(std::complex<T>) <= cc.l2
                        && m.total * sizeof(std::complex<T>) > cc.l2;
    }
    m.axes.resize(m.shape.size());
    // nthreads for the line-route decision comes from the plan's own pool, immutable from here
    // on, never from any per-call state.
    const std::size_t route_nthreads = pool_size(m.pool.get());
    std::size_t inner = 1;
    for (std::size_t di = 0; di < m.shape.size(); ++di) {
        const std::size_t d = m.shape.size() - 1 - di;
        const bool innermost = d == m.shape.size() - 1;
        const std::size_t units = m.total / m.shape[d];
        const bool threads_above = units >= 2 && m.total >= kThreadMinElems;
        const std::size_t axis_threads = threads_above ? 1 : nthreads;
        // The innermost axis finds each row outside of L2, and the fastest chain there is not the
        // one of a line that stays in L1. So it races on rows that take twice the L2, half for
        // the input and half for the output. measured: Rome, 2026-12-24. For f32 128, 2x8x8 ties
        // with 4x4x8 on one line and takes 9% longer in 128^3.
        const std::size_t race_rows =
            innermost ? std::clamp<std::size_t>(
                            cpu_cache().l2 / (m.shape[d] * sizeof(std::complex<T>)), 1, units)
                      : 1;
        m.axes[d] = make_nd_axis_state<T>(m.shape[d], inner, is_forward, innermost, axis_threads,
                                          route_nthreads, eff, pin, memo, true, pp, race_rows);
        // Every non-innermost axis always dispatches through apply_lines_strided with this same
        // (len=m.shape[d], inner, nruns) triple on every future execute(): inner is this loop's
        // running product regardless of fuse_planes (fusing only ever changes which axes share
        // a `total`, never the per-axis stride product), and nruns is 1 for the second-to-last
        // axis exactly when fuse_planes folds it into the per-plane pass, m.total/(len*inner)
        // otherwise -- both in-place and out-of-place execute_nd agree, so the route/tile/unit
        // decision computed once here from these values is valid for the plan's whole life.
        if (m.shape[d] > 1) {
            // nruns is plan-invariant (total, shape[d] and inner never change after construction),
            // so nd_apply_axis reads m.axes[d].plan_nruns instead of recomputing total/(len*inner)
            // on every execute(). Both execute_nd overloads pass total=plane (not m.total) for the
            // second-to-last axis under fuse_planes (in-place's fused loop, and out-of-place's own
            // call a few lines below its row loop): plane/(shape[d]*inner) == 1 there, since
            // inner==len. Only the in-place fused loop ever reaches the innermost axis under
            // fuse_planes -- out-of-place never calls nd_apply_axis on it, that row goes through
            // in_st.plan->execute/codelet_dispatch_many_oop instead -- where total=plane and
            // inner==1 give plane/len == shape[ndim-2], not m.total/len. Every other case (both
            // overloads' non-fused axes) passes m.total, so the plain formula holds there.
            const std::size_t ndim = m.shape.size();
            const std::size_t nruns = (m.fuse_planes && d + 2 == ndim) ? 1
                                     : (m.fuse_planes && d + 1 == ndim) ? m.shape[ndim - 2]
                                                                        : m.total / (m.shape[d] * inner);
            m.axes[d].plan_nruns = nruns;
            if (!innermost) {
                const line_plan lp = resolve_line_plan<T>(m.axes[d], m.shape[d], inner, inner, nruns,
                                                          route_nthreads, true, m.pool != nullptr);
                m.axes[d].route_cached = true;
                m.axes[d].route = lp.route;
                m.axes[d].tile = lp.tile;
                m.axes[d].units = lp.units;
            }
        }
        inner *= m.shape[d];
    }
    // ADMISSION PREDICATE of the rank-2 fast path. Every term is a property the general path
    // would have recomputed on every execute(): rank 2, serial, both extents > 1, the row axis
    // reaching codelet_dispatch_many through plan_impl::execute_many (batch_takes_codelet), and the
    // col axis reaching col_codelet_dispatch as ONE tile of one run. Anything else keeps the
    // general path.
    if (m.shape.size() == 2 && m.pool == nullptr && !m.fuse_planes && m.shape[0] > 1 &&
        m.shape[1] > 1 && allow_fast2d) {
        const nd_axis_state<T>& row = m.axes[1];
        const nd_axis_state<T>& col = m.axes[0];
        m.fast2d = row.plan && batch_takes_codelet(m.shape[1]) && row.plan_nruns == m.shape[0] &&
                   col.col_codelet && col.route_cached && col.route == line_route::col_dif &&
                   col.units == 1 && col.plan_nruns == 1;
    }
    // ADMISSION PREDICATE of the rank-3 cube fast path (the granule-cube seat). Every
    // term is a property the general path would recompute on every execute(): rank 3,
    // serial, unfused, equal extents in the decoupled cube admission set
    // (granule_cube_admit_v, which folds the ADM_GRANULE_ADMIT_OFF define), with the leaf the
    // driver can actually reach (a catalog that drops 4 or 8 keeps the general path).
    if constexpr (kGranuleFmaddsub) {
        if (m.shape.size() == 3 && m.pool == nullptr && !m.fuse_planes) {
            const std::size_t n = m.shape[0];
            const bool admit4 = n == 4 && granule_cube_admit_v<4, T> && is_codelet_catalog(4);
            const bool admit8 = n == 8 && granule_cube_admit_v<8, T> && is_codelet_catalog(8);
            m.fast3d = (admit4 || admit8) && m.shape[1] == n && m.shape[2] == n;
        }
    }
    m.def_fct = default_transform_fct<T>(is_forward, m.total);
    // Rank 1, serial, codelet or good_thomas route: execute() calls the kernel directly. The
    // fast-path decision is plan-invariant (the resolved kernel), so it binds here, not per call.
    if (m.shape.size() == 1 && m.shape[0] > 1 && m.pool == nullptr) {
        const std::optional<plan_impl<T>>& p0 = m.axes[0].plan;
        using rk = typename plan_impl<T>::route_kind;
        if (p0 && p0->route() == rk::codelet) {
            m.fast1d = is_forward ? codelet_fn<T, true>(m.shape[0])
                                  : codelet_fn<T, false>(m.shape[0]);
            if (!is_forward) m.fast1d_s = codelet_scaled_fn<T>(m.shape[0]);
        } else if (p0 && p0->route() == rk::good_thomas) {
            m.fast1d = is_forward ? good_thomas_catalog::fn<T, true>(m.shape[0])
                                  : good_thomas_catalog::fn<T, false>(m.shape[0]);
            if (!is_forward) m.fast1d_s = good_thomas_catalog::fn<T, false, T>(m.shape[0]);
        }
    }
    std::size_t need = 0;
    for (const auto& st : m.axes) need = std::max(need, nd_ws_need(st));
    need *= pool_size(m.pool.get());
    // A 1-D plan on the threaded large route takes its workspace from the arena. A workspace
    // freed per execute is released to the OS, and each release interrupts each cpu of a
    // spinning pool for a TLB shootdown.
    if (m.shape.size() == 1) {
        const std::optional<plan_impl<T>>& p0 = m.axes[0].plan;
        if (p0)
            need = std::max(need, 2 * p0->ws_elems());
    }
    if (need != 0 && ws_share != nullptr && ws_share->elems >= need) {
        m.ws = std::move(ws_share);
    } else if (need != 0) {
        m.ws = std::make_shared<nd_ws_arena<T>>();
        m.ws->elems = need;
        m.ws->buf = make_aligned_buffer<T>(need);
    }
    m.fast_run = m.fast1d != nullptr && m.fast1d_s == nullptr;
    m.fast_run_s = m.fast1d_s != nullptr;
}

template<typename T>
void nd_runtime_plan<T>::execute_routes(std::complex<T>* data, T fct) const {
    if (m.fast2d) {
        execute_fast2d(data, fct);
        return;
    }
    if constexpr (kGranuleFmaddsub)
        if (m.fast3d) {
            execute_fast3d(data, data, fct);
            return;
        }
    const std::size_t ndim = m.shape.size();
    if (ndim == 1) {
        const nd_axis_state<T>& ax0 = m.axes[0];
        if (ax0.plan) {
            const nd_ws_lease<T> ws(m.ws.get());
            ax0.plan->execute(data, data, fct, reinterpret_cast<std::complex<T>*>(ws.get()));
            return;
        }
    }
    execute_nd(data, fct);
}

template<typename T>
void nd_runtime_plan<T>::execute_nd(std::complex<T>* data, T fct) const {
    const std::size_t ndim = m.shape.size();
    const scale_plan sp = make_scale_plan(fct);
    const std::size_t plane_axes = m.fuse_planes ? 2 : ndim;
    const std::size_t plane = m.fuse_planes ? m.shape[ndim - 1] * m.shape[ndim - 2] : m.total;
    const nd_ws_lease<T> ws(m.ws.get());
    std::size_t inner = 1;
    for (std::size_t off = 0; off < m.total; off += plane) {
        inner = 1;
        for (std::size_t di = 0; di < plane_axes; ++di) {
            const std::size_t d = ndim - 1 - di;
            nd_apply_axis<T>(data + off, plane, m.shape[d], inner,
                             d == ndim - 1, m.is_forward, m.axes[d],
                             axis_fct(sp, d), m.pool.get(), ws.get());
            inner *= m.shape[d];
        }
    }
    for (std::size_t di = plane_axes; di < ndim; ++di) {
        const std::size_t d = ndim - 1 - di;
        nd_apply_axis<T>(data, m.total, m.shape[d], inner,
                         false, m.is_forward, m.axes[d],
                         axis_fct(sp, d), m.pool.get(), ws.get());
        inner *= m.shape[d];
    }
    if (sp.custom && sp.scale_axis == ndim) scale_inplace(data, m.total, sp.fct);
}

template<typename T>
void nd_runtime_plan<T>::execute_routes(const std::complex<T>* src, std::complex<T>* dst,
                                        T fct) const {
    if (src == dst) { execute_routes(dst, fct); return; }
    if constexpr (kGranuleFmaddsub)
        if (m.fast3d) {
            execute_fast3d(src, dst, fct);
            return;
        }
    if (m.shape.empty()) {
        const scale_plan sp = make_scale_plan(fct);
        *dst = sp.custom ? *src * sp.fct : *src;
        return;
    }
    if (m.shape.size() == 1) {
        const nd_axis_state<T>& ax0 = m.axes[0];
        if (ax0.plan) {
            const nd_ws_lease<T> ws(m.ws.get());
            ax0.plan->execute(src, dst, fct, reinterpret_cast<std::complex<T>*>(ws.get()));
            return;
        }
    }
    execute_nd(src, dst, fct);
}

template<typename T>
void nd_runtime_plan<T>::execute_nd(const std::complex<T>* src, std::complex<T>* dst, T fct) const {
    const std::size_t ndim = m.shape.size();
    const std::size_t len = m.shape[ndim - 1];
    const nd_axis_state<T>& in_st = m.axes[ndim - 1];
    const scale_plan sp = make_scale_plan(fct);
    const T row_fct = axis_fct(sp, ndim - 1);
    const std::size_t plane = m.fuse_planes ? len * m.shape[ndim - 2] : m.total;
    const nd_ws_lease<T> ws(m.ws.get());
    const auto zero = [](std::size_t) { return std::size_t{0}; };
    for (std::size_t off = 0; off < m.total; off += plane) {
        const std::complex<T>* const ps = src + off;
        std::complex<T>* const pd = dst + off;
        const auto rows = [&](std::size_t b, std::size_t e, std::size_t) {
            // The in-place row pass reaches codelet_dispatch_many at every catalog length
            // (plan_impl::execute_many), so this twin must too: same bits in both modes.
            if (batch_takes_codelet(len)) {
                with_direction(m.is_forward, [&](auto fwd) {
                    codelet_dispatch_many_oop<T, fwd>(ps + b * len, pd + b * len, e - b, len, len,
                                                      len, row_fct);
                });
                return;
            }
            for (std::size_t r = b; r < e; ++r)
                in_st.plan->execute(ps + r * len, pd + r * len, row_fct);
        };
        if (in_st.lanes)
            apply_lines_lane_dft<T>(in_st, ps, 1, len, pd, 1, len, row_fct, m.pool.get(), 1,
                                    plane / len, plane, zero, zero, ws.get());
        else
            parallel_for(m.pool.get(), plane / len, plane, rows);
        if (m.fuse_planes)
            nd_apply_axis<T>(pd, plane, m.shape[ndim - 2], len, false, m.is_forward,
                             m.axes[ndim - 2], axis_fct(sp, ndim - 2), nullptr, ws.get());
    }
    std::size_t inner = m.fuse_planes ? plane : len;
    for (std::size_t di = m.fuse_planes ? 2 : 1; di < ndim; ++di) {
        const std::size_t d = ndim - 1 - di;
        nd_apply_axis<T>(dst, m.total, m.shape[d], inner,
                         false, m.is_forward, m.axes[d],
                         axis_fct(sp, d), m.pool.get(), ws.get());
        inner *= m.shape[d];
    }
    if (sp.custom && sp.scale_axis == ndim) scale_inplace(dst, m.total, sp.fct);
}

extern template class nd_runtime_plan<float>;
extern template class nd_runtime_plan<double>;

}

#include "undef_macros.hpp"
