#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <admiral/detail/radix_set.hpp>
#include <admiral/errors.hpp>

#include <poet/poet.hpp>
#include "simd.hpp"

#include "cache.hpp"
#include "ct_math.hpp"
#include "cxx_compat.hpp"
#include "math.hpp"
#include "scratch.hpp"
#include "twiddle_row.hpp"
#include "portable_trig.hpp"

namespace admiral {
namespace detail {

struct dif_factor_plan {
    static constexpr std::size_t max_passes = 32;

    std::array<std::size_t, max_passes> radices{};
    std::size_t count = 0;

    constexpr dif_factor_plan() = default;
    constexpr dif_factor_plan(std::initializer_list<std::size_t> rs) {
        for (const std::size_t r : rs) push(r);
    }

    constexpr void push(std::size_t radix) {
        if (count < max_passes) {
            radices[count++] = radix;
        }
    }

    [[nodiscard]] constexpr std::size_t operator[](std::size_t index) const {
        return radices[index];
    }
};

// Baked chains for the 235-smooth sizes up to kDifElectedMaxN, one table per cost-model key
// (sizeof(T), xsimd::batch<T>::size, poet::vector_register_count()). The live election is a
// pure function of that key: its cost rows (dif_cost_table, dif_surface) are keyed the same
// way and it reads no cache size. tools/gen_chain_table.cpp prints each table from the live
// election of a build at its key, so a row is valid only at that key. A key with no table
// runs the live election.
// Keys. derived: each table is the live election of a build at its key.
struct dif_elected_row {
    std::uint32_t n;
    std::uint8_t count;
    std::uint8_t radix[15];
};

// Elements. measured: SPR, 2026-12-22. The live election takes 2 to 5 us: half of a plan build at
// 1000, a third at 4096, an eighth at 16384.
inline constexpr std::size_t kDifElectedMaxN = 4096;

[[nodiscard]] constexpr bool dif_elected_size(std::size_t n) {
    if (n < 2 || n > kDifElectedMaxN) return false;
    for (const std::size_t p : {std::size_t{2}, std::size_t{3}, std::size_t{5}})
        while (n % p == 0) n /= p;
    return n == 1;
}

template<std::size_t Bytes, std::size_t W, std::size_t Regs>
struct dif_elected_table {};

#include "elected_chains.inc"

template<typename T>
using dif_elected_table_t =
    dif_elected_table<sizeof(T), xsimd::batch<T>::size, poet::vector_register_count()>;

template<typename, typename = void>
struct dif_elected_has_rows : std::false_type {};
template<typename X>
struct dif_elected_has_rows<X, std::void_t<decltype(X::rows)>> : std::true_type {};
template<typename T>
inline constexpr bool dif_elected_table_applies =
    dif_elected_has_rows<dif_elected_table_t<T>>::value;

template<typename T>
[[nodiscard]] inline const dif_elected_row* dif_elected_lookup(std::size_t n) {
    const auto& rows = dif_elected_table_t<T>::rows;
    const dif_elected_row* const end = rows + sizeof(rows) / sizeof(rows[0]);
    const auto* at = std::lower_bound(rows, end, static_cast<std::uint32_t>(n),
                                      [](const dif_elected_row& r, std::uint32_t k) {
                                          return r.n < k;
                                      });
    return (at != end && at->n == n) ? at : nullptr;
}

// The one spelling for a throw-on-miss poet dispatch over dif_radix_set: dif_driver and
// dif_col_driver route every radix probe through it.
template<typename Maker, typename... Args>
decltype(auto) dispatch_dif_radix(std::size_t ip, Maker&& maker, Args&&... args) {
    return poet::dispatch(poet::throw_on_no_match, std::forward<Maker>(maker),
                          poet::dispatch_param<dif_radix_set>{ip}, std::forward<Args>(args)...);
}

template<std::size_t... Rs>
constexpr auto radix_seq_to_array(std::integer_sequence<std::size_t, Rs...>) {
    return std::array{Rs...};
}
inline constexpr auto dif_candidate_radices = radix_seq_to_array(dif_radix_set{});

using dif_generic_radix_seq =
    std::integer_sequence<std::size_t, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
                          61, 67, 71, 73, 79, 83, 89, 97>;
inline constexpr auto dif_generic_radices = radix_seq_to_array(dif_generic_radix_seq{});
[[nodiscard]] constexpr bool dif_is_generic_radix(std::size_t r) {
    const std::size_t* const first = dif_generic_radices.data();
    const std::size_t* const last = first + dif_generic_radices.size();
    return detail::const_find(first, last, r) != last;
}

using dif_ip_radix_set = dif_radix_set;

// Cycles per element with full lanes: ido >= W, 1 < ido < W, ido == 1. dif_lane_waste adds the
// empty lanes. measured: Rome, 2026-12-24. A valley of twice the value counts them twice and loses
// 23% at 300 (f32).
struct dif_cost_row { double vec, valley, last; };

// Bytes per cycle. measured: Neoverse N2, 2026-12-22. 4 to 16 tie, 24 loses up to 47%.
inline constexpr double kL2BwBytesPerCyc = 12.6;

template<typename T>
[[nodiscard]] constexpr dif_cost_row dif_analytical_cost(std::size_t radix) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t regs = poet::vector_register_count();
    constexpr double bytes_pe = 4.0 * sizeof(T);
    const bool pow2 = detail::has_single_bit(radix);
    const double flops = radix == 2 ? 5 : radix == 3 ? 8 : radix == 4 ? 8.5
                       : radix == 5 ? 12 : radix == 7 ? 16 : radix == 8 ? 12.5
                       : radix == 9 ? 19 : radix == 11 ? 22 : radix == 15 ? 34
                       : radix == 16 ? 17 : radix == 25 ? 24 : 21.5;
    const double r = static_cast<double>(radix);
    const double liv = !pow2 ? r + 9.0
                     : radix <= 8 ? 2.0 * r + 6.0
                     : radix == 16 ? 24.0 : 26.0;
    const double bw = bytes_pe / kL2BwBytesPerCyc;
    const double traffic = bw * (1.0 + 0.056 * (radix > 4 ? r - 4.0 : 0.0));
    const double comp = flops / (0.77 * 4.0 * static_cast<double>(W));
    const double spill = 1.5 * (liv > static_cast<double>(regs) ? liv - static_cast<double>(regs) : 0.0)
                       / static_cast<double>(W);
    const double vec = (comp > traffic ? comp : traffic) + spill;
    const double vall = vec * 1.25;
    const double lastc = (comp > bw ? comp : bw) + 0.5 * spill;
    return {vec, vall, lastc};
}

inline constexpr std::array<std::size_t, 12> dif_cost_radices{2, 3, 4, 5, 7, 8, 11, 16, 32, 9, 15, 25};

[[nodiscard]] constexpr std::size_t dif_cost_index(std::size_t radix) {
    const std::size_t* const first = dif_cost_radices.data();
    return static_cast<std::size_t>(
        const_find(first, first + dif_cost_radices.size(), radix) - first);
}

static_assert(dif_cost_index(25) < dif_cost_radices.size(),
              "dif_cost_radices lost a measured radix");

template<std::size_t Bytes, std::size_t W, std::size_t Regs>
struct dif_cost_table {};

template<> struct dif_cost_table<8, 4, 16> {
    static constexpr dif_cost_row t[12] = {
        {2.23, 2.23, 2.28}, {2.10, 2.10, 2.08}, {2.62, 2.62, 2.39},
        {2.53, 2.53, 2.38}, {3.50, 3.50, 3.04}, {6.10, 6.10, 2.70},
        {4.19, 4.19, 4.26}, {6.01, 6.01, 4.66}, {7.00, 7.00, 5.84},
        {99.0, 99.0, 99.0}, {99.0, 99.0, 99.0}, {99.0, 99.0, 99.0}};
};
template<> struct dif_cost_table<8, 2, 16> {
    static constexpr dif_cost_row t[12] = {
        {2.76, 2.76, 2.43}, {2.18, 2.18, 2.16}, {2.84, 2.84, 2.34},
        {2.73, 2.73, 2.22}, {3.26, 3.26, 3.11}, {9.99, 9.99, 3.84},
        {4.83, 4.83, 4.51}, {10.2, 10.2, 7.77}, {11.2, 11.2, 8.70},
        {99.0, 99.0, 99.0}, {99.0, 99.0, 99.0}, {99.0, 99.0, 99.0}};
};
template<> struct dif_cost_table<4, 8, 16> {
    static constexpr dif_cost_row t[12] = {
        {1.10, 0.90, 1.68}, {1.07, 1.81, 1.68}, {1.33, 1.98, 1.69},
        {1.17, 1.33, 1.27}, {1.52, 2.96, 1.50}, {3.00, 1.62, 1.51},
        {2.05, 4.61, 1.81}, {2.98, 10.1, 2.31}, {3.39, 11.3, 2.47},
        {99.0, 99.0, 99.0}, {99.0, 99.0, 99.0}, {99.0, 99.0, 99.0}};
};
template<> struct dif_cost_table<4, 4, 16> {
    static constexpr dif_cost_row t[12] = {
        {1.42, 1.42, 1.26}, {1.20, 1.20, 1.18}, {1.55, 1.55, 1.06},
        {1.42, 1.42, 1.38}, {1.72, 1.72, 1.84}, {2.60, 2.60, 1.15},
        {2.38, 2.38, 2.46}, {5.07, 5.07, 3.79}, {5.78, 5.78, 3.86},
        {99.0, 99.0, 99.0}, {99.0, 99.0, 99.0}, {99.0, 99.0, 99.0}};
};

template<typename, typename = void>
struct dif_cost_table_has_t : std::false_type {};
template<typename X>
struct dif_cost_table_has_t<X, std::void_t<decltype(X::t)>> : std::true_type {};
template<typename, typename = void>
struct dif_surface_has_c : std::false_type {};
template<typename X>
struct dif_surface_has_c<X, std::void_t<decltype(X::c)>> : std::true_type {};

template<typename T>
[[nodiscard]] constexpr dif_cost_row dif_measured_cost(std::size_t radix) {
    using table = dif_cost_table<sizeof(T), xsimd::batch<T>::size, poet::vector_register_count()>;
    if constexpr (dif_cost_table_has_t<table>::value) {
        if (dif_cost_index(radix) < dif_cost_radices.size()) return table::t[dif_cost_index(radix)];
        if (const auto s = coprime_split(radix); s.first != 0) {
            const dif_cost_row a = dif_measured_cost<T>(s.first), b = dif_measured_cost<T>(s.second);
            return {a.vec + b.vec, a.valley + b.valley, a.last + b.last};
        }
    }
    return dif_analytical_cost<T>(radix);
}

template<std::size_t Bytes, std::size_t W, std::size_t Regs>
struct dif_surface {};

template<> struct dif_surface<8, 8, 32> {
    static constexpr std::array<double, 9> c{
        0.4132, 0.0185, 7.4518, 1.871, 2.246, 0.0365, 29.3, 0.0324, 0.818};
    static constexpr std::array<double, 12> arith{206, 568, 570, 875, 1465, 1512, 3131, 4610, 10375,
                                                  2246, 4698, 7654};
};
template<> struct dif_surface<4, 16, 32> {
    static constexpr std::array<double, 9> c{
        0.1582, 0.0087, 5.5862, 0.992, 0.441, 0.0272, 24.8, 0.0293, 0.440};
    static constexpr std::array<double, 12> arith{246, 602, 620, 1053, 1764, 1637, 3485, 4812, 10525,
                                                  2444, 5484, 8225};
};

template<typename T>
using dif_surface_t = dif_surface<sizeof(T), xsimd::batch<T>::size, poet::vector_register_count()>;
template<typename T>
inline constexpr bool dif_surface_is_analytic = dif_surface_has_c<dif_surface_t<T>>::value;

template<typename T>
[[nodiscard]] constexpr std::size_t dif_pass_footprint_bytes(std::size_t span,
                                                             std::size_t radix,
                                                             std::size_t ido) {
    return (4u * span + (ido > 1u ? 2u * (radix - 1u) * ido : 0u)) * sizeof(T);
}

template<typename T>
[[nodiscard]] constexpr double cyc_per_pt_l1_resident(std::size_t radix) {
    using S = dif_surface_t<T>;
    return S::c[0] + S::c[1] * std::sqrt(S::arith[dif_cost_index(radix)]);
}

template<typename T>
[[nodiscard]] constexpr double valley_underfill_cyc(std::size_t ido) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    if (ido <= 1 || ido >= W) return 0.0;
    return dif_surface<sizeof(T), xsimd::batch<T>::size,
                       poet::vector_register_count()>::c[2]
           / static_cast<double>(ido);
}

// Bytes. derived: the L1D (48 KiB) and the L2 (2 MiB) of SPR. Kept apart from cache.hpp on purpose.
inline constexpr std::size_t kSurfaceL1dBytes = 48u * 1024u;
inline constexpr std::size_t kSurfaceL2Bytes  = 2u * 1024u * 1024u;

template<typename T>
[[nodiscard]] constexpr double footprint_cache_level_cpe(std::size_t radix,
                                                         std::size_t bytes) {
    if (bytes <= kSurfaceL1dBytes) return 0.0;
    if (bytes <= kSurfaceL2Bytes) return dif_surface_t<T>::c[3];
    const std::size_t idx = dif_cost_index(radix);
    return dif_surface_t<T>::c[4]
         + (idx < dif_cost_radices.size()
                ? dif_surface_t<T>::c[5] * std::sqrt(dif_surface_t<T>::arith[idx])
                : 0.0);
}

template<typename T>
[[nodiscard]] constexpr double amortized_launch_cpe(std::size_t span) {
    return dif_surface<sizeof(T), xsimd::batch<T>::size,
                       poet::vector_register_count()>::c[6]
           / static_cast<double>(span);
}

template<typename T>
[[nodiscard]] constexpr double terminal_pass_cpe(std::size_t radix, std::size_t span) {
    using S = dif_surface_t<T>;
    return S::c[8] + S::c[7] * S::arith[dif_cost_index(radix)] / static_cast<double>(span);
}

// Bytes. measured: SPR, Genoa, 2026-12-22. Half of a 2 MiB L2 loses 21 of 78 changed cells and
// wins 20.
inline constexpr std::size_t kResidentBytes = 128u * 1024u;

[[nodiscard]] constexpr double dif_footprint_mult(std::size_t radix, std::size_t ido,
                                                  std::size_t side_bytes) {
    if (ido < 512 || side_bytes <= kResidentBytes)
        return 1.0;
    // Ratio. measured: Rome, Icelake, Genoa, Neoverse N2, 2026-12-22. No multiplier loses 10% on
    // Rome and 24% on Genoa (f32).
    return radix >= 32 ? 1.67 : 1.28;
}

// A veto on a stage with 1 < ido < W. Cycles per element. derived: a chain has at most 15 stages of
// at most 128 cycles. The rounding of a sum with 1e5 hides dif_order_eps at 23 lengths below
// 120000.
inline constexpr double kValleyPenalty = 3e3;

[[nodiscard]] constexpr double dif_interior_kernel_mult(std::size_t radix) {
    constexpr double regs = static_cast<double>(poet::vector_register_count());
    if (detail::has_single_bit(radix) && radix >= 4) {
        const double live = 2.0 * static_cast<double>(radix);
        return live > regs ? 1.0 + 0.5 * (live - regs) / regs : 1.0;
    }
    return 1.0;
}

template<typename T>
[[nodiscard]] constexpr double dif_placement_mult(std::size_t N, std::size_t ido,
                                                  std::size_t radix) {
    if (ido == 1 || 2 * sizeof(T) * N > kResidentBytes) return 1.0;
    return dif_interior_kernel_mult(radix);
}

// N > 0. Every stage-cost call runs this test, so the factor 2 goes in one shift.
[[nodiscard]] constexpr bool is_pentanomial(std::size_t N) {
    N >>= detail::countr_zero(N);
    while (N % 5u == 0u) N /= 5u;
    return N == 1u;
}

[[nodiscard]] constexpr bool dif_radix_admissible(std::size_t N, std::size_t radix) {
    return radix != 25 || is_pentanomial(N);
}

// Radix. measured: Icelake, 2026-12-22. No wide radix loses up to 44% (f32, 512-bit).
inline constexpr std::size_t kValleyWideRadix = 15;

template<typename T>
[[nodiscard]] constexpr double dif_valley_penalty(std::size_t ido, std::size_t radix) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    if (ido <= 1 || ido >= W) return 0.0;
    return radix >= kValleyWideRadix ? 2.0 * kValleyPenalty : kValleyPenalty;
}

// Cycles per point. measured: SPR, Icelake, Rome, 2026-12-22. 2 and 4 lose up to 2%.
inline constexpr double kConvCyc = 3.0;

template<typename T>
[[nodiscard]] constexpr double generic_prime_cost(std::size_t g) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    std::size_t L = g - 1, sumf = 0, m = L;
    for (std::size_t d = 2; d * d <= m; ++d)
        while (m % d == 0) { sumf += d; m /= d; }
    if (m > 1) sumf += m;
    return kConvCyc * static_cast<double>(L * sumf)
           / (static_cast<double>(g) * static_cast<double>(W));
}
// Two orders of the same radices can have one price. This term puts the smaller radix first, so the
// rounding of the sum does not choose. measured: SPR, 2026-12-22, 1.2% at 32 registers, 6% at 16.
[[nodiscard]] constexpr double dif_order_eps(std::size_t n, std::size_t radix) {
    return 1e-9 * static_cast<double>(radix) * static_cast<double>(n);
}

// The lanes in the vectors of a stage over the lanes in use. A tile takes its lanes from the
// columns, and the last pass (ido == 1) from the rows. measured: Icelake, Genoa, Rome, 2026-12-24.
// No waste loses 2% on the mean of 418 lengths and 64% at 5832 (f64, Icelake).
// SSE and NEON have no masked load, so a tile with a tail of two or more lanes moves them one at a
// time, which costs a second vector. measured: EPYC 9V74 (SSE), Neoverse N2, 2026-12-24. A tail of
// 1.5 to 2.5 vectors ties, one vector loses 6% on the mean of 370 lengths (f32, N2).
template<typename T>
[[nodiscard]] constexpr double dif_lane_waste(std::size_t N, std::size_t n, std::size_t radix) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    const bool last = n == radix;
    const std::size_t lanes = last ? N / n : n / radix;
    if (lanes % W == 0)
        return 1.0;
    const bool by_lane = !XSIMD_WITH_AVX && !XSIMD_WITH_SVE && !last && lanes % W > 1u;
    const std::size_t vectors = (lanes + W - 1u) / W + (by_lane ? 1u : 0u);
    return static_cast<double>(vectors * W) / static_cast<double>(lanes);
}

template<typename T>
[[nodiscard]] constexpr double dif_generic_stage_cost(std::size_t N, std::size_t n,
                                                      std::size_t g) {
    const std::size_t ido = n / g;
    const double mask_waste = dif_lane_waste<T>(N, n, g);
    if constexpr (dif_surface_is_analytic<T>) {
        const std::size_t B = dif_pass_footprint_bytes<T>(N, g, ido);
        const double per_elem = generic_prime_cost<T>(g) * mask_waste
                                + footprint_cache_level_cpe<T>(g, B)
                                + amortized_launch_cpe<T>(N);
        return per_elem * static_cast<double>(N) + dif_order_eps(n, g);
    } else {
        return generic_prime_cost<T>(g) * mask_waste *
                   dif_footprint_mult(g, ido, N * 2u * sizeof(T)) * static_cast<double>(N) +
               dif_order_eps(n, g);
    }
}

template<typename T>
[[nodiscard]] constexpr double dif_stage_cost_tape(std::size_t N, std::size_t n,
                                                   std::size_t radix) {
    const std::size_t ido = n / radix;
    constexpr std::size_t W = xsimd::batch<T>::size;
    const dif_cost_row row = dif_measured_cost<T>(radix);
    const double per_elem = (ido == 1) ? row.last
                            : (ido < W)
                                ? row.valley
                                : row.vec * dif_footprint_mult(radix, ido, N * 2u * sizeof(T));
    return per_elem * dif_lane_waste<T>(N, n, radix) * dif_placement_mult<T>(N, ido, radix) *
               static_cast<double>(N) +
           dif_order_eps(n, radix);
}

// Cycles of one stage of a chain for N, where n points of the chain are left before the stage.
template<typename T>
[[nodiscard]] constexpr double dif_stage_cost(std::size_t N, std::size_t n, std::size_t radix) {
    if (dif_is_generic_radix(radix))
        return dif_generic_stage_cost<T>(N, n, radix);
    if constexpr (dif_surface_is_analytic<T>) {
        const std::size_t ido = n / radix;
        // valley_underfill_cyc is the price of a row below one vector.
        const double waste = ido < xsimd::batch<T>::size ? 1.0 : dif_lane_waste<T>(N, n, radix);
        if (dif_cost_index(radix) >= dif_cost_radices.size()) {
            const auto s = coprime_split(radix);
            if (s.first == 0)
                return dif_stage_cost_tape<T>(N, n, radix);
            const std::size_t B = dif_pass_footprint_bytes<T>(N, radix, ido);
            const double kernel =
                ido == 1 ? terminal_pass_cpe<T>(s.first, N) + terminal_pass_cpe<T>(s.second, N)
                         : ((cyc_per_pt_l1_resident<T>(s.first)
                             + cyc_per_pt_l1_resident<T>(s.second)) * waste
                            + valley_underfill_cyc<T>(ido));
            const double per_elem = kernel + footprint_cache_level_cpe<T>(radix, B)
                                  + (ido == 1 ? 0.0 : amortized_launch_cpe<T>(N));
            return per_elem * static_cast<double>(N) + dif_order_eps(n, radix);
        }
        const std::size_t B = dif_pass_footprint_bytes<T>(N, radix, ido);
        const double kernel =
            ido == 1 ? terminal_pass_cpe<T>(radix, N)
                     : (cyc_per_pt_l1_resident<T>(radix) * waste + valley_underfill_cyc<T>(ido))
                           * (B <= kSurfaceL2Bytes ? dif_interior_kernel_mult(radix) : 1.0);
        const double per_elem =
            kernel + footprint_cache_level_cpe<T>(radix, B)
            + (ido == 1 ? 0.0 : amortized_launch_cpe<T>(N));
        return per_elem * static_cast<double>(N) + dif_order_eps(n, radix);
    } else {
        return dif_stage_cost_tape<T>(N, n, radix);
    }
}

// The rank of one stage in the chain election: its price plus the veto.
template<typename T>
[[nodiscard]] constexpr double dif_stage_rank(std::size_t N, std::size_t n, std::size_t radix) {
    return dif_stage_cost<T>(N, n, radix) +
           dif_valley_penalty<T>(n / radix, radix) * static_cast<double>(N);
}

// The price of one stage of a column pass, in flops per point: the load and store of a pass, the
// butterfly with its twiddles, and the spill of 2 * radix values past the register file. The
// columns fill each lane of each stage, so no term counts empty lanes or short rows. Radix 15 runs
// as 3 x 5 in the last stage only, and as one 15-point transform in the others. Radix 25 has its
// measured price, 6 more than its flops.
// measured: SPR, Icelake, Genoa at 32 and 16 registers, Rome at 16, 2026-12-24. The chain of a line
// loses 1% to 4% on the mean of 225 lengths and up to 70% at one length. NEON does not use it.
[[nodiscard]] constexpr double dif_column_price(std::size_t radix, bool last = true) {
    const double flops = radix == 2 ? 5 : radix == 3 ? 8 : radix == 4 ? 8.5
                       : radix == 5 ? 12 : radix == 7 ? 16 : radix == 8 ? 12.5
                       : radix == 9 ? 15 : radix == 10 ? 14 : radix == 11 ? 22
                       : radix == 15 ? (last ? 18 : 34) : radix == 16 ? 17 : radix == 25 ? 30 : 21.5;
    const std::size_t regs = poet::vector_register_count(), live = 2 * radix;
    const double spill = live > regs ? static_cast<double>(live - regs) / static_cast<double>(radix)
                                     : 0.0;
    return 8.0 + flops + 4.0 * spill;
}

enum class dif_fuse : std::uint8_t { plain = 0, f2head, f2tail };

using dif_fused_pair_set = std::integer_sequence<std::size_t, 4, 5, 8>;

[[nodiscard]] constexpr bool dif_fusable_radix(std::size_t r) noexcept {
    return in_seq(dif_fused_pair_set{}, r);
}

// The fusion floor past a 16-register file; at or below it the floor stays precision-keyed.
// Elements. measured: SPR, 2026-12-22. A 48 KiB floor loses 10% at 4096 (f64), wins 20% at 6144.
inline constexpr std::size_t kDifFuseMinNWide = 8192;

// Elements. measured: SPR, 2026-12-22, at 16 registers. A 48 KiB floor loses up to 16% at 4352,
// 4992 and 5200 (f32), and wins 53 of the 62 changed cells by up to 32%.
template<typename T>
inline constexpr std::size_t kDifFuseMinN =
    poet::vector_register_count() <= 16 ? (sizeof(T) == 8 ? 2048 : 4096) : kDifFuseMinNWide;

template<typename T>
constexpr void dif_fusion_schedule_into(std::size_t N, const std::size_t* radices,
                                        std::size_t n, dif_fuse* sched) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    for (std::size_t i = 0; i < n; ++i) sched[i] = dif_fuse::plain;
    if (N < kDifFuseMinN<T> || n < 3)
        return;
    std::size_t l1 = radices[0];
    for (std::size_t p = 1; p + 1 < n; ++p) {
        const std::size_t ip = radices[p];
        const std::size_t ido = N / (l1 * ip);
        if (p + 2 < n) {
            const std::size_t r2 = radices[p + 1];
            if (dif_fusable_radix(ip) && dif_fusable_radix(r2) && ido % (r2 * W) == 0u) {
                sched[p] = dif_fuse::f2head;
                sched[p + 1] = dif_fuse::f2tail;
                l1 *= ip * r2;
                p += 1;
                continue;
            }
        }
        l1 *= ip;
    }
}

template<typename T>
[[nodiscard]] inline std::vector<dif_fuse>
dif_fusion_schedule(std::size_t N, const std::vector<std::size_t>& radices) {
    std::vector<dif_fuse> sched(radices.size());
    dif_fusion_schedule_into<T>(N, radices.data(), radices.size(), sched.data());
    return sched;
}

// Half the 2 MiB L2 fit, which flips at 32768 (f64) and 262144 (f32).
// Elements. measured: SPR, 2026-12-22. One cap of 1 MiB for both types loses up to 28% (f64).
inline constexpr std::size_t kDifFuseDiscountMaxNF64 = 16384;
inline constexpr std::size_t kDifFuseDiscountMaxNF32 = 131072;
// Ratio. measured: Rome, Icelake, Neoverse N2, 2026-12-22. No discount loses up to 34% at 8192
// (f64).
inline constexpr double kDifFuseDiscountFactor = 0.40;

template<typename T>
[[nodiscard]] constexpr double dif_fuse_discount(std::size_t N) {
    const std::size_t cap = sizeof(T) == 8 ? kDifFuseDiscountMaxNF64 : kDifFuseDiscountMaxNF32;
    return N <= cap ? kDifFuseDiscountFactor : 1.0;
}

// The chains that a search keeps and that PLAN_MEASURE times.
// Chains. measured: Rome, Icelake, 2026-12-22. 8 loses 1% (f32), 32 ties.
inline constexpr std::size_t kDifCandidates = 16;

[[nodiscard]] constexpr bool dif_same_multiset(const dif_factor_plan& a,
                                               const dif_factor_plan& b) {
    if (a.count != b.count) return false;
    auto x = a.radices, y = b.radices;
    std::sort(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(a.count));
    std::sort(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(b.count));
    return x == y;
}

struct dif_chain_list {
    std::array<dif_factor_plan, kDifCandidates> chain{};
    std::size_t count = 0;
    std::size_t cap = kDifCandidates;

    constexpr void push(const dif_factor_plan& p) {
        if (count < cap && find(p) == count) chain[count++] = p;
    }
    constexpr void offer(const dif_factor_plan& p, double c) {
        if (const std::size_t j = find(p); j < count) {
            if (cost[j] <= c) return;
            for (std::size_t m = j + 1; m < count; ++m) {
                chain[m - 1] = chain[m];
                cost[m - 1] = cost[m];
            }
            --count;
        }
        std::size_t k = count;
        while (k > 0 && c < cost[k - 1]) --k;
        if (k >= cap) return;
        for (std::size_t j = (std::min)(count, cap - 1); j > k; --j) {
            chain[j] = chain[j - 1];
            cost[j] = cost[j - 1];
        }
        chain[k] = p;
        cost[k] = c;
        count = (std::min)(count + 1, cap);
    }
    [[nodiscard]] constexpr const dif_factor_plan& operator[](std::size_t i) const {
        return chain[i];
    }

private:
    [[nodiscard]] constexpr std::size_t find(const dif_factor_plan& p) const {
        std::size_t j = 0;
        while (j < count && !dif_same_multiset(chain[j], p)) ++j;
        return j;
    }
    std::array<double, kDifCandidates> cost{};
};

template<typename T>
[[nodiscard]] constexpr dif_chain_list enumerate_pow2_dif_chains(std::size_t N,
                                                                std::size_t want = kDifCandidates) {
    std::size_t chain[dif_factor_plan::max_passes]{};
    dif_chain_list out;
    out.cap = (std::max)(std::size_t{1}, (std::min)(want, kDifCandidates));
    const double fuse_g = dif_fuse_discount<T>(N);
    // Branch and bound for the single-best election (want == 1): every stage of a scored
    // chain costs at least fuse_g times its plain stage cost, so a prefix whose discounted
    // plain cost already reaches the best complete chain cannot win. The explored set
    // shrinks; the winning chain and every recursion-side decision are unchanged.
    double bound = (std::numeric_limits<double>::max)();
    constexpr std::size_t cands[] = {4, 8, 16, 32};
    constexpr std::size_t n_cands = dif_wide_radices ? 4u : 2u;
    // The chains share their stages: price[c][k] is the rank of radix cands[c] with 2^k points left.
    // countr_zero returns 0 to 64, so a row has 65 entries.
    const auto log2 = [](std::size_t n) { return static_cast<std::size_t>(countr_zero(n)); };
    std::array<std::array<double, 65>, n_cands> price{};
    for (std::size_t c = 0; c < n_cands; ++c)
        for (std::size_t n = N; n % cands[c] == 0; n /= 2)
            price[c][log2(n)] = dif_stage_rank<T>(N, n, cands[c]);
    const auto rank = [&](std::size_t n, std::size_t r) { return price[log2(r / 4)][log2(n)]; };
    const auto score = [&](std::size_t len) {
        dif_fuse sched[dif_factor_plan::max_passes]{};
        dif_fusion_schedule_into<T>(N, chain, len, sched);
        double cost = 0.0;
        std::size_t n = N;
        for (std::size_t i = 0; i < len; ++i) {
            const double pc = rank(n, chain[i]);
            cost += (sched[i] == dif_fuse::plain) ? pc : fuse_g * pc;
            n /= chain[i];
        }
        dif_factor_plan p;
        for (std::size_t i = 0; i < len; ++i) p.push(chain[i]);
        out.offer(p, cost);
        bound = (std::min)(bound, cost);
    };
    auto rec = [&](auto&& self, std::size_t rem, std::size_t len, double part) -> void {
        if (rem == 1) {
            score(len);
            return;
        }
        for (std::size_t ci = 0; ci < n_cands; ++ci) {
            const std::size_t r = cands[ci];
            if (rem % r == 0) {
                const double part2 = part + rank(rem, r);
                if (want == 1 && fuse_g > 0.0 && fuse_g <= 1.0 && fuse_g * part2 >= bound)
                    continue;
                chain[len] = r;
                self(self, rem / r, len + 1, part2);
            }
        }
    };
    rec(rec, N, 0, 0.0);
    return out;
}

// True for a chain whose radices all have a pass and multiply to N.
template<typename T>
[[nodiscard]] inline bool dif_chain_shape_ok(std::size_t N, const dif_factor_plan& p) {
    if (p.count == 0) return false;
    std::size_t prefix = 1;
    for (std::size_t i = 0; i < p.count; ++i) {
        const std::size_t r = p[i];
        if (!in_seq(dif_radix_set{}, r) && !dif_is_generic_radix(r)) return false;
        prefix *= r;
    }
    return prefix == N;
}

// One-shot build cycles per element of an FFT length: the tables of the plan.
// Cycles. measured: SPR, Rome, Icelake, Genoa, 2026-12-22. 15 to 25 tie.
inline constexpr double kBuildCycPerElement = 20.0;

// Cycles of the whole chain, and of its build.
template<typename T>
[[nodiscard]] inline double dif_chain_cost(std::size_t N, const dif_factor_plan& p,
                                           bool with_build = false) {
    double cost = with_build ? kBuildCycPerElement * double(N) : 0.0;
    for (std::size_t i = 0, n = N; i < p.count; n /= p[i++])
        cost += dif_stage_cost<T>(N, n, p[i]);
    return cost;
}

// The divisors of n, ascending, into caller storage; returns the count, 0 when the capacity
// does not hold them.
[[nodiscard]] inline std::size_t ascending_divisors_into(std::size_t n, std::size_t* out,
                                                         std::size_t cap) {
    std::size_t cnt = 1;
    out[0] = 1;
    // Every power of p times every divisor so far; false when cap does not hold them.
    const auto take = [&](std::size_t p) {
        const std::size_t known = cnt;
        for (std::size_t q = p; n % p == 0; q *= p) {
            n /= p;
            for (std::size_t i = 0; i < known; ++i) {
                if (cnt == cap) return false;
                out[cnt] = out[i] * q;
                ++cnt;
            }
        }
        return true;
    };
    // The factor 2 first, with a constant divisor: most sizes are mostly powers of two.
    if (!take(2)) return 0;
    for (std::size_t p = 3; p * p <= n; ++p)
        if (n % p == 0 && !take(p)) return 0;
    if (n > 1) {
        const std::size_t known = cnt;
        for (std::size_t i = 0; i < known; ++i) {
            if (cnt == cap) return 0;
            out[cnt] = out[i] * n;
            ++cnt;
        }
    }
    std::sort(out, out + cnt);
    return cnt;
}

// Trivial on purpose: the DP initializes only the rows it uses, to kDifEmptyEntry.
constexpr double kDifUnreachable = 1e300;
struct dif_chain_entry {
    double cost;
    std::size_t radix;
    std::size_t next;
    std::uint64_t key;
};
inline constexpr dif_chain_entry kDifEmptyEntry{kDifUnreachable, 0, 0, 0};

// The radices of the sequence that divide N and pass keep, in sequence order. Each test is a
// modulo by a constant, not a division instruction.
template<std::size_t... Rs, typename Keep>
[[nodiscard]] constexpr std::size_t dif_radices_dividing(std::size_t N,
                                                         std::integer_sequence<std::size_t, Rs...>,
                                                         std::size_t* out, Keep keep) {
    std::size_t k = 0;
    ((N % Rs == 0 && keep(Rs) ? void(out[k++] = Rs) : void()), ...);
    return k;
}

template<typename T>
[[nodiscard]] inline dif_chain_list dif_chain_dp(std::size_t N, std::size_t want) {
    const std::size_t beam = want <= 1 ? 1 : kDifCandidates;

    const auto rmix = [](std::size_t r) {
        std::uint64_t x = r * 0x9E3779B97F4A7C15ull;
        x ^= x >> 31;
        return x * 0xBF58476D1CE4E5B9ull;
    };

    // Stack storage for the single-rail election (beam == 1): divisors and the dp row, no
    // heap. A cap miss or a multi-candidate race keeps the heap vectors.
    // Divisors. derived: every n < 110880 has at most 128.
    constexpr std::size_t kDivStack = 128;
    std::size_t divs_stack[kDivStack];
    std::vector<std::size_t> divs_heap;
    const std::size_t* divisors = divs_stack;
    std::size_t ndiv = ascending_divisors_into(N, divs_stack, kDivStack);
    for (std::size_t cap = 2 * kDivStack; ndiv == 0; cap *= 2) {
        divs_heap.resize(cap);
        ndiv = ascending_divisors_into(N, divs_heap.data(), cap);
        divisors = divs_heap.data();
    }
    const auto state = [divisors, ndiv](std::size_t n) {
        const auto* const at = std::lower_bound(divisors, divisors + ndiv, n);
        return static_cast<std::size_t>(at - divisors);
    };

    dif_chain_entry dp_stack[kDivStack];
    std::vector<dif_chain_entry> dp_heap;
    const bool stack_dp = beam == 1 && ndiv <= kDivStack;
    dif_chain_entry* dp = dp_stack;
    if (!stack_dp) {
        dp_heap.resize(ndiv * beam);
        dp = dp_heap.data();
    }
    std::fill_n(dp, ndiv * beam, kDifEmptyEntry);
    const auto row = [dp, beam](std::size_t i) {
        return span<dif_chain_entry>(&dp[i * beam], beam);
    };

    const auto before = [](const dif_chain_entry& a, const dif_chain_entry& b) {
        return a.cost < b.cost || (a.cost == b.cost && a.radix > b.radix);
    };
    const auto sorted_chain = [&row, &state](std::size_t n, dif_chain_entry e) {
        std::array<std::size_t, dif_factor_plan::max_passes> rs{};
        std::size_t c = 0;
        while (n > 1 && c < rs.size()) {
            rs[c++] = e.radix;
            n /= e.radix;
            if (n > 1) e = row(state(n))[e.next];
        }
        std::sort(rs.begin(), rs.begin() + static_cast<std::ptrdiff_t>(c));
        return std::pair{rs, c};
    };
    const auto offer = [beam, &before, &sorted_chain](std::size_t n, span<dif_chain_entry> r,
                                                      const dif_chain_entry& e) {
        for (std::size_t m = 0; beam > 1 && m < beam && r[m].cost < kDifUnreachable; ++m) {
            if (r[m].key != e.key || sorted_chain(n, r[m]) != sorted_chain(n, e)) continue;
            if (!before(e, r[m])) return;
            for (std::size_t j = m + 1; j < beam; ++j) r[j - 1] = r[j];
            r[beam - 1] = kDifEmptyEntry;
            break;
        }
        std::size_t k = beam;
        while (k > 0 && before(e, r[k - 1])) --k;
        if (k >= beam) return;
        for (std::size_t j = beam - 1; j > k; --j) r[j] = r[j - 1];
        r[k] = e;
    };

    std::array<std::size_t, dif_candidate_radices.size()> radices;
    const std::size_t nrad = dif_radices_dividing(
        N, dif_radix_set{}, radices.data(), [N](std::size_t r) { return dif_radix_admissible(N, r); });
    std::array<std::size_t, dif_generic_radices.size()> generics;
    const std::size_t ngen = dif_radices_dividing(N, dif_generic_radix_seq{}, generics.data(),
                                                  [](std::size_t) { return true; });

    for (std::size_t i = 1; i < ndiv; ++i) {
        const std::size_t n = divisors[i];
        const auto expand = [&](const std::size_t radix) {
            const double stage = dif_stage_rank<T>(N, n, radix);
            const std::size_t rest = n / radix;
            if (rest == 1)
                return offer(n, row(i), {stage, radix, 0, rmix(radix)});
            const span<const dif_chain_entry> sub = row(state(rest));
            for (std::size_t j = 0; j < beam && sub[j].cost < kDifUnreachable; ++j) {
                if (stage + sub[j].cost > row(i)[beam - 1].cost)
                    break;
                offer(n, row(i), {stage + sub[j].cost, radix, j, sub[j].key + rmix(radix)});
            }
        };
        for (std::size_t k = 0; k < nrad; ++k)
            if (n % radices[k] == 0)
                expand(radices[k]);
        for (std::size_t k = 0; k < ngen; ++k)
            if (n % generics[k] == 0)
                expand(generics[k]);
    }

    const auto rebuild = [&](std::size_t k) {
        dif_factor_plan p;
        for (std::size_t n = N, idx = k; n > 1;) {
            const dif_chain_entry e = row(state(n))[idx];
            if (e.cost >= kDifUnreachable || e.radix == 0 || n % e.radix != 0)
                return dif_factor_plan{};
            p.push(e.radix);
            n /= e.radix;
            idx = e.next;
        }
        return p;
    };

    dif_chain_list out;
    out.cap = (std::max)(std::size_t{1}, (std::min)(want, kDifCandidates));
    for (std::size_t k = 0; k < beam && out.count < out.cap; ++k) {
        const dif_factor_plan p = rebuild(k);
        if (p.count == 0) break;
        out.push(p);
    }
    if (out.count == 0) {
        dif_factor_plan p;
        for (std::size_t n = N; n > 1;) {
            const std::size_t fallback = smallest_radix(n);
            p.push(fallback);
            n /= fallback;
        }
        out.push(p);
    }
    return out;
}

// Both returns are prvalues, so the 4 KB list is built in place (one named return beside a
// prvalue return blocks GCC's NRVO and costs a full copy).
template<typename T>
[[nodiscard]] inline dif_chain_list dif_chain_candidates(std::size_t N,
                                                         std::size_t want = kDifCandidates) {
    if (N >= kDifFuseMinN<T> && (N & (N - 1u)) == 0u) return enumerate_pow2_dif_chains<T>(N, want);
    return dif_chain_dp<T>(N, want);
}

// The chain of least rank. A length with a prime factor above the largest generic radix has no
// chain: dif_chain_shape_ok is false for the result.
template<typename T, bool Baked = true>
[[nodiscard]] inline dif_factor_plan dif_elected_chain(std::size_t N) {
    // Several baked rows name radices outside the narrow dif_radix_set and the picks are
    // frozen at the generation key, so only a build at that key may read the table
    // (dif_elected_table_applies, constant per target); every other build runs the live
    // election below.
    static_assert(sizeof(T) == 8 || sizeof(T) == 4);
    if constexpr (Baked && dif_elected_table_applies<T>) {
        if (N <= kDifElectedMaxN) {
            if (const dif_elected_row* row = dif_elected_lookup<T>(N)) {
                dif_factor_plan p;
                for (std::size_t i = 0; i < row->count; ++i) p.push(row->radix[i]);
                return p;
            }
        }
    }
    return dif_chain_candidates<T>(N, 1)[0];
}

// The chain of a column pass over an 11-smooth length: the factorization of least price. One radix
// 15 runs last, where it is cheap. With 16 registers a double chain ends in one radix 4, else in
// one radix 3. The other radices ascend. A power of two and 6 keep the chain of a line.
// measured: SPR, Icelake, Genoa, Rome, 2026-12-24. At 16 registers and double the ascending order
// alone loses up to 4% on the mean and 27% at 100. SPR: at a power of two the column price wins 17%
// at 512 and loses 13% at 128. At 6 and AVX-512 the ascending order loses up to 15%.
template<typename T>
[[nodiscard]] inline dif_factor_plan dif_column_chain(std::size_t N) {
    if (has_single_bit(N) || N == 6)
        return dif_elected_chain<T>(N);
    std::array<std::size_t, dif_candidate_radices.size()> radices{};
    const std::size_t nrad = dif_radices_dividing(
        N, dif_radix_set{}, radices.data(), [N](std::size_t r) { return dif_radix_admissible(N, r); });
    // Large radices first: the first chains are short, so their price bounds the search.
    std::sort(radices.begin(), radices.end(), std::greater<>{});
    dif_factor_plan chain, best;
    double least = (std::numeric_limits<double>::max)();
    const auto search = [&](auto&& self, std::size_t n, std::size_t first, double price) -> void {
        // Radix 2 has the least price, and a rest above the largest radix needs two stages.
        const int stages = n == 1 ? 0 : n <= radices[first] ? 1 : 2;
        if (price + stages * dif_column_price(2) >= least)
            return;
        if (n == 1) {
            least = price;
            best = chain;
            return;
        }
        for (std::size_t k = first; k < nrad; ++k) {
            if (n % radices[k] != 0)
                continue;
            const bool last = chain.count == 0 || chain[chain.count - 1] != 15;
            chain.push(radices[k]);
            self(self, n / radices[k], k, price + dif_column_price(radices[k], last));
            --chain.count;
        }
    };
    search(search, N, 0, 0.0);
    const auto begin = best.radices.begin();
    const auto end = begin + static_cast<std::ptrdiff_t>(best.count);
    std::reverse(begin, end);
    const bool small_last = sizeof(T) == 8 && poet::vector_register_count() < 32;
    auto last = std::find(begin, end, std::size_t{small_last ? 4u : 15u});
    if (small_last && last == end)
        last = std::find(begin, end, std::size_t{3});
    if (last != end)
        std::rotate(last, last + 1, end);
    return best;
}

template<typename T>
struct dif_rt;

template<typename T>
struct dif_step {
    using fn_t = void (*)(const T*, const T*, T*, T*, const dif_step&, const dif_rt<T>&);
    fn_t fn = nullptr;
    std::size_t p = 0;
    std::size_t l1 = 0;
    std::size_t ido = 0;
    std::size_t n = 0;
    std::uint8_t src = 0, dst = 0, sim = 0, dim = 0, es = 0;
};

template<typename T>
struct dif_tape_pair {
    dif_buf<dif_step<T>> blk, flat;
    // dif_out_aliasable_plan for this tape; false until dif_build_tape completes it.
    bool out_aliasable = false;
};

template<typename T>
struct dif_pass_tables {
    dif_buf<T> first, second;
};

template<typename T>
struct dif_twiddle_set {
    dif_buf<dif_pass_tables<T>> passes;
    dif_buf<std::size_t> radices;
    dif_buf<dif_fuse> sched;
    dif_buf<dif_buf<T>> packed_pair;
    std::uint32_t ip_mask = 0;
    dif_buf<std::uint32_t> rowperm;
    std::size_t p0_block = 0;
    dif_tape_pair<T> tape[2];
    dif_arena arena;
};

template<typename T, bool Forward>
void dif_build_tape(dif_twiddle_set<T>& dtw, std::size_t N);

// Steps one tape variant holds: first, one step per middle pass (an f2head subsumes one more
// pass), then the last (or the single radix-1 inline step). Variant, direction and
// in-place/generic markings change function pointers only, never the count.
[[nodiscard]] inline std::size_t dif_tape_step_count(std::size_t n_passes,
                                                     const dif_fuse* sched) {
    if (n_passes == 0) return 0;
    std::size_t steps = 2;
    for (std::size_t p = 1; p + 1 < n_passes; ++p) {
        ++steps;
        if (sched[p] == dif_fuse::f2head)
            p += 1;
    }
    return steps;
}

// The first-pass table admission of build_dif_twiddle_set (true: the blocked table) for an
// elem-byte scalar at W lanes, vregs vector registers and an l1d-byte L1D.
// The first pass streams the complex input (2N reals), the split output pair (2N reals)
// and the table, each element once, so the table stays L1-resident only while that sum
// leaves room in a 12-way L1D. Three quarters of L1D is the admission, hand set from the
// survey reading that 46.0 KiB of a 48 KiB L1D already runs L1 bound, not fitted.
// The call also holds `out`, the middle rows and the last pass's row_split staging. Once
// that sum passes L1D, the flat rows evict lines that the later passes store to.
// Uncounted: the 4N-real scratch of a plan whose `out` cannot alias it, and the row
// permutation. The threshold is not tight. Measured on Sapphire Rapids (48 KiB L1D, AVX-512).
// Bytes. measured: SPR, 2026-12-22. All of L1D loses 9 of 32 AVX-512 f64 cells by up to 15%.
[[nodiscard]] constexpr bool dif_first_blocked(std::size_t N, const dif_factor_plan& plan,
                                               std::size_t elem, std::size_t W, std::size_t vregs,
                                               std::size_t l1d) {
    const std::size_t np = plan.count;
    if (np == 0 || dif_is_generic_radix(plan[0]))
        return false;
    const std::size_t ip0 = plan[0], ido0 = N / ip0;
    const std::size_t flat = 2 * (ip0 - 1) * ido0 * elem;
    if (4 * N * elem + flat > (l1d * 3) / 4)
        return true;
    if (!(ip0 == 3 || ip0 == 4 || ip0 == 5) || ido0 % W != 0)
        return false;
    std::size_t call = 6 * N * elem + flat;
    for (std::size_t p = 1, ido = ido0; p + 1 < np; ++p) {
        ido /= plan[p];
        call += 2 * (plan[p] - 1) * ido * elem;
    }
    // A one-pass plan adds 0 here: the helper gives 0 at IP 3, 4 and 5.
    call += dif_row_split_bytes(plan[np - 1], W, elem, vregs);
    return call > l1d;
}

template<typename T>
[[nodiscard]] dif_twiddle_set<T> build_dif_twiddle_set(std::size_t N,
                                         const dif_factor_plan* override_plan = nullptr,
                                         bool fuse_packed = true,
                                         portable_trig::turns_memo* memo = nullptr,
                                         bool want_fwd_tape = true,
                                         bool want_inv_tape = true) {
    dif_twiddle_set<T> s;
    std::optional<portable_trig::turns_memo> local_memo;
    if (memo == nullptr) {
        local_memo.emplace();
        memo = &*local_memo;
    }
    const dif_factor_plan planned = override_plan ? *override_plan : dif_elected_chain<T>(N);
    if (override_plan)
        for (std::size_t p = 0; p < planned.count; ++p) {
            if (!in_seq(dif_radix_set{}, planned[p]) && !dif_is_generic_radix(planned[p]))
                ADM_UNLIKELY
                throw unsupported_error("forced dif: radix is not in dif_radix_set");
        }

    constexpr std::size_t W = xsimd::batch<T>::size;
    const std::size_t np = planned.count;

    // Phase 1: every decision that shapes a buffer, and the buffer sizes. The fill phases
    // below read these decisions, so the arena holds the build's whole heap footprint.
    dif_fuse sched_st[dif_factor_plan::max_passes]{};
    dif_fusion_schedule_into<T>(N, planned.radices.data(), np,
                                sched_st);  // all plain when n < fuse floor
    if (!fuse_packed)
        for (std::size_t p = 0; p < np; ++p) sched_st[p] = dif_fuse::plain;

    bool blocked_first = false;
    std::size_t bw = 0, nb = 0;
    if (fuse_packed && dif_first_blocked(N, planned, sizeof(T), W, poet::vector_register_count(),
                                         cpu_cache().l1d)) {
        const std::size_t ido0 = N / planned[0];
        blocked_first = true;
        bw = W;
        while (bw * bw < ido0)
            bw *= 2;
        nb = (ido0 + bw - 1) / bw;
    }

    // One reduced index per pass row group, computed once: the fill walks below and the
    // sizing walk read the same ido values, and a divide per site would cost more than the
    // rows at small sizes.
    std::size_t pass_rows[dif_factor_plan::max_passes]{};
    std::size_t pass_ido[dif_factor_plan::max_passes]{};
    {
        std::size_t l1 = 1;
        for (std::size_t p = 0; p < np; ++p) {
            const std::size_t ip = planned[p];
            pass_ido[p] = N / (l1 * ip);
            pass_rows[p] = (p == 0 && blocked_first) ? (ip - 1) * (bw + nb)
                                                     : (ip - 1) * pass_ido[p];
            l1 *= ip;
        }
    }
    // The tape's last step writes the output and reads only the scale and the row
    // permutation (dif_pass_last ignores its twiddle pointers), and every fusion group
    // stops one pass before the end, so a chain of two or more passes leaves the last
    // pass's rows unread. A one-pass chain runs its rows through the first step, which
    // reads them.
    if (np >= 2) pass_rows[np - 1] = 0;

    std::uint32_t ip_mask = 0;
    if (fuse_packed && np >= 3) {
        // Bytes. measured: Rome, Icelake, 2026-12-22. 128 KiB loses up to 4%, 512 KiB up to 10%.
        constexpr std::size_t kGatherWindowBytes = 256u * 1024u;
        const std::size_t r_last = planned[np - 1];
        std::size_t L = planned[0];
        std::size_t ip_prefix = 0;
        for (std::size_t p = 1; p + 1 < np; ++p) {
            if (sched_st[p] != dif_fuse::plain) break;
            if (dif_is_generic_radix(planned[p])) break;
            if (butterfly_wants_reload(planned[p], poet::vector_register_count())) break;
            const std::size_t Ln = L * planned[p];
            if (Ln * r_last * 2u * sizeof(T) > kGatherWindowBytes) break;
            L = Ln;
            ip_prefix = p;
        }
        for (std::size_t p = 1; p <= ip_prefix; ++p) ip_mask |= 1u << p;
        std::size_t n_ip = ip_prefix;

        for (std::size_t p = 1, l1p = planned[0]; p + 1 < np; l1p *= planned[p], ++p) {
            const std::size_t ip = planned[p];
            // The last middle pass joins only with the column form of dif_pass_body (the tile
            // form spills), and only when it leaves an even count of out-of-place middle steps:
            // then the tape can alias the output. Otherwise a tape that can alias loses it. One
            // block of the pass stays in the L1D. Bytes. measured: SPR, Icelake, 2026-12-22.
            const bool joins =
                p + 2 < np || (!butterfly_wants_reload(ip / 2, poet::vector_register_count()) &&
                               (dif_tape_step_count(np, sched_st) - 2 - n_ip) % 2 == 1);
            if (joins && sched_st[p] == dif_fuse::plain &&
                butterfly_wants_reload(ip, poet::vector_register_count()) &&
                fits_l1((N / (l1p * ip)) * ip * 2u * sizeof(T))) {
                ip_mask |= 1u << p;
                ++n_ip;
            }
        }
    }
    const std::size_t rowperm_n = ip_mask != 0 ? N / planned[np - 1] : 0;
    const std::size_t steps = (fuse_packed && np != 0) ? dif_tape_step_count(np, sched_st) : 0;

    // Phase 2: one block, every buffer carved from it.
    {
        std::size_t bytes = 64;  // one alignment slack unit per carve, counted generously
        bytes += np * (sizeof(dif_pass_tables<T>) + sizeof(std::size_t) + sizeof(dif_fuse) +
                       sizeof(dif_buf<T>));
        for (std::size_t p = 0; p < np; ++p) {
            bytes += 2 * pass_rows[p] * sizeof(T) + 128;
            if (sched_st[p] == dif_fuse::f2head) {
                const std::size_t ip1 = planned[p], ip2 = planned[p + 1u];
                const std::size_t ido1 = pass_ido[p], ido2 = pass_ido[p + 1u];
                bytes += ((ip1 - 1u) * 2u * ido1 + (ip2 - 1u) * 2u * ido2) * sizeof(T) + 64;
                ++p;
                pass_rows[p - 1] = 0;
                pass_rows[p] = 0;
                continue;
            }
        }
        bytes += rowperm_n * sizeof(std::uint32_t) + 64;
        bytes += 2u * ((want_fwd_tape ? 1u : 0u) + (want_inv_tape ? 1u : 0u)) * steps *
                 sizeof(dif_step<T>) + 256;
        s.arena.alloc(bytes);
    }
    s.passes = s.arena.template carve<dif_pass_tables<T>>(np);
    s.radices = s.arena.template carve<std::size_t>(np);
    s.sched = s.arena.template carve<dif_fuse>(np);
    s.packed_pair = s.arena.template carve<dif_buf<T>>(np);
    for (std::size_t p = 0; p < np; ++p) {
        s.radices[p] = planned[p];
        s.sched[p] = sched_st[p];
        s.packed_pair[p] = {};
    }
    {
        for (std::size_t p = 0; p < np; ++p) {
            s.passes[p].first = s.arena.template carve<T>(pass_rows[p]);
            s.passes[p].second = s.arena.template carve<T>(pass_rows[p]);
        }
        std::size_t lp = 1;
        for (std::size_t p = 0; p < np; ++p) {
            const std::size_t ip1 = planned[p];
            if (sched_st[p] == dif_fuse::f2head) {
                const std::size_t ip2 = planned[p + 1u];
                const std::size_t ido1 = N / (lp * ip1), ido2 = ido1 / ip2;
                s.packed_pair[p] =
                    s.arena.template carve<T>((ip1 - 1u) * 2u * ido1 + (ip2 - 1u) * 2u * ido2);
            }
            lp *= ip1;
        }
        if (rowperm_n != 0) s.rowperm = s.arena.template carve<std::uint32_t>(rowperm_n);
        if (steps != 0) {
            if (want_fwd_tape) {
                s.tape[0].blk = s.arena.template carve<dif_step<T>>(steps);
                s.tape[0].flat = s.arena.template carve<dif_step<T>>(steps);
            }
            if (want_inv_tape) {
                s.tape[1].blk = s.arena.template carve<dif_step<T>>(steps);
                s.tape[1].flat = s.arena.template carve<dif_step<T>>(steps);
            }
        }
    }
    s.ip_mask = ip_mask;
    if (blocked_first) s.p0_block = bw;

    // Phase 3: the fills. One geom row per (pass, radix cofactor), the fused-pair pack copy,
    // the rowperm walk and the tape steps; no allocation left in the loop.
    {
        std::size_t l1 = 1;
        for (std::size_t p = 0; p < np; ++p) {
            const std::size_t ip = planned[p];
            if (p == 0 && blocked_first) {
                for (std::size_t j = 1; j < ip; ++j) {
                    geom_twiddle_row<T, true>(j, N, bw, s.passes[0].first.data() + (j - 1) * bw,
                                              s.passes[0].second.data() + (j - 1) * bw, memo);
                    geom_twiddle_row<T, true>(j * bw, N, nb,
                                              s.passes[0].first.data() + (ip - 1) * bw +
                                                  (j - 1) * nb,
                                              s.passes[0].second.data() + (ip - 1) * bw +
                                                  (j - 1) * nb,
                                              memo);
                }
            } else if (pass_rows[p] != 0) {
                const std::size_t ido = pass_ido[p];
                geom_rows_batched<T, true>(memo, l1, N, ip - 1, ido,
                                           s.passes[p].first.data(), s.passes[p].second.data(), ido);
            }
            l1 *= ip;
        }
        std::size_t lp = 1;
        for (std::size_t p = 0; p < np; ++p) {
            const std::size_t ip1 = planned[p];
            const std::size_t ido_p = pass_ido[p];
            if (sched_st[p] == dif_fuse::f2head) {
                // The pair's tables are never built: each row the plain passes would have
                // held goes straight into the final layout, chunk ac of row k at
                // ((ac * (ip - 1) + k - 1) * 2 + {0, 1}) * W for its re and im halves.
                const std::size_t ip2 = planned[p + 1u];
                T* const packed = s.packed_pair[p].data();
                const std::size_t n1 = ido_p / W * W;
                for (std::size_t k = 1; k < ip1; ++k)
                    geom_twiddle_row<T, true>(k * lp, N, n1, packed + (k - 1) * 2 * W,
                                              packed + (k - 1) * 2 * W + W, memo,
                                              (ip1 - 1) * 2 * W);
                T* const packed2 = packed + n1 * (ip1 - 1) * 2;
                const std::size_t n2 = ido_p / ip2 / W * W;
                for (std::size_t k2 = 1; k2 < ip2; ++k2)
                    geom_twiddle_row<T, true>(k2 * lp * ip1, N, n2, packed2 + (k2 - 1) * 2 * W,
                                              packed2 + (k2 - 1) * 2 * W + W, memo,
                                              (ip2 - 1) * 2 * W);
            }
            lp *= ip1;
        }
    }
    // rowperm[lg] = ph for lg = sum_i w_i k_i over the digits of the first np - 1 passes
    // (w_i = r_0 ... r_(i-1)). ph folds the digits in order: an in-place digit sets
    // ph = r_i ph + its butterfly row of k_i, any other adds w_i k_i. Each step is affine in
    // ph, so the table grows in place one digit at a time: entries [0, w_i) give
    // [w_i k, w_i (k + 1)) for every k, the in-place k = 0 last.
    if (ip_mask != 0) {
        std::uint32_t* const rp = s.rowperm.data();
        rp[0] = 0;
        std::size_t w = 1;
        for (std::size_t i = 0; i + 1 < np; ++i) {
            const std::size_t r = s.radices[i];
            const bool in_place = (ip_mask >> i & 1u) != 0;
            const bool reload =
                in_place && butterfly_wants_reload(r, poet::vector_register_count());
            const std::size_t a = in_place ? r : 1;
            for (std::size_t k = r; k-- > 0;) {
                const std::size_t c = !in_place ? w * k
                                      : reload  ? (k & 1u) * (r / 2u) + k / 2u
                                                : k;
                for (std::size_t m = 0; m < w; ++m)
                    rp[w * k + m] = static_cast<std::uint32_t>(a * rp[m] + c);
            }
            w *= r;
        }
    }

    if (steps != 0) {
        if (want_fwd_tape) dif_build_tape<T, true>(s, N);
        if (want_inv_tape) dif_build_tape<T, false>(s, N);
    }

    return s;
}

}
}
