#pragma once

// Per-size data of the route tree. One line of reason per entry, no numbers.

#include <cstddef>

namespace admiral {
namespace detail {

// The index of the row of length n, or kRouteNone. An index, not a pointer: gcc under ASan does
// not fold the null test of the address of a table in a constant expression.
inline constexpr std::size_t kRouteNone = static_cast<std::size_t>(-1);

template<typename Row, std::size_t K>
[[nodiscard]] constexpr std::size_t route_find(const Row (&t)[K], std::size_t n) {
    for (std::size_t i = 0; i < K; ++i)
        if (t[i].n == n)
            return i;
    return kRouteNone;
}

// f32 lengths that take the cost node (plan.hpp), because the codelet loses to Bluestein.
// Elements. measured: SPR, 2026-12-16. The three constants share the line.
inline constexpr std::size_t kF32CostNodeAny = 47;
// The codelet loses to Bluestein at this register width only.
inline constexpr std::size_t kF32CostNodeAtWidth = 59;
inline constexpr std::size_t kF32CostNodeWidth = 16;

// Codelet radix that differs from smallest_radix. Used by ct_math.hpp.
struct radix_entry {
    std::size_t n;
    std::size_t radix;
};
// Lengths. measured: SPR, Rome, Icelake, 2026-12-22.
inline constexpr radix_entry kCodeletRadix[] = {
    {60, 5}, // 3 to 11% on batches of rows at AVX-512
};
inline constexpr radix_entry kCodeletRadixF32[] = {
    {54, 6}, // 1.7 times at AVX2
};

// The length that peels radix 8 whenever the cofactor pays. Used by codelet.hpp.
// The hand-written exception that the cofactor gate needs.
// Elements. measured: Rome, Icelake, 2026-12-22.
inline constexpr std::size_t kPeel8Length = 64;

// Column route: lengths 2 to kColCodeletBlockMax take a column codelet only when the column
// body can vectorise the block. Lengths 5, 6 and 7 were counted on retired instructions at
// three vector widths and none of them pays. Length 6 wins at AVX-512 and loses at every
// narrower width, so no fixed predicate admits it. From kColCodeletFrom to kColCodeletRestMax the
// codelet takes each run, and above that a run without scalar columns, up to the cap of the
// caller. Used by nd_plan.hpp.
// Elements. measured: SPR, Rome, Icelake, 2026-12-22. A cap of 1 loses up to 1.8x.
inline constexpr std::size_t kColCodeletBlockMax = 4;
// Elements. measured: Rome, Icelake, 2026-12-22. 12 and above lose up to 2x (f64).
inline constexpr std::size_t kColCodeletFrom = 8;
// Elements. measured: SPR, Neoverse N2, 2026-12-24.
inline constexpr std::size_t kColCodeletRestMax = 11;

// Granule admission lists (granule_codelet.hpp). An entry is true only where the dialect was
// timed for that precision.
// 16 f64 is a loss and stays out. Lengths below 9 stay with the flat arms.
// Lengths above 24 wait on register-cliff work.
struct granule_entry {
    std::size_t n;
    bool f32;
    bool f64;
};
// Rows and cols are separate, independently-priced tables: a leaf that pays as a row
// tile does not have to pay as a column tile (13 admits rows only, because no col
// route reaches a 11-non-smooth length).
// Lengths. measured: SPR, 2026-09-14. The line covers the rows, cols and cube tables.
inline constexpr granule_entry kGranuleRows[] = {
    {12, true, true}, {24, true, true}, {16, true, false}, {10, true, true},  {14, true, true},
    {15, true, true}, {13, true, true}, {9, false, true},  {11, false, true},
};
inline constexpr granule_entry kGranuleCols[] = {
    {12, true, true}, {24, true, true},  {16, true, false}, {10, true, true},
    {14, true, true}, {11, false, true}, {15, true, true},  {9, false, true},
};
// The cube set is decoupled from rows/cols on purpose: the rows/cols admission keeps
// N < 9 with the flat arms, and extending either table to 4/8 would reroute every col
// axis at those lengths (e.g. {64,4,4}'s inner axes). The cube seat composes three
// granule passes into a rank-3 block transform whose competitor is the whole general
// chain, so its crossover set differs: N in {4, 8}. Do not merge the tables.
inline constexpr granule_entry kGranuleCube[] = {{4, true, true}, {8, true, true}};

template<typename T, std::size_t K>
[[nodiscard]] constexpr bool granule_listed(const granule_entry (&t)[K], std::size_t n) {
    const std::size_t i = route_find(t, n);
    return i != kRouteNone && (sizeof(T) == 4 ? t[i].f32 : t[i].f64);
}

} // namespace detail
} // namespace admiral
