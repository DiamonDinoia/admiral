#pragma once

#include <cstddef>
#include <cstdint>
#include <complex>
#include <tuple>
#include <type_traits>
#include <utility>

#include "simd.hpp"
#include "simd_swizzle.hpp"

#include "macros.hpp"
#include "portable_trig.hpp"

namespace admiral {
namespace detail {

template<typename B>
ADM_ALWAYS_INLINE void cmul_ip(B& are, B& aim, const B& bre, const B& bim) {
    const B re = are * bre - aim * bim;
    aim = are * bim + aim * bre;
    are = re;
}

// get_two's per-entry value off the row view: reduce, divisor scale and the build check
// ran once at row_view, and each seed/anchor lookup below is one wrapped-free table read,
// bit-identical to get_two (same branches in the fold). The lookups stay independent of
// each other: a serial index walk with a branch-free fold measured slower than this shape.
template<bool Forward>
ADM_ALWAYS_INLINE std::pair<double, double>
geom_table_entry(portable_trig::turns_memo* memo,
                 const portable_trig::turns_memo::two_row_view& v, std::size_t idx) {
    std::size_t f = memo->reduce(idx * v.step_d, v.den);
    if constexpr (Forward) {
        if (f != 0) f = v.den - f;
    }
    const std::size_t quad = static_cast<std::size_t>(f >= v.quarter) +
                             static_cast<std::size_t>(f >= 2 * v.quarter) +
                             static_cast<std::size_t>(f >= 3 * v.quarter);
    const std::size_t rem = f - quad * v.quarter;
    const std::size_t lo = rem & v.qmask;
    const std::size_t hi = rem >> v.shift;
    const double ls = v.lo_s[lo], lc = v.lo_c[lo];
    const double hs = v.hi_s[hi], hc = v.hi_c[hi];
    double s = ls * hc + lc * hs;
    double c = lc * hc - ls * hs;
    // The branch-free fold (cmov swap + sign XORs) measured slower than these branches.
    if (quad == 1 || quad == 3) {
        const double t = s;
        s = (quad == 1) ? c : -c;
        c = (quad == 1) ? -t : t;
    } else if (quad == 2) {
        s = -s;
        c = -c;
    }
    return {c, s};
}

// One fill's per-entry value: the circle class is decided once per fill (pow2_circle_ok)
// because the mode probe is not free and cannot change within a fill.
template<bool Forward>
ADM_ALWAYS_INLINE std::pair<double, double>
fill_entry(std::size_t idx, std::size_t den, [[maybe_unused]] bool circle,
           portable_trig::turns_memo* memo) {
#ifdef ADM_POW2_CIRCLE
    if (circle) return portable_trig::sincos_turns_circle<Forward>(idx, den);
#endif
    return portable_trig::sincos_turns<Forward>(idx, den, memo);
}

// Hot pow2-circle fill: the circle is a pure index->value map, so the per-entry work is one
// running-index read. The seed/anchor fold matches the general path below at the same
// product rounding, and the whole loop body is inline (the general path's per-entry lambda
// call cost dominated small builds: c2c 256 filled rows at 45% of the one-shot).
#ifdef ADM_POW2_CIRCLE
template<typename T, bool Forward>
void geom_row_circle(std::size_t step, std::size_t den, std::size_t n, T* ADM_RESTRICT re,
                     T* ADM_RESTRICT im, std::size_t i0) {
    using B = xsimd::batch<T>;
    constexpr std::size_t W = B::size;
    std::size_t idx = step * i0;
    // A one-block row from i0 == 0 has the anchor w^0 = (1, 0), and the circle holds no
    // -0: the block is its seeds bit for bit. Read it straight; the seed path would also
    // reload its own scalar stores as a vector, which cannot store-forward.
    if (n < W || (i0 == 0 && n < 2 * W)) {
        for (std::size_t i = 0; i < n; ++i, idx += step) {
            const auto [sn, cs] = portable_trig::sincos_turns_circle<Forward>(idx, den);
            re[i] = static_cast<T>(cs);
            im[i] = static_cast<T>(sn);
        }
        return;
    }
    alignas(B::arch_type::alignment()) T seed_re[W], seed_im[W];
    for (std::size_t l = 0; l < W; ++l) {
        const auto [sn, cs] = portable_trig::sincos_turns_circle<Forward>(step * l, den);
        seed_re[l] = static_cast<T>(cs);
        seed_im[l] = static_cast<T>(sn);
    }
    const B sre = B::load_aligned(seed_re);
    const B sim = B::load_aligned(seed_im);
    const std::size_t blocks = n / W;
    const std::size_t step_w = step * W;
    for (std::size_t b = 0; b < blocks; ++b, idx += step_w) {
        const auto [a_im, a_re] = portable_trig::sincos_turns_circle<Forward>(idx, den);
        B are = sre, aim = sim;
        cmul_ip(are, aim, B(static_cast<T>(a_re)), B(static_cast<T>(a_im)));
        are.store_unaligned(re + b * W);
        aim.store_unaligned(im + b * W);
    }
    for (std::size_t i = blocks * W; i < n; ++i, idx += step) {
        const auto [sn, cs] = portable_trig::sincos_turns_circle<Forward>(idx, den);
        re[i] = static_cast<T>(cs);
        im[i] = static_cast<T>(sn);
    }
}
#endif

// One row of table values. An entry at index 0 is exactly w^0 = (1, 0), so it needs no
// circle state and a row of only such entries never builds a view.
template<typename T, bool Forward, class Store>
ADM_ALWAYS_INLINE void geom_row_small(portable_trig::turns_memo* memo, std::size_t step, std::size_t den,
                                      std::size_t n, std::size_t i0, Store&& store) {
    static_assert(xsimd::batch<T>::size >= 2,
                  "a row shorter than one batch needs two or more lanes");
    portable_trig::turns_memo::two_row_view v{};
    bool have = false;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t idx = i0 + i;
        if (idx == 0) {
            store(i, 1.0, 0.0);
            continue;
        }
        if (!have) {
            v = memo->row_view(step, den);
            have = true;
        }
        const auto [c, s] = geom_table_entry<Forward>(memo, v, idx);
        store(i, c, s);
    }
}

// One row of w^(step*(i0+i)/den) from the row view: the window offset rides the anchor
// leg only, like the wrapped rows. The fold runs in double and casts at store: the cast
// before the vector product keeps float rows at the exact bits the scalar fill carried.
// store(i, c, s) writes one entry; store_block(b, are, aim) writes the batch at entry b * W.
template<typename T, bool Forward, class Store, class StoreBlock>
ADM_ALWAYS_INLINE void geom_row_batched_with(portable_trig::turns_memo* memo, std::size_t step,
                                             std::size_t den, std::size_t n, std::size_t i0,
                                             Store&& store, StoreBlock&& store_block) {
    using B = xsimd::batch<T>;
    constexpr std::size_t W = B::size;
    if (n < W) {
        geom_row_small<T, Forward>(memo, step, den, n, i0, store);
        return;
    }
    const auto v = memo->row_view(step, den);
    alignas(B::arch_type::alignment()) T seed_re[W], seed_im[W];
    for (std::size_t l = 0; l < W; ++l) {
        const auto [c, s] = geom_table_entry<Forward>(memo, v, l);
        seed_re[l] = static_cast<T>(c);
        seed_im[l] = static_cast<T>(s);
    }
    const B sre = B::load_aligned(seed_re);
    const B sim = B::load_aligned(seed_im);
    const std::size_t blocks = n / W;
    for (std::size_t b = 0; b < blocks; ++b) {
        const auto [a_re, a_im] = geom_table_entry<Forward>(memo, v, i0 + b * W);
        B are = sre, aim = sim;
        cmul_ip(are, aim, B(static_cast<T>(a_re)), B(static_cast<T>(a_im)));
        store_block(b * W, are, aim);
    }
    for (std::size_t i = blocks * W; i < n; ++i) {
        const auto [c, s] = geom_table_entry<Forward>(memo, v, i0 + i);
        store(i, c, s);
    }
}

template<typename T, bool Forward>
void geom_row_batched(portable_trig::turns_memo* memo, std::size_t step, std::size_t den,
                      std::size_t n, T* ADM_RESTRICT re, T* ADM_RESTRICT im, std::size_t i0) {
    geom_row_batched_with<T, Forward>(
        memo, step, den, n, i0,
        [&](std::size_t i, double c, double s) {
            re[i] = static_cast<T>(c);
            im[i] = static_cast<T>(s);
        },
        [&](std::size_t i, const xsimd::batch<T>& are, const xsimd::batch<T>& aim) {
            are.store_unaligned(re + i);
            aim.store_unaligned(im + i);
        });
}

// Same fill into interleaved complex storage.
template<typename T, bool Forward>
void geom_row_batched_packed(portable_trig::turns_memo* memo, std::size_t step,
                             std::size_t den, std::size_t n,
                             std::complex<T>* ADM_RESTRICT out) {
    using B = xsimd::batch<T>;
    geom_row_batched_with<T, Forward>(
        memo, step, den, n, 0,
        [&](std::size_t i, double c, double s) {
            out[i] = std::complex<T>(static_cast<T>(c), static_cast<T>(s));
        },
        [&](std::size_t i, const B& are, const B& aim) {
            aos_interleave(reinterpret_cast<T*>(out + i), are, aim);
        });
}

// One call per pass block; each row keeps the full wrapper routing (memo fold, baked
// circle, or fallback) exactly as a per-row build would.
template<typename T, bool Forward>
void geom_twiddle_row(std::size_t step, std::size_t den, std::size_t n,
                      T* ADM_RESTRICT re, T* ADM_RESTRICT im,
                      portable_trig::turns_memo* memo = nullptr, std::size_t i0 = 0);

template<typename T, bool Forward>
void geom_rows_batched(portable_trig::turns_memo* memo, std::size_t l1, std::size_t den,
                       std::size_t rows, std::size_t n,
                       T* ADM_RESTRICT re, T* ADM_RESTRICT im, std::size_t stride) {
    for (std::size_t j = 1; j <= rows; ++j) {
        geom_twiddle_row<T, Forward>(j * l1, den, n,
                                     re + (j - 1) * stride, im + (j - 1) * stride, memo);
    }
}


// Power-of-two dens (up to kPow2CircleDen) read the baked circle per entry instead of a
// per-plan memo build: keep the wrapped rows there. Guard mirrors sincos_turns' branch
// window; smells like duplication, but the wrapper gates on ld_full_precision() too and
// this path only orders the two.
[[nodiscard]] ADM_ALWAYS_INLINE bool geom_batched_ok(
    std::size_t den, const portable_trig::turns_memo* memo) {
    if (memo == nullptr || den < 8 || den > portable_trig::turns_memo::kTwoLevelDenMax)
        return false;
#ifdef ADM_POW2_CIRCLE
    if (den <= portable_trig::kPow2CircleDen && (den & (den - 1)) == 0) return false;
#endif
    return true;
}

// out[j] = the sincos_turns value of idx(j)/den turns, for j < n, called in order of j.
// One row_view runs the table decisions once; per entry, sincos_turns calls get_two.
template<typename T, typename Idx>
void turns_fill(std::size_t den, bool forward, std::size_t n, Idx idx, std::complex<T>* out) {
    const auto fill = [&](auto fwd) {
        constexpr bool Forward = decltype(fwd)::value;
        portable_trig::turns_memo memo;
        if (geom_batched_ok(den, &memo)) {
            const auto v = memo.row_view(1, den);
            for (std::size_t j = 0; j < n; ++j) {
                const auto [c, s] = geom_table_entry<Forward>(&memo, v, idx(j));
                out[j] = std::complex<T>(static_cast<T>(c), static_cast<T>(s));
            }
            return;
        }
        for (std::size_t j = 0; j < n; ++j) {
            const auto [s, c] = portable_trig::sincos_turns<Forward>(idx(j), den, &memo);
            out[j] = std::complex<T>(static_cast<T>(c), static_cast<T>(s));
        }
    };
    if (forward) fill(std::true_type{});
    else fill(std::false_type{});
}

template<typename T, bool Forward>
void geom_twiddle_row(std::size_t step, std::size_t den, std::size_t n,
                      T* ADM_RESTRICT re, T* ADM_RESTRICT im,
                      portable_trig::turns_memo* memo, std::size_t i0) {
    using B = xsimd::batch<T>;
    constexpr std::size_t W = B::size;

    if (geom_batched_ok(den, memo)) {
        geom_row_batched<T, Forward>(memo, step, den, n, re, im, i0);
        return;
    }

#ifdef ADM_POW2_CIRCLE
    if (portable_trig::pow2_circle_ok(den)) {
        geom_row_circle<T, Forward>(step, den, n, re, im, i0);
        return;
    }
#endif

    const bool circle = false;
    (void)circle;
    const auto exact = [&](std::size_t i) {
        const auto [sn, cs] = fill_entry<Forward>(step * (i0 + i), den, circle, memo);
        return std::pair<T, T>{static_cast<T>(cs), static_cast<T>(sn)};
    };

    if (n < W) {
        for (std::size_t i = 0; i < n; ++i) std::tie(re[i], im[i]) = exact(i);
        return;
    }

    alignas(B::arch_type::alignment()) T seed_re[W], seed_im[W];
    // The window offset rides the anchor leg only: putting it on both legs would shift every
    // entry by step*i0 twice.
    for (std::size_t l = 0; l < W; ++l) {
        const auto [sn, cs] = fill_entry<Forward>(step * l, den, circle, memo);
        seed_re[l] = static_cast<T>(cs);
        seed_im[l] = static_cast<T>(sn);
    }
    const B sre = B::load_aligned(seed_re);
    const B sim = B::load_aligned(seed_im);

    const std::size_t blocks = n / W;
    for (std::size_t b = 0; b < blocks; ++b) {
        const auto [a_re, a_im] = exact(b * W);
        B are = sre, aim = sim;
        cmul_ip(are, aim, B(a_re), B(a_im));
        are.store_unaligned(re + b * W);
        aim.store_unaligned(im + b * W);
    }
    for (std::size_t i = blocks * W; i < n; ++i) std::tie(re[i], im[i]) = exact(i);
}

// Same geometry into interleaved storage, for tables held as complex<T>: one sincos call per
// batch instead of per entry, at the same product rounding the split row above carries.
template<typename T, bool Forward>
void geom_twiddle_row_packed(std::size_t step, std::size_t den, std::size_t n,
                             std::complex<T>* ADM_RESTRICT out,
                             portable_trig::turns_memo* memo = nullptr) {
    using B = xsimd::batch<T>;
    constexpr std::size_t W = B::size;

    if (geom_batched_ok(den, memo)) {
        geom_row_batched_packed<T, Forward>(memo, step, den, n, out);
        return;
    }

    const bool circle = portable_trig::pow2_circle_ok(den);
    const auto exact = [&](std::size_t i) {
        const auto [sn, cs] = fill_entry<Forward>(step * i, den, circle, memo);
        return std::pair<T, T>{static_cast<T>(cs), static_cast<T>(sn)};
    };

    if (n < W) {
        for (std::size_t i = 0; i < n; ++i) {
            const auto [re, im] = exact(i);
            out[i] = std::complex<T>(re, im);
        }
        return;
    }

    alignas(B::arch_type::alignment()) T seed_re[W], seed_im[W];
    for (std::size_t l = 0; l < W; ++l) std::tie(seed_re[l], seed_im[l]) = exact(l);
    const B sre = B::load_aligned(seed_re);
    const B sim = B::load_aligned(seed_im);

    const std::size_t blocks = n / W;
    for (std::size_t b = 0; b < blocks; ++b) {
        const auto [a_re, a_im] = exact(b * W);
        B are = sre, aim = sim;
        cmul_ip(are, aim, B(a_re), B(a_im));
        aos_interleave(reinterpret_cast<T*>(out + b * W), are, aim);
    }
    for (std::size_t i = blocks * W; i < n; ++i) {
        const auto [re, im] = exact(i);
        out[i] = std::complex<T>(re, im);
    }
}

}
}

#include "undef_macros.hpp"
