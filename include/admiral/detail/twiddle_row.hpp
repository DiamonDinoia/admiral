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

// The slot of entry i of a row whose W-entry blocks start bs entries apart.
template<std::size_t W>
[[nodiscard]] constexpr std::size_t row_slot(std::size_t i, std::size_t bs) noexcept {
    return i + i / W * (bs - W);
}

// get_two's per-entry value off the row view: reduce, divisor scale and the build check
// ran once at row_view, and each seed/anchor lookup below is one wrapped-free table read,
// bit-identical to get_two (same branches in the fold). The lookups stay independent of
// each other.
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

// One fill's per-entry value. Circle is a compile-time class, decided once per fill
// (pow2_circle_ok): a run-time branch per entry costs more than the circle read it saves.
template<bool Forward, bool Circle>
ADM_ALWAYS_INLINE std::pair<double, double> fill_entry(std::size_t idx, std::size_t den,
                                                       portable_trig::turns_memo* memo) {
#ifdef ADM_POW2_CIRCLE
    if constexpr (Circle)
        return portable_trig::sincos_turns_circle<Forward>(idx, den);
#endif
    return portable_trig::sincos_turns<Forward>(idx, den, memo);
}

// Writes a row of w^j entries, its W-entry blocks bs entries apart: one(i, c, s) the entry i,
// block(i, are, aim) the batch at i.
template<typename T>
struct split_sink {
    T* re;
    T* im;
    std::size_t bs = xsimd::batch<T>::size;
    void one(std::size_t i, double c, double s) const {
        re[row_slot<xsimd::batch<T>::size>(i, bs)] = static_cast<T>(c);
        im[row_slot<xsimd::batch<T>::size>(i, bs)] = static_cast<T>(s);
    }
    void block(std::size_t i, const xsimd::batch<T>& are, const xsimd::batch<T>& aim) const {
        are.store_unaligned(re + row_slot<xsimd::batch<T>::size>(i, bs));
        aim.store_unaligned(im + row_slot<xsimd::batch<T>::size>(i, bs));
    }
};

// Same into interleaved complex storage.
template<typename T>
struct packed_sink {
    std::complex<T>* out;
    void one(std::size_t i, double c, double s) const {
        out[i] = std::complex<T>(static_cast<T>(c), static_cast<T>(s));
    }
    void block(std::size_t i, const xsimd::batch<T>& are, const xsimd::batch<T>& aim) const {
        aos_interleave(reinterpret_cast<T*>(out + i), are, aim);
    }
};

// Row w^j for j < n, entry(j) = (cos, sin) in double: W seeds w^0..w^(W-1), then one anchor
// w^(b*W) per block of W entries, times the seeds, then a scalar tail. The anchor is cast to T
// before the vector product, which keeps float rows at the exact bits the scalar fill carried.
// A row shorter than direct_below is all tail.
template<typename T, class Entry, class Sink>
ADM_ALWAYS_INLINE void seeded_row(std::size_t n, std::size_t direct_below, Entry&& entry,
                                  const Sink& sink) {
    using B = xsimd::batch<T>;
    constexpr std::size_t W = B::size;
    std::size_t blocks = 0;
    if (n >= direct_below) {
        alignas(B::arch_type::alignment()) T seed_re[W], seed_im[W];
        for (std::size_t l = 0; l < W; ++l) {
            const auto [c, s] = entry(l);
            seed_re[l] = static_cast<T>(c);
            seed_im[l] = static_cast<T>(s);
        }
        const B sre = B::load_aligned(seed_re);
        const B sim = B::load_aligned(seed_im);
        blocks = n / W;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto [a_re, a_im] = entry(b * W);
            B are = sre, aim = sim;
            cmul_ip(are, aim, B(static_cast<T>(a_re)), B(static_cast<T>(a_im)));
            sink.block(b * W, are, aim);
        }
    }
    for (std::size_t i = blocks * W; i < n; ++i) {
        const auto [c, s] = entry(i);
        sink.one(i, c, s);
    }
}

// One row of table values. An entry at index 0 is exactly w^0 = (1, 0), so it needs no
// circle state and a row of only such entries never builds a view.
template<typename T, bool Forward, class Sink>
ADM_ALWAYS_INLINE void geom_row_small(portable_trig::turns_memo* memo, std::size_t step,
                                      std::size_t den, std::size_t n, const Sink& sink) {
    static_assert(xsimd::batch<T>::size >= 2,
                  "a row shorter than one batch needs two or more lanes");
    portable_trig::turns_memo::two_row_view v{};
    bool have = false;
    for (std::size_t i = 0; i < n; ++i) {
        if (i == 0) {
            sink.one(i, 1.0, 0.0);
            continue;
        }
        if (!have) {
            v = memo->row_view(step, den);
            have = true;
        }
        const auto [c, s] = geom_table_entry<Forward>(memo, v, i);
        sink.one(i, c, s);
    }
}

// One row of w^(step*i/den) from the row view; the fold runs in double.
template<typename T, bool Forward, class Sink>
ADM_ALWAYS_INLINE void geom_row_batched(portable_trig::turns_memo* memo, std::size_t step,
                                        std::size_t den, std::size_t n, const Sink& sink) {
    if (n < xsimd::batch<T>::size) {
        geom_row_small<T, Forward>(memo, step, den, n, sink);
        return;
    }
    const auto v = memo->row_view(step, den);
    seeded_row<T>(n, 0, [&](std::size_t j) { return geom_table_entry<Forward>(memo, v, j); }, sink);
}

// The same row without a row view: one sincos_turns per entry. The circle class is decided
// once per fill (pow2_circle_ok) because the mode probe is not free and cannot change within
// a fill. The circle is a pure index->value map holding no -0, so a one-block row is its seeds
// bit for bit: the tail reads it straight, where the seed path would reload its own scalar
// stores as a vector, which cannot store-forward.
template<typename T, bool Forward, class Sink>
ADM_ALWAYS_INLINE void geom_row_exact(std::size_t step, std::size_t den, std::size_t n,
                                      portable_trig::turns_memo* memo, const Sink& sink) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    const auto fill = [&](auto circle) {
        constexpr bool Circle = decltype(circle)::value;
        seeded_row<T>(
            n, Circle ? 2 * W : W,
            [&](std::size_t j) {
                const auto [sn, cs] = fill_entry<Forward, Circle>(step * j, den, memo);
                return std::pair<double, double>{cs, sn};
            },
            sink);
    };
    if (portable_trig::pow2_circle_ok(den))
        fill(std::true_type{});
    else
        fill(std::false_type{});
}

// One call per pass block; each row keeps the full wrapper routing (memo fold, baked
// circle, or fallback) exactly as a per-row build would.
// bs: the distance in entries from one W-entry block of the row to the next.
template<typename T, bool Forward>
void geom_twiddle_row(std::size_t step, std::size_t den, std::size_t n, T* ADM_RESTRICT re,
                      T* ADM_RESTRICT im, portable_trig::turns_memo* memo = nullptr,
                      std::size_t bs = xsimd::batch<T>::size);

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
    with_direction(forward, [&](auto fwd) {
        constexpr bool Forward = fwd;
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
    });
}

template<typename T, bool Forward>
void geom_twiddle_row(std::size_t step, std::size_t den, std::size_t n, T* ADM_RESTRICT re,
                      T* ADM_RESTRICT im, portable_trig::turns_memo* memo, std::size_t bs) {
    const split_sink<T> sink{re, im, bs};
    if (geom_batched_ok(den, memo))
        geom_row_batched<T, Forward>(memo, step, den, n, sink);
    else
        geom_row_exact<T, Forward>(step, den, n, memo, sink);
}

// Same geometry into interleaved storage, for tables held as complex<T>: one sincos call per
// batch instead of per entry, at the same product rounding the split row above carries.
template<typename T, bool Forward>
void geom_twiddle_row_packed(std::size_t step, std::size_t den, std::size_t n,
                             std::complex<T>* ADM_RESTRICT out,
                             portable_trig::turns_memo* memo = nullptr) {
    const packed_sink<T> sink{out};
    if (geom_batched_ok(den, memo))
        geom_row_batched<T, Forward>(memo, step, den, n, sink);
    else
        geom_row_exact<T, Forward>(step, den, n, memo, sink);
}

}
}

#include "undef_macros.hpp"
