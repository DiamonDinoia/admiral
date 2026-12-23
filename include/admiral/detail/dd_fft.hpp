#pragma once

// Long double transforms on pairs of double SIMD lanes, for hosts whose long double is the x87
// 80-bit format (64 significand bits) and whose vector unit has FMA.
//
// All values of one transform sit on one grid: v = (hi + lo) * 2^-s, with hi an integer and
// |hi| <= 2^50. A sum adds hi and lo apart, and the hi sum is exact. A product with a constant
// |c| <= 1, c = ch + cl, rounds ch * xh to the grid with the 1.5 * 2^52 shift of Rump, Ogita and
// Oishi (SIAM J. Sci. Comput. 31 (2008) 189) and carries the remainder into lo, the common
// exponent split of Ozaki et al. (Numer. Algorithms 59 (2012) 95). hi + lo then holds about
// 100 bits against the largest value, past the 64 bits of the format.
//
// Reassociation folds the 1.5 * 2^52 shift and the constant split to nothing, so the TU that
// instantiates this engine must not build with fast math (src/inst_api_ld.cpp asserts it).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include <poet/poet.hpp>

#include "butterfly.hpp"
#include "cache.hpp"
#include "cxx_compat.hpp"
#include "scalar_fft.hpp"
#include "scratch.hpp"
#include "simd_swizzle.hpp"
#include "thread_pool.hpp"

#include "macros.hpp"

namespace admiral {
namespace detail {

inline constexpr bool kDdLongDouble = std::numeric_limits<long double>::digits == 64 &&
                                      sizeof(long double) == 16 && kFusedFma;

// Dependent on T, so only a TU that instantiates the engine checks it.
template<typename T>
inline constexpr bool kDdStrictFp = !XSIMD_REASSOCIATIVE_MATH;

using dd_batch = xsimd::batch<double>;
inline constexpr std::size_t kDdW = dd_batch::size;
// Doubles of one panel element: re.hi, re.lo, im.hi, im.lo, one batch each.
inline constexpr std::size_t kDdElem = 4 * kDdW;

struct gdd {
    dd_batch hi, lo;
    gdd() = default;
    ADM_ALWAYS_INLINE gdd(dd_batch h, dd_batch l) : hi(h), lo(l) {}
    ADM_ALWAYS_INLINE explicit gdd(ct_dd c) : hi(c.hi), lo(c.lo) {}
};

ADM_ALWAYS_INLINE gdd operator+(const gdd& a, const gdd& b) { return {a.hi + b.hi, a.lo + b.lo}; }
ADM_ALWAYS_INLINE gdd operator-(const gdd& a, const gdd& b) { return {a.hi - b.hi, a.lo - b.lo}; }
ADM_ALWAYS_INLINE gdd operator-(const gdd& a) { return {-a.hi, -a.lo}; }

// c is the constant, x the grid value. |ch * xh| < 2^51 puts ch * xh + 1.5 * 2^52 in
// [2^52, 2^53), where the ulp is 1, so p is ch * xh rounded to an integer.
ADM_ALWAYS_INLINE gdd operator*(const gdd& c, const gdd& x) {
    const dd_batch shift(0x1.8p52);
    dd_batch p = xsimd::fma(c.hi, x.hi, shift) - shift;
    value_barrier(p);
    const dd_batch e = xsimd::fms(c.hi, x.hi, p);
    return {p, xsimd::fma(c.hi, x.lo, xsimd::fma(c.lo, x.hi, e))};
}

ADM_ALWAYS_INLINE gdd piece_fma(const gdd& a, const gdd& b, const gdd& c) { return a * b + c; }
ADM_ALWAYS_INLINE gdd piece_fnma(const gdd& a, const gdd& b, const gdd& c) { return c - a * b; }

ADM_ALWAYS_INLINE void dd_load(const double* p, gdd& re, gdd& im) {
    re = {dd_batch::load_aligned(p), dd_batch::load_aligned(p + kDdW)};
    im = {dd_batch::load_aligned(p + 2 * kDdW), dd_batch::load_aligned(p + 3 * kDdW)};
}

ADM_ALWAYS_INLINE void dd_store(double* p, const gdd& re, const gdd& im) {
    re.hi.store_aligned(p);
    re.lo.store_aligned(p + kDdW);
    im.hi.store_aligned(p + 2 * kDdW);
    im.lo.store_aligned(p + 3 * kDdW);
}

ADM_ALWAYS_INLINE void dd_cmul(const gdd& wr, const gdd& wi, gdd& yr, gdd& yi) {
    const gdd r = wr * yr - wi * yi;
    yi = wr * yi + wi * yr;
    yr = r;
}

// A complex constant split over two doubles per part.
struct dd_const {
    double rh, rl, ih, il;
};

template<typename F>
inline dd_const dd_split(const ct_sincos_v<F>& w) {
    return {w.c.hi, w.c.lo, w.s.hi, w.s.lo};
}

inline dd_const dd_conj(dd_const w) { return {w.rh, w.rl, -w.ih, -w.il}; }

// ct_dd without the volatile pins. The pins cost about 14 store round trips per add and hold
// every link-time copy of the ct_dd bodies to one rounding where -ffast-math can reassociate
// them; this file's TUs build with -fno-fast-math (kDdStrictFp, src/inst_api_ld.cpp), so the
// pinned and plain formulas are bit-identical there. The plain arithmetic runs in the dd build
// and in the scale of each call, never in a fast-math TU.
struct ct_dd_plain {
    double hi = 0, lo = 0;
    ct_dd_plain() = default;
    constexpr ct_dd_plain(double h, double l) : hi(h), lo(l) {}
    template<typename A,
             std::enable_if_t<std::is_integral_v<A> || std::is_same_v<A, double>, int> = 0>
    constexpr ct_dd_plain(A a) : hi(static_cast<double>(a)) {}
};

ADM_ALWAYS_INLINE constexpr ct_dd_plain dd_plain_two_sum(double a, double b) {
    const double s = a + b, bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

ADM_ALWAYS_INLINE constexpr ct_dd_plain dd_plain_fast_two_sum(double a, double b) {
    const double s = a + b;
    return {s, b - (s - a)};
}

ADM_ALWAYS_INLINE constexpr ct_dd_plain dd_plain_two_prod(double a, double b) {
    const double p = a * b;
    return {p, std::fma(a, b, -p)};
}

ADM_ALWAYS_INLINE constexpr ct_dd_plain operator-(ct_dd_plain a) { return {-a.hi, -a.lo}; }

ADM_ALWAYS_INLINE constexpr ct_dd_plain operator+(ct_dd_plain a, ct_dd_plain b) {
    const ct_dd_plain s = dd_plain_two_sum(a.hi, b.hi), t = dd_plain_two_sum(a.lo, b.lo);
    const ct_dd_plain u = dd_plain_fast_two_sum(s.hi, s.lo + t.hi);
    return dd_plain_fast_two_sum(u.hi, u.lo + t.lo);
}

ADM_ALWAYS_INLINE constexpr ct_dd_plain operator-(ct_dd_plain a, ct_dd_plain b) { return a + -b; }

ADM_ALWAYS_INLINE constexpr ct_dd_plain operator*(ct_dd_plain a, ct_dd_plain b) {
    const ct_dd_plain p = dd_plain_two_prod(a.hi, b.hi);
    return dd_plain_fast_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

constexpr ct_dd_plain operator/(ct_dd_plain a, ct_dd_plain b) {
    const double q1 = a.hi / b.hi;
    const ct_dd_plain r1 = a - b * q1;
    const double q2 = r1.hi / b.hi;
    const ct_dd_plain r2 = r1 - b * q2;
    return dd_plain_fast_two_sum(q1, q2) + r2.hi / b.hi;
}

constexpr bool operator<(ct_dd_plain a, ct_dd_plain b) {
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}
constexpr bool operator<=(ct_dd_plain a, ct_dd_plain b) { return !(b < a); }
constexpr ct_dd_plain& operator+=(ct_dd_plain& a, ct_dd_plain b) { return a = a + b; }
constexpr ct_dd_plain& operator*=(ct_dd_plain& a, ct_dd_plain b) { return a = a * b; }

template<>
inline constexpr ct_dd_plain ct_pi<ct_dd_plain>{0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53};
template<>
inline constexpr ct_dd_plain ct_sqrt2<ct_dd_plain>{0x1.6a09e667f3bcdp+0,
                                                   -0x1.bdd3413b26456p-54};
}
}

template<>
struct std::numeric_limits<admiral::detail::ct_dd_plain> {
    static constexpr bool is_specialized = true;
    static constexpr int digits = 104;
    static constexpr admiral::detail::ct_dd_plain epsilon() { return {0x1p-104, 0}; }
};

namespace admiral {
namespace detail {

// The term ratios of the sine and cosine series, 1 / ((2k - 1) 2k) and 1 / (2k (2k + 1)) for
// k = 1 .. 15, each rounded once from ct_dd at compile time. 15 terms reach 2^-104 at pi / 4.
struct dd_series_ratios {
    ct_dd_plain c[15], s[15];
};

inline constexpr dd_series_ratios kDdSeriesRatios = [] {
    dd_series_ratios r{};
    for (unsigned k = 1; k <= 15; ++k) {
        const ct_dd c = ct_dd(1.0) / ct_dd(double((2 * k - 1) * (2 * k)));
        const ct_dd s = ct_dd(1.0) / ct_dd(double((2 * k) * (2 * k + 1)));
        r.c[k - 1] = ct_dd_plain(c.hi, c.lo);
        r.s[k - 1] = ct_dd_plain(s.hi, s.lo);
    }
    return r;
}();

// The run-time dd series. The generic series divides by a dd denominator for each term; here
// each term is two dd products by a ratio from the table above. A ratio carries one rounding of
// 2^-106, so the sums stay within a few 2^-104 of the division form.
template<>
[[nodiscard]] inline ct_sincos_v<ct_dd_plain> sincos_small_eval<ct_dd_plain>(ct_dd_plain x) {
    const ct_dd_plain mx2 = -(x * x);
    ct_dd_plain cterm = 1, csum = 1, sterm = x, ssum = x;
    for (unsigned i = 0; i < 15; ++i) {
        cterm *= mx2 * kDdSeriesRatios.c[i];
        csum += cterm;
        sterm *= mx2 * kDdSeriesRatios.s[i];
        ssum += sterm;
        const double ca = cterm.hi < 0 ? -cterm.hi : cterm.hi;
        const double sa = sterm.hi < 0 ? -sterm.hi : sterm.hi;
        if (ca + ca <= 0x1p-104 && sa + sa <= 0x1p-104) break;
    }
    return {ssum, csum};
}

// w_n^e = exp(-2 pi i e / n) for every e from two series anchors plus a recurrence:
// w^e = w^(B (e / B)) w^(e % B). Each table fills by one complex multiply per entry from a
// single sincos anchor (w^B for coarse, w^1 for fine), so the build runs one dd sincos fold
// and its powering instead of 2 sqrt(n). The arithmetic is ct_dd_plain: the fills run inside
// one plan build, where the volatile pins of ct_dd do not pay. A fill is a
// unit-circle rotation, so a table drifts about length * 2^-104 in magnitude and phase; at
// length <= sqrt(n) that stays far inside the long double class (measured max error in
// tools/ check). ponytail: re-anchor each table per block if a plan ever exceeds n ~ 2^28,
// where sqrt(n) * 2^-104 nears 2^-90.

// The block length dd_roots folds its anchors at: the smallest b with b * b >= n.
[[nodiscard]] constexpr std::size_t dd_root_block(std::size_t n) {
    std::size_t b = 1;
    while (b * b < n) ++b;
    return b;
}

// Both anchors of one dd_roots build (w_n^1 and w_n^b), folded at compile time for a
// power-of-two den. The constant evaluation runs the ct_dd arm of the one fold
// (sincos_turns_eval) and agrees with the run-time ct_dd_plain arm here to a few 2^-104: both
// fold the same series, the run-time arm with the term ratios rounded once (see
// sincos_small_eval<ct_dd_plain> above). A build then reads the pair instead of running a
// double-double series. Every other den folds the fine anchor live and raises it to the
// coarse anchor by multiply.
struct dd_anchor_pair {
    ct_sincos_v<ct_dd_plain> fine, coarse;
};

template<std::size_t N>
[[nodiscard]] constexpr dd_anchor_pair dd_anchor_ct() {
    const ct_sincos_v<ct_dd> f = sincos_turns_eval<ct_dd>(true, 1, N);
    const ct_sincos_v<ct_dd> c = sincos_turns_eval<ct_dd>(true, dd_root_block(N), N);
    const auto plain = [](ct_dd v) constexpr { return ct_dd_plain(v.hi, v.lo); };
    return {{plain(f.s), plain(f.c)}, {plain(c.s), plain(c.c)}};
}

// The variable forces constant evaluation: a constexpr call from a run-time switch would
// otherwise compile to the live fold.
template<std::size_t N>
inline constexpr dd_anchor_pair dd_anchor_v = dd_anchor_ct<N>();

// w^b from one {sin, cos} pair by binary powering: the coarse anchor derives from the fine
// anchor by complex multiply instead of a second sincos fold.
[[nodiscard]] inline ct_sincos_v<ct_dd_plain> dd_cmul_pow(ct_sincos_v<ct_dd_plain> w,
                                                          std::size_t b) {
    ct_sincos_v<ct_dd_plain> r{ct_dd_plain(0), ct_dd_plain(1)};
    for (; b != 0; b >>= 1) {
        if ((b & 1) != 0) r = {r.s * w.c + r.c * w.s, r.c * w.c - r.s * w.s};
        w = {w.s * w.c + w.c * w.s, w.c * w.c - w.s * w.s};
    }
    return r;
}

[[nodiscard]] inline dd_anchor_pair dd_anchor(std::size_t n) {
    // The case values and template arguments are plain powers of two: a shift expression
    // in either slot is valid C++ but cppcheck's parser rejects it (syntaxError).
    switch (n) {
    case 2:       return dd_anchor_v<2>;
    case 4:       return dd_anchor_v<4>;
    case 8:       return dd_anchor_v<8>;
    case 16:      return dd_anchor_v<16>;
    case 32:      return dd_anchor_v<32>;
    case 64:      return dd_anchor_v<64>;
    case 128:     return dd_anchor_v<128>;
    case 256:     return dd_anchor_v<256>;
    case 512:     return dd_anchor_v<512>;
    case 1024:    return dd_anchor_v<1024>;
    case 2048:    return dd_anchor_v<2048>;
    case 4096:    return dd_anchor_v<4096>;
    case 8192:    return dd_anchor_v<8192>;
    case 16384:   return dd_anchor_v<16384>;
    case 32768:   return dd_anchor_v<32768>;
    case 65536:   return dd_anchor_v<65536>;
    case 131072:  return dd_anchor_v<131072>;
    case 262144:  return dd_anchor_v<262144>;
    case 524288:  return dd_anchor_v<524288>;
    case 1048576: return dd_anchor_v<1048576>;
    default: {
        const ct_sincos_v<ct_dd_plain> fine = sincos_turns_eval<ct_dd_plain>(true, 1, n);
        return {fine, dd_cmul_pow(fine, dd_root_block(n))};
    }
    }
}

// Compile-time root tables for the catalog lengths in ct_catalog_t. Entry e of the table for N
// is w_N^e = exp(-2 pi i e / N), one sincos_turns_eval<ct_dd> fold split to dd_const, so the
// table carries no recurrence drift. A table is built from chunks of kCtChunk entries; each
// chunk is its own constant evaluation, which bounds the evaluation work of one initializer.
inline constexpr std::size_t kCtChunk = 8;

template<std::size_t N>
struct ct_root_table {
    dd_const t[N];
};

template<std::size_t N, std::size_t C>
struct ct_root_chunk {
    dd_const t[kCtChunk];
};

template<std::size_t N, std::size_t C>
[[nodiscard]] constexpr ct_root_chunk<N, C> ct_chunk_build() {
    ct_root_chunk<N, C> r{};
    for (std::size_t k = 0; k < kCtChunk && C * kCtChunk + k < N; ++k) {
        const ct_sincos_v<ct_dd> w = sincos_turns_eval<ct_dd>(true, C * kCtChunk + k, N);
        r.t[k] = {w.c.hi, w.c.lo, w.s.hi, w.s.lo};
    }
    return r;
}

template<std::size_t N, std::size_t C>
inline constexpr ct_root_chunk<N, C> ct_chunk_v = ct_chunk_build<N, C>();

template<std::size_t N, std::size_t... C>
[[nodiscard]] constexpr ct_root_table<N> ct_roots_join(std::index_sequence<C...>) {
    ct_root_table<N> r{};
    ((void)[&r] {
        for (std::size_t k = 0; k < kCtChunk && C * kCtChunk + k < N; ++k)
            r.t[C * kCtChunk + k] = ct_chunk_v<N, C>.t[k];
    }(), ...);
    return r;
}

template<std::size_t N>
inline constexpr ct_root_table<N> ct_roots_v =
    ct_roots_join<N>(std::make_index_sequence<(N + kCtChunk - 1) / kCtChunk>{});

// The catalog: the one list of lengths that carry a compile-time table. The c2c and r2c sizes
// 18, 60, 64, 100 and 256 need themselves and the halves 9, 30, 32, 50 and 128 of the r2c.
template<std::size_t... Ns>
struct ct_sizes {};
using ct_catalog_t = ct_sizes<9, 18, 30, 32, 50, 60, 64, 100, 128, 256>;

// The table of length n, or nullptr when n is not in the catalog.
template<std::size_t... Ns>
[[nodiscard]] const dd_const* ct_table_find(std::size_t n, ct_sizes<Ns...>) {
    const dd_const* p = nullptr;
    ((p = n == Ns ? ct_roots_v<Ns>.t : p), ...);
    return p;
}

class dd_roots {
public:
    explicit dd_roots(std::size_t n) : n_(n), ct_(ct_table_find(n, ct_catalog_t{})) {
        b_ = dd_root_block(n_);
        if (ct_ != nullptr) return;
        const std::size_t nc = (n_ + b_ - 1) / b_;
        coarse_.resize(nc);
        fine_.resize(b_);
        const ct_sincos_v<ct_dd_plain> one{ct_dd_plain(0), ct_dd_plain(1)};
        coarse_[0] = fine_[0] = one;
        if (b_ > 1) {
            const dd_anchor_pair a = dd_anchor(n_);
            fine_[1] = a.fine;
            for (std::size_t e = 2; e < b_; ++e) fine_[e] = cmul(fine_[e - 1], fine_[1]);
            if (nc > 1) {
                coarse_[1] = a.coarse;
                for (std::size_t e = 2; e < nc; ++e) coarse_[e] = cmul(coarse_[e - 1], coarse_[1]);
            }
        }
    }

    [[nodiscard]] ADM_ALWAYS_INLINE dd_const operator()(std::size_t e) const {
        if (e >= n_) e %= n_;
        if (ct_ != nullptr) return ct_[e];
        const std::size_t q = e / b_;
        return dd_split(cmul(coarse_[q], fine_[e - q * b_]));
    }

private:
    // exp(i (pa + pb)) from two {sin, cos} pairs; the same combine operator() applies.
    ADM_ALWAYS_INLINE static ct_sincos_v<ct_dd_plain> cmul(const ct_sincos_v<ct_dd_plain>& a,
                                                           const ct_sincos_v<ct_dd_plain>& b) {
        return {a.s * b.c + a.c * b.s, a.c * b.c - a.s * b.s};
    }
    std::size_t n_, b_ = 1;
    const dd_const* ct_ = nullptr;
    std::vector<ct_sincos_v<ct_dd_plain>> coarse_, fine_;
};

ADM_ALWAYS_INLINE void dd_twiddle(const dd_const& w, gdd& yr, gdd& yi) {
    dd_cmul({dd_batch(w.rh), dd_batch(w.rl)}, {dd_batch(w.ih), dd_batch(w.il)}, yr, yi);
}

// (ar + i ai) (br + i bi) as a dd_const. The lo parts carry the product residual but are
// not renormalized: the pair is good to a few 2^-105 per multiply, and the reseed of a fill
// bounds how far the lo parts grow. The units of the transform read the pair as ch + cl.
inline dd_const dd_const_cmul(const dd_const& a, const dd_const& b) {
    const double pr = a.rh * b.rh, qr = a.ih * b.ih;
    const double pi = a.rh * b.ih, qi = a.ih * b.rh;
    const ct_dd_plain re = dd_plain_two_sum(pr, -qr), im = dd_plain_two_sum(pi, qi);
    const double rl = re.lo + (std::fma(a.rh, b.rh, -pr) - std::fma(a.ih, b.ih, -qr)) +
                      (a.rh * b.rl + a.rl * b.rh) - (a.ih * b.il + a.il * b.ih);
    const double il = im.lo + (std::fma(a.rh, b.ih, -pi) + std::fma(a.ih, b.rh, -qi)) +
                      (a.rh * b.il + a.rl * b.ih) + (a.ih * b.rl + a.il * b.rh);
    return {re.hi, rl, im.hi, il};
}

// The reseed stride of the power fills: the recurrence restarts from the root table every
// kDdReSeed entries, so a fill chains at most kDdReSeed multiplies onto exact table values.
// Entries. measured: SPR, 2026-12-22. The drift is 2^-80 at 128 entries, below the 2^-64 of the
// result, and a reseed at 64 adds 3% to the fill.
inline constexpr std::size_t kDdReSeed = 64;

// Writes put(l, j, w^(base(l) + j * stride(l))) for l < lanes and j < m: one complex
// multiply per entry along a rotation recurrence, restarted from the root table at every
// kDdReSeed entry. The lanes run interleaved so the independent multiplies of one step
// overlap. The root table is the exact value, so one fill drifts at most kDdReSeed
// recurrence steps from it.
template<typename Base, typename Stride, typename Put>
inline void dd_fill_powers(std::size_t lanes, std::size_t m, const dd_roots& w,
                           const Base& base, const Stride& stride, const Put& put) {
    dd_const acc[kDdW], step[kDdW];
    for (std::size_t l = 0; l < lanes; ++l) {
        step[l] = w(stride(l));
        acc[l] = w(base(l));
    }
    for (std::size_t j = 0; j < m; ++j) {
        if (j % kDdReSeed == 0)
            for (std::size_t l = 0; l < lanes; ++l) acc[l] = w(base(l) + j * stride(l));
        for (std::size_t l = 0; l < lanes; ++l) {
            put(l, j, acc[l]);
            if (j + 1 < m) acc[l] = dd_const_cmul(acc[l], step[l]);
        }
    }
}

// One column of the power fill.
template<typename Put>
inline void dd_fill_powers(std::size_t m, std::size_t base, std::size_t stride, const dd_roots& w,
                           const Put& put) {
    dd_fill_powers(
        1, m, w, [base](std::size_t) { return base; }, [stride](std::size_t) { return stride; },
        [&put](std::size_t, std::size_t j, dd_const c) { put(j, c); });
}

// The grid of one transform: hi + lo = v * 2^s. emax is the largest biased x87 exponent of the
// input, so every |v| < 2^(emax - 16382), and 4 * growth * max|v| * 2^s <= 2^50 bounds every
// value of the transform. The output sits on the grid so = s - down and leaves multiplied by
// f / div = (fh + fl) * 2^q, to about 2^-104: a long double 1 / div would round the scale first.
struct dd_grid {
    dd_grid(unsigned emax, std::size_t growth, long double f, int down = 0, std::size_t div = 1)
        : s(48 - bit_width(growth - 1) - (static_cast<int>(std::max(emax, 1u)) - 16382)),
          so(s - down),
          fct(f / static_cast<long double>(div)) {
        int q = 0;
        const long double m = std::frexp(f, &q);
        const double mh = static_cast<double>(m);
        const ct_dd_plain head(mh, static_cast<double>(m - static_cast<long double>(mh)));
        // div is 1 on every forward call.
        const ct_dd_plain t = div == 1 ? head : head / ct_dd_plain(div);
        fh = t.hi;
        fl = t.lo;
        out_bias = 16383 - 1023 + q - so;
    }
    int s, so, out_bias;
    double fh, fl;
    long double fct;
};

inline constexpr unsigned kLdExpInfNan = 0x7FFF;

// Keeps the exponent of each long double read as four 32-bit words (the third holds sign and
// exponent, the fourth is padding).
struct ld_exp_lane {
    static constexpr std::uint32_t get(std::size_t i, std::size_t) {
        return i % 4 == 2 ? 0x7FFF : 0;
    }
};

inline unsigned ld_max_exponent(const std::complex<long double>* x, std::size_t n) {
    using u32 = xsimd::batch<std::uint32_t>;
    constexpr std::size_t per = u32::size / 4;
    const auto* w = reinterpret_cast<const std::uint32_t*>(x);
    const u32 mask = xsimd::make_batch_constant<std::uint32_t, ld_exp_lane, u32::arch_type>();
    u32 acc(0);
    std::size_t i = 0;
    for (; i + per <= 2 * n; i += per) acc = xsimd::max(acc, u32::load_unaligned(w + 4 * i) & mask);
    // The fewer than per values left; the lanes past them read zero.
    const auto tail = lane_prefix_mask<std::uint32_t>(4 * (2 * n - i));
    acc = xsimd::max(acc, u32::load(w + 4 * i, tail, xsimd::unaligned_mode{}) & mask);
    return xsimd::reduce_max(acc);
}

using dd_u64 = xsimd::batch<std::uint64_t>;
using dd_i64 = xsimd::batch<std::int64_t>;

// Batch c of the 64-bit words of the first `valid` complex long doubles, four words each.
ADM_ALWAYS_INLINE xsimd::batch_bool<std::uint64_t> ld_word_mask(std::size_t valid,
                                                                std::size_t c) {
    return lane_prefix_mask<std::uint64_t>(4 * valid > c * kDdW ? 4 * valid - c * kDdW : 0);
}

// The x87 fields of the first `valid` of kDdW complex long doubles, the other lanes zero:
// significand words m and sign/exponent words e.
ADM_ALWAYS_INLINE void ld_fields_load(const std::complex<long double>* p, std::size_t valid,
                                      dd_u64& mr, dd_u64& er, dd_u64& mi, dd_u64& ei) {
    const auto* w = reinterpret_cast<const std::uint64_t*>(p);
    dd_u64 b[4];
    if (valid == kDdW) {
        for (std::size_t c = 0; c < 4; ++c) b[c] = dd_u64::load_unaligned(w + c * kDdW);
    } else {
        for (std::size_t c = 0; c < 4; ++c)
            b[c] = dd_u64::load(w + c * kDdW, ld_word_mask(valid, c), xsimd::unaligned_mode{});
    }
    dd_u64 m01, e01, m23, e23;
    aos_split(b[0], b[1], m01, e01);
    aos_split(b[2], b[3], m23, e23);
    aos_split(m01, m23, mr, mi);
    aos_split(e01, e23, er, ei);
}

// Writes the first `valid` of kDdW complex long doubles only. A full batch keeps the plain
// store: a ymm vpmaskmovq store is 18 or 19 uops on Zen+ to Zen 4 (uops.info), 3 on Intel.
ADM_ALWAYS_INLINE void ld_fields_store(std::complex<long double>* p, std::size_t valid,
                                       dd_u64 mr, dd_u64 er, dd_u64 mi, dd_u64 ei) {
    auto* w = reinterpret_cast<std::uint64_t*>(p);
    const dd_u64 mlo = xsimd::zip_lo(mr, mi), mhi = xsimd::zip_hi(mr, mi);
    const dd_u64 elo = xsimd::zip_lo(er, ei), ehi = xsimd::zip_hi(er, ei);
    const dd_u64 b[4] = {xsimd::zip_lo(mlo, elo), xsimd::zip_hi(mlo, elo), xsimd::zip_lo(mhi, ehi),
                         xsimd::zip_hi(mhi, ehi)};
    if (valid == kDdW) {
        for (std::size_t c = 0; c < 4; ++c) b[c].store_unaligned(w + c * kDdW);
    } else {
        for (std::size_t c = 0; c < 4; ++c)
            b[c].store(w + c * kDdW, ld_word_mask(valid, c), xsimd::unaligned_mode{});
    }
}

// hi + lo = v * 2^s, v = m * 2^(max(E, 1) - 16446). The two halves of m convert exactly through
// the 2^52 bit pattern. A lane under 2^-958 on the grid flushes to zero.
ADM_ALWAYS_INLINE void dd_from_fields(dd_u64 m, dd_u64 e, int s, dd_batch& hi, dd_batch& lo) {
    const dd_u64 two52_bits(0x4330000000000000);
    const dd_batch two52(0x1p52), shift(0x1.8p52);
    const dd_batch mh = xsimd::bitwise_cast<double>((m >> 12) | two52_bits) - two52;
    const dd_batch ml = xsimd::bitwise_cast<double>((m & dd_u64(0xFFF)) | two52_bits) - two52;
    const dd_i64 ex = xsimd::max(xsimd::bitwise_cast<std::int64_t>(e & dd_u64(0x7FFF)), dd_i64(1)) +
                      dd_i64(std::int64_t{s} - 16446 + 1023);
    const dd_batch unit = xsimd::bitwise_cast<double>(xsimd::max(ex, dd_i64(0)) << 52);
    const dd_batch a = mh * (unit * dd_batch(0x1p12)), b = ml * unit;
    const dd_batch h = (a + shift) - shift;
    const dd_batch sign = xsimd::bitwise_cast<double>((e & dd_u64(0x8000)) << 48);
    hi = h ^ sign;
    lo = ((a - h) + b) ^ sign;
}

// The x87 fields of (hi + lo) * (fh + fl) * 2^(q - s), rounded once to 64 bits. False when a lane
// leaves the normal x87 range; the caller then converts that batch one lane at a time.
ADM_ALWAYS_INLINE bool dd_to_fields(dd_batch hi, dd_batch lo, const dd_grid& g, dd_u64& m,
                                    dd_u64& e) {
    const dd_batch fh(g.fh), fl(g.fl), shift(0x1.8p52);
    const dd_batch sum = hi + lo, bv = sum - hi;
    const dd_batch err = (hi - (sum - bv)) + (lo - bv);
    const dd_batch p = sum * fh;
    const dd_batch pe = xsimd::fma(sum, fl, xsimd::fma(err, fh, xsimd::fms(sum, fh, p)));
    const dd_batch r = p + pe, re = pe - (r - p);
    const dd_u64 rb = xsimd::bitwise_cast<std::uint64_t>(r);
    const dd_u64 er = (rb >> 52) & dd_u64(0x7FF);
    const dd_u64 m53 = (rb & dd_u64(0xFFFFFFFFFFFFF)) | dd_u64(std::uint64_t{1} << 52);
    // -sign(r) * 2^(64 - e_r), e_r the exponent of r: (4158 - sign:e_r) mod 4096 is 2110 - e_r
    // with the sign bit of r inverted. The fnma then puts re * sign(r), the residual of the
    // magnitude, in units of half an x87 ulp of r. Exact for er >= 64; below that the lane
    // flushes to zero.
    const dd_batch unit = xsimd::bitwise_cast<double>((dd_u64(4158) - (rb >> 52)) << 52);
    const dd_i64 shift_bits = xsimd::bitwise_cast<std::int64_t>(shift);
    const dd_i64 d64 = xsimd::bitwise_cast<std::int64_t>(xsimd::fnma(re, unit, shift)) - shift_bits;
    const dd_i64 d63 =
        xsimd::bitwise_cast<std::int64_t>(xsimd::fnma(re, unit * dd_batch(0.5), shift)) -
        shift_bits;
    // r a power of two and re negative: the value sits one binade lower, at twice the resolution.
    const auto borrow = xsimd::batch_bool_cast<std::uint64_t>(d64 < dd_i64(0)) &&
                        (m53 == dd_u64(std::uint64_t{1} << 52));
    const dd_u64 mant =
        xsimd::select(borrow, xsimd::bitwise_cast<std::uint64_t>(d64),
                      (m53 << 11) + xsimd::bitwise_cast<std::uint64_t>(d63));
    const dd_i64 ex =
        xsimd::bitwise_cast<std::int64_t>(er) + dd_i64(g.out_bias) -
        xsimd::select(xsimd::batch_bool_cast<std::int64_t>(borrow), dd_i64(1), dd_i64(0));
    const auto zero = er < dd_u64(64);
    m = xsimd::select(zero, dd_u64(0), mant);
    e = xsimd::select(zero, dd_u64(0), xsimd::bitwise_cast<std::uint64_t>(ex)) | ((rb >> 63) << 15);
    const auto bad = (ex < dd_i64(1)) || (ex > dd_i64(32766)) ||
                     xsimd::batch_bool_cast<std::int64_t>(er == dd_u64(0x7FF));
    return xsimd::none(bad && !xsimd::batch_bool_cast<std::int64_t>(zero));
}

// One panel element from the first `valid` of kDdW complex long doubles, the other lanes zero.
// The inverse swaps re and im on the way in and out, so the engine only runs forward.
template<bool forward>
ADM_ALWAYS_INLINE void dd_load_ld(const std::complex<long double>* p, std::size_t valid, int s,
                                  double* dst) {
    dd_u64 mr, er, mi, ei;
    ld_fields_load(p, valid, mr, er, mi, ei);
    if constexpr (!forward) {
        std::swap(mr, mi);
        std::swap(er, ei);
    }
    gdd re, im;
    dd_from_fields(mr, er, s, re.hi, re.lo);
    dd_from_fields(mi, ei, s, im.hi, im.lo);
    dd_store(dst, re, im);
}

// The panel element src to the first `valid` of kDdW complex long doubles at p.
template<bool forward>
ADM_ALWAYS_INLINE void dd_store_ld(const double* src, const dd_grid& g,
                                   std::complex<long double>* p, std::size_t valid) {
    gdd re, im;
    dd_load(src, re, im);
    if constexpr (!forward) std::swap(re, im);
    dd_u64 mr, er, mi, ei;
    const bool fast = dd_to_fields(re.hi, re.lo, g, mr, er);
    if (dd_to_fields(im.hi, im.lo, g, mi, ei) && fast) {
        ld_fields_store(p, valid, mr, er, mi, ei);
        return;
    }
    // One rounding of v = (h + l) * (fh + fl) * 2^e, v to about 2^-104 in double-double: to 64
    // bits for a normal result, to the subnormal grid 2^-16445 otherwise. There the residual t
    // of the 64-bit sum decides a tie.
    const int e = g.out_bias - 16383 + 1023;
    const auto slow = [&g, e](double h, double l) -> long double {
        // A comparison, not isfinite: clang rejects isfinite where -ffinite-math-only parses this.
        if (!(std::fabs(g.fct) <= std::numeric_limits<long double>::max()))
            return (static_cast<long double>(h) + static_cast<long double>(l)) * g.fct;
        const ct_dd v = dd_two_sum(h, l) * ct_dd(g.fh, g.fl);
        const long double a = std::ldexp(static_cast<long double>(v.hi), e + 16445),
                          b = std::ldexp(static_cast<long double>(v.lo), e + 16445);
        const long double s = a + b;
        if (!(std::fabs(s) < 0x1p63L))
            return std::ldexp(static_cast<long double>(v.hi) + static_cast<long double>(v.lo), e);
        const long double t = (a - s) + b, i = std::nearbyint(s), f = s - i;
        const bool away = std::fabs(f) == 0.5L && t != 0 && std::signbit(t) == std::signbit(f);
        return std::ldexp(away ? i + 2 * f : i, -16445);
    };
    const std::size_t r = forward ? 0 : 2, i = forward ? 2 : 0;
    for (std::size_t l = 0; l < valid; ++l)
        p[l] = {slow(src[r * kDdW + l], src[(r + 1) * kDdW + l]),
                slow(src[i * kDdW + l], src[(i + 1) * kDdW + l])};
}

// Plan build work in route model units. The route model adds it under effort::fast. One unit
// is one floating-point operation: a radix-2 element of dd_lines::cost is 16 units and runs 16
// vector operations (per pair, 24 in the dd_cmul twiddle and 2 in each of four gdd sums). The
// build terms count the scalar operations of the formulas above at the same price. The FFT runs
// of a build are priced by the exec model.
// ct_dd_plain: two_sum 6; product 9 (two_prod 2, cross terms 3, sum 1, fast_two_sum 3); sum
// 20 (two two_sums, two sums, two fast_two_sums). A dd_roots read is one complex product of
// ct_dd_plain: four products and two sums.
// Ops. derived: the scalar operations of each ct_dd_plain formula, counted above.
inline constexpr std::size_t kDdTwoSumOps = 6;
inline constexpr std::size_t kDdPlainMulOps = 9;
inline constexpr std::size_t kDdRootReadOps = 4 * kDdPlainMulOps + 2 * 20;
// Root: one output of dd_fill_powers, one dd_const_cmul (40), and one dd_roots read for each
// kDdReSeed outputs.
// Model units. derived: one dd_const_cmul (40) and one root read for each kDdReSeed outputs.
inline constexpr std::size_t kDdRootUnits = 40 + kDdRootReadOps / kDdReSeed;

// The Bluestein tables of length m on pad P. Each chirp element: one dd_roots read and four
// grid puts of 5 (two products, a rounding, a difference, a sum). Each bmul element: two
// two_sums and two ct_dd_plain products.
[[nodiscard]] constexpr std::size_t dd_blue_table_units(std::size_t m, std::size_t P) {
    return m * (kDdRootReadOps + 4 * 5) + P * (2 * kDdTwoSumOps + 2 * kDdPlainMulOps);
}

// The longest non-smooth leaf that runs the direct sum. 107 loses on Icelake.
// Elements. measured: Rome, Icelake, 2026-12-22.
inline constexpr std::size_t kDdDirectMax = 103;

// Forward DFT of length n over the kDdW lanes of a panel, the DIF recursion of scalar_c2c at
// V = gdd. Every twiddle is lane-uniform. The output is digit-reversed: natural index k sits
// at element pos(k).
template<typename T>
class dd_lines {
public:
    explicit dd_lines(std::size_t n) : dd_lines(n, dd_roots(n), 1) {}

    // The roots of a line of n are w_n^j = w_N^(j * step) of a parent table w of N = n * step:
    // the four-step lines read the table of the whole transform and fold no anchors of their own.
    dd_lines(std::size_t n, const dd_roots& w, std::size_t step) : n_(n) {
        static_assert(kDdStrictFp<T>, "the dd engine needs -fno-fast-math");
        std::size_t m = n_;
        while (m > 1) {
            const std::size_t p = pick_radix(m);
            if (p == 0) break;
            level_state ls{p, m, std::vector<dd_const>(m)};
            dd_fill_powers(m, 0, (n_ / m) * step, w,
                           [&ls](std::size_t j, dd_const c) { ls.tw[j] = c; });
            levels_.push_back(std::move(ls));
            m /= p;
        }
        leaf_ = m;
        if (leaf_ > kDdDirectMax) {
            blue_ = std::make_unique<blue_state>(leaf_);
        } else if (leaf_ > 1) {
            dft_tab_.resize(leaf_);
            dd_fill_powers(leaf_, 0, (n_ / leaf_) * step, w, [this](std::size_t j, dd_const c) {
                dft_tab_[j] = dd_conj(c);
            });
        }
        build_perm();
    }

    [[nodiscard]] std::size_t size() const { return n_; }
    [[nodiscard]] std::size_t pos(std::size_t k) const { return pos_of_[k]; }
    [[nodiscard]] std::size_t work_doubles() const { return blue_ ? 2 * blue_->pad * kDdElem : 0; }

    // Vector operations of one panel run, the split cost of the four-step driver, in units
    // of 1 / 16 operation. The radix weights are 16 * log2(p), so the model ranks the split
    // candidates on integers and runs no floating point.
    static constexpr std::size_t radix_log2_w(std::size_t p) {
        switch (p) {
        case 2: return 16;
        case 3: return 25;
        case 4: return 32;
        case 5: return 37;
        case 7: return 45;
        case 8: return 48;
        default: return 0;
        }
    }

    // 16 * log2(v) for a 7-smooth v, from the same radix weights.
    static constexpr std::size_t log2_w(std::size_t v) {
        std::size_t w = 0;
        for (const std::size_t p : {8u, 4u, 2u, 3u, 5u, 7u})
            while (v % p == 0) {
                v /= p;
                w += radix_log2_w(p);
            }
        return w;
    }

    [[nodiscard]] static std::size_t cost(std::size_t n) {
        std::size_t c = 0;
        std::size_t m = n;
        for (std::size_t p; m > 1 && (p = pick_radix(m)) != 0; m /= p)
            c += n * radix_log2_w(p);
        if (m > kDdDirectMax) {
            const std::size_t pad = bluestein_pad_7smooth(m);
            c += (n / m) * (2 * pad * log2_w(pad) + 96 * pad);
        } else if (m > 1) {
            c += n * m * 8;
        }
        return c;
    }

    // Build work of a line in model units: the root tables of the levels and of the leaf. A
    // Bluestein leaf builds its pad tables and inner line instead, and runs that line once.
    [[nodiscard]] static std::size_t build_cost(std::size_t n) {
        std::size_t c = 0;
        std::size_t m = n;
        for (std::size_t p; m > 1 && (p = pick_radix(m)) != 0; m /= p)
            c += kDdRootUnits * m;
        if (m > kDdDirectMax) {
            const std::size_t pad = bluestein_pad_7smooth(m);
            return c + build_cost(pad) + dd_blue_table_units(m, pad) + cost(pad);
        }
        return m > 1 ? c + kDdRootUnits * m : c;
    }

    void run(double* x, double* work) const {
        if (levels_.empty()) leaf(x, work);
        else dft(x, 0, 0, work);
    }

private:
    void leaf(double* x, double* work) const {
        if (blue_) blue_->run(x, work);
        else if (leaf_ > 1) direct(x);
    }

    template<std::size_t P>
    void combine(double* x, std::size_t off, std::size_t level) const {
        const level_state& lv = levels_[level];
        const std::size_t u = lv.m / P;
        const dd_const* tw = lv.tw.data();
        double* base = x + off * kDdElem;
        for (std::size_t q = 0; q < u; ++q) {
            gdd ar[P], ai[P];
            for (std::size_t i = 0; i < P; ++i) dd_load(base + (q + i * u) * kDdElem, ar[i], ai[i]);
            sub_dft<ct_dd, P>(ar, ai, [&](auto sc, gdd yr, gdd yi) {
                if constexpr (sc != 0) dd_twiddle(tw[q * sc], yr, yi);
                dd_store(base + (q + sc * u) * kDdElem, yr, yi);
            });
        }
    }

    using radix_set = std::integer_sequence<std::size_t, 2, 3, 4, 5, 7, 8>;

    struct combine_invoke_t {
        template<std::size_t P>
        void operator()(const dd_lines* self, double* x, std::size_t off, std::size_t level) const {
            self->template combine<P>(x, off, level);
        }
    };

    void dft(double* x, std::size_t off, std::size_t level, double* work) const {
        const level_state& lv = levels_[level];
        poet::dispatch(poet::throw_on_no_match, combine_invoke_t{},
                       poet::dispatch_param<radix_set>{lv.p}, this, x, off, level);
        const std::size_t u = lv.m / lv.p;
        if (u == 1) return;
        for (std::size_t s = 0; s < lv.p; ++s) {
            if (level + 1 == levels_.size()) leaf(x + (off + s * u) * kDdElem, work);
            else dft(x, off + s * u, level + 1, work);
        }
    }

    // Singleton's symmetric DFT of a prime leaf, as radix_sym_dft with runtime constants.
    void direct(double* x) const {
        const std::size_t P = leaf_, H = (P - 1) / 2;
        gdd ar[kDdDirectMax / 2 + 1], ai[kDdDirectMax / 2 + 1];
        gdd dr[kDdDirectMax / 2 + 1], di[kDdDirectMax / 2 + 1];
        gdd x0r, x0i;
        dd_load(x, x0r, x0i);
        gdd sr = x0r, si = x0i;
        for (std::size_t m = 1; m <= H; ++m) {
            gdd pr, pi, qr, qi;
            dd_load(x + m * kDdElem, pr, pi);
            dd_load(x + (P - m) * kDdElem, qr, qi);
            ar[m] = pr + qr;
            ai[m] = pi + qi;
            dr[m] = pr - qr;
            di[m] = pi - qi;
            sr = sr + ar[m];
            si = si + ai[m];
        }
        dd_store(x, sr, si);
        for (std::size_t k = 1; k <= H; ++k) {
            gdd pr = x0r, pi = x0i, qr(ct_dd(0)), qi(ct_dd(0));
            for (std::size_t m = 1; m <= H; ++m) {
                const dd_const& w = dft_tab_[(m * k) % P];
                const gdd c{dd_batch(w.rh), dd_batch(w.rl)}, s{dd_batch(w.ih), dd_batch(w.il)};
                pr = c * ar[m] + pr;
                pi = c * ai[m] + pi;
                qr = s * di[m] + qr;
                qi = s * dr[m] + qi;
            }
            dd_store(x + k * kDdElem, pr + qr, pi - qi);
            dd_store(x + (P - k) * kDdElem, pr - qr, pi + qi);
        }
    }

    // j counts in mixed radix with no division: the leaf digit (radix leaf_) is the least
    // significant, then the level digits from the last level to the first (radix p). natural
    // adds each digit times its weight: p_0 ... p_(l-1) at level l, all the p at the leaf.
    // Each level divides m by p >= 2, so a 64-bit n has at most 63 levels and one leaf digit.
    void build_perm() {
        pos_of_.resize(n_);
        const std::size_t nd = levels_.size() + 1;
        std::size_t digit[64] = {}, radix[64], weight[64];
        std::size_t w = 1;
        for (std::size_t l = 0; l + 1 < nd; ++l) {
            radix[l] = levels_[l].p;
            weight[l] = w;
            w *= levels_[l].p;
        }
        radix[nd - 1] = leaf_;
        weight[nd - 1] = w;
        for (std::size_t j = 0, natural = 0; j < n_; ++j) {
            pos_of_[natural] = j;
            for (std::size_t d = nd; d-- > 0;) {
                natural += weight[d];
                if (++digit[d] < radix[d])
                    break;
                natural -= weight[d] * radix[d];
                digit[d] = 0;
            }
        }
    }

    // Bluestein's chirp-z leaf. The inverse transform is swap(forward(swap)). Both runs stay on
    // the grid of the line, see dd_c2c::build_blue.
    struct blue_state {
        explicit blue_state(std::size_t len) : m(len), pad(bluestein_pad_7smooth(len)), inner(pad) {
            const dd_roots w(2 * m);
            chirp.resize(m);
            // ce steps through k * k mod 2m. The product overflows a 32-bit size_t. ce < 2m and
            // 2k + 1 < 2m, so one subtraction reduces the sum.
            for (std::size_t k = 0, ce = 0; k < m; ++k) {
                chirp[k] = w(ce);
                ce += 2 * k + 1;
                if (ce >= 2 * m) ce -= 2 * m;
            }
            // FFT(b), b the conjugate chirp wrapped around pad, by this engine on a grid that
            // holds |b| <= 1 grown by pad. |FFT(b)| <= 2m - 1 <= pad, so every product constant
            // bmul is at most 1.
            const int sb = 48 - bit_width(pad - 1);
            auto panel = make_aligned_buffer<double>(pad * kDdElem);
            const double sb_scale = std::ldexp(1.0, sb);
            const auto put = [sb_scale](double* p, double h, double l) {
                const double a = h * sb_scale, r = std::nearbyint(a);
                std::fill_n(p, kDdW, r);
                std::fill_n(p + kDdW, kDdW, (a - r) + l * sb_scale);
            };
            // The loop writes the elements [0, m) and [pad - m + 1, pad); zero the ones between.
            std::fill(panel.get() + m * kDdElem, panel.get() + (pad - m + 1) * kDdElem, 0.0);
            for (std::size_t k = 0; k < m; ++k)
                for (const std::size_t j : {k, k == 0 ? 0 : pad - k}) {
                    put(panel.get() + j * kDdElem, chirp[k].rh, chirp[k].rl);
                    put(panel.get() + j * kDdElem + 2 * kDdW, -chirp[k].ih, -chirp[k].il);
                }
            inner.run(panel.get(), nullptr);
            bmul.resize(pad);
            const ct_dd_plain scale = ct_dd_plain(std::ldexp(1.0, -sb)) / ct_dd_plain(pad);
            for (std::size_t k = 0; k < pad; ++k) {
                const double* e = panel.get() + inner.pos(k) * kDdElem;
                const ct_dd_plain re = dd_plain_two_sum(e[0], e[kDdW]) * scale;
                const ct_dd_plain im = dd_plain_two_sum(e[2 * kDdW], e[3 * kDdW]) * scale;
                bmul[k] = {re.hi, re.lo, im.hi, im.lo};
            }
        }

        void run(double* x, double* work) const {
            double* a = work;
            double* z = work + pad * kDdElem;
            for (std::size_t j = 0; j < m; ++j) {
                gdd re, im;
                dd_load(x + j * kDdElem, re, im);
                dd_twiddle(chirp[j], re, im);
                dd_store(a + j * kDdElem, re, im);
            }
            std::fill(a + m * kDdElem, a + pad * kDdElem, 0.0);
            inner.run(a, nullptr);
            for (std::size_t j = 0; j < pad; ++j) {
                gdd re, im;
                dd_load(a + inner.pos(j) * kDdElem, re, im);
                dd_twiddle(bmul[j], re, im);
                dd_store(z + j * kDdElem, im, re);
            }
            inner.run(z, nullptr);
            for (std::size_t j = 0; j < m; ++j) {
                gdd re, im;
                dd_load(z + inner.pos(j) * kDdElem, im, re);
                dd_twiddle(chirp[j], re, im);
                dd_store(x + j * kDdElem, re, im);
            }
        }

        std::size_t m, pad;
        dd_lines inner;
        std::vector<dd_const> chirp, bmul;
    };

    struct level_state {
        std::size_t p, m;
        std::vector<dd_const> tw;
    };

    std::size_t n_, leaf_ = 1;
    std::vector<level_state> levels_;
    std::vector<std::size_t> pos_of_;
    std::vector<dd_const> dft_tab_;
    std::unique_ptr<blue_state> blue_;
};

// Four-step over panels: n = n1 * n2, input j1 * n2 + j2, output k1 + n1 * k2. Pass A runs
// n1-point columns over kDdW lanes j2, twists by w_n^(k1 j2) and transposes kDdW x kDdW blocks
// into panels of kDdW rows k1. Pass B runs each n2-point panel in place. The caller moves the
// data: src(j, lanes, dst) writes the panel element of inputs j .. j + lanes - 1 with the other
// lanes zero, and sink(k, lanes, src) takes the panel element of outputs k .. k + lanes - 1.
template<typename T>
class dd_four_step {
public:
    struct split_t {
        std::size_t n1;
        std::size_t cost;
    };

    // One root table of n serves the twist table and both line engines. mul maps the
    // exponents of an engine of length n onto a parent table of n * mul roots: the engine
    // of length n / mul of a real plan reads w_n^e as w_(n * mul)^(e * mul).
    dd_four_step(std::size_t n, std::size_t n1, const dd_roots& root, std::size_t mul = 1)
        : n_(n), n1_(n1), n2_(n / n1_), nb1_((n1_ + kDdW - 1) / kDdW),
          nb2_((n2_ + kDdW - 1) / kDdW), a_(n1_, root, n2_ * mul), b_(n2_, root, n1_ * mul) {
        tw_ = make_aligned_buffer<double>(nb2_ * n1_ * kDdElem);
        for (std::size_t jb = 0; jb < nb2_; ++jb) {
            double* const t0 = tw_.get() + jb * n1_ * kDdElem;
            // A lane past n2_ pads the batch with the identity twiddle.
            dd_fill_powers(
                kDdW, n1_, root, [](std::size_t) { return std::size_t{0}; },
                [jb, mul, this](std::size_t l) {
                    const std::size_t j2 = jb * kDdW + l;
                    return (j2 < n2_ ? j2 : 0) * mul;
                },
                [t0](std::size_t l, std::size_t k1, dd_const w) {
                    double* const t = t0 + l;
                    t[k1 * kDdElem] = w.rh;
                    t[k1 * kDdElem + kDdW] = w.rl;
                    t[k1 * kDdElem + 2 * kDdW] = w.ih;
                    t[k1 * kDdElem + 3 * kDdW] = w.il;
                });
        }
    }

    // Panel lines above this length leave L2: 4096 * kDdElem doubles is 1 MiB at kDdW = 8.
    // Elements. derived: 4096 * kDdElem doubles is 1 MiB at kDdW 8.
    static constexpr std::size_t kLineCap = 4096;

    // blocked: n1 and n2 are multiples of kDdW, so the lanes of every element are one aligned
    // block of kDdW consecutive indices.
    static split_t split(std::size_t n, bool blocked) {
        split_t best{0, 0};
        bool best_over = true;
        for (std::size_t d = 1; d * d <= n; ++d) {
            if (n % d != 0 || (blocked && (d % kDdW != 0 || n / d % kDdW != 0))) continue;
            // One cost per line length serves both orders of the pair.
            const std::size_t e = n / d, cd = dd_lines<T>::cost(d), ce = dd_lines<T>::cost(e);
            for (const bool swap : {false, true}) {
                const std::size_t n1 = swap ? e : d, n2 = swap ? d : e;
                const bool over = std::max(n1, n2) > kLineCap;
                const std::size_t c = ((n2 + kDdW - 1) / kDdW) * (swap ? ce : cd) +
                                      ((n1 + kDdW - 1) / kDdW) * (swap ? cd : ce);
                if (best.n1 == 0 ? true
                    : over != best_over ? !over
                    : c != best.cost    ? c < best.cost
                                        : std::max(n1, n2) < std::max(best.n1, n / best.n1)) {
                    best = {n1, c};
                    best_over = over;
                }
            }
        }
        return best;
    }

    // Build work of the four-step of n at split n1 in model units: the twist table and the two
    // line engines.
    static std::size_t build_cost(std::size_t n, std::size_t n1) {
        return kDdRootUnits * n + dd_lines<T>::build_cost(n1) + dd_lines<T>::build_cost(n / n1);
    }

    template<typename Src, typename Sink>
    void run(const Src& src, const Sink& sink, thread_pool* pool) const {
        if (n1_ >= kDdW && n2_ >= kDdW) {
            run_panels(src, sink, pool);
            return;
        }
        // A side of fewer than kDdW lanes would pass the caller one partial batch per element.
        // The staging buffer holds all n elements in blocks of kDdW consecutive indices, and
        // the caller moves full blocks. That side has one block of panels, so it runs serially
        // either way.
        const std::size_t nb = (n_ + kDdW - 1) / kDdW;
        soa_scratch<double, 1> st_sc(nb * kDdElem);
        double* st = st_sc.buf(0);
        // The caller converts whole batches: lanes past n must hold zero, not stack garbage that
        // sends the batch down the per-lane path.
        std::fill_n(st + (nb - 1) * kDdElem, kDdElem, 0.0);
        const auto at =[st](std::size_t e, std::size_t c) -> double& {
            return st[e / kDdW * kDdElem + c * kDdW + e % kDdW];
        };
        const auto blocks = [&](const auto& f) {
            for (std::size_t b = 0; b < nb; ++b)
                f(b * kDdW, std::min(kDdW, n_ - b * kDdW), st + b * kDdElem);
        };
        if (n2_ < kDdW) blocks(src);
        run_panels(
            [&](std::size_t j, std::size_t lanes, double* dst) {
                if (n2_ >= kDdW) {
                    src(j, lanes, dst);
                    return;
                }
                for (std::size_t c = 0; c < 4; ++c)
                    for (std::size_t l = 0; l < kDdW; ++l)
                        dst[c * kDdW + l] = l < lanes ? at(j + l, c) : 0.0;
            },
            [&](std::size_t k, std::size_t lanes, double* p) {
                if (n1_ >= kDdW) {
                    sink(k, lanes, p);
                    return;
                }
                for (std::size_t c = 0; c < 4; ++c)
                    for (std::size_t l = 0; l < lanes; ++l) at(k + l, c) = p[c * kDdW + l];
            },
            pool);
        if (n1_ < kDdW) blocks(sink);
    }

private:
    template<typename Src, typename Sink>
    void run_panels(const Src& src, const Sink& sink, thread_pool* pool) const {
        soa_scratch<double, 1> at_sc(nb1_ * n2_ * kDdElem);
        double* at = at_sc.buf(0);
        parallel_for(pool, nb2_, n_, [&](std::size_t begin, std::size_t end, std::size_t) {
            soa_scratch<double, 1> sc(n1_ * kDdElem + a_.work_doubles());
            for (std::size_t jb = begin; jb < end; ++jb) pass_a(src, at, jb, sc.buf(0));
        });
        parallel_for(pool, nb1_, n_, [&](std::size_t begin, std::size_t end, std::size_t) {
            soa_scratch<double, 1> sc(b_.work_doubles());
            for (std::size_t kb = begin; kb < end; ++kb) pass_b(sink, at, kb, sc.buf(0));
        });
    }

    template<typename Src>
    void pass_a(const Src& src, double* at, std::size_t jb, double* buf) const {
        const std::size_t j0 = jb * kDdW, lanes = std::min(kDdW, n2_ - j0);
        for (std::size_t j1 = 0; j1 < n1_; ++j1) src(j1 * n2_ + j0, lanes, buf + j1 * kDdElem);
        a_.run(buf, buf + n1_ * kDdElem);
        const double* tw = tw_.get() + jb * n1_ * kDdElem;
        alignas(dd_batch::arch_type::alignment()) double blk[kDdW * kDdElem];
        for (std::size_t kb = 0; kb < nb1_; ++kb) {
            for (std::size_t r = 0; r < kDdW; ++r) {
                const std::size_t k1 = kb * kDdW + r;
                gdd re{dd_batch(0.0), dd_batch(0.0)}, im = re;
                if (k1 < n1_) {
                    gdd wr, wi;
                    dd_load(buf + a_.pos(k1) * kDdElem, re, im);
                    dd_load(tw + k1 * kDdElem, wr, wi);
                    dd_cmul(wr, wi, re, im);
                }
                dd_store(blk + r * kDdElem, re, im);
            }
            double* dst = at + (kb * n2_ + j0) * kDdElem;
            for (std::size_t c = 0; c < 4; ++c) {
                dd_batch m[kDdW];
                for (std::size_t r = 0; r < kDdW; ++r)
                    m[r] = dd_batch::load_aligned(blk + r * kDdElem + c * kDdW);
                xsimd::transpose(m, m + kDdW);
                for (std::size_t l = 0; l < lanes; ++l)
                    m[l].store_aligned(dst + l * kDdElem + c * kDdW);
            }
        }
    }

    template<typename Sink>
    void pass_b(const Sink& sink, double* at, std::size_t kb, double* work) const {
        const std::size_t k0 = kb * kDdW, lanes = std::min(kDdW, n1_ - k0);
        double* panel = at + kb * n2_ * kDdElem;
        b_.run(panel, work);
        for (std::size_t k2 = 0; k2 < n2_; ++k2)
            sink(k0 + n1_ * k2, lanes, panel + b_.pos(k2) * kDdElem);
    }

    std::size_t n_, n1_, n2_, nb1_, nb2_;
    dd_lines<T> a_, b_;
    aligned_buffer<double> tw_;
};

// Multiplies a panel element by the lane-varying constants of one table element.
ADM_ALWAYS_INLINE void dd_cmul_table(const double* w, double* x) {
    gdd wr, wi, re, im;
    dd_load(w, wr, wi);
    dd_load(x, re, im);
    dd_cmul(wr, wi, re, im);
    dd_store(x, re, im);
}

// The longest transform the x87 engine runs. Up to it one straight-line x87 codelet is faster
// than the dd engine: the panels fill few lanes, and the conversions and transposes cost more
// than the transform. The codelet keeps the norm-wise error within a few eps, but it does not
// round each output once as the dd engine does.
// Elements. measured: Rome, Icelake, 2026-12-22.
inline constexpr std::size_t kX87MaxLen = 17;

// Selects the dd engine at every length.
struct dd_engine_tag {};

// Rader runs a prime n when the direct four-step of n - 1 is blocked. Its engine then gives the
// callbacks of dd_rader aligned blocks of kDdW consecutive indices, which the kernel table and
// the staging buffer need. A 7-smooth n - 1 makes route run split(n - 1, false), the split read
// here. The route is Bluestein's at length n - 1 < pad / 2: two blocked runs and one table
// product per element.
template<typename T>
[[nodiscard]] bool dd_rader_fits(std::size_t n) {
    const std::size_t m = n - 1;
    if (!is_smooth<7>(m))
        return false;
    const std::size_t n1 = dd_four_step<T>::split(m, false).n1;
    return n1 % kDdW == 0 && m / n1 % kDdW == 0;
}

template<typename T>
class dd_rader;

// 1-D long double c2c. The four-step runs n directly, or, when its cost model prices that higher,
// runs Bluestein's chirp-z over a blocked four-step of length pad >= 2n - 1: a prime n gives
// the direct four-step one lane of kDdW. The interface is scalar_c2c's.
template<typename T>
class dd_c2c {
public:
    // Up to kX87MaxLen the x87 engine runs the transform, so the dd engine is not built.
    // price_build: the route choice adds the plan build (see route).
    explicit dd_c2c(std::size_t n, std::size_t = 1, bool price_build = false) : n_(n), pad_(0) {
        if (n_ <= kX87MaxLen) x87_ = std::make_unique<scalar_c2c<T>>(n_);
        else build_dd(price_build);
    }

    // dd_r2c pairs the bins of its half-length c2c on the dd grid, so that c2c always runs on
    // the dd engine.
    dd_c2c(std::size_t n, dd_engine_tag, bool price_build = false) : n_(n), pad_(0) {
        build_dd(price_build);
    }

    // The dd engine of length n over a parent root table of n * mul roots: w_n^e is
    // w_(n * mul)^(e * mul). The parent table serves the twist and the line engines. A
    // Bluestein build still folds its own chirp roots.
    dd_c2c(std::size_t n, const dd_roots& parent, std::size_t mul, bool price_build = false)
        : n_(n), pad_(0) {
        build_dd(price_build, &parent, mul);
    }

    [[nodiscard]] std::size_t size() const { return n_; }

    template<bool forward>
    void execute(std::complex<T>* x, T fct, std::size_t tid, thread_pool* pool = nullptr) const {
        static_assert(kDdStrictFp<T>, "the dd engine needs -fno-fast-math");
        if (x87_) {
            x87_->template execute<forward>(x, fct, tid);
            return;
        }
        // The default inverse scale is 1 / n rounded; the grid folds in 1 / n exactly instead,
        // as four_step_large does with its default scale.
        if (!forward && fct == default_transform_fct<T>(false, n_))
            execute_dd<forward>(x, T(1), n_, pool);
        else
            execute_dd<forward>(x, fct, 1, pool);
    }

    // The dd path at scale fct / div. ADM_NOINLINE keeps its 64-byte stack realignment and
    // register saves off the x87 branch of execute, which runs up to kX87MaxLen.
    template<bool forward>
    ADM_NOINLINE void execute_dd(std::complex<T>* x, T fct, std::size_t div,
                                 thread_pool* pool) const {
        if (rader_) {
            const unsigned emax = ld_max_exponent(x, n_);
            if (emax == kLdExpInfNan) ADM_UNLIKELY {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                std::fill_n(x, n_, std::complex<T>(nan, nan));
                return;
            }
            rader_->template execute<forward>(x, fct, div, pool);
            return;
        }
        const unsigned emax = ld_max_exponent(x, n_);
        if (emax == kLdExpInfNan) ADM_UNLIKELY {
            const T nan = std::numeric_limits<T>::quiet_NaN();
            std::fill_n(x, n_, std::complex<T>(nan, nan));
            return;
        }
        const dd_grid g(emax, n_, fct, 0, div);
        transform(
            [&](std::size_t j, std::size_t valid, double* dst) {
                dd_load_ld<forward>(x + j, valid, g.s, dst);
            },
            [&](std::size_t k, std::size_t valid, const double* src) {
                dd_store_ld<forward>(src, g, x + k, valid);
            },
            pool);
    }

    // The forward transform between caller boundaries on one grid: load(j, valid, dst) writes
    // the panel element of inputs j .. j + valid - 1 with the other lanes zero, and
    // store(k, valid, src) takes the panel element of outputs k .. k + valid - 1 on the same
    // grid.
    template<typename Load, typename Store>
    void transform(const Load& load, const Store& store, thread_pool* pool) const {
        if (pad_ == 0) {
            fs().run(load, store, pool);
            return;
        }
        // a = x * chirp, z = swap(FFT(a) * bmul), x = chirp * swap(FFT(z)): the second run is the
        // inverse transform, and bmul carries its 1 / pad.
        soa_scratch<double, 1> z_sc(pad_ * kDdElem / kDdW);
        double* z = z_sc.buf(0);
        fs().run(
            [&](std::size_t j, std::size_t, double* dst) {
                if (j >= n_) {
                    std::fill_n(dst, kDdElem, 0.0);
                    return;
                }
                load(j, std::min(kDdW, n_ - j), dst);
                dd_cmul_table(chirp_.get() + j / kDdW * kDdElem, dst);
            },
            [&](std::size_t k, std::size_t, double* src) {
                dd_cmul_table(bmul_.get() + k / kDdW * kDdElem, src);
                gdd re, im;
                dd_load(src, re, im);
                dd_store(z + k / kDdW * kDdElem, im, re);
            },
            pool);
        fs().run(
            [&](std::size_t j, std::size_t, double* dst) {
                std::copy_n(z + j / kDdW * kDdElem, kDdElem, dst);
            },
            [&](std::size_t k, std::size_t, double* src) {
                if (k >= n_) return;
                gdd re, im;
                dd_load(src, im, re);
                dd_store(src, re, im);
                dd_cmul_table(chirp_.get() + k / kDdW * kDdElem, src);
                store(k, std::min(kDdW, n_ - k), src);
            },
            pool);
    }

    // pad: the Bluestein length, the smallest blocked 7-smooth pad >= 2n - 1, or 0 when the
    // direct four-step costs less. n1: the split of the four-step that the route runs.
    struct route_t {
        std::size_t pad, n1;
    };

    // The build reuses the splits of the model. l2 is the L2 size in bytes; the tests pass it
    // to fix the route. price_build adds the plan build to each route, for effort::fast: a plan
    // that runs few times pays its build. Without it the model computes no build work.
    static route_t route(std::size_t n, std::size_t l2 = cpu_cache().l2,
                         bool price_build = false) {
        const auto dir = dd_four_step<T>::split(n, false);
        // A 7-smooth n runs the direct four-step and skips the Bluestein split search.
        if (n < 2 || is_smooth<7>(n))
            return {0, dir.n1};
        constexpr std::size_t blk = kDdW * kDdW;
        std::size_t pad = (2 * n - 1 + blk - 1) / blk * blk;
        while (!is_smooth<7>(pad / blk))
            pad += blk;
        const auto blue = dd_four_step<T>::split(pad, true);
        std::size_t cost = 2 * blue.cost + kBlueOps * (2 * n + pad) * 16 / kDdW +
                           spill(2 * n + 4 * pad, 4 * n + 9 * pad, l2);
        std::size_t dir_cost = dir.cost + spill(3 * n, 5 * n, l2);
        if (price_build) {
            // The Bluestein build runs FFT(b) once.
            cost +=
                dd_four_step<T>::build_cost(pad, blue.n1) + dd_blue_table_units(n, pad) + blue.cost;
            dir_cost += dd_four_step<T>::build_cost(n, dir.n1);
        }
        if (cost < dir_cost) return {pad, blue.n1};
        return {0, dir.n1};
    }

private:
    // Vector operations of the chirp and spectrum products per element, against the units of
    // dd_lines::cost.
    // Ops. measured: Rome, Icelake, 2026-12-22. 2 loses up to 45%, 4 up to 15%.
    static constexpr std::size_t kBlueOps = 3;

    // A route whose buffers exceed L2 streams each pass over them through L3. elems counts the
    // 32-byte buffer elements. Direct: x, the four-step transpose and twiddles. Bluestein: x,
    // chirp, bmul, z and the transpose and twiddles of pad. passes counts the element reads and
    // writes of one run. Each pass costs kSpillUnits, the L3 time of one element in model units.
    // The timings fit this all-or-nothing charge better than a charge on the part past L2.
    // Sapphire Rapids, 2 MiB L2: the fit at kDdW 8 gives 4 units, about 8 cycles for each
    // 64-byte line. The kDdW 4 timings agree for 5 to 8 units; 6 keeps a margin from 4.
    // shortcut: fitted on Sapphire Rapids, per-core L2 at any thread count; measure again on
    // other cores and for threaded plans.
    // Model units. measured: SPR, 2026-12-02. The 6 at kDdW 4 is a margin over a prediction of 5.1.
    static constexpr std::size_t kSpillUnits = kDdW == 8 ? 4 : 6;
    static std::size_t spill(std::size_t elems, std::size_t passes, std::size_t l2) {
        return elems * (kDdElem / kDdW * sizeof(double)) > l2 ? kSpillUnits * passes : 0;
    }

    // chirp_j = w_2n^(j^2) for j < n, and bmul = FFT(b) / pad for b the conjugate chirp wrapped
    // around pad. FFT(b) runs on the grid sb that holds |b| <= 1 grown by pad. |FFT(b)| <= 2n - 1
    // < pad, so every product constant is below 1. The inverse run stays on the input grid with
    // no shift: its outputs are the convolution of a with |b| = 1, at most n max |x|, the
    // growth the grid holds. A DIF stage value is an average of the outputs it feeds, and a
    // 7-smooth pad keeps every butterfly sum to at most 7 of them.
    void build_blue() {
        const std::size_t nb = (n_ + kDdW - 1) / kDdW, elems = pad_ * kDdElem / kDdW;
        chirp_ = make_aligned_buffer<double>(nb * kDdElem);
        std::fill_n(chirp_.get() + (nb - 1) * kDdElem, kDdElem, 0.0);
        // The loop writes the elements [0, n) and [pad - n + 1, pad); zero the blocks between.
        auto b = make_aligned_buffer<double>(elems);
        std::fill(b.get() + n_ / kDdW * kDdElem, b.get() + ((pad_ - n_) / kDdW + 1) * kDdElem, 0.0);
        const int sb = 48 - bit_width(pad_ - 1);
        const double sb_scale = std::ldexp(1.0, sb);
        const auto put = [sb_scale](double* p, double h, double l) {
            const double a = h * sb_scale, r = std::nearbyint(a);
            p[0] = r;
            p[kDdW] = (a - r) + l * sb_scale;
        };
        const dd_roots w(2 * n_);
        // e = j^2 mod 2n: e < 2n and 2j + 1 < 2n, so one subtraction reduces the sum.
        for (std::size_t j = 0, e = 0; j < n_; ++j) {
            const dd_const c = w(e);
            double* t = chirp_.get() + j / kDdW * kDdElem + j % kDdW;
            t[0] = c.rh;
            t[kDdW] = c.rl;
            t[2 * kDdW] = c.ih;
            t[3 * kDdW] = c.il;
            for (const std::size_t i : {j, j == 0 ? 0 : pad_ - j}) {
                double* p = b.get() + i / kDdW * kDdElem + i % kDdW;
                put(p, c.rh, c.rl);
                put(p + 2 * kDdW, -c.ih, -c.il);
            }
            e += 2 * j + 1;
            if (e >= 2 * n_) e -= 2 * n_;
        }
        bmul_ = make_aligned_buffer<double>(elems);
        fs().run(
            [&](std::size_t j, std::size_t, double* dst) {
                std::copy_n(b.get() + j / kDdW * kDdElem, kDdElem, dst);
            },
            [&](std::size_t k, std::size_t, double* src) {
                std::copy_n(src, kDdElem, bmul_.get() + k / kDdW * kDdElem);
            },
            nullptr);
        const ct_dd_plain scale = ct_dd_plain(std::ldexp(1.0, -sb)) / ct_dd_plain(pad_);
        for (std::size_t k = 0; k < pad_; ++k) {
            double* e = bmul_.get() + k / kDdW * kDdElem + k % kDdW;
            const ct_dd_plain re = dd_plain_two_sum(e[0], e[kDdW]) * scale;
            const ct_dd_plain im = dd_plain_two_sum(e[2 * kDdW], e[3 * kDdW]) * scale;
            e[0] = re.hi;
            e[kDdW] = re.lo;
            e[2 * kDdW] = im.hi;
            e[3 * kDdW] = im.lo;
        }
    }

    void build_dd(bool price_build, const dd_roots* parent = nullptr, std::size_t mul = 1) {
        if (parent == nullptr && ct_is_prime(n_) && dd_rader_fits<T>(n_)) {
            rader_ = std::make_unique<dd_rader<T>>(n_);
            return;
        }
        const route_t r = route(n_, cpu_cache().l2, price_build);
        pad_ = r.pad;
        if (pad_ != 0) {
            fs_.emplace(pad_, r.n1, dd_roots(pad_));
            build_blue();
        } else if (parent != nullptr) {
            fs_.emplace(n_, r.n1, *parent, mul);
        } else {
            fs_.emplace(n_, r.n1, dd_roots(n_));
        }
    }

    // Engaged exactly when x87_ is null; every caller runs after the x87_ test.
    const dd_four_step<T>& fs() const {
        if (!fs_) ADM_UNLIKELY throw internal_error("dd engine not built");
        return *fs_;
    }

    std::size_t n_, pad_;
    std::optional<dd_four_step<T>> fs_;
    aligned_buffer<double> chirp_, bmul_;
    std::unique_ptr<scalar_c2c<T>> x87_;
    std::unique_ptr<dd_rader<T>> rader_;
};

struct dd_rev_lane {
    static constexpr std::size_t get(std::size_t i, std::size_t n) { return n - 1 - i; }
};

ADM_ALWAYS_INLINE dd_batch dd_reverse(dd_batch v) {
    return xsimd::swizzle(
        v, xsimd::make_batch_constant<std::uint64_t, dd_rev_lane, dd_batch::arch_type>());
}

// Long double r2c and c2r with scalar_r2c_1d's interface. An even n runs the c2c of M = n / 2
// on z_j = x_2j + i x_2j+1 and pairs bin k with bin M - k on the grid:
// 2 X_k = Z_k + conj(Z_(M-k)) - i w_n^k (Z_k - conj(Z_(M-k))). The doubled bins keep the grid
// integer and leave one exponent lower. An odd n runs the c2c of n on x + 0i.
template<typename T>
class dd_r2c {
public:
    explicit dd_r2c(std::size_t n, std::size_t = 1, bool price_build = false)
        : n_(n), nh_(n / 2 + 1), m_(n % 2 == 0 ? n / 2 : n) {
        // Up to kX87MaxLen the x87 r2c runs the transform, so the dd engine is not built.
        if (n_ <= kX87MaxLen) {
            x87_ = std::make_unique<scalar_r2c_1d<T>>(n_);
            return;
        }
        if (n_ % 2 != 0) {
            eng_.emplace(m_, dd_engine_tag{}, price_build);
            return;
        }
        // One root table of n serves the post-twiddle and the inner engine of length n / 2,
        // which reads w_m^e as w_n^(2 e).
        const dd_roots w(n_);
        eng_.emplace(m_, w, 2, price_build);
        const std::size_t nb = m_ / kDdW + 1;
        tw_ = make_aligned_buffer<double>(nb * kDdElem);
        double* const t0 = tw_.get();
        dd_fill_powers(
            kDdW, nb, w, [](std::size_t l) { return l; },
            [](std::size_t) { return kDdW; }, [t0](std::size_t l, std::size_t q, dd_const c) {
                double* const t = t0 + l;
                t[q * kDdElem] = c.rh;
                t[q * kDdElem + kDdW] = c.rl;
                t[q * kDdElem + 2 * kDdW] = c.ih;
                t[q * kDdElem + 3 * kDdW] = c.il;
            });
    }

    [[nodiscard]] std::size_t real_size() const { return n_; }
    [[nodiscard]] std::size_t cplx_size() const { return nh_; }

    void forward(const T* in, std::complex<T>* out, std::size_t tid) const {
        if (x87_) {
            x87_->forward(in, out, tid);
            return;
        }
        forward_dd(in, out);
    }

    void inverse(std::complex<T>* spec, T* out, T extra_scale, std::size_t tid) const {
        if (x87_) {
            x87_->inverse(spec, out, extra_scale, tid);
            return;
        }
        inverse_dd(spec, out, extra_scale);
    }

private:
    // Out of line for the reason of dd_c2c::execute_dd.
    ADM_NOINLINE void forward_dd(const T* in, std::complex<T>* out) const {
        if (n_ % 2 != 0) {
            soa_scratch<T, 1> buf_sc(2 * n_);
            auto* buf = reinterpret_cast<std::complex<T>*>(buf_sc.buf(0));
            for (std::size_t i = 0; i < n_; ++i) buf[i] = {in[i], T(0)};
            eng().template execute_dd<true>(buf, T(1), 1, nullptr);
            std::copy_n(buf, nh_, out);
            return;
        }
        const auto* z = reinterpret_cast<const std::complex<T>*>(in);
        const unsigned emax = ld_max_exponent(z, m_);
        if (emax == kLdExpInfNan) ADM_UNLIKELY {
            const T nan = std::numeric_limits<T>::quiet_NaN();
            std::fill_n(out, nh_, std::complex<T>(nan, nan));
            return;
        }
        const dd_grid g(emax, n_, T(1), -1);
        // Four rows (re.hi, re.lo, im.hi, im.lo) of Z_0 .. Z_M, Z_M = Z_0, behind kDdW zeros so
        // that the reversed loads of the last block stay inside.
        const std::size_t stride = m_ + 2 * kDdW;
        soa_scratch<double, 1> zs_sc(4 * stride);
        double* zs = zs_sc.buf(0);
        eng().transform(
            [&](std::size_t j, std::size_t valid, double* dst) {
                dd_load_ld<true>(z + j, valid, g.s, dst);
            },
            [&](std::size_t k, std::size_t valid, const double* src) {
                const auto live = lane_prefix_mask<double>(valid);
                for (std::size_t c = 0; c < 4; ++c) {
                    const dd_batch v = dd_batch::load_aligned(src + c * kDdW);
                    double* d = zs + c * stride + kDdW + k;
                    if (valid == kDdW) v.store_unaligned(d);
                    else v.store(d, live, xsimd::unaligned_mode{});
                }
            },
            nullptr);
        for (std::size_t c = 0; c < 4; ++c) {
            double* row = zs + c * stride;
            row[kDdW + m_] = row[kDdW];
            std::fill_n(row, kDdW, 0.0);
            std::fill(row + kDdW + m_ + 1, row + stride, 0.0);
        }
        alignas(dd_batch::arch_type::alignment()) double blk[kDdElem];
        for (std::size_t k0 = 0; k0 < nh_; k0 += kDdW) {
            const auto row = [&](std::size_t c, std::size_t i) {
                return dd_batch::load_unaligned(zs + c * stride + i);
            };
            const std::size_t ia = kDdW + k0, ib = kDdW + m_ - k0 - (kDdW - 1);
            const gdd ar{row(0, ia), row(1, ia)}, ai{row(2, ia), row(3, ia)};
            const gdd br{dd_reverse(row(0, ib)), dd_reverse(row(1, ib))};
            const gdd bi{dd_reverse(row(2, ib)), dd_reverse(row(3, ib))};
            gdd wr, wi;
            dd_load(tw_.get() + k0 / kDdW * kDdElem, wr, wi);
            // -i (Z_k - conj(Z_(M-k))).
            gdd tr = ai + bi, ti = br - ar;
            dd_cmul(wr, wi, tr, ti);
            dd_store(blk, (ar + br) + tr, (ai - bi) + ti);
            dd_store_ld<true>(blk, g, out + k0, std::min(kDdW, nh_ - k0));
        }
    }

    ADM_NOINLINE void inverse_dd(std::complex<T>* spec, T* out, T extra_scale) const {
        if (n_ % 2 != 0) {
            soa_scratch<T, 1> buf_sc(2 * n_);
            auto* buf = reinterpret_cast<std::complex<T>*>(buf_sc.buf(0));
            for (std::size_t k = 0; k < nh_; ++k) buf[k] = spec[k];
            for (std::size_t k = nh_; k < n_; ++k) buf[k] = std::conj(spec[n_ - k]);
            eng().template execute_dd<false>(buf, extra_scale, n_, nullptr);
            for (std::size_t i = 0; i < n_; ++i) out[i] = buf[i].real();
            return;
        }
        auto* z = reinterpret_cast<std::complex<T>*>(out);
        // The imaginary parts of DC and Nyquist are ignored, matching c2r_even_recombine: the
        // exponent scan skips them, and their grid values are set to zero after the conversion.
        const std::complex<T> ends[2] = {{spec[0].real(), T(0)}, {spec[m_].real(), T(0)}};
        const unsigned emax = std::max(ld_max_exponent(spec + 1, m_ - 1), ld_max_exponent(ends, 2));
        if (emax == kLdExpInfNan) ADM_UNLIKELY {
            std::fill_n(out, n_, std::numeric_limits<T>::quiet_NaN());
            return;
        }
        const dd_grid g(emax, n_, extra_scale, -1, m_);
        // Four rows (re.hi, re.lo, im.hi, im.lo) of X_0 .. X_M on the grid, behind kDdW zeros
        // so that the reversed loads of the last block stay inside: each X_k converts once.
        const std::size_t xstride = nh_ + 2 * kDdW;
        soa_scratch<double, 1> xs_sc(4 * xstride);
        double* xs = xs_sc.buf(0);
        alignas(dd_batch::arch_type::alignment()) double blk[kDdElem];
        for (std::size_t k0 = 0; k0 < nh_; k0 += kDdW) {
            dd_load_ld<true>(spec + k0, std::min(kDdW, nh_ - k0), g.s, blk);
            for (std::size_t c = 0; c < 4; ++c)
                dd_batch::load_aligned(blk + c * kDdW)
                    .store_unaligned(xs + c * xstride + kDdW + k0);
        }
        for (std::size_t c = 0; c < 4; ++c) {
            double* row = xs + c * xstride;
            std::fill_n(row, kDdW, 0.0);
            std::fill(row + kDdW + nh_, row + xstride, 0.0);
            if (c >= 2) row[kDdW] = row[kDdW + m_] = 0.0;
        }
        // Four rows of 2 Z_k = E + i conj(w_n^k) O, E = X_k + conj(X_(M-k)) and
        // O = X_k - conj(X_(M-k)), for k < M. Lanes past M are never read.
        const std::size_t stride = m_ + kDdW;
        soa_scratch<double, 1> zs_sc(4 * stride);
        double* zs = zs_sc.buf(0);
        for (std::size_t k0 = 0; k0 < m_; k0 += kDdW) {
            const auto row = [&](std::size_t c, std::size_t i) {
                return dd_batch::load_unaligned(xs + c * xstride + i);
            };
            // X_(M-k0-l) to lane l: the run that ends at X_(M-k0), reversed.
            const std::size_t ia = kDdW + k0, ib = kDdW + m_ - k0 - (kDdW - 1);
            const gdd ar{row(0, ia), row(1, ia)}, ai{row(2, ia), row(3, ia)};
            const gdd br{dd_reverse(row(0, ib)), dd_reverse(row(1, ib))};
            const gdd bi{dd_reverse(row(2, ib)), dd_reverse(row(3, ib))};
            gdd wr, wi;
            dd_load(tw_.get() + k0 / kDdW * kDdElem, wr, wi);
            gdd tr = ar - br, ti = ai + bi;
            dd_cmul(wr, -wi, tr, ti);
            const gdd zr = (ar + br) - ti, zi = (ai - bi) + tr;
            const dd_batch rows[4] = {zr.hi, zr.lo, zi.hi, zi.lo};
            for (std::size_t c = 0; c < 4; ++c) rows[c].store_unaligned(zs + c * stride + k0);
        }
        // The inverse runs forward on swap(2 Z); dd_store_ld<false> swaps back.
        eng().transform(
            [&](std::size_t j, std::size_t valid, double* dst) {
                const auto live = lane_prefix_mask<double>(valid);
                for (std::size_t c = 0; c < 4; ++c)
                    dd_batch::load(zs + c * stride + j, live, xsimd::unaligned_mode{})
                        .store_aligned(dst + (c ^ 2) * kDdW);
            },
            [&](std::size_t k, std::size_t valid, const double* src) {
                dd_store_ld<false>(src, g, z + k, valid);
            },
            nullptr);
    }

    // Engaged exactly when x87_ is null; every caller runs after the x87_ test.
    const dd_c2c<T>& eng() const {
        if (!eng_) ADM_UNLIKELY throw internal_error("dd engine not built");
        return *eng_;
    }

    std::size_t n_, nh_, m_;
    std::optional<dd_c2c<T>> eng_;
    aligned_buffer<double> tw_;
    std::unique_ptr<scalar_r2c_1d<T>> x87_;
};

// The 1-D engine of the long double plans: the double-double engine where it is exact.
template<typename T>
using ld_c2c_t = std::conditional_t<kDdLongDouble, dd_c2c<T>, scalar_c2c<T>>;
template<typename T>
using ld_r2c_t = std::conditional_t<kDdLongDouble, dd_r2c<T>, scalar_r2c_1d<T>>;

// Rader's algorithm for prime N in the dd (double-double) engine.
// Replaces Bluestein when dd_rader_fits(N): the callbacks below then get aligned blocks of
// kDdW consecutive indices. Other splits give them partial blocks, and the result is wrong.
// The route runs on one dd grid: the load and the scatter are the only long double boundaries.
template<typename T>
class dd_rader {
public:
    explicit dd_rader(std::size_t p) : p_(p), L_(p - 1) {
        inner_.emplace(L_, dd_engine_tag{});
        build_perms();
        build_bhat();
    }

    [[nodiscard]] std::size_t size() const { return p_; }

    // The route at the scale fct / div: the scatter store folds the scale in without a rounded
    // long double factor. The grid carries the convolution, which holds at most p times the
    // largest input.
    template<bool forward>
    void execute(std::complex<T>* x, T fct, std::size_t div, thread_pool* pool) const {
        // The constructor engages inner_; the guard keeps the two accesses below checked.
        if (!inner_.has_value())
            return;
        const dd_grid g(ld_max_exponent(x, p_), p_, fct, 0, div);
        const std::size_t nb = (L_ + kDdW - 1) / kDdW;
        auto z_sc = make_aligned_buffer<double>(nb * kDdElem);
        double* z = z_sc.get();
        // The DC bin is the transform's bin 0 (the sum of the gathered inputs) plus x0.
        double bin0[4] = {};

        double x0r[2], x0i[2];
        grid_ld(x[0].real(), g.s, x0r);
        grid_ld(x[0].imag(), g.s, x0i);
        const gdd x0g_r{dd_batch(x0r[0]), dd_batch(x0r[1])};
        const gdd x0g_i{dd_batch(x0i[0]), dd_batch(x0i[1])};

        // Forward FFT of the permuted inputs; the sink multiplies by the kernel spectrum, whose
        // table carries the 1 / L of the convolution, and stages the products in z.
        const double* bhat = forward ? bhat_fwd_.get() : bhat_inv_.get();
        inner_->transform(
            [&](std::size_t j, std::size_t lanes, double* dst) {
                std::complex<T> w[kDdW];
                for (std::size_t l = 0; l < lanes; ++l)
                    w[l] = x[gpow_[j + l]];
                dd_load_ld<true>(w, lanes, g.s, dst);
            },
            [&](std::size_t k, std::size_t, double* src) {
                if (k == 0) {
                    bin0[0] = src[0];
                    bin0[1] = src[kDdW];
                    bin0[2] = src[2 * kDdW];
                    bin0[3] = src[3 * kDdW];
                }
                dd_cmul_table(bhat + k / kDdW * kDdElem, src);
                std::copy_n(src, kDdElem, z + k / kDdW * kDdElem);
            },
            pool);
        // The unscaled inverse of the products: the engine runs forward, and the swaps at the
        // two boundaries conjugate around it. The scatter adds x0 on the grid and stores.
        inner_->transform(
            [&](std::size_t j, std::size_t, double* dst) {
                std::copy_n(z + j / kDdW * kDdElem, kDdElem, dst);
                for (std::size_t l = 0; l < kDdW; ++l) {
                    std::swap(dst[l], dst[2 * kDdW + l]);
                    std::swap(dst[kDdW + l], dst[3 * kDdW + l]);
                }
            },
            [&](std::size_t k, std::size_t lanes, double* src) {
                gdd re, im;
                dd_load(src, re, im);
                std::swap(re, im);
                dd_store(src, re + x0g_r, im + x0g_i);
                std::complex<T> w[kDdW];
                dd_store_ld<true>(src, g, w, lanes);
                for (std::size_t l = 0; l < lanes; ++l)
                    x[ginvpow_[k + l]] = w[l];
            },
            pool);
        alignas(dd_batch::arch_type::alignment()) double sp[kDdElem] = {};
        sp[0] = bin0[0] + x0r[0];
        sp[kDdW] = bin0[1] + x0r[1];
        sp[2 * kDdW] = bin0[2] + x0i[0];
        sp[3 * kDdW] = bin0[3] + x0i[1];
        std::complex<T> dc[kDdW];
        dd_store_ld<true>(sp, g, dc, 1);
        x[0] = dc[0];
    }

private:
    // hi + lo = v exactly.
    static void split_ld(T v, double& h, double& l) {
        h = static_cast<double>(v);
        l = static_cast<double>(v - static_cast<T>(h));
    }

    // The grid pair of v: the hi half an integer number of grid units, the residual in lo, so
    // the plain pair adds of the engine stay exact. Exact as a whole.
    static void grid_ld(T v, int s, double out[2]) {
        double h, l;
        split_ld(v, h, l);
        const double a = std::ldexp(h, s), r = std::nearbyint(a);
        out[0] = r;
        out[1] = (a - r) + std::ldexp(l, s);
    }

    void build_perms() {
        const std::size_t g = ct_primitive_root(p_);
        gpow_.resize(L_);
        ginvpow_.resize(L_);
        powmod_table(g, p_, gpow_.data(), L_);
        for (std::size_t q = 0; q < L_; ++q)
            ginvpow_[q] = gpow_[q == 0 ? 0 : L_ - q];
    }

    // The kernel spectra on the build grid sb, then true values carrying the 1 / L of the
    // convolution: every product constant stays below 1, and the products of the route keep
    // the grid bound.
    void build_bhat() {
        const std::size_t nb = (L_ + kDdW - 1) / kDdW, elems = nb * kDdElem;
        bhat_fwd_ = make_aligned_buffer<double>(elems);
        bhat_inv_ = make_aligned_buffer<double>(elems);
        auto kern = make_aligned_buffer<double>(elems);
        auto conj = make_aligned_buffer<double>(elems);
        // The loop writes the elements [0, L); zero the lanes past L in the last block.
        std::fill_n(kern.get() + (nb - 1) * kDdElem, kDdElem, 0.0);
        std::fill_n(conj.get() + (nb - 1) * kDdElem, kDdElem, 0.0);
        const int sb = 48 - bit_width(L_ - 1);
        const double sb_scale = std::ldexp(1.0, sb);
        const auto put = [sb_scale](double* p, double h, double l) {
            const double v = h * sb_scale, r = std::nearbyint(v);
            p[0] = r;
            p[kDdW] = (v - r) + l * sb_scale;
        };
        const dd_roots w(p_);
        for (std::size_t j = 0; j < L_; ++j) {
            const dd_const c = w(ginvpow_[j]);
            double* fk = kern.get() + j / kDdW * kDdElem + j % kDdW;
            double* fj = conj.get() + j / kDdW * kDdElem + j % kDdW;
            put(fk, c.rh, c.rl);
            put(fk + 2 * kDdW, c.ih, c.il);
            put(fj, c.rh, c.rl);
            put(fj + 2 * kDdW, -c.ih, -c.il);
        }
        const auto fill = [&](const aligned_buffer<double>& src, aligned_buffer<double>& dst) {
            inner_->transform(
                [&](std::size_t j, std::size_t, double* p) {
                    std::copy_n(src.get() + j / kDdW * kDdElem, kDdElem, p);
                },
                [&](std::size_t k, std::size_t, double* p) {
                    std::copy_n(p, kDdElem, dst.get() + k / kDdW * kDdElem);
                },
                nullptr);
            const ct_dd_plain scale = ct_dd_plain(std::ldexp(1.0, -sb)) / ct_dd_plain(L_);
            for (std::size_t k = 0; k < L_; ++k) {
                double* e = dst.get() + k / kDdW * kDdElem + k % kDdW;
                const ct_dd_plain re = dd_plain_two_sum(e[0], e[kDdW]) * scale;
                const ct_dd_plain im = dd_plain_two_sum(e[2 * kDdW], e[3 * kDdW]) * scale;
                e[0] = re.hi;
                e[kDdW] = re.lo;
                e[2 * kDdW] = im.hi;
                e[3 * kDdW] = im.lo;
            }
        };
        fill(kern, bhat_fwd_);
        fill(conj, bhat_inv_);
    }

    std::size_t p_, L_;
    std::vector<std::size_t> gpow_, ginvpow_;
    aligned_buffer<double> bhat_fwd_, bhat_inv_;
    std::optional<dd_c2c<T>> inner_;
};
}
}

#include "undef_macros.hpp"
