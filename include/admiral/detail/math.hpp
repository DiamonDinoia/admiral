#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include <admiral/detail/codelet_max.hpp>
#include "build_id.hpp"
#include "cxx_compat.hpp"

namespace admiral {
namespace detail {

// N > 0 has no prime factor above Max, 7 or 11. Every power of two passes.
// The route model runs this on every pad candidate.
template<unsigned Max>
[[nodiscard]] constexpr bool is_smooth(std::size_t N) {
    static_assert(Max == 7 || Max == 11, "is_smooth: Max is 7 or 11");
    if (N == 0) return false;
    // Literal divisors: gcc turns each into a multiply; a loop variable divisor costs a div.
    while (N % 2 == 0) N /= 2;
    while (N % 3 == 0) N /= 3;
    while (N % 5 == 0) N /= 5;
    while (N % 7 == 0) N /= 7;
    if constexpr (Max == 11)
        while (N % 11 == 0)
            N /= 11;
    return N == 1;
}

[[nodiscard]] constexpr bool is_11_smooth(std::size_t N) {
    return is_smooth<11>(N);
}

// The radix the scalar and double-double engines peel from m, or 0 when none divides m.
[[nodiscard]] inline std::size_t pick_radix(std::size_t m) {
    for (const std::size_t p : {8u, 3u, 5u, 7u, 4u, 2u})
        if (m % p == 0)
            return p;
    return 0;
}

// Smallest 7-smooth length >= 2n - 1: the Bluestein pad of the scalar and double-double engines.
[[nodiscard]] inline std::size_t bluestein_pad_7smooth(std::size_t n) {
    std::size_t pad = 2 * n - 1;
    while (!is_smooth<7>(pad))
        ++pad;
    return pad;
}

[[nodiscard]] inline std::optional<std::size_t> extent_product(
    span<const std::size_t> shape) noexcept {
    std::size_t total = 1;
    for (const std::size_t e : shape) {
        if (e == 0 || total > std::numeric_limits<std::size_t>::max() / e) return std::nullopt;
        total *= e;
    }
    return total;
}

template<typename T>
void scale_inplace(std::complex<T>* p, std::size_t n, T s) noexcept {
    for (std::size_t i = 0; i < n; ++i) p[i] *= s;
}

// 1/n, correctly rounded. Adjacent f32 divides SLP-vectorize into a packed divide that
// -ffast-math turns into a reciprocal estimate (1/16 -> 0.0624999963); a double divide is exact.
template<typename T>
[[nodiscard]] constexpr T inv_extent(std::size_t n) {
    if constexpr (std::numeric_limits<T>::digits > std::numeric_limits<double>::digits)
        return T(1) / static_cast<T>(n);
    else
        return static_cast<T>(1.0 / static_cast<double>(n));
}

// The scale that the fused kernels apply at no cost: identity forward, 1/total inverse.
// Row/col and predicate split forms are different quantities and keep their local spellings.
template<typename T>
[[nodiscard]] constexpr T default_transform_fct(bool is_forward, std::size_t total) {
    return is_forward ? T(1) : inv_extent<T>(total);
}

// The planner asks this many times per plan; a table replaces the scan of the catalog list.
inline constexpr auto kCodeletCatalogMask = [] {
    std::array<bool, CODELET_CATALOG_MAX + 1> m{};
    for (const std::size_t n : CODELET_CATALOG_SIZES) m.at(n) = true;
    return m;
}();

[[nodiscard]] constexpr bool is_codelet_catalog(std::size_t N) {
    return N <= CODELET_CATALOG_MAX && kCodeletCatalogMask[N];
}

// A batch takes the codelet when the length is in the catalog, because the batch vectorizes
// across rows. A single transform follows the route. Every batch site asks this predicate.
[[nodiscard]] constexpr bool batch_takes_codelet(std::size_t N) {
    return is_codelet_catalog(N);
}

template<std::size_t... N>
[[nodiscard]] constexpr bool in_seq(std::integer_sequence<std::size_t, N...>, std::size_t v) {
    return ((v == N) || ...);
}

template<std::size_t... N>
[[nodiscard]] constexpr bool divides_any(std::integer_sequence<std::size_t, N...>, std::size_t v) {
    return ((v % N == 0) || ...);
}

// Elements. derived: the largest entry of the codelet cost table.
inline constexpr std::size_t kFourStepLeafMax = 64;

// Measured cycles for one codelet call at length n, indexed by n. Absolute, not relative weights:
// codelet-versus-iterative_dif turns on their magnitude, so never import another host's numbers.
// Cycles. measured: EPYC 7742, 2026-08-14.
inline constexpr std::array<double, kFourStepLeafMax + 1> codelet_cost_cyc_f64 = {
    0, 0, 11.3, 13.6, 14.8, 52.9, 20.9, 63.0, 37.7, 101.4, 57.9, 114.2, 118.7, 134.6, 71.7,
    141.1, 40.4, 210.4, 114.3, 327.3, 87.5, 193.3, 127.3, 387.9, 173.8, 197.8, 149.5, 219.7,
    135.8, 384.5, 162.0, 443.9, 173.7, 202.6, 250.3, 202.9, 162.5, 424.4, 380.9, 259.2, 218.4,
    528.8, 217.9, 553.9, 219.0, 287.6, 455.9, 1047.5, 157.9, 243.4, 254.3, 438.9, 245.5,
    683.5, 275.7, 310.9, 240.6, 508.0, 526.2, 1286.5, 223.0, 646.7, 640.7, 313.0, 182.5};

// Cycles. measured: EPYC 7742, 2026-08-14. The f32 table of the same fit.
inline constexpr std::array<double, kFourStepLeafMax + 1> codelet_cost_cyc_f32 = {
    0, 0, 12.9, 13.0, 14.8, 43.7, 19.2, 49.4, 32.3, 93.7, 97.9, 126.2, 61.0, 152.2, 129.5,
    105.1, 33.9, 233.9, 169.1, 425.4, 75.4, 165.3, 252.9, 578.2, 185.7, 205.1, 245.5, 158.4,
    140.0, 408.2, 236.4, 637.5, 115.5, 194.2, 455.4, 235.8, 146.2, 430.9, 832.8, 210.3, 138.8,
    514.8, 361.3, 808.5, 176.5, 230.1, 1104.2, 2294.3, 133.0, 280.2, 397.2, 301.9, 172.2, 685.0,
    186.9, 241.7, 216.4, 479.2, 785.9, 1744.2, 214.1, 682.4, 1272.3, 276.1, 137.5};

// Frozen leaf cycles the compile-time N > 512 gates were fitted against. Refreshing it
// de-calibrates that band; it is deliberately not the live table above.
// Cycles. measured: EPYC 7742, 2026-08-13.
inline constexpr std::array<double, kFourStepLeafMax + 1> gate_leaf_cyc_ref = {
    0, 0, 13.8, 45.0, 24.4, 62.9, 114.8, 74.7, 92.4, 103.8, 102.0, 102.6, 130.7,
    272.6, 133.1, 136.0, 119.1, 294.6, 193.1, 436.2, 168.0, 177.0, 185.1, 437.1,
    249.9, 182.9, 274.9, 265.8, 217.6, 496.6, 253.5, 629.4, 269.0, 286.4, 335.8,
    293.0, 337.8, 759.8, 470.5, 408.3, 331.7, 765.0, 375.7, 784.6, 388.2, 405.7,
    663.5, 1526.7, 402.8, 398.0, 384.4, 522.2, 431.0, 997.7, 575.4, 491.3, 505.7,
    691.6, 726.3, 1584.7, 500.8, 1124.1, 807.4, 574.8, 457.2};
// A short braced list zero-fills the tail, which reads as "no entry" below.
static_assert(gate_leaf_cyc_ref[kFourStepLeafMax] > 0.0);

// Leaf cycles for the gates: the frozen table where it has an entry, else n as a placeholder.
[[nodiscard]] constexpr double gate_leaf_cyc(std::size_t n) {
    return n <= kFourStepLeafMax && gate_leaf_cyc_ref[n] > 0.0 ? gate_leaf_cyc_ref[n]
                                                               : double(n);
}

// {n, f64 cycles, f32 cycles} for the catalog lengths past kFourStepLeafMax.
inline constexpr std::array<std::array<double, 3>, 6> codelet_cost_cyc_extra = {{
    {  65.0,  452.5,  355.6},
    {  85.0,  487.4,  549.7},
    { 100.0,  409.4,  333.6},
    { 120.0,  463.7,  361.6},
    { 143.0, 1266.4,  700.0},
    { 360.0, 1173.9,  872.0},
}};

template<typename T>
// Measured cycles for the codelet at n, or 0 when n is not in the catalog.
[[nodiscard]] constexpr double catalog_leaf_cyc(std::size_t n) {
    const auto& tab = sizeof(T) == 4 ? codelet_cost_cyc_f32 : codelet_cost_cyc_f64;
    if (n <= kFourStepLeafMax) return tab[n];
    for (const auto& e : codelet_cost_cyc_extra)
        if (std::size_t(e[0]) == n) return e[sizeof(T) == 4 ? 2 : 1];
    return 0.0;
}

template<typename T>
// catalog_leaf_cyc with n itself as the fallback price for a non-catalog length.
[[nodiscard]] constexpr double leaf_cost_cyc(std::size_t n) {
    const double cyc = catalog_leaf_cyc<T>(n);
    return cyc > 0.0 ? cyc : double(n);
}

template<typename T>
// Cycles per element per octave of log2 n, read off the length-64 codelet.
[[nodiscard]] constexpr double stream_octave_cyc() {
    return (sizeof(T) == 4 ? codelet_cost_cyc_f32 : codelet_cost_cyc_f64)[kFourStepLeafMax] /
           (double(kFourStepLeafMax) * 6.0);
}

// Vector bytes of the ISA that measured the codelet catalog (SPR, AVX-512).
// Bytes. guess: no receipt.
inline constexpr std::size_t kCatalogVectorBytes = 64;

template<typename T>
// The catalog cycles over the cycles of this tier: a tier of half the vector width runs the same
// flops in twice the cycles. long double runs no xsimd batch and keeps the catalog as is.
[[nodiscard]] constexpr double tier_width_scale() {
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
        return double(kCatalogVectorBytes) / double(build_width<T> * sizeof(T));
    else
        return 1.0;
}

template<typename T>
// Cycles for one transform of length n on this tier: the measured leaf below the catalog top,
// else n log2(n) at the octave rate, times tier_width_scale. This is the W the auto-thread law
// minimises.
[[nodiscard]] inline double line_work_cyc(std::size_t n) {
    if (n <= 1) return 0.0;
    if (n <= kFourStepLeafMax) {
        if (const double c = catalog_leaf_cyc<T>(n); c > 0.0) return c * tier_width_scale<T>();
    }
    return double(n) * std::log2(double(n)) * stream_octave_cyc<T>() * tier_width_scale<T>();
}

static_assert([] {
    for (std::size_t n = 2; n <= kFourStepLeafMax; ++n)
        if (is_codelet_catalog(n) &&
            !(codelet_cost_cyc_f64[n] > 0.0 && codelet_cost_cyc_f32[n] > 0.0 &&
              gate_leaf_cyc_ref[n] > 0.0))
            return false;
    double prev = double(kFourStepLeafMax);
    for (const auto& e : codelet_cost_cyc_extra) {
        if (!(e[0] > prev && e[1] > 0.0 && e[2] > 0.0)) return false;
        prev = e[0];
    }
    return true;
}());

// Ratio. guess: hand-set.
inline constexpr double kFourStepOverhead = 1.13;

template<typename T>
// Cycles for four_step at N = n1*n2: n1 leaves of length n2 plus n2 of length n1, times the
// transpose and twist overhead.
[[nodiscard]] constexpr double four_step_cost(std::size_t n1, std::size_t n2) {
    return kFourStepOverhead *
           (double(n1) * leaf_cost_cyc<T>(n2) + double(n2) * leaf_cost_cyc<T>(n1));
}

// four_step_cost against the frozen gate table instead of the live leaf tables.
[[nodiscard]] constexpr double gate_four_step_cost(std::size_t n1, std::size_t n2) {
    return kFourStepOverhead * (double(n1) * gate_leaf_cyc(n2) + double(n2) * gate_leaf_cyc(n1));
}

// {largest prime factor of n, count of prime factors with multiplicity}.
[[nodiscard]] constexpr std::array<std::size_t, 2> lpf_nfac(std::size_t n) {
    if (n == 0) return {1, 0};
    std::size_t m = n, lpf = 1, nfac = 0;
    // Literal divisors first: gcc turns each into a multiply; a loop variable divisor costs a div.
    while (m % 2 == 0) { m /= 2; ++nfac; lpf = 2; }
    while (m % 3 == 0) { m /= 3; ++nfac; lpf = 3; }
    while (m % 5 == 0) { m /= 5; ++nfac; lpf = 5; }
    while (m % 7 == 0) { m /= 7; ++nfac; lpf = 7; }
    while (m % 11 == 0) { m /= 11; ++nfac; lpf = 11; }
    for (std::size_t d = 13; d * d <= m; ++d)
        while (m % d == 0) { m /= d; ++nfac; lpf = d; }
    if (m > 1) { lpf = m; ++nfac; }
    return {lpf, nfac};
}

// The factor pair n1*n2 == n with n1 <= n2 and n1 as large as it can be.
[[nodiscard]] constexpr std::array<std::size_t, 2> balanced_split(std::size_t n) {
    std::size_t n1 = 1;
    for (std::size_t a = 1; a * a <= n; ++a) if (n % a == 0) n1 = a;
    return {n1, n / n1};
}

inline constexpr std::size_t kChainRadices[11] = {2, 3, 4, 5, 7, 8, 11, 9, 15, 16, 32};
inline constexpr std::size_t kChainPrimes[5] = {2, 3, 5, 7, 11};
// kChainRadices[k] = prod kChainPrimes[i]^kChainRadixExp[k][i].
inline constexpr unsigned char kChainRadixExp[11][5] = {
    {1, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {2, 0, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 1, 0}, {3, 0, 0, 0, 0},
    {0, 0, 0, 0, 1}, {0, 2, 0, 0, 0}, {0, 1, 1, 0, 0}, {4, 0, 0, 0, 0}, {5, 0, 0, 0, 0},
};
static_assert([] {
    for (std::size_t k = 0; k < 11; ++k) {
        std::size_t r = 1;
        for (std::size_t i = 0; i < 5; ++i)
            for (unsigned j = 0; j < kChainRadixExp[k][i]; ++j) r *= kChainPrimes[i];
        if (r != kChainRadices[k]) return false;
    }
    return true;
}(), "kChainRadixExp must factor kChainRadices");

// Vector-lane work of the cheapest DIF radix chain for n: a shortest path over n's divisors,
// each pass priced ceil(divisor/w) lanes. regs >= 32 unlocks radices 9, 15, 16 and 32.
[[nodiscard]] constexpr double chain_work(std::size_t n, std::size_t w, std::size_t regs) {
    if (n <= 1) return 0.0;
    const std::size_t n_radices = regs >= 32 ? 11u : 7u;
    const auto vec = [w](std::size_t m) { return double((m + w - 1) / w); };
    // Every radix is 11-smooth, so no chain reaches an n with a larger prime factor.
    std::size_t e[5] = {}, m = n;
    while (m % 2 == 0) { m /= 2; ++e[0]; }
    while (m % 3 == 0) { m /= 3; ++e[1]; }
    while (m % 5 == 0) { m /= 5; ++e[2]; }
    while (m % 7 == 0) { m /= 7; ++e[3]; }
    while (m % 11 == 0) { m /= 11; ++e[4]; }
    if (m != 1) return 0.0;
    // The divisor with exponents x sits at index sum x[i] * st[i]. dv holds 64 divisors; with
    // more, the no-chain sentinel 0.0.
    std::size_t st[5] = {}, nd = 1;
    for (std::size_t i = 0; i < 5; ++i) { st[i] = nd; nd *= e[i] + 1; }
    if (nd > 64) return 0.0;
    std::array<std::size_t, 64> dv{};
    dv[0] = 1;
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = st[i]; j < st[i] * (e[i] + 1); ++j) dv[j] = dv[j - st[i]] * kChainPrimes[i];
    // Radix r moves the divisor at j to j + off: a fixed higher index, so one ascending sweep
    // relaxes every edge after its source is final. An offset that carries into the next
    // exponent lands on another divisor, so dv[t] == dv[j] * r keeps only the true moves.
    std::array<std::size_t, 11> rad{}, off{};
    std::size_t nr = 0;
    for (std::size_t k = 0; k < n_radices; ++k) {
        const auto& r = kChainRadixExp[k];
        if (r[0] > e[0] || r[1] > e[1] || r[2] > e[2] || r[3] > e[3] || r[4] > e[4]) continue;
        rad[nr] = kChainRadices[k];
        off[nr++] = r[0] * st[0] + r[1] * st[1] + r[2] * st[2] + r[3] * st[3] + r[4] * st[4];
    }
    std::array<double, 64> work{};
    for (std::size_t i = 1; i < nd; ++i) work[i] = -1.0;
    // Every prime of n is a radix, so the sweep reaches each divisor before it leaves it.
    for (std::size_t j = 0; j < nd; ++j) {
        const double reach = vec(dv[j]) + work[j];
        for (std::size_t k = 0; k < nr; ++k) {
            const std::size_t t = j + off[k];
            if (t >= nd || dv[t] != dv[j] * rad[k]) continue;
            if (work[t] < 0.0 || reach < work[t]) work[t] = reach;
        }
    }
    return work[nd - 1];
}

// Factors of 3. guess: no sweep.
inline constexpr unsigned kPadMaxV3 = 4;
// Factors of 7. guess: no sweep.
inline constexpr unsigned kPadMaxV7 = 2;

// Smallest 7-smooth pad >= 2n-1 within the 3^4 and 7^2 caps, else the power of two above it.
[[nodiscard]] constexpr std::size_t bluestein_choose_pad(std::size_t n) {
    const std::size_t need = 2 * n - 1;
    const std::size_t ceil2 = detail::bit_ceil(need);
    for (std::size_t m = need; m < ceil2; ++m) {
        std::size_t q = m;
        unsigned v3 = 0, v7 = 0;
        while (q % 2 == 0) q /= 2;
        while (q % 3 == 0) { q /= 3; ++v3; }
        while (q % 5 == 0) q /= 5;
        while (q % 7 == 0) { q /= 7; ++v7; }
        if (q == 1 && v3 <= kPadMaxV3 && v7 <= kPadMaxV7) return m;
    }
    return ceil2;
}

[[nodiscard]] constexpr double ct_log2(double x) {
    if (!(x > 0.0)) return 0.0;
    if (!ADM_IS_CONSTANT_EVALUATED()) return std::log2(x);
    int e = 0;
    while (x >= 2.0) { x *= 0.5; ++e; }
    while (x < 1.0) { x *= 2.0; --e; }
    const double t = (x - 1.0) / (x + 1.0);
    const double t2 = t * t;
    double term = t, sum = t;
    for (int k = 3; k <= 33; k += 2) {
        term *= t2;
        sum += term / double(k);
    }
    return double(e) + 2.0 * sum * 1.442695040888963407359924681001892137;
}

[[nodiscard]] constexpr double ct_exp(double x) {
    constexpr double ln2 = 0.693147180559945309417232121458176568;
    if (x > 700.0) return 1e308;
    if (x < -700.0) return 0.0;
    if (!ADM_IS_CONSTANT_EVALUATED()) return std::exp(x);
    const double kf = x / ln2;
    const auto k = static_cast<long long>(kf >= 0.0 ? kf + 0.5 : kf - 0.5);
    const double r = x - double(k) * ln2;
    double term = 1.0, sum = 1.0;
    for (int i = 1; i <= 16; ++i) {
        term *= r / double(i);
        sum += term;
    }
    double p = 1.0;
    for (long long i = 0; i < (k < 0 ? -k : k); ++i) p *= (k < 0 ? 0.5 : 2.0);
    return sum * p;
}

template<typename T, bool Forward>
void codelet_dispatch(const std::complex<T>* in, std::complex<T>* out, std::size_t N);

template<typename T>
using codelet_fn_t = void (*)(const std::complex<T>*, std::complex<T>*);

// The compiled codelet of catalog size N, or null when N is not in the catalog.
template<typename T, bool Forward>
codelet_fn_t<T> codelet_fn(std::size_t N);

extern template codelet_fn_t<float>  codelet_fn<float,  true >(std::size_t);
extern template codelet_fn_t<float>  codelet_fn<float,  false>(std::size_t);
extern template codelet_fn_t<double> codelet_fn<double, true >(std::size_t);
extern template codelet_fn_t<double> codelet_fn<double, false>(std::size_t);

// An inverse kernel that takes the scale on its loads.
template<typename T>
using codelet_scaled_fn_t = void (*)(const std::complex<T>*, std::complex<T>*, T);

// The inverse codelet of catalog size N with the scale on its loads, or null.
template<typename T>
codelet_scaled_fn_t<T> codelet_scaled_fn(std::size_t N);

extern template codelet_scaled_fn_t<float>  codelet_scaled_fn<float >(std::size_t);
extern template codelet_scaled_fn_t<double> codelet_scaled_fn<double>(std::size_t);

// dst = DFT(src) * f, and src may equal dst. An inverse kernel takes f on its loads (fn_s): a
// scale < 1 after the kernel lets a finite output overflow inside it. A forward kernel has no
// fn_s and keeps the scale after it.
template<typename T>
inline void run_codelet(codelet_fn_t<T> fn, codelet_scaled_fn_t<T> fn_s,
                        const std::complex<T>* src, std::complex<T>* dst, std::size_t n, T f) {
    if (f == T(1)) {
        fn(src, dst);
    } else if (fn_s != nullptr) {
        fn_s(src, dst, f);
    } else {
        fn(src, dst);
        scale_inplace(dst, n, f);
    }
}

extern template void codelet_dispatch<float,  true >(const std::complex<float>*,  std::complex<float>*,  std::size_t);
extern template void codelet_dispatch<float,  false>(const std::complex<float>*,  std::complex<float>*,  std::size_t);
extern template void codelet_dispatch<double, true >(const std::complex<double>*, std::complex<double>*, std::size_t);
extern template void codelet_dispatch<double, false>(const std::complex<double>*, std::complex<double>*, std::size_t);

template<typename T, bool Forward>
void codelet_dispatch_many(std::complex<T>* data, std::size_t nlines, std::size_t stride,
                           std::size_t N, T fct);

extern template void codelet_dispatch_many<float,  true >(std::complex<float>*,  std::size_t, std::size_t, std::size_t, float);
extern template void codelet_dispatch_many<float,  false>(std::complex<float>*,  std::size_t, std::size_t, std::size_t, float);
extern template void codelet_dispatch_many<double, true >(std::complex<double>*, std::size_t, std::size_t, std::size_t, double);
extern template void codelet_dispatch_many<double, false>(std::complex<double>*, std::size_t, std::size_t, std::size_t, double);

template<typename T, bool Forward>
void codelet_dispatch_many_oop(const std::complex<T>* in, std::complex<T>* out,
                               std::size_t nlines, std::size_t in_stride,
                               std::size_t out_stride, std::size_t N, T fct);

extern template void codelet_dispatch_many_oop<float,  true >(const std::complex<float>*,  std::complex<float>*,  std::size_t, std::size_t, std::size_t, std::size_t, float);
extern template void codelet_dispatch_many_oop<float,  false>(const std::complex<float>*,  std::complex<float>*,  std::size_t, std::size_t, std::size_t, std::size_t, float);
extern template void codelet_dispatch_many_oop<double, true >(const std::complex<double>*, std::complex<double>*, std::size_t, std::size_t, std::size_t, std::size_t, double);
extern template void codelet_dispatch_many_oop<double, false>(const std::complex<double>*, std::complex<double>*, std::size_t, std::size_t, std::size_t, std::size_t, double);

template<typename T>
void col_codelet_dispatch(bool forward, const std::complex<T>* in, std::size_t in_inner,
                          std::complex<T>* out, std::size_t out_inner, std::size_t ncols,
                          std::size_t N, T scale);

extern template void col_codelet_dispatch<float>(bool, const std::complex<float>*,  std::size_t, std::complex<float>*,  std::size_t, std::size_t, std::size_t, float);
extern template void col_codelet_dispatch<double>(bool, const std::complex<double>*, std::size_t, std::complex<double>*, std::size_t, std::size_t, std::size_t, double);

// Granule cube driver (one N^3 block as three granule passes; definition lives in
// src/granule_cube.hpp, instantiated by the inst_nd TUs). No extern templates: the
// only non-test caller is nd_runtime_plan's fast3d seat in those same TUs, so an
// implicit weak instantiation is what every consumer links.
template<unsigned N, typename T, bool Forward>
void granule_cube_apply(const std::complex<T>* in, std::complex<T>* out, T fct);

}
}
