#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <type_traits>

#include "cxx_compat.hpp"
#include "math.hpp"
#include "simd.hpp"
#include "simd_swizzle.hpp"
#include "macros.hpp"

namespace admiral {
namespace detail {

// The recombine row is tw[k] = exp(-i pi k / M), so tw[M - k] = -conj(tw[k]) exactly: the row
// holds only k = 0 .. M / 2 and the upper half comes from this mirror.
template <typename T>
inline std::complex<T> mirror_tw(const std::complex<T>& t) {
    return {-t.real(), t.imag()};
}

template <typename T>
inline std::complex<T> r2c_even_bin(const std::complex<T>& zk, const std::complex<T>& zb,
                                   std::complex<T> tw) {
    const T zer = (zk.real() + zb.real()) * T(0.5);
    const T zei = (zk.imag() - zb.imag()) * T(0.5);
    const T zor = (zk.imag() + zb.imag()) * T(0.5);
    const T zoi = (zb.real() - zk.real()) * T(0.5);
    return {zer + tw.real() * zor - tw.imag() * zoi,
            zei + tw.real() * zoi + tw.imag() * zor};
}

template <typename T>
inline std::complex<T> r2c_even_bin(const std::complex<T>* z, std::complex<T> tw,
                                   std::size_t M, std::size_t k) {
    const bool edge = (k == 0) || (k == M);
    return r2c_even_bin(z[edge ? 0 : k], z[edge ? 0 : M - k], tw);
}

template <typename T>
inline std::complex<T> c2r_even_bin(const std::complex<T>& Xk, const std::complex<T>& Xmk,
                                   std::complex<T> tw, T h) {
    const T zer = (Xk.real() + Xmk.real()) * h;
    const T zei = (Xk.imag() - Xmk.imag()) * h;
    const T vor = (Xk.real() - Xmk.real()) * h;
    const T voi = (Xk.imag() + Xmk.imag()) * h;
    const T zor = tw.real() * vor + tw.imag() * voi;
    const T zoi = tw.real() * voi - tw.imag() * vor;
    return {zer - zoi, zei + zor};
}

// Swizzle masks for even_recombine_simd on interleaved complex lanes: word 2 * j + c is
// component c of complex j. pair_reverse reverses the order of the complex values.
struct pair_reverse {
    static constexpr std::size_t get(std::size_t i, std::size_t n) {
        return n - 2 - (i & ~std::size_t{1}) + (i & 1);
    }
};
struct dup_real {
    static constexpr std::size_t get(std::size_t i, std::size_t) { return i & ~std::size_t{1}; }
};
struct dup_imag {
    static constexpr std::size_t get(std::size_t i, std::size_t) { return i | 1; }
};

// Xor with this mask changes the sign of each imaginary word: the conjugate.
template <typename T, std::size_t L>
ADM_CONSTEVAL std::array<T, L> conj_mask() {
    std::array<T, L> m{};
    for (std::size_t i = 1; i < L; i += 2) m[i] = T(-0.0);
    return m;
}

template <typename T>
inline constexpr bool kRecombineSimd = std::is_same_v<T, float> || std::is_same_v<T, double>;

// Pairs (k, M - k) for k = 1 .. kmax, L of them for each step, where L is the tier width
// and M is the transform length. A step runs only while its bins stay in the range
// [k, M - k]: the steps before it wrote the bins that are not in that range and out can
// equal in. The lane that pairs the middle bin with itself writes bin M / 2 two
// times. The caller repairs that bin from the value it reads before the steps. The tail
// step reads twiddle values above k = M / 2, the mirror pad of the row. Below that, the
// same follows at L / 2 down to 4 lanes and then the scalar loop. The output is the
// first k it did not do. hs scales the sum and difference terms: 0.5 for r2c, 0.5 / M for c2r.
// The registers hold interleaved complex values, so only the pair reversals cross the
// 128-bit lanes. The split re/im form needs a deinterleave or an interleave at each of its
// 3 loads and 2 stores. GCC 14, f64 AVX2, for each 4 pairs: 10 shuffles here (4 vperm2f128
// for the pair reversals, half_swap) and 22 in the split form, 14 FMA-class ops in both. At
// AVX-512 both forms take 10 shuffles and 14 FMA-class ops for each 8 pairs, because
// vpermt2pd does each split deinterleave in one shuffle.
// Always inline: at AVX-512 GCC keeps the two-tier body out of line, a call for each row.
template <bool Forward, typename T, std::size_t L = xsimd::batch<T>::size>
ADM_ALWAYS_INLINE std::size_t even_recombine_simd(const std::complex<T>* in,
                                                  const std::complex<T>* tw, std::complex<T>* out,
                                                  std::size_t M, T hs, std::size_t k = 1) {
    using R = xsimd::make_sized_batch_t<T, L>;
    if constexpr (L >= 2 && !std::is_void_v<R>) {
        using A = typename R::arch_type;
        using index = xsimd::as_unsigned_integer_t<T>;
        constexpr std::size_t P = L / 2;  // complex values in one register
        constexpr auto cw = conj_mask<T, L>();
        // 128-bit registers take the xor form. The pinned xsimd has no fmas kernel for them
        // under FMA3, and at x86-64-v3 its fallback adds an xor and a blend to each fmas.
        constexpr bool fmaddsub = kGranuleFmaddsub && sizeof(R) >= 32;
        const R h(hs);
        const auto rev = [](R v) {
            if constexpr (P == 2) return half_swap(v);
            else if constexpr (P > 2)
                return xsimd::swizzle(v, xsimd::make_batch_constant<index, pair_reverse, A>());
            else return v;
        };
        const std::size_t kend = (M - 1) / 2 + 1;
        for (; k < kend && k + L <= M - k + 1; k += L) {
            const std::size_t lo = M - k - L + 1;
            const T* ap = reinterpret_cast<const T*>(in + k);
            const T* bp = reinterpret_cast<const T*>(in + lo);
            const T* tp = reinterpret_cast<const T*>(tw + k);
            // Lane j of register r holds bin k + r P + j. Its pair M - k - r P - j is in
            // register 1 - r of the mirror block, in reverse lane order. All loads come
            // before the first store.
            const R a[2] = {R::load_unaligned(ap), R::load_unaligned(ap + L)};
            const R b[2] = {rev(R::load_unaligned(bp + L)), rev(R::load_unaligned(bp))};
            const R t[2] = {R::load_unaligned(tp), R::load_unaligned(tp + L)};
            R m[2];
            for (std::size_t r = 0; r < 2; ++r) {
                const R ti = xsimd::swizzle(t[r], xsimd::make_batch_constant<index, dup_imag, A>());
                const R tr = xsimd::swizzle(t[r], xsimd::make_batch_constant<index, dup_real, A>());
                constexpr auto swap_pair = xsimd::make_batch_constant<index, fr_swap_pair, A>();
                // h goes on the sum and difference terms before the twiddle FMAs, as in
                // r2c_even_bin. A bin near the type maximum then does not overflow in the FMAs.
                // s = (a + conj(b)) h and e = (a - conj(b)) h. The bin is
                // x = s + e ti - i e tr (forward) or x = s + e ti + i e tr (inverse): the tr
                // term first, then the ti term, the order of the scalar bin. The mirror bin is
                // conj(2 s - x) in both directions: the scalar bin on the swapped inputs and the
                // mirrored twiddle tw[M - k] = -conj(tw[k]). The product 2 s adds no rounding,
                // and h <= 0.5 keeps it finite when a + conj(b) is.
                if constexpr (fmaddsub) {
                    // fmas(x, y, z) is x y - z in the real words and x y + z in the imaginary
                    // words. It holds u = -conj(s) in place of s and gives the sign changes of
                    // conj without an xor. Each word gets the same roundings as the xor form.
                    const R u = xsimd::fmas(b[r], R(T(-1)), a[r]) * h;
                    const R e = xsimd::fmas(a[r], R(T(1)), b[r]) * h;
                    const R es = xsimd::swizzle(e, swap_pair);
                    const R x = xsimd::fmas(e, ti, Forward ? xsimd::fnma(es, tr, u)
                                                           : xsimd::fma(es, tr, u));
                    x.store_unaligned(reinterpret_cast<T*>(out + k) + r * L);
                    m[r] = rev(xsimd::fmas(R(T(-2)), u, x));
                } else {
                    const R cm = R::load_unaligned(cw.data());
                    const R cb = xsimd::bitwise_xor(b[r], cm), trc = xsimd::bitwise_xor(tr, cm);
                    const R s = (a[r] + cb) * h, e = (a[r] - cb) * h;
                    const R es = xsimd::swizzle(e, swap_pair);
                    const R x = xsimd::fma(e, ti, Forward ? xsimd::fma(es, trc, s)
                                                          : xsimd::fnma(es, trc, s));
                    x.store_unaligned(reinterpret_cast<T*>(out + k) + r * L);
                    m[r] = rev(xsimd::bitwise_xor(xsimd::fms(R(T(2)), s, x), cm));
                }
            }
            m[0].store_unaligned(reinterpret_cast<T*>(out + lo) + L);
            m[1].store_unaligned(reinterpret_cast<T*>(out + lo));
        }
        if constexpr (L / 2 >= 4)
            return even_recombine_simd<Forward, T, L / 2>(in, tw, out, M, hs, k);
        else return k;
    } else {
        return k;
    }
}

// The full recombine pass: edges k=0 and k=M, mirrored pairs (k, M-k), middle bin. tw holds
// k = 0 .. M / 2.
// Xr may equal z: each step loads both bins of a pair before it stores either.
template <typename T>
inline void r2c_even_recombine(const std::complex<T>* z, const std::complex<T>* tw,
                               std::complex<T>* Xr, std::size_t M) {
    const std::complex<T> z0 = z[0];
    Xr[0] = r2c_even_bin(z0, z0, tw[0]);
    Xr[M] = r2c_even_bin(z0, z0, mirror_tw(tw[0]));
    const std::size_t kmax = (M - 1) / 2;
    // The middle bin is read before a SIMD step writes it twice.
    const std::complex<T> zm = ((M & 1) == 0) ? z[M / 2] : std::complex<T>();
    std::size_t k = 1;
    if constexpr (kRecombineSimd<T>) k = even_recombine_simd<true>(z, tw, Xr, M, T(0.5));
    for (; k <= kmax; ++k) {
        const std::complex<T> zk = z[k], zb = z[M - k];
        Xr[k] = r2c_even_bin(zk, zb, tw[k]);
        Xr[M - k] = r2c_even_bin(zb, zk, mirror_tw(tw[k]));
    }
    if ((M & 1) == 0) Xr[M / 2] = r2c_even_bin(zm, zm, tw[M / 2]);
}

// The 1 / M scale of the length-M inverse c2c goes here, so the caller runs the c2c with a
// scale of 1. Unscaled, the c2c of a bin near the type maximum can overflow in its
// intermediate sums while its output is finite.
template <typename T>
inline void c2r_even_recombine(const std::complex<T>* X, const std::complex<T>* tw,
                               std::complex<T>* Z, std::size_t M) {
    const T h = T(0.5) * inv_extent<T>(M);
    // Edge bins: the imaginary parts of DC and Nyquist are ignored, matching
    // pocketfft's c2r. The spectrum input stays read-only for direct feeds.
    Z[0] = c2r_even_bin(std::complex<T>(X[0].real(), T(0)),
                       std::complex<T>(X[M].real(), T(0)), tw[0], h);
    const std::size_t kmax = (M - 1) / 2;
    // The middle bin is read before a SIMD step writes it twice.
    const std::complex<T> zm = ((M & 1) == 0) ? X[M / 2] : std::complex<T>();
    std::size_t k = 1;
    if constexpr (kRecombineSimd<T>) k = even_recombine_simd<false>(X, tw, Z, M, h);
    for (; k <= kmax; ++k) {
        const std::complex<T> Xk = X[k], Xm = X[M - k];
        Z[k] = c2r_even_bin(Xk, Xm, tw[k], h);
        Z[M - k] = c2r_even_bin(Xm, Xk, mirror_tw(tw[k]), h);
    }
    if ((M & 1) == 0) Z[M / 2] = c2r_even_bin(zm, zm, tw[M / 2], h);
}

}
}

#include "undef_macros.hpp"
