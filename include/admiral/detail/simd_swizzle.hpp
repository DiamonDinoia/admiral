#pragma once

#include <atomic>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <tuple>
#include <utility>

#include <poet/poet.hpp>
#include "cxx_compat.hpp"
#include "simd.hpp"

#include "cache.hpp"
#include "macros.hpp"

namespace admiral {
namespace detail {

struct aos_even_lane {
    static constexpr std::size_t get(std::size_t i, std::size_t) { return 2 * i; }
};
struct aos_odd_lane {
    static constexpr std::size_t get(std::size_t i, std::size_t) { return 2 * i + 1; }
};

// Swap re/im inside every complex element.
struct fr_swap_pair {
    static constexpr std::size_t get(std::size_t i, std::size_t) { return i ^ 1; }
};

// The top bit at each lane of parity Parity: the sign mask of granule_flip.
template<typename U, std::size_t Parity>
struct top_bit_at {
    static constexpr U get(std::size_t i, std::size_t) {
        return i % 2 == Parity ? U(U(1) << (sizeof(U) * 8 - 1)) : U(0);
    }
};

// Sign flips go through top-bit INTEGER masks: an FP pool of -0.0 entries is a constant
// the FP folder may rewrite under -ffast-math (gcc 13.3 at -O3 -ffast-math carries
// granule_rot_pos_i's function-scope {-0.0,+0.0,...} pool to {+0.0,-0.0,...} and inverts
// every odd output of the 12-point col body at v3). The integer mask folds identically
// on every compiler, and the integer xor lowers to the same vxorps-class op. The mask is a
// batch constant: gcc keeps it in a register over a loop. The lddqu of a static array that
// load_unaligned emits stays at each use (3 in each recombine loop, 33 in inst_nd_f at v4).
template<std::size_t Parity, typename V>
ADM_ALWAYS_INLINE V granule_flip(V u) {
    using T = typename V::value_type;
    using U = xsimd::as_unsigned_integer_t<T>;
    constexpr auto mask =
        xsimd::make_batch_constant<U, top_bit_at<U, Parity>, typename V::arch_type>();
    return xsimd::bitwise_cast<T>(
        xsimd::bitwise_xor(xsimd::bitwise_cast<U>(u), mask.as_batch()));
}

// x86 targets with 256-bit registers and no AVX-512 (x86-64-v3). On Zen 2 and Zen 3 a permute
// of 64-bit words across the two 128-bit lanes (vpermpd, vpermq) takes 2 uops and latency 6.
// A lane select (vperm2f128, vinsertf128) or an in-lane unpack takes 1 uop on all x86 cores.
// AVX-512 targets keep the one-step forms: there vpermpd and vpermt2pd take 1 uop.
inline constexpr bool kLaneSelect256 = XSIMD_WITH_AVX && !XSIMD_WITH_AVX512F;

// Index i + n / 2 of a two-source shuffle of v with itself: the two halves of v, swapped.
struct half_rotate {
    static constexpr std::size_t get(std::size_t i, std::size_t n) { return i + n / 2; }
};
// The halves of the two sources: low halves (Hi = 0) or high halves (Hi = 1), first source first.
template<std::size_t Hi>
struct half_pick {
    static constexpr std::size_t get(std::size_t i, std::size_t n) {
        return (i < n / 2 ? i : i + n / 2) + Hi * n / 2;
    }
};
// In each 128-bit lane: the even (Odd = 0) or odd (Odd = 1) words of the first source, then
// those of the second.
template<std::size_t Odd>
struct lane_unpack {
    static constexpr std::size_t get(std::size_t i, std::size_t n) {
        const std::size_t q = n / 2, j = i % q, base = i - j;  // q words in a 128-bit lane
        return (j < q / 2 ? base + 2 * j : n + base + 2 * (j - q / 2)) + Odd;
    }
};

// The two halves of v, swapped. GCC 14 lowers this swizzle in 64-bit words at x86-64-v3 to
// vpermpd or vpermq. The shuffle in 32-bit words of v with itself gives vperm2f128.
template<typename V>
[[nodiscard]] ADM_ALWAYS_INLINE V half_swap(V v) {
    using A = typename V::arch_type;
    using T = typename V::value_type;
    if constexpr (kLaneSelect256 && sizeof(V) == 32) {
        const auto f = xsimd::bitwise_cast<float>(v);
        return xsimd::bitwise_cast<T>(
            xsimd::shuffle(f, f, xsimd::make_batch_constant<std::uint32_t, half_rotate, A>()));
    } else {
        struct rot {
            static constexpr std::size_t get(std::size_t i, std::size_t n) { return (i + n / 2) % n; }
        };
        return xsimd::swizzle(v, xsimd::make_batch_constant<xsimd::as_unsigned_integer_t<T>, rot, A>());
    }
}

// The even words (re) and the odd words (im) of the 2 W words of lo, then hi. In one step each
// output of a 256-bit register crosses the 128-bit lanes (vunpck, then vpermpd). The two-step
// form selects the lanes first, then unpacks in each lane: 4 single-uop shuffles.
template<typename Batch>
ADM_ALWAYS_INLINE void aos_split(const Batch& lo, const Batch& hi, Batch& re, Batch& im) {
    using arch = typename Batch::arch_type;
    using T = typename Batch::value_type;
    using index = xsimd::as_unsigned_integer_t<T>;
    if constexpr (kLaneSelect256 && sizeof(Batch) == 32) {
        // The shuffles run in floating words. On integer words the pinned xsimd takes
        // lane_unpack<0> (0, 4, 2, 6) for a zip_lo: its common is_zip_lo matches that pattern.
        static_assert(sizeof(T) == 4 || sizeof(T) == 8);
        using F = std::conditional_t<sizeof(T) == 8, double, float>;
        using FB = xsimd::batch<F, arch>;
        using FI = xsimd::as_unsigned_integer_t<F>;
        const FB l = xsimd::bitwise_cast<F>(lo), h = xsimd::bitwise_cast<F>(hi);
        const FB a = xsimd::shuffle(l, h, xsimd::make_batch_constant<FI, half_pick<0>, arch>());
        const FB b = xsimd::shuffle(l, h, xsimd::make_batch_constant<FI, half_pick<1>, arch>());
        re = xsimd::bitwise_cast<T>(
            xsimd::shuffle(a, b, xsimd::make_batch_constant<FI, lane_unpack<0>, arch>()));
        im = xsimd::bitwise_cast<T>(
            xsimd::shuffle(a, b, xsimd::make_batch_constant<FI, lane_unpack<1>, arch>()));
    } else {
        re = xsimd::shuffle(lo, hi, xsimd::make_batch_constant<index, aos_even_lane, arch>());
        im = xsimd::shuffle(lo, hi, xsimd::make_batch_constant<index, aos_odd_lane, arch>());
    }
}

template<bool Forward, typename V>
[[nodiscard]] ADM_ALWAYS_INLINE auto plane_refs(V& re, V& im) {
    if constexpr (Forward) return std::tie(re, im);
    else                   return std::tie(im, re);
}

// Array twin: a butterfly call site takes its two array operands through one name and the
// direction pick happens at the reference, not at a second call arm.
template<bool Forward, typename V, std::size_t IP>
[[nodiscard]] ADM_ALWAYS_INLINE auto plane_refs(V (&re)[IP], V (&im)[IP]) {
    if constexpr (Forward) return std::tie(re, im);
    else                   return std::tie(im, re);
}

template<bool Forward, typename V>
[[nodiscard]] ADM_ALWAYS_INLINE std::pair<V, V> plane_vals(V re, V im) {
    if constexpr (Forward) return {re, im};
    else                   return {im, re};
}

template<typename T, typename Batch = xsimd::batch<T>>
ADM_ALWAYS_INLINE void aos_deinterleave(const T* ADM_RESTRICT src, Batch& re, Batch& im) {
    constexpr std::size_t W = Batch::size;
    const Batch lo = Batch::load_unaligned(src);
    const Batch hi = Batch::load_unaligned(src + W);
    aos_split(lo, hi, re, im);
}

template<typename T, std::size_t N>
ADM_CONSTEVAL std::size_t sized_piece_width() {
    if constexpr (N <= 1) return 1;
    else if constexpr (!std::is_void_v<xsimd::make_sized_batch_t<T, N>>) return N;
    else return sized_piece_width<T, N / 2>();
}

template<typename T, std::size_t PW>
using sized_piece_t = std::conditional_t<PW == 1, T, xsimd::make_sized_batch_t<T, PW>>;

template<typename T, std::size_t PW>
[[nodiscard]] ADM_ALWAYS_INLINE sized_piece_t<T, PW> load_piece(const T* p) {
    if constexpr (PW == 1) { return *p; } else { return sized_piece_t<T, PW>::load_unaligned(p); }
}

template<typename T, std::size_t PW>
ADM_ALWAYS_INLINE void store_piece(T* p, sized_piece_t<T, PW> v) {
    if constexpr (PW == 1) { *p = v; } else { v.store_unaligned(p); }
}

inline constexpr bool kFusedFma = XSIMD_WITH_FMA3_SSE || XSIMD_WITH_FMA3_AVX
                                 || XSIMD_WITH_FMA3_AVX2 || XSIMD_WITH_FMA4
                                 || XSIMD_WITH_AVX512F || XSIMD_WITH_NEON64
                                 || XSIMD_WITH_SVE || XSIMD_WITH_RVV || XSIMD_WITH_VSX
                                 || XSIMD_WITH_VXE;

// kFusedFma keys the fused arm (target has an FMA unit). The wider-than-double scalar
// carve-out: piece_* instantiate with V = scalar T (scalar_fft's long double engine);
// std::fma(long double) is a libm call on every FMA-capable x86 ABI (no x87 FMA), so the
// fused arm there is a regression AND a behavior change; keep the raw expression.
// (evidence: wrap lane scalar_fft probes — mulp+addp inline vs fmal PLT.)
template<typename V>
[[nodiscard]] ADM_ALWAYS_INLINE V piece_fnma(V a, V b, V c) {
    if constexpr (kFusedFma && !(std::is_floating_point_v<V> && sizeof(V) > sizeof(double))) {
        return xsimd::fnma(a, b, c);
    } else {
        return c - a * b;
    }
}

template<typename V>
[[nodiscard]] ADM_ALWAYS_INLINE V piece_fma(V a, V b, V c) {
    if constexpr (kFusedFma && !(std::is_floating_point_v<V> && sizeof(V) > sizeof(double))) {
        return xsimd::fma(a, b, c);
    } else {
        return a * b + c;
    }
}

template<typename V>
[[nodiscard]] ADM_ALWAYS_INLINE V piece_fms(V a, V b, V c) {
    if constexpr (kFusedFma && !(std::is_floating_point_v<V> && sizeof(V) > sizeof(double))) {
        return xsimd::fms(a, b, c);
    } else {
        return a * b - c;
    }
}

// Wrap-rule (round wrap lane, user directive): every runtime mul+add/shape routes through
// these so FMA targets fuse explicitly and non-FMA targets textually keep the old
// expression (v2 has no FMA3: its objects must stay byte-identical).
// Canonical twiddle spellings (the col TU pin's text cites these):
//   re-side: piece_fnma(twim, sim, twre * sre)  im-side: piece_fma(twre, sim, twim * sre).
// fnms is deliberately absent: every A*B - C*D site rewrites as fms or fnma.
// fmaddsub needs alternating add/sub LANES (AoS-interleaved complex); the mainline engine
// is split re/im planes (SoA), where the equivalent is the fnma/fma register pair. The
// interleaved kernels (flat_row's fr_cmul) already sit at the 2-instruction cmul minimum:
// xsimd::fmas (real _mm_fmaddsub kernels + portable fma+select fallback, both exist API-
// level) would refold cmul into 3 shuffles + mul + fmas vs the current shuffle-in-table +
// mul + fma: count-neutral or worse, never landed without counter proof. piece_fmas is
// deliberately absent: its portable fallback is not textually a*b+/-c, so any use breaks
// the v2 byte-identity gate.

// The one compile-time ISA probe: the arch families in which the pinned xsimd emits
// vfmaddsub-class for the pooled fmas forms. Same spelling class as kFusedFma
// (above), minus NEON/SVE/RVV/VSX/VXE: those lower the fmas idiom through
// select+neg (gate-synthesis measurements), unmeasured for this dialect, so excluded in v1.
// Below AVX2/FMA3 (e.g. x86-64-v2) the whole family is if constexpr-dead.
inline constexpr bool kGranuleFmaddsub = XSIMD_WITH_FMA3_SSE || XSIMD_WITH_FMA3_AVX
                                         || XSIMD_WITH_FMA3_AVX2 || XSIMD_WITH_FMA4
                                         || XSIMD_WITH_AVX512F;

template<typename T, std::size_t... Ws>
ADM_CONSTEVAL std::uint64_t piece_width_mask(std::index_sequence<Ws...>) {
    return std::uint64_t{2} | ((sized_piece_width<T, Ws + 2>() == Ws + 2 ? std::uint64_t{1} << (Ws + 2)
                                                                          : std::uint64_t{0}) | ...);
}
template<typename T>
inline constexpr std::uint64_t kPieceWidths =
    piece_width_mask<T>(std::make_index_sequence<xsimd::batch<T>::size - 1>{});

template<typename T, std::size_t PW, bool Overlap, typename Emit>
ADM_ALWAYS_INLINE void sized_cover(std::size_t i, std::size_t n, const Emit& emit) {
    for (; i + PW <= n; i += PW) emit(IC<PW>{}, i);
    if constexpr (PW > 1) {
        if constexpr (Overlap) {
            const std::size_t rem = n - i;
            if (rem != 0 && n >= PW && 2 * rem >= PW && !((kPieceWidths<T> >> rem) & 1u)) {
                emit(IC<PW>{}, n - PW);
                return;
            }
        }
        sized_cover<T, sized_piece_width<T, PW / 2>(), Overlap, Emit>(i, n, emit);
    }
}

template<typename T, typename Batch = xsimd::batch<T>>
ADM_ALWAYS_INLINE void aos_interleave(T* ADM_RESTRICT dst, Batch re, Batch im) {
    constexpr std::size_t W = Batch::size;
    xsimd::zip_lo(re, im).store_unaligned(dst);
    xsimd::zip_hi(re, im).store_unaligned(dst + W);
}

// Non-temporal twin of aos_interleave. The two stores are ALIGNED and each covers exactly one
// arch vector, so dst must carry the batch's arch alignment or this faults. A stream store
// bypasses the cache, so it pays only where the destination cannot be re-read from cache, and
// the writing thread owes a stream_store_fence (cxx_compat.hpp) before anything reads what it
// wrote.
template<typename T, typename Batch = xsimd::batch<T>>
ADM_ALWAYS_INLINE void aos_interleave_stream(T* ADM_RESTRICT dst, Batch re, Batch im) {
    constexpr std::size_t W = Batch::size;
    xsimd::store(dst, xsimd::zip_lo(re, im), xsimd::stream_mode{});
    xsimd::store(dst + W, xsimd::zip_hi(re, im), xsimd::stream_mode{});
}

template<typename T, std::size_t PW>
ADM_ALWAYS_INLINE void aos_deinterleave_piece(const T* ADM_RESTRICT src,
                                              sized_piece_t<T, PW>& re,
                                              sized_piece_t<T, PW>& im) {
    if constexpr (PW == 1) {
        re = src[0];
        im = src[1];
    } else {
        aos_deinterleave<T, sized_piece_t<T, PW>>(src, re, im);
    }
}

template<typename T, std::size_t PW>
ADM_ALWAYS_INLINE void aos_interleave_piece(T* ADM_RESTRICT dst, sized_piece_t<T, PW> re,
                                            sized_piece_t<T, PW> im) {
    if constexpr (PW == 1) {
        dst[0] = re;
        dst[1] = im;
    } else {
        aos_interleave<T, sized_piece_t<T, PW>>(dst, re, im);
    }
}

template<std::size_t N>
struct lane_lt {
    static constexpr bool get(std::size_t i, std::size_t) noexcept { return i < N; }
};

template<typename T>
[[nodiscard]] ADM_ALWAYS_INLINE xsimd::batch_bool<T> lane_prefix_mask(std::size_t n) {
    using batch = xsimd::batch<T>;
    static constexpr auto seq = [] {
        std::array<T, batch::size> s{};
        for (std::size_t i = 0; i < batch::size; ++i) s[i] = static_cast<T>(i);
        return s;
    }();
    return batch::load_unaligned(seq.data()) < batch(static_cast<T>(n));
}

template<std::size_t R, typename T, typename Batch = xsimd::batch<T>>
ADM_ALWAYS_INLINE void aos_interleave_prefix(T* ADM_RESTRICT dst, Batch re, Batch im) {
    constexpr std::size_t W = Batch::size;
    static_assert(R >= 1 && R <= W);
    using arch = typename Batch::arch_type;
    if constexpr (R == W) {
        aos_interleave<T, Batch>(dst, re, im);
    } else if constexpr (2 * R <= W) {
        xsimd::zip_lo(re, im).store(dst, xsimd::make_batch_bool_constant<T, lane_lt<2 * R>, arch>(),
                                    xsimd::unaligned_mode{});
    } else {
        xsimd::zip_lo(re, im).store_unaligned(dst);
        xsimd::zip_hi(re, im).store(dst + W,
                                    xsimd::make_batch_bool_constant<T, lane_lt<2 * R - W>, arch>(),
                                    xsimd::unaligned_mode{});
    }
}

template<typename T, std::size_t Wc = xsimd::batch<T>::size>
[[nodiscard]] ADM_ALWAYS_INLINE std::size_t aos_store_align_peel(const std::complex<T>* data,
                                                   std::size_t stride, std::size_t B) {
    constexpr std::size_t LANE = kCacheLine / sizeof(std::complex<T>);
    if constexpr (LANE <= 1 || Wc < LANE) {
        return 0;
    } else {
        if (stride % LANE != 0) return 0;
        const std::size_t off =
            (reinterpret_cast<std::uintptr_t>(data) / sizeof(std::complex<T>)) % LANE;
        const std::size_t peel = (LANE - off) % LANE;
        return peel < B ? peel : B;
    }
}

template<std::size_t M0, typename T, typename Batch = xsimd::batch<T>>
ADM_ALWAYS_INLINE void aos_interleave_suffix(T* ADM_RESTRICT dst, Batch re, Batch im) {
    constexpr std::size_t W = Batch::size;
    static_assert(M0 >= 1 && M0 < W);
    using arch = typename Batch::arch_type;
    constexpr std::size_t r0 = 2 * M0;
    if constexpr (r0 >= W) {
        struct sfx {
            static constexpr bool get(std::size_t i, std::size_t) { return i + W >= r0; }
        };
        xsimd::zip_hi(re, im).store(dst + W, xsimd::make_batch_bool_constant<T, sfx, arch>(),
                                    xsimd::unaligned_mode{});
    } else {
        struct sfx {
            static constexpr bool get(std::size_t i, std::size_t) { return i >= r0; }
        };
        xsimd::zip_lo(re, im).store(dst, xsimd::make_batch_bool_constant<T, sfx, arch>(),
                                    xsimd::unaligned_mode{});
        xsimd::zip_hi(re, im).store_unaligned(dst + W);
    }
}

template<typename T>
struct aos_prefix_masks {
    xsimd::batch_bool<T> lo, hi;
};

template<typename T>
[[nodiscard]] ADM_ALWAYS_INLINE aos_prefix_masks<T> make_aos_prefix_masks(std::size_t R) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    return {lane_prefix_mask<T>(2 * R), lane_prefix_mask<T>(2 * R > W ? 2 * R - W : 0)};
}

template<std::size_t R, typename T>
struct aos_ct_masks {
    using arch = typename xsimd::batch<T>::arch_type;
    static constexpr std::size_t W = xsimd::batch<T>::size;
    static constexpr auto lo =
        xsimd::make_batch_bool_constant<T, lane_lt<(2 * R < W ? 2 * R : W)>, arch>();
    static constexpr auto hi =
        xsimd::make_batch_bool_constant<T, lane_lt<(2 * R > W ? 2 * R - W : 0)>, arch>();
};

template<bool HiHalf, typename T, typename Mask>
ADM_ALWAYS_INLINE void aos_deinterleave_masked(const T* ADM_RESTRICT src, xsimd::batch<T>& re,
                                               xsimd::batch<T>& im, const Mask m) {
    using batch = xsimd::batch<T>;
    constexpr std::size_t W = batch::size;
    const batch lo = batch::load(src, m.lo, xsimd::unaligned_mode{});
    batch hi(T(0));
    if constexpr (HiHalf) hi = batch::load(src + W, m.hi, xsimd::unaligned_mode{});
    aos_split(lo, hi, re, im);
}

template<bool HiHalf, typename T, typename Mask>
ADM_ALWAYS_INLINE void aos_interleave_masked(T* ADM_RESTRICT dst, xsimd::batch<T> re,
                                             xsimd::batch<T> im, const Mask m) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    xsimd::zip_lo(re, im).store(dst, m.lo, xsimd::unaligned_mode{});
    if constexpr (HiHalf) xsimd::zip_hi(re, im).store(dst + W, m.hi, xsimd::unaligned_mode{});
}

template<typename T>
struct real_run_copy {
    bool full;
    bool masked;
    xsimd::batch_bool<T> mask;

    [[nodiscard]] static real_run_copy make(std::size_t n) {
        constexpr std::size_t W = xsimd::batch<T>::size;
        const bool f = n >= W;
        const std::size_t r = f ? n - W : n;
        return {f, r != 0, lane_prefix_mask<T>(r)};
    }

    ADM_ALWAYS_INLINE void operator()(const T* ADM_RESTRICT src, T* ADM_RESTRICT dst) const {
        using batch = xsimd::batch<T>;
        if (full) {
            batch::load_unaligned(src).store_unaligned(dst);
            src += batch::size;
            dst += batch::size;
        }
        if (masked)
            batch::load(src, mask, xsimd::unaligned_mode{})
                .store(dst, mask, xsimd::unaligned_mode{});
    }
};

// The block boundaries move with the output address, and the full-tile stores above are the
// only store strategy: a peeled grid stores cache-line-aligned segments without a split
// store, and head and tail overlap it in a fixed order.
}
}

#include "undef_macros.hpp"
