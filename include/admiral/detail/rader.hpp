#pragma once

// Prime N as a cyclic convolution of length N-1 over the multiplicative group mod N.
// Rader, Proc. IEEE 56 (1968) 1107: DFTs when the number of data samples is prime.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>
#include "cxx_compat.hpp"

#include "bluestein.hpp"
#include "ct_math.hpp"
#include "dif_driver.hpp"
#include "four_step.hpp"
#include "math.hpp"
#include "portable_trig.hpp"
#include "scratch.hpp"
#include "twiddles.hpp"

namespace admiral {
namespace detail {

enum class rader_inner_kind { codelet, iterative_dif, four_step };

[[nodiscard]] inline bool rader_inner_supported(std::size_t L) {
    return is_codelet_catalog(L) || detail::has_single_bit(L) || is_codelet_supported(L)
           || four_step_supported(L);
}

[[nodiscard]] inline bool rader_supported(std::size_t p) {
    if (is_codelet_catalog(p)) return false;
    if (!ct_is_prime(p)) return false;
    return rader_inner_supported(p - 1);
}

[[nodiscard]] inline rader_inner_kind rader_pick_inner(std::size_t L) {
    if (is_codelet_catalog(L)) return rader_inner_kind::codelet;
    if (detail::has_single_bit(L) || is_codelet_supported(L))
        return rader_inner_kind::iterative_dif;
    return rader_inner_kind::four_step;
}

// Fitted, no counted form holds: cycles per W-lane vector per octave of a dif FFT. The median of
// the Bluestein pads, f32 and f64, AVX-512 and AVX2 builds. It under-prices the dif Rader inner at
// AVX-512. line_work_cyc has no 1/W term, so it misprices the pads by ISA and loses one-shot picks.
inline constexpr double kDifCycPerVectorOctave = 3.65;

// Cycles for one FFT of length n: the catalog codelet, else the dif (or six-step) n log2 n law.
// shortcut: the catalog table is one ISA with no 1/W term, so a codelet inner or pad is mispriced
// on other ISAs; refit the table per ISA when a codelet length decides a prime route.
template<typename T>
[[nodiscard]] inline double fft_model_cyc(std::size_t n) {
    if (is_codelet_catalog(n)) return leaf_cost_cyc<T>(n);
    constexpr double W = double(xsimd::batch<T>::size);
    return kDifCycPerVectorOctave * double(n) / W * std::log2(double(n));
}

// Cycles for one Rader inner transform of length L, on the route rader_pick_inner runs.
template<typename T>
[[nodiscard]] inline double rader_inner_cyc(std::size_t L) {
    if (rader_pick_inner(L) != rader_inner_kind::four_step) return fft_model_cyc<T>(L);
    const four_step_split s = choose_four_step_split_exec<T>(L);
    return gate_four_step_cost(s.n1, s.n2);
}

// Fitted, no counted form holds: cycles per element outside the FFTs, medians for p > 512 of
// the same runs. Rader: gather, bhat multiply, scatter. Bluestein: chirp, zero pad, kernel.
inline constexpr double kRaderCycPerElementF32 = 5.02;
inline constexpr double kRaderCycPerElementF64 = 7.87;
inline constexpr double kBluesteinCycPerPadF32 = 1.76;
inline constexpr double kBluesteinCycPerPadF64 = 3.52;

// Execute cycles of Rader at prime p: two inner transforms of p-1 plus the per-element passes.
template<typename T>
[[nodiscard]] inline double rader_model_cost(std::size_t p) {
    constexpr double a = sizeof(T) == 4 ? kRaderCycPerElementF32 : kRaderCycPerElementF64;
    return 2.0 * rader_inner_cyc<T>(p - 1) + a * double(p);
}

// Execute cycles of Bluestein on pad M: two FFTs plus the per-pad-element passes.
template<typename T>
[[nodiscard]] inline double bluestein_pad_exec_cost(std::size_t M) {
    constexpr double b = sizeof(T) == 4 ? kBluesteinCycPerPadF32 : kBluesteinCycPerPadF64;
    return 2.0 * fft_model_cyc<T>(M) + b * double(M);
}

// Execute cycles of Bluestein at n, on the pad its plan runs.
template<typename T>
[[nodiscard]] inline double bluestein_exec_cost(std::size_t n) {
    return bluestein_pad_exec_cost<T>(bluestein_pick_pad<T>(n));
}

// Fitted, no counted form holds: one-shot build cycles per element outside the counted FFT.
// Least squares on relative error over measured fresh plans, f32 and f64, AVX-512 and AVX2.
// Rader per inner element: generator powers, bhat, inner plan; a four_step plan adds its twiddle
// table. Bluestein per pad element: a scalar part plus a W-lane vector part.
inline constexpr double kRaderBuildPerElementDif = 53.0;
inline constexpr double kRaderBuildPerElementFourStep = 327.1;
inline constexpr double kBluesteinBuildPerPad = 9.85;
inline constexpr double kBluesteinBuildPerPadVector = 50.3;

// Build cycles of Rader at prime p: the per-element passes plus the bhat transform.
template<typename T>
[[nodiscard]] inline double rader_build_cost(std::size_t p) {
    const std::size_t L = p - 1;
    const double rho = rader_pick_inner(L) == rader_inner_kind::four_step
                           ? kRaderBuildPerElementFourStep
                           : kRaderBuildPerElementDif;
    return rho * double(L) + rader_inner_cyc<T>(L);
}

// Build cycles of Bluestein on pad M: the per-pad-element passes plus the kernel transform.
template<typename T>
[[nodiscard]] inline double bluestein_pad_build_cost(std::size_t M) {
    constexpr double W = double(xsimd::batch<T>::size);
    return (kBluesteinBuildPerPad + kBluesteinBuildPerPadVector / W) * double(M)
           + fft_model_cyc<T>(M);
}

// Build cycles of Bluestein at n, on the pad its plan runs.
template<typename T>
[[nodiscard]] inline double bluestein_build_cost(std::size_t n) {
    return bluestein_pad_build_cost<T>(bluestein_pick_pad<T>(n));
}

// bluestein_pick_pad returns the smooth pad or the power of two, and its two chain scores cost
// more than the rest of this test. A Rader cost outside the Bluestein costs at the two pads
// gives the same answer at either pad, so only a cost between them runs the pick.
template<typename T>
[[nodiscard]] inline bool rader_beats_bluestein(std::size_t p, bool with_build = false) {
    const double r = rader_model_cost<T>(p) + (with_build ? rader_build_cost<T>(p) : 0.0);
    const auto blue = [with_build](std::size_t M) {
        return bluestein_pad_exec_cost<T>(M) + (with_build ? bluestein_pad_build_cost<T>(M) : 0.0);
    };
    const double smooth = blue(bluestein_choose_pad(p)), pow2 = blue(bit_ceil(2 * p - 1));
    if (r < (std::min)(smooth, pow2)) return true;
    if (r >= (std::max)(smooth, pow2)) return false;
    return r < blue(bluestein_pick_pad<T>(p));
}

template<typename T>
class rader_plan {
public:
    rader_plan(std::size_t p, bool is_forward) {
        m.p = p;
        m.L = p - 1;
        const std::size_t g = ct_primitive_root(p);

        m.gpow.resize(m.L);
        m.ginvpow.resize(m.L);
        // gpow[q] = g^q mod p by one modular multiply per entry. For p < 2^32 the product
        // fits one word and mu = floor(2^64/p)+1 estimates its quotient to at most one
        // above the true one, so one correction returns the exact residue at multiply cost;
        // ct_mul_mod's hardware divide per entry dominated the rader ctor at r2c 97.
        // Larger mods and 32-bit words keep the divide.
        const std::size_t mu = (sizeof(std::size_t) == 8 && p < (std::size_t{1} << 32))
                                   ? ~std::size_t{0} / p + 1
                                   : 0;
        const auto mul_mod = [p, mu](std::size_t a, std::size_t b) {
            if (mu == 0) return ct_mul_mod(a, b, p);
            const std::size_t prod = a * b;
            std::size_t q = portable_trig::turns_memo::mul_hi(prod, mu);
            if (q != 0) --q;  // q <= true quotient, so the residue below needs no wrap
            const std::size_t r = prod - q * p;
            return r >= p ? r - p : r;
        };
        m.gpow[0] = 1 % p;
        for (std::size_t q = 1; q < m.L; ++q) m.gpow[q] = mul_mod(m.gpow[q - 1], g);
        for (std::size_t q = 0; q < m.L; ++q) m.ginvpow[q] = m.gpow[(m.L - q) % m.L];

        m.inner = rader_pick_inner(m.L);
        if (m.inner == rader_inner_kind::iterative_dif) {
            m.inner_tw = build_dif_twiddle_set<T>(m.L, nullptr);
        } else if (m.inner == rader_inner_kind::four_step) {
            m.inner_split = choose_four_step_split_exec<T>(m.L);
            m.inner_fs_fwd = build_four_step_twiddles<T, true>(m.inner_split.n1, m.inner_split.n2);
            m.inner_fs_inv = build_four_step_twiddles<T, false>(m.inner_split.n1, m.inner_split.n2);
        }

        std::vector<std::complex<T>> bp(m.L);
        portable_trig::turns_memo memo;
        for (std::size_t j = 0; j < m.L; ++j) {
            const std::size_t ee = m.ginvpow[j];
            const auto [sn, cs] = portable_trig::sincos_turns(ee, p, is_forward, &memo);
            bp[j] = std::complex<T>(static_cast<T>(cs), static_cast<T>(sn));
        }
        run_inner<true>(bp.data());
        m.bhat = std::move(bp);
    }

    void execute(const std::complex<T>* in, std::complex<T>* out) const {
        const std::complex<T> x0 = in[0];

        soa_scratch<T, 1> scratch(2 * m.L);
        auto* const a = reinterpret_cast<std::complex<T>*>(scratch.buf(0));
        // One gathered value stays in a register: the sum never reloads a stored pair.
        // 4 = unroll depth: an upper bound of the FP add latency in cycles (tier-dependent,
        // not queried), so no add waits on its own chain. A deeper unroll than the latency
        // only costs registers; the tail loop keeps every m.L correct.
        std::complex<T> s0 = x0, s1{}, s2{}, s3{};
        std::size_t q = 0;
        for (; q + 4 <= m.L; q += 4) {
            const std::complex<T> v0 = in[m.gpow[q]];
            const std::complex<T> v1 = in[m.gpow[q + 1]];
            const std::complex<T> v2 = in[m.gpow[q + 2]];
            const std::complex<T> v3 = in[m.gpow[q + 3]];
            a[q] = v0;
            a[q + 1] = v1;
            a[q + 2] = v2;
            a[q + 3] = v3;
            s0 += v0;
            s1 += v1;
            s2 += v2;
            s3 += v3;
        }
        for (; q < m.L; ++q) {
            const std::complex<T> v = in[m.gpow[q]];
            a[q] = v;
            s0 += v;
        }

        run_inner<true>(a);
        for (std::size_t k = 0; k < m.L; ++k)
            a[k] *= m.bhat[k];
        run_inner<false>(a);

        out[0] = (s0 + s1) + (s2 + s3);
        // 4 = the same unroll depth: four ginvpow walks and four add-store pairs in flight,
        // so the index load that feeds each store address overlaps the other three.
        std::size_t mm = 0;
        for (; mm + 4 <= m.L; mm += 4) {
            out[m.ginvpow[mm]] = x0 + a[mm];
            out[m.ginvpow[mm + 1]] = x0 + a[mm + 1];
            out[m.ginvpow[mm + 2]] = x0 + a[mm + 2];
            out[m.ginvpow[mm + 3]] = x0 + a[mm + 3];
        }
        for (; mm < m.L; ++mm)
            out[m.ginvpow[mm]] = x0 + a[mm];
    }

    [[nodiscard]] std::size_t size() const noexcept { return m.p; }

private:
    struct State {
        std::size_t p = 0, L = 0;
        rader_inner_kind inner = rader_inner_kind::codelet;
        std::vector<std::size_t> gpow, ginvpow;
        std::vector<std::complex<T>> bhat;
        dif_twiddle_set<T> inner_tw;
        four_step_split inner_split{};
        std::vector<std::complex<T>> inner_fs_fwd, inner_fs_inv;
    } m;

    template<bool Forward>
    void run_inner(std::complex<T>* buf) const {
        if (m.inner == rader_inner_kind::codelet) {
            codelet_dispatch<T, Forward>(buf, buf, m.L);
            if constexpr (!Forward) scale_inplace(buf, m.L, T(1) / T(m.L));
        } else if (m.inner == rader_inner_kind::iterative_dif) {
            dif_execute_in_place<T>(Forward, buf, buf, m.L, m.inner_tw,
                                    Forward ? T(1) : T(1) / T(m.L));
        } else {
            std::vector<std::complex<T>> G(m.L);
            if constexpr (Forward)
                four_step_execute<T, true>(buf, buf, m.inner_split.n1, m.inner_split.n2,
                                           m.inner_fs_fwd.data(), G.data());
            else
                four_step_execute<T, false>(buf, buf, m.inner_split.n1, m.inner_split.n2,
                                            m.inner_fs_inv.data(), G.data());
            if constexpr (!Forward) scale_inplace(buf, m.L, T(1) / T(m.L));
        }
    }
};

}
}
