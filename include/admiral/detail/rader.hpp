#pragma once

// Prime N as a cyclic convolution of length N-1 over the multiplicative group mod N.
// Rader, Proc. IEEE 56 (1968) 1107: DFTs when the number of data samples is prime.

#include "cxx_compat.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>
#include <vector>

#include "bluestein.hpp"
#include "ct_math.hpp"
#include "dif_driver.hpp"
#include "math.hpp"
#include "portable_trig.hpp"
#include "scratch.hpp"
#include "twiddles.hpp"
#include "vecpass.hpp"

namespace admiral {
namespace detail {

// The inner transform of length p - 1 is a codelet or a dif chain.
[[nodiscard]] inline bool rader_supported(std::size_t p) {
    return !is_codelet_catalog(p) && ct_is_prime(p) &&
           (is_codelet_catalog(p - 1) || is_11_smooth(p - 1));
}

// Fitted, no counted form holds: cycles per W-lane vector per octave of a dif FFT. The median of
// the Bluestein pads, f32 and f64, AVX-512 and AVX2 builds. It under-prices the dif Rader inner at
// AVX-512. line_work_cyc reads its octave rate off the length-64 codelet, not the dif route.
// Cycles. measured: SPR, 2026-12-04.
inline constexpr double kDifCycPerVectorOctave = 3.65;

// The added share of that price for each octave of the FFT past kResidentBytes. Without it
// Bluestein takes lengths such as 62001 = 3x83x3x83, where the chain is up to 3.6 times faster.
// measured: Icelake, Genoa and Rome, 2026-12-24, both routes at 231 lengths up to 262144. 0.15 to
// 0.4 pick about as well.
inline constexpr double kDifCacheOctave = 0.25;

// Cycles for one FFT of length n: the catalog codelet, else the dif (or six-step) n log2 n law.
// shortcut: the catalog table is one ISA with no 1/W term, so a codelet inner or pad is mispriced
// on other ISAs; refit the table per ISA when a codelet length decides a prime route.
template<typename T>
[[nodiscard]] inline double fft_model_cyc(std::size_t n) {
    if (is_codelet_catalog(n)) return leaf_cost_cyc<T>(n);
    constexpr double W = double(xsimd::batch<T>::size);
    const double past = std::log2(double(2u * sizeof(T) * n) / double(kResidentBytes));
    return kDifCycPerVectorOctave * double(n) / W * std::log2(double(n)) *
           (1.0 + kDifCacheOctave * std::max(0.0, past));
}

// Cycles per W elements for the passes of a convolution outside its FFTs: the two chirp products
// and the pointwise product. Without it Bluestein takes lengths where the dif chain is faster.
// measured: Rome, Icelake and Genoa, 2026-12-24, both routes at 1400 to 2300 lengths up to 262016
// for each CPU and type. 20 to 28 pick about as well.
inline constexpr double kConvolutionCycPerVector = 24.0;

// Cycles of a cyclic convolution by two FFTs of length m. The build adds the tables and the FFT of
// the kernel.
template<typename T>
[[nodiscard]] inline double convolution_cost(std::size_t m, bool with_build) {
    constexpr double W = double(xsimd::batch<T>::size);
    const double fft = fft_model_cyc<T>(m);
    const double run = 2.0 * fft + kConvolutionCycPerVector * double(m) / W;
    return with_build ? run + fft + kBuildCycPerElement * double(m) : run;
}

template<typename T>
[[nodiscard]] inline double rader_cost(std::size_t p, bool with_build = false) {
    return convolution_cost<T>(p - 1, with_build);
}

template<typename T>
[[nodiscard]] inline double bluestein_cost(std::size_t n, bool with_build = false) {
    return convolution_cost<T>(bluestein_choose_pad(n), with_build);
}

template<typename T>
class rader_plan {
    friend struct route_census_access; // the route census test reads the route state
public:
    rader_plan(std::size_t p, bool is_forward) {
        m.p = p;
        m.L = p - 1;
        const std::size_t g = ct_primitive_root(p);

        m.gpow.resize(m.L);
        m.ginvpow.resize(m.L);
        powmod_table(g, p, m.gpow.data(), m.L);
        // g^-q = g^(L-q): a branch, not % L, which costs a hardware divide per entry.
        for (std::size_t q = 0; q < m.L; ++q) m.ginvpow[q] = m.gpow[q == 0 ? 0 : m.L - q];

        if (!is_codelet_catalog(m.L))
            m.inner_tw = build_dif_twiddle_set<T>(m.L, nullptr);

        std::vector<std::complex<T>> bp(m.L);
        turns_fill(p, is_forward, m.L, [&](std::size_t j) { return m.ginvpow[j]; }, bp.data());
        run_inner<true>(bp.data());
        scale_inplace(bp.data(), m.L, T(1) / T(m.L));
        m.bhat = std::move(bp);
    }

    void execute(const std::complex<T>* in, std::complex<T>* out) const {
        using V = xsimd::batch<T>;
        constexpr std::make_index_sequence<sizeof(V) / sizeof(double)> each{};
        const std::complex<T> x0 = in[0];

        soa_scratch<T, 1> scratch(2 * m.L);
        T* const raw = scratch.buf(0);
        auto* const a = reinterpret_cast<std::complex<T>*>(raw);
        std::size_t q = 0;
        for (; q + V::size / 2 <= m.L; q += V::size / 2)
            load_spread<V>(
                in, [ix = m.gpow.data() + q](std::size_t g) { return ix[g]; }, each)
                .store_aligned(raw + 2 * q);
        for (; q < m.L; ++q)
            a[q] = in[m.gpow[q]];

        run_inner<true>(a);
        out[0] = x0 + a[0];
        for (std::size_t k = 0; k < m.L; ++k)
            a[k] *= m.bhat[k];
        // Bin 0 of the product is in each output with the factor 1.
        a[0] += x0;
        run_inner<false>(a);
        for (std::size_t k = 0; k < m.L; ++k)
            out[m.ginvpow[k]] = a[k];
    }

    [[nodiscard]] std::size_t size() const noexcept { return m.p; }

private:
    struct State {
        std::size_t p = 0, L = 0;
        std::vector<std::size_t> gpow, ginvpow;
        std::vector<std::complex<T>> bhat; // times 1 / L
        dif_twiddle_set<T> inner_tw;
    } m;

    template<bool Forward>
    void run_inner(std::complex<T>* buf) const {
        if (is_codelet_catalog(m.L))
            codelet_dispatch<T, Forward>(buf, buf, m.L);
        else
            dif_execute_in_place<T>(Forward, buf, buf, m.L, m.inner_tw, T(1));
    }
};

}
}
