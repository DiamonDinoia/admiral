#pragma once

// Four-step FFT: factor N = N1*N2, transpose, row DFTs, twiddle twist, column DFTs.
// Bailey, FFTs in External or Hierarchical Memory, J. Supercomputing 4 (1990) 23.

#include <complex>
#include <cstddef>
#include <vector>

#include "codelet.hpp"
#include "math.hpp"
#include "portable_trig.hpp"
#include "simd_swizzle.hpp"

namespace admiral {
namespace detail {

struct four_step_split {
    std::size_t n1 = 0;
    std::size_t n2 = 0;
    [[nodiscard]] constexpr bool valid() const { return n1 != 0 && n2 != 0; }
};

inline constexpr double kStridePenaltyF32 = 8.0;
inline constexpr double kStridePenaltyF64 = 4.0;
inline constexpr std::size_t kStrideSatF32 = 12;
inline constexpr std::size_t kStrideSatF64 = 10;

template<typename T>
[[nodiscard]] inline four_step_split choose_four_step_split_exec(std::size_t N) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr double lam =
        sizeof(T) == 4 ? kStridePenaltyF32 : (W >= 4 ? kStridePenaltyF64 : 0.0);
    constexpr std::size_t L = sizeof(T) == 4 ? kStrideSatF32 : kStrideSatF64;
    four_step_split best{};
    double best_cost = -1.0;
    for (std::size_t n1 = 2; n1 * n1 <= N; ++n1) {
        if (N % n1 != 0)
            continue;
        const std::size_t n2 = N / n1;
        if (n1 > kFourStepLeafMax || n2 > kFourStepLeafMax || !is_codelet_catalog(n1) ||
            !is_codelet_catalog(n2))
            continue;
        const double stride = double(std::min(n1, L) + std::min(n2, L));
        const double c = double(n1) * gate_leaf_cyc(n2) + double(n2) * gate_leaf_cyc(n1) +
                         lam * double(N) * stride;
        if (best_cost < 0.0 || c < best_cost) {
            best_cost = c;
            best = {n1, n2};
        }
    }
    return best;
}

// The leaf filter, not the price, decides validity, so any T answers it.
[[nodiscard]] inline bool four_step_supported(std::size_t N) {
    return N > kFourStepLeafMax && choose_four_step_split_exec<double>(N).valid();
}

inline constexpr double kFourStepGateF32Wide = 0.54;
inline constexpr double kFourStepGateF32 = 0.74;
inline constexpr double kFourStepGateF32Narrow = 0.885;
inline constexpr double kFourStepGateF64Wide = 0.95;
inline constexpr double kFourStepGateF64Narrow = 1.10;

template<typename T>
[[nodiscard]] inline bool four_step_beats_bluestein(std::size_t N) {
    const four_step_split sp = choose_four_step_split_exec<T>(N);
    if (!sp.valid()) return false;
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr double ratio =
        sizeof(T) == 4
            ? (W >= 16 ? kFourStepGateF32Wide : W >= 8 ? kFourStepGateF32 : kFourStepGateF32Narrow)
            : (W >= 8 ? kFourStepGateF64Wide : kFourStepGateF64Narrow);
    const double leaf = double(sp.n1) * gate_leaf_cyc(sp.n2) +
                        double(sp.n2) * gate_leaf_cyc(sp.n1);
    return leaf < ratio * bluestein_model_cost(N);
}

template<typename T, bool Forward>
[[nodiscard]] inline std::vector<std::complex<T>> build_four_step_twiddles(std::size_t N1,
                                                                           std::size_t N2) {
    const std::size_t N = N1 * N2;
    std::vector<std::complex<T>> tw(N);
    for (std::size_t n1 = 0; n1 < N1; ++n1) {
        for (std::size_t k2 = 0; k2 < N2; ++k2) {
            const auto [sn, cs] = portable_trig::sincos_turns<Forward>(n1 * k2, N);
            tw[n1 * N2 + k2] = std::complex<T>(static_cast<T>(cs), static_cast<T>(sn));
        }
    }
    return tw;
}

template<typename T, bool Forward>
void four_step_execute(const std::complex<T>* in, std::complex<T>* out,
                       std::size_t N1, std::size_t N2,
                       const std::complex<T>* tw, std::complex<T>* G) {
    std::complex<T> tmp[kFourStepLeafMax];

    for (std::size_t n1 = 0; n1 < N1; ++n1) {
        for (std::size_t n2 = 0; n2 < N2; ++n2) tmp[n2] = in[n2 * N1 + n1];
        codelet_dispatch<T, Forward>(tmp, tmp, N2);
        std::complex<T>* Grow = G + n1 * N2;
        const std::complex<T>* twrow = tw + n1 * N2;
        for (std::size_t k2 = 0; k2 < N2; ++k2) Grow[k2] = tmp[k2] * twrow[k2];
    }

    for (std::size_t k2 = 0; k2 < N2; ++k2) {
        for (std::size_t n1 = 0; n1 < N1; ++n1) tmp[n1] = G[n1 * N2 + k2];
        codelet_dispatch<T, Forward>(tmp, tmp, N1);
        for (std::size_t k1 = 0; k1 < N1; ++k1) out[k1 * N2 + k2] = tmp[k1];
    }
}
}
}
