#pragma once

// Any N as a chirp-modulated convolution of length >= 2N-1, evaluated by a power-of-two FFT.
// Bluestein, IEEE Trans. AU-18 (1970) 451; Rabiner, Schafer and Rader, ibid. AU-17 (1969) 86.

#include "cache.hpp"
#include "cxx_compat.hpp"
#include <algorithm>
#include <complex>
#include <cstddef>
#include <optional>
#include <vector>

#include "dif_driver.hpp"
#include "four_step_large.hpp"
#include "base_cost_model.hpp"
#include "math.hpp"
#include "scratch.hpp"
#include "twiddles.hpp"
#include "portable_trig.hpp"

namespace admiral {
namespace detail {

// The Bluestein inner uses the `route_kind` that a standalone plan of the pad length and type T
// picks: the `route_kind::four_step_large` decision of plan.hpp (`select_route`), at the serial
// `nthreads` count the inner uses. One band is different. The probe races powers of two, and the
// pad is a smooth length that is not one. Above the probe floor, while three pads fit in the L3
// (the copy that the inner transforms and the scratch of iterative dif), the hardware decides.
// The six-step makes fewer passes through the L3 than iterative dif and runs more instructions.
// Iterative dif wins with registers narrower than 64 bytes. With wider registers the rule picks
// dif when at most kDifL3MaxCores physical cores share the L3. That bound is a calibration, not a
// cause. A fit of cycles = a * instructions + b * L2 lines describes both routes, and the core
// count is not a term. The winner depends on the pad: the six-step runs more instructions and
// moves fewer L2 lines. Above the bound the rule picks the six-step, and dif is still faster at
// more band pads on the measured hosts. The rule stays because dif in the whole band loses at
// some pads beyond the noise floor. A larger domain or an unknown one gets the six-step. No
// measurement covers the unknown case:
// Windows and x86 macOS report no core count. The rule takes the probed view as an argument, so a
// test can give it any topology.
// Cores per L3. measured: Genoa, Icelake, SPR, 2026-12-18.
inline constexpr std::size_t kDifL3MaxCores = 8;
// Bytes. measured: Genoa, Icelake, SPR, 2026-12-18.
inline constexpr std::size_t kBandMinRegisterBytes = 64;

[[nodiscard]] constexpr bool bluestein_band_six_step(std::size_t register_bytes,
                                                     const cache_bytes& cc) {
    return register_bytes >= kBandMinRegisterBytes &&
           (cc.l3_phys_cores == 0 || cc.l3_phys_cores > kDifL3MaxCores);
}

template<typename T>
class plan_impl;

// Pads. guess: no receipt.
inline constexpr std::size_t kBandPadsInL3 = 3;

template<typename T>
[[nodiscard]] bool bluestein_inner_six_step_admits(std::size_t pad, const cache_bytes& cc) {
    constexpr std::size_t elem = sizeof(std::complex<T>);
    const std::size_t bytes = pad * elem;
    if (bytes <= large_route_serial_min_bytes(elem) || kBandPadsInL3 * bytes >= cc.l3)
        return plan_impl<T>::large_route_admits(pad, 1);
    return bluestein_band_six_step(xsimd::batch<T>::arch_type::alignment(), cc) &&
           plan_impl<T>::large_shape_ok(pad, 1);
}

// Pick the Bluestein inner pad. The planner defaults to the first smooth pad
// (bluestein_choose_pad). This also weighs the power-of-two pad and adopts it when the
// planner's iterative-DIF cost ranks the power of two lower. Only sizes where a power of
// two genuinely wins change pad; every other size keeps its default smooth pad.
template<typename T>
[[nodiscard]] std::size_t bluestein_pick_pad(std::size_t size) {
    const std::size_t base = bluestein_choose_pad(size);
    const std::size_t pow2 = bit_ceil(2 * size - 1);
    if (pow2 == base) return base;
    const double base_cost = base_model::score<base_model::iterative_dif, T>(base);
    const double pow2_cost = base_model::score<base_model::iterative_dif, T>(pow2);
    return pow2_cost < base_cost ? pow2 : base;
}

template<typename T>
class bluestein_plan {
    friend struct route_census_access; // the route census test reads the route state
    struct M {
        std::size_t size;
        bool is_forward;
        std::size_t padded_size;
        std::vector<std::complex<T>> chirp;
        std::vector<std::complex<T>> kernel_fft;
        dif_twiddle_set<T> bl_dif;
        std::optional<four_step_large_plan<T>> six_fwd, six_inv;
    } m;

public:
    bluestein_plan(std::size_t size, bool is_forward)
        : m{size,
            is_forward,
            bluestein_pick_pad<T>(size),
            {},
            {},
            {},
            {},
            {}}
    {
        if (!is_codelet_catalog(m.padded_size)) {
            if (bluestein_inner_six_step_admits<T>(m.padded_size, cpu_cache())) {
                m.six_fwd.emplace(m.padded_size, true);
                m.six_inv.emplace(m.padded_size, false);
            } else {
                m.bl_dif = build_dif_twiddle_set<T>(m.padded_size);
            }
        }

        m.chirp.resize(m.size);
        // e steps through n * n mod 2N without a divide: the step 2n+1 is below 2N and e
        // stays below 2N, so the sum is under 4N and one conditional subtract wraps it.
        const std::size_t two_n = 2 * m.size;
        std::size_t e = 0;
        turns_fill(two_n, m.is_forward, m.size, [&](std::size_t n) {
            const std::size_t en = e;
            e += 2 * n + 1;
            if (e >= two_n) e -= two_n;
            return en;
        }, m.chirp.data());

        std::vector<std::complex<T>> kernel(std::max<std::size_t>(m.padded_size, 1));
        kernel[0] = std::conj(m.chirp[0]);
        for (std::size_t n = 1; n < m.size; ++n) {
            kernel[n] = std::conj(m.chirp[n]);
            kernel[m.padded_size - n] = std::conj(m.chirp[n]);
        }

        pad_fft<true>(span(kernel));
        m.kernel_fft = std::move(kernel);
    }

    void execute(const std::complex<T>* in, std::complex<T>* out, T fct) const {
        const std::size_t N = m.size;

        soa_scratch<T, 1> scratch(2 * m.padded_size);
        T* const raw = scratch.buf(0);
        auto* const a = reinterpret_cast<std::complex<T>*>(raw);
        for (std::size_t n = 0; n < N; ++n) {
            a[n] = in[n] * m.chirp[n];
        }
        std::fill(raw + 2 * N, raw + 2 * m.padded_size, T(0));

        const span buf{a, m.padded_size};
        pad_fft<true>(buf);

        for (std::size_t i = 0; i < m.padded_size; ++i) {
            a[i] *= m.kernel_fft[i];
        }

        pad_fft<false>(buf);

        if (fct == T(1)) {
            for (std::size_t n = 0; n < N; ++n) out[n] = a[n] * m.chirp[n];
        } else {
            for (std::size_t n = 0; n < N; ++n) out[n] = a[n] * m.chirp[n] * fct;
        }
    }

private:
    template<bool Forward>
    void pad_fft(span<std::complex<T>> buf) const {
        const std::size_t pad = m.padded_size;
        if (is_codelet_catalog(pad)) {
            codelet_dispatch<T, Forward>(buf.data(), buf.data(), pad);
            if constexpr (!Forward) scale_inplace(buf.data(), pad, T(1) / T(pad));
            return;
        }
        const auto& six = Forward ? m.six_fwd : m.six_inv;
        if (six) {
            six->execute(buf.data(), buf.data(), Forward ? T(1) : T(1) / T(pad));
            return;
        }
        dif_execute_in_place<T>(Forward, buf.data(), buf.data(), pad, m.bl_dif,
                                Forward ? T(1) : T(1) / T(pad));
    }
};

}
}
