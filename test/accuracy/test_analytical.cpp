#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "utils/reference.hpp"

#include <admiral/admiral.hpp>
#include <admiral/detail/math.hpp>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

using namespace Catch::Matchers;

namespace {

template<typename T>
std::vector<std::complex<T>> spectrum_of(const std::vector<std::complex<T>>& in) {
    std::vector<std::complex<T>> out(in.size());
    admiral::plan<T>(in.size()).forward(in.data(), out.data());
    return out;
}

template<typename T>
std::vector<std::complex<T>> delta(std::size_t N, std::size_t at, T height) {
    std::vector<std::complex<T>> v(N, std::complex<T>(T(0), T(0)));
    v[at] = std::complex<T>(height, T(0));
    return v;
}

}

TEMPLATE_TEST_CASE("FFT analytical: delta, constant, tone", "[fft][analytical]", float, double) {
    using T = TestType;
    constexpr std::size_t N = 64;
    const double tol = fft_tol<T>();

    require_close(spectrum_of(delta<T>(N, 0, T(1))),
                  std::vector<std::complex<T>>(N, std::complex<T>(T(1), T(0))), tol);

    require_close(spectrum_of(std::vector<std::complex<T>>(N, std::complex<T>(T(1), T(0)))),
                  delta<T>(N, 0, T(N)), tol);

    constexpr std::size_t k = 5;
    std::vector<std::complex<T>> tone(N);
    for (std::size_t n = 0; n < N; ++n) tone[n] = unit_phasor<T>(turn_fraction(k, n, N));
    require_close(spectrum_of(tone), delta<T>(N, k, T(N)), tol);
}

TEMPLATE_TEST_CASE("FFT analytical: Gaussian spectrum matches its closed form",
                   "[fft][analytical]", float, double) {
    using T = TestType;
    const std::size_t N = 128;
    const T sigma = T(N) / T(16);
    std::vector<std::complex<T>> input(N);
    for (std::size_t n = 0; n < N; ++n) {
        const T t = T(n) - T(N) / T(2);
        input[n] = {std::exp(-t * t / (T(2) * sigma * sigma)), T(0)};
    }

    std::vector<std::complex<T>> output(N);
    admiral::plan<T>(input.size()).forward(input.data(), output.data());

    const T peak = sigma * std::sqrt(T(2) * admiral::detail::numbers::pi_v<T>);
    constexpr T kPeakRelTol = T(50);
    for (std::size_t k = 0; k <= N / 2; ++k) {
        const T kk = T(2) * admiral::detail::numbers::pi_v<T> * sigma * T(k) / T(N);
        const T want = ((k & 1) ? T(-1) : T(1)) * peak * std::exp(-kk * kk / T(2));
        if (std::abs(want) < peak * T(1e-30)) break;
        REQUIRE(std::abs(output[k] - want)
                <= kPeakRelTol * std::numeric_limits<T>::epsilon() * peak);
        REQUIRE(std::abs(output[k] - std::conj(output[(N - k) % N]))
                <= kPeakRelTol * std::numeric_limits<T>::epsilon() * peak);
    }
}

TEMPLATE_TEST_CASE("FFT round-trip with scaled tolerance", "[fft][roundtrip][analytical]", float, double) {
    using T = TestType;
    auto test_roundtrip = [](std::size_t N) {
        const double tolerance = fft_tol<T>();

        std::vector<std::complex<T>> input(N);
        for (std::size_t i = 0; i < N; ++i) {
            T t = T(i) / T(N);
            input[i] = std::complex<T>(
                std::sin(T(2) * admiral::detail::numbers::pi_v<T> * t * T(3)) + T(0.5) * std::cos(T(2) * admiral::detail::numbers::pi_v<T> * t * T(7)),
                std::cos(T(2) * admiral::detail::numbers::pi_v<T> * t * T(5)) + T(0.3) * std::sin(T(2) * admiral::detail::numbers::pi_v<T> * t * T(11))
            );
        }

        std::vector<std::complex<T>> original = input;

        std::vector<std::complex<T>> freq(N);
        admiral::plan<T>(input.size()).forward(input.data(), freq.data());

        std::vector<std::complex<T>> recovered(N);
        admiral::plan<T>(freq.size())
            .inverse(freq.data(), recovered.data(), admiral::detail::inv_extent<T>(N));

        require_close(original, recovered, tolerance);
    };

    SECTION("Size 16") { test_roundtrip(16); }
    SECTION("Size 64") { test_roundtrip(64); }
    SECTION("Size 256") { test_roundtrip(256); }
    SECTION("Size 1024") { test_roundtrip(1024); }
}

TEMPLATE_TEST_CASE("FFT convolution theorem", "[fft][analytical][properties]", float, double) {
    using T = TestType;
    const std::size_t N = 32;
    const double tolerance = fft_tol<T>(10);

    std::vector<std::complex<T>> x(N), y(N);
    for (std::size_t i = 0; i < N; ++i) {
        x[i] = {std::sin(T(i) * T(0.2)), T(0)};
        y[i] = {std::cos(T(i) * T(0.3)), T(0)};
    }

    std::vector<std::complex<T>> conv_time(N, {T(0), T(0)});
    for (std::size_t n = 0; n < N; ++n) {
        for (std::size_t m = 0; m < N; ++m) {
            conv_time[n] += x[m] * y[(n - m + N) % N];
        }
    }

    std::vector<std::complex<T>> X(N), Y(N);
    admiral::plan<T>(x.size()).forward(x.data(), X.data());
    admiral::plan<T>(y.size()).forward(y.data(), Y.data());

    std::vector<std::complex<T>> XY(N);
    for (std::size_t i = 0; i < N; ++i) {
        XY[i] = X[i] * Y[i];
    }

    std::vector<std::complex<T>> conv_freq(N);
    admiral::plan<T>(XY.size()).inverse(XY.data(), conv_freq.data(),
                                        admiral::detail::inv_extent<T>(N));

    require_close(conv_time, conv_freq, tolerance);
}

TEMPLATE_TEST_CASE("FFT time shift property", "[fft][analytical][properties]", float, double) {
    using T = TestType;
    const std::size_t N = 32;
    const std::size_t shift = 5;
    const double tolerance = fft_tol<T>(10);

    std::vector<std::complex<T>> x(N);
    for (std::size_t i = 0; i < N; ++i) {
        x[i] = {std::sin(T(i) * T(0.3)) + std::cos(T(i) * T(0.7)), T(0)};
    }

    std::vector<std::complex<T>> x_shifted(N);
    for (std::size_t i = 0; i < N; ++i) {
        x_shifted[i] = x[(i + N - shift) % N];
    }

    std::vector<std::complex<T>> X(N), X_shifted(N);
    admiral::plan<T>(x.size()).forward(x.data(), X.data());
    admiral::plan<T>(x_shifted.size()).forward(x_shifted.data(), X_shifted.data());

    std::vector<std::complex<T>> X_phase_shifted(N);
    for (std::size_t k = 0; k < N; ++k) {
        X_phase_shifted[k] = X[k] * unit_phasor<T>(-turn_fraction(shift, k, N));
    }

    require_close(X_shifted, X_phase_shifted, tolerance);
}

TEMPLATE_TEST_CASE("FFT symmetry for real signals", "[fft][analytical][properties]", float, double) {
    using T = TestType;
    const std::size_t N = 64;

    std::vector<std::complex<T>> input(N);
    for (std::size_t i = 0; i < N; ++i) {
        input[i] = {std::sin(T(i) * T(0.2)) + std::cos(T(i) * T(0.5)), T(0)};
    }

    std::vector<std::complex<T>> output(N);
    admiral::plan<T>(input.size()).forward(input.data(), output.data());

    std::vector<std::complex<T>> mirrored(N);
    for (std::size_t k = 0; k < N; ++k) mirrored[k] = std::conj(output[(N - k) % N]);
    require_close(output, mirrored, fft_tol<T>());
}
