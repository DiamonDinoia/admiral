
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <admiral/admiral.hpp>
#include <admiral/detail/bluestein.hpp>
#include <admiral/detail/four_step_large.hpp>
#include <admiral/detail/plan.hpp>
#include <admiral/detail/rader.hpp>

#include "utils/reference.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <vector>

using namespace Catch::Matchers;

// Forward, then inverse at 1 / N, and require the round trip to match. Returns the spectrum.
template<typename T>
std::vector<std::complex<T>> round_trip_spectrum(const std::vector<std::complex<T>>& in) {
    const std::size_t N = in.size();
    std::vector<std::complex<T>> spec(N), recov(N);
    admiral::plan<T>(N).forward(in.data(), spec.data());
    admiral::plan<T>(N).inverse(spec.data(), recov.data(), admiral::detail::inv_extent<T>(N));
    require_close(in, recov, fft_tol<T>(4));
    return spec;
}

TEMPLATE_TEST_CASE("exhaustive integer-N round-trip and forward vs naive DFT",
                   "[coverage][sweep]", float, double) {
    using T = TestType;
    for (std::size_t N = 2; N <= 512; ++N) {
        const auto in = make_signal<T>(N);

        std::vector<std::complex<T>> spec(N), recov(N);
        admiral::plan<T>(in.size()).forward(in.data(), spec.data());
        admiral::plan<T>(spec.size())
            .inverse(spec.data(), recov.data(), admiral::detail::inv_extent<T>(N));
        INFO("round-trip N=" << N);
        require_close(in, recov, fft_tol<T>(2));

        const auto ref = reference_dft<T>(in, true);
        INFO("vs-naive N=" << N);
        require_close(spec, ref, fft_tol<T>());
    }
}

TEMPLATE_TEST_CASE("known-answer impulse and DC", "[coverage][known]", float, double) {
    using T = TestType;
    const std::array<std::size_t, 14> sizes = {1, 2, 3, 5, 7, 8, 12, 16, 60, 64, 67, 120, 128, 251};
    for (std::size_t N : sizes) {
        INFO("N=" << N);

        {
            std::vector<std::complex<T>> x(N, std::complex<T>(0, 0));
            x.at(0) = std::complex<T>(1, 0);
            std::vector<std::complex<T>> X(N);
            admiral::plan<T>(x.size()).forward(x.data(), X.data());
            require_close(X, std::vector<std::complex<T>>(N, std::complex<T>(1, 0)), fft_tol<T>());
        }

        {
            std::vector<std::complex<T>> x(N, std::complex<T>(T(2), T(0)));
            std::vector<std::complex<T>> X(N);
            admiral::plan<T>(x.size()).forward(x.data(), X.data());
            std::vector<std::complex<T>> want(N, std::complex<T>(0, 0));
            want.at(0) = std::complex<T>(T(2) * T(N), T(0));
            require_close(X, want, fft_tol<T>());
        }
    }
}

TEST_CASE("large-N round-trip (terminal DIF and deep Bluestein)", "[coverage][large]") {
    using T = double;
    for (std::size_t N : {std::size_t{8192}, std::size_t{16384}, std::size_t{32768},
                          std::size_t{65536}, std::size_t{8191}, std::size_t{65537},
                          std::size_t{16807}, std::size_t{880}}) {
        INFO("N=" << N);
        const auto in = make_signal<T>(N);
        require_parseval<T>(in, round_trip_spectrum<T>(in), N);
    }
}

TEST_CASE("the Bluestein pad is the least 7-smooth multiple of 32 that holds the convolution",
          "[coverage][bluestein]") {
    const auto smooth = [](std::size_t p) {
        for (const std::size_t f : {2u, 3u, 5u, 7u})
            while (p % f == 0)
                p /= f;
        return p == 1;
    };
    for (std::size_t n = 2; n < 200000; n += 1 + n / 64) {
        std::size_t pad = 32;
        while (pad < 2 * n - 1 || !smooth(pad))
            pad += 32;
        CAPTURE(n);
        REQUIRE(admiral::detail::bluestein_choose_pad(n) == pad);
    }
}

TEST_CASE("Bluestein pad on the six-step delegate", "[coverage][large][bluestein]") {
    using T = double;
    using admiral::detail::bluestein_choose_pad;
    using admiral::detail::bluestein_plan;
    // Pads 1048576 and 802816: under this line the first takes the six-step and the second the dif
    // chain. The route census pins both inner routes.
    const admiral::detail::large_route_serial_override_scope pin(12 << 20, 0);
    for (std::size_t n : {std::size_t{524287}, std::size_t{401407}}) {
        INFO("n=" << n << " pad=" << bluestein_choose_pad(n));
        bluestein_plan<T> fwd(n, true), inv(n, false);
        const T one = T(1), invn = T(1) / T(n);

        {
            std::vector<std::complex<T>> x(n, {0, 0});
            x.at(0) = {1, 0};
            for (bool f : {true, false}) {
                std::vector<std::complex<T>> X(n);
                (f ? fwd : inv).execute(x.data(), X.data(), f ? one : invn);
                require_close(X, std::vector<std::complex<T>>(n, {f ? one : invn, 0}),
                              fft_tol<T>(64));
            }
        }
        for (bool f : {true, false}) {
            constexpr std::size_t k0 = 17;
            std::vector<std::complex<T>> x(n);
            for (std::size_t mm = 0; mm < n; ++mm) {
                x[mm] = unit_phasor<T>((f ? 1 : -1) * turn_fraction(k0, mm, n));
                if (f) x[mm] /= T(n);
            }
            std::vector<std::complex<T>> X(n), want(n, {0, 0});
            want.at(k0) = {1, 0};
            (f ? fwd : inv).execute(x.data(), X.data(), f ? one : invn);
            INFO("tone forward=" << f);
            require_close(X, want, fft_tol<T>(64));
        }
        const auto in = make_signal<T>(n);
        std::vector<std::complex<T>> spec(n), recov(n);
        fwd.execute(in.data(), spec.data(), one);
        inv.execute(spec.data(), recov.data(), invn);
        require_close(in, recov, fft_tol<T>(64));
        require_parseval<T>(in, spec, n, 64.0);
    }
}

TEST_CASE("Public large gate requires a large power of two or a balanced split",
          "[coverage][large]") {
    using admiral::detail::plan_impl;
    // The route-name assertions read the fallback serial lines; the probed line is process
    // state this case must not see (W=16 f32 and SPR-class f64 probes can reject 32 MiB).
    const admiral::detail::large_route_serial_override_scope pin(12 << 20, (16 << 20) - 1);
    REQUIRE(std::string(plan_impl<double>(787500, true).route_name()) == "iterative_dif");
    REQUIRE(std::string(plan_impl<double>(1310720, true).route_name()) == "iterative_dif");
    REQUIRE(std::string(plan_impl<double>(2621440, true).route_name()) == "four_step_large");
    REQUIRE(std::string(plan_impl<double>(787500, true, 16).route_name()) == "iterative_dif");
    REQUIRE(std::string(plan_impl<double>(810000, true, 16).route_name()) == "four_step_large");
    REQUIRE(std::string(plan_impl<float>(4194304, true).route_name()) == "four_step_large");
    REQUIRE(std::string(plan_impl<float>(1048576, true).route_name()) == "iterative_dif");

    for (std::size_t N : {std::size_t{787500}, std::size_t{2621440}}) {
        INFO("N=" << N);
        const auto in = make_signal<double>(N);
        require_parseval<double>(in, round_trip_spectrum<double>(in), N);
    }
    {
        constexpr std::size_t N = 4194304;
        const auto in = make_signal<float>(N);
        require_parseval<float>(in, round_trip_spectrum<float>(in), N);
    }
}

TEST_CASE("f32 small-ido pass cover", "[coverage][small_ido]") {
    using T = float;
    for (std::size_t N : {std::size_t{13312}, std::size_t{33000}, std::size_t{33075}}) {
        INFO("N=" << N);
        const auto in = make_signal<T>(N);
        require_parseval<T>(in, round_trip_spectrum<T>(in), N);
    }
}

// The 2..512 sweep does not reach 640 and 768, and no other test compares them with the naive DFT.
TEST_CASE("f32 sizes 640 and 768 round-trip and match the naive DFT", "[coverage]") {
    using T = float;
    for (std::size_t N : {std::size_t{640}, std::size_t{768}}) {
        INFO("N=" << N);
        const auto in = make_signal<T>(N);
        require_close(round_trip_spectrum<T>(in), reference_dft<T>(in, true), fft_tol<T>());
    }
}

TEMPLATE_TEST_CASE("Rader prime with a dif inner transform", "[coverage][rader]", float, double) {
    using T = TestType;
    using namespace admiral::detail;
    // 70 inputs leave a rest after the full vectors.
    for (const std::size_t p : {71u, 97u})
        for (const bool fwd : {true, false}) {
            INFO("p=" << p << " forward=" << fwd);
            const auto in = make_signal<T>(p);
            rader_plan<T> plan(p, fwd);
            std::vector<std::complex<T>> out(p);
            plan.execute(in.data(), out.data());
            require_close(out, reference_dft<T>(in, fwd), fft_tol<T>());
        }
}
