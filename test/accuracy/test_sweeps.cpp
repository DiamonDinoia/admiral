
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
#include <limits>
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

// Above the probe floor, while three pads fit in the L3, the hardware alone admits the six-step
// inner: 64-byte registers and an L3 shared by more than kDifL3MaxCores cores, or by an
// unknown count. The rule takes the probed view, so synthetic topologies test each clause. Below
// the floor nothing admits the six-step, and past the L3 the probed line decides.
TEST_CASE("Bluestein inner route in the hardware band", "[bluestein][route]") {
    using T = double;
    using admiral::detail::bluestein_band_six_step;
    using admiral::detail::bluestein_inner_six_step_admits;
    using admiral::detail::cache_bytes;
    using admiral::detail::kDifL3MaxCores;
    using admiral::detail::large_route_serial_override_scope;
    const auto domain = [](std::size_t cores) {
        return cache_bytes{2 << 20, 32 << 20, cores, 32 << 10};
    };
    const std::size_t small = kDifL3MaxCores, large = kDifL3MaxCores + 1;
    CHECK(bluestein_band_six_step(64, domain(large)));
    CHECK(bluestein_band_six_step(64, domain(0)));
    CHECK_FALSE(bluestein_band_six_step(64, domain(small)));
    CHECK_FALSE(bluestein_band_six_step(64, domain(1)));
    CHECK_FALSE(bluestein_band_six_step(32, domain(large)));
    CHECK_FALSE(bluestein_band_six_step(32, domain(0)));
    CHECK_FALSE(bluestein_band_six_step(16, domain(large)));

    constexpr std::size_t elem = sizeof(std::complex<T>);
    const auto& cc = admiral::detail::cpu_cache();
    const bool six = bluestein_band_six_step(xsimd::batch<T>::arch_type::alignment(), cc);
    constexpr std::size_t below = std::size_t{1} << 16, band = 200704; // 1 MiB; 448 x 448
    std::size_t past = std::size_t{1} << 18;
    while (3 * past * elem < cc.l3)
        past *= 2;
    for (const std::size_t line : {std::size_t{1} << 20, std::numeric_limits<std::size_t>::max()}) {
        CAPTURE(line, cc.l3, cc.l3_phys_cores, six);
        const large_route_serial_override_scope pin(line, 0);
        CHECK_FALSE(bluestein_inner_six_step_admits<T>(below, cc));
        if (3 * band * elem < cc.l3)
            CHECK(bluestein_inner_six_step_admits<T>(band, cc) == six);
        CHECK(bluestein_inner_six_step_admits<T>(past, cc) == (line < past * elem));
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
    using admiral::detail::bluestein_inner_six_step_admits;
    using admiral::detail::bluestein_plan;
    using admiral::detail::plan_impl;
    // The test binary and the library each hold their own cached probe line. Under load
    // the two probes can disagree at pad 524288. Pin the line so both read the same value.
    const admiral::detail::large_route_serial_override_scope pin(12 << 20, 0);
    // Outside the hardware band the inner FFT of the Bluestein plan uses the `route_kind` that a
    // standalone plan of the pad length picks (six-step for `four_step_large`, serial when
    // `false`). Inside it, above the probe floor while three pads fit in the L3, the next case
    // holds.
    const std::size_t l3 = admiral::detail::cpu_cache().l3;
    const std::size_t floor =
        admiral::detail::large_route_serial_min_bytes(sizeof(std::complex<T>));
    // The last length makes three pads exceed the L3, so a host with a large L3 still runs one pad.
    std::size_t ran = 0;
    for (std::size_t n : {std::size_t{524287}, std::size_t{401407}, std::size_t{262143},
                          std::size_t{393749}, l3 / (3 * sizeof(std::complex<T>)) + 1}) {
        INFO("n=" << n << " pad=" << bluestein_choose_pad(n));
        const std::size_t pad = bluestein_choose_pad(n), bytes = pad * sizeof(std::complex<T>);
        if (bytes > floor && 3 * bytes < l3)
            continue;
        ++ran;
        const bool plan_large =
            std::string(plan_impl<T>(pad, true).route_name()) == std::string("four_step_large");
        REQUIRE(bluestein_inner_six_step_admits<T>(pad, admiral::detail::cpu_cache()) ==
                plan_large);
    }
    REQUIRE(ran > 0);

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

TEST_CASE("Public large gate requires a cycle-free split", "[coverage][large]") {
    using admiral::detail::plan_impl;
    // The route-name assertions read the fallback serial lines; the probed line is process
    // state this case must not see (W=16 f32 and SPR-class f64 probes can reject 32 MiB).
    const admiral::detail::large_route_serial_override_scope pin(12 << 20, (16 << 20) - 1);
    REQUIRE(std::string(plan_impl<double>(787500, true).route_name()) == "iterative_dif");
    REQUIRE(std::string(plan_impl<double>(802816, true).route_name()) == "four_step_large");
    REQUIRE(std::string(plan_impl<double>(787500, true, 16).route_name()) == "iterative_dif");
    REQUIRE(std::string(plan_impl<double>(810000, true, 16).route_name()) == "four_step_large");
    REQUIRE(std::string(plan_impl<float>(4194304, true).route_name()) == "four_step_large");
    REQUIRE(std::string(plan_impl<float>(1048576, true).route_name()) == "iterative_dif");

    for (std::size_t N : {std::size_t{787500}, std::size_t{802816}}) {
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

TEST_CASE("Rader prime with a dif inner transform", "[coverage][rader]") {
    using namespace admiral::detail;
    const std::size_t p = 97;
    for (bool fwd : {true, false}) {
        INFO("forward=" << fwd);
        const auto in = make_signal<double>(p);
        rader_plan<double> plan(p, fwd);
        std::vector<std::complex<double>> out(p);
        plan.execute(in.data(), out.data());
        const auto ref = reference_dft<double>(in, fwd);
        require_close(out, ref, fft_tol<double>());
    }
}
