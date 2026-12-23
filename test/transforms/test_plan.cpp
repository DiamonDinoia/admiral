#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "utils/reference.hpp"
#include <admiral/admiral.hpp>
#include <admiral/detail/plan.hpp>
#include <algorithm>
#include <vector>
#include <complex>
#include <cmath>
#include <limits>
#include <chrono>
#include <random>
#include <string>
#include <thread>
#include <utility>

using namespace Catch::Matchers;
using admiral::span;
namespace num = admiral::detail::numbers;

TEST_CASE("Plan creation and basic properties", "[plan]") {
    SECTION("Reports its size") { REQUIRE(admiral::plan<double>(128).size() == 128); }

    SECTION("Various sizes") {
        auto plan1 = admiral::plan<float>(64);
        REQUIRE(plan1.size() == 64);

        auto plan2 = admiral::plan<float>(13);
        REQUIRE(plan2.size() == 13);

        auto plan3 = admiral::plan<float>(24);
        REQUIRE(plan3.size() == 24);
    }
}

TEST_CASE("Plan move semantics", "[plan]") {
    std::vector<std::complex<double>> in(64);
    for (std::size_t i = 0; i < 64; ++i) in[i] = {std::sin(double(i)), std::cos(double(i))};
    auto want = in;
    admiral::plan<double>(64).forward(span(want));

    auto plan1 = admiral::plan<double>(64);
    REQUIRE(plan1.size() == 64);

    auto plan2 = std::move(plan1);
    REQUIRE(plan2.size() == 64);
    auto got = in;
    plan2.forward(span(got));
    REQUIRE(got == want);

    auto plan3 = admiral::plan<double>(32);
    REQUIRE(plan3.size() == 32);
    plan3 = std::move(plan2);
    REQUIRE(plan3.size() == 64);
    auto got2 = in;
    plan3.forward(span(got2));
    REQUIRE(got2 == want);
}

TEST_CASE("Plan execution produces correct results", "[plan]") {
    const std::size_t N = 16;

    std::vector<std::complex<double>> input(N);
    for (std::size_t i = 0; i < N; ++i) {
        input[i] = std::complex<double>(std::sin(2.0 * num::pi * double(i) / double(N)),
                                        std::cos(2.0 * num::pi * double(i) / double(N)));
    }

    auto fwd_plan = admiral::plan<double>(N);
    auto inv_plan = admiral::plan<double>(N);

    std::vector<std::complex<double>> plan_data = input;
    fwd_plan.forward(span(plan_data));

    std::vector<std::complex<double>> plan_recovered(N);
    std::copy(plan_data.begin(), plan_data.end(), plan_recovered.begin());
    inv_plan.inverse(span(plan_recovered), admiral::detail::inv_extent<double>(N));

    std::vector<std::complex<double>> direct_data(N);
    std::vector<std::complex<double>> input_copy = input;
    admiral::plan<double>(input_copy.size()).forward(input_copy.data(), direct_data.data());

    std::vector<std::complex<double>> direct_recovered(N);
    admiral::plan<double>(direct_data.size())
        .inverse(direct_data.data(), direct_recovered.data(),
                 admiral::detail::inv_extent<double>(N));

    require_close(plan_data, direct_data, fft_tol<double>());
    require_close(plan_recovered, direct_recovered, fft_tol<double>());

    require_close(input, plan_recovered, fft_tol<double>(2.0));
}

TEMPLATE_TEST_CASE("Plan round-trip (power-of-2 sizes)", "[plan][roundtrip]", float, double) {
    using T = TestType;
    auto test_roundtrip = [&](std::size_t N) {
        std::vector<std::complex<T>> input(N);
        for (std::size_t i = 0; i < N; ++i) {
            input[i] = std::complex<T>(std::sin(T(2) * num::pi_v<T> * T(i) / T(N)),
                                       std::cos(T(2) * num::pi_v<T> * T(i) / T(N)));
        }

        auto fwd_plan = admiral::plan<T>(N);
        auto inv_plan = admiral::plan<T>(N);

        std::vector<std::complex<T>> data = input;
        fwd_plan.forward(span(data));
        inv_plan.inverse(span(data), admiral::detail::inv_extent<T>(N));

        require_close(input, data, fft_tol<T>());
    };

    SECTION("Size 4") { test_roundtrip(4); }
    SECTION("Size 8") { test_roundtrip(8); }
    SECTION("Size 16") { test_roundtrip(16); }
    SECTION("Size 32") { test_roundtrip(32); }
    SECTION("Size 64") { test_roundtrip(64); }
    SECTION("Size 128") { test_roundtrip(128); }
    SECTION("Size 256") { test_roundtrip(256); }
}

TEMPLATE_TEST_CASE("Plan round-trip (prime sizes)", "[plan][roundtrip][prime]", float, double) {
    using T = TestType;
    auto test_roundtrip = [&](std::size_t N) {
        std::vector<std::complex<T>> input(N);
        for (std::size_t i = 0; i < N; ++i) {
            input[i] = std::complex<T>(T(i + 1), T(N - i));
        }

        auto fwd_plan = admiral::plan<T>(N);
        auto inv_plan = admiral::plan<T>(N);

        std::vector<std::complex<T>> data = input;
        fwd_plan.forward(span(data));
        inv_plan.inverse(span(data), admiral::detail::inv_extent<T>(N));

        require_close(input, data, fft_tol<T>());
    };

    SECTION("Size 3") { test_roundtrip(3); }
    SECTION("Size 5") { test_roundtrip(5); }
    SECTION("Size 7") { test_roundtrip(7); }
    SECTION("Size 11") { test_roundtrip(11); }
    SECTION("Size 13") { test_roundtrip(13); }
    SECTION("Size 17") { test_roundtrip(17); }
    SECTION("Size 251 (Bluestein)") { test_roundtrip(251); }
}

TEMPLATE_TEST_CASE("Plan round-trip (composite sizes)", "[plan][roundtrip][composite]", float, double) {
    using T = TestType;
    auto test_roundtrip = [&](std::size_t N) {
        std::vector<std::complex<T>> input(N);
        for (std::size_t i = 0; i < N; ++i) {
            input[i] = std::complex<T>(std::cos(T(i)), std::sin(T(i) * T(0.5)));
        }

        auto fwd_plan = admiral::plan<T>(N);
        auto inv_plan = admiral::plan<T>(N);

        std::vector<std::complex<T>> data = input;
        fwd_plan.forward(span(data));
        inv_plan.inverse(span(data), admiral::detail::inv_extent<T>(N));

        require_close(input, data, fft_tol<T>());
    };

    SECTION("Size 6") { test_roundtrip(6); }
    SECTION("Size 10") { test_roundtrip(10); }
    SECTION("Size 12") { test_roundtrip(12); }
    SECTION("Size 15") { test_roundtrip(15); }
    SECTION("Size 20") { test_roundtrip(20); }
    SECTION("Size 24") { test_roundtrip(24); }
    SECTION("Size 121 (11^2)") { test_roundtrip(121); }
}

TEST_CASE("Plan reuse with different data", "[plan][reuse]") {
    const std::size_t N = 32;

    auto plan = admiral::plan<double>(N);

    for (int batch = 0; batch < 10; ++batch) {
        std::vector<std::complex<double>> input(N);
        for (std::size_t i = 0; i < N; ++i) {
            input[i] = std::complex<double>(
                std::sin(double(static_cast<std::size_t>(batch) + i) * 0.1),
                std::cos(double(static_cast<std::size_t>(batch) + i) * 0.2)
            );
        }

        std::vector<std::complex<double>> data = input;
        plan.forward(span(data));
        plan.inverse(span(data), admiral::detail::inv_extent<double>(N));

        require_close(input, data, fft_tol<double>(2.0));
    }
}

TEST_CASE("Plan error handling", "[plan][error]") {
    auto fwd_plan = admiral::plan<double>(32);

    SECTION("Wrong size data") {
        std::vector<std::complex<double>> data(16);
        REQUIRE_THROWS_AS(fwd_plan.forward(span(data)), admiral::size_error);
    }

    SECTION("Zero size plan") {
        REQUIRE_THROWS_AS(
            admiral::plan<double>(0),
            admiral::size_error
        );
    }
}

TEST_CASE("plan_r2c span overloads validate both extents", "[plan][error]") {
    admiral::plan_r2c<double> r({32});
    REQUIRE(r.real_size() == 32);
    REQUIRE(r.cplx_size() == 17);

    std::vector<double> real(r.real_size()), back(r.real_size());
    std::vector<std::complex<double>> spec(r.cplx_size());
    for (std::size_t i = 0; i < real.size(); ++i) real[i] = std::sin(0.3 * double(i));

    SECTION("forwards identically to the pointer form") {
        std::vector<std::complex<double>> spec_ptr(r.cplx_size());
        r.forward(real.data(), spec_ptr.data());
        r.forward(span<const double>(real), span(spec));
        REQUIRE(spec == spec_ptr);

        std::vector<double> back_ptr(r.real_size());
        auto spec_copy = spec;
        r.inverse(spec_ptr.data(), back_ptr.data());
        r.inverse(span(spec_copy), span(back));
        REQUIRE(back == back_ptr);
    }

    SECTION("wrong extent throws on either buffer") {
        std::vector<std::complex<double>> spec_bad(r.cplx_size() + 1);
        std::vector<double> real_bad(r.real_size() + 1);
        REQUIRE_THROWS_AS(r.forward(span<const double>(real), span(spec_bad)),
                          admiral::size_error);
        REQUIRE_THROWS_AS(r.forward(span<const double>(real_bad), span(spec)),
                          admiral::size_error);
        REQUIRE_THROWS_AS(r.inverse(span(spec_bad), span(back)),
                          admiral::size_error);
        REQUIRE_THROWS_AS(r.inverse(span(spec), span(real_bad)),
                          admiral::size_error);
    }
}

namespace {

template<typename T>
void check_catalog_size(std::size_t N) {
    const auto input = make_input<T>(N);

    std::vector<std::complex<T>> out(N);
    admiral::plan<T>(input.size()).forward(input.data(), out.data());
    require_close(out, reference_dft<T>(input, true), fft_tol<T>());

    std::vector<std::complex<T>> rt(N);
    admiral::plan<T>(out.size()).inverse(out.data(), rt.data(), admiral::detail::inv_extent<T>(N));
    require_close(rt, input, fft_tol<T>(2.0));
}

template<typename T>
void check_noncatalog_size_roundtrip(std::size_t N) {
    const auto input = make_input<T>(N);

    std::vector<std::complex<T>> out(N);
    admiral::plan<T>(input.size()).forward(input.data(), out.data());

    std::vector<std::complex<T>> rt(N);
    admiral::plan<T>(out.size()).inverse(out.data(), rt.data(), admiral::detail::inv_extent<T>(N));
    require_close(rt, input, fft_tol<T>(2.0));
}

}

TEST_CASE("Codelet catalog routing: public API correctness (double)", "[codelet][catalog][plan]") {
    for (std::size_t N = 2; N <= 64; ++N) {
        CAPTURE(N);
        check_catalog_size<double>(N);
    }
    for (std::size_t N : {100u, 121u, 128u, 127u, 251u, 720u}) {
        CAPTURE(N);
        check_noncatalog_size_roundtrip<double>(N);
    }
}

TEST_CASE("Codelet catalog routing: public API correctness (float)", "[codelet][catalog][plan]") {
    for (std::size_t N = 2; N <= 64; ++N) {
        CAPTURE(N);
        check_catalog_size<float>(N);
    }
    for (std::size_t N : {100u, 121u, 128u, 127u, 251u, 720u}) {
        CAPTURE(N);
        check_noncatalog_size_roundtrip<float>(N);
    }
}

TEST_CASE("Multi-pass path: forward vs reference DFT (double)", "[multipass][plan]") {
    for (std::size_t N : {100u, 128u, 144u, 256u}) {
        CAPTURE(N);
        check_catalog_size<double>(N);
    }
}

TEMPLATE_TEST_CASE("Plan precision (forward+inverse)", "[plan][precision]", float, double) {
    using T = TestType;
    const std::size_t N = 64;

    std::vector<std::complex<T>> input(N);
    for (std::size_t i = 0; i < N; ++i) {
        input[i] = std::complex<T>(std::sin(T(i) * T(0.1)), std::cos(T(i) * T(0.1)));
    }

    auto plan = admiral::plan<T>(N);

    std::vector<std::complex<T>> data = input;
    plan.forward(span(data));
    plan.inverse(span(data), admiral::detail::inv_extent<T>(N));

    require_close(input, data, fft_tol<T>());
}

TEMPLATE_TEST_CASE("Plan out-of-place execute (src preserved, matches in-place)",
                   "[plan][oop]", float, double) {
    using T = TestType;
    for (const std::size_t N : {std::size_t{1}, std::size_t{15}, std::size_t{30},
                                std::size_t{31}, std::size_t{60}, std::size_t{120},
                                std::size_t{127}, std::size_t{256},
                                std::size_t{10007}, std::size_t{4096}}) {
        std::vector<std::complex<T>> input(N);
        for (std::size_t i = 0; i < N; ++i)
            input[i] = std::complex<T>(std::sin(T(i) * T(0.1)), std::cos(T(i) * T(0.13)));

        auto plan = admiral::plan<T>(N);
        const double tol = fft_tol<T>();

        std::vector<std::complex<T>> inplace = input;
        plan.forward(span(inplace));

        const std::vector<std::complex<T>> src = input;
        std::vector<std::complex<T>> dst(N);
        plan.forward(src.data(), dst.data());

        REQUIRE(src == input);
        require_close(inplace, dst, tol);

        std::vector<std::complex<T>> back(N);
        plan.inverse(dst.data(), back.data(), admiral::detail::inv_extent<T>(N));
        require_close(input, back, tol);
    }
}

TEST_CASE("plan_r2c rejects an empty or overflowing shape", "[plan][error]") {
    REQUIRE_THROWS_AS(admiral::plan_r2c<double>(span<const std::size_t>{}),
                      admiral::size_error);
    REQUIRE_THROWS_AS(admiral::plan_r2c<float>({0}), admiral::size_error);
    REQUIRE_THROWS_AS(admiral::plan_r2c<double>(
                          std::initializer_list<std::size_t>{std::size_t(-1) / 2, 4}),
                      admiral::size_error);
}

TEMPLATE_TEST_CASE("plan_r2c of a 1- or 2-point signal is exact", "[plan][r2c][edge]",
                   float, double) {
    using T = TestType;
    admiral::plan_r2c<T> p1({1});
    std::vector<std::complex<T>> s1(1);
    p1.forward(std::vector<T>{T(3)}, span(s1));
    REQUIRE(s1[0] == std::complex<T>(T(3), T(0)));

    admiral::plan_r2c<T> p2({2});
    std::vector<std::complex<T>> s2(2);
    p2.forward(std::vector<T>{T(4), T(-1)}, span(s2));
    REQUIRE(s2[0] == std::complex<T>(T(3), T(0)));
    REQUIRE(s2[1] == std::complex<T>(T(5), T(0)));

    std::vector<std::complex<T>> spec{T(3), T(5)};
    std::vector<T> back(2);
    p2.inverse(spec, span(back), admiral::detail::inv_extent<T>(2));
    REQUIRE(std::abs(back[0] - T(4)) <= T(8) * std::numeric_limits<T>::epsilon());
    REQUIRE(std::abs(back[1] - T(-1)) <= T(8) * std::numeric_limits<T>::epsilon());
}

TEMPLATE_TEST_CASE("plan with effort::measure picks a working route", "[plan][measure]",
                   float, double) {
    using T = TestType;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<double> u(-1, 1);
    for (const std::size_t n : {16u, 60u, 67u, 105u, 143u, 243u, 256u, 384u, 500u, 512u}) {
        CAPTURE(n);
        admiral::plan<T> p(n, {0, admiral::effort::measure});
        std::vector<std::complex<T>> x(n), y(n);
        for (auto& v : x) v = {T(u(rng)), T(u(rng))};
        p.forward(x.data(), y.data());
        require_close(y, reference_dft(x, true), fft_tol<T>());
        std::vector<std::complex<T>> back(n);
        p.inverse(y.data(), back.data(), admiral::detail::inv_extent<T>(n));
        require_close(back, x, fft_tol<T>());
    }
}

TEMPLATE_TEST_CASE("effort::measure elects a chain that agrees with estimate",
                   "[plan][measure]", float, double) {
    using T = TestType;
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> u(-1, 1);
    for (const std::size_t n : {250u, 1000u, 1080u, 2520u, 3720u, 4096u, 8192u, 16384u,
                                25575u, 30000u}) {
        CAPTURE(n);
        std::vector<std::complex<T>> x(n), a(n), b(n);
        for (auto& v : x) v = {T(u(rng)), T(u(rng))};
        admiral::plan<T>(n, {0, admiral::effort::estimate}).forward(x.data(), a.data());
        for (const admiral::effort eff : {admiral::effort::measure}) {
            admiral::plan<T>(n, {0, eff}).forward(x.data(), b.data());
            require_close(b, a, fft_tol<T>());
        }
    }
}

TEST_CASE("measure_batch spans the sample interval at every execution cost",
          "[plan][measure]") {
    using admiral::detail::kMeasureSampleNs;
    using admiral::detail::measure_batch;

    REQUIRE(measure_batch(kMeasureSampleNs) == 1);
    REQUIRE(measure_batch(kMeasureSampleNs * 100) == 1);

    REQUIRE(measure_batch(0) == measure_batch(1));

    for (const std::chrono::nanoseconds::rep one : {1, 7, 15, 20, 50, 137, 999, 3999}) {
        CAPTURE(one);
        const std::size_t inner = measure_batch(one);
        REQUIRE(inner > 1);
        REQUIRE(std::size_t(one) * inner >= std::size_t(kMeasureSampleNs));
    }

    for (std::chrono::nanoseconds::rep one = 1; one < kMeasureSampleNs; ++one)
        REQUIRE(measure_batch(one) >= measure_batch(one + 1));
}

TEMPLATE_TEST_CASE("plan with effort::measure at N=1 and N=2 stays exact", "[plan][measure]",
                   float, double) {
    using T = TestType;
    admiral::plan<T> p1(1, {0, admiral::effort::measure});
    std::vector<std::complex<T>> v{{T(2), T(-1)}};
    p1.forward(span(v));
    REQUIRE(v[0] == std::complex<T>(T(2), T(-1)));
    admiral::plan<T> p2(2, {0, admiral::effort::measure});
    std::vector<std::complex<T>> w{{T(1), T(0)}, {T(3), T(0)}};
    p2.forward(span(w));
    REQUIRE(w[0] == std::complex<T>(T(4), T(0)));
    REQUIRE(w[1] == std::complex<T>(T(-2), T(0)));

    // Every route admissible at N <= 2 must be bit-exact, which no clock can perturb; the case
    // above only samples the one that won. Fails on an admissible bluestein.
    using P = admiral::detail::plan_impl<T>;
    using R = typename P::route_kind;
    REQUIRE_FALSE(P::route_available(R::bluestein, 2));
    REQUIRE(P::route_available(R::bluestein, 3));
    for (const R r : {R::codelet, R::good_thomas, R::iterative_dif, R::four_step_large, R::rader,
                      R::bluestein}) {
        if (P::route_available(r, 1)) {
            std::vector<std::complex<T>> a{{T(2), T(-1)}}, b(1);
            P(1, true, r, 1).execute(a.data(), b.data());
            CAPTURE(P(1, true, r, 1).route_name());
            REQUIRE(b[0] == std::complex<T>(T(2), T(-1)));
        }
        if (!P::route_available(r, 2)) continue;
        std::vector<std::complex<T>> a{{T(1), T(0)}, {T(3), T(0)}}, b(2);
        P(2, true, r, 1).execute(a.data(), b.data());
        CAPTURE(P(2, true, r, 1).route_name());
        REQUIRE(b[0] == std::complex<T>(T(4), T(0)));
        REQUIRE(b[1] == std::complex<T>(T(-2), T(0)));
    }
}

// Eight threads build effort::measure plans at once. Each racer elects its own route, so the
// check is each output against the DFT, not route equality.
TEMPLATE_TEST_CASE("effort::measure plans built concurrently give the DFT",
                   "[plan][measure][threads]", float, double) {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    SKIP("Emscripten without -pthread cannot start a thread");
#endif
    using T = TestType;
    constexpr std::size_t kRacers = 8;
    for (const std::size_t n : {std::size_t{250}, std::size_t{500}, std::size_t{3720}}) {
        CAPTURE(n);
        const auto input = make_input<T>(n);
        const auto ref = reference_dft<T>(input, true);
        std::vector<std::vector<std::complex<T>>> out(kRacers, input);
        std::vector<std::thread> racers;
        racers.reserve(kRacers);
        for (std::size_t i = 0; i < kRacers; ++i)
            racers.emplace_back([&out, n, i] {
                admiral::plan<T>(n, {4, admiral::effort::measure}).forward(span(out[i]));
            });
        for (auto& t : racers) t.join();
        for (const auto& o : out) require_close(o, ref, fft_tol<T>());
    }
}

// Auto (`nthreads=0`) resolves to serial below the thread gate, so it must elect the route the
// same way `nthreads=1` does. Returning the cost-model estimate instead makes effort::measure
// behave as effort::estimate, which cost up to 1.46x on a forced-route sweep.
// The election is a race, so the observable is a bitwise change in the output. Two controls keep
// it honest: the estimate-versus-estimate pair asserts that the observable is quiet when nothing
// elects, and the `nthreads=1` count is the sensitivity control:
// a host where measurement never overrides the model cannot tell the two implementations apart,
// and the case says so instead of passing.
TEMPLATE_TEST_CASE("effort::measure reaches the auto-thread route election", "[plan][measure]",
                   float, double) {
    using T = TestType;
    const std::size_t sizes[] = {240, 250, 256, 384, 500, 512, 1000, 1024,
                                 2520, 3720, 4096, 8192, 16384};
    std::mt19937 rng(20260911);
    std::uniform_real_distribution<double> u(-1, 1);

    const auto overrides = [&](std::size_t nthreads) {
        std::size_t count = 0;
        for (const std::size_t n : sizes) {
            CAPTURE(nthreads, n);
            std::vector<std::complex<T>> x(n), out(n), est(n), est2(n);
            for (auto& v : x) v = {T(u(rng)), T(u(rng))};
            admiral::plan<T>(n, {nthreads, admiral::effort::estimate}).forward(x.data(), out.data());
            est = out;
            admiral::plan<T>(n, {nthreads, admiral::effort::estimate}).forward(x.data(), out.data());
            est2 = out;
            REQUIRE(est2 == est);  // the observable is quiet when no election happens
            admiral::plan<T>(n, {nthreads, admiral::effort::measure}).forward(x.data(), out.data());
            count += static_cast<std::size_t>(out != est);
        }
        return count;
    };

    if (overrides(1) == 0)
        SKIP("measurement never overrides the cost model at nthreads=1 on this host, so the "
             "auto path cannot be distinguished from it");
    REQUIRE(overrides(0) > 0);
}

// The serial path elects a large length from the probed large-route line, and
// measure_route races the four_step_large / iterative_dif pair above it. The case pins
// the FALLBACK line through the override seam for the whole case: the elected route is
// host-dependent by construction (this host's probe answer governs an unpinned plan), and
// a route-name assertion would otherwise pin one host's measurement. With the fallback
// pinned, the probe itself never runs here.
//
// The observable is plan-construction TIME. The size is chosen so nothing ELSE races
// there: above the line estimate already elects four_step_large, so measure_route builds
// no DIF chain candidate list, and with the pair withheld it returns before allocating
// anything. With the race on, effort::measure spends at least four transforms estimate does
// not; the bar is one construction plus two transforms, priced on the spot rather than as a
// ratio, since emulation slows the two by different factors. Gating the race off fails it.
TEMPLATE_TEST_CASE("effort::measure races the large route serially past the cost model",
                   "[plan][measure][four_step_large]", float, double) {
    using T = TestType;
    const admiral::detail::large_route_serial_override_scope pin(
        sizeof(T) == 8 ? std::size_t{12} << 20 : 0,
        sizeof(T) == 4 ? (std::size_t{16} << 20) - 1 : 0);
    // 16 MiB at f64 and 32 MiB at f32: above each precision's fallback line, so
    // effort::estimate elects four_step_large in both.
    constexpr std::size_t n = sizeof(T) == 8 ? (std::size_t{1} << 20) : (std::size_t{1} << 22);
    using clock = std::chrono::steady_clock;

    const auto build = [](admiral::effort eff) {
        const auto a = clock::now();
        const admiral::detail::plan_impl<T> p(n, true, 1, nullptr, eff);
        const auto span = std::chrono::duration<double, std::nano>(clock::now() - a).count();
        return std::pair{span, std::string(p.route_name())};
    };

    // The first large plan a process builds pays the allocator's arena setup once (seconds
    // under memcheck); left in est_ns that one-off stands against the race the case prices.
    // A discarded build moves it out of the baseline: est_ns is the warm construction the
    // measure build is compared against.
    static_cast<void>(build(admiral::effort::estimate));
    const auto [est_ns, est_route] = build(admiral::effort::estimate);

    // One transform of the elected route, warmed, is the unit the race spends. The unit is the
    // least of three: in a gcov build two transforms of one sample took longer than the whole
    // measure build with its four.
    std::vector<std::complex<T>> in(n), out(n);
    for (std::size_t i = 0; i < n; ++i)
        in[i] = {T(0.5 * int(i % 7) - 1), T(0.25 * int(i % 5) - 0.5)};
    const admiral::detail::plan_impl<T> ref(n, true, 1, nullptr, admiral::effort::estimate);
    ref.execute(in.data(), out.data());
    double exec_ns = std::numeric_limits<double>::max();
    for (int r = 0; r < 3; ++r) {
        const auto e0 = clock::now();
        ref.execute(in.data(), out.data());
        exec_ns = std::min(
            exec_ns, std::chrono::duration<double, std::nano>(clock::now() - e0).count());
    }

    const auto [meas_ns, meas_route] = build(admiral::effort::measure);
    CAPTURE(est_ns, est_route, exec_ns, meas_ns, meas_route);

    REQUIRE(est_route == "four_step_large");  // the regime the case is about
    // The race runs the elected route twice at least, and a build without a race runs nothing.
    // One transform is the bar, because the speed of a shared runner changes between the samples.
    REQUIRE(meas_ns > est_ns + exec_ns);
}

TEST_CASE("plan construction sweeps n = 2..4096 and the gate sizes", "[plan][sweep]") {
    for (std::size_t n = 2; n <= 4096; ++n) {
        CAPTURE(n);
        REQUIRE(admiral::plan<double>(n).size() == n);
        REQUIRE(admiral::plan<float>(n).size() == n);
    }
    for (const std::size_t n : {std::size_t{256}, std::size_t{1000}, std::size_t{1024}}) {
        CAPTURE(n);
        REQUIRE(admiral::plan_r2c<double>(n).real_size() == n);
        REQUIRE(admiral::plan_r2c<float>(n).real_size() == n);
    }
}

// A forward codelet has no scaled kernel: run_codelet scales after the kernel. The inverse
// takes the scale on its loads and never reaches that arm.
TEMPLATE_TEST_CASE("forward codelet plan applies a non-default fct after the kernel",
                   "[plan][codelet]", float, double) {
    using T = TestType;
    using P = admiral::detail::plan_impl<T>;
    const T fct = T(2.5);
    for (const std::size_t n : {std::size_t{5}, std::size_t{16}, std::size_t{45}}) {
        CAPTURE(n);
        const P p(n, true);
        REQUIRE(std::string(p.route_name()) == "codelet");

        const auto x = make_signal<T>(n);
        auto want = reference_dft<T>(x, true);
        for (auto& v : want)
            v *= fct;

        std::vector<std::complex<T>> got(n);
        p.execute(x.data(), got.data(), fct);
        require_close(got, want, fft_tol<T>());

        auto in_place = x;
        p.execute(in_place.data(), in_place.data(), fct);
        require_close(in_place, want, fft_tol<T>());
    }
}
