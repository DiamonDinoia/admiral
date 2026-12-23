
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <admiral/detail/four_step_large.hpp>
#include <admiral/detail/nd_plan.hpp>
#include <admiral/detail/plan.hpp>
#include <admiral/detail/rader.hpp>

#include "utils/reference.hpp"

#include <admiral/detail/granule_codelet.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

static_assert(admiral::detail::choose_large_split(768).n1 == 24);
static_assert(admiral::detail::choose_large_split(768).n2 == 32);
static_assert(admiral::detail::choose_large_split(1 << 20).n1 == 1024);
static_assert(!admiral::detail::choose_large_split(17).valid());
static_assert(!admiral::detail::choose_large_split(3720).valid());

TEST_CASE("is_11_smooth matches trial division and passes every power of two", "[route]") {
    using admiral::detail::is_11_smooth;
    // The route sites dropped their has_single_bit test on the second clause.
    for (std::size_t p = 1; p != 0; p <<= 1)
        REQUIRE(is_11_smooth(p));
    REQUIRE_FALSE(is_11_smooth(0));
    for (std::size_t n = 1; n <= 20000; ++n) {
        std::size_t m = n, f = 2;
        for (; f * f <= m; ++f)
            while (m % f == 0)
                m /= f;
        const std::size_t largest = m > 1 ? m : f - 1;
        CAPTURE(n);
        REQUIRE(is_11_smooth(n) == (n == 1 || largest <= 11));
    }
}

TEMPLATE_TEST_CASE("forced route names itself and round-trips", "[coverage][route]",
                   float, double) {
    using P = admiral::detail::plan_impl<TestType>;
    using R = typename P::route_kind;

    const auto pick = [](R r) {
        std::size_t n = 0;
        for (std::size_t k = 2; k <= 768; ++k)
            if (P::route_available(r, k)) n = k;
        return n;
    };
    const std::pair<R, const char*> routes[] = {
        {R::codelet, "codelet"},
        {R::iterative_dif, "iterative_dif"},
        {R::four_step, "four_step"},
        {R::four_step_large, "four_step_large"},
        {R::rader, "rader"},
        {R::bluestein, "bluestein"},
        {R::good_thomas, "good_thomas"},
    };

    std::size_t exercised = 0;

    for (const auto& [route, name] : routes) {
        const std::size_t n = pick(route);
        CAPTURE(name, n);
        if (n == 0) {
            REQUIRE_THROWS_AS(P(60u, true, route), admiral::unsupported_error);
            continue;
        }
        ++exercised;
        const P fwd(n, true, route);
        const P inv(n, false, route);
        REQUIRE(std::string(fwd.route_name()) == name);
        REQUIRE(fwd.size() == n);
        REQUIRE(inv.size() == n);
        REQUIRE(fwd.is_forward());
        REQUIRE_FALSE(inv.is_forward());

        const auto split = fwd.four_step_split_used();
        REQUIRE(split.valid() == (route == R::four_step));
        if (split.valid()) REQUIRE(split.n1 * split.n2 == n);

        const auto x = make_signal<TestType>(n);
        auto got = x;
        fwd.execute(admiral::span(got));
        inv.execute(admiral::span(got), admiral::detail::inv_extent<TestType>(n));
        require_close(x, got, fft_tol<TestType>(2));
    }

    REQUIRE(exercised >= 3);

    REQUIRE_FALSE(P::route_available(R::good_thomas, 17u));
    REQUIRE_THROWS_AS(P(17u, true, R::good_thomas), admiral::unsupported_error);
    REQUIRE_THROWS_AS(P(0u, true, R::bluestein), admiral::size_error);
}

TEMPLATE_TEST_CASE("forced four_step_large round-trips at every admitted size",
                   "[coverage][route][four_step_large]", float, double) {
    using P = admiral::detail::plan_impl<TestType>;
    using R = typename P::route_kind;

    std::size_t checked = 0;
    for (std::size_t n = 2; n <= 1024; ++n) {
        if (!P::route_available(R::four_step_large, n)) continue;
        CAPTURE(n);
        const auto x = make_signal<TestType>(n);
        auto got = x;
        P(n, true, R::four_step_large).execute(admiral::span(got));
        P(n, false, R::four_step_large)
            .execute(admiral::span(got), admiral::detail::inv_extent<TestType>(n));
        require_close(x, got, fft_tol<TestType>(2));
        ++checked;
    }
    REQUIRE(checked > 50);
}

TEMPLATE_TEST_CASE("threaded four_step_large round-trips forced and raced",
                   "[coverage][route][four_step_large][threads]", float, double) {
    using namespace admiral::detail;
    using P = admiral::detail::plan_impl<TestType>;
    using R = typename P::route_kind;

    std::size_t n = 0;
    for (std::size_t k = BASE_MODEL_NMAX + 1; k <= 4096 && n == 0; ++k) {
        if (!P::route_available(R::four_step_large, k)) continue;
        if (choose_large_split(k).n2 % choose_large_split(k).n1 == 0) n = k;
    }
    REQUIRE(n != 0);
    CAPTURE(n);

    constexpr std::size_t threads = 3;
    const auto x = make_signal<TestType>(n);

    auto got = x;
    P(n, true, R::four_step_large, threads).execute(admiral::span(got));
    P(n, false, R::four_step_large, threads)
        .execute(admiral::span(got), admiral::detail::inv_extent<TestType>(n));
    require_close(x, got, fft_tol<TestType>(2));

    got = x;
    P(n, true, threads, nullptr, admiral::effort::measure).execute(admiral::span(got));
    P(n, false, threads, nullptr, admiral::effort::measure)
        .execute(admiral::span(got), admiral::detail::inv_extent<TestType>(n));
    require_close(x, got, fft_tol<TestType>(2));
}

TEMPLATE_TEST_CASE("raced route round-trips where the gate admits four_step_large",
                   "[coverage][route][four_step_large][threads]", float, double) {
    using namespace admiral::detail;
    using P = admiral::detail::plan_impl<TestType>;

    constexpr std::size_t threads = 3;
    std::size_t n = 0;
    for (std::size_t k = 1; k <= (std::size_t{1} << 19) && n == 0; k <<= 1)
        if (k > BASE_MODEL_NMAX && P(k, true, threads, nullptr, admiral::effort::estimate)
                                           .route_name() == std::string("four_step_large"))
            n = k;
    REQUIRE(n != 0);
    CAPTURE(n);

    const auto x = make_signal<TestType>(n);
    auto got = x;
    P(n, true, threads, nullptr, admiral::effort::measure).execute(admiral::span(got));
    P(n, false, threads, nullptr, admiral::effort::measure)
        .execute(admiral::span(got), admiral::detail::inv_extent<TestType>(n));
    require_close(x, got, fft_tol<TestType>(2));
}

TEMPLATE_TEST_CASE("threaded four_step_large admission scales with nthreads",
                   "[coverage][route][four_step_large][threads]", float, double) {
    using namespace admiral::detail;
    using P = admiral::detail::plan_impl<TestType>;
    using R = typename P::route_kind;

    constexpr std::size_t elem = sizeof(std::complex<TestType>);
    // The router resolves the pool width the same way; injecting it here keeps the case a
    // pure consistency walk between the law and route election, host-independent.
    const std::size_t pool = resolve_nthreads(0);

    constexpr std::size_t kThreadCounts[] = {2, 4, 6, 16};
    for (const std::size_t threads : kThreadCounts) {
        const std::size_t line = large_route_threaded_bytes(elem, threads, pool);
        std::size_t below = 0, above = 0;
        for (std::size_t n = 1024; n <= (std::size_t{1} << 22); n *= 2) {
            if (!P::route_available(R::four_step_large, n)) continue;
            if (n * elem <= line) below = n;
            else if (above == 0) above = n;
        }
        CAPTURE(threads, line, below, above);
        REQUIRE(below != 0);
        REQUIRE(above != 0);

        constexpr admiral::effort est = admiral::effort::estimate;
        const std::string lo = P(below, true, threads, nullptr, est).route_name();
        const std::string hi = P(above, true, threads, nullptr, est).route_name();
        REQUIRE(lo != "four_step_large");
        REQUIRE(hi == "four_step_large");
    }
}

TEMPLATE_TEST_CASE("route election survives an invalid large split under threads",
                   "[coverage][route][four_step_large][threads]", float, double) {
    using namespace admiral::detail;
    using P = admiral::detail::plan_impl<TestType>;

    // 3720's large split is invalid; measure at nthreads > 1 is the arm that once
    // took sp.n2 % sp.n1 on it.
    constexpr std::size_t n = 3720;
    static_assert(n > BASE_MODEL_NMAX);

    REQUIRE_NOTHROW(P(n, true, 2, nullptr, admiral::effort::measure));
    REQUIRE_NOTHROW(P(n, true, 2, nullptr, admiral::effort::measure));
}

template<typename T>
static bool routes_large(std::size_t n, std::size_t threads) {
    using P = admiral::detail::plan_impl<T>;
    // std::string_view, because route_name() hands back a const char*: at -O0 the call lands in
    // the shared library and the two literals have different addresses, so == compares pointers.
    return std::string_view(P(n, true, threads, nullptr, admiral::effort::estimate).route_name())
           == "four_step_large";
}

TEST_CASE("threaded four_step_large admission matches the measured crossovers",
          "[coverage][route][four_step_large][threads]") {
    using namespace admiral::detail;
    // The plateau is element-keyed, so the same element counts pin both precisions, at
    // every nt below the knees and at any pool width. The line is the pinned floor, clamped
    // to the cap as the library does, so the pins hold on any L2: on a 2 MiB L2 they are
    // the rungs measured on the reference hosts. The nt=2 f32 cell reads the cap outright.
    const std::size_t cap = large_route_thread_cap_bytes();
    const auto pin = [](auto tag, std::size_t n, std::size_t nt, std::size_t line) {
        using T = decltype(tag);
        CAPTURE(n, nt, line);
        REQUIRE(routes_large<T>(n, nt) == (n * sizeof(std::complex<T>) > line));
    };
    const std::size_t line64 = std::min(kLargeRouteThreadFloorF64Bytes, cap);
    const std::size_t line32 = std::min(kLargeRouteThreadFloorF32Bytes, cap);
    for (const std::size_t nt : {std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
        pin(double{}, 16384, nt, line64);
        pin(double{}, 32768, nt, line64);
    }
    for (const std::size_t nt : {std::size_t{4}, std::size_t{8}}) {
        pin(float{}, 16384, nt, line32);
        pin(float{}, 32768, nt, line32);
    }
    // Both sides of the cap: the largest power-of-two rung at or below it, and the next one.
    std::size_t below = 1024;
    while (below * 2 * sizeof(std::complex<float>) <= cap) below *= 2;
    pin(float{}, below, 2, cap);
    pin(float{}, below * 2, 2, cap);
}

TEMPLATE_TEST_CASE("effort::fast threads four_step_large only above half the L2",
                   "[route][four_step_large][threads][oneshot]", float, double) {
    using namespace admiral::detail;
    using P = admiral::detail::plan_impl<TestType>;
    constexpr std::size_t elem = sizeof(std::complex<TestType>);
    const std::size_t cap = large_route_thread_cap_bytes();
    std::size_t below = 1024;
    while (below * 2 * elem <= cap) below *= 2;
    const auto large = [](std::size_t n, std::size_t nt, admiral::effort eff) {
        return std::string_view(P(n, true, nt, nullptr, eff).route_name()) == "four_step_large";
    };
    for (const std::size_t nt : {std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
        CAPTURE(nt, cap, below);
        REQUIRE_FALSE(large(below, nt, admiral::effort::fast));
        REQUIRE(large(below * 2, nt, admiral::effort::fast));
        // The reused-pool line sits under the cap: the same size threads at effort::estimate.
        if (below * elem > large_route_threaded_bytes(elem, nt, resolve_nthreads(0)))
            REQUIRE(large(below, nt, admiral::effort::estimate));
    }
}

TEST_CASE("the threaded large-route law's shape: floor, knees, rise to the shared cap",
          "[route][four_step_large][gate]") {
    using namespace admiral::detail;
    // Absolute values on purpose, same discipline as the serial pins: the law and the
    // measured crossover grid it was read from are one artifact.
    REQUIRE(kLargeRouteThreadFloorF64Bytes == 370727);  // [256, 512] KiB geo-mid
    REQUIRE(kLargeRouteThreadFloorF32Bytes == 185363);  // [128, 256] KiB geo-mid
    REQUIRE(kLargeRouteThreadKneeF64Nt == 32);
    REQUIRE(kLargeRouteThreadKneeF32Nt == 8);
    REQUIRE(large_route_thread_cap_bytes() == cpu_cache().l2 / 2);

    // The floor is clamped to the cap, as the library does: a host with a small L2 has a
    // cap below the pinned floor.
    const std::size_t cap = large_route_thread_cap_bytes();
    const std::size_t floor64 = std::min(kLargeRouteThreadFloorF64Bytes, cap);
    const std::size_t floor32 = std::min(kLargeRouteThreadFloorF32Bytes, cap);
    // Flat at or below the knee at any pool width; nt=2 f32 is the cap outright.
    REQUIRE(large_route_threaded_bytes(16, 2, 128) == floor64);
    REQUIRE(large_route_threaded_bytes(16, 32, 64) == floor64);
    REQUIRE(large_route_threaded_bytes(8, 4, 96) == floor32);
    REQUIRE(large_route_threaded_bytes(8, 8, 16) == floor32);
    REQUIRE(large_route_threaded_bytes(8, 2, 128) == cap);
    // Rise: the cap at nt = pool width, the half-way point at the half-way nt, never
    // decreasing, never outside [floor, cap].
    REQUIRE(large_route_threaded_bytes(16, 128, 128) == cap);
    REQUIRE(large_route_threaded_bytes(8, 64, 64) == cap);
    REQUIRE(large_route_threaded_bytes(16, 64, 16) == cap);  // pool narrower than the knee
    REQUIRE(large_route_threaded_bytes(16, 80, 128) == floor64 + (cap - floor64) / 2);
    std::size_t prev = 0;
    for (std::size_t nt = 1; nt <= 128; ++nt) {
        CAPTURE(nt);
        const std::size_t v = large_route_threaded_bytes(16, nt, 128);
        REQUIRE(v >= std::max(prev, floor64));
        REQUIRE(v <= cap);
        prev = v;
    }
}

TEMPLATE_TEST_CASE("plan rejects bad sizes and handles N==1", "[coverage][route]",
                   float, double) {
    using P = admiral::detail::plan_impl<TestType>;

    REQUIRE_THROWS_AS(P(0u, true), admiral::size_error);
    REQUIRE_THROWS_AS(P(0u, true, 1u, nullptr, admiral::effort::estimate), admiral::size_error);
    REQUIRE_THROWS_AS(P(0u, true, 1u, nullptr, admiral::effort::measure), admiral::size_error);
    REQUIRE_THROWS_AS(P(0u, true, 1u, nullptr, admiral::effort::measure), admiral::size_error);

    const admiral::detail::dif_factor_plan chain;
    REQUIRE_THROWS_AS(P(13u, true, 1u, &chain), admiral::unsupported_error);

    const P fwd(1u, true), inv(1u, false);
    std::vector<std::complex<TestType>> one{{TestType(3), TestType(-1)}};
    std::vector<std::complex<TestType>> two(2);
    REQUIRE_THROWS_AS(fwd.execute(admiral::span(two)), admiral::size_error);
    fwd.execute(admiral::span(one));
    REQUIRE(one[0] == std::complex<TestType>(TestType(3), TestType(-1)));
    inv.execute(admiral::span(one));
    REQUIRE(one[0] == std::complex<TestType>(TestType(3), TestType(-1)));

    constexpr std::size_t rows = 4, stride = 3;
    std::vector<std::complex<TestType>> run(rows * stride, {TestType(0), TestType(0)});
    for (std::size_t r = 0; r < rows; ++r) run[r * stride] = {TestType(r + 1), TestType(0)};
    fwd.execute_many(run.data(), rows, stride, {TestType(2)});
    for (std::size_t r = 0; r < rows; ++r) {
        REQUIRE(run[r * stride].real() == TestType(2 * (r + 1)));
        REQUIRE(run[r * stride + 1] == std::complex<TestType>(TestType(0), TestType(0)));
    }
}

// The batch rule: execute_many takes the codelet at every catalog length, whatever route
// execute runs (batch_takes_codelet). The forced codelet plan is the reference. f32 47 runs the
// cost-node route in execute, so a many-path that follows the route differs in bits there.
TEMPLATE_TEST_CASE("execute_many takes the codelet at every catalog length", "[coverage][route]",
                   float, double) {
    using T = TestType;
    using P = admiral::detail::plan_impl<T>;
    constexpr std::size_t rows = 3;
    std::size_t off_route = 0;
    for (const bool fwd : {true, false})
        for (std::size_t n = 2; n <= 130; ++n) {
            if (!admiral::detail::batch_takes_codelet(n))
                continue;
            CAPTURE(n, fwd);
            const P p(n, fwd), ref(n, fwd, P::route_kind::codelet);
            if (p.route() != P::route_kind::codelet)
                ++off_route;
            const std::size_t stride = n + 1;
            std::vector<std::complex<T>> a(rows * stride);
            for (std::size_t i = 0; i < a.size(); ++i)
                a[i] = {T(std::sin(0.37 * double(i))), T(std::cos(0.91 * double(i)))};
            auto b = a;
            p.execute_many(a.data(), rows, stride);
            ref.execute_many(b.data(), rows, stride);
            CHECK(a == b);
        }
    // f32 47 is a cost-node cell on every ISA.
    if constexpr (sizeof(T) == 4 && admiral::detail::is_codelet_catalog(47))
        CHECK(off_route > 0);
}

TEMPLATE_TEST_CASE("prime pricing reads the route each side runs", "[coverage][route]", float,
                   double) {
    using namespace admiral::detail;
    using T = TestType;
    constexpr double W = double(xsimd::batch<T>::size);
    // Relative 1e-12: FMA contraction may round the library and the test sums apart.
    const auto near = [](double x, double y) { return std::abs(x - y) <= 1e-12 * std::abs(y); };
    CHECK(near(fft_model_cyc<T>(1024), kDifCycPerVectorOctave * 1024.0 / W * 10.0));
    // Every catalog length reads its codelet cost. A sanitizer build trims the catalog.
    for (const std::size_t n : CODELET_CATALOG_SIZES) {
        CAPTURE(n);
        CHECK(fft_model_cyc<T>(n) == leaf_cost_cyc<T>(n));
    }

    std::size_t inner_kinds[3] = {0, 0, 0};
    for (std::size_t p = 67; p < 5000; ++p) {
        if (!rader_supported(p)) continue;
        CAPTURE(p);
        const std::size_t L = p - 1;
        const rader_inner_kind kind = rader_pick_inner(L);
        ++inner_kinds[std::size_t(kind)];
        double inner = fft_model_cyc<T>(L);
        if (kind == rader_inner_kind::four_step) {
            const four_step_split s = choose_four_step_split_exec<T>(L);
            REQUIRE(s.valid());
            inner = gate_four_step_cost(s.n1, s.n2);
        }
        REQUIRE(near(rader_inner_cyc<T>(L), inner));
        REQUIRE(near(rader_model_cost<T>(p), 2.0 * inner));

        // Bluestein is priced on the pad its plan runs, smooth or power of two.
        const std::size_t M = bluestein_pick_pad<T>(p);
        REQUIRE(near(bluestein_exec_cost<T>(p), 2.0 * fft_model_cyc<T>(M)));

        // One-shot build: per-element passes plus one more transform on the same routes.
        const double rho = kind == rader_inner_kind::four_step ? kRaderBuildPerElementFourStep
                                                               : kRaderBuildPerElementDif;
        REQUIRE(near(rader_build_cost<T>(p), rho * double(L) + inner));
        const double beta = kBluesteinBuildPerPad + kBluesteinBuildPerPadVector / W;
        REQUIRE(near(bluestein_build_cost<T>(p), beta * double(M) + fft_model_cyc<T>(M)));

        REQUIRE(rader_beats_bluestein<T>(p) ==
                (rader_model_cost<T>(p) < bluestein_exec_cost<T>(p)));
        REQUIRE(rader_beats_bluestein<T>(p, true) ==
                (rader_model_cost<T>(p) + rader_build_cost<T>(p) <
                 bluestein_exec_cost<T>(p) + bluestein_build_cost<T>(p)));
    }
    // Every catalog length L with L+1 a prime in range is a codelet inner.
    std::size_t catalog_inners = 0;
    for (const std::size_t L : CODELET_CATALOG_SIZES)
        catalog_inners += L >= 66 && L < 4999 && rader_supported(L + 1);
    CHECK(inner_kinds[std::size_t(rader_inner_kind::codelet)] == catalog_inners);
    CHECK(inner_kinds[std::size_t(rader_inner_kind::iterative_dif)] > 0);

    // An ordering the formulas give for every W up to 32: at p = 2^k + 1 the Rader inner 2^k is
    // under half the Bluestein pad (M >= 2p - 1), so its two FFTs cost less.
    for (const std::size_t p : {257u, 65537u}) {
        CAPTURE(p);
        CHECK(rader_beats_bluestein<T>(p));
    }
    CHECK(inner_kinds[std::size_t(rader_inner_kind::four_step)] > 0);
}

TEMPLATE_TEST_CASE("Rader with a codelet inner transform", "[coverage][route][catalog]",
                   float, double) {
    using namespace admiral::detail;
    using P = admiral::detail::plan_impl<TestType>;
    using R = typename P::route_kind;

    std::size_t p = 0;
    for (const std::size_t L : CODELET_CATALOG_SIZES)
        if (L > 64 && rader_supported(L + 1)) p = L + 1;
    if (p == 0)
        SKIP("no catalog size L > 64 with L+1 prime, so rader_inner_kind::codelet is "
             "unreachable here; extend ADM_CODELET_EXTRA_SIZES in src/CodeletCatalog.cmake "
             "to cover it");

    CAPTURE(p);
    REQUIRE(is_codelet_catalog(p - 1));

    const auto x = make_signal<TestType>(p);
    for (const bool forward : {true, false}) {
        const P pl(p, forward, R::rader);
        REQUIRE(std::string(pl.route_name()) == "rader");
        auto got = x;
        pl.execute(admiral::span(got),
                   {forward ? TestType(1) : admiral::detail::inv_extent<TestType>(p)});
        auto ref = reference_dft(x, forward);
        if (!forward)
            for (auto& v : ref) v /= TestType(p);
        require_close(got, ref, fft_tol<TestType>(4.0));
    }
}

TEMPLATE_TEST_CASE("forced Bluestein with a codelet-catalog pad", "[coverage][route]",
                   float, double) {
    using namespace admiral::detail;
    using P = admiral::detail::plan_impl<TestType>;
    using R = typename P::route_kind;

    constexpr std::size_t n = 17;
    if (!is_codelet_catalog(admiral::detail::bit_ceil(2 * n - 1)))
        SKIP("pad 64 is outside this build's codelet catalog (sanitizer cap)");
    REQUIRE(P::route_available(R::bluestein, n));
    for (const bool forward : {true, false}) {
        const P pl(n, forward, R::bluestein);
        REQUIRE(std::string(pl.route_name()) == "bluestein");
        auto x = make_signal<TestType>(n);
        auto got = x;
        pl.execute(admiral::span(got),
                   {forward ? TestType(1) : admiral::detail::inv_extent<TestType>(n)});
        auto ref = reference_dft(x, forward);
        if (!forward)
            for (auto& v : ref) v /= TestType(n);
        require_close(got, ref, fft_tol<TestType>());
    }
}

TEST_CASE("serial four_step_large admission follows the injected line and the fallback",
          "[coverage][route][four_step_large]") {
    using namespace admiral::detail;
    constexpr std::size_t mib = std::size_t{1} << 20;
    // Absolute sizes on purpose. Deriving them from the constants would make the case pass
    // for any value of them, and the line and the A/B crossover it was read from are one
    // artifact: moving either without re-deriving the other is the defect this guards.
    {
        // Fallback pins (the shipped constants). The probe never runs while overridden,
        // so this case cannot see one host's measurement.
        const large_route_serial_override_scope pin(12 * mib, 16 * mib - 1);
        REQUIRE(large_route_serial_override(16) == 12 * mib);
        REQUIRE(large_route_serial_override(8) == 16 * mib - 1);
        REQUIRE_FALSE(routes_large<double>(262144, 1));   //  4 MiB, below the f64 fallback
        REQUIRE_FALSE(routes_large<double>(524288, 1));   //  8 MiB, likewise
        REQUIRE(routes_large<double>(2097152, 1));        // 32 MiB, above
        // f32's lower edge. The 32 MiB cap that used to close its window above is deleted
        // (a forced-route sweep measured four_step winning at every rung past it on every
        // class), so there is no upper f32 line to pin against.
        REQUIRE_FALSE(routes_large<float>(1048576, 1));   //  8 MiB, below the f32 fallback
        REQUIRE(routes_large<float>(4194304, 1));         // 32 MiB, above the 16 MiB - 1
        REQUIRE(routes_large<float>(8388608, 1));         // 64 MiB, past the deleted cap
    }
    REQUIRE(large_route_serial_override(16) == 0);  // the scope cleared both
    REQUIRE(large_route_serial_override(8) == 0);
    {
        // The seam: injected lines move admission exactly, on both sides of a rung.
        // 8 MiB f64 is rejected under the fallback and admitted under 6 MiB -- the genoa
        // bracket [4, 8] MiB answered by injection, so the adaptivity is pinned without
        // keying any host.
        const large_route_serial_override_scope pin(6 * mib, 12 * mib);
        REQUIRE(routes_large<double>(524288, 1));
        REQUIRE(routes_large<float>(2097152, 1));  // 16 MiB under a 12 MiB injected line
    }
    {
        const large_route_serial_override_scope pin(20 * mib, 24 * mib);
        REQUIRE_FALSE(routes_large<double>(524288, 1));
        REQUIRE_FALSE(routes_large<float>(2097152, 1));  // and rejected again under 24 MiB
    }
    {
        // The floor: no line admits at or below 2 MiB f64 (4 MiB f32), even a 1 KiB line.
        const large_route_serial_override_scope pin(1024, 1024);
        REQUIRE_FALSE(routes_large<double>(131072, 1)); // 2 MiB
        REQUIRE(routes_large<double>(262144, 1));       // 4 MiB
        REQUIRE_FALSE(routes_large<float>(524288, 1));  // 4 MiB
        REQUIRE(routes_large<float>(1048576, 1));       // 8 MiB
    }
    REQUIRE(large_route_serial_override(16) == 0);
    REQUIRE(large_route_serial_override(8) == 0);
}

TEST_CASE("large-route serial probe: side rule, geo-mid and ladder selection",
          "[route][four_step_large][gate]") {
    using namespace admiral::detail;
    constexpr std::size_t mib = std::size_t{1} << 20;
    // Absolute values on purpose, same discipline as the admission pins.
    REQUIRE(large_route_geo_mid(4 * mib, 8 * mib) == 5931641);    // bracket [4, 8] MiB
    REQUIRE(large_route_geo_mid(8 * mib, 16 * mib) == 11863283);  // [8, 16] MiB
    REQUIRE(large_route_geo_mid(16 * mib, 32 * mib) == 23726566); // [16, 32] MiB

    // The side rule: a tie (|ratio - 1| <= 5%) keeps the rung dif-side; only a decisive
    // four_step win moves it. icelake's 0.996/1.034 serial readings keep their rungs.
    REQUIRE(large_route_rung_dif_side(0.996));
    REQUIRE(large_route_rung_dif_side(1.034));
    REQUIRE(large_route_rung_dif_side(1.070));
    REQUIRE_FALSE(large_route_rung_dif_side(0.95));
    REQUIRE_FALSE(large_route_rung_dif_side(0.686));

    // The ladder constants are the priors the probe walks from; the envelope floors are
    // half the bottom rung (no probed line admits below it, so the router never probes).
#if defined(__aarch64__) && defined(__APPLE__)
    REQUIRE(kLargeRouteSerialF64Bytes == 16 * mib);
    REQUIRE(kLargeRouteSerialF32Bytes == 8 * mib);
#else
    REQUIRE(kLargeRouteSerialF64Bytes == 12 * mib);
    REQUIRE(kLargeRouteSerialF32Bytes == 16 * mib - 1);
#endif
    REQUIRE(kLargeRouteProbeLadderF64[0] == 4 * mib);
    REQUIRE(kLargeRouteProbeLadderF64[kLargeRouteProbeLadderCount - 1] == 16 * mib);
    REQUIRE(kLargeRouteProbeLadderF32[0] == 8 * mib);
    REQUIRE(kLargeRouteProbeLadderF32[kLargeRouteProbeLadderCount - 1] == 32 * mib);
    REQUIRE(large_route_serial_min_bytes(16) == 2 * mib);
    REQUIRE(large_route_serial_min_bytes(8) == 4 * mib);
#if defined(__aarch64__) && defined(__APPLE__)
    REQUIRE(large_route_serial_fallback(16) == 16 * mib);
    REQUIRE(large_route_serial_fallback(8) == 8 * mib);
#else
    REQUIRE(large_route_serial_fallback(16) == kLargeRouteSerialF64Bytes);
    REQUIRE(large_route_serial_fallback(8) == kLargeRouteSerialF32Bytes);
#endif

    // Selection over a walked segment: interior bracket, all-four_step bottom clamp,
    // all-dif 2x-top answer. These are the only three shapes the walk can produce.
    constexpr std::size_t lad[] = {4 * mib, 8 * mib, 16 * mib};
    const bool interior2[] = {true, false};   // dif keeps 4 MiB, four_step wins 8 MiB
    REQUIRE(large_route_serial_from_ladder(lad, interior2, 2) == 5931641);
    const bool interior3[] = {true, true, false};
    REQUIRE(large_route_serial_from_ladder(lad, interior3, 3) == 11863283);
    const bool all_fs[] = {false, false};     // four_step holds the walked segment
    REQUIRE(large_route_serial_from_ladder(lad, all_fs, 2) == 2 * mib);
    const bool all_dif[] = {true, true};      // dif holds the segment: 2x its top rung
    REQUIRE(large_route_serial_from_ladder(lad, all_dif, 2) == 16 * mib);
    // (a real walk's segment reaches a ladder edge, so 2x the segment top is 2x the
    // ladder top -- genoa f32's all-dif answer on the f32 ladder is 64 MiB)
    const bool all_dif_top[] = {true, true};
    REQUIRE(large_route_serial_from_ladder(lad + 1, all_dif_top, 2) == 32 * mib);
    // a one-rung segment (the walk's all-one-side stop) still answers
    const bool one_dif[] = {true};
    REQUIRE(large_route_serial_from_ladder(lad, one_dif, 1) == 8 * mib);
    const bool one_fs[] = {false};
    REQUIRE(large_route_serial_from_ladder(lad, one_fs, 1) == 2 * mib);
}

TEST_CASE("the serial large-route probe runs and answers inside its ladder envelope",
          "[route][four_step_large][probe]") {
    using namespace admiral::detail;
    // The machinery runs and answers inside the ladder. Its wall clock is bounded by this
    // test's ctest TIMEOUT.
    const std::size_t line64 = plan_impl<double>::probe_large_route_serial();
    const std::size_t line32 = plan_impl<float>::probe_large_route_serial();
    CAPTURE(line64, line32);
    REQUIRE(line64 >= kLargeRouteProbeLadderF64[0] / 2);
    REQUIRE(line64 <= 2 * kLargeRouteProbeLadderF64[kLargeRouteProbeLadderCount - 1]);
    REQUIRE(line32 >= kLargeRouteProbeLadderF32[0] / 2);
    REQUIRE(line32 <= 2 * kLargeRouteProbeLadderF32[kLargeRouteProbeLadderCount - 1]);
}

#ifdef FE_OVERFLOW
TEST_CASE("the serial large-route probe raises no FP flag", "[route][four_step_large][probe]") {
    using namespace admiral::detail;
    // The probe runs inside a caller's first plan build, and numpy reads the FP flags after
    // each call, so the probe must raise none. The test does not force a long walk, so nonzero
    // probe data overflows here only when the walk runs long. Positive control: the same flag
    // read sees the overflow of an in-place execute on saturated data.
    std::vector<std::complex<float>> big(64, {3e38f, 0.0f});
    std::feclearexcept(FE_ALL_EXCEPT);
    plan_impl<float>(64, true).execute(big.data(), big.data());
    REQUIRE(std::fetestexcept(FE_OVERFLOW) != 0);
    std::feclearexcept(FE_ALL_EXCEPT);
    const std::size_t line64 = plan_impl<double>::probe_large_route_serial();
    const std::size_t line32 = plan_impl<float>::probe_large_route_serial();
    const int flags = std::fetestexcept(FE_OVERFLOW | FE_INVALID | FE_DIVBYZERO);
    CAPTURE(line64, line32, flags);
    REQUIRE(flags == 0);
}
#else
TEST_CASE("the serial large-route probe raises no FP flag", "[route][four_step_large][probe]") {
    SKIP("no FP exception flags on this target (WebAssembly has none)");
}
#endif

// ---------------------------------------------------------------------------
// Zero-timing gate pins for the N-D constants the cost model does not cover: the E2
// col-batch gate's L3 threshold (kE2Len64MinL3PerCoreBytes), the rank-2 fast path's
// admission terms, and the granule-reachability col-codelet predicate. Every cell
// feeds synthetic inputs, so no verdict moves with the probing host — this is the fix
// for the cohort-tuned-constant disease, where a pin read off host A's probe silently
// stops constraining on host B. Runtime REQUIREs, matching this TU's other constant
// pins: a compile-time assert would fail the build before naming the moved cell.

TEST_CASE("e2_len_cap_of answers from L3 per PHYSICAL core on synthetic topologies",
          "[route][nd][gate]") {
    using admiral::detail::cache_bytes;
    using admiral::detail::e2_len_cap_of;

    constexpr std::size_t mib = std::size_t{1} << 20;
    const auto cap = [](std::size_t l3, std::size_t phys) {
        return e2_len_cap_of(cache_bytes{/*l2=*/0, l3, /*l3_cores=*/0, phys, /*l1d=*/0});
    };

    // Absolute byte values on purpose, astride the fitted 2 MiB-per-physical-core line:
    // deriving the slices from kE2Len64MinL3PerCoreBytes would pass for any value of the
    // constant, and the threshold and the knob A/B it was read from are one artifact.
    struct row {
        std::size_t l3, phys, want;
    };
    for (const row r : {row{2 * mib - 1, 1, 32},   // closest slice below the line
                        row{2 * mib, 1, 64},       // on the line
                        row{2 * mib + 512, 1, 64}, // just above
                        row{4 * mib - 1, 2, 32},   // per-core 2 MiB - 1 over two cores
                        row{45 * mib, 16, 64},     // 2.8 MiB per physical core
                        row{45 * mib, 32, 32},     // same total, an SMT-flavored count
                        row{0, 8, 32},             // l3 unprobed
                        row{96 * mib, 0, 32}}) {   // divisor unprobed
        CAPTURE(r.l3, r.phys);
        REQUIRE(cap(r.l3, r.phys) == r.want);
    }
}

TEMPLATE_TEST_CASE("fast2d gate pins the shapes astride its admission terms",
                   "[route][nd][gate]", float, double) {
    using admiral::detail::is_codelet_catalog;
    using admiral::detail::nd_runtime_plan;

    // test_nd.cpp's bit-identity case already builds plans this cheap way in-test, and
    // uses_fast2d() IS the gate's evaluated terms, so the pin reads the flag rather
    // than duplicating the predicate.
    const auto fast2d = [](const auto& shape) {
        return nd_runtime_plan<TestType>(
                   admiral::span<const std::size_t>(shape.data(), shape.size()), true)
            .uses_fast2d();
    };
    using s2 = std::array<std::size_t, 2>;
    using s3 = std::array<std::size_t, 3>;

    // Fully admitted, every term true. Col extents <= 32 hold at both gate-cap values
    // (32 and 64), and 12/16 are catalogued in the fullest and in the sanitizer-trimmed
    // catalog alike, so these cells cannot move with host or build flavor.
    REQUIRE(fast2d(s2{16, 16}));
    REQUIRE(fast2d(s2{12, 16}));

    // One term flipped per shape:
    REQUIRE_FALSE(fast2d(s2{1, 16}));      // col extent 1
    REQUIRE_FALSE(fast2d(s2{16, 1}));      // row extent 1
    REQUIRE_FALSE(fast2d(s3{4, 16, 16}));  // rank 3
    // 96 is codelet-supported (11-smooth) but outside the catalog in every shipped
    // flavor: the row axis needs codelet_dispatch_many's catalog, not mere support.
    REQUIRE_FALSE(fast2d(s2{16, 96}));
    // The gate's serial term is unpinnable at plan level: every admitted shape is below
    // kThreadMinElems, so a thread request resolves back to pool == nullptr and the
    // gate sees a serial plan either way.
    if constexpr (is_codelet_catalog(32))  // trimmed catalog stops at 16
        REQUIRE(fast2d(s2{32, 32}));
    if constexpr (is_codelet_catalog(120))
        // Catalogued, 11-smooth, but past min(e2_len_cap(), kFourStepLeafMax) <= 64 at
        // any cap value, so the col axis can never take the arm the gate wants.
        REQUIRE_FALSE(fast2d(s2{120, 16}));
}

TEMPLATE_TEST_CASE("granule reachability pins the col-codelet predicate astride its terms",
                   "[route][nd][gate][granule]", float, double) {
    using admiral::detail::is_codelet_catalog;
    using admiral::detail::make_nd_axis_state;

    const auto col_codelet = [](std::size_t len, std::size_t inner) {
        return make_nd_axis_state<TestType>(len, inner, true, /*innermost=*/false)
            .col_codelet;
    };

    // The axis state a {12, 10, 9} plan builds for its outermost axis: len 12 is
    // catalogued, 11-smooth and under every e2 cap (12 <= 32), and ONLY
    // inner = 10*9 = 90 > 64 keeps the granule-reachable col-codelet arm off.
    REQUIRE_FALSE(col_codelet(12, 90));
    // The positive cell: {12, 12} puts the same length at inner 12 <= 64.
    REQUIRE(col_codelet(12, 12));
    // Astride the inner <= 64 term, one over the line in each direction.
    REQUIRE(col_codelet(12, 64));
    REQUIRE_FALSE(col_codelet(12, 65));
    if constexpr (is_codelet_catalog(120))
        // Catalogued and 11-smooth, but past min(e2_len_cap(), kFourStepLeafMax) <= 64
        // at any cap value: no host ever routes this length through the arm.
        REQUIRE_FALSE(col_codelet(120, 8));
}

TEMPLATE_TEST_CASE("fast3d gate pins the cube shapes astride its admission terms",
                   "[route][nd][gate][granule]", float, double) {
    using admiral::detail::is_codelet_catalog;
    using admiral::detail::kGranuleFmaddsub;
    using admiral::detail::nd_runtime_plan;

    // uses_fast3d() IS the gate's evaluated terms, so the pin reads the flag rather
    // than duplicating the predicate (the fast2d pin's own convention, above).
    const auto fast3d = [](const auto& shape) {
        return nd_runtime_plan<TestType>(
                   admiral::span<const std::size_t>(shape.data(), shape.size()), true)
            .uses_fast3d();
    };
    using s2 = std::array<std::size_t, 2>;
    using s3 = std::array<std::size_t, 3>;
    using s4 = std::array<std::size_t, 4>;

#ifndef ADM_GRANULE_ADMIT_OFF
    if constexpr (kGranuleFmaddsub && is_codelet_catalog(4) && is_codelet_catalog(8)) {
        // Fully admitted, every term true. 4 and 8 are in every catalog flavor (the
        // sanitizer trim stops at 16), so these cells cannot move with host or build.
        REQUIRE(fast3d(s3{4, 4, 4}));
        REQUIRE(fast3d(s3{8, 8, 8}));
    } else {
        REQUIRE_FALSE(fast3d(s3{4, 4, 4}));
        REQUIRE_FALSE(fast3d(s3{8, 8, 8}));
    }
#else
    // The ADM_GRANULE_ADMIT_OFF define folds the cube predicate false with the rows/cols one.
    REQUIRE_FALSE(fast3d(s3{4, 4, 4}));
    REQUIRE_FALSE(fast3d(s3{8, 8, 8}));
#endif

    // One term flipped per shape:
    REQUIRE_FALSE(fast3d(s3{4, 4, 8}));      // extents unequal
    REQUIRE_FALSE(fast3d(s3{8, 8, 16}));
    REQUIRE_FALSE(fast3d(s2{8, 8}));         // rank 2
    REQUIRE_FALSE(fast3d(s4{4, 4, 4, 4}));   // rank 4
    REQUIRE_FALSE(fast3d(s3{12, 12, 12}));   // equal extents but outside the cube set
    // The gate's serial term is unpinnable at plan level, for fast2d's reason: the
    // admitted cubes are below kThreadMinElems, so a thread request resolves back to
    // pool == nullptr and the gate sees a serial plan either way.
}

TEMPLATE_TEST_CASE("fast3d cube execution matches the separable 3-D reference",
                   "[route][nd][granule]", float, double) {
    if constexpr (!admiral::detail::kGranuleFmaddsub) {
        SKIP("granule dialect compiled out at this ISA");
    }
#ifdef ADM_GRANULE_ADMIT_OFF
    SKIP("granule admission compiled out (ADM_GRANULE_ADMIT_OFF)");
#endif
    using T = TestType;
    unsigned seed = 61;
    for (const std::size_t n : {std::size_t{4}, std::size_t{8}}) {
        const std::size_t n3 = n * n * n;
        const std::array<std::size_t, 3> shape{n, n, n};
        for (const bool forward : {true, false}) {
            CAPTURE(n, forward);
            const auto in = make_input<T>(n3, seed++);
            admiral::detail::nd_runtime_plan<T> p(
                admiral::span<const std::size_t>(shape.data(), shape.size()), forward);
            REQUIRE(p.uses_fast3d());

            // The seat folds the whole factor into one pass; mirror by scaling the
            // unnormalized reference once. The inverse runs at the round-trip factor 1/N^3.
            const auto ref0 = reference_cube3d<T, long double>(in, n, forward);
            std::vector<std::complex<long double>> ref(n3);
            const long double def = forward ? 1.0L : 1.0L / static_cast<long double>(n3);
            for (std::size_t i = 0; i < n3; ++i) ref[i] = ref0[i] * def;
            const T fct = admiral::detail::default_transform_fct<T>(forward, n3);

            auto a = in;
            p.execute(a.data(), fct);
            require_close_pointwise(a, ref);

            std::vector<std::complex<T>> b(n3);
            p.execute(in.data(), b.data(), fct);
            require_close_pointwise(b, ref);

            // A custom factor rides the same single fold on both plan kinds.
            std::vector<std::complex<T>> c(n3);
            p.execute(in.data(), c.data(), T(2));
            std::vector<std::complex<long double>> refc(n3);
            for (std::size_t i = 0; i < n3; ++i) refc[i] = ref0[i] * 2.0L;
            require_close_pointwise(c, refc);
        }
    }
}

TEMPLATE_TEST_CASE("one-shot pricing routes large primes on build+execute",
                   "[route][oneshot]", float, double) {
    using P = admiral::detail::plan_impl<TestType>;
    const auto route_of = [](std::size_t n, admiral::effort eff) {
        const P p(n, true, std::size_t(1), nullptr, eff, false);
        return std::string(p.route_name());
    };
    // effort::fast prices the plan build into the route choice. A four_step Rader inner builds
    // its twiddle table per plan, and Bluestein won the measured fresh plan+execute at every
    // such prime tested.
    for (const std::size_t n : {691u, 1021u, 3121u}) {
        CAPTURE(n);
        CHECK(route_of(n, admiral::effort::fast) == "bluestein");
    }
    // Each effort follows its gate: execute only, or build+execute under effort::fast.
    for (const std::size_t n : {1009u, 2113u, 65537u}) {
        CAPTURE(n);
        const bool fast = admiral::detail::rader_beats_bluestein<TestType>(n, true);
        const bool reuse = admiral::detail::rader_beats_bluestein<TestType>(n);
        CHECK(route_of(n, admiral::effort::fast) == (fast ? "rader" : "bluestein"));
        CHECK(route_of(n, admiral::effort::estimate) == (reuse ? "rader" : "bluestein"));
    }
    // A reused plan at 65537 runs Rader: its power-of-two inner is half the Bluestein pad.
    CHECK(route_of(65537, admiral::effort::estimate) == "rader");
}

TEMPLATE_TEST_CASE("one-shot pricing vetoes a ranked Rader pick that loses build+execute",
                   "[route][oneshot]", float, double) {
    using P = admiral::detail::plan_impl<TestType>;
    const auto route_of = [](std::size_t n, admiral::effort eff) {
        const P p(n, true, std::size_t(1), nullptr, eff, false);
        return std::string(p.route_name());
    };
    // Up to BASE_MODEL_NMAX the fitted ranking picks the route and prices execute only. Under
    // effort::fast a ranked Rader pick must also win the build+execute gate, else the plan takes
    // the next ranked route. Where no ranked pick loses the gate (AVX2 f64), it checks keeps only.
    std::size_t ranked = 0;
    for (std::size_t p = 2; p <= admiral::detail::BASE_MODEL_NMAX; ++p) {
        if (!admiral::detail::rader_supported(p)) continue;
        if (route_of(p, admiral::effort::estimate) != "rader") continue;
        CAPTURE(p);
        ++ranked;
        const bool keep = admiral::detail::rader_beats_bluestein<TestType>(p, true);
        CHECK((route_of(p, admiral::effort::fast) == "rader") == keep);
    }
    REQUIRE(ranked > 0);
}

TEMPLATE_TEST_CASE("a catalog length takes the codelet", "[route]", float, double) {
    using P = admiral::detail::plan_impl<TestType>;
    const auto route = [](std::size_t n) {
        return std::string(
            P(n, true, std::size_t(1), nullptr, admiral::effort::estimate, false).route_name());
    };
    // The codelet is one pass. The chain over the same length makes two or more passes through
    // scratch. The fitted ranking chose the chain at these lengths before the override.
    const std::vector<std::size_t> chain_lengths = sizeof(TestType) == 4
                                                       ? std::vector<std::size_t>{9, 18, 42, 50}
                                                       : std::vector<std::size_t>{9, 27, 360};
    // A sanitizer build trims the catalog (src/CodeletCatalog.cmake), and a length outside it
    // has no codelet. 9 is in every catalog, so the loop always checks one codelet route.
    REQUIRE(admiral::detail::is_codelet_catalog(9));
    for (const std::size_t n : chain_lengths) {
        CAPTURE(n);
        if (admiral::detail::is_codelet_catalog(n))
            CHECK(route(n) == "codelet");
        else
            CHECK(route(n) != "codelet");
    }
    // The codelet at a prime catalog length loses to Bluestein (f32 47 2.59x). The ranking already
    // picks the codelet at f64 47 and, on x86-64-v3, at f32 59.
    if constexpr (sizeof(TestType) == 4)
        CHECK(route(47) != "codelet");
    // 66..84 are 11-smooth and outside the catalog: the guard keeps them off the codelet.
    for (std::size_t n = 66; n <= 84; ++n) {
        CAPTURE(n);
        CHECK(route(n) != "codelet");
    }
}
