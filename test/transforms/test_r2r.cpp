#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <admiral/admiral.hpp>
#include <admiral/detail/cxx_compat.hpp>
#include "utils/reference.hpp"

namespace {

constexpr admiral::r2r_kind kKinds[] = {admiral::r2r_kind::dct2, admiral::r2r_kind::dct3,
                                        admiral::r2r_kind::dst2, admiral::r2r_kind::dst3,
                                        admiral::r2r_kind::dct1, admiral::r2r_kind::dst1,
                                        admiral::r2r_kind::dct4, admiral::r2r_kind::dst4};

// The scale that makes forward then inverse the identity.
template<typename T>
T rt_scale(admiral::r2r_kind kind, std::size_t N) {
    if (kind == admiral::r2r_kind::dct1)
        return T(1) / T(2 * (N - 1));
    if (kind == admiral::r2r_kind::dst1)
        return T(1) / T(2 * (N + 1));
    return T(1) / T(2 * N);
}

std::size_t min_size(admiral::r2r_kind kind) {
    return kind == admiral::r2r_kind::dct1 ? 2 : 1;
}

template<typename T>
std::vector<long double> oracle(admiral::r2r_kind kind, const std::vector<T>& x) {
    const std::size_t N = x.size();
    const long double pi = admiral::detail::numbers::pi_v<long double>;
    const auto ld = [](auto v) { return static_cast<long double>(v); };
    // cos and sin of pi * num / den, with num reduced modulo the period first.
    const auto cosp = [&](std::size_t num, std::size_t den) {
        return std::cos(pi * ld(num % (2 * den)) / ld(den));
    };
    const auto sinp = [&](std::size_t num, std::size_t den) {
        return std::sin(pi * ld(num % (2 * den)) / ld(den));
    };
    std::vector<long double> y(N);
    for (std::size_t k = 0; k < N; ++k) {
        long double s = 0;
        switch (kind) {
            case admiral::r2r_kind::dct2:
                for (std::size_t n = 0; n < N; ++n)
                    s += 2 * ld(x[n]) * std::cos(pi * ld(k) * ld(2 * n + 1) / ld(2 * N));
                break;
            case admiral::r2r_kind::dct3:
                s = ld(x[0]);
                for (std::size_t n = 1; n < N; ++n)
                    s += 2 * ld(x[n]) * std::cos(pi * ld(n) * ld(2 * k + 1) / ld(2 * N));
                break;
            case admiral::r2r_kind::dst2:
                for (std::size_t n = 0; n < N; ++n)
                    s += 2 * ld(x[n]) * std::sin(pi * ld(k + 1) * ld(2 * n + 1) / ld(2 * N));
                break;
            case admiral::r2r_kind::dst3:
                s = (k % 2 == 0 ? 1.0L : -1.0L) * ld(x[N - 1]);
                for (std::size_t n = 0; n + 1 < N; ++n)
                    s += 2 * ld(x[n]) * std::sin(pi * ld(n + 1) * ld(2 * k + 1) / ld(2 * N));
                break;
            case admiral::r2r_kind::dct1:
                s = ld(x[0]) + (k % 2 == 0 ? 1.0L : -1.0L) * ld(x[N - 1]);
                for (std::size_t n = 1; n + 1 < N; ++n)
                    s += 2 * ld(x[n]) * cosp(n * k, N - 1);
                break;
            case admiral::r2r_kind::dst1:
                for (std::size_t n = 0; n < N; ++n)
                    s += 2 * ld(x[n]) * sinp((n + 1) * (k + 1), N + 1);
                break;
            case admiral::r2r_kind::dct4:
                for (std::size_t n = 0; n < N; ++n)
                    s += 2 * ld(x[n]) * cosp((2 * n + 1) * (2 * k + 1), 4 * N);
                break;
            case admiral::r2r_kind::dst4:
                for (std::size_t n = 0; n < N; ++n)
                    s += 2 * ld(x[n]) * sinp((2 * n + 1) * (2 * k + 1), 4 * N);
                break;
        }
        y[k] = s;
    }
    return y;
}

template<typename T>
constexpr double r2r_tol() {
    return std::is_same_v<T, float> ? 2e-4 : 1e-11;
}

}

TEMPLATE_TEST_CASE("DCT/DST match the direct sum in both directions", "[r2r]", float, double) {
    using admiral::r2r_kind;
    for (std::size_t N = 1; N <= 70; ++N) {
        for (const r2r_kind kind : kKinds) {
            if (N < min_size(kind))
                continue;
            const auto x = make_real_input<TestType>(N, 12345u + static_cast<unsigned>(N));
            admiral::plan_r2r<TestType> p(N, kind);
            std::vector<TestType> y(N), rt(N);
            p.forward(x.data(), y.data());
            p.inverse(y.data(), rt.data(), rt_scale<TestType>(kind, N));
            CAPTURE(N, static_cast<int>(kind));
            CHECK(relerrtwonorm(oracle(kind, x), y) < r2r_tol<TestType>());
            CHECK(relerrtwonorm(x, rt) < r2r_tol<TestType>());
        }
    }
    for (const std::size_t N : {26u, 46u, 96u, 100u, 121u, 128u, 210u, 251u, 256u, 360u, 512u,
                                1000u, 1009u, 4096u, 4099u}) {
        for (const r2r_kind kind : kKinds) {
            const auto x = make_real_input<TestType>(N, 999u + static_cast<unsigned>(N));
            admiral::plan_r2r<TestType> p(N, kind);
            std::vector<TestType> y(N), rt(N);
            p.forward(admiral::span<const TestType>(x), admiral::span<TestType>(y));
            p.inverse(admiral::span<const TestType>(y), admiral::span<TestType>(rt),
                      rt_scale<TestType>(kind, N));
            CAPTURE(N, static_cast<int>(kind));
            CHECK(relerrtwonorm(oracle(kind, x), y) < r2r_tol<TestType>());
            CHECK(relerrtwonorm(x, rt) < r2r_tol<TestType>());
        }
    }
}

TEMPLATE_TEST_CASE("Batched r2r rows equal the same rows one at a time", "[r2r]", float, double) {
    using admiral::r2r_kind;
    for (const std::size_t N : {5u, 8u, 12u, 17u, 64u}) {
        for (const std::size_t rows : {2u, 3u, 9u}) {
            for (const r2r_kind kind : kKinds) {
                const auto x =
                    make_real_input<TestType>(
                        N * rows, 7u + admiral::detail::width_cast<unsigned>(N * rows));
                admiral::plan_r2r<TestType> batched(N, kind, rows);
                admiral::plan_r2r<TestType> single(N, kind);
                std::vector<TestType> got(N * rows), want(N * rows);
                batched.forward(x.data(), got.data());
                for (std::size_t r = 0; r < rows; ++r)
                    single.forward(x.data() + r * N, want.data() + r * N);
                CAPTURE(N, rows, static_cast<int>(kind));
                CHECK(relerrtwonorm(want, got) < r2r_tol<TestType>());
            }
        }
    }
}

TEMPLATE_TEST_CASE("Threaded r2r equals the serial plan", "[r2r]", float, double) {
    using admiral::r2r_kind;
    const std::size_t shapes[][2] = {{40, 12}, {512, 80}, {513, 80}};
    for (const auto& [N, rows] : shapes) {
        for (const r2r_kind kind : kKinds) {
            const auto x = make_real_input<TestType>(N * rows, 88u + static_cast<unsigned>(kind));
            admiral::plan_r2r<TestType> mt(N, kind, rows, {4});
            admiral::plan_r2r<TestType> st(N, kind, rows);
            std::vector<TestType> got(N * rows), want(N * rows), rt(N * rows);
            mt.forward(x.data(), got.data());
            st.forward(x.data(), want.data());
            mt.inverse(got.data(), rt.data(), rt_scale<TestType>(kind, N));
            CAPTURE(N, rows, static_cast<int>(kind));
            CHECK(relerrtwonorm(want, got) < r2r_tol<TestType>());
            CHECK(relerrtwonorm(x, rt) < r2r_tol<TestType>());
        }
    }
}

// fct scales the unnormalized kind in both directions, so a default call equals fct 1.
TEMPLATE_TEST_CASE("r2r fct scales the unnormalized kind", "[r2r]", float, double) {
    constexpr std::size_t N = 24;
    const auto x = make_real_input<TestType>(N, 4242u);
    std::vector<TestType> a(N), b(N);

    admiral::plan_r2r<TestType> p2(N, admiral::r2r_kind::dct2);
    p2.forward(x.data(), a.data());
    p2.forward(x.data(), b.data(), TestType(1));
    CHECK(a == b);
    p2.forward(x.data(), b.data(), TestType(3));
    for (std::size_t i = 0; i < N; ++i) CHECK(b[i] == TestType(3) * a[i]);

    admiral::plan_r2r<TestType> p3(N, admiral::r2r_kind::dct3);
    p3.forward(x.data(), a.data());
    p3.forward(x.data(), b.data(), TestType(1));
    CHECK(a == b);
    p3.forward(x.data(), b.data(), TestType(3));
    for (auto& v : a)
        v *= TestType(3);
    CHECK(relerrtwonorm(a, b) < r2r_tol<TestType>());
}

TEMPLATE_TEST_CASE("r2r runs in place", "[r2r]", float, double) {
    using admiral::r2r_kind;
    for (const std::size_t N : {7u, 16u, 45u}) {
        for (const r2r_kind kind : kKinds) {
            const auto x = make_real_input<TestType>(N * 3, 31u + static_cast<unsigned>(N));
            auto inplace = x;
            std::vector<TestType> oop(N * 3);
            admiral::plan_r2r<TestType> p(N, kind, 3);
            p.forward(x.data(), oop.data());
            p.forward(inplace.data(), inplace.data());
            CAPTURE(N, static_cast<int>(kind));
            CHECK(inplace == oop);
        }
    }
}

TEST_CASE("plan_r2r rejects empty sizes and mismatched spans", "[r2r]") {
    CHECK_THROWS_AS(admiral::plan_r2r<double>(0, admiral::r2r_kind::dct2), admiral::size_error);
    CHECK_THROWS_AS(admiral::plan_r2r<double>(8, admiral::r2r_kind::dct2, 0),
                    admiral::size_error);
    CHECK_THROWS_AS(admiral::plan_r2r<double>(1, admiral::r2r_kind::dct1), admiral::size_error);
    for (const auto kind : kKinds)
        CHECK_THROWS_AS(admiral::plan_r2r<double>(0, kind), admiral::size_error);
    admiral::plan_r2r<double> p(8, admiral::r2r_kind::dct2, 2);
    CHECK(p.size() == 16);
    std::vector<double> a(16), b(8);
    CHECK_THROWS_AS(p.forward(admiral::span<const double>(a), admiral::span<double>(b)),
                    admiral::size_error);
}
