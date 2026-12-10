#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "utils/reference.hpp"

#include <admiral/admiral.hpp>
#include <admiral/detail/cxx_compat.hpp>
#include <admiral/detail/nd_plan.hpp>
#include <admiral/detail/simd_swizzle.hpp>

#include <array>
#include <complex>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace Catch::Matchers;

template<std::size_t Dim>
std::size_t cplx_count(std::array<std::size_t, Dim> shape) {
    shape[Dim - 1] = shape[Dim - 1] / 2 + 1;
    return shape_product(shape);
}

template<typename T, std::size_t Dim>
void check_forward_analytical(std::array<std::size_t, Dim> shape, unsigned seed) {
    const std::size_t n = shape_product(shape);

    std::array<std::size_t, Dim> K;
    for (std::size_t d = 0; d < Dim; ++d)
        K[d] = (shape[d] > 1) ? ((seed + 1u + static_cast<unsigned>(d)) % shape[d]) : 0u;

    std::vector<std::complex<T>> in(n);
    for (std::size_t flat = 0; flat < n; ++flat) {
        std::size_t tmp = flat;
        long double turns = 0.0L;
        for (std::size_t d = Dim; d-- > 0; ) {
            const std::size_t nd = tmp % shape[d];
            tmp /= shape[d];
            turns += turn_fraction(K[d], nd, shape[d]);
        }
        in[flat] = unit_phasor<T>(turns);
    }

    auto out = in;
    admiral::forward(out.data(), shape);

    std::size_t K_flat = 0;
    for (std::size_t d = 0; d < Dim; ++d)
        K_flat = K_flat * shape[d] + K[d];

    std::vector<std::complex<T>> expected(n, std::complex<T>(T(0), T(0)));
    expected[K_flat] = std::complex<T>(static_cast<T>(n), T(0));
    INFO("forward analytical Dim=" << Dim << " Ntot=" << n);
    require_close(out, expected, fft_tol<T>());
}

template<typename T, std::size_t Dim>
void check_roundtrip(std::array<std::size_t, Dim> shape, unsigned seed) {
    const std::size_t n = shape_product(shape);
    const auto in = make_input<T>(n, seed);

    auto out = in;
    admiral::forward(out.data(), shape);
    admiral::inverse(out.data(), shape);

    const double tol = fft_tol<T>();
    INFO("round-trip Dim=" << Dim << " Ntot=" << n);
    require_close(out, in, tol);
}

template<typename T, std::size_t Dim>
void check_parseval(std::array<std::size_t, Dim> shape, unsigned seed) {
    const std::size_t n = shape_product(shape);
    const auto in = make_input<T>(n, seed);

    auto out = in;
    admiral::forward(out.data(), shape);

    INFO("Dim=" << Dim);
    require_parseval<T>(in, out, n);
}

template<typename T, std::size_t Dim>
void check_r2c_analytical(std::array<std::size_t, Dim> shape) {
    const std::size_t n = shape_product(shape);
    std::vector<T> in(n, T(1));
    std::vector<std::complex<T>> out(cplx_count(shape));
    admiral::forward(in.data(), out.data(), shape);

    std::vector<std::complex<T>> expected(out.size(), std::complex<T>(T(0), T(0)));
    expected[0] = std::complex<T>(static_cast<T>(n), T(0));
    INFO("r2c DC check Dim=" << Dim << " Ntot=" << n);
    require_close(out, expected, fft_tol<T>());
}

template<typename T, std::size_t Dim>
void check_r2c_roundtrip(std::array<std::size_t, Dim> shape, unsigned seed) {
    const std::size_t n = shape_product(shape);
    const auto in = make_real_input<T>(n, seed);

    std::vector<std::complex<T>> spec(cplx_count(shape));
    admiral::forward(in.data(), spec.data(), shape);
    std::vector<T> back(n);
    admiral::inverse(spec.data(), back.data(), shape);

    INFO("r2c round-trip Dim=" << Dim << " Ntot=" << n);
    require_close(back, in, fft_tol<T>());
}

TEMPLATE_TEST_CASE("2D FFT vs analytical (forward)", "[nd][2d]", float, double) {
    using T = TestType;
    check_forward_analytical<T, 2>({8, 8}, 1);
    check_forward_analytical<T, 2>({16, 32}, 2);
    check_forward_analytical<T, 2>({64, 64}, 3);
    check_forward_analytical<T, 2>({6, 9}, 4);
    check_forward_analytical<T, 2>({12, 15}, 5);
    check_forward_analytical<T, 2>({20, 35}, 6);
    check_forward_analytical<T, 2>({7, 7}, 7);
    check_forward_analytical<T, 2>({32, 32}, 8);
    check_forward_analytical<T, 2>({11, 22}, 9);
}

TEMPLATE_TEST_CASE("2D FFT mixed/fallback column routes vs analytical", "[nd][2d][fallback]",
                   float, double) {
    using T = TestType;
    check_forward_analytical<T, 2>({17, 8}, 11);
    check_forward_analytical<T, 2>({8, 17}, 12);
    check_forward_analytical<T, 2>({19, 8}, 13);
    check_forward_analytical<T, 2>({8, 19}, 14);
    check_forward_analytical<T, 2>({31, 16}, 15);
    check_forward_analytical<T, 2>({16, 31}, 16);
}

TEMPLATE_TEST_CASE("2D FFT round-trip identity", "[nd][2d][roundtrip]", float, double) {
    using T = TestType;
    check_roundtrip<T, 2>({8, 8}, 21);
    check_roundtrip<T, 2>({16, 32}, 22);
    check_roundtrip<T, 2>({12, 15}, 23);
    check_roundtrip<T, 2>({17, 19}, 24);
    check_roundtrip<T, 2>({31, 9}, 25);
    check_roundtrip<T, 2>({64, 64}, 26);
}

TEMPLATE_TEST_CASE("2D FFT Parseval", "[nd][2d][parseval]", float, double) {
    using T = TestType;
    for (const std::array<std::size_t, 2> shape : {std::array<std::size_t, 2>{16, 16},
                                                   {12, 20},
                                                   {32, 8}}) {
        const unsigned seed = 31 + unsigned(shape[1]);
        check_parseval<T, 2>(shape, seed);
        check_forward_analytical<T, 2>(shape, seed);
    }
}

TEMPLATE_TEST_CASE("2D FFT degenerate extents", "[nd][2d][edge]", float, double) {
    using T = TestType;
    check_forward_analytical<T, 2>({1, 16}, 41);
    check_forward_analytical<T, 2>({16, 1}, 42);
    check_roundtrip<T, 2>({1, 13}, 43);
    check_roundtrip<T, 2>({13, 1}, 44);
}

TEMPLATE_TEST_CASE("rank-0 plan is the identity", "[nd][edge]", float, double) {
    using T = TestType;
    using C = std::complex<T>;
    admiral::plan<T> p(std::array<std::size_t, 0>{});
    REQUIRE(p.size() == 1);

    C a{T(2), T(-3)};
    p.forward(&a);
    REQUIRE(a == C{T(2), T(-3)});

    C dst{T(99), T(99)};
    p.forward(&a, &dst);
    REQUIRE(dst == C{T(2), T(-3)});

    p.inverse(&a, &dst, T(0.25));
    REQUIRE(dst == C{T(0.5), T(-0.75)});
    p.forward(&a, T(0.25));
    REQUIRE(a == C{T(0.5), T(-0.75)});
}

TEMPLATE_TEST_CASE("2D large-outer/small-inner vs analytical", "[nd][2d][small-inner]",
                   float, double) {
    using T = TestType;
    check_forward_analytical<T, 2>({256, 16}, 301);
    check_forward_analytical<T, 2>({1024, 64}, 302);
    check_forward_analytical<T, 2>({60, 60}, 303);
    check_forward_analytical<T, 2>({128, 20}, 304);
    check_roundtrip<T, 2>({256, 16}, 311);
    check_roundtrip<T, 2>({60, 60}, 312);
    check_roundtrip<T, 2>({1024, 64}, 313);
}

TEST_CASE("2D 16384-long strided f64 axis vs analytical", "[nd][2d]") {
    check_forward_analytical<double, 2>({16384, 4}, 321);
    check_roundtrip<double, 2>({16384, 4}, 322);
}

TEMPLATE_TEST_CASE("1D via nd_plan matches legacy 1D FFT", "[nd][1d]", float, double) {
    using T = TestType;
    for (std::size_t N : {std::size_t{8}, std::size_t{16}, std::size_t{7},
                          std::size_t{13}, std::size_t{31}, std::size_t{60}}) {
        const auto in = make_input<T>(N, admiral::detail::width_cast<unsigned>(N + 100));

        std::vector<std::complex<T>> legacy(N);
        admiral::forward<T>(admiral::span<const std::complex<T>>(in), admiral::span(legacy));

        auto nd = in;
        admiral::forward(nd.data(), {N});

        const double tol = fft_tol<T>();
        INFO("Dim=1 N=" << N);
        require_close(nd, legacy, tol);
    }
}

TEMPLATE_TEST_CASE("3D FFT smoke vs analytical", "[nd][3d]", float, double) {
    using T = TestType;
    check_forward_analytical<T, 3>({4, 4, 4}, 51);
    check_forward_analytical<T, 3>({2, 3, 5}, 52);
    check_forward_analytical<T, 3>({8, 4, 2}, 53);
    check_roundtrip<T, 3>({4, 5, 6}, 54);
    check_roundtrip<T, 3>({8, 8, 8}, 55);
}

TEMPLATE_TEST_CASE("3D FFT Parseval", "[nd][3d][parseval]", float, double) {
    using T = TestType;
    for (const std::array<std::size_t, 3> shape : {std::array<std::size_t, 3>{8, 8, 8},
                                                   {6, 10, 4},
                                                   {5, 5, 5}}) {
        const unsigned seed = 101 + unsigned(shape[2]);
        check_parseval<T, 3>(shape, seed);
        check_forward_analytical<T, 3>(shape, seed);
    }
}

TEMPLATE_TEST_CASE("3D FFT fallback-route axes vs analytical", "[nd][3d][fallback]", float, double) {
    using T = TestType;
    check_forward_analytical<T, 3>({17, 8, 8}, 111);
    check_forward_analytical<T, 3>({8, 31, 8}, 112);
    check_forward_analytical<T, 3>({8, 8, 19}, 113);
    check_roundtrip<T, 3>({31, 8, 9}, 114);
}

TEMPLATE_TEST_CASE("3D FFT degenerate extents", "[nd][3d][edge]", float, double) {
    using T = TestType;
    check_forward_analytical<T, 3>({1, 8, 8}, 121);
    check_forward_analytical<T, 3>({8, 1, 8}, 122);
    check_forward_analytical<T, 3>({8, 8, 1}, 123);
    check_roundtrip<T, 3>({1, 13, 1}, 124);
}

TEMPLATE_TEST_CASE("4D FFT smoke vs analytical", "[nd][4d]", float, double) {
    using T = TestType;
    check_forward_analytical<T, 4>({4, 4, 4, 4}, 131);
    check_roundtrip<T, 4>({2, 3, 4, 5}, 132);
}

TEMPLATE_TEST_CASE("r2c forward vs analytical", "[nd][r2c]", float, double) {
    using T = TestType;
    check_r2c_analytical<T, 1>({64});
    check_r2c_analytical<T, 1>({30});
    check_r2c_analytical<T, 1>({15});
    check_r2c_analytical<T, 2>({8, 16});
    check_r2c_analytical<T, 2>({12, 20});
    check_r2c_analytical<T, 2>({8, 15});
    check_r2c_analytical<T, 2>({6, 16});
    check_r2c_analytical<T, 2>({14, 24});
    check_r2c_analytical<T, 3>({4, 6, 8});
    check_r2c_analytical<T, 3>({5, 4, 6});
    check_r2c_analytical<T, 3>({4, 4, 9});
}

// The row pass of a rank-2 r2c with 16 rows runs W-row tiles where the power-of-two part of
// n / 2 is below W: an odd half length (n = 30, 150) at every SIMD width. Against the first
// n / 2 + 1 columns of the rank-2 c2c of the same data, which shares no code with the real
// tiles. A catalog half length up to 64 runs the tile codelets; n = 150 (M = 75) runs the
// multipass tables.
TEMPLATE_TEST_CASE("r2c tile rows match the half spectrum of c2c", "[nd][r2c]", float, double) {
    using T = TestType;
    using C = std::complex<T>;
    constexpr std::size_t rows = 16;
    for (const std::size_t n : {4u, 8u, 30u, 36u, 60u, 100u, 120u, 150u}) {
        const std::size_t nh = n / 2 + 1;
        const auto x = make_real_input<T>(rows * n, 0x7111u + unsigned(n));
        std::vector<C> got(rows * nh), full(rows * n), want(rows * nh);
        for (std::size_t i = 0; i < x.size(); ++i) full[i] = C(x[i], T(0));
        const std::array<std::size_t, 2> shape{rows, n};
        admiral::forward(x.data(), got.data(), shape);
        admiral::forward(full.data(), shape);
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t k = 0; k < nh; ++k) want[r * nh + k] = full[r * n + k];
        INFO("n=" << n);
        require_close(got, want, fft_tol<T>());
    }
}

TEMPLATE_TEST_CASE("r2c -> c2r round-trip identity", "[nd][r2c][roundtrip]", float, double) {
    using T = TestType;
    check_r2c_roundtrip<T, 1>({64}, 211);
    check_r2c_roundtrip<T, 1>({30}, 219);
    check_r2c_roundtrip<T, 1>({15}, 212);
    check_r2c_roundtrip<T, 2>({16, 16}, 213);
    check_r2c_roundtrip<T, 2>({8, 16}, 224);
    check_r2c_roundtrip<T, 2>({12, 20}, 214);
    check_r2c_roundtrip<T, 2>({9, 8}, 215);
    check_r2c_roundtrip<T, 2>({8, 9}, 216);
    check_r2c_roundtrip<T, 2>({8, 15}, 225);
    check_r2c_roundtrip<T, 2>({6, 16}, 222);
    check_r2c_roundtrip<T, 2>({14, 24}, 223);
    check_r2c_roundtrip<T, 3>({4, 6, 8}, 217);
    check_r2c_roundtrip<T, 3>({5, 4, 6}, 226);
    check_r2c_roundtrip<T, 3>({4, 4, 7}, 218);
    check_r2c_roundtrip<T, 3>({4, 4, 9}, 227);
}

TEMPLATE_TEST_CASE("Runtime nd_execute matches compile-time nd_plan", "[nd][dispatch]",
                   float, double) {
    using T = TestType;
    auto run = [](std::array<std::size_t, 2> shape, unsigned seed) {
        const std::size_t n = shape[0] * shape[1];
        const auto in = make_input<T>(n, seed);

        auto a = in;
        admiral::forward(a.data(), shape);

        auto b = in;
        const std::size_t dims[2] = {shape[0], shape[1]};
        admiral::detail::nd_runtime_plan<T>(admiral::span<const std::size_t>(dims, 2), true).execute(b.data());

        const double tol = fft_tol<T>();
        require_close(a, b, tol);
    };
    run({16, 16}, 61);
    run({12, 20}, 62);
    run({31, 8}, 63);
}

// The rank-2 fast path is an admission-gated restructuring of execute(): bit-identical output
// is the whole contract, so the comparison is memcmp, not a tolerance. The REQUIRED route
// assertions are the case's own preconditions: uses_fast2d() proves each arm actually ran, and
// the memcmp proves the bits match; each must be able to fail on its own.
TEMPLATE_TEST_CASE("fast2d rank-2 path is bit-identical to the general nd_execute",
                   "[nd][dispatch]", float, double) {
    using T = TestType;
    auto check_2d = [](std::array<std::size_t, 2> shape, unsigned seed, bool forward,
                       std::optional<T> fct = std::nullopt) {
        const std::size_t n = shape[0] * shape[1];
        const auto in = make_input<T>(n, seed);

        // allow_fast2d = false builds the general route over the same shape.
        const admiral::span<const std::size_t> sp(shape.data(), 2);
        admiral::detail::nd_runtime_plan<T> fast(sp, forward);
        admiral::detail::nd_runtime_plan<T> general(sp, forward, 1, admiral::effort::estimate,
                                                    false, nullptr, 0, false);
        REQUIRE(fast.uses_fast2d());
        REQUIRE_FALSE(general.uses_fast2d());

        const T* const fp = fct ? &*fct : nullptr;
        auto a = in;
        fast.execute(a.data(), fp);
        auto b = in;
        general.execute(b.data(), fp);
        REQUIRE(std::memcmp(a.data(), b.data(), n * sizeof(std::complex<T>)) == 0);
    };
    for (const bool forward : {true, false}) {
        check_2d({16, 16}, 91, forward);
        // A sanitizer build trims the codelet catalog at 16, and a row extent outside the
        // catalog has no codelet_dispatch_many run, which fast2d admission requires.
        if constexpr (admiral::detail::is_codelet_catalog(20)) {
            check_2d({12, 20}, 92, forward);
        }
        check_2d({8, 15}, 93, forward);
    }
    // A custom factor rides the innermost axis through make_scale_plan; the fast path must
    // reproduce that split exactly.
    if constexpr (admiral::detail::is_codelet_catalog(20)) {
        check_2d({12, 20}, 94, true, T(2));
    }

    // Rank guard: the gate is rank == 2, so a rank-3 plan takes the general path.
    const std::array<std::size_t, 3> shape3{4, 6, 8};
    admiral::detail::nd_runtime_plan<T> f3(
        admiral::span<const std::size_t>(shape3.data(), 3), true);
    REQUIRE_FALSE(f3.uses_fast2d());
}

// Rule 4: `src == dst` may pick a store strategy, never the arithmetic. Catalog row lengths
// above 32 once took the per-line plan out of place. At nthreads 4, {512,64}, {1001,33} and
// {777,64} pass the thread gate (kThreadMinElems), and the last two split into row chunks
// that are not a multiple of the batch width. {80,64,64} fuses planes where L2 holds a plane
// but not the array.
TEMPLATE_TEST_CASE("N-D out-of-place bits equal in-place bits", "[nd][plan][oop]", float, double) {
    using T = TestType;
    for (const auto& shape : std::vector<std::vector<std::size_t>>{
             {33, 100}, {512, 64}, {7, 33}, {5, 65}, {3, 85}, {4, 120}, {3, 143}, {2, 360},
             {16, 16}, {1001, 33}, {777, 64}, {4, 67}, {3, 97}, {4, 250}, {2, 1009},
             {2, 33, 100}, {80, 64, 64}}) {
        std::size_t n = 1;
        for (const std::size_t d : shape) n *= d;
        for (const std::size_t nthreads : {std::size_t{1}, std::size_t{4}}) {
            for (const std::optional<T> fct : {std::optional<T>{}, std::optional<T>{T(0.25)}}) {
                CAPTURE(shape, nthreads, fct.has_value());
                const auto in = make_input<T>(n, 0x00Bu);
                const admiral::plan<T> pl(shape, {nthreads, admiral::effort::estimate});
                std::vector<std::complex<T>> oop(n);
                auto ip = in;
                pl.forward(ip.data(), fct);
                pl.forward(in.data(), oop.data(), fct);
                REQUIRE(ip == oop);
                ip = in;
                pl.inverse(ip.data(), fct);
                pl.inverse(in.data(), oop.data(), fct);
                REQUIRE(ip == oop);
            }
        }
    }
}

TEMPLATE_TEST_CASE("Unified plan<T> handles N-D via runtime shape", "[nd][plan]",
                   float, double) {
    using T = TestType;

    auto check_2d = [](std::array<std::size_t, 2> shape, unsigned seed) {
        const std::size_t n = shape[0] * shape[1];
        const auto in = make_input<T>(n, seed);

        admiral::plan<T> p(shape);

        auto a = in;
        p.forward(a.data());

        auto ref = in;
        admiral::forward(ref.data(), shape);
        require_close(a, ref, fft_tol<T>());

        p.inverse(a.data());
        require_close(a, in, fft_tol<T>());
    };
    check_2d({16, 16}, 71);
    check_2d({12, 20}, 72);
    check_2d({8, 8}, 73);

    {
        const std::size_t N = 64;
        const auto in = make_input<T>(N, 74);

        admiral::plan<T> p(N);
        auto a = in;
        p.forward(admiral::span<std::complex<T>>(a.data(), N));

        std::vector<std::complex<T>> legacy(N);
        admiral::forward<T>(admiral::span<const std::complex<T>>(in), admiral::span(legacy));
        require_close(a, legacy, fft_tol<T>());
    }
}

TEMPLATE_TEST_CASE("choose_line_route narrow-run criterion", "[nd][route]", float, double) {
    using T = TestType;
    using admiral::detail::choose_line_route;
    using admiral::detail::line_route;

    admiral::detail::nd_axis_state<T> st{};
    st.dif = true;

    const std::size_t budget = admiral::detail::col_cache_budget(1);
    const std::size_t len = 64;
    const std::size_t wide = budget / (len * sizeof(std::complex<T>)) + 1;
    REQUIRE(len * wide * sizeof(std::complex<T>) > budget);

    constexpr std::size_t run_len = 1;
    CHECK(choose_line_route<T>(st, len, wide, run_len, 1) == line_route::transposed);
    CHECK(choose_line_route<T>(st, len, 1, run_len, 1) == line_route::col_dif);
    const std::size_t full = xsimd::batch<T>::size;
    CHECK(choose_line_route<T>(st, len, wide, full, 1) == line_route::col_dif);
    st.dif = false;
    CHECK(choose_line_route<T>(st, len, 1, full, 1) == line_route::transposed);
    st.dif = true;

    constexpr std::size_t W = xsimd::batch<T>::size;
    using admiral::detail::col_budget_block;
    std::size_t len_coll = 2;
    while (col_budget_block<T>(len_coll, 1) >= 2 * W) len_coll *= 2;
    CAPTURE(len_coll);
    CHECK(choose_line_route<T>(st, len_coll, 1, 2 * W, 1) == line_route::transposed);
    if (len_coll > 2)
        CHECK(choose_line_route<T>(st, len_coll / 2, 1, 2 * W, 1) == line_route::col_dif);
    CHECK(choose_line_route<T>(st, len_coll, 1, 2 * W, 2) == line_route::col_dif);
}

TEMPLATE_TEST_CASE("choose_line_route page-strip gate is 2W", "[nd][route]", float, double) {
    // The col/transposed gate is 2*W columns of budget block at page
    // geometry (inner * 16 >= 4096) too. The widening to max(16, 2W) was
    // fitted before the 2048 B col-dif floor existed; it flipped rome's 2d_1024 to the
    // strip route for +14.1%, and once the floor re-priced col_dif both measurable W=4
    // flips (rome 2d_1024, SPR-v3 2d_4096) favored col_dif instead. The [2W, 16) block
    // window exists wherever a precision's W < 8 (f64 W=4: rome/v3; f64 W=2 and f32 W=4:
    // v2/NEON-class, unmeasured), so only such a host fires the distinguishing col_dif
    // rows; where W >= 8 the forms coincide and the test asserts the shared behavior.
    using T = TestType;
    using admiral::detail::choose_line_route;
    using admiral::detail::col_budget_block;
    using admiral::detail::line_route;

    admiral::detail::nd_axis_state<T> st{};
    st.dif = true;
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t elem = sizeof(std::complex<T>);
    for (std::size_t len = 256; len <= 16384; len *= 2) {
        if (len * elem < 4096) continue;  // keep the page branch (inner == len geometry)
        const std::size_t blk = col_budget_block<T>(len, 1);
        CAPTURE(len, blk);
        if (blk < 2 * W) {
            CHECK(choose_line_route<T>(st, len, len, len, 1) == line_route::transposed);
        } else {
            // The rome 2d_1024 class (blk in [2W, 16)): must stay col_dif; anything that
            // resurrects an absolute 16 floor flips this row back to the strip route.
            CHECK(choose_line_route<T>(st, len, len, len, 1) == line_route::col_dif);
        }
    }
}

TEMPLATE_TEST_CASE("real_run_copy copies exactly its run", "[nd][swizzle]", float, double) {
    using T = TestType;
    constexpr std::size_t W = xsimd::batch<T>::size;

    std::vector<T> src(3 * W);
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = T(i + 1);

    bool saw_full = false, saw_masked = false;
    for (std::size_t n = 0; n <= 2 * W; ++n) {
        CAPTURE(n, W);
        const auto cp = admiral::detail::real_run_copy<T>::make(n);
        saw_full |= cp.full;
        saw_masked |= cp.masked;
        REQUIRE(cp.full == (n >= W));

        std::vector<T> dst(3 * W, T(-1));
        cp(src.data(), dst.data());
        for (std::size_t i = 0; i < n; ++i) REQUIRE(dst[i] == src[i]);
        for (std::size_t i = n; i < dst.size(); ++i) REQUIRE(dst[i] == T(-1));
    }
    REQUIRE(saw_full);
    REQUIRE(saw_masked);
}

TEMPLATE_TEST_CASE("N-D plans honour the measuring efforts", "[nd][effort]", float, double) {
    using T = TestType;
    const std::array<std::size_t, 2> shape{40, 24};
    const std::size_t Ntot = shape[0] * shape[1];
    const auto in = make_input<T>(Ntot, 0xE770u);

    for (const admiral::effort eff : {admiral::effort::automatic, admiral::effort::measure}) {
        CAPTURE(int(eff));
        admiral::plan<T> p(shape, {0, eff});
        std::vector<std::complex<T>> v = in;
        p.forward(v.data(), v.data());
        p.inverse(v.data(), v.data());
        require_close(v, in, fft_tol<T>());
    }
}

namespace {

// Output columns k of a 2-D DFT: bin k of every row, then one length-shape[0] DFT of that column.
// O(n + shape[0]^2) per column, so a 4096-long strided axis stays checkable in long double.
template<typename T>
std::vector<std::complex<long double>>
reference_2d_columns_ld(const std::vector<std::complex<T>>& x, std::size_t rows, std::size_t cols,
                        const std::vector<std::size_t>& ks) {
    std::vector<std::complex<long double>> ref, col(rows);
    for (const std::size_t k : ks) {
        for (std::size_t r = 0; r < rows; ++r) {
            std::complex<long double> acc = 0;
            for (std::size_t c = 0; c < cols; ++c)
                acc += std::complex<long double>(x[r * cols + c])
                       * unit_phasor<long double>(-turn_fraction(k, c, cols));
            col[r] = acc;
        }
        const auto out = reference_dft<long double>(col, true);
        ref.insert(ref.end(), out.begin(), out.end());
    }
    return ref;
}

// Doubles shape[0] until the array exceeds max(256 KiB, L2), keeping the shape inside
// fuse_planes' window (plane <= l2 < total) at any reported L2.
template<typename T>
std::vector<std::size_t> grow_leading_dim(std::vector<std::size_t> shape) {
    const std::size_t plane = shape[shape.size() - 1] * shape[shape.size() - 2];
    const std::size_t max_l2 = std::max(std::size_t{262144}, admiral::detail::cpu_cache().l2);
    while (shape[0] * plane * sizeof(std::complex<T>) <= max_l2) shape[0] *= 2;
    return shape;
}

}

// 128x64x64 and 256x64x32 run the plane-fused chain: the last two axes (4096 and 2048 complex
// elements) sit far under any real L2, and the full array (4 MiB fp32, 8 MiB fp64) sits over it
// at both this host's reported L2 and the 262144 valgrind reports in place of it (cache.hpp's
// sysconf read differs there). The REQUIRE loop below checks both bounds at both those L2 values
// directly, rather than trusting a claimed window in prose. The chain is gated on a null pool,
// so the plan must be forced serial: at auto width both shapes cross the threading gate on a
// many-core host and take the unfused route instead. The scaled inverse exercises the factor
// folded into the fused last pass.
//
// nd_apply_axis (nd_plan.hpp) reads a construction-time-cached m.axes[d].plan_nruns instead of
// recomputing total/(len*inner) on every execute(). The in-place execute_nd loop is the only
// caller reaching the innermost axis under fuse_planes (out-of-place never calls nd_apply_axis
// on the innermost axis: that row goes through in_st.plan->execute / codelet_dispatch_many_oop
// instead), so a wrong cached value there is invisible to the out-of-place overload and shows up
// only on the in-place call below. This is the shape that segfaulted before nd_plan.hpp's cached
// plan_nruns learned the fused innermost-axis case (plane/len, not m.total/len).
TEMPLATE_TEST_CASE("3D plane-fused shapes match the separable reference pointwise",
                   "[nd][3d][fused][emu-skip]", float, double) {
    using T = TestType;
    const std::vector<std::vector<std::size_t>> shapes{
        grow_leading_dim<T>({128, 64, 64}), grow_leading_dim<T>({256, 64, 32})};
    admiral::options serial;
    serial.nthreads = 1;
    for (const std::vector<std::size_t>& shape : shapes) {
        const std::size_t n = shape_product(shape);
        const std::size_t ndim = shape.size();
        const std::size_t plane_bytes = shape[ndim - 1] * shape[ndim - 2] * sizeof(std::complex<T>);
        const std::size_t total_bytes = n * sizeof(std::complex<T>);
        for (const std::size_t l2 : {std::size_t{262144}, admiral::detail::cpu_cache().l2}) {
            INFO("shape " << shape[0] << "x" << shape[1] << "x" << shape[2] << " l2=" << l2);
            REQUIRE(plane_bytes <= l2);
            REQUIRE(total_bytes > l2);
        }
        const auto in = make_input<T>(n, 7000u + unsigned(n));
        admiral::plan<T> p(admiral::span<const std::size_t>(shape.data(), shape.size()), serial);
        INFO("shape " << shape[0] << "x" << shape[1] << "x" << shape[2]);

        const auto fwd = reference_nd<T, long double>(in, shape, true);
        std::vector<std::complex<T>> out(n);
        p.forward(in.data(), out.data());
        require_close_pointwise(out, fwd);
        auto ip = in;
        p.forward(ip.data());
        require_close_pointwise(ip, fwd);

        auto inv = reference_nd<T, long double>(out, shape, false);
        for (auto& v : inv) v *= 0.75L;
        std::vector<std::complex<T>> back(n);
        p.inverse(out.data(), back.data(), T(0.75));
        require_close_pointwise(back, inv);
        p.inverse(ip.data(), T(0.75));
        require_close_pointwise(ip, inv);

        // Positive control: one element off by 8 bounds must trip the pointwise check.
        long double mag = 0;
        for (const auto& v : fwd) mag = std::max(mag, std::abs(v));
        auto bad = out;
        const long double eps = static_cast<long double>(std::numeric_limits<T>::epsilon());
        bad[n / 3] += static_cast<T>(8 * static_cast<long double>(ulp_bound<T>(n)) * eps * mag);
        REQUIRE(max_ulps(fwd, bad) > ulp_bound<T>(n));
    }
}

// A 4096-long f64 axis over rows of one page or more takes the transposed route with a
// page-wide strip and a padded line pitch (4096 % 256 == 0); 2048x512 pads at both precisions.
TEMPLATE_TEST_CASE("2D page-wide transposed columns match the reference DFT pointwise",
                   "[nd][2d][transposed]", float, double) {
    using T = TestType;
    const std::vector<std::vector<std::size_t>> shapes{{4096, 256}, {2048, 512}};
    for (const std::vector<std::size_t>& shape : shapes) {
        const std::size_t rows = shape[0], cols = shape[1], n = rows * cols;
        const std::vector<std::size_t> ks{0, 1, 7, cols / 2 - 1, cols / 2, cols - 1};
        const auto in = make_input<T>(n, 9000u + unsigned(n));
        admiral::plan<T> p(admiral::span<const std::size_t>(shape.data(), shape.size()));
        INFO("shape " << rows << "x" << cols);

        const auto ref = reference_2d_columns_ld(in, rows, cols, ks);
        std::vector<std::complex<T>> out(n);
        p.forward(in.data(), out.data());
        auto ip = in;
        p.forward(ip.data());
        std::vector<std::complex<T>> got_oop, got_ip;
        for (const std::size_t k : ks)
            for (std::size_t r = 0; r < rows; ++r) {
                got_oop.push_back(out[r * cols + k]);
                got_ip.push_back(ip[r * cols + k]);
            }
        // 4096 naive terms in a 53-bit reference cost about as many ulps as the transform.
        const bool ref_wide = long_double_is_wide() || std::numeric_limits<T>::digits < 53;
        const double bound = ulp_bound<T>(n) * (ref_wide ? 1 : 2);
        INFO("bound " << bound << " ulp, oop " << max_ulps(ref, got_oop) << ", in place "
                      << max_ulps(ref, got_ip));
        REQUIRE(max_ulps(ref, got_oop) <= bound);
        REQUIRE(max_ulps(ref, got_ip) <= bound);

        // Round trip through the same strided axis in the inverse direction.
        std::vector<std::complex<T>> back(n);
        p.inverse(out.data(), back.data(), T(1) / static_cast<T>(n));
        const std::vector<std::complex<long double>> in_ld(in.begin(), in.end());
        require_close_pointwise(back, in_ld);

        // Positive control: one element off by 8 bounds must trip the pointwise check.
        long double mag = 0;
        for (const auto& v : ref) mag = std::max(mag, std::abs(v));
        auto bad = got_oop;
        const long double eps = static_cast<long double>(std::numeric_limits<T>::epsilon());
        bad[ref.size() / 3] += static_cast<T>(8 * static_cast<long double>(bound) * eps * mag);
        REQUIRE(max_ulps(ref, bad) > bound);
    }
}

// nd_col_block floors the col_dif tile row at kColDifMinRowBytes once the array does not fit L3.
// 4096 x 4096 x 64 fires on every host; the second shape sits at half this host's L3 and must not.
TEMPLATE_TEST_CASE("col_dif tile row run is floored when the array does not fit L3",
                   "[nd][col_dif]", float, double) {
    using T = TestType;
    using admiral::detail::col_budget_block;
    using admiral::detail::nd_col_block;
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t elem = sizeof(std::complex<T>);
    constexpr std::size_t floor_elems = admiral::detail::kColDifMinRowBytes / elem;
    // 4096 x 4096 x 64 elements overflow a 32-bit size_t and no 32-bit process holds the array.
    constexpr std::size_t big_runs = sizeof(std::size_t) > 4 ? 64 : 8;
    const std::size_t big = nd_col_block<T>(4096, 4096, 1, big_runs, true, true);
    INFO("big " << big << ", floor " << floor_elems);
    REQUIRE(big >= floor_elems);
    REQUIRE(big % W == 0);
    REQUIRE(big <= 4096);

    const std::size_t l3 = admiral::detail::cpu_cache().l3;
    const std::size_t run_len = std::max<std::size_t>(W, l3 / (2 * 4096 * elem) / W * W);
    const std::size_t budget = col_budget_block<T>(4096, 1);
    const std::size_t unfloored =
        budget < W ? std::min(run_len, W) : std::min(budget - budget % W, run_len);
    REQUIRE(nd_col_block<T>(4096, run_len, 1, 1, true, true) == unfloored);
}

// Past W columns the scratch tile is a multiple of W: the remainder of a run that is not a multiple
// of W takes a last tile of its own. A col codelet tile has no scratch and keeps the whole run.
// At len 32 both the budget tile and the L1 scratch tile hold 3 * W columns on every host.
TEMPLATE_TEST_CASE("col_dif scratch tile is a multiple of W once the run is wider than W",
                   "[nd][col_dif]", float, double) {
    using T = TestType;
    using admiral::detail::nd_col_block;
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t len = 32;
    REQUIRE(admiral::detail::col_budget_block<T>(len, 1) >= 3 * W);
    REQUIRE(admiral::detail::cpu_cache().l1d / (4 * sizeof(T) * len) >= 3 * W);
    for (std::size_t run = 1; run <= 3 * W; ++run) {
        const std::size_t bt = nd_col_block<T>(len, run, 1, 1, true, true);
        INFO("run " << run << ", tile " << bt);
        REQUIRE(bt == (run > W ? run - run % W : run));
        REQUIRE(nd_col_block<T>(len, run, 1, 1, false, true) == run);
    }
}

// An l2_resident in-place array whose run of scratch would pass half the L2 keeps the col_dif
// scratch in L1 (W columns at least). Out of place the same lines touch twice the bytes, which
// here pass half the L2, so the tile stays at the budget. The run is the widest multiple of W
// whose array fits half the L2. A run whose array and scratch (6 * sizeof(T) * len bytes per
// column) fit half the L2 keeps the whole run.
TEMPLATE_TEST_CASE("col_dif tile keeps its scratch in L1 only when it pushes the array out of L2",
                   "[nd][col_dif]", float, double) {
    using T = TestType;
    using admiral::detail::nd_col_block;
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t len = 256, elem = sizeof(std::complex<T>);
    const admiral::detail::cache_bytes& cc = admiral::detail::cpu_cache();
    const std::size_t run = cc.l2 / 2 / (len * elem) / W * W;
    REQUIRE(run > W);
    REQUIRE(admiral::detail::l2_resident(len * run * elem));
    REQUIRE(!admiral::detail::l2_resident(2 * len * run * elem));
    const std::size_t l1_cols = std::max(W, cc.l1d / (4 * sizeof(T) * len));
    const std::size_t ip = nd_col_block<T>(len, run, 1, 1, true, true);
    const std::size_t oop = nd_col_block<T>(len, run, 1, 1, true, false);
    const std::size_t two_runs = nd_col_block<T>(len, run, 1, 2, true, true);
    const std::size_t small = cc.l2 / 2 / (6 * sizeof(T) * len) / W * W;
    REQUIRE(small > l1_cols);
    const std::size_t small_ip = nd_col_block<T>(len, small, 1, 1, true, true);
    INFO("run " << run << ", in place " << ip << ", out of place " << oop << ", L1 columns "
                << l1_cols << ", two runs " << two_runs << ", small run " << small << ", tile "
                << small_ip);
    REQUIRE(ip <= l1_cols);
    REQUIRE(ip % W == 0);
    REQUIRE(oop > ip);
    REQUIRE(two_runs == oop);
    REQUIRE(small_ip == small);
}

// 2048^2 at f64 is 64 MiB: on a host with less L3 the col_dif axis runs with the floored tile
// (Bt 128 instead of 16-21), on a larger L3 it is the plain col_dif chain. Both must be exact.
TEMPLATE_TEST_CASE("2D col_dif columns of a 64 MiB array match the reference DFT pointwise",
                   "[nd][2d][col_dif][emu-skip]", float, double) {
    using T = TestType;
    const std::size_t rows = 2048, cols = 2048, n = rows * cols;
    const std::vector<std::size_t> shape{rows, cols};
    const std::vector<std::size_t> ks{0, 1, 7, cols / 2 - 1, cols / 2, cols - 1};
    const auto in = make_input<T>(n, 11000u);
    admiral::plan<T> p(admiral::span<const std::size_t>(shape.data(), shape.size()));

    const auto ref = reference_2d_columns_ld(in, rows, cols, ks);
    std::vector<std::complex<T>> out(n);
    p.forward(in.data(), out.data());
    auto ip = in;
    p.forward(ip.data());
    std::vector<std::complex<T>> got_oop, got_ip;
    for (const std::size_t k : ks)
        for (std::size_t r = 0; r < rows; ++r) {
            got_oop.push_back(out[r * cols + k]);
            got_ip.push_back(ip[r * cols + k]);
        }
    const double bound = ulp_bound<T>(n);
    INFO("bound " << bound << " ulp, oop " << max_ulps(ref, got_oop) << ", in place "
                  << max_ulps(ref, got_ip));
    REQUIRE(max_ulps(ref, got_oop) <= bound);
    REQUIRE(max_ulps(ref, got_ip) <= bound);

    std::vector<std::complex<T>> back(n);
    p.inverse(out.data(), back.data(), T(1) / static_cast<T>(n));
    const std::vector<std::complex<long double>> in_ld(in.begin(), in.end());
    require_close_pointwise(back, in_ld);

    // Positive control: one element off by 8 bounds must trip the pointwise check.
    long double mag = 0;
    for (const auto& v : ref) mag = std::max(mag, std::abs(v));
    auto bad = got_oop;
    const long double eps = static_cast<long double>(std::numeric_limits<T>::epsilon());
    bad[ref.size() / 3] += static_cast<T>(8 * static_cast<long double>(bound) * eps * mag);
    REQUIRE(max_ulps(ref, bad) > bound);
}

TEMPLATE_TEST_CASE("N-D out-of-place catalog rows match the reference DFT", "[nd][oop]",
                   float, double) {
    using T = TestType;
    const std::vector<std::vector<std::size_t>> shapes{
        {3, 2}, {5, 4}, {3, 8}, {5, 16}, {9, 32}, {2, 64}, {64, 64}, {3, 120},
        {2, 360}, {4, 66}, {5, 96}, {4, 8, 16}, {3, 4, 4}};
    for (const std::vector<std::size_t>& shape : shapes) {
        const std::size_t n = shape_product(shape);
        const auto in = make_input<T>(n, 4000u + unsigned(n));
        admiral::plan<T> p(admiral::span<const std::size_t>(shape.data(), shape.size()));

        INFO("shape rank=" << shape.size() << " n=" << n);
        std::vector<std::complex<T>> out(n);
        p.forward(in.data(), out.data());
        require_close(out, reference_nd(in, shape, true), fft_tol<T>());

        auto ref = reference_nd(out, shape, false);
        for (auto& v : ref) v /= static_cast<T>(n);
        std::vector<std::complex<T>> back(n);
        p.inverse(out.data(), back.data());
        require_close(back, ref, fft_tol<T>());

        auto fwd2 = reference_nd(in, shape, true);
        for (auto& v : fwd2) v *= T(2);
        std::vector<std::complex<T>> out2(n);
        p.forward(in.data(), out2.data(), T(2));
        require_close(out2, fwd2, fft_tol<T>());
    }
}

#if !defined(_WIN32)
// The debug level is plan-time state: a plan built with debug > 0 traces on every execute
// form, fast1d and fast2d shapes included. Each shape is the one that skips the trace when the
// fast path ignores the level, so the REQUIRE on the trace line fails if that path is taken.
TEMPLATE_TEST_CASE("nd_runtime_plan traces on the fast shapes when built with debug",
                   "[nd][debug]", float, double) {
    using T = TestType;
    for (const std::vector<std::size_t>& shape :
         {std::vector<std::size_t>{16}, std::vector<std::size_t>{16, 16}}) {
        CAPTURE(shape);
        const admiral::span<const std::size_t> sp(shape);
        std::size_t n = 1;
        for (const std::size_t e : shape) n *= e;
        const auto in = make_input<T>(n, 71);
        const admiral::detail::nd_runtime_plan<T> quiet(sp, true);
        const admiral::detail::nd_runtime_plan<T> loud(sp, true, 1, admiral::effort::estimate,
                                                       false, nullptr, 1);
        if (shape.size() == 2) REQUIRE(quiet.uses_fast2d());

        char path[] = "/tmp/admiral_dbg_XXXXXX";
        const int fd = mkstemp(path);
        REQUIRE(fd >= 0);
        std::fflush(stderr);
        const int saved = dup(STDERR_FILENO);
        dup2(fd, STDERR_FILENO);
        auto a = in, b = in;
        std::vector<std::complex<T>> c(n);
        quiet.execute(a.data());
        const std::size_t quiet_bytes = static_cast<std::size_t>(lseek(fd, 0, SEEK_CUR));
        loud.execute(b.data());
        const std::size_t in_place_bytes = static_cast<std::size_t>(lseek(fd, 0, SEEK_CUR));
        loud.execute(in.data(), c.data());
        const std::size_t oop_bytes = static_cast<std::size_t>(lseek(fd, 0, SEEK_CUR));
        std::fflush(stderr);
        dup2(saved, STDERR_FILENO);
        close(saved);
        close(fd);
        unlink(path);

        REQUIRE(quiet_bytes == 0);
        REQUIRE(in_place_bytes > 0);
        REQUIRE(oop_bytes > in_place_bytes);
        REQUIRE(std::memcmp(a.data(), b.data(), n * sizeof(std::complex<T>)) == 0);
    }
}
#endif
