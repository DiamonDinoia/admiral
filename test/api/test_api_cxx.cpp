#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "utils/reference.hpp"

#include <admiral/admiral.hpp>
#include <admiral/detail/math.hpp>
#include <array>
#include <vector>
#include <complex>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <type_traits>

using namespace Catch::Matchers;

TEMPLATE_TEST_CASE("FFT size 1", "[fft][edge]", float, double) {
    using T = TestType;
    std::vector<std::complex<T>> input = {{T(1), T(0)}};
    std::vector<std::complex<T>> output(1);

    admiral::forward(admiral::span<const std::complex<T>>(input), admiral::span(output));

    REQUIRE(output.size() == 1);
    REQUIRE(output[0] == input[0]);
}

TEMPLATE_TEST_CASE("FFT known values (size 4)", "[fft][known]", float, double) {
    using T = TestType;
    std::vector<std::complex<T>> input = {
        {T(1), T(0)}, {T(0), T(0)}, {T(0), T(0)}, {T(0), T(0)}
    };
    std::vector<std::complex<T>> output(4);
    admiral::forward(admiral::span(input), admiral::span(output));

    REQUIRE(output.size() == 4);
    require_close(output, std::vector<std::complex<T>>(4, std::complex<T>(T(1), T(0))), fft_tol<T>());
}

TEMPLATE_TEST_CASE("FFT known values (size 4, impulse)", "[fft][known]", float, double) {
    using T = TestType;
    std::vector<std::complex<T>> input = {
        {T(1), T(0)}, {T(1), T(0)}, {T(1), T(0)}, {T(1), T(0)}
    };
    std::vector<std::complex<T>> output(4);
    admiral::forward(admiral::span(input), admiral::span(output));

    REQUIRE(output.size() == 4);
    std::vector<std::complex<T>> want(4, std::complex<T>(T(0), T(0)));
    want[0] = std::complex<T>(T(4), T(0));
    require_close(output, want, fft_tol<T>());
}

TEMPLATE_TEST_CASE("FFT Parseval's theorem", "[fft][properties]", float, double) {
    using T = TestType;

    auto test_parseval = [](std::size_t N) {
        std::vector<std::complex<T>> input(N);
        for (std::size_t i = 0; i < N; ++i) {
            input[i] = std::complex<T>(
                std::sin(T(i) * T(0.1)) + std::cos(T(i) * T(0.3)),
                std::sin(T(i) * T(0.2)) + std::cos(T(i) * T(0.4))
            );
        }

        std::vector<std::complex<T>> fft_result(N);
        admiral::forward(admiral::span(input), admiral::span(fft_result));

        require_parseval<T>(input, fft_result, N, 1.0);
    };

    SECTION("Size 8") { test_parseval(8); }
    SECTION("Size 16") { test_parseval(16); }
    SECTION("Size 7 (prime)") { test_parseval(7); }
    SECTION("Size 15 (composite)") { test_parseval(15); }
}

TEMPLATE_TEST_CASE("FFT linearity", "[fft][properties]", float, double) {
    using T = TestType;

    const std::size_t N = 16;
    const T a = T(2.5);
    const T b = T(-1.3);

    std::vector<std::complex<T>> x(N), y(N);
    for (std::size_t i = 0; i < N; ++i) {
        x[i] = std::complex<T>(std::sin(T(i)), std::cos(T(i)));
        y[i] = std::complex<T>(std::cos(T(i) * T(2)), std::sin(T(i) * T(0.5)));
    }

    std::vector<std::complex<T>> combined(N);
    for (std::size_t i = 0; i < N; ++i) {
        combined[i] = a * x[i] + b * y[i];
    }
    std::vector<std::complex<T>> fft_combined(N);
    admiral::forward(admiral::span(combined), admiral::span(fft_combined));

    std::vector<std::complex<T>> fft_x(N), fft_y(N);
    admiral::forward(admiral::span(x), admiral::span(fft_x));
    admiral::forward(admiral::span(y), admiral::span(fft_y));

    std::vector<std::complex<T>> linear_combo(N);
    for (std::size_t i = 0; i < N; ++i) {
        linear_combo[i] = a * fft_x[i] + b * fft_y[i];
    }

    require_close(fft_combined, linear_combo, fft_tol<T>());
}

TEMPLATE_TEST_CASE("In-place transform", "[fft][inplace]", float, double) {
    using T = TestType;
    const std::size_t N = 16;

    std::vector<std::complex<T>> data(N);
    for (std::size_t i = 0; i < N; ++i) {
        data[i] = std::complex<T>(std::sin(T(i)), std::cos(T(i)));
    }

    std::vector<std::complex<T>> original = data;

    admiral::forward(admiral::span(data), admiral::span(data));

    REQUIRE(relerrtwonorm(original, data) > fft_tol<T>());

    admiral::inverse(admiral::span(data), admiral::span(data));

    require_close(data, original, fft_tol<T>());
}

TEMPLATE_TEST_CASE("one-shot validation", "[fft][oneshot]", float, double) {
    using T = TestType;
    std::vector<std::complex<T>> in(64, {T(1), T(0)}), out(64), short_out(32);
    const auto cin = admiral::span<const std::complex<T>>(in);

    REQUIRE_THROWS_AS(admiral::forward(cin, admiral::span(short_out)), admiral::size_error);
    REQUIRE_THROWS_AS(admiral::inverse(cin, admiral::span(short_out)), admiral::size_error);

    std::vector<std::complex<T>> ein, eout;
    REQUIRE_NOTHROW(
        admiral::forward(admiral::span<const std::complex<T>>(ein), admiral::span(eout)));
    REQUIRE_NOTHROW(
        admiral::inverse(admiral::span<const std::complex<T>>(ein), admiral::span(eout)));
}

TEMPLATE_TEST_CASE("one-shot with nthreads transforms correctly", "[fft][oneshot][threads]",
                   float, double) {
    using T = TestType;
    const std::size_t N = 1 << 16;
    std::vector<std::complex<T>> x(N), y(N);
    for (std::size_t j = 0; j < N; ++j) x[j] = unit_phasor<T>(turn_fraction(3, j, N));

    admiral::forward(admiral::span<const std::complex<T>>(x), admiral::span(y), {2});

    REQUIRE_THAT(double(std::abs(y[3])), WithinAbsT(double(N), double(N) * fft_tol<T>()));

    std::vector<std::complex<T>> back(N);
    admiral::inverse(admiral::span<const std::complex<T>>(y), admiral::span(back), {2});
    require_close(back, x, fft_tol<T>());
}

TEMPLATE_TEST_CASE("N-D one-shot with nthreads transforms correctly",
                   "[fft][oneshot][threads]", float, double) {
    using T = TestType;
    const std::array<std::size_t, 2> shape{64u, 64u};
    const std::size_t N = shape[0] * shape[1];
    std::vector<std::complex<T>> x(N);
    for (std::size_t j = 0; j < N; ++j) {
        x[j] = unit_phasor<T>(turn_fraction(5, j / shape[1], shape[0]))
               * unit_phasor<T>(turn_fraction(3, j % shape[1], shape[1]));
    }

    std::vector<std::complex<T>> y = x;
    admiral::forward(y.data(), shape, {3});
    REQUIRE_THAT(double(std::abs(y[5 * shape[1] + 3])),
                 WithinAbsT(double(N), double(N) * fft_tol<T>()));
    admiral::inverse(y.data(), shape, {3});
    require_close(y, x, fft_tol<T>());
}

TEMPLATE_TEST_CASE("options::debug traces without changing the result",
                   "[fft][options][debug]", float, double) {
    using T = TestType;
    constexpr unsigned kVerbose = 3;

    auto ramp = [](std::size_t n) {
        std::vector<std::complex<T>> v(n);
        for (std::size_t j = 0; j < n; ++j) v[j] = {T(j % 7) - T(3), T(j % 5) - T(2)};
        return v;
    };

    SECTION("complex, 1-D and 2-D") {
        for (const std::vector<std::size_t>& shape :
             {std::vector<std::size_t>{1024}, std::vector<std::size_t>{60},
              std::vector<std::size_t>{32, 24}}) {
            CAPTURE(shape);
            std::size_t n = 1;
            for (const std::size_t e : shape) n *= e;
            const auto x = ramp(n);
            const admiral::span<const std::size_t> sp(shape);
            const admiral::options loud{0, admiral::effort::estimate, kVerbose};

            std::vector<std::complex<T>> v = x;
            admiral::plan<T>(sp).forward(v.data(), v.data());
            const auto quiet = v;
            v = x;
            admiral::plan<T>(sp, loud).forward(v.data(), v.data());
            REQUIRE(v == quiet);

            std::vector<std::complex<T>> dst(n);
            admiral::plan<T>(sp).inverse(quiet.data(), dst.data());
            const auto quiet_oop = dst;
            admiral::plan<T>(sp, loud).inverse(quiet.data(), dst.data());
            REQUIRE(dst == quiet_oop);
        }
    }

    SECTION("real, r2c and c2r") {
        const std::array<std::size_t, 2> shape{16, 12};
        admiral::plan_r2c<T> quiet(shape);
        admiral::plan_r2c<T> loud(shape, {0, admiral::effort::estimate, kVerbose});
        std::vector<T> in(quiet.real_size());
        for (std::size_t j = 0; j < in.size(); ++j) in[j] = T(j % 11) - T(5);

        std::vector<std::complex<T>> spec(quiet.cplx_size());
        quiet.forward(in.data(), spec.data());
        const auto spec_quiet = spec;
        loud.forward(in.data(), spec.data());
        REQUIRE(spec == spec_quiet);

        std::vector<T> back(in.size());
        quiet.inverse(spec.data(), back.data());
        const auto back_quiet = back;
        spec = spec_quiet;
        loud.inverse(spec.data(), back.data());
        REQUIRE(back == back_quiet);
    }
}

// Execution is a const operation on every plan type (the header's thread-safety contract), so a
// `const` plan must compile and match a mutable one bit for bit.
TEMPLATE_TEST_CASE("const plans execute", "[fft][const]", float, double) {
    using T = TestType;
    constexpr std::size_t n = 48;
    std::vector<std::complex<T>> x(n);
    for (std::size_t j = 0; j < n; ++j) x[j] = {T(j % 7) - T(3), T(j % 5) - T(2)};
    std::vector<std::complex<T>> a(n), b(n);

    SECTION("plan") {
        admiral::plan<T> mut({n});
        const admiral::plan<T> cst({n});
        mut.forward(x.data(), a.data());
        cst.forward(x.data(), b.data());
        REQUIRE(a == b);
        b = x;
        cst.inverse(admiral::span(b));
        mut.inverse(x.data(), a.data());
        REQUIRE(a == b);
    }
    SECTION("axis_plan") {
        admiral::axis_plan<T> mut({6, 8}, 1, true);
        const admiral::axis_plan<T> cst({6, 8}, 1, true);
        a = x, b = x;
        mut.execute(a.data(), {}, {});
        cst.execute(b.data(), {}, {});
        REQUIRE(a == b);
    }
    SECTION("strides_plan") {
        admiral::strides_plan<T> mut(12, 4, 4, 1, 4, 1);
        const admiral::strides_plan<T> cst(12, 4, 4, 1, 4, 1);
        mut.forward(x.data(), a.data());
        cst.forward(x.data(), b.data());
        REQUIRE(a == b);
        mut.inverse(a.data(), a.data());
        cst.inverse(b.data(), b.data());
        REQUIRE(a == b);
    }
    SECTION("plan_r2c") {
        admiral::plan_r2c<T> mut({n});
        const admiral::plan_r2c<T> cst({n});
        std::vector<T> in(n);
        for (std::size_t j = 0; j < n; ++j) in[j] = T(j % 11) - T(5);
        std::vector<std::complex<T>> sa(mut.cplx_size()), sb(sa.size());
        mut.forward(in.data(), sa.data());
        cst.forward(in.data(), sb.data());
        REQUIRE(sa == sb);
        std::vector<T> ra(n), rb(n);
        mut.inverse(sa.data(), ra.data());
        cst.inverse(sb.data(), rb.data());
        REQUIRE(ra == rb);
    }
    SECTION("plan_r2r") {
        admiral::plan_r2r<T> mut(n, admiral::r2r_kind::dct2);
        const admiral::plan_r2r<T> cst(n, admiral::r2r_kind::dct2);
        std::vector<T> in(n), ra(n), rb(n);
        for (std::size_t j = 0; j < n; ++j) in[j] = T(j % 11) - T(5);
        mut.forward(in.data(), ra.data());
        cst.forward(in.data(), rb.data());
        REQUIRE(ra == rb);
        mut.inverse(ra.data(), ra.data());
        cst.inverse(rb.data(), rb.data());
        REQUIRE(ra == rb);
    }
}

namespace {

// The value and the sign of a long double: its storage carries padding bytes.
bool same_ld(long double x, long double y) {
    return x == y && std::signbit(x) == std::signbit(y);
}

// Elements that differ between two buffers, bit for bit, so a -0.0 or a NaN payload change
// shows. long double and std::complex<long double> compare values and signs instead.
template<typename E>
std::size_t words_differ(const E* a, const E* b, std::size_t n) {
    std::size_t d = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if constexpr (std::is_same_v<E, long double>)
            d += !same_ld(a[i], b[i]);
        else if constexpr (std::is_same_v<E, std::complex<long double>>)
            d += !same_ld(a[i].real(), b[i].real()) || !same_ld(a[i].imag(), b[i].imag());
        else
            d += std::memcmp(a + i, b + i, sizeof(E)) != 0;
    }
    return d;
}

// forward_many and inverse_many against a loop of forward and inverse, at distances with gaps.
// The buffers hold one transform when howmany is 0, so the compare also shows a stray write.
template<typename T>
void check_many(const admiral::plan_r2c<T>& p, std::size_t howmany, std::optional<T> fct,
                std::optional<T> ifct) {
    using C = std::complex<T>;
    const T sentinel = T(-7.25);
    const std::size_t rows = std::max<std::size_t>(howmany, 1);
    const std::size_t idist = p.real_size() + 3, odist = p.cplx_size() + 2;
    const std::size_t rdist = p.real_size() + 5;
    const auto in = make_real_input<T>(rows * idist, 0xBA7C);
    std::vector<C> got(rows * odist, C(sentinel, sentinel)), want = got;
    p.forward_many(in.data(), idist, got.data(), odist, howmany, fct);
    for (std::size_t t = 0; t < howmany; ++t)
        p.forward(in.data() + t * idist, want.data() + t * odist, fct);
    REQUIRE(words_differ(got.data(), want.data(), got.size()) == 0);

    // The inverse of those spectra. At rank 2 or more it overwrites them.
    std::vector<T> rgot(rows * rdist, sentinel), rwant = rgot;
    p.inverse_many(got.data(), odist, rgot.data(), rdist, howmany, ifct);
    for (std::size_t t = 0; t < howmany; ++t)
        p.inverse(want.data() + t * odist, rwant.data() + t * rdist, ifct);
    REQUIRE(words_differ(rgot.data(), rwant.data(), rgot.size()) == 0);
}

// Rows of a batch against rows of a one-transform route: the number of rows whose words differ.
template<typename E>
std::size_t rows_differ(const E* a, std::size_t adist, const E* b, std::size_t bdist,
                        std::size_t len, std::size_t rows) {
    std::size_t d = 0;
    for (std::size_t t = 0; t < rows; ++t)
        d += words_differ(a + t * adist, b + t * bdist, len) != 0;
    return d;
}

// The outputs of one batch plan, forward and inverse, with the inputs it read.
template<typename T>
struct batch_run {
    std::vector<T> in;
    std::vector<std::complex<T>> spec;
    std::vector<T> back;
};

// A batch plan at distances rdist and cdist. The inverse reads a copy of the forward output.
template<typename T>
batch_run<T> run_batch(admiral::span<const std::size_t> shape, std::size_t howmany,
                       std::size_t rdist, std::size_t cdist, std::optional<T> fct,
                       std::optional<T> ifct, const std::vector<T>& packed_in) {
    using C = std::complex<T>;
    const T sentinel = T(-7.25);
    const admiral::plan_r2c<T> p(shape, howmany, rdist, cdist);
    const std::size_t rows = std::max<std::size_t>(howmany, 1);
    const std::size_t nr = p.real_size();
    batch_run<T> r{std::vector<T>(rows * rdist, sentinel),
                   std::vector<C>(rows * cdist, C(sentinel, sentinel)),
                   std::vector<T>(rows * rdist, sentinel)};
    for (std::size_t t = 0; t < rows; ++t)
        std::copy_n(packed_in.data() + t * nr, nr, r.in.data() + t * rdist);
    p.forward(r.in.data(), r.spec.data(), fct);
    std::vector<C> spec = r.spec;
    p.inverse(spec.data(), r.back.data(), ifct);
    return r;
}

// A batch plan with gaps between transforms against the same batch packed: the bits depend on
// the plan and the transform index, not on the layout. Each transform against forward of a
// one-transform plan, and each inverse against inverse of that plan on the same spectrum,
// within fft_tol; the gaps keep their sentinel. Returns the number of transforms whose words
// differ from those of the one-transform plan: forward, then inverse.
template<typename T>
std::array<std::size_t, 2> check_batch(admiral::span<const std::size_t> shape,
                                       std::size_t howmany, std::optional<T> fct,
                                       std::optional<T> ifct) {
    using C = std::complex<T>;
    const admiral::plan_r2c<T> one(shape);
    const std::size_t nr = one.real_size(), nc = one.cplx_size();
    const std::size_t rdist = nr + 3, cdist = nc + 2, rows = std::max<std::size_t>(howmany, 1);
    const auto x = make_real_input<T>(rows * nr, 0xBA7D);
    const auto gap = run_batch<T>(shape, howmany, rdist, cdist, fct, ifct, x);
    const auto packed = run_batch<T>(shape, howmany, nr, nc, fct, ifct, x);
    REQUIRE(rows_differ(gap.spec.data(), cdist, packed.spec.data(), nc, nc, howmany) == 0);
    REQUIRE(rows_differ(gap.back.data(), rdist, packed.back.data(), nr, nr, howmany) == 0);

    const T sentinel = T(-7.25);
    std::vector<C> want(rows * nc), sgot(rows * nc);
    std::vector<T> rwant(rows * nr), rgot(rows * nr);
    for (std::size_t t = 0; t < rows; ++t) {
        for (std::size_t i = nc; i < cdist; ++i)
            REQUIRE(gap.spec[t * cdist + i] == C(sentinel, sentinel));
        for (std::size_t i = nr; i < rdist; ++i) REQUIRE(gap.back[t * rdist + i] == sentinel);
    }
    if (howmany == 0) {
        REQUIRE(gap.spec[0] == C(sentinel, sentinel));
        REQUIRE(gap.back[0] == sentinel);
        return {0, 0};
    }
    for (std::size_t t = 0; t < howmany; ++t) {
        one.forward(x.data() + t * nr, want.data() + t * nc, fct);
        std::vector<C> s(packed.spec.data() + t * nc, packed.spec.data() + (t + 1) * nc);
        one.inverse(s.data(), rwant.data() + t * nr, ifct);
    }
    std::copy_n(packed.spec.data(), rows * nc, sgot.data());
    std::copy_n(packed.back.data(), rows * nr, rgot.data());
    require_close(sgot, want, fft_tol<T>());
    require_close(rgot, rwant, fft_tol<T>());
    return {rows_differ(packed.spec.data(), nc, want.data(), nc, nc, howmany),
            rows_differ(packed.back.data(), nr, rwant.data(), nr, nr, howmany)};
}

}

TEMPLATE_TEST_CASE("plan_r2c forward_many and inverse_many give the bits of one transform",
                   "[fft][real][many]", float, double, long double) {
    using T = TestType;
    using C = std::complex<T>;
    using opt = std::optional<T>;
    // A one-word change and the sign of a zero imaginary part must show: the compare is not blind.
    // valgrind computes x87 long double at 53 bits, so there the next long double after 1 rounds
    // back to 1 and the one-ulp control has no change to see. The volatile keeps the compiler
    // from folding the step at full precision.
    {
        const C one(T(1), T(0));
        std::array<C, 3> a{one, one, one}, b = a, z = a;
        volatile T step = std::nextafter(T(1), T(2));
        b[1] = C(T(step), T(0));
        z[2] = C(T(1), -T(0));
        if (b[1] != a[1])
            REQUIRE(words_differ(a.data(), b.data(), a.size()) == 1);
        else
            WARN("one-ulp control skipped: the run time rounds the next value after 1 to 1");
        REQUIRE(words_differ(a.data(), z.data(), a.size()) == 1);
    }
    SECTION("rank 1") {
        // n <= 17 takes the small-n codelets, odd n the odd route, even n > 17 the c2c of n / 2.
        for (const std::size_t n : {1u, 2u, 3u, 4u, 5u, 8u, 15u, 16u, 17u, 18u, 31u, 64u, 100u,
                                    256u, 1000u}) {
            const admiral::plan_r2c<T> p(n);
            // At float and double, the default scales (none, 1 and 1 / n) run the row loop of
            // the engine; 0.5 and 2 / n run one transform at a time.
            const T inv = admiral::detail::inv_extent<T>(n);
            for (const std::size_t howmany : {0u, 1u, 3u, 9u}) {
                CAPTURE(n, howmany);
                check_many(p, howmany, opt{}, opt{});
                check_many(p, howmany, opt{T(1)}, opt{inv});
                check_many(p, howmany, opt{T(0.5)}, opt{T(2) * inv});
            }
        }
    }
    SECTION("rank 1 with a pool, rank 2 and rank 3") {
        admiral::options two;
        two.nthreads = 2;
        const admiral::plan_r2c<T> pooled(64, two), r2({3, 8}), r3({2, 3, 4});
        for (const auto* p : {&pooled, &r2, &r3}) check_many(*p, 3, opt{}, opt{});
    }
    SECTION("distances below the transform size") {
        const admiral::plan_r2c<T> p(16);
        std::vector<T> x(64);
        std::vector<C> s(64);
        REQUIRE_THROWS_AS(p.forward_many(x.data(), 16, s.data(), 8, 2), admiral::size_error);
        REQUIRE_THROWS_AS(p.inverse_many(s.data(), 8, x.data(), 16, 2), admiral::size_error);
        REQUIRE_THROWS_AS(p.inverse_many(s.data(), 9, x.data(), 15, 2), admiral::size_error);
        // One transform reads no distance; overlapping inputs of a forward are allowed.
        REQUIRE_NOTHROW(p.forward_many(x.data(), 0, s.data(), 0, 1));
        REQUIRE_NOTHROW(p.forward_many(x.data(), 1, s.data(), 9, 3));
    }
}

TEMPLATE_TEST_CASE("plan_r2c batch plans match one transform", "[fft][real][many]",
                   float, double, long double) {
    using T = TestType;
    using C = std::complex<T>;
    using opt = std::optional<T>;
    SECTION("rank 1") {
        for (const std::size_t n : {1u, 2u, 3u, 4u, 5u, 8u, 15u, 16u, 17u, 18u, 31u, 64u, 100u,
                                    256u, 1000u}) {
            const std::size_t shape[] = {n};
            const T inv = admiral::detail::inv_extent<T>(n);
            for (const std::size_t howmany : {0u, 1u, 3u, 9u, 33u}) {
                CAPTURE(n, howmany);
                check_batch<T>(shape, howmany, opt{}, opt{});
                check_batch<T>(shape, howmany, opt{T(0.5)}, opt{T(2) * inv});
            }
        }
    }
    SECTION("the route") {
        // 33 rows: whole tiles of W rows for every W from 2 to 16, then one row left over.
        // An odd M tiles at every W: n = 30 (M = 15) through the codelets, n = 150 (M = 75,
        // past the codelet cap) through the multipass tables. n = 64 (M = 32) tiles at no W up
        // to 16. long double has no tile route. A tile row has its own bits; the row left
        // over and every row without tiles keep the bits of forward and inverse.
        for (const std::size_t n : {30u, 150u}) {
            const std::size_t tiled[] = {n};
            for (const std::size_t d : check_batch<T>(tiled, 33, opt{}, opt{})) {
                CAPTURE(n, d);
                REQUIRE((std::is_same_v<T, long double> ? d == 0 : (d > 0 && d <= 32)));
            }
        }
        const std::size_t untiled[] = {64};
        for (const std::size_t d : check_batch<T>(untiled, 33, opt{}, opt{})) REQUIRE(d == 0);
        const admiral::plan_r2c<T> one(30), p(30, 33, 30, 16);
        const auto x = make_real_input<T>(33 * 30, 0xBA7E);
        std::vector<C> got(33 * 16), last(16);
        p.forward(x.data(), got.data());
        one.forward(x.data() + 32 * 30, last.data());
        REQUIRE(words_differ(got.data() + 32 * 16, last.data(), 16) == 0);
    }
    SECTION("rank 2") {
        const std::size_t shape[] = {3, 8};
        for (const std::size_t howmany : {1u, 3u})
            for (const std::size_t d : check_batch<T>(shape, howmany, opt{}, opt{}))
                REQUIRE(d == 0);
    }
    SECTION("sizes and distances") {
        // real_size and cplx_size stay those of one transform; a span holds the whole batch.
        const admiral::plan_r2c<T> p(16, 3, 16, 9);
        REQUIRE(p.real_size() == 16);
        REQUIRE(p.cplx_size() == 9);
        std::vector<T> x(2 * 16 + 16);
        std::vector<C> s(2 * 9 + 9);
        REQUIRE_NOTHROW(p.forward(admiral::span<const T>(x), admiral::span<C>(s)));
        REQUIRE_NOTHROW(p.inverse(admiral::span<C>(s), admiral::span<T>(x)));
        REQUIRE_THROWS_AS(p.forward(admiral::span<const T>(x.data(), 16), admiral::span<C>(s)),
                          admiral::size_error);
        REQUIRE_THROWS_AS(admiral::plan_r2c<T>(16, 2, 15, 9), admiral::size_error);
        REQUIRE_THROWS_AS(admiral::plan_r2c<T>(16, 2, 16, 8), admiral::size_error);
        // One transform reads no distance; no transform moves nothing.
        const admiral::plan_r2c<T> single(16, 1, 0, 0), none(16, 0, 0, 0);
        REQUIRE_NOTHROW(single.forward(admiral::span<const T>(x.data(), 16),
                                       admiral::span<C>(s.data(), 9)));
        REQUIRE_NOTHROW(none.forward(admiral::span<const T>(), admiral::span<C>()));
    }
}

// numpy passes its irfft input to `inverse` without a copy. At rank 1, float and double read
// `spec` and do not change it, and the imaginary parts at DC and at Nyquist (even sizes) do not
// change the output bits. The test covers `inverse` of one-transform and batch plans and
// `inverse_many`, with and without a scale, with the default options and the numpy options
// (nthreads 0, effort::fast). It sets those parts to inf and -0.25 in the first and last rows.
// 2^20 runs the threaded route under nthreads 0. A greedy cover of the source lines at x86-64
// SSE2 picked the sizes from 1 to 80, 99, 100, 127, 128, 255, 256, 257, 1000, 1024, 4095, 4096,
// 65536, 65537 and 2^20.
TEMPLATE_TEST_CASE("plan_r2c rank-1 inverse keeps spec and ignores its edge imaginary parts",
                   "[fft][real]", float, double) {
    using T = TestType;
    using C = std::complex<T>;
    const admiral::options numpy_opts{0, admiral::effort::fast};
    for (const std::size_t n :
         {1u,  3u,  6u,  10u,  16u,  18u,   19u,   24u,   32u,    35u,    62u,     66u,
          67u, 68u, 69u, 255u, 257u, 1000u, 4095u, 4096u, 65536u, 65537u, 1u << 20}) {
        for (const admiral::options& opts : {admiral::options{}, numpy_opts}) {
            const admiral::plan_r2c<T> one(n, opts);
            const std::size_t nc = one.cplx_size();
            const std::size_t rows = n <= 4096 ? 33 : 1;
            const admiral::plan_r2c<T> batch(n, rows, n, nc, opts);
            const auto x = make_real_input<T>(rows * n, 0xC0DE + unsigned(n));
            std::vector<C> spec(rows * nc);
            batch.forward(x.data(), spec.data());
            std::vector<T> want[2][3]; // [scale][call]: the outputs with the edges of forward
            for (const bool edge : {false, true}) {
                if (edge)
                    for (const std::size_t r : {std::size_t{0}, rows - 1}) {
                        spec[r * nc].imag(std::numeric_limits<T>::infinity());
                        if (n % 2 == 0)
                            spec[r * nc + nc - 1].imag(T(-0.25));
                    }
                for (int f = 0; f < 2; ++f) {
                    const std::optional<T> fct = f ? std::optional<T>{T(2)} : std::nullopt;
                    const std::vector<C> keep = spec;
                    for (int call = 0; call < 3; ++call) {
                        CAPTURE(n, opts.nthreads, edge, f, call);
                        std::vector<T> out(rows * n);
                        if (call == 0)
                            one.inverse(spec.data(), out.data(), fct);
                        else if (call == 1)
                            batch.inverse(spec.data(), out.data(), fct);
                        else
                            one.inverse_many(spec.data(), nc, out.data(), n, rows, fct);
                        REQUIRE(words_differ(spec.data(), keep.data(), spec.size()) == 0);
                        std::vector<T>& w = want[f][call];
                        if (edge)
                            REQUIRE(words_differ(out.data(), w.data(), w.size()) == 0);
                        else
                            w = out;
                    }
                }
            }
        }
    }
}
