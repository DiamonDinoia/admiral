#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <admiral/admiral.hpp>
#include <admiral/detail/nd_plan.hpp>
#include <admiral/detail/real_fft.hpp>

#include "utils/reference.hpp"

#include <algorithm>
#include <complex>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

using admiral::detail::lane_dft;

namespace {

constexpr std::size_t kLengths[] = {
    4,   60,   256,  512,  2048,      // codelets and smooth chains
    13,  37,   59,   61,   74,   289, // direct primes, alone and in a chain
    67,  71,   127,  241,  257,  134, // Rader primes, with a smooth and a rough p - 1
    129, 2047, 4095, 4097,
};

template<typename T>
struct ref_line {
    std::vector<std::complex<T>> x;
    std::vector<std::complex<long double>> ref; // direct DFT of x
};

// A lane DFT of `count` lines with the strides (stride, dist): `first` and `last` are its outer
// lines. The values around the lines stay as they were.
template<typename T>
void check_lanes(const lane_dft<T>& dft, std::size_t stride, std::size_t dist, std::size_t count,
                 bool forward, const ref_line<T>& first, const ref_line<T>& last) {
    using V = xsimd::batch<T>;
    const std::size_t n = dft.size(), total = (n - 1) * stride + (count - 1) * dist + 1;
    auto in = make_input<T>(total, 0x1a9e);
    for (std::size_t k = 0; k < n; ++k) {
        in[k * stride + (count - 1) * dist] = last.x[k];
        in[k * stride] = first.x[k];
    }
    const std::complex<T> guard(T(-7), T(9));
    std::vector<std::complex<T>> out(total + 1, guard);
    const auto sc = std::make_unique<V[]>(4 * dft.extent());
    admiral::detail::with_lanes<T>(count, [&](auto v) {
        using L = decltype(v);
        L* const buf = reinterpret_cast<L*>(sc.get());
        const vp::lane_planes<L> p(buf, buf + 2 * dft.extent());
        admiral::detail::load_lines<T>(in.data(), stride, dist, count, n, p.re, p.im);
        const auto r = forward ? dft.run(p) : dft.run_inverse(p);
        admiral::detail::store_lines<T>(out.data(), stride, dist, count, n, r.first, r.second,
                                        T(0.5));
    });

    INFO("n " << n << " stride " << stride << " dist " << dist << " count " << count
              << (forward ? " forward" : " inverse"));
    std::size_t written = 0;
    for (const auto& z : out)
        written += z != guard;
    REQUIRE(written == n * count);
    for (std::size_t g : {std::size_t{0}, count - 1}) {
        std::vector<std::complex<T>> got(n);
        for (std::size_t k = 0; k < n; ++k)
            got[k] = out[k * stride + g * dist] * T(2);
        require_close_pointwise(got, g == 0 ? first.ref : last.ref);
    }
}

template<typename T>
bool same_bits(const std::vector<std::complex<T>>& a, const std::vector<std::complex<T>>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
}

} // namespace

TEMPLATE_TEST_CASE("lane DFT matches a direct DFT of each line", "[transforms][lanes][numerics]",
                   float, double) {
    using T = TestType;
    constexpr std::size_t W = xsimd::batch<T>::size;
    for (const std::size_t n : kLengths) {
        const lane_dft<T> dft(n);
        REQUIRE(dft.supported());
        for (const bool forward : {true, false}) {
            const auto make_line = [&](unsigned seed) {
                const auto x = make_input<T>(n, seed);
                return ref_line<T>{x, reference_dft<T, long double>(x, forward)};
            };
            const ref_line<T> first = make_line(0xf1), last = make_line(0x1a);
            for (const std::size_t count : {std::size_t{1}, W / 2, W - 1, W})
                if (count != 0) {
                    check_lanes<T>(dft, W + 1, 1, count, forward, first, last);
                    check_lanes<T>(dft, 2 * W, 2, count, forward, first, last);
                }
            if (n >= W / 2)
                for (const std::size_t count : {W / 2, W})
                    check_lanes<T>(dft, 1, n + 3, count, forward, first, last);
        }
    }
}

TEST_CASE("lane DFT refuses a prime that has no pass", "[transforms][lanes]") {
    // 1019 - 1 = 2 * 509 and 509 is above the direct primes.
    CHECK_FALSE(lane_dft<double>(1019).supported());
    CHECK_FALSE(lane_dft<double>(2 * 1019).supported());
}

TEMPLATE_TEST_CASE("16 registers take one radix 8 at most for a power of two",
                   "[transforms][lanes]", float, double) {
    for (std::size_t M = 4; M <= 1u << 20; M *= 2) {
        const auto chain = vp::lane_chain<TestType>(M);
        std::size_t product = 1, eights = 0;
        for (std::size_t k = 0; k < chain.count; ++k) {
            product *= chain[k];
            eights += chain[k] == 8;
        }
        CAPTURE(M, eights);
        CHECK(product == M);
        CHECK((poet::vector_register_count() >= 32 || eights <= 1));
    }
}

// The bins 0..n / 2 of n real values in each lane against a direct DFT, and back with a c2r.
TEMPLATE_TEST_CASE("real lane DFT matches a direct DFT of each line",
                   "[transforms][lanes][numerics]", float, double) {
    using T = TestType;
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size;
    for (const std::size_t n :
         {3u,  5u,  7u,   9u,   11u,  13u,  15u,  27u,  31u,   45u,   59u,
          61u, 67u, 127u, 129u, 201u, 243u, 257u, 961u, 4095u, 4097u, 4757u}) {
        const admiral::detail::real_lane_dft<T> dft(n);
        REQUIRE(dft.supported());
        REQUIRE(dft.bins() == n / 2 + 1);
        const std::vector<T> in = make_real_input<T>(n * W, 0x5ea1);
        const auto sc = std::make_unique<V[]>(4 * dft.extent());
        const vp::lane_planes<V> p(sc.get(), sc.get() + 2 * dft.extent());
        for (std::size_t j = 0; j < n; ++j)
            p.re[j] = V::load_unaligned(in.data() + j * W);
        dft.run(p);
        std::vector<std::complex<T>> bins(n * W);
        for (std::size_t g = 0; g < W; ++g) {
            INFO("n " << n << " lane " << g);
            std::vector<std::complex<T>> x(n), got(n);
            for (std::size_t j = 0; j < n; ++j)
                x[j] = in[j * W + g];
            for (std::size_t k = 0; k < n; ++k) {
                const std::size_t b = std::min(k, n - k);
                got[k] = {p.re2[b].get(g), k <= n / 2 ? p.im2[b].get(g) : -p.im2[b].get(g)};
            }
            CHECK(got[0].imag() == T(0));
            require_close_pointwise(got, reference_dft<T, long double>(x, true));
        }
        // Other spectra than those of the forward pass, and a DC imaginary part without effect.
        const auto spec = make_input<T>((n / 2 + 1) * W, 0xb1b);
        for (std::size_t k = 0; k <= n / 2; ++k) {
            alignas(V) T r[W], i[W];
            for (std::size_t g = 0; g < W; ++g) {
                r[g] = spec[k * W + g].real();
                i[g] = k == 0 ? std::numeric_limits<T>::infinity() : spec[k * W + g].imag();
            }
            p.re2[k] = V::load_aligned(r);
            p.im2[k] = V::load_aligned(i);
        }
        dft.run_inverse(p);
        for (std::size_t g = 0; g < W; ++g) {
            INFO("inverse n " << n << " lane " << g);
            std::vector<std::complex<T>> x(n, spec[g].real()), got(n);
            for (std::size_t k = 1; k <= n / 2; ++k) {
                x[k] = spec[k * W + g];
                x[n - k] = std::conj(x[k]);
            }
            for (std::size_t j = 0; j < n; ++j)
                got[j] = p.re[j].get(g);
            require_close_pointwise(got, reference_dft<T, long double>(x, false));
        }
    }
}

// One real line of n = a b against a direct DFT, and back with a c2r, from the smallest a and b on.
// The values around the output stay as they were.
TEMPLATE_TEST_CASE("real line DFT matches a direct DFT", "[transforms][lanes][numerics]", float,
                   double) {
    using T = TestType;
    using V = xsimd::batch<T>;
    using line_dft = admiral::detail::real_line_dft<T>;
    constexpr std::size_t W = V::size, lo = std::max<std::size_t>(W - 1, 3), hi = W + 1;
    const std::vector<std::pair<std::size_t, std::size_t>> splits{
        {lo, hi}, {lo, 4 * W + 1}, {hi, hi}, {2 * W - 1, hi}, {2 * W + 1, 3 * W - 1}, {59, 67}};
    for (const std::size_t n : {std::size_t{4095}, std::size_t{4097}}) {
        const std::size_t a = line_dft::split(n);
        CHECK((a != 0 && n % a == 0));
    }
    CHECK(line_dft::split(4099) == 0); // a prime
    for (const auto& [a, b] : splits) {
        const std::size_t n = a * b, nh = n / 2 + 1;
        INFO("a " << a << " b " << b);
        const line_dft dft(a, b);
        const auto sc = std::make_unique<V[]>(dft.scratch());
        const auto in = make_real_input<T>(n, 0x11e);
        const std::complex<T> guard(T(-7), T(9));
        std::vector<std::complex<T>> bins(nh + 2, guard), full(n);
        dft.run(in.data(), bins.data() + 1, sc.get());
        CHECK((bins.front() == guard && bins.back() == guard));
        CHECK(bins[1].imag() == T(0));
        for (std::size_t k = 0; k < n; ++k)
            full[k] = k < nh ? bins[k + 1] : std::conj(bins[n - k + 1]);
        require_close_pointwise(full, reference_dft<T, long double>({in.begin(), in.end()}, true));

        auto spec = make_input<T>(nh, 0xb1c);
        spec[0].imag(std::numeric_limits<T>::infinity());
        std::vector<T> back(n + 2, T(-7));
        dft.run_inverse(spec.data(), back.data() + 1, T(0.5), sc.get());
        CHECK((back.front() == T(-7) && back.back() == T(-7)));
        spec[0].imag(T(0));
        for (std::size_t k = 0; k < n; ++k)
            full[k] = (k < nh ? spec[k] : std::conj(spec[n - k])) * T(0.5);
        require_close_pointwise(std::vector<std::complex<T>>(back.begin() + 1, back.end() - 1),
                                reference_dft<T, long double>(full, false));
    }
}

// Odd rows of a real plan: whole tiles, a partial one and rows that are too few for a tile. A row
// with a NaN does not change the bits of the others.
TEMPLATE_TEST_CASE("real plan runs odd rows in lanes", "[transforms][lanes][numerics]", float,
                   double) {
    using T = TestType;
    constexpr std::size_t W = xsimd::batch<T>::size;
    for (const std::size_t n :
         {std::size_t{17}, std::size_t{31}, std::size_t{129}, std::size_t{315}})
        for (const std::size_t rows :
             {std::size_t{1}, W, 2 * W + 1, 2 * W + W / 2, 2 * W + W / 2 + 1}) {
            INFO("n " << n << " rows " << rows);
            const std::size_t nh = n / 2 + 1;
            const std::vector<std::size_t> shape{rows, n};
            const admiral::detail::nd_real_plan<T> plan({shape.data(), shape.size()});
            const auto in = make_real_input<T>(rows * n, 0x0dd);
            std::vector<std::complex<T>> spec(rows * nh);
            plan.forward(in.data(), spec.data());
            const auto ref = reference_nd<T, long double>({in.begin(), in.end()}, shape, true);
            std::vector<std::complex<T>> got(rows * n);
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t k = 0; k < n; ++k)
                    got[r * n + k] =
                        k < nh ? spec[r * nh + k] : std::conj(spec[(rows - r) % rows * nh + n - k]);
            require_close_pointwise(got, ref);
            std::vector<T> back(rows * n);
            plan.inverse(spec.data(), back.data(), T(1) / T(rows * n));
            const std::vector<std::complex<T>> bc(back.begin(), back.end());
            require_close_pointwise(bc,
                                    std::vector<std::complex<long double>>(in.begin(), in.end()));

            const std::vector<std::size_t> line{n};
            const admiral::detail::nd_real_plan<T> many({line.data(), line.size()});
            std::vector<std::complex<T>> a(rows * nh), b(rows * nh);
            auto bad = in;
            bad[n / 2] = std::numeric_limits<T>::quiet_NaN();
            many.forward_many(in.data(), n, a.data(), nh, rows);
            many.forward_many(bad.data(), n, b.data(), nh, rows);
            CHECK(std::memcmp(a.data() + nh, b.data() + nh, (rows - 1) * nh * sizeof(a[0])) == 0);
            CHECK(b[0].real() != b[0].real());
        }
}

// Shapes with a rough axis on each side of the array, with whole and partial tiles.
TEMPLATE_TEST_CASE("nd plan runs rough axes in lanes", "[transforms][lanes][numerics]", float,
                   double) {
    using T = TestType;
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t line = admiral::detail::kCacheLine / sizeof(std::complex<T>);
    const std::vector<std::vector<std::size_t>> shapes = {
        {W, 127},        {127, W},
        {127, 129},      {3 * W + W / 2, 67},
        {67, 2 * W + 1}, {67, 2 * W + W / 2},
        {16, 17, 31},    {5, 37, 2 * W + 3},
        {W + 1, 65},     {W, 585},
        {2048, line},
    };
    for (const auto& shape : shapes)
        for (const bool forward : {true, false}) {
            const std::size_t total = shape_product(shape);
            const auto in = make_input<T>(total, 0x3d);
            const admiral::detail::nd_runtime_plan<T> plan(shape, forward);
            auto ip = in;
            plan.execute(ip.data(), T(1));
            require_close_pointwise(ip, reference_nd<T, long double>(in, shape, forward));

            std::vector<std::complex<T>> oop(total), mt = in;
            plan.execute(in.data(), oop.data(), T(1));
            CHECK(same_bits(ip, oop));
            const admiral::detail::nd_runtime_plan<T> plan4(shape, forward, 4);
            plan4.execute(mt.data(), T(1));
            CHECK(same_bits(ip, mt));
        }
}

TEMPLATE_TEST_CASE("contiguous lines with empty lanes take a tile", "[transforms][lanes]", float,
                   double) {
    using T = TestType;
    constexpr std::size_t W = xsimd::batch<T>::size;
    const auto takes_tile = [](std::size_t length) {
        return admiral::detail::make_nd_axis_state<T>(
                   length, 1, true, /*innermost=*/true, 1, 1, admiral::effort::estimate, false,
                   nullptr, true, admiral::detail::pool_price::by_effort, /*race_rows=*/W)
                   .lanes != nullptr;
    };
    // 1032 has the prime 43. A chain with 13 fills its lanes only with 32 vector registers.
    CHECK(takes_tile(65));
    CHECK(takes_tile(1032));
    CHECK(!takes_tile(13));
    CHECK(takes_tile(13 * 256) == (poet::vector_register_count() < 32));
    CHECK(admiral::detail::line_fills_lanes<T>(4096));
    CHECK(admiral::detail::line_fills_lanes<T>(4 * W) == (poet::vector_register_count() >= 32));
    CHECK(admiral::detail::line_fills_lanes<T>(480));
    if constexpr (admiral::detail::is_codelet_catalog(60))
        CHECK(!admiral::detail::line_fills_lanes<T>(60));
    CHECK(!admiral::detail::line_fills_lanes<T>(2 * W + 1));
    CHECK(!admiral::detail::line_fills_lanes<T>(43 * W * W));
}

TEMPLATE_TEST_CASE("columns of one cache line take a tile", "[transforms][lanes]", float, double) {
    using T = TestType;
    constexpr std::size_t line = admiral::detail::kCacheLine / sizeof(std::complex<T>);
    const auto takes_tile = [](std::size_t length, std::size_t columns) {
        return admiral::detail::make_nd_axis_state<T>(length, columns, true, /*innermost=*/false)
                   .lanes != nullptr;
    };
    const std::size_t l2 = admiral::detail::cpu_cache().l2;
    const bool fits = 4 * 2048 * sizeof(xsimd::batch<T>) <= l2 &&
                      3 * 2048 * admiral::detail::kCacheLine <= l2 &&
                      admiral::detail::lane_tile_pays<T>(line);
    if (2048 * admiral::detail::kCacheLine > admiral::detail::cpu_cache().l1d)
        CHECK(takes_tile(2048, line) == fits);
    CHECK(!takes_tile(2000, line));
    CHECK(!takes_tile(2048, 8 * line));
    // The columns fill half of the L2, which leaves no space for their planes.
    CHECK(!takes_tile(l2 / (2 * admiral::detail::kCacheLine), line));
}

// Contiguous lines on the tile, chain and split routes, and columns on the tile and chain routes.
TEMPLATE_TEST_CASE("a line does not change its neighbours", "[transforms][lanes]", float, double) {
    using T = TestType;
    using limits = std::numeric_limits<T>;
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t line = admiral::detail::kCacheLine / sizeof(std::complex<T>);
    struct batch {
        std::size_t n, stride, dist, count;
    };
    std::vector<batch> batches = {{2048, line, 1, line}, {8192, line, 1, line}, {127, W, 1, W}};
    for (const std::size_t n : {65u, 174u, 204u, 348u, 645u, 1032u, 4095u, 4097u, 10610u, 22406u})
        batches.push_back({n, 1, n, W + W / 2});
    for (const batch& b : batches)
        for (const bool forward : {true, false}) {
            CAPTURE(b.n, b.stride, forward);
            const admiral::strides_plan<T> plan(b.n, b.count, b.stride, b.dist, b.stride, b.dist);
            const auto run = [&](const std::vector<std::complex<T>>& x) {
                std::vector<std::complex<T>> y(x.size());
                forward ? plan.forward(x.data(), y.data()) : plan.inverse(x.data(), y.data());
                return y;
            };
            const auto in = make_input<T>(b.n * b.count, 0x7a);
            const auto want = run(in);
            for (const T v : {limits::quiet_NaN(), limits::max()}) {
                auto x = in;
                for (std::size_t p = 0; p < b.n; ++p)
                    x[p * b.stride + b.dist] = v;
                const auto got = run(x);
                std::size_t changed = 0, own = 0;
                for (std::size_t g = 0; g < b.count; ++g)
                    for (std::size_t p = 0; p < b.n; ++p) {
                        const std::size_t i = p * b.stride + g * b.dist;
                        (g == 1 ? own : changed) +=
                            std::memcmp(&got[i], &want[i], sizeof(got[i])) != 0;
                    }
                CHECK(changed == 0);
                CHECK(own == b.n);
            }
        }
}
