#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <admiral/detail/nd_plan.hpp>

#include "utils/reference.hpp"

#include <algorithm>
#include <complex>
#include <cstring>
#include <memory>
#include <vector>

using admiral::detail::lane_dft;

namespace {

constexpr std::size_t kLengths[] = {
    4,   60,   256,                  // codelets and a smooth chain
    13,  37,   59,   61,   74,  289, // direct primes, alone and in a chain
    67,  71,   127,  241,  257, 134, // Rader primes, with a smooth and a rough p - 1
    129, 2047, 4095, 4097,
};

// A lane DFT of `count` lines with the strides (stride, dist) against a direct DFT of each line.
// The values around the lines stay as they were.
template<typename T>
void check_lanes(const lane_dft<T>& dft, std::size_t stride, std::size_t dist, std::size_t count,
                 bool forward) {
    using V = xsimd::batch<T>;
    const std::size_t n = dft.size(), total = (n - 1) * stride + (count - 1) * dist + 1;
    const auto in = make_input<T>(total, 0x1a9e);
    const std::complex<T> guard(T(-7), T(9));
    std::vector<std::complex<T>> out(total + 1, guard);
    const auto sc = std::make_unique<V[]>(4 * dft.extent());
    const vp::lane_planes<V> p(sc.get(), dft.extent());
    admiral::detail::load_lines<T>(in.data(), stride, dist, count, n, p.re, p.im);
    const auto r = forward ? dft.run(p) : dft.run_inverse(p);
    admiral::detail::store_lines<T>(out.data(), stride, dist, count, n, r.first, r.second, T(0.5));

    INFO("n " << n << " stride " << stride << " dist " << dist << " count " << count
              << (forward ? " forward" : " inverse"));
    std::size_t written = 0;
    for (const auto& z : out)
        written += z != guard;
    REQUIRE(written == n * count);
    for (std::size_t g : {std::size_t{0}, count - 1}) {
        std::vector<std::complex<T>> x(n), got(n);
        for (std::size_t k = 0; k < n; ++k) {
            x[k] = in[k * stride + g * dist];
            got[k] = out[k * stride + g * dist] * T(2);
        }
        require_close_pointwise(got, reference_dft<T, long double>(x, forward));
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
            for (const std::size_t count : {std::size_t{1}, W / 2, W - 1, W})
                if (count != 0)
                    check_lanes<T>(dft, W + 1, 1, count, forward);
            if (n >= W / 2)
                check_lanes<T>(dft, 1, n + 3, W, forward);
            check_lanes<T>(dft, 2 * W, 2, W, forward);
        }
    }
}

TEST_CASE("lane DFT refuses a prime that has no pass", "[transforms][lanes]") {
    // 1019 - 1 = 2 * 509 and 509 is above the direct primes.
    CHECK_FALSE(lane_dft<double>(1019).supported());
    CHECK_FALSE(lane_dft<double>(2 * 1019).supported());
}

// Shapes with a rough axis on each side of the array, with whole and partial tiles.
TEMPLATE_TEST_CASE("nd plan runs rough axes in lanes", "[transforms][lanes][numerics]", float,
                   double) {
    using T = TestType;
    constexpr std::size_t W = xsimd::batch<T>::size;
    const std::vector<std::vector<std::size_t>> shapes = {
        {W, 127},        {127, W},     {127, 129},         {3 * W + W / 2, 67},
        {67, 2 * W + 1}, {16, 17, 31}, {5, 37, 2 * W + 3},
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
