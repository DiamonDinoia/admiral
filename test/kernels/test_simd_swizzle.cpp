// aos_split and half_swap against their scalar definitions, at each batch width that the build
// ISA has. At x86-64-v3 the 256-bit widths take the lane-select forms (kLaneSelect256).
#include <admiral/detail/simd_swizzle.hpp>

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ad = admiral::detail;

// The number of widths checked: 0 when the ISA has no batch of W words of T.
template<typename T, std::size_t W>
static int check_width() {
    using B = xsimd::make_sized_batch_t<T, W>;
    if constexpr (std::is_void_v<B>) {
        return 0;
    } else {
        T src[2 * W], re[W], im[W], sw[W];
        for (std::size_t i = 0; i < 2 * W; ++i) src[i] = T(i + 1);
        B r, m;
        ad::aos_split(B::load_unaligned(src), B::load_unaligned(src + W), r, m);
        r.store_unaligned(re);
        m.store_unaligned(im);
        ad::half_swap(B::load_unaligned(src)).store_unaligned(sw);
        for (std::size_t i = 0; i < W; ++i) {
            INFO("W " << W << " word size " << sizeof(T) << " lane " << i);
            CHECK(re[i] == src[2 * i]);
            CHECK(im[i] == src[2 * i + 1]);
            CHECK(sw[i] == src[(i + W / 2) % W]);
        }
        return 1;
    }
}

TEST_CASE("simd_swizzle: aos_split and half_swap give the scalar order", "[kernels][swizzle]") {
    const int widths = check_width<double, 2>() + check_width<double, 4>()
                       + check_width<double, 8>() + check_width<float, 4>()
                       + check_width<float, 8>() + check_width<float, 16>()
                       + check_width<std::uint64_t, 4>() + check_width<std::uint64_t, 8>();
    // A build with no batch at all checks nothing: that is a failure, not a pass.
    REQUIRE(widths > 0);
}
