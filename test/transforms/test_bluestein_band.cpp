// The Bluestein band ceiling over an L3 and core grid, not only the cache of the host that runs
// the test. The band holds while three pads, in bytes, stay below the L3. Three pads that fill
// the L3 exactly leave the decision to the probed line. A `<=` test (fits_l3) changes the route
// on an L3 that 3 divides, for example 48 MiB. Inside the band the answer ignores the line. Outside
// it the line decides, so the line pair (max, 1) tells the two sides apart.
// The poison twin builds this file with -DADM_BAND_TEST_POISON, which moves the expected edge to
// `<=`. The edge checks then fail (ctest WILL_FAIL).
#include <admiral/detail/bluestein.hpp>
#include <admiral/detail/four_step_large.hpp>
#include <admiral/detail/plan.hpp>

#include <catch2/catch_template_test_macros.hpp>

#include <complex>
#include <cstddef>
#include <limits>

TEMPLATE_TEST_CASE("Bluestein band ceiling over the L3 and core grid", "[bluestein][route]", float,
                   double) {
    using T = TestType;
    using namespace admiral::detail;
    constexpr std::size_t elem = sizeof(std::complex<T>), MiB = std::size_t{1} << 20;
    constexpr std::size_t kLineMax = std::numeric_limits<std::size_t>::max();
    std::size_t in_band = 0, out_band = 0, edge = 0;
    for (const std::size_t pad :
         {std::size_t{3} << 18, std::size_t{1} << 20, std::size_t{3} << 19, std::size_t{1} << 21,
          std::size_t{1} << 22, std::size_t{3} << 21, std::size_t{1} << 23}) {
        const std::size_t bytes = pad * elem, three = kBandPadsInL3 * bytes;
        REQUIRE(bytes > large_route_serial_min_bytes(elem));
        // The fused split depends on the register width: a pad without one never takes the route.
        const bool shaped = choose_fused_large_split<T>(pad).valid();
        for (const std::size_t l3 : {three - 1, three, three + 1}) {
            for (const std::size_t cores : {std::size_t{0}, std::size_t{1}, kDifL3MaxCores,
                                            kDifL3MaxCores + 1, std::size_t{128}}) {
                const cache_bytes cc{2 * MiB, l3, 0, cores, 32 << 10};
                const bool six =
                    bluestein_band_six_step(xsimd::batch<T>::arch_type::alignment(), cc);
#ifdef ADM_BAND_TEST_POISON
                const bool band = three <= l3;
#else
                const bool band = three < l3;
#endif
                CAPTURE(pad, l3, cores, six, band, shaped);
                bool by_line[2];
                for (int i = 0; i < 2; ++i) {
                    const large_route_serial_override_scope pin(i ? 1 : kLineMax, i ? 1 : kLineMax);
                    by_line[i] = bluestein_inner_six_step_admits<T>(pad, cc);
                }
                if (band) {
                    CHECK(by_line[0] == (six && shaped));
                    CHECK(by_line[1] == (six && shaped));
                    ++in_band;
                } else {
                    // The line decides: no line admits at max, and line 1 admits a pad with a
                    // shape.
                    CHECK_FALSE(by_line[0]);
                    CHECK(by_line[1] == shaped);
                    ++out_band;
                }
                edge += shaped && l3 == three;
            }
        }
    }
    CAPTURE(in_band, out_band, edge);
    REQUIRE(in_band > 0);
    REQUIRE(out_band > 0);
    REQUIRE(edge > 0);
}
