#include <catch2/catch_test_macros.hpp>

#include <admiral/detail/cache.hpp>

#include <cstddef>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <cstdint>

namespace {
std::size_t sysctl_u64_or_zero(const char* key) {
    std::uint64_t v = 0; std::size_t n = sizeof(v);
    return (::sysctlbyname(key, &v, &n, nullptr, 0) == 0) ? std::size_t(v) : std::size_t{0};
}
std::size_t cachesize_slot(std::size_t idx) {
    std::uint64_t cs[8] = {}; std::size_t n = sizeof(cs);
    return (::sysctlbyname("hw.cachesize", cs, &n, nullptr, 0) == 0 && idx < 8)
               ? std::size_t(cs[idx]) : std::size_t{0};
}
// The probe's invariant: a dedicated key's nonzero value wins; otherwise the hw.cachesize
// aggregate slot answers; otherwise the fallback (or, for l3, zero).
std::size_t probe_expected(const char* key, std::size_t idx) {
    const std::size_t v = sysctl_u64_or_zero(key);
    return v ? v : cachesize_slot(idx);
}
}  // namespace
#endif

TEST_CASE("cpu_cache: every populated field is nonzero") {
    const admiral::detail::cache_bytes& cc = admiral::detail::cpu_cache();
    CHECK(cc.l1d > 0);
    CHECK(cc.l2 > 0);
#if defined(__linux__)
    CHECK(cc.l3 > 0);
    CHECK(cc.l3_cores > 0);
    CHECK(cc.l3_phys_cores > 0);
    CHECK(cc.l3_phys_cores <= cc.l3_cores);
#endif
}

#if defined(__APPLE__) && defined(__aarch64__)
TEST_CASE("cpu_cache: arm64 Darwin counts physical cores and never invents an L3 size") {
    const admiral::detail::cache_bytes& cc = admiral::detail::cpu_cache();
    CHECK(cc.l3_phys_cores > 0);
    // Darwin reports no logical/physical topology split; the aggregate count stays 0.
    CHECK(cc.l3_cores == 0);
    CHECK(cc.l3_phys_cores == sysctl_u64_or_zero("hw.physicalcpu"));
    CHECK(cc.l1d == probe_expected("hw.l1dcachesize", 1));
    CHECK(cc.l2  == probe_expected("hw.l2cachesize",  2));
    // Apple silicon routes the SLC through no sysctl: l3 must read 0 unless a key actually
    // reports one — never the 45 MiB x86 fallback.
    CHECK(cc.l3 == probe_expected("hw.l3cachesize", 3));
}
#endif

TEST_CASE("fused_tile_bytes: bit_floor(L1D/4), clamped to the compiled tile sizes") {
    using admiral::detail::fused_tile_bytes;
    constexpr std::size_t KiB = 1024;
    CHECK(fused_tile_bytes(16 * KiB) == 8 * KiB);   // 4 KiB, clamped to kFusedTileMinBytes
    CHECK(fused_tile_bytes(32 * KiB) == 8 * KiB);
    CHECK(fused_tile_bytes(48 * KiB) == 8 * KiB);
    CHECK(fused_tile_bytes(64 * KiB) == 16 * KiB);
    CHECK(fused_tile_bytes(128 * KiB) == 16 * KiB);  // 32 KiB, clamped to kFusedTileMaxBytes
    // cpu_cache() reads an unknown L1D as kFallbackL1DBytes.
    CHECK(fused_tile_bytes(admiral::detail::kFallbackL1DBytes) == 8 * KiB);
}

TEST_CASE("fits_l1, fits_l2_half, fits_l3: a working set fits up to its byte limit inclusive") {
    using namespace admiral::detail;
    const cache_bytes& cc = cpu_cache();
    CHECK(fits_l1(cc.l1d));
    CHECK(!fits_l1(cc.l1d + 1));
    CHECK(fits_l2_half(cc.l2 / 2));
    CHECK(!fits_l2_half(cc.l2 / 2 + 1));
    CHECK(fits_l3(cc.l3));
    CHECK(!fits_l3(cc.l3 + 1));
}
