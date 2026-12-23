#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#if defined(__APPLE__)
#include <cstdint>
#endif

#if defined(__linux__)
#include <unistd.h>
#include <cstdio>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include "cxx_compat.hpp"

namespace admiral {
namespace detail {

// Bytes. derived: the cache line of x86-64.
inline constexpr std::size_t kCacheLine = 64;

// The column strip of an out-of-place pass that splits its butterfly (dif_pass_body).
// Bytes. guess: no receipt.
inline constexpr std::size_t kIpTileBytes = 32u * 1024u;

// The sizes of one fused-pass L1 tile, both planes. Each size has its own compiled fused passes.
// Bytes. guess: the clamp, no receipt.
inline constexpr std::size_t kFusedTileMinBytes = 8u * 1024u;
inline constexpr std::size_t kFusedTileMaxBytes = 16u * 1024u;
using fused_tile_set = std::integer_sequence<std::size_t, kFusedTileMinBytes, kFusedTileMaxBytes>;

// Bytes. guess: SPR values, used when the probe fails.
inline constexpr std::size_t kFallbackL2Bytes = std::size_t{2} << 20;
inline constexpr std::size_t kFallbackL3Bytes = std::size_t{45} << 20;
inline constexpr std::size_t kFallbackL1DBytes = std::size_t{32} << 10;

// Bytes. derived: four live planes in L1.
// Per tile, a fused pass also streams one tile of input, one tile of output and a twiddle slice
// through L1D: 62 KiB at a 16 KiB tile, about 3.9x the tile. So the tile is bit_floor(L1D/4).
// shortcut: an L1D below 32 KiB gets the 8 KiB tile, which overflows it; add a 4 KiB size to
// fused_tile_set when such a target matters.
[[nodiscard]] constexpr std::size_t fused_tile_bytes(std::size_t l1d) noexcept {
    return std::clamp(detail::bit_floor(l1d / 4), kFusedTileMinBytes, kFusedTileMaxBytes);
}

#if defined(__linux__)
// Visit every cpu id in a sysfs cpu list ("0-15,32-47").
template<typename F>
inline void for_each_sysfs_cpu(const char* path, F&& visit) {
    std::FILE* f = std::fopen(path, "re");
    if (!f) return;
    unsigned a = 0, b = 0;
    char sep = 0;
    while (std::fscanf(f, "%u%c", &a, &sep) >= 1) {
        if (sep == '-' && std::fscanf(f, "%u%c", &b, &sep) >= 1)
            for (unsigned c = a; c <= b; ++c) visit(c);
        else
            visit(a);
        if (sep != ',') break;
    }
    std::fclose(f);
}

// True when `cpu` is the first hardware thread of its physical core. Counting only first siblings
// turns a list of logical cpus into a count of physical cores, on SMT and hybrid parts alike.
[[nodiscard]] inline bool is_first_thread_of_core(unsigned cpu) {
    char path[96];
    std::snprintf(path, sizeof path,
                  "/sys/devices/system/cpu/cpu%u/topology/thread_siblings_list", cpu);
    std::FILE* f = std::fopen(path, "re");
    if (!f) return true;
    unsigned first = cpu;
    const bool ok = std::fscanf(f, "%u", &first) == 1;
    std::fclose(f);
    return !ok || first == cpu;
}
#endif

// `l3_cores` counts logical cpus sharing the L3 and answers contention questions. `l3_phys_cores`
// counts physical cores over the same domain and answers capacity questions. The two differ only
// under SMT, and a capacity constant fitted on SMT-off hosts needs the second one.
struct cache_bytes { std::size_t l2, l3, l3_cores, l3_phys_cores, l1d; };
[[nodiscard]] inline const cache_bytes& cpu_cache() {
    static const cache_bytes c = [] {
        cache_bytes d{kFallbackL2Bytes, kFallbackL3Bytes, 0, 0, kFallbackL1DBytes};
#if defined(__linux__)
#ifdef _SC_LEVEL2_CACHE_SIZE
        const auto pos = [](long v, std::size_t fb) { return v > 0 ? std::size_t(v) : fb; };
        d.l2  = pos(::sysconf(_SC_LEVEL2_CACHE_SIZE),  d.l2);
        d.l3  = pos(::sysconf(_SC_LEVEL3_CACHE_SIZE),  d.l3);
        d.l1d = pos(::sysconf(_SC_LEVEL1_DCACHE_SIZE), d.l1d);
#endif
        // shortcut: musl has no cache sysconf names, so its sizes stay at the fallbacks. Read
        // /sys/devices/system/cpu/cpu0/cache/index*/size when musl needs the host sizes.
        for_each_sysfs_cpu("/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list",
                           [&d](unsigned cpu) {
                               ++d.l3_cores;
                               d.l3_phys_cores += is_first_thread_of_core(cpu) ? 1u : 0u;
                           });
#elif defined(__APPLE__)
        // A dedicated key falling back to the aggregate `hw.cachesize` (descending from L1)
        // is the x86-Darwin probe; on Apple silicon neither `hw.l3cachesize` nor the
        // aggregate's L3 slot reports the SLC, so `l3` reads 0 and `e2_len_cap_of` takes its
        // conservative cap rather than the 45 MiB x86 default.
        const auto rd = [](const char* key, int idx, std::size_t fb) {
            std::uint64_t v = 0; std::size_t n = sizeof(v);
            if (::sysctlbyname(key, &v, &n, nullptr, 0) == 0 && v) return std::size_t(v);
            std::uint64_t cs[8] = {}; n = sizeof(cs);
            return (::sysctlbyname("hw.cachesize", cs, &n, nullptr, 0) == 0 &&
                    idx >= 0 && idx < 8 && cs[idx]) ? std::size_t(cs[idx]) : fb;
        };
        d.l2  = rd("hw.l2cachesize",  2, d.l2);
        d.l3  = rd("hw.l3cachesize",  3, 0);  // no SLC off-die count: absent means 0
        d.l1d = rd("hw.l1dcachesize", 1, d.l1d);
#if defined(__aarch64__)
        // Darwin has no logical/physical topology split, so `l3_cores` stays 0 and the
        // physical count alone answers both questions.
        const auto rdsize = [](const char* key) {
            std::uint64_t v = 0; std::size_t n = sizeof(v);
            return (::sysctlbyname(key, &v, &n, nullptr, 0) == 0) ? std::size_t(v) : std::size_t{0};
        };
        d.l3_phys_cores = rdsize("hw.physicalcpu");
#endif
#endif
        return d;
    }();
    return c;
}

// Cache-fit tests of the planner: true when a working set of `bytes` stays in one cache level.

// Bytes. derived: the slab kernel of the lane route keeps only its chain scratch in the L1D.
[[nodiscard]] inline bool fits_l1(std::size_t bytes) {
    return bytes <= cpu_cache().l1d;
}

// Bytes. derived: a serial transform keeps half the L2 for its array. The other half holds the
// scratch and twiddles of the transform and the other operands of the caller.
[[nodiscard]] inline bool fits_l2_half(std::size_t bytes) {
    return bytes <= cpu_cache().l2 / 2;
}

// Bytes. derived: a larger array comes from DRAM on each pass. An unprobed L3 (0) fits nothing.
[[nodiscard]] inline bool fits_l3(std::size_t bytes) {
    return bytes <= cpu_cache().l3;
}
}
}
