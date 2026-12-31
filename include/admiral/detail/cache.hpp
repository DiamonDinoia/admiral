#pragma once

#include <cstddef>

namespace admiral::detail {

// Bytes. derived: the cache line of x86-64.
inline constexpr std::size_t kCacheLine = 64;

// One L1 tile of a fused pass, both planes. The pass also streams one tile of input, one tile of
// output and a twiddle slice through L1D, about 3.9 times the tile.
// Bytes. measured: Rome, Icelake, Neoverse N2, 2026-12-22. 4 KiB loses up to 17%, 16 KiB up to 30%,
// and 16 KiB ties on a 64 KiB L1D.
inline constexpr std::size_t kFusedTileBytes = 8u * 1024u;

// Used when the probe fails.
// Bytes. derived: L2 and L3 of SPR. The L1D is the smallest of the measured hosts (Rome, Genoa).
inline constexpr std::size_t kFallbackL2Bytes = std::size_t{2} << 20;
inline constexpr std::size_t kFallbackL3Bytes = std::size_t{45} << 20;
inline constexpr std::size_t kFallbackL1DBytes = std::size_t{32} << 10;

// `l3_phys_cores` counts the physical cores that share the L3, not the logical cpus: the constants
// that use it were measured on hosts with SMT off.
struct cache_bytes {
    std::size_t l2, l3, l3_phys_cores, l1d;
    std::size_t l2_ways = 16; // derived: the L2 of SPR
};
// Read once for each process, in src/host.cpp.
[[nodiscard]] const cache_bytes& cpu_cache();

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
