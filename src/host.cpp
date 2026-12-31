// What the engine reads from the host, once for each process. thread_pool.hpp gives the reason that
// these are not header statics.
#include <admiral/detail/cache.hpp>
#include <admiral/detail/thread_pool.hpp>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
    #include <cstdio>
    #include <memory>
    #include <sched.h>
    #include <unistd.h>
#elif defined(__APPLE__)
    #include <cstdint>
    #include <sys/sysctl.h>
#endif

namespace admiral::detail {

namespace {

#if defined(__linux__)
struct file_closer {
    void operator()(std::FILE* f) const noexcept { (void)std::fclose(f); }
};
using file_ptr = std::unique_ptr<std::FILE, file_closer>;

// Visit every cpu id in a sysfs cpu list ("0-15,32-47").
template<typename F>
void for_each_sysfs_cpu(const char* path, F&& visit) {
    const file_ptr f{std::fopen(path, "re")};
    if (!f)
        return;
    unsigned a = 0, b = 0;
    char sep = 0;
    while (std::fscanf(f.get(), "%u%c", &a, &sep) >= 1) {
        if (sep == '-' && std::fscanf(f.get(), "%u%c", &b, &sep) >= 1)
            for (unsigned c = a; c <= b; ++c)
                visit(c);
        else
            visit(a);
        if (sep != ',')
            break;
    }
}

// True when `cpu` is the first hardware thread of its physical core. Counting only first siblings
// turns a list of logical cpus into a count of physical cores, on SMT and hybrid parts alike.
[[nodiscard]] bool is_first_thread_of_core(unsigned cpu) {
    char path[96];
    std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%u/topology/thread_siblings_list",
                  cpu);
    const file_ptr f{std::fopen(path, "re")};
    if (!f)
        return true;
    unsigned first = cpu;
    return std::fscanf(f.get(), "%u", &first) != 1 || first == cpu;
}
#endif

#if ADM_THREADS
[[nodiscard]] std::size_t count_allowed_cores() {
    #if defined(__linux__)
    cpu_set_t aff;
    if (sched_getaffinity(0, sizeof(aff), &aff) == 0) {
        cpu_set_t cores;
        CPU_ZERO(&cores);
        for (std::size_t cpu = 0; cpu < static_cast<std::size_t>(CPU_SETSIZE); ++cpu) {
            if (!CPU_ISSET(cpu, &aff))
                continue;
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                            "/topology/thread_siblings_list");
            long long first = -1;
            if (!(f >> first) || first < 0 || first >= CPU_SETSIZE)
                first = static_cast<long long>(cpu);
            CPU_SET(static_cast<std::size_t>(first), &cores);
        }
        if (const int n = CPU_COUNT(&cores); n > 0)
            return static_cast<std::size_t>(n);
    }
    #endif
    const unsigned hc = std::thread::hardware_concurrency();
    return hc == 0 ? 1 : hc;
}
#endif

} // namespace

const cache_bytes& cpu_cache() {
    static const cache_bytes c = [] {
        cache_bytes d{kFallbackL2Bytes, kFallbackL3Bytes, 0, kFallbackL1DBytes};
#if defined(__linux__)
    #ifdef _SC_LEVEL2_CACHE_SIZE
        const auto pos = [](long v, std::size_t fb) { return v > 0 ? std::size_t(v) : fb; };
        d.l2 = pos(::sysconf(_SC_LEVEL2_CACHE_SIZE), d.l2);
        d.l3 = pos(::sysconf(_SC_LEVEL3_CACHE_SIZE), d.l3);
        d.l1d = pos(::sysconf(_SC_LEVEL1_DCACHE_SIZE), d.l1d);
        d.l2_ways = pos(::sysconf(_SC_LEVEL2_CACHE_ASSOC), d.l2_ways);
    #endif
        // shortcut: musl has no cache sysconf names, so its sizes stay at the fallbacks. Read
        // /sys/devices/system/cpu/cpu0/cache/index*/size when musl needs the host sizes.
        for_each_sysfs_cpu(
            "/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list",
            [&d](unsigned cpu) { d.l3_phys_cores += is_first_thread_of_core(cpu) ? 1u : 0u; });
#elif defined(__APPLE__)
        // A dedicated key falling back to the aggregate `hw.cachesize` (descending from L1)
        // is the x86-Darwin probe; on Apple silicon neither `hw.l3cachesize` nor the
        // aggregate's L3 slot reports the SLC, so `l3` reads 0 and `e2_len_cap_of` takes its
        // conservative cap rather than the 45 MiB x86 default.
        const auto rd = [](const char* key, int idx, std::size_t fb) {
            std::uint64_t v = 0;
            std::size_t n = sizeof(v);
            if (::sysctlbyname(key, &v, &n, nullptr, 0) == 0 && v)
                return std::size_t(v);
            std::uint64_t cs[8] = {};
            n = sizeof(cs);
            return (::sysctlbyname("hw.cachesize", cs, &n, nullptr, 0) == 0 && idx >= 0 &&
                    idx < 8 && cs[idx])
                       ? std::size_t(cs[idx])
                       : fb;
        };
        d.l2 = rd("hw.l2cachesize", 2, d.l2);
        d.l3 = rd("hw.l3cachesize", 3, 0); // no SLC off-die count: absent means 0
        d.l1d = rd("hw.l1dcachesize", 1, d.l1d);
    #if defined(__aarch64__)
        const auto rdsize = [](const char* key) {
            std::uint64_t v = 0;
            std::size_t n = sizeof(v);
            return (::sysctlbyname(key, &v, &n, nullptr, 0) == 0) ? std::size_t(v) : std::size_t{0};
        };
        d.l3_phys_cores = rdsize("hw.physicalcpu");
    #endif
#endif
        return d;
    }();
    return c;
}

#if ADM_THREADS

std::size_t allowed_physical_cores() {
    static const std::size_t n = count_allowed_cores();
    return n;
}

const std::vector<pool_topo_row>& topology_rows() {
    static const std::vector<pool_topo_row> rows = [] {
        std::vector<pool_topo_row> out;
    #if defined(__linux__)
        cpu_set_t aff;
        if (sched_getaffinity(0, sizeof(aff), &aff) == 0) {
            for (std::size_t cpu = 0; cpu < static_cast<std::size_t>(CPU_SETSIZE); ++cpu) {
                if (!CPU_ISSET(cpu, &aff))
                    continue;
                const std::string dir =
                    "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
                long long core = -1;
                if (!(std::ifstream(dir + "core_id") >> core))
                    continue;
                long long pkg = 0;
                std::ifstream(dir + "physical_package_id") >> pkg;
                long long l3 = -1;
                std::ifstream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                              "/cache/index3/id") >>
                    l3;
                out.push_back({cpu, pkg, core, l3});
            }
        }
        std::ifstream online("/sys/devices/system/node/online");
        (void)cpulist_visit(online, [&](long long k) {
            std::ifstream f("/sys/devices/system/node/node" + std::to_string(k) + "/cpulist");
            (void)cpulist_visit(f, [&](long long cpu) {
                for (pool_topo_row& r : out)
                    if (static_cast<long long>(r.cpu) == cpu)
                        r.node = k;
            });
        });
    #endif
        return out;
    }();
    return rows;
}

std::size_t cores_per_socket() {
    #if defined(__linux__)
    static const std::size_t c0 = [] {
        long long pkgs[64]{};
        std::size_t np = 0;
        for (const pool_topo_row& r : topology_rows()) {
            bool seen = false;
            for (std::size_t k = 0; k < np; ++k)
                seen |= pkgs[k] == r.socket;
            if (!seen && np < 64)
                pkgs[np++] = r.socket;
        }
        return np > 0 ? std::max<std::size_t>(1, allowed_physical_cores() / np)
                      : allowed_physical_cores();
    }();
    return c0;
    #else
    return allowed_physical_cores();
    #endif
}

std::size_t host_cores_per_socket() {
    static const std::size_t c0 = [] {
        const std::string t = "/sys/devices/system/cpu/cpu0/topology/";
        std::ifstream pkg_f(t + "package_cpus_list"), smt_f(t + "thread_siblings_list");
        const std::size_t pkg = cpulist_count(pkg_f), smt = cpulist_count(smt_f);
        return pkg != 0 && smt != 0 ? pkg / smt : cores_per_socket();
    }();
    return c0;
}

const std::vector<std::size_t>& pool_pin_cpus() {
    static const std::vector<std::size_t> pins = pool_pin_list(topology_rows());
    return pins;
}

#endif

} // namespace admiral::detail
