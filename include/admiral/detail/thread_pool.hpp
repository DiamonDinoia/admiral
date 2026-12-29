#pragma once

#include <admiral/detail/config.hpp>

#include "cache.hpp"
#include "cxx_compat.hpp"
#include "math.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>
#include <utility>

#if ADM_THREADS
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <istream>
#include <mutex>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif
#endif

namespace admiral::detail {
template<typename F>
inline constexpr bool is_chunk_body_v =
    std::is_invocable_v<F&, std::size_t, std::size_t, std::size_t>;
}

namespace admiral {
namespace detail {

// Elements. measured: Rome, Icelake, Genoa, 2026-09.
inline constexpr std::size_t kThreadMinElems = std::size_t{1} << 15;
// The largest rank-2 c2c transform whose pool, when wider than a NUMA node, takes the nearest
// nodes. A larger one takes the nodes of every allowed cpu, still with the L3 map.
// Bytes. measured: EPYC 7742, 32 threads, data in the node of the caller, 2026-12. Time with the
// nearest nodes over the time with every node: 2-D c2c of 384 MiB and 512 MiB 1.25-1.35. Over the
// time with no L3 map: 2-D c2c of 256 MiB 0.79-0.85, 3-D c2c of 512 MiB 0.62, r2c 2-D of 512 MiB
// 0.95-0.96. EPYC 9474F with no L3 map: c2c of 8192^2 with 64 and 96 threads 1.77-1.81.
inline constexpr std::size_t kNearNodes2dMaxBytes = std::size_t{1} << 28;

[[nodiscard]] inline std::size_t sat_elems(std::size_t a, std::size_t b) noexcept {
    return b != 0 && a > std::numeric_limits<std::size_t>::max() / b
               ? std::numeric_limits<std::size_t>::max()
               : a * b;
}

// How a plan prices its pool. cold: the plan has no pool and can run one time only, so the price
// of the pool has its start, its cold first dispatch and its join. warm: the plan runs again, so
// the pool is free. by_effort: cold under effort::fast, for an owner that does not follow the
// state of its pool.
enum class pool_price { by_effort, cold, warm };

// effort::fast builds the plan, and so its pool, for each transform. A transform whose bytes
// fits_l2_half keeps in and out in the caller's L2 when serial, so a per-call pool, which starts
// its workers and moves the data to cold cores, does not pay.
// Bytes. measured: SPR, 2026-12-08.
[[nodiscard]] inline bool per_call_pool_pays(std::size_t bytes) {
    return !fits_l2_half(bytes);
}

// The price of each worker in the width of a pool that lives for one 1-D large transform, on top
// of the warm law. Such a pool costs 20 to 25 us more for each worker in one transform, but the
// warm law omits the cold streaming of that transform, which falls faster with nt. A price from 6
// to 15 us keeps the width of each threaded cell within 1.08 of the best forced width on three
// hosts. With no price the Xeon takes 32 workers, at up to 1.78 of the best.
// Cycles, 10 us. measured: Xeon 8362, EPYC 7742, EPYC 9474F, full node, 2026-12-13.
inline constexpr double kPerCallWorkerCyc = 27e3;

#if ADM_THREADS

[[nodiscard]] inline std::size_t allowed_physical_cores() {
#if defined(__linux__)
    cpu_set_t aff;
    if (sched_getaffinity(0, sizeof(aff), &aff) == 0) {
        cpu_set_t cores;
        CPU_ZERO(&cores);
        for (std::size_t cpu = 0; cpu < static_cast<std::size_t>(CPU_SETSIZE); ++cpu) {
            if (!CPU_ISSET(cpu, &aff)) continue;
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                            "/topology/thread_siblings_list");
            long long first = -1;
            if (!(f >> first) || first < 0 || first >= CPU_SETSIZE)
                first = static_cast<long long>(cpu);
            CPU_SET(static_cast<std::size_t>(first), &cores);
        }
        if (const int n = CPU_COUNT(&cores); n > 0) return static_cast<std::size_t>(n);
    }
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    return hc == 0 ? 1 : hc;
}

[[nodiscard]] inline std::size_t resolve_nthreads(std::size_t n) {
    if (n != 0) return n;
    static const std::size_t auto_n = allowed_physical_cores();
    return auto_n;
}

// Calls f(id) for each id of a sysfs list ("0-2,5" visits 0, 1, 2 and 5). False when the list
// does not read.
template<typename F>
bool cpulist_visit(std::istream& in, F&& f) {
    long long a = 0, b = 0;
    char sep = 0;
    bool any = false;
    while (in >> a) {
        b = a;
        if (in.peek() == '-' && !(in >> sep >> b)) return false;
        if (a < 0 || b < a) return false;
        for (long long i = a; i <= b; ++i) f(i);
        any = true;
        if (in.peek() != ',') break;
        in >> sep;
    }
    return any;
}

// The cpus of a sysfs cpu list ("0-47,96-143" holds 96). 0 when the list does not read.
[[nodiscard]] inline std::size_t cpulist_count(std::istream& in) {
    std::size_t n = 0;
    return cpulist_visit(in, [&](long long) { ++n; }) ? n : 0;
}

// (socket, core) names one physical core; SMT siblings share it. l3 is the id of the L3 of the
// cpu and node its NUMA node, -1 when sysfs does not report it.
struct pool_topo_row {
    std::size_t cpu;
    long long socket;
    long long core;
    long long l3 = -1;
    long long node = -1;
};

// One row per allowed cpu, core_id missing => that cpu drops out (untrustworthy row, never
// guessed). cores_per_socket() and options::pin_threads both key off this, so the tree walks
// /sys/.../topology exactly once.
[[nodiscard]] inline const std::vector<pool_topo_row>& topology_rows() {
    static const std::vector<pool_topo_row> rows = [] {
        std::vector<pool_topo_row> out;
#if defined(__linux__)
        cpu_set_t aff;
        if (sched_getaffinity(0, sizeof(aff), &aff) == 0) {
            for (std::size_t cpu = 0; cpu < static_cast<std::size_t>(CPU_SETSIZE); ++cpu) {
                if (!CPU_ISSET(cpu, &aff)) continue;
                const std::string dir =
                    "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
                long long core = -1;
                if (!(std::ifstream(dir + "core_id") >> core)) continue;
                long long pkg = 0;
                std::ifstream(dir + "physical_package_id") >> pkg;
                long long l3 = -1;
                std::ifstream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                              "/cache/index3/id") >> l3;
                out.push_back({cpu, pkg, core, l3});
            }
        }
        std::ifstream online("/sys/devices/system/node/online");
        (void)cpulist_visit(online, [&](long long k) {
            std::ifstream f("/sys/devices/system/node/node" + std::to_string(k) + "/cpulist");
            (void)cpulist_visit(f, [&](long long cpu) {
                for (pool_topo_row& r : out)
                    if (static_cast<long long>(r.cpu) == cpu) r.node = k;
            });
        });
#endif
        return out;
    }();
    return rows;
}

[[nodiscard]] inline std::size_t cores_per_socket() {
#if defined(__linux__)
    static const std::size_t c0 = [] {
        long long pkgs[64]{};
        std::size_t np = 0;
        for (const pool_topo_row& r : topology_rows()) {
            bool seen = false;
            for (std::size_t k = 0; k < np; ++k) seen |= pkgs[k] == r.socket;
            if (!seen && np < 64) pkgs[np++] = r.socket;
        }
        return np > 0 ? std::max<std::size_t>(1, allowed_physical_cores() / np)
                      : allowed_physical_cores();
    }();
    return c0;
#else
    return allowed_physical_cores();
#endif
}

// Physical cores per socket of the host: the package of cpu 0 over its SMT siblings, whatever
// the affinity mask. A mask keeps the host, and so its row of the wake table.
[[nodiscard]] inline std::size_t host_cores_per_socket() {
    const std::string t = "/sys/devices/system/cpu/cpu0/topology/";
    std::ifstream pkg_f(t + "package_cpus_list"), smt_f(t + "thread_siblings_list");
    const std::size_t pkg = cpulist_count(pkg_f), smt = cpulist_count(smt_f);
    return pkg != 0 && smt != 0 ? pkg / smt : cores_per_socket();
}

// One pin per physical core: the lowest cpu of each (socket, core) pair (siblings collapse),
// ordered socket-major then cpu-ascending.
[[nodiscard]] inline std::vector<std::size_t> pool_pin_list(span<const pool_topo_row> rows) {
    std::vector<pool_topo_row> cores;
    for (const pool_topo_row& r : rows) {
        auto it = std::find_if(cores.begin(), cores.end(), [&](const pool_topo_row& c) {
            return c.socket == r.socket && c.core == r.core;
        });
        if (it == cores.end())
            cores.push_back(r);
        else if (r.cpu < it->cpu)
            it->cpu = r.cpu;
    }
    std::sort(cores.begin(), cores.end(), [](const pool_topo_row& a, const pool_topo_row& b) {
        return a.socket != b.socket ? a.socket < b.socket : a.cpu < b.cpu;
    });
    std::vector<std::size_t> out;
    out.reserve(cores.size());
    for (const pool_topo_row& c : cores) out.push_back(c.cpu);
    return out;
}

// Empty on an unreadable topology or off Linux.
[[nodiscard]] inline const std::vector<std::size_t>& pool_pin_cpus() {
    static const std::vector<std::size_t> pins = pool_pin_list(topology_rows());
    return pins;
}

// The allowed rows that share the `key` of cpu `me` (its L3 or its NUMA node): cores counts their
// physical cores, cpus holds `me` and the first row cpu of each other core. cores is 0 when the
// key of `me` is unknown, when the domain holds every allowed cpu (nothing to confine), or when it
// spans two sockets (a node of the whole machine): core_id names a core only within its socket.
struct cpu_domain {
#if defined(__linux__)
    cpu_set_t cpus;
#endif
    std::size_t cores = 0;
};

[[nodiscard]] inline cpu_domain domain_of([[maybe_unused]] span<const pool_topo_row> rows,
                                          [[maybe_unused]] long long me,
                                          [[maybe_unused]] long long pool_topo_row::*key) {
    cpu_domain d;
#if defined(__linux__)
    CPU_ZERO(&d.cpus);
    long long id = -1, my_core = -1, my_socket = -1;
    for (const pool_topo_row& r : rows)
        if (static_cast<long long>(r.cpu) == me)
            id = r.*key, my_core = r.core, my_socket = r.socket;
    if (id < 0) return d;
    cpu_set_t cores;
    CPU_ZERO(&cores);
    std::size_t in = 0;
    for (const pool_topo_row& r : rows) {
        if (r.*key != id) continue;
        if (r.socket != my_socket) return cpu_domain{};
        ++in;
        if (r.core < 0 || r.core >= CPU_SETSIZE ||
            CPU_ISSET(static_cast<std::size_t>(r.core), &cores))
            continue;
        CPU_SET(static_cast<std::size_t>(r.core), &cores);
        const std::size_t cpu = r.core == my_core ? static_cast<std::size_t>(me) : r.cpu;
        if (cpu < CPU_SETSIZE) CPU_SET(cpu, &d.cpus);
    }
    if (in < rows.size()) d.cores = static_cast<std::size_t>(CPU_COUNT(&cores));
#endif
    return d;
}

[[nodiscard]] inline cpu_domain caller_domain([[maybe_unused]] long long pool_topo_row::*key) {
#if defined(__linux__)
    return domain_of(topology_rows(), sched_getcpu(), key);
#else
    return {};
#endif
}

// The NUMA distance from node `from` to each online node, indexed by node id (sysfs); empty when
// unknown.
[[nodiscard]] inline std::vector<int> node_distances([[maybe_unused]] long long from) {
    std::vector<int> d;
#if defined(__linux__)
    std::vector<long long> ids;
    std::ifstream online("/sys/devices/system/node/online");
    (void)cpulist_visit(online, [&](long long k) { ids.push_back(k); });
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(from) + "/distance");
    for (const long long id : ids) {
        int x = 0;
        if (id < 0 || !(f >> x))
            return {};
        const auto i = static_cast<std::size_t>(id);
        if (i >= d.size())
            d.resize(i + 1, -1);
        d[i] = x;
    }
#endif
    return d;
}

// The nearest NUMA nodes to cpu `me` that hold n cores, by `dist` (from the node of me), then by
// id: cores counts their physical cores, cpus holds `me` and the first row cpu of each other core.
// cores is 0 when a node or its distance is unknown, or when the rows hold fewer than n cores.
// A pool wider than one node, left to the kernel, takes cpus over the whole host while the data of
// the caller sits in its node. Ratio to the time of the nearest nodes. measured: Rome (8 nodes),
// Icelake (2 nodes), 2026-12-13: 1.31 at f64 4096^2 with 32 workers, 1.11 at 2048^2 with 64.
[[nodiscard]] inline cpu_domain nearest_nodes([[maybe_unused]] span<const pool_topo_row> rows,
                                              [[maybe_unused]] long long me,
                                              [[maybe_unused]] std::size_t n,
                                              [[maybe_unused]] const std::vector<int>& dist) {
    cpu_domain d;
#if defined(__linux__)
    CPU_ZERO(&d.cpus);
    const pool_topo_row* mine = nullptr;
    std::vector<long long> nodes;
    for (const pool_topo_row& r : rows) {
        if (r.node < 0 || static_cast<std::size_t>(r.node) >= dist.size() ||
            dist[static_cast<std::size_t>(r.node)] < 0)
            return cpu_domain{};
        if (static_cast<long long>(r.cpu) == me)
            mine = &r;
        if (std::find(nodes.begin(), nodes.end(), r.node) == nodes.end())
            nodes.push_back(r.node);
    }
    if (mine == nullptr)
        return d;
    std::sort(nodes.begin(), nodes.end(), [&](long long a, long long b) {
        const auto key = [&](long long k) {
            return std::make_pair(k != mine->node, dist[static_cast<std::size_t>(k)]);
        };
        return key(a) != key(b) ? key(a) < key(b) : a < b;
    });
    std::vector<std::pair<long long, long long>> taken; // (socket, core)
    for (const long long k : nodes) {
        if (taken.size() >= n)
            break;
        for (const pool_topo_row& r : rows) {
            if (r.node != k)
                continue;
            const auto core = std::make_pair(r.socket, r.core);
            if (r.core < 0 || std::find(taken.begin(), taken.end(), core) != taken.end())
                continue;
            taken.push_back(core);
            const std::size_t cpu = r.socket == mine->socket && r.core == mine->core
                                        ? static_cast<std::size_t>(me)
                                        : r.cpu;
            if (cpu < CPU_SETSIZE)
                CPU_SET(cpu, &d.cpus);
        }
    }
    if (taken.size() >= n)
        d.cores = taken.size();
#endif
    return d;
}

[[nodiscard]] inline cpu_domain caller_nodes([[maybe_unused]] std::size_t n) {
#if defined(__linux__)
    const long long me = sched_getcpu();
    for (const pool_topo_row& r : topology_rows())
        if (static_cast<long long>(r.cpu) == me && r.node >= 0)
            return nearest_nodes(topology_rows(), me, n, node_distances(r.node));
#endif
    return {};
}

#if defined(__linux__)
// The cpus of the L3 of each worker (pool tids 0 to nthreads-2) of a pool confined to `dom` (a
// node, or the nearest nodes): each L3 of dom takes a contiguous range of chunks, in proportion to
// its cores, and the L3 of `me` the last range, as the caller runs chunk nthreads-1. The kernel
// starts the workers round-robin over the L3s, so chunk k and chunk k+1 share no L3, and a
// spinning worker does not move: 1.28x the time of this map at 2^20 on Rome, 1.50x at 2048^2 on
// Genoa (measured 2026-12-13). Empty when dom holds one L3, or when an L3 or `me` is unknown.
[[nodiscard]] inline std::vector<cpu_set_t> pool_worker_l3s(span<const pool_topo_row> rows,
                                                            const cpu_domain& dom, long long me,
                                                            std::size_t nthreads) {
    std::vector<long long> ids;
    long long mine = -1;
    for (const pool_topo_row& r : rows) {
        if (r.cpu >= CPU_SETSIZE || !CPU_ISSET(r.cpu, &dom.cpus))
            continue;
        if (r.l3 < 0)
            return {};
        if (static_cast<long long>(r.cpu) == me)
            mine = r.l3;
        if (std::find(ids.begin(), ids.end(), r.l3) == ids.end())
            ids.push_back(r.l3);
    }
    if (ids.size() < 2 || mine < 0)
        return {};
    std::sort(ids.begin(), ids.end());
    const auto last = std::find(ids.begin(), ids.end(), mine);
    std::rotate(last, last + 1, ids.end());
    std::vector<cpu_set_t> sets(ids.size());
    std::vector<std::size_t> cores(ids.size(), 0);
    for (cpu_set_t& s : sets)
        CPU_ZERO(&s);
    std::size_t total = 0;
    for (const pool_topo_row& r : rows) {
        if (r.cpu >= CPU_SETSIZE || !CPU_ISSET(r.cpu, &dom.cpus))
            continue;
        const auto g =
            static_cast<std::size_t>(std::find(ids.begin(), ids.end(), r.l3) - ids.begin());
        CPU_SET(r.cpu, &sets[g]);
        ++cores[g];
        ++total;
    }
    // L3 g holds the chunks k with nthreads * C(g) / total <= k < nthreads * C(g+1) / total, where
    // C(g) counts the cores of the L3s before g: at most its own cores while nthreads <= total.
    std::vector<cpu_set_t> out;
    out.reserve(nthreads - 1);
    std::size_t g = 0, cum = cores[0];
    for (std::size_t k = 0; k + 1 < nthreads; ++k) {
        while (k >= nthreads * cum / total)
            cum += cores[++g];
        out.push_back(sets[g]);
    }
    return out;
}

// The cpu where each worker of pool_worker_l3s starts: the lowest cpu of its L3 set (the domain
// holds one cpu per core) that neither the caller `me` nor an earlier worker takes; -1 when none is
// left. A running thread that takes the mask of an L3 moves to a cpu that the kernel picks, and
// two workers of one L3 then share a cpu for the life of a per-call pool: 785 yields per call and
// 1.82x the time at 2^20 f64 on Genoa (measured 2026-12-13). A worker starts on its cpu, then takes
// its L3.
[[nodiscard]] inline std::vector<long long> pool_worker_starts(span<const pool_topo_row> rows,
                                                               const std::vector<cpu_set_t>& l3s,
                                                               long long me) {
    cpu_set_t taken;
    CPU_ZERO(&taken);
    if (me >= 0 && me < CPU_SETSIZE)
        CPU_SET(static_cast<std::size_t>(me), &taken);
    std::vector<long long> out;
    out.reserve(l3s.size());
    for (const cpu_set_t& s : l3s) {
        long long pick = -1;
        for (const pool_topo_row& r : rows) {
            if (r.cpu >= CPU_SETSIZE || !CPU_ISSET(r.cpu, &s) || CPU_ISSET(r.cpu, &taken))
                continue;
            CPU_SET(r.cpu, &taken);
            pick = static_cast<long long>(r.cpu);
            break;
        }
        out.push_back(pick);
    }
    return out;
}
#endif

// A new thread copies the mask of its creator, and the kernel searches that whole mask for an
// idle cpu at each start. A pool of 2 to 4 threads costs more per worker under 96 and 128 cpus
// than under one L3 (EPYC 9474F, 7742). So the caller takes the mask of `dom`
// while it starts the workers, then takes its own mask back. `dom` holds the cpu of the caller:
// the caller does not move. Fail-soft: a rejected mask starts the workers under the caller mask.
class spawn_mask {
public:
    explicit spawn_mask([[maybe_unused]] const cpu_domain& dom) noexcept {
#if defined(__linux__)
        set_ = dom.cores != 0 && sched_getaffinity(0, sizeof saved_, &saved_) == 0 &&
               sched_setaffinity(0, sizeof dom.cpus, &dom.cpus) == 0;
#endif
    }
    ~spawn_mask() {
#if defined(__linux__)
        if (set_) (void)sched_setaffinity(0, sizeof saved_, &saved_);
#endif
    }
    spawn_mask(const spawn_mask&) = delete;
    spawn_mask& operator=(const spawn_mask&) = delete;

private:
#if defined(__linux__)
    cpu_set_t saved_;
    bool set_ = false;
#endif
};

// Fail-soft: a short mask or a rejected sched_setaffinity leaves the worker unpinned, with one
// stderr note per process.
inline void pool_pin_worker([[maybe_unused]] std::size_t tid,
                            [[maybe_unused]] std::size_t nthreads) noexcept {
#if defined(__linux__)
    static std::atomic<bool> noted{false};
    const std::vector<std::size_t>& pins = pool_pin_cpus();
    // Only nthreads-1 workers are ever spawned (the caller runs the last chunk unmoved), so
    // tid never exceeds nthreads-2 and the mask only needs to cover nthreads-1 cores.
    if (pins.size() < nthreads - 1) {
        if (!noted.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "admiral: thread pinning disabled, mask holds %zu cores for "
                                 "nthreads=%zu\n", pins.size(), nthreads);
        return;
    }
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(pins[tid], &one);
    if (sched_setaffinity(0, sizeof one, &one) != 0 &&
        !noted.exchange(true, std::memory_order_relaxed))
        std::fputs("admiral: thread pinning disabled, sched_setaffinity failed\n", stderr);
#endif
}

// Cycles. measured: SPR, 2026-12-12.
inline constexpr double kPocketOnsetCyc = 81e3;
// Cycles. measured: SPR, 2026-12-12.
inline constexpr double kPocketTierCyc = 270e3;

struct wake_family_row {
    std::size_t P;
    std::size_t C0;
    std::size_t knee[3][2];
    std::size_t gateMB[3];
    // Cores. measured: the best forced width of a per-call c2c f64 of 2^20 points (16 MiB) on the
    // three hosts, 2026-12-12. These cores saturate the memory of one NUMA node.
    std::size_t mem_cores;
    double dhat[12][6];
};

[[nodiscard]] inline const wake_family_row& wake_family_for(std::size_t P, std::size_t C0) {
    // Cycles. measured: ns times 2.70, the clock of SPR in cycles per ns, 2026-12-12. The Xeon 8362
    // and EPYC 9474F rows, gaps 0 to 1 ms: the mean cost of an empty dispatch of the pool that
    // spins kSpinTime, 2026-12-13. The EPYC 7742 row and each 10 ms gap (the cold price of a
    // per-call pool): the wake law of a pool that sleeps. A width above the cpus of the host takes
    // the widest measured row.
    static constexpr wake_family_row rows[3] = {
        {64, 32, {{32, 32}, {32, 64}, {32, 64}}, {48, 48, 48}, 16, {
            {1321.33, 1019.00, 1062.67, 992.67, 1373.67, 192150.63},
            {1999.33, 1676.33, 1599.33, 1513.00, 4474.33, 255419.73},
            {2564.00, 2182.67, 2036.33, 1960.33, 8744.33, 284208.21},
            {3025.33, 2700.00, 2487.33, 2402.00, 16542.00, 329645.16},
            {4076.67, 3893.33, 3514.00, 3381.00, 33743.33, 365739.57},
            {5197.67, 4971.33, 4537.33, 4270.33, 82629.67, 395457.39},
            {7482.00, 7187.00, 6551.33, 6049.33, 559307.33, 468439.74},
            {11992.67, 10138.33, 11498.00, 9534.00, 872483.33, 537654.24},
            {136565.67, 145033.33, 126355.33, 175562.00, 1025838.67, 865375.92},
            {47013.67, 41242.00, 42665.00, 42885.33, 1188313.00, 1177218.9},
            {47013.67, 41242.00, 42665.00, 42885.33, 1188313.00, 1177218.9},
            {47013.67, 41242.00, 42665.00, 42885.33, 1188313.00, 1177218.9},
        }},
        {128, 64, {{16, 32}, {16, 32}, {16, 32}}, {64, 256, 256}, 8, {
            {2282.85, 2306.61, 12582.81, 15081.39, 33123.33, 80738.37},
            {3298.86, 3240.54, 16192.17, 19559.88, 41257.62, 88561.08},
            {3433.32, 3272.94, 17534.07, 22142.97, 51622.11, 93749.67},
            {3441.42, 3495.96, 18800.37, 23746.77, 55767.69, 307054.53},
            {3648.24, 3568.59, 24518.16, 31071.87, 56316.87, 593572.32},
            {3513.51, 3641.22, 27474.12, 37399.59, 62683.2, 1204394.67},
            {21535.47, 5717.79, 43158.69, 58655.34, 87687.09, 1231994.07},
            {81750.06, 5840.64, 58649.94, 74866.41, 99042.48, 1284114.33},
            {129207.69, 8326.53, 80690.85, 112457.16, 150046.56, 1462684.23},
            {216644.49, 9060.93, 130487.49, 148340.97, 173298.69, 1493514.99},
            {120714.57, 362452.86, 446030.55, 573232.41, 564923.7, 1758674.7},
            {754779.6, 786839.94, 783603.18, 776538.9, 786370.68, 2187392.04},
        }},
        {96, 48, {{32, 32}, {32, 64}, {32, 64}}, {512, 512, 512}, 16, {
            {1652.67, 1988.67, 1754.67, 2016.67, 2900.33, 57511.08},
            {4537.33, 3087.00, 2749.67, 3244.00, 11513.00, 64745.46},
            {4408.00, 3219.67, 2672.67, 3290.33, 16035.67, 71275.14},
            {6053.00, 5607.67, 5356.00, 5320.67, 33498.00, 77152.23},
            {7035.33, 6247.67, 6092.33, 5835.33, 46739.00, 85475.25},
            {9030.00, 7276.00, 6788.00, 6932.00, 61787.67, 96100.83},
            {7294.33, 5760.33, 5690.00, 5466.33, 67851.67, 110439.45},
            {9851.00, 8032.33, 7735.00, 8036.33, 95954.33, 129229.02},
            {12508.67, 9820.00, 10208.67, 11426.33, 135652.00, 179013.78},
            {185942.33, 157799.33, 152623.67, 172192.33, 391969.00, 370954.89},
            {332923.67, 302630.33, 309566.33, 322129.67, 639162.00, 719099.1},
            {332923.67, 302630.33, 309566.33, 322129.67, 639162.00, 719099.1},
        }},
    };
    // A row holds the wake times of one host: P threads, C0 cores per socket. An affinity mask
    // keeps the host and its wake times: C0 of the host and P of the row or less take the row.
    for (const wake_family_row& r : rows)
        if (r.C0 == C0 && P <= r.P) return r;
    // Another host takes the row whose thread counts cost least on the other two hosts.
    // Row. derived: from the three tables.
    return rows[2];
}

[[nodiscard]] inline double dhat_cyc(const wake_family_row& fam, std::size_t nt, double gap_cyc) {
    static constexpr std::size_t nts[12] = {2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128};
    static constexpr double gaps[6] = {0.0, 81e3, 270e3, 810e3, 2.7e6, 27e6};
    if (nt <= 1) return 0.0;
    if (nt > nts[11]) nt = nts[11];
    gap_cyc = std::min(std::max(gap_cyc, 0.0), gaps[5]);
    std::size_t row_i = 0;
    while (row_i < 11 && nts[row_i] < nt) ++row_i;
    if (nts[row_i] != nt && row_i > 0) --row_i;
    const double* row = fam.dhat[row_i];
    for (std::size_t i = 0; i + 1 < 6; ++i) {
        if (gap_cyc <= gaps[i + 1]) {
            const double t = (gap_cyc - gaps[i]) / (gaps[i + 1] - gaps[i]);
            return std::max((1.0 - t) * row[i] + t * row[i + 1], 0.0);
        }
    }
    return std::max(row[5], 0.0);
}

// The destructor of a pool of nt threads stops and joins nt - 1 workers. Fitted constants, in the
// cycles of the wake table: 14.7 us for the first worker and 2.65 us for each more, the least-
// squares line of the medians 13, 21, 32 and 51 us at nt = 2, 4, 8 and 16. measured: SPR,
// 2026-12-12.
[[nodiscard]] constexpr double pool_join_cyc(std::size_t nt) {
    return nt <= 1 ? 0.0 : 39.7e3 + 7.15e3 * static_cast<double>(nt - 2);
}

// Bytes of less than the L3 sit in the L3 of the caller that wrote them: the second pass of an
// n-D transform runs in place on the output of the first. More bytes sit in the memory of the
// NUMA node of the caller, which touched them first. A worker outside that L3, or that node, gets
// them through the fabric, so a per-call pool takes at most the cores of that domain, where
// thread_pool starts its workers.
[[nodiscard]] inline std::size_t per_call_pool_cap(std::size_t bytes, std::size_t P) {
    const std::size_t c =
        caller_domain(bytes < cpu_cache().l3 ? &pool_topo_row::l3 : &pool_topo_row::node).cores;
    return c != 0 ? std::min(P, c) : P;
}

// bytes: one buffer of a per-call 1-D large route. The route streams the buffer through its
// workspace, so the L3 does not keep it for the next pass: the L3 domain of the caller holds
// it only while each core of that domain holds its slice in its L2. A larger buffer streams from
// memory, and more cores add bandwidth up to the cores that saturate the memory of the NUMA node
// of the caller (wake_family_row::mem_cores).
[[nodiscard]] inline std::size_t large_route_pool_cap(std::size_t bytes, std::size_t P) {
    const std::size_t l3 = caller_domain(&pool_topo_row::l3).cores;
    if (l3 != 0 && bytes < l3 * cpu_cache().l2)
        return std::min(P, l3);
    const std::size_t node = caller_domain(&pool_topo_row::node).cores;
    const std::size_t mem = wake_family_for(resolve_nthreads(0), host_cores_per_socket()).mem_cores;
    return std::min({P, node != 0 ? node : P, mem});
}

// priced_bytes: 0 for a reused pool, else the bytes of a transform under effort::fast. Its pool
// threads only when per_call_pool_pays, takes at most per_call_pool_cap workers, and starts its
// nt - 1 workers one after another, each on an idle core: each start costs one cold wake of one
// worker, the nt = 2 row of the wake table at its longest gap. Its first dispatch follows the
// plan build on new workers (stacks not yet faulted in, no data in their L2), so it costs the
// cold dispatch of nt workers, row nt at the longest gap, in place of a warm one. Its end joins
// the workers: pool_join_cyc.
// serial_cyc: the time of the route that runs without threads, if not work_cyc.
// worker_cyc: a price for each worker on top of the law (kPerCallWorkerCyc).
// first_items: 0, or the work items of the first of two passes of about equal work, if they can
// be fewer than the workers. A worker without an item has no work in that pass.
[[nodiscard]] inline std::size_t resolve_nthreads(std::size_t n, std::size_t total,
                                                  std::size_t dispatch_k, double work_cyc,
                                                  unsigned cls, std::size_t priced_bytes,
                                                  double serial_cyc = 0.0, double worker_cyc = 0.0,
                                                  std::size_t first_items = 0) {
    if (n != 0) return n;
    if (total < kThreadMinElems || dispatch_k == 0)
        return 1;
    if (priced_bytes != 0 && !per_call_pool_pays(priced_bytes)) return 1;
    static const std::size_t P = resolve_nthreads(0);
    static const std::size_t C0 = cores_per_socket();
    static const wake_family_row& fam = wake_family_for(P, host_cores_per_socket());
    const std::size_t Pmax = priced_bytes != 0 ? per_call_pool_cap(priced_bytes, P) : P;
    // dhat_cyc clamps the gap to the longest gap of the table. The value is finite:
    // -ffinite-math-only makes an infinity undefined.
    constexpr double cold_gap = std::numeric_limits<double>::max();
    const double spawn_cyc = priced_bytes != 0 ? dhat_cyc(fam, 2, cold_gap) : 0.0;
    const std::size_t cls_i = std::min(cls, 2u);
    const bool deep = static_cast<double>(total) * 16.0 >
                      static_cast<double>(fam.gateMB[cls_i]) * 1e6;
    const std::size_t knee = fam.knee[cls_i][deep];
    std::size_t best = 1;
    double best_t = serial_cyc != 0.0 ? serial_cyc : work_cyc;
    for (std::size_t nt = 2; nt <= Pmax; nt <<= 1) {
        const std::size_t busy = std::min(nt, knee);
        const std::size_t first_busy = first_items != 0 ? std::min(busy, first_items) : busy;
        const double work = 0.5 * (work_cyc / static_cast<double>(first_busy) +
                                   work_cyc / static_cast<double>(busy));
        const double gh = work / static_cast<double>(dispatch_k);
        const bool pocket = gh < kPocketOnsetCyc && nt >= C0 / 2;
        double gap = pocket ? std::max(gh, kPocketTierCyc) : gh;
        double dh = dhat_cyc(fam, nt, gap);
        for (int i = 0; i < 2; ++i) {
            const double t = work + static_cast<double>(dispatch_k) * dh;
            gap = t / static_cast<double>(dispatch_k);
            if (pocket) gap = std::max(gap, kPocketTierCyc);
            dh = dhat_cyc(fam, nt, gap);
        }
        const double first_cyc = priced_bytes != 0 ? dhat_cyc(fam, nt, cold_gap) : dh;
        const double join_cyc = priced_bytes != 0 ? pool_join_cyc(nt) : 0.0;
        if (const double t = work + static_cast<double>(dispatch_k - 1) * dh + first_cyc +
                             static_cast<double>(nt - 1) * (spawn_cyc + worker_cyc) + join_cyc;
            t < best_t) {
            best_t = t;
            best = nt;
        }
    }
    return best;
}

// An idle worker spins this long for the next dispatch, then sleeps on the condition variable. A
// sleeping worker can take hundreds of microseconds to wake, and the caller waits for it. The
// workers that are done keep spinning through that wait: if they slept too, the next dispatch
// would wait for them, and the one after for the workers that slept during it. The budget is a
// time, not a count of pauses: one pause takes 10 to 20 ns from host to host. measured: Genoa,
// 2026-12-13. 40 us loses 9% to 10% at 2^18 to 2^20 (f64).
inline constexpr std::chrono::microseconds kSpinTime{1000};
// The budget when the pool workers awake in the process are as many as the cpus of a pool or more
// (other busy plans, a width above the cpus). There a spinner takes the cpu of a thread with work,
// and a crowded pool does not yield: with yields, 15 to 19 of 140 reused cells took two modes, 1
// without (measured on 4 and 6 cpus, 2026-12-13).
inline constexpr std::chrono::microseconds kCrowdedSpinTime{40};

// The pool workers awake in the process, over all pools: spinning, or in a chunk. A worker asleep
// on its condition variable takes no cpu and leaves the count, so an idle pool, such as the cold
// form that a staged plan keeps, does not crowd a busy one. Each image that hides this function (a
// shared library, a consumer built with -fvisibility=hidden) has its own copy: a pool counts on
// the copy of the image that built it, also where another image joins it.
[[nodiscard]] inline std::atomic<std::size_t>& awake_pool_workers() noexcept {
    static std::atomic<std::size_t> n{0};
    return n;
}

// The pool that the calling thread dispatched last, for the idle workers of its other pools. A
// caller that runs one plan per axis goes from pool to pool, and the workers of the last pool
// must leave the cpus to the next. `pool` is the address, `crowds` (bit 0) says that this pool
// and the workers awake at its dispatch are as many as its cpus or more. Two callers can share
// a slot: then a worker can sleep before the end of its spin.
struct last_dispatch {
    static constexpr std::uintptr_t crowds = 1;
    alignas(kCacheLine) std::atomic<std::uintptr_t> pool{0};
    [[nodiscard]] static last_dispatch& of_caller() noexcept {
        static last_dispatch slots[64];
        // The hash of libc++ is the address of the thread, whose low bits are the same.
        const std::uint64_t h = std::hash<std::thread::id>{}(std::this_thread::get_id());
        return slots[(h * 0x9E3779B97F4A7C15u) >> 58];
    }
};

// The idle workers of the pools of this thread sleep now, not at the end of their spin.
inline void rest_pools_of_caller() noexcept {
    last_dispatch::of_caller().pool.store(last_dispatch::crowds, std::memory_order_relaxed);
}

class thread_pool {
public:
    // `pin` (options::pin_threads) pins each spawned worker to one physical core. Else a pool
    // that fits in the cores of the L3 of the caller keeps its workers in that L3, where the data
    // of the caller is, and else one that fits in the NUMA node of the caller keeps them in that
    // node, where its memory is, and else, in a host of several nodes, the nearest nodes that
    // hold it (nearest_nodes), unless `near_nodes` is false: then the nodes of every allowed cpu.
    // The calling thread (chunk nt-1) keeps its cpu and its mask. In a domain of several L3s, each
    // worker then takes the L3 of its chunks (pool_worker_l3s), unless the pool is `cold` (it
    // lives for one transform): a move of each worker pays only over many dispatches, and costs
    // fft 2^20 1.42x (f64) and 1.63x (f32) the time per call on Genoa (measured 2026-12-13).
    explicit thread_pool(std::size_t nthreads, bool pin = false, [[maybe_unused]] bool cold = false,
                         bool near_nodes = true)
        : nthreads_(std::max(nthreads, std::size_t{1})), awake_(awake_pool_workers()) {
        cpu_domain dom{};
        if (!pin && nthreads_ >= 2) {
            dom = caller_domain(&pool_topo_row::l3);
            if (nthreads_ > dom.cores) dom = caller_domain(&pool_topo_row::node);
            if (dom.cores != 0 && nthreads_ > dom.cores)
                dom = caller_nodes(near_nodes ? nthreads_ : resolve_nthreads(0));
        }
        if (nthreads_ > dom.cores) dom.cores = 0;
        cpus_ = dom.cores != 0 ? dom.cores : resolve_nthreads(0);
#if defined(__linux__)
        const long long me = sched_getcpu();
        if (dom.cores != 0 && !cold)
            l3s_ = pool_worker_l3s(topology_rows(), dom, me, nthreads_);
        starts_ = pool_worker_starts(topology_rows(), l3s_, me);
#endif
        const spawn_mask narrow(dom);
        try {
            for (std::size_t tid = 0; tid + 1 < nthreads_; ++tid) {
                // Before the worker runs: the worker leaves the count when it sleeps.
                awake_.fetch_add(1, std::memory_order_relaxed);
                workers_.emplace_back([this, tid, pin] {
                    if (pin) pool_pin_worker(tid, nthreads_);
                    enter_l3(tid);
                    worker_loop(tid);
                });
            }
        } catch (...) {
            awake_.fetch_sub(1, std::memory_order_relaxed); // the worker that did not start
            stop_and_join();
            throw;
        }
    }

    ~thread_pool() { stop_and_join(); }

    thread_pool(const thread_pool&) = delete;
    thread_pool& operator=(const thread_pool&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return nthreads_; }

    // The idle workers sleep now, not at the end of their spin. Returns once each worker waits on
    // cv_: a worker counts itself under mtx_, and only its wait releases mtx_ after the count. A
    // dispatch in flight ends first, and its workers then sleep within kSpinTime. The kernel
    // starts a new thread on an idle cpu: a staged plan rests its cold pool before it starts the
    // warm pool, else two warm workers can share one cpu, and the kernel kept them there for
    // 5 ms (measured: Xeon 8362, 1.7x the time per forward).
    void rest() noexcept {
        rest_.store(true, std::memory_order_relaxed);
        while (asleep_.load(std::memory_order_acquire) != workers_.size())
            std::this_thread::yield();
        std::lock_guard lk(mtx_);
    }

    template<typename F, std::enable_if_t<is_chunk_body_v<F>, int> = 0>
    void parallel_for(std::size_t n, F&& body) {
        std::lock_guard<std::mutex> dlk(dispatch_mtx_);
        const std::size_t nt = nthreads_;
        const std::size_t chunk = (n + nt - 1) / nt;
        first_exc_ = nullptr;

        auto run_chunk = [&, chunk, n](std::size_t tid) {
            const std::size_t begin = std::min(tid * chunk, n);
            const std::size_t end   = std::min(begin + chunk, n);
            try {
                if (begin < end) body(begin, end, tid);
            } catch (...) {
                std::lock_guard lk(exc_mtx_);
                if (!first_exc_) first_exc_ = std::current_exception();
            }
        };

        // cppcheck-suppress danglingLifetime  // the spin-wait below joins every worker
        // before run_chunk dies, so job_ is never read past its referent's lifetime.
        job_ = std::cref(run_chunk);
        pending_.store(nt, std::memory_order_relaxed);
        rest_.store(false, std::memory_order_relaxed);
        last_dispatch& caller = last_dispatch::of_caller();
        const bool crowds =
            awake_.load(std::memory_order_relaxed) + asleep_.load(std::memory_order_relaxed) >=
            cpus_;
        caller.pool.store(id() | (crowds ? last_dispatch::crowds : 0), std::memory_order_relaxed);
        caller_.store(&caller, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        { std::lock_guard lk(mtx_); }
        cv_.notify_all();

        run_chunk(nt - 1);
        pending_.fetch_sub(1, std::memory_order_acq_rel);
        const bool crowded = awake_.load(std::memory_order_relaxed) >= cpus_;
        for (std::uint32_t spins = 1; pending_.load(std::memory_order_acquire) != 0; ++spins)
            if (crowded || spins % 64 != 0)
                cpu_relax();
            else
                std::this_thread::yield();
        if (first_exc_) std::rethrow_exception(first_exc_);
    }

private:
    [[nodiscard]] std::uintptr_t id() const noexcept {
        return reinterpret_cast<std::uintptr_t>(this);
    }

    // The caller of the last dispatch of this pool went on to another pool, which needs the cpus.
    [[nodiscard]] bool caller_left() const noexcept {
        const last_dispatch* const caller = caller_.load(std::memory_order_relaxed);
        if (caller == nullptr)
            return false;
        const std::uintptr_t last = caller->pool.load(std::memory_order_relaxed);
        return (last & last_dispatch::crowds) != 0 && last != (id() | last_dispatch::crowds);
    }

    void stop_and_join() {
        { std::lock_guard lk(mtx_); stopping_.store(true, std::memory_order_release); }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
        awake_.fetch_sub(workers_.size(), std::memory_order_relaxed);
    }

    // The worker moves to its start cpu, then takes its L3 (pool_worker_starts). Fail-soft: a
    // rejected mask leaves the worker where it is.
    void enter_l3([[maybe_unused]] std::size_t tid) const noexcept {
#if defined(__linux__)
        if (tid >= l3s_.size())
            return;
        if (starts_[tid] >= 0) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(static_cast<std::size_t>(starts_[tid]), &one);
            (void)sched_setaffinity(0, sizeof one, &one);
        }
        (void)sched_setaffinity(0, sizeof l3s_[tid], &l3s_[tid]);
#endif
    }

    void worker_loop(std::size_t tid) {
        std::uint64_t seen = 0;
        for (;;) {
            const bool crowded = awake_.load(std::memory_order_relaxed) >= cpus_;
            const auto spin_end =
                std::chrono::steady_clock::now() + (crowded ? kCrowdedSpinTime : kSpinTime);
            std::uint32_t spins = 0;
            while (epoch_.load(std::memory_order_acquire) == seen) {
                if (stopping_.load(std::memory_order_acquire)) return;
                // Each 64 pauses: the clock, and a yield, so a thread with work on this cpu runs.
                if (++spins % 64 != 0) {
                    cpu_relax();
                } else if (!rest_.load(std::memory_order_relaxed) && !caller_left() &&
                           std::chrono::steady_clock::now() < spin_end) {
                    if (!crowded)
                        std::this_thread::yield();
                } else {
                    awake_.fetch_sub(1, std::memory_order_relaxed);
                    std::unique_lock lk(mtx_);
                    asleep_.fetch_add(1, std::memory_order_release);
                    cv_.wait(lk, [&] {
                        return epoch_.load(std::memory_order_acquire) != seen
                            || stopping_.load(std::memory_order_acquire);
                    });
                    asleep_.fetch_sub(1, std::memory_order_relaxed);
                    awake_.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
            }
            if (stopping_.load(std::memory_order_acquire)) return;
            seen = epoch_.load(std::memory_order_acquire);
            job_(tid);
            pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    std::size_t nthreads_;
    std::size_t cpus_ = 1; // the cpus the workers may take: their domain, else the process mask
    std::atomic<std::size_t>& awake_;
#if defined(__linux__)
    std::vector<cpu_set_t> l3s_;    // the L3 of each worker; empty: the worker keeps its domain
    std::vector<long long> starts_; // the start cpu of each worker of l3s_, -1: none
#endif
    std::vector<std::thread> workers_;

    alignas(kCacheLine) std::function<void(std::size_t)> job_;
    std::atomic<std::uint64_t> epoch_{0};
    std::atomic<bool> stopping_{false};
    std::atomic<bool> rest_{false};      // set by rest(), cleared by each dispatch
    std::atomic<std::size_t> asleep_{0}; // the workers of this pool in the wait on cv_
    std::atomic<const last_dispatch*> caller_{nullptr}; // of the last dispatch

    alignas(kCacheLine) std::atomic<std::uint64_t> pending_{0};

    alignas(kCacheLine) std::mutex mtx_;
    std::condition_variable cv_;
    std::mutex exc_mtx_;
    std::exception_ptr first_exc_;
    // Serializes callers to `parallel_for`; distinct from `mtx_` so workers
    // can block on `mtx_` inside `cv_.wait` without deadlocking.
    alignas(kCacheLine) std::mutex dispatch_mtx_;
};

#else

inline void rest_pools_of_caller() noexcept {}
[[nodiscard]] inline std::size_t resolve_nthreads(std::size_t) noexcept { return 1; }
[[nodiscard]] inline std::size_t resolve_nthreads(std::size_t, std::size_t, std::size_t, double,
                                                  unsigned, std::size_t, double = 0.0, double = 0.0,
                                                  std::size_t = 0) noexcept {
    return 1;
}
[[nodiscard]] inline std::size_t large_route_pool_cap(std::size_t, std::size_t P) noexcept {
    return P;
}

class thread_pool {
public:
    explicit thread_pool(std::size_t, bool = false, bool = false, bool = true) {}
    [[nodiscard]] std::size_t size() const noexcept { return 1; }
    void rest() noexcept {}
    template<typename F, std::enable_if_t<is_chunk_body_v<F>, int> = 0>
    void parallel_for(std::size_t n, F&& body) {
        body(std::size_t{0}, n, std::size_t{0});
    }
};

#endif

[[nodiscard]] inline std::size_t pool_size(const thread_pool* pool) {
    return pool ? pool->size() : 1;
}

[[nodiscard]] inline bool will_thread(const thread_pool* pool, std::size_t n,
                                      std::size_t total_elems) {
    return pool_size(pool) > 1 && n >= 2 && total_elems >= kThreadMinElems;
}

// Accumulator of the serial work of a batch plan, for the thread law. `add(lines, len)` counts
// one pass over `lines` lines of length `len`. Outputs: `passes` and `cyc` (modelled cycles).
// Needed by batch_thread_width, which the nd, real, scalar and strides plans call.
template<typename T>
struct batch_work {
    std::size_t passes = 0;
    double cyc = 0.0;
    void add(double lines, std::size_t len) {
        ++passes;
        cyc += lines * line_work_cyc<T>(len);
    }
};

// The pool width of a batch plan of `rank` axes over `total` elements, when the caller asks for
// nthreads == 0. The nd, real, scalar, r2r and batch plans call it. priced_bytes is as in
// resolve_nthreads.
template<typename T>
[[nodiscard]] inline std::size_t batch_thread_width(std::size_t total, const batch_work<T>& w,
                                                    std::size_t rank, std::size_t priced_bytes) {
    return resolve_nthreads(0, total, w.passes, w.cyc, rank >= 3 ? 2 : 1, priced_bytes);
}

template<typename F, std::enable_if_t<is_chunk_body_v<F>, int> = 0>
inline void parallel_for(thread_pool* pool, std::size_t n, std::size_t total_elems, F&& body) {
    if (will_thread(pool, n, total_elems)) {
        pool->parallel_for(n, std::forward<F>(body));
    } else {
        body(std::size_t{0}, n, std::size_t{0});
    }
}
}
}
