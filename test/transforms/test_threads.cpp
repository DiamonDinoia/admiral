#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include "utils/reference.hpp"

#include <admiral/admiral.hpp>
#include <admiral/detail/four_step_large.hpp>
#include <admiral/detail/plan.hpp>
#include <admiral/detail/thread_pool.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if ADM_THREADS

#include <thread>
#if defined(__linux__)
#include <dirent.h>
#include <dlfcn.h>
#include <sched.h>
#include <sys/resource.h>
#include <system_error>
#endif

namespace {

std::string shape_str(const std::vector<std::size_t>& s) {
    std::string r;
    for (std::size_t i = 0; i < s.size(); ++i) r += (i ? "x" : "") + std::to_string(s[i]);
    return r;
}

constexpr std::size_t kNthreads = 4;

#if defined(__linux__)
// The large-route pool cap from its definition, for one buffer of `bytes`: the cores of the L3
// of the caller while each holds its slice in its L2, else the cores of the NUMA node of the
// caller, at most the memory cores of the host row.
std::size_t large_route_cap_replica(std::size_t bytes, std::size_t P) {
    using admiral::detail::caller_domain;
    using admiral::detail::pool_topo_row;
    const std::size_t l3 = caller_domain(&pool_topo_row::l3).cores;
    if (l3 != 0 && bytes < l3 * admiral::detail::cpu_cache().l2)
        return std::min(P, l3);
    const std::size_t node = caller_domain(&pool_topo_row::node).cores;
    const std::size_t mem =
        admiral::detail::wake_family_for(admiral::detail::resolve_nthreads(0),
                                         admiral::detail::host_cores_per_socket())
            .mem_cores;
    return std::min({P, node != 0 ? node : P, mem});
}

// A pinned pool worker's Cpus_allowed_list is one number; the ambient mask, or an
// incidental non-pool thread another library spawned, is wider or unreadable.
std::vector<int> live_tids() {
    std::vector<int> tids;
    DIR* d = opendir("/proc/self/task");
    if (d == nullptr) return tids;
    while (dirent* e = readdir(d))
        // "." and ".." read 0, and so does a thread that ends.
        if (const int tid = std::atoi(e->d_name); tid != 0)
            tids.push_back(tid);
    closedir(d);
    std::sort(tids.begin(), tids.end());
    return tids;
}

std::string cpu_list(int tid) {
    std::ifstream f("/proc/self/task/" + std::to_string(tid) + "/status");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("Cpus_allowed_list:", 0) == 0)
            return line.substr(line.find_first_not_of(" \t", 18));
    return std::string{};
}

bool any_spawned_pinned(const std::vector<int>& before, const std::vector<int>& after) {
    std::vector<int> spawned;
    std::set_difference(after.begin(), after.end(), before.begin(), before.end(),
                        std::back_inserter(spawned));
    for (int tid : spawned) {
        const std::string list = cpu_list(tid);
        if (!list.empty() && list.find(',') == std::string::npos &&
            list.find('-') == std::string::npos)
            return true;
    }
    return false;
}

// Interposition witness: thread_pool pins workers via sched_setaffinity(pid=0) with a
// single-cpu mask, exactly when the pool's `pin` flag was forwarded. Deterministic where a
// /proc sample races the pool exit.
std::atomic<std::size_t> pin_witnesses{0};
}  // namespace

extern "C" int sched_setaffinity(pid_t pid, size_t cpusetsize, const cpu_set_t* mask) {
    using fnt = int (*)(pid_t, size_t, const cpu_set_t*);
    static const fnt real_fn = reinterpret_cast<fnt>(dlsym(RTLD_NEXT, "sched_setaffinity"));
    if (pid == 0 && CPU_COUNT(mask) == 1)
        pin_witnesses.fetch_add(1, std::memory_order_relaxed);
    return real_fn(pid, cpusetsize, mask);
}

namespace {
#endif  // __linux__

template<typename T>
double forecast_tol(std::size_t N) {
    const double u = 0.5 * static_cast<double>(std::numeric_limits<T>::epsilon());
    return 16.0 * u * std::log2(static_cast<double>(N));
}

}

TEMPLATE_TEST_CASE("c2c N-D nthreads=1 vs 4 agrees within the FFT rounding floor",
                   "[threads]", float, double) {
    using T = TestType;
    // The serial arm's 16/32 MiB f64 and 32 MiB f32 rungs reach the probed serial line;
    // pin the fallback so the elected serial routes are constant across runs and hosts.
    const admiral::detail::large_route_serial_override_scope pin(12 << 20, (16 << 20) - 1);
    const std::vector<std::vector<std::size_t>> shapes = {
        {4096},
        {1 << 20},
        {1 << 21},
        {64, 512},
        {16, 8192},
        {67, 512},
        {511, 129},
        {8, 8, 512},
        {64, 64, 64},
        {128, 128, 128},
    };
    for (const auto& shape : shapes) {
        INFO("shape=" << shape_str(shape) << " prec=" << (sizeof(T) == 4 ? "f32" : "f64"));
        std::size_t Ntot = 1;
        for (auto e : shape) Ntot *= e;
        const auto in = make_input<T>(Ntot, 0xC2C0u);
        const admiral::span<const std::size_t> sp(shape.data(), shape.size());

        admiral::plan<T> serial(sp);
        admiral::plan<T> threaded(sp, {kNthreads});

        const double tol = forecast_tol<T>(Ntot);
        auto a = in, b = in;
        serial.forward(a.data());
        threaded.forward(b.data());
        REQUIRE(relerrtwonorm(a, b) < tol);

        serial.inverse(a.data());
        threaded.inverse(b.data());
        REQUIRE(relerrtwonorm(a, b) < tol);
    }
}

TEMPLATE_TEST_CASE("r2c/c2r N-D nthreads=1 vs 4 agrees within the FFT rounding floor",
                   "[threads]", float, double) {
    using T = TestType;
    const std::vector<std::vector<std::size_t>> shapes = {
        {64, 512},
        {16, 8192},
        {8, 8, 512},
        {512, 513},
        {511, 129},
    };
    for (const auto& shape : shapes) {
        INFO("shape=" << shape_str(shape) << " prec=" << (sizeof(T) == 4 ? "f32" : "f64"));
        const admiral::span<const std::size_t> sp(shape.data(), shape.size());
        admiral::plan_r2c<T> serial(sp);
        admiral::plan_r2c<T> threaded(sp, {kNthreads});

        const auto rin = make_real_input<T>(serial.real_size(), 0x2C20u);
        const double tol = forecast_tol<T>(serial.real_size());

        std::vector<std::complex<T>> ca(serial.cplx_size()), cb(serial.cplx_size());
        serial.forward(rin.data(), ca.data());
        threaded.forward(rin.data(), cb.data());
        REQUIRE(relerrtwonorm(ca, cb) < tol);

        auto ca_in = ca, cb_in = cb;
        std::vector<T> ra(serial.real_size()), rb(serial.real_size());
        serial.inverse(ca_in.data(), ra.data());
        threaded.inverse(cb_in.data(), rb.data());
        REQUIRE(relerrtwonorm(ra, rb) < tol);
    }
}

TEMPLATE_TEST_CASE("nthreads=0 auto-select matches serial", "[threads]", float, double) {
    using T = TestType;
    const std::vector<std::size_t> shape = {16, 8192};
    const admiral::span<const std::size_t> sp(shape.data(), shape.size());
    const auto in = make_input<T>(16 * 8192, 0xA705u);

    admiral::plan<T> serial(sp);
    admiral::plan<T> autop(sp, {0});

    auto a = in, b = in;
    serial.forward(a.data());
    autop.forward(b.data());
    REQUIRE(relerrtwonorm(a, b) < forecast_tol<T>(16 * 8192));
}

TEST_CASE("parallel_for propagates a body exception, then resets", "[threads]") {
    admiral::detail::thread_pool pool(4);

    std::atomic<int> ran{0};
    REQUIRE_THROWS_AS(pool.parallel_for(64, [&](std::size_t b, std::size_t, std::size_t) {
        ++ran;
        if (b == 0) throw std::runtime_error("chunk failed");
    }), std::runtime_error);
    REQUIRE(ran.load() > 0);

    std::atomic<std::size_t> sum{0};
    REQUIRE_NOTHROW(pool.parallel_for(64, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) sum += i;
    }));
    REQUIRE(sum.load() == std::size_t{64 * 63 / 2});
}

TEST_CASE("parallel_for with fewer units than threads leaves workers idle", "[threads]") {
    admiral::detail::thread_pool pool(4);
    std::atomic<int> ran{0};
    std::atomic<std::size_t> sum{0};
    pool.parallel_for(2, [&](std::size_t b, std::size_t e, std::size_t) {
        ++ran;
        for (std::size_t i = b; i < e; ++i) sum += i;
    });
    REQUIRE(ran.load() == 2);
    REQUIRE(sum.load() == 1);
}

TEST_CASE("threaded unfused four_step_large agrees across nthreads (double)",
          "[threads][fourstep]") {
    constexpr std::size_t N = 810000;
    REQUIRE(std::string(admiral::detail::plan_impl<double>(N, true, 4).route_name())
            == "four_step_large");
    const auto in = make_input<double>(N, 1234u);
    admiral::plan<double> p2({N}, {2}), p4({N}, {4});
    auto a = in;
    p2.forward(admiral::span(a));
    auto b = in;
    p4.forward(admiral::span(b));
    require_close(b, a, forecast_tol<double>(N));
    p4.inverse(admiral::span(b), admiral::detail::inv_extent<double>(N));
    require_close(b, in, forecast_tol<double>(N));
}

TEST_CASE("threaded out-of-place four_step_large matches serial (double)",
          "[threads][fourstep]") {
    // The case's premise is the serial arm electing four_step_large; pin the fallback
    // line so that premise cannot ride on a probe run.
    const admiral::detail::large_route_serial_override_scope pin(12 << 20, 0);
    constexpr std::size_t N = 2097152;
    const auto in = make_input<double>(N, 77u);
    admiral::plan<double> p1({N}), p4({N}, {4});
    std::vector<std::complex<double>> o1(N), o4(N);
    p1.forward(in.data(), o1.data());
    p4.forward(in.data(), o4.data());
    require_close(o4, o1, forecast_tol<double>(N));
}

TEST_CASE("resolve_nthreads wake law: serial floor, knee, pocket, pow2, cap, pool price",
          "[threads]") {
    using admiral::detail::dhat_cyc;
    using admiral::detail::has_single_bit;
    using admiral::detail::kPerCallWorkerCyc;
    using admiral::detail::kPocketOnsetCyc;
    using admiral::detail::kPocketTierCyc;
    using admiral::detail::kThreadMinElems;
    using admiral::detail::resolve_nthreads;
    using admiral::detail::sat_elems;
    using admiral::detail::wake_family_for;
    using admiral::detail::wake_family_row;

    const std::size_t P = resolve_nthreads(0);
    const std::size_t C0 = admiral::detail::cores_per_socket();
    REQUIRE(P >= 1);
    REQUIRE(C0 >= 1);
    // The row names the host: its C0 counts every cpu of the package, not the allowed ones. Run
    // on a mask of part of a socket of a host with a row, the law check below fails if the law
    // takes the row of the masked C0.
    const std::size_t host_C0 = admiral::detail::host_cores_per_socket();
    INFO("C0 " << C0 << ", host C0 " << host_C0);
    REQUIRE(host_C0 >= C0);
    const wake_family_row& fam = wake_family_for(P, host_C0);
    for (const auto& [list, n] : {std::pair<const char*, std::size_t>{"0-47,96-143\n", 96},
                                  {"0\n", 1}, {"0,2,4-6", 5}, {"", 0}, {"7-3", 0}}) {
        std::istringstream in(list);
        INFO("cpu list '" << list << "'");
        REQUIRE(admiral::detail::cpulist_count(in) == n);
    }
    // A mask of a host keeps its row (P of the row or less, same C0). Another host, or more
    // threads than the row holds, takes the 96-thread row.
    for (const std::size_t c0 : {std::size_t{32}, std::size_t{48}, std::size_t{64}}) {
        const wake_family_row& host = wake_family_for(1, c0);
        INFO("C0=" << c0);
        REQUIRE(host.C0 == c0);
        REQUIRE(&wake_family_for(8, c0) == &host);
        REQUIRE(&wake_family_for(host.P, c0) == &host);
        REQUIRE(wake_family_for(host.P + 1, c0).P == 96);
    }
    REQUIRE(wake_family_for(32, 16).P == 96);

    REQUIRE(resolve_nthreads(0, kThreadMinElems - 1, 3, 1e9, 1, 0) == 1);
    REQUIRE(resolve_nthreads(0, std::size_t{1} << 30, 0, 1e9, 1, 0) == 1);

    REQUIRE(resolve_nthreads(3) == 3);
    REQUIRE(resolve_nthreads(3, kThreadMinElems - 1, 0, 0, 0, 1) == 3);
    // serial_cyc moves the time to beat: work that threads against itself stays serial against
    // a serial time below the best threaded time, and threads against one above it.
    if (P >= 2) {
        const std::size_t big = std::size_t{1} << 24;
        REQUIRE(resolve_nthreads(0, big, 1, 1e8, 1, 0) > 1);
        REQUIRE(resolve_nthreads(0, big, 1, 1e8, 1, 0, 1e6) == 1);
        REQUIRE(resolve_nthreads(0, big, 1, 1e8, 1, 0, 1e8) ==
                resolve_nthreads(0, big, 1, 1e8, 1, 0));
        // worker_cyc prices each worker: a price above the work keeps the law serial, a zero
        // price is the law without it, and kPerCallWorkerCyc does not widen the law.
        REQUIRE(resolve_nthreads(0, big, 1, 1e8, 1, 0, 0.0, 1e9) == 1);
        REQUIRE(resolve_nthreads(0, big, 1, 1e8, 1, 0, 0.0, 0.0) ==
                resolve_nthreads(0, big, 1, 1e8, 1, 0));
        REQUIRE(resolve_nthreads(0, big, 1, 1e8, 1, 0, 0.0, kPerCallWorkerCyc) <=
                resolve_nthreads(0, big, 1, 1e8, 1, 0));
        // One item in the first pass keeps half of the work on one thread, so no width beats a
        // serial time of 0.45 of the work. Without the limit four threads do.
        REQUIRE(resolve_nthreads(0, big, 1, 1e8, 1, 0, 0.45e8, 0.0, 1) == 1);
        REQUIRE((P < 4 || resolve_nthreads(0, big, 1, 1e8, 1, 0, 0.45e8) > 1));
    }

    for (std::size_t lg = 15; lg < 34; ++lg)
        for (const std::size_t K : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{5}})
            for (const unsigned cls : {0u, 1u, 2u})
                for (const double w : {1e4, 1e7, 1e12}) {
                    const std::size_t nt =
                        resolve_nthreads(0, std::size_t{1} << lg, K, w, cls, 0);
                    REQUIRE(nt <= P);
                    REQUIRE((nt == 1 || has_single_bit(nt)));
                    // The pool price grows with nt, so it never widens the pick.
                    REQUIRE(resolve_nthreads(0, std::size_t{1} << lg, K, w, cls,
                                             sat_elems(std::size_t{1} << lg, 16)) <= nt);
                }

    using admiral::detail::caller_domain;
    using admiral::detail::pool_topo_row;
    const std::size_t node_cores = caller_domain(&pool_topo_row::node).cores;
    for (const unsigned cls : {0u, 1u, 2u}) {
        const std::size_t knee = fam.knee[cls][1];
        for (const std::size_t pb : {std::size_t{0}, std::size_t{1} << 34}) {
            // 2^34 bytes exceed the L3: the pool takes at most the cores of the NUMA node.
            const std::size_t cap = pb != 0 && node_cores != 0 ? std::min(P, node_cores) : P;
            const std::size_t want =
                knee <= cap ? knee : std::size_t{1} << (admiral::detail::bit_width(cap) - 1);
            INFO("priced_bytes=" << pb << " cap " << cap);
            REQUIRE(resolve_nthreads(0, std::size_t{1} << 30, 1, 1e12, cls, pb) == want);
        }
    }

    // priced_bytes: a per-call pool of half the L2 or less stays serial. Above it, each of the
    // nt - 1 workers costs one cold single-worker wake, the nt = 2 row at the longest gap of
    // the table (27e6 cycles), and the first of the K dispatches is cold: row nt at that gap.
    // The join of the workers costs 39.7e3 cycles and 7.15e3 more for each worker after the first.
    // Less than the L3: at most the cores of the L3 of the caller, else of its NUMA node. The
    // sweep also takes the edge of large_route_pool_cap, which no batch pool may take.
    const std::size_t half_l2 = admiral::detail::cpu_cache().l2 / 2;
    const std::size_t l3 = admiral::detail::cpu_cache().l3;
    const std::size_t l3_cores = caller_domain(&pool_topo_row::l3).cores;
    const std::size_t dom_l2 = std::max<std::size_t>(l3_cores, 1) * admiral::detail::cpu_cache().l2;
    INFO("L3 domain cores " << l3_cores << ", NUMA node cores " << node_cores << ", P " << P);
    const auto law_eval = [&](std::size_t total, std::size_t K, double w_ns, unsigned cls,
                              std::size_t priced_bytes) {
        if (priced_bytes != 0 && priced_bytes <= half_l2) return std::size_t{1};
        const std::size_t dom_cores = priced_bytes < l3 ? l3_cores : node_cores;
        const std::size_t Pmax = priced_bytes != 0 && dom_cores != 0 ? std::min(P, dom_cores) : P;
        const bool deep = double(total) * 16.0 > double(fam.gateMB[cls]) * 1e6;
        const std::size_t knee = fam.knee[cls][deep];
        const double spawn = priced_bytes != 0 ? dhat_cyc(fam, 2, 27e6) : 0.0;
        std::size_t best = 1;
        double best_t = w_ns;
        for (std::size_t nt = 2; nt <= Pmax; nt <<= 1) {
            const double work = w_ns / double(std::min(nt, knee));
            const double gh = work / double(K);
            const bool pocket = gh < kPocketOnsetCyc && nt >= C0 / 2;
            double gap = pocket ? std::max(gh, kPocketTierCyc) : gh;
            double dh = dhat_cyc(fam, nt, gap);
            for (int i = 0; i < 2; ++i) {
                const double t = work + double(K) * dh;
                gap = t / double(K);
                if (pocket) gap = std::max(gap, kPocketTierCyc);
                dh = dhat_cyc(fam, nt, gap);
            }
            const double first = priced_bytes != 0 ? dhat_cyc(fam, nt, 27e6) : dh;
            const double join = priced_bytes != 0 ? 39.7e3 + 7.15e3 * double(nt - 2) : 0.0;
            if (const double t = work + double(K - 1) * dh + first + double(nt - 1) * spawn + join;
                t < best_t) {
                best_t = t;
                best = nt;
            }
        }
        return best;
    };
    for (const std::size_t pb : {std::size_t{0}, half_l2, half_l2 + 1, dom_l2 - 1, dom_l2, l3 - 1,
                                 l3, std::size_t{1} << 28})
        for (const auto& c : {std::size_t{5}, std::size_t{1}, std::size_t{2}})
            for (const unsigned cls : {0u, 1u, 2u})
                for (const double w : {1e5, 9e6, 3e9, 1e12}) {
                    INFO("priced_bytes=" << pb << " K=" << c << " cls=" << cls << " w=" << w);
                    REQUIRE(resolve_nthreads(0, std::size_t{1} << 24, c, w, cls, pb) ==
                            law_eval(std::size_t{1} << 24, c, w, cls, pb));
                }

    // The least work that a free pool threads gains less than one cold wake: a priced pool
    // keeps it serial.
    if (P >= 2) {
        double w = 1e3;
        while (w < 1e12 && resolve_nthreads(0, std::size_t{1} << 24, 1, w, 1, 0) == 1)
            w *= 1.01;
        INFO("least threaded work " << w << " cycles, cold wake " << dhat_cyc(fam, 2, 27e6));
        REQUIRE(w < 1e12);
        REQUIRE(resolve_nthreads(0, std::size_t{1} << 24, 1, w, 1, std::size_t{1} << 28) == 1);
        // At the least work a priced pool threads (K = 1), the work the nt threads save is more
        // than the cold first dispatch (row nt at the longest gap), nt - 1 cold wakes and the join.
        double wp = w;
        std::size_t ntp = 1;
        while (wp < 1e12 && (ntp = resolve_nthreads(0, std::size_t{1} << 24, 1, wp, 1,
                                                    std::size_t{1} << 28)) == 1)
            wp *= 1.01;
        REQUIRE(wp < 1e12);
        const bool deep = double(std::size_t{1} << 24) * 16.0 > double(fam.gateMB[1]) * 1e6;
        const double saved = wp - wp / double(std::min(ntp, fam.knee[1][deep]));
        const double cold = dhat_cyc(fam, ntp, 27e6) + double(ntp - 1) * dhat_cyc(fam, 2, 27e6) +
                            admiral::detail::pool_join_cyc(ntp);
        INFO("least priced work " << wp << " cycles, nt " << ntp << ", saved " << saved
                                  << ", cold " << cold);
        REQUIRE(saved > cold);
        // Half the L2 or less stays serial at any work; one byte more threads it.
        REQUIRE(resolve_nthreads(0, std::size_t{1} << 24, 1, 1e12, 1, half_l2) == 1);
        REQUIRE(resolve_nthreads(0, std::size_t{1} << 24, 1, 1e12, 1, half_l2 + 1) > 1);
    }

    const auto fsl_pick = [&](std::size_t lg) {
        return admiral::detail::plan_impl<double>::large_width(std::size_t{1} << lg);
    };
    const auto sq2_pick = [&](std::size_t e) {
        const std::size_t n = std::size_t{1} << e;
        const double cyc = 2.0 * double(n) * admiral::detail::line_work_cyc<double>(n);
        return resolve_nthreads(0, n * n, 2, cyc, 1, 0);
    };
    if (P == 128 && C0 == 64) {
        REQUIRE(fsl_pick(21) == 16);
        REQUIRE(fsl_pick(22) == 32);
        REQUIRE(sq2_pick(11) == 16);
        REQUIRE(sq2_pick(13) == 32);
    }
    if (P == 64 && C0 == 32) {
        REQUIRE(fsl_pick(17) == 32);
        REQUIRE(fsl_pick(20) == 32);
        // f32 2^17 = 256 x 512: with 16 lanes the first pass has 16 work items.
        REQUIRE(admiral::detail::plan_impl<float>::large_width(std::size_t{1} << 17) ==
                (xsimd::batch<float>::size == 16 ? 16 : 32));
        REQUIRE(sq2_pick(10) == 32);
        REQUIRE(sq2_pick(11) == 64);
    }
    if (P == 96 && C0 == 48) {
        REQUIRE(fsl_pick(17) == 32);
        REQUIRE(fsl_pick(20) == 32);
        REQUIRE(sq2_pick(12) == 32);
        REQUIRE(sq2_pick(13) == 64);
    }
}

#if defined(__linux__)
TEST_CASE("auto large-route width under effort::fast: the law, capped per buffer",
          "[threads][large]") {
    // The cap takes one buffer: the L3 domain of the caller while each of its cores holds its
    // slice in its L2, else the NUMA node and the memory cores of the host. N is the least power
    // of 2 whose buffer leaves the L3 domain, so N / 2 is under the cap of the L3 domain and N
    // and 2 N are under the memory cap. The sizes also take the least power of 2 whose width the
    // worker price narrows, if the host has one: a plan that ignores the price fails there.
    using admiral::detail::caller_domain;
    using admiral::detail::pool_topo_row;
    using PI = admiral::detail::plan_impl<double>;
    const std::size_t P = admiral::detail::resolve_nthreads(0);
    const std::size_t l3_cores = std::max<std::size_t>(caller_domain(&pool_topo_row::l3).cores, 1);
    const std::size_t edge = l3_cores * admiral::detail::cpu_cache().l2;
    std::size_t N = 1;
    while (N * sizeof(std::complex<double>) < edge)
        N <<= 1;
    // A sanitizer runtime can start a helper thread at the first thread creation of the
    // process (TSan does). One thread first keeps that helper out of the counts below.
    std::thread([] {}).join();
    // The priced law gives the verdict, threads or serial. The warm law, with a price for each
    // worker, gives the width.
    const auto threads = [](std::size_t n) {
        return admiral::detail::resolve_nthreads(0, n, PI::kLargeDispatches, PI::cold_work_cyc(n),
                                                 0, n * sizeof(std::complex<double>),
                                                 admiral::detail::line_work_cyc<double>(n)) > 1;
    };
    const auto warm_law = [](std::size_t n, double worker_cyc) {
        return PI::large_width(n, worker_cyc);
    };
    std::vector<std::size_t> sizes{N / 2, N, 2 * N};
    for (std::size_t c = std::size_t{1} << 15; c <= std::size_t{1} << 22; c <<= 1) {
        const std::size_t cap = large_route_cap_replica(c * sizeof(std::complex<double>), P);
        if (threads(c) && std::min(warm_law(c, admiral::detail::kPerCallWorkerCyc), cap) !=
                              std::min(warm_law(c, 0.0), cap)) {
            sizes.push_back(c);
            break;
        }
    }
    if (sizes.size() == 3)
        std::printf("large-width: the worker price narrows no width here\n");
    std::size_t large = 0;
    for (const std::size_t n : sizes) {
        const std::size_t bytes = n * sizeof(std::complex<double>);
        const std::size_t law = threads(n) ? warm_law(n, admiral::detail::kPerCallWorkerCyc) : 1;
        const std::size_t cap = large_route_cap_replica(bytes, P);
        // New tids only: a joined worker of the previous plan can still sit in /proc.
        const auto before = live_tids();
        const PI p(n, true, 0, nullptr, admiral::effort::fast);
        const auto after = live_tids();
        std::vector<int> fresh;
        std::set_difference(after.begin(), after.end(), before.begin(), before.end(),
                            std::back_inserter(fresh));
        const std::size_t spawned = fresh.size();
        if (p.route() != PI::route_kind::four_step_large) {
            REQUIRE(spawned == 0);
            continue;
        }
        ++large;
        const std::size_t want = std::min(law, cap);
        const std::size_t unpriced = threads(n) ? warm_law(n, 0.0) : 1;
        INFO("n " << n << " law " << law << " cap " << cap);
        REQUIRE(spawned + 1 == want);
        std::printf("large-width n=%zu bytes=%zu %s law=%zu cap=%zu width=%zu%s%s\n", n, bytes,
                    bytes < edge ? "L3-domain" : "memory", law, cap, want,
                    want == law ? " (the cap does not bind)" : "",
                    std::min(unpriced, cap) != want ? " (the worker price binds)" : "");
    }
    REQUIRE(large != 0);  // at least one size ran the large route, so the check ran
}

TEST_CASE("an idle worker spins for 0.8 ms at least, then sleeps", "[threads][spin]") {
    // A sleeping worker takes up to about 0.5 ms to wake (Ice Lake, nt 32), and the next dispatch
    // waits for it, so no worker sleeps within 0.8 ms of the end of its chunk. Long after
    // kSpinTime every worker sleeps on the condition variable and leaves the count of awake
    // workers. A worker in the futex wait shows state S in /proc; a spinning one shows R.
    using clk = std::chrono::steady_clock;
    using admiral::detail::kSpinTime;
    constexpr std::chrono::microseconds awake{800};
    if (admiral::detail::resolve_nthreads(0) < 4)
        SKIP("under 4 cpus a pool of 4 is crowded");
    std::thread([] {}).join(); // see the large-width test above
    using admiral::detail::awake_pool_workers;
    const auto before = live_tids();
    std::optional<admiral::detail::thread_pool> pool(std::in_place, 4);
    const auto after = live_tids();
    std::vector<int> workers;
    std::set_difference(after.begin(), after.end(), before.begin(), before.end(),
                        std::back_inserter(workers));
    REQUIRE(workers.size() == 3);
    REQUIRE(awake_pool_workers().load() <= 3); // no other pool crowds this one
    const auto sleeping = [&] {
        std::size_t s = 0;
        for (const int tid : workers) {
            std::ifstream f("/proc/self/task/" + std::to_string(tid) + "/stat");
            std::string stat;
            std::getline(f, stat);
            const auto close = stat.rfind(") ");
            REQUIRE(close != std::string::npos);
            s += stat[close + 2] == 'S';
        }
        return s;
    };
    const auto empty = [](std::size_t, std::size_t, std::size_t) {};
    // The first dispatch wakes the workers that slept; the second then ends within `lag` of the
    // end of each chunk, unless a thread was preempted.
    constexpr std::chrono::microseconds lag{100};
    pool->parallel_for(4, empty);
    const auto d0 = clk::now();
    pool->parallel_for(4, empty);
    const auto t0 = clk::now();
    while (clk::now() - t0 < awake * 3 / 4) {
    }
    const std::size_t early = sleeping();
    const auto seen = clk::now() - t0;
    const double seen_us = std::chrono::duration<double, std::micro>(seen).count();
    INFO("workers asleep " << early << " after " << seen_us << " us");
    if (t0 - d0 < lag && seen + lag < awake)
        REQUIRE(early == 0); // preemption decides nothing
    pool->parallel_for(4, empty);
    const auto t1 = clk::now();
    std::size_t late = 0;
    while ((late = sleeping()) < workers.size() && clk::now() - t1 < std::chrono::seconds(2))
        std::this_thread::sleep_for(kSpinTime);
    REQUIRE(late == workers.size());
    REQUIRE(awake_pool_workers().load() == 0); // a sleeping worker leaves the count
    std::printf("spin: %zu of 3 workers asleep %.0f us after a dispatch, 3 of 3 after %.0f us, "
                "0 awake\n",
                early, seen_us, std::chrono::duration<double, std::micro>(clk::now() - t1).count());
    pool.reset();
    REQUIRE(awake_pool_workers().load() == 0); // the join wakes each worker and drops it
}

TEST_CASE("a crowded pool sleeps after kCrowdedSpinTime, not kSpinTime", "[threads][spin]") {
    // The cpus of a pool of 4 are its domain (the L3, else the NUMA node of the caller), else the
    // process mask. A pool `crowd` with that many workers, all in a chunk, leaves more awake
    // workers than cpus to the pool of 4. There a worker that spins kSpinTime takes the cpu of a
    // thread with work, so the workers of the pool of 4 sleep within kCrowdedSpinTime of a
    // dispatch, before kSpinTime. The chunks of the crowd wait on a condition variable: they
    // take no cpu, so the timing stays that of an idle host. Once the crowd is idle, its workers
    // sleep, and the pool of 4 spins kSpinTime again.
    using clk = std::chrono::steady_clock;
    using admiral::detail::awake_pool_workers;
    using admiral::detail::caller_domain;
    using admiral::detail::kSpinTime;
    using admiral::detail::pool_topo_row;
    std::thread([] {}).join(); // see the large-width test above
    const std::size_t P = admiral::detail::resolve_nthreads(0);
    auto dom = caller_domain(&pool_topo_row::l3);
    if (dom.cores < 4)
        dom = caller_domain(&pool_topo_row::node);
    const std::size_t cpus = dom.cores >= 4 ? dom.cores : P;
    {
        // The library holds plan_impl<double>, and this file destroys it inline: its pool starts
        // in one image and joins in another, and leaves the count of this image at 0.
        using PI = admiral::detail::plan_impl<double>;
        const std::size_t n = std::size_t{1} << 16;
        REQUIRE(PI::route_available(PI::route_kind::four_step_large, n));
        const auto before = live_tids();
        const PI p(n, true, PI::route_kind::four_step_large, 4);
        const auto after = live_tids();
        std::vector<int> fresh;
        std::set_difference(after.begin(), after.end(), before.begin(), before.end(),
                            std::back_inserter(fresh));
        REQUIRE(fresh.size() == 3);
    }
    REQUIRE(awake_pool_workers().load() == 0);
    {
        admiral::detail::thread_pool crowd(cpus + 1);
        std::mutex m;
        std::condition_variable cv;
        bool release = false;
        std::atomic<std::size_t> inside{0};
        std::thread holder([&] {
            crowd.parallel_for(cpus + 1, [&](std::size_t, std::size_t, std::size_t) {
                inside.fetch_add(1);
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return release; });
            });
        });
        // Releases the crowd and joins its holder on each exit, a failed REQUIRE too: a joinable
        // std::thread at its destructor ends the process.
        const auto release_crowd = [&] {
            {
                const std::lock_guard<std::mutex> lk(m);
                release = true;
            }
            cv.notify_all();
            if (holder.joinable())
                holder.join();
        };
        struct at_exit {
            const decltype(release_crowd)& f;
            ~at_exit() { f(); }
        } const guard{release_crowd};
        while (inside.load() < cpus + 1)
            std::this_thread::yield();
        const auto before = live_tids();
        admiral::detail::thread_pool pool(4);
        const auto after = live_tids();
        std::vector<int> workers;
        std::set_difference(after.begin(), after.end(), before.begin(), before.end(),
                            std::back_inserter(workers));
        REQUIRE(workers.size() == 3);
        // The cpus workers of the crowd, and the workers of the pool of 4 not yet asleep.
        REQUIRE(awake_pool_workers().load() >= cpus);
        REQUIRE(awake_pool_workers().load() <= cpus + 3);
        const auto sleeping = [&] {
            std::size_t s = 0;
            for (const int tid : workers) {
                std::ifstream f("/proc/self/task/" + std::to_string(tid) + "/stat");
                std::string stat;
                std::getline(f, stat);
                const auto close = stat.rfind(") ");
                REQUIRE(close != std::string::npos);
                s += stat[close + 2] == 'S';
            }
            return s;
        };
        // One late worker (preemption, an emulator) makes one dispatch late. A wrong spin time
        // makes each dispatch late.
        double t_us = 0;
        bool resolves = false, late = true;
        for (int tries = 0; late && tries < 5; ++tries) {
            const auto d = clk::now();
            pool.parallel_for(4, [](std::size_t, std::size_t, std::size_t) {});
            const auto t0 = clk::now();
            std::size_t asleep = 0;
            auto last = t0;
            clk::duration gap{}; // the longest time between two samples
            while ((asleep = sleeping()) < workers.size() &&
                   clk::now() - t0 < std::chrono::seconds(2)) {
                gap = std::max(gap, clk::now() - last);
                last = clk::now();
            }
            const auto t = clk::now() - t0;
            t_us = std::chrono::duration<double, std::micro>(t).count();
            INFO("workers asleep " << asleep << " after " << t_us << " us");
            REQUIRE(asleep == workers.size());
            // A slow dispatch or a coarse sample (an emulator, valgrind) decides nothing.
            resolves = t0 - d < kSpinTime / 4 && gap < kSpinTime / 8;
            late = resolves && t >= kSpinTime * 3 / 4;
        }
        INFO("workers asleep after " << t_us << " us");
        REQUIRE(!late);
        release_crowd();
        // Idle, the crowd sleeps and leaves the count: the pool of 4 is not crowded. Its first
        // dispatch wakes its workers; the second ends within `lag` of the end of each chunk,
        // unless a thread was preempted.
        const auto t2 = clk::now();
        while (awake_pool_workers().load() != 0 && clk::now() - t2 < std::chrono::seconds(2))
            std::this_thread::sleep_for(kSpinTime);
        REQUIRE(awake_pool_workers().load() == 0);
        constexpr std::chrono::microseconds lag{100};
        const auto empty = [](std::size_t, std::size_t, std::size_t) {};
        pool.parallel_for(4, empty);
        const auto d0 = clk::now();
        pool.parallel_for(4, empty);
        const auto t3 = clk::now();
        while (clk::now() - t3 < kSpinTime * 3 / 5) {
        }
        const std::size_t early = sleeping();
        const auto seen = clk::now() - t3;
        const double seen_us = std::chrono::duration<double, std::micro>(seen).count();
        INFO("idle crowd: workers asleep " << early << " after " << seen_us << " us");
        // On 3 cpus or fewer the 3 workers of the pool of 4 crowd them alone: they sleep after
        // kCrowdedSpinTime, and this part decides nothing.
        const bool alone_spins = cpus > 3;
        const bool decides = alone_spins && t3 - d0 < lag && seen + lag < kSpinTime * 4 / 5;
        if (decides)
            REQUIRE(early == 0);
        std::printf("spin-crowded: %zu to %zu awake workers over %zu cpus: 3 of 3 asleep %.0f us "
                    "after a dispatch%s%s; crowd idle: %zu of 3 asleep %.0f us after a "
                    "dispatch%s\n",
                    cpus, cpus + 3, cpus, t_us,
                    resolves ? "" : " (slow dispatch or coarse sample: decides nothing)",
                    cpus + 3 < P ? "" : " (domain of P cpus here: the domain count is untested)",
                    early, seen_us,
                    decides       ? ""
                    : alone_spins ? " (preempted: decides nothing)"
                                  : " (the pool of 4 crowds these cpus alone: decides nothing)");
    }
    REQUIRE(awake_pool_workers().load() == 0); // the count drops at each join
}

TEST_CASE("an idle spinning worker gives its cpu to a pool with work", "[threads][spin]") {
    // Two pools and the test thread on one cpu. After each dispatch the idle pool spins for
    // kSpinTime. A spinner that holds its cpu for whole time slices makes each dispatch of the
    // busy pool wait for those slices (about 1 ms each); one that yields lets it run at once.
    using clk = std::chrono::steady_clock;
    std::thread([] {}).join(); // see the large-width test above
    cpu_set_t saved;
    REQUIRE(sched_getaffinity(0, sizeof saved, &saved) == 0);
    struct restore {
        const cpu_set_t& mask;
        ~restore() { (void)sched_setaffinity(0, sizeof mask, &mask); }
    } const restore_mask{saved};
    const int cpu = sched_getcpu();
    REQUIRE(cpu >= 0);
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(static_cast<std::size_t>(cpu), &one);
    const auto before = live_tids();
    admiral::detail::thread_pool busy(2), idle(4);
    const auto after = live_tids();
    std::vector<int> workers;
    std::set_difference(after.begin(), after.end(), before.begin(), before.end(),
                        std::back_inserter(workers));
    REQUIRE(workers.size() == 4);
    REQUIRE(sched_setaffinity(0, sizeof one, &one) == 0);
    for (const int tid : workers)
        REQUIRE(sched_setaffinity(tid, sizeof one, &one) == 0);
    const auto empty = [](std::size_t, std::size_t, std::size_t) {};
    std::vector<double> t;
    for (int i = 0; i < 21; ++i) {
        idle.parallel_for(4, empty);
        const auto t0 = clk::now();
        busy.parallel_for(2, empty);
        t.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    std::printf("spin-yield: dispatch of a pool of 2 beside an idle pool of 4 on one cpu: median "
                "%.0f us, max %.0f us\n",
                t[t.size() / 2], t.back());
    REQUIRE(t[t.size() / 2] < 300.0);
}

TEST_CASE("rest puts the idle workers to sleep at once, and a dispatch ends the rest",
          "[threads][spin]") {
    // After its chunk a worker spins for kSpinTime, at least 0.8 ms. rest() returns once each
    // worker sleeps, long before that. The next dispatch clears the rest: its workers spin again.
    using clk = std::chrono::steady_clock;
    using admiral::detail::awake_pool_workers;
    constexpr std::chrono::microseconds lag{200};
    if (admiral::detail::resolve_nthreads(0) < 4)
        SKIP("under 4 cpus a pool of 4 is crowded");
    admiral::detail::thread_pool pool(4);
    REQUIRE(awake_pool_workers().load() <= 3); // no other pool crowds this one
    const auto empty = [](std::size_t, std::size_t, std::size_t) {};
    // A worker that the kernel preempts while it spins sees the rest late: the best try decides.
    double best_us = 1e9;
    for (int k = 0; k < 5; ++k) {
        pool.parallel_for(4, empty);
        const auto t0 = clk::now();
        pool.rest();
        const double rest_us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
        best_us = std::min(best_us, rest_us);
        REQUIRE(awake_pool_workers().load() == 0); // rest() returns only once each worker sleeps
    }
    INFO("best rest " << best_us << " us");
    REQUIRE(best_us < 400.0); // well before the end of the spin: the workers obey the rest
    std::size_t spinning = 0;
    for (int k = 0; k < 20 && spinning < 3; ++k) { // a loaded host can wake a worker after the lag
        pool.rest();
        pool.parallel_for(4, empty);
        const auto t1 = clk::now();
        while (clk::now() - t1 < lag) {
        }
        spinning = std::max(spinning, awake_pool_workers().load());
    }
    REQUIRE(spinning == 3); // the dispatch cleared the rest
    std::printf("rest: 3 workers asleep %.0f us after rest(), best of 5; %zu of 3 spin %d us after "
                "the next dispatch\n",
                best_us, spinning, static_cast<int>(lag.count()));
}

TEST_CASE("the pools of a plan and of this image share the state of the idle workers",
          "[threads]") {
    // With ADM_DISPATCH the plan runs in a tier, which has its own copy of each header static.
    auto& caller = admiral::detail::last_dispatch::of_caller().pool;
    caller.store(0);
    auto x = make_input<double>(64 * 512, 0xB175u);
    admiral::plan<double>({64, 512}, admiral::options{2}).forward(x.data());
    REQUIRE(caller.load() != 0);
}

TEST_CASE("the workers of a pool sleep when their caller goes to a pool that needs their cpus",
          "[threads][spin]") {
    // Two pools of `cpus` threads, as a caller with one plan per axis has. The chunks of the
    // second hold their threads until the workers of the first are asleep. Without the handover
    // the first pool spins kSpinTime on the cpus of the second. Two pools of 2 leave cpus free:
    // there the worker of the first pool spins through the dispatch of the second.
    using clk = std::chrono::steady_clock;
    using admiral::detail::awake_pool_workers;
    using admiral::detail::caller_domain;
    using admiral::detail::kSpinTime;
    using admiral::detail::pool_topo_row;
    std::thread([] {}).join(); // see the large-width test above
    const std::size_t P = admiral::detail::resolve_nthreads(0);
    if (P < 4)
        SKIP("under 4 cpus two pools of 2 are crowded");
    const std::size_t l3 = caller_domain(&pool_topo_row::l3).cores;
    const std::size_t cpus = l3 >= 4 ? l3 : P;
    const auto empty = [](std::size_t, std::size_t, std::size_t) {};
    // The time from the dispatch of `next` to the sleep of the workers of `first`, in us, at
    // most `limit`; negative when `next` started too late to decide.
    const auto handover = [&](admiral::detail::thread_pool& first,
                              admiral::detail::thread_pool& next, clk::duration limit) {
        const std::size_t w = next.size();
        next.rest(); // else its workers that still spin from the last round crowd `first`
        first.parallel_for(first.size(), empty); // wakes the workers that sleep
        first.parallel_for(first.size(), empty);
        const auto t0 = clk::now();
        std::atomic<std::size_t> inside{0};
        std::atomic<bool> done{false};
        clk::duration started{}, slept{};
        next.parallel_for(w, [&](std::size_t, std::size_t, std::size_t tid) {
            inside.fetch_add(1);
            if (tid != w - 1) {
                while (!done.load())
                    std::this_thread::yield();
                return;
            }
            while (inside.load() < w)
                std::this_thread::yield();
            started = clk::now() - t0;
            while (awake_pool_workers().load() > w - 1 && clk::now() - t0 < limit)
                std::this_thread::yield();
            slept = clk::now() - t0;
            done.store(true);
        });
        return started < kSpinTime / 4 ? std::chrono::duration<double, std::micro>(slept).count()
                                       : -1.0;
    };
    const auto best = [&](std::size_t width, clk::duration limit, bool longest) {
        admiral::detail::thread_pool a(width), b(width);
        double t = -1.0;
        for (int k = 0; k < 10; ++k)
            if (const double us = handover(a, b, limit); us >= 0)
                t = t < 0 ? us : longest ? std::max(t, us) : std::min(t, us);
        return t;
    };
    const double wide = best(cpus, std::chrono::seconds(2), false);
    if (wide < 0)
        SKIP("each dispatch of the second pool started too late to decide");
    REQUIRE(wide < 500.0);
    const double narrow = best(2, kSpinTime / 2, true);
    REQUIRE((narrow < 0 || narrow >= 500.0));
    std::printf("handover: two pools of %zu on %zu cpus: the first sleeps %.0f us after its last "
                "dispatch, best of 10; two pools of 2: it spins %.0f us%s\n",
                cpus, cpus, wide, narrow,
                wide < 0 || narrow < 0 ? " (negative: slow dispatches decide nothing)" : "");
    REQUIRE(awake_pool_workers().load() == 0); // the count drops at each join
}

TEST_CASE("cold large-route verdict: the priced law against the line work, per length",
          "[threads][large][cold]") {
    // Over the 5-smooth lengths of [2^15, 2^20], a cold plan takes the large route if and only if
    // the warm plan does and the priced law, with the line work as the time to beat, threads.
    // A set width has no verdict: a cold plan of width 2 takes the large route if and only if
    // the warm plan of width 2 does and the bytes are more than half the L2. The counts say
    // which clause decided a length on this host: a clause that decides no length is not
    // tested here. Under the L2 the verdict prices twice the large work.
    using PI = admiral::detail::plan_impl<double>;
    using admiral::detail::pool_price;
    using admiral::detail::resolve_nthreads;
    constexpr auto large_route = PI::route_kind::four_step_large;
    std::size_t large = 0, verdict = 0, baseline = 0, l2 = 0, guard = 0, first_large2 = 0;
    for (std::size_t n = std::size_t{1} << 15; n <= std::size_t{1} << 20; ++n) {
        std::size_t m = n;
        for (const std::size_t p : {std::size_t{2}, std::size_t{3}, std::size_t{5}})
            while (m % p == 0)
                m /= p;
        if (m != 1)
            continue;
        const std::size_t bytes = n * sizeof(std::complex<double>);
        const bool pays = admiral::detail::per_call_pool_pays(bytes);
        INFO("n " << n << " bytes " << bytes);
        const PI warm2(n, true, 2, nullptr, admiral::effort::estimate, false, nullptr,
                       pool_price::warm);
        const PI cold2(n, true, 2, nullptr, admiral::effort::estimate, false, nullptr,
                       pool_price::cold);
        guard += warm2.route() == large_route && !pays;
        if (first_large2 == 0 && warm2.route() == large_route)
            first_large2 = n;
        REQUIRE((cold2.route() == large_route) == (warm2.route() == large_route && pays));
        const PI warm(n, true, 0, nullptr, admiral::effort::estimate, false, nullptr,
                      pool_price::warm);
        if (warm.route() != large_route)
            continue;
        ++large;
        const double w = PI::cold_work_cyc(n);
        const double line = admiral::detail::line_work_cyc<double>(n);
        REQUIRE(w == (bytes < admiral::detail::cpu_cache().l2 ? 2.0 : 1.0) * PI::large_work_cyc(n));
        const bool threads = resolve_nthreads(0, n, 2, w, 0, bytes, line) > 1;
        verdict += pays && !threads;
        baseline += pays && !threads && resolve_nthreads(0, n, 2, w, 0, bytes) > 1;
        l2 += pays && !threads &&
              resolve_nthreads(0, n, 2, PI::large_work_cyc(n), 0, bytes, line) > 1;
        const PI cold(n, true, 0, nullptr, admiral::effort::estimate, false, nullptr,
                      pool_price::cold);
        INFO("law threads " << threads);
        REQUIRE((cold.route() == large_route) == threads);
    }
    // One line for scripts: lengths on the warm large route, lengths the priced law decided
    // above half the L2, lengths of those that the line work as the time to beat decided, lengths
    // of those that the doubled work under the L2 decided, and lengths that half the L2 kept off
    // the large route at width 2.
    std::printf("cold-verdict large=%zu verdict=%zu baseline=%zu l2=%zu guard=%zu\n", large,
                verdict, baseline, l2, guard);
    if (verdict == 0)
        std::printf("cold-verdict verdict untested: the priced law threads at each warm "
                    "large-route length above half the L2\n");
    if (l2 == 0)
        std::printf("cold-verdict l2 untested: the large work alone gives each verdict here\n");
    if (guard == 0 && first_large2 == 0)
        std::printf("cold-verdict guard untested: no length takes the large route at width 2\n");
    else if (guard == 0)
        std::printf("cold-verdict guard untested: the first width-2 large-route length %zu has "
                    "%zu bytes, above half the L2 (%zu)\n",
                    first_large2, first_large2 * sizeof(std::complex<double>),
                    std::size_t(admiral::detail::cpu_cache().l2) / 2);
    REQUIRE(large != 0); // the verdict clause ran on at least one length
}

TEST_CASE("a plan follows the state of its pool: cold first run, warm later runs",
          "[threads][large][staged]") {
    using PI = admiral::detail::plan_impl<double>;
    using admiral::detail::pool_price;
    std::thread([] {}).join(); // see the test above
        // A length that the priced law keeps serial and the warm plan threads on the large route.
        // The free law alone does not choose it: the large route needs more bytes on a wider host.
        // The laws choose it, not the plan: a plan that ignores the cold price fails below. In a
        // dispatch build this file computes the law of the floor tier, and plan<double> runs the
        // tier of the host. Their widths differ, so there the length is one that the half-L2 guard
        // keeps serial in each tier, and the width of run 2 is checked against no law.
#ifdef ADM_DISPATCH
    constexpr bool same_tier = false;
#else
    constexpr bool same_tier = true;
#endif
    const auto free_nt = [](std::size_t c) { return PI::large_width(c); };
    const auto warm_large = [](std::size_t c) {
        return PI(c, true, 0, nullptr, admiral::effort::estimate, false, nullptr, pool_price::warm)
                   .route() == PI::route_kind::four_step_large;
    };
    std::size_t n = 0;
    for (std::size_t c = std::size_t{1} << 15; c <= std::size_t{1} << 22 && n == 0; c <<= 1)
        if (admiral::detail::resolve_nthreads(0, c, PI::kLargeDispatches, PI::cold_work_cyc(c), 0,
                                              c * sizeof(std::complex<double>),
                                              admiral::detail::line_work_cyc<double>(c)) == 1 &&
            free_nt(c) > 1 &&
            (same_tier || !admiral::detail::per_call_pool_pays(c * sizeof(std::complex<double>))) &&
            warm_large(c))
            n = c;
    if (n == 0)
        SKIP("no length is serial at the cold price and threaded at the warm price here");
    const std::size_t warm_nt = free_nt(n);
    {
        const PI cold(n, true, 0, nullptr, admiral::effort::estimate, false, nullptr,
                      pool_price::cold);
        REQUIRE(cold.route() != PI::route_kind::four_step_large);
        REQUIRE(cold.wants_warm());
    }
    const auto in = make_input<double>(n, 0xC01Du);
    std::vector<std::complex<double>> ref(n), out(n);
    admiral::plan<double>(n, admiral::options{1}).forward(in.data(), ref.data());
    double scale = 0.0;
    for (const auto& v : ref)
        scale = std::max(scale, std::abs(v));
    std::vector<std::complex<double>> ref_inv(n);
    admiral::plan<double>(n, admiral::options{1}).inverse(ref.data(), ref_inv.data());
    double scale_inv = 0.0;
    for (const auto& v : ref_inv)
        scale_inv = std::max(scale_inv, std::abs(v));
    const auto spawned_since = [](const std::vector<int>& before) {
        const auto now = live_tids();
        std::vector<int> fresh;
        std::set_difference(now.begin(), now.end(), before.begin(), before.end(),
                            std::back_inserter(fresh));
        return fresh.size();
    };
    for (const admiral::effort eff : {admiral::effort::estimate, admiral::effort::fast}) {
        INFO("n " << n << " warm width " << warm_nt << " effort " << static_cast<int>(eff));
        const auto before = live_tids();
        const admiral::plan<double> p(n, admiral::options{0, eff});
        std::size_t warm_workers = 0;
        for (int run = 0; run < 3; ++run) {
            std::fill(out.begin(), out.end(), std::complex<double>{});
            p.forward(in.data(), out.data());
            // Run 0 has no pool and starts none. Run 1 starts the warm pool. Run 2 keeps it.
            const std::size_t spawned = spawned_since(before);
            if (run == 0)
                REQUIRE(spawned == 0);
            if (run == 1)
                REQUIRE(spawned > 0);
            if (run == 1)
                warm_workers = spawned;
            if (run == 2)
                REQUIRE(spawned == warm_workers);
            if (same_tier && run != 0)
                REQUIRE(spawned == warm_nt - 1);
            double err = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                err = std::max(err, std::abs(out[i] - ref[i]));
            REQUIRE(err <= 1e-12 * scale);
        }
        // The inverse half stages on its own slot. Its cold form borrows the scratch arena of
        // the forward cold form, and its warm form that of its own cold form.
        const auto before_inv = live_tids();
        for (int run = 0; run < 3; ++run) {
            std::fill(out.begin(), out.end(), std::complex<double>{});
            p.inverse(ref.data(), out.data());
            const std::size_t spawned = spawned_since(before_inv);
            if (run == 0)
                REQUIRE(spawned == 0);
            if (run != 0)
                REQUIRE(spawned == warm_workers);
            double err = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                err = std::max(err, std::abs(out[i] - ref_inv[i]));
            REQUIRE(err <= 1e-12 * scale_inv);
        }
    }
    // Concurrent first runs: some take the cold form while another builds the warm form.
    for (int rep = 0; rep < 20; ++rep) {
        const admiral::plan<double> p(n, admiral::options{});
        std::vector<std::vector<std::complex<double>>> outs(4,
                                                            std::vector<std::complex<double>>(n));
        std::vector<std::thread> callers;
        for (auto& o : outs)
            callers.emplace_back([&p, &in, &o] {
                for (int run = 0; run < 2; ++run)
                    p.forward(in.data(), o.data());
            });
        for (auto& t : callers)
            t.join();
        for (const auto& o : outs) {
            double err = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                err = std::max(err, std::abs(o[i] - ref[i]));
            REQUIRE(err <= 1e-12 * scale);
        }
    }
    // A set width does not stage: the first run has the pool.
    {
        const auto before = live_tids();
        const admiral::plan<double> p(n, admiral::options{warm_nt});
        p.forward(in.data(), out.data());
        REQUIRE(spawned_since(before) == warm_nt - 1);
    }
    // The user has no thread left at run 1, so the warm pool does not start: the plan keeps its
    // cold form.
    {
        const admiral::plan<double> p(n, admiral::options{});
        p.forward(in.data(), out.data());
        std::fill(out.begin(), out.end(), std::complex<double>{});
        rlimit limit{};
        REQUIRE(getrlimit(RLIMIT_NPROC, &limit) == 0);
        const rlimit none{1, limit.rlim_max};
        REQUIRE(setrlimit(RLIMIT_NPROC, &none) == 0);
        bool refused = false, ran = false;
        try {
            std::thread([] {}).join();
        } catch (const std::system_error&) {
            refused = true;
        }
        try {
            p.forward(in.data(), out.data());
            ran = true;
        } catch (const std::exception&) {
        }
        REQUIRE(setrlimit(RLIMIT_NPROC, &limit) == 0);
        if (!refused)
            std::printf("staged: this user has no thread limit, so the refused pool is untested\n");
        REQUIRE(ran);
        double err = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            err = std::max(err, std::abs(out[i] - ref[i]));
        REQUIRE(err <= 1e-12 * scale);
    }
}

TEST_CASE("a staged plan rests its cold pool before it starts the warm pool",
          "[threads][large][staged]") {
    // The kernel starts each new thread on an idle cpu. Cold workers that still spin make two
    // warm workers share a cpu. A watcher reads /proc during run 2, which builds the warm
    // form and its pool: when the first warm worker shows, each cold worker sleeps (state S).
    // Without the rest the cold workers spin (state R), if run 2 starts the warm pool within
    // kSpinTime of run 1. The plan runs in the library, whose count of awake workers this
    // image does not see. A shape counts if its cold form has a pool and its warm form another
    // width or route: the pool of the large route (rank 1) or the batch pool (rank 2).
    using clk = std::chrono::steady_clock;
    std::thread([] {}).join(); // see the large-width test above
    const auto since = [](const std::vector<int>& before) {
        const auto now = live_tids();
        std::vector<int> fresh;
        std::set_difference(now.begin(), now.end(), before.begin(), before.end(),
                            std::back_inserter(fresh));
        return fresh;
    };
    const auto running = [](const std::vector<int>& tids) {
        std::size_t r = 0;
        for (const int tid : tids) {
            std::ifstream f("/proc/self/task/" + std::to_string(tid) + "/stat");
            std::string stat;
            std::getline(f, stat);
            const auto close = stat.rfind(") ");
            r += close != std::string::npos && stat[close + 2] == 'R';
        }
        return r;
    };
    std::vector<std::vector<std::size_t>> shapes;
    for (std::size_t n = std::size_t{1} << 15; n <= std::size_t{1} << 21; n <<= 1)
        shapes.push_back({n});
    for (std::size_t n = 128; n <= 1024; n <<= 1)
        shapes.push_back({n, n});
    std::size_t tested[3] = {}, in_spin = 0;
    for (const auto& shape : shapes) {
        const std::size_t n = shape.size() == 1 ? shape[0] : shape[0] * shape[1];
        const auto in = make_input<double>(n, 0x5EEDu);
        std::vector<std::complex<double>> out(n);
        const auto before = live_tids();
        const admiral::plan<double> p(admiral::span<const std::size_t>(shape.data(), shape.size()),
                                      admiral::options{});
        p.forward(in.data(), out.data());
        const auto t1 = clk::now();
        const auto cold = since(before);
        if (cold.empty())
            continue;
        std::atomic<bool> started{false}, done{false};
        std::size_t spinning = 0; // the cold workers in state R when the first warm one shows
        double seen_us = -1.0;
        std::thread watch([&] {
            const auto base = live_tids();
            started.store(true, std::memory_order_release);
            while (!done.load(std::memory_order_acquire))
                if (!since(base).empty()) {
                    spinning = running(cold);
                    seen_us = std::chrono::duration<double, std::micro>(clk::now() - t1).count();
                    return;
                }
        });
        while (!started.load(std::memory_order_acquire)) {
        }
        const auto after_cold = live_tids();
        p.forward(in.data(), out.data());
        done.store(true, std::memory_order_release);
        watch.join();
        const auto warm = since(after_cold);
        if (warm.empty())
            continue;
        INFO("rank " << shape.size() << ", " << n << " elements: first warm worker seen " << seen_us
                     << " us after run 1");
        REQUIRE(seen_us >= 0.0);
        REQUIRE(spinning == 0);
        const bool spin = seen_us < 800.0;
        std::printf("staged-rest: rank %zu, %zu elements, %zu cold and %zu warm workers; at the "
                    "first warm worker (%.0f us after run 1) %zu cold workers spin%s\n",
                    shape.size(), n, cold.size(), warm.size(), seen_us, spinning,
                    spin ? "" : " (after the cold spin: no test of the rest)");
        ++tested[shape.size()];
        in_spin += spin;
    }
    if (tested[1] + tested[2] == 0)
        SKIP("no shape here has a cold pool and another warm form");
    std::printf("staged-rest: %zu rank-1 and %zu rank-2 shapes staged; %zu start the warm pool "
                "within the cold spin\n",
                tested[1], tested[2], in_spin);
}
#endif // __linux__

TEST_CASE("pool pinning: mapping, and the pin flag pins spawned workers only",
          "[threads][poolpin]") {
    using admiral::detail::pool_topo_row;
    using V = std::vector<std::size_t>;
    using R = std::vector<pool_topo_row>;
    const auto map = [](const R& t) { return admiral::detail::pool_pin_list(t); };
    // Rows are (cpu, socket, core); cpus 16/17 sit behind cores 0/1 here.
    CHECK(map({{0, 0, 0}, {1, 0, 1}, {2, 0, 2}, {3, 0, 3}, {16, 0, 0}, {17, 0, 1}}) ==
          V{0, 1, 2, 3}); // SMT siblings collapse
    CHECK(map({{16, 0, 0}, {2, 0, 2}, {0, 0, 0}, {17, 0, 1}, {3, 0, 3}, {1, 0, 1}}) ==
          V{0, 1, 2, 3}); // unsorted input
    CHECK(map({{16, 1, 0}, {0, 0, 0}, {17, 1, 1}, {1, 0, 1}, {2, 0, 2}, {3, 0, 3}}) ==
          V{0, 1, 2, 3, 16, 17}); // 2nd socket: no collapse
    CHECK(map({{1, 0, 1}, {3, 0, 3}, {17, 1, 1}}) == V{1, 3, 17}); // sparse mask composes
    CHECK(map({}).empty());                                         // empty mask

#if defined(__linux__)
    {
        // Rows are (cpu, socket, core, l3, node): L3 0 holds cores 0-3, with cpus 16/17 the
        // siblings of cores 0/1; L3 1 holds cores 4-5; node 0 holds both L3s, node 1 cores 6-7.
        const R rows{{0, 0, 0, 0, 0}, {1, 0, 1, 0, 0}, {2, 0, 2, 0, 0}, {3, 0, 3, 0, 0},
                     {4, 0, 4, 1, 0}, {5, 0, 5, 1, 0}, {6, 0, 6, 2, 1}, {7, 0, 7, 2, 1},
                     {16, 0, 0, 0, 0}, {17, 0, 1, 0, 0}};
        const auto dom_is = [](const admiral::detail::cpu_domain& d, std::size_t cores,
                               std::initializer_list<int> cpus) {
            cpu_set_t want;
            CPU_ZERO(&want);
            for (const int c : cpus)
                CPU_SET(static_cast<std::size_t>(c), &want);
            return d.cores == cores && CPU_EQUAL(&d.cpus, &want);
        };
        using admiral::detail::domain_of;
        constexpr auto L3 = &pool_topo_row::l3;
        constexpr auto node = &pool_topo_row::node;
        CHECK(dom_is(domain_of(rows, 1, L3), 4, {0, 1, 2, 3}));   // one cpu per core
        CHECK(dom_is(domain_of(rows, 17, L3), 4, {0, 17, 2, 3}));  // the caller keeps its sibling
        CHECK(dom_is(domain_of(rows, 16, L3), 4, {16, 1, 2, 3}));
        CHECK(dom_is(domain_of(rows, 5, L3), 2, {4, 5}));
        CHECK(dom_is(domain_of(rows, 17, node), 6, {0, 17, 2, 3, 4, 5}));
        CHECK(dom_is(domain_of(rows, 7, node), 2, {6, 7}));
        CHECK(domain_of(rows, 9, L3).cores == 0);  // caller cpu not in the rows
        CHECK(domain_of(R{{0, 0, 0, 0}, {1, 0, 1, 0}}, 1, L3).cores == 0);  // one L3 holds all
        CHECK(domain_of(R{{0, 0, 0, -1}, {1, 0, 1, 0}}, 0, L3).cores == 0);  // unknown L3
        CHECK(domain_of(R{{0, 0, 0, 0, -1}, {1, 0, 1, 0, 1}}, 0, node).cores == 0);  // unknown
        // A node over two sockets (core_id 0 on each) confines nothing.
        CHECK(domain_of(R{{0, 0, 0, 0, 0}, {1, 1, 0, 1, 0}, {2, 1, 1, 1, 1}}, 0, node).cores == 0);

        // The L3 of each worker of a node pool: contiguous ranges in proportion to the cores of
        // each L3, the L3 of the caller last.
        using admiral::detail::pool_worker_l3s;
        const auto l3s_are = [](const std::vector<cpu_set_t>& got,
                                std::initializer_list<std::initializer_list<int>> want) {
            if (got.size() != want.size())
                return false;
            std::size_t t = 0;
            for (const auto& cpus : want) {
                cpu_set_t w;
                CPU_ZERO(&w);
                for (const int c : cpus)
                    CPU_SET(static_cast<std::size_t>(c), &w);
                if (!CPU_EQUAL(&got[t++], &w))
                    return false;
            }
            return true;
        };
        // Rome-like: node 0 holds 4 L3s of 4 cores (cpus 0-15), node 1 one L3 (cpus 16-19).
        R rome;
        for (std::size_t c = 0; c < 20; ++c)
            rome.push_back(
                {c, 0, static_cast<long long>(c), static_cast<long long>(c / 4), c < 16 ? 0 : 1});
        const auto rn = domain_of(rome, 5, node);
        REQUIRE(rn.cores == 16);
        const std::initializer_list<int> a{0, 1, 2, 3}, b{4, 5, 6, 7}, c{8, 9, 10, 11},
            d{12, 13, 14, 15};
        CHECK(l3s_are(pool_worker_l3s(rome, rn, 5, 16),
                      {a, a, a, a, c, c, c, c, d, d, d, d, b, b, b}));    // caller in L3 1: last
        CHECK(l3s_are(pool_worker_l3s(rome, rn, 5, 6), {a, c, c, d, b})); // 6 chunks of 16 cores
        // The start cpu of each worker: the lowest of its L3 that the caller and earlier
        // workers leave, -1 when none is left.
        using admiral::detail::pool_worker_starts;
        using S = std::vector<long long>;
        CHECK(pool_worker_starts(rome, pool_worker_l3s(rome, rn, 5, 16), 5) ==
              S{0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 4, 6, 7});
        const auto sets = [](std::initializer_list<std::initializer_list<int>> want) {
            std::vector<cpu_set_t> out;
            for (const auto& cpus : want) {
                cpu_set_t w;
                CPU_ZERO(&w);
                for (const int k : cpus)
                    CPU_SET(static_cast<std::size_t>(k), &w);
                out.push_back(w);
            }
            return out;
        };
        CHECK(pool_worker_starts(rome, sets({a, a, a, a}), 1) == S{0, 2, 3, -1}); // none left
        CHECK(pool_worker_starts(rome, {}, 5).empty());
        CHECK(pool_worker_l3s(rome, domain_of(rome, 5, L3), 5, 4).empty()); // one L3
        CHECK(pool_worker_l3s(rome, rn, 17, 16).empty()); // the caller outside the domain
        R blind = rome;
        blind[9].l3 = -1;
        CHECK(pool_worker_l3s(blind, domain_of(rome, 5, node), 5, 16).empty()); // unknown L3
        // Unequal L3s: 2 cores and 6; 8 chunks give 2 and 6.
        const R odd{{0, 0, 0, 0, 0}, {1, 0, 1, 0, 0}, {2, 0, 2, 1, 0},
                    {3, 0, 3, 1, 0}, {4, 0, 4, 1, 0}, {5, 0, 5, 1, 0},
                    {6, 0, 6, 1, 0}, {7, 0, 7, 1, 0}, {8, 0, 8, 2, 1}};
        const std::initializer_list<int> s2{0, 1}, s6{2, 3, 4, 5, 6, 7};
        CHECK(l3s_are(pool_worker_l3s(odd, domain_of(odd, 7, node), 7, 8),
                      {s2, s2, s6, s6, s6, s6, s6}));
        // SMT: the domain holds one cpu per core, the caller its own sibling (17).
        CHECK(l3s_are(pool_worker_l3s(rows, domain_of(rows, 17, node), 17, 6),
                      {{4, 5}, {4, 5}, {0, 17, 2, 3}, {0, 17, 2, 3}, {0, 17, 2, 3}}));
        CHECK(pool_worker_starts(rows, pool_worker_l3s(rows, domain_of(rows, 17, node), 17, 6),
                                 17) == S{4, 5, 0, 2, 3}); // not 17, the caller
        // Nearest nodes: 2 sockets of 2 nodes of 2 L3s of 2 cores (cpus 0-15, L3 = cpu / 2,
        // node = cpu / 4, socket = cpu / 8, core ids repeat in each socket); from node 1 the
        // distance is 10 to itself, 12 to node 0, 32 to nodes 2 and 3.
        R host;
        for (std::size_t k = 0; k < 16; ++k)
            host.push_back({k, static_cast<long long>(k / 8), static_cast<long long>(k % 8),
                            static_cast<long long>(k / 2), static_cast<long long>(k / 4)});
        using admiral::detail::nearest_nodes;
        const std::vector<int> from1{12, 10, 32, 32};
        CHECK(dom_is(nearest_nodes(host, 5, 5, from1), 8, {0, 1, 2, 3, 4, 5, 6, 7}));
        CHECK(dom_is(nearest_nodes(host, 5, 9, from1), 12, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}));
        CHECK(dom_is(nearest_nodes(host, 5, 16, from1), 16,
                     {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15})); // (socket, core)
        CHECK(nearest_nodes(host, 5, 17, from1).cores == 0); // wider than the host
        CHECK(nearest_nodes(host, 5, 5, std::vector<int>{12, 10, 32}).cores == 0); // no distance
        CHECK(nearest_nodes(host, 21, 5, from1).cores == 0); // the caller outside the rows
        R lost = host;
        lost[3].node = -1;
        CHECK(nearest_nodes(lost, 5, 5, from1).cores == 0); // unknown node
        // The node of the caller comes first, also at a tie of distance.
        CHECK(dom_is(nearest_nodes(host, 5, 3, std::vector<int>{10, 10, 32, 32}), 4, {4, 5, 6, 7}));
        // SMT: one cpu per core, the caller its own sibling (17).
        CHECK(dom_is(nearest_nodes(rows, 17, 7, std::vector<int>{10, 12}), 8,
                     {0, 17, 2, 3, 4, 5, 6, 7}));
        // The distance orders the nodes, not the id: from node 2, node 3 comes before node 0.
        CHECK(dom_is(nearest_nodes(host, 9, 5, std::vector<int>{32, 32, 10, 12}), 8,
                     {8, 9, 10, 11, 12, 13, 14, 15}));
        // The L3 map over two nodes: the L3 of the caller (cpus 4-5) takes the last range.
        CHECK(l3s_are(pool_worker_l3s(host, nearest_nodes(host, 5, 8, from1), 5, 8),
                      {{0, 1}, {0, 1}, {2, 3}, {2, 3}, {6, 7}, {6, 7}, {4, 5}}));
    }
    using admiral::detail::pool_pin_cpus;
    using admiral::detail::thread_pool;
    cpu_set_t ambient;
    REQUIRE(sched_getaffinity(0, sizeof ambient, &ambient) == 0);
    cpu_set_t rec[2];
    int rc[2] = {0, 0};
    const auto record = [&](std::size_t, std::size_t, std::size_t tid) {
        rc[tid] = sched_getaffinity(0, sizeof rec[tid], &rec[tid]);  // per-tid slot: no race
    };
    const std::vector<std::size_t>& pins = pool_pin_cpus();  // oracle mapping
    if (pins.empty()) {
        // Unreadable topology or no pinnable core in the affinity mask: nothing to pin the
        // one spawned worker below to (pool(2,...) spawns nthreads-1 == 1 worker), so the
        // exact-affinity check cannot run on this host.
        WARN("pool pinning unavailable here (pool_pin_cpus() reports "
             << pins.size() << " cores); skipped the pinned-mask check");
    } else {
        thread_pool pool(2, true);
        pool.parallel_for(2, record);
        cpu_set_t want;
        CPU_ZERO(&want);
        CPU_SET(pins[0], &want);
        REQUIRE(CPU_EQUAL_S(sizeof rec[0], &rec[0], &want));     // worker 0 -> entry 0
        REQUIRE(CPU_EQUAL_S(sizeof rec[1], &rec[1], &ambient));  // caller unmoved
        WARN("pinned-mask check ran: worker 0 landed on pool_pin_cpus()[0], caller mask unmoved");
    }
    {
        // Unpinned pool: a worker gets the L3 mask of the caller when that L3 holds the pool and
        // not every allowed cpu, else the ambient mask. The caller gets its mask back.
        const admiral::detail::cpu_domain dom = admiral::detail::caller_domain(&pool_topo_row::l3);
        thread_pool pool(2, false);
        pool.parallel_for(2, record);
        const bool confined = dom.cores >= 2;
        REQUIRE(CPU_EQUAL_S(sizeof rec[0], &rec[0], confined ? &dom.cpus : &ambient));
        REQUIRE(CPU_EQUAL_S(sizeof rec[1], &rec[1], &ambient));
        if (confined) {
            REQUIRE(CPU_COUNT(&dom.cpus) < CPU_COUNT(&ambient));
            // Every cpu of the domain reports the L3 id of the caller.
            const auto l3_of = [](int cpu) {
                long long id = -1;
                std::ifstream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                              "/cache/index3/id") >> id;
                return id;
            };
            const long long mine = l3_of(sched_getcpu());
            REQUIRE(mine >= 0);
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(static_cast<std::size_t>(c), &dom.cpus))
                    REQUIRE(l3_of(c) == mine);
            WARN("confined-mask check ran: worker 0 took the " << CPU_COUNT(&dom.cpus)
                                                               << "-cpu L3 domain of the caller");
        } else {
            WARN("one L3 holds the allowed cpus here: the confined-mask check did not run");
        }
    }
    // The masks of the spawned workers of a pool of nt.
    const auto worker_masks = [](std::size_t nt, bool cold = false, bool near_nodes = true) {
        std::vector<cpu_set_t> got(nt - 1);
        std::vector<int> rcw(nt - 1, -1);
        thread_pool pool(nt, false, cold, near_nodes);
        pool.parallel_for(nt, [&](std::size_t, std::size_t, std::size_t tid) {
            if (tid + 1 < nt)
                rcw[tid] = sched_getaffinity(0, sizeof got[tid], &got[tid]);
        });
        for (const int r : rcw)
            REQUIRE(r == 0);
        return got;
    };
    // The worker masks of a pool confined to `cpus`: each the cpus of one L3 of them, the L3s in
    // contiguous ranges of workers, at most one worker per core. Returns the L3s of `cpus`; with
    // fewer than 2 it checks nothing.
    const auto l3_ranges = [](const cpu_set_t& cpus, const std::vector<cpu_set_t>& got) {
        std::vector<std::pair<long long, cpu_set_t>> l3s;
        for (const pool_topo_row& r : admiral::detail::topology_rows()) {
            if (!CPU_ISSET(r.cpu, &cpus))
                continue;
            auto it = std::find_if(l3s.begin(), l3s.end(),
                                   [&](const auto& e) { return e.first == r.l3; });
            if (it == l3s.end()) {
                l3s.push_back({r.l3, {}});
                it = l3s.end() - 1;
            }
            CPU_SET(r.cpu, &it->second);
        }
        if (l3s.size() < 2)
            return l3s.size();
        std::vector<long long> seq;
        std::vector<std::size_t> per(l3s.size(), 0);
        for (const cpu_set_t& g : got) {
            const auto it = std::find_if(l3s.begin(), l3s.end(), [&](const auto& e) {
                return CPU_EQUAL_S(sizeof e.second, &e.second, &g);
            });
            REQUIRE(it != l3s.end()); // the mask of the worker is the domain cpus of one L3
            ++per[static_cast<std::size_t>(it - l3s.begin())];
            if (seq.empty() || seq.back() != it->first) {
                REQUIRE(std::find(seq.begin(), seq.end(), it->first) == seq.end());
                seq.push_back(it->first);
            }
        }
        for (std::size_t g = 0; g < l3s.size(); ++g)
            REQUIRE(per[g] <= static_cast<std::size_t>(CPU_COUNT(&l3s[g].second)));
        return l3s.size();
    };
    {
        // A pool wider than the L3 of the caller gets the mask of its NUMA node when that node
        // holds the pool and not every allowed cpu, else the nearest nodes (the block below) or
        // the ambient mask. In a node of several L3s each worker takes one, in contiguous ranges.
        const admiral::detail::cpu_domain l3 = admiral::detail::caller_domain(&pool_topo_row::l3);
        const admiral::detail::cpu_domain node =
            admiral::detail::caller_domain(&pool_topo_row::node);
        const std::size_t nt = std::max<std::size_t>(l3.cores + 1, 2);
        const bool confined = node.cores >= nt;
        const bool wider =
            !confined && node.cores != 0 && admiral::detail::caller_nodes(nt).cores != 0;
        const std::vector<cpu_set_t> got = worker_masks(nt);
        const std::size_t nl3 = confined ? l3_ranges(node.cpus, got) : 0;
        if (nl3 >= 2) {
            // A cold pool lives for one transform: its workers keep the node, no L3 map.
            for (const cpu_set_t& g : worker_masks(nt, true))
                REQUIRE(CPU_EQUAL(&g, &node.cpus));
            WARN("node-L3 check ran: a pool of " << nt << " in a node of " << nl3
                                                 << " L3s; a cold pool keeps the node");
        } else if (!wider) {
            for (const cpu_set_t& g : got)
                REQUIRE(CPU_EQUAL_S(sizeof g, &g, confined ? &node.cpus : &ambient));
        }
        if (confined) {
            REQUIRE(CPU_COUNT(&node.cpus) < CPU_COUNT(&ambient));
            WARN("node-mask check ran: a pool of " << nt << " took the " << CPU_COUNT(&node.cpus)
                                                  << "-cpu NUMA node of the caller");
        } else {
            WARN("the node of the caller holds the allowed cpus or not " << nt
                                                                         << " cores here: the "
                                                                            "node-mask check did "
                                                                            "not run");
        }
    }
    {
        // In a node of several L3s each thread of a node pool starts on a cpu of its own: a worker
        // that takes its L3 once it runs moves to a cpu that the kernel does not balance, and two
        // workers share it for the life of a short pool. Best of 3 pools, so that one busy
        // cpu does not decide it.
        const auto l3 = admiral::detail::caller_domain(&pool_topo_row::l3);
        const auto node = admiral::detail::caller_domain(&pool_topo_row::node);
        const std::size_t nt = node.cores / 2;
        std::vector<long long> ids;
        for (const pool_topo_row& r : admiral::detail::topology_rows())
            if (CPU_ISSET(r.cpu, &node.cpus) &&
                std::find(ids.begin(), ids.end(), r.l3) == ids.end())
                ids.push_back(r.l3);
        if (node.cores == 0 || nt <= l3.cores || ids.size() < 2) {
            WARN("no node of several L3s holds a pool wider than an L3 here: the start-cpu check "
                 "did not run");
        } else {
            std::size_t best = nt;
            for (int k = 0; k < 3 && best != 0; ++k) {
                std::vector<int> cpu(nt, -1);
                thread_pool pool(nt, false);
                pool.parallel_for(nt, [&](std::size_t, std::size_t, std::size_t tid) {
                    cpu[tid] = sched_getcpu();
                });
                std::sort(cpu.begin(), cpu.end());
                const auto distinct =
                    static_cast<std::size_t>(std::unique(cpu.begin(), cpu.end()) - cpu.begin());
                best = std::min(best, nt - distinct);
            }
            REQUIRE(best == 0); // threads that share a cpu, in the best of 3 pools
            WARN("start-cpu check ran: a pool of " << nt << " in a node of " << ids.size()
                                                   << " L3s, each thread on its own cpu");
        }
    }
    {
        // A pool wider than the node of the caller takes the nearest nodes that hold it, and in
        // them each worker the L3 of its chunks.
        const auto node = admiral::detail::caller_domain(&pool_topo_row::node);
        const std::size_t nt = node.cores + 1;
        const auto near = admiral::detail::caller_nodes(nt);
        if (node.cores == 0 || near.cores == 0) {
            WARN("one node holds the allowed cpus, or no nodes hold " << nt
                                                                      << " cores here: the "
                                                                         "nearest-nodes check did "
                                                                         "not run");
        } else {
            const std::vector<cpu_set_t> got = worker_masks(nt);
            for (const cpu_set_t& g : got) {
                cpu_set_t out;
                CPU_AND(&out, &g, &near.cpus);
                REQUIRE(CPU_EQUAL(&out, &g)); // the worker stays in the nearest nodes
            }
            const std::size_t nl3 = l3_ranges(near.cpus, got);
            if (nl3 < 2)
                for (const cpu_set_t& g : got)
                    REQUIRE(CPU_EQUAL(&g, &near.cpus));
            // Each node of the domain is as near to the caller as each node outside it, by the
            // sysfs distance row of the node of the caller (node ids 0 to k-1 here).
            const auto& rows = admiral::detail::topology_rows();
            const auto me = std::find_if(rows.begin(), rows.end(), [](const pool_topo_row& r) {
                return static_cast<int>(r.cpu) == sched_getcpu();
            });
            REQUIRE(me != rows.end());
            std::ifstream f("/sys/devices/system/node/node" + std::to_string(me->node) +
                            "/distance");
            std::vector<int> dist;
            for (int x = 0; f >> x;)
                dist.push_back(x);
            int in = 0, out = std::numeric_limits<int>::max();
            for (const pool_topo_row& r : rows) {
                const int d = dist.at(static_cast<std::size_t>(r.node));
                if (CPU_ISSET(r.cpu, &near.cpus))
                    in = std::max(in, d);
                else
                    out = std::min(out, d);
            }
            REQUIRE(in <= out);
            // Without near_nodes (a rank-2 pool over kNearNodes2dMaxBytes) the pool takes the
            // nodes of every allowed cpu, and each worker the L3 of its chunks; the workers leave
            // the nearest nodes when these do not hold every allowed cpu.
            const auto host = admiral::detail::caller_nodes(admiral::detail::resolve_nthreads(0));
            const std::vector<cpu_set_t> wide = worker_masks(nt, false, false);
            if (host.cores == 0) { // the rows hold fewer cores than the process mask
                for (const cpu_set_t& g : wide)
                    REQUIRE(CPU_EQUAL_S(sizeof g, &g, &ambient));
            } else {
                cpu_set_t all;
                CPU_ZERO(&all);
                for (const cpu_set_t& g : wide)
                    CPU_OR(&all, &all, &g);
                if (l3_ranges(host.cpus, wide) < 2)
                    for (const cpu_set_t& g : wide)
                        REQUIRE(CPU_EQUAL(&g, &host.cpus));
                cpu_set_t in_near;
                CPU_AND(&in_near, &all, &near.cpus);
                REQUIRE(CPU_EQUAL(&in_near, &all) == (host.cores == near.cores));
            }
            WARN("nearest-nodes check ran: a pool of "
                 << nt << " over " << near.cores << " cores, " << nl3 << " L3s, distance " << in
                 << " in, " << out << " out; " << host.cores << " cores in the host");
        }
    }
    REQUIRE((rc[0] | rc[1]) == 0);  // every sched_getaffinity above succeeded
#endif  // __linux__
}

TEST_CASE("options::pin_threads pinned plans reproduce unpinned bits", "[threads][poolpin]") {
    // Pinning is scheduling only: a pinned transform must reproduce the unpinned bits. The
    // batch shape guarantees a pool forms for nthreads=2, so the option-to-pool hop runs.
    const std::vector<std::size_t> shape = {64, 512};
    const auto in = make_input<double>(64 * 512, 0xB175u);
    const admiral::options unpinned{2, admiral::effort::estimate, false};
    const admiral::options pinned{2, admiral::effort::estimate, true};
    auto a = in, b = in;
    admiral::plan<double> pa(shape, unpinned), pb(shape, pinned);
    pa.forward(a.data());
    pb.forward(b.data());
    REQUIRE(a == b);
}

#if defined(__linux__)
TEST_CASE("options::pin_threads reaches the large-route pool on a 1-D plan",
          "[threads][poolpin][large]") {
    // Rank 1 has no outer batch pool (units=1), so the axis's own plan_impl pool is the only
    // pool in play; that is the pool `make_nd_axis_state` used to build unpinned regardless of
    // `opts.pin_threads`. Bits alone (the case above) can't see a scheduling-only bug.
    using admiral::detail::pool_pin_cpus;
    const std::vector<std::size_t>& pins = pool_pin_cpus();
    if (pins.empty()) {
        WARN("pool pinning unavailable here (pool_pin_cpus() reports " << pins.size()
                                                                        << " cores); skipped");
        return;
    }
    // f64 four_step_large is elected from n=2^15 at nthreads=2 on the probed host; 2^20 sits
    // well inside that range regardless of nthreads.
    constexpr std::size_t N = std::size_t{1} << 20;
    const admiral::options opts{2, admiral::effort::estimate, /*pin_threads=*/true};

    const auto before = live_tids();
    admiral::plan<double> p(N, opts);
    std::vector<std::complex<double>> buf(N, std::complex<double>{1.0, 0.0});
    p.forward(buf.data());  // blocks until every worker ran once, past its pin call
    const auto after = live_tids();
    REQUIRE(any_spawned_pinned(before, after));  // the axis pool spawned at least one worker
}
#endif  // __linux__

#if defined(__linux__)
TEST_CASE("options::pin_threads reaches the plan_r2c pool", "[threads][poolpin]") {
    // A plan_r2c builds an nd_real_plan whose pool pins its worker only if the call site
    // forwards opts.pin_threads; bits can't see a scheduling-only bug and each plan here dies
    // after one call, so count pinning syscalls instead of sampling /proc.
    using admiral::detail::pool_pin_cpus;
    if (pool_pin_cpus().empty()) {
        WARN("pool pinning unavailable here (pool_pin_cpus() reports no cores); skipped");
        return;
    }
    // nthreads=2: the plan's pool spawns exactly one worker.
    const std::vector<std::size_t> shape = {64, 512};
    const admiral::options opts{2, admiral::effort::estimate, /*pin_threads=*/true};
    std::vector<double> in(64 * 512, 1.0);
    std::vector<std::complex<double>> spec(64 * (512 / 2 + 1));
    std::vector<double> out(in.size());

    const std::size_t before_fwd = pin_witnesses.load(std::memory_order_relaxed);
    admiral::plan_r2c<double>(shape, opts).forward(in.data(), spec.data());
    REQUIRE(pin_witnesses.load(std::memory_order_relaxed) > before_fwd);

    const std::size_t before_inv = pin_witnesses.load(std::memory_order_relaxed);
    admiral::plan_r2c<double>(shape, opts).inverse(spec.data(), out.data());
    REQUIRE(pin_witnesses.load(std::memory_order_relaxed) > before_inv);
}

TEST_CASE("options::pin_threads reaches the r2c/c2r one-shot pool", "[threads][poolpin]") {
    // A one-shot builds a plan_r2c from its options, so its pool pins its worker only if the
    // one-shot forwards opts.pin_threads. The pool dies with the call, so count pinning
    // syscalls instead of sampling /proc.
    using admiral::detail::pool_pin_cpus;
    if (pool_pin_cpus().empty()) {
        WARN("pool pinning unavailable here (pool_pin_cpus() reports no cores); skipped");
        return;
    }
    const std::vector<std::size_t> shape = {64, 512};
    const admiral::options opts{2, admiral::effort::estimate, /*pin_threads=*/true};
    std::vector<double> in(64 * 512, 1.0);
    std::vector<std::complex<double>> spec(64 * (512 / 2 + 1));
    std::vector<double> out(in.size());

    const std::size_t before_fwd = pin_witnesses.load(std::memory_order_relaxed);
    admiral::forward(in.data(), spec.data(), admiral::span<const std::size_t>(shape), opts);
    REQUIRE(pin_witnesses.load(std::memory_order_relaxed) > before_fwd);

    const std::size_t before_inv = pin_witnesses.load(std::memory_order_relaxed);
    admiral::inverse(spec.data(), out.data(), admiral::span<const std::size_t>(shape), opts);
    REQUIRE(pin_witnesses.load(std::memory_order_relaxed) > before_inv);
}
#endif // __linux__

// ---------------------------------------------------------------------------
// Concurrent-execute safety: two threads on ONE plan with separate buffers
// must produce results identical to single-threaded execution.
// ---------------------------------------------------------------------------

namespace {

// Spin barrier so both threads enter the critical section simultaneously.
struct spin_barrier {
    explicit spin_barrier(int n) : cnt(n) {}
    void arrive() { cnt.fetch_sub(1, std::memory_order_release); }
    void wait()
    {
        // Yield: a bare spin convoys under TSan and oversubscription and livelocks
        // the lazy-build race (68 min hang observed); the yield keeps the entry race.
        while (cnt.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
    std::atomic<int> cnt;
};

// Run body0 and body1 concurrently; both spin until the other is ready.
template<typename B0, typename B1>
void concurrent_pair(B0&& body0, B1&& body1) {
    spin_barrier bar(2);
    std::thread t0([&]{ bar.arrive(); bar.wait(); body0(); });
    std::thread t1([&]{ bar.arrive(); bar.wait(); body1(); });
    t0.join();
    t1.join();
}

} // namespace

TEMPLATE_TEST_CASE("concurrent execute on one plan: correctness at nthreads=1 and nthreads=4",
                   "[threads][concurrent]", float, double) {
    // ---- 1-D c2c (four_step_large at nt=4) ----
    {
        const admiral::detail::large_route_serial_override_scope pin(12 << 20,
                                                                     (16 << 20) - 1);
        constexpr std::size_t N = 1u << 20;
        const auto in0 = make_input<TestType>(N, 0xAAAAu);
        const auto in1 = make_input<TestType>(N, 0xBBBBu);
        const auto tol = forecast_tol<TestType>(N);
        for (std::size_t nt : {std::size_t{1}, std::size_t{4}}) {
            INFO("1-D c2c N=" << N << " nt=" << nt);
            admiral::plan<TestType> p({N}, {nt});
            auto ref0 = in0, ref1 = in1;
            p.forward(ref0.data());
            p.forward(ref1.data());
            auto d0 = in0, d1 = in1;
            concurrent_pair([&]{ p.forward(d0.data()); },
                            [&]{ p.forward(d1.data()); });
            REQUIRE(relerrtwonorm(d0, ref0) < tol);
            REQUIRE(relerrtwonorm(d1, ref1) < tol);
        }
    }

    // ---- N-D c2c ----
    // 64^3 takes heap scratch on a col_dif axis, so the two executes contend for the plan's
    // scratch arena; the repeats make the two executes overlap.
    for (const auto& shape :
         {std::vector<std::size_t>{64, 512}, std::vector<std::size_t>{511, 129},
          std::vector<std::size_t>{64, 64, 64}}) {
        std::size_t Ntot = 1;
        for (const auto e : shape) Ntot *= e;
        const auto in0 = make_input<TestType>(Ntot, 0xCCCCu);
        const auto in1 = make_input<TestType>(Ntot, 0xDDDDu);
        const auto tol = forecast_tol<TestType>(Ntot);
        for (std::size_t nt : {std::size_t{1}, std::size_t{4}}) {
            INFO("N-D c2c rank=" << shape.size() << " Ntot=" << Ntot << " nt=" << nt);
            admiral::plan<TestType> p(shape, {nt});
            auto ref0 = in0, ref1 = in1;
            p.forward(ref0.data());
            p.forward(ref1.data());
            for (int rep = 0; rep < 8; ++rep) {
                auto d0 = in0, d1 = in1;
                concurrent_pair([&]{ p.forward(d0.data()); },
                                [&]{ p.forward(d1.data()); });
                REQUIRE(relerrtwonorm(d0, ref0) < tol);
                REQUIRE(relerrtwonorm(d1, ref1) < tol);
            }
        }
    }

    // ---- plan_r2c (multi-row to exercise tile_scratch_) ----
    {
        const std::vector<std::size_t> shape = {4, 1024};
        const auto tol = forecast_tol<TestType>(4 * 1024);
        for (std::size_t nt : {std::size_t{1}, std::size_t{4}}) {
            INFO("plan_r2c {4,1024} nt=" << nt);
            admiral::plan_r2c<TestType> p(shape, {nt});
            const auto rin0 = make_real_input<TestType>(p.real_size(), 0xEEEEu);
            const auto rin1 = make_real_input<TestType>(p.real_size(), 0xFFFFu);
            std::vector<std::complex<TestType>> ref0(p.cplx_size()), ref1(p.cplx_size());
            p.forward(rin0.data(), ref0.data());
            p.forward(rin1.data(), ref1.data());
            std::vector<std::complex<TestType>> c0(p.cplx_size()), c1(p.cplx_size());
            concurrent_pair([&]{ p.forward(rin0.data(), c0.data()); },
                            [&]{ p.forward(rin1.data(), c1.data()); });
            REQUIRE(relerrtwonorm(c0, ref0) < tol);
            REQUIRE(relerrtwonorm(c1, ref1) < tol);
        }
    }

    // ---- plan_r2r (exercises v_ and spec_ buffers) ----
    {
        constexpr std::size_t N = 512;
        constexpr std::size_t rows = 4;
        const auto tol = forecast_tol<TestType>(N);
        for (std::size_t nt : {std::size_t{1}, std::size_t{4}}) {
            INFO("plan_r2r N=" << N << " rows=" << rows << " nt=" << nt);
            admiral::plan_r2r<TestType> p(N, admiral::r2r_kind::dct2, rows, {nt});
            const std::size_t sz = p.size();
            const auto in0 = make_real_input<TestType>(sz, 0x1111u);
            const auto in1 = make_real_input<TestType>(sz, 0x2222u);
            std::vector<TestType> ref0(sz), ref1(sz), d0(sz), d1(sz);
            p.forward(in0.data(), ref0.data());
            p.forward(in1.data(), ref1.data());
            concurrent_pair([&]{ p.forward(in0.data(), d0.data()); },
                            [&]{ p.forward(in1.data(), d1.data()); });
            REQUIRE(relerrtwonorm(d0, ref0) < tol);
            REQUIRE(relerrtwonorm(d1, ref1) < tol);
        }
    }

    // ---- axis_plan ----
    {
        const std::vector<std::size_t> shape = {16, 512};
        const std::size_t Ntot = 16 * 512;
        const auto tol = forecast_tol<TestType>(512);
        for (std::size_t nt : {std::size_t{1}, std::size_t{4}}) {
            INFO("axis_plan {16,512} axis=0 nt=" << nt);
            admiral::axis_plan<TestType> p(shape, 0, true, {nt});
            const auto in0 = make_input<TestType>(Ntot, 0x3333u);
            const auto in1 = make_input<TestType>(Ntot, 0x4444u);
            auto ref0 = in0, ref1 = in1;
            p.execute(ref0.data(), {}, {});
            p.execute(ref1.data(), {}, {});
            auto d0 = in0, d1 = in1;
            concurrent_pair([&]{ p.execute(d0.data(), {}, {}); },
                            [&]{ p.execute(d1.data(), {}, {}); });
            REQUIRE(relerrtwonorm(d0, ref0) < tol);
            REQUIRE(relerrtwonorm(d1, ref1) < tol);
        }
    }

    // ---- axis_plan, innermost axis: unit stride picks a different route ----
    {
        const std::vector<std::size_t> shape = {16, 512};
        const std::size_t Ntot = 16 * 512;
        const auto tol = forecast_tol<TestType>(512);
        for (std::size_t nt : {std::size_t{1}, std::size_t{4}}) {
            INFO("axis_plan {16,512} axis=1 nt=" << nt);
            admiral::axis_plan<TestType> p(shape, 1, true, {nt});
            const auto in0 = make_input<TestType>(Ntot, 0xA3A3u);
            const auto in1 = make_input<TestType>(Ntot, 0xB4B4u);
            auto ref0 = in0, ref1 = in1;
            p.execute(ref0.data(), {}, {});
            p.execute(ref1.data(), {}, {});
            auto d0 = in0, d1 = in1;
            concurrent_pair([&]{ p.execute(d0.data(), {}, {}); },
                            [&]{ p.execute(d1.data(), {}, {}); });
            REQUIRE(relerrtwonorm(d0, ref0) < tol);
            REQUIRE(relerrtwonorm(d1, ref1) < tol);
        }
    }

    // ---- strides_plan ----
    {
        constexpr std::size_t len = 512, nbatch = 4;
        const std::size_t Ntot = len * nbatch;
        const auto tol = forecast_tol<TestType>(len);
        for (std::size_t nt : {std::size_t{1}, std::size_t{4}}) {
            INFO("strides_plan len=" << len << " nbatch=" << nbatch << " nt=" << nt);
            admiral::strides_plan<TestType> p(len, nbatch, 1, len, 1, len, {nt});
            const auto in0 = make_input<TestType>(Ntot, 0x5555u);
            const auto in1 = make_input<TestType>(Ntot, 0x6666u);
            std::vector<std::complex<TestType>> ref0(Ntot), ref1(Ntot);
            p.forward(in0.data(), ref0.data());
            p.forward(in1.data(), ref1.data());
            std::vector<std::complex<TestType>> d0(Ntot), d1(Ntot);
            concurrent_pair([&]{ p.forward(in0.data(), d0.data()); },
                            [&]{ p.forward(in1.data(), d1.data()); });
            REQUIRE(relerrtwonorm(d0, ref0) < tol);
            REQUIRE(relerrtwonorm(d1, ref1) < tol);
        }
    }

    // ---- two distinct plans, constructed and executed concurrently ----
    {
        const std::vector<std::size_t> shape = {64, 512};
        const std::size_t Ntot = 64 * 512;
        const admiral::span<const std::size_t> sp(shape.data(), shape.size());
        const auto in0 = make_input<TestType>(Ntot, 0xE1E1u);
        const auto in1 = make_input<TestType>(Ntot, 0xF2F2u);
        const auto tol = forecast_tol<TestType>(Ntot);
        auto ref0 = in0, ref1 = in1;
        {
            admiral::plan<TestType> ref(sp, {std::size_t{4}});
            ref.forward(ref0.data());
            ref.forward(ref1.data());
        }
        auto d0 = in0, d1 = in1;
        auto build_and_run = [&sp](std::vector<std::complex<TestType>>& d) {
            admiral::plan<TestType> own(sp, {std::size_t{4}});
            own.forward(d.data());
        };
        concurrent_pair([&]{ build_and_run(d0); }, [&]{ build_and_run(d1); });
        REQUIRE(relerrtwonorm(d0, ref0) < tol);
        REQUIRE(relerrtwonorm(d1, ref1) < tol);
    }

    // ---- strides_plan on the slab route: in_stride != 1, in_dist == 1, out_dist != 1 ----
    {
        for (std::size_t len : {std::size_t{64}, std::size_t{96}, std::size_t{256},
                                std::size_t{512}}) {
            for (std::size_t nbatch : {std::size_t{4}, std::size_t{8}}) {
                const std::size_t Ntot = len * nbatch;
                const auto tol = forecast_tol<TestType>(len);
                for (std::size_t nt : {std::size_t{1}, std::size_t{4}}) {
                    INFO("strides_plan slab len=" << len << " nbatch=" << nbatch
                                                  << " nt=" << nt);
                    admiral::strides_plan<TestType> p(len, nbatch, nbatch, 1, 1, len, {nt});
                    const auto in0 = make_input<TestType>(Ntot, 0x7777u);
                    const auto in1 = make_input<TestType>(Ntot, 0x8888u);
                    std::vector<std::complex<TestType>> ref0(Ntot), ref1(Ntot);
                    p.forward(in0.data(), ref0.data());
                    p.forward(in1.data(), ref1.data());
                    std::vector<std::complex<TestType>> d0(Ntot), d1(Ntot);
                    concurrent_pair([&]{ p.forward(in0.data(), d0.data()); },
                                    [&]{ p.forward(in1.data(), d1.data()); });
                    REQUIRE(relerrtwonorm(d0, ref0) < tol);
                    REQUIRE(relerrtwonorm(d1, ref1) < tol);
                }
            }
        }
    }

    // ---- Bluestein and Rader routes ----
    {
        // Find a size that routes to bluestein at estimate effort.
        std::size_t N_blue = 0;
        for (std::size_t n = 40; n < 300 && N_blue == 0; ++n)
            if (std::string(admiral::detail::plan_impl<TestType>(n, true).route_name()) ==
                "bluestein")
                N_blue = n;
        REQUIRE(N_blue != 0);

        // Find a size that routes to rader.
        std::size_t N_rader = 0;
        for (std::size_t n = 5; n < 200 && N_rader == 0; ++n)
            if (std::string(admiral::detail::plan_impl<TestType>(n, true).route_name()) == "rader")
                N_rader = n;
        REQUIRE(N_rader != 0);

        for (std::size_t N : {N_blue, N_rader}) {
            const std::string rname = admiral::detail::plan_impl<TestType>(N, true).route_name();
            const auto tol = forecast_tol<TestType>(N);
            INFO("route=" << rname << " N=" << N);
            for (std::size_t nt : {std::size_t{1}, std::size_t{4}}) {
                INFO("  nt=" << nt);
                admiral::plan<TestType> p({N}, {nt});
                const auto in0 = make_input<TestType>(N, 0x7777u);
                const auto in1 = make_input<TestType>(N, 0x8888u);
                auto ref0 = in0, ref1 = in1;
                p.forward(ref0.data());
                p.forward(ref1.data());
                auto d0 = in0, d1 = in1;
                concurrent_pair([&]{ p.forward(d0.data()); },
                                [&]{ p.forward(d1.data()); });
                REQUIRE(relerrtwonorm(d0, ref0) < tol);
                REQUIRE(relerrtwonorm(d1, ref1) < tol);
            }
        }
    }

    // ---- distinct plans are always independent (control) ----
    {
        constexpr std::size_t N = 65536;
        const auto in = make_input<TestType>(N, 0x9999u);
        const auto tol = forecast_tol<TestType>(N);
        admiral::plan<TestType> p0({N}, {4}), p1({N}, {4});
        auto d0 = in, d1 = in;
        auto ref = in;
        p0.forward(ref.data());
        concurrent_pair([&]{ p0.forward(d0.data()); },
                        [&]{ p1.forward(d1.data()); });
        REQUIRE(relerrtwonorm(d0, ref) < tol);
        REQUIRE(relerrtwonorm(d1, ref) < tol);
    }
}

// ---------------------------------------------------------------------------
// First-call lazy-build race: 8 forward and 8 inverse threads start together on
// one fresh plan and race the call_once builds of the two axis halves; every
// output must match the single-thread result.
// ---------------------------------------------------------------------------

namespace {

constexpr std::size_t kRaceReps = 200;
constexpr std::size_t kPerDir = 8;

template<typename T, typename Make, typename Run>
void race_lazy_build(const char* what, Make make, Run run, std::size_t elems,
                     std::size_t len, std::size_t reps) {
    INFO(what);
    const auto in = make_input<T>(elems, 0x51A7u);
    const double tol = forecast_tol<T>(len);
    std::vector<std::complex<T>> ref_fwd(elems), ref_inv(elems);
    {
        const auto p = make();
        run(p, true, in.data(), ref_fwd.data());
        run(p, false, in.data(), ref_inv.data());
    }
    std::vector<std::vector<std::complex<T>>> out(2 * kPerDir,
                                                  std::vector<std::complex<T>>(elems));
    for (std::size_t rep = 0; rep < reps; ++rep) {
        const auto p = make();
        spin_barrier bar(2 * kPerDir);
        std::vector<std::thread> ts;
        for (std::size_t t = 0; t < 2 * kPerDir; ++t) {
            const bool fwd = t < kPerDir;
            ts.emplace_back([&bar, &p, &run, &in, &out, t, fwd] {
                bar.arrive();
                bar.wait();
                run(p, fwd, in.data(), out[t].data());
            });
        }
        for (auto& th : ts) th.join();
        for (std::size_t t = 0; t < 2 * kPerDir; ++t)
            REQUIRE(relerrtwonorm(out[t], t < kPerDir ? ref_fwd : ref_inv) < tol);
    }
}

template<typename T>
void race_lazy_configs(const admiral::options& opts, std::size_t reps) {
    constexpr std::size_t N = 256;
    const auto one_dir = [](const auto& p, bool fwd, const auto* s, auto* d) {
        if (fwd) p.forward(s, d);
        else     p.inverse(s, d);
    };
    race_lazy_build<T>("plan<T> 1-D", [&] { return admiral::plan<T>({N}, opts); },
                       one_dir, N, N, reps);
    race_lazy_build<T>("strides_plan<T> numpy 1-D",
                       [&] { return admiral::strides_plan<T>(N, 1, 1, N, 1, N, opts); },
                       one_dir, N, N, reps);
    constexpr std::size_t len = 64, nbatch = 32;
    race_lazy_build<T>("strides_plan<T> slab",
                       [&] {
                           return admiral::strides_plan<T>(len, nbatch, nbatch, 1, 1, len,
                                                           opts);
                       },
                       one_dir, len * nbatch, len, reps);
}

}  // namespace

TEST_CASE("first forward and inverse calls race the lazy plan builds", "[threads][lazy]") {
    const admiral::options opts;
    race_lazy_configs<float>(opts, kRaceReps);
    race_lazy_configs<double>(opts, kRaceReps);
}

// ---------------------------------------------------------------------------
// Repeated-run rebuild guard: once a direction is built, later runs must not
// build it again. A rebuild allocates twiddle tables per call; a steady-state
// run allocates nothing (scratch comes from the stack or the allocator).
// ---------------------------------------------------------------------------

#include <cstdlib>
#include <new>

namespace {
std::atomic<long> g_allocs{0};
// The replacements below stay out of line: when GCC inlines them into callers it reports
// -Wmismatched-new-delete on the malloc/free bodies of the matched replacement pair.
[[gnu::noinline]] void count_alloc() noexcept { g_allocs.fetch_add(1, std::memory_order_relaxed); }
}

[[gnu::noinline]] void* operator new(std::size_t n) {
    count_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
[[gnu::noinline]] void* operator new[](std::size_t n) { return ::operator new(n); }
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

TEST_CASE("repeated runs on a warm plan do not rebuild the lazy state", "[threads][lazy]") {
    const admiral::options opts{1, admiral::effort::estimate};
    constexpr std::size_t N = 256;
    const auto in = make_input<double>(N, 0x5A5Au);
    std::vector<std::complex<double>> out(N);
    {
        admiral::strides_plan<double> p(N, 1, 1, N, 1, N, opts);
        p.forward(in.data(), out.data());
        p.inverse(in.data(), out.data());
        const long a0 = g_allocs.load(std::memory_order_relaxed);
        for (int i = 0; i < 100; ++i) p.forward(in.data(), out.data());
        for (int i = 0; i < 100; ++i) p.inverse(in.data(), out.data());
        REQUIRE(g_allocs.load(std::memory_order_relaxed) == a0);
    }
    {
        auto buf = in;
        admiral::plan<double> p(N, opts);
        p.forward(buf.data());
        p.inverse(buf.data());
        const long a0 = g_allocs.load(std::memory_order_relaxed);
        for (int i = 0; i < 100; ++i) p.forward(buf.data());
        for (int i = 0; i < 100; ++i) p.inverse(buf.data());
        REQUIRE(g_allocs.load(std::memory_order_relaxed) == a0);
    }
}

#else
// Emscripten without -pthread builds the serial pool with ADM_ENABLE_THREADS=ON. Catch's test
// discovery fails on a binary with no test case.
TEST_CASE("the pool tests need ADM_THREADS", "[threads]") {
    SKIP("ADM_THREADS is 0 here: the pool is serial");
}
#endif
