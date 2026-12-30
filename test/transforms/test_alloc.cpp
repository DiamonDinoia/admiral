// Global operator new/delete replacements live in their own binary. On ELF they cover the whole
// process through symbol interposition; on PE they cover this module only, which is what the
// allocator pairing below is about. Valgrind redirects the same symbols to its own allocator, so
// under memcheck the counter misses every allocation made inside libadmiral.so and the block
// families mismatch on free. The valgrind job skips this binary; every other configuration runs
// it.
#include <catch2/catch_test_macros.hpp>

#include <admiral/admiral.hpp>
#include <admiral/detail/cache.hpp>
#include <admiral/detail/dd_fft.hpp>
#include <admiral/detail/four_step_large.hpp>
#include <admiral/detail/plan.hpp>
#include <admiral/detail/scratch.hpp>

#include "utils/reference.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// MSVC spells the noinline attribute differently, and an over-aligned block there must go back
// through `_aligned_free`.
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#endif
#if defined(_MSC_VER)
#include <malloc.h>
#define COUNTED_NOINLINE __declspec(noinline)
#else
#define COUNTED_NOINLINE [[gnu::noinline]]
#endif

// Global replacements count every allocation, libadmiral included. `noinline` keeps free() out of
// the caller, where gcc's -Wmismatched-new-delete pairs it with the builtin operator new.
//
// The unaligned and over-aligned families allocate through DIFFERENT allocators and must free
// through the matching one. A replacement here is per-module on Windows, not process-wide: the
// CRT DLL allocates with plain `malloc` through its own operator new, and inlined code in this
// binary frees that block through the replacement below. Routing an unaligned block to
// `_aligned_free` therefore crashes the process, which is what the MSVC cells segfaulted on.
namespace {
std::atomic<long> g_alloc_count{0};

COUNTED_NOINLINE void* counted_alloc(std::size_t n) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n ? n : 1);
    if (p == nullptr) throw std::bad_alloc{};
    return p;
}
COUNTED_NOINLINE void counted_free(void* p) noexcept { std::free(p); }

COUNTED_NOINLINE void* counted_alloc_aligned(std::size_t n, std::size_t align) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
#if defined(_MSC_VER)
    void* p = ::_aligned_malloc(n ? n : 1, align);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, align, n ? n : 1) != 0) p = nullptr;
#endif
    if (p == nullptr) throw std::bad_alloc{};
    return p;
}
COUNTED_NOINLINE void counted_free_aligned(void* p) noexcept {
#if defined(_MSC_VER)
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}
}  // namespace

void* operator new(std::size_t n) { return counted_alloc(n); }
void* operator new[](std::size_t n) { return counted_alloc(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return counted_alloc_aligned(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return counted_alloc_aligned(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { counted_free(p); }
void operator delete[](void* p) noexcept { counted_free(p); }
void operator delete(void* p, std::size_t) noexcept { counted_free(p); }
void operator delete[](void* p, std::size_t) noexcept { counted_free(p); }
void operator delete(void* p, std::align_val_t) noexcept { counted_free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { counted_free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { counted_free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
    counted_free_aligned(p);
}

// Execute a plan<long double> at n <= SBO_MAX must not heap-allocate scratch;
// at n > SBO_MAX the soa_scratch heap path must fire.
//
// The two directions need two counters. The global replacements above see every allocation the
// process makes, which is what "small n allocates nothing at all" needs. They do NOT see the
// scratch itself: it goes through admiral::detail::scratch_alloc, which allocates from snmalloc
// and never calls operator new. So the large-n direction, the one that makes this a check rather
// than a tautology, reads the seam's own counter.
// plan<long double> routes exclusively through scalar_nd_c2c<long double>, which
// uses soa_scratch<std::complex<long double>, 1> in every execute path.
TEST_CASE("soa_scratch: small-n execute uses zero heap allocations; large-n uses nonzero",
          "[alloc]") {
    // Small: each scratch request of the n-point plan is a few n, so n = SBO_MAX / 64 keeps all
    // scratch on the stack (64 at SBO_MAX 4096).
    {
        constexpr std::size_t n = admiral::detail::SBO_MAX / 64;
        INFO("small n=" << n);
        admiral::plan<long double> p({n});
        std::vector<std::complex<long double>> v(n, {1, 0});
        p.forward(v.data());  // warmup: flushes any lazy init
        const long before = g_alloc_count.load(std::memory_order_relaxed);
        const long before_scratch = admiral::detail::scratch_alloc_count();
        p.forward(v.data());
        const long after = g_alloc_count.load(std::memory_order_relaxed);
        REQUIRE(after == before);
        REQUIRE(admiral::detail::scratch_alloc_count() == before_scratch);
    }
    // Large: n=8192 > SBO_MAX — soa_scratch falls back to heap.
    {
        INFO("large n=8192");
        admiral::plan<long double> p({8192});
        std::vector<std::complex<long double>> v(8192, {1, 0});
        p.forward(v.data());  // warmup
        const long before = admiral::detail::scratch_alloc_count();
        p.forward(v.data());
        const long after = admiral::detail::scratch_alloc_count();
        REQUIRE(after > before);
    }
}

// The seam picks its allocator by request size, and `scratch_free` has to reach the same one for
// a block on either side of the line. A mispaired free is what this catches: glibc `free` aborts
// on a snmalloc block ("invalid pointer") and snmalloc aborts on a glibc one, so the case fails
// loudly in an ordinary build. The sanitizer arms cannot stand in for it -- asan compiles the
// snmalloc branch out through ADM_SCRATCH_SYSTEM_ALLOC and valgrind takes the same fallback at
// runtime, so under both of them every size here goes to ::operator new[] and the line is never
// crossed. This case has to run in a normal Release and Debug build to prove anything.
//
// Freeing the SMALLEST block first is load-bearing: snmalloc builds its pagemap on its first
// allocation, so a `scratch_free` that consults it before any snmalloc allocation has happened
// reads uninitialised state. That segfaulted during the gate's development.
//
// The sizes bracket the line rather than naming it, because the line lives in an anonymous
// namespace in the .cpp and a test that hardcoded one value would stop covering the far side
// the moment the constant moved. A block under it must round-trip, and so must one over it,
// wherever it sits.
// The N-D engine's axes back their per-body scratch from a plan-owned arena, so a warm nd
// plan allocates nothing through the seam no matter how big the per-axis scratch is. The
// shapes below each exceed the SBO on at least one col_dif axis on every supported host
// (3d_128 read 129 heap allocs per execute, 3d_32 and 2d_128 one each, before the arena
// existed). The positive control is the 1-D case above,
// which proves the counter fires on this build.
TEST_CASE("nd plans reach zero steady-state scratch allocations", "[alloc][scratch]") {
    for (std::vector<std::size_t> shape :
         {std::vector<std::size_t>{64, 64, 64}, std::vector<std::size_t>{128, 128},
          std::vector<std::size_t>{128, 128, 128}}) {
        for (std::size_t nt : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
            INFO("shape=" << shape.size() << "d^" << shape[0] << " nt=" << nt);
            admiral::plan<double> p(shape, {nt});
            std::size_t n = 1;
            for (const auto e : shape) n *= e;
            std::vector<std::complex<double>> in(n, {1, 0}), out(n);
            std::vector<std::complex<double>> d = in;
            p.forward(in.data(), out.data());
            p.forward(d.data());  // warm the in-place overload through the same arena
            const long before = admiral::detail::scratch_alloc_count();
            p.forward(in.data(), out.data());
            p.forward(d.data());
            REQUIRE(admiral::detail::scratch_alloc_count() == before);
        }
    }
}

// A sanitizer keeps a freed block out of use.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define ADM_TEST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define ADM_TEST_SANITIZED 1
#endif
#endif

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__)) &&                         \
    !defined(ADM_TEST_SANITIZED)
// A block that loses its pages faults all of them again in each call: the bytes of the last call
// show that the pages stay. A block on 2 MiB pages makes the streams of a dif pass fall into few
// sets of L2. The kernel shows MADV_NOHUGEPAGE as the flag "nh" of the mapping.
TEST_CASE("a scratch block between the snmalloc bands keeps its pages, and they are small",
          "[alloc][scratch]") {
    using namespace admiral::detail;
    const auto small_pages = [](std::uintptr_t a) {
        std::ifstream maps("/proc/self/smaps");
        bool here = false;
        for (std::string line; std::getline(maps, line);) {
            unsigned long long lo = 0, hi = 0;
            if (std::sscanf(line.c_str(), "%llx-%llx ", &lo, &hi) == 2)
                here = lo <= a && a < hi;
            else if (here && line.rfind("VmFlags:", 0) == 0)
                return line.find(" nh") != std::string::npos;
        }
        return false;
    };
    // A static object can run a transform at exit, after the spare blocks of this thread are gone:
    // a block that is not mapped ends the process with a signal.
    static const struct at_exit {
        ~at_exit() {
            void* const p = scratch_alloc(std::size_t{600} << 10, 64);
            std::memset(p, 1, std::size_t{600} << 10);
            scratch_free(p, 64);
        }
    } use_at_exit;
    // Fill the allocator with spare blocks that fit none of the sizes below.
    void* other[12];
    for (void*& p : other)
        p = scratch_alloc(std::size_t{4} << 20, 64);
    for (void* p : other)
        scratch_free(p, 64);
    // A kernel without huge pages and an emulator do not show the flag.
    const std::size_t len = std::size_t{1} << 20;
    void* const m =
        ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(m != MAP_FAILED);
    ::madvise(m, len, MADV_NOHUGEPAGE);
    const bool visible = small_pages(reinterpret_cast<std::uintptr_t>(m));
    ::munmap(m, len);
    if (!visible)
        std::printf("scratch pages: the kernel shows no page flag, so this part decides nothing\n");
    for (const std::size_t kib : {std::size_t{600}, std::size_t{1100}, std::size_t{8192 + 16}}) {
        CAPTURE(kib);
        for (int call = 0; call < 4; ++call) {
            // Two live blocks: a transform can hold one for its route and one for its leaf.
            unsigned char* pair[2];
            for (unsigned char*& p : pair) {
                p = static_cast<unsigned char*>(scratch_alloc(kib << 10, 64));
                const auto a = reinterpret_cast<std::uintptr_t>(p);
                REQUIRE(a % 64 == 0);
                // The arrays of a caller start in the first lines of a page.
                CHECK(a % 4096 >= 512);
                CHECK(small_pages(a) == visible);
                if (call > 0)
                    CHECK(std::count(p, p + (kib << 10), 0xa5) ==
                          static_cast<std::ptrdiff_t>(kib << 10));
                std::memset(p, 0xa5, kib << 10);
            }
            for (unsigned char* const p : pair)
                scratch_free(p, 64);
        }
    }
}

#if defined(__GLIBC__)
// numpy frees its arrays after each transform. If glibc trims its heap there, each transform faults
// all their pages again. The trim limit is state of the process, so no other case can run before.
TEST_CASE("a mapped scratch block keeps the freed arrays of the caller in the heap",
          "[alloc][scratch]") {
    const auto faults = [] {
        rusage use{};
        ::getrusage(RUSAGE_SELF, &use);
        return use.ru_minflt;
    };
    constexpr std::size_t len = std::size_t{10} << 20;
    admiral::detail::scratch_free(admiral::detail::scratch_alloc(std::size_t{24} << 20, 64), 64);
    long last = 0;
    for (int call = 0; call < 4; ++call) {
        const long before = faults();
        void* arrays[3];
        for (void*& a : arrays) {
            a = std::malloc(len);
            REQUIRE(a != nullptr);
            std::memset(a, 1, len);
        }
        for (void* const a : arrays)
            std::free(a);
        last = faults() - before;
    }
    CHECK(last < 64);
}
#endif

namespace {
long resident_kib() {
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);)
        if (line.rfind("VmRSS:", 0) == 0)
            return std::stol(line.substr(6));
    return 0;
}
} // namespace

#if ADM_THREADS
// Four blocks near the largest mapped size hold 120 MiB, and the limit lets two of them stay. The
// thread of the test holds spare blocks of the cases before this one, and a new thread holds none.
// The upper bound is halfway to three blocks: huge pages of the thread's heap add some MiB.
TEST_CASE("a thread keeps at most 64 MiB of spare scratch blocks", "[alloc][scratch][threads]") {
    long kept = 0;
    std::thread([&] {
        constexpr std::size_t block = std::size_t{30} << 20;
        const long before = resident_kib();
        void* blocks[4];
        for (void*& p : blocks) {
            p = admiral::detail::scratch_alloc(block, 64);
            std::memset(p, 1, block);
        }
        for (void* const p : blocks)
            admiral::detail::scratch_free(p, 64);
        kept = resident_kib() - before;
    }).join();
    CHECK(kept < 75 << 10);
    CHECK(kept > 55 << 10);
}

// The pool of a plan ends with the plan, so blocks that outlive their thread would pile up.
TEST_CASE("a thread that ends unmaps its spare scratch blocks", "[alloc][scratch][threads]") {
    constexpr std::size_t block = std::size_t{8} << 20;
    long before = 0;
    for (int t = 0; t < 21; ++t) {
        if (t == 1)
            before = resident_kib(); // the first thread can leave a stack and an arena
        std::thread([] {
            void* const p = admiral::detail::scratch_alloc(block, 64);
            std::memset(p, 1, block);
            admiral::detail::scratch_free(p, 64);
        }).join();
    }
    REQUIRE(before > 0);
    CHECK(resident_kib() - before < static_cast<long>(2 * block >> 10)); // 160 MiB if all stay
}
#endif
#endif

#if ADM_THREADS
// More blocks at a time than the allocator keeps, on more than one thread: no two live blocks
// can share memory.
TEST_CASE("live scratch blocks between the snmalloc bands are apart", "[alloc][scratch]") {
    using namespace admiral::detail;
    const auto worker = [](unsigned char tag, std::atomic<int>& bad) {
        for (std::size_t round = 0; round < 20; ++round) {
            std::array<std::pair<unsigned char*, std::size_t>, 12> live;
            for (std::size_t i = 0; i < live.size(); ++i) {
                const std::size_t bytes = (std::size_t{600} + 300 * ((i + round) % 5)) << 10;
                live[i] = {static_cast<unsigned char*>(scratch_alloc(bytes, 64)), bytes};
                for (std::size_t at = 0; at < bytes; at += 4096)
                    live[i].first[at] = static_cast<unsigned char>(tag + i);
                live[i].first[bytes - 1] = static_cast<unsigned char>(tag + i);
            }
            for (std::size_t i = 0; i < live.size(); ++i) {
                const auto [p, bytes] = live[i];
                for (std::size_t at = 0; at < bytes; at += 4096)
                    bad += p[at] != static_cast<unsigned char>(tag + i);
                bad += p[bytes - 1] != static_cast<unsigned char>(tag + i);
                scratch_free(p, 64);
            }
        }
    };
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    for (unsigned char t = 0; t < 4; ++t)
        threads.emplace_back(worker, static_cast<unsigned char>(1 + 50 * t), std::ref(bad));
    for (std::thread& t : threads)
        t.join();
    CHECK(bad == 0);
}
#endif

// A plan_impl on the threaded large route allocates its N-element workspace in each execute. A
// 1-D plan takes that workspace from the arena of its nd plan, in place, out of place and in the
// inverse half that shares the arena, so each of its executes allocates one block less. The
// other scratch of the route (the stage of each band) is the same in both.
TEST_CASE("a 1-D plan on the threaded large route keeps its workspace", "[alloc][scratch]") {
    if (ADM_THREADS == 0)
        SKIP("ADM_THREADS is 0 here: the large route runs serial, with no workspace");
    constexpr std::size_t N = 810000;
    const admiral::detail::plan_impl<double> raw(N, true, 4);
    REQUIRE(std::string(raw.route_name()) == "four_step_large");
    std::vector<std::complex<double>> in(N, {1, 0}), out(N), d = in;
    const auto per_execute = [](auto&& run) {
        run();
        const long before = admiral::detail::scratch_alloc_count();
        run();
        return admiral::detail::scratch_alloc_count() - before;
    };
    const long alone = per_execute([&] { raw.execute(in.data(), out.data()); });
    REQUIRE(alone >= 1);
    admiral::plan<double> p({N}, {4});
    CHECK(per_execute([&] { p.forward(in.data(), out.data()); }) == alone - 1);
    CHECK(per_execute([&] { p.forward(d.data()); }) == alone - 1);
    CHECK(per_execute([&] { p.inverse(d.data()); }) == alone - 1);
}

// The inverse half of a plan takes the scratch arena of the built forward half. Its build then
// makes one scratch allocation less than the build of an inverse half that comes first. Each case
// has an arena: its edge doubles until the plan has more than half the L2 of this host. The
// edges with 4 threads start higher, because each worker then takes narrower tiles, and a tile
// scratch that fits the SBO needs no arena. A plan of half the L2 or less can have no arena: when
// the scratch of its run would push it out of L2, its col_dif tile keeps the scratch in L1, inside
// the SBO.
TEST_CASE("the two directions of an nd plan share one scratch arena", "[alloc][scratch]") {
    const std::size_t half_l2 = admiral::detail::cpu_cache().l2 / 2;
    std::vector<std::pair<std::vector<std::size_t>, std::size_t>> cases = {
        {{64, 64, 64}, 1}, {{128, 128, 128}, 4}, {{512, 512}, 1}, {{1024, 1024}, 4}};
    for (auto& [shape, nt] : cases) {
        std::size_t n = 1;
        for (const auto e : shape) n *= e;
        while (n * sizeof(std::complex<double>) <= half_l2) {
            for (auto& e : shape) e *= 2;
            n <<= shape.size();
        }
        INFO("shape=" << shape.size() << "d^" << shape[0] << " nt=" << nt);
        std::vector<std::complex<double>> d(n, {1, 0});
        admiral::plan<double> first(shape, {nt});
        long before = admiral::detail::scratch_alloc_count();
        first.inverse(d.data());
        const long alone = admiral::detail::scratch_alloc_count() - before;
        admiral::plan<double> second(shape, {nt});
        second.forward(d.data());
        before = admiral::detail::scratch_alloc_count();
        second.inverse(d.data());
        const long shared = admiral::detail::scratch_alloc_count() - before;
        REQUIRE(shared == alone - 1);
    }
}

// effort::fast adds the plan build to the long double route choice. At some lengths the dd
// engine runs Bluestein faster, but the Bluestein build costs more than one run saves, so the two
// efforts build different routes. The allocation count of the build identifies the route.
TEST_CASE("long double effort::fast reaches the dd route choice", "[alloc][longdouble]") {
    using E = admiral::detail::dd_c2c<long double>;
    if (!admiral::detail::kDdLongDouble)
        SKIP("long double does not run the dd engine here");
    const std::size_t l2 = admiral::detail::cpu_cache().l2;
    // The first odd length above the x87 codelets with two routes. The r2c of an odd length runs
    // the c2c of that length.
    std::size_t n = admiral::detail::kX87MaxLen + 2;
    while (n < 4096 && (E::route(n, l2).pad == 0 || E::route(n, l2, true).pad != 0))
        n += 2;
    INFO("n=" << n);
    REQUIRE(n < 4096);
    const auto builds = [](const auto& make) {
        const long before = g_alloc_count.load(std::memory_order_relaxed);
        make();
        return g_alloc_count.load(std::memory_order_relaxed) - before;
    };
    const admiral::options est{1, admiral::effort::estimate}, fast{1, admiral::effort::fast};
    const std::vector<std::size_t> c2c{n};
    CHECK(builds([&] { const admiral::plan<long double> p(c2c, est); }) !=
          builds([&] { const admiral::plan<long double> p(c2c, fast); }));
    // The r2c of 2n runs the c2c of n over the root table of 2n, the r2c of n runs it on x + 0i,
    // and the 2-D r2c runs it on the outer axis.
    for (const std::vector<std::size_t>& shape :
         {std::vector<std::size_t>{2 * n}, std::vector<std::size_t>{n},
          std::vector<std::size_t>{n, 32}}) {
        INFO("r2c shape " << shape.size() << "-D, first extent " << shape[0]);
        CHECK(builds([&] { const admiral::plan_r2c<long double> p(shape, est); }) !=
              builds([&] { const admiral::plan_r2c<long double> p(shape, fast); }));
    }
}

TEST_CASE("scratch seam pairs alloc and free across the allocator line", "[alloc][scratch]") {
    constexpr std::size_t kAlign = admiral::detail::span_align<double>;
    for (std::size_t bytes : {std::size_t{1} << 20, std::size_t{8} << 20, std::size_t{32} << 20,
                              std::size_t{64} << 20, std::size_t{128} << 20}) {
        INFO("bytes=" << bytes);
        const long before = admiral::detail::scratch_alloc_count();
        void* p = admiral::detail::scratch_alloc(bytes, kAlign);
        REQUIRE(p != nullptr);
        REQUIRE(admiral::detail::scratch_alloc_count() == before + 1);
        REQUIRE(reinterpret_cast<std::uintptr_t>(p) % kAlign == 0);
        // Touch both ends: a gate that hands back a short block fails here and not in a kernel.
        auto* b = static_cast<unsigned char*>(p);
        b[0] = 0x5a;
        b[bytes - 1] = 0xa5;
        REQUIRE(b[0] == 0x5a);
        REQUIRE(b[bytes - 1] == 0xa5);
        admiral::detail::scratch_free(p, kAlign);
    }
}

#if ADM_THREADS
// Callers on several threads share one plan, each with a pool of its own. Every caller must get
// the result of the serial transform, so no caller may write to state of the plan.
TEST_CASE("concurrent execute_ws callers match the serial transform", "[alloc][scratch][threads]") {
    using admiral::detail::four_step_large_plan;
    using admiral::detail::thread_pool;
    constexpr std::size_t N = std::size_t{1} << 18;
    constexpr unsigned callers = 4, rounds = 8;
    const four_step_large_plan<double> fsp(N, true);
    std::vector<std::vector<std::complex<double>>> in, want;
    for (unsigned t = 0; t < callers; ++t) {
        in.push_back(make_input<double>(N, 0xC0 + t));
        want.emplace_back(N);
        fsp.execute(in[t].data(), want[t].data(), 1.0, nullptr);
    }
    std::atomic<unsigned> ready{0};
    std::vector<double> worst(callers, 0.0);
    std::vector<std::thread> th;
    th.reserve(callers);
    for (unsigned t = 0; t < callers; ++t)
        th.emplace_back([&, t] {
            thread_pool pool(2);
            std::vector<std::complex<double>> got(N);
            ready.fetch_add(1);
            while (ready.load() < callers) {
            }
            for (unsigned r = 0; r < rounds; ++r) {
                fsp.execute(in[t].data(), got.data(), 1.0, &pool);
                worst[t] = std::max(worst[t], relerrtwonorm(want[t], got));
            }
        });
    for (auto& x : th)
        x.join();
    for (unsigned t = 0; t < callers; ++t) {
        CAPTURE(t);
        CHECK(worst[t] <= fft_tol<double>());
    }
}
#endif
