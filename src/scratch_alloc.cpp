// The engine's heap scratch, and the only place snmalloc is named.
//
// `soa_scratch` keeps small buffers on the stack and asks the heap for everything else, once
// per execute() on the iterative_dif route: 4*N*sizeof(T) bytes, 1 GiB at N = 2^25 f64. glibc
// unmaps a block that size on free, so the next execute re-faults every page of it, and even
// below the unmap threshold a fresh address surrenders the cache residency the previous call
// built. snmalloc returns the same block and releases only its pages, through the per-platform
// call that lets the OS reclaim them under pressure: MADV_FREE on Linux and the BSDs,
// MADV_FREE_REUSABLE on Apple, its own PAL on Windows.
//
// snmalloc is reached ONLY from here. It does not replace the global operator new, so the
// caller's buffers and the rest of the process keep whatever allocator the application chose.

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

// AddressSanitizer instruments the global allocator, not snmalloc's own mmaps. Leaving the
// scratch with snmalloc under asan would drop the redzones from the largest buffers the engine
// owns, so a kernel overrunning one would stop being reported. The sanitized build therefore
// takes the global allocator: what has to be checked is admiral's use of the buffer, not the
// allocator that handed it over. snmalloc 511e91a2 has no s390x arch layer (aal.h), so s390x
// takes the global allocator too.
#if defined(__SANITIZE_ADDRESS__) || defined(__s390x__)
#define ADM_SCRATCH_SYSTEM_ALLOC 1
#elif defined(__loongarch__) || defined(__EMSCRIPTEN__)
// snmalloc has no architecture layer for LoongArch or WebAssembly.
#define ADM_SCRATCH_SYSTEM_ALLOC 1
#elif defined(__clang__) && defined(_MSC_VER) && defined(_M_ARM64)
// snmalloc 511e91a2's aal_arm.h includes MSVC's <arm64_neon.h> under _MSC_VER, and clang-cl's
// own NEON types conflict with it.
#define ADM_SCRATCH_SYSTEM_ALLOC 1
#elif defined(__APPLE__) && TARGET_OS_IPHONE
// snmalloc 511e91a2's pal_apple.h maps through mach_vm_map, which the iOS SDKs do not declare.
#define ADM_SCRATCH_SYSTEM_ALLOC 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ADM_SCRATCH_SYSTEM_ALLOC 1
#endif
#endif

#ifndef ADM_SCRATCH_SYSTEM_ALLOC
#if defined(__GNUC__)
// gcc 14 cannot see that the buddy allocator holds no null chunk, and it reports inlined code of
// system headers too.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#endif
#include <snmalloc/snmalloc.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <sys/mman.h>
#endif
#endif

#include <atomic>
#include <cstddef>
#include <new>
#include <utility>

namespace admiral::detail {
namespace {
// The seam is the only heap the engine reaches, so counting here is what lets a test assert
// that soa_scratch keeps small n on the stack and falls back for large n. A global
// operator new counter cannot: snmalloc does not go through it.
std::atomic<long> g_scratch_allocs{0};

#ifndef ADM_SCRATCH_SYSTEM_ALLOC
// The line is glibc's own ceiling. glibc caps its dynamic mmap threshold at
// DEFAULT_MMAP_THRESHOLD_MAX, 32 MiB on 64-bit, and clamps an application's M_MMAP_THRESHOLD to the
// same value, so 32 MiB is the largest block glibc can ever recycle. At or above it every request
// is mmap'd and munmap'd and the next execute re-faults all of it, which is what snmalloc's
// page-release path avoids.
inline constexpr std::size_t kSnmallocMinBytes = std::size_t{32} << 20;

// valgrind grants no single mapping past 32 GiB (measured, valgrind 3.26.0, Linux 5.14), and
// snmalloc's pagemap reservation is larger, so snmalloc's init calls abort() and takes the whole
// process with it at the first large transform. memcheck does not intercept snmalloc's mappings
// either, so under valgrind the global allocator is both the only one that runs and the only one
// that reports an overrun of the scratch. valgrind announces itself by preloading vgpreload_core;
// a process that erases LD_PRELOAD before the first transform hides it and aborts as it would
// without this check. validate.sh's valgrind arm is the gate: break the fallback and every test
// aborts.
bool running_on_valgrind() noexcept {
    const char* preload = std::getenv("LD_PRELOAD");
    return preload != nullptr && std::strstr(preload, "vgpreload") != nullptr;
}

bool use_system_alloc() noexcept {
    static const bool yes = running_on_valgrind();
    return yes;
}

// snmalloc builds its pagemap on the first allocation, and is_owned() reads that pagemap, so a
// free that runs before any snmalloc allocation must not ask. The flag only ever goes false to
// true, and it is set before the pointer escapes, so every snmalloc pointer sees it set.
std::atomic<bool> g_snmalloc_live{false};

#if defined(__linux__)
// Bytes from the start of a page to a mapped block, less its alignment. The arrays of a caller
// usually start in the first lines of a page. If the scratch starts at the same place, a transform
// takes up to 1.2 times as long (measured: EPYC 9474F, f64 2^16, 2026-12-24).
inline constexpr std::size_t kPageOffset = 512;

// The blocks between the snmalloc bands are mappings of 4 KiB pages. A dif pass reads streams at
// power-of-two strides. On a 2 MiB page the streams of one pass fall into few sets of L2, and a
// transform takes up to 2.1 times as long (measured: EPYC 7742, f32 2^18, 2026-12-23). The
// kernel spreads 4 KiB pages over the sets.
// A free block waits in its thread for the next call, which then faults no page. The first word of
// a mapping is its length.
struct spare_blocks {
    std::size_t* block[4]; // the newest first
    bool closed;
};
// No destructor: a plan of static storage frees its tables after the thread_local objects of the
// main thread are gone.
thread_local spare_blocks t_spare{};

struct spare_unmapper {
    ~spare_unmapper() {
        t_spare.closed = true;
        for (std::size_t*& spare : t_spare.block)
            if (std::size_t* const m = std::exchange(spare, nullptr))
                ::munmap(m, *m);
    }
};

// Bytes of spare blocks that a thread keeps. Four blocks alone can hold 128 MiB. measured: Xeon
// w5-3435X, f64, serial, one plan per call, 2026-12-30, time against no limit: 1.17 at the prime
// 1000003, whose tables and scratch are 30 MiB each, 1.04 at 1500000, 1.00 at the other lengths.
inline constexpr std::size_t kSpareBytes = std::size_t{64} << 20;

void unmap_or_keep(std::size_t* m) noexcept {
    static thread_local spare_unmapper at_thread_exit;
    if (!t_spare.closed) {
        // The new block goes first and the oldest ones leave, so sizes that no call asks for
        // any more do not stay.
        std::size_t kept = 0;
        for (std::size_t*& spare : t_spare.block) {
            using std::swap;
            swap(m, spare);
            if (spare != nullptr && (kept += *spare) > kSpareBytes) {
                std::size_t* const old = std::exchange(spare, nullptr);
                ::munmap(old, *old);
            }
        }
    }
    if (m != nullptr)
        ::munmap(m, *m);
}

// A spare block of len to 2 * len bytes, else a new mapping.
std::size_t* map_block(std::size_t len) {
    for (std::size_t*& spare : t_spare.block)
        if (spare != nullptr && *spare >= len && *spare / 2 <= len)
            return std::exchange(spare, nullptr);
    void* const m =
        ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED)
        throw std::bad_alloc();
    ::madvise(m, len, MADV_NOHUGEPAGE);
    // glibc trims its heap at twice the largest mapped block that it freed. A caller that casts
    // (numpy, f32 input) frees two arrays of len after each transform and keeps a result of len / 2.
    // With this free of 2 * len the arrays stay in the heap and fault no page in the next transform.
    // glibc never recycles a block of kSnmallocMinBytes, so the free stays below that.
    constexpr std::size_t most = kSnmallocMinBytes - (std::size_t{1} << 16);
    void* volatile block = std::malloc(len < most / 2 ? 2 * len : most);
    std::free(block);
    return new (m) std::size_t(len);
}
#endif
#endif
}  // namespace

long scratch_alloc_count() noexcept { return g_scratch_allocs.load(std::memory_order_relaxed); }

// Small-band cutoff, measured with per-call alloc/free pairs (median of 31, serial and 16
// threads, Xeon w5-3435X, glibc 2.34): snmalloc wins serial to 512 KiB and is within 20% at
// 16 threads there, then collapses from 2 MiB in both modes and wins again at 32 MiB.
inline constexpr std::size_t kSnmallocSmallMaxBytes = std::size_t{512} << 10;

void* scratch_alloc(std::size_t bytes, std::size_t align) {
    g_scratch_allocs.fetch_add(1, std::memory_order_relaxed);
#ifndef ADM_SCRATCH_SYSTEM_ALLOC
    if (!use_system_alloc()) {
        if (bytes >= kSnmallocMinBytes || bytes <= kSnmallocSmallMaxBytes) {
            void* p = snmalloc::libc::memalign(align, bytes);
            if (p != nullptr)
                g_snmalloc_live.store(true, std::memory_order_release);
            return p;
        }
#if defined(__linux__)
        // The word below the block keeps the start of the mapping.
        const std::size_t start = kPageOffset + align;
        std::size_t* const raw = map_block(bytes + start);
        void* const p = reinterpret_cast<char*>(raw) + start;
        static_cast<void**>(p)[-1] = raw;
        return p;
#endif
    }
#endif
    return ::operator new[](bytes, std::align_val_t{align});
}

// The alignment comes back in because the over-aligned ::operator new[] must be paired with the
// over-aligned ::operator delete[]. It is a compile-time constant at every call site.
void scratch_free(void* p, std::size_t align) noexcept {
#ifndef ADM_SCRATCH_SYSTEM_ALLOC
    // Asking snmalloc who owns the pointer keeps the size out of the deleter, so aligned_buffer
    // stays one word. It is a single pagemap load, and it is on the free path only.
    if (p != nullptr && g_snmalloc_live.load(std::memory_order_acquire) && snmalloc::is_owned(p)) {
        snmalloc::libc::free(p);
        return;
    }
#if defined(__linux__)
    if (p != nullptr && !use_system_alloc()) {
        unmap_or_keep(static_cast<std::size_t**>(p)[-1]);
        return;
    }
#endif
#endif
    ::operator delete[](p, std::align_val_t{align});
}

}  // namespace admiral::detail
