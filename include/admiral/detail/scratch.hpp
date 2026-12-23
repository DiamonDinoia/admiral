#pragma once

#include <algorithm>
#include <cassert>
#include <climits>  // defines __GLIBC__ on glibc before the libc test below
#include <cstddef>
#include <memory>
#include <new>

#include "simd.hpp"

#include "cache.hpp"

namespace admiral {
namespace detail {

// Smallest default stack of a new thread on the target: 64 KiB under Emscripten, 128 KiB on musl
// (Linux without glibc or bionic), 512 KiB elsewhere (macOS; glibc and Windows give more).
// Bytes. derived: the smallest default stack of a thread on the target.
#if defined(__EMSCRIPTEN__)
inline constexpr std::size_t kThreadStack = 64 * 1024;
#elif defined(__linux__) && !defined(__GLIBC__) && !defined(__BIONIC__)
inline constexpr std::size_t kThreadStack = 128 * 1024;
#else
inline constexpr std::size_t kThreadStack = 512 * 1024;
#endif

// Stack the caller keeps for its own frames: numpy's thread calls need less than this.
// Bytes. derived: half of the smallest kThreadStack.
inline constexpr std::size_t kCallerStack = 32 * 1024;

inline constexpr std::size_t SBO_PAD = 16;

// Stack the deepest admiral call takes for a bound s. Each soa_scratch frame holds
// K * (s + SBO_PAD) elements whatever n is, and the deepest nest (a long double r2c Bluestein
// plan) holds less than 96 B per element. test_stack.cpp runs that nest on a thread this large.
constexpr std::size_t scratch_stack(std::size_t s) noexcept {
    return 16 * 1024 + 96 * (s + SBO_PAD);
}

// Largest n whose soa_scratch stays on the stack: the largest power of two whose deepest nest
// leaves kCallerStack of the thread stack. 4096 at 512 KiB, 512 on musl, 128 under Emscripten.
constexpr std::size_t sbo_max() noexcept {
    std::size_t s = 1;
    while (scratch_stack(2 * s) + kCallerStack <= kThreadStack) s *= 2;
    return s;
}
inline constexpr std::size_t SBO_MAX = sbo_max();

template<typename T>
inline constexpr std::size_t span_align =
    std::max(xsimd::batch<T>::arch_type::alignment(), kCacheLine);

// Defined in src/scratch_alloc.cpp, which is the only translation unit that names the
// allocator. Keeping it out of line keeps snmalloc's headers, and its C++20 and cmpxchg16b
// requirements, out of every TU that includes admiral.
void* scratch_alloc(std::size_t bytes, std::size_t align);
void scratch_free(void* p, std::size_t align) noexcept;
// Allocations made through the seam since process start. Test observable only; the version
// script keeps it out of the shipped ABI.
long scratch_alloc_count() noexcept;

template<typename T>
struct aligned_delete {
    void operator()(T* p) const noexcept { scratch_free(p, span_align<T>); }
};
template<typename T>
using aligned_buffer = std::unique_ptr<T[], aligned_delete<T>>;

// The returned buffer is implicitly-typed storage, not yet a T object.
template<typename T>
[[nodiscard]] aligned_buffer<T> make_aligned_buffer(std::size_t n) {
    return aligned_buffer<T>(static_cast<T*>(scratch_alloc(n * sizeof(T), span_align<T>)));
}

// A buffer carved from a set's one arena block: pointer and length, no ownership.
template<typename T>
struct dif_buf {
    T* p = nullptr;
    std::size_t n = 0;
    [[nodiscard]] T* data() noexcept { return p; }
    [[nodiscard]] const T* data() const noexcept { return p; }
    [[nodiscard]] std::size_t size() const noexcept { return n; }
    [[nodiscard]] bool empty() const noexcept { return n == 0; }
    T& operator[](std::size_t i) noexcept { return p[i]; }
    const T& operator[](std::size_t i) const noexcept { return p[i]; }
    [[nodiscard]] T& front() noexcept { return p[0]; }
    [[nodiscard]] const T& front() const noexcept { return p[0]; }
    [[nodiscard]] T& back() noexcept { return p[n - 1]; }
    [[nodiscard]] const T& back() const noexcept { return p[n - 1]; }
    T* begin() noexcept { return p; }
    T* end() noexcept { return p + n; }
    [[nodiscard]] const T* begin() const noexcept { return p; }
    [[nodiscard]] const T* end() const noexcept { return p + n; }
};

// One allocation per table set. carve() hands out 64-aligned buffers in address order; the
// sizing walk counts every buffer first, so the block is exact and the cursor always fits.
struct dif_arena {
    aligned_buffer<char> block;
    std::size_t off = 0;
    std::size_t bytes = 0;
    void alloc(std::size_t b) {
        if (b != 0) { block = make_aligned_buffer<char>(b); bytes = b; }
    }
    template<typename T>
    dif_buf<T> carve(std::size_t n) {
        off = (off + 63u) & ~std::size_t{63};
        // cppcheck-suppress arithOperationsOnVoidPointer  // block.get() is char*
        T* const p = reinterpret_cast<T*>(block.get() + off);
        off += n * sizeof(T);
        assert(off <= bytes && "dif_arena::carve past the sized block");
        return {p, n};
    }
};

template<typename T, std::size_t K>
struct soa_scratch {
    static_assert(K > 0, "K must be positive");

    explicit soa_scratch(std::size_t n) : soa_scratch(n, nullptr, 0) {}

    // Elements the heap arm owns for `n` (K arms of one padded stride): the slice a plan-owned
    // arena must provide to back this scratch externally.
    [[nodiscard]] static std::size_t heap_elems(std::size_t n) noexcept {
        return K * span_stride(n);
    }

    // As the plain ctor, but views `ext` instead of touching the heap when the request is
    // heap-sized and `ext` covers it. An undersized or absent `ext` uses the heap.
    soa_scratch(std::size_t n, T* ext, std::size_t ext_elems) : m{} {
        m.stride = span_stride(n);
        if (n <= SBO_MAX) {
            m.ptr = m.stack_buf;
        } else if (ext != nullptr && ext_elems >= heap_elems(n)) {
            m.ptr = ext;
        } else {
            m.heap = make_aligned_buffer<T>(K * m.stride);
            m.ptr = m.heap.get();
        }
    }

    T* buf(std::size_t k) noexcept { return m.ptr + k * m.stride; }

    [[nodiscard]] std::size_t stride() const noexcept { return m.stride; }

private:
    static std::size_t span_stride(std::size_t n) noexcept {
        // L1 size over associativity: 4096 B on x86 cores (32 KiB 8-way, 48 KiB 12-way).
        constexpr std::size_t l1_set_period_bytes = 4096;
        constexpr std::size_t critical = l1_set_period_bytes / (2 * sizeof(T));
        constexpr std::size_t lane = span_align<T> / sizeof(T);
        const std::size_t s = (n % critical == 0) ? n + SBO_PAD : n;
        return (s + lane - 1) & ~(lane - 1);
    }

    struct M {
        // cppcheck-suppress uninitMemberVar
        M() {}
        std::size_t stride;
        T* ptr;
        // A variant member gets no initialization from M(). A plain T array runs the T default
        // constructor on each element: std::complex<T> sets each one to zero (64 KiB per f64 call).
        union {
            alignas(span_align<T>) T stack_buf[K * (SBO_MAX + SBO_PAD)];
        };
        aligned_buffer<T> heap;
    } m;
};
}
}
