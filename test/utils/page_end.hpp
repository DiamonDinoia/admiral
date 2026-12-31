#pragma once

#include <cstddef>
#include <new>
#include <vector>

#ifdef _WIN32
    #define NOMINMAX
    #include <windows.h>
#else
    #include <sys/mman.h>
    #include <unistd.h>
#endif

// Ends each allocation at a page without access, so a read or a write past the end faults. The
// address sanitizer finds such a read only in the compilers that have one.
template<typename T>
struct page_end_allocator {
    using value_type = T;
    page_end_allocator() = default;
    template<typename U>
    page_end_allocator(const page_end_allocator<U>&) {}

    static std::size_t page() {
#ifdef _WIN32
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return info.dwPageSize;
#else
        return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
#endif
    }
    static std::size_t mapped(std::size_t n) {
        return (n * sizeof(T) + page() - 1) / page() * page();
    }

    T* allocate(std::size_t n) {
        const std::size_t len = mapped(n);
#ifdef _WIN32
        void* const map =
            VirtualAlloc(nullptr, len + page(), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        DWORD old = 0;
        if (map == nullptr ||
            VirtualProtect(static_cast<char*>(map) + len, page(), PAGE_NOACCESS, &old) == 0)
            throw std::bad_alloc();
#else
        void* const map =
            mmap(nullptr, len + page(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map == MAP_FAILED || mprotect(static_cast<char*>(map) + len, page(), PROT_NONE) != 0)
            throw std::bad_alloc();
#endif
        return reinterpret_cast<T*>(static_cast<char*>(map) + len) - n;
    }
    void deallocate(T* p, std::size_t n) {
        char* const map = reinterpret_cast<char*>(p + n) - mapped(n);
#ifdef _WIN32
        VirtualFree(map, 0, MEM_RELEASE);
#else
        munmap(map, mapped(n) + page());
#endif
    }
    friend bool operator==(const page_end_allocator&, const page_end_allocator&) { return true; }
    friend bool operator!=(const page_end_allocator&, const page_end_allocator&) { return false; }
};

template<typename T>
using page_end_vector = std::vector<T, page_end_allocator<T>>;
