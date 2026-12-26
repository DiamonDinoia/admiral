// Pins the host inputs of the route planner to the golden host (Xeon w5-3435X), so the digest
// does not depend on the machine that runs it. ADM_PIN_VIEW picks another cache view. The binary
// defines sysconf and fopen, and under ADM_PIN_THREADS sched_getaffinity and sched_getcpu. The
// dynamic linker binds the engine to these definitions first. Other names and paths pass through.
#ifndef _GNU_SOURCE
    #define _GNU_SOURCE
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

// The test build hides symbols by default, and the engine can bind only to exported ones.
#define PIN_EXPORT __attribute__((visibility("default")))

extern "C" {

// The TSan runtime calls sysconf while it starts, before instrumented code or its interceptor of
// a static guard can run. So the build compiles this file without sanitizers, and the pin keeps
// no function-local static: it calls glibc's own name for sysconf.
long __sysconf(int name);

// The cache views. ADM_PIN_VIEW=<name> picks one, and no variable picks the first, the golden
// host. An unknown name aborts: a typo must not fall back to the golden host.
struct pin_view {
    const char* name;
    long l1d, l2, l3;
    unsigned cores; // cpus that share the L3
    long l2_ways;
};
static const pin_view kViews[] = {
    {"base", 48L << 10, 2L << 20, 45L << 20, 16, 16},
    {"l3_8m", 32L << 10, 1L << 20, 8L << 20, 4, 16},
    {"l3_32m", 48L << 10, 2L << 20, 32L << 20, 8, 16},
    {"l2_512k", 32L << 10, 512L << 10, 45L << 20, 16, 8},
};

static const pin_view& view() {
    const char* want = std::getenv("ADM_PIN_VIEW");
    if (!want)
        return kViews[0];
    for (const pin_view& v : kViews)
        if (std::strcmp(v.name, want) == 0)
            return v;
    std::fprintf(stderr, "pin_host: unknown ADM_PIN_VIEW=%s\n", want);
    std::abort();
}

// musl and Emscripten have no cache names (as in include/admiral/detail/cache.hpp): there the
// planner keeps its fallback sizes and the pin answers nothing.
PIN_EXPORT long sysconf(int name) {
    switch (name) {
#ifdef _SC_LEVEL2_CACHE_SIZE
        case _SC_LEVEL1_DCACHE_SIZE:
            return view().l1d;
        case _SC_LEVEL2_CACHE_SIZE:
            return view().l2;
        case _SC_LEVEL2_CACHE_ASSOC:
            return view().l2_ways;
        case _SC_LEVEL3_CACHE_SIZE:
            return view().l3;
#endif
        default:
            return __sysconf(name);
    }
}

// A pinned file is a memfd, not an fmemopen stream: std::ifstream reads the descriptor.
static std::FILE* pinned_text(const char* text) {
    const int fd = ::memfd_create("pin_host", MFD_CLOEXEC);
    if (fd < 0)
        return nullptr;
    const auto len = static_cast<ssize_t>(std::strlen(text));
    if (::write(fd, text, static_cast<std::size_t>(len)) != len || ::lseek(fd, 0, SEEK_SET) != 0) {
        ::close(fd);
        return nullptr;
    }
    return ::fdopen(fd, "r");
}

static std::FILE* pinned_cpu(unsigned cpu) {
    char s[8];
    std::snprintf(s, sizeof s, "%u\n", cpu);
    return pinned_text(s);
}

// True when path is /sys/devices/system/cpu/cpu<N><suffix> with N < 16. %n stays 0 unless the
// whole literal prefix matched, and the path must end with suffix.
static bool cpu_path(const char* path, const char* suffix, unsigned& cpu) {
    int len = 0;
    std::sscanf(path, "/sys/devices/system/cpu/cpu%u%n", &cpu, &len);
    return len != 0 && std::strcmp(path + len, suffix) == 0 && cpu < 16;
}

// cpu_cache() reads the L3 sharing list and the thread siblings of each listed cpu. The pin is
// 16 cpus, one thread per core. Under ADM_PIN_THREADS the pin also answers the topology that the
// thread law reads: one socket, one L3 and one NUMA node.
PIN_EXPORT std::FILE* fopen(const char* path, const char* mode) {
    static const auto real =
        reinterpret_cast<std::FILE* (*)(const char*, const char*)>(::dlsym(RTLD_NEXT, "fopen"));
    unsigned cpu = 0;
    if (std::strcmp(path, "/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list") == 0) {
        char list[16];
        std::snprintf(list, sizeof list, "0-%u\n", view().cores - 1);
        return pinned_text(list);
    }
    if (cpu_path(path, "/topology/thread_siblings_list", cpu))
        return pinned_cpu(cpu);
#ifdef ADM_PIN_THREADS
    if (cpu_path(path, "/topology/core_id", cpu))
        return pinned_cpu(cpu);
    if (cpu_path(path, "/topology/physical_package_id", cpu) ||
        cpu_path(path, "/cache/index3/id", cpu) ||
        std::strcmp(path, "/sys/devices/system/node/online") == 0)
        return pinned_text("0\n");
    if (std::strcmp(path, "/sys/devices/system/cpu/cpu0/topology/package_cpus_list") == 0 ||
        std::strcmp(path, "/sys/devices/system/node/node0/cpulist") == 0)
        return pinned_text("0-15\n");
#endif
    return real(path, mode);
}

#ifdef ADM_PIN_THREADS
// The thread law reads the cpu mask of the process and the cpu of the caller. The pin is cpus
// 0-15 and cpu 0.
PIN_EXPORT int sched_getaffinity(pid_t, std::size_t size, cpu_set_t* mask) noexcept {
    CPU_ZERO_S(size, mask);
    for (std::size_t c = 0; c < 16; ++c)
        CPU_SET_S(c, size, mask);
    return 0;
}

PIN_EXPORT int sched_getcpu() noexcept {
    return 0;
}
#endif

} // extern "C"
