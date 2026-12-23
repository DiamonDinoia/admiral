// Pins the host inputs of the route planner to the golden host (Xeon w5-3435X), so the digest
// does not depend on the machine that runs it. The binary defines sysconf and fopen. The
// dynamic linker binds the engine to these definitions first. Other names and paths pass through.
#ifndef _GNU_SOURCE
    #define _GNU_SOURCE
#endif
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>

// The test build hides symbols by default, and the engine can bind only to exported ones.
#define PIN_EXPORT __attribute__((visibility("default")))

extern "C" {

// The TSan runtime calls sysconf while it starts, before instrumented code or its interceptor of
// a static guard can run. So the build compiles this file without sanitizers, and the pin keeps
// no function-local static: it calls glibc's own name for sysconf.
long __sysconf(int name);

PIN_EXPORT long sysconf(int name) {
    switch (name) {
        case _SC_LEVEL1_DCACHE_SIZE:
            return 48L << 10;
        case _SC_LEVEL2_CACHE_SIZE:
            return 2L << 20;
        case _SC_LEVEL3_CACHE_SIZE:
            return 45L << 20;
        default:
            return __sysconf(name);
    }
}

// cpu_cache() reads the L3 sharing list and the thread siblings of each listed cpu. The pin is
// 16 cpus, one thread per core.
PIN_EXPORT std::FILE* fopen(const char* path, const char* mode) {
    static const auto real =
        reinterpret_cast<std::FILE* (*)(const char*, const char*)>(::dlsym(RTLD_NEXT, "fopen"));
    static char list[] = "0-15\n";
    static char sib[16][4];
    unsigned cpu = 0;
    int len = 0;
    if (std::strcmp(path, "/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list") == 0)
        return ::fmemopen(list, sizeof list - 1, "r");
    // %n stays 0 unless the whole literal suffix matched. The path must end there.
    std::sscanf(path, "/sys/devices/system/cpu/cpu%u/topology/thread_siblings_list%n", &cpu, &len);
    if (len != 0 && static_cast<std::size_t>(len) == std::strlen(path) && cpu < 16) {
        std::snprintf(sib[cpu], sizeof sib[cpu], "%u\n", cpu);
        return ::fmemopen(sib[cpu], std::strlen(sib[cpu]), "r");
    }
    return real(path, mode);
}

} // extern "C"
