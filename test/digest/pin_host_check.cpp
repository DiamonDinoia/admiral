// The pin answers the exact sysfs paths of the planner. A path with another suffix passes through.
// The pin answers the cache sizes, and other sysconf names pass through to glibc.
#include <cstdio>
#include <cstring>
#include <unistd.h>

int main() {
    char buf[8] = {};
    std::FILE* ok = std::fopen("/sys/devices/system/cpu/cpu3/topology/thread_siblings_list", "r");
    const bool pinned = ok && std::fgets(buf, sizeof buf, ok) && std::strcmp(buf, "3\n") == 0;
    if (ok)
        std::fclose(ok);
    std::FILE* bad = std::fopen("/sys/devices/system/cpu/cpu3/topology/thread_siblings_listX", "r");
    const bool passes = bad == nullptr;
    if (bad)
        std::fclose(bad);
#ifdef _SC_LEVEL2_CACHE_SIZE
    const bool sized = sysconf(_SC_LEVEL3_CACHE_SIZE) == 45L << 20 && sysconf(_SC_PAGESIZE) > 0;
#else
    const bool sized = sysconf(_SC_PAGESIZE) > 0; // no cache names here: the pin answers none
#endif
    std::printf("exact path pinned: %d, path with a suffix passes through: %d, "
                "L3 size pinned and page size passes through: %d\n",
                pinned, passes, sized);
    return pinned && passes && sized ? 0 : 1;
}
