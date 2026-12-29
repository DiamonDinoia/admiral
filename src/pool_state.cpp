// Process-wide storage for the idle workers of thread_pool.hpp. Each engine tier of ADM_DISPATCH
// has its own copy of a header static, so there the pools of a tier and those of the floor would
// not see each other.
#include <admiral/detail/thread_pool.hpp>

#if ADM_THREADS
namespace admiral {
namespace detail {

std::atomic<std::size_t>& awake_pool_workers() noexcept {
    static std::atomic<std::size_t> n{0};
    return n;
}

last_dispatch& last_dispatch::of_caller() noexcept {
    static last_dispatch slots[64];
    // The hash of libc++ is the address of the thread, whose low bits are the same.
    const std::uint64_t h = std::hash<std::thread::id>{}(std::this_thread::get_id());
    return slots[(h * 0x9E3779B97F4A7C15u) >> 58];
}

} // namespace detail
} // namespace admiral
#endif
