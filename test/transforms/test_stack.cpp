#include <catch2/catch_test_macros.hpp>

#include <admiral/admiral.hpp>
#include <admiral/detail/scratch.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>

// The deepest soa_scratch nests found run on a thread whose stack is scratch_stack(SBO_MAX) plus
// kCallerStack, as a caller with a small default thread stack (musl, Emscripten) gives them. A
// nest deeper than the bound runs into the guard page and kills the binary.

namespace detail = admiral::detail;

TEST_CASE("SBO_MAX is the largest power of two whose nest fits the thread stack", "[stack]") {
    STATIC_REQUIRE(detail::scratch_stack(detail::SBO_MAX) + detail::kCallerStack <=
                   detail::kThreadStack);
    STATIC_REQUIRE(detail::scratch_stack(2 * detail::SBO_MAX) + detail::kCallerStack >
                   detail::kThreadStack);
    // glibc, macOS and Windows keep 4096.
    STATIC_REQUIRE(detail::kThreadStack != 512 * 1024 || detail::SBO_MAX == 4096);
}

#if !defined(_WIN32) && !(defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__))

#include <csignal>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

const admiral::options kSerial{1, admiral::effort::fast};
constexpr std::size_t kBound = detail::scratch_stack(detail::SBO_MAX) + detail::kCallerStack;

// Runs f on a new thread with `bytes` of stack. The stack is a mapping of its own: glibc gives a
// smaller request a cached larger stack. A frame larger than a guard can jump it and write into
// the next mapping without a fault, so the guard below the stack is as large as the stack.
template<typename F>
void on_stack(std::size_t bytes, F& f) {
    const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    bytes = std::max((bytes + page - 1) / page * page, static_cast<std::size_t>(PTHREAD_STACK_MIN));
    void* const map =
        mmap(nullptr, 2 * bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(map != MAP_FAILED);
    REQUIRE(mprotect(map, bytes, PROT_NONE) == 0);
    pthread_attr_t attr;
    REQUIRE(pthread_attr_init(&attr) == 0);
    REQUIRE(pthread_attr_setstack(&attr, static_cast<char*>(map) + bytes, bytes) == 0);
    pthread_t t;
    auto body = [](void* p) -> void* {
        (*static_cast<F*>(p))();
        return nullptr;
    };
    REQUIRE(pthread_create(&t, &attr, body, &f) == 0);
    REQUIRE(pthread_join(t, nullptr) == 0);
    pthread_attr_destroy(&attr);
    munmap(map, 2 * bytes);
}

// Builds and runs the plan on a kBound stack. The output must equal the main thread's.
template<typename F>
void same_on_bound_stack(F run) {
    const auto want = run();
    decltype(run()) got;
    auto body = [&] { got = run(); };
    on_stack(kBound, body);
    REQUIRE(got == want);
}

template<typename T>
std::vector<T> ramp(std::size_t n) {
    std::vector<T> x(n);
    using R = decltype(std::real(T{}));
    for (std::size_t i = 0; i < n; ++i)
        x[i] = T(static_cast<R>(static_cast<long double>(i % 97) / 97 - 0.5L));
    return x;
}

std::vector<std::complex<long double>> ld_r2c() {
    const std::size_t n = 10007;
    const auto x = ramp<long double>(n);
    std::vector<std::complex<long double>> y(n / 2 + 1);
    admiral::plan_r2c<long double>(n, kSerial).forward(x.data(), y.data());
    return y;
}

std::vector<std::complex<long double>> ld_c2c() {
    const std::size_t n = 10007;
    const auto x = ramp<std::complex<long double>>(n);
    std::vector<std::complex<long double>> y(n);
    admiral::plan<long double>(n, kSerial).forward(x.data(), y.data());
    return y;
}

// 200-point lines, 800 of them, as numpy's fft of an (800, 200) array along either axis.
template<bool Columns>
std::vector<std::complex<double>> f64_lines() {
    const std::size_t n = 200, b = 800, step = Columns ? b : 1, dist = Columns ? 1 : n;
    const auto x = ramp<std::complex<double>>(n * b);
    std::vector<std::complex<double>> y(n * b);
    admiral::strides_plan<double>(n, b, step, dist, step, dist, kSerial)
        .forward(x.data(), y.data(), 1.0);
    return y;
}

}

TEST_CASE("the deepest scratch nests fit in scratch_stack(SBO_MAX)", "[stack]") {
    SECTION("long double r2c Bluestein, n = 10007") { same_on_bound_stack(ld_r2c); }
    SECTION("long double c2c Bluestein, n = 10007") { same_on_bound_stack(ld_c2c); }
    SECTION("double strided columns, 200 x 800") { same_on_bound_stack(f64_lines<true>); }
    SECTION("double strided rows, 800 x 200") { same_on_bound_stack(f64_lines<false>); }
}

#if !defined(__EMSCRIPTEN__)
// Positive control: the case above can fail. clang's nests take about half the stack of gcc's,
// so the control runs the nest on a quarter of the bound. The bound comes from a 16-byte long
// double; an 8-byte one (armhf, Apple arm64) halves that nest.
TEST_CASE("the deepest scratch nest overflows a quarter of the bound", "[stack]") {
    if (sizeof(long double) != 16) SKIP("the bound is set for a 16-byte long double");
    const pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        // Catch2 and ASan handle SIGSEGV and exit with a status. The default action kills the
        // child by the signal, which only the overflow raises.
        std::signal(SIGSEGV, SIG_DFL);
        std::signal(SIGBUS, SIG_DFL);
        auto body = [] { ld_r2c(); };
        on_stack(kBound / 4, body);
        _exit(0);
    }
    int status = 0;
    REQUIRE(waitpid(child, &status, 0) == child);
    REQUIRE(WIFSIGNALED(status));
    REQUIRE((WTERMSIG(status) == SIGSEGV || WTERMSIG(status) == SIGBUS));
}
#endif

#endif
