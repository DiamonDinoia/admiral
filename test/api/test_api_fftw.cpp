#include <algorithm>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdint>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <csignal>
#endif

// Both failure-injection cases below fork a child under a hard RLIMIT_AS cap. That mechanism
// is Linux/glibc only: darwin's setrlimit refuses the cap, and asan/tsan reserve a shadow
// address space the cap kills at startup. The execute case additionally calls malloc_trim and
// reads /proc/self/statm.
#if defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && \
    !defined(__SANITIZE_THREAD__)
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define ADM_TEST_FFTW_SANITIZED 1
#endif
#endif
#if !defined(ADM_TEST_FFTW_SANITIZED)
#define ADM_TEST_FFTW_RLIMIT_FAILURE 1
#include <cstdlib>
#include <fstream>
#include <limits>
#include <malloc.h>
#include <new>
#endif
#endif

#include <admiral/admiral.hpp>
#include <admiral/detail/math.hpp>
#include <admiral/detail/scratch.hpp>
#include <admiral/fftw3.h>

#include "utils/reference.hpp"

#include <string>

namespace {
std::vector<std::complex<double>> signal(int N) {
    std::vector<std::complex<double>> v(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) v[static_cast<std::size_t>(i)] = {std::sin(0.3 * i), std::cos(0.17 * i)};
    return v;
}
}

TEST_CASE("fftw shim: forward matches native unnormalized forward", "[fftw]") {
    for (int N : {8, 12, 15, 64, 100}) {
        auto in = signal(N);
        std::vector<std::complex<double>> shim(static_cast<std::size_t>(N)), native = in;

        fftw_plan p = fftw_plan_dft_1d(N, reinterpret_cast<fftw_complex*>(in.data()),
                                       reinterpret_cast<fftw_complex*>(shim.data()),
                                       FFTW_FORWARD, FFTW_ESTIMATE);
        REQUIRE(p != nullptr);
        fftw_execute(p);
        fftw_destroy_plan(p);

        admiral::plan<double> np(static_cast<std::size_t>(N));
        np.forward(admiral::span(native), 1.0);

        require_close(shim, native, fft_tol<double>());
    }
}

TEST_CASE("fftw shim: forward then backward is N*x (unnormalized)", "[fftw]") {
    const int N = 96;
    auto x = signal(N);
    std::vector<std::complex<double>> buf = x;

    fftw_plan fwd = fftw_plan_dft_1d(N, reinterpret_cast<fftw_complex*>(buf.data()),
                                     reinterpret_cast<fftw_complex*>(buf.data()),
                                     FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan bwd = fftw_plan_dft_1d(N, reinterpret_cast<fftw_complex*>(buf.data()),
                                     reinterpret_cast<fftw_complex*>(buf.data()),
                                     FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(fwd);
    fftw_execute(bwd);
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(bwd);

    for (std::size_t i = 0; i < x.size(); ++i) x[i] *= double(N);
    require_close(buf, x, fft_tol<double>(2.0));
}

TEST_CASE("fftw shim: 2-D plan and execute_dft on fresh arrays", "[fftw]") {
    const int n0 = 6, n1 = 10, N = n0 * n1;
    auto a = signal(N), b = signal(N);
    for (auto& z : b) z += std::complex<double>(1.0, -0.5);
    std::vector<std::complex<double>> oa(static_cast<std::size_t>(N)), ob(static_cast<std::size_t>(N));

    fftw_plan p = fftw_plan_dft_2d(n0, n1, reinterpret_cast<fftw_complex*>(a.data()),
                                   reinterpret_cast<fftw_complex*>(oa.data()),
                                   FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(p);
    fftw_execute_dft(p, reinterpret_cast<fftw_complex*>(b.data()),
                     reinterpret_cast<fftw_complex*>(ob.data()));
    fftw_destroy_plan(p);

    admiral::plan<double> np({std::size_t(n0), std::size_t(n1)});
    auto ra = a, rb = b;
    np.forward(admiral::span(ra), 1.0);
    np.forward(admiral::span(rb), 1.0);
    require_close(ra, oa, fft_tol<double>());
    require_close(rb, ob, fft_tol<double>());
}

TEST_CASE("fftw shim: 3-D plan and out-of-place inverse", "[fftw]") {
    const int n0 = 4, n1 = 6, n2 = 5, N = n0 * n1 * n2;
    auto in = signal(N);
    std::vector<std::complex<double>> spec(static_cast<std::size_t>(N)),
                                      back(static_cast<std::size_t>(N));

    fftw_plan fwd = fftw_plan_dft_3d(n0, n1, n2, reinterpret_cast<fftw_complex*>(in.data()),
                                     reinterpret_cast<fftw_complex*>(spec.data()),
                                     FFTW_FORWARD, FFTW_ESTIMATE);
    REQUIRE(fwd != nullptr);
    fftw_plan bwd = fftw_plan_dft_3d(n0, n1, n2, reinterpret_cast<fftw_complex*>(spec.data()),
                                     reinterpret_cast<fftw_complex*>(back.data()),
                                     FFTW_BACKWARD, FFTW_ESTIMATE);
    REQUIRE(bwd != nullptr);
    fftw_execute(fwd);
    fftw_execute(bwd);
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(bwd);

    admiral::plan<double> np({std::size_t(n0), std::size_t(n1), std::size_t(n2)});
    auto ref = in;
    np.forward(admiral::span(ref), 1.0);
    require_close(spec, ref, fft_tol<double>());

    for (auto& z : in) z *= double(N);
    require_close(back, in, fft_tol<double>(2.0));
}

TEST_CASE("fftw shim: rejects bad ranks and an overflowing shape", "[fftw]") {
    const int n[3] = {4, 4, 4};
    REQUIRE(fftw_plan_dft(0, n, nullptr, nullptr, FFTW_FORWARD, FFTW_ESTIMATE) == nullptr);
    REQUIRE(fftw_plan_dft(1, nullptr, nullptr, nullptr, FFTW_FORWARD, FFTW_ESTIMATE) == nullptr);
    const int zero[2] = {4, 0};
    REQUIRE(fftw_plan_dft(2, zero, nullptr, nullptr, FFTW_FORWARD, FFTW_ESTIMATE) == nullptr);
    const int huge[3] = {1 << 30, 1 << 30, 1 << 30};
    REQUIRE(fftw_plan_dft(3, huge, nullptr, nullptr, FFTW_FORWARD, FFTW_ESTIMATE) == nullptr);
}

TEST_CASE("fftw shim: single-precision 2-D, 3-D and execute_dft", "[fftw]") {
    const int n0 = 4, n1 = 6, n2 = 5;
    for (const bool three_d : {false, true}) {
        const int N = three_d ? n0 * n1 * n2 : n0 * n1;
        std::vector<std::complex<float>> a(static_cast<std::size_t>(N)),
                                        b(static_cast<std::size_t>(N)),
                                        oa(static_cast<std::size_t>(N)),
                                        ob(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i) {
            a[static_cast<std::size_t>(i)] = {std::sin(0.3f * float(i)), std::cos(0.17f * float(i))};
            b[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] + std::complex<float>(1.f, -0.5f);
        }

        fftwf_plan p = three_d
            ? fftwf_plan_dft_3d(n0, n1, n2, reinterpret_cast<fftwf_complex*>(a.data()),
                                reinterpret_cast<fftwf_complex*>(oa.data()), FFTW_FORWARD, FFTW_ESTIMATE)
            : fftwf_plan_dft_2d(n0, n1, reinterpret_cast<fftwf_complex*>(a.data()),
                                reinterpret_cast<fftwf_complex*>(oa.data()), FFTW_FORWARD, FFTW_ESTIMATE);
        REQUIRE(p != nullptr);
        fftwf_execute(p);
        fftwf_execute_dft(p, reinterpret_cast<fftwf_complex*>(b.data()),
                          reinterpret_cast<fftwf_complex*>(ob.data()));
        fftwf_destroy_plan(p);

        std::vector<std::size_t> shape = three_d
            ? std::vector<std::size_t>{std::size_t(n0), std::size_t(n1), std::size_t(n2)}
            : std::vector<std::size_t>{std::size_t(n0), std::size_t(n1)};
        admiral::plan<float> np{admiral::span<const std::size_t>(shape)};
        auto ra = a, rb = b;
        np.forward(admiral::span(ra), 1.0f);
        np.forward(admiral::span(rb), 1.0f);
        require_close(ra, oa, fft_tol<float>());
        require_close(rb, ob, fft_tol<float>());
    }
}

TEST_CASE("fftw shim: allocator wrappers, both precisions", "[fftw]") {
    auto* zd = fftw_alloc_complex(16);
    auto* rd = fftw_alloc_real(16);
    auto* md = fftw_malloc(64);
    REQUIRE(zd != nullptr);
    REQUIRE(rd != nullptr);
    REQUIRE(md != nullptr);
    zd[0][0] = 1.0; zd[15][1] = 2.0; rd[15] = 3.0;
    REQUIRE(zd[0][0] == 1.0);
    REQUIRE(rd[15] == 3.0);
    fftw_free(zd);
    fftw_free(rd);
    fftw_free(md);
    fftw_cleanup();

    auto* rf = fftwf_alloc_real(16);
    auto* mf = fftwf_malloc(64);
    REQUIRE(rf != nullptr);
    REQUIRE(mf != nullptr);
    rf[15] = 3.f;
    REQUIRE(rf[15] == 3.f);
    fftwf_free(rf);
    fftwf_free(mf);
    fftwf_cleanup();
}

TEST_CASE("fftw shim: aligned malloc and single precision", "[fftw]") {
    auto* buf = fftwf_alloc_complex(32);
    REQUIRE(buf != nullptr);
    REQUIRE(reinterpret_cast<std::uintptr_t>(buf) % admiral::detail::span_align<float> == 0);
    for (int i = 0; i < 32; ++i) { buf[i][0] = float(i); buf[i][1] = 0.f; }

    fftwf_plan fwd = fftwf_plan_dft_1d(32, buf, buf, FFTW_FORWARD, FFTW_ESTIMATE);
    fftwf_plan bwd = fftwf_plan_dft_1d(32, buf, buf, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftwf_execute(fwd);
    fftwf_execute(bwd);
    fftwf_destroy_plan(fwd);
    fftwf_destroy_plan(bwd);

    std::vector<std::complex<float>> got(32), want(32);
    for (int i = 0; i < 32; ++i) {
        got[static_cast<std::size_t>(i)] = {buf[i][0], buf[i][1]};
        want[static_cast<std::size_t>(i)] = {float(i) * 32.f, 0.f};
    }
    require_close(got, want, fft_tol<float>(2.0));
    fftwf_free(buf);
}

TEST_CASE("fftw shim: null plans and null arrays are no-ops, malloc(0) is valid",
          "[fftw]") {
    REQUIRE_NOTHROW(fftw_execute(nullptr));
    REQUIRE_NOTHROW(fftwf_execute(nullptr));
    REQUIRE_NOTHROW(fftw_execute_dft(nullptr, nullptr, nullptr));
    REQUIRE_NOTHROW(fftwf_execute_dft(nullptr, nullptr, nullptr));
    REQUIRE_NOTHROW(fftw_destroy_plan(nullptr));
    REQUIRE_NOTHROW(fftwf_destroy_plan(nullptr));

    fftw_complex* in = static_cast<fftw_complex*>(fftw_malloc(32 * sizeof(fftw_complex)));
    fftw_complex* out = static_cast<fftw_complex*>(fftw_malloc(32 * sizeof(fftw_complex)));
    REQUIRE(in != nullptr);
    REQUIRE(out != nullptr);
    fftw_plan p = fftw_plan_dft_1d(32, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    REQUIRE(p != nullptr);
    REQUIRE_NOTHROW(fftw_execute_dft(p, nullptr, out));
    fftw_destroy_plan(p);

    void* z = fftw_malloc(0);
    void* zf = fftwf_malloc(0);
    REQUIRE(z != nullptr);
    REQUIRE(zf != nullptr);
    fftw_free(z);
    fftw_free(zf);
    fftw_free(in);
    fftw_free(out);
}

TEST_CASE("fftw shim: FFTW_MEASURE plans run and stay correct", "[fftw]") {
    constexpr int N = 60;
    fftw_complex* in = static_cast<fftw_complex*>(fftw_malloc(N * sizeof(fftw_complex)));
    fftw_complex* out = static_cast<fftw_complex*>(fftw_malloc(N * sizeof(fftw_complex)));
    fftw_complex* alt = static_cast<fftw_complex*>(fftw_malloc(N * sizeof(fftw_complex)));
    REQUIRE(in != nullptr);
    REQUIRE(out != nullptr);
    REQUIRE(alt != nullptr);
    for (int i = 0; i < N; ++i) {
        in[i][0] = std::sin(i * 0.7);
        in[i][1] = std::cos(i * 0.3);
    }
    fftw_plan est = fftw_plan_dft_1d(N, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    REQUIRE(est != nullptr);
    fftw_execute(est);
    for (const unsigned flags : {FFTW_MEASURE, FFTW_PATIENT, FFTW_EXHAUSTIVE,
                                 FFTW_MEASURE | FFTW_DESTROY_INPUT}) {
        CAPTURE(flags);
        fftw_plan mea = fftw_plan_dft_1d(N, in, alt, FFTW_FORWARD, flags);
        REQUIRE(mea != nullptr);
        fftw_execute(mea);
        constexpr double kPlanEquivTol = 1e-9;
        double err = 0.0;
        for (int i = 0; i < N; ++i)
            err += std::hypot(out[i][0] - alt[i][0], out[i][1] - alt[i][1]);
        REQUIRE(err <= kPlanEquivTol);
        fftw_destroy_plan(mea);
    }
    fftw_destroy_plan(est);
    fftw_free(in);
    fftw_free(out);
    fftw_free(alt);
}

namespace {

// FFTW's function and type names by precision, so one test body covers fftw_ and fftwf_.
template<typename T>
struct api;
#define ADM_TEST_API(T, P)                                                                         \
    template<>                                                                                     \
    struct api<T> {                                                                                \
        using complex = P##_complex;                                                               \
        using kind = P##_r2r_kind;                                                                 \
        static constexpr auto r2c_1d = P##_plan_dft_r2c_1d;                                        \
        static constexpr auto r2c_2d = P##_plan_dft_r2c_2d;                                        \
        static constexpr auto r2c_3d = P##_plan_dft_r2c_3d;                                        \
        static constexpr auto r2c = P##_plan_dft_r2c;                                              \
        static constexpr auto many_r2c = P##_plan_many_dft_r2c;                                    \
        static constexpr auto c2r_1d = P##_plan_dft_c2r_1d;                                        \
        static constexpr auto c2r_2d = P##_plan_dft_c2r_2d;                                        \
        static constexpr auto c2r_3d = P##_plan_dft_c2r_3d;                                        \
        static constexpr auto c2r = P##_plan_dft_c2r;                                              \
        static constexpr auto many_c2r = P##_plan_many_dft_c2r;                                    \
        static constexpr auto r2r_1d = P##_plan_r2r_1d;                                            \
        static constexpr auto many_r2r = P##_plan_many_r2r;                                        \
        static constexpr auto execute = P##_execute;                                               \
        static constexpr auto execute_r2c = P##_execute_dft_r2c;                                   \
        static constexpr auto execute_c2r = P##_execute_dft_c2r;                                   \
        static constexpr auto execute_r2r = P##_execute_r2r;                                       \
        static constexpr auto destroy = P##_destroy_plan;                                          \
    }
ADM_TEST_API(double, fftw);
ADM_TEST_API(float, fftwf);

template<typename T>
typename api<T>::complex* as_fftw(std::complex<T>* p) {
    return reinterpret_cast<typename api<T>::complex*>(p);
}

// FFTW's advanced layout, written independently of the shim: the element of transform t with the
// row-major index k of the logical shape `n` inside `embed`.
std::size_t at(const std::vector<int>& n, const std::vector<int>& embed, int stride, int dist,
               std::size_t t, std::size_t k) {
    std::size_t off = 0, mult = 1;
    for (std::size_t a = n.size(); a-- > 0;) {
        off += (k % std::size_t(n[a])) * mult;
        k /= std::size_t(n[a]);
        mult *= std::size_t(embed[a]);
    }
    return t * std::size_t(dist) + off * std::size_t(stride);
}

std::size_t product(const std::vector<int>& n) {
    std::size_t p = 1;
    for (const int e : n)
        p *= std::size_t(e);
    return p;
}

// The direct half spectrum of one row-major real array of shape n.
std::vector<std::complex<long double>> direct_r2c(const std::vector<int>& n,
                                                  const std::vector<long double>& x) {
    std::vector<int> half = n;
    half.back() = n.back() / 2 + 1;
    const long double two_pi = 2 * admiral::detail::numbers::pi_v<long double>;
    std::vector<std::complex<long double>> y(product(half));
    for (std::size_t k = 0; k < y.size(); ++k)
        for (std::size_t j = 0; j < x.size(); ++j) {
            std::size_t kr = k, jr = j;
            long double turns = 0;
            for (std::size_t a = n.size(); a-- > 0;) {
                const std::size_t na = std::size_t(n[a]);
                turns += static_cast<long double>((kr % std::size_t(half[a])) * (jr % na) % na) /
                         static_cast<long double>(na);
                kr /= std::size_t(half[a]);
                jr /= na;
            }
            y[k] += x[j] * std::polar(1.0L, -two_pi * turns);
        }
    return y;
}

// One r2c or c2r case in FFTW's advanced layout. An empty embed passes NULL.
struct real_case {
    std::vector<int> n;
    int howmany, rstride, rdist, cstride, cdist;
    std::vector<int> rembed, cembed;
    bool inplace;
};

// Runs the r2c and the c2r of one layout against direct sums. Every element outside the layout
// must keep its sentinel.
template<typename T>
void check_real(const real_case& c, unsigned flags = FFTW_ESTIMATE) {
    const int rank = static_cast<int>(c.n.size());
    std::vector<int> half = c.n, rdef = c.n, cdef = c.n;
    half.back() = cdef.back() = c.n.back() / 2 + 1;
    if (c.inplace)
        rdef.back() = 2 * half.back();
    const std::vector<int> re = c.rembed.empty() ? rdef : c.rembed;
    const std::vector<int> ce = c.cembed.empty() ? cdef : c.cembed;
    const int* rep = c.rembed.empty() ? nullptr : re.data();
    const int* cep = c.cembed.empty() ? nullptr : ce.data();

    const std::size_t nr = product(c.n), nc = product(half), H = std::size_t(c.howmany);
    const std::size_t rlen = at(c.n, re, c.rstride, c.rdist, H - 1, nr - 1) + 1;
    const std::size_t clen = at(half, ce, c.cstride, c.cdist, H - 1, nc - 1) + 1;
    const std::size_t words = std::max(rlen, 2 * clen);
    const T sentinel = T(-7);

    // In place, the complex view aliases the real one.
    std::vector<T> rbuf(c.inplace ? words : rlen, sentinel);
    std::vector<std::complex<T>> cbuf(c.inplace ? 0 : clen, {sentinel, sentinel});
    T* r = rbuf.data();
    auto* z = c.inplace ? reinterpret_cast<std::complex<T>*>(r) : cbuf.data();

    const auto fwd = api<T>::many_r2c(rank, c.n.data(), c.howmany, r, rep, c.rstride, c.rdist,
                                      as_fftw<T>(z), cep, c.cstride, c.cdist, flags);
    const auto bwd = api<T>::many_c2r(rank, c.n.data(), c.howmany, as_fftw<T>(z), cep, c.cstride,
                                      c.cdist, r, rep, c.rstride, c.rdist, flags);
    REQUIRE(fwd != nullptr);
    REQUIRE(bwd != nullptr);

    std::vector<std::vector<long double>> x(H, std::vector<long double>(nr));
    std::vector<bool> used(rbuf.size(), false);
    for (std::size_t t = 0; t < H; ++t)
        for (std::size_t j = 0; j < nr; ++j) {
            const std::size_t i = at(c.n, re, c.rstride, c.rdist, t, j);
            r[i] = static_cast<T>(std::sin(0.37 * double(j + 1) + double(t)));
            x[t][j] = static_cast<long double>(r[i]);
            used[i] = true;
        }
    api<T>::execute(fwd);

    std::vector<std::complex<long double>> got, want;
    for (std::size_t t = 0; t < H; ++t) {
        const auto ref = direct_r2c(c.n, x[t]);
        for (std::size_t k = 0; k < nc; ++k) {
            got.emplace_back(z[at(half, ce, c.cstride, c.cdist, t, k)]);
            want.push_back(ref[k]);
        }
    }
    require_close(got, want, fft_tol<T>(8));
    if (!c.inplace) {
        std::vector<bool> cused(clen, false);
        for (std::size_t t = 0; t < H; ++t)
            for (std::size_t k = 0; k < nc; ++k)
                cused[at(half, ce, c.cstride, c.cdist, t, k)] = true;
        for (std::size_t i = 0; i < clen; ++i)
            if (!cused[i])
                CHECK(cbuf[i] == std::complex<T>(sentinel, sentinel));
        std::fill(rbuf.begin(), rbuf.end(), sentinel);
    }

    api<T>::execute(bwd);
    std::vector<long double> back, expect;
    for (std::size_t t = 0; t < H; ++t)
        for (std::size_t j = 0; j < nr; ++j) {
            back.push_back(static_cast<long double>(r[at(c.n, re, c.rstride, c.rdist, t, j)]));
            expect.push_back(x[t][j] * static_cast<long double>(nr));
        }
    require_close(back, expect, fft_tol<T>(8));
    if (!c.inplace)
        for (std::size_t i = 0; i < rlen; ++i)
            if (!used[i])
                CHECK(rbuf[i] == sentinel);

    api<T>::destroy(fwd);
    api<T>::destroy(bwd);
}

} // namespace

TEMPLATE_TEST_CASE("fftw shim: r2c and c2r match direct sums in every layout", "[fftw]", float,
                   double) {
    for (const bool inplace : {false, true}) {
        CAPTURE(inplace);
        // Default layouts, as the basic planners make them.
        for (const std::vector<int>& n : {std::vector<int>{1},
                                          {2},
                                          {16},
                                          {17},
                                          {30},
                                          {101},
                                          {4, 6},
                                          {5, 7},
                                          {3, 4, 5},
                                          {4, 3, 8},
                                          {2, 3, 4, 5}}) {
            CAPTURE(n);
            const int h = n.back() / 2 + 1;
            const int lines = static_cast<int>(product(n)) / n.back();
            const int rdist = lines * (inplace ? 2 * h : n.back());
            const int cdist = lines * h;
            check_real<TestType>({n, 1, 1, 0, 1, 0, {}, {}, inplace});
            check_real<TestType>({n, 3, 1, rdist, 1, cdist, {}, {}, inplace});
        }
    }
    // Strides, gaps between transforms, padded embeds.
    check_real<TestType>({{8}, 3, 2, 17, 3, 20, {}, {}, false});
    check_real<TestType>({{9}, 4, 4, 1, 4, 1, {}, {}, false}); // interleaved batch
    check_real<TestType>({{4, 6}, 2, 2, 100, 3, 90, {5, 8}, {6, 5}, false});
    check_real<TestType>({{3, 4, 5}, 2, 1, 200, 1, 80, {3, 5, 7}, {4, 4, 3}, false});
    // In place with strides: the real stride in bytes equals the complex one.
    check_real<TestType>({{8}, 3, 2, 24, 2, 12, {}, {}, true});
    check_real<TestType>({{4, 6}, 2, 1, 80, 1, 40, {4, 10}, {4, 5}, true});
    check_real<TestType>({{8}, 2, 1, 10, 1, 5, {}, {}, false});
    check_real<TestType>({{12}, 2, 1, 12, 1, 7, {}, {}, false}, FFTW_MEASURE);
}

TEMPLATE_TEST_CASE("fftw shim: basic r2c and c2r planners and new-array execute", "[fftw]", float,
                   double) {
    using T = TestType;
    using A = api<T>;
    for (int rank = 1; rank <= 3; ++rank) {
        const std::vector<int> all = {4, 3, 10};
        const std::vector<int> n(all.end() - rank, all.end());
        const std::size_t nr = product(n),
                          nc = nr / std::size_t(n.back()) * std::size_t(n.back() / 2 + 1);
        std::vector<T> x(nr), x2(nr), back(nr), back2(nr);
        std::vector<std::complex<T>> y(nc), y2(nc), yg(nc);
        auto* z = as_fftw<T>(y.data());
        const auto fwd = rank == 1   ? A::r2c_1d(n[0], x.data(), z, FFTW_ESTIMATE)
                         : rank == 2 ? A::r2c_2d(n[0], n[1], x.data(), z, FFTW_ESTIMATE)
                                     : A::r2c_3d(n[0], n[1], n[2], x.data(), z, FFTW_ESTIMATE);
        const auto gen = A::r2c(rank, n.data(), x.data(), as_fftw<T>(yg.data()), FFTW_ESTIMATE);
        const auto bwd = rank == 1   ? A::c2r_1d(n[0], z, back.data(), FFTW_ESTIMATE)
                         : rank == 2 ? A::c2r_2d(n[0], n[1], z, back.data(), FFTW_ESTIMATE)
                                     : A::c2r_3d(n[0], n[1], n[2], z, back.data(), FFTW_ESTIMATE);
        const auto bgen = A::c2r(rank, n.data(), z, back2.data(), FFTW_ESTIMATE);
        REQUIRE((fwd && gen && bwd && bgen));
        std::vector<long double> xl(nr);
        for (std::size_t j = 0; j < nr; ++j) {
            x[j] = static_cast<T>(std::cos(0.21 * double(j)));
            x2[j] = static_cast<T>(std::sin(0.13 * double(j)) + 1);
            xl[j] = static_cast<long double>(x2[j]);
        }
        CAPTURE(rank);
        A::execute(fwd);
        A::execute(gen);
        require_close(y, yg, fft_tol<T>());
        A::execute_r2c(fwd, x2.data(), as_fftw<T>(y2.data()));
        require_close(y2, direct_r2c(n, xl), fft_tol<T>(8));
        for (auto& v : xl)
            v *= static_cast<long double>(nr);
        std::vector<std::complex<T>> spec = y2; // a c2r can overwrite its input
        A::execute_c2r(bwd, as_fftw<T>(spec.data()), back.data());
        require_close(back, xl, fft_tol<T>(8));
        spec = y2;
        A::execute_c2r(bgen, as_fftw<T>(spec.data()), back2.data());
        require_close(back2, xl, fft_tol<T>(8));
        for (const auto p : {fwd, gen, bwd, bgen})
            A::destroy(p);
    }
}

TEMPLATE_TEST_CASE("fftw shim: FFTW_PRESERVE_INPUT", "[fftw]", float, double) {
    using T = TestType;
    using A = api<T>;
    for (const int n : {12, 15}) {
        std::vector<std::complex<T>> spec(std::size_t(n / 2 + 1), {T(1), T(0)});
        const auto keep = spec;
        std::vector<T> out(static_cast<std::size_t>(n));
        const auto p =
            A::c2r_1d(n, as_fftw<T>(spec.data()), out.data(), FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
        REQUIRE(p != nullptr);
        A::execute(p);
        CHECK(spec == keep);
        A::destroy(p);
    }
    std::vector<std::complex<T>> spec(32);
    std::vector<T> out(64);
    const unsigned keep = FFTW_ESTIMATE | FFTW_PRESERVE_INPUT;
    CHECK(A::c2r_2d(4, 6, as_fftw<T>(spec.data()), out.data(), keep) == nullptr);
    CHECK(A::c2r_3d(2, 2, 4, as_fftw<T>(spec.data()), out.data(), keep) == nullptr);
    // In place the flag has no effect, and r2c ignores it.
    auto* alias = reinterpret_cast<T*>(spec.data());
    const auto ip = A::c2r_2d(4, 6, as_fftw<T>(spec.data()), alias, keep);
    const auto fwd = A::r2c_2d(4, 6, out.data(), as_fftw<T>(spec.data()), keep);
    CHECK((ip != nullptr && fwd != nullptr));
    A::destroy(ip);
    A::destroy(fwd);
}

TEMPLATE_TEST_CASE("fftw shim: r2r kinds match plan_r2r in every layout", "[fftw]", float, double) {
    using T = TestType;
    using A = api<T>;
    using K = admiral::r2r_kind;
    const std::pair<typename A::kind, K> kinds[] = {
        {FFTW_REDFT00, K::dct1}, {FFTW_REDFT10, K::dct2}, {FFTW_REDFT01, K::dct3},
        {FFTW_REDFT11, K::dct4}, {FFTW_RODFT00, K::dst1}, {FFTW_RODFT10, K::dst2},
        {FFTW_RODFT01, K::dst3}, {FFTW_RODFT11, K::dst4}};
    struct lay {
        int howmany, istride, idist, ostride, odist;
        bool inplace;
    };
    for (const int n : {2, 7, 16, 45}) {
        const lay lays[] = {{1, 1, 0, 1, 0, false},         {1, 1, 0, 1, 0, true},
                            {3, 1, n, 1, n, false},         {3, 1, n, 1, n, true},
                            {3, 1, n + 2, 1, n + 3, false}, {3, 2, 2 * n + 1, 3, 3 * n + 2, false},
                            {4, 4, 1, 4, 1, true},          {2, 2, 2 * n, 2, 2 * n, true}};
        for (const auto& [fk, ak] : kinds)
            for (const lay& l : lays) {
                CAPTURE(n, static_cast<int>(ak), l.howmany, l.istride, l.ostride, l.inplace);
                const std::vector<int> shape{n};
                const auto last = std::size_t(l.howmany - 1);
                const std::size_t ilen =
                    at(shape, shape, l.istride, l.idist, last, std::size_t(n - 1)) + 1;
                const std::size_t olen =
                    at(shape, shape, l.ostride, l.odist, last, std::size_t(n - 1)) + 1;
                std::vector<T> in(ilen, T(-7)), other(l.inplace ? 0 : olen, T(-7));
                T* out = l.inplace ? in.data() : other.data();
                const auto p = A::many_r2r(1, &n, l.howmany, in.data(), nullptr, l.istride, l.idist,
                                           out, nullptr, l.ostride, l.odist, &fk, FFTW_ESTIMATE);
                REQUIRE(p != nullptr);
                admiral::plan_r2r<T> ref(std::size_t(n), ak);
                std::vector<std::vector<T>> x(std::size_t(l.howmany),
                                              std::vector<T>(std::size_t(n)));
                const auto fill = [&](std::vector<T>& a) {
                    for (std::size_t t = 0; t < x.size(); ++t)
                        for (std::size_t j = 0; j < x[t].size(); ++j)
                            a[at(shape, shape, l.istride, l.idist, t, j)] = x[t][j] =
                                static_cast<T>(std::sin(0.7 * double(j + 1) + double(t)));
                };
                const auto check = [&](const T* y) {
                    for (std::size_t t = 0; t < x.size(); ++t) {
                        const std::size_t len = std::size_t(n);
                        std::vector<T> want(len), got(len);
                        ref.forward(x[t].data(), want.data());
                        for (std::size_t j = 0; j < got.size(); ++j)
                            got[j] = y[at(shape, shape, l.ostride, l.odist, t, j)];
                        require_close(got, want, fft_tol<T>(8));
                    }
                };
                fill(in);
                A::execute(p);
                check(out);
                std::vector<T> in2(ilen, T(-7)), other2(olen, T(-7));
                fill(in2);
                T* out2 = l.inplace ? in2.data() : other2.data();
                A::execute_r2r(p, in2.data(), out2);
                check(out2);
                A::destroy(p);
                if (l.howmany == 1) {
                    fill(in);
                    const auto q = A::r2r_1d(n, in.data(), out, fk, FFTW_ESTIMATE);
                    REQUIRE(q != nullptr);
                    A::execute(q);
                    check(out);
                    A::destroy(q);
                }
            }
    }
}

// This binary links no other FFTW, so a refused request has no one to ask and gives NULL.
TEMPLATE_TEST_CASE("fftw shim: real and r2r planners refuse bad requests", "[fftw]", float,
                   double) {
    using T = TestType;
    using A = api<T>;
    T a[64] = {}, b[64] = {};
    std::vector<std::complex<T>> z(64);
    auto* c = as_fftw<T>(z.data());
    const int n8 = 8, zero = 0, two[2] = {4, 4};
    const typename A::kind kind[2] = {FFTW_REDFT10, FFTW_REDFT10};
    for (const auto k : {FFTW_R2HC, FFTW_HC2R, FFTW_DHT})
        CHECK(A::r2r_1d(8, a, b, k, FFTW_ESTIMATE) == nullptr);
    CHECK(A::r2r_1d(1, a, b, FFTW_REDFT00, FFTW_ESTIMATE) == nullptr);
    CHECK(A::r2r_1d(0, a, b, FFTW_REDFT10, FFTW_ESTIMATE) == nullptr);
    CHECK(A::many_r2r(2, two, 1, a, nullptr, 1, 0, b, nullptr, 1, 0, kind, FFTW_ESTIMATE) ==
          nullptr);
    CHECK(A::many_r2r(1, &n8, -1, a, nullptr, 1, 8, b, nullptr, 1, 8, kind, FFTW_ESTIMATE) ==
          nullptr);
    CHECK(A::many_r2r(1, &n8, 1, a, nullptr, 1, 8, b, nullptr, 1, 8, nullptr, FFTW_ESTIMATE) ==
          nullptr);
    CHECK(A::r2c_1d(0, a, c, FFTW_ESTIMATE) == nullptr);
    CHECK(A::c2r_1d(-1, c, a, FFTW_ESTIMATE) == nullptr);
    CHECK(A::r2c(0, two, a, c, FFTW_ESTIMATE) == nullptr);
    CHECK(A::c2r(1, nullptr, c, a, FFTW_ESTIMATE) == nullptr);
    CHECK(A::r2c_2d(4, zero, a, c, FFTW_ESTIMATE) == nullptr);
    CHECK(A::many_r2c(1, &n8, -1, a, nullptr, 1, 8, c, nullptr, 1, 5, FFTW_ESTIMATE) == nullptr);
    // howmany 0 is a valid empty batch, as in FFTW.
    a[0] = T(3);
    b[0] = T(5);
    const auto none =
        A::many_r2r(1, &n8, 0, a, nullptr, 1, 8, b, nullptr, 1, 8, kind, FFTW_ESTIMATE);
    const auto rnone = A::many_r2c(1, &n8, 0, a, nullptr, 1, 8, c, nullptr, 1, 5, FFTW_ESTIMATE);
    REQUIRE((none != nullptr && rnone != nullptr));
    A::execute(none);
    A::execute(rnone);
    CHECK(b[0] == T(5));
    CHECK(z[0] == std::complex<T>{});
    A::execute_r2c(nullptr, a, c);
    A::execute_c2r(nullptr, c, a);
    A::execute_r2r(nullptr, a, b);
    A::destroy(none);
    A::destroy(rnone);
}

#if defined(ADM_TEST_FFTW_RLIMIT_FAILURE)
namespace {

// Child exit codes other than 76 skip nothing: 2 means the child could not read its own
// /proc/self/statm, 3 a plan/handle check failed, 4 an exception escaped the code under
// test, and 1 is valgrind's documented answer to the throw probe below (its operator new
// exits(1) where a plain one throws). 76 is the positive skip marker; the whole child body
// runs inside the try, so the forked Catch2 runner is unreachable and no code it could
// produce (42, 66, ...) is ever observed.
constexpr int kSkipExit = 76;

// Runs, before any code under test, the two probes that decide whether a hard RLIMIT_AS
// cap can inject a failure here at all. A child that returns meets the cap with a plain
// glibc allocator and a plain-sized footprint. First probe: operator new of a size that
// fails on every runtime. With plain glibc the failure is a catchable bad_alloc, which is
// exactly the channel a capped allocation failure must use; valgrind's replacement exits(1)
// inside the probe, the runtime's own deterministic statement that it cannot express that
// channel. Second probe: the process's own address-space use. Past 1 GiB an instrumenting
// runtime (SDE maps ~1.25 GiB) dominates the address space, so a cap tight enough to fail
// the test allocation starves the instrumentation's own allocator first and no subsequent
// death can be attributed to the code under test.
void rlimit_probes_or_skip() {
    // Standard signal dispositions: without them an inherited Catch2 fatal handler would
    // print a bogus failure report on the child's own death, into the parent's capture.
    std::signal(SIGABRT, SIG_DFL);
    std::signal(SIGSEGV, SIG_DFL);
    try {
        // 2^60 fails on every 64-bit runtime (mmap is hard-bounded far below it, whatever the
        // overcommit policy), and stays below gcc's max-object-size diagnostic and below
        // clang's compile-time constant array size limit (2^62 elements exceeds it). On 32-bit
        // no size gcc accepts fails everywhere (armhf limit 2^31 - 8); 2^28 can map, and it skips.
        char* probe = new char[std::size_t{1} << (std::numeric_limits<std::size_t>::digits - 4)];
        // A volatile store through the result: the new cannot be elided or assumed
        // non-null. A plain store is dead to clang, which elides the allocation at -O2
        // and would make the skip path fire on every plain clang release build.
        volatile char* const written = probe;
        written[0] = 1;
        delete[] probe;  // never reached in practice
        _exit(kSkipExit);  // an allocator this unbounded cannot be capped
    } catch (const std::bad_alloc&) {
    }
    std::ifstream statm("/proc/self/statm");
    std::size_t pages = 0;
    statm >> pages;
    if (pages == 0) _exit(2);
    const std::size_t vm = pages * static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    if (vm >= (std::size_t{1} << 30)) _exit(kSkipExit);
}

[[noreturn]] void capped_plan_child() {
    try {
        rlimit_probes_or_skip();
        const struct rlimit cap{1u << 30, 1u << 30};
        if (setrlimit(RLIMIT_AS, &cap) != 0) _exit(kSkipExit);  // no cap can be applied
        // The cap must refuse an allocation larger than itself; if it does not, it cannot
        // fail the planner's shape vector either.
        void* probe = std::malloc((std::size_t{1} << 30) + (std::size_t{256} << 20));
        // clang's InstCombine folds `malloc(N) != nullptr` to true at -O1 and deletes the
        // call outright (verified 18.1.8); the asm round-trip keeps which value came back
        // a runtime question.
        asm volatile("" : "+r"(probe));
        if (probe != nullptr) {
            std::free(probe);
            _exit(kSkipExit);
        }
        int n[1] = {8};
        const fftw_plan p = fftw_plan_dft(INT_MAX, n, nullptr, nullptr, FFTW_FORWARD,
                                          FFTW_ESTIMATE);
        const fftwf_plan q = fftwf_plan_dft(INT_MAX, n, nullptr, nullptr, FFTW_FORWARD,
                                            FFTW_ESTIMATE);
        _exit(p == nullptr && q == nullptr ? 0 : 3);
    } catch (...) {
        _exit(4);
    }
}

[[noreturn]] void capped_execute_child() {
    try {
        rlimit_probes_or_skip();
        constexpr int n = 1 << 17;
        auto* in = static_cast<fftw_complex*>(fftw_malloc(n * sizeof(fftw_complex)));
        auto* out = static_cast<fftw_complex*>(fftw_malloc(n * sizeof(fftw_complex)));
        fftw_plan p = fftw_plan_dft_1d(n, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
        if (in == nullptr || out == nullptr || p == nullptr) _exit(2);
        malloc_trim(0);
        std::ifstream statm("/proc/self/statm");
        std::size_t pages = 0;
        statm >> pages;
        if (pages == 0) _exit(2);
        const rlim_t cap = pages * static_cast<rlim_t>(sysconf(_SC_PAGESIZE)) + (rlim_t{2} << 20);
        const struct rlimit lim{cap, cap};
        if (setrlimit(RLIMIT_AS, &lim) != 0) _exit(kSkipExit);
        // A 1 GiB request dwarfs the 2 MiB headroom; if even it succeeds, the cap cannot
        // fail the engine's 4 MiB scratch request either.
        void* probe = std::malloc(std::size_t{1} << 30);
        asm volatile("" : "+r"(probe));  // see the plan case: clang folds malloc != nullptr
        if (probe != nullptr) {
            std::free(probe);
            _exit(kSkipExit);
        }
        fftw_execute(p);
        fftw_execute_dft(p, in, out);
        _exit(0);
    } catch (...) {
        _exit(4);
    }
}

}  // namespace

TEST_CASE("fftw shim: planner allocation failure returns NULL, nothing escapes the C ABI",
          "[fftw]") {
    // INT_MAX ranks a 17 GiB shape vector, allocated before any engine code runs. In a
    // forked child under a 1 GiB address-space cap the allocation throws deterministically
    // on a plain Linux host, and the planner's failure channel is a NULL plan. The child
    // skips only on its positive pre-test marker (76, or valgrind's own exit 1); every
    // other fate fails: exit 3 is a non-NULL plan under the cap, exit 4 an exception
    // crossing the C ABI, any signal a runtime abort outside the noexcept execute case.
    const pid_t pid = fork();
    REQUIRE(pid != -1);
    if (pid == 0) capped_plan_child();
    int status = 0;
    REQUIRE(waitpid(pid, &status, 0) == pid);
    CAPTURE(status);
    if (WIFEXITED(status) && WEXITSTATUS(status) == kSkipExit)
        SKIP("RLIMIT_AS cannot fail an allocation of the code under test in this runtime");
    if (WIFEXITED(status) && WEXITSTATUS(status) == 1)
        SKIP("operator new aborts instead of throwing in this runtime (probed pre-test)");
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("fftw shim: an execute-time engine failure aborts under noexcept", "[fftw]") {
    // At 2^17 f64 the iterative dif route asks the heap for 4 MiB of scratch once per
    // execute. The child trims the allocator's free headroom, then caps its address space
    // just above live use so that request throws bad_alloc. fftw_execute is noexcept, so
    // the child must die by SIGABRT; before the noexcept fix the exception escaped the
    // C ABI and the child exited 4. 2^17 stays clear of snmalloc, whose first >= 32 MiB
    // allocation would abort the capped child for a reason of its own. The child skips only
    // on its positive pre-test marker (76, or valgrind's own exit 1); every other fate --
    // exit 0 (a swallowed engine failure), exit 4 (an escaping exception), or any signal
    // other than SIGABRT -- is a failure.
    const pid_t pid = fork();
    REQUIRE(pid != -1);
    if (pid == 0) capped_execute_child();
    int status = 0;
    REQUIRE(waitpid(pid, &status, 0) == pid);
    CAPTURE(status);
    if (WIFEXITED(status)) {
        if (WEXITSTATUS(status) == kSkipExit)
            SKIP("RLIMIT_AS cannot fail an allocation of the code under test in this runtime");
        if (WEXITSTATUS(status) == 1)
            SKIP("operator new aborts instead of throwing in this runtime (probed pre-test)");
    }
    REQUIRE(WIFSIGNALED(status));
    REQUIRE(WTERMSIG(status) == SIGABRT);
}
#endif

// The case forks a child. Emscripten has no fork.
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
namespace {
// Stands in for a plan from another FFTW. It does not start with the shim's tag.
alignas(16) unsigned char foreign_plan_bytes[64] = {};

// Intel SDE reports a death by SIGABRT to the parent as exit code 127. So the child catches
// SIGABRT: it writes kAbortMark to the pipe and exits with kAbortExit.
constexpr char kAbortMark[] = "child got SIGABRT\n";
constexpr int kAbortExit = 128 + SIGABRT;

// Calls entry point `which` on the foreign plan with no other FFTW loaded. It never returns
// normally: the shim must abort, so exit code 0 means the call did not.
[[noreturn]] void foreign_plan_child(int which, int err_fd) {
    dup2(err_fd, STDERR_FILENO);
    std::signal(SIGABRT, [](int) {
        const bool wrote = write(STDERR_FILENO, kAbortMark, sizeof kAbortMark - 1) > 0;
        _exit(wrote ? kAbortExit : 1);
    });
    auto* p = reinterpret_cast<fftw_plan>(foreign_plan_bytes);
    auto* pf = reinterpret_cast<fftwf_plan>(foreign_plan_bytes);
    fftw_complex z[1] = {};
    fftwf_complex zf[1] = {};
    switch (which) {
    case 0: fftw_execute(p); break;
    case 1: fftw_execute_dft(p, z, z); break;
    case 2: fftw_destroy_plan(p); break;
    case 3: fftwf_execute(pf); break;
    case 4: fftwf_execute_dft(pf, zf, zf); break;
    case 5: fftwf_destroy_plan(pf); break;
    default: {
        // A float plan of this library is foreign to the double entry points.
        fftwf_plan own = fftwf_plan_dft_1d(8, zf, zf, FFTW_FORWARD, FFTW_ESTIMATE);
        fftw_execute(reinterpret_cast<fftw_plan>(own));
    }
    }
    _exit(0);
}
}

TEST_CASE("fftw shim: a plan from another FFTW aborts when no other FFTW is loaded", "[fftw]") {
    const char* names[] = {"fftw_execute",  "fftw_execute_dft",  "fftw_destroy_plan",
                           "fftwf_execute", "fftwf_execute_dft", "fftwf_destroy_plan"};
    for (int which = 0; which < 7; ++which) {
        int fds[2];
        REQUIRE(pipe(fds) == 0);
        const pid_t pid = fork();
        REQUIRE(pid != -1);
        if (pid == 0) {
            close(fds[0]);
            foreign_plan_child(which, fds[1]);
        }
        close(fds[1]);
        std::string err;
        char buf[256];
        for (ssize_t n; (n = read(fds[0], buf, sizeof buf)) > 0;)
            err.append(buf, static_cast<size_t>(n));
        close(fds[0]);
        int status = 0;
        REQUIRE(waitpid(pid, &status, 0) == pid);
        const std::string name = which < 6 ? names[which] : "fftw_execute";
        CAPTURE(name, status, err);
        REQUIRE(WIFEXITED(status));
        REQUIRE(WEXITSTATUS(status) == kAbortExit);
        REQUIRE(err.find(kAbortMark) != std::string::npos);
        REQUIRE(err.find("admiral_fftw: " + name + " got a plan this library did not create") !=
                std::string::npos);
    }
}

TEST_CASE("fftw shim: cleanup with no other FFTW loaded returns", "[fftw]") {
    fftw_cleanup();
    fftwf_cleanup();
}
#endif
