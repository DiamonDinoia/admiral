#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include "utils/reference.hpp"

#include <admiral/admiral.hpp>
#include <admiral/detail/simd.hpp>
#include <admiral/detail/four_step_large.hpp>
#include <admiral/detail/plan.hpp>
#include <admiral/detail/scratch.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

template<typename T>
std::vector<std::complex<T>> tone_input(std::size_t N, std::size_t K) {
    std::vector<std::complex<T>> v(N);
    for (std::size_t n = 0; n < N; ++n) v[n] = unit_phasor<T>(turn_fraction(K, n, N));
    return v;
}

template<typename T>
std::vector<std::complex<T>> tone_spectrum(std::size_t N, std::size_t K) {
    std::vector<std::complex<T>> ref(N, std::complex<T>(0, 0));
    ref[K] = std::complex<T>(static_cast<T>(N), 0);
    return ref;
}

template<typename T>
struct offset_buffer {
    static constexpr std::size_t kAlign = admiral::detail::span_align<T>;
    std::vector<std::complex<T>> storage;
    std::complex<T>* ptr;
    explicit offset_buffer(std::size_t n, std::size_t off_elems)
        : storage(n + kAlign / sizeof(std::complex<T>) + off_elems) {
        auto base = reinterpret_cast<std::uintptr_t>(storage.data());
        std::size_t pad = (kAlign - (base % kAlign)) % kAlign / sizeof(std::complex<T>);
        ptr = storage.data() + pad + off_elems;
    }
};

constexpr std::size_t kBelowFuse = 1048576;
constexpr std::size_t kRect2M    = 2097152;
constexpr std::size_t kNonPow2   = 2073600;
constexpr std::size_t kAboveFuse = 8294400;

}

TEST_CASE("four_step_large forward vs analytical (double)", "[large][fourstep][emu-skip]") {
    // The serial line is probed per process; pin the fallback so the route names are the
    // constant this case was written against, not one host's measurement.
    const admiral::detail::large_route_serial_override_scope pin(12 << 20, 0);
    for (const std::size_t N : {kBelowFuse, kRect2M, kNonPow2}) {
        CAPTURE(N);
        CHECK(std::string(admiral::detail::plan_impl<double>(N, true).route_name())
              == "four_step_large");
        const std::size_t K = N / 4 + 7;
        const auto in  = tone_input<double>(N, K);
        const auto ref = tone_spectrum<double>(N, K);

        auto plan = admiral::plan<double>(N);
        auto out = in;
        plan.forward(admiral::span(out));

        require_close(out, ref, fft_tol<double>());
    }
}

TEST_CASE("four_step_large round-trip identity (double)", "[large][fourstep]") {
    const admiral::detail::large_route_serial_override_scope pin(12 << 20, 0);
    for (const std::size_t N : {kBelowFuse, kRect2M, kNonPow2, kAboveFuse}) {
        CAPTURE(N);
        CHECK(std::string(admiral::detail::plan_impl<double>(N, true).route_name())
              == "four_step_large");
        const auto in = make_input<double>(N, 77u + unsigned(N));
        auto plan = admiral::plan<double>(N);

        auto data = in;
        plan.forward(admiral::span(data));
        plan.inverse(admiral::span(data));

        require_close(data, in, fft_tol<double>());
    }
}

TEST_CASE("four_step_large impulse flatness (double)", "[large][fourstep]") {
    const admiral::detail::large_route_serial_override_scope pin(12 << 20, 0);
    constexpr std::size_t N = 1048576;
    const std::size_t n0 = 97;
    std::vector<std::complex<double>> in(N, {0.0, 0.0}), out(N);
    in[n0] = {1.0, 0.0};
    auto plan = admiral::plan<double>(N);
    plan.forward(in.data(), out.data());

    std::vector<std::complex<double>> ref(N);
    for (std::size_t k = 0; k < N; ++k)
        ref[k] = std::conj(unit_phasor<double>(turn_fraction(n0, k, N)));
    require_close(out, ref, fft_tol<double>());
}

TEST_CASE("four_step_large fused-band impulse (double)", "[large][fourstep][emu-skip]") {
    const admiral::detail::large_route_serial_override_scope pin(12 << 20, 0);
    for (const std::size_t N : {kRect2M, std::size_t{4194304}}) {
        CAPTURE(N);
        const std::size_t n0 = N / 8 + 97;
        std::vector<std::complex<double>> in(N, {0.0, 0.0});
        in[n0] = {1.0, 0.0};
        auto plan = admiral::plan<double>(N);

        std::vector<std::complex<double>> fwd_ref(N), inv_ref(N);
        for (std::size_t k = 0; k < N; ++k) {
            fwd_ref[k] = std::conj(unit_phasor<double>(turn_fraction(n0, k, N)));
            inv_ref[k] = unit_phasor<double>(turn_fraction(n0, k, N)) / double(N);
        }

        std::vector<std::complex<double>> out(N);
        plan.forward(in.data(), out.data());
        require_close(out, fwd_ref, fft_tol<double>());
        plan.inverse(in.data(), out.data());
        require_close(out, inv_ref, fft_tol<double>());

        auto ip = in;
        plan.forward(admiral::span(ip));
        require_close(ip, fwd_ref, fft_tol<double>());
        ip = in;
        plan.inverse(admiral::span(ip));
        require_close(ip, inv_ref, fft_tol<double>());
    }
}

TEST_CASE("four_step_large tone and impulse (float)", "[large][fourstep]") {
    const admiral::detail::large_route_serial_override_scope pin(0, (16 << 20) - 1);
    for (const auto& [N, nt] : {std::pair{std::size_t{4194304}, std::size_t{1}},
                                {std::size_t{2097152}, std::size_t{1}},
                                {std::size_t{1048576}, std::size_t{16}}}) {
        CAPTURE(N, nt);
        CHECK(std::string(admiral::detail::plan_impl<float>(N, true, nt).route_name())
              == "four_step_large");
        const std::size_t K = N / 4 + 7;
        const auto in  = tone_input<float>(N, K);
        const auto ref = tone_spectrum<float>(N, K);
        auto plan = admiral::plan<float>({N}, {nt});
        std::vector<std::complex<float>> out(N);
        plan.forward(in.data(), out.data());
        require_close(out, ref, fft_tol<float>(64));

        std::vector<std::complex<float>> imp(N, {0.0f, 0.0f}), got(N), iref(N);
        imp[N / 8 + 97] = {1.0f, 0.0f};
        plan.inverse(imp.data(), got.data());
        for (std::size_t k = 0; k < N; ++k)
            iref[k] = unit_phasor<float>(turn_fraction(N / 8 + 97, k, N)) / float(N);
        require_close(got, iref, fft_tol<float>(64));
    }
}

TEMPLATE_TEST_CASE("execute() input/output alignment variants vs analytical",
                   "[large][align]", float, double) {
    using T = TestType;
    for (const std::size_t N : {std::size_t{4096}, std::size_t{1048576}}) {
        CAPTURE(N);
        const std::size_t K = N / 4 + 7;
        const auto in  = tone_input<T>(N, K);
        const auto ref = tone_spectrum<T>(N, K);
        const double tol = fft_tol<T>();
        auto plan = admiral::plan<T>(N);

        for (const std::size_t in_off : {std::size_t{0}, std::size_t{1}}) {
            for (const std::size_t out_off : {std::size_t{0}, std::size_t{1}}) {
                CAPTURE(in_off, out_off);
                offset_buffer<T> src(N, in_off);
                offset_buffer<T> dst(N, out_off);
                std::copy(in.begin(), in.end(), src.ptr);

                plan.forward(src.ptr, dst.ptr);

                std::vector<std::complex<T>> got(dst.ptr, dst.ptr + N);
                require_close(got, ref, tol);

                for (std::size_t i = 0; i < N; ++i) REQUIRE(src.ptr[i] == in[i]);
            }
        }
    }
}

TEMPLATE_TEST_CASE("out-aliased SoA pair equals the 4-plane path", "[dif][align]", float, double) {
    using T = TestType;
    std::size_t fired = 0;
    for (const std::size_t N :
         {std::size_t{2000}, std::size_t{4096}, std::size_t{6000}, std::size_t{12288},
          std::size_t{24576}, std::size_t{49152}, std::size_t{65536}}) {
        const auto tw = admiral::detail::build_dif_twiddle_set<T>(N);
        const auto in = tone_input<T>(N, N / 4 + 7);
        for (const bool forward : {true, false}) {
            offset_buffer<T> aligned(N, 0), off(N, 1);
            if (!tw.tape[forward ? 0 : 1].out_aliasable) continue;
            CAPTURE(N, forward);
            ++fired;
            admiral::detail::dif_execute_in_place<T>(forward, in.data(), aligned.ptr, N, tw, T(1));
            admiral::detail::dif_execute_in_place<T>(forward, in.data(), off.ptr, N, tw, T(1));
            require_close(std::vector<std::complex<T>>(off.ptr, off.ptr + N),
                          std::vector<std::complex<T>>(aligned.ptr, aligned.ptr + N),
                          fft_tol<T>());

            offset_buffer<T> ip(N, 0);
            std::copy(in.begin(), in.end(), ip.ptr);
            admiral::detail::dif_execute_in_place<T>(forward, ip.ptr, ip.ptr, N, tw, T(1));
            for (std::size_t i = 0; i < N; ++i) REQUIRE(ip.ptr[i] == aligned.ptr[i]);
        }
    }
    CAPTURE(fired);
    REQUIRE(fired > 0);
}

TEMPLATE_TEST_CASE("four_step_transpose_inplace vs naive", "[large][fourstep]", float, double) {
    using T = TestType;
    static constexpr std::size_t shapes[][2] = {{64, 64}, {32, 96}, {96, 32},
                                                {48, 80}, {49, 128}, {33, 100}, {1626, 1627}};
    for (const auto& s : shapes) {
        const std::size_t R = s[0], C = s[1];
        CAPTURE(R, C);
        std::vector<std::complex<T>> m(R * C), want(R * C);
        for (std::size_t i = 0; i < R * C; ++i)
            m[i] = {static_cast<T>(i), static_cast<T>(2 * i + 1)};
        for (std::size_t i = 0; i < R; ++i)
            for (std::size_t j = 0; j < C; ++j) want[j * R + i] = m[i * C + j];
        admiral::detail::four_step_transpose_inplace<T>(m.data(), R, C, nullptr);
        REQUIRE(m == want);
    }
}

TEST_CASE("WS-3 sweep-bits invariant pins the pool gate", "[large][fourstep]") {
    using admiral::detail::fsl_ws_engaged;
    admiral::detail::thread_pool pool(4);
    // ADM_THREADS == 0 leaves a serial no-op pool whose size() is 1, so the gate reads false and
    // the sweep below runs serially; the bit-identity it checks holds either way.
    REQUIRE(fsl_ws_engaged(&pool) == (ADM_THREADS != 0));
    REQUIRE(!fsl_ws_engaged(nullptr));
    constexpr std::size_t N = std::size_t{1} << 21;
    const auto in = make_input<double>(N, 0xA11);
    admiral::detail::four_step_large_plan<double> fsp(N, true);
    std::vector<std::complex<double>> buf(N + 16), off(N + 16);
    fsp.execute(in.data(), buf.data(), 1.0, &pool);
    fsp.execute(in.data(), off.data() + 1, 1.0, &pool);
    REQUIRE(std::memcmp(buf.data(), off.data() + 1, N * sizeof(std::complex<double>)) == 0);
    std::vector<std::complex<double>> st0(N + 16);
    fsp.execute(in.data(), st0.data(), 1.0, nullptr);
    for (std::size_t i = 0; i < N; ++i)
        REQUIRE(std::abs(st0[i] - buf[i]) <= 1e-9 * std::max(1.0, std::abs(buf[i])));
}

TEST_CASE("streaming transpose band matches the cached one bit for bit", "[large][fourstep]") {
    using admiral::detail::four_step_transpose_band;
    using admiral::detail::four_step_stream_ok;
    constexpr std::size_t A = xsimd::batch<double>::arch_type::alignment();
    constexpr std::size_t n1 = 64, n2 = 128;

    // The gate decides whether the streaming arm ever runs, so it is checked in both directions
    // before the kernel is. span_align is max(arch alignment, 64), so offset_buffer supplies an
    // arch-aligned base on every target and the positive control is not host-specific. With l3
    // unprobed (Darwin arm64) the gate is closed outright and `huge` collapses to 0, so the
    // positive control is meaningful only where l3 is probed.
    const std::size_t l3 = admiral::detail::cpu_cache().l3;
    const std::size_t huge = 64 * l3;
    offset_buffer<double> aligned(n1 * n2, 0);
    REQUIRE(reinterpret_cast<std::uintptr_t>(aligned.ptr) % A == 0);
    CHECK(four_step_stream_ok<double>(aligned.ptr, n2, huge) == (l3 != 0));
    CHECK(!four_step_stream_ok<double>(aligned.ptr, n2, 0));

    // One T past the base, never dereferenced. Shifting by a whole complex would still be
    // arch-aligned wherever A is 16, so that control could not fail on SSE. Where A is one T
    // (xsimd's emulated arch) no T address is misaligned, so the control does not exist there.
    if constexpr (A > sizeof(double)) {
        const auto* shifted = reinterpret_cast<const std::complex<double>*>(
            reinterpret_cast<const double*>(aligned.ptr) + 1);
        CHECK(!four_step_stream_ok<double>(shifted, n2, huge));
    }

    // A row pitch that is not a whole number of arch vectors fails only where one arch vector
    // is wider than one complex: the gate quotes "(n2 * 2 * sizeof(T)) % A" against the arch
    // alignment (four_step_large.hpp, "An arch-aligned base plus a row pitch that is a whole
    // number of arch vectors makes every such address arch-aligned"). One complex<double> is
    // 16 bytes; where A is 16 (x86-64, NEON, and rvv at every VLEN — xsimd pins rvv alignment
    // to 16) every whole-complex pitch is a whole number of arch vectors and the control does
    // not exist. Key it to A, not to the batch width: A > 2 * sizeof(double).
    if constexpr (A > 2 * sizeof(double)) {
        CHECK(!four_step_stream_ok<double>(aligned.ptr, n2 + 1, huge));
    }

    const auto in = make_input<double>(n1 * n2, 0x5EED);
    offset_buffer<double> cached(n1 * n2, 0), streamed(n1 * n2, 0);
    std::fill_n(cached.ptr, n1 * n2, std::complex<double>(-1.0, -1.0));
    std::fill_n(streamed.ptr, n1 * n2, std::complex<double>(-1.0, -1.0));
    four_step_transpose_band<double, false>(in.data(), cached.ptr, n1, n1, n2, 0, n2);
    four_step_transpose_band<double, true>(in.data(), streamed.ptr, n1, n1, n2, 0, n2);
    admiral::detail::stream_store_fence();
    REQUIRE(std::memcmp(cached.ptr, streamed.ptr, n1 * n2 * sizeof(std::complex<double>)) == 0);

    // A transpose that wrote nothing would also compare equal, so one element is checked
    // against the source it came from.
    REQUIRE(streamed.ptr[1 * n2 + 0] == in[0 * n1 + 1]);
}

TEST_CASE("2^24 impulse against the analytic spectrum, aligned out-of-place",
          "[large][fourstep]") {
    // Coverage stopped at 2^23. Two 256 MiB buffers is the whole budget, so the reference is
    // recomputed per element instead of materialized.
    constexpr std::size_t N = std::size_t{1} << 24;
    const std::size_t n0 = N / 3 + 11;
    offset_buffer<double> in(N, 0), out(N, 0);
    std::fill_n(in.ptr, N, std::complex<double>(0.0, 0.0));
    in.ptr[n0] = {1.0, 0.0};

    admiral::plan<double> p(N, {std::size_t{1}, admiral::effort::estimate});
    REQUIRE(std::string(admiral::detail::plan_impl<double>(N, true).route_name())
            == "four_step_large");
    p.forward(in.ptr, out.ptr);

    // Whether the streaming arm ran depends on this host's L3, so the test says which path it
    // measured instead of assuming one. The check is not the byte line restated: it fails if
    // this buffer stops satisfying the arm's alignment condition while the byte line still asks
    // for it, which is how a silently non-streaming run would look.
    const auto split = admiral::detail::choose_fused_large_split<double>(N);
    REQUIRE(split.valid());
    const std::size_t bytes = N * sizeof(std::complex<double>);
    const std::size_t l3 = admiral::detail::cpu_cache().l3;
    const bool streamed = admiral::detail::four_step_stream_ok<double>(out.ptr, split.n2, bytes);
    std::cout << "[2^24 aligned out-of-place] " << bytes / (1024 * 1024) << " MiB, L3 "
              << l3 / (1024 * 1024) << " MiB, streaming transpose = " << streamed << '\n';
    CHECK(streamed == (l3 != 0 && bytes >= admiral::detail::kFourStepStreamL3Mult * l3));

    const double tol = fft_tol<double>();
    double worst = 0.0;
    std::size_t worst_k = 0;
    for (std::size_t k = 0; k < N; ++k) {
        const auto ref = std::conj(unit_phasor<double>(turn_fraction(n0, k, N)));
        const double e = std::abs(out.ptr[k] - ref);
        if (e > worst) { worst = e; worst_k = k; }
    }
    CAPTURE(worst_k, worst, tol, streamed);
    CHECK(worst <= tol);
}

TEST_CASE("WS-3 impulse flatness at 2^23, serial and auto", "[large][fourstep]") {
    constexpr std::size_t N = std::size_t{1} << 23;
    const std::size_t n0 = N / 5 + 13;
    std::vector<std::complex<double>> in(N, {0.0, 0.0}), out(N);
    in[n0] = {1.0, 0.0};
    std::vector<std::complex<double>> ref(N);
    for (std::size_t k = 0; k < N; ++k)
        ref[k] = std::conj(unit_phasor<double>(turn_fraction(n0, k, N)));
    for (const std::size_t nt : {std::size_t{1}, std::size_t{0}}) {
        CAPTURE(nt);
        admiral::plan<double> p(N, {nt, admiral::effort::estimate});
        p.forward(in.data(), out.data());
        require_close(out, ref, fft_tol<double>());
    }
}

TEST_CASE("2^25 impulse against the analytic spectrum, aligned out-of-place",
          "[large][fourstep][emu-skip]") {
    // Coverage stopped at 2^24 (test above). Two 512 MiB buffers is the whole budget, so the
    // reference is recomputed per element instead of materialized.
    constexpr std::size_t N = std::size_t{1} << 25;
    const std::size_t n0 = N / 3 + 11;
    offset_buffer<double> in(N, 0), out(N, 0);
    std::fill_n(in.ptr, N, std::complex<double>(0.0, 0.0));
    in.ptr[n0] = {1.0, 0.0};

    admiral::plan<double> p(N, {std::size_t{1}, admiral::effort::estimate});
    REQUIRE(std::string(admiral::detail::plan_impl<double>(N, true).route_name())
            == "four_step_large");
    p.forward(in.ptr, out.ptr);

    const auto split = admiral::detail::choose_fused_large_split<double>(N);
    REQUIRE(split.valid());
    const std::size_t bytes = N * sizeof(std::complex<double>);
    const std::size_t l3 = admiral::detail::cpu_cache().l3;
    const bool streamed = admiral::detail::four_step_stream_ok<double>(out.ptr, split.n2, bytes);
    std::cout << "[2^25 aligned out-of-place] " << bytes / (1024 * 1024) << " MiB, L3 "
              << l3 / (1024 * 1024) << " MiB, streaming transpose = " << streamed << '\n';
    CHECK(streamed == (l3 != 0 && bytes >= admiral::detail::kFourStepStreamL3Mult * l3));

    const double tol = fft_tol<double>();
    double worst = 0.0;
    std::size_t worst_k = 0;
    for (std::size_t k = 0; k < N; ++k) {
        const auto ref = std::conj(unit_phasor<double>(turn_fraction(n0, k, N)));
        const double e = std::abs(out.ptr[k] - ref);
        if (e > worst) { worst = e; worst_k = k; }
    }
    CAPTURE(worst_k, worst, tol, streamed);
    CHECK(worst <= tol);
}

namespace {

// Rows of twist_row against the 106-bit fold. Where the long double fold runs off the pow2
// circle, every entry lies within 0.26 eps(T) of it (a correctly rounded entry: 0.25; a double
// product of the same anchors and seeds: 0.66 to 1.0 for double). Elsewhere twist_row is the
// per-entry sincos_turns read, bit for bit. Returns the count of rows that took the product.
template<typename T, bool Forward>
std::size_t check_twist_rows(std::size_t N) {
    using namespace admiral::detail;
    const std::size_t M = bit_ceil(static_cast<std::size_t>(std::sqrt(double(N))) + 1);
    const bool product =
        kWideLongDouble && ld_full_precision() && !portable_trig::pow2_circle_ok(N);
    for (const auto& [step, n] : {std::pair{std::size_t{1}, M}, std::pair{M, (N - 1) / M + 1}}) {
        std::vector<std::complex<T>> row(n);
        twist_row<T, Forward>(step, N, n, row.data());
        double worst = 0.0;
        std::size_t moved = 0;
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t num = i * step % N;
            if (Forward && num != 0) num = N - num;
            const auto w = sincos_turns_fold<ct_dd>(false, num, N);
            worst = std::max({worst, std::abs((w.c.hi - double(row[i].real())) + w.c.lo),
                              std::abs((w.s.hi - double(row[i].imag())) + w.s.lo)});
            const auto [sn, cs] = portable_trig::sincos_turns<Forward>(i * step, N);
            moved += row[i] != std::complex<T>(static_cast<T>(cs), static_cast<T>(sn));
        }
        CAPTURE(N, step, n, Forward, sizeof(T), product, worst, moved);
        if (product) CHECK(worst <= 0.26 * double(std::numeric_limits<T>::epsilon()));
        else CHECK(moved == 0);
    }
    return product ? 2 : 0;
}

}  // namespace

TEST_CASE("large-route twist rows: within 0.26 eps off the circle, the circle reads on it",
          "[large][fourstep][twiddles]") {
    const std::size_t sizes[] = {32768, 44100, 65536, 100000, 131072, 1048576, 9699690};
    std::size_t product = 0;
    for (const std::size_t N : sizes) {
        product += check_twist_rows<float, true>(N) + check_twist_rows<float, false>(N);
        product += check_twist_rows<double, true>(N) + check_twist_rows<double, false>(N);
    }
    const bool wide = admiral::detail::kWideLongDouble && admiral::detail::ld_full_precision();
    std::cout << "[twist rows] " << product << " rows took the long double product, checked "
              << "against the 106-bit fold; the rest equal the per-entry read bit for bit\n";
    if (wide) REQUIRE(product > 0);
}
