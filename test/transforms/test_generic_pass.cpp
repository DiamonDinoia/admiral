
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <admiral/detail/plan.hpp>

#include "utils/reference.hpp"

#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

using admiral::detail::dif_factor_plan;
using admiral::detail::plan_impl;

namespace {

template<typename T>
void check_forced(std::size_t N, const dif_factor_plan& ov, bool forward, bool in_place) {
    auto in = make_signal<T>(N);
    std::vector<std::complex<T>> out(in);
    plan_impl<T> pl(N, forward, 1, &ov);
    if (in_place)
        pl.execute(out.data(), out.data());
    else
        pl.execute(in.data(), out.data());
    require_close(out, reference_dft<T>(in, forward), fft_tol<T>(8));
}

template<typename T>
void check_forced_raw(std::size_t N, const dif_factor_plan& ov, bool forward, bool in_place) {
    auto in = make_signal<T>(N);
    std::vector<std::complex<T>> out(in);
    const auto tw = admiral::detail::build_dif_twiddle_set<T>(N, &ov);
    if (in_place)
        admiral::detail::dif_execute_in_place<T>(forward, out.data(), out.data(), N, tw, T(1));
    else
        admiral::detail::dif_execute_in_place<T>(forward, in.data(), out.data(), N, tw, T(1));
    require_close(out, reference_dft<T>(in, forward), fft_tol<T>(8));
}

// x_n = exp(i pi n (n + e) / N) with e = N mod 2 has the spectrum
// X_k = sqrt(N) exp(i pi (1/4 - (k (k - e) + e/4) / N)). No element is zero, so every twiddle
// counts.
template<typename T>
void check_chirp(std::size_t N, double tol_scale) {
    const std::uint64_t e = N % 2, M = 2 * N;
    const auto turns = [&](std::uint64_t a) {
        return static_cast<long double>(a % M) / static_cast<long double>(M);
    };
    const long double s0 =
        0.125L - static_cast<long double>(e) / (8.0L * static_cast<long double>(N));
    std::vector<std::complex<T>> in, ref, got(N);
    for (std::uint64_t k = 0; k < N; ++k) {
        in.push_back(unit_phasor<T>(turns(k * (k + e))));
        ref.push_back(unit_phasor<T>(s0 - turns(k * (k + M - e))) * T(std::sqrt(double(N))));
    }
    const dif_factor_plan chain = admiral::detail::dif_elected_chain<T>(N);
    REQUIRE(admiral::detail::dif_chain_shape_ok<T>(N, chain));
    plan_impl<T> fwd(N, true, 1, &chain);
    fwd.execute(in.data(), got.data());
    INFO("N=" << N);
    require_close(got, ref, fft_tol<T>(tol_scale));
}
}

TEMPLATE_TEST_CASE("generic prime pass: forced chains vs naive DFT", "[accuracy][generic]",
                   float, double) {
    using T = TestType;
    REQUIRE(admiral::detail::dif_is_generic_radix(31u));
    for (bool fwd : {false, true}) {
        check_forced<T>(465, dif_factor_plan{3, 31, 5}, fwd, false);
        check_forced<T>(465, dif_factor_plan{3, 31, 5}, fwd, true);
        check_forced<T>(3135, dif_factor_plan{5, 19, 11, 3}, fwd, false);
        check_forced<T>(3135, dif_factor_plan{5, 19, 11, 3}, fwd, true);
        check_forced<T>(832, dif_factor_plan{8, 13, 8}, fwd, false);
        check_forced<T>(832, dif_factor_plan{8, 13, 8}, fwd, true);
    }
    for (bool ip : {false, true}) {
        const auto ov = dif_factor_plan{5, 3, 31, 11, 5};
        const std::vector<std::complex<T>> in = make_signal<T>(25575);
        std::vector<std::complex<T>> buf(in);
        plan_impl<T> fwd(25575, true, 1, &ov), inv(25575, false, 1, &ov);
        const T unscale = T(1) / T(25575);
        if (ip) {
            fwd.execute(buf.data(), buf.data());
            inv.execute(buf.data(), buf.data(), unscale);
        } else {
            std::vector<std::complex<T>> spec(in.size());
            fwd.execute(in.data(), spec.data());
            inv.execute(spec.data(), buf.data(), unscale);
        }
        require_close(buf, in, fft_tol<T>(2));
    }
}

TEMPLATE_TEST_CASE("prime chiplet census: every pool prime vs naive DFT", "[accuracy][generic]",
                   float, double) {
    using T = TestType;
    for (const std::size_t g : admiral::detail::dif_generic_radices) {
        CAPTURE(g);
        for (bool fwd : {false, true}) {
            check_forced_raw<T>(4 * g * 4, dif_factor_plan{4, g, 4}, fwd, false);
            check_forced_raw<T>(4 * g * 4, dif_factor_plan{4, g, 4}, fwd, true);
            check_forced_raw<T>(4 * g * 8, dif_factor_plan{4, g, 8}, fwd, false);
            check_forced_raw<T>(3 * g * 7, dif_factor_plan{3, g, 7}, fwd, false);
        }
    }
}

TEMPLATE_TEST_CASE("prime chiplet pass: forced chains vs naive DFT", "[accuracy][generic]",
                   float, double) {
    using T = TestType;
    REQUIRE(admiral::detail::dif_is_generic_radix(67u));
    REQUIRE(admiral::detail::dif_is_generic_radix(97u));
    for (bool fwd : {false, true}) {
        check_forced_raw<T>(1005, dif_factor_plan{3, 67, 5}, fwd, false);
        check_forced_raw<T>(1005, dif_factor_plan{3, 67, 5}, fwd, true);
        check_forced_raw<T>(4268, dif_factor_plan{4, 97, 11}, fwd, false);
        check_forced_raw<T>(4268, dif_factor_plan{4, 97, 11}, fwd, true);
    }
    for (bool ip : {false, true}) {
        for (const auto& [N, ov] : {std::pair{std::size_t{6208}, dif_factor_plan{8, 97, 8}},
                                    {std::size_t{25564}, dif_factor_plan{7, 83, 11, 4}}}) {
            const std::vector<std::complex<T>> in = make_signal<T>(N);
            std::vector<std::complex<T>> buf(in);
            const auto tw = admiral::detail::build_dif_twiddle_set<T>(N, &ov);
            if (ip) {
                admiral::detail::dif_execute_in_place<T>(true, buf.data(), buf.data(), N, tw, T(1));
                admiral::detail::dif_execute_in_place<T>(false, buf.data(), buf.data(), N, tw,
                                                         T(1) / T(N));
            } else {
                std::vector<std::complex<T>> spec(in.size());
                admiral::detail::dif_execute_in_place<T>(true, in.data(), spec.data(), N, tw, T(1));
                admiral::detail::dif_execute_in_place<T>(false, spec.data(), buf.data(), N, tw,
                                                         T(1) / T(N));
            }
            require_close(buf, in, fft_tol<T>(2));
        }
    }
}

TEMPLATE_TEST_CASE("elected generic-pass chains: the spectrum of a chirp", "[accuracy][generic]",
                   float, double) {
    using T = TestType;
    check_chirp<T>(25575, 2.0);
    for (const std::size_t N : {83424u, 113876u, 122220u, 160688u, 194000u, 262143u})
        check_chirp<T>(N, 4.0);
    check_chirp<T>(1048575, 6.0);
}

// The first prime pass runs whole tiles and one masked tile. The column counts give every
// remainder of a tile of 16 lanes, and out of place the masked load sits at the end of the input.
TEMPLATE_TEST_CASE("the first prime pass is right at every column remainder", "[accuracy][generic]",
                   float, double) {
    using namespace admiral::detail;
    std::size_t seen = 0;
    for (std::size_t cols = 1; cols <= 45; ++cols) {
        if (!is_11_smooth(cols))
            continue;
        seen |= std::size_t{1} << (cols % 16);
        for (const std::size_t g : {std::size_t{13}, std::size_t{29}}) {
            dif_factor_plan chain{g};
            const dif_factor_plan rest =
                cols > 1 ? dif_elected_chain<TestType>(cols) : dif_factor_plan{};
            for (std::size_t i = 0; i < rest.count; ++i)
                chain.push(rest[i]);
            CAPTURE(g, cols);
            for (const bool fwd : {false, true}) {
                check_forced<TestType>(g * cols, chain, fwd, false);
                check_forced<TestType>(g * cols, chain, fwd, true);
            }
        }
    }
    REQUIRE(seen == 0xffff);
}

TEMPLATE_TEST_CASE("boundary-generic chains transform correctly", "[coverage][generic]",
                   float, double) {
    using T = TestType;
    using P = plan_impl<T>;
    using R = typename P::route_kind;
    for (const std::size_t N :
         {std::size_t{13}, std::size_t{26}, std::size_t{65}, std::size_t{806}}) {
        std::vector<std::complex<T>> in(N), out(N);
        in = make_signal<T>(N);
        plan_impl<T> fwd(N, true, 1, nullptr);
        fwd.execute(in.data(), out.data());
        require_close(out, reference_dft<T>(in, true), fft_tol<T>(4));
    }
    {
        const auto chain = dif_factor_plan{3, 31};
        std::vector<std::complex<T>> in(93), out(93);
        in = make_signal<T>(93);
        plan_impl<T> pl(93, true, 1, &chain);
        pl.execute(in.data(), out.data());
        require_close(out, reference_dft<T>(in, true), fft_tol<T>(4));
    }
    {
        // Inverse coverage for the generic-first pass: the mutation
        // plane_refs<Forward> -> plane_refs<true> in dif_pass_first_prime fails only here.
        // Radix 16 sits in the wide dif_radix_set only; narrow builds force 8*2 at the
        // same n so the generic-first shape is covered there too.
        const auto chain = poet::vector_register_count() >= 32 ? dif_factor_plan{13, 16}
                                                               : dif_factor_plan{13, 8, 2};
        check_forced<T>(208, chain, true, false);
        check_forced<T>(208, chain, false, false);
    }
    {
        REQUIRE(P::route_available(R::iterative_dif, 9603u));
        REQUIRE(P::route_available(R::iterative_dif, 776u));
        check_chirp<T>(9603, 2.0);
    }
}
