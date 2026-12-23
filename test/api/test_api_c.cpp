#include <catch2/catch_test_macros.hpp>
#include <admiral/detail/cxx_compat.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "utils/reference.hpp"

#include <admiral/admiral.h>
#include <cmath>
#include <cstring>
#include <vector>

using namespace Catch::Matchers;

TEST_CASE("C API plan reuse", "[c_api][plan]") {
    const size_t N = 32;

    adm_plan plan = nullptr;
    adm_status status = adm_plan_nd(&plan, &N, 1, nullptr);
    REQUIRE(status == ADM_SUCCESS);

    for (size_t batch = 0; batch < 5; ++batch) {
        std::vector<adm_complex> input(N);
        for (size_t i = 0; i < N; ++i) {
            input[i].real = std::sin(double(batch + i) * 0.1);
            input[i].imag = std::cos(double(batch + i) * 0.2);
        }

        std::vector<adm_complex> original = input;

        status = adm_plan_execute_forward(plan, input.data());
        REQUIRE(status == ADM_SUCCESS);

        status = adm_plan_execute_inverse(plan, input.data());
        REQUIRE(status == ADM_SUCCESS);

        require_close_c(input.data(), original.data(), N, fft_tol<double>());
    }

    adm_plan_destroy(plan);
}

static const std::vector<size_t> kSweepSizes = {
    4, 8, 16, 32, 64, 128, 256,
    3, 5, 7, 11, 13, 17, 31,
    6, 10, 12, 15, 24, 30, 100,
    121,
    127, 251
};

TEST_CASE("C API round-trip size sweep (double)", "[c_api][sweep]") {
    for (size_t N : kSweepSizes) {
        CAPTURE(N);
        std::vector<adm_complex> input(N);
        for (size_t i = 0; i < N; ++i) {
            input[i].real = std::sin(double(i) * 0.3 + 0.1);
            input[i].imag = std::cos(double(i) * 0.7 - 0.2);
        }
        std::vector<adm_complex> original = input;

        adm_plan plan = nullptr;
        REQUIRE(adm_plan_nd(&plan, &N, 1, nullptr) == ADM_SUCCESS);
        REQUIRE(plan != nullptr);
        REQUIRE(adm_plan_size(plan) == N);
        REQUIRE(adm_plan_execute_forward(plan, input.data()) == ADM_SUCCESS);
        REQUIRE(adm_plan_execute_inverse(plan, input.data()) == ADM_SUCCESS);
        adm_plan_destroy(plan);

        require_close_c(input.data(), original.data(), N, fft_tol<double>());
    }
}

TEST_CASE("C API round-trip size sweep (float)", "[c_api][sweep]") {
    for (size_t N : kSweepSizes) {
        CAPTURE(N);
        std::vector<admf_complex> input(N);
        for (size_t i = 0; i < N; ++i) {
            input[i].real = std::sin(float(i) * 0.3f + 0.1f);
            input[i].imag = std::cos(float(i) * 0.7f - 0.2f);
        }
        std::vector<admf_complex> original = input;

        adm_plan plan = nullptr;
        REQUIRE(admf_plan_nd(&plan, &N, 1, nullptr) == ADM_SUCCESS);
        REQUIRE(admf_plan_execute_forward(plan, input.data()) == ADM_SUCCESS);
        REQUIRE(admf_plan_execute_inverse(plan, input.data()) == ADM_SUCCESS);
        adm_plan_destroy(plan);

        require_close_c(input.data(), original.data(), N, fft_tol<float>());
    }
}

TEST_CASE("C API N-D round-trip identity (double)", "[c_api][nd]") {
    const std::vector<std::vector<size_t>> shapes = {
        {8, 8}, {16, 32}, {12, 15}, {17, 19}, {31, 9}, {4, 5, 6}, {8, 8, 8}};
    for (const auto& shape : shapes) {
        const size_t Ntot = shape_product(shape);
        CAPTURE(Ntot);

        std::vector<adm_complex> input(Ntot);
        for (size_t i = 0; i < Ntot; ++i) {
            input[i].real = std::sin(double(i) * 0.3 + 0.1);
            input[i].imag = std::cos(double(i) * 0.7 - 0.2);
        }
        std::vector<adm_complex> original = input;

        adm_plan plan = nullptr;
        REQUIRE(adm_plan_nd(&plan, shape.data(), shape.size(), nullptr) == ADM_SUCCESS);
        REQUIRE(adm_plan_execute_forward(plan, input.data()) == ADM_SUCCESS);
        REQUIRE(adm_plan_execute_inverse(plan, input.data()) == ADM_SUCCESS);
        adm_plan_destroy(plan);
        require_close_c(input.data(), original.data(), Ntot, fft_tol<double>());
    }
}

TEST_CASE("C API N-D round-trip identity (float)", "[c_api][nd]") {
    const std::vector<std::vector<size_t>> shapes = {{16, 16}, {12, 20}, {8, 4, 2}};
    for (const auto& shape : shapes) {
        const size_t Ntot = shape_product(shape);
        CAPTURE(Ntot);

        std::vector<admf_complex> input(Ntot);
        for (size_t i = 0; i < Ntot; ++i) {
            input[i].real = std::sin(float(i) * 0.3f + 0.1f);
            input[i].imag = std::cos(float(i) * 0.7f - 0.2f);
        }
        std::vector<admf_complex> original = input;

        adm_plan plan = nullptr;
        REQUIRE(admf_plan_nd(&plan, shape.data(), shape.size(), nullptr) == ADM_SUCCESS);
        REQUIRE(admf_plan_execute_forward(plan, input.data()) == ADM_SUCCESS);
        REQUIRE(admf_plan_execute_inverse(plan, input.data()) == ADM_SUCCESS);
        adm_plan_destroy(plan);
        require_close_c(input.data(), original.data(), Ntot, fft_tol<float>());
    }
}

TEST_CASE("C API N-D shape {1,N}/{N,1} matches 1D (double)", "[c_api][nd]") {
    for (size_t N : {8u, 16u, 13u, 31u}) {
        CAPTURE(N);
        std::vector<adm_complex> base(N);
        for (size_t i = 0; i < N; ++i) {
            base[i].real = std::sin(double(i) * 0.5 + 0.2);
            base[i].imag = std::cos(double(i) * 0.4 - 0.3);
        }

        std::vector<adm_complex> one_d = base;
        adm_plan one = nullptr;
        REQUIRE(adm_plan_nd(&one, &N, 1, nullptr) == ADM_SUCCESS);
        REQUIRE(adm_plan_execute_forward(one, one_d.data()) == ADM_SUCCESS);
        adm_plan_destroy(one);

        for (const std::vector<size_t>& shape : {std::vector<size_t>{1, N},
                                                 std::vector<size_t>{N, 1}}) {
            std::vector<adm_complex> nd = base;
            adm_plan plan = nullptr;
            REQUIRE(adm_plan_nd(&plan, shape.data(), shape.size(), nullptr) == ADM_SUCCESS);
            REQUIRE(adm_plan_execute_forward(plan, nd.data()) == ADM_SUCCESS);
            adm_plan_destroy(plan);
            require_close_c(nd.data(), one_d.data(), N, fft_tol<double>());
        }
    }
}

TEST_CASE("C API threaded plans (double)", "[c_api][plan][threads]") {
    const size_t N = 1 << 16;
    std::vector<adm_complex> in(N);
    for (size_t i = 0; i < N; ++i) {
        in[i].real = std::sin(0.7 * double(i)) - 0.3;
        in[i].imag = std::cos(0.3 * double(i)) + 0.2;
    }
    adm_plan p1 = nullptr, p4 = nullptr;
    const adm_options serial = {1, ADM_EFFORT_ESTIMATE, 0};
    const adm_options four = {4, ADM_EFFORT_ESTIMATE, 0};
    const adm_options automatic = {0, ADM_EFFORT_ESTIMATE, 0};
    REQUIRE(adm_plan_nd(&p1, &N, 1, &serial) == ADM_SUCCESS);
    REQUIRE(adm_plan_nd(&p4, &N, 1, &four) == ADM_SUCCESS);
    std::vector<adm_complex> a = in, b = in;
    REQUIRE(adm_plan_execute_forward(p1, a.data()) == ADM_SUCCESS);
    REQUIRE(adm_plan_execute_forward(p4, b.data()) == ADM_SUCCESS);
    require_close_c(b.data(), a.data(), N, fft_tol<double>(8));
    adm_plan pa = nullptr;
    REQUIRE(adm_plan_nd(&pa, &N, 1, &automatic) == ADM_SUCCESS);
    std::vector<adm_complex> c = in;
    REQUIRE(adm_plan_execute_forward(pa, c.data()) == ADM_SUCCESS);
    require_close_c(c.data(), a.data(), N, fft_tol<double>(8));
    adm_plan pn = nullptr;
    const size_t shape[2] = {64, 512};
    REQUIRE(adm_plan_nd(&pn, shape, 2, nullptr) == ADM_SUCCESS);
    std::vector<adm_complex> d(64 * 512);
    for (size_t i = 0; i < d.size(); ++i) {
        d[i].real = std::sin(0.1 * double(i));
        d[i].imag = std::cos(0.2 * double(i));
    }
    const std::vector<adm_complex> d0 = d;
    REQUIRE(adm_plan_execute_forward(pn, d.data()) == ADM_SUCCESS);
    REQUIRE(adm_plan_execute_inverse(pn, d.data()) == ADM_SUCCESS);
    require_close_c(d.data(), d0.data(), d.size(), fft_tol<double>(2));
    adm_plan_destroy(p1);
    adm_plan_destroy(p4);
    adm_plan_destroy(pa);
    adm_plan_destroy(pn);
}

namespace {

// Tone x[n] = exp(+2*pi*i*sum_d k_d*n_d/N_d). With the forward kernel exp(-2*pi*i*k*n/N)
// (include/admiral/admiral.hpp:82), the unscaled forward spectrum is N at bin k and 0 elsewhere.
// `fwd` and `inv` run one transform in place. The shape {N_d} may have rank 1.
template <typename T, typename C, typename Fwd, typename Inv>
void check_tone(const std::vector<size_t>& shape, const std::vector<size_t>& k, Fwd fwd, Inv inv) {
    const size_t Ntot = shape_product(shape);
    std::vector<C> x(Ntot);
    size_t kbin = 0;
    for (size_t d = 0; d < shape.size(); ++d) kbin = kbin * shape[d] + k[d];
    for (size_t i = 0; i < Ntot; ++i) {
        long double turns = 0;
        size_t rem = i;
        for (size_t d = shape.size(); d-- > 0;) {
            turns += turn_fraction(k[d], rem % shape[d], shape[d]);
            rem /= shape[d];
        }
        const auto p = unit_phasor<T>(turns);
        x[i].real = p.real();
        x[i].imag = p.imag();
    }
    const std::vector<C> tone = x;

    REQUIRE(fwd(x.data()) == ADM_SUCCESS);
    const double tol = fft_tol<T>() * static_cast<double>(Ntot);
    for (size_t i = 0; i < Ntot; ++i) {
        CAPTURE(i, Ntot);
        REQUIRE(std::abs(static_cast<double>(x[i].real) - (i == kbin ? double(Ntot) : 0.0)) <= tol);
        REQUIRE(std::abs(static_cast<double>(x[i].imag)) <= tol);
    }

    REQUIRE(inv(x.data()) == ADM_SUCCESS);
    require_close_c(x.data(), tone.data(), Ntot, fft_tol<T>());
}

}  // namespace

TEST_CASE("C API pins direction and scale on a tone", "[c_api][plan][nd]") {
    // Ntot 24 matches no single extent of {4, 6}; k is neither 0 nor N/2, so -k is a different bin.
    const std::vector<size_t> shape1 = {24}, k1 = {5};
    const std::vector<size_t> shape2 = {4, 6}, k2 = {1, 2};

    SECTION("double 1-D plan") {
        adm_plan plan = nullptr;
        REQUIRE(adm_plan_nd(&plan, shape1.data(), 1, nullptr) == ADM_SUCCESS);
        check_tone<double, adm_complex>(
            shape1, k1, [&](adm_complex* d) { return adm_plan_execute_forward(plan, d); },
            [&](adm_complex* d) { return adm_plan_execute_inverse(plan, d); });
        adm_plan_destroy(plan);
    }
    SECTION("float 1-D plan") {
        adm_plan plan = nullptr;
        REQUIRE(admf_plan_nd(&plan, shape1.data(), 1, nullptr) == ADM_SUCCESS);
        check_tone<float, admf_complex>(
            shape1, k1, [&](admf_complex* d) { return admf_plan_execute_forward(plan, d); },
            [&](admf_complex* d) { return admf_plan_execute_inverse(plan, d); });
        adm_plan_destroy(plan);
    }
    SECTION("double N-D plan") {
        adm_plan plan = nullptr;
        REQUIRE(adm_plan_nd(&plan, shape2.data(), shape2.size(), nullptr) == ADM_SUCCESS);
        check_tone<double, adm_complex>(
            shape2, k2, [&](adm_complex* d) { return adm_plan_execute_forward(plan, d); },
            [&](adm_complex* d) { return adm_plan_execute_inverse(plan, d); });
        adm_plan_destroy(plan);
    }
    SECTION("float N-D plan") {
        adm_plan plan = nullptr;
        REQUIRE(admf_plan_nd(&plan, shape2.data(), shape2.size(), nullptr) == ADM_SUCCESS);
        check_tone<float, admf_complex>(
            shape2, k2, [&](admf_complex* d) { return admf_plan_execute_forward(plan, d); },
            [&](admf_complex* d) { return admf_plan_execute_inverse(plan, d); });
        adm_plan_destroy(plan);
    }
}
