#pragma once

// The long double engine states, for the long double API TU only (inst_api.cpp.in). That TU is
// the one built without fast math (dd_fft.hpp), so no other TU parses the long double engine.

#include "admiral/detail/dd_fft.hpp"
#include "admiral/detail/scalar_fft.hpp"

namespace admiral::detail {

template<>
struct plan_body<long double> final : plan_state<long double> {
    scalar_plan_state<long double, ld_c2c_t<long double>> s;
    plan_body(span<const std::size_t> shape, const admiral::options& opts)
        : s(shape, opts.nthreads, opts.pin_threads, opts.eff == admiral::effort::fast) {}

    [[nodiscard]] std::size_t size() const noexcept override { return s.size(); }
    void run(bool is_forward, std::complex<long double>* data, long double fct) const override {
        s.run(is_forward, data, fct);
    }
    void run(bool is_forward, const std::complex<long double>* src, std::complex<long double>* dst,
             long double fct) const override {
        s.run(is_forward, src, dst, fct);
    }
};

template<>
struct real_body<long double> final : real_state<long double> {
    scalar_real_state<long double, ld_c2c_t<long double>, ld_r2c_t<long double>> s;
    real_body(span<const std::size_t> shape, const admiral::options& opts)
        : s(shape, opts.nthreads, opts.pin_threads, opts.eff == admiral::effort::fast) {}

    [[nodiscard]] std::size_t real_size() const noexcept override { return s.real_size(); }
    [[nodiscard]] std::size_t cplx_size() const noexcept override { return s.cplx_size(); }
    void forward(const long double* in, std::complex<long double>* out,
                 long double fct) const override {
        s.forward(in, out, fct);
    }
    void inverse(std::complex<long double>* spec, long double* out,
                 long double fct) const override {
        s.inverse(spec, out, fct);
    }
};

}
