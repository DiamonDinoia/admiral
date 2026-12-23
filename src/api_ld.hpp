#pragma once

// The long double engine states, for the long double API TU only (inst_api.cpp.in). That TU is
// the one built without fast math (dd_fft.hpp), so no other TU parses the long double engine.

#include "admiral/detail/dd_fft.hpp"
#include "admiral/detail/scalar_fft.hpp"

#ifdef ADM_DISPATCH

namespace admiral::detail {

template<>
struct plan_state_impl<long double> final : plan_state<long double> {
    scalar_plan_state<long double, ld_c2c_t<long double>> s;
    plan_state_impl(span<const std::size_t> shape, const admiral::options& opts);
    [[nodiscard]] std::size_t size() const noexcept override;
    void run(bool is_forward, std::complex<long double>* data, long double fct) const override;
    void run(bool is_forward, const std::complex<long double>* src, std::complex<long double>* dst,
             long double fct) const override;
};

template<>
struct real_state_impl<long double> final : real_state<long double> {
    scalar_real_state<long double, ld_c2c_t<long double>, ld_r2c_t<long double>> s;
    real_state_impl(span<const std::size_t> shape, const admiral::options& opts);
    [[nodiscard]] std::size_t real_size() const noexcept override;
    [[nodiscard]] std::size_t cplx_size() const noexcept override;
    void forward(const long double* in, std::complex<long double>* out,
                 long double fct) const override;
    void inverse(std::complex<long double>* spec, long double* out, long double fct) const override;
};

plan_state_impl<long double>::plan_state_impl(span<const std::size_t> shape,
                                              const admiral::options& opts)
    : s(shape, opts.nthreads, opts.pin_threads, opts.eff == admiral::effort::fast) {}

real_state_impl<long double>::real_state_impl(span<const std::size_t> shape,
                                              const admiral::options& opts)
    : s(shape, opts.nthreads, opts.pin_threads, opts.eff == admiral::effort::fast) {}

std::size_t plan_state_impl<long double>::size() const noexcept {
    return s.size();
}

void plan_state_impl<long double>::run(bool is_forward, std::complex<long double>* data,
                                       long double fct) const {
    s.run(is_forward, data, fct);
}

void plan_state_impl<long double>::run(bool is_forward, const std::complex<long double>* src,
                                       std::complex<long double>* dst, long double fct) const {
    s.run(is_forward, src, dst, fct);
}

std::size_t real_state_impl<long double>::real_size() const noexcept {
    return s.real_size();
}

std::size_t real_state_impl<long double>::cplx_size() const noexcept {
    return s.cplx_size();
}

void real_state_impl<long double>::forward(const long double* in, std::complex<long double>* out,
                                           long double fct) const {
    s.forward(in, out, fct);
}

void real_state_impl<long double>::inverse(std::complex<long double>* spec, long double* out,
                                           long double fct) const {
    s.inverse(spec, out, fct);
}

} // namespace admiral::detail

#else

namespace admiral {

namespace detail {

template<>
struct plan_state<long double> : scalar_plan_state<long double, ld_c2c_t<long double>> {
    plan_state(span<const std::size_t> shape, const admiral::options& opts);
};

template<>
struct real_state<long double>
    : scalar_real_state<long double, ld_c2c_t<long double>, ld_r2c_t<long double>> {
    real_state(span<const std::size_t> shape, const admiral::options& opts);
};

plan_state<long double>::plan_state(span<const std::size_t> shape, const admiral::options& opts)
    : scalar_plan_state(shape, opts.nthreads, opts.pin_threads, opts.eff == admiral::effort::fast) {
}

real_state<long double>::real_state(span<const std::size_t> shape, const admiral::options& opts)
    : scalar_real_state(shape, opts.nthreads, opts.pin_threads, opts.eff == admiral::effort::fast) {
}

} // namespace detail

} // namespace admiral

#endif
