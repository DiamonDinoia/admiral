#pragma once

// The public members, one definition for both builds. The including file sits inside
// namespace admiral and declares ops<T>() first. Under ADM_DISPATCH it is the tier table of
// api_tier.hpp. Without it, it is direct_ops of cpp_api.hpp. Either way ops<T>() supplies
// the state factories and the one-shots, which run the engine plan of this build.

template<typename T>
plan<T>::plan(span<const std::size_t> shape, const options& opts) : m{ops<T>().plan(shape, opts)} {}

template<typename T>
plan<T>::~plan() = default;
template<typename T>
plan<T>::plan(plan&&) noexcept = default;
template<typename T>
plan<T>& plan<T>::operator=(plan&&) noexcept = default;

template<typename T>
std::size_t plan<T>::size() const noexcept {
    return m->size();
}

template<typename T>
void plan<T>::run(bool is_forward, std::complex<T>* data, T fct) const {
    m->run(is_forward, data, fct);
}

template<typename T>
void plan<T>::run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst, T fct) const {
    m->run(is_forward, src, dst, fct);
}

template<typename T>
axis_plan<T>::axis_plan(span<const std::size_t> shape, std::size_t axis, bool forward,
                        const options& opts)
    : m{ops<T>().axis(shape, axis, forward, opts)} {}

template<typename T>
axis_plan<T>::~axis_plan() = default;
template<typename T>
axis_plan<T>::axis_plan(axis_plan&&) noexcept = default;
template<typename T>
axis_plan<T>& axis_plan<T>::operator=(axis_plan&&) noexcept = default;

template<typename T>
void axis_plan<T>::execute(std::complex<T>* data, span<const std::size_t> lo,
                           span<const std::size_t> hi, T fct) const {
    m->execute(data, lo, hi, fct);
}

template<typename T>
strides_plan<T>::strides_plan(std::size_t len, std::size_t nbatch, std::size_t in_stride,
                              std::size_t in_dist, std::size_t out_stride, std::size_t out_dist,
                              const options& opts)
    : m{ops<T>().strides(len, nbatch, in_stride, in_dist, out_stride, out_dist, opts)} {}

template<typename T>
strides_plan<T>::~strides_plan() = default;
template<typename T>
strides_plan<T>::strides_plan(strides_plan&&) noexcept = default;
template<typename T>
strides_plan<T>& strides_plan<T>::operator=(strides_plan&&) noexcept = default;

template<typename T>
void strides_plan<T>::forward(const std::complex<T>* src, std::complex<T>* dst, T fct) const {
    m->run(true, src, dst, fct);
}

template<typename T>
void strides_plan<T>::inverse(const std::complex<T>* src, std::complex<T>* dst, T fct) const {
    m->run(false, src, dst, fct);
}

template<typename T>
std::size_t strides_plan<T>::size() const noexcept {
    return m->size();
}

template<typename T>
plan_r2c<T>::plan_r2c(span<const std::size_t> shape, const options& opts)
    : m{ops<T>().real(shape, opts)} {}

template<typename T>
plan_r2c<T>::~plan_r2c() = default;
template<typename T>
plan_r2c<T>::plan_r2c(plan_r2c&&) noexcept = default;
template<typename T>
plan_r2c<T>& plan_r2c<T>::operator=(plan_r2c&&) noexcept = default;

template<typename T>
plan_r2c<T>::plan_r2c(span<const std::size_t> shape, std::size_t howmany, std::size_t real_dist,
                      std::size_t cplx_dist, const options& opts)
    : plan_r2c(shape, opts) {
    check_dist(real_dist, real_size(), howmany);
    check_dist(cplx_dist, cplx_size(), howmany);
    howmany_ = howmany;
    rdist_ = real_dist;
    cdist_ = cplx_dist;
}

template<typename T>
void plan_r2c<T>::forward(const T* in, std::complex<T>* out, T fct) const {
    if (howmany_ == 1)
        m->forward(in, out, fct);
    else
        m->forward_many(in, rdist_, out, cdist_, howmany_, fct);
}

template<typename T>
void plan_r2c<T>::inverse(std::complex<T>* spec, T* out, T fct) const {
    if (howmany_ == 1)
        m->inverse(spec, out, fct);
    else
        m->inverse_many(spec, cdist_, out, rdist_, howmany_, fct);
}

template<typename T>
std::size_t plan_r2c<T>::real_size() const noexcept {
    return m->real_size();
}

template<typename T>
std::size_t plan_r2c<T>::cplx_size() const noexcept {
    return m->cplx_size();
}

template<typename T>
plan_r2r<T>::plan_r2r(std::size_t size, r2r_kind kind, std::size_t rows, const options& opts)
    : m{ops<T>().r2r(size, kind, rows, opts)} {}

template<typename T>
plan_r2r<T>::~plan_r2r() = default;
template<typename T>
plan_r2r<T>::plan_r2r(plan_r2r&&) noexcept = default;
template<typename T>
plan_r2r<T>& plan_r2r<T>::operator=(plan_r2r&&) noexcept = default;

template<typename T>
void plan_r2r<T>::forward(const T* in, T* out, T fct) const {
    m->forward(in, out, fct);
}

template<typename T>
void plan_r2r<T>::inverse(const T* in, T* out, T fct) const {
    m->inverse(in, out, fct);
}

template<typename T>
std::size_t plan_r2r<T>::size() const noexcept {
    return m->size();
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
forward(detail::type_identity_t<span<const std::complex<T>>> input,
        span<std::complex<T>> output, const options& opts, T fct) {
    if (input.size() != output.size()) ADM_UNLIKELY
        throw size_error("Input and output sizes must match");
    if (input.empty()) ADM_UNLIKELY
        return;
    ops<T>().one_1d(input.data(), output.data(), output.size(), true, opts, fct);
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
inverse(detail::type_identity_t<span<const std::complex<T>>> input,
        span<std::complex<T>> output, const options& opts, T fct) {
    if (input.size() != output.size()) ADM_UNLIKELY
        throw size_error("Input and output sizes must match");
    if (input.empty()) ADM_UNLIKELY
        return;
    ops<T>().one_1d(input.data(), output.data(), output.size(), false, opts, fct);
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
forward(std::complex<T>* data, span<const std::size_t> shape, const options& opts, T fct) {
    ops<T>().one_nd(data, shape, true, opts, fct);
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
inverse(std::complex<T>* data, span<const std::size_t> shape, const options& opts, T fct) {
    ops<T>().one_nd(data, shape, false, opts, fct);
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
forward(const T* in, std::complex<T>* out, span<const std::size_t> shape, const options& opts, T fct) {
    ops<T>().one_r2c(in, out, shape, opts, fct);
}

#if ADM_CXX20
template<detail::precision T>
void
#else
template<typename T>
detail::precision_void_t<T>
#endif
inverse(std::complex<T>* spec, T* out, span<const std::size_t> shape, const options& opts, T fct) {
    ops<T>().one_c2r(spec, out, shape, opts, fct);
}
