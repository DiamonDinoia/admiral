#pragma once

#include <complex>
#include <cstddef>

#include "admiral/detail/codelet.hpp"
#include "admiral/detail/math.hpp"

// The catalog entry points. codelet_apply.hpp defines the first four and codelet_<N>.cpp
// instantiates them. codelet_dispatch.cpp includes only this header, so it compiles no kernel
// body of them and calls the codelet_<N>.cpp instances.
namespace admiral::detail {

template<unsigned N, typename T, bool Forward, typename... F>
void codelet_apply(const std::complex<T>* in, std::complex<T>* out, F... f);

template<unsigned N, typename T, bool Forward>
void codelet_apply_many(std::complex<T>* data, std::size_t nlines, std::size_t stride, T fct);

template<unsigned N, typename T, bool Forward>
void codelet_apply_many_oop(const std::complex<T>* in, std::complex<T>* out,
                            std::size_t nlines, std::size_t in_stride, std::size_t out_stride,
                            T fct);

template<unsigned N, typename T, bool Forward>
void col_codelet_apply(const std::complex<T>* in, std::size_t in_inner,
                       std::complex<T>* out, std::size_t out_inner, std::size_t ncols,
                       T scale);

// One forward DFT of N per lane, out of place, on vp::plane arrays. The inverse is this forward on
// swapped planes, so one instance serves both directions.
template<unsigned N, typename T>
void tile_codelet_apply(const xsimd::batch<T>* xre, const xsimd::batch<T>* xim,
                        xsimd::batch<T>* yre, xsimd::batch<T>* yim) {
    using V = xsimd::batch<T>;
    V tre[N], tim[N];
    kernel_batched<N, T, true, V>::apply_sink(xre, xim, 2, tre, tim, [&](std::size_t k, V r, V i) {
        yre[2 * k] = r;
        yim[2 * k] = i;
    });
}

}
