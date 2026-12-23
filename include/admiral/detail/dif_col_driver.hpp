#pragma once

// Pass schedule for the column DIF chain over dif_col_pass.hpp.

#include <algorithm>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include <admiral/errors.hpp>

#include <poet/poet.hpp>
#include "simd.hpp"

#include "cache.hpp"
#include "dif_col_pass.hpp"
#include "twiddles.hpp"

namespace admiral {
namespace detail {

// Bytes. measured: SPR, 2026-12-22, for all of L2 at one thread. Half of L2 loses 12 of 40 cells by
// up to 45%. guess: the 1/6 of L3, no receipt.
[[nodiscard]] inline std::size_t col_cache_budget(std::size_t nthreads) {
    const cache_bytes& cc = cpu_cache();
    const std::size_t nt = std::max<std::size_t>(1, nthreads);
    const std::size_t sharing = cc.l3_cores ? std::min(nt, cc.l3_cores) : nt;
    // An unprobed l3 means no off-chip shared cache to divide across workers; the budget is
    // the per-core l2 alone (Darwin arm64 reads 0 there).
    return cc.l3 == 0 ? cc.l2 : std::min(cc.l2, (cc.l3 / 6) / sharing);
}

// Tiles. guess: no sweep.
inline constexpr std::size_t kTilesPerWorker = 4;
// Floor on a col_dif tile row (bt elements contiguous at the axis stride). Below it the per-row
// cost (prologue, prefetch ramp, DRAM page open) is not amortized. The wider tile spills the
// scratch out of L2, which pays back only while the rows come from DRAM: hence the L3 test.
// Bytes. measured: Genoa, Rome, 2026-09-06.
inline constexpr std::size_t kColDifMinRowBytes = 2048;

// Reals of T per column element. guess: no receipt.
inline constexpr std::size_t kColRealsPerElem = 6;

template<typename T>
[[nodiscard]] inline std::size_t col_budget_block(std::size_t len, std::size_t nthreads) {
    constexpr std::size_t per_col = kColRealsPerElem * sizeof(T);
    return len == 0 ? 0 : col_cache_budget(nthreads) / (len * per_col);
}

// With scratch, the tile is a multiple of W: a tile of B columns lays each scratch plane out
// with row stride B, and a B that is not a multiple of W starts most rows off a vector boundary.
// A run that is not a multiple of W leaves its remainder columns to a last tile of their own.
// A col codelet works on the lines in place (scratch false): no plane, so the whole run stays.
// The lines the dispatch touches are src and dst, one array in place. When they fit (fits_l2_half)
// but they and the scratch of the tile (4 * sizeof(T) * len bytes per column) are not, the
// scratch pushes the array out of L2. The tile then keeps its scratch in L1.
template<typename T>
[[nodiscard]] inline std::size_t nd_col_block(std::size_t len, std::size_t run_len,
                                              std::size_t nthreads, std::size_t nruns,
                                              bool scratch, bool in_place) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    if (len == 0) return run_len;
    std::size_t bt = col_budget_block<T>(len, nthreads);
    constexpr std::size_t elem = sizeof(std::complex<T>);
    const std::size_t bytes = len * run_len * nruns * elem;
    if (!fits_l3(bytes))
        bt = std::max(bt, kColDifMinRowBytes / elem);
    const std::size_t touched = in_place ? bytes : 2 * bytes;
    const std::size_t scratch_col = 4 * sizeof(T) * len;
    if (scratch && fits_l2_half(touched) &&
        !fits_l2_half(touched + scratch_col * std::min(bt, run_len)))
        bt = std::min(bt, cpu_cache().l1d / scratch_col);
    if (nthreads > 1) {
        const std::size_t tiles = (kTilesPerWorker * nthreads + nruns - 1) / nruns;
        bt = std::min(bt, run_len / tiles);
    }
    constexpr std::size_t line_elems = kCacheLine / sizeof(std::complex<T>);
    const std::size_t gran =
        nthreads > 1 && W < line_elems ? line_elems : W;
    const std::size_t full = scratch && run_len > W ? run_len - run_len % W : run_len;
    if (bt < gran) return std::min(full, gran);
    bt -= bt % gran;
    return std::min(bt, full);
}

template<typename T, bool Forward>
void col_dif_execute_ws(std::complex<T>* data,
                        std::size_t axis_extent,
                        std::size_t axis_stride,
                        std::size_t batch_count,
                        T* cc0re, T* cc0im, T* cc1re, T* cc1im,
                        const dif_twiddle_set<T>& dtw,
                        T scale_val = T(1),
                        const std::complex<T>* first_src = nullptr,
                        std::size_t first_src_stride = 0,
                        bool first_src_lines = false) {
    const std::size_t N = axis_extent;
    if (N <= 1) return;
    if (first_src != nullptr && first_src_stride == 0)
        throw internal_error("col dif: first_src copy-in requires its own stride");

    const std::size_t B = batch_count;
    const std::size_t n_passes = dtw.radices.size();
    // first_src_lines: first_src holds B lines first_src_stride apart, each contiguous. Only the
    // lane route sets it, with its radix-4 chain (build_radix4_plan) below the staged lengths.
    constexpr std::size_t W = xsimd::batch<T>::size;
    if (first_src_lines &&
        (B != W || n_passes < 2 || N >= kColdifDietMinLen || (N / 4) % B != 0 ||
         std::any_of(dtw.radices.begin(), dtw.radices.end() - 1,
                     [](std::size_t r) { return r != 4; }) ||
         (dtw.radices.back() != 2 && dtw.radices.back() != 4)))
        throw internal_error("col dif: a lines source needs W lanes and a radix-4 chain");

    if (n_passes == 1) {
        if (first_src != nullptr)
            for (std::size_t i = 0; i < N; ++i)
                for (std::size_t j = 0; j < B; ++j)
                    data[i * axis_stride + j] = first_src[i * first_src_stride + j];
        const std::size_t ip = dtw.radices[0];
        const std::size_t ido = N / ip;
        dispatch_dif_radix(ip, dif_col_pass_fused_staged_invoke<T, Forward>, data, axis_stride,
                           std::size_t{1}, ido, B, dtw.passes[0].first.data(),
                           dtw.passes[0].second.data(), scale_val);
        return;
    }

    {
        const std::complex<T>* rd = first_src ? first_src : data;
        const std::size_t rd_stride = first_src ? first_src_stride : axis_stride;
        const std::size_t ip = dtw.radices[0];
        const std::size_t ido = N / ip;
        if (first_src_lines) {
            dif_col_pass_first_lines<T, Forward, 4>(first_src, first_src_stride, cc0re, cc0im,
                                                    ido, dtw.passes[0].first.data(),
                                                    dtw.passes[0].second.data());
        } else if (N >= kColdifFirstMinLen) {
            dispatch_dif_radix(ip, dif_col_pass_first_staged_invoke<T, Forward>, rd, rd_stride,
                               cc0re, cc0im, std::size_t{1}, ido, B,
                               dtw.passes[0].first.data(), dtw.passes[0].second.data());
        } else
        {
            dispatch_dif_radix(ip, dif_col_pass_first_invoke<T, Forward>, rd, rd_stride, cc0re,
                               cc0im, std::size_t{1}, ido, B, dtw.passes[0].first.data(),
                               dtw.passes[0].second.data());
        }
    }

    std::size_t l1 = dtw.radices[0];
    bool ping = false;

    for (std::size_t p = 1; p + 1 < n_passes; ++p) {
        const std::size_t ip = dtw.radices[p];
        const std::size_t ido = N / (l1 * ip);
        const T* src_re = ping ? cc1re : cc0re;
        const T* src_im = ping ? cc1im : cc0im;
        T* dst_re = ping ? cc0re : cc1re;
        T* dst_im = ping ? cc0im : cc1im;

        if (first_src_lines)
            dif_col_pass<T, 4, W>(src_re, src_im, dst_re, dst_im, l1, ido, B,
                                  dtw.passes[p].first.data(), dtw.passes[p].second.data());
        else
            dispatch_dif_radix(ip, dif_col_pass_invoke<T>, src_re, src_im, dst_re, dst_im, l1,
                               ido, B, dtw.passes[p].first.data(), dtw.passes[p].second.data());

        l1 *= ip;
        ping = !ping;
    }

    {
        const std::size_t p = n_passes - 1;
        const std::size_t ip = dtw.radices[p];
        const std::size_t ido = N / (l1 * ip);
        const T* src_re = ping ? cc1re : cc0re;
        const T* src_im = ping ? cc1im : cc0im;

        if (N >= kColdifDietMinLen) {
            dispatch_dif_radix(ip, dif_col_pass_last_staged_invoke<T, Forward>, src_re, src_im,
                               data, axis_stride, l1, ido, B, dtw.passes[p].first.data(),
                               dtw.passes[p].second.data(), scale_val);
            return;
        }
        if (first_src_lines) {
            (ip == 4 ? dif_col_pass_last<T, Forward, 4, W> : dif_col_pass_last<T, Forward, 2, W>)(
                src_re, src_im, data, axis_stride, l1, ido, B, dtw.passes[p].first.data(),
                dtw.passes[p].second.data(), scale_val);
            return;
        }
        dispatch_dif_radix(ip, dif_col_pass_last_invoke<T, Forward>, src_re, src_im, data,
                           axis_stride, l1, ido, B, dtw.passes[p].first.data(),
                           dtw.passes[p].second.data(), scale_val);
    }
}

template<typename T>
void col_dif_dispatch(bool forward, std::complex<T>* data,
                      std::size_t axis_extent, std::size_t axis_stride,
                      std::size_t batch_count, T* cc0re, T* cc0im, T* cc1re, T* cc1im,
                      const dif_twiddle_set<T>& dtw, T scale_val = T(1),
                      const std::complex<T>* first_src = nullptr,
                      std::size_t first_src_stride = 0, bool first_src_lines = false) {
    with_direction(forward, [&](auto fwd) {
        col_dif_execute_ws<T, fwd>(data, axis_extent, axis_stride, batch_count, cc0re, cc0im, cc1re,
                                   cc1im, dtw, scale_val, first_src, first_src_stride,
                                   first_src_lines);
    });
}

extern template void col_dif_execute_ws<float, true>(
    std::complex<float>*, std::size_t, std::size_t, std::size_t, float*, float*, float*, float*,
    const dif_twiddle_set<float>&, float, const std::complex<float>*, std::size_t,
    bool);
extern template void col_dif_execute_ws<float, false>(
    std::complex<float>*, std::size_t, std::size_t, std::size_t, float*, float*, float*, float*,
    const dif_twiddle_set<float>&, float, const std::complex<float>*, std::size_t,
    bool);
extern template void col_dif_execute_ws<double, true>(
    std::complex<double>*, std::size_t, std::size_t, std::size_t, double*, double*, double*,
    double*, const dif_twiddle_set<double>&, double, const std::complex<double>*, std::size_t,
    bool);
extern template void col_dif_execute_ws<double, false>(
    std::complex<double>*, std::size_t, std::size_t, std::size_t, double*, double*, double*,
    double*, const dif_twiddle_set<double>&, double, const std::complex<double>*, std::size_t,
    bool);

}
}
