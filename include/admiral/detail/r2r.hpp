#pragma once

// Types 2 and 3: one real FFT of length N, even samples forward, odd reversed, then a half-sample
// phase twiddle. Makhoul, IEEE Trans. ASSP 28 (1980) 27. Type 1: the real FFT of the even (DCT) or
// odd (DST) extension, of length 2(N-1) or 2(N+1). Type 4: one complex FFT, length N/2 at even N
// and N at odd N. No route divides by a small sine, so the error stays that of the FFT.
//
// cols > 1 transforms the middle axis of a rows x N x cols array. Each column has one complex
// column of its own, so no value of a column enters another. A column chunk is permuted into
// scratch row by row, the c2c runs along the axis with SIMD over the columns, and one pass combines
// rows k and M-k. At even real length that c2c is the real FFT of half length. At odd N it has
// length N and a zero imaginary part. With fewer columns than lanes, the plan copies them to lines
// instead.

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <admiral/admiral.hpp>

#include "nd_plan.hpp" // nd_axis_state, apply_lines_strided
#include "portable_trig.hpp"
#include "real_fft.hpp"
#include "scratch.hpp" // soa_scratch
#include "simd_swizzle.hpp"
#include "thread_pool.hpp"
#include "macros.hpp"

namespace admiral::detail {

[[nodiscard]] constexpr bool r2r_forward_is_dct2(r2r_kind kind) noexcept {
    return kind == r2r_kind::dct2 || kind == r2r_kind::dst2;
}

[[nodiscard]] constexpr bool r2r_is_sine(r2r_kind kind) noexcept {
    return kind == r2r_kind::dst1 || kind == r2r_kind::dst2 || kind == r2r_kind::dst3 ||
           kind == r2r_kind::dst4;
}

[[nodiscard]] constexpr bool r2r_is_type1(r2r_kind kind) noexcept {
    return kind == r2r_kind::dct1 || kind == r2r_kind::dst1;
}

[[nodiscard]] constexpr bool r2r_is_type4(r2r_kind kind) noexcept {
    return kind == r2r_kind::dct4 || kind == r2r_kind::dst4;
}

// The length of the real FFT of one line. Type 4 does not use it.
[[nodiscard]] constexpr std::size_t r2r_real_len(std::size_t N, r2r_kind kind) noexcept {
    if (kind == r2r_kind::dct1)
        return 2 * (N - 1);
    if (kind == r2r_kind::dst1)
        return 2 * (N + 1);
    return N;
}

// even[j] = g x[2j] and odd[n-1-j] = h x[2j+1] for j < n.
template<typename T>
ADM_ALWAYS_INLINE void split_reversed(const T* x, T* even, T* odd, std::size_t n, T g, T h) {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size;
    std::size_t j = 0;
    for (; j + W <= n; j += W) {
        V e, o;
        aos_deinterleave<T>(x + 2 * j, e, o);
        (e * V(g)).store_unaligned(even + j);
        reversed(o * V(h)).store_unaligned(odd + n - W - j);
    }
    for (; j < n; ++j) {
        even[j] = g * x[2 * j];
        odd[n - 1 - j] = h * x[2 * j + 1];
    }
}

// x[2j] = g even[j] and x[2j+1] = h odd[n-1-j] for j < n.
template<typename T>
ADM_ALWAYS_INLINE void merge_reversed(const T* even, const T* odd, T* x, std::size_t n, T g, T h) {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size;
    std::size_t j = 0;
    for (; j + W <= n; j += W)
        aos_interleave<T>(x + 2 * j, V(g) * V::load_unaligned(even + j),
                          V(h) * reversed(V::load_unaligned(odd + n - W - j)));
    for (; j < n; ++j) {
        x[2 * j] = g * even[j];
        x[2 * j + 1] = h * odd[n - 1 - j];
    }
}

// The first n lanes of a vector at p. The other lanes read as zero.
template<typename T>
[[nodiscard]] ADM_ALWAYS_INLINE xsimd::batch<T> load_lanes(const T* p, std::size_t n) {
    using V = xsimd::batch<T>;
    if (n == V::size)
        return V::load_unaligned(p);
    T t[V::size] = {};
    std::memcpy(t, p, n * sizeof(T));
    return V::load_unaligned(t);
}

template<typename T>
ADM_ALWAYS_INLINE void store_lanes(T* p, xsimd::batch<T> v, std::size_t n) {
    using V = xsimd::batch<T>;
    if (n == V::size) {
        v.store_unaligned(p);
        return;
    }
    T t[V::size];
    v.store_unaligned(t);
    std::memcpy(p, t, n * sizeof(T));
}

// load_lanes and store_lanes for n interleaved complex values.
template<typename T>
ADM_ALWAYS_INLINE void load_complex(const T* p, std::size_t n, xsimd::batch<T>& re,
                                    xsimd::batch<T>& im) {
    using V = xsimd::batch<T>;
    if (n == V::size) {
        aos_deinterleave<T>(p, re, im);
        return;
    }
    T t[2 * V::size] = {};
    std::memcpy(t, p, 2 * n * sizeof(T));
    aos_deinterleave<T>(t, re, im);
}

template<typename T>
ADM_ALWAYS_INLINE void store_complex(T* p, xsimd::batch<T> re, xsimd::batch<T> im, std::size_t n) {
    using V = xsimd::batch<T>;
    if (n == V::size) {
        aos_interleave<T>(p, re, im);
        return;
    }
    T t[2 * V::size];
    aos_interleave<T>(t, re, im);
    std::memcpy(p, t, 2 * n * sizeof(T));
}

// f(j, n) for the vectors of bw columns. n is the number of lanes in the vector at column j.
template<typename T, typename F>
ADM_ALWAYS_INLINE void for_lanes(std::size_t bw, F f) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    for (std::size_t j = 0; j < bw; j += W)
        f(j, std::min(W, bw - j));
}

// dst[c * ld_d + r] = src[r * ld_s + c] for r < rows and c < cols, in W x W tiles. A side
// shorter than W takes tiles of half the width.
template<typename T, typename V = xsimd::batch<T>>
void transpose_tiles(const T* src, std::size_t ld_s, T* dst, std::size_t ld_d, std::size_t rows,
                     std::size_t cols) {
    constexpr std::size_t W = V::size;
    using Half = xsimd::make_sized_batch_t<T, W / 2>;
    if constexpr (!std::is_void_v<Half>) {
        if (std::min(rows, cols) < W) {
            transpose_tiles<T, Half>(src, ld_s, dst, ld_d, rows, cols);
            return;
        }
    }
    const std::size_t r_tiles = rows - rows % W, c_tiles = cols - cols % W;
    for (std::size_t r = 0; r < r_tiles; r += W)
        for (std::size_t c = 0; c < c_tiles; c += W) {
            V t[W];
            for (std::size_t i = 0; i < W; ++i)
                t[i] = V::load_unaligned(src + (r + i) * ld_s + c);
            xsimd::transpose(t, t + W);
            for (std::size_t i = 0; i < W; ++i)
                t[i].store_unaligned(dst + (c + i) * ld_d + r);
        }
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = r < r_tiles ? c_tiles : 0; c < cols; ++c)
            dst[c * ld_d + r] = src[r * ld_s + c];
}

template<typename T>
class r2r_plan {
    friend struct route_census_access; // test/transforms/test_route_census.cpp reads the pool
public:
    r2r_plan(std::size_t N, r2r_kind kind, std::size_t rows = 1,
             admiral::effort eff = admiral::effort::estimate, std::size_t nthreads = 1,
             bool pin = false, std::size_t cols = 1);

    // Types 1 and 4 are their own inverse kind.
    void forward(const T* in, T* out, T fct = T(1)) const {
        run(in, out, r2r_forward_is_dct2(kind_), fct);
    }
    void inverse(const T* in, T* out, T fct = T(1)) const {
        run(in, out, !r2r_forward_is_dct2(kind_), fct);
    }

    [[nodiscard]] std::size_t size() const noexcept { return rows_ * N_ * cols_; }

private:
    // Inv: the DCT-II that inverts a DCT-III or DST-III. It applies 1 / N to the input, so the
    // r2c values stay near the output magnitude. Its output factor 2 * scale is then 1.
    template<bool Inv>
    void dct2_rows(const T* in, T* out, T scale) const;
    void dct3_rows(const T* in, T* out, T scale) const;
    void type1_rows(const T* in, T* out, T fct) const;
    void type4_rows(const T* in, T* out, T fct) const;
    ADM_ALWAYS_INLINE void type4_pre(const T* x, std::complex<T>* z) const;
    ADM_ALWAYS_INLINE void type4_post(const std::complex<T>* z, T* y, T two) const;

    // The middle-axis route. x and y hold bw real columns of N rows, `cols_` reals apart. z
    // holds bw complex columns of scratch.
    void cols_run(const T* in, T* out, bool use_dct2, T fct) const;

    // The real lines of a block and their spectra. An aggregate: a soa_scratch holds its small
    // buffer in place and must not be copied.
    struct line_scratch {
        soa_scratch<T, 1> line, spec;
    };

    // f(x, y, lines) for blocks of up to block_ lines, shared by the pool. `scratch()` makes the
    // state of one thread, and f takes it too.
    template<typename S, typename F>
    ADM_ALWAYS_INLINE void for_blocks(const T* in, T* out, S scratch, F f) const {
        if (rows_ == 1) {
            auto sc = scratch();
            f(sc, in, out, std::size_t{1});
            return;
        }
        const std::size_t nblocks = (rows_ + block_ - 1) / block_;
        parallel_for(pool_.get(), nblocks, size(), [&](std::size_t b, std::size_t e, std::size_t) {
            auto sc = scratch();
            for (std::size_t u = b; u < e; ++u) {
                const std::size_t r0 = u * block_;
                f(sc, in + r0 * N_, out + r0 * N_, std::min(block_, rows_ - r0));
            }
        });
    }
    // A row of the input times g. A null row is zero.
    struct row_source {
        const T* p = nullptr;
        T g = T(0);
    };
    // Complex row n of z is re + i im, where (re, im) = at(n), for n < cols_len().
    template<typename F>
    void cols_load(T* z, std::size_t bw, F at) const;
    // emit(k, j, n, re, im) takes the bins of the real DFT of length rlen, for k <= rlen / 2.
    template<typename F>
    void cols_spectrum(const T* z, std::size_t bw, std::size_t rlen, F emit) const;
    // The sample of the DCT-II permutation that row i of the FFT input takes.
    [[nodiscard]] std::size_t permuted(std::size_t i) const noexcept {
        return 2 * i < N_ ? 2 * i : 2 * N_ - 1 - 2 * i;
    }

    void cols_dct2(const T* x, T* y, T* z, std::size_t bw, T pre, T post) const;
    void cols_dct3(const T* x, T* y, T* z, std::size_t bw, T pre, T post) const;
    void cols_type1(const T* x, T* y, T* z, std::size_t bw, T fct) const;
    void cols_type4(const T* x, T* y, T* z, std::size_t bw, T fct) const;
    void cols_fft(T* z, std::size_t bw) const;
    // Copies a chunk of columns to lines, runs lines_ on them and copies them back.
    void cols_lines(const T* x, T* y, T* buf, std::size_t bw, bool use_dct2, T fct) const;

    // The length of the c2c of the middle-axis route.
    [[nodiscard]] std::size_t cols_len() const noexcept {
        if (r2r_is_type1(kind_))
            return r2r_real_len(N_, kind_) / 2;
        return N_ % 2 == 0 ? N_ / 2 : N_;
    }

    [[nodiscard]] static std::size_t checked(std::size_t N, std::size_t rows, std::size_t cols,
                                             r2r_kind kind) {
        const std::size_t dims[] = {rows, N, cols};
        if (!extent_product(dims)) ADM_UNLIKELY
            throw size_error("Plan size must be greater than 0 and must fit in size_t");
        if (kind == r2r_kind::dct1 && N < 2) ADM_UNLIKELY
            throw size_error("A DCT-I needs a size of 2 or more");
        return N;
    }

    // fct scales the unnormalized kind. dct3_rows at scale s gives s / (2 * N) of it.
    void run(const T* in, T* out, bool use_dct2, T fct) const {
        if (cols_ > 1)
            cols_run(in, out, use_dct2, fct);
        else if (r2r_is_type1(kind_))
            type1_rows(in, out, fct);
        else if (r2r_is_type4(kind_))
            type4_rows(in, out, fct);
        // A user scale stays after the r2c of the inverse DCT-II, as fct * N.
        else if (use_dct2 && !r2r_forward_is_dct2(kind_))
            dct2_rows<true>(in, out, fct * static_cast<T>(N_));
        else if (use_dct2)
            dct2_rows<false>(in, out, fct);
        else
            dct3_rows(in, out, fct * static_cast<T>(2 * N_));
    }

    std::size_t N_, rows_, cols_;
    r2r_kind kind_;
    std::unique_ptr<real_adm_plan<T>> rp_; // cols 1, types 1 to 3
    std::vector<std::complex<T>> tw_;
    std::vector<std::complex<T>> rw_;        // cols > 1: joins rows k and M-k
    std::unique_ptr<plan_impl<T>> c2c_;      // cols 1, type 4
    std::unique_ptr<nd_axis_state<T>> axis_; // cols > 1
    std::unique_ptr<r2r_plan> lines_;        // cols > 1, in place of axis_
    std::size_t chunk_ = 0;                  // real columns in one scratch block
    std::size_t block_ = 1;                  // lines in one scratch block
    std::unique_ptr<thread_pool> pool_;
    std::size_t Nh_;
};

template<typename T>
r2r_plan<T>::r2r_plan(std::size_t N, r2r_kind kind, std::size_t rows, admiral::effort eff,
                      std::size_t nthreads, bool pin, std::size_t cols)
    : N_(checked(N, rows, cols, kind)), rows_(rows), cols_(cols), kind_(kind),
      Nh_(r2r_real_len(N, kind) / 2 + 1) {
    // exp(-2 pi i num / den)
    const auto root = [](std::size_t num, std::size_t den) {
        const auto [sn, cs] = portable_trig::sincos_turns<true>(num, den);
        return std::complex<T>(static_cast<T>(cs), static_cast<T>(sn));
    };
    if (cols == 1 && !r2r_is_type4(kind))
        rp_ = std::make_unique<real_adm_plan<T>>(r2r_real_len(N, kind), eff);
    if (r2r_is_type4(kind)) {
        const bool odd = N % 2 != 0;
        if (cols == 1)
            c2c_ =
                std::make_unique<plan_impl<T>>(odd ? N : N / 2, true, std::size_t{1}, nullptr, eff);
        if (odd) {
            tw_.resize(2 * N); // N pre-twiddles, then N post-twiddles
            for (std::size_t n = 0; n < N; ++n) {
                tw_[n] = root(n, 4 * N);
                tw_[N + n] = root(4 * n + 1, 8 * N);
            }
        } else {
            tw_.resize(N / 2); // the pre and the post twiddles are equal
            for (std::size_t n = 0; n < N / 2; ++n)
                tw_[n] = root(8 * n + 1, 16 * N);
        }
    } else if (!r2r_is_type1(kind)) {
        tw_.resize(Nh_);
        for (std::size_t k = 0; k < Nh_; ++k)
            tw_[k] = root(k, 4 * N);
    }
    if (nthreads > 1 && (rows_ > 1 || cols_ > 1))
        pool_ = std::make_unique<thread_pool>(nthreads, pin);
    if (cols_ == 1 && rows_ > 1) {
        // One block of lines and its spectrum fill half of L2, and each thread gets a block.
        constexpr std::size_t W = xsimd::batch<T>::size;
        const std::size_t len = r2r_is_type4(kind) ? N : r2r_real_len(N, kind);
        const std::size_t fit = cpu_cache().l2 / 2 / (2 * len * sizeof(T));
        const std::size_t share = (rows_ + pool_size(pool_.get()) - 1) / pool_size(pool_.get());
        const std::size_t whole = std::max(fit / W, std::size_t{1}) * W;
        block_ = std::min({whole, (share + W - 1) / W * W, rows_});
    }
    if (cols_ > 1) {
        constexpr std::size_t W = xsimd::batch<T>::size;
        const std::size_t M = cols_len();
        // One block fills half of L2 and is a whole number of complex vectors. A pool gets at
        // least one block for each thread.
        const std::size_t fit = cpu_cache().l2 / 2 / (2 * std::max<std::size_t>(M, 1) * sizeof(T));
        const std::size_t per_row = (pool_size(pool_.get()) + rows_ - 1) / rows_;
        const std::size_t share = (cols_ + per_row - 1) / per_row;
        const std::size_t cap =
            std::min(std::max(fit / W, std::size_t{1}) * W, (share + W - 1) / W * W);
        chunk_ = std::min(cap, cols_);
        // With fewer columns than lanes, the c2c cannot fill a vector, and the lines are faster.
        if (cols_ < W) {
            lines_ = std::make_unique<r2r_plan>(N, kind, chunk_, eff);
            return;
        }
        axis_ = std::make_unique<nd_axis_state<T>>(
            make_nd_axis_state<T>(M, chunk_, true, false, 1, 1, eff));
        if (!r2r_is_type4(kind) && (r2r_is_type1(kind) || N % 2 == 0)) {
            rw_.resize(M / 2 + 1);
            for (std::size_t k = 0; k <= M / 2; ++k)
                rw_[k] = root(k, 2 * M);
        }
    }
}

template<typename T>
template<bool Inv>
void r2r_plan<T>::dct2_rows(const T* in, T* out, T scale) const {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size;
    const bool sine = r2r_is_sine(kind_);
    // The sine sign goes into the odd factor, so the loops have no select.
    const T pre = Inv ? T(1) / static_cast<T>(N_) : T(1);
    const T pre_odd = sine ? -pre : pre;
    const T two = scale * T(2);
    const T* tw = reinterpret_cast<const T*>(tw_.data());
    for_blocks(
        in, out,
        [&] {
            return line_scratch{soa_scratch<T, 1>(block_ * N_),
                                soa_scratch<T, 1>(2 * block_ * Nh_)};
        },
        [&](auto& sc, const T* bin_, T* bout, std::size_t lines) {
            T* v_buf = sc.line.buf(0);
            std::complex<T>* spec_buf = reinterpret_cast<std::complex<T>*>(sc.spec.buf(0));
            for (std::size_t r = 0; r < lines; ++r) {
                const T* x = bin_ + r * N_;
                T* v = v_buf + r * N_;
                split_reversed(x, v, v + N_ - N_ / 2, N_ / 2, pre, pre_odd);
                if (N_ % 2 != 0)
                    v[N_ / 2] = pre * x[N_ - 1];
            }
            rp_->r2c(v_buf, spec_buf, lines, nullptr);
            for (std::size_t r = 0; r < lines; ++r) {
                const std::complex<T>* S = spec_buf + r * Nh_;
                const T* s = reinterpret_cast<const T*>(S);
                T* y = bout + r * N_;
                const auto bin = [&](std::size_t k) {
                    const std::complex<T> w = tw_[k] * S[k];
                    y[sine ? N_ - 1 - k : k] = two * w.real();
                    if (k != 0 && 2 * k != N_)
                        y[sine ? k - 1 : N_ - k] = two * -w.imag();
                };
                bin(0);
                std::size_t k = 1;
                for (; k + W <= (N_ - 1) / 2 + 1; k += W) {
                    V vr, vi, tr, ti;
                    aos_deinterleave<T>(s + 2 * k, vr, vi);
                    aos_deinterleave<T>(tw + 2 * k, tr, ti);
                    const V re = V(two) * xsimd::fnma(ti, vi, tr * vr);
                    const V im = V(-two) * xsimd::fma(ti, vr, tr * vi);
                    if (sine) {
                        reversed(re).store_unaligned(y + N_ - W - k);
                        im.store_unaligned(y + k - 1);
                    } else {
                        re.store_unaligned(y + k);
                        reversed(im).store_unaligned(y + N_ - W - k + 1);
                    }
                }
                for (; k < Nh_; ++k)
                    bin(k);
            }
        });
}

template<typename T>
void r2r_plan<T>::dct3_rows(const T* in, T* out, T scale) const {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size;
    const bool sine = r2r_is_sine(kind_);
    const T half = T(0.5);
    const T* tw = reinterpret_cast<const T*>(tw_.data());
    for_blocks(
        in, out,
        [&] {
            return line_scratch{soa_scratch<T, 1>(block_ * N_),
                                soa_scratch<T, 1>(2 * block_ * Nh_)};
        },
        [&](auto& sc, const T* bin_, T* bout, std::size_t lines) {
            T* v_buf = sc.line.buf(0);
            std::complex<T>* spec_buf = reinterpret_cast<std::complex<T>*>(sc.spec.buf(0));
            for (std::size_t r = 0; r < lines; ++r) {
                const T* y = bin_ + r * N_;
                std::complex<T>* S = spec_buf + r * Nh_;
                const auto bin = [&](std::size_t k) {
                    const T re = y[sine ? N_ - 1 - k : k];
                    const T im = k == 0 ? T(0) : -y[sine ? k - 1 : N_ - k];
                    S[k] = std::conj(tw_[k]) * std::complex<T>(re, im) * half;
                };
                bin(0);
                std::size_t k = 1;
                for (; k + W <= (N_ - 1) / 2 + 1; k += W) {
                    V tr, ti;
                    aos_deinterleave<T>(tw + 2 * k, tr, ti);
                    const V lo = sine ? reversed(V::load_unaligned(y + N_ - W - k))
                                      : V::load_unaligned(y + k);
                    const V hi = sine ? V::load_unaligned(y + k - 1)
                                      : reversed(V::load_unaligned(y + N_ - W - k + 1));
                    aos_interleave<T>(reinterpret_cast<T*>(S + k),
                                      V(half) * xsimd::fnma(ti, hi, tr * lo),
                                      V(-half) * xsimd::fma(ti, lo, tr * hi));
                }
                for (; k < Nh_; ++k)
                    bin(k);
            }
            rp_->c2r(spec_buf, v_buf, lines, inv_extent<T>(N_), nullptr);
            for (std::size_t r = 0; r < lines; ++r) {
                const T* v = v_buf + r * N_;
                T* x = bout + r * N_;
                merge_reversed(v, v + N_ - N_ / 2, x, N_ / 2, scale, sine ? -scale : scale);
                if (N_ % 2 != 0)
                    x[N_ - 1] = scale * v[N_ / 2];
            }
        });
}

// The DFT of the even extension x0..x(N-1) x(N-2)..x1 is real and is the DCT-I. The DFT of the odd
// extension 0 x 0 -reverse(x) is -i times the DST-I at bins 1..N.
template<typename T>
void r2r_plan<T>::type1_rows(const T* in, T* out, T fct) const {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size;
    const bool sine = r2r_is_sine(kind_);
    const std::size_t L = r2r_real_len(N_, kind_);
    // The mirrored half: m values x[first + j], reversed and times g.
    const std::size_t first = sine ? 0 : 1, m = sine ? N_ : N_ - 2;
    const T g = sine ? T(-1) : T(1);
    for_blocks(
        in, out,
        [&] {
            return line_scratch{soa_scratch<T, 1>(block_ * L), soa_scratch<T, 1>(2 * block_ * Nh_)};
        },
        [&](auto& sc, const T* bin_, T* bout, std::size_t lines) {
            T* v_buf = sc.line.buf(0);
            std::complex<T>* spec_buf = reinterpret_cast<std::complex<T>*>(sc.spec.buf(0));
            for (std::size_t r = 0; r < lines; ++r) {
                const T* x = bin_ + r * N_;
                T* v = v_buf + r * L;
                if (sine)
                    v[0] = v[N_ + 1] = T(0);
                std::memcpy(v + (sine ? 1 : 0), x, N_ * sizeof(T));
                T* back = v + L - m;
                std::size_t j = 0;
                for (; j + W <= m; j += W)
                    (V(g) * reversed(V::load_unaligned(x + first + m - W - j)))
                        .store_unaligned(back + j);
                for (; j < m; ++j)
                    back[j] = g * x[first + m - 1 - j];
            }
            rp_->r2c(v_buf, spec_buf, lines, nullptr);
            for (std::size_t r = 0; r < lines; ++r) {
                const T* s = reinterpret_cast<const T*>(spec_buf + r * Nh_) + (sine ? 2 : 0);
                T* y = bout + r * N_;
                const T h = sine ? -fct : fct;
                const std::size_t part = sine ? 1 : 0;
                std::size_t k = 0;
                for (; k + W <= N_; k += W) {
                    V re, im;
                    aos_deinterleave<T>(s + 2 * k, re, im);
                    (V(h) * (sine ? im : re)).store_unaligned(y + k);
                }
                for (; k < N_; ++k)
                    y[k] = h * s[2 * k + part];
            }
        });
}

// DCT-IV, X(k) = 2 sum x(n) cos(pi (2n+1)(2k+1) / 4N).
// Even N: z(n) = (x(2n) + i x(N-1-2n)) w(n), W = w(k) DFT_{N/2}(z)(k), w(n) = exp(-i pi (8n+1)/8N),
//   X(2k) = 2 Re W, X(N-1-2k) = -2 Im W.
// Odd N: W = exp(-i pi (4k+1)/4N) DFT_N(x(n) exp(-i pi n/2N))(k), 2 Re W = X(2k). For 2k >= N,
//   X(2k) = -X(2N-1-2k).
// DST-IV(x)(k) = (-1)^k DCT-IV(reverse(x))(k).
template<typename T>
void r2r_plan<T>::type4_pre(const T* x, std::complex<T>* z) const {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size;
    const bool sine = r2r_is_sine(kind_);
    const T* tw = reinterpret_cast<const T*>(tw_.data());
    T* zr = reinterpret_cast<T*>(z);
    if (N_ % 2 != 0) {
        std::size_t n = 0;
        for (; n + W <= N_; n += W) {
            V tr, ti;
            aos_deinterleave<T>(tw + 2 * n, tr, ti);
            const V v =
                sine ? reversed(V::load_unaligned(x + N_ - W - n)) : V::load_unaligned(x + n);
            aos_interleave<T>(zr + 2 * n, tr * v, ti * v);
        }
        for (; n < N_; ++n)
            z[n] = tw_[n] * x[sine ? N_ - 1 - n : n];
        return;
    }
    const std::size_t len = N_ / 2;
    std::size_t n = 0;
    for (; n + W <= len; n += W) {
        V lo, hi, unused, tr, ti;
        aos_deinterleave<T>(x + 2 * n, lo, unused);
        aos_deinterleave<T>(x + N_ - 2 * W - 2 * n, unused, hi);
        hi = reversed(hi);
        aos_deinterleave<T>(tw + 2 * n, tr, ti);
        const V re = sine ? hi : lo, im = sine ? lo : hi;
        aos_interleave<T>(zr + 2 * n, xsimd::fnma(ti, im, tr * re), xsimd::fma(ti, re, tr * im));
    }
    for (; n < len; ++n) {
        const T lo = x[2 * n], hi = x[N_ - 1 - 2 * n];
        z[n] = tw_[n] * (sine ? std::complex<T>(hi, lo) : std::complex<T>(lo, hi));
    }
}

// Even N: y(2k) = two Re W(k), y(N-1-2k) = -two Im W(k). Odd N: with v(k) = two Re W(k),
// y(2j) = v(j) and y(2j+1) = -v(N-1-j). DST-IV flips the sign of the odd y.
template<typename T>
void r2r_plan<T>::type4_post(const std::complex<T>* z, T* y, T two) const {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size;
    const bool sine = r2r_is_sine(kind_);
    const bool odd = N_ % 2 != 0;
    const std::size_t len = odd ? N_ : N_ / 2;
    const std::complex<T>* w = tw_.data() + (odd ? N_ : 0);
    const T* tw = reinterpret_cast<const T*>(w);
    const T* zr = reinterpret_cast<const T*>(z);
    // y(2j) comes from the real part of W(j), y(2j+1) from W(len-1-j) at odd offsets.
    const T g = sine ? two : -two;
    const std::size_t half = N_ / 2;
    const auto product = [&](std::size_t n, V& re, V& im) {
        V vr, vi, tr, ti;
        aos_deinterleave<T>(zr + 2 * n, vr, vi);
        aos_deinterleave<T>(tw + 2 * n, tr, ti);
        re = xsimd::fnma(ti, vi, tr * vr);
        im = xsimd::fma(ti, vr, tr * vi);
    };
    std::size_t j = 0;
    for (; j + W <= half; j += W) {
        V re, im, back_re, back_im;
        product(j, re, im);
        product(len - W - j, back_re, back_im);
        aos_interleave<T>(y + 2 * j, V(two) * re, V(g) * reversed(odd ? back_re : back_im));
    }
    for (; j < half; ++j) {
        const std::complex<T> a = w[j] * z[j], b = w[len - 1 - j] * z[len - 1 - j];
        y[2 * j] = two * a.real();
        y[2 * j + 1] = g * (odd ? b.real() : b.imag());
    }
    if (odd)
        y[N_ - 1] = two * (w[half] * z[half]).real();
}

template<typename T>
void r2r_plan<T>::type4_rows(const T* in, T* out, T fct) const {
    const std::size_t len = N_ % 2 != 0 ? N_ : N_ / 2;
    const T two = fct * T(2);
    for_blocks(
        in, out, [&] { return make_aligned_buffer<std::complex<T>>(block_ * len); },
        [&](auto& buf, const T* x, T* y, std::size_t lines) {
            std::complex<T>* z = buf.get();
            for (std::size_t r = 0; r < lines; ++r)
                type4_pre(x + r * N_, z + r * len);
            if (lines == 1)
                c2c_->execute(z, z);
            else
                c2c_->execute_many(z, lines, len, T(1));
            for (std::size_t r = 0; r < lines; ++r)
                type4_post(z + r * len, y + r * N_, two);
        });
}

template<typename T>
void r2r_plan<T>::cols_run(const T* in, T* out, bool use_dct2, T fct) const {
    const std::size_t nchunks = (cols_ + chunk_ - 1) / chunk_;
    const T n = static_cast<T>(N_);
    // The inverse directions apply 1 / N to the input, as the line route does.
    const bool inv2 = use_dct2 && !r2r_forward_is_dct2(kind_);
    parallel_for(
        pool_.get(), rows_ * nchunks, size(), [&](std::size_t b, std::size_t e, std::size_t) {
            soa_scratch<T, 1> z_sc(lines_ ? N_ * chunk_ : 2 * cols_len() * chunk_);
            T* z = z_sc.buf(0);
            for (std::size_t u = b; u < e; ++u) {
                const std::size_t c0 = (u % nchunks) * chunk_;
                const std::size_t bw = std::min(chunk_, cols_ - c0);
                const std::size_t at = (u / nchunks) * N_ * cols_ + c0;
                const T* x = in + at;
                T* y = out + at;
                if (lines_)
                    cols_lines(x, y, z, bw, use_dct2, fct);
                else if (r2r_is_type1(kind_))
                    cols_type1(x, y, z, bw, fct);
                else if (r2r_is_type4(kind_))
                    cols_type4(x, y, z, bw, fct);
                else if (use_dct2)
                    cols_dct2(x, y, z, bw, inv2 ? inv_extent<T>(N_) : T(1), inv2 ? fct * n : fct);
                else
                    cols_dct3(x, y, z, bw, inv_extent<T>(N_), fct * n);
            }
        });
}

template<typename T>
void r2r_plan<T>::cols_lines(const T* x, T* y, T* buf, std::size_t bw, bool use_dct2, T fct) const {
    transpose_tiles(x, cols_, buf, N_, N_, bw);
    std::fill_n(buf + bw * N_, (chunk_ - bw) * N_, T(0));
    lines_->run(buf, buf, use_dct2, fct);
    transpose_tiles(buf, N_, y, cols_, bw, N_);
}

// The forward c2c of cols_len() along the rows of z, bw complex columns wide, in place.
template<typename T>
void r2r_plan<T>::cols_fft(T* z, std::size_t bw) const {
    const std::size_t M = cols_len();
    if (M < 2)
        return;
    apply_lines_strided<T>(reinterpret_cast<std::complex<T>*>(z), M, bw, true, *axis_, T(1),
                           nullptr, 1, bw, M * bw, [](std::size_t) { return std::size_t{0}; });
}

template<typename T>
template<typename F>
void r2r_plan<T>::cols_load(T* z, std::size_t bw, F at) const {
    using V = xsimd::batch<T>;
    for (std::size_t n = 0; n < cols_len(); ++n) {
        const std::pair<row_source, row_source> src = at(n);
        const auto part = [](row_source s, std::size_t j, std::size_t lanes) {
            return s.p != nullptr ? V(s.g) * load_lanes(s.p + j, lanes) : V(T(0));
        };
        T* to = z + 2 * n * bw;
        for_lanes<T>(bw, [&](std::size_t j, std::size_t lanes) {
            store_complex(to + 2 * j, part(src.first, j, lanes), part(src.second, j, lanes), lanes);
        });
    }
}

// Even rlen = 2 M, z(n) = v(2n) + i v(2n+1), Z = DFT_M(z): E = (Z(k) + conj Z(M-k)) / 2,
// O = -i (Z(k) - conj Z(M-k)) / 2, T = exp(-2 pi i k / rlen) O, V(k) = E + T and
// V(M-k) = conj(E - T). Odd rlen: z = v and V = Z.
template<typename T>
template<typename F>
void r2r_plan<T>::cols_spectrum(const T* z, std::size_t bw, std::size_t rlen, F emit) const {
    using V = xsimd::batch<T>;
    const std::size_t M = cols_len();
    if (rlen != 2 * M) {
        for (std::size_t k = 0; 2 * k <= rlen; ++k)
            for_lanes<T>(bw, [&](std::size_t j, std::size_t n) {
                V re, im;
                load_complex(z + 2 * (k * bw + j), n, re, im);
                emit(k, j, n, re, im);
            });
        return;
    }
    const V half(T(0.5));
    for (std::size_t k = 0; 2 * k <= M; ++k) {
        const T wr = rw_[k].real(), wi = rw_[k].imag();
        for_lanes<T>(bw, [&](std::size_t j, std::size_t n) {
            V ar, ai, br, bi;
            load_complex(z + 2 * (k * bw + j), n, ar, ai);
            load_complex(z + 2 * ((k == 0 ? 0 : M - k) * bw + j), n, br, bi);
            const V er = half * (ar + br), ei = half * (ai - bi);
            const V odd_re = half * (ai + bi), odd_im = half * (br - ar);
            const V tr = xsimd::fms(V(wr), odd_re, V(wi) * odd_im);
            const V ti = xsimd::fma(V(wr), odd_im, V(wi) * odd_re);
            emit(k, j, n, er + tr, ei + ti);
            emit(M - k, j, n, er - tr, ti - ei);
        });
    }
}

template<typename T>
void r2r_plan<T>::cols_dct2(const T* x, T* y, T* z, std::size_t bw, T pre, T post) const {
    using V = xsimd::batch<T>;
    const bool sine = r2r_is_sine(kind_);
    const T pre_odd = sine ? -pre : pre;
    const auto sample = [&](std::size_t i) {
        const std::size_t r = permuted(i);
        return row_source{x + r * cols_, r % 2 == 0 ? pre : pre_odd};
    };
    if (N_ % 2 == 0)
        cols_load(z, bw,
                  [&](std::size_t n) { return std::pair{sample(2 * n), sample(2 * n + 1)}; });
    else
        cols_load(z, bw, [&](std::size_t n) { return std::pair{sample(n), row_source{}}; });
    cols_fft(z, bw);
    // W = w(k) V(k): y(k) = 2 Re W and y(N-k) = -2 Im W.
    const V two(T(2) * post);
    cols_spectrum(z, bw, N_, [&](std::size_t k, std::size_t j, std::size_t n, V vr, V vi) {
        const V wr(tw_[k].real()), wi(tw_[k].imag());
        store_lanes(y + (sine ? N_ - 1 - k : k) * cols_ + j, two * xsimd::fms(wr, vr, wi * vi), n);
        if (k != 0 && 2 * k != N_)
            store_lanes(y + (sine ? k - 1 : N_ - k) * cols_ + j, -two * xsimd::fma(wr, vi, wi * vr),
                        n);
    });
}

// The mirror of cols_dct2: V(k) = conj(w(k)) (y(k) - i y(N-k)). Even N = 2 M: E = (V(k) +
// conj V(M-k)) / 2, O = exp(2 pi i k / N) (V(k) - conj V(M-k)) / 2, Z(k) = E + i O and
// Z(M-k) = conj(E - i O). Odd N: Z is the Hermitian extension of V. The inverse DFT of Z is the
// forward DFT at row (M - n) % M.
template<typename T>
void r2r_plan<T>::cols_dct3(const T* x, T* y, T* z, std::size_t bw, T pre, T post) const {
    using V = xsimd::batch<T>;
    const bool sine = r2r_is_sine(kind_);
    const bool odd = N_ % 2 != 0;
    const std::size_t M = cols_len();
    const auto in_row = [&](std::size_t k) { return x + (sine ? N_ - 1 - k : k) * cols_; };
    const auto spectrum = [&](std::size_t k, std::size_t j, std::size_t n, V& re, V& im) {
        const V c(pre * tw_[k].real()), s(-pre * tw_[k].imag());
        const V a = load_lanes(in_row(k) + j, n);
        const V b = k == 0 ? V(T(0)) : load_lanes(in_row(N_ - k) + j, n);
        re = xsimd::fma(c, a, s * b);
        im = xsimd::fms(s, a, c * b);
    };
    const V half(T(0.5));
    for (std::size_t k = 0; 2 * k <= (odd ? N_ - 1 : M); ++k) {
        const std::size_t mirror = M - k;
        for_lanes<T>(bw, [&](std::size_t j, std::size_t n) {
            V ar, ai, br, bi;
            spectrum(k, j, n, ar, ai);
            T* lo = z + 2 * (k * bw + j);
            T* hi = z + 2 * (mirror * bw + j);
            if (odd) {
                store_complex(lo, ar, ai, n);
                if (k != 0)
                    store_complex(hi, ar, -ai, n);
                return;
            }
            spectrum(mirror, j, n, br, bi);
            const V er = half * (ar + br), ei = half * (ai - bi);
            const V dr = half * (ar - br), di = half * (ai + bi);
            const V wr(rw_[k].real()), wi(rw_[k].imag());
            const V odd_re = xsimd::fma(wr, dr, wi * di), odd_im = xsimd::fms(wr, di, wi * dr);
            store_complex(lo, er - odd_im, ei + odd_re, n);
            if (k != 0)
                store_complex(hi, er + odd_im, odd_re - ei, n);
        });
    }
    cols_fft(z, bw);
    // Sample i of the inverse real DFT goes to row permuted(i).
    const T gain = odd ? post : T(2) * post;
    const T gain_odd = sine ? -gain : gain;
    const auto put = [&](std::size_t i, std::size_t j, std::size_t n, V v) {
        const std::size_t r = permuted(i);
        store_lanes(y + r * cols_ + j, V(r % 2 == 0 ? gain : gain_odd) * v, n);
    };
    for (std::size_t i = 0; i < M; ++i)
        for_lanes<T>(bw, [&](std::size_t j, std::size_t n) {
            V re, im;
            load_complex(z + 2 * ((i == 0 ? 0 : M - i) * bw + j), n, re, im);
            if (odd) {
                put(i, j, n, re);
            } else {
                put(2 * i, j, n, re);
                put(2 * i + 1, j, n, im);
            }
        });
}

// The DCT-I is the real part of the DFT of the even extension. The DST-I is minus the imaginary
// part at bins 1..N of the DFT of the odd extension.
template<typename T>
void r2r_plan<T>::cols_type1(const T* x, T* y, T* z, std::size_t bw, T fct) const {
    using V = xsimd::batch<T>;
    const bool sine = r2r_is_sine(kind_);
    const std::size_t L = r2r_real_len(N_, kind_);
    const auto sample = [&](std::size_t i) {
        if (!sine)
            return row_source{x + (i < N_ ? i : L - i) * cols_, T(1)};
        if (i == 0 || i == N_ + 1)
            return row_source{};
        return i <= N_ ? row_source{x + (i - 1) * cols_, T(1)}
                       : row_source{x + (L - 1 - i) * cols_, T(-1)};
    };
    cols_load(z, bw, [&](std::size_t n) { return std::pair{sample(2 * n), sample(2 * n + 1)}; });
    cols_fft(z, bw);
    cols_spectrum(z, bw, L, [&](std::size_t k, std::size_t j, std::size_t n, V re, V im) {
        if (!sine)
            store_lanes(y + k * cols_ + j, V(fct) * re, n);
        else if (k != 0 && k <= N_)
            store_lanes(y + (k - 1) * cols_ + j, V(-fct) * im, n);
    });
}

// The line route of type 4 with one complex column for each real column.
template<typename T>
void r2r_plan<T>::cols_type4(const T* x, T* y, T* z, std::size_t bw, T fct) const {
    using V = xsimd::batch<T>;
    const bool sine = r2r_is_sine(kind_);
    const bool odd = N_ % 2 != 0;
    const std::size_t len = cols_len();
    const std::size_t stride = 2 * bw;
    // z(n) = w (a + i b). b is null for a real row.
    const auto pre = [&](std::size_t n, const T* a, const T* b) {
        const V wr(tw_[n].real()), wi(tw_[n].imag());
        for_lanes<T>(bw, [&](std::size_t j, std::size_t lanes) {
            const V va = load_lanes(a + j, lanes);
            const V vb = b != nullptr ? load_lanes(b + j, lanes) : V(T(0));
            store_complex(z + n * stride + 2 * j, xsimd::fms(wr, va, wi * vb),
                          xsimd::fma(wi, va, wr * vb), lanes);
        });
    };
    for (std::size_t n = 0; n < len; ++n) {
        if (odd) {
            pre(n, x + (sine ? N_ - 1 - n : n) * cols_, nullptr);
        } else {
            const T* lo = x + 2 * n * cols_;
            const T* hi = x + (N_ - 1 - 2 * n) * cols_;
            pre(n, sine ? hi : lo, sine ? lo : hi);
        }
    }
    cols_fft(z, bw);
    // re = g Re(w z(k)) and im = h Im(w z(k)). Either output can be null.
    const auto post = [&](std::size_t k, std::complex<T> w, T* re, T g, T* im, T h) {
        const V wr(w.real()), wi(w.imag());
        for_lanes<T>(bw, [&](std::size_t j, std::size_t lanes) {
            V vr, vi;
            load_complex(z + k * stride + 2 * j, lanes, vr, vi);
            store_lanes(re + j, V(g) * xsimd::fms(wr, vr, wi * vi), lanes);
            if (im != nullptr)
                store_lanes(im + j, V(h) * xsimd::fma(wi, vr, wr * vi), lanes);
        });
    };
    const T two = T(2) * fct;
    for (std::size_t k = 0; k < len; ++k) {
        if (odd) {
            const bool low = 2 * k < N_;
            post(k, tw_[N_ + k], y + (low ? 2 * k : 2 * N_ - 1 - 2 * k) * cols_,
                 low || sine ? two : -two, nullptr, T(0));
        } else {
            post(k, tw_[k], y + 2 * k * cols_, two, y + (N_ - 1 - 2 * k) * cols_,
                 sine ? two : -two);
        }
    }
}

extern template class r2r_plan<float>;
extern template class r2r_plan<double>;

}

#include "undef_macros.hpp"
