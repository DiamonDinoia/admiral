#pragma once

// Types 2 and 3: one real FFT of length N, even samples forward, odd reversed, then a half-sample
// phase twiddle. Makhoul, IEEE Trans. ASSP 28 (1980) 27. Type 1: the real FFT of the even (DCT) or
// odd (DST) extension, of length 2(N-1) or 2(N+1). Type 4: one complex FFT, length N/2 at even N
// and N at odd N. No route divides by a small sine, so the error stays that of the FFT.

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include <admiral/admiral.hpp>

#include "portable_trig.hpp"
#include "real_fft.hpp"
#include "scratch.hpp" // soa_scratch
#include "simd_swizzle.hpp"
#include "thread_pool.hpp"
#include "macros.hpp"

namespace admiral {
namespace detail {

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

template<typename T>
class r2r_plan {
    friend struct route_census_access; // test/transforms/test_route_census.cpp reads the pool
public:
    r2r_plan(std::size_t N, r2r_kind kind, std::size_t rows = 1,
             admiral::effort eff = admiral::effort::estimate, std::size_t nthreads = 1,
             bool pin = false);

    // Types 1 and 4 are their own inverse kind.
    void forward(const T* in, T* out, T fct = T(1)) const {
        run(in, out, r2r_forward_is_dct2(kind_), fct);
    }
    void inverse(const T* in, T* out, T fct = T(1)) const {
        run(in, out, !r2r_forward_is_dct2(kind_), fct);
    }

    [[nodiscard]] std::size_t size() const noexcept { return N_ * rows_; }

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
    [[nodiscard]] static std::size_t checked(std::size_t N, std::size_t rows, r2r_kind kind) {
        if (N == 0 || rows == 0) ADM_UNLIKELY throw size_error("Plan size must be greater than 0");
        if (kind == r2r_kind::dct1 && N < 2) ADM_UNLIKELY
            throw size_error("A DCT-I needs a size of 2 or more");
        return r2r_real_len(N, kind);
    }

    // fct scales the unnormalized kind. dct3_rows at scale s gives s / (2 * N) of it.
    void run(const T* in, T* out, bool use_dct2, T fct) const {
        if (r2r_is_type1(kind_))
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

    std::size_t N_, rows_;
    r2r_kind kind_;
    std::unique_ptr<real_adm_plan<T>> rp_; // types 1 to 3
    std::vector<std::complex<T>> tw_;
    std::unique_ptr<plan_impl<T>> c2c_; // type 4 only
    std::size_t block_ = 1;             // lines in one scratch block
    std::unique_ptr<thread_pool> pool_;
    std::size_t Nh_;
};

template<typename T>
r2r_plan<T>::r2r_plan(std::size_t N, r2r_kind kind, std::size_t rows, admiral::effort eff,
                      std::size_t nthreads, bool pin)
    : N_(N), rows_(rows), kind_(kind), Nh_(r2r_real_len(N, kind) / 2 + 1) {
    // exp(-2 pi i num / den)
    const auto root = [](std::size_t num, std::size_t den) {
        const auto [sn, cs] = portable_trig::sincos_turns<true>(num, den);
        return std::complex<T>(static_cast<T>(cs), static_cast<T>(sn));
    };
    const std::size_t line = checked(N, rows, kind);
    if (!r2r_is_type4(kind))
        rp_ = std::make_unique<real_adm_plan<T>>(line, eff);
    if (r2r_is_type4(kind)) {
        const bool odd = N % 2 != 0;
        c2c_ = std::make_unique<plan_impl<T>>(odd ? N : N / 2, true, std::size_t{1}, nullptr, eff);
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
    if (nthreads > 1 && rows_ > 1) pool_ = std::make_unique<thread_pool>(nthreads, pin);
    if (rows_ > 1) {
        // One block of lines and its spectrum fill half of L2, and each thread gets a block.
        constexpr std::size_t W = xsimd::batch<T>::size;
        const std::size_t len = r2r_is_type4(kind) ? N : r2r_real_len(N, kind);
        const std::size_t fit = cpu_cache().l2 / 2 / (2 * len * sizeof(T));
        const std::size_t share = (rows_ + pool_size(pool_.get()) - 1) / pool_size(pool_.get());
        const std::size_t whole = std::max(fit / W, std::size_t{1}) * W;
        block_ = std::min({whole, (share + W - 1) / W * W, rows_});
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

extern template class r2r_plan<float>;
extern template class r2r_plan<double>;

}
}

#include "undef_macros.hpp"
