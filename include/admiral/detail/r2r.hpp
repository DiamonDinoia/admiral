#pragma once

// Types 2 and 3: one real FFT of length N, even samples forward, odd reversed, then a half-sample
// phase twiddle. Makhoul, IEEE Trans. ASSP 28 (1980) 27. Type 1: the real FFT of the even (DCT) or
// odd (DST) extension, of length 2(N-1) or 2(N+1). Type 4: one complex FFT, length N/2 at even N
// and N at odd N. No route divides by a small sine, so the error stays that of the FFT.

#include <complex>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

#include <admiral/admiral.hpp>

#include "portable_trig.hpp"
#include "real_fft.hpp"
#include "scratch.hpp" // soa_scratch
#include "thread_pool.hpp"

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
    std::unique_ptr<thread_pool> pool_;
    std::size_t Nh_;
};

template<typename T>
r2r_plan<T>::r2r_plan(std::size_t N, r2r_kind kind, std::size_t rows, admiral::effort eff,
                      std::size_t nthreads, bool pin)
    : N_(N), rows_(rows), kind_(kind),
      Nh_(r2r_real_len(N, kind) / 2 + 1) {
    const std::size_t len = checked(N, rows, kind);
    if (!r2r_is_type4(kind))
        rp_ = std::make_unique<real_adm_plan<T>>(len, eff);
    // exp(-2 pi i num / den)
    const auto root = [](std::size_t num, std::size_t den) {
        const auto [sn, cs] = portable_trig::sincos_turns<true>(num, den);
        return std::complex<T>(static_cast<T>(cs), static_cast<T>(sn));
    };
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
}

template<typename T>
template<bool Inv>
void r2r_plan<T>::dct2_rows(const T* in, T* out, T scale) const {
    const bool sine = r2r_is_sine(kind_);
    soa_scratch<T, 1> v_sc(rows_ * N_);
    soa_scratch<T, 1> spec_sc(2 * (rows_ * Nh_));
    T* v_buf = v_sc.buf(0);
    std::complex<T>* spec_buf = reinterpret_cast<std::complex<T>*>(spec_sc.buf(0));
    if constexpr (Inv) {
        // The sine sign goes into the odd factor, so the scaled loops have no select.
        const T pre = T(1) / static_cast<T>(N_);
        const T pre_odd = sine ? -pre : pre;
        for (std::size_t r = 0; r < rows_; ++r) {
            const T* x = in + r * N_;
            T* v = v_buf + r * N_;
            for (std::size_t j = 0; 2 * j < N_; ++j) v[j] = x[2 * j] * pre;
            for (std::size_t j = 0; 2 * j + 1 < N_; ++j) v[N_ - 1 - j] = x[2 * j + 1] * pre_odd;
        }
    } else {
        for (std::size_t r = 0; r < rows_; ++r) {
            const T* x = in + r * N_;
            T* v = v_buf + r * N_;
            for (std::size_t j = 0; 2 * j < N_; ++j) v[j] = x[2 * j];
            for (std::size_t j = 0; 2 * j + 1 < N_; ++j)
                v[N_ - 1 - j] = sine ? -x[2 * j + 1] : x[2 * j + 1];
        }
    }
    rp_->r2c(v_buf, spec_buf, rows_, pool_.get());
    const T two = scale * T(2);
    const auto post = [&](auto f) {
        for (std::size_t r = 0; r < rows_; ++r) {
            const std::complex<T>* V = spec_buf + r * Nh_;
            T* y = out + r * N_;
            for (std::size_t k = 0; k < Nh_; ++k) {
                const std::complex<T> W = tw_[k] * V[k];
                const std::size_t lo = sine ? N_ - 1 - k : k;
                y[lo] = f(W.real());
                if (k == 0 || 2 * k == N_) continue;
                const std::size_t hi = sine ? k - 1 : N_ - k;
                y[hi] = f(-W.imag());
            }
        }
    };
    // At two == 1, the round-trip scale, the output loop has no multiply.
    if (Inv && two == T(1)) post([](T a) { return a; });
    else                    post([two](T a) { return two * a; });
}

template<typename T>
void r2r_plan<T>::dct3_rows(const T* in, T* out, T scale) const {
    const bool sine = r2r_is_sine(kind_);
    const T half = T(0.5);
    soa_scratch<T, 1> v_sc(rows_ * N_);
    soa_scratch<T, 1> spec_sc(2 * (rows_ * Nh_));
    T* v_buf = v_sc.buf(0);
    std::complex<T>* spec_buf = reinterpret_cast<std::complex<T>*>(spec_sc.buf(0));
    for (std::size_t r = 0; r < rows_; ++r) {
        const T* y = in + r * N_;
        std::complex<T>* V = spec_buf + r * Nh_;
        for (std::size_t k = 0; k < Nh_; ++k) {
            const std::size_t lo = sine ? N_ - 1 - k : k;
            const std::size_t hi = sine ? k - 1 : N_ - k;
            const T re = y[lo];
            const T im = k == 0 ? T(0) : -y[hi];
            V[k] = std::conj(tw_[k]) * std::complex<T>(re, im) * half;
        }
    }
    rp_->c2r(spec_buf, v_buf, rows_, inv_extent<T>(N_), pool_.get());
    for (std::size_t r = 0; r < rows_; ++r) {
        const T* v = v_buf + r * N_;
        T* x = out + r * N_;
        for (std::size_t j = 0; 2 * j < N_; ++j) x[2 * j] = scale * v[j];
        for (std::size_t j = 0; 2 * j + 1 < N_; ++j)
            x[2 * j + 1] = sine ? -scale * v[N_ - 1 - j] : scale * v[N_ - 1 - j];
    }
}

// The DFT of the even extension x0..x(N-1) x(N-2)..x1 is real and is the DCT-I. The DFT of the odd
// extension 0 x 0 -reverse(x) is -i times the DST-I at bins 1..N.
template<typename T>
void r2r_plan<T>::type1_rows(const T* in, T* out, T fct) const {
    const bool sine = r2r_is_sine(kind_);
    const std::size_t L = r2r_real_len(N_, kind_);
    soa_scratch<T, 1> v_sc(rows_ * L);
    soa_scratch<T, 1> spec_sc(2 * (rows_ * Nh_));
    T* v_buf = v_sc.buf(0);
    std::complex<T>* spec_buf = reinterpret_cast<std::complex<T>*>(spec_sc.buf(0));
    for (std::size_t r = 0; r < rows_; ++r) {
        const T* x = in + r * N_;
        T* v = v_buf + r * L;
        if (sine) {
            v[0] = v[N_ + 1] = T(0);
            for (std::size_t j = 0; j < N_; ++j) {
                v[j + 1] = x[j];
                v[L - 1 - j] = -x[j];
            }
        } else {
            for (std::size_t j = 0; j < N_; ++j)
                v[j] = x[j];
            for (std::size_t j = 1; j + 1 < N_; ++j)
                v[L - j] = x[j];
        }
    }
    rp_->r2c(v_buf, spec_buf, rows_, pool_.get());
    for (std::size_t r = 0; r < rows_; ++r) {
        const std::complex<T>* V = spec_buf + r * Nh_;
        T* y = out + r * N_;
        if (sine)
            for (std::size_t k = 0; k < N_; ++k)
                y[k] = -fct * V[k + 1].imag();
        else
            for (std::size_t k = 0; k < N_; ++k)
                y[k] = fct * V[k].real();
    }
}

// DCT-IV, X(k) = 2 sum x(n) cos(pi (2n+1)(2k+1) / 4N).
// Even N: z(n) = (x(2n) + i x(N-1-2n)) w(n), W = w(k) DFT_{N/2}(z)(k), w(n) = exp(-i pi (8n+1)/8N),
//   X(2k) = 2 Re W, X(N-1-2k) = -2 Im W.
// Odd N: W = exp(-i pi (4k+1)/4N) DFT_N(x(n) exp(-i pi n/2N))(k), 2 Re W = X(2k). For 2k >= N,
//   X(2k) = -X(2N-1-2k).
// DST-IV(x)(k) = (-1)^k DCT-IV(reverse(x))(k).
template<typename T>
void r2r_plan<T>::type4_rows(const T* in, T* out, T fct) const {
    const bool sine = r2r_is_sine(kind_);
    const bool odd = N_ % 2 != 0;
    const std::size_t len = odd ? N_ : N_ / 2;
    const T two = fct * T(2);
    parallel_for(pool_.get(), rows_, rows_ * N_, [&](std::size_t b, std::size_t e, std::size_t) {
        const auto buf = make_aligned_buffer<std::complex<T>>(len);
        std::complex<T>* z = buf.get();
        for (std::size_t r = b; r < e; ++r) {
            const T* x = in + r * N_;
            T* y = out + r * N_;
            if (odd) {
                for (std::size_t n = 0; n < N_; ++n)
                    z[n] = tw_[n] * x[sine ? N_ - 1 - n : n];
            } else {
                for (std::size_t n = 0; n < len; ++n) {
                    const T lo = x[2 * n], hi = x[N_ - 1 - 2 * n];
                    z[n] = tw_[n] * (sine ? std::complex<T>(hi, lo) : std::complex<T>(lo, hi));
                }
            }
            c2c_->execute(z, z);
            if (odd) {
                for (std::size_t k = 0; k < N_; ++k) {
                    const T v = two * (tw_[N_ + k] * z[k]).real();
                    if (2 * k < N_)
                        y[2 * k] = v;
                    else
                        y[2 * N_ - 1 - 2 * k] = sine ? v : -v;
                }
            } else {
                for (std::size_t k = 0; k < len; ++k) {
                    const std::complex<T> W = tw_[k] * z[k];
                    y[2 * k] = two * W.real();
                    y[N_ - 1 - 2 * k] = sine ? two * W.imag() : -two * W.imag();
                }
            }
        }
    });
}

extern template class r2r_plan<float>;
extern template class r2r_plan<double>;

}
}
