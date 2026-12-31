#pragma once

// Real input of length N through one complex FFT of length N/2: pack even and odd samples as
// real and imaginary, then untangle. Sorensen et al., IEEE Trans. ASSP 35 (1987) 849.

#include <atomic>
#include <complex>
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include <admiral/errors.hpp>

#include "butterfly.hpp"
#include "cxx_compat.hpp"
#include "nd_plan.hpp"
#include "plan.hpp"
#include "portable_trig.hpp"
#include "real_recombine.hpp"
#include "scratch.hpp"
#include "twiddles.hpp"
#include "vecpass.hpp"
#include <poet/poet.hpp>
#include "simd.hpp"
#include "simd_swizzle.hpp"
#include "macros.hpp"

#if ADM_CXX20
#  include <concepts>
#endif

namespace admiral::detail {

template<typename T>
class real_adm_plan {
public:
    explicit real_adm_plan(std::size_t N, admiral::effort eff = admiral::effort::estimate);

    void r2c(const T* in, std::complex<T>* out, std::size_t rows, thread_pool* pool = nullptr) const;

    // Each row times fct. fct = 1 / N gives the normalized c2r. Every fct goes in a multiply
    // that the route has already: the recombine, the c2c or the codelet input.
    void c2r(const std::complex<T>* in, T* out, std::size_t rows, T fct,
             thread_pool* pool = nullptr) const;

    // One row and no pool: the rank-1 serial path, without the row loop and the tile test.
    void r2c_row(const T* in, std::complex<T>* out) const {
        if (small_fwd_) small_fwd_(in, out);
        else if (even_) r2c_even_scalar(in, N_, out, Nh_, 1);
        else       r2c_odd(in, N_, out, Nh_, 1, nullptr);
    }
    void c2r_row(const std::complex<T>* in, T* out, T fct) const {
        if (small_inv_)
            c2r_small_scaled(small_inv_, in, out, N_, fct);
        else if (even_)
            c2r_even_scalar(in, Nh_, out, N_, 1, fct);
        else
            c2r_odd(in, Nh_, out, N_, 1, fct, nullptr);
    }

    // Rows at any distance (plan_r2c::forward_many): the route of r2c_row, chosen once, so
    // each row gets the bits of r2c_row. No tiles: their bits would depend on the row count.
    void r2c_many(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                  std::size_t rows) const {
        if (small_fwd_) {
            for (std::size_t r = 0; r < rows; ++r) small_fwd_(in + r * idist, out + r * odist);
        } else if (even_) {
            r2c_even_scalar(in, idist, out, odist, rows);
        } else {
            r2c_odd(in, idist, out, odist, rows, nullptr);
        }
    }
    void c2r_many(const std::complex<T>* in, std::size_t idist, T* out, std::size_t odist,
                  std::size_t rows, T fct) const {
        if (small_inv_) {
            for (std::size_t r = 0; r < rows; ++r)
                c2r_small_scaled(small_inv_, in + r * idist, out + r * odist, N_, fct);
        } else if (even_) {
            c2r_even_scalar(in, idist, out, odist, rows, fct);
        } else {
            c2r_odd(in, idist, out, odist, rows, fct, nullptr);
        }
    }

    // The rows of a batch plan (plan_r2c with howmany): tiles where they pay, the route of
    // r2c_many for the rest. The plan fixes the row count, so the bits of a row depend only on
    // the plan and the row index.
    void r2c_batch(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                   std::size_t rows) const {
        const std::size_t done = r2c_tiles(in, idist, out, odist, rows, nullptr);
        r2c_many(in + done * idist, idist, out + done * odist, odist, rows - done);
    }
    void c2r_batch(const std::complex<T>* in, std::size_t idist, T* out, std::size_t odist,
                   std::size_t rows, T fct) const {
        const std::size_t done = c2r_tiles(in, idist, out, odist, rows, fct, nullptr);
        c2r_many(in + done * idist, idist, out + done * odist, odist, rows - done, fct);
    }

private:
    using V = xsimd::batch<T>;
    static constexpr std::size_t W = V::size;

    // The tiles for a call with this number of rows, 0 if they do not pay. An even length runs
    // whole tiles, an odd one also a partial tile, if N fills one transpose and its planes fit the
    // L2.
    std::size_t tile_count(std::size_t rows) const {
        if (even_) {
            if (rows < W || !tiles_batched())
                return 0;
            lazy_tables();
            return rows / W;
        }
        const std::size_t n = rows / W + lane_tile_pays<T>(rows % W);
        return n != 0 && N_ >= W && 4 * N_ * sizeof(V) <= cpu_cache().l2 && tiles_batched() ? n : 0;
    }

    // Tiles at row distances idist and odist; returns the rows done.
    std::size_t r2c_tiles(const T* in, std::size_t idist, std::complex<T>* out,
                          std::size_t odist, std::size_t rows, thread_pool* pool) const {
        const std::size_t ntiles = tile_count(rows);
        if (ntiles == 0)
            return 0;
        run_tiles(pool, ntiles, rows, [&](std::size_t t, V* sc, bool ahead) {
            const T* const x = in + t * W * idist;
            std::complex<T>* const y = out + t * W * odist;
            if (even_)
                r2c_even_tile(x, idist, y, odist, sc, ahead);
            else
                r2c_odd_tile(x, idist, y, odist, std::min(W, rows - t * W), sc, ahead);
        });
        return std::min(ntiles * W, rows);
    }

    std::size_t c2r_tiles(const std::complex<T>* in, std::size_t idist, T* out, std::size_t odist,
                          std::size_t rows, T fct, thread_pool* pool) const {
        const std::size_t ntiles = tile_count(rows);
        if (ntiles == 0)
            return 0;
        run_tiles(pool, ntiles, rows, [&](std::size_t t, V* sc, bool ahead) {
            const std::complex<T>* const x = in + t * W * idist;
            T* const y = out + t * W * odist;
            if (even_)
                c2r_even_tile(x, idist, y, odist, fct, sc, ahead);
            else
                c2r_odd_tile(x, idist, y, odist, std::min(W, rows - t * W), fct, sc, ahead);
        });
        return std::min(ntiles * W, rows);
    }

#if ADM_CXX20
    template<typename Body>
        requires std::invocable<Body&, std::size_t, V*, bool>
#else
    template<typename Body,
             std::enable_if_t<std::is_invocable_v<Body&, std::size_t, V*, bool>, int> = 0>
#endif
    void run_tiles(thread_pool* pool, std::size_t ntiles, std::size_t rows, Body&& body) const {
        // An even length with few tiles stays serial, as its one-row route does.
        const bool par = !even_ || (pool && ntiles >= 2 * pool->size());
        const bool fetch = tiles_fetch_ahead<T>(N_, rows * N_, par ? pool : nullptr);
        parallel_for(par ? pool : nullptr, ntiles, rows * N_,
                     [&](std::size_t b, std::size_t e, std::size_t) {
                         const auto sc = make_aligned_buffer<T>(4 * tile_extent() * W);
                         for (std::size_t t = b; t < e; ++t)
                             body(t, reinterpret_cast<V*>(sc.get()), fetch && (t + 2) * W <= rows);
                     });
    }

    std::size_t tile_extent() const { return even_ ? lanes_->extent() : real_lanes_->extent(); }

    void r2c_odd_tile(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                      std::size_t rows, V* scratch, bool ahead) const {
        with_lanes<T>(rows, [&](auto v) {
            using L = decltype(v);
            L* const sc = reinterpret_cast<L*>(scratch);
            const vp::lane_planes<L> planes(sc, sc + 2 * tile_extent());
            load_real_rows<T>(in, idist, rows, N_, planes.re, ahead);
            real_lanes_->run(planes);
            store_rows<T>(out, odist, rows, Nh_, planes.re2, planes.im2, T(1), ahead);
        });
    }

    void c2r_odd_tile(const std::complex<T>* in, std::size_t idist, T* out, std::size_t odist,
                      std::size_t rows, T fct, V* scratch, bool ahead) const {
        with_lanes<T>(rows, [&](auto v) {
            using L = decltype(v);
            L* const sc = reinterpret_cast<L*>(scratch);
            const vp::lane_planes<L> planes(sc, sc + 2 * tile_extent());
            load_rows<T>(in, idist, rows, Nh_, planes.re2, planes.im2, ahead);
            real_lanes_->run_inverse(planes);
            store_real_rows<T>(out, odist, rows, N_, planes.re, fct, ahead);
        });
    }

    static ADM_ALWAYS_INLINE std::pair<V, V> r2c_recombine(V zkr, V zki, V zcr, V zci, V hv, V twr,
                                          V twi) {
        const V Zer = (zkr + zcr) * hv, Zei = (zki + zci) * hv;
        const V Zor = (zki - zci) * hv, Zoi = (zcr - zkr) * hv;
        return {Zer + piece_fnma(twi, Zoi, twr * Zor), Zei + piece_fma(twr, Zoi, twi * Zor)};
    }
    static ADM_ALWAYS_INLINE std::pair<V, V> c2r_recombine(V Xkr, V Xki, V Xmr, V Xmi, V hv, V twr,
                                          V twi) {
        const V Zer = (Xkr + Xmr) * hv, Zei = (Xki - Xmi) * hv;
        const V Vor = (Xkr - Xmr) * hv, Voi = (Xki + Xmi) * hv;
        const V Zor = twr * Vor + twi * Voi, Zoi = piece_fnma(twi, Vor, twr * Voi);
        return {Zer - Zoi, Zei + Zor};
    }

    void r2c_even_tile(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                       V* scratch, bool ahead) const {
        const std::size_t M = M_, half = N_ / 2;
        const vp::lane_planes<V> planes(scratch, scratch + 2 * tile_extent());
        const vp::plane<V> cur_re = planes.re, cur_im = planes.im;

        constexpr std::size_t H = W / 2;
        std::size_t j = 0;
        for (; j + H <= M; j += H) {
            V t[W];
            poet::static_for<0, W>([&](auto l) { t[l] = V::load_unaligned(in + l * idist + 2 * j); });
            xsimd::transpose(t, t + W);
            poet::static_for<0, H>([&](auto m) { cur_re[j + m] = t[2 * m]; cur_im[j + m] = t[2 * m + 1]; });
            if (ahead)
                prefetch_rows<W>(in, idist, 2 * j);
        }
        for (; j < M; ++j) {
            alignas(V) T zr[W], zi[W];
            for (std::size_t l = 0; l < W; ++l) {
                const T* xr = in + l * idist;
                zr[l] = xr[2 * j]; zi[l] = xr[2 * j + 1];
            }
            cur_re[j] = V::load_aligned(zr);
            cur_im[j] = V::load_aligned(zi);
        }
        const auto G = lanes_->run(planes);
        const vp::plane<V> Gre = G.first, Gim = G.second;

        const V hv(T(0.5));
        std::size_t k = 0;
        for (; k + H <= M; k += H) {
            V t[W];
            poet::static_for<0, H>([&](auto m) {
                const std::size_t kk = k + m, kb = (kk == 0) ? 0 : (M - kk);
                const V zkr = Gre[kk], zki = Gim[kk];
                const V zcr = Gre[kb], zci = -Gim[kb];
                const auto w = tw_at(kk);
                const V twr(w.real()), twi(w.imag());
                const auto [Xr, Xi] = r2c_recombine(zkr, zki, zcr, zci, hv, twr, twi);
                t[2 * m] = Xr;
                t[2 * m + 1] = Xi;
            });
            xsimd::transpose(t, t + W);
            poet::static_for<0, W>([&](auto l) {
                t[l].store_unaligned(reinterpret_cast<T*>(out + l * odist + k));
            });
            if (ahead)
                prefetch_rows<W>(out, odist, k);
        }
        for (; k <= half; ++k) {
            const std::size_t ka = (k == M) ? 0 : k, kb = (ka == 0) ? 0 : (M - ka);
            const V zkr = Gre[ka], zki = Gim[ka];
            const V zcr = Gre[kb], zci = -Gim[kb];
            const auto w = tw_at(k);
            const V twr(w.real()), twi(w.imag());
            const auto [Xr, Xi] = r2c_recombine(zkr, zki, zcr, zci, hv, twr, twi);
            alignas(V) T xr[W], xi[W];
            Xr.store_aligned(xr); Xi.store_aligned(xi);
            for (std::size_t l = 0; l < W; ++l)
                out[l * odist + k] = std::complex<T>(xr[l], xi[l]);
        }
    }

    void c2r_even_tile(const std::complex<T>* in, std::size_t idist, T* out, std::size_t odist,
                       T fct, V* scratch, bool ahead) const {
        const std::size_t M = M_;
        const vp::lane_planes<V> planes(scratch, scratch + 2 * tile_extent());
        const vp::plane<V> cur_re = planes.re, cur_im = planes.im;

        // The recombine applies fct, as c2r_even_recombine does.
        const V hv(fct);
        constexpr std::size_t H = W / 2;
        std::size_t k = 0;
        for (; k + H <= M; k += H) {
            V tk[W], tm[W];
            const std::size_t mb = M - k - H + 1;
            poet::static_for<0, W>([&](auto l) {
                tk[l] = V::load_unaligned(reinterpret_cast<const T*>(in + l * idist + k));
                tm[l] = V::load_unaligned(reinterpret_cast<const T*>(in + l * idist + mb));
            });
            xsimd::transpose(tk, tk + W);
            xsimd::transpose(tm, tm + W);
            if (ahead)
                prefetch_rows<W>(in, idist, k);
            poet::static_for<0, H>([&](auto m) {
                const std::size_t kk = k + m, p = H - 1 - m;
                // kk == 0 pairs DC with Nyquist: their imaginary parts are
                // ignored, matching c2r_even_recombine's edge bin.
                const V Xkr = tk[2 * m], Xki = (kk == 0) ? V(T(0)) : tk[2 * m + 1];
                const V Xmr = tm[2 * p], Xmi = (kk == 0) ? V(T(0)) : tm[2 * p + 1];
                const auto w = tw_at(kk);
                const V twr(w.real()), twi(w.imag());
                const auto [Zr, Zi] = c2r_recombine(Xkr, Xki, Xmr, Xmi, hv, twr, twi);
                cur_re[kk] = Zr;
                cur_im[kk] = Zi;
            });
        }
        for (; k < M; ++k) {
            alignas(V) T xkr[W], xki[W], xmr[W], xmi[W];
            for (std::size_t l = 0; l < W; ++l) {
                const std::complex<T>* Xr = in + l * idist;
                // k == 0 pairs DC with Nyquist: imaginary parts ignored.
                xkr[l] = Xr[k].real();     xki[l] = (k == 0) ? T(0) : Xr[k].imag();
                xmr[l] = Xr[M - k].real(); xmi[l] = (k == 0) ? T(0) : Xr[M - k].imag();
            }
            const V Xkr = V::load_aligned(xkr), Xki = V::load_aligned(xki);
            const V Xmr = V::load_aligned(xmr), Xmi = V::load_aligned(xmi);
            const auto w = tw_at(k);
            const V twr(w.real()), twi(w.imag());
            const auto [Zr, Zi] = c2r_recombine(Xkr, Xki, Xmr, Xmi, hv, twr, twi);
            cur_re[k] = Zr;
            cur_im[k] = Zi;
        }
        const auto G = lanes_->run_inverse(planes);
        const vp::plane<V> Gre = G.first, Gim = G.second;

        std::size_t j = 0;
        for (; j + H <= M; j += H) {
            V t[W];
            poet::static_for<0, H>([&](auto m) { t[2 * m] = Gre[j + m]; t[2 * m + 1] = Gim[j + m]; });
            xsimd::transpose(t, t + W);
            poet::static_for<0, W>([&](auto l) { t[l].store_unaligned(out + l * odist + 2 * j); });
            if (ahead)
                prefetch_rows<W>(out, odist, 2 * j);
        }
        for (; j < M; ++j) {
            alignas(V) T zr[W], zi[W];
            Gre[j].store_aligned(zr);
            Gim[j].store_aligned(zi);
            for (std::size_t l = 0; l < W; ++l) {
                T* xr = out + l * odist;
                xr[2 * j] = zr[l]; xr[2 * j + 1] = zi[l];
            }
        }
    }

    void r2c_even_scalar(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                         std::size_t rows) const {
        // Whole tiles can take every row: the twin builds only for a row that runs it.
        if (rows == 0) return;
        const plan_impl<T>& fwd = lazy_fwd();
        const std::size_t M = M_;
        for (std::size_t r = 0; r < rows; ++r) {
            // The c2c reads the real row as M complex values and writes the first M slots of
            // the half spectrum; the recombine then works in that row.
            std::complex<T>* Xr = out + r * odist;
            fwd.execute(reinterpret_cast<const std::complex<T>*>(in + r * idist), Xr);
            r2c_even_recombine(Xr, tw_.data(), Xr, M);
        }
    }

    void c2r_even_scalar(const std::complex<T>* in, std::size_t idist, T* out, std::size_t odist,
                         std::size_t rows, T fct) const {
        // Whole tiles can take every row: the twin builds only for a row that runs it.
        if (rows == 0) return;
        const plan_impl<T>& inv = lazy_inv();
        const std::size_t M = M_;
        for (std::size_t r = 0; r < rows; ++r) {
            // The output row already holds M complex values in place: the recombine writes
            // them there and the inverse runs in place, so no pack loop is needed.
            std::complex<T>* Z = reinterpret_cast<std::complex<T>*>(out + r * odist);
            c2r_even_recombine(in + r * idist, tw_.data(), Z, M, fct);
            inv.execute(span<std::complex<T>>(Z, M));
        }
    }

    void r2c_odd(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                 std::size_t rows, thread_pool* pool) const {
        if (const real_line_dft<T>* const line = lazy_line())
            return line_rows(pool, rows, [&](std::size_t r, V* sc) {
                line->run(in + r * idist, out + r * odist, sc);
            });
        const plan_impl<T>& fwd = lazy_fwd();
        parallel_for(pool, rows, rows * N_, [&](std::size_t b, std::size_t e, std::size_t) {
            const auto cbuf = detail::make_aligned_buffer<std::complex<T>>(N_);
            std::complex<T>* c = cbuf.get();
            for (std::size_t r = b; r < e; ++r) {
                const T* xr = in + r * idist;
                // Pack each real sample as a complex with a zero imaginary lane: one
                // vector interleave of W reals against a zero batch, then a scalar tail.
                std::size_t i = 0;
                for (; i + W <= N_; i += W)
                    aos_interleave<T>(reinterpret_cast<T*>(c + i), V::load_unaligned(xr + i), V(T(0)));
                for (; i < N_; ++i) c[i] = std::complex<T>(xr[i], T(0));
                fwd.execute(span<std::complex<T>>(c, N_));
                std::memcpy(out + r * odist, c, Nh_ * sizeof(std::complex<T>));
            }
        });
    }

    void c2r_odd(const std::complex<T>* in, std::size_t idist, T* out, std::size_t odist,
                 std::size_t rows, T fct, thread_pool* pool) const {
        if (const real_line_dft<T>* const line = lazy_line())
            return line_rows(pool, rows, [&](std::size_t r, V* sc) {
                line->run_inverse(in + r * idist, out + r * odist, fct, sc);
            });
        const plan_impl<T>& inv = lazy_inv();
        parallel_for(pool, rows, rows * N_, [&](std::size_t b, std::size_t e, std::size_t) {
            const auto cbuf = detail::make_aligned_buffer<std::complex<T>>(N_);
            std::complex<T>* c = cbuf.get();
            for (std::size_t r = b; r < e; ++r) {
                const std::complex<T>* Xr = in + r * idist;
                std::memcpy(c, Xr, Nh_ * sizeof(std::complex<T>));
                // The DC imaginary part reaches only the imaginary output, but the twiddle
                // products carry its rounding into the real lane, and an inf there gives NaN.
                // Drop it, as the even route does.
                c[0].imag(T(0));
                for (std::size_t k = Nh_; k < N_; ++k) c[k] = std::conj(Xr[N_ - k]);
                inv.execute(span<std::complex<T>>(c, N_), fct);
                T* xr = out + r * odist;
                // Unpack the real lane of each complex result: one vector deinterleave of
                // W complex against a scalar tail.
                std::size_t i = 0;
                for (; i + W <= N_; i += W) {
                    V re, im;
                    aos_deinterleave<T>(reinterpret_cast<const T*>(c + i), re, im);
                    re.store_unaligned(xr + i);
                }
                for (; i < N_; ++i) xr[i] = c[i].real();
            }
        });
    }

    // The lane DFT of one odd row, built at the first such row. Null if the complex twin is faster.
    const real_line_dft<T>* lazy_line() const {
        if (!line_ready_.load(std::memory_order_acquire)) ADM_UNLIKELY
            build_line();
        return line_.get();
    }
    ADM_NOINLINE ADM_COLD void build_line() const {
        std::lock_guard<std::mutex> lock(build_mtx_);
        if (line_ready_.load(std::memory_order_relaxed))
            return;
        if (const std::size_t a = real_line_dft<T>::split(N_))
            line_ = std::make_unique<const real_line_dft<T>>(a, N_ / a);
        line_ready_.store(true, std::memory_order_release);
    }
    // body(r, scratch) for each row r. Out of line: its frame would slow the short rows.
    template<typename Body>
    ADM_NOINLINE void line_rows(thread_pool* pool, std::size_t rows, const Body& body) const {
        parallel_for(pool, rows, rows * N_, [&](std::size_t b, std::size_t e, std::size_t) {
            const auto sc = make_aligned_buffer<T>(line_->scratch() * W);
            for (std::size_t r = b; r < e; ++r)
                body(r, reinterpret_cast<V*>(sc.get()));
        });
    }

    // One lazy c2c twin: the acquire load is the hot path, the factory runs under the
    // build mutex only while the slot is unset. One mutex covers both twins: each build
    // writes the turns_memo caches the other build reads, so the builds serialize. A
    // build that throws leaves the slot unset, and the next call retries it.
    // The twin lives on the heap, as lazy_slot's state does: two inline twins push the real
    // plan past glibc's tcache limit (1032 bytes).
    struct twin_slot {
        mutable std::unique_ptr<plan_impl<T>> st;
        mutable std::atomic<bool> ready{false};
    };

    template<typename F>
    const plan_impl<T>& lazy_twin(twin_slot& slot, F&& build) const {
        if (!slot.ready.load(std::memory_order_acquire)) ADM_UNLIKELY build_twin(slot, build);
        if (!slot.st) ADM_UNLIKELY throw internal_error("c2c twin not built");
        return *slot.st;
    }

    // The locked build, out of line so that the ready test inlines into each caller.
    template<typename F>
    ADM_NOINLINE ADM_COLD void build_twin(twin_slot& slot, F& build) const {
        std::lock_guard<std::mutex> lock(build_mtx_);
        build_tables_locked();
        if (!slot.ready.load(std::memory_order_relaxed)) {
            slot.st.reset(new plan_impl<T>(build()));  // from the prvalue: no move
            slot.ready.store(true, std::memory_order_release);
        }
    }

    // The recombine row and the memo circle build on first use, before any twin: a codelet row
    // (N <= 17) reads neither. A twin that is ready implies the tables are ready, so the twin
    // paths need no second test.
    void lazy_tables() const {
        if (!tables_ready_.load(std::memory_order_acquire)) ADM_UNLIKELY build_tables();
    }
    ADM_NOINLINE ADM_COLD void build_tables() const {
        std::lock_guard<std::mutex> lock(build_mtx_);
        build_tables_locked();
    }
    void build_tables_locked() const {
        if (tables_ready_.load(std::memory_order_relaxed)) return;
        block_ = make_plan_block(N_, even_, &memo_);
        tw_ = fill_recombine_tw(N_, even_, block_, &memo_);
        tables_ready_.store(true, std::memory_order_release);
    }

    // The forward and the inverse c2c twins build on first use, not in the constructor:
    // one plan object per numpy call executes one direction, so an eager build would pay for
    // the unused twin. Build order does not change the bits: the tables hold the same values.
    const plan_impl<T>& lazy_fwd() const {
        return lazy_twin(fwd_, [&] {
            return plan_impl<T>(M_, true, std::size_t{1}, nullptr, eff_, false, &memo_);
        });
    }

    // The inverse twin: c2r calls this on first use, r2c never does.
    const plan_impl<T>& lazy_inv() const {
        return lazy_twin(inv_, [&] {
            return plan_impl<T>(M_, false, std::size_t{1}, nullptr, eff_, false, &memo_);
        });
    }

    // The lane DFT matters only when a call brings at least W rows; a per-call numpy rfft brings
    // one. So it builds at the first tile-capable call. The tables hold the same values whenever
    // they build.
    // measured: Xeon w5-3435X, 2 MiB L2, 16 rows, AVX2 and AVX-512, 2026-12-30: at a length M with
    // a large prime the tile is the faster route up to M of about 2^14.
    bool tiles_batched() const {
        std::call_once(lanes_once_, [this] {
            if (!even_)
                real_lanes_ = std::make_unique<const real_lane_dft<T>>(N_);
            else if (M_ >= 2 && N_ * kCacheLine <= cpu_cache().l2 && !line_fills_lanes<T>(M_))
                lanes_ = std::make_unique<const lane_dft<T>>(M_);
        });
        return even_ ? lanes_ && lanes_->supported() : real_lanes_->supported();
    }

    std::size_t N_;
    bool even_;
    std::size_t M_, Nh_;
    admiral::effort eff_;
    // One circle for the whole real plan: the recombine row builds it at den N first, the
    // half-length c2c states (and the lazy inverse twin) read den N/2 from the same tables.
    mutable portable_trig::turns_memo memo_;
    // One block per real plan: the recombine row up front, the memo's two-level circle
    // behind it. The half-length c2c state keeps its own single arena block.
    mutable dif_arena block_;
    static dif_arena make_plan_block(std::size_t N, bool even, portable_trig::turns_memo* memo);
    // The recombine row keeps a mirror pad for the full-width tail step of the recombine
    // (real_recombine.hpp): it reads a maximum of W - 1 twiddle values above k = M / 2.
    // The pad count is the smaller of W - 1 (tier width) and N / 4 (transform length), so
    // each pad value mirrors a value in the row.
    static std::size_t recombine_tw_pad(std::size_t quarter) {
        return (W - 1 < quarter) ? W - 1 : quarter;
    }
    // Carve the recombine row from block_ and fill it at den N, before a twin reads the memo.
    static dif_buf<std::complex<T>> fill_recombine_tw(std::size_t N, bool even,
                                                      dif_arena& block,
                                                      portable_trig::turns_memo* memo);
    // k = 0 .. M / 2 plus the mirror pad. See mirror_tw.
    mutable dif_buf<std::complex<T>> tw_;
    mutable std::atomic<bool> tables_ready_{false};
    std::complex<T> tw_at(std::size_t k) const {
        return 2 * k <= M_ ? tw_[k] : mirror_tw(tw_[M_ - k]);
    }
    mutable twin_slot fwd_, inv_;
    mutable std::mutex build_mtx_;
    mutable std::once_flag lanes_once_;
    mutable std::atomic<bool> line_ready_{false};
    mutable std::unique_ptr<const lane_dft<T>> lanes_;           // of N / 2, for an even N
    mutable std::unique_ptr<const real_lane_dft<T>> real_lanes_; // of an odd N
    mutable std::unique_ptr<const real_line_dft<T>> line_;       // of one row of an odd N
    r2c_small_fn<T> small_fwd_;
    c2r_small_fn<T> small_inv_;
};

template<typename T>
real_adm_plan<T>::real_adm_plan(std::size_t N, admiral::effort eff)
    : N_(N), even_(N % 2 == 0), M_(even_ ? N / 2 : N),
      Nh_(N / 2 + 1),
      eff_(eff),
      memo_(),
      small_fwd_(pick_small<r2c_small_pick<T>>(N)),
      small_inv_(pick_small<c2r_small_pick<T>>(N)) {
}

// One block per real plan: the recombine row up front, the memo's two-level circle tables
// behind it. Sizes come from the den-N circle the recombine row builds first (the half-length
// c2c state and the lazy inverse twin read den N/2 from the same build).
template<typename T>
dif_arena real_adm_plan<T>::make_plan_block(std::size_t N, bool even,
                                            portable_trig::turns_memo* memo) {
    dif_arena block;
    const std::size_t tw_bytes =
        even ? (N / 4 + 1 + recombine_tw_pad(N / 4)) * sizeof(std::complex<T>) : 0;
    const std::size_t memo_elems = portable_trig::turns_memo::table_elems(N);
    block.alloc(tw_bytes + memo_elems * sizeof(double) + 128);
    dif_buf<double> region = block.template carve<double>(memo_elems);
    memo->attach(region.data(), region.size());
    return block;
}

// One batched row replaces per-entry sincos calls. Entries carry the product rounding
// every dif twiddle row already carries (seed times block reseed); the recombine
// consumers multiply this table into the same data stream the dif tables feed.
// It runs before any c2c twin builds (build_tables_locked), so the twins' dif tables at
// den N/2 read the same two-level circle over den N instead of building their own: one
// table build per plan, one sincos batch total.
template<typename T>
dif_buf<std::complex<T>> real_adm_plan<T>::fill_recombine_tw(std::size_t N, bool even,
                                                             dif_arena& block,
                                                             portable_trig::turns_memo* memo) {
    if (!even) return {};
    const std::size_t quarter = N / 4;
    const std::size_t pad = recombine_tw_pad(quarter);
    dif_buf<std::complex<T>> tw = block.template carve<std::complex<T>>(quarter + 1 + pad);
    geom_twiddle_row_packed<T, true>(1, N, quarter + 1, tw.data(), memo);
    // The pad holds the row mirror tw[M - k] = -conj(tw[k]) for k above M / 2.
    for (std::size_t j = 1; j <= pad; ++j)
        tw[quarter + j] = mirror_tw(tw[N / 2 - quarter - j]);
    return tw;
}

template<typename T>
void real_adm_plan<T>::r2c(const T* in, std::complex<T>* out, std::size_t rows,
                           thread_pool* pool) const {
    const std::size_t done = r2c_tiles(in, N_, out, Nh_, rows, pool);
    in += done * N_;
    out += done * Nh_;
    if (even_)
        r2c_even_scalar(in, N_, out, Nh_, rows - done);
    else
        r2c_odd(in, N_, out, Nh_, rows - done, pool);
}

template<typename T>
void real_adm_plan<T>::c2r(const std::complex<T>* in, T* out, std::size_t rows, T fct,
                           thread_pool* pool) const {
    const std::size_t done = c2r_tiles(in, Nh_, out, N_, rows, fct, pool);
    in += done * Nh_;
    out += done * N_;
    if (even_)
        c2r_even_scalar(in, Nh_, out, N_, rows - done, fct);
    else
        c2r_odd(in, Nh_, out, N_, rows - done, fct, pool);
}

template<typename T>
class nd_real_plan {
    friend struct route_census_access; // test/transforms/test_route_census.cpp reads the pool
public:
    explicit nd_real_plan(span<const std::size_t> shape, std::size_t nthreads = 1,
                          admiral::effort eff = admiral::effort::estimate, bool pin = false);

    [[nodiscard]] std::size_t cplx_size() const noexcept { return m.total_c; }
    [[nodiscard]] std::size_t real_size() const noexcept { return m.rows * m.inner_len; }

    void forward(const T* in, std::complex<T>* out, T fct = T(1)) const;

    void inverse(std::complex<T>* spec, T* out, T fct = T(1)) const;

    // howmany transforms at distances idist and odist, each with the bits of forward or
    // inverse. Rank 1 without a pool runs the row loop of real_adm_plan::r2c_batch at fct 1
    // forward and of c2r_batch at any fct inverse.
    void forward_many(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                      std::size_t howmany, T fct = T(1)) const;
    void inverse_many(std::complex<T>* spec, std::size_t idist, T* out, std::size_t odist,
                      std::size_t howmany, T fct = T(1)) const;

private:
    // The rank >= 2 or threaded paths, out of line so that the rank-1 path keeps a small frame.
    ADM_NOINLINE void forward_rows(const T* in, std::complex<T>* out) const {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        m.rp->r2c(in, out, m.rows, m.pool.get());
        run_outer(out, m.fwd_axes, true, m.pool.get());
    }
    ADM_NOINLINE void inverse_rows(std::complex<T>* spec, T* out, T fct) const {
        run_outer(spec, m.inv_axes, false, m.pool.get());
        // The outer axes apply 1 / rows, so the rows take fct * rows. An exact
        // 1 / real_size() keeps the bits of the per-axis defaults.
        const T row_fct = fct == inv_extent<T>(real_size()) ? inv_extent<T>(m.inner_len)
                                                            : fct * static_cast<T>(m.rows);
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        m.rp->c2r(spec, out, m.rows, row_fct, m.pool.get());
    }

    void run_outer(std::complex<T>* data, const std::vector<nd_axis_state<T>>& axes,
                   bool is_forward, thread_pool* pool) const {
        const std::size_t nouter = axes.size();
        std::size_t inner = m.Nh;
        for (std::size_t di = 0; di < nouter; ++di) {
            const std::size_t d = nouter - 1 - di;
            nd_apply_axis<T>(data, m.total_c, m.shape[d], inner, false, is_forward, axes[d],
                             default_transform_fct<T>(is_forward, m.shape[d]), pool);
            inner *= m.shape[d];
        }
    }

    struct M {
        std::vector<std::size_t> shape;
        std::size_t inner_len = 0;
        std::size_t Nh = 0;
        std::size_t rows = 0;
        std::size_t total_c = 0;
        // Engaged for the whole lifetime: the ctor emplaces it or throws. Each `rp->` below
        // carries a NOLINT, because a per-function analysis cannot see across a constructor.
        std::optional<real_adm_plan<T>> rp;
        std::vector<nd_axis_state<T>> fwd_axes, inv_axes;
        std::unique_ptr<thread_pool> pool;
        bool fast1d = false; // rank 1 and no pool
    } m;
};

template<typename T>
nd_real_plan<T>::nd_real_plan(span<const std::size_t> shape, std::size_t nthreads,
                              admiral::effort eff, bool pin) {
    m.shape.assign(shape.begin(), shape.end());
    const std::size_t n = m.shape.size();
    if (n == 0 || !extent_product(m.shape)) ADM_UNLIKELY
        throw size_error("Plan size must be greater than 0");
    m.inner_len = m.shape.back();
    m.Nh = m.inner_len / 2 + 1;
    m.rp.emplace(m.inner_len, eff);
    m.rows = 1;
    for (std::size_t d = 0; d + 1 < n; ++d) m.rows *= m.shape[d];
    m.total_c = m.rows * m.Nh;
    const bool cold = nthreads == 0 && eff == admiral::effort::fast;
    if (nthreads == 0) {
        if (n >= 2 && m.rows >= 2 && m.total_c >= kThreadMinElems) {
            batch_work<T> w;
            w.add(double(m.rows), m.Nh);
            for (std::size_t d = 0; d + 1 < n; ++d)
                if (m.shape[d] > 1)
                    w.add(double(m.total_c / m.shape[d]), m.shape[d]);
            nthreads = batch_thread_width(
                m.total_c, w, n,
                eff == admiral::effort::fast ? sat_elems(m.total_c, sizeof(std::complex<T>)) : 0);
        } else {
            nthreads = 1;
        }
    }
    if (nthreads > 1)
        m.pool = std::make_unique<thread_pool>(nthreads, pin, cold);
    const std::size_t nouter = n - 1;
    m.fwd_axes.resize(nouter);
    m.inv_axes.resize(nouter);
    std::size_t inner = m.Nh;
    for (std::size_t di = 0; di < nouter; ++di) {
        const std::size_t d = nouter - 1 - di;
        portable_trig::turns_memo memo;
        m.fwd_axes[d] = make_nd_axis_state<T>(m.shape[d], inner, true, false, 1,
                                              pool_size(m.pool.get()), eff, pin, &memo);
        m.inv_axes[d] = make_nd_axis_state<T>(m.shape[d], inner, false, false, 1,
                                              pool_size(m.pool.get()), eff, pin, &memo);
        // run_outer always calls nd_apply_axis with total=m.total_c (no plane-fusion here),
        // so plan_nruns is plan-invariant the same way nd_runtime_plan's is.
        const std::size_t nruns = m.total_c / (m.shape[d] * inner);
        m.fwd_axes[d].plan_nruns = nruns;
        m.inv_axes[d].plan_nruns = nruns;
        inner *= m.shape[d];
    }
    m.fast1d = n == 1 && !m.pool;
}

template<typename T>
void nd_real_plan<T>::forward(const T* in, std::complex<T>* out, T fct) const {
    if (m.fast1d) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        m.rp->r2c_row(in, out);
    } else {
        forward_rows(in, out);
    }
    if (fct != T(1))
        for (std::size_t i = 0; i < m.total_c; ++i)
            out[i] *= fct;
}

template<typename T>
void nd_real_plan<T>::inverse(std::complex<T>* spec, T* out, T fct) const {
    if (m.fast1d) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        m.rp->c2r_row(spec, out, fct);
    } else {
        inverse_rows(spec, out, fct);
    }
}

template<typename T>
void nd_real_plan<T>::forward_many(const T* in, std::size_t idist, std::complex<T>* out,
                                   std::size_t odist, std::size_t howmany, T fct) const {
    if (m.fast1d && fct == T(1)) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        const real_adm_plan<T>& rp = *m.rp;
        rp.r2c_batch(in, idist, out, odist, howmany);
        return;
    }
    for (std::size_t t = 0; t < howmany; ++t) forward(in + t * idist, out + t * odist, fct);
}

template<typename T>
void nd_real_plan<T>::inverse_many(std::complex<T>* spec, std::size_t idist, T* out,
                                   std::size_t odist, std::size_t howmany, T fct) const {
    if (m.fast1d) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        const real_adm_plan<T>& rp = *m.rp;
        rp.c2r_batch(spec, idist, out, odist, howmany, fct);
        return;
    }
    for (std::size_t t = 0; t < howmany; ++t) inverse(spec + t * idist, out + t * odist, fct);
}

extern template class real_adm_plan<float>;
extern template class real_adm_plan<double>;
extern template class nd_real_plan<float>;
extern template class nd_real_plan<double>;

}

#include "undef_macros.hpp"
