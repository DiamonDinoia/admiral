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

namespace admiral {
namespace detail {

template<typename T>
class real_adm_plan {
public:
    explicit real_adm_plan(std::size_t N, admiral::effort eff = admiral::effort::estimate);

    void r2c(const T* in, std::complex<T>* out, std::size_t rows, thread_pool* pool = nullptr) const;

    void c2r(const std::complex<T>* in, T* out, std::size_t rows, thread_pool* pool = nullptr) const;

    // One row and no pool: the rank-1 serial path, without the row loop and the tile test.
    void r2c_row(const T* in, std::complex<T>* out) const {
        if (small_fwd_) small_fwd_(in, out);
        else if (even_) r2c_even_scalar(in, N_, out, Nh_, 1);
        else       r2c_odd(in, N_, out, Nh_, 1, nullptr);
    }
    void c2r_row(const std::complex<T>* in, T* out) const {
        if (small_inv_) c2r_small_scaled(small_inv_, in, out, N_, T(1));
        else if (even_) c2r_even_scalar(in, Nh_, out, N_, 1);
        else       c2r_odd(in, Nh_, out, N_, 1, nullptr);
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
                  std::size_t rows) const {
        if (small_inv_) {
            for (std::size_t r = 0; r < rows; ++r)
                c2r_small_scaled(small_inv_, in + r * idist, out + r * odist, N_, T(1));
        } else if (even_) {
            c2r_even_scalar(in, idist, out, odist, rows);
        } else {
            c2r_odd(in, idist, out, odist, rows, nullptr);
        }
    }

    // The rows of a batch plan (plan_r2c with howmany): whole W-row tiles where
    // tiles_fill_lanes(), the route of r2c_many for the rest. The plan fixes the row count,
    // so the bits of a row depend only on the plan and the row index.
    void r2c_batch(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                   std::size_t rows) const {
        const std::size_t done = even_ ? r2c_tiles(in, idist, out, odist, rows, nullptr) : 0;
        r2c_many(in + done * idist, idist, out + done * odist, odist, rows - done);
    }
    void c2r_batch(const std::complex<T>* in, std::size_t idist, T* out, std::size_t odist,
                   std::size_t rows) const {
        const std::size_t done = even_ ? c2r_tiles(in, idist, out, odist, rows, nullptr) : 0;
        c2r_many(in + done * idist, idist, out + done * odist, odist, rows - done);
    }

private:
    using V = xsimd::batch<T>;
    static constexpr std::size_t W = V::size;

    static bool multipass_supported(const admiral::detail::dif_factor_plan& fp) {
        if (fp.count == 0) return false;
        for (std::size_t p = 0; p < fp.count; ++p)
            if (!in_seq(admiral::detail::dif_radix_set{}, fp.radices[p])) return false;
        return true;
    }

    // A tile runs W rows in the W lanes of each vector, so its passes fill every lane at any M.
    // The one-row route fills a vector from the power-of-two part of M. Tiles pay a transpose
    // at both ends, so they run only where that part is below W.
    // shortcut: the rule does not see how fast the one-row route runs a given M; where that
    // route runs near the tile rate, the tile loses. A per-M row cost would replace the rule.
    bool tiles_fill_lanes() const {
        return (M_ & (~M_ + 1)) < W;
    }

    // Whole W-row tiles at row distances idist and odist; returns the rows done.
    std::size_t r2c_tiles(const T* in, std::size_t idist, std::complex<T>* out,
                          std::size_t odist, std::size_t rows, thread_pool* pool) const {
        if (!(rows >= W && tiles_fill_lanes() && tiles_batched())) return 0;
        lazy_tables();
        const std::size_t ntiles = rows / W;
        run_tiles(pool, ntiles, rows * N_, [&](std::size_t t, V* sc) {
            r2c_even_tile(in + t * W * idist, idist, out + t * W * odist, odist, sc);
        });
        return ntiles * W;
    }

    std::size_t c2r_tiles(const std::complex<T>* in, std::size_t idist, T* out,
                          std::size_t odist, std::size_t rows, thread_pool* pool) const {
        if (!(rows >= W && tiles_fill_lanes() && tiles_batched())) return 0;
        lazy_tables();
        const std::size_t ntiles = rows / W;
        run_tiles(pool, ntiles, rows * N_, [&](std::size_t t, V* sc) {
            c2r_even_tile(in + t * W * idist, idist, out + t * W * odist, odist, sc);
        });
        return ntiles * W;
    }

    void r2c_even(const T* in, std::complex<T>* out, std::size_t rows, thread_pool* pool) const {
        const std::size_t done = r2c_tiles(in, N_, out, Nh_, rows, pool);
        r2c_even_scalar(in + done * N_, N_, out + done * Nh_, Nh_, rows - done);
    }

    void c2r_even(const std::complex<T>* in, T* out, std::size_t rows, thread_pool* pool) const {
        const std::size_t done = c2r_tiles(in, Nh_, out, N_, rows, pool);
        c2r_even_scalar(in + done * Nh_, Nh_, out + done * N_, N_, rows - done);
    }

#if ADM_CXX20
    template<typename Body>
        requires std::invocable<Body&, std::size_t, V*>
#else
    template<typename Body,
             std::enable_if_t<std::is_invocable_v<Body&, std::size_t, V*>, int> = 0>
#endif
    void run_tiles(thread_pool* pool, std::size_t ntiles, std::size_t total_elems, Body&& body) const {
        const bool par = pool && ntiles >= 2 * pool->size() && total_elems >= kThreadMinElems;
        if (par) {
            pool->parallel_for(ntiles, [&](std::size_t b, std::size_t e, std::size_t) {
                auto sc = detail::make_unique_for_overwrite<V[]>(4 * M_);
                for (std::size_t t = b; t < e; ++t) body(t, sc.get());
            });
        } else {
            auto sc = detail::make_unique_for_overwrite<V[]>(4 * M_);
            for (std::size_t t = 0; t < ntiles; ++t) body(t, sc.get());
        }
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
                       V* scratch) const {
        const std::size_t M = M_, half = N_ / 2;
        V* cur_re = scratch;         V* cur_im = scratch + M;
        V* nxt_re = scratch + 2 * M; V* nxt_im = scratch + 3 * M;

        constexpr std::size_t H = W / 2;
        std::size_t j = 0;
        for (; j + H <= M; j += H) {
            V t[W];
            poet::static_for<0, W>([&](auto l) { t[l] = V::load_unaligned(in + l * idist + 2 * j); });
            xsimd::transpose(t, t + W);
            poet::static_for<0, H>([&](auto m) { cur_re[j + m] = t[2 * m]; cur_im[j + m] = t[2 * m + 1]; });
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
        const auto G = tile_dft<true>(cur_re, cur_im, nxt_re, nxt_im);
        const V* Gre = G.first;
        const V* Gim = G.second;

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
                       V* scratch) const {
        const std::size_t M = M_;
        V* cur_re = scratch;         V* cur_im = scratch + M;
        V* nxt_re = scratch + 2 * M; V* nxt_im = scratch + 3 * M;

        // The recombine applies the 1 / M of the c2c, so the c2c values stay near the output
        // magnitude (c2r_even_recombine does the same).
        const V hv(T(0.5) * inv_extent<T>(M));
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
        const auto G = tile_dft<false>(cur_re, cur_im, nxt_re, nxt_im);
        const V* Gre = G.first;
        const V* Gim = G.second;

        std::size_t j = 0;
        for (; j + H <= M; j += H) {
            V t[W];
            poet::static_for<0, H>([&](auto m) { t[2 * m] = Gre[j + m]; t[2 * m + 1] = Gim[j + m]; });
            xsimd::transpose(t, t + W);
            poet::static_for<0, W>([&](auto l) { t[l].store_unaligned(out + l * odist + 2 * j); });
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
                         std::size_t rows) const {
        // Whole tiles can take every row: the twin builds only for a row that runs it.
        if (rows == 0) return;
        const plan_impl<T>& inv = lazy_inv();
        const std::size_t M = M_;
        for (std::size_t r = 0; r < rows; ++r) {
            // The output row already holds M complex values in place: the recombine writes
            // them there and the inverse runs in place, so no pack loop is needed.
            std::complex<T>* Z = reinterpret_cast<std::complex<T>*>(out + r * odist);
            c2r_even_recombine(in + r * idist, tw_.data(), Z, M);
            inv.execute(span<std::complex<T>>(Z, M), exec_options<T>{T(1)});
        }
    }

    void r2c_odd(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                 std::size_t rows, thread_pool* pool) const {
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
                 std::size_t rows, thread_pool* pool) const {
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
                inv.execute(span<std::complex<T>>(c, N_));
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

    // One lazy c2c twin: the acquire load is the hot path, the factory runs under the
    // build mutex only while the slot is unset. One mutex covers both twins: each build
    // writes the turns_memo caches the other build reads, so the builds serialize. A
    // build that throws leaves the slot unset, and the next call retries it.
    // The twin lives on the heap, as lazy_slot's state does: two inline twins made the real
    // plan larger than glibc's tcache limit (1032 bytes), a slow malloc on each numpy call.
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

    // The recombine row and the memo circle build on first use, before any twin, as the
    // constructor built them: a codelet row (N <= 17) reads neither. A twin that is ready
    // implies the tables are ready, so the twin paths need no second test.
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
    // one plan object per numpy call executes one direction, so an eager twin was half
    // the small-N plan cost. Same tables, same values: build order does not change the bits.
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

    // A catalog half length up to the col cap runs fixed codelets across the lanes, with its
    // twiddles in the code; any other runs the multipass tables.
    bool tile_codelet() const { return M_ <= kFourStepLeafMax && is_codelet_catalog(M_); }

    // The c2c of M on the tile planes. The inverse is the forward DFT on swapped planes.
    template<bool Forward>
    std::pair<const V*, const V*> tile_dft(V* cur_re, V* cur_im, V* nxt_re, V* nxt_im) const {
        if (!tile_codelet())
            return vp::multipass_run<T, Forward, V>(tab_, cur_re, cur_im, nxt_re, nxt_im);
        if (Forward) tile_codelet_dispatch<T>(cur_re, cur_im, nxt_re, nxt_im, M_);
        else         tile_codelet_dispatch<T>(cur_im, cur_re, nxt_im, nxt_re, M_);
        return {nxt_re, nxt_im};
    }

    // The batched tile tables matter only when a call brings at least W rows; a per-call
    // numpy rfft brings one. The supported check and the table build move behind the first
    // tile-capable call. The tables fill the same values whenever they run.
    bool tiles_batched() const {
        std::call_once(tab_once_, [this] {
            if (M_ < 2) return;
            if (tile_codelet()) { batched_ = true; return; }
            const auto fp = admiral::detail::build_dif_factor_plan<T>(M_);
            batched_ = multipass_supported(fp);
            if (batched_) tab_.build(M_, fp);
        });
        return batched_;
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
    mutable bool batched_ = false;
    mutable std::once_flag tab_once_;
    mutable vp::multipass_tables<T> tab_;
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

// The row-batched entries for bindings (admiral_r2c_rows_f32/f64 and
// admiral_c2r_rows_f32/f64) live in src/inst_real_f.cpp and src/inst_real_d.cpp.
// A binding that cannot include this header declares the entries itself and links
// them from the library.

template<typename T>
void real_adm_plan<T>::r2c(const T* in, std::complex<T>* out, std::size_t rows,
                           thread_pool* pool) const {
    if (even_) r2c_even(in, out, rows, pool);
    else       r2c_odd(in, N_, out, Nh_, rows, pool);
}

template<typename T>
void real_adm_plan<T>::c2r(const std::complex<T>* in, T* out, std::size_t rows,
                           thread_pool* pool) const {
    if (even_) c2r_even(in, out, rows, pool);
    else       c2r_odd(in, Nh_, out, N_, rows, pool);
}

template<typename T>
class nd_real_plan {
public:
    explicit nd_real_plan(span<const std::size_t> shape, std::size_t nthreads = 1,
                          admiral::effort eff = admiral::effort::estimate, bool pin = false,
                          unsigned debug = 0);

    [[nodiscard]] std::size_t cplx_size() const noexcept { return m.total_c; }
    [[nodiscard]] std::size_t real_size() const noexcept { return m.rows * m.inner_len; }

    // gcc 14 copies a by-value std::optional<double> through the stack in plan_r2c::forward.
    // A std::optional<T> not larger than a pointer stays by value, which is faster for float.
    using scale_arg = std::conditional_t<sizeof(std::optional<T>) <= sizeof(void*),
                                         std::optional<T>, const std::optional<T>&>;
    void forward(const T* in, std::complex<T>* out, scale_arg fct = std::nullopt) const;

    void inverse(std::complex<T>* spec, T* out, scale_arg fct = std::nullopt) const;

    // howmany transforms at distances idist and odist, each with the bits of forward or
    // inverse. Rank 1 without a pool or a scale runs one row loop in the engine. A batch plan
    // (batch true) runs that loop as real_adm_plan::r2c_batch and c2r_batch.
    void forward_many(const T* in, std::size_t idist, std::complex<T>* out, std::size_t odist,
                      std::size_t howmany, scale_arg fct = std::nullopt,
                      bool batch = false) const;
    void inverse_many(std::complex<T>* spec, std::size_t idist, T* out, std::size_t odist,
                      std::size_t howmany, scale_arg fct = std::nullopt,
                      bool batch = false) const;

private:
    // The rank >= 2 or threaded paths, out of line so that the rank-1 path keeps a small frame.
    ADM_NOINLINE void forward_rows(const T* in, std::complex<T>* out) const {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        m.rp->r2c(in, out, m.rows, m.pool.get());
        run_outer(out, m.fwd_axes, true, m.pool.get());
    }
    ADM_NOINLINE void inverse_rows(std::complex<T>* spec, T* out) const {
        run_outer(spec, m.inv_axes, false, m.pool.get());
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        m.rp->c2r(spec, out, m.rows, m.pool.get());
    }

    void run_outer(std::complex<T>* data, const std::vector<nd_axis_state<T>>& axes,
                   bool is_forward, thread_pool* pool) const {
        const std::size_t nouter = axes.size();
        std::size_t inner = m.Nh;
        for (std::size_t di = 0; di < nouter; ++di) {
            const std::size_t d = nouter - 1 - di;
            nd_apply_axis<T>(data, m.total_c, m.shape[d], inner,
                             false, is_forward, axes[d], std::nullopt, pool);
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
        bool fast1d = false;  // rank 1 and no pool
        // The per-call entry decision (fast1d and no debug trace wanted), fixed at build.
        bool fast_run = false;
        unsigned debug = 0;
    } m;

    ADM_NOINLINE ADM_COLD void trace(unsigned level, const char* how,
                                     const std::vector<nd_axis_state<T>>& axes) const {
        dbg_print("r2c rank=", m.shape.size(), " ", how, " real=", real_size(), " cplx=",
                  cplx_size(), m.pool ? " threaded" : " serial");
        if (level < dbg_shape) return;
        dbg_print_seq("  shape", m.shape);
        for (std::size_t d = 0; d + 1 < m.shape.size(); ++d) {
            const nd_axis_state<T>& ax = axes[d];
            dbg_print("  axis ", d, " len=", m.shape[d], " ",
                      ax.plan ? ax.plan->route_name() : "col_dif");
        }
    }
};

template<typename T>
nd_real_plan<T>::nd_real_plan(span<const std::size_t> shape, std::size_t nthreads,
                              admiral::effort eff, bool pin, unsigned debug) {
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
    const std::size_t nouter = n - 1;
    m.fwd_axes.resize(nouter);
    m.inv_axes.resize(nouter);
    std::size_t inner = m.Nh;
    for (std::size_t di = 0; di < nouter; ++di) {
        const std::size_t d = nouter - 1 - di;
        portable_trig::turns_memo memo;
        m.fwd_axes[d] = make_nd_axis_state<T>(m.shape[d], inner, true,
                                              false, 1, eff, pin, &memo);
        m.inv_axes[d] = make_nd_axis_state<T>(m.shape[d], inner, false,
                                              false, 1, eff, pin, &memo);
        // run_outer always calls nd_apply_axis with total=m.total_c (no plane-fusion here),
        // so plan_nruns is plan-invariant the same way nd_runtime_plan's is.
        const std::size_t nruns = m.total_c / (m.shape[d] * inner);
        m.fwd_axes[d].plan_nruns = nruns;
        m.inv_axes[d].plan_nruns = nruns;
        inner *= m.shape[d];
    }
    const bool cold = nthreads == 0 && eff == admiral::effort::fast;
    if (nthreads == 0) {
        if (n >= 2 && m.rows >= 2 && m.total_c >= kThreadMinElems) {
            std::size_t dispatches = 1;
            double work_cyc = double(m.rows) * line_work_cyc<T>(m.Nh);
            for (std::size_t d = 0; d + 1 < n; ++d) {
                if (m.shape[d] <= 1) continue;
                ++dispatches;
                work_cyc += double(m.total_c / m.shape[d]) * line_work_cyc<T>(m.shape[d]);
            }
            nthreads = resolve_nthreads(
                0, m.total_c, dispatches, work_cyc, n >= 3 ? 2 : 1,
                eff == admiral::effort::fast ? sat_elems(m.total_c, sizeof(std::complex<T>)) : 0);
        } else {
            nthreads = 1;
        }
    }
    if (nthreads > 1) m.pool = std::make_unique<thread_pool>(nthreads, pin, cold);
    m.fast1d = n == 1 && !m.pool;
    m.debug = debug;
    m.fast_run = m.fast1d && debug == 0;
}

template<typename T>
void nd_real_plan<T>::forward(const T* in, std::complex<T>* out, scale_arg fct) const {
    if (m.fast_run) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        m.rp->r2c_row(in, out);
    } else {
        if (m.debug >= dbg_route) ADM_UNLIKELY trace(m.debug, "fwd", m.fwd_axes);
        forward_rows(in, out);
    }
    if (fct && *fct != T(1))
        for (std::size_t i = 0; i < m.total_c; ++i) out[i] *= *fct;
}

template<typename T>
void nd_real_plan<T>::inverse(std::complex<T>* spec, T* out, scale_arg fct) const {
    if (m.fast_run) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        m.rp->c2r_row(spec, out);
    } else {
        if (m.debug >= dbg_route) ADM_UNLIKELY trace(m.debug, "inv", m.inv_axes);
        inverse_rows(spec, out);
    }
    if (fct) {
        const std::size_t Nr = real_size();
        const T def = inv_extent<T>(Nr);
        if (*fct != def) {
            const T s = *fct * static_cast<T>(Nr);
            for (std::size_t i = 0; i < Nr; ++i) out[i] *= s;
        }
    }
}

template<typename T>
void nd_real_plan<T>::forward_many(const T* in, std::size_t idist, std::complex<T>* out,
                                   std::size_t odist, std::size_t howmany, scale_arg fct,
                                   bool batch) const {
    if (m.fast_run && !(fct && *fct != T(1))) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        const real_adm_plan<T>& rp = *m.rp;
        if (batch) rp.r2c_batch(in, idist, out, odist, howmany);
        else       rp.r2c_many(in, idist, out, odist, howmany);
        return;
    }
    for (std::size_t t = 0; t < howmany; ++t) forward(in + t * idist, out + t * odist, fct);
}

template<typename T>
void nd_real_plan<T>::inverse_many(std::complex<T>* spec, std::size_t idist, T* out,
                                   std::size_t odist, std::size_t howmany, scale_arg fct,
                                   bool batch) const {
    if (m.fast_run && !(fct && *fct != inv_extent<T>(real_size()))) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        const real_adm_plan<T>& rp = *m.rp;
        if (batch) rp.c2r_batch(spec, idist, out, odist, howmany);
        else       rp.c2r_many(spec, idist, out, odist, howmany);
        return;
    }
    for (std::size_t t = 0; t < howmany; ++t) inverse(spec + t * idist, out + t * odist, fct);
}

extern template class real_adm_plan<float>;
extern template class real_adm_plan<double>;
extern template class nd_real_plan<float>;
extern template class nd_real_plan<double>;

}
}

#include "undef_macros.hpp"
