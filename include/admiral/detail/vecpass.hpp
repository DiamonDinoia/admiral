#pragma once

#include <admiral/detail/butterfly.hpp>
#include <admiral/detail/twiddles.hpp>
#include <admiral/detail/portable_trig.hpp>
#include <algorithm>
#include <complex>
#include <tuple>
#include <utility>
#include <vector>

#include "ct_math.hpp"
#include "simd_swizzle.hpp"
#include "twiddle_row.hpp"

#include "macros.hpp"

namespace admiral {
namespace detail {
// One forward DFT of N per lane on split planes, out of place (src/codelet_dispatch.cpp.in).
// N must be a catalog size of at most kColCodeletMax; any other N transforms nothing.
template<typename T>
void tile_codelet_dispatch(const xsimd::batch<T>* xre, const xsimd::batch<T>* xim,
                           xsimd::batch<T>* yre, xsimd::batch<T>* yim, std::size_t N);
}
}

namespace vp {

// Two pairs of re and im planes. Each plane has room for multipass_tables::extent() vectors.
template<typename V>
struct lane_planes {
    V *re, *im, *re2, *im2;

    lane_planes(V* re_, V* im_, V* re2_, V* im2_) : re(re_), im(im_), re2(re2_), im2(im2_) {}
    lane_planes(V* base, std::size_t stride)
        : lane_planes(base, base + stride, base + 2 * stride, base + 3 * stride) {}
    [[nodiscard]] lane_planes past(std::size_t n) const {
        return {re + n, im + n, re2 + n, im2 + n};
    }
};

// The inputs of a butterfly: input j at re[j * step] and im[j * step].
template<typename V>
struct strided_planes {
    const V *re, *im;
    std::size_t step;
};

struct pass_info {
    std::size_t ip;
    std::size_t l1;
    std::size_t ido;
    std::size_t tw_offset;
    std::size_t aux; // first entry of direct_cs, or index into raders
};

// Largest prime of the direct pass. derived: with m = p - 1, the direct DFT takes m^2 + 4m real
// operations, and a Rader pass 6m plus two DFTs of 5m log2(m).
inline constexpr std::size_t kDirectPrimeMax = 61;
// Calls f(rows, k) for blocks of 4 output pairs k.. of a direct pass with h pairs, and of 2 if at
// most 2 remain. The last block ends at h and can repeat a pair.
// derived: a pair has two sums, and two FMA units of latency 4 need 8 of them in flight.
template<typename F>
ADM_ALWAYS_INLINE void direct_blocks(std::size_t h, const F& f) {
    std::size_t k = 1;
    for (; k + 2 <= h; k += 4)
        f(admiral::detail::IC<4>{}, std::min(k, h - 3));
    if (k <= h)
        f(admiral::detail::IC<2>{}, h - 1);
}

// A pass radix without a compile-time butterfly.
[[nodiscard]] constexpr bool is_rough_prime(std::size_t p) {
    return p > 11 && admiral::detail::ct_is_prime(p);
}

// The chain of a lane DFT of M: the primes above 11 first, then the elected chain of the rest.
// Empty if a prime has no pass: above kDirectPrimeMax, p - 1 must have a chain of direct passes.
template<typename T>
[[nodiscard]] inline admiral::detail::dif_factor_plan lane_chain(std::size_t M, bool rader = true) {
    admiral::detail::dif_factor_plan fp;
    std::size_t rough = M;
    for (const std::size_t p : {2u, 3u, 5u, 7u, 11u})
        while (rough % p == 0)
            rough /= p;
    const std::size_t smooth = M / rough;
    for (std::size_t p = 13; rough > 1; p += 2) {
        if (p * p > rough)
            p = rough;
        for (; rough % p == 0; rough /= p) {
            if (p > kDirectPrimeMax && !(rader && lane_chain<T>(p - 1, false).count != 0))
                return {};
            fp.push(p);
        }
    }
    if (smooth == 1)
        return fp;
    const auto rest = admiral::detail::dif_elected_chain<T>(smooth);
    if (rest.count == 0)
        return {};
    for (std::size_t k = 0; k < rest.count; ++k) {
        if (!admiral::detail::in_seq(admiral::detail::dif_radix_set{}, rest[k]))
            return {};
        fp.push(rest[k]);
    }
    return fp;
}

template<typename T>
struct rader_tables;

template<typename T>
struct multipass_tables {
    std::vector<pass_info>       passes;
    std::vector<std::complex<T>> tw; // of each pass: w^(a j l1) for j = 1..ip-1, then a
    std::vector<T> direct_cs;
    std::vector<rader_tables<T>> raders;
    std::size_t                  M = 0;
    std::size_t conv = 0; // longest Rader convolution

    [[nodiscard]] std::size_t extent() const noexcept { return M + conv; }

    // plan: lane_chain<T>(M_). The twiddles come from a two-level circle of den M_ (turns_memo),
    // the plan-table class of portable_trig; a power-of-two den reads the precomputed circle
    // first. The memo is local, so the values depend only on M_.
    void build(std::size_t M_, const admiral::detail::dif_factor_plan& plan) {
        M = M_;
        admiral::detail::portable_trig::turns_memo memo;
        std::size_t l1 = 1;
        for (std::size_t p = 0; p < plan.count; ++p) {
            const std::size_t ip = plan[p];
            const std::size_t ido = M / (l1 * ip);
            pass_info pi{ip, l1, ido, tw.size(), 0};
            for (std::size_t a = 0; a < ido; ++a) {
                for (std::size_t j = 1; j < ip; ++j) {
                    const auto [sn, cs] =
                        admiral::detail::portable_trig::sincos_turns<true>(j * l1 * a, M, &memo);
                    tw.emplace_back(static_cast<T>(cs), static_cast<T>(sn));
                }
            }
            if (is_rough_prime(ip) && ip <= kDirectPrimeMax) {
                pi.aux = direct_cs.size();
                push_direct(ip);
            } else if (is_rough_prime(ip)) {
                pi.aux = raders.size();
                raders.emplace_back(ip);
                conv = std::max(conv, ip - 1);
            }

            passes.push_back(pi);
            l1 *= ip;
        }
    }

private:
    // For each block of pairs: cos(2 pi j k / p) for j = 1..h, then the sines.
    void push_direct(std::size_t p) {
        const std::size_t h = (p - 1) / 2;
        std::vector<std::complex<T>> w(p);
        admiral::detail::turns_fill(p, false, p, [](std::size_t j) { return j; }, w.data());
        direct_blocks(h, [&](auto rows, std::size_t k) {
            for (const bool sine : {false, true})
                for (std::size_t j = 1; j <= h; ++j)
                    for (std::size_t i = 0; i < rows; ++i) {
                        const std::complex<T> v = w[j * (k + i) % p];
                        direct_cs.push_back(sine ? v.imag() : v.real());
                    }
        });
    }
};

template<typename T, typename V>
std::pair<V*, V*> multipass_run(const multipass_tables<T>& tab, lane_planes<V> p);

// Rader, Proc. IEEE 56 (1968) 1107: a DFT of prime p as a cyclic convolution of length p - 1.
template<typename T>
struct rader_tables {
    std::vector<std::size_t> gpow; // g^q mod p
    std::vector<T> kr, ki;         // DFT of w^(g^-q) over p - 1
    multipass_tables<T> inner;

    explicit rader_tables(std::size_t p) : gpow(p - 1), kr(p - 1), ki(p - 1) {
        using V = xsimd::batch<T>;
        const std::size_t L = p - 1;
        inner.build(L, lane_chain<T>(L, false));
        admiral::detail::powmod_table(admiral::detail::ct_primitive_root(p), p, gpow.data(), L);
        std::vector<std::complex<T>> w(L);
        admiral::detail::turns_fill(
            p, true, L, [&](std::size_t q) { return gpow[(L - q) % L]; }, w.data());
        const auto sc = admiral::detail::make_unique_for_overwrite<V[]>(4 * L);
        for (std::size_t q = 0; q < L; ++q) {
            sc[q] = V(w[q].real() / static_cast<T>(L));
            sc[L + q] = V(w[q].imag() / static_cast<T>(L));
        }
        const auto [re, im] = multipass_run<T, V>(inner, lane_planes<V>(sc.get(), L));
        for (std::size_t q = 0; q < L; ++q) {
            kr[q] = re[q].get(0);
            ki[q] = im[q].get(0);
        }
    }
};

namespace detail {

// a[i] + sum of wa[j][i] * sa[j] over j < h, and the same for b.
template<std::size_t K, typename T, typename V>
ADM_ALWAYS_INLINE void direct_sums(std::size_t h, const T* wa, const V* sa, V* a, const T* wb,
                                   const V* sb, V* b) {
    for (std::size_t j = 0; j < h; ++j, wa += K, wb += K)
        poet::static_for<0, K>([&](auto i) {
            a[i] = admiral::detail::piece_fma(V(wa[i]), sa[j], a[i]);
            b[i] = admiral::detail::piece_fma(V(wb[i]), sb[j], b[i]);
        });
}

// The direct DFT of a prime p known at run time, on the sums and differences of the mirrored
// inputs. cs: multipass_tables::direct_cs of p.
template<typename T, typename V, typename Out>
ADM_ALWAYS_INLINE void direct_butterfly(std::size_t p, const T* cs, const strided_planes<V>& x,
                                        const Out& out) {
    constexpr std::size_t H = kDirectPrimeMax / 2;
    const std::size_t h = (p - 1) / 2;
    V sr[H], si[H], dr[H], di[H];
    const V xr = x.re[0], xi = x.im[0];
    V r0 = xr, i0 = xi;
    for (std::size_t j = 0; j < h; ++j) {
        const std::size_t u = x.step * (j + 1), v = x.step * (p - 1 - j);
        const V ur = x.re[u], ui = x.im[u], vr = x.re[v], vi = x.im[v];
        sr[j] = ur + vr;
        dr[j] = ur - vr;
        si[j] = ui + vi;
        di[j] = ui - vi;
        r0 += sr[j];
        i0 += si[j];
    }
    out(0, r0, i0);
    direct_blocks(h, [&](auto rows, std::size_t k) {
        constexpr std::size_t K = rows;
        V ar[K], ai[K], br[K], bi[K];
        for (std::size_t i = 0; i < K; ++i) {
            ar[i] = xr;
            ai[i] = xi;
            br[i] = bi[i] = V(T(0));
        }
        direct_sums<K>(h, cs, sr, ar, cs, si, ai);
        direct_sums<K>(h, cs + h * K, dr, br, cs + h * K, di, bi);
        cs += 2 * h * K;
        for (std::size_t i = 0; i < K; ++i) {
            out(k + i, ar[i] + bi[i], ai[i] - br[i]);
            out(p - k - i, ar[i] - bi[i], ai[i] + br[i]);
        }
    });
}

template<typename T, typename V, typename Out>
ADM_ALWAYS_INLINE void rader_butterfly(const rader_tables<T>& rt, const lane_planes<V>& c,
                                       const strided_planes<V>& x, const Out& out) {
    const std::size_t L = rt.gpow.size();
    const V xr = x.re[0], xi = x.im[0];
    for (std::size_t q = 0; q < L; ++q) {
        c.re[q] = x.re[x.step * rt.gpow[q]];
        c.im[q] = x.im[x.step * rt.gpow[q]];
    }
    const auto [fr, fi] = multipass_run<T, V>(rt.inner, c);
    out(0, xr + fr[0], xi + fi[0]);
    for (std::size_t q = 0; q < L; ++q) {
        const V r = fr[q], i = fi[q], kr(rt.kr[q]), ki(rt.ki[q]);
        fr[q] = admiral::detail::piece_fnma(ki, i, kr * r);
        fi[q] = admiral::detail::piece_fma(kr, i, ki * r);
    }
    // x[0] in the zero bin adds x[0] to each output.
    fr[0] += xr;
    fi[0] += xi;
    // The inverse DFT is the forward one on swapped planes.
    const bool first = fr == c.re;
    const auto [gi, gr] =
        multipass_run<T, V>(rt.inner, {fi, fr, first ? c.re2 : c.re, first ? c.im2 : c.im});
    for (std::size_t q = 0; q < L; ++q)
        out(rt.gpow[q == 0 ? 0 : L - q], gr[q], gi[q]);
}

// Calls f with the butterfly of the pass pi. A butterfly reads all its inputs, then calls
// out(k, re, im) for each output k.
template<typename T, typename V, typename F>
void with_butterfly(const multipass_tables<T>& tab, const pass_info& pi, const lane_planes<V>& conv,
                    const F& f) {
    if (is_rough_prime(pi.ip) && pi.ip <= kDirectPrimeMax) {
        f([p = pi.ip, cs = tab.direct_cs.data() + pi.aux](const strided_planes<V>& x,
                                                          const auto& out) {
            direct_butterfly<T, V>(p, cs, x, out);
        });
    } else if (is_rough_prime(pi.ip)) {
        f([&](const strided_planes<V>& x, const auto& out) {
            rader_butterfly<T, V>(tab.raders[pi.aux], conv, x, out);
        });
    } else {
        poet::dispatch(
            [&](const auto ip) {
                constexpr std::size_t IP = ip;
                f([](const strided_planes<V>& x, const auto& out) {
                    V tr[IP], ti[IP];
                    poet::static_for<0, IP>([&](auto j) {
                        tr[j] = x.re[x.step * j];
                        ti[j] = x.im[x.step * j];
                    });
                    admiral::detail::dif_butterfly<T, IP, V>(tr, ti, out);
                });
            },
            poet::dispatch_param<admiral::detail::dif_radix_set>{pi.ip});
    }
}

} // namespace detail

// The forward DFT of tab.M in each lane, from the planes re and im. Returns the pair of planes that
// holds the result. The inverse is the same call with the planes of re and im swapped.
template<typename T, typename V>
std::pair<V*, V*> multipass_run(const multipass_tables<T>& tab, lane_planes<V> p) {
    for (const pass_info& pi : tab.passes) {
        // A butterfly of the first pass writes where it reads.
        const lane_planes<V> q = pi.l1 == 1 ? lane_planes<V>(p.re, p.im, p.re, p.im) : p;
        detail::with_butterfly<T, V>(tab, pi, p.past(tab.M), [&](const auto& butterfly) {
            const std::size_t ip = pi.ip, ido = pi.ido, os = pi.ido * pi.l1;
            for (std::size_t b = 0; b < pi.l1; ++b) {
                const T* w = reinterpret_cast<const T*>(tab.tw.data() + pi.tw_offset);
                for (std::size_t a = 0; a < ido; ++a, w += 2 * (ip - 1)) {
                    const std::size_t i0 = ido * ip * b + a, o0 = ido * b + a;
                    const strided_planes<V> x{q.re + i0, q.im + i0, ido};
                    V* const yr = q.re2 + o0;
                    V* const yi = q.im2 + o0;
                    if (a == 0) {
                        butterfly(x, [&](std::size_t k, V r, V i) {
                            yr[os * k] = r;
                            yi[os * k] = i;
                        });
                        continue;
                    }
                    butterfly(x, [&](std::size_t k, V r, V i) {
                        if (k == 0) {
                            yr[0] = r;
                            yi[0] = i;
                            return;
                        }
                        const V wr(w[2 * k - 2]), wi(w[2 * k - 1]);
                        yr[os * k] = admiral::detail::piece_fnma(wi, i, wr * r);
                        yi[os * k] = admiral::detail::piece_fma(wr, i, wi * r);
                    });
                }
            }
        });
        if (pi.l1 != 1)
            p = {p.re2, p.im2, p.re, p.im};
    }
    return {p.re, p.im};
}

} // namespace vp

namespace admiral {
namespace detail {

// A DFT of n in each lane of a vector: a codelet for a short catalog length, else a chain.
template<typename T>
class lane_dft {
    using V = xsimd::batch<T>;
    std::size_t n_;
    bool codelet_;
    vp::multipass_tables<T> tab_;

public:
    explicit lane_dft(std::size_t n)
        : n_(n), codelet_(n > 1 && n <= kColCodeletMax && is_codelet_catalog(n)) {
        if (codelet_)
            return;
        const dif_factor_plan chain = vp::lane_chain<T>(n);
        if (chain.count != 0)
            tab_.build(n, chain);
    }

    [[nodiscard]] bool supported() const noexcept { return codelet_ || tab_.M != 0; }
    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    // Vectors in each of the four planes of run. Planes at a power of two apart share L1 sets, so
    // the distance is not a multiple of a page. measured: SPR, 1024 and 4096, 1.3 to 1.7 times.
    [[nodiscard]] std::size_t extent() const noexcept {
        return (codelet_ ? n_ : tab_.extent()) + 8;
    }

    // As multipass_run.
    std::pair<const V*, const V*> run(const vp::lane_planes<V>& p) const {
        if (!codelet_)
            return vp::multipass_run<T, V>(tab_, p);
        tile_codelet_dispatch<T>(p.re, p.im, p.re2, p.im2, n_);
        return {p.re2, p.im2};
    }
    std::pair<const V*, const V*> run_inverse(const vp::lane_planes<V>& p) const {
        const auto [im, re] = run({p.im, p.re, p.im2, p.re2});
        return {re, im};
    }
};

// W lines or fewer between memory and one pair of planes: element p of line g is plane[p], lane g.
// Lanes without a line read zero.
//
// Neighbour lines, element p at line + p * stride.
template<typename T>
void load_columns(const std::complex<T>* line, std::size_t stride, std::size_t cols, std::size_t n,
                  xsimd::batch<T>* re, xsimd::batch<T>* im) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    if (cols == W) {
        for (std::size_t p = 0; p < n; ++p)
            aos_deinterleave<T>(reinterpret_cast<const T*>(line + p * stride), re[p], im[p]);
        return;
    }
    const auto m = make_aos_prefix_masks<T>(cols);
    with_direction(2 * cols > W, [&](auto hi) {
        for (std::size_t p = 0; p < n; ++p)
            aos_deinterleave_masked<hi, T>(reinterpret_cast<const T*>(line + p * stride), re[p],
                                           im[p], m);
    });
}

template<typename T>
void store_columns(std::complex<T>* line, std::size_t stride, std::size_t cols, std::size_t n,
                   const xsimd::batch<T>* re, const xsimd::batch<T>* im, T scale) {
    using V = xsimd::batch<T>;
    const V f(scale);
    if (cols == V::size) {
        for (std::size_t p = 0; p < n; ++p)
            aos_interleave<T>(reinterpret_cast<T*>(line + p * stride), re[p] * f, im[p] * f);
        return;
    }
    const auto m = make_aos_prefix_masks<T>(cols);
    with_direction(2 * cols > V::size, [&](auto hi) {
        for (std::size_t p = 0; p < n; ++p)
            aos_interleave_masked<hi, T>(reinterpret_cast<T*>(line + p * stride), re[p] * f,
                                         im[p] * f, m);
    });
}

// Contiguous lines at a distance `dist`, n >= W / 2. The last block ends at n and can move values
// of the block before it again.
template<typename T>
void load_rows(const std::complex<T>* rows, std::size_t dist, std::size_t count, std::size_t n,
               xsimd::batch<T>* re, xsimd::batch<T>* im) {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size, H = W / 2;
    for (std::size_t b = 0; b < n; b += H) {
        const std::size_t p = std::min(b, n - H);
        V t[W];
        for (std::size_t g = 0; g < W; ++g)
            t[g] = g < count ? V::load_unaligned(reinterpret_cast<const T*>(rows + g * dist + p))
                             : V(T(0));
        xsimd::transpose(t, t + W);
        poet::static_for<0, H>([&](auto q) {
            re[p + q] = t[2 * q];
            im[p + q] = t[2 * q + 1];
        });
    }
}

template<typename T>
void store_rows(std::complex<T>* rows, std::size_t dist, std::size_t count, std::size_t n,
                const xsimd::batch<T>* re, const xsimd::batch<T>* im, T scale) {
    using V = xsimd::batch<T>;
    constexpr std::size_t W = V::size, H = W / 2;
    const V f(scale);
    for (std::size_t b = 0; b < n; b += H) {
        const std::size_t p = std::min(b, n - H);
        V t[W];
        poet::static_for<0, H>([&](auto q) {
            t[2 * q] = re[p + q] * f;
            t[2 * q + 1] = im[p + q] * f;
        });
        xsimd::transpose(t, t + W);
        for (std::size_t g = 0; g < count; ++g)
            t[g].store_unaligned(reinterpret_cast<T*>(rows + g * dist + p));
    }
}

// Lines with a distance `stride` between elements and `dist` between lines. No stride 1 means that
// neither the elements nor the lines are neighbours.
template<typename T>
void load_lines(const std::complex<T>* src, std::size_t stride, std::size_t dist, std::size_t count,
                std::size_t n, xsimd::batch<T>* re, xsimd::batch<T>* im) {
    using V = xsimd::batch<T>;
    if (dist == 1)
        return load_columns<T>(src, stride, count, n, re, im);
    if (stride == 1)
        return load_rows<T>(src, dist, count, n, re, im);
    for (std::size_t p = 0; p < n; ++p) {
        alignas(V::arch_type::alignment()) T r[V::size]{}, i[V::size]{};
        for (std::size_t g = 0; g < count; ++g) {
            r[g] = src[p * stride + g * dist].real();
            i[g] = src[p * stride + g * dist].imag();
        }
        re[p] = V::load_aligned(r);
        im[p] = V::load_aligned(i);
    }
}

template<typename T>
void store_lines(std::complex<T>* dst, std::size_t stride, std::size_t dist, std::size_t count,
                 std::size_t n, const xsimd::batch<T>* re, const xsimd::batch<T>* im, T scale) {
    using V = xsimd::batch<T>;
    if (dist == 1)
        return store_columns<T>(dst, stride, count, n, re, im, scale);
    if (stride == 1)
        return store_rows<T>(dst, dist, count, n, re, im, scale);
    for (std::size_t p = 0; p < n; ++p) {
        alignas(V::arch_type::alignment()) T r[V::size], i[V::size];
        (re[p] * V(scale)).store_aligned(r);
        (im[p] * V(scale)).store_aligned(i);
        for (std::size_t g = 0; g < count; ++g)
            dst[p * stride + g * dist] = {r[g], i[g]};
    }
}

} // namespace detail
} // namespace admiral

#include "undef_macros.hpp"
