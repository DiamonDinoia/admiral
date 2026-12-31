#pragma once

#include <admiral/detail/butterfly.hpp>
#include <admiral/detail/twiddles.hpp>
#include <admiral/detail/portable_trig.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <tuple>
#include <utility>
#include <vector>

#include "ct_math.hpp"
#include "simd_swizzle.hpp"
#include "twiddle_row.hpp"

#include "macros.hpp"

namespace admiral::detail {
// One forward DFT of N per lane, out of place, on vp::plane arrays (src/codelet_dispatch.cpp.in).
// N must be a catalog size of at most kColCodeletMax; any other N transforms nothing.
template<typename T>
void tile_codelet_dispatch(const xsimd::batch<T>* xre, const xsimd::batch<T>* xim,
                           xsimd::batch<T>* yre, xsimd::batch<T>* yim, std::size_t N);
}

namespace vp {

// Every second vector from p on. The re and the im plane of a pair share one array, so a pass has
// one stream for each input and output in place of two.
template<typename V>
struct plane {
    V* p;

    V& operator[](std::size_t i) const { return p[2 * i]; }
    plane operator+(std::size_t n) const { return {p + 2 * n}; }
};

// Two pairs of re and im planes. Each plane has room for multipass_tables::extent() vectors.
template<typename V>
struct lane_planes {
    plane<V> re, im, re2, im2;

    lane_planes(plane<V> re_, plane<V> im_, plane<V> re2_, plane<V> im2_)
        : re(re_), im(im_), re2(re2_), im2(im2_) {}
    // Each array has room for two planes.
    lane_planes(V* first, V* second) : lane_planes({first}, {first + 1}, {second}, {second + 1}) {}
    [[nodiscard]] lane_planes past(std::size_t n) const {
        return {re + n, im + n, re2 + n, im2 + n};
    }
};

// The inputs of a butterfly: input j at re[j * step] and im[j * step].
template<typename V>
struct strided_planes {
    plane<V> re, im;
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
// Output pairs of a direct pass that share a loop. derived: two FMA units of latency 4 need 8 sums
// in flight. A real pair has two sums. A complex pair has four, and 16 registers hold two pairs.
inline constexpr std::size_t kRealPairs = 4, kPairs = poet::vector_register_count() < 32 ? 2 : 4;
// Calls f(rows, k) for blocks of K output pairs k.. of a direct pass with h pairs, and of 2 if at
// most K / 2 remain. The last block ends at h and can repeat a pair. It can start at 0 for h < K.
template<std::size_t K, typename F>
ADM_ALWAYS_INLINE void direct_blocks(std::size_t h, const F& f) {
    std::size_t k = 1;
    for (; k + K / 2 <= h; k += K)
        f(admiral::detail::IC<K>{}, std::min(k, h + 1 - K));
    if (k <= h)
        f(admiral::detail::IC<2>{}, h - 1);
}

// Appends the factors of the direct DFT of p: for each block of K pairs k and each j = 1..h,
// the values cos(2 pi j k / p), then the sines.
template<std::size_t K, typename T>
void push_direct(std::size_t p, std::vector<T>& out) {
    const std::size_t h = (p - 1) / 2;
    std::vector<std::complex<T>> w(p);
    admiral::detail::turns_fill(p, false, p, [](std::size_t j) { return j; }, w.data());
    direct_blocks<K>(h, [&](auto rows, std::size_t k) {
        for (std::size_t j = 1; j <= h; ++j)
            for (const bool sine : {false, true})
                for (std::size_t i = 0; i < rows; ++i) {
                    const std::complex<T> v = w[j * (k + i) % p];
                    out.push_back(sine ? v.imag() : v.real());
                }
    });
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
    auto rest = admiral::detail::dif_elected_chain<T>(smooth);
    // 16 registers do not hold a radix 8 of two planes, so a power of two has at most one.
    if (poet::vector_register_count() < 32 && admiral::detail::has_single_bit(smooth)) {
        rest = {};
        std::size_t left = smooth;
        for (; left > 8; left /= 4)
            rest.push(4);
        rest.push(left);
    }
    if (rest.count == 0)
        return {};
    for (std::size_t k = 0; k < rest.count; ++k) {
        if (!admiral::detail::in_seq(admiral::detail::dif_radix_set{}, rest[k]))
            return {};
        fp.push(rest[k]);
    }
    return fp;
}

// Real operations of a multiply-add.
inline constexpr double kMulAddOps = admiral::detail::kFusedFma ? 1.0 : 2.0;

// Real operations of a lane DFT of M for one line. A smooth radix r takes 5 r log2(r), and
// kDirectPrimeMax has the counts of the other passes.
template<typename T>
[[nodiscard]] inline double lane_ops(std::size_t M) {
    double ops = 0.0;
    const admiral::detail::dif_factor_plan chain = lane_chain<T>(M);
    for (std::size_t k = 0; k < chain.count; ++k) {
        const std::size_t p = chain[k];
        const double m = double(p) - 1.0;
        const double pass = !is_rough_prime(p) ? 5.0 * double(p) * std::log2(double(p))
                            : p <= kDirectPrimeMax
                                ? m * (kMulAddOps * m + 4.0)
                                : m * (2.0 * kMulAddOps + 4.0) + 2.0 * lane_ops<T>(p - 1);
        ops += double(M / p) * pass;
    }
    return ops;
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
                push_direct<kPairs>(ip, direct_cs);
            } else if (is_rough_prime(ip)) {
                pi.aux = raders.size();
                raders.emplace_back(ip);
                conv = std::max(conv, ip - 1);
            }

            passes.push_back(pi);
            l1 *= ip;
        }
    }
};

template<typename T, typename V>
std::pair<plane<V>, plane<V>> multipass_run(const multipass_tables<T>& tab, lane_planes<V> p);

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
            sc[2 * q] = V(w[q].real() / static_cast<T>(L));
            sc[2 * q + 1] = V(w[q].imag() / static_cast<T>(L));
        }
        const auto [re, im] =
            multipass_run<T, V>(inner, lane_planes<V>(sc.get(), sc.get() + 2 * L));
        for (std::size_t q = 0; q < L; ++q) {
            kr[q] = re[q].get(0);
            ki[q] = im[q].get(0);
        }
    }
};

namespace detail {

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
    direct_blocks<kPairs>(h, [&](auto rows, std::size_t k) {
        constexpr std::size_t K = rows;
        V ar[K], ai[K], br[K], bi[K];
        for (std::size_t i = 0; i < K; ++i) {
            ar[i] = xr;
            ai[i] = xi;
            br[i] = bi[i] = V(T(0));
        }
        for (std::size_t j = 0; j < h; ++j, cs += 2 * K)
            poet::static_for<0, K>([&](auto i) {
                const V c(cs[i]), s(cs[K + i]);
                ar[i] = admiral::detail::piece_fma(c, sr[j], ar[i]);
                ai[i] = admiral::detail::piece_fma(c, si[j], ai[i]);
                br[i] = admiral::detail::piece_fma(s, dr[j], br[i]);
                bi[i] = admiral::detail::piece_fma(s, di[j], bi[i]);
            });
        for (std::size_t i = 0; i < K; ++i) {
            out(k + i, ar[i] + bi[i], ai[i] - br[i]);
            out(p - k - i, ar[i] - bi[i], ai[i] + br[i]);
        }
    });
}

// out(k, a, b) for k = 1..h: a = x0 + sum of s[j] cos(2 pi (j + 1) k / p), b = sum of d[j] times
// the sine. Also k = 0 for h of 1 or 3.
template<typename T, typename V, typename Out>
ADM_ALWAYS_INLINE void direct_real_sums(std::size_t h, const T* cs, V x0, const V* s, const V* d,
                                        const Out& out) {
    direct_blocks<kRealPairs>(h, [&](auto rows, std::size_t k) {
        constexpr std::size_t K = rows;
        V a[K], b[K];
        for (std::size_t i = 0; i < K; ++i) {
            a[i] = x0;
            b[i] = V(T(0));
        }
        for (std::size_t j = 0; j < h; ++j, cs += 2 * K)
            poet::static_for<0, K>([&](auto i) {
                a[i] = admiral::detail::piece_fma(V(cs[i]), s[j], a[i]);
                b[i] = admiral::detail::piece_fma(V(cs[K + i]), d[j], b[i]);
            });
        for (std::size_t i = 0; i < K; ++i)
            out(k + i, a[i], b[i]);
    });
}

// Bins 0..h of the p real values x[j * step], with half of the work of direct_butterfly.
template<typename T, typename V, typename Out>
ADM_ALWAYS_INLINE void direct_real_forward(std::size_t p, const T* cs, plane<V> x, std::size_t step,
                                           const Out& out) {
    V s[kDirectPrimeMax / 2], d[kDirectPrimeMax / 2];
    const std::size_t h = (p - 1) / 2;
    const V x0 = x[0];
    V r0 = x0;
    for (std::size_t j = 0; j < h; ++j) {
        const V u = x[step * (j + 1)], v = x[step * (p - 1 - j)];
        s[j] = u + v;
        d[j] = u - v;
        r0 += s[j];
    }
    out(0, r0, V(T(0)));
    direct_real_sums(h, cs, x0, s, d, [&](std::size_t k, V a, V b) { out(k, a, V(T(0)) - b); });
}

// The inverse: p times the value j from the bins 0..h. The imaginary part of bin 0 has no effect.
template<typename T, typename V, typename Out>
ADM_ALWAYS_INLINE void direct_real_inverse(std::size_t p, const T* cs, const strided_planes<V>& x,
                                           const Out& out) {
    V s[kDirectPrimeMax / 2], d[kDirectPrimeMax / 2];
    const std::size_t h = (p - 1) / 2;
    const V x0 = x.re[0];
    V r0 = x0;
    for (std::size_t k = 0; k < h; ++k) {
        const V r = x.re[x.step * (k + 1)], i = x.im[x.step * (k + 1)];
        s[k] = r + r;
        d[k] = i + i;
        r0 += s[k];
    }
    out(0, r0);
    direct_real_sums(h, cs, x0, s, d, [&](std::size_t j, V a, V b) {
        if (j == 0)
            return;
        out(j, a - b);
        out(p - j, a + b);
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
    const bool first = fr.p == c.re.p;
    const auto [gi, gr] =
        multipass_run<T, V>(rt.inner, {fi, fr, first ? c.re2 : c.re, first ? c.im2 : c.im});
    for (std::size_t q = 0; q < L; ++q)
        out(rt.gpow[q == 0 ? 0 : L - q], gr[q], gi[q]);
}

// An object and not a lambda: MSVC 14.44 refuses the constant of an outer generic lambda in a
// lambda without captures.
template<typename T, typename V, std::size_t IP>
struct radix_butterfly {
    template<typename Out>
    void operator()(const strided_planes<V>& x, const Out& out) const {
        V tr[IP], ti[IP];
        poet::static_for<0, IP>([&](auto j) {
            tr[j] = x.re[x.step * j];
            ti[j] = x.im[x.step * j];
        });
        admiral::detail::dif_butterfly<T, IP, V>(tr, ti, out);
    }
};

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
        poet::dispatch([&](const auto ip) { f(radix_butterfly<T, V, ip>{}); },
                       poet::dispatch_param<admiral::detail::dif_radix_set>{pi.ip});
    }
}

} // namespace detail

// The forward DFT of tab.M in each lane, from the planes re and im. Returns the pair of planes that
// holds the result. The inverse is the same call with the planes of re and im swapped.
template<typename T, typename V>
std::pair<plane<V>, plane<V>> multipass_run(const multipass_tables<T>& tab, lane_planes<V> p) {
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
                    const plane<V> yr = q.re2 + o0, yi = q.im2 + o0;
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

namespace admiral::detail {

// The vector for a tile with half of the lines of a 512-bit vector, else void. The passes take the
// same instructions, and the planes are half as large. No lane is empty, so it needs no masks.
// A class: MSVC 14.44 evaluates the sizeof of an alias template before T is known.
template<typename T>
struct half_batch {
    using type = std::conditional_t<sizeof(xsimd::batch<T>) == 64,
                                    xsimd::make_sized_batch_t<T, xsimd::batch<T>::size / 2>, void>;
};
template<typename T>
using half_lanes = typename half_batch<T>::type;

// Calls f(V{}) for the vector V of a tile of `lines` lines.
template<typename T, typename F>
ADM_ALWAYS_INLINE void with_lanes(std::size_t lines, const F& f) {
    if constexpr (!std::is_void_v<half_lanes<T>>)
        if (lines == half_lanes<T>::size)
            return f(half_lanes<T>{});
    f(xsimd::batch<T>{});
}

// A DFT of n in each lane of a vector: a codelet for a short catalog length, else a chain.
template<typename T>
class lane_dft {
    std::size_t n_;
    bool codelet_;
    vp::multipass_tables<T> tab_;

public:
    explicit lane_dft(std::size_t n)
        : n_(n), codelet_(n > 1 && n <= kColCodeletMax && is_codelet_catalog(n)) {
        if (codelet_ && std::is_void_v<half_lanes<T>>)
            return;
        const dif_factor_plan chain = vp::lane_chain<T>(n);
        if (chain.count != 0 || n == 1)
            tab_.build(n, chain);
    }

    [[nodiscard]] bool supported() const noexcept { return codelet_ || tab_.M != 0; }
    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    // Vectors in each of the four planes of run. Planes at a power of two apart share L1 sets, so
    // the distance is not a multiple of a page. measured: SPR, 1024 and 4096, 1.3 to 1.7 times.
    [[nodiscard]] std::size_t extent() const noexcept { return std::max(n_, tab_.extent()) + 8; }

    // As multipass_run.
    template<typename V>
    [[nodiscard]] std::pair<vp::plane<V>, vp::plane<V>> run(const vp::lane_planes<V>& p) const {
        if constexpr (std::is_same_v<V, xsimd::batch<T>>)
            if (codelet_) {
                tile_codelet_dispatch<T>(p.re.p, p.im.p, p.re2.p, p.im2.p, n_);
                return {p.re2, p.im2};
            }
        return vp::multipass_run<T, V>(tab_, p);
    }
    template<typename V>
    [[nodiscard]] std::pair<vp::plane<V>, vp::plane<V>>
    run_inverse(const vp::lane_planes<V>& p) const {
        const auto [im, re] = run(vp::lane_planes<V>(p.im, p.re, p.im2, p.re2));
        return {re, im};
    }
};

// The DFT of n real values in each lane, n odd, with half of the work of a complex one. A pass of a
// prime p = n / m makes the bins 0..p / 2 of the m real lines x[a + m j]. A lane DFT of m takes
// each bin k > 0 to X[k + p i], and bin 0 is the real input of the next pass. X[n - f] =
// conj(X[f]).
template<typename T>
class real_lane_dft {
    struct pass {
        std::size_t p, m;
        std::size_t tw, cs; // first entry of the pass in tw_ and cs_
        lane_dft<T> line;
    };
    std::size_t n_, rest_n_;
    std::vector<pass> passes_;
    std::vector<std::complex<T>> tw_; // of each pass: w_(p m)^(a k) for k = 1..p / 2, then a
    std::vector<T> cs_;
    lane_dft<T> rest_{1}; // the primes above the direct pass, as a complex DFT

public:
    explicit real_lane_dft(std::size_t n) : n_(n), rest_n_(n) {
        portable_trig::turns_memo memo;
        for (std::size_t p = vp::kDirectPrimeMax; p > 2; p -= 2)
            for (; ct_is_prime(p) && rest_n_ % p == 0; rest_n_ /= p) {
                const std::size_t m = rest_n_ / p, step = n / rest_n_;
                passes_.push_back({p, m, tw_.size(), cs_.size(), lane_dft<T>(m)});
                vp::push_direct<vp::kRealPairs>(p, cs_);
                for (std::size_t a = 0; a < m; ++a)
                    for (std::size_t k = 1; k <= p / 2; ++k) {
                        const auto [sn, cs] =
                            portable_trig::sincos_turns<true>(a * k * step, n, &memo);
                        tw_.emplace_back(static_cast<T>(cs), static_cast<T>(sn));
                    }
            }
        rest_ = lane_dft<T>(rest_n_);
    }

    [[nodiscard]] bool supported() const noexcept {
        return rest_.supported() && std::all_of(passes_.begin(), passes_.end(),
                                                 [](const pass& f) { return f.line.supported(); });
    }
    [[nodiscard]] std::size_t bins() const noexcept { return n_ / 2 + 1; }
    // Vectors in each of the four planes of run.
    [[nodiscard]] std::size_t extent() const noexcept {
        std::size_t e = std::max(n_, bins() + rest_.extent());
        for (const pass& f : passes_)
            e = std::max(e, bins() + f.line.extent());
        return e;
    }

    // The values in the plane re to the bins in the planes re2 and im2.
    template<typename V>
    void run(const vp::lane_planes<V>& q) const {
        std::size_t step = 1;
        for (const pass& f : passes_) {
            const std::size_t m = f.m, h = f.p / 2;
            const std::complex<T>* w = tw_.data() + f.tw;
            for (std::size_t a = 0; a < m; ++a, w += h)
                vp::detail::direct_real_forward(
                    f.p, cs_.data() + f.cs, q.re + a, m, [&](std::size_t k, V r, V i) {
                        if (k == 0) {
                            q.re[a] = r;
                            return;
                        }
                        const V wr(w[k - 1].real()), wi(w[k - 1].imag());
                        q.re[m * k + a] = piece_fnma(wi, i, wr * r);
                        q.im[m * k + a] = piece_fma(wr, i, wi * r);
                    });
            // A convolution writes past its line, so the lines go from the last to the first.
            for (std::size_t k = h; k > 0; --k) {
                const auto [re, im] = f.line.run(line(q, m * k));
                each_bin(m, step * k, step * f.p, [&](std::size_t j, std::size_t bin, T sign) {
                    q.re2[bin] = re[j];
                    q.im2[bin] = im[j] * V(sign);
                });
            }
            step *= f.p;
        }
        for (std::size_t a = 0; a < rest_n_; ++a)
            q.im[a] = V(T(0));
        const auto [re, im] = rest_.run(line(q, 0));
        each_bin(rest_n_ / 2 + 1, 0, step, [&](std::size_t j, std::size_t bin, T) {
            q.re2[bin] = re[j];
            q.im2[bin] = im[j];
        });
    }

    // The bins in the planes re2 and im2 to n times the values in the plane re. The imaginary part
    // of bin 0 has no effect.
    template<typename V>
    void run_inverse(const vp::lane_planes<V>& q) const {
        const auto load_line = [&](std::size_t to, std::size_t m, std::size_t f0, std::size_t df) {
            each_bin(m, f0, df, [&](std::size_t j, std::size_t bin, T sign) {
                q.re[to + j] = q.re2[bin];
                q.im[to + j] = q.im2[bin] * V(sign);
            });
        };
        std::size_t step = n_ / rest_n_;
        load_line(0, rest_n_, 0, step);
        q.im[0] = V(T(0));
        const vp::plane<V> r0 = rest_.run_inverse(line(q, 0)).first;
        for (std::size_t a = 0; a < rest_n_; ++a)
            q.re[a] = r0[a];
        for (std::size_t n = passes_.size(); n-- > 0;) {
            const pass& f = passes_[n];
            const std::size_t m = f.m, h = f.p / 2;
            step /= f.p;
            for (std::size_t k = 1; k <= h; ++k) {
                load_line(m * k, m, step * k, step * f.p);
                const auto [re, im] = f.line.run_inverse(line(q, m * k));
                const std::complex<T>* w = tw_.data() + f.tw + k - 1;
                for (std::size_t a = 0; a < m; ++a, w += h) {
                    const V r = re[a], i = im[a], wr(w->real()), wi(w->imag());
                    q.re[m * k + a] = piece_fma(wi, i, wr * r);
                    q.im[m * k + a] = piece_fnma(wi, r, wr * i);
                }
            }
            for (std::size_t a = 0; a < m; ++a)
                vp::detail::direct_real_inverse(f.p, cs_.data() + f.cs,
                                                vp::strided_planes<V>{q.re + a, q.im + a, m},
                                                [&](std::size_t j, V v) { q.re[m * j + a] = v; });
        }
    }

private:
    // The planes of a line at `at`: its scratch is behind the bins.
    template<typename V>
    [[nodiscard]] vp::lane_planes<V> line(const vp::lane_planes<V>& q, std::size_t at) const {
        return {q.re + at, q.im + at, q.re2 + bins(), q.im2 + bins()};
    }
    // f(j, bin, sign) for the m values j at the bins f0 + j df. Above n / 2 the bin is the mirror,
    // and sign is -1.
    template<typename F>
    void each_bin(std::size_t m, std::size_t f0, std::size_t df, const F& f) const {
        std::size_t j = 0, bin = f0;
        for (; j < m && 2 * bin < n_; ++j, bin += df)
            f(j, bin, T(1));
        for (; j < m; ++j, bin += df)
            f(j, n_ - bin, T(-1));
    }
};

// Loads the cache line at element b of the W rows behind these rows ahead of its use. The hardware
// does not follow the W streams of a tile, each of the length of one row.
template<std::size_t W, typename U>
ADM_ALWAYS_INLINE void prefetch_rows(const U* rows, std::size_t dist, std::size_t b) {
    if (b % (kCacheLine / sizeof(U)) == 0)
        poet::static_for<0, W>([&](auto g) { ADM_PREFETCH(rows + (W + g) * dist + b); });
}

// W lines or fewer between memory and one pair of planes: element p of line g is plane[p], lane g.
// Lanes without a line read zero.
//
// Neighbour lines, element p at line + p * stride.
template<typename T, typename V>
void load_columns(const std::complex<T>* line, std::size_t stride, std::size_t cols, std::size_t n,
                  vp::plane<V> re, vp::plane<V> im) {
    constexpr std::size_t W = V::size;
    if (cols == W) {
        for (std::size_t p = 0; p < n; ++p)
            aos_deinterleave<T>(reinterpret_cast<const T*>(line + p * stride), re[p], im[p]);
        return;
    }
    if constexpr (std::is_same_v<V, xsimd::batch<T>>) {
        const auto m = make_aos_prefix_masks<T>(cols);
        with_direction(2 * cols > W, [&](auto hi) {
            for (std::size_t p = 0; p < n; ++p)
                aos_deinterleave_masked<hi, T>(reinterpret_cast<const T*>(line + p * stride), re[p],
                                               im[p], m);
        });
    }
}

template<typename T, typename V>
void store_columns(std::complex<T>* line, std::size_t stride, std::size_t cols, std::size_t n,
                   vp::plane<V> re, vp::plane<V> im, T scale) {
    const V f(scale);
    if (cols == V::size) {
        for (std::size_t p = 0; p < n; ++p)
            aos_interleave<T>(reinterpret_cast<T*>(line + p * stride), re[p] * f, im[p] * f);
        return;
    }
    if constexpr (std::is_same_v<V, xsimd::batch<T>>) {
        const auto m = make_aos_prefix_masks<T>(cols);
        with_direction(2 * cols > V::size, [&](auto hi) {
            for (std::size_t p = 0; p < n; ++p)
                aos_interleave_masked<hi, T>(reinterpret_cast<T*>(line + p * stride), re[p] * f,
                                             im[p] * f, m);
        });
    }
}

// Contiguous lines at a distance `dist`, n >= W / 2. The last block ends at n and can move values
// of the block before it again. `ahead` runs prefetch_rows.
template<typename T, typename V>
void load_rows(const std::complex<T>* rows, std::size_t dist, std::size_t count, std::size_t n,
               vp::plane<V> re, vp::plane<V> im, bool ahead = false) {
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
        if (ahead)
            prefetch_rows<W>(rows, dist, b);
    }
}

template<typename T, typename V>
void store_rows(std::complex<T>* rows, std::size_t dist, std::size_t count, std::size_t n,
                vp::plane<V> re, vp::plane<V> im, T scale, bool ahead = false) {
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
        if (ahead)
            prefetch_rows<W>(rows, dist, b);
    }
}

// Contiguous real lines at a distance `dist`, n >= W, as load_rows and store_rows.
template<typename T, typename V>
void load_real_rows(const T* rows, std::size_t dist, std::size_t count, std::size_t n,
                    vp::plane<V> re, bool ahead = false) {
    constexpr std::size_t W = V::size;
    for (std::size_t b = 0; b < n; b += W) {
        const std::size_t p = std::min(b, n - W);
        V t[W];
        for (std::size_t g = 0; g < W; ++g)
            t[g] = g < count ? V::load_unaligned(rows + g * dist + p) : V(T(0));
        xsimd::transpose(t, t + W);
        poet::static_for<0, W>([&](auto q) { re[p + q] = t[q]; });
        if (ahead)
            prefetch_rows<W>(rows, dist, b);
    }
}

template<typename T, typename V>
void store_real_rows(T* rows, std::size_t dist, std::size_t count, std::size_t n, vp::plane<V> re,
                     T scale, bool ahead = false) {
    constexpr std::size_t W = V::size;
    const V f(scale);
    for (std::size_t b = 0; b < n; b += W) {
        const std::size_t p = std::min(b, n - W);
        V t[W];
        poet::static_for<0, W>([&](auto q) { t[q] = re[p + q] * f; });
        xsimd::transpose(t, t + W);
        for (std::size_t g = 0; g < count; ++g)
            t[g].store_unaligned(rows + g * dist + p);
        if (ahead)
            prefetch_rows<W>(rows, dist, b);
    }
}

// The values x[at(g)] for g < W / 2, interleaved. Vector inserts, because a vector load of what
// scalar stores wrote just before waits for the stores.
template<typename V, typename T, typename At, std::size_t... I>
ADM_ALWAYS_INLINE V load_spread(const std::complex<T>* x, At at, std::index_sequence<I...>) {
    if constexpr (sizeof(T) == 4) {
        const auto bits = [](const std::complex<T>& v) {
            double d;
            std::memcpy(&d, &v, sizeof(d));
            return d;
        };
        return xsimd::bitwise_cast<T>(
            xsimd::batch<double, typename V::arch_type>(bits(x[at(I)])...));
    } else {
        return V(reinterpret_cast<const T*>(x + at(I / 2))[I % 2]...);
    }
}

// Lines with a distance `stride` between elements and `dist` between lines. No stride 1 means that
// neither the elements nor the lines are neighbours.
template<typename T, typename V>
void load_lines(const std::complex<T>* src, std::size_t stride, std::size_t dist, std::size_t count,
                std::size_t n, vp::plane<V> re, vp::plane<V> im, bool ahead = false) {
    if (dist == 1)
        return load_columns<T>(src, stride, count, n, re, im);
    if (stride == 1)
        return load_rows<T>(src, dist, count, n, re, im, ahead);
    if (count == V::size) {
        constexpr std::make_index_sequence<sizeof(V) / sizeof(double)> each{};
        const auto at = [dist](std::size_t g) { return g * dist; };
        for (std::size_t p = 0; p < n; ++p) {
            const std::complex<T>* const x = src + p * stride;
            const V lo = load_spread<V>(x, at, each);
            const V hi = load_spread<V>(x + V::size / 2 * dist, at, each);
            aos_split(lo, hi, re[p], im[p]);
        }
        return;
    }
    for (std::size_t p = 0; p < n; ++p) {
        alignas(V::arch_type::alignment()) std::complex<T> t[V::size]{};
        for (std::size_t g = 0; g < count; ++g)
            t[g] = src[p * stride + g * dist];
        aos_deinterleave<T>(reinterpret_cast<const T*>(t), re[p], im[p]);
    }
}

template<typename T, typename V>
void store_lines(std::complex<T>* dst, std::size_t stride, std::size_t dist, std::size_t count,
                 std::size_t n, vp::plane<V> re, vp::plane<V> im, T scale, bool ahead = false) {
    if (dist == 1)
        return store_columns<T>(dst, stride, count, n, re, im, scale);
    if (stride == 1)
        return store_rows<T>(dst, dist, count, n, re, im, scale, ahead);
    for (std::size_t p = 0; p < n; ++p) {
        alignas(V::arch_type::alignment()) std::complex<T> t[V::size];
        aos_interleave<T>(reinterpret_cast<T*>(t), re[p] * V(scale), im[p] * V(scale));
        for (std::size_t g = 0; g < count; ++g)
            dst[p * stride + g * dist] = t[g];
    }
}

// w_(a b)^(k c) for c = 0..b - 1 in row k: the real parts, then the imaginary parts at `pitch`.
template<typename T>
aligned_buffer<T> split_twiddles(std::size_t a, std::size_t b, std::size_t rows,
                                 std::size_t pitch) {
    auto tw = make_aligned_buffer<T>(2 * pitch * rows);
    portable_trig::turns_memo memo;
    for (std::size_t k = 0; k < rows; ++k)
        for (std::size_t c = 0; c < b; ++c) {
            const auto [sn, cs] = portable_trig::sincos_turns<true>(k * c, a * b, &memo);
            tw[2 * pitch * k + c] = static_cast<T>(cs);
            tw[2 * pitch * k + pitch + c] = static_cast<T>(sn);
        }
    return tw;
}

// One complex line of length n = a b in the lanes of a vector. W neighbour columns x[c + b j]
// share a DFT of a. W rows of its bins k, times w_n^(k c), share a DFT of b that makes the bins
// k + a i.
template<typename T>
class line_dft {
    friend struct route_census_access; // the route census test reads the split
    using V = xsimd::batch<T>;
    static constexpr std::size_t W = V::size;
    std::size_t a_, b_, pitch_, extent_;
    lane_dft<T> cols_, rows_;
    aligned_buffer<T> tw_;

    line_dft(std::size_t n, std::size_t a)
        : a_(a), b_(n / a), pitch_((b_ + W - 1) / W * W), cols_(a), rows_(b_),
          tw_(split_twiddles<T>(a, b_, a, pitch_)) {
        extent_ = std::max(cols_.extent(), rows_.extent());
    }

public:
    // The largest a <= n / a that fills a vector and has a lane DFT with its partner, else 0.
    [[nodiscard]] static std::size_t split(std::size_t n) {
        const auto lanes = [](std::size_t d) { return vp::lane_chain<T>(d).count != 0; };
        for (auto a = static_cast<std::size_t>(std::sqrt(static_cast<double>(n))); a >= W; --a)
            if (n % a == 0 && lanes(a) && lanes(n / a))
                return a;
        return 0;
    }

    // True if n has a split that costs less than Bluestein. Costs are in real operations, two per
    // cycle, and an empty lane costs the same as a full one. derived: a shuffle or a store takes
    // one cycle. A point of the column pass takes 2 shuffles, 4 stores and a complex product, and
    // one of the row pass 2 log2(W) + 2 shuffles, 4 stores and a scale. Bluestein takes two DFTs of
    // 5 L log2(L) for its pad L, and 6 L + 12 n for the products.
    [[nodiscard]] static bool split_pays(std::size_t n) {
        const std::size_t a = split(n);
        if (a == 0)
            return false;
        const std::size_t b = n / a;
        const auto tiles = [](std::size_t lines) { return double((lines + W - 1) / W * W); };
        const double column = 14.0 + 2.0 * vp::kMulAddOps,
                     row = 14.0 + 4.0 * double(countr_zero(W));
        const double pad = double(bluestein_choose_pad(n));
        return tiles(b) * (vp::lane_ops<T>(a) + column * double(a)) +
                   tiles(a) * (vp::lane_ops<T>(b) + row * double(b)) <
               pad * (10.0 * std::log2(pad) + 6.0) + 12.0 * double(n);
    }

    // n: a length with a split.
    explicit line_dft(std::size_t n) : line_dft(n, split(n)) {}

    // The inverse is the forward transform with the re and im planes swapped.
    template<bool Forward>
    void execute(const std::complex<T>* in, std::complex<T>* out, T fct) const {
        const auto buf = make_aligned_buffer<T>((4 * extent_ + 2 * pitch_ / W * a_) * W);
        V* const sc = reinterpret_cast<V*>(buf.get());
        const vp::lane_planes<V> q(sc, sc + 2 * extent_);
        T* const z = reinterpret_cast<T*>(sc + 4 * extent_);
        const vp::plane<V> x_re = Forward ? q.re : q.im, x_im = Forward ? q.im : q.re;
        for (std::size_t c = 0; c < b_; c += W) {
            const std::size_t at = std::min(c, b_ - W);
            load_columns<T>(in + at, b_, W, a_, x_re, x_im);
            const auto [re, im] = cols_.run(q);
            for (std::size_t k = 0; k < a_; ++k) {
                const T* const w = tw_.get() + 2 * pitch_ * k + at;
                T* const to = z + 2 * pitch_ * k + at;
                const V wr = V::load_unaligned(w), wi = V::load_unaligned(w + pitch_);
                piece_fnma(wi, im[k], wr * re[k]).store_unaligned(to);
                piece_fma(wr, im[k], wi * re[k]).store_unaligned(to + pitch_);
            }
        }
        for (std::size_t k = 0; k < a_; k += W) {
            const std::size_t rows = std::min(W, a_ - k);
            const T* const from = z + 2 * pitch_ * k;
            load_real_rows<T>(from, 2 * pitch_, rows, b_, q.re);
            load_real_rows<T>(from + pitch_, 2 * pitch_, rows, b_, q.im);
            const auto [re, im] = rows_.run(q);
            store_columns<T>(out + k, a_, rows, b_, Forward ? re : im, Forward ? im : re, fct);
        }
    }
};

// One real line of odd length n = a b in the lanes of a vector. W neighbour columns x[c + b j]
// share a real DFT of a. W rows of its bins k = 0..a / 2, times w_n^(k c), share a DFT of b that
// makes the bins k + a i. A bin above n / 2 goes to its mirror.
template<typename T>
class real_line_dft {
    using V = xsimd::batch<T>;
    static constexpr std::size_t W = V::size;
    std::size_t a_, b_, pitch_, extent_;
    real_lane_dft<T> cols_;
    lane_dft<T> rows_;
    aligned_buffer<T> tw_;

public:
    // The length a of the cheapest split of n, or 0 if a complex DFT of n costs less. Costs are in
    // points of a complex vector times octaves. An empty lane costs the same as a full one, and a
    // real DFT costs half. derived: a row vector takes at most 11 shuffles for its transposes and
    // its mirror, one per cycle, and an octave takes two cycles. A complex DFT without a dif chain
    // runs two or more DFTs. The bound on a keeps the mirrored stores inside the output.
    [[nodiscard]] static std::size_t split(std::size_t n) {
        const auto octaves = [](std::size_t d) { return std::log2(static_cast<double>(d)); };
        const auto tiles = [](std::size_t lines) {
            return static_cast<double>((lines + W - 1) / W);
        };
        const bool chain = dif_chain_shape_ok<T>(n, dif_elected_chain<T>(n));
        double cost = static_cast<double>(n) / double(W) * octaves(n) * (chain ? 1.0 : 2.0);
        std::size_t best = 0;
        for (std::size_t d = 3; d * d <= n; d += 2)
            for (const std::size_t a : {d, n / d}) {
                const std::size_t b = n / a;
                if (n % d != 0 || a + 1 < W || b < W)
                    continue;
                const double c = double(a) * tiles(b) * octaves(a) / 2.0 +
                                 double(b) * tiles(a / 2 + 1) * (octaves(b) + 5.5);
                if (c < cost && vp::lane_chain<T>(a, false).count != 0 &&
                    vp::lane_chain<T>(b).count != 0) {
                    cost = c;
                    best = a;
                }
            }
        return best;
    }

    real_line_dft(std::size_t a, std::size_t b)
        : a_(a), b_(b), pitch_((b + W - 1) / W * W), extent_(0), cols_(a), rows_(b),
          tw_(split_twiddles<T>(a, b, cols_.bins(), pitch_)) {
        extent_ = std::max(cols_.extent(), rows_.extent());
    }

    // Vectors in the scratch of run.
    [[nodiscard]] std::size_t scratch() const noexcept {
        return 4 * extent_ + 2 * pitch_ / W * cols_.bins();
    }

    void run(const T* x, std::complex<T>* out, V* sc) const {
        const vp::lane_planes<V> q(sc, sc + 2 * extent_);
        T* const z = reinterpret_cast<T*>(sc + 4 * extent_);
        const std::size_t h = cols_.bins();
        for (std::size_t c = 0; c < b_; c += W) {
            const std::size_t at = std::min(c, b_ - W);
            for (std::size_t j = 0; j < a_; ++j)
                q.re[j] = V::load_unaligned(x + j * b_ + at);
            cols_.run(q);
            for (std::size_t k = 0; k < h; ++k) {
                const T* const w = tw_.get() + 2 * pitch_ * k + at;
                T* const to = z + 2 * pitch_ * k + at;
                const V wr = V::load_unaligned(w), wi = V::load_unaligned(w + pitch_);
                const V re = q.re2[k], im = q.im2[k];
                piece_fnma(wi, im, wr * re).store_unaligned(to);
                piece_fma(wr, im, wi * re).store_unaligned(to + pitch_);
            }
        }
        // The unused lanes of the last rows also reach the mirror bins. The stores after them
        // write those bins again.
        for (std::size_t t = (h + W - 1) / W; t-- > 0;) {
            const std::size_t k = t * W, rows = std::min(W, h - k);
            const T* const from = z + 2 * pitch_ * k;
            load_real_rows<T>(from, 2 * pitch_, rows, b_, q.re);
            load_real_rows<T>(from + pitch_, 2 * pitch_, rows, b_, q.im);
            const auto [re, im] = rows_.run(q);
            for (std::size_t i = b_ / 2 + 1; i < b_; ++i)
                aos_interleave<T>(mirror(out, i, k), reversed(re[i]), -reversed(im[i]));
            store_columns<T>(out + k, a_, rows, b_ / 2 + 1, re, im, T(1));
        }
    }

    // The imaginary part of bin 0 has no effect.
    void run_inverse(const std::complex<T>* in, T* x, T fct, V* sc) const {
        const vp::lane_planes<V> q(sc, sc + 2 * extent_);
        T* const z = reinterpret_cast<T*>(sc + 4 * extent_);
        const std::size_t h = cols_.bins();
        for (std::size_t k = 0; k < h; k += W) {
            const std::size_t rows = std::min(W, h - k);
            load_columns<T>(in + k, a_, rows, b_ / 2 + 1, q.re, q.im);
            if (k == 0)
                q.im[0] = xsimd::insert(q.im[0], T(0), xsimd::index<0>{});
            for (std::size_t i = b_ / 2 + 1; i < b_; ++i) {
                V re, im;
                aos_deinterleave<T>(mirror(in, i, k), re, im);
                q.re[i] = reversed(re);
                q.im[i] = -reversed(im);
            }
            const auto [re, im] = rows_.run_inverse(q);
            T* const to = z + 2 * pitch_ * k;
            store_real_rows<T>(to, 2 * pitch_, rows, b_, re, fct);
            store_real_rows<T>(to + pitch_, 2 * pitch_, rows, b_, im, fct);
        }
        for (std::size_t c = 0; c < b_; c += W) {
            const std::size_t at = std::min(c, b_ - W);
            for (std::size_t k = 0; k < h; ++k) {
                const T* const w = tw_.get() + 2 * pitch_ * k + at;
                const T* const from = z + 2 * pitch_ * k + at;
                const V wr = V::load_unaligned(w), wi = V::load_unaligned(w + pitch_);
                const V re = V::load_unaligned(from), im = V::load_unaligned(from + pitch_);
                q.re2[k] = piece_fma(wi, im, wr * re);
                q.im2[k] = piece_fnma(wi, re, wr * im);
            }
            cols_.run_inverse(q);
            for (std::size_t j = 0; j < a_; ++j)
                q.re[j].store_unaligned(x + j * b_ + at);
        }
    }

private:
    // The mirrors of the bins k + W - 1 + a i, .., k + a i.
    template<typename C>
    auto mirror(C* bins, std::size_t i, std::size_t k) const {
        using R = std::conditional_t<std::is_const_v<C>, const T, T>;
        return reinterpret_cast<R*>(bins + a_ * (b_ - i) - k - (W - 1));
    }
};

} // namespace admiral::detail

#include "undef_macros.hpp"
