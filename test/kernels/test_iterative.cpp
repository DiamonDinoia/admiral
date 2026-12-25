
#include "utils/reference.hpp"
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <admiral/detail/dif_col_driver.hpp>
#include <admiral/detail/dif_driver.hpp>
#include <admiral/detail/dif_passes.hpp>
#include <admiral/detail/twiddles.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using namespace admiral::detail;

namespace {

// The DFT of x in long double through one split N = r m, with r the largest divisor up to sqrt(N):
// the m-point DFT of each x[j], x[j + r], ..., then the sum over j. It takes N (r + m) products, so
// a length above kDifBlockBytes stays cheap.
template<typename T>
std::vector<std::complex<long double>> split_dft(const std::vector<std::complex<T>>& x,
                                                 bool forward) {
    using C = std::complex<long double>;
    const std::size_t N = x.size();
    std::size_t r = 1;
    for (std::size_t d = 2; d * d <= N; ++d)
        if (N % d == 0)
            r = d;
    const std::size_t m = N / r;
    std::vector<C> w(N), out(N), part(m);
    for (std::size_t k = 0; k < N; ++k) {
        const C c = unit_phasor<long double>(turn_fraction(k, 1, N));
        w[k] = forward ? std::conj(c) : c;
    }
    for (std::size_t j = 0; j < r; ++j) {
        for (std::size_t i = 0; i < m; ++i)
            part[i] = C(x[j + r * i]);
        const std::vector<C> y = reference_dft(part, forward);
        for (std::size_t k = 0; k < N; ++k)
            out[k] += y[k % m] * w[j * k % N];
    }
    return out;
}

// Returns the max pointwise error in ulp of max|ref|, so a caller can report the worst chain.
// The scale check runs the chain at k = 2.5, 1/N and -1 against k times the unit-scale result.
// A unit scale runs the last pass without its scale multiply, any other scale with it, so the
// check compares the two instances. A dropped or doubled scale deviates by about |k - 1|.
template<typename T, bool Forward>
double check_iterative_vs_reference(std::size_t N, const dif_factor_plan* forced = nullptr) {
    const auto x = make_input<T>(N);
    const auto ref = split_dft(x, Forward);

    const auto dtw = build_dif_twiddle_set<T>(N, forced);
    std::vector<T> cc0re(N), cc0im(N), cc1re(N), cc1im(N);
    const auto run = [&](T k) {
        std::vector<std::complex<T>> v(x.begin(), x.end());
        dif_dispatch<T>(Forward, v.data(), v.data(), N, cc0re.data(), cc0im.data(), cc1re.data(),
                        cc1im.data(), dtw, k);
        return v;
    };
    const auto got = run(T(1));
    for (const T k : {T(2.5), T(1) / T(N), T(-1)}) {
        // The plan scales N = 1 itself; the driver returns at N <= 1 and skips the scale.
        if (N == 1)
            break;
        const auto sc = run(k);
        double worst = 0, mag = 0;
        for (std::size_t i = 0; i < N; ++i) {
            const std::complex<double> a(got[i]), b(sc[i]);
            worst = std::max(worst, std::abs(b - double(k) * a));
            mag = std::max(mag, std::abs(double(k)) * std::abs(a));
        }
        CAPTURE(k);
        CHECK(worst <= 64 * double(std::numeric_limits<T>::epsilon()) * mag);
    }

    require_close(std::vector<std::complex<double>>(got.begin(), got.end()), ref, fft_tol<T>());
    return require_close_pointwise(got, ref);
}

void check_sizes(std::initializer_list<std::size_t> sizes) {
    for (const std::size_t N : sizes) {
        check_iterative_vs_reference<double, true>(N);
        check_iterative_vs_reference<double, false>(N);
        check_iterative_vs_reference<float, true>(N);
        check_iterative_vs_reference<float, false>(N);
    }
}

}

TEST_CASE("iterative DIF matches the reference DFT: 7-smooth composites", "[iterative_dif]") {
    check_sizes({1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  12,  15,  16,  24,
                 25,  27,  28,  30,  32,  35,  36,  48,  49,  56,  60,  63,  64,  105,
                 120, 125, 128, 175, 189, 210, 240, 256, 315, 360, 420, 512, 1000});
}

TEST_CASE("iterative DIF matches the reference DFT: 11-smooth sizes", "[iterative_dif]") {
    check_sizes({11,
                 22,
                 33,
                 55,
                 77,
                 99,
                 110,
                 121,
                 154,
                 242});
}

TEST_CASE("iterative DIF matches the reference DFT: pow2 sizes", "[iterative_dif][emu-skip]") {
    check_sizes({2, 4, 8, 16, 32, 64, 128, 256, 512, 1024});
}

namespace {

// The chain lead x radix x (elected chain of ido), so the pass after lead has rows of ido columns.
// Adds to in_place the chains that run this pass in place.
template<typename T, std::size_t... Radix>
double check_rows_after(const dif_factor_plan& lead, std::size_t ido, std::size_t& in_place,
                        std::integer_sequence<std::size_t, Radix...>) {
    double worst = 0;
    const auto one = [&](std::size_t radix) {
        dif_factor_plan plan = lead;
        std::size_t N = radix * ido;
        for (std::size_t p = 0; p < lead.count; ++p)
            N *= lead.radices[p];
        plan.push(radix);
        const auto rest = dif_elected_chain<T>(ido);
        for (std::size_t p = 0; p < rest.count; ++p)
            plan.push(rest.radices[p]);
        in_place += build_dif_twiddle_set<T>(N, &plan).ip_mask >> lead.count & 1u;
        CAPTURE(radix, ido, lead.count);
        worst = std::max({worst, check_iterative_vs_reference<T, true>(N, &plan),
                          check_iterative_vs_reference<T, false>(N, &plan)});
    };
    (one(Radix), ...);
    return worst;
}

template<typename T>
void check_short_first_rows(const char* name) {
    double worst = 0;
    std::size_t in_place = 0;
    const std::size_t last = 2 * xsimd::batch<T>::size + 2;
    for (std::size_t ido = 2; ido <= last; ++ido)
        worst = std::max(worst, check_rows_after<T>({}, ido, in_place, dif_radix_set{}));
    REQUIRE(in_place == 0);
    std::printf("first pass, %s: rows of 2 to %zu columns at each radix, worst %.2f ulp\n", name,
                last, worst);
}

template<typename T>
void check_short_middle_columns(const char* name) {
    double worst = 0;
    std::size_t in_place = 0;
    const std::size_t last = 2 * xsimd::batch<T>::size + 2;
    for (std::size_t ido = 2; ido <= last; ++ido) {
        const std::size_t before = in_place;
        worst = std::max(worst, check_rows_after<T>({2}, ido, in_place, dif_radix_set{}));
        CAPTURE(ido);
        REQUIRE(in_place > before);
    }
    std::printf("in-place middle pass, %s: columns of 2 to %zu at %zu chains, worst %.2f ulp\n",
                name, last, in_place, worst);
}

} // namespace

TEST_CASE("the first pass matches the reference DFT at every short row", "[iterative_dif]") {
    check_short_first_rows<double>("double");
    check_short_first_rows<float>("float");
}

TEST_CASE("the in-place middle pass matches the reference DFT at every short column",
          "[iterative_dif]") {
    check_short_middle_columns<double>("double");
    check_short_middle_columns<float>("float");
}

namespace {

// Runs the chain in both directions and marks in kinds each kind of middle step that it has: bits 0
// to 3 are a radix without and with a reload, a pair and a generic prime. The step works on a block
// above kDifBlockBytes (row 1) or below it (row 0).
template<typename T>
void check_depth_first(const dif_factor_plan& plan, unsigned (&kinds)[2]) {
    std::size_t N = 1;
    for (std::size_t p = 0; p < plan.count; ++p)
        N *= plan[p];
    CAPTURE(N, plan[1], sizeof(T));
    const auto s = build_dif_twiddle_set<T>(N, &plan);
    REQUIRE(s.depth_first);
    std::size_t block = N / plan[0];
    for (std::size_t p = 1; p + 1 < plan.count; block /= plan[p++]) {
        const std::size_t r = plan[p];
        const unsigned kind = s.sched[p] == dif_fuse::f2head                             ? 2u
                              : dif_is_generic_radix(r)                                  ? 3u
                              : butterfly_wants_reload(r, poet::vector_register_count()) ? 1u
                                                                                         : 0u;
        kinds[block * 2 * sizeof(T) > kDifBlockBytes] |= 1u << kind;
        if (kind == 2u)
            block /= plan[p++];
    }
    check_iterative_vs_reference<T, true>(N, &plan);
    check_iterative_vs_reference<T, false>(N, &plan);
}

} // namespace

TEST_CASE("the depth-first driver matches the reference DFT at each kind of step",
          "[iterative_dif][emu-skip]") {
    // The in-place pass of radix R takes the reload form on every target.
    constexpr std::size_t R = poet::vector_register_count() / 2;
    const std::initializer_list<dif_factor_plan> plans = {
        {2, 3, 4, 7, 13, 5, 8}, {2, R, 13, 11, 5, 8},   {5, 13, R, 7, 3, 4},
        {2, 8, 8, 4, 4, 5, 7},  {2, 13, 8, 4, 4, 4, 5}, {41, 29, 61},
    };
    unsigned f64[2] = {}, f32[2] = {};
    for (const auto& plan : plans) {
        check_depth_first<double>(plan, f64);
        check_depth_first<float>(plan, f32);
    }
    for (const unsigned kinds : {f64[0], f64[1], f32[0], f32[1]})
        CHECK(kinds == 0xfu);
}

TEST_CASE("a forced radix outside dif_radix_set is rejected", "[iterative_dif]") {
    dif_factor_plan plan;
    plan.push(6);
    plan.push(4);
    REQUIRE_THROWS_AS(build_dif_twiddle_set<double>(24, &plan), admiral::unsupported_error);
}

namespace {

template<typename T, std::size_t IP>
double first_pass_factored_dev(std::size_t ido) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    const std::size_t N = IP * ido;
    const auto in = make_input<T>(N);

    std::vector<T> fre((IP - 1) * ido), fim(fre.size());
    for (std::size_t k = 1; k < IP; ++k)
        geom_twiddle_row<T, true>(k, N, ido, fre.data() + (k - 1) * ido,
                                  fim.data() + (k - 1) * ido);

    std::size_t blk = W;
    while (blk * blk < ido) blk *= 2;
    const std::size_t nb = (ido + blk - 1) / blk;
    std::vector<T> sre((IP - 1) * (blk + nb)), sim(sre.size());
    for (std::size_t k = 1; k < IP; ++k) {
        geom_twiddle_row<T, true>(k, N, blk, sre.data() + (k - 1) * blk,
                                  sim.data() + (k - 1) * blk);
        geom_twiddle_row<T, true>(k * blk, N, nb, sre.data() + (IP - 1) * blk + (k - 1) * nb,
                                  sim.data() + (IP - 1) * blk + (k - 1) * nb);
    }

    std::vector<T> ar(N), ai(N), br(N), bi(N);
    dif_pass_first_impl<T, true, IP, false>(in.data(), ar.data(), ai.data(), 1, ido, fre.data(),
                                            fim.data(), 1, 0);
    dif_pass_first_impl<T, true, IP, true>(in.data(), br.data(), bi.data(), 1, ido, sre.data(),
                                           sim.data(), 1, blk);

    double worst = 0, scale = 0;
    for (std::size_t i = 0; i < N; ++i) {
        worst = std::max(worst, std::hypot(double(ar[i]) - double(br[i]),
                                           double(ai[i]) - double(bi[i])));
        scale = std::max(scale, std::hypot(double(ar[i]), double(ai[i])));
    }
    return worst / scale;
}

template<typename T>
constexpr double factored_tol = 1e3 * double(std::numeric_limits<T>::epsilon());

}

TEST_CASE("the factored pass-0 row matches the flat one at every column",
          "[iterative_dif][twiddles]") {
    CHECK(first_pass_factored_dev<double, 16>(4096) < factored_tol<double>);
    CHECK(first_pass_factored_dev<double, 5>(20000) < factored_tol<double>);
    CHECK(first_pass_factored_dev<double, 3>(10925) < factored_tol<double>);
    CHECK(first_pass_factored_dev<double, 2>(16397) < factored_tol<double>);
    CHECK(first_pass_factored_dev<double, 4>(8196) < factored_tol<double>);
    CHECK(first_pass_factored_dev<double, 2>(16389) < factored_tol<double>);
    CHECK(first_pass_factored_dev<double, 3>(11013) < factored_tol<double>);
    CHECK(first_pass_factored_dev<double, 7>(4741) < factored_tol<double>);
    CHECK(first_pass_factored_dev<float, 16>(4096) < factored_tol<float>);
    CHECK(first_pass_factored_dev<float, 7>(7817) < factored_tol<float>);
    CHECK(first_pass_factored_dev<float, 5>(11017) < factored_tol<float>);
}

namespace {

// exp(-2 pi i k / den) for k < den at double-double, from the ct_dd fold of ct_math.hpp. Against
// binary128 sinq/cosq on 2.4e6 entries, the fold is within 2^-103.9 of the exact value, which is
// 2.3e-16 eps(double). The tables come from other code: the turns_memo series and product, the
// baked circle, or the fold of sincos_turns_eval. No long double here: the reference is the same
// on every platform.
struct exact_tw {
    ct_dd re, im;
};

std::vector<exact_tw> exact_circle(std::size_t den) {
    std::vector<exact_tw> w(den);
    for (std::size_t k = 0; k < den; ++k) {
        const auto r = sincos_turns_fold<ct_dd>(true, k, den);
        w[k] = {r.c, r.s};
    }
    return w;
}

// |v - w| in eps(T). Each subtraction rounds at most once in double. So up to 10 eps(T), the
// measured error is within 5e-15 eps(T) of the true error. This includes the reference error.
template<typename T>
double tw_dist(T vr, T vi, const exact_tw& w) {
    const double dr = (static_cast<double>(vr) - w.re.hi) - w.re.lo;
    const double di = (static_cast<double>(vi) - w.im.hi) - w.im.lo;
    return std::hypot(dr, di) / static_cast<double>(std::numeric_limits<T>::epsilon());
}

// Bound on |w^ - w| of every table entry, in eps(T), with u = eps(T) / 2. seeded_row writes a
// tail entry as one double value cast to T. It writes a block entry as one complex product in
// T of two cast values, a seed and an anchor. No entry comes from another entry: depth 1.
// - A double value: the turns_memo read is within 2 eps(double) of the fold in each part. The
//   fold is within 2^-53 of the exact value in each part (both in test_ct_math.cpp). So the
//   modulus error is at most F = sqrt(2) 2.5 eps(double).
// - The cast rounds each part with relative error u, so it moves the value by at most u |z|.
//   One operand has error e = F + u (1 + F), and e = F for T = double.
// - Two operands give |a^ b^ - a b| <= 2 e + e^2. The product in T adds c u |a^| |b^|:
//   c = sqrt(5) with no FMA (Brent, Percival, Zimmermann, Math. Comp. 76 (2007) 1469), c = 2
//   with an FMA in each part (Jeannerod, Kornerup, Louvet, Muller, Math. Comp. 86 (2017) 881).
//   The compiler can also fuse one part and not the other. Each part rounds once and each of
//   its two products at most once, so c = 1 + sqrt(2) (1 + u) holds for every pattern.
// mu = 2 e + e^2 + c u (1 + e)^2: double 8.28, float 2.21. A tail entry has error e < mu.
template<typename T>
constexpr double entry_bound() {
    constexpr double sqrt2 = 1.4142135623730951;
    constexpr double eps = static_cast<double>(std::numeric_limits<T>::epsilon()), u = eps / 2;
    constexpr double F = sqrt2 * 2.5 * std::numeric_limits<double>::epsilon();
    constexpr double e = std::is_same_v<T, double> ? F : F + u * (1 + F);
    constexpr double c = 1 + sqrt2 * (1 + u);
    return (2 * e + e * e + c * u * (1 + e) * (1 + e)) / eps;
}

// The errors of a set of rows, in eps(T). The quarters count only rows of 8 W entries or more.
// Each quarter of such a row holds a full block of W seeds, so both quarters hold the same kinds
// of entry.
struct tw_err {
    double worst = 0, first_quarter = 0, last_quarter = 0;
    std::size_t rows = 0, long_rows = 0;
};

// The two clauses of the check. Bound: no entry is above mu. Flat: the last quarter of a row is
// not worse than the first quarter by more than 1 eps. A recurrence grows along the row.
bool within_bound(const tw_err& e, double mu) {
    return e.worst <= mu;
}
bool flat(const tw_err& e) {
    return e.last_quarter <= e.first_quarter + 1.0;
}

// Row w^(step (i0 + i)), i < n: re / im split, or packed pairs when im is null. w is the exact
// circle of the row's den.
template<typename T>
void row_err(tw_err& e, const T* re, const T* im, const std::vector<exact_tw>& w, std::size_t step,
             std::size_t n, std::size_t i0) {
    const bool is_long = n >= 8 * xsimd::batch<T>::size;
    for (std::size_t i = 0; i < n; ++i) {
        const T vr = im ? re[i] : re[2 * i];
        const T vi = im ? im[i] : re[2 * i + 1];
        const double d = tw_dist(vr, vi, w[step * (i0 + i) % w.size()]);
        e.worst = std::max(e.worst, d);
        if (is_long && 4 * i < n)
            e.first_quarter = std::max(e.first_quarter, d);
        if (is_long && 4 * i >= 3 * n)
            e.last_quarter = std::max(e.last_quarter, d);
    }
    e.rows++;
    e.long_rows += is_long;
}

// Every table that geom_twiddle_row and geom_twiddle_row_packed fill, at the six call sites:
// 1 the r2c recombine row (fill_recombine_tw calls geom_twiddle_row_packed<T, true>(1, N,
// N / 4 + 1, out, &memo)), 2 and 3 the blocked first-pass head and tail rows, 4 the plain
// pass rows, 5 and 6 the packed chunks of an f2head pair. The tables of 2 to 6 are decoded
// from dif_twiddle_set the way build_dif_twiddle_set lays them out.
template<typename T>
void check_dif_tables(tw_err (&site)[7], std::size_t N) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    const auto d = build_dif_twiddle_set<T>(N, nullptr);
    const auto w = exact_circle(N);
    const std::size_t np = d.radices.size();
    std::size_t l1 = 1;
    for (std::size_t p = 0; p < np; ++p) {
        const std::size_t ip = d.radices[p], ido = N / (l1 * ip);
        const auto& tb = d.passes[p];
        if (p == 0 && d.p0_block != 0) {
            const std::size_t bw = d.p0_block, nb = (ido + bw - 1) / bw;
            REQUIRE(tb.first.size() == (ip - 1) * (bw + nb));
            for (std::size_t j = 1; j < ip; ++j) {
                row_err(site[2], tb.first.data() + (j - 1) * bw, tb.second.data() + (j - 1) * bw, w,
                        j, bw, 0);
                row_err(site[3], tb.first.data() + (ip - 1) * bw + (j - 1) * nb,
                        tb.second.data() + (ip - 1) * bw + (j - 1) * nb, w, j * bw, nb, 0);
            }
        } else if (!tb.first.empty()) {
            REQUIRE(tb.first.size() == (ip - 1) * ido);
            for (std::size_t j = 1; j < ip; ++j)
                row_err(site[4], tb.first.data() + (j - 1) * ido, tb.second.data() + (j - 1) * ido,
                        w, j * l1, ido, 0);
        }
        if (d.sched[p] == dif_fuse::f2head) {
            const std::size_t ip2 = d.radices[p + 1], ido2 = ido / ip2;
            const T* packed = d.packed_pair[p].data();
            std::size_t off = 0;
            for (std::size_t ac = 0; ac < ido / W; ++ac)
                for (std::size_t k = 1; k < ip; ++k, off += 2 * W)
                    row_err(site[5], packed + off, packed + off + W, w, k * l1, W, ac * W);
            for (std::size_t ac = 0; ac < ido2 / W; ++ac)
                for (std::size_t k = 1; k < ip2; ++k, off += 2 * W)
                    row_err(site[6], packed + off, packed + off + W, w, k * l1 * ip, W, ac * W);
        }
        l1 *= ip;
    }
}

// The recombine row of fill_recombine_tw and its error.
template<typename T>
std::vector<std::complex<T>> recombine_row(std::size_t N) {
    portable_trig::turns_memo memo;
    std::vector<std::complex<T>> out(N / 4 + 1);
    geom_twiddle_row_packed<T, true>(1, N, N / 4 + 1, out.data(), &memo);
    return out;
}

template<typename T>
void recombine_err(tw_err& e, const std::vector<std::complex<T>>& row,
                   const std::vector<exact_tw>& w) {
    row_err(e, reinterpret_cast<const T*>(row.data()), static_cast<const T*>(nullptr), w, 1,
            row.size(), 0);
}

template<typename T>
bool same_bits(T a, T b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

// Entry i of a row filled with its W-entry blocks bs entries apart sits at row_slot(i, bs) with
// the bits of entry i of the plain fill. The other slots keep their sentinel.
template<typename T>
void check_strided_row(std::size_t step, std::size_t den, std::size_t n, std::size_t bs,
                       portable_trig::turns_memo* memo) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr T sentinel = T(7);
    std::vector<T> are(n), aim(n), bre(n / W * bs + W, sentinel), bim(bre.size(), sentinel);
    geom_twiddle_row<T, true>(step, den, n, are.data(), aim.data(), memo);
    geom_twiddle_row<T, true>(step, den, n, bre.data(), bim.data(), memo, bs);
    std::size_t filled = 0;
    for (std::size_t j = 0; j < bre.size(); ++j)
        filled += !same_bits(bre[j], sentinel);
    CAPTURE(step, den, n, bs, memo != nullptr);
    CHECK(filled == n);
    for (std::size_t i = 0; i < n; ++i) {
        CAPTURE(i);
        REQUIRE(same_bits(bre[row_slot<W>(i, bs)], are[i]));
        REQUIRE(same_bits(bim[row_slot<W>(i, bs)], aim[i]));
    }
}

template<typename T>
void check_strided_rows() {
    constexpr std::size_t W = xsimd::batch<T>::size;
    portable_trig::turns_memo memo;
    for (const std::size_t n : {W - 1, W, 2 * W - 1, 2 * W, 5 * W + 3, 64 * W})
        for (const std::size_t bs : {W, 2 * W, 3 * W}) {
            check_strided_row<T>(3, 4096, n, bs, nullptr);  // pow2 circle, where the build has it
            check_strided_row<T>(11, 6720, n, bs, &memo);   // memo row view
            check_strided_row<T>(11, 6720, n, bs, nullptr); // series fold
        }
}

// The fused pair of a dif build holds chunk ac of row k of each of its two passes at
// ((ac * (ip - 1) + k - 1) * 2 + {0, 1}) * W, with the bits of the plain row. Returns the
// count of pairs checked.
template<typename T>
std::size_t check_packed_pairs(std::size_t N) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    const auto s = build_dif_twiddle_set<T>(N);
    portable_trig::turns_memo memo;
    std::size_t pairs = 0, lp = 1;
    for (std::size_t p = 0; p < s.radices.size(); lp *= s.radices[p], ++p) {
        if (s.sched[p] != dif_fuse::f2head)
            continue;
        ++pairs;
        const T* packed = s.packed_pair[p].data();
        const std::size_t ip1 = s.radices[p], ido1 = N / (lp * ip1);
        const std::size_t legs[2][3] = {{lp, ip1, ido1},
                                        {lp * ip1, s.radices[p + 1], ido1 / s.radices[p + 1]}};
        for (const auto& leg : legs) {
            const std::size_t step = leg[0], ip = leg[1], ido = leg[2];
            std::vector<T> re(ido), im(ido);
            for (std::size_t k = 1; k < ip; ++k) {
                geom_twiddle_row<T, true>(k * step, N, ido, re.data(), im.data(), &memo);
                for (std::size_t ac = 0; ac < ido / W; ++ac)
                    for (std::size_t l = 0; l < W; ++l) {
                        const T* const chunk = packed + (ac * (ip - 1) + k - 1) * 2 * W;
                        CAPTURE(N, p, ip, k, ac, l);
                        REQUIRE(same_bits(chunk[l], re[ac * W + l]));
                        REQUIRE(same_bits(chunk[W + l], im[ac * W + l]));
                    }
            }
            packed += ido / W * W * (ip - 1) * 2;
        }
    }
    return pairs;
}

} // namespace

// The tables of the r2c recombine row and of the f2head packed chunks (twiddle_row.hpp) carry
// no output of their own that a transform test sees closely: a defect of a few eps in one entry
// moves the transform error by far less than its bound. This test compares every entry with
// the exact twiddle in eps(T), against the bound entry_bound.
TEMPLATE_TEST_CASE("every twiddle table fill stays within the seeded-row error bound",
                   "[iterative_dif][twiddles][numerics]", float, double) {
    using T = TestType;
    tw_err site[7];
    for (const std::size_t N : {std::size_t{16}, std::size_t{100}, std::size_t{1000},
                                std::size_t{4096}, std::size_t{20000}, std::size_t{65536}})
        recombine_err(site[1], recombine_row<T>(N), exact_circle(N));
    // Sizes from 2100 to 65536 reach the blocked first pass, the plain passes and the f2head
    // chunks at W = 4 and 8.
    for (const std::size_t N : {std::size_t{2304}, std::size_t{4096}, std::size_t{5000},
                                std::size_t{8192}, std::size_t{20000}, std::size_t{65536}})
        check_dif_tables<T>(site, N);
    const double mu = entry_bound<T>();
    for (int s = 1; s <= 6; ++s) {
        const tw_err& e = site[s];
        std::printf("twiddle %s site %d: %zu rows, worst %.3f <= bound %.3f eps; %zu rows of 8 W "
                    "or more, quarters %.3f -> %.3f eps\n",
                    sizeof(T) == 4 ? "float" : "double", s, e.rows, e.worst, mu, e.long_rows,
                    e.first_quarter, e.last_quarter);
        INFO("site " << s << " worst " << e.worst << " eps, bound " << mu << ", quarters "
                     << e.first_quarter << " -> " << e.last_quarter);
        // An empty site is a defect of the sizes above, not a pass.
        REQUIRE(e.rows != 0);
        CHECK(within_bound(e, mu));
        CHECK(flat(e));
    }
}

// One planted defect per clause, each just past its edge. The recombine row of N = 4096 holds
// w^0 = 1 at entry 0 and w^1024 = -i at its last entry. Both are exact in T. So the error of a
// planted entry is the planted value.
TEMPLATE_TEST_CASE("the twiddle bound check fails on a defect just past each clause",
                   "[iterative_dif][twiddles][numerics]", float, double) {
    using T = TestType;
    constexpr std::size_t N = 4096, last = N / 4;
    const auto w = exact_circle(N);
    const auto row = recombine_row<T>(N);
    const double mu = entry_bound<T>(),
                 eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    tw_err clean;
    recombine_err(clean, row, w);
    REQUIRE(clean.long_rows == 1);
    REQUIRE(within_bound(clean, mu));
    REQUIRE(flat(clean));

    // Bound clause: entry 0 at 1.1 mu.
    auto bad = row;
    bad[0] = {T(1), static_cast<T>(1.1 * mu * eps)};
    tw_err b;
    recombine_err(b, bad, w);
    CHECK_FALSE(within_bound(b, mu));

    // Flatness clause: the last entry at the worst of the first quarter plus 1.1 eps.
    bad = row;
    bad[last] = {static_cast<T>((clean.first_quarter + 1.1) * eps), T(-1)};
    tw_err f;
    recombine_err(f, bad, w);
    CHECK_FALSE(flat(f));

    std::printf("twiddle %s control: one entry at %.3f eps fails the bound %.3f eps (%s); the "
                "last entry at %.3f eps fails flatness over the first quarter %.3f eps (%s), "
                "bound clause %s\n",
                sizeof(T) == 4 ? "float" : "double", b.worst, mu,
                within_bound(b, mu) ? "NOT FIRED" : "fired", f.last_quarter, clean.first_quarter,
                flat(f) ? "NOT FIRED" : "fired", within_bound(f, mu) ? "passes" : "fails too");
}

TEST_CASE("a strided row fill puts each block where the plain fill has it, same bits",
          "[iterative_dif][twiddles]") {
    check_strided_rows<float>();
    check_strided_rows<double>();
}

TEST_CASE("the fused pair tables are the plain rows in chunk order, same bits",
          "[iterative_dif][twiddles][fused]") {
    std::size_t pairs = 0;
    for (const std::size_t N : {std::size_t{4096}, std::size_t{32768}, std::size_t{65536},
                                std::size_t{131072}, std::size_t{262144}, std::size_t{25600}}) {
        pairs += check_packed_pairs<float>(N);
        pairs += check_packed_pairs<double>(N);
    }
    REQUIRE(pairs > 0); // the sizes above must carry fused pairs
}

TEST_CASE("iterative DIF matches the reference DFT: forced staged/first/last radix-32 chains",
          "[iterative_dif][emu-skip]") {
    // Radix 16 and 32 only join dif_radix_set under dif_wide_radices (>= 32 vector
    // registers), so every chain below is rejected by build_dif_twiddle_set on a
    // narrower build; skip rather than force an ISA this test cannot run under.
    if (poet::vector_register_count() < 32) {
        SKIP("radix 16/32 need dif_wide_radices (>= 32 vector registers)");
    }
    // Each chain forces a specific pass factoring so the staged first-pass split
    // (dif_staged_radix), the L1==1 first-pass fast path and the last pass's
    // lane-stage/row-split arm all get walked by a real forward+inverse-matching check.
    const std::pair<std::size_t, dif_factor_plan> chains[] = {
        {256, {8, 32}},   {256, {16, 16}},
        {1024, {8, 8, 16}}, {1024, {16, 8, 8}}, {1024, {32, 32}},
        {4096, {8, 8, 8, 8}}, {4096, {32, 16, 8}},
    };
    double worst = 0;
    std::size_t worst_n = 0;
    for (const auto& [N, plan] : chains) {
        CAPTURE(N);
        const double u = std::max({check_iterative_vs_reference<double, true>(N, &plan),
                                   check_iterative_vs_reference<double, false>(N, &plan),
                                   check_iterative_vs_reference<float, true>(N, &plan),
                                   check_iterative_vs_reference<float, false>(N, &plan)});
        if (u > worst) worst = u, worst_n = N;
    }
    WARN("worst forced chain: " << worst << " ulp of max|ref| at N=" << worst_n);
}

TEST_CASE("iterative DIF matches the reference DFT: forced in-place column form at np-2",
          "[iterative_dif][emu-skip]") {
    // R = vregs / 2 is the one radix whose in-place pass runs the column form (H = R / 2). The
    // last radix gives ido >= W and ido % W != 0, so the column loop and the masked tail both run.
    constexpr std::size_t R = poet::vector_register_count() / 2;
    constexpr std::size_t last = dif_wide_radices ? 25 : 11;
    constexpr std::size_t N = 5 * R * last;
    const dif_factor_plan plan{5, R, last};
    // Bit 1 is the np-2 pass: the rule of build_dif_twiddle_set must put it in place.
    REQUIRE((build_dif_twiddle_set<float>(N, &plan).ip_mask >> 1 & 1u) == 1u);
    REQUIRE((build_dif_twiddle_set<double>(N, &plan).ip_mask >> 1 & 1u) == 1u);
    check_iterative_vs_reference<float, true>(N, &plan);
    check_iterative_vs_reference<float, false>(N, &plan);
    check_iterative_vs_reference<double, true>(N, &plan);
    check_iterative_vs_reference<double, false>(N, &plan);
}

namespace {

// The packed tail rows of a last radix 4 and 16 at each batch width. A dif_last_packed change
// that adds or drops a row fails to compile here.
template <typename T, std::size_t IP>
constexpr std::size_t last_w = dif_last_batch<T, IP>::type::size;
template <typename T, std::size_t IP>
constexpr std::uint64_t packed_tail_rows =
    dif_last_packed_rows<T, IP, false>(dif_last_tail_seq<last_w<T, IP>>{});
static_assert(dif_last_packed<float, 4, 2, false> && !dif_last_packed<float, 4, 2, true>);
static_assert(packed_tail_rows<float, 4> == 0x4);
static_assert(packed_tail_rows<double, 4> == (last_w<double, 4> == 4 ? 0x6 : 0x2));
// Radix 16 splits 4 x 4 only with 3 * 4 + 6 = 18 vector registers, so 16-register tiers pack none.
constexpr bool split16 = poet::vector_register_count() >= 18;
static_assert(packed_tail_rows<float, 16> == (!split16                  ? 0x0
                                              : last_w<float, 16> == 16 ? 0x114
                                              : last_w<float, 16> == 8  ? 0x14
                                                                        : 0x4));
static_assert(packed_tail_rows<double, 16> == (!split16                  ? 0x0
                                               : last_w<double, 16> == 8 ? 0x16
                                               : last_w<double, 16> == 4 ? 0x6
                                                                         : 0x2));

using chain_list = std::initializer_list<std::pair<std::size_t, dif_factor_plan>>;

// True when one chain with last radix IP runs l1 % W as a packed tail at l1 in (3W, 4W] and
// another has a packed l1 % W above 4W, where the full blocks overlap: both sides of the bound.
template <typename T, std::size_t IP>
bool rem_tail_bounds(chain_list chains) {
    constexpr std::size_t W = last_w<T, IP>;
    bool in = false, above = false;
    for (const auto& [N, plan] : chains) {
        const std::size_t l1 = N / IP;
        if (plan[plan.count - 1] != IP || !(packed_tail_rows<T, IP> >> (l1 % W) & 1u))
            continue;
        in = in || (l1 > 3 * W && l1 <= 4 * W);
        above = above || l1 > 4 * W;
    }
    return in && above;
}

// Bit 1 of ip_mask is the second pass: the plan rule must put it in place.
void require_second_pass_in_place(chain_list chains) {
    for (const auto& [N, plan] : chains) {
        CAPTURE(N);
        REQUIRE((build_dif_twiddle_set<float>(N, &plan).ip_mask >> 1 & 1u) == 1u);
        REQUIRE((build_dif_twiddle_set<double>(N, &plan).ip_mask >> 1 & 1u) == 1u);
    }
}

void check_chains(chain_list chains) {
    for (const auto& [N, plan] : chains) {
        const std::size_t last_radix = plan[plan.count - 1];
        CAPTURE(N, last_radix);
        check_iterative_vs_reference<float, true>(N, &plan);
        check_iterative_vs_reference<float, false>(N, &plan);
        check_iterative_vs_reference<double, true>(N, &plan);
        check_iterative_vs_reference<double, false>(N, &plan);
    }
}

} // namespace

TEST_CASE("iterative DIF matches the reference DFT: forced packed last-pass tails, radix 2-8",
          "[iterative_dif]") {
    // No radix here needs 32 vector registers, so every tier runs these chains. A last radix 4
    // runs at W = 4 (2 at f64 on 128-bit tiers). l1 < W takes the packed leaf if l1 is a packed
    // row. l1 in (W, 4W] runs l1 % W as one packed tail if l1 % W is a packed row, else the
    // full blocks overlap. The last radices 2, 3, 4, 5 and 8 put the scale check on each emit.
    check_chains({
        {8, {2, 4}},
        {12, {3, 4}},
        {16, {4, 4}},
        {20, {5, 4}},
        {24, {2, 3, 4}},
        {40, {2, 5, 4}},
        {16, {8, 2}},
        {12, {4, 3}},
        {20, {4, 5}},
        {32, {4, 8}},
        {64, {8, 8}},
        {400, {2, 8, 5, 5}},
    });
    // The second pass runs in place with ido 10 to 27. With AVX its remainder column takes the
    // masked loop at remainders 1 to 7 (W = 8), 1 to 3 (W = 4) and 5, 9 and 11 (W = 16). SSE and
    // NEON take the b-outer tail.
    const chain_list masked = {
        {80, {2, 4, 5, 2}},  {88, {2, 4, 11}},       {96, {2, 4, 4, 3}},
        {112, {2, 4, 7, 2}}, {120, {2, 4, 5, 3}},    {168, {2, 4, 7, 3}},
        {200, {2, 4, 5, 5}}, {216, {2, 4, 3, 3, 3}}, {300, {4, 3, 5, 5}},
    };
    check_chains(masked);
    require_second_pass_in_place(masked);
    // l1 14 sits in (3W, 4W] at W = 4 and l1 7 at W = 2. l1 18 and 9 sit just above 4W.
    const chain_list rem_tail = {
        {56, {2, 7, 4}},
        {28, {7, 4}},
        {72, {2, 3, 3, 4}},
        {36, {3, 3, 4}},
    };
    check_chains(rem_tail);
    REQUIRE(rem_tail_bounds<float, 4>(rem_tail));
    REQUIRE(rem_tail_bounds<double, 4>(rem_tail));
}

TEST_CASE("iterative DIF matches the reference DFT: forced packed last-pass tails, radix 9-25",
          "[iterative_dif][emu-skip]") {
    if (poet::vector_register_count() < 32) {
        SKIP("radix 9/16/25 need dif_wide_radices (>= 32 vector registers)");
    }
    // A last radix 16 with l1 < W runs the packed power-of-two leaf (Rows = l1) if l1 is a packed
    // row. A last pass with W < l1 <= 4W runs l1 % W as one packed tail if l1 % W is a packed
    // row. The radix-8 pass of 5 x 8 x 25 runs in place with ido 25, so with AVX-512 its
    // remainder column takes the masked loop.
    check_chains({
        {32, {2, 16}},
        {64, {4, 16}},
        {128, {8, 16}},
        {36, {9, 4}},
        {72, {9, 2, 4}},
        {144, {3, 3, 16}},
        {160, {5, 2, 16}},
        {192, {3, 4, 16}},
        {288, {9, 2, 16}},
        {300, {4, 3, 25}},
        {320, {5, 4, 16}},
        {384, {3, 8, 16}},
        {1000, {5, 8, 25}},
    });
    // l1 50 (W = 16) and 25 (W = 8) sit in (3W, 4W] with AVX-512, l1 14 (W = 4) and 7 (W = 2)
    // with NEON. Above 4W, l1 66 runs a packed tail at W = 4, 8 and 16, and l1 25 at W = 2.
    const chain_list rem_tail = {
        {800, {2, 5, 5, 16}}, {400, {5, 5, 16}}, {1056, {2, 3, 11, 16}},
        {224, {2, 7, 16}},    {112, {7, 16}},
    };
    check_chains(rem_tail);
    REQUIRE(rem_tail_bounds<float, 16>(rem_tail));
    REQUIRE(rem_tail_bounds<double, 16>(rem_tail));
    const dif_factor_plan p1000{5, 8, 25};
    REQUIRE((build_dif_twiddle_set<float>(1000, &p1000).ip_mask >> 1 & 1u) == 1u);
    REQUIRE((build_dif_twiddle_set<double>(1000, &p1000).ip_mask >> 1 & 1u) == 1u);
}

TEST_CASE("the two-factor first-pass table fires on the L1D footprint",
          "[iterative_dif][twiddles]") {
    // 4*N*sizeof(T) + table against 3/4 of L1D. 64 points (2.8 KiB) stay flat on any host;
    // 4096 f64 (184 KiB) split on any L1D up to 245 KiB. Radix 8 only, so no wide-radix gate.
    const dif_factor_plan plan_64{8, 8};
    const dif_factor_plan plan_4096{8, 8, 8, 8};
    CHECK(build_dif_twiddle_set<double>(64, &plan_64).p0_block == 0);
    CHECK(build_dif_twiddle_set<double>(4096, &plan_4096).p0_block != 0);
}

TEST_CASE("the first-pass table admission counts the whole call against L1D",
          "[iterative_dif][twiddles]") {
    // 48 KiB L1D, 64-byte vectors, 32 registers. Each case moves one term of the rule: the
    // row_split staging and the middle rows (768, 1536, 800 against 720), the element size
    // (1408), the first radix (3, 4, 5 admitted, 7 and 8 not), a partial first-pass vector
    // (780), the streaming clause (4096, 64), both bounds and the guards (generic first
    // radix, empty plan).
    STATIC_REQUIRE(dif_row_split_bytes(32, 8, 8, 32) == 4096);
    STATIC_REQUIRE(dif_row_split_bytes(16, 8, 8, 32) == 2048);
    STATIC_REQUIRE(dif_row_split_bytes(8, 8, 8, 32) == 0);  // IP < 2W: no row_split form
    STATIC_REQUIRE(dif_row_split_bytes(32, 8, 8, 16) == 0); // 16 registers: no row_split form
    const auto blk = [](std::size_t N, const dif_factor_plan& p, std::size_t elem) {
        return dif_first_blocked(N, p, elem, 64 / elem, 32, 48 * 1024);
    };
    CHECK(blk(768, {3, 8, 32}, 8));          // 52736 B with 4096 B staging and 3584 B middle rows
    CHECK(blk(1536, {3, 16, 32}, 4));        // 52992 B
    CHECK(blk(800, {4, 8, 25}, 8));          // 50800 B, no staging
    CHECK(blk(1440, {5, 9, 32}, 4));         // 49920 B
    CHECK_FALSE(blk(720, {5, 9, 16}, 8));    // 47872 B
    CHECK_FALSE(blk(1408, {4, 11, 32}, 4));  // 48896 B, 256 B under the bound
    CHECK_FALSE(blk(784, {7, 7, 16}, 8));    // 51968 B at radix 7
    CHECK_FALSE(blk(768, {8, 3, 32}, 8));    // 52736 B at radix 8, not measured
    CHECK_FALSE(blk(780, {3, 4, 5, 13}, 8)); // 49712 B, ido0 = 260 is not a multiple of 8
    CHECK(blk(4096, {8, 8, 8, 8}, 8));
    CHECK_FALSE(blk(64, {8, 8}, 8));
    CHECK_FALSE(blk(6656, {13, 16, 32}, 8)); // the streaming clause fires; radix 13 is generic
    CHECK_FALSE(blk(64, dif_factor_plan{}, 8));
    // Both bounds are strict. 768 {3, 8, 32} counts 52736 B; 792 {11, 8, 9} streams
    // 4Ns + flat = 36864 B, 3/4 of 48 KiB.
    CHECK(dif_first_blocked(768, {3, 8, 32}, 8, 8, 32, 52735));
    CHECK_FALSE(dif_first_blocked(768, {3, 8, 32}, 8, 8, 32, 52736));
    CHECK_FALSE(blk(792, {11, 8, 9}, 8));
    CHECK(dif_first_blocked(792, {11, 8, 9}, 8, 8, 32, 49151));
    // 16 registers: no staging, so 768 {3, 8, 32} counts 48640 B.
    CHECK_FALSE(dif_first_blocked(768, {3, 8, 32}, 8, 8, 16, 48 * 1024));
    // Only the radix decides here: at N = 256 r, f64 {r, 8, 32} and an L1D of 8Ns, the
    // streaming clause counts 6Ns - 4096 B (under 3/4 L1D) and the call 8Ns + 3584 B.
    for (const std::size_t r : dif_candidate_radices) {
        INFO("first radix " << r);
        CHECK(dif_first_blocked(256 * r, {r, 8, 32}, 8, 8, 32, 64 * 256 * r) ==
              (r == 3 || r == 4 || r == 5));
    }
    // The plan build applies the rule at the host's L1D. 800 f64 {4, 8, 5, 5} fires on the
    // call clause only (51120 B; the streaming clause counts 35200 B) at 48 KiB. This check
    // discriminates the wiring only on a 48 KiB L1D host.
    const dif_factor_plan p800{4, 8, 5, 5};
    CHECK(blk(800, p800, 8));
    CHECK((build_dif_twiddle_set<double>(800, &p800).p0_block != 0) ==
          dif_first_blocked(800, p800, sizeof(double), xsimd::batch<double>::size,
                            poet::vector_register_count(), cpu_cache().l1d));
}

TEST_CASE("forced radix-32 chain check fires on a perturbed result (positive control)",
          "[iterative_dif]") {
    if (poet::vector_register_count() < 32) {
        SKIP("radix 16/32 need dif_wide_radices (>= 32 vector registers)");
    }
    constexpr std::size_t N = 1024;
    const dif_factor_plan plan{16, 8, 8};
    const auto x = make_input<double>(N);
    const auto ref = reference_dft<double, long double>(x, true);

    std::vector<std::complex<double>> got(x.begin(), x.end());
    const auto dtw = build_dif_twiddle_set<double>(N, &plan);
    std::vector<double> cc0re(N), cc0im(N), cc1re(N), cc1im(N);
    dif_dispatch<double>(true, got.data(), got.data(), N, cc0re.data(), cc0im.data(),
                        cc1re.data(), cc1im.data(), dtw);

    const double tol = fft_tol<double>(), bound = ulp_bound<double>(N);
    const double err_ok = relerrtwonorm(ref, got), ulp_ok = max_ulps(ref, got);
    INFO("unperturbed: relative L2 " << err_ok << " (tol " << tol << "), " << ulp_ok
                                     << " ulp (bound " << bound << ")");
    CHECK(err_ok <= tol);
    CHECK(ulp_ok <= bound);

    got[0] += std::complex<double>(1.0, 0.0);
    const double err_bad = relerrtwonorm(ref, got), ulp_bad = max_ulps(ref, got);
    INFO("perturbed: relative L2 " << err_bad << ", " << ulp_bad << " ulp");
    CHECK(err_bad > tol);
    CHECK(ulp_bad > bound);
}

TEST_CASE("col dif: first_src copy-in requires its own stride", "[iterative][col]") {
    const std::size_t N = 16;
    const auto dtw = build_dif_twiddle_set<double>(N, nullptr, false);
    std::vector<std::complex<double>> data(N * 4), src(N * 4);
    std::vector<double> cc0(N * 4), cc1(N * 4), cc2(N * 4), cc3(N * 4);
    REQUIRE_THROWS_AS(
        (col_dif_execute_ws<double, true>(data.data(), N, 4, 4, cc0.data(), cc1.data(),
                                          cc2.data(), cc3.data(), dtw, 1.0,
                                          src.data(), 0)),
        admiral::internal_error);
    REQUIRE_NOTHROW(
        (col_dif_execute_ws<double, true>(data.data(), N, 4, 4, cc0.data(), cc1.data(),
                                          cc2.data(), cc3.data(), dtw, 1.0, src.data(),
                                          4)));
}

TEST_CASE("a one-direction build carries only that direction's tape", "[iterative_dif][tape]") {
    for (const std::size_t N : {std::size_t{256}, std::size_t{1000}, std::size_t{1024}}) {
        const auto fwd = build_dif_twiddle_set<double>(N, nullptr, true, nullptr, true, false);
        REQUIRE_FALSE(fwd.tape[0].blk.empty());
        REQUIRE(fwd.tape[1].blk.empty());
        const auto inv = build_dif_twiddle_set<double>(N, nullptr, true, nullptr, false, true);
        REQUIRE(inv.tape[0].blk.empty());
        REQUIRE_FALSE(inv.tape[1].blk.empty());
        const auto both = build_dif_twiddle_set<double>(N);
        REQUIRE_FALSE(both.tape[0].blk.empty());
        REQUIRE_FALSE(both.tape[1].blk.empty());
    }
}

// The reference walks every index: digits k_i of lg (digit 0 fastest), then the fold of ph.
template<typename T>
std::vector<std::uint32_t> rowperm_by_digits(const dif_twiddle_set<T>& s) {
    const std::size_t K = s.radices.size() - 1;
    std::size_t n = 1;
    for (std::size_t i = 0; i < K; ++i) n *= s.radices[i];
    std::vector<std::uint32_t> out(n);
    for (std::size_t lg = 0; lg < n; ++lg) {
        std::size_t rest = lg, ph = 0, w = 1;
        for (std::size_t i = 0; i < K; ++i) {
            const bool in_place = (s.ip_mask >> i & 1u) != 0;
            const bool pair = in_place && s.sched[i] == dif_fuse::f2head;
            std::size_t r = s.radices[i];
            const bool reload = !pair && !dif_is_generic_radix(r) &&
                                butterfly_wants_reload(r, poet::vector_register_count());
            if (pair)
                r *= s.radices[++i];
            const std::size_t k = rest % r;
            rest /= r;
            if (in_place)
                ph = r * ph + (reload ? (k & 1u) * (r / 2u) + k / 2u : k);
            else
                ph += w * k;
            w *= r;
        }
        out[lg] = static_cast<std::uint32_t>(ph);
    }
    return out;
}

TEST_CASE("the row permutation is the digit fold of each row index", "[iterative_dif][rowperm]") {
    // The elected chain of every baked size and of sizes past the table, then the forced chain
    // of the np-2 column test, whose middle radix vregs / 2 is a reload radix in place.
    std::vector<std::size_t> sizes;
    for (std::size_t n = 2; n <= kDifElectedMaxN; ++n)
        if (dif_elected_size(n)) sizes.push_back(n);
    for (const std::size_t n : {std::size_t{8192}, std::size_t{16384}, std::size_t{46875},
                                std::size_t{65536}, std::size_t{100000}})
        sizes.push_back(n);
    constexpr std::size_t R = poet::vector_register_count() / 2;
    const std::size_t last = dif_wide_radices ? 25 : 11;
    const dif_factor_plan forced{5, R, last}, mixed{4, 5, 13, 4};
    std::size_t perms = 0, reload = 0, plain = 0, added = 0;
    const auto check = [&](const auto& s, std::size_t N) {
        CAPTURE(N, s.ip_mask);
        if (s.ip_mask == 0) {
            REQUIRE(s.rowperm.empty());
            return;
        }
        ++perms;
        const auto ref = rowperm_by_digits(s);
        REQUIRE(std::vector<std::uint32_t>(s.rowperm.begin(), s.rowperm.end()) == ref);
        for (std::size_t i = 1; i + 1 < s.radices.size(); ++i) {
            const bool in_place = (s.ip_mask >> i & 1u) != 0;
            const bool rl = butterfly_wants_reload(s.radices[i], poet::vector_register_count());
            reload += in_place && rl;
            plain += in_place && !rl;
            added += !in_place;
        }
    };
    for (const std::size_t N : sizes) {
        check(build_dif_twiddle_set<float>(N), N);
        check(build_dif_twiddle_set<double>(N), N);
    }
    check(build_dif_twiddle_set<float>(5 * R * last, &forced), 5 * R * last);
    check(build_dif_twiddle_set<double>(5 * R * last, &forced), 5 * R * last);
    check(build_dif_twiddle_set<float>(1040, &mixed), 1040);
    check(build_dif_twiddle_set<double>(1040, &mixed), 1040);
    // Each fold branch past digit 0 runs: an in-place reload digit, an in-place plain digit,
    // and a digit that adds w_i k_i at w_i > 1.
    INFO("tables " << perms << ", reload digits " << reload << ", plain " << plain
                   << ", added " << added);
    CHECK(perms > 0);
    CHECK(reload > 0);
    CHECK(plain > 0);
    CHECK(added > 0);
}

namespace {

// One plain pass by its definition, in long double: a radix-ip DFT of the rows, then the twiddle
// exp(-2 pi i k a / (ip ido)).
void reference_pass(std::vector<std::complex<long double>>& x, std::size_t l1, std::size_t ip,
                    std::size_t ido) {
    using C = std::complex<long double>;
    const std::size_t n = ip * ido;
    std::vector<C> w(n), y(x.size());
    for (std::size_t i = 0; i < n; ++i)
        w[i] = std::polar(1.0L, -2 * std::acos(-1.0L) * static_cast<long double>(i) /
                                    static_cast<long double>(n));
    for (std::size_t b = 0; b < l1; ++b)
        for (std::size_t k = 0; k < ip; ++k)
            for (std::size_t a = 0; a < ido; ++a) {
                C sum = 0;
                for (std::size_t j = 0; j < ip; ++j)
                    sum += w[j * k % ip * ido] * x[a + ido * (j + ip * b)];
                y[a + ido * (b + l1 * k)] = sum * w[k * a];
            }
    x = std::move(y);
}

template<typename T>
double pass_error(const std::vector<T>& re, const std::vector<T>& im,
                  const std::vector<std::complex<long double>>& ref) {
    long double num = 0, den = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        num += std::norm(std::complex<long double>(static_cast<long double>(re[i]),
                                                   static_cast<long double>(im[i])) -
                         ref[i]);
        den += std::norm(ref[i]);
    }
    return double(std::sqrt(num / den));
}

// Runs each fused step of the forward tape alone and compares it with the plain passes that it
// replaces. Returns the number of fused pairs.
template<typename T>
std::size_t check_fused_steps(std::size_t N) {
    const auto dtw = build_dif_twiddle_set<T>(N);
    const dif_rt<T> rt{nullptr, nullptr, T(1), &dtw};
    const auto x = make_input<T>(N);
    std::vector<T> sr(N), si(N);
    for (std::size_t i = 0; i < N; ++i) {
        sr[i] = x[i].real();
        si[i] = x[i].imag();
    }
    std::size_t pairs = 0;
    for (const auto& s : dtw.tape[0].blk) {
        if (dtw.sched[s.p] != dif_fuse::f2head)
            continue;
        ++pairs;
        std::vector<T> dr(N, std::numeric_limits<T>::quiet_NaN()), di = dr;
        s.fn(sr.data(), si.data(), dr.data(), di.data(), s, rt);
        std::vector<std::complex<long double>> ref(x.begin(), x.end());
        std::size_t l1 = s.l1, points = 1;
        for (std::size_t p = s.p; p < s.p + 2; ++p) {
            const std::size_t ip = dtw.radices[p];
            reference_pass(ref, l1, ip, N / (l1 * ip));
            l1 *= ip;
            points *= ip;
        }
        // Higham 2002, theorem 24.2: log2(points) eta, eta = mu + gamma_4 (sqrt(2) + mu), with
        // the twiddle error mu = 2u.
        const double u = double(std::numeric_limits<T>::epsilon()) / 2;
        const double bound = std::log2(double(points)) * (2 + 4 * std::sqrt(2.0)) * u;
        INFO("N " << N << ", pass " << s.p);
        CHECK(pass_error(dr, di, ref) <= bound);
        // Control: one lost element breaks the bound.
        dr[N / 2] = 0;
        CHECK(pass_error(dr, di, ref) > bound);
    }
    return pairs;
}

}  // namespace

TEMPLATE_TEST_CASE("a fused pass equals the plain passes that it replaces",
                   "[iterative_dif][fused]", float, double) {
    std::size_t pairs = 0;
    for (std::size_t N = 4096; N <= 131072; N *= 2)
        pairs += check_fused_steps<TestType>(N);
    CHECK(pairs > 0);
}
