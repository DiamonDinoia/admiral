#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>

#if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
#endif

#include "cxx_compat.hpp"

namespace admiral {
namespace detail {

// A T wider than long double is its own fold type, ct_dd below included.
template<typename T>
using ct_real_t = std::conditional_t<
    (std::numeric_limits<T>::digits > 64), T,
    std::conditional_t<(std::numeric_limits<T>::digits > 53), long double, double>>;

// The circle constants of a fold type. A fold type wider than long double specializes them.
template<typename F>
inline constexpr F ct_pi = detail::numbers::pi_v<F>;
template<typename F>
inline constexpr F ct_sqrt2 = detail::numbers::sqrt2_v<F>;

template<typename F>
struct ct_sincos_v {
    F s;
    F c;
};
using ct_sincos_t = ct_sincos_v<double>;

// A double-double, hi + lo with |lo| <= ulp(hi) / 2: the fold type of the engine's constants
// (ct_real_t<ct_dd> is ct_dd). Every operation is an error-free transformation (Dekker, Numer.
// Math. 18 (1971) 224), so one text folds the butterfly constants at compile time and builds
// the twiddle tables at run time, both to about 2^-100.
struct ct_dd {
    double hi = 0, lo = 0;
    ct_dd() = default;
    constexpr ct_dd(double h, double l) : hi(h), lo(l) {}
    // Exact: the integers the series and the folds use stay below 2^53.
    template<typename A,
             std::enable_if_t<std::is_integral_v<A> || std::is_same_v<A, double>, int> = 0>
    constexpr ct_dd(A a) : hi(static_cast<double>(a)) {}
};

// The engine TUs compile every inline body below under a fast-math flag (ADM_USE_FAST_MATH:
// /fp:fast on cl, -ffast-math on clang-cl), where the compensated sums and the error-free
// transforms collapse; on COFF the linker keeps the first COMDAT or linkonce_odr copy it
// meets, so a test or consumer TU that calls one of these bodies can run the fast-math copy.
// One pragma region keeps every instantiation on the precise model, so the linker's pick no
// longer changes the result. Constant evaluation folds precisely under any flag; only the
// runtime bodies need the region. fp_contract needs no treatment: the Dekker split it could
// break runs in constant evaluation only, and the runtime product spells std::fma explicitly.
// _MSC_VER covers clang-cl too: its engine TUs get -ffast-math and it emits linkonce_odr
// copies, the same hazard class as cl. gcc/clang on ELF hit the same hazard through the
// shared engine library and through inlining: their fold/dd copies do exist, and -ffast-math
// is free to reassociate an error-free transform away. The volatile round trips in the two
// sums pin each step to one double rounding on every compiler, so no codegen can collapse
// them.
ADM_FP_PRECISE_BEGIN

constexpr ct_dd dd_two_sum(double a, double b) {
    if (!ADM_IS_CONSTANT_EVALUATED()) {
        volatile double s0 = a + b;
        const double s = s0;
        volatile double bb0 = s - a;
        const double bb = bb0;
        volatile double sb0 = s - bb;
        const double sb = sb0;
        volatile double e10 = a - sb;
        const double e1 = e10;
        volatile double e20 = b - bb;
        const double e2 = e20;
        return {s, e1 + e2};
    }
    const double s = a + b, bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

constexpr ct_dd dd_fast_two_sum(double a, double b) {
    if (!ADM_IS_CONSTANT_EVALUATED()) {
        volatile double s0 = a + b;
        const double s = s0;
        volatile double t0 = s - a;
        const double t = t0;
        return {s, b - t};
    }
    const double s = a + b;
    return {s, b - (s - a)};
}

// Dekker's split at compile time, one fma at run time: -ffp-contract=fast fuses the split's
// multiply into ta - a and breaks it. The run time callers are the dd engine, which needs kFusedFma.
// Under -ffast-math (__FAST_MATH__) the compiler is free to split an explicit std::fma instead:
// the multiply it emits then rounds like p and the residual collapses to 0. That mode takes
// the Dekker split too, one volatile round trip per elementary op like dd_two_sum.
constexpr ct_dd dd_two_prod(double a, double b) {
    if (!ADM_IS_CONSTANT_EVALUATED()) {
#ifdef __FAST_MATH__
        constexpr double split = 0x1p27 + 1;
        volatile double ta0 = split * a;
        const double ta = ta0;
        volatile double tb0 = split * b;
        const double tb = tb0;
        volatile double da0 = ta - a;
        const double da = da0;
        volatile double db0 = tb - b;
        const double db = db0;
        volatile double ah0 = ta - da;
        const double ah = ah0;
        volatile double bh0 = tb - db;
        const double bh = bh0;
        volatile double al0 = a - ah;
        const double al = al0;
        volatile double bl0 = b - bh;
        const double bl = bl0;
        volatile double p0 = a * b;
        const double p = p0;
        // Every elementary op pins like dd_two_sum: a plain chain lets -ffast-math distribute
        // the four products back to (ah + al) * (bh + bl), and ah + al rebuilds a exactly, so
        // the residual collapses to 0.
        volatile double t10 = ah * bh;
        const double t1 = t10;
        volatile double t20 = ah * bl;
        const double t2 = t20;
        volatile double t30 = al * bh;
        const double t3 = t30;
        volatile double t40 = al * bl;
        const double t4 = t40;
        volatile double s10 = t1 - p;
        const double s1 = s10;
        volatile double s20 = s1 + t2;
        const double s2 = s20;
        volatile double s30 = s2 + t3;
        const double s3 = s30;
        volatile double s40 = s3 + t4;
        return {p, s40};
#else
        const double p = a * b;
        return {p, std::fma(a, b, -p)};
#endif
    }
    constexpr double split = 0x1p27 + 1;
    const double ta = split * a, ah = ta - (ta - a), al = a - ah;
    const double tb = split * b, bh = tb - (tb - b), bl = b - bh;
    const double p = a * b;
    return {p, ((ah * bh - p) + ah * bl + al * bh) + al * bl};
}

constexpr ct_dd operator-(ct_dd a) { return {-a.hi, -a.lo}; }

constexpr ct_dd operator+(ct_dd a, ct_dd b) {
    const ct_dd s = dd_two_sum(a.hi, b.hi), t = dd_two_sum(a.lo, b.lo);
    const ct_dd u = dd_fast_two_sum(s.hi, s.lo + t.hi);
    return dd_fast_two_sum(u.hi, u.lo + t.lo);
}

constexpr ct_dd operator-(ct_dd a, ct_dd b) { return a + -b; }

constexpr ct_dd operator*(ct_dd a, ct_dd b) {
    const ct_dd p = dd_two_prod(a.hi, b.hi);
    return dd_fast_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

constexpr ct_dd operator/(ct_dd a, ct_dd b) {
    const double q1 = a.hi / b.hi;
    const ct_dd r1 = a - b * q1;
    const double q2 = r1.hi / b.hi;
    const ct_dd r2 = r1 - b * q2;
    return dd_fast_two_sum(q1, q2) + r2.hi / b.hi;
}

constexpr ct_dd& operator+=(ct_dd& a, ct_dd b) { return a = a + b; }
constexpr ct_dd& operator*=(ct_dd& a, ct_dd b) { return a = a * b; }
constexpr bool operator<(ct_dd a, ct_dd b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
constexpr bool operator<=(ct_dd a, ct_dd b) { return !(b < a); }

template<>
inline constexpr ct_dd ct_pi<ct_dd>{0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53};
template<>
inline constexpr ct_dd ct_sqrt2<ct_dd>{0x1.6a09e667f3bcdp+0, -0x1.bdd3413b26456p-54};

}
}

template<>
struct std::numeric_limits<admiral::detail::ct_dd> {
    static constexpr bool is_specialized = true;
    static constexpr int digits = 104;
    static constexpr admiral::detail::ct_dd epsilon() { return {0x1p-104, 0}; }
};

namespace admiral {
namespace detail {

// The series and the octant fold below run at compile time through the consteval names; the
// double-double engine also runs them to build its twiddle tables.
template<typename F>
[[nodiscard]] constexpr ct_sincos_v<F> sincos_small_eval(F x) {
    const F x2 = x * x;
    // The break test doubles the term instead of halving epsilon: gcc's composite long double
    // reports epsilon at the smallest subnormal and epsilon / 2 then fails to constant-fold.
    const F eps = std::numeric_limits<F>::epsilon();
    F cterm = 1, csum = 1;
    F sterm = x, ssum = x;
    // The term index counts in integers, so `2k-1` and `2k+1` are exact by construction and the
    // loop cannot drift; 15 iterations covers binary128, the widest `F` any target carries.
    for (unsigned i = 1;; ++i) {
        const F k = static_cast<F>(i);
        cterm *= -x2 / ((2 * k - 1) * (2 * k));
        csum += cterm;
        sterm *= -x2 / ((2 * k) * (2 * k + 1));
        ssum += sterm;
        const F ca = cterm < 0 ? -cterm : cterm;
        const F sa = sterm < 0 ? -sterm : sterm;
        if (ca + ca <= eps && sa + sa <= eps) break;
    }
    return {ssum, csum};
}

// v to 106 bits. q is the 106-bit ulp of hi's binade: lo rounds to q, so F(hi) + F(lo) is exact.
// An F narrower than double rounds hi + lo to F. When the double sum drops lo entirely, one
// double bit flips toward lo first, so a value exactly on a float tie cannot round to even.
// ponytail: a value within one double ulp of a float tie, with the double sum different from hi,
// can still double-round; about one constant in 2^29. Round to odd on the double sum if that
// ever shows up in a failing constant.
template<typename F>
[[nodiscard]] constexpr F dd_round(ct_dd v) {
    if constexpr (std::numeric_limits<F>::digits < std::numeric_limits<double>::digits) {
        double sum = v.hi + v.lo;
        if (sum == v.hi && v.lo != 0) {
            sum += (v.lo > 0 ? 1.0 : -1.0) * (v.hi < 0 ? -v.hi : v.hi) * 0x1p-52;
        }
        return static_cast<F>(sum);
    } else {
        const double a = v.hi < 0 ? -v.hi : v.hi;
        double q = 0x1p-105;
        while (a != 0 && a < q * 0x1p105) q /= 2;
        while (a >= q * 0x1p106) q *= 2;
        const double tv = v.lo / q;
        if (!ADM_IS_CONSTANT_EVALUATED()) {
            volatile double t = tv;
            volatile double big = t < 0 ? -0x1p52 : 0x1p52;
            t = t + big;
            t = t - big;
            return F(v.hi) + F(double(t) * q);
        }
        const double t = tv, big = t < 0 ? -0x1p52 : 0x1p52;
        return F(v.hi) + F(((t + big) - big) * q);
    }
}

template <typename G>
[[nodiscard]] constexpr ct_sincos_v<G> sincos_octant_mix(std::size_t oct, const ct_sincos_v<G>& r) {
    // const, not constexpr: G's arithmetic must not be forced into constant evaluation.
    // ct_dd_plain's product runs std::fma, which is not a constant expression in clang.
    // A constexpr local here rejected every clang cell (CI E1/E3). The compile-time folds
    // (double, long double, ct_dd) still constant-fold this initializer.
    const G inv_sqrt2 = ct_sqrt2<G> / G(2);
    G bc = 0, bs = 0;
    switch (oct) {
        case 0: bc = 1;            bs = 0;            break;
        case 1: bc = inv_sqrt2;    bs = inv_sqrt2;    break;
        case 2: bc = 0;            bs = 1;            break;
        case 3: bc = -inv_sqrt2;   bs = inv_sqrt2;    break;
        case 4: bc = -1;           bs = 0;            break;
        case 5: bc = -inv_sqrt2;   bs = -inv_sqrt2;   break;
        case 6: bc = 0;            bs = -1;           break;
        default: bc = inv_sqrt2;   bs = -inv_sqrt2;   break;
    }
    return {bs * r.c + bc * r.s, bc * r.c - bs * r.s};
}

template <typename G>
[[nodiscard]] constexpr ct_sincos_v<G> sincos_turns_fold(bool conjugate, std::size_t num,
                                                         std::size_t den) {
    num %= den;
    if (conjugate && num != 0) num = den - num;
    const std::size_t oct = (8 * num) / den;
    const std::size_t rem = 8 * num - oct * den;
    const G res = static_cast<G>(rem) * (ct_pi<G> / (G(4) * static_cast<G>(den)));
    return sincos_octant_mix<G>(oct, sincos_small_eval<G>(res));
}

// Fallback fold for a narrow F where long double adds no precision (long double is double on
// MSVC and clang-cl, composite double-double on ppc64le). The Taylor tails accumulate in
// double with a compensated sum, the residual angle folds at ct_dd, and the octant fold sums
// in ct_dd before the value rounds to F. One fold stays inside the default constexpr step
// budget on the supported compilers; the ct_dd fold does not, hence the double fallback.
// ponytail: at run time the compensation carries the same volatile round trip as dd_two_sum,
// so -ffast-math cannot reassociate the Kahan sums away; constant evaluation keeps the plain
// sequence. The float_control region above pins the precise model on cl and clang-cl, the
// COFF compilers where a fast-math copy can out-select a test's own COMDAT copy.
constexpr void kahan_step(double term, double& sum, double& comp) {
    if (!ADM_IS_CONSTANT_EVALUATED()) {
        volatile double y0 = term - comp;
        const double y = y0;
        volatile double t0 = sum + y;
        const double t = t0;
        volatile double b0 = t - sum;
        const double b = b0;
        volatile double c0 = b - y;
        comp = c0;
        sum = t;
        return;
    }
    const double y = term - comp, t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

template<typename F>
[[nodiscard]] constexpr ct_sincos_v<F> sincos_turns_fold_dbl(bool conjugate, std::size_t num,
                                                             std::size_t den) {
    num %= den;
    if (conjugate && num != 0) num = den - num;
    const std::size_t oct = (8 * num) / den;
    const std::size_t rem = 8 * num - oct * den;
    // The residual angle rounds once at ct_dd: a double-folded ratio loses bits of the angle,
    // which land 1:1 in the sine.
    const ct_dd ratio =
        ct_dd{static_cast<double>(rem), 0.0} / ct_dd{4.0 * static_cast<double>(den), 0.0};
    const double res = dd_round<double>(ratio * ct_pi<ct_dd>);
    const double x2 = res * res;
    const double tiny = std::numeric_limits<double>::epsilon() / 2.0;
    double cterm = 1, csum = 0, ccomp = 0;
    double sterm = res, ssum = 0, scomp = 0;
    for (unsigned i = 1;; ++i) {
        const double k = static_cast<double>(i);
        cterm *= -x2 / ((2 * k - 1) * (2 * k));
        kahan_step(cterm, csum, ccomp);
        sterm *= -x2 / ((2 * k) * (2 * k + 1));
        kahan_step(sterm, ssum, scomp);
        const double ca = cterm < 0 ? -cterm : cterm;
        const double sa = sterm < 0 ? -sterm : sterm;
        if (ca <= tiny && sa <= tiny) break;
    }
    // The compensated sums carry their pending term in the negated compensation: s - comp is
    // the exact accumulated value.
    const ct_dd c = dd_two_sum(1.0, csum) - ct_dd{ccomp, 0.0};
    const ct_dd s = dd_two_sum(res, ssum) - ct_dd{scomp, 0.0};
    if (oct == 0) return {dd_round<F>(s), dd_round<F>(c)};
    if (oct == 2) return {dd_round<F>(c), dd_round<F>(-s)};
    if (oct == 4) return {dd_round<F>(-s), dd_round<F>(-c)};
    if (oct == 6) return {dd_round<F>(-c), dd_round<F>(s)};
    constexpr ct_dd inv_sqrt2 = ct_sqrt2<ct_dd> * ct_dd{0.5, 0.0};
    const ct_dd u = c + s, v = c - s;
    const ct_dd pu = inv_sqrt2 * u, pv = inv_sqrt2 * v;
    // oct 1: {u, v}, oct 3: {v, -u}, oct 5: {-u, -v}, oct 7: {-v, u}, all by sqrt2/2.
    switch (oct) {
        case 1: return {dd_round<F>(pu), dd_round<F>(pv)};
        case 3: return {dd_round<F>(pv), dd_round<F>(-pu)};
        case 5: return {dd_round<F>(-pu), dd_round<F>(-pv)};
        default: return {dd_round<F>(-pv), dd_round<F>(pu)};
    }
}

// The run-time long double can be narrower than the compile-time format: valgrind emulates
// x87 at 53 bits, and an x87 precision-control word can do the same on real hardware. One
// volatile probe separates the two: 1 + 2^-60 is representable at 64 bits and rounds to 1 at
// 53. The volatile sum keeps -ffast-math from reducing the test to tail != 0. The answer is
// cached once per process, the way plan.hpp's serial-line probe caches its topology read: an
// x87 precision-control flip mid-process is the only case the first answer misses, and no
// caller does that.
inline bool ld_full_precision() noexcept {
    static const bool full = [] {
        volatile long double one = 1.0L;
        volatile long double tail = 0x1p-60L;
        volatile long double sum = one + tail;
        return sum != one;
    }();
    return full;
}

// long double is a wide IEEE type (x86 80-bit, arm64 binary128): more bits and more range than
// double. The IBM composite long double reports is_iec559 with double's range.
inline constexpr bool kWideLongDouble = std::numeric_limits<long double>::is_iec559 &&
                                        std::numeric_limits<long double>::digits > 53 &&
                                        std::numeric_limits<long double>::max_exponent > 1024;

template<typename F>
[[nodiscard]] constexpr ct_sincos_v<F> sincos_turns_eval(bool conjugate, std::size_t num,
                                                         std::size_t den) {
    // gcc folds an F that is a pair of doubles (IBM double-double) only where the exact result
    // fits 106 bits (fold-const.cc, MODE_COMPOSITE_P), so that F folds at ct_dd. A double or
    // float constant folds at long double and rounds once to F where long double is a wide
    // IEEE type (x86 80-bit, arm64 binary128): a double-folded series plus the octant fold
    // lands 2-3 F-ulp off the true value, and that error sits in every twiddle table and
    // codelet constant built from these values. Everywhere else (long double is double or
    // composite) the compensated double fold takes over. long double and ct_dd constants run
    // their own series at their own fold precision.
    if constexpr (std::numeric_limits<F>::digits == 2 * std::numeric_limits<double>::digits) {
        const ct_sincos_v<ct_dd> w = sincos_turns_fold<ct_dd>(conjugate, num, den);
        return {dd_round<F>(w.s), dd_round<F>(w.c)};
    } else if constexpr (std::numeric_limits<F>::digits < 64 && kWideLongDouble) {
        // The max_exponent gate keeps the IBM composite long double (ppc64le) out: it reports
        // is_iec559 with double's range and folds no better than the dd route below. The probe
        // keeps a degraded run-time long double on that same fallback, so the fold holds its
        // one-2^-53 contract wherever it runs.
        if (!ADM_IS_CONSTANT_EVALUATED() && !ld_full_precision())
            return sincos_turns_fold_dbl<F>(conjugate, num, den);
        const ct_sincos_v<long double> w = sincos_turns_fold<long double>(conjugate, num, den);
        return {static_cast<F>(w.s), static_cast<F>(w.c)};
    } else if constexpr (std::numeric_limits<F>::digits < 64) {
        return sincos_turns_fold_dbl<F>(conjugate, num, den);
    } else {
        return sincos_turns_fold<F>(conjugate, num, den);
    }
}

ADM_FP_PRECISE_END

template<typename F = double>
[[nodiscard]] ADM_CONSTEVAL ct_sincos_v<F> ct_sincos_turns(bool conjugate, std::size_t num,
                                                           std::size_t den) {
    return sincos_turns_eval<F>(conjugate, num, den);
}

#ifdef ADM_TRIG_TEST_SHIM
// Test shim: models a platform CRT whose sin/cos are not correctly rounded (MSVC's are
// within about 1 ulp and its error is not zero-mean over a table). Each value moves one ulp
// away from zero, the coherent end of the +-1 ulp class: a per-argument mixed sign reproduces
// the memo-contract failure but cancels in the transform norm (measured both). x == 0 and
// v == 0 stay exact (every CRT returns sin 0 = 0 and cos 0 = 1). Used at the trig calls that
// feed twiddle values; test-only, compiled when the build defines ADM_TRIG_TEST_SHIM.
[[nodiscard]] inline double trig_test_shim(double x, double v) {
    if (v == 0.0 || x == 0.0) return v;
    return std::nextafter(v, v * 2.0);
}
#endif

// Exact root-of-unity classification of the stage-twiddle constants. Every twiddle the
// butterfly and granule arms special-case is one of the eight octant constants (rem == 0:
// the folded (s, c) is an exact {0, +-1, +-sqrt2/2} pair at every precision) or a generic
// angle (rem != 0). ct_root_form recomputes ct_sincos_turns' (oct, rem) split on integers,
// so the form is a pure function of the reduced (num, den); fold_form re-derives the same
// form from the folded pair through the arms' own FP conditions, in the arms' own order, so
// the two spellings agree on every root the fold can produce. test/kernels/test_ct_root.cpp
// sweeps the lattice over every shipped denominator; the consumers key their arms on the
// descriptor and carry no per-instantiation assert (a consumer-side static_assert pin was
// measured to renumber gcc rodata, so the lattice test is the pin).
enum class root_form { one, neg_one, neg_i, pos_i, diag, anti_diag, generic };

[[nodiscard]] constexpr root_form ct_root_form(std::size_t num, std::size_t den, bool conj) {
    num %= den;
    if (conj && num != 0) num = den - num;
    const std::size_t oct = (8 * num) / den;
    const std::size_t rem = 8 * num - oct * den;
    if (rem != 0) return root_form::generic;
    root_form form = root_form::generic;
    switch (oct) {
        case 0: form = root_form::one; break;
        case 1: form = root_form::diag; break;
        case 2: form = root_form::pos_i; break;
        case 3: form = root_form::anti_diag; break;
        case 4: form = root_form::neg_one; break;
        case 5: form = root_form::diag; break;
        case 6: form = root_form::neg_i; break;
        default: form = root_form::anti_diag; break;
    }
#ifdef ADM_CT_ROOT_POISON
    // Positive-control seam for the WILL_FAIL twin (kernels/test_ct_root.cpp): swaps the two
    // diagonal classes, so the lattice's fold-agreement check must fail. Never defined in a
    // shipped build.
    if (form == root_form::diag) return root_form::anti_diag;
    if (form == root_form::anti_diag) return root_form::diag;
#endif
    return form;
}

template<std::size_t Num, std::size_t Den, bool Conj>
[[nodiscard]] ADM_CONSTEVAL root_form ct_root() {
    return ct_root_form(Num, Den, Conj);
}

template<typename F>
[[nodiscard]] constexpr root_form fold_form(ct_sincos_v<F> w) {
    if (w.s == 0 && w.c == 1) return root_form::one;
    if (w.s == 0 && w.c == -1) return root_form::neg_one;
    if (w.c == 0 && w.s == -1) return root_form::neg_i;
    if (w.c == 0 && w.s == 1) return root_form::pos_i;
    if (w.c == w.s) return root_form::diag;
    if (w.c == -w.s) return root_form::anti_diag;
    return root_form::generic;
}

[[nodiscard]] constexpr std::pair<std::size_t, std::size_t> coprime_split(std::size_t n) noexcept {
    for (std::size_t a = 2; a * a <= n; ++a)
        if (n % a == 0 && std::gcd(a, n / a) == 1) return {n / a, a};
    return {0, 0};
}

[[nodiscard]] constexpr std::size_t smallest_radix(std::size_t N) {
    if (N % 4 == 0) return 4;
    if (N % 2 == 0) return 2;
    if (N % 3 == 0) return 3;
    if (N % 5 == 0) return 5;
    if (N % 7 == 0) return 7;
    if (N % 11 == 0) return 11;
    return N;
}

[[nodiscard]] constexpr std::size_t codelet_radix(std::size_t N) {
    if (N == 60) return 5;
    if (N == 32) return 8;
    return smallest_radix(N);
}

template<typename T>
[[nodiscard]] ADM_CONSTEVAL std::size_t codelet_radix_for(std::size_t N) {
    if (N == 54 && std::is_same_v<T, float>) return 6;
    return codelet_radix(N);
}

[[nodiscard]] constexpr bool ct_is_prime(std::size_t n) {
    if (n < 2) return false;
    for (std::size_t d = 2; d * d <= n; ++d)
        if (n % d == 0) return false;
    return true;
}

[[nodiscard]] constexpr std::size_t ct_mul_mod(std::size_t a, std::size_t b, std::size_t m) {
    if constexpr (sizeof(std::size_t) <= 4) {
        // a * b is too large for a 32-bit size_t when m > 65536: the residues reach
        // m - 1 and (m - 1)^2 >= 2^32 (p = 65537 puts m - 1 at exactly 2^32 mod 2^32 = 0).
        // Multiply in 64 bits so the residue is correct.
        return width_cast<std::size_t>((std::uint64_t{a} * b) % m);
    }
    // Keep the old form on 64-bit targets: same value, and a constexpr evaluator
    // counts the same steps as before (apple-clang 16.4 hits its step limit in
    // make_rader_bhat<97U> when the op sequence changes).
    return (a * b) % m;
}

[[nodiscard]] constexpr std::size_t ct_powmod(std::size_t base, std::size_t exp, std::size_t m) {
    std::size_t result = 1 % m;
    base %= m;
    for (; exp != 0; exp >>= 1) {
        if (exp & 1) result = ct_mul_mod(result, base, m);
        base = ct_mul_mod(base, base, m);
    }
    return result;
}

[[nodiscard]] constexpr std::size_t ct_primitive_root(std::size_t p) {
    const std::size_t phi = p - 1;
    // Prime factors of phi, once: the per-candidate test then costs one powmod per
    // factor, not a scan over every q <= phi.
    std::size_t fac[16] = {};
    std::size_t nfac = 0;
    std::size_t x = phi;
    for (std::size_t q = 2; q * q <= x; ++q) {
        if (x % q != 0) continue;
        fac[nfac++] = q;
        while (x % q == 0) x /= q;
    }
    if (x > 1) fac[nfac++] = x;
    for (std::size_t g = 2; g < p; ++g) {
        bool ok = true;
        for (std::size_t i = 0; i < nfac; ++i) {
            if (ct_powmod(g, phi / fac[i], p) == 1) { ok = false; break; }
        }
        if (ok) return g;
    }
    return 0;
}

// The exact word x word -> high-word product the turns reduce and powmod_table need, which
// ISO C++ does not name at 64 bits: 64-bit MSVC gets __umulh (x64 and ARM64), the GNU compilers
// their 128-bit type (cxx_compat.hpp's shape), and 32-bit words the long long product ISO C++
// names.
[[nodiscard]] inline std::size_t mul_hi(std::size_t a, std::size_t b) {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_ARM64))
    return static_cast<std::size_t>(__umulh(a, b));
#elif defined(__SIZEOF_INT128__)
    __extension__ typedef unsigned __int128 u128;
    return static_cast<std::size_t>((static_cast<u128>(a) * b) >> (sizeof(std::size_t) * 8));
#else
    static_assert(sizeof(std::size_t) <= 4, "64-bit words need __int128 or __umulh");
    return static_cast<std::size_t>(
        (static_cast<unsigned long long>(a) * b) >> (sizeof(std::size_t) * 8));
#endif
}

// out[q] = g^q mod p for q < L, the Rader permutation of both engines. For p < 2^32 the product
// fits one word and mu = floor(2^64/p)+1 estimates its quotient to at most one above the true
// one, so one correction returns the exact residue at multiply cost. Larger mods and 32-bit
// words keep the divide. Four interleaved chains, g^q = g^(q-4) g^4, break the serial
// multiply-reduce dependency, so the table costs reduce throughput, not reduce latency.
inline void powmod_table(std::size_t g, std::size_t p, std::size_t* out, std::size_t L) {
    const std::size_t mu = (sizeof(std::size_t) == 8 && std::uint64_t{p} < (std::uint64_t{1} << 32))
                               ? ~std::size_t{0} / p + 1
                               : 0;
    const auto mul_mod = [p, mu](std::size_t a, std::size_t b) {
        if (mu == 0) return ct_mul_mod(a, b, p);
        const std::size_t prod = a * b;
        std::size_t q = mul_hi(prod, mu);
        if (q != 0) --q;  // q <= true quotient, so the residue below needs no wrap
        const std::size_t r = prod - q * p;
        return r >= p ? r - p : r;
    };
    constexpr std::size_t K = 4;
    if (L == 0) return;
    out[0] = 1 % p;
    for (std::size_t q = 1; q < L && q < K; ++q) out[q] = mul_mod(out[q - 1], g);
    if (L <= K) return;
    const std::size_t gk = mul_mod(out[K - 1], g);
    for (std::size_t q = K; q < L; ++q) out[q] = mul_mod(out[q - K], gk);
}

[[nodiscard]] constexpr bool is_rader_prime(std::size_t N) {
    return N > 13 && ct_is_prime(N);
}

[[nodiscard]] constexpr bool butterfly_wants_reload(std::size_t IP, std::size_t vregs) {
    return detail::has_single_bit(IP) && IP >= 4 && 2u * IP >= vregs;
}

// Stack bytes of the row_split staging grid of the terminal radix IP (dif_pass_last_block) at
// W lanes of an elem-byte scalar, 0 when IP takes another terminal form.
[[nodiscard]] constexpr std::size_t dif_row_split_bytes(std::size_t IP, std::size_t W,
                                                        std::size_t elem, std::size_t vregs) {
    return detail::has_single_bit(IP) && IP >= 2 * W && butterfly_wants_reload(IP, vregs) &&
                   vregs >= 32
               ? 2 * IP * W * elem
               : 0;
}

inline constexpr double kRegUsableFraction = 0.75;

[[nodiscard]] constexpr std::size_t usable_vector_regs(std::size_t vregs) {
    return static_cast<std::size_t>(static_cast<double>(vregs) * kRegUsableFraction);
}

}
}
