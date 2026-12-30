// Normwise error of admiral transforms against a reference of higher precision, the measurement
// of scripts/normwise_ab.py.
//
//   normwise              reads "TYPE SHAPE DIR SEED" lines on stdin, one transform each, and
//                         writes "TYPE SHAPE DIR SEED E". TYPE is f32, f64 or f80 (long double),
//                         SHAPE is n or n0xn1[x...], DIR is F (forward), I (inverse, fct = 1 / N)
//                         or R (r2c forward). E = ||y - y_ref||_2 / ||y_ref||_2 in units of
//                         u = eps / 2 of TYPE.
//   normwise selfcheck    tests the reference: the recursive DFT against the naive DFT, and
//                         the __float128 twiddles against exact values.
//
// The reference is long double for f32 and f64 and __float128 for f80. Its twiddles reduce the
// index to a quadrant in integers. The DFT splits n = n1 n2 recursively (n1 the largest divisor
// <= sqrt n), so its error grows as u_ref log n. A prime length runs the naive sum.
// Input: Gaussian, from (SEED, N), the same for every build of this file. Buffers are
// 4096-aligned plus 64 bytes as in test/digest/digest.cpp: some routes depend on the alignment.
// ADM_NORMWISE_PLANT=noise adds an error of norm u ||y||_2 to the output, swap swaps its first
// and last element: the planted defects of scripts/normwise_ab_control.sh.
#include <admiral/admiral.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using f128 = __float128;

template<typename R>
struct cx {
    R re, im;
};
template<typename R>
cx<R> operator*(cx<R> a, cx<R> b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

// sin and cos of x in [0, pi / 2]. long double takes libm; __float128 sums the Taylor series
// to the term below 2^-120.
void sincos_ref(long double x, long double& s, long double& c) {
    s = std::sin(x);
    c = std::cos(x);
}
void sincos_ref(f128 x, f128& s, f128& c) {
    const f128 x2 = x * x;
    f128 ts = x, tc = 1;
    s = 0;
    c = 0;
    for (int k = 1; k < 40; k += 2) {
        s += ts;
        c += tc;
        ts = -ts * x2 / f128((k + 1) * (k + 2));
        tc = -tc * x2 / f128(k * (k + 1));
    }
}
template<typename R>
R pi_ref() {
    if constexpr (std::is_same_v<R, f128>) // a triple double, error 2^-162
        return f128(0x1.921fb54442d18p+1) + f128(0x1.1a62633145c07p-53) +
               f128(-0x1.f1976b7ed8fbcp-109);
    else
        return 3.141592653589793238462643383279502884L;
}

// y[k] = sum_j x[j] w^(j k), w = exp(sign 2 pi i / n).
template<typename R>
struct ref_dft {
    std::size_t n;
    std::vector<cx<R>> w; // w[m] = exp(sign 2 pi i m / n)

    ref_dft(std::size_t len, int sign) : n(len), w(len) {
        for (std::size_t m = 0; m < n; ++m) {
            const std::size_t q = 4 * m / n, r = 4 * m - q * n;
            R s, c;
            sincos_ref(pi_ref<R>() / 2 * (R(r) / R(n)), s, c);
            const R cc[4] = {c, -s, -c, s}, ss[4] = {s, c, -s, -c};
            w[m] = {cc[q], R(sign) * ss[q]};
        }
    }
    static std::size_t split(std::size_t m) {
        std::size_t d = 1;
        for (std::size_t f = 2; f * f <= m; ++f)
            if (m % f == 0)
                d = f;
        return d;
    }
    // out[k] = sum_j in[j * is] w^(j k n / m), m divides n.
    void run(const cx<R>* in, std::size_t is, cx<R>* out, std::size_t m, bool naive) const {
        const std::size_t step = n / m, m1 = naive ? 1 : split(m);
        if (m1 == 1) {
            for (std::size_t k = 0; k < m; ++k) {
                cx<R> acc{0, 0};
                for (std::size_t j = 0; j < m; ++j) {
                    const cx<R> t = in[j * is] * w[(j * k % m) * step];
                    acc.re += t.re;
                    acc.im += t.im;
                }
                out[k] = acc;
            }
            return;
        }
        const std::size_t m2 = m / m1;
        std::vector<cx<R>> a(m), t(m1 > m2 ? m1 : m2);
        for (std::size_t j2 = 0; j2 < m2; ++j2) {
            run(in + j2 * is, is * m2, t.data(), m1, false);
            for (std::size_t k1 = 0; k1 < m1; ++k1)
                a[k1 * m2 + j2] = t[k1] * w[(j2 * k1 % m) * step];
        }
        for (std::size_t k1 = 0; k1 < m1; ++k1) {
            run(a.data() + k1 * m2, 1, t.data(), m2, false);
            for (std::size_t k2 = 0; k2 < m2; ++k2)
                out[k1 + m1 * k2] = t[k2];
        }
    }
};

// The DFT of every axis of the row-major array x, last axis first.
template<typename R>
void ref_nd(std::vector<cx<R>>& x, const std::vector<std::size_t>& shape, int sign) {
    std::size_t inner = 1;
    for (std::size_t a = shape.size(); a-- > 0;) {
        const std::size_t len = shape[a], outer = x.size() / (len * inner);
        const ref_dft<R> d(len, sign);
        std::vector<cx<R>> out(len);
        for (std::size_t o = 0; o < outer; ++o)
            for (std::size_t i = 0; i < inner; ++i) {
                cx<R>* line = x.data() + o * len * inner + i;
                d.run(line, inner, out.data(), len, false);
                for (std::size_t k = 0; k < len; ++k)
                    line[k * inner] = out[k];
            }
        inner *= len;
    }
}

template<typename T>
struct pinned {
    void* base = nullptr;
    T* p = nullptr;
    explicit pinned(std::size_t n) {
        if (::posix_memalign(&base, 4096, n * sizeof(T) + 64) != 0)
            throw std::bad_alloc{};
        p = static_cast<T*>(static_cast<void*>(static_cast<char*>(base) + 64));
    }
    ~pinned() { std::free(base); }
    pinned(const pinned&) = delete;
    pinned& operator=(const pinned&) = delete;
};

template<typename T>
using ref_t = std::conditional_t<std::is_same_v<T, long double>, f128, long double>;

template<typename T>
double run_case(const std::vector<std::size_t>& shape, char dir, unsigned seed, const char* plant) {
    using R = ref_t<T>;
    std::size_t N = 1;
    for (const std::size_t s : shape)
        N *= s;
    const bool real = dir == 'R';
    const std::size_t nout = real ? N / shape.back() * (shape.back() / 2 + 1) : N;

    std::mt19937_64 g(0x9E3779B97F4A7C15ull * (seed + 1) + N);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<cx<R>> x(N);
    pinned<std::complex<T>> io(N);
    pinned<T> rin(N);
    for (std::size_t i = 0; i < N; ++i) {
        const T re = T(nd(g)), im = real ? T(0) : T(nd(g));
        x[i] = {R(re), R(im)};
        io.p[i] = {re, im};
        rin.p[i] = re;
    }

    admiral::options o;
    o.nthreads = 1;
    o.eff = admiral::effort::estimate;
    const admiral::span<const std::size_t> ext(shape.data(), shape.size());
    R scale = 1;
    if (real) {
        admiral::plan_r2c<T>(ext, o).forward(rin.p, io.p);
    } else if (dir == 'F') {
        admiral::plan<T>(ext, o).forward(io.p);
    } else {
        const T fct = T(1) / T(N);
        admiral::plan<T>(ext, o).inverse(io.p, fct);
        scale = R(fct);
    }
    ref_nd(x, shape, dir == 'I' ? +1 : -1);

    const R u = R(std::numeric_limits<T>::epsilon()) / 2;
    std::vector<cx<R>> y(nout), yr(nout);
    const std::size_t h = shape.back(), hr = real ? h / 2 + 1 : h;
    for (std::size_t r = 0; r < N / h; ++r)
        for (std::size_t k = 0; k < hr; ++k) {
            y[r * hr + k] = {R(io.p[r * hr + k].real()), R(io.p[r * hr + k].imag())};
            yr[r * hr + k] = {x[r * h + k].re * scale, x[r * h + k].im * scale};
        }
    if (!std::strcmp(plant, "noise")) { // add e with ||e||_2 = u ||y||_2 on average
        R ny = 0;
        for (const auto& v : y)
            ny += v.re * v.re + v.im * v.im;
        const R s = u * R(std::sqrt(static_cast<long double>(ny / R(2 * nout))));
        std::mt19937_64 gp(seed);
        std::normal_distribution<double> np(0.0, 1.0);
        for (auto& v : y) {
            v.re += R(np(gp)) * s;
            v.im += R(np(gp)) * s;
        }
    } else if (!std::strcmp(plant, "swap")) {
        using std::swap;
        swap(y.front(), y.back());
    }
    R num = 0, den = 0;
    for (std::size_t k = 0; k < nout; ++k) {
        const R dr = y[k].re - yr[k].re, di = y[k].im - yr[k].im;
        num += dr * dr + di * di;
        den += yr[k].re * yr[k].re + yr[k].im * yr[k].im;
    }
    return double(std::sqrt(static_cast<long double>(num / den)) / static_cast<long double>(u));
}

template<typename R>
int selfcheck(const char* name, R tol_units, std::size_t nmax) {
    int bad = 0;
    const R ur = std::is_same_v<R, f128> ? R(0x1p-113) : R(0x1p-64);
    for (const std::size_t n : {6u, 64u, 120u, 194u, 1000u, 2048u, 2018u, 3063u, 4096u}) {
        if (n > nmax)
            continue;
        std::mt19937_64 g(n);
        std::normal_distribution<double> nd;
        std::vector<cx<R>> x(n), a(n), b(n);
        for (auto& v : x)
            v = {R(nd(g)), R(nd(g))};
        for (const int sign : {-1, +1}) {
            const ref_dft<R> d(n, sign);
            d.run(x.data(), 1, a.data(), n, false);
            d.run(x.data(), 1, b.data(), n, true);
            R num = 0, den = 0;
            for (std::size_t k = 0; k < n; ++k) {
                num += (a[k].re - b[k].re) * (a[k].re - b[k].re) +
                       (a[k].im - b[k].im) * (a[k].im - b[k].im);
                den += b[k].re * b[k].re + b[k].im * b[k].im;
            }
            const R e = R(std::sqrt(static_cast<long double>(num / den))) / ur;
            std::printf("selfcheck %s n=%zu sign=%+d split=%zu: |recursive - naive| / |naive| = "
                        "%.3g u_ref (limit %.0f)\n",
                        name, n, sign, ref_dft<R>::split(n), double(e), double(tol_units));
            bad += !(e <= tol_units);
        }
    }
    // Exact values: w_12^1 = (sqrt3 / 2, 1 / 2), w_12^2 = (1 / 2, sqrt3 / 2), w_8^1 = (r, r),
    // r^2 = 1 / 2. They test pi and the series to the precision of R.
    const ref_dft<R> w12(12, +1), w8(8, +1);
    const R dev[3] = {w12.w[1].im - R(0.5), w12.w[2].re - R(0.5), w8.w[1].re * w8.w[1].re - R(0.5)};
    for (int i = 0; i < 3; ++i) {
        const R e = (dev[i] < 0 ? -dev[i] : dev[i]) / ur;
        std::printf("selfcheck %s exact twiddle %d: |w - exact| = %.3g u_ref (limit 4)\n", name, i,
                    double(e));
        bad += !(e <= 4);
    }
    return bad;
}

std::vector<std::size_t> parse_shape(const std::string& s) {
    std::vector<std::size_t> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, 'x'))
        v.push_back(std::stoul(t));
    return v;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "selfcheck")) {
        // limit 64 = sqrt(4096): the error of the naive sum grows as sqrt(n) u_ref.
        const int bad = selfcheck<long double>("long double", 64, 4096) +
                        selfcheck<f128>("__float128", 64, 1024);
        std::printf(
            "selfcheck %s: the reference agrees with the naive DFT and the exact twiddles\n",
            bad ? "FAIL" : "PASS");
        return bad != 0;
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: normwise < cases, or normwise selfcheck\n");
        return 2;
    }
    const char* env = std::getenv("ADM_NORMWISE_PLANT");
    const char* plant = env ? env : "";
    std::string line;
    std::size_t cases = 0;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string t, sh;
        char dir = 0;
        unsigned seed = 0;
        if (!(ss >> t >> sh >> dir >> seed) || (t != "f32" && t != "f64" && t != "f80") ||
            (dir != 'F' && dir != 'I' && dir != 'R')) {
            std::fprintf(stderr, "normwise: bad line '%s'\n", line.c_str());
            return 2;
        }
        const auto shape = parse_shape(sh);
        const double e = t == "f32"   ? run_case<float>(shape, dir, seed, plant)
                         : t == "f64" ? run_case<double>(shape, dir, seed, plant)
                                      : run_case<long double>(shape, dir, seed, plant);
        std::printf("%s %s %c %u %.9g\n", t.c_str(), sh.c_str(), dir, seed, e);
        ++cases;
    }
    if (cases == 0) {
        std::fprintf(stderr, "normwise: no cases on stdin\n");
        return 2;
    }
    return std::fflush(stdout) != 0;
}
