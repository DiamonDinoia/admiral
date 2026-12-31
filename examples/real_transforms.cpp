#include <admiral/admiral.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

int main() {
    // [doc:real]
    const std::size_t n = 512;
    admiral::plan_r2c<double> p(n);
    std::vector<double> x(n);
    std::vector<std::complex<double>> y(p.cplx_size());

    for (std::size_t j = 0; j < n; ++j)
        x[j] = std::sin(0.1 * double(j));

    p.forward(x, y);
    p.inverse(y, x, 1.0 / double(n));
    // [doc:real-end]
    double err = 0;
    for (std::size_t j = 0; j < n; ++j)
        err = std::max(err, std::abs(x[j] - std::sin(0.1 * double(j))));

    // [doc:real-multi-dimensional]
    const std::size_t n0 = 64, n1 = 100;
    admiral::plan_r2c<double> p2({n0, n1});
    std::vector<double> a(n0 * n1, 1.0);
    std::vector<std::complex<double>> b(n0 * (n1 / 2 + 1));

    p2.forward(a, b);
    p2.inverse(b, a, 1.0 / double(n0 * n1));
    // [doc:real-multi-dimensional-end]
    for (const double v : a) err = std::max(err, std::abs(v - 1.0));

    // [doc:real-batch]
    const std::size_t howmany = 10;
    admiral::plan_r2c<double> rows(n, howmany, n, n / 2 + 1);
    std::vector<double> in(howmany * n, 1.0);
    std::vector<std::complex<double>> out(howmany * (n / 2 + 1));

    rows.forward(in, out);
    // [doc:real-batch-end]
    for (std::size_t t = 0; t < howmany; ++t)
        err = std::max(err, std::abs(out[t * (n / 2 + 1)] - double(n)));

    if (err > 1e-12) {
        std::fprintf(stderr, "real transforms failed: err=%g\n", err);
        return 1;
    }
    return 0;
}
