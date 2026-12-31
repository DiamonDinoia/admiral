#include <admiral/admiral.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

namespace {

double distance(const std::vector<std::complex<double>>& a,
                const std::vector<std::complex<double>>& b) {
    double d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
    return d;
}

}

int main() {
    // [doc:quickstart]
    const std::size_t n = 1024;
    std::vector<std::complex<double>> x(n), y(n);
    admiral::plan<double> p(n);

    for (std::size_t j = 0; j < n; ++j)
        x[j] = {std::cos(0.1 * double(j)), 0.0};

    p.forward(x.data(), y.data());
    p.inverse(y, 1.0 / double(n));
    // [doc:quickstart-end]
    double err = distance(x, y);

    // [doc:one-shot]
    admiral::forward<double>(x, y);
    admiral::inverse<double>(y, y, {}, 1.0 / double(n));
    // [doc:one-shot-end]
    err = std::max(err, distance(x, y));

    // [doc:multi-dimensional]
    const std::size_t n0 = 64, n1 = 48;
    std::vector<std::complex<double>> a(n0 * n1);
    admiral::plan<double> p2({n0, n1});

    for (std::size_t i = 0; i < n0; ++i)
        for (std::size_t j = 0; j < n1; ++j)
            a[i * n1 + j] = {double(i), double(j)};

    p2.forward(a);
    // [doc:multi-dimensional-end]
    p2.inverse(a, 1.0 / double(n0 * n1));
    for (std::size_t i = 0; i < n0; ++i)
        for (std::size_t j = 0; j < n1; ++j)
            err =
                std::max(err, std::abs(a[i * n1 + j] - std::complex<double>{double(i), double(j)}));

    // [doc:threads]
    admiral::options opts;
    opts.nthreads = 8;
    admiral::plan<double> p3({128, 128, 128}, opts);
    // [doc:threads-end]
    std::vector<std::complex<double>> b(p3.size(), 1.0);
    p3.forward(b);
    err = std::max(err, std::abs(b[0] - double(p3.size())) / double(p3.size()));

    if (err > 1e-10) {
        std::fprintf(stderr, "quickstart failed: err=%g\n", err);
        return 1;
    }
    return 0;
}
