#include <admiral/admiral.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    // [doc:dct]
    const std::size_t n = 256;
    std::vector<double> x(n), y(n);
    admiral::plan_r2r<double> dct(n, admiral::r2r_kind::dct2);

    for (std::size_t j = 0; j < n; ++j)
        x[j] = std::cos(0.05 * double(j));

    dct.forward(x, y);
    dct.inverse(y, y, 1.0 / double(2 * n));
    // [doc:dct-end]
    double err = 0;
    for (std::size_t j = 0; j < n; ++j) err = std::max(err, std::abs(x[j] - y[j]));

    // [doc:dct-axis]
    const std::size_t rows = 8, cols = 5;
    std::vector<double> a(rows * n * cols, 1.0);
    admiral::plan_r2r<double> middle(n, admiral::r2r_kind::dct2, rows, {}, cols);

    middle.forward(a, a);
    // [doc:dct-axis-end]
    for (std::size_t i = 0; i < a.size(); ++i)
        err = std::max(err, std::abs(a[i] - (i / cols % n == 0 ? double(2 * n) : 0.0)));

    if (err > 1e-11) {
        std::fprintf(stderr, "cosine transforms failed: err=%g\n", err);
        return 1;
    }
    return 0;
}
