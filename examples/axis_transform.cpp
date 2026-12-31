#include <admiral/admiral.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

int main() {
    const std::size_t rows = 128, cols = 96;
    std::vector<std::complex<double>> a(rows * cols), b(rows * cols);
    for (std::size_t i = 0; i < a.size(); ++i)
        a[i] = {std::sin(0.01 * double(i)), std::cos(0.03 * double(i))};
    b = a;

    // [doc:axis]
    admiral::axis_plan<double> down({rows, cols}, 0, true);
    admiral::axis_plan<double> across({rows, cols}, 1, true);

    down.execute(a.data(), {}, {});
    across.execute(a.data(), {}, {});
    // [doc:axis-end]

    admiral::plan<double> full({rows, cols});
    full.forward(b);

    double err = 0;
    for (std::size_t i = 0; i < a.size(); ++i) err = std::max(err, std::abs(a[i] - b[i]));

    // [doc:box]
    const std::size_t lo[] = {0, 16}, hi[] = {rows, 32};
    down.execute(a.data(), lo, hi); // columns 16 to 31 only
    // [doc:box-end]
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 32; j < cols; ++j)
            err = std::max(err, std::abs(a[i * cols + j] - b[i * cols + j]));

    if (err > 1e-10) {
        std::fprintf(stderr, "axis chain != full plan: err=%g\n", err);
        return 1;
    }
    return 0;
}
