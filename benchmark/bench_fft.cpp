#include <admiral/admiral.hpp>
#include <admiral/detail/math.hpp>
#include <admiral/detail/plan.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <ducc0/fft/fft.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <nanobench.h>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bench_harness.hpp"

using namespace bench;
using admiral::span;

namespace {

template<typename T>
std::vector<std::complex<T>> ducc0_forward_fft(const std::vector<std::complex<T>>& input,
                                               size_t nthreads = 1) {
    using namespace ducc0;

    const size_t N = input.size();
    std::vector<std::complex<T>> output(N);

    detail_fft::shape_t shape = {N};
    auto in_view = detail_mav::cfmav<std::complex<T>>(input.data(), shape);
    auto out_view = detail_mav::vfmav<std::complex<T>>(output.data(), shape);

    detail_fft::c2c(in_view, out_view, {0}, true, T(1), nthreads);

    return output;
}

template<typename T>
std::vector<std::complex<T>> ducc0_inverse_fft(const std::vector<std::complex<T>>& input,
                                               size_t nthreads = 1) {
    using namespace ducc0;

    const size_t N = input.size();
    std::vector<std::complex<T>> output(N);

    detail_fft::shape_t shape = {N};
    auto in_view = detail_mav::cfmav<std::complex<T>>(input.data(), shape);
    auto out_view = detail_mav::vfmav<std::complex<T>>(output.data(), shape);

    detail_fft::c2c(in_view, out_view, {0}, false, T(1) / T(N), nthreads);

    return output;
}

template<typename T>
std::vector<std::complex<double>>
reference_forward_dft(const std::vector<std::complex<T>>& in) {
    const std::size_t N = in.size();
    std::vector<std::complex<double>> out(N);
    constexpr double two_pi = 2.0 * admiral::detail::numbers::pi_v<double>;
    for (std::size_t k = 0; k < N; ++k) {
        std::complex<double> acc{0.0, 0.0};
        for (std::size_t n = 0; n < N; ++n) {
            const double ang = -two_pi * static_cast<double>((k * n) % N) / static_cast<double>(N);
            acc += std::complex<double>(static_cast<double>(in[n].real()),
                                        static_cast<double>(in[n].imag()))
                 * std::complex<double>(std::cos(ang), std::sin(ang));
        }
        out[k] = acc;
    }
    return out;
}

constexpr std::size_t kNaiveRefMaxN = 65536;

template<typename T>
double l2_rel_error(const std::vector<std::complex<T>>& got,
                    const std::vector<std::complex<double>>& ref) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double dr = static_cast<double>(got[i].real()) - ref[i].real();
        const double di = static_cast<double>(got[i].imag()) - ref[i].imag();
        num += dr * dr + di * di;
        den += ref[i].real() * ref[i].real() + ref[i].imag() * ref[i].imag();
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

struct BenchmarkResult {
    size_t size;
    std::string type;
    std::string prec;
    double fft_fwd_ms;
    double fft_rt_ms;
    double ducc0_fwd_ms;
    double ducc0_rt_ms;

    double fwd_ratio() const { return fft_fwd_ms / ducc0_fwd_ms; }
    double rt_ratio() const { return fft_rt_ms / ducc0_rt_ms; }

    bool is_power_of_2() const {
        return admiral::detail::has_single_bit(size);
    }

    bool is_prime() const { return admiral::detail::ct_is_prime(size); }

    std::string category() const {
        if (is_power_of_2()) return "Power-of-2";
        if (is_prime()) return "Prime";
        return "Composite";
    }
};

std::vector<BenchmarkResult> all_results;

template<typename Func>
double time_execution(const char* name, Func&& func) {
    ankerl::nanobench::Bench b;
    b.output(nullptr);
    b.warmup(10);
    b.run(name, std::forward<Func>(func));
    return b.results().back().median(ankerl::nanobench::Result::Measure::elapsed) * 1e3;
}

std::vector<std::size_t> parse_size_list(const std::string& s) {
    std::vector<std::size_t> sizes;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) comma = s.size();
        if (comma != pos) {
            const std::string item = s.substr(pos, comma - pos);
            const size_t dash = item.find('-');
            if (dash == std::string::npos || dash == 0) {
                sizes.push_back(std::stoul(item));
            } else {
                for (std::size_t n = std::stoul(item.substr(0, dash));
                     n <= std::stoul(item.substr(dash + 1)); ++n)
                    sizes.push_back(n);
            }
        }
        pos = comma + 1;
    }
    return sizes;
}

std::vector<std::vector<std::size_t>> parse_nd_shape_list(const std::string& s) {
    std::vector<std::vector<std::size_t>> shapes;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) comma = s.size();
        const std::string tok = s.substr(pos, comma - pos);
        if (!tok.empty()) {
            std::vector<std::size_t> shape;
            size_t p = 0;
            while (p < tok.size()) {
                size_t x = tok.find('x', p);
                if (x == std::string::npos) x = tok.size();
                shape.push_back(std::stoul(tok.substr(p, x - p)));
                p = x + 1;
            }
            shapes.push_back(std::move(shape));
        }
        pos = comma + 1;
    }
    return shapes;
}

template<typename T>
void benchmark_size(size_t N, const std::string& type) {
    std::vector<std::complex<T>> data(N);
    for (size_t i = 0; i < N; ++i) {
        data[i] = std::complex<T>(std::sin(T(i) * T(0.1)), std::cos(T(i) * T(0.1)));
    }

    admiral::plan<T> fwd_plan(N);
    admiral::plan<T> inv_plan(N);

    std::vector<std::complex<T>> fft_output(N);
    double fft_fwd_time = time_execution("fft_fwd", [&]() {
        std::copy(data.begin(), data.end(), fft_output.begin());
        fwd_plan.forward(span(fft_output));
        ankerl::nanobench::doNotOptimizeAway(fft_output.data());
    });

    std::vector<std::complex<T>> fft_temp1(N);
    double fft_rt_time = time_execution("fft_rt", [&]() {
        std::copy(data.begin(), data.end(), fft_temp1.begin());
        fwd_plan.forward(span(fft_temp1));
        inv_plan.inverse(span(fft_temp1), T(1) / T(N));
        ankerl::nanobench::doNotOptimizeAway(fft_temp1.data());
    });

    double ducc0_fwd_time = time_execution("ducc0_fwd", [&]() {
        auto result = ducc0_forward_fft<T>(data);
        ankerl::nanobench::doNotOptimizeAway(result.data());
    });

    double ducc0_rt_time = time_execution("ducc0_rt", [&]() {
        auto fwd = ducc0_forward_fft<T>(data);
        auto inv = ducc0_inverse_fft<T>(fwd);
        ankerl::nanobench::doNotOptimizeAway(inv.data());
    });

    BenchmarkResult result;
    result.size = N;
    result.type = type;
    result.prec = (sizeof(T) == 4) ? "f32" : "f64";
    result.fft_fwd_ms = fft_fwd_time;
    result.fft_rt_ms = fft_rt_time;
    result.ducc0_fwd_ms = ducc0_fwd_time;
    result.ducc0_rt_ms = ducc0_rt_time;
    all_results.push_back(result);

    std::cout << std::setw(6) << N << " "
              << std::setw(5) << result.prec << " "
              << std::setw(12) << type << " | "
              << std::setw(11) << std::fixed << std::setprecision(4) << fft_fwd_time << " ms | "
              << std::setw(11) << fft_rt_time << " ms | "
              << std::setw(11) << ducc0_fwd_time << " ms | "
              << std::setw(11) << ducc0_rt_time << " ms | "
              << std::setw(9) << std::setprecision(2) << result.fwd_ratio() << "x | "
              << std::setw(9) << result.rt_ratio() << "x\n";
}

struct CategoryStats {
    std::string name;
    size_t count;
    double avg_fwd_ratio;
    double avg_rt_ratio;
    double min_fwd_ratio;
    double max_fwd_ratio;
    double min_rt_ratio;
    double max_rt_ratio;
};

CategoryStats compute_category_stats(const std::string& category, const std::string& prec) {
    CategoryStats stats;
    stats.name = category;
    stats.count = 0;

    std::vector<double> fwd_ratios, rt_ratios;

    for (const auto& result : all_results) {
        if (result.category() == category && result.prec == prec) {
            fwd_ratios.push_back(result.fwd_ratio());
            rt_ratios.push_back(result.rt_ratio());
            stats.count++;
        }
    }

    if (stats.count == 0) return stats;

    const auto mean = [](const std::vector<double>& v) {
        return std::reduce(v.begin(), v.end()) / static_cast<double>(v.size());
    };
    stats.avg_fwd_ratio = mean(fwd_ratios);
    stats.avg_rt_ratio = mean(rt_ratios);

    const auto [fmin, fmax] = std::minmax_element(fwd_ratios.begin(), fwd_ratios.end());
    const auto [rmin, rmax] = std::minmax_element(rt_ratios.begin(), rt_ratios.end());
    stats.min_fwd_ratio = *fmin;
    stats.max_fwd_ratio = *fmax;
    stats.min_rt_ratio = *rmin;
    stats.max_rt_ratio = *rmax;

    return stats;
}

void print_performance_report() {
    std::cout << "\n\n";
    std::cout << "=======================================================================\n";
    std::cout << "                         PERFORMANCE REPORT                            \n";
    std::cout << "=======================================================================\n\n";

    for (const char* prec : {"f64", "f32"}) {
        std::vector<const BenchmarkResult*> rs;
        for (const auto& r : all_results) if (r.prec == prec) rs.push_back(&r);
        if (rs.empty()) continue;

        const char* prec_name = (std::string(prec) == "f64") ? "double" : "float";

        double total_fwd_ratio = 0.0, total_rt_ratio = 0.0;
        for (const auto* r : rs) {
            total_fwd_ratio += r->fwd_ratio();
            total_rt_ratio += r->rt_ratio();
        }

        std::cout << "Overall Summary [" << prec_name << "]:\n";
        std::cout << "  Total benchmarks: " << rs.size() << "\n";
        std::cout << "  Average forward ratio: " << std::fixed << std::setprecision(2)
                  << (total_fwd_ratio / static_cast<double>(rs.size())) << "x\n";
        std::cout << "  Average forward+inverse ratio: "
                  << (total_rt_ratio / static_cast<double>(rs.size())) << "x\n";
        std::cout << "\n";

        std::cout << "Performance by Category [" << prec_name << "]:\n";
        std::cout << "-----------------------------------------------------------------------\n";
        std::cout << std::setw(15) << "Category" << " | "
                  << std::setw(6) << "Count" << " | "
                  << "Forward Ratio (fft/ducc0) | "
                  << "Fwd+Inv Ratio (fft/ducc0)\n";
        std::cout << std::setw(15) << "" << " | "
                  << std::setw(6) << "" << " | "
                  << "Avg    Min    Max           | "
                  << "Avg    Min    Max\n";
        std::cout << "-----------------------------------------------------------------------\n";

        for (const auto& cat : {"Power-of-2", "Prime", "Composite"}) {
            auto stats = compute_category_stats(cat, prec);
            if (stats.count == 0) continue;

            std::cout << std::setw(15) << stats.name << " | "
                      << std::setw(6) << stats.count << " | "
                      << std::setw(5) << std::setprecision(2) << stats.avg_fwd_ratio << "x "
                      << std::setw(5) << stats.min_fwd_ratio << "x "
                      << std::setw(5) << stats.max_fwd_ratio << "x       | "
                      << std::setw(5) << stats.avg_rt_ratio << "x "
                      << std::setw(5) << stats.min_rt_ratio << "x "
                      << std::setw(5) << stats.max_rt_ratio << "x\n";
        }
        std::cout << "\n";

        std::vector<BenchmarkResult> ducc0_wins;
        for (const auto* r : rs) if (r->fwd_ratio() > 1.0) ducc0_wins.push_back(*r);
        if (!ducc0_wins.empty()) {
            std::sort(ducc0_wins.begin(), ducc0_wins.end(),
                      [](const auto& a, const auto& b) { return a.fwd_ratio() > b.fwd_ratio(); });
            std::cout << "ducc0 faster [" << prec_name << "] (forward FFT):\n";
            for (size_t i = 0; i < std::min(size_t(8), ducc0_wins.size()); ++i) {
                const auto& r = ducc0_wins[i];
                std::cout << "  Size " << std::setw(6) << r.size
                          << " (" << std::setw(12) << r.type << "): "
                          << std::setprecision(2) << r.fwd_ratio() << "x\n";
            }
            std::cout << "\n";
        } else {
            std::cout << "ducc0 faster [" << prec_name << "]: NONE, fft wins every size.\n\n";
        }
    }

    std::cout << "=======================================================================\n";
    std::cout << "\nInterpretation:\n";
    std::cout << "  - Ratio = fft time / ducc0 time\n";
    std::cout << "  - Ratio > 1.0: ducc0 is faster (fft takes more time)\n";
    std::cout << "  - Ratio < 1.0: fft is faster\n";
    std::cout << "  - Power-of-2: ducc0 excels with radix-2 optimizations\n";
    std::cout << "  - Prime: More level playing field, both use similar methods\n";
    std::cout << "  - Composite: Performance depends on factorization\n";
}

// Tier A/B driver (D1): out-of-place forward timing through the public plan<T> on 64-byte
// buffers, no copy in the timed loop, estimate effort, the serial large-route line pinned so
// large cells do not race their own probe. --extra=P spins P% longer in the timed region: the
// calibration control of a receipt (band [1.07, 1.13] for --extra=10).
template<typename T>
static std::complex<T>* alloc64(std::size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 64, n * sizeof(std::complex<T>)) != 0) std::exit(2);
    return static_cast<std::complex<T>*>(p);
}

template<typename T>
int profile_single_size(const std::vector<std::size_t>& shape, long iters, std::size_t nt,
                        double extra) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    admiral::detail::large_route_serial_override_scope pin(
        admiral::detail::kLargeRouteSerialF64Bytes, admiral::detail::kLargeRouteSerialF32Bytes);
    admiral::options o;
    o.nthreads = nt;
    o.eff = admiral::effort::estimate;
    admiral::plan<T> plan(admiral::span<const std::size_t>(shape.data(), shape.size()), o);
    auto* src = alloc64<T>(n);
    auto* dst = alloc64<T>(n);
    for (std::size_t i = 0; i < n; ++i) {
        src[i] = std::complex<T>(std::sin(T(i) * T(0.1)), std::cos(T(i) * T(0.1)));
        dst[i] = {};
    }
    plan.forward(src, dst);
    auto loop = [&] {
        auto t0 = std::chrono::steady_clock::now();
        for (long i = 0; i < iters; ++i) plan.forward(src, dst);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    double t_loop = 0;
    if (extra > 0) t_loop = loop();  // warm loop measures t
    auto t0 = std::chrono::steady_clock::now();
    for (long i = 0; i < iters; ++i) plan.forward(src, dst);
    if (extra > 0) {
        double spin = extra / 100.0 * t_loop;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() <
               (t_loop + spin)) {}
    }
    double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("per_call_us=%.6f\n", total / static_cast<double>(iters) * 1e6);
    volatile T sink = dst[n / 2].real();
    (void)sink;
    std::free(src);
    std::free(dst);
    return 0;
}

template<typename T>
constexpr double peak_flops_per_cycle() {
    return 2.0 * static_cast<double>(xsimd::batch<T>::size) * 2.0;
}

inline double fft_flops(std::size_t N) {
    return 5.0 * static_cast<double>(N) * std::log2(static_cast<double>(N));
}

template<typename T>
bool compare_min_of_n(std::size_t N, int reps, long inner, int nthreads = 1, int adm_nthreads = 1) {
    const double tol = default_accuracy_tol<T>();
    const std::size_t nt = static_cast<std::size_t>(nthreads);
    const std::size_t adm_nt =
        admiral::detail::resolve_nthreads(static_cast<std::size_t>(adm_nthreads));
    std::vector<std::complex<T>> data(N);
    for (std::size_t i = 0; i < N; ++i)
        data[i] = std::complex<T>(std::sin(T(i) * T(0.1)), std::cos(T(i) * T(0.1)));

    admiral::detail::plan_impl<T> fwd_plan(N, true, adm_nt);
    admiral::detail::plan_impl<T> inv_plan(N, false, adm_nt);
    // The round trip divides by N, as ducc0 does.
    const T inv_scale = admiral::detail::inv_extent<T>(N);
    std::vector<std::complex<T>> buf(N);

    std::copy(data.begin(), data.end(), buf.begin());
    fwd_plan.execute(span(buf));
    double l2err;
    if (N <= kNaiveRefMaxN) {
        l2err = l2_rel_error<T>(buf, reference_forward_dft<T>(data));
    } else {
        std::vector<std::complex<T>> rt(buf.begin(), buf.end());
        inv_plan.execute(span(rt), inv_scale);
        std::vector<std::complex<double>> ref_d(N);
        for (std::size_t i = 0; i < N; ++i)
            ref_d[i] = std::complex<double>(static_cast<double>(data[i].real()),
                                            static_cast<double>(data[i].imag()));
        l2err = l2_rel_error<T>(rt, ref_d);
    }
    if (!(l2err <= tol)) {
        std::cout << "CMP size=" << std::setw(5) << N
                  << " prec=" << ((sizeof(T) == 4) ? "f32" : "f64")
                  << " l2err=" << std::scientific << std::setprecision(2) << l2err
                  << " tol=" << tol << std::defaultfloat
                  << "  <== FAIL (inaccurate, not timed)\n";
        return false;
    }
    std::vector<std::complex<double>> gated_fwd(N);
    for (std::size_t i = 0; i < N; ++i)
        gated_fwd[i] = std::complex<double>(static_cast<double>(buf[i].real()),
                                            static_cast<double>(buf[i].imag()));

    volatile T sink = T(0);
    const NbStat fft_fwd = nb_measure("fft_fwd", reps, inner, [&]() {
        std::copy(data.begin(), data.end(), buf.begin());
        fwd_plan.execute(span(buf));
        sink += buf[N / 2].real();
    });
    const NbStat fft_rt = nb_measure("fft_rt", reps, inner, [&]() {
        std::copy(data.begin(), data.end(), buf.begin());
        fwd_plan.execute(span(buf));
        inv_plan.execute(span(buf), inv_scale);
        sink += buf[N / 2].real();
    });
    const NbStat ducc_fwd = nb_measure("ducc_fwd", reps, inner, [&]() {
        auto out = ducc0_forward_fft<T>(data, nt);
        sink += out[N / 2].real();
    });
    const NbStat ducc_rt = nb_measure("ducc_rt", reps, inner, [&]() {
        auto fwd = ducc0_forward_fft<T>(data, nt);
        auto inv = ducc0_inverse_fft<T>(fwd, nt);
        sink += inv[N / 2].real();
    });
#ifdef ADM_BENCH_FFTW
    fftw_c2c<T> fftw(N, nthreads);
    const double fftw_l2 = (N <= kNaiveRefMaxN)
        ? l2_rel_error<T>(fftw.forward(data), reference_forward_dft<T>(data))
        : l2_rel_error<T>(fftw.forward(data), gated_fwd);
    const bool fftw_ok = fftw_l2 <= tol;
    NbStat fftw_fwd{0, 0, 0, 0}, fftw_rt{0, 0, 0, 0};
    if (fftw_ok) {
        fftw_fwd = nb_measure("fftw_fwd", reps, inner, [&]() { sink += fftw.forward(data)[N / 2].real(); });
        fftw_rt  = nb_measure("fftw_rt",  reps, inner, [&]() { sink += fftw.roundtrip(data)[N / 2].real(); });
    }
#endif
    (void)sink;

    const bool use_cyc = nthreads == 1 && adm_nt == 1
                      && fft_fwd.cyc > 0.0 && ducc_fwd.cyc > 0.0
                      && fft_rt.cyc > 0.0 && ducc_rt.cyc > 0.0;
    const double fwd_ratio = use_cyc ? fft_fwd.cyc / ducc_fwd.cyc : fft_fwd.us / ducc_fwd.us;
    const double rt_ratio = use_cyc ? fft_rt.cyc / ducc_rt.cyc : fft_rt.us / ducc_rt.us;
    const char* metric = use_cyc ? "cyc" : "wall";
    const double max_err =
        std::max(std::max(fft_fwd.err, fft_rt.err), std::max(ducc_fwd.err, ducc_rt.err));
    const bool unstable = max_err > bench::kStableMdape;
    const bool lose = !(fwd_ratio < 1.0 && rt_ratio < 1.0);

    const double flops = fft_flops(N);
    const double fft_gflops = flops / (fft_fwd.us * 1e3);
    const double ducc_gflops = flops / (ducc_fwd.us * 1e3);
    constexpr double peak = peak_flops_per_cycle<T>();
    const double fft_fpc = use_cyc ? flops / fft_fwd.cyc : 0.0;
    const double ducc_fpc = use_cyc ? flops / ducc_fwd.cyc : 0.0;

    std::cout << "CMP size=" << std::setw(5) << N << " prec=" << ((sizeof(T) == 4) ? "f32" : "f64")
              << " m=" << metric << " adm_t=" << adm_nt << std::fixed
              << " fft_fwd_us=" << std::setprecision(4) << std::setw(10) << fft_fwd.us
              << " ducc_fwd_us=" << std::setw(10) << ducc_fwd.us
              << " fwd_ratio=" << std::setprecision(3) << std::setw(7) << fwd_ratio
              << " | fft_rt_us=" << std::setprecision(4) << std::setw(10) << fft_rt.us
              << " ducc_rt_us=" << std::setw(10) << ducc_rt.us
              << " rt_ratio=" << std::setprecision(3) << std::setw(7) << rt_ratio
              << " err=" << std::setprecision(1) << std::setw(4) << (max_err * 100.0) << "%"
              << " l2err=" << std::scientific << std::setprecision(1) << l2err << std::defaultfloat
              << std::setprecision(2) << " || fft_GFLOPS=" << std::setw(7) << fft_gflops
              << " ducc_GFLOPS=" << std::setw(7) << ducc_gflops;
    if (use_cyc) {
        std::cout << " fft_f/c=" << std::setw(5) << fft_fpc
                  << "(" << std::setprecision(0) << std::setw(3) << (100.0 * fft_fpc / peak) << "%pk)"
                  << std::setprecision(2) << " ducc_f/c=" << std::setw(5) << ducc_fpc
                  << "(" << std::setprecision(0) << std::setw(3) << (100.0 * ducc_fpc / peak) << "%pk)";
    }
    std::cout << (unstable ? "  <== UNSTABLE" : "")
              << (lose ? "  <== LOSE" : "")
              << "\n";
#ifdef ADM_BENCH_FFTW
    if (fftw_ok) {
        const bool ucf = use_cyc && fft_fwd.cyc > 0.0 && fftw_fwd.cyc > 0.0
                       && fft_rt.cyc > 0.0 && fftw_rt.cyc > 0.0;
        const double fwd_r = ucf ? fft_fwd.cyc / fftw_fwd.cyc : fft_fwd.us / fftw_fwd.us;
        const double rt_r  = ucf ? fft_rt.cyc  / fftw_rt.cyc  : fft_rt.us  / fftw_rt.us;
        std::cout << "  FFTW size=" << std::setw(5) << N
                  << " prec=" << ((sizeof(T) == 4) ? "f32" : "f64")
                  << " m=" << (ucf ? "cyc" : "wall") << std::fixed
                  << " fftw_fwd_us=" << std::setprecision(4) << std::setw(10) << fftw_fwd.us
                  << " fftw_rt_us=" << std::setw(10) << fftw_rt.us
                  << " fft/fftw_fwd=" << std::setprecision(3) << std::setw(7) << fwd_r
                  << " fft/fftw_rt=" << std::setw(7) << rt_r
                  << (fwd_r < 1.0 ? "  fft<=FFTW(fwd)" : "  FFTW<fft(fwd)") << "\n";
    } else {
        std::cout << "  FFTW size=" << N << " <== FFTW accuracy FAIL (l2="
                  << std::scientific << std::setprecision(2) << fftw_l2 << std::defaultfloat
                  << "), timing skipped\n";
    }
#endif
    return !(unstable || lose);
}

template<typename T>
bool verify_size(std::size_t N, double tol) {
    std::vector<std::complex<T>> data(N);
    for (std::size_t i = 0; i < N; ++i)
        data[i] = std::complex<T>(std::sin(T(i) * T(0.1)), std::cos(T(i) * T(0.1)));

    admiral::detail::plan_impl<T> fwd_plan(N, true);
    std::vector<std::complex<T>> buf(data);
    fwd_plan.execute(span(buf));
    const double l2err = l2_rel_error<T>(buf, reference_forward_dft<T>(data));
    const bool ok = l2err <= tol;
    std::cout << (ok ? "PASS " : "FAIL ")
              << "size=" << std::setw(5) << N
              << " prec=" << ((sizeof(T) == 4) ? "f32" : "f64")
              << " l2err=" << std::scientific << std::setprecision(2) << l2err
              << " tol=" << tol << std::defaultfloat << "\n";
    return ok;
}

template<typename T>
void base_cost_size(std::size_t N, int rounds, int reps, long inner) {
    namespace d = admiral::detail;
    using plan_t = d::plan_impl<T>;
    using rk     = typename plan_t::route_kind;
    const char* prec  = (sizeof(T) == 4) ? "f32" : "f64";
    constexpr double kFormDispatchTolF64 = 1e-10;
    const double tol = (sizeof(T) == 4) ? default_accuracy_tol<T>() : kFormDispatchTolF64;

    std::vector<std::complex<T>> data(N);
    for (std::size_t i = 0; i < N; ++i)
        data[i] = std::complex<T>(std::sin(T(i) * T(0.1)), std::cos(T(i) * T(0.1)));

    const auto ref = reference_forward_dft<T>(data);

    struct Form { const char* name; rk kind; };
    static constexpr Form kForms[] = {{"codelet", rk::codelet},
                                      {"iterative_dif", rk::iterative_dif},
                                      {"good_thomas", rk::good_thomas},
                                      {"four_step", rk::four_step},
                                      {"rader", rk::rader},
                                      {"bluestein", rk::bluestein}};
    std::vector<Form> forms;
    for (const Form& f : kForms)
        if (plan_t::route_available(f.kind, N)) forms.push_back(f);

    struct FormState {
        const char*                              name;
        std::shared_ptr<plan_t>                  plan;
        std::shared_ptr<std::vector<std::complex<T>>> buf;
    };
    std::vector<FormState> states;
    states.reserve(forms.size());
    for (const auto& f : forms) {
        auto pl  = std::make_shared<plan_t>(N, true, f.kind);
        auto buf = std::make_shared<std::vector<std::complex<T>>>(N);
        std::copy(data.begin(), data.end(), buf->begin());
        pl->execute(span(*buf));
        const double l2 = l2_rel_error<T>(*buf, ref);
        if (l2 > tol) {
            std::cout << "BASECOST-VERIFY-FAIL size= " << N << " prec=" << prec
                      << " form=" << f.name << " l2=" << l2 << "\n";
            continue;
        }
        states.push_back({f.name, std::move(pl), std::move(buf)});
    }
    if (states.empty()) return;

    const std::size_t K = states.size();
    volatile T sink = T(0);

    for (auto& s : states) {
        for (int w = 0; w < 3; ++w) {
            std::copy(data.begin(), data.end(), s.buf->begin());
            s.plan->execute(span(*s.buf));
            sink += (*s.buf)[N / 2].real();
        }
    }

    std::vector<double> best_cyc(K, std::numeric_limits<double>::max());
    std::vector<double> best_us (K, std::numeric_limits<double>::max());
    std::vector<double> best_err(K, 1.0);

    for (int r = 0; r < rounds; ++r) {
        for (std::size_t ki = 0; ki < K; ++ki) {
            const std::size_t idx = (ki + static_cast<std::size_t>(r)) % K;
            auto& s = states[idx];
            const NbStat st = nb_measure("bc_fwd", reps, inner, [&]() {
                std::copy(data.begin(), data.end(), s.buf->begin());
                s.plan->execute(span(*s.buf));
                sink += (*s.buf)[N / 2].real();
            });
            if (st.cyc > 0.0 && st.cyc < best_cyc[idx]) {
                best_cyc[idx] = st.cyc;
                best_err[idx] = st.err;
            }
            best_us[idx] = std::min(best_us[idx], st.us);
        }
    }

    for (std::size_t i = 0; i < K; ++i) {
        const double cyc_out = best_cyc[i] >= std::numeric_limits<double>::max() ? 0.0 : best_cyc[i];
        const double ns_out  = best_us[i] * 1000.0;
        std::cout << "BASECOST size= " << N << " prec=" << prec
                  << " form=" << states[i].name
                  << " cyc= " << std::fixed << std::setprecision(1) << cyc_out
                  << " ns= " << std::setprecision(1) << ns_out
                  << " err= " << std::setprecision(3) << best_err[i]
                  << std::defaultfloat << "\n";
    }
    (void)sink;
}
}

int main(int argc, char** argv) {
    {
        bool verify = false;
        std::string v_prec = "both";
        std::vector<std::size_t> sizes;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--verify") verify = true;
        }
        if (const auto v = find_arg(argc, argv, "--prec="))
            v_prec = *v;
        if (const auto v = find_arg(argc, argv, "--sizes=", parse_size_list)) sizes = *v;
        if (verify) {
            if (sizes.empty()) {
                for (std::size_t n = 2; n <= 64; ++n) sizes.push_back(n);
                for (std::size_t n : {128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u,
                                      96u, 120u, 192u, 210u, 360u, 720u, 1000u, 2520u,
                                      67u, 121u, 127u, 251u, 13u, 17u, 19u, 23u, 29u, 31u})
                    sizes.push_back(n);
            }
            bool ok = true;
            auto run = [&](auto tag) {
                using T = decltype(tag);
                const double tol = default_accuracy_tol<T>();
                for (std::size_t N : sizes) ok = verify_size<T>(N, tol) && ok;
            };
            if (v_prec == "f64" || v_prec == "both") run(double{});
            if (v_prec == "f32" || v_prec == "both") run(float{});
            std::cout << (ok ? "VERIFY: all sizes PASS\n" : "VERIFY: FAILURES present\n");
            return ok ? 0 : 1;
        }
    }

    {
        bool compare_nd_mode = false;
        bool r2c = false;
        std::string cmp_prec = "both";
        int reps = 9;
        int nthreads = 1;
        long inner = 0;
        std::vector<std::vector<std::size_t>> shapes;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--compare-nd")
                compare_nd_mode = true;
            else if (arg == "--r2c")
                r2c = true;
        }
        if (const auto v = find_arg(argc, argv, "--prec=")) cmp_prec = *v;
        if (const auto v = find_arg_int(argc, argv, "--reps="))
            reps = *v;
        if (const auto v = find_arg_int(argc, argv, "--nthreads=")) nthreads = *v;
        if (const auto v = find_arg_long(argc, argv, "--inner=")) inner = *v;
        if (const auto v = find_arg(argc, argv, "--shapes=", parse_nd_shape_list)) shapes = *v;
        if (compare_nd_mode) {
            if (shapes.empty())
                shapes = {{256, 256},      {512, 512}, {1024, 1024}, {64, 64, 64},
                          {128, 128, 128}, {60, 60},   {120, 120},   {16, 256},
                          {256, 16},       {1024, 64}, {8, 8, 8, 8}};
            auto run = [&](auto tag) {
                using T = decltype(tag);
                for (const auto& shape : shapes)
                    r2c ? compare_nd_r2c<T>(shape, reps, inner, nthreads)
                        : compare_nd<T>(shape, reps, inner, nthreads);
            };
            if (cmp_prec == "f64" || cmp_prec == "both") run(double{});
            if (cmp_prec == "f32" || cmp_prec == "both") run(float{});
            return 0;
        }
    }

    {
        bool compare = false;
        std::string cmp_prec = "both";
        int reps = 9;
        int nthreads = 1;
        int adm_nthreads = 1;
        long inner = 0;
        std::vector<std::size_t> sizes;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--compare")
                compare = true;
        }
        if (const auto v = find_arg(argc, argv, "--prec=")) cmp_prec = *v;
        if (const auto v = find_arg_int(argc, argv, "--reps=")) reps = *v;
        if (const auto v = find_arg_int(argc, argv, "--nthreads=")) nthreads = *v;
        if (const auto v = find_arg_int(argc, argv, "--adm-nthreads=")) adm_nthreads = *v;
        if (const auto v = find_arg_long(argc, argv, "--inner="))
            inner = *v;
        if (const auto v = find_arg(argc, argv, "--sizes=", parse_size_list))
            sizes = *v;
        if (compare) {
            if (sizes.empty())
                sizes = {2,    4,    8,     16,    32,  64,   128,  256, 512, 1024, 2048,
                         4096, 8192, 16384, 32768, 3,   5,    7,    11,  13,  17,   31,
                         6,    10,   12,    15,    20,  24,   30,   100, 36,  48,   60,
                         90,   120,  210,   360,   720, 1000, 2520, 67,  121, 127,  251};
            auto run = [&](auto tag) {
                using T = decltype(tag);
                for (std::size_t N : sizes)
                    compare_min_of_n<T>(N, reps, inner, nthreads, adm_nthreads);
            };
            if (cmp_prec == "f64" || cmp_prec == "both") run(double{});
            if (cmp_prec == "f32" || cmp_prec == "both") run(float{});
            return 0;
        }
    }

#ifdef ADM_BENCH_FFTW
    {
        bool fftw_ab = false;
        std::string cmp_prec = "both";
        int reps = 9, rounds = 9;
        long inner = 0;
        std::vector<std::size_t> sizes;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--fftw-ab") fftw_ab = true;
        }
        if (const auto v = find_arg(argc, argv, "--prec=")) cmp_prec = *v;
        if (const auto v = find_arg_int(argc, argv, "--reps=")) reps = *v;
        if (const auto v = find_arg_int(argc, argv, "--rounds=")) rounds = *v;
        if (const auto v = find_arg_long(argc, argv, "--inner="))
            inner = *v;
        if (const auto v = find_arg(argc, argv, "--sizes=", parse_size_list)) sizes = *v;
        if (fftw_ab) {
            if (sizes.empty()) { std::cerr << "--fftw-ab needs --sizes=\n"; return 1; }
            auto run = [&](auto tag) {
                using T = decltype(tag);
                const double tol = default_accuracy_tol<T>();
                for (std::size_t N : sizes) {
                    std::vector<std::complex<T>> data(N), buf(N);
                    for (std::size_t i = 0; i < N; ++i)
                        data[i] = std::complex<T>(std::sin(T(i) * T(0.1)), std::cos(T(i) * T(0.1)));
                    admiral::detail::plan_impl<T> fwd(N, true), inv(N, false);
                    const T inv_scale = admiral::detail::inv_extent<T>(N);
                    std::copy(data.begin(), data.end(), buf.begin());
                    fwd.execute(span(buf));
                    fftw_c2c<T> fftw(N);
                    if (!fftw.alignment_ok(data)) {
                        std::cout << "FFTWAB size=" << N << " VOID (fftw alignment mismatch)\n";
                        continue;
                    }
                    double l2, fl2;
                    if (N <= kNaiveRefMaxN) {
                        const auto ref = reference_forward_dft<T>(data);
                        l2 = l2_rel_error<T>(buf, ref);
                        fl2 = l2_rel_error<T>(fftw.forward_into(data), ref);
                    } else {
                        std::vector<std::complex<double>> data_d(N);
                        for (std::size_t i = 0; i < N; ++i)
                            data_d[i] = std::complex<double>(static_cast<double>(data[i].real()),
                                                             static_cast<double>(data[i].imag()));
                        std::vector<std::complex<T>> rt(buf.begin(), buf.end());
                        inv.execute(span(rt), inv_scale);
                        l2 = l2_rel_error<T>(rt, data_d);
                        fl2 = l2_rel_error<T>(fftw.roundtrip(data), data_d);
                    }
                    if (!(l2 <= tol) || !(fl2 <= tol)) {
                        std::cout << "FFTWAB size=" << N << " ACCURACY FAIL (fft=" << l2
                                  << " fftw=" << fl2 << "), skipped\n";
                        continue;
                    }
                    volatile T sink = T(0);
                    auto t_fft_fwd = [&]() { return nb_measure("fab_f", reps, inner, [&]() {
                        fwd.execute(data.data(), buf.data()); sink += buf[N / 2].real(); }); };
                    auto t_fft_rt = [&]() { return nb_measure("fab_r", reps, inner, [&]() {
                        std::copy(data.begin(), data.end(), buf.begin());
                        fwd.execute(span(buf));
                        inv.execute(span(buf), inv_scale);
                        sink += buf[N / 2].real(); }); };
                    auto t_ftw_fwd = [&]() { return nb_measure("fab_wf", reps, inner, [&]() {
                        sink += fftw.forward_into(data)[N / 2].real(); }); };
                    auto t_ftw_rt = [&]() { return nb_measure("fab_wr", reps, inner, [&]() {
                        sink += fftw.roundtrip(data)[N / 2].real(); }); };
                    for (int w = 0; w < 3; ++w) {
                        std::copy(data.begin(), data.end(), buf.begin());
                        fwd.execute(span(buf));
                        inv.execute(span(buf), inv_scale);
                        sink += fftw.roundtrip(data)[N / 2].real();
                    }
                    std::vector<double> fr, rr;
                    bool any_wall = false;
                    for (int r = 0; r < rounds; ++r) {
                        NbStat af, bf, ar, br;
                        if ((r & 1) == 0) { af = t_fft_fwd(); bf = t_ftw_fwd(); ar = t_fft_rt(); br = t_ftw_rt(); }
                        else              { bf = t_ftw_fwd(); af = t_fft_fwd(); br = t_ftw_rt(); ar = t_fft_rt(); }
                        const bool cyc = af.cyc > 0 && bf.cyc > 0 && ar.cyc > 0 && br.cyc > 0;
                        any_wall = any_wall || !cyc;
                        fr.push_back(cyc ? af.cyc / bf.cyc : af.us / bf.us);
                        rr.push_back(cyc ? ar.cyc / br.cyc : ar.us / br.us);
                    }
                    auto spread = [](std::vector<double> v) {
                        auto [mn, mx] = std::minmax_element(v.begin(), v.end());
                        return (*mx - *mn) / *mn;
                    };
                    const double fm = median_of(fr), rm = median_of(rr);
                    std::cout << "FFTWAB size=" << std::setw(6) << N
                              << " prec=" << ((sizeof(T) == 4) ? "f32" : "f64")
                              << " m=" << (any_wall ? "wall" : "tsc") << std::fixed
                              << " fft/fftw fwd=" << std::setprecision(3) << fm
                              << " rt=" << rm
                              << " spread=" << std::setprecision(1) << spread(fr) * 100.0 << "%/"
                              << spread(rr) * 100.0 << "%"
                              << " rounds=" << rounds
                              << (fm < 1.0 && rm < 1.0 ? "  <== WIN" : fm < 1.0 ? "  <== fwd-win" : "")
                              << "\n";
                }
            };
            if (cmp_prec == "f64" || cmp_prec == "both") run(double{});
            if (cmp_prec == "f32" || cmp_prec == "both") run(float{});
            return 0;
        }
    }
#endif

    {
        std::string bc_arg;
        std::string bc_prec = "both";
        std::string bc_out;
        int bc_rounds = 6;
        int bc_reps   = 9;
        long bc_inner = 0;
        if (const auto v = find_arg(argc, argv, "--base-cost=")) bc_arg = *v;
        if (const auto v = find_arg(argc, argv, "--out=")) bc_out = *v;
        if (const auto v = find_arg(argc, argv, "--prec=")) bc_prec = *v;
        if (const auto v = find_arg_int(argc, argv, "--rounds=")) bc_rounds = *v;
        if (const auto v = find_arg_int(argc, argv, "--reps=")) bc_reps = *v;
        if (const auto v = find_arg_long(argc, argv, "--inner=")) bc_inner = *v;
        if (!bc_arg.empty()) {
            const auto sizes = parse_size_list(bc_arg);
            std::ofstream bc_file;
            std::streambuf* bc_saved = nullptr;
            if (!bc_out.empty()) {
                bc_file.open(bc_out);
                if (!bc_file) {
                    std::cerr << "cannot write " << bc_out << "\n";
                    return 1;
                }
                bc_saved = std::cout.rdbuf(bc_file.rdbuf());
            }
            auto run = [&](auto tag) {
                using T = decltype(tag);
                namespace d = admiral::detail;
                std::cout << "BASECOST-ENV arch=" << d::build_arch
                          << " compiler=" << d::build_compiler
                          << " major=" << d::build_compiler_major
                          << " prec=" << ((sizeof(T) == 4) ? "f32" : "f64")
                          << " w=" << d::build_width<T>
                          << " regs=" << d::build_vector_regs
                          << " uarch=" << d::build_uarch << "\n";
                for (std::size_t N : sizes)
                    base_cost_size<T>(N, bc_rounds, bc_reps, bc_inner);
            };
            if (bc_prec == "f64" || bc_prec == "both") run(double{});
            if (bc_prec == "f32" || bc_prec == "both") run(float{});
            if (bc_saved) std::cout.rdbuf(bc_saved);
            return 0;
        }
    }

    {
        std::size_t prof_size = 0;
        long prof_iters = 0;
        std::string prof_prec = "f64";
        if (const auto v = find_arg_size(argc, argv, "--size=")) prof_size = *v;
        if (const auto v = find_arg_long(argc, argv, "--iters=")) prof_iters = *v;
        if (const auto v = find_arg(argc, argv, "--prec=")) prof_prec = *v;
        std::vector<std::size_t> prof_shape;
        if (const auto v = find_arg(argc, argv, "--shape=")) {
            std::string tok;
            std::istringstream ss(*v);
            while (std::getline(ss, tok, 'x')) {
                if (tok.empty()) { std::cerr << "bad --shape=" << *v << "\n"; return 1; }
                try {
                    prof_shape.push_back(std::stoull(tok));
                } catch (const std::invalid_argument&) {
                    std::cerr << "bad --shape=" << *v << "\n";
                    return 1;
                } catch (const std::out_of_range&) {
                    std::cerr << "bad --shape=" << *v << "\n";
                    return 1;
                }
            }
        }

        std::size_t prof_nt = 1;
        if (const auto v = find_arg_size(argc, argv, "--nthreads=")) prof_nt = *v;
        double prof_extra = 0;
        if (const auto v = find_arg(argc, argv, "--extra=")) prof_extra = std::stod(*v);
        if (prof_size == 0 && !prof_shape.empty()) {
            prof_size = 1;
            for (auto e : prof_shape) prof_size *= e;
        }
        if (prof_size > 0) {
            if (prof_shape.empty()) prof_shape = {prof_size};
            if (prof_iters <= 0) {
                constexpr long kProfItersTiny = 5000000L;
                constexpr long kProfItersSmall = 500000L;
                constexpr long kProfItersLarge = 100000L;
                prof_iters = prof_size <= 64 ? kProfItersTiny
                           : prof_size <= 1024 ? kProfItersSmall
                           : kProfItersLarge;
            }
            return (prof_prec == "f32" || prof_prec == "float")
                       ? profile_single_size<float>(prof_shape, prof_iters, prof_nt, prof_extra)
                       : profile_single_size<double>(prof_shape, prof_iters, prof_nt, prof_extra);
        }
    }

    std::cout << "FFT Benchmark: fft vs ducc0 Comparison\n";
    std::cout << "=====================================================================================\n";

    auto run_sweep = [](auto tag) {
        using T = decltype(tag);
        const char* prec_name = (sizeof(T) == 4) ? "float" : "double";
        std::cout << "\n#####################################################################################\n";
        std::cout << "# Precision: " << prec_name << "\n";
        std::cout << "#####################################################################################\n";
        std::cout << "  Size  Prec        Type |     FFT     |     FFT     |   ducc0     |   ducc0     | Fwd Ratio | Inv Ratio\n";
        std::cout << "                         |  Forward    |  Fwd+Inv    |  Forward    |  Fwd+Inv    | (fft/ducc)| (fft/ducc)\n";
        std::cout << "-------------------------------------------------------------------------------------\n";

        std::cout << "\nPower-of-2 sizes:\n";
        for (size_t N : {2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u})
            benchmark_size<T>(N, "pow2");

        std::cout << "\nPrime sizes:\n";
        for (size_t N : {3u, 5u, 7u, 11u, 13u, 17u, 31u})
            benchmark_size<T>(N, "prime");

        std::cout << "\nComposite sizes:\n";
        for (size_t N : {6u, 10u, 12u, 15u, 20u, 24u, 30u, 100u})
            benchmark_size<T>(N, "composite");

        std::cout << "\nMixed-radix (7-smooth) sizes:\n";
        for (size_t N : {36u, 48u, 60u, 90u, 120u, 210u, 360u, 720u, 1000u, 2520u})
            benchmark_size<T>(N, "7-smooth");

        std::cout << "\nBluestein (large prime / non-7-smooth) sizes:\n";
        for (size_t N : {67u, 121u, 127u, 251u})
            benchmark_size<T>(N, "bluestein");
    };

    run_sweep(double{});
    run_sweep(float{});

    std::cout << "\n====================================================================================\n";
    std::cout << "Implementation Details:\n";
    std::cout << "fft (this library):\n";
    std::cout << "  - General-purpose FFT for all sizes\n";
    std::cout << "  - xsimd kernels, cost-model routing, compiled codelets\n";
    std::cout << "  - Single-threaded here (threads are opt-in per plan)\n";
    std::cout << "\nducc0:\n";
    std::cout << "  - Production-grade FFT library (used by numpy/scipy)\n";
    std::cout << "  - Mixed-radix with SIMD optimizations\n";
    std::cout << "  - Single-threaded for fair comparison\n";
    std::cout << "  - Optimized for various architectures\n";
    std::cout << "\nRatio interpretation:\n";
    std::cout << "  - Ratio = fft time / ducc0 time\n";
    std::cout << "  - Ratio < 1.0: fft is faster\n";
    std::cout << "  - Ratio > 1.0: ducc0 is faster\n";
    std::cout << "  - Ratio ≈ 1.0: Similar performance\n";

    print_performance_report();

    return 0;
}
