// Route census: the full routing decision of the planner for every n in 2..4096 and for a list
// of large sizes, f32 and f64, serial and threaded. It compares the decisions with the committed
// golden table line by line. A change of a threshold, a rule or a split moves a line and fails.
// Batch census: the pool width of the batch plans (nd, real, scalar, batch, strides slab, r2r)
// under nthreads == 0, for a list of shapes, against its own golden table.
// Regenerate the goldens: ADM_CENSUS_WRITE=<dir> test_route_census writes both tables to <dir>.
// The route golden is per architecture. A host without its golden (not x86_64) skips the compare
// and prints the reason.
// Every route decision is read from the plan that the planner built (route_census_access), not
// recomputed from the size.
//
// Host inputs are fixed. pin_host.cpp answers the cache sizes and the L3 list,
// the serial line goes through the override seam, and the thread counts are explicit. The
// header lines (#) record these inputs, so a host change reads as a host change.
// ADM_PIN_VIEW=<name> picks another cache view of pin_host.cpp, one process each (the planner
// reads the caches once). A view other than base runs the kLarge sizes only, the sizes that
// read the caches, and lists a configuration only where it differs from nt 1 estimate. It has
// its own golden route_census.<arch>.<name>.w<N>.txt.
// Positive controls: ADM_CENSUS_POISON_ROUTE and ADM_CENSUS_POISON_BATCH move one input of a
// census, so its golden compare must fail (ctest test_route_census_poison_*).
// For the batch census, pin_host.cpp also answers the cpu mask and the topology of the thread
// law (ADM_PIN_THREADS): 16 cores, one socket, one L3, one NUMA node.
// Not covered: effort::measure (timing), nthreads == 0 of a 1-D plan (the host core count) and
// a thread count above 8 (a pool width above the f32 knee reads the host).
#include <catch2/catch_test_macros.hpp>

#include <admiral/admiral.hpp>
#include <admiral/detail/bluestein.hpp>
#include <admiral/detail/cache.hpp>
#include <admiral/detail/four_step_large.hpp>
#include <admiral/detail/rader.hpp>
#include <admiral/detail/thread_pool.hpp>
#include <admiral/detail/twiddles.hpp>

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <admiral/detail/nd_plan.hpp>
#include <admiral/detail/plan.hpp>
#include <admiral/detail/r2r.hpp>
#include <admiral/detail/real_fft.hpp>
#include <admiral/detail/scalar_fft.hpp>

#include "cpp_api.hpp"

namespace admiral::detail {
// The pools and the route state of the plans are private. plan_impl, nd_runtime_plan,
// nd_real_plan, r2r_plan, bluestein_plan, rader_plan and line_dft name this struct as their friend.
struct route_census_access {
    // The route of a built plan with what its state holds: the dif chain, the split, the Rader
    // inner kind, the Bluestein pad and inner route. A large plan holds a pool when nt > 1 asks for
    // one.
    template<typename T>
    static std::string route_text(const plan_impl<T>& p, std::size_t nt) {
        using P = plan_impl<T>;
        std::string s = p.route_name();
        std::size_t used = 1;
        std::visit(
            [&](const auto& st) {
                using S = std::decay_t<decltype(st)>;
                if constexpr (std::is_same_v<S, typename P::dif_state>) {
                    s += " dif=";
                    for (std::size_t i = 0; i < st.tw.radices.size(); ++i)
                        s += (i ? "," : "") + std::to_string(st.tw.radices[i]);
                } else if constexpr (std::is_same_v<S, typename P::four_step_large_box>) {
                    s += " split=" + std::to_string(st->n1) + "x" + std::to_string(st->n2);
                    // A serial build (ADM_THREADS 0) holds a pool object of width 1.
                    if (p.m.pool)
                        used = nt;
                } else if constexpr (std::is_same_v<S, typename P::rader_box>) {
                    s += st->m.inner_tw.radices.empty() ? " inner=codelet" : " inner=dif";
                } else if constexpr (std::is_same_v<S, typename P::bluestein_box>) {
                    const auto& b = st->m;
                    s += " pad=" + std::to_string(b.padded_size);
                    if (b.six_fwd)
                        s += " inner=six_step " + std::to_string(b.six_fwd->n1) + "x" +
                             std::to_string(b.six_fwd->n2);
                    else
                        s += b.bl_dif.radices.empty() ? " inner=codelet" : " inner=dif";
                } else if constexpr (std::is_same_v<S, typename P::lane_split_box>) {
                    s += " split=" + std::to_string(st->a_) + "x" + std::to_string(st->b_);
                }
            },
            p.m.st);
        return s + " nt=" + std::to_string(used);
    }

    // The width of the pool of an nd_runtime_plan or an nd_real_plan, 1 without a pool.
    template<class P>
    static std::size_t nd_pool(const P& p) {
        return pool_size(p.m.pool.get());
    }
    // The outer axis of an nd_runtime_plan or of an nd_real_plan.
    template<typename T>
    static const nd_axis_state<T>& outer_axis(const nd_runtime_plan<T>& p) {
        return p.m.axes[0];
    }
    template<typename T>
    static const nd_axis_state<T>& outer_axis(const nd_real_plan<T>& p, bool is_forward) {
        return (is_forward ? p.m.fwd_axes : p.m.inv_axes)[0];
    }
    template<typename T>
    static std::size_t r2r_pool(const r2r_plan<T>& p) {
        return pool_size(p.pool_.get());
    }
};
} // namespace admiral::detail

namespace {

using admiral::effort;
using namespace admiral::detail;

// Each size reaches the route that the comment names, on the pinned host (f64 line 12 MiB, f32
// line 16 MiB - 1, L2 2 MiB). The golden holds the route that each one takes.
constexpr std::size_t kLarge[] = {
    // Serial four_step_large: above the line, at the line (rejected), below it.
    1048576,
    786432,
    917504,
    655360,
    2097152,
    4194304,
    16777216,
    1572864,
    3145728,
    // Threaded floor of the split (f64 370727 B, f32 185363 B), balanced and skewed shapes.
    20736,
    22500,
    23040,
    23328,
    23716,
    24576,
    24640,
    25600,
    27720,
    32768,
    65536,
    // Threaded cap at L2 / 2 for f32 at nt = 2.
    131072,
    262144,
    // 11-smooth lengths of other shapes.
    1594323,
    1953125,
    3628800,
    // Composite with a factor above 11: a relaxed dif chain or Bluestein by the gates.
    3407872,
    2000006,
    1000006,
    100010,
    // Rader: prime p with p - 1 smooth, then p - 1 not smooth.
    65537,
    786433,
    7340033,
    100673,
    2965951,
    1000003,
    104729,
    // Bluestein with pads below and above the line.
    10007,
    524287, // pad 1048576
    100003,
    200003,
    400009,
    524309,
    1000033,
    87383,
    174763,
    349529,
    699053,
};

template<typename T>
std::string decision(std::size_t n, std::size_t nt, effort eff) {
    return route_census_access::route_text(plan_impl<T>(n, true, nt, nullptr, eff), nt);
}

constexpr const char* kPrec[] = {"f32", "f64"};

std::string cfg_text(std::size_t nt, effort eff) {
    return "nt=" + std::to_string(nt) + (eff == effort::fast ? " fast" : " est");
}

// One line for the base configuration (nt 1, estimate). Another configuration adds a line only
// where its decision differs, so the sweep stays short and any new difference is a new line.
template<typename T>
void add_size(std::ostringstream& out, std::size_t n, bool always) {
    const std::string base = decision<T>(n, 1, effort::estimate);
    out << kPrec[sizeof(T) == 8] << " n=" << n << " " << base << "\n";
    for (const std::size_t nt : {std::size_t{1}, std::size_t{2}, std::size_t{8}})
        for (const effort eff : {effort::estimate, effort::fast}) {
            if (nt == 1 && eff == effort::estimate)
                continue;
            const std::string d = decision<T>(n, nt, eff);
            if (always || d != base)
                out << kPrec[sizeof(T) == 8] << " n=" << n << " " << cfg_text(nt, eff) << " " << d
                    << "\n";
        }
}

// The cache view of this process. The base view runs the whole sweep, a view runs kLarge only.
std::string view_name() {
    const char* v = std::getenv("ADM_PIN_VIEW");
    return v ? v : "base";
}

std::string census() {
    std::ostringstream out;
    out << "# census v1 register_bytes=" << sizeof(xsimd::batch<float>) << "\n";
    const auto& cc = cpu_cache();
    out << "# cache l1d=" << cc.l1d << " l2=" << cc.l2 << " l3=" << cc.l3
        << " l3_phys_cores=" << cc.l3_phys_cores << "\n";
    out << "# serial_line f64=" << large_route_serial_override(16)
        << " f32=" << large_route_serial_override(8) << "\n";
    for (const std::size_t nt : {std::size_t{2}, std::size_t{8}})
        out << "# threaded_bytes nt=" << nt << " f64=" << large_route_threaded_bytes(16, nt, 8)
            << " f32=" << large_route_threaded_bytes(8, nt, 8) << "\n";
    const bool base = view_name() == "base";
    out << "# view " << view_name() << "\n";
    out << (base ? "# sweep n=2..4096, then large sizes with every configuration\n"
                 : "# large sizes\n");
    for (std::size_t n = 2; base && n <= 4096; ++n) {
        add_size<float>(out, n, false);
        add_size<double>(out, n, false);
    }
    // A view lists a configuration only where it differs: any new difference is a new line.
    for (const std::size_t n : kLarge) {
        add_size<float>(out, n, base);
        add_size<double>(out, n, base);
    }
    return out.str();
}

#if ADM_THREADS
// Ranks 1 to 3, below and above the thread gate of each plan, with skewed and square shapes.
// The batch, slab and r2r plans read a shape as total / shape.back() lines of shape.back() points.
// Each width is the pool that the plan holds, 1 without a pool. slab is the pool of a strides
// plan with the slab layout (input lines are columns, output lines are rows). r2r has no pool for
// one line.
const std::vector<std::vector<std::size_t>> kBatchShapes = {
    {131072},   {1048576},     {256, 200},   {128, 256},   {64, 512},     {100, 300},
    {512, 512}, {1024, 1024},  {64, 64, 64}, {32, 64, 48}, {16, 16, 256}, {8, 4096},
    {4096, 8},  {200, 200, 3}, {2, 65536},   {65536, 2},   {48, 48, 48},  {256, 256, 4},
};

template<typename T>
std::string batch_widths(const std::vector<std::size_t>& s, effort eff) {
    const bool fast = eff == effort::fast;
    const admiral::span<const std::size_t> sp(s.data(), s.size());
    std::size_t total = 1;
    for (const std::size_t d : s)
        total *= d;
    const std::size_t len = s.back(), lines = total / len;
    std::unique_ptr<thread_pool> pool;
    (void)split_batch_threads<T>(0, total, lines, len, pool, false, fast);
    admiral::options opts;
    opts.eff = eff;
    const strides_body<T> slab(len, lines, lines, 1, 1, len, opts);
    using A = route_census_access;
    #ifdef ADM_CENSUS_POISON_BATCH
    // Positive control: an explicit width of 2 moves the nd width of every shape above the gate.
    constexpr std::size_t kNdThreads = 2;
    #else
    constexpr std::size_t kNdThreads = 0;
    #endif
    return "nd=" + std::to_string(A::nd_pool(nd_runtime_plan<T>(sp, true, kNdThreads, eff))) +
           " real=" + std::to_string(A::nd_pool(nd_real_plan<T>(sp, 0, eff))) +
           " batch=" + std::to_string(pool_size(pool.get())) +
           " slab=" + std::to_string(pool_size(slab.pool.get())) + " r2r=" +
           std::to_string(A::r2r_pool<T>(r2r_body<T>(len, admiral::r2r_kind::dct2, lines, opts)));
}

std::string batch_census() {
    std::ostringstream out;
    out << "# batch census v1 register_bytes=" << sizeof(xsimd::batch<float>) << "\n";
    const auto& cc = cpu_cache();
    out << "# cache l1d=" << cc.l1d << " l2=" << cc.l2 << " l3=" << cc.l3
        << " l3_phys_cores=" << cc.l3_phys_cores << "\n";
    out << "# threads cores=" << resolve_nthreads(0) << " cores_per_socket=" << cores_per_socket()
        << " host_cores_per_socket=" << host_cores_per_socket() << "\n";
    for (const auto& s : kBatchShapes) {
        std::string shape;
        for (const std::size_t d : s)
            shape += (shape.empty() ? "" : "x") + std::to_string(d);
        for (const effort eff : {effort::estimate, effort::fast}) {
            const std::string head = shape + (eff == effort::fast ? " fast " : " est ");
            const admiral::span<const std::size_t> sp(s.data(), s.size());
            const bool fast = eff == effort::fast;
            out << "f32 " << head << batch_widths<float>(s, eff) << "\n";
            out << "f64 " << head << batch_widths<double>(s, eff) << "\n";
            out << "ld " << head << "scalar=" << scalar_resolve<long double>(sp, 0, fast)
                << " scalar_real=" << scalar_real_resolve<long double>(sp, 0, fast) << "\n";
        }
    }
    return out.str();
}
#endif

std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> v;
    std::istringstream in(text);
    for (std::string l; std::getline(in, l);)
        v.push_back(l);
    return v;
}

constexpr std::string_view build_arch =
#if defined(__x86_64__)
    "x86_64";
#elif defined(__aarch64__)
    "aarch64";
#else
    "other";
#endif

// Compares a census with its golden <name>.w<register bytes>.txt line by line. Under
// ADM_CENSUS_WRITE=<dir> it writes the census to that file in <dir>.
void check_golden(const std::string& got, const std::string& name) {
    const std::string file = name + ".w" + std::to_string(sizeof(xsimd::batch<float>)) + ".txt";
    const auto have = lines_of(got);
#ifdef ADM_CENSUS_TRIMMED_CATALOG
    // The census code ran (sanitizer coverage). The decisions of a trimmed catalog differ.
    SKIP("golden compare skipped: codelet catalog trimmed (CMAKE_CXX_FLAGS has fsanitize), "
         "see src/CodeletCatalog.cmake");
#endif
    if (const char* w = std::getenv("ADM_CENSUS_WRITE")) {
        std::ofstream(std::string(w) + "/" + file) << got;
        SUCCEED("wrote " << have.size() << " lines to " << w << "/" << file);
        return;
    }

    const std::string path = std::string(ADM_CENSUS_GOLDEN_DIR) + "/" + file;
    std::ifstream in(path);
    INFO("golden: " << path);
    // A host without its own golden has no verdict. x86_64 must have one.
    if (!in.good() && build_arch != "x86_64")
        SKIP("no golden " << file << " for this build, write it on this host with "
                          << "ADM_CENSUS_WRITE=<dir>");
    REQUIRE(in.good());
    std::ostringstream buf;
    buf << in.rdbuf();
    const auto want = lines_of(buf.str());
    REQUIRE(!want.empty());

    std::ostringstream diff;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < std::max(want.size(), have.size()); ++i) {
        const std::string a = i < want.size() ? want[i] : "<missing>";
        const std::string b = i < have.size() ? have[i] : "<missing>";
        if (a == b)
            continue;
        if (bad++ < 10)
            diff << "line " << i + 1 << (a[0] == '#' || b[0] == '#' ? " (header)" : "")
                 << "\n  golden: " << a << "\n  actual: " << b << "\n";
    }
    // The poison twins match the name and the count, so both stay on one short line: Catch2 wraps
    // at 80 columns.
    INFO(name << " differing lines: " << bad << " of " << std::max(want.size(), have.size())
              << ", first 10:\n"
              << diff.str());
    REQUIRE(bad == 0);
}

} // namespace

TEST_CASE("route census equals the golden table", "[plan][census]") {
    // 12 MiB f64 and 16 MiB - 1 f32: the fallback lines that the existing route tests use.
#ifdef ADM_CENSUS_POISON_ROUTE
    // Positive control: a serial line of 6 MiB moves the serial four_step_large sizes.
    const large_route_serial_override_scope pin(std::size_t{6} << 20, (std::size_t{16} << 20) - 1);
#else
    const large_route_serial_override_scope pin(std::size_t{12} << 20, (std::size_t{16} << 20) - 1);
#endif
    const std::string got = census();
    // An empty table is a bug: the sweep of the base view, or both precisions of kLarge.
    REQUIRE(lines_of(got).size() > (view_name() == "base" ? 4096 : 2 * std::size(kLarge)));
    const std::string view = view_name();
    check_golden(got,
                 "route_census." + std::string(build_arch) + (view == "base" ? "" : "." + view));
}

// The L1D is 48 KiB in the base view and 32 KiB in the view l2_512k, and ctest runs this case in
// both. A decision that ignores the L1D fails in one of them.
TEST_CASE("the in-place join reads the L1D size", "[plan][census]") {
    const std::size_t l1d = cpu_cache().l1d;
    REQUIRE(l1d == (view_name() == "base" || view_name() == "l3_32m" ? 48u << 10 : 32u << 10));
    // Radix 16 spills at 32 registers, so the L1D decides its in-place join. At 64 registers
    // (POWER) it does not spill and always joins. An array above kDifBlockBytes joins every middle
    // pass. One block, 2N / 4 reals of f64, is 28160, 42240 and 65536 bytes.
    if constexpr (dif_wide_radices && dif_butterfly_wants_reload<16>) {
        for (const auto& plan : {dif_factor_plan{4, 16, 10, 11}, dif_factor_plan{4, 16, 15, 11},
                                 dif_factor_plan{4, 16, 16, 16}}) {
            const std::size_t n = 4 * 16 * plan[2] * plan[3];
            REQUIRE(16 * n <= kDifBlockBytes);
            INFO("in-place join n=" << n);
            const auto tw = build_dif_twiddle_set<double>(n, &plan);
            CHECK((tw.ip_mask >> 1 & 1u) == (16 * (n / 4) <= l1d ? 1u : 0u));
        }
    }
}

// With 32 registers and an L2 of 8 ways, as in the view l2_512k, 512 has one chain below 32 threads
// and another one from 32 threads on. There a plan that does not pass its pool size fails.
TEST_CASE("a column axis takes the chain of its pool", "[plan][census][threads]") {
    using A = route_census_access;
    constexpr std::size_t n = 512, columns = 64;
    const std::size_t dims[] = {n, columns}, real_dims[] = {n, 2 * columns - 2};
    for (const std::size_t threads : {std::size_t{2}, std::size_t{32}}) {
        CAPTURE(threads);
        // A serial build (ADM_THREADS 0) holds a pool of width 1.
        const dif_factor_plan want =
            XSIMD_WITH_NEON ? dif_elected_chain<double>(n)
                            : dif_column_chain<double>(n, cpu_cache().l2_ways,
                                                       ADM_THREADS ? threads : std::size_t{1});
        const auto runs_as_wanted = [&](const nd_axis_state<double>& axis) {
            return std::equal(axis.dtw.radices.begin(), axis.dtw.radices.end(),
                              want.radices.begin(), want.radices.begin() + want.count);
        };
        admiral::options opts;
        opts.nthreads = threads;
        CHECK(runs_as_wanted(A::outer_axis(nd_runtime_plan<double>(dims, true, threads))));
        const nd_real_plan<double> real(real_dims, threads);
        CHECK(runs_as_wanted(A::outer_axis(real, true)));
        CHECK(runs_as_wanted(A::outer_axis(real, false)));
        CHECK(runs_as_wanted(axis_body<double>(dims, 0, true, opts).st));
        const strides_body<double> strided(n, columns, columns, 1, columns, 1, opts);
        CHECK(runs_as_wanted(strided.lazy_dir(true)));
        CHECK(runs_as_wanted(strided.lazy_dir(false)));
    }
}

TEST_CASE("batch census equals the golden table", "[plan][census][threads]") {
    if (view_name() != "base")
        SKIP("the batch census has the base cache view only");
#if ADM_THREADS
    const std::string got = batch_census();
    REQUIRE(lines_of(got).size() == 3 + kBatchShapes.size() * 2 * 3);
    // The ld rows price the plan build in sizeof(std::complex<long double>) bytes (scalar_resolve),
    // so a target with a 64-bit long double (armhf) has its own golden.
    check_golden(got, sizeof(long double) == 8 ? "batch_census.ld8" : "batch_census");
#else
    SKIP("ADM_ENABLE_THREADS=OFF: every pool width is 1");
#endif
}
