#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include "utils/reference.hpp"

#include <admiral/admiral.hpp>
#include <admiral/detail/nd_plan.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <limits>
#include <vector>

using admiral::span;

namespace {

// In place (matching in and out strides), the transform reads and writes dst, which starts as src.
template<typename T>
void check(std::size_t len, std::size_t nbatch, std::size_t in_stride, std::size_t in_dist,
           std::size_t out_stride, std::size_t out_dist, bool forward, bool in_place = false,
           T fct = T(1), const admiral::options& opts = {}) {
    const std::size_t in_n = (len - 1) * in_stride + (nbatch - 1) * in_dist + 1;
    const std::size_t out_n = (len - 1) * out_stride + (nbatch - 1) * out_dist + 1;
    const auto src = make_input<T>(in_n, 0x11E5);
    const auto orig_dst = in_place ? src : make_input<T>(out_n, 0xDE57);
    auto dst = orig_dst;

    admiral::strides_plan<T> lp(len, nbatch, in_stride, in_dist, out_stride, out_dist, opts);
    REQUIRE(lp.size() == len * nbatch);
    const std::complex<T>* from = in_place ? dst.data() : src.data();
    if (forward) lp.forward(from, dst.data(), fct);
    else         lp.inverse(from, dst.data(), fct);

    admiral::plan<T> ref(len);
    std::vector<std::complex<T>> want(out_n);
    std::vector<char> touched(out_n, 0);
    for (std::size_t l = 0; l < nbatch; ++l) {
        std::vector<std::complex<T>> line(len);
        for (std::size_t p = 0; p < len; ++p) line[p] = src[p * in_stride + l * in_dist];
        if (forward) ref.forward(span<std::complex<T>>(line), fct);
        else         ref.inverse(span<std::complex<T>>(line), fct);
        for (std::size_t p = 0; p < len; ++p) {
            const std::size_t i = p * out_stride + l * out_dist;
            want[i] = line[p];
            touched[i] = 1;
        }
    }
    for (std::size_t i = 0; i < out_n; ++i)
        if (!touched[i]) want[i] = orig_dst[i];

    require_close(dst, want, fft_tol<T>());
}
}

TEMPLATE_TEST_CASE("strides_plan matches per-line plan", "[transforms][strides]", float, double) {
    using T = TestType;
    for (const bool forward : {true, false}) {
        check<T>(64, 8, 1, 64, 1, 64, forward);
        check<T>(64, 8, 1, 96, 1, 80, forward);
        check<T>(64, 16, 1, 64, 16, 1, forward);
        check<T>(37, 11, 1, 37, 11, 1, forward);
        check<T>(64, 37, 37, 1, 37, 1, forward);
        check<T>(1024, 33, 33, 1, 33, 1, forward);
        check<T>(64, 32, 64, 1, 32, 1, forward);
        check<T>(64, 32, 32, 1, 64, 1, forward);
        check<T>(64, 16, 32, 3, 32, 5, forward);
        check<T>(16, 7, 16, 2, 16, 2, forward);
        check<T>(64, 37, 64, 1, 64, 3, forward);
        check<T>(100, 9, 100, 1, 100, 2, forward);
        check<T>(16, 32, 16, 1, 16, 2, forward);
        check<T>(37, 16, 16, 1, 16, 1, forward);
        check<T>(37, 9, 18, 2, 18, 4, forward);
        check<T>(37, 12, 37, 1, 37, 3, forward);
        check<T>(64, 2, 2, 1, 8192, 1, forward);
        check<T>(32, 24, 24, 1, 24, 1, forward);
        check<T>(256, 3, 3, 1, 3, 1, forward);
        check<T>(256, 1, 1, 1, 1, 1, forward);
        // numpy's rfftn column pass: fits_l2_half in place, so tiles of the L1 width and a
        // remainder tile of the run's last column.
        check<T>(256, 129, 129, 1, 129, 1, forward, true);
        check<T>(200, 101, 101, 1, 101, 1, forward, true);
        check<T>(256, 129, 129, 1, 129, 1, forward);
    }
}

// Contiguous output lines from strided input lines: a step along the axis, a step along the batch,
// and Fortran order. The batches give whole and partial vectors of lines, 512 is a critical pitch.
TEMPLATE_TEST_CASE("strides_plan contiguous output lines match per-line plan",
                   "[transforms][strides][numerics]", float, double) {
    using T = TestType;
    constexpr std::size_t W = xsimd::batch<T>::size;
    for (const bool forward : {true, false})
        for (const std::size_t len : {std::size_t{37}, std::size_t{64}, std::size_t{195},
                                      std::size_t{256}, std::size_t{1024}})
            for (const std::size_t nb : {std::size_t{1}, W, 2 * W + 1, 8 * W + 3}) {
                check<T>(len, nb, 2, 2 * len, 1, len, forward);
                check<T>(len, nb, 2, 4096, 1, len + 3, forward);
                check<T>(len, nb, nb, 1, 1, len, forward);
                check<T>(len, nb, 512, 1, 1, len + 3, forward);
                check<T>(len, nb, 3 * nb, 3, 1, len, forward, false, T(2.5));
            }
    admiral::options opts;
    opts.nthreads = 4;
    for (const bool forward : {true, false}) {
        check<T>(256, 129, 2, 512, 1, 256, forward, false, T(2.5), opts);
        check<T>(256, 129, 129, 1, 1, 256, forward, false, T(2.5), opts);
    }
}

// The lane route (in_stride 1, out_dist 1, out_stride != 1): one slab, a per-line tail of W - 1
// lines, and two slabs plus a partial slab and a tail, at a packed, a padded and a power-of-two
// out stride. A host where lane_route_wanted is false runs the same cases on the per-line plan.
TEMPLATE_TEST_CASE("strides_plan lane route matches per-line plan",
                   "[transforms][strides][numerics]", float, double) {
    using T = TestType;
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t KW = admiral::detail::lane_slab_lines<T>();
    for (const bool forward : {true, false})
        for (const std::size_t len : {4 * W, std::size_t{64}, std::size_t{256}})
            for (const std::size_t nb : {KW, KW + W - 1, 2 * KW + W + 1}) {
                check<T>(len, nb, 1, len, nb, 1, forward);
                check<T>(len, nb, 1, len + 3, nb + 5, 1, forward);
                check<T>(len, nb, 1, len, 512, 1, forward);
            }
    admiral::options opts;
    opts.nthreads = 4;
    for (const bool forward : {true, false})
        check<T>(256, 129, 1, 256, 129, 1, forward, false, T(2.5), opts);

    // Within the route the bits do not depend on the out stride.
    constexpr std::size_t len = 256, nb = 2 * KW + W + 1;
    const auto src = make_input<T>(len * nb, 0x1A4E);
    for (const bool forward : {true, false}) {
        std::vector<std::complex<T>> first;
        for (const std::size_t os : {nb, nb + 5, std::size_t{512}}) {
            std::vector<std::complex<T>> dst((len - 1) * os + nb);
            admiral::strides_plan<T> sp(len, nb, 1, len, os, 1);
            if (forward) sp.forward(src.data(), dst.data());
            else         sp.inverse(src.data(), dst.data());
            std::vector<std::complex<T>> got(len * nb);
            for (std::size_t p = 0; p < len; ++p)
                std::copy_n(dst.begin() + std::ptrdiff_t(p * os), nb,
                            got.begin() + std::ptrdiff_t(p * nb));
            if (first.empty()) {
                first = got;
                continue;
            }
            INFO("out_stride " << os << (forward ? " forward" : " inverse"));
            REQUIRE(std::memcmp(got.data(), first.data(), got.size() * sizeof(got[0])) == 0);
        }
    }
}

// Route pins. Every assertion here is a CHECK: a route that stops being taken must report itself
// without aborting the case, and the numerical coverage lives in its own case for the same reason.
TEMPLATE_TEST_CASE("column codelet route admission and narrow width",
                   "[transforms][strides][route]", float, double) {
    using T = TestType;
    using admiral::detail::narrow_col_width;
    constexpr std::size_t W = xsimd::batch<T>::size;
    constexpr std::size_t Wmin = admiral::detail::min_sized_tail_width<T>();

    // Above length 11 a codelet takes no scalar columns, except 12, a granule length, from 24
    // columns on. A granule holds 2 columns.
    constexpr bool granule = admiral::detail::kGranuleFmaddsub;
    // The sanitizer builds have no codelet of length 20, so the rule itself is asked there.
    CHECK(admiral::detail::col_codelet_pays<T>(20, 16));
    CHECK(!admiral::detail::col_codelet_pays<T>(20, 17));
    CHECK(!admiral::detail::make_nd_axis_state<T>(12, 17, true, false).col_codelet);
    CHECK(!admiral::detail::make_nd_axis_state<T>(12, 23, true, false).col_codelet);
    CHECK(admiral::detail::make_nd_axis_state<T>(12, 25, true, false).col_codelet == granule);
    CHECK(admiral::detail::make_nd_axis_state<T>(12, 18, true, false).col_codelet ==
          (granule || sizeof(T) == 8));
    CHECK(admiral::detail::make_nd_axis_state<T>(11, 17, true, false).col_codelet);
    CHECK(admiral::detail::make_nd_axis_state<T>(8, 17, true, false).col_codelet);
    CHECK(!admiral::detail::make_nd_axis_state<T>(96, 17, true, false).col_codelet);
    // Below 8 the col body must be able to vectorise the block: admitted at a whole number of the
    // narrowest sized batch, and only at length 2, 3 or 4. EVERY length below 8 is asserted here, so
    // a predicate that admits or declines one length more than it should cannot pass unnoticed.
    CHECK(admiral::detail::make_nd_axis_state<T>(2, 4 * Wmin, true, false).col_codelet);
    CHECK(admiral::detail::make_nd_axis_state<T>(3, 4 * Wmin, true, false).col_codelet);
    CHECK(admiral::detail::make_nd_axis_state<T>(4, 4 * Wmin, true, false).col_codelet);
    CHECK(!admiral::detail::make_nd_axis_state<T>(5, 4 * Wmin, true, false).col_codelet);
    CHECK(!admiral::detail::make_nd_axis_state<T>(6, 4 * Wmin, true, false).col_codelet);
    CHECK(!admiral::detail::make_nd_axis_state<T>(7, 4 * Wmin, true, false).col_codelet);
    CHECK(!admiral::detail::make_nd_axis_state<T>(4, 4 * Wmin + 1, true, false).col_codelet);

    // A column axis takes the chain of a column pass, and on NEON the chain of a line.
    bool differs = false;
    for (const std::size_t n : {88u, 210u, 440u}) {
        CAPTURE(n);
        const auto axis = admiral::detail::make_nd_axis_state<T>(n, 64, true, false);
        const auto column = admiral::detail::dif_column_chain<T>(n);
        const auto line = admiral::detail::dif_elected_chain<T>(n);
        const auto& chain = XSIMD_WITH_NEON ? line : column;
        REQUIRE(axis.dtw.radices.size() == chain.count);
        differs |= line.count != column.count;
        for (std::size_t k = 0; k < chain.count; ++k) {
            CHECK(axis.dtw.radices[k] == chain[k]);
            differs |= line[k] != column[k];
        }
    }
    CHECK(differs);

    // A block the native batch fills keeps the native batch; an odd block has no sized divisor.
    CHECK(narrow_col_width<T>(W) == 0);
    CHECK(narrow_col_width<T>(4 * W) == 0);
    CHECK(narrow_col_width<T>(W + 1) == 0);
    CHECK(narrow_col_width<T>(1) == 0);
    if constexpr (Wmin < W) {
        // Widest sized batch that divides the block, never wider than the block itself.
        CHECK(narrow_col_width<T>(W / 2) == W / 2);
        CHECK(narrow_col_width<T>(W + W / 2) == W / 2);
        CHECK(narrow_col_width<T>(Wmin) == Wmin);
        CHECK(narrow_col_width<T>(W + Wmin) == Wmin);
    } else {
        // No sized batch is narrower than the native one, so the arm is inert at this ISA level.
        CHECK(narrow_col_width<T>(W + W / 2) == 0);
    }

    using admiral::detail::e2_len_cap;
    using admiral::detail::e2_len_cap_by_l3;
    CHECK(e2_len_cap_by_l3((std::size_t{3} << 20) / 2) == 32);
    CHECK(e2_len_cap_by_l3(std::size_t{4} << 20) == 64);
    CHECK(e2_len_cap_by_l3(std::size_t{5} << 20) == 64);
    CHECK(e2_len_cap_by_l3(0) == 32);

    // The cap prices L3 per PHYSICAL core. These views are synthetic, so no host value reaches the
    // assertions and they fire the same on every machine: an SMT host whose L3 clears 2 MiB per
    // core but not per thread must still cap at 64, and that is the case a logical divisor gets
    // wrong. Fields are {l2, l3, l3_phys_cores, l1d}.
    using admiral::detail::cache_bytes;
    using admiral::detail::e2_len_cap_of;
    constexpr std::size_t kMiB = std::size_t{1} << 20;
    CHECK(e2_len_cap_of({kMiB, 45 * kMiB, 16, kMiB}) == 64); // SMT, 2.81 MiB per core
    CHECK(e2_len_cap_of({kMiB, 45 * kMiB, 32, kMiB}) == 32); // no SMT, 1.41 MiB per core
    CHECK(e2_len_cap_of({kMiB, 64 * kMiB, 32, kMiB}) == 64); // SMT, exactly 2 MiB: the boundary
    CHECK(e2_len_cap_of({kMiB, 64 * kMiB, 64, kMiB}) == 32); // no SMT, 1 MiB per core
    CHECK(e2_len_cap_of({kMiB, 0, 16, kMiB}) == 32);         // unprobed L3
    CHECK(e2_len_cap_of({kMiB, 45 * kMiB, 0, kMiB}) == 32);  // unprobed topology

    const cache_bytes& cc = admiral::detail::cpu_cache();
    if (cc.l3_phys_cores != 0 && cc.l3 != 0)
        CHECK(e2_len_cap() == e2_len_cap_by_l3(cc.l3 / cc.l3_phys_cores));

    CHECK(admiral::detail::make_nd_axis_state<T>(64, 16, true, false).col_codelet ==
          (e2_len_cap() == 64 && admiral::detail::is_codelet_catalog(64)));
}

TEMPLATE_TEST_CASE("column codelet lens <= 64 match per-line plan, tails included",
                   "[transforms][strides][numerics]", float, double) {
    using T = TestType;
    constexpr std::size_t W = xsimd::batch<T>::size;
    // W/2 and W + W/2 are the widths that enter the narrow body; the odd counts keep the
    // scalar-staged tail covered. CHECK, not REQUIRE: losing the route must not skip the numbers.
    if constexpr (admiral::detail::min_sized_tail_width<T>() < W)
        CHECK(admiral::detail::narrow_col_width<T>(W + W / 2) != 0);
    for (const bool forward : {true, false})
        for (const std::size_t nbatch : {std::size_t{3}, std::size_t{7}, std::size_t{17},
                                         W / 2, W + W / 2}) {
            for (const std::size_t len :
                 {std::size_t{2}, std::size_t{4}, std::size_t{8}, std::size_t{16},
                  std::size_t{20}, std::size_t{32}, std::size_t{33}, std::size_t{60},
                  std::size_t{64}})
                check<T>(len, nbatch, nbatch, 1, nbatch, 1, forward);
            check<T>(96, nbatch, nbatch, 1, nbatch, 1, forward);
            check<T>(192, nbatch, nbatch, 1, nbatch, 1, forward);
        }
}

TEMPLATE_TEST_CASE("strides_plan in place and scaled", "[transforms][strides]", float, double) {
    using T = TestType;
    constexpr std::size_t len = 60, nbatch = 20;
    const auto orig = make_input<T>(len * nbatch, 0x1ACE);
    auto data = orig;
    admiral::strides_plan<T> lp(len, nbatch, nbatch, 1, nbatch, 1);
    lp.inverse(data.data(), data.data());
    admiral::plan<T> ref(len);
    for (std::size_t l = 0; l < nbatch; ++l) {
        std::vector<std::complex<T>> want(len), got(len);
        for (std::size_t p = 0; p < len; ++p) want[p] = orig[p * nbatch + l];
        ref.inverse(span<std::complex<T>>(want));
        for (std::size_t p = 0; p < len; ++p) got[p] = data[p * nbatch + l];
        require_close(got, want, fft_tol<T>());
    }

    {
        const auto rows_orig = make_input<T>(len * nbatch, 0x0FF1);
        auto rows = rows_orig;
        admiral::strides_plan<T> rp(len, nbatch, 1, len, 1, len);
        rp.forward(rows.data(), rows.data());
        admiral::plan<T> rref(len);
        for (std::size_t l = 0; l < nbatch; ++l) {
            std::vector<std::complex<T>> want(rows_orig.begin() + std::ptrdiff_t(l * len),
                                              rows_orig.begin() + std::ptrdiff_t((l + 1) * len));
            rref.forward(span<std::complex<T>>(want));
            std::vector<std::complex<T>> got(rows.begin() + std::ptrdiff_t(l * len),
                                             rows.begin() + std::ptrdiff_t((l + 1) * len));
            require_close(got, want, fft_tol<T>());
        }
    }

    {
        admiral::options opts;
        opts.nthreads = 4;
        const auto tsrc = make_input<T>(len * nbatch, 0x7413);
        std::vector<std::complex<T>> tout(len * nbatch);
        admiral::strides_plan<T> tp(len, nbatch, nbatch, 1, nbatch, 1, opts);
        tp.forward(tsrc.data(), tout.data());
        admiral::plan<T> tref(len);
        for (std::size_t l = 0; l < nbatch; ++l) {
            std::vector<std::complex<T>> want(len), got(len);
            for (std::size_t p = 0; p < len; ++p) want[p] = tsrc[p * nbatch + l];
            tref.forward(span<std::complex<T>>(want));
            for (std::size_t p = 0; p < len; ++p) got[p] = tout[p * nbatch + l];
            require_close(got, want, fft_tol<T>());
        }
    }

    const auto src = make_input<T>(len * nbatch, 0x5CA1E);
    std::vector<std::complex<T>> out(len * nbatch);
    std::vector<std::complex<T>> want(len * nbatch);
    lp.forward(src.data(), out.data(), T(2.5));
    admiral::plan<T> ref2(len);
    for (std::size_t l = 0; l < nbatch; ++l) {
        std::vector<std::complex<T>> line(len);
        for (std::size_t p = 0; p < len; ++p) line[p] = src[p * nbatch + l];
        ref2.forward(span<std::complex<T>>(line), T(2.5));
        for (std::size_t p = 0; p < len; ++p) want[p * nbatch + l] = line[p];
    }
    require_close(out, want, fft_tol<T>());
}

TEMPLATE_TEST_CASE("strides_plan degenerate and rejected geometry", "[transforms][strides]",
                   float, double) {
    using T = TestType;
    const auto src = make_input<T>(4, 0x1DE71);
    std::vector<std::complex<T>> out(4);
    admiral::strides_plan<T> lp(1, 4, 1, 1, 1, 1);
    lp.forward(src.data(), out.data(), T(3));
    for (std::size_t i = 0; i < 4; ++i) REQUIRE(out[i] == src[i] * T(3));

    REQUIRE_THROWS_AS((admiral::strides_plan<T>(0, 4, 1, 1, 1, 1)), admiral::size_error);
    REQUIRE_THROWS_AS((admiral::strides_plan<T>(4, 0, 1, 1, 1, 1)), admiral::size_error);
    REQUIRE_THROWS_AS((admiral::strides_plan<T>(4, 4, 0, 1, 1, 1)), admiral::size_error);
    REQUIRE_THROWS_AS((admiral::strides_plan<T>(4, 4, 1, 1, 0, 1)), admiral::size_error);
    REQUIRE_THROWS_AS((admiral::strides_plan<T>(4, 4, 4, 0, 4, 1)), admiral::size_error);
    REQUIRE_THROWS_AS((admiral::strides_plan<T>(4, 4, 4, 1, 4, 0)), admiral::size_error);

    REQUIRE_NOTHROW((admiral::strides_plan<T>(4, 1, 1, 0, 1, 0)));

    constexpr std::size_t big = std::numeric_limits<std::size_t>::max() / 2;
    REQUIRE_THROWS_AS((admiral::strides_plan<T>(big, 4, 1, 1, 1, 1)), admiral::size_error);

    auto data = make_input<T>(16, 0xBAD);
    admiral::strides_plan<T> bad(4, 4, 4, 1, 1, 4);
    REQUIRE_THROWS_AS(bad.forward(data.data(), data.data()), admiral::size_error);
}

namespace {

template<typename T>
void require_align_stable(std::size_t len, std::size_t nbatch, bool forward, bool axis) {
    constexpr std::size_t kOff = 16;
    const std::size_t n = len * nbatch;
    const auto in = make_input<T>(n, 0xA11C);
    std::vector<std::complex<T>> ref(n);

    for (std::size_t off = 0; off < kOff; ++off) {
        std::vector<std::complex<T>> buf(n + kOff);
        std::copy(in.begin(), in.end(), buf.begin() + static_cast<std::ptrdiff_t>(off));
        std::complex<T>* const p = buf.data() + off;
        if (axis) {
            const std::size_t shape[2] = {len, nbatch};
            admiral::axis_plan<T> ap(span<const std::size_t>(shape, 2), 0, forward);
            ap.execute(p, {}, {});
        } else {
            admiral::strides_plan<T> sp(len, nbatch, nbatch, 1, nbatch, 1);
            if (forward) sp.forward(p, p);
            else         sp.inverse(p, p);
        }
        if (off == 0) {
            std::copy(p, p + n, ref.begin());
            continue;
        }
        std::size_t diffs = 0;
        for (std::size_t i = 0; i < n; ++i)
            if (std::memcmp(&p[i], &ref[i], sizeof(std::complex<T>)) != 0) ++diffs;
        INFO("offset " << off << " len " << len << " nbatch " << nbatch
                       << (axis ? " axis_plan" : " strides_plan")
                       << (forward ? " forward" : " inverse"));
        REQUIRE(diffs == 0);
    }
}

template<typename T>
void require_output_layout_stable(std::size_t len, std::size_t nbatch, std::size_t in_stride,
                                  std::size_t in_dist, bool forward) {
    const std::size_t n = len * nbatch;
    const std::size_t in_n = (len - 1) * in_stride + (nbatch - 1) * in_dist + 1;
    const auto src = make_input<T>(in_n, 0x0517);
    std::vector<std::complex<T>> ref(n);

    const std::size_t layouts[][2] = {{nbatch, 1}, {8192, 1}, {1, len}, {2, 2 * len}};
    bool first = true;
    for (const auto& lo : layouts) {
        const std::size_t os = lo[0], od = lo[1];
        std::vector<std::complex<T>> dst((len - 1) * os + (nbatch - 1) * od + 1);
        admiral::strides_plan<T> sp(len, nbatch, in_stride, in_dist, os, od);
        if (forward) sp.forward(src.data(), dst.data());
        else         sp.inverse(src.data(), dst.data());
        std::size_t diffs = 0;
        for (std::size_t p = 0; p < len; ++p)
            for (std::size_t l = 0; l < nbatch; ++l) {
                const std::complex<T>& got = dst[p * os + l * od];
                std::complex<T>& want = ref[p * nbatch + l];
                if (first) want = got;
                else if (std::memcmp(&got, &want, sizeof got) != 0) ++diffs;
            }
        first = false;
        INFO("len " << len << " nbatch " << nbatch << " in_stride " << in_stride
                    << " out (" << os << ", " << od << ")"
                    << (forward ? " forward" : " inverse"));
        REQUIRE(diffs == 0);
    }
}

}

TEMPLATE_TEST_CASE("strides_plan bits do not depend on the output layout",
                   "[transforms][strides][numerics]", float, double) {
    using T = TestType;
    for (const bool forward : {true, false}) {
        require_output_layout_stable<T>(64, 2, 2, 1, forward);
        require_output_layout_stable<T>(60, 2, 2, 1, forward);
        require_output_layout_stable<T>(64, 2, 8192, 1, forward);
        require_output_layout_stable<T>(64, 8, 1, 64, forward);
        // Granule-covered lengths: the dialect engages inside the col arm, and its
        // admission reads only (N, T, ISA, counts) -- never a stride -- so a strides
        // case at N = 12/24 pins the output-layout invariance under the dialect.
        require_output_layout_stable<T>(12, 4, 4, 1, forward);
        require_output_layout_stable<T>(24, 2, 2, 1, forward);
        // The lane DFT: whole tiles, a partial one and lines that are too few for a tile.
        for (const std::size_t nb : {std::size_t{8}, std::size_t{23}, std::size_t{33}}) {
            require_output_layout_stable<T>(37, nb, nb, 1, forward);
            require_output_layout_stable<T>(134, nb, 1, 134, forward);
            require_output_layout_stable<T>(134, nb, 2, 268, forward);
        }
    }
}

TEMPLATE_TEST_CASE("column engine is bit-identical across alignment classes",
                   "[transforms][strides][numerics]", float, double) {
    using T = TestType;
    // e2_len_cap() decides which length detects a stripped pin. 60 detects only at cap 32; at
    // cap 64 it routes the col codelet, which is bit-stable unpinned. At cap 64 gcc still detects
    // at 96 but clang detects nowhere else here, so 81 is what keeps this case able to fail under
    // clang on a host with >= 2 MiB of L3 per physical core. 81 is not in CODELET_CATALOG_SIZES
    // and exceeds kColCodeletMax, so no cap can route it to the codelet.
    for (const std::size_t len : {std::size_t{20}, std::size_t{60}, std::size_t{81},
                                  std::size_t{96}, std::size_t{192}, std::size_t{256},
                                  std::size_t{1024}})
        for (const bool forward : {true, false})
            for (const bool axis : {true, false})
                for (const std::size_t nbatch :
                     {std::size_t{16}, xsimd::batch<T>::size + xsimd::batch<T>::size / 2})
                    require_align_stable<T>(len, nbatch, forward, axis);
}
