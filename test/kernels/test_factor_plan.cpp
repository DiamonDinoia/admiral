#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <vector>

#include <admiral/detail/twiddles.hpp>

#include <map>

namespace {

template<typename T>
double plan_cost(std::size_t N, const admiral::detail::dif_factor_plan& plan) {
    double cost = 0.0;
    std::size_t n = N;
    for (std::size_t i = 0; i < plan.count; ++i) {
        const std::size_t radix = plan[i];
        cost += admiral::detail::dif_stage_rank<T>(N, n, radix);
        n /= radix;
    }
    return cost;
}

template<typename T>
void enumerate_best(std::size_t N, std::size_t n, double partial, double& best) {
    if (n == 1) {
        best = std::min(best, partial);
        return;
    }
    for (const std::size_t radix : admiral::detail::dif_candidate_radices) {
        if (n % radix != 0 || !admiral::detail::dif_radix_admissible(N, radix)) continue;
        enumerate_best<T>(N, n / radix, partial + admiral::detail::dif_stage_rank<T>(N, n, radix),
                          best);
    }
}

template<typename T>
void check_optimal(std::size_t N) {
    const auto plan = admiral::detail::dif_elected_chain<T>(N);
    REQUIRE(plan.count > 0);

    std::size_t product = 1;
    for (std::size_t i = 0; i < plan.count; ++i) {
        const std::size_t radix = plan[i];
        REQUIRE(std::find(admiral::detail::dif_candidate_radices.begin(),
                          admiral::detail::dif_candidate_radices.end(),
                          radix) != admiral::detail::dif_candidate_radices.end());
        product *= radix;
    }
    REQUIRE(product == N);
    if ((N & (N - 1u)) == 0u && N >= admiral::detail::kDifFuseMinN<T>) return;

    double best = std::numeric_limits<double>::max();
    enumerate_best<T>(N, N, 0.0, best);
    REQUIRE(best < std::numeric_limits<double>::max());
    constexpr double kReassocEps = 1e-12;
    REQUIRE(plan_cost<T>(N, plan) <= best * (1.0 + kReassocEps));
}

}

template<typename T>
std::size_t valley_passes(std::size_t N, const admiral::detail::dif_factor_plan& p) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    std::size_t n = N, valley = 0;
    for (std::size_t i = 0; i < p.count; ++i) {
        const std::size_t ido = n / p[i];
        if (ido > 1 && ido < W) ++valley;
        n = ido;
    }
    return valley;
}

TEMPLATE_TEST_CASE("DIF factor planner never elects an avoidable valley pass", "[factor_plan]",
                   float, double) {
    using namespace admiral::detail;
    if (dif_valley_penalty<TestType>(2, 2) == 0.0)
        SKIP("the rows of this key price a short stage, or no stage is short: no veto to check");
    for (std::size_t N = 2; N <= 4096; ++N) {
        const auto plan = dif_elected_chain<TestType>(N);
        if (plan.count == 0) continue;
        if ((N & (N - 1u)) == 0u && N >= kDifFuseMinN<TestType>) continue;
        // No avoidable valley among the chains that the election draws from.
        const dif_chain_list c = dif_chain_candidates<TestType>(N);
        std::size_t min_valley = std::numeric_limits<std::size_t>::max();
        for (std::size_t k = 0; k < c.count; ++k)
            min_valley = std::min(min_valley, valley_passes<TestType>(N, c[k]));
        if (min_valley == std::numeric_limits<std::size_t>::max()) continue;
        CAPTURE(N);
        REQUIRE(valley_passes<TestType>(N, plan) == min_valley);
    }
}

TEMPLATE_TEST_CASE("DIF factor planner is optimal for modeled cost", "[factor_plan]",
                   float, double) {
    using namespace admiral::detail;
    const auto additively_priced = [](const dif_factor_plan& p) {
        for (std::size_t i = 0; i < p.count; ++i)
            if (std::find(dif_candidate_radices.begin(), dif_candidate_radices.end(), p[i])
                == dif_candidate_radices.end())
                return false;
        return true;
    };
    for (std::size_t N = 2; N <= 512; ++N) {
        const dif_factor_plan plan = dif_elected_chain<TestType>(N);
        if (plan.count == 0 || !additively_priced(plan)) continue;
        CAPTURE(N);
        check_optimal<TestType>(N);
    }
    for (const std::size_t N : {720u, 1000u, 1024u, 2048u, 2520u, 4096u}) {
        CAPTURE(N);
        check_optimal<TestType>(N);
    }
}

TEMPLATE_TEST_CASE("dif candidate list: legal, distinct, and the election lands on it",
                   "[factor_plan]", float, double) {
    using namespace admiral::detail;
    const auto census = [](std::size_t N) {
        const dif_chain_list c = dif_chain_candidates<TestType>(N);
        CAPTURE(N, c.count);
        REQUIRE(c.count >= 1);
        REQUIRE(c.count <= kDifCandidates);
        for (std::size_t k = 0; k < c.count; ++k) {
            CAPTURE(k);
            std::size_t prod = 1;
            for (std::size_t i = 0; i < c[k].count; ++i)
                prod *= c[k][i];
            REQUIRE(prod == N);
            if (dif_chain_shape_ok<TestType>(N, c[k]))
                for (std::size_t i = 0; i < c[k].count; ++i) {
                    const std::size_t r = c[k][i];
                    CAPTURE(i, r);
                    if (!dif_is_generic_radix(r))
                        REQUIRE(in_seq(dif_radix_set{}, r));
                }
            for (std::size_t j = 0; j < k; ++j)
                REQUIRE_FALSE((c[j].count == c[k].count &&
                               std::equal(c[j].radices.begin(),
                                          c[j].radices.begin()
                                              + static_cast<std::ptrdiff_t>(c[j].count),
                                          c[k].radices.begin())));
        }
        const auto top = dif_chain_candidates<TestType>(N, 1)[0];
        REQUIRE(top.count == c[0].count);
        REQUIRE(std::equal(top.radices.begin(),
                       top.radices.begin() + static_cast<std::ptrdiff_t>(top.count),
                       c[0].radices.begin()));
        const auto el = dif_elected_chain<TestType>(N);
        bool member = false;
        for (std::size_t k = 0; k < c.count; ++k)
            member = member || (el.count == c[k].count &&
                                std::equal(el.radices.begin(),
                                           el.radices.begin()
                                               + static_cast<std::ptrdiff_t>(el.count),
                                           c[k].radices.begin()));
        REQUIRE(member);
        bool any_ok = false;
        for (std::size_t k = 0; k < c.count; ++k)
            any_ok = any_ok || dif_chain_shape_ok<TestType>(N, c[k]);
        REQUIRE(any_ok == dif_chain_shape_ok<TestType>(N, el));
    };
    for (std::size_t N = 2; N <= 20000; ++N) census(N);
    for (const std::size_t N : {std::size_t{25575}, std::size_t{30000}, std::size_t{58960},
                                std::size_t{90475}, std::size_t{100000}, std::size_t{113876},
                                std::size_t{122220}, std::size_t{160688}, std::size_t{194000},
                                std::size_t{206360}, std::size_t{218889}, std::size_t{245630},
                                std::size_t{262144}, std::size_t{390625}, std::size_t{1048575}})
        census(N);
}

TEMPLATE_TEST_CASE("generic radices are admissible at any chain position",
                   "[factor_plan]", float, double) {
    using namespace admiral::detail;
    CHECK(dif_chain_shape_ok<TestType>(188, dif_factor_plan{2, 47, 2}));
    CHECK(dif_chain_shape_ok<TestType>(124, dif_factor_plan{2, 31, 2}));
    CHECK(dif_chain_shape_ok<TestType>(1504, dif_factor_plan{2, 47, 4, 4}));
    CHECK(dif_chain_shape_ok<TestType>(94, dif_factor_plan{2, 47}));
    CHECK(dif_chain_shape_ok<TestType>(94, dif_factor_plan{47, 2}));
    CHECK_FALSE(dif_chain_shape_ok<TestType>(188, dif_factor_plan{2, 211, 2}));
}

TEMPLATE_TEST_CASE("a wide radix in the valley outprices a narrow one", "[factor_plan]",
                   float, double) {
    using namespace admiral::detail;
    constexpr std::size_t W = xsimd::batch<TestType>::size;
    // A table of 8 or more lanes prices the short stage in its rows, without a veto.
    constexpr bool priced = W >= 8 && dif_cost_table_has_t<dif_cost_table_t<TestType>>::value;
    if constexpr (priced) {
        CHECK(dif_valley_penalty<TestType>(2, 15) == 0.0);
    } else if constexpr (W > 2) {
        CHECK(dif_valley_penalty<TestType>(2, 5) > 0.0);
        CHECK(dif_valley_penalty<TestType>(2, 15) > dif_valley_penalty<TestType>(2, 5));
    }
    CHECK(dif_valley_penalty<TestType>(W, 15) == 0.0);
    const auto chain = dif_elected_chain<TestType>(120);
    REQUIRE(chain.count >= 2);
    if constexpr (W > 8)
        CHECK(chain[0] != 15u);
    // measured: SPR, Icelake, Genoa, 2026-12-24. 9 x 10 is slower by 12% to 32% (f64, 512-bit).
    if constexpr (W == 8 && sizeof(TestType) == 8)
        CHECK(dif_elected_chain<TestType>(90)[0] != 9u);
}

TEMPLATE_TEST_CASE("baked elected chain table rows match this build's live election",
                   "[factor_plan]", float, double) {
    using namespace admiral::detail;
    // No build may ship a chain its live election would not elect. Every size the table
    // covers is checked: on a key with a table the shipped chain is the row, elsewhere the
    // live election itself.
    std::size_t sizes = 0;
    for (std::size_t n = 2; n <= kDifElectedMaxN; ++n) {
        if (!dif_elected_size(n)) continue;
        CAPTURE(n);
        ++sizes;
        const dif_factor_plan live = dif_elected_chain<TestType, false>(n);
        const dif_factor_plan shipped = dif_elected_chain<TestType, true>(n);
        REQUIRE(shipped.count == live.count);
        for (std::size_t k = 0; k < live.count; ++k) REQUIRE(shipped[k] == live[k]);
    }
    REQUIRE(sizes == 136);
    if constexpr (dif_elected_table_applies<TestType>) {
        // The table holds every covered size once, ascending, each row a factorization of n
        // over radices this build dispatches.
        const auto& rows = dif_elected_table_t<TestType>::rows;
        REQUIRE(sizeof(rows) / sizeof(rows[0]) == sizes);
        std::size_t prev = 0;
        for (const dif_elected_row& row : rows) {
            CAPTURE(row.n);
            REQUIRE(row.n > prev);
            REQUIRE(dif_elected_size(row.n));
            prev = row.n;
            std::size_t prod = 1;
            for (std::size_t k = 0; k < row.count; ++k) {
                prod *= row.radix[k];
                if (!dif_is_generic_radix(row.radix[k]))
                    REQUIRE(in_seq(dif_radix_set{}, row.radix[k]));
            }
            REQUIRE(prod == row.n);
            const dif_elected_row* hit = dif_elected_lookup<TestType>(row.n);
            REQUIRE(hit == &row);
        }
    }
}

// More than 128 divisors overflow the stack rows of dif_chain_dp, so the election takes the heap
// rows. 110880 = 2^5 * 3^2 * 5 * 7 * 11 has 144 divisors.
TEMPLATE_TEST_CASE("DIF factor planner elects over more than 128 divisors", "[factor_plan]", float,
                   double) {
    using namespace admiral::detail;
    constexpr std::size_t N = 110880;
    std::vector<std::size_t> divs; // the reference: every d that divides N
    for (std::size_t d = 1; d <= N; ++d)
        if (N % d == 0)
            divs.push_back(d);
    REQUIRE(divs.size() == 144);

    std::size_t stack[128];
    REQUIRE(ascending_divisors_into(N, stack, 128) == 0);
    std::vector<std::size_t> into(144);
    REQUIRE(ascending_divisors_into(N, into.data(), into.size()) == 144);
    REQUIRE(into == divs);

    check_optimal<TestType>(N);
}

TEMPLATE_TEST_CASE("the chain of a column pass has the least column price", "[factor_plan]", float,
                   double) {
    using namespace admiral::detail;
    // The reference: the least price of every length, without radix 25 in [0] and with it in [1].
    // The first radix 15 of a chain has the price of the last stage, each other one the inner price.
    std::vector<double> least[2];
    for (auto& row : least) {
        row.assign(4097, std::numeric_limits<double>::max());
        row[1] = 0.0;
    }
    std::size_t sizes = 0;
    for (std::size_t n = 2; n <= 4096; ++n) {
        if (!is_11_smooth(n))
            continue;
        CAPTURE(n);
        for (const std::size_t with25 : {0u, 1u})
            for (const std::size_t r : dif_candidate_radices)
                if (n % r == 0 && r != 15 && (r != 25 || with25 == 1))
                    least[with25][n] =
                        std::min(least[with25][n], least[with25][n / r] + dif_column_price(r));
    }
    constexpr bool regs32 = poet::vector_register_count() >= 32;
    for (std::size_t n = 2; n <= 4096; ++n) {
        if (!is_11_smooth(n) || n == 6 || n == 32 || (regs32 && n == 128))
            continue;
        CAPTURE(n);
        double best = least[is_pentanomial(n)][n];
        double fifteens = 0.0;
        for (std::size_t m = n; m % 15 == 0 && in_seq(dif_radix_set{}, 15); m /= 15) {
            fifteens += dif_column_price(15, m == n);
            best = std::min(best, fifteens + least[is_pentanomial(n)][m / 15]);
        }
        ++sizes;
        const dif_factor_plan chain = dif_column_chain<TestType>(n, 16);
        std::size_t product = 1;
        double price = 0.0;
        for (std::size_t k = 0; k < chain.count; ++k) {
            REQUIRE(in_seq(dif_radix_set{}, chain[k]));
            product *= chain[k];
            price += dif_column_price(chain[k], k + 1 == chain.count);
        }
        REQUIRE(product == n);
        REQUIRE(price <= best * (1.0 + 1e-12));
        // The radices ascend up to the last stage. A chain that does not end in its largest radix
        // ends in the radix that has to run last.
        const auto first = chain.radices.begin();
        const auto last = first + static_cast<std::ptrdiff_t>(chain.count) - 1;
        REQUIRE(std::is_sorted(first, last));
        const auto runs = [&](std::size_t r) { return std::find(first, last + 1, r) != last + 1; };
        const bool small_last =
            sizeof(TestType) == 8 && !regs32 && (!has_single_bit(n) || n == 1024);
        const std::size_t end = !small_last ? 15 : runs(4) ? 4 : 3;
        REQUIRE(*last == (runs(end) ? end : *std::max_element(first, last + 1)));
    }
    REQUIRE(sizes > 0);
    for (const std::size_t n : {std::size_t{6}, std::size_t{8192}})
        REQUIRE(dif_column_chain<TestType>(n).radices == dif_elected_chain<TestType>(n).radices);
    const auto runs_as = [](std::size_t n, std::size_t l2_ways, const dif_factor_plan& want,
                            std::size_t threads = 1) {
        CAPTURE(n, l2_ways, threads);
        REQUIRE(dif_column_chain<TestType>(n, l2_ways, threads).radices == want.radices);
    };
    runs_as(32, 8, {8, 4});
    runs_as(32, 16, {8, 4});
    runs_as(4096, 8, {8, 8, 8, 8});
    if constexpr (regs32) {
        const dif_factor_plan chain = dif_column_chain<TestType>(100);
        REQUIRE(chain.count == 2);
        REQUIRE(chain[0] == 10);
        runs_as(128, 8, {16, 8});
        runs_as(128, 16, {16, 8});
        runs_as(512, 8, {4, 16, 8});
        runs_as(512, 8, {4, 16, 8}, 31);
        runs_as(512, 8, sizeof(TestType) == 8 ? dif_factor_plan{16, 32} : dif_factor_plan{8, 8, 8},
                32);
        runs_as(512, 9, {16, 32});
        runs_as(512, 9, {16, 32}, 32);
    } else {
        runs_as(64, 8, {4, 4, 4});
        runs_as(64, 9, {8, 8});
        runs_as(512, 8, {4, 8, 4, 4});
        runs_as(512, 9, {8, 8, 8});
        runs_as(1024, 8, {4, 4, 4, 4, 4});
    }
}
