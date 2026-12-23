// An explicit thread count of the batch plans (split_batch_threads: the axis and strides plans)
// and of the r2r plan. A threaded build makes a pool of that width when the count is above 1.
// A serial build (ADM_THREADS 0) makes no pool for any count: its resolve_nthreads gives 1. A
// serial pool object would still change the plan: resolve_line_plan reads a pool as present.
// The poison twin builds this file with -DADM_THREAD_REQUEST_POISON, which expects the pools of
// the other build. Its checks then fail (ctest WILL_FAIL).
#include <catch2/catch_template_test_macros.hpp>

#include <admiral/admiral.hpp>
#include <admiral/detail/r2r.hpp>
#include <admiral/detail/thread_pool.hpp>

#include <cstddef>
#include <memory>

#include "cpp_api.hpp"

namespace admiral::detail {
// r2r_plan names this struct as its friend.
struct route_census_access {
    template<typename T>
    static const thread_pool* r2r_pool(const r2r_plan<T>& p) {
        return p.pool_.get();
    }
};
} // namespace admiral::detail

TEMPLATE_TEST_CASE("an explicit thread count sizes the pool of the batch and r2r plans",
                   "[threads]", float, double) {
    using T = TestType;
    using namespace admiral::detail;
#ifdef ADM_THREAD_REQUEST_POISON
    constexpr bool threads = ADM_THREADS == 0;
#else
    constexpr bool threads = ADM_THREADS != 0;
#endif
    std::size_t batch = 0, single = 0;
    for (const std::size_t nt : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4}}) {
        // The batch gate is lines >= 2 and total >= kThreadMinElems: each side of each bound.
        for (const std::size_t lines : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
            for (const std::size_t len : {kThreadMinElems / lines, kThreadMinElems / lines + 1}) {
                const std::size_t total = lines * len;
                const bool gate = lines >= 2 && total >= kThreadMinElems;
                for (const bool price : {false, true}) {
                    std::unique_ptr<thread_pool> pool;
                    const std::size_t axis =
                        split_batch_threads<T>(nt, total, lines, len, pool, false, price);
                    CAPTURE(nt, lines, len, total, price, axis);
                    CHECK((pool != nullptr) == (gate && threads && nt > 1));
                    if (pool)
                        CHECK(pool->size() == nt);
                    CHECK(axis == (gate ? 1 : nt));
                    ++(gate ? batch : single);
                }
            }
        }
        for (const std::size_t rows : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
            admiral::options opts;
            opts.nthreads = nt;
            const r2r_body<T> r2r(64, admiral::r2r_kind::dct2, rows, opts);
            const thread_pool* pool = route_census_access::r2r_pool<T>(r2r);
            CAPTURE(nt, rows);
            CHECK((pool != nullptr) == (threads && nt > 1 && rows > 1));
            if (pool)
                CHECK(pool->size() == nt);
        }
    }
    CAPTURE(batch, single);
    REQUIRE(batch > 0);
    REQUIRE(single > 0);
}
