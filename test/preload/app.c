/* Plain FFTW program. It includes the real <fftw3.h> and knows nothing about admiral.
 * It uses the subset of the shim: c2c, r2c and c2r of 1-D, 2-D, 3-D and generic rank, the
 * advanced r2c, c2r and r2r layouts, both precisions. It calls every function in the shim's
 * export list.
 * Each array prints as "<tag> <index> <re> <im>" with full precision. */
#include <fftw3.h>

#include <math.h>
#include <stdio.h>

#define DIMS_1 60
#define DIMS_2 12, 10
#define DIMS_3 6, 8, 10

static double sample(long i, int part) {
    return sin(0.37 * (double)i + 1.1 * (double)part) + 0.25 * cos(0.011 * (double)(i * i));
}

/* One planner call per rank, so the binding check sees plan_dft_1d. */
#define PLAN_1(PFX, I, O, SIGN) PFX##_plan_dft_1d(n[0], I, O, SIGN, FFTW_ESTIMATE)
#define PLAN_2(PFX, I, O, SIGN) PFX##_plan_dft_2d(n[0], n[1], I, O, SIGN, FFTW_ESTIMATE)
#define PLAN_3(PFX, I, O, SIGN) PFX##_plan_dft_3d(n[0], n[1], n[2], I, O, SIGN, FFTW_ESTIMATE)
#define PLAN_G(PFX, I, O, SIGN) \
    PFX##_plan_dft((int)(sizeof n / sizeof n[0]), n, I, O, SIGN, FFTW_ESTIMATE)

/* PL picks the planner call, RANK sets the length of n. The forward input comes from
 * alloc_complex, the middle array from malloc, and a second input from alloc_real.
 * execute_dft runs the forward plan on that second input, which holds half the first. */
#define DEFINE_CASE(NAME, TYPE, PFX, FMT, PL, RANK, ...)                                      \
    static int NAME(const char* tag) {                                                        \
        const int n[RANK] = {__VA_ARGS__};                                                    \
        int total = 1;                                                                        \
        for (int d = 0; d < (RANK); ++d) total *= n[d];                                       \
        PFX##_complex* in = PFX##_alloc_complex((size_t)total);                               \
        PFX##_complex* mid = PFX##_malloc((size_t)total * sizeof(PFX##_complex));             \
        PFX##_complex* back = PFX##_alloc_complex((size_t)total);                             \
        PFX##_complex* in2 = (PFX##_complex*)PFX##_alloc_real(2 * (size_t)total);             \
        PFX##_complex* mid2 = PFX##_alloc_complex((size_t)total);                             \
        if (!in || !mid || !back || !in2 || !mid2) return 1;                                  \
        PFX##_plan fwd = PLAN_##PL(PFX, in, mid, FFTW_FORWARD);                               \
        PFX##_plan bwd = PLAN_##PL(PFX, mid, back, FFTW_BACKWARD);                            \
        if (!fwd || !bwd) return 1;                                                           \
        for (int i = 0; i < total; ++i) {                                                     \
            in[i][0] = (TYPE)sample(i, 0);                                                    \
            in[i][1] = (TYPE)sample(i, 1);                                                    \
            in2[i][0] = (TYPE)(0.5 * sample(i, 0));                                           \
            in2[i][1] = (TYPE)(0.5 * sample(i, 1));                                           \
        }                                                                                     \
        PFX##_execute(fwd);                                                                   \
        PFX##_execute(bwd);                                                                   \
        PFX##_execute_dft(fwd, in2, mid2);                                                    \
        for (int i = 0; i < total; ++i)                                                       \
            printf("%sf %d " FMT " " FMT "\n", tag, i, (double)mid[i][0], (double)mid[i][1]); \
        for (int i = 0; i < total; ++i)                                                       \
            printf("%sb %d " FMT " " FMT "\n", tag, i, (double)back[i][0], (double)back[i][1]); \
        for (int i = 0; i < total; ++i)                                                       \
            printf("%sx %d " FMT " " FMT "\n", tag, i, (double)mid2[i][0], (double)mid2[i][1]); \
        PFX##_destroy_plan(fwd);                                                              \
        PFX##_destroy_plan(bwd);                                                              \
        PFX##_free(in);                                                                       \
        PFX##_free(mid);                                                                      \
        PFX##_free(back);                                                                     \
        PFX##_free(in2);                                                                      \
        PFX##_free(mid2);                                                                     \
        return 0;                                                                             \
    }

DEFINE_CASE(case_d1, double, fftw, "%.17g", 1, 1, DIMS_1)
DEFINE_CASE(case_d2, double, fftw, "%.17g", 2, 2, DIMS_2)
DEFINE_CASE(case_d3, double, fftw, "%.17g", 3, 3, DIMS_3)
DEFINE_CASE(case_dg, double, fftw, "%.17g", G, 2, 9, 14)
DEFINE_CASE(case_f1, float, fftwf, "%.9g", 1, 1, DIMS_1)
DEFINE_CASE(case_f2, float, fftwf, "%.9g", 2, 2, DIMS_2)
DEFINE_CASE(case_f3, float, fftwf, "%.9g", 3, 3, DIMS_3)
DEFINE_CASE(case_fg, float, fftwf, "%.9g", G, 2, 9, 14)

/* Real transforms: a 6 x 10 real array. The four r2c planners read it as 1-D (60), 2-D, 3-D
 * (3 x 2 x 10) and generic rank; each c2r planner inverts its spectrum. The advanced planners take
 * a batch of 2 transforms of 24 with strides. The new-array executes rerun the plans on copies. */
#define PRINT_C(TAG, A, N, FMT)                                                               \
    for (int i = 0; i < (N); ++i)                                                             \
        printf("%s%s %d " FMT " " FMT "\n", tag, TAG, i, (double)(A)[i][0], (double)(A)[i][1])
#define PRINT_R(TAG, A, N, FMT)                                                               \
    for (int i = 0; i < (N); ++i)                                                             \
        printf("%s%s %d " FMT " " FMT "\n", tag, TAG, i, (double)(A)[i], 0.0)
#define RUN_PAIR(PFX, TAG, FWD, BWD, NC, FMT)                                                 \
    do {                                                                                      \
        PFX##_plan f = FWD;                                                                   \
        PFX##_plan b = BWD;                                                                   \
        if (!f || !b) return 1;                                                               \
        fill_##PFX(x, 60);                                                                    \
        PFX##_execute(f);                                                                     \
        PRINT_C(TAG "f", y, NC, FMT);                                                         \
        PFX##_execute(b);                                                                     \
        PRINT_R(TAG "b", back, 60, FMT);                                                      \
        PFX##_destroy_plan(f);                                                                \
        PFX##_destroy_plan(b);                                                                \
    } while (0)

#define DEFINE_REAL(NAME, TYPE, PFX, FMT)                                                     \
    static void fill_##PFX(TYPE* a, int n) {                                                  \
        for (int i = 0; i < n; ++i) a[i] = (TYPE)sample(i, 0);                                \
    }                                                                                         \
    static int NAME(const char* tag) {                                                        \
        TYPE* x = PFX##_alloc_real(120);                                                      \
        TYPE* back = PFX##_alloc_real(120);                                                   \
        TYPE* out = PFX##_alloc_real(120);                                                    \
        PFX##_complex* y = PFX##_alloc_complex(120);                                          \
        PFX##_complex* y2 = PFX##_alloc_complex(120);                                         \
        if (!x || !back || !out || !y || !y2) return 1;                                       \
        const int n2[2] = {6, 10};                                                            \
        const unsigned e = FFTW_ESTIMATE;                                                     \
        RUN_PAIR(PFX, "r1", PFX##_plan_dft_r2c_1d(60, x, y, e),                               \
                 PFX##_plan_dft_c2r_1d(60, y, back, e), 31, FMT);                             \
        RUN_PAIR(PFX, "r2", PFX##_plan_dft_r2c_2d(6, 10, x, y, e),                            \
                 PFX##_plan_dft_c2r_2d(6, 10, y, back, e), 36, FMT);                          \
        RUN_PAIR(PFX, "r3", PFX##_plan_dft_r2c_3d(3, 2, 10, x, y, e),                         \
                 PFX##_plan_dft_c2r_3d(3, 2, 10, y, back, e), 36, FMT);                       \
        RUN_PAIR(PFX, "rg", PFX##_plan_dft_r2c(2, n2, x, y, e),                               \
                 PFX##_plan_dft_c2r(2, n2, y, back, e), 36, FMT);                             \
        const int m = 24;                                                                     \
        PFX##_plan mf = PFX##_plan_many_dft_r2c(1, &m, 2, x, NULL, 2, 1, y, NULL, 1, 13, e);  \
        PFX##_plan mb = PFX##_plan_many_dft_c2r(1, &m, 2, y, NULL, 1, 13, back, NULL, 2, 1, e); \
        if (!mf || !mb) return 1;                                                             \
        fill_##PFX(x, 48);                                                                    \
        PFX##_execute_dft_r2c(mf, x, y2);                                                     \
        PRINT_C("rmf", y2, 26, FMT);                                                          \
        PFX##_execute_dft_c2r(mb, y2, back);                                                  \
        PRINT_R("rmb", back, 48, FMT);                                                        \
        PFX##_destroy_plan(mf);                                                               \
        PFX##_destroy_plan(mb);                                                               \
        const PFX##_r2r_kind kinds[8] = {FFTW_REDFT00, FFTW_REDFT10, FFTW_REDFT01,            \
                                         FFTW_REDFT11, FFTW_RODFT00, FFTW_RODFT10,            \
                                         FFTW_RODFT01, FFTW_RODFT11};                         \
        const char* names[8] = {"e00", "e10", "e01", "e11", "o00", "o10", "o01", "o11"};      \
        for (int k = 0; k < 8; ++k) {                                                         \
            PFX##_plan p = PFX##_plan_r2r_1d(17, x, out, kinds[k], e);                        \
            PFX##_plan q = PFX##_plan_many_r2r(1, &m, 2, x, NULL, 2, 1, out, NULL, 1, 25,     \
                                               &kinds[k], e);                                 \
            if (!p || !q) return 1;                                                           \
            fill_##PFX(x, 48);                                                                \
            PFX##_execute(p);                                                                 \
            PRINT_R(names[k], out, 17, FMT);                                                  \
            PFX##_execute_r2r(q, x, back);                                                    \
            PRINT_R(names[k], back, 24, FMT);                                                 \
            PRINT_R(names[k], back + 25, 24, FMT);                                            \
            PFX##_destroy_plan(p);                                                            \
            PFX##_destroy_plan(q);                                                            \
        }                                                                                     \
        PFX##_free(x);                                                                        \
        PFX##_free(back);                                                                     \
        PFX##_free(out);                                                                      \
        PFX##_free(y);                                                                        \
        PFX##_free(y2);                                                                       \
        return 0;                                                                             \
    }

DEFINE_REAL(real_d, double, fftw, "%.17g")
DEFINE_REAL(real_f, float, fftwf, "%.9g")

int main(void) {
    int rc = 0;
    rc |= case_d1("d1");
    rc |= case_d2("d2");
    rc |= case_d3("d3");
    rc |= case_dg("dg");
    rc |= case_f1("f1");
    rc |= case_f2("f2");
    rc |= case_f3("f3");
    rc |= case_fg("fg");
    rc |= real_d("d");
    rc |= real_f("f");
    fftw_cleanup();
    fftwf_cleanup();
    return rc;
}
