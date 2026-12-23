/* Installed C interface, compiled as C. The static archive is C++ behind a C API. With GCC, Clang
 * or Apple Clang, a C project that links it must enable CXX: project(app C CXX). CXX adds the
 * C++ runtime. If the export set stops naming CXX as the link language, this link fails. For MSVC,
 * CXX is not necessary: each object in the archive names the C++ runtime for link.exe. */
#include <admiral/admiral.h>

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1024
#define Q 3

/* M_PI is not ISO C: MSVC and strict-mode glibc hide it. */
static const double kPi = 3.14159265358979323846;

int main(void) {
    adm_complex* x = malloc(N * sizeof *x);
    if (!x) return 1;
    for (size_t i = 0; i < N; ++i) {
        const double phase = 2.0 * kPi * (double)Q * (double)i / (double)N;
        x[i].real = cos(phase);
        x[i].imag = sin(phase);
    }

    const size_t n = N;
    adm_plan p;
    adm_status s = adm_plan_nd(&p, &n, 1, NULL);
    if (s != ADM_SUCCESS) { printf("plan: %s\n", adm_error_string(s)); return 1; }
    if (adm_plan_size(p) != N) { puts("plan_size wrong"); return 1; }

    s = adm_plan_execute_forward(p, x);
    if (s != ADM_SUCCESS) { printf("forward: %s\n", adm_error_string(s)); return 1; }

    int rc = 0;
    double worst = 0.0;
    for (size_t k = 0; k < N; ++k) {
        /* Forward is exp(-2*pi*i*k*n/N), so the +Q tone peaks at bin Q. */
        const double want = (k == Q) ? (double)N : 0.0;
        const double e = hypot(x[k].real - want, x[k].imag);
        if (e > worst) worst = e;
    }

    /* Inverse divides by N, so the round trip returns the input spike. */
    s = adm_plan_execute_inverse(p, x);
    if (s != ADM_SUCCESS) { printf("inverse: %s\n", adm_error_string(s)); return 1; }
    for (size_t i = 0; i < N; ++i) {
        const double phase = 2.0 * kPi * (double)Q * (double)i / (double)N;
        const double e = hypot(x[i].real - cos(phase), x[i].imag - sin(phase));
        if (e > worst) worst = e;
    }
    adm_plan_destroy(p);

    /* max|got-ref| <= 32*eps*||ref||_inf, and the spectrum peak is N, so the flat
     * 32*eps the C++ suite asserts in the relative L2 norm. */
    const double tol = (double)N * 32.0 * DBL_EPSILON;
    printf("c worst=%.3g tol=%.3g\n", worst, tol);
    if (worst > tol) rc = 1;

    /* Errors are statuses, not aborts. */
    const size_t zero = 0;
    if (adm_plan_nd(&p, &zero, 1, NULL) == ADM_SUCCESS) {
        puts("zero size accepted");
        rc = 1;
    }
    {
        adm_plan q = NULL;
        if (adm_plan_nd(&q, &n, 1, NULL) != ADM_SUCCESS ||
            adm_plan_execute_forward(q, NULL) != ADM_ERROR_NULL_POINTER) {
            puts("null not rejected");
            rc = 1;
        }
        adm_plan_destroy(q);
    }

    free(x);
    puts(rc ? "FAIL" : "ok");
    return rc;
}
