/* The C interface: double precision keeps the plain name, single prefixes admf_. */
#include <admiral/admiral.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    /* [doc:c] */
    const size_t n = 1024;
    adm_complex data[1024];
    adm_plan plan;

    if (adm_plan_nd(&plan, &n, 1, NULL) != ADM_SUCCESS) {
        fprintf(stderr, "%s\n", adm_plan_error_message(plan));
        adm_plan_destroy(plan);
        return 1;
    }

    for (size_t j = 0; j < n; ++j) {
        data[j].real = sin(0.01 * (double)j);
        data[j].imag = 0.0;
    }

    if (adm_plan_execute_forward(plan, data) != ADM_SUCCESS) return 1;
    if (adm_plan_execute_inverse(plan, data) != ADM_SUCCESS) return 1;
    adm_plan_destroy(plan);
    /* [doc:c-end] */

    double err = 0;
    for (size_t i = 0; i < 1024; ++i) {
        const double d = fabs(data[i].real - sin(0.01 * (double)i)) + fabs(data[i].imag);
        if (d > err) err = d;
    }
    if (err > 1e-10) {
        fprintf(stderr, "C round trip failed: err=%g\n", err);
        return 1;
    }
    return 0;
}
