#pragma once

#include <stddef.h>

#include <admiral/detail/api.h>

#define FFTW_C_API ADM_VISIBILITY

// noexcept is a C++ keyword; C consumers see the plain declarations. An engine failure
// reaching an execute therefore calls std::terminate (abort), and never crosses the C ABI.
#ifdef __cplusplus
#define ADM_FFTW_NOEXCEPT noexcept
#else
#define ADM_FFTW_NOEXCEPT
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Subset of FFTW: complex DFT, r2c, c2r, and the 1-D DCT and DST of r2r. No guru, no wisdom, no
// threads API. Every transform is unnormalized as in FFTW, so a forward then a backward scales by
// the logical size.
typedef double fftw_complex[2];
typedef float  fftwf_complex[2];

typedef struct fftw_plan_s*  fftw_plan;
typedef struct fftwf_plan_s* fftwf_plan;

// The halfcomplex and DHT kinds have no transform here.
typedef enum {
    FFTW_R2HC = 0,
    FFTW_HC2R = 1,
    FFTW_DHT = 2,
    FFTW_REDFT00 = 3,
    FFTW_REDFT01 = 4,
    FFTW_REDFT10 = 5,
    FFTW_REDFT11 = 6,
    FFTW_RODFT00 = 7,
    FFTW_RODFT01 = 8,
    FFTW_RODFT10 = 9,
    FFTW_RODFT11 = 10
} fftw_r2r_kind;
typedef fftw_r2r_kind fftwf_r2r_kind;

#define FFTW_FORWARD  (-1)
#define FFTW_BACKWARD (+1)

#define FFTW_MEASURE         (0U)
#define FFTW_DESTROY_INPUT   (1U << 0)
#define FFTW_UNALIGNED       (1U << 1)
#define FFTW_CONSERVE_MEMORY (1U << 2)
#define FFTW_EXHAUSTIVE      (1U << 3)
#define FFTW_PRESERVE_INPUT  (1U << 4)
#define FFTW_PATIENT         (1U << 5)
#define FFTW_ESTIMATE        (1U << 6)
#define FFTW_WISDOM_ONLY     (1U << 21)

// FFTW_ESTIMATE routes from the cost model instead of timing candidates at plan time.
// FFTW_PRESERVE_INPUT makes an out-of-place c2r planner of rank 2 or more return NULL, as in FFTW.
// A c2r without it can overwrite its input. Every other flag is ignored. Planning never touches
// `in` or `out`. NULL on failure.
FFTW_C_API fftw_plan fftw_plan_dft_1d(int n0, fftw_complex* in, fftw_complex* out,
                                      int sign, unsigned flags);
FFTW_C_API fftw_plan fftw_plan_dft_2d(int n0, int n1, fftw_complex* in, fftw_complex* out,
                                      int sign, unsigned flags);
FFTW_C_API fftw_plan fftw_plan_dft_3d(int n0, int n1, int n2, fftw_complex* in,
                                      fftw_complex* out, int sign, unsigned flags);
FFTW_C_API fftw_plan fftw_plan_dft(int rank, const int* n, fftw_complex* in,
                                   fftw_complex* out, int sign, unsigned flags);

// `fftw_execute` reuses the plan-time `in`/`out`, so two concurrent calls race on that one output
// array; `fftw_execute_dft` takes fresh buffers. Either runs in place at `in == out`.
// `fftw_destroy_plan` accepts NULL. A plan made by another FFTW (under LD_PRELOAD) goes to the
// next FFTW through dlsym(RTLD_NEXT). On Linux, if that finds none, the call goes to the first
// library loaded after the shim that defines the function, with any soname and in any scope, so
// an FFTW that a plugin opens with RTLD_LOCAL gets its plans. The first FFTW found gets the plans
// of every other FFTW. If no search finds a library, the call prints a line to stderr and aborts.
// Windows has no dlsym(RTLD_NEXT) and no search, so a plan from another FFTW aborts there. A call
// that the next FFTW sends back to the shim, as a second copy of the shim can, aborts too. The
// same holds for the `fftwf_` calls.
// Under LD_PRELOAD, any FFTW function that this header does not declare crashes on a shim plan.
// The Fortran `dfftw_*` API crashes only where libfftw3 calls its own planners through the PLT:
// the FFTW 3.3.8 of RHEL 9 does, the 3.3.10 of Ubuntu 24.04 does not.
FFTW_C_API void fftw_execute(const fftw_plan p) ADM_FFTW_NOEXCEPT;
FFTW_C_API void fftw_execute_dft(const fftw_plan p, fftw_complex* in, fftw_complex* out)
    ADM_FFTW_NOEXCEPT;
FFTW_C_API void fftw_destroy_plan(fftw_plan p);

// Real transforms, with FFTW's layouts: the last complex axis has n/2 + 1 elements. In place, the
// real array pads its last axis to 2 * (n/2 + 1). A NULL embed is that default. The `_r2r` calls
// take rank 1 and the REDFT and RODFT kinds. A real or r2r planner that refuses a request (a
// halfcomplex or DHT kind, an r2r rank above 1) asks the next FFTW, found as for a foreign plan
// below, and returns NULL with none loaded.
FFTW_C_API fftw_plan fftw_plan_dft_r2c_1d(int n0, double* in, fftw_complex* out, unsigned flags);
FFTW_C_API fftw_plan fftw_plan_dft_r2c_2d(int n0, int n1, double* in, fftw_complex* out,
                                          unsigned flags);
FFTW_C_API fftw_plan fftw_plan_dft_r2c_3d(int n0, int n1, int n2, double* in, fftw_complex* out,
                                          unsigned flags);
FFTW_C_API fftw_plan fftw_plan_dft_r2c(int rank, const int* n, double* in, fftw_complex* out,
                                       unsigned flags);
FFTW_C_API fftw_plan fftw_plan_many_dft_r2c(int rank, const int* n, int howmany, double* in,
                                            const int* inembed, int istride, int idist,
                                            fftw_complex* out, const int* onembed, int ostride,
                                            int odist, unsigned flags);
FFTW_C_API fftw_plan fftw_plan_dft_c2r_1d(int n0, fftw_complex* in, double* out, unsigned flags);
FFTW_C_API fftw_plan fftw_plan_dft_c2r_2d(int n0, int n1, fftw_complex* in, double* out,
                                          unsigned flags);
FFTW_C_API fftw_plan fftw_plan_dft_c2r_3d(int n0, int n1, int n2, fftw_complex* in, double* out,
                                          unsigned flags);
FFTW_C_API fftw_plan fftw_plan_dft_c2r(int rank, const int* n, fftw_complex* in, double* out,
                                       unsigned flags);
FFTW_C_API fftw_plan fftw_plan_many_dft_c2r(int rank, const int* n, int howmany, fftw_complex* in,
                                            const int* inembed, int istride, int idist, double* out,
                                            const int* onembed, int ostride, int odist,
                                            unsigned flags);
FFTW_C_API fftw_plan fftw_plan_r2r_1d(int n0, double* in, double* out, fftw_r2r_kind kind,
                                      unsigned flags);
FFTW_C_API fftw_plan fftw_plan_many_r2r(int rank, const int* n, int howmany, double* in,
                                        const int* inembed, int istride, int idist, double* out,
                                        const int* onembed, int ostride, int odist,
                                        const fftw_r2r_kind* kind, unsigned flags);
FFTW_C_API void fftw_execute_dft_r2c(const fftw_plan p, double* in,
                                     fftw_complex* out) ADM_FFTW_NOEXCEPT;
FFTW_C_API void fftw_execute_dft_c2r(const fftw_plan p, fftw_complex* in,
                                     double* out) ADM_FFTW_NOEXCEPT;
FFTW_C_API void fftw_execute_r2r(const fftw_plan p, double* in, double* out) ADM_FFTW_NOEXCEPT;

// `fftw_malloc` returns memory aligned for the SIMD engine, or NULL. `fftw_cleanup` frees
// nothing here and calls the next FFTW's `fftw_cleanup` if one is loaded.
FFTW_C_API void*         fftw_malloc(size_t n);
FFTW_C_API void          fftw_free(void* p);
FFTW_C_API double*       fftw_alloc_real(size_t n);
FFTW_C_API fftw_complex* fftw_alloc_complex(size_t n);
FFTW_C_API void          fftw_cleanup(void);

FFTW_C_API fftwf_plan fftwf_plan_dft_1d(int n0, fftwf_complex* in, fftwf_complex* out,
                                        int sign, unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_dft_2d(int n0, int n1, fftwf_complex* in, fftwf_complex* out,
                                        int sign, unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_dft_3d(int n0, int n1, int n2, fftwf_complex* in,
                                        fftwf_complex* out, int sign, unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_dft(int rank, const int* n, fftwf_complex* in,
                                     fftwf_complex* out, int sign, unsigned flags);

FFTW_C_API void          fftwf_execute(const fftwf_plan p) ADM_FFTW_NOEXCEPT;
FFTW_C_API void          fftwf_execute_dft(const fftwf_plan p, fftwf_complex* in,
                                           fftwf_complex* out) ADM_FFTW_NOEXCEPT;
FFTW_C_API void          fftwf_destroy_plan(fftwf_plan p);

FFTW_C_API fftwf_plan fftwf_plan_dft_r2c_1d(int n0, float* in, fftwf_complex* out, unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_dft_r2c_2d(int n0, int n1, float* in, fftwf_complex* out,
                                            unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_dft_r2c_3d(int n0, int n1, int n2, float* in, fftwf_complex* out,
                                            unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_dft_r2c(int rank, const int* n, float* in, fftwf_complex* out,
                                         unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_many_dft_r2c(int rank, const int* n, int howmany, float* in,
                                              const int* inembed, int istride, int idist,
                                              fftwf_complex* out, const int* onembed, int ostride,
                                              int odist, unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_dft_c2r_1d(int n0, fftwf_complex* in, float* out, unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_dft_c2r_2d(int n0, int n1, fftwf_complex* in, float* out,
                                            unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_dft_c2r_3d(int n0, int n1, int n2, fftwf_complex* in, float* out,
                                            unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_dft_c2r(int rank, const int* n, fftwf_complex* in, float* out,
                                         unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_many_dft_c2r(int rank, const int* n, int howmany,
                                              fftwf_complex* in, const int* inembed, int istride,
                                              int idist, float* out, const int* onembed,
                                              int ostride, int odist, unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_r2r_1d(int n0, float* in, float* out, fftwf_r2r_kind kind,
                                        unsigned flags);
FFTW_C_API fftwf_plan fftwf_plan_many_r2r(int rank, const int* n, int howmany, float* in,
                                          const int* inembed, int istride, int idist, float* out,
                                          const int* onembed, int ostride, int odist,
                                          const fftwf_r2r_kind* kind, unsigned flags);
FFTW_C_API void fftwf_execute_dft_r2c(const fftwf_plan p, float* in,
                                      fftwf_complex* out) ADM_FFTW_NOEXCEPT;
FFTW_C_API void fftwf_execute_dft_c2r(const fftwf_plan p, fftwf_complex* in,
                                      float* out) ADM_FFTW_NOEXCEPT;
FFTW_C_API void fftwf_execute_r2r(const fftwf_plan p, float* in, float* out) ADM_FFTW_NOEXCEPT;

FFTW_C_API void*          fftwf_malloc(size_t n);
FFTW_C_API void           fftwf_free(void* p);
FFTW_C_API float*         fftwf_alloc_real(size_t n);
FFTW_C_API fftwf_complex* fftwf_alloc_complex(size_t n);
FFTW_C_API void           fftwf_cleanup(void);

#ifdef __cplusplus
}
#endif

#undef ADM_FFTW_NOEXCEPT
