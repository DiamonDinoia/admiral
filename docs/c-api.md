# C reference

The C interface computes complex and real transforms of any rank.
It is declared in the header `<admiral/admiral.h>`.
Link the program against the CMake target `admiral::admiral_c`, or `admiral::admiral_c_static` for the static library.

Every function exists in two versions.
The prefix `adm_` stands for double precision and `admf_` for single precision.
The functions that do not depend on the precision exist only with the prefix `adm_`.

## Example

The following code, from [examples/c_api.c](https://github.com/DiamonDinoia/admiral/blob/master/examples/c_api.c), computes a one-dimensional transform and its inverse.

```{literalinclude} ../examples/c_api.c
:start-after: [doc:c]
:end-before: [doc:c-end]
:dedent:
:language: c
```

The inverse transform divides the result by the number of points, so `data` contains the original values at the end.
This differs from the C++ interface, where both directions are unnormalized unless you pass a scale factor.
The C interface has no argument for the scale factor.

## Data types

```c
typedef struct { double real; double imag; } adm_complex;
typedef struct { float real; float imag; } admf_complex;
```

Complex numbers.
They have the same layout in memory as the C99 types `double complex` and `float complex`.

```c
typedef struct adm_plan_s* adm_plan;
```

A plan for a complex transform, in either precision.

```c
typedef struct {
    size_t nthreads;
    int eff;
    int pin_threads;
} adm_options;
```

The options of a transform.
All the functions accept a null pointer in place of the options, which selects the default values.

- `nthreads` is the number of threads. The value 0 selects it from the size of the transform, and 1 makes the transform serial.
- `eff` is the planning effort, either `ADM_EFFORT_ESTIMATE` or `ADM_EFFORT_MEASURE`. See [Planning effort](cpp-api.md#planning-effort) for their meaning.
- `pin_threads` is nonzero to bind each worker thread to one physical core. It has an effect only on Linux.

## Complex transforms

```c
adm_status adm_plan_nd(adm_plan* plan, const size_t* shape, size_t ndim,
                       const adm_options* opts);
adm_status admf_plan_nd(adm_plan* plan, const size_t* shape, size_t ndim,
                        const adm_options* opts);
```

Create a plan for the complex transform of an array.

Parameters:

- `plan` receives the new plan.
- `shape` is an array of `ndim` extents. The last dimension is contiguous in memory.
- `ndim` is the number of dimensions.
- `opts` points to the options, or is null.

If the function fails, it returns an error code and still creates a plan object, from which you can read the error message.
You therefore have to destroy the plan in this case too.
Only if there is no memory left can `*plan` be null.

```c
adm_status adm_plan_execute_forward(adm_plan plan, adm_complex* data);
adm_status admf_plan_execute_forward(adm_plan plan, admf_complex* data);
adm_status adm_plan_execute_inverse(adm_plan plan, adm_complex* data);
adm_status admf_plan_execute_inverse(adm_plan plan, admf_complex* data);
```

Compute the forward or the inverse transform in place.
The inverse transform divides the result by the number of elements.

Parameters:

- `plan` is a plan of the same precision.
- `data` is the array to transform. It must have `adm_plan_size(plan)` elements.

A plan can be executed from several threads at the same time, on different arrays.

```c
size_t adm_plan_size(adm_plan plan);
```

Returns the number of elements of the array, or 0 if `plan` is null or could not be created.

```c
void adm_plan_destroy(adm_plan plan);
```

Destroys a plan. A null pointer is allowed and has no effect.

## Real transforms

```c
adm_status adm_r2c_nd(const double* in, adm_complex* out, const size_t* shape, size_t ndim,
                      const adm_options* opts);
adm_status admf_r2c_nd(const float* in, admf_complex* out, const size_t* shape, size_t ndim,
                       const adm_options* opts);
```

Compute the forward transform of a real array.

Parameters:

- `in` is the real input array.
- `out` is the complex output array. Its last dimension has `shape[ndim - 1] / 2 + 1` elements, as described in [Real transforms](definitions.md#real-transforms). It must not overlap `in`.
- `shape` contains the `ndim` extents of the real array.
- `opts` points to the options, or is null.

```c
adm_status adm_c2r_nd(adm_complex* spec, double* out, const size_t* shape, size_t ndim,
                      const adm_options* opts);
adm_status admf_c2r_nd(admf_complex* spec, float* out, const size_t* shape, size_t ndim,
                       const adm_options* opts);
```

Compute the inverse transform with a real result, divided by the number of elements of the real array.

Parameters:

- `spec` is the complex input array. A transform of two or more dimensions destroys its contents.
- `out` is the real output array. It must not overlap `spec`.
- `shape` contains the `ndim` extents of the real array.
- `opts` points to the options, or is null.

These functions plan the transform at every call.
If you compute many real transforms of the same shape, use the class `plan_r2c` of the [C++ interface](cpp-api.md#real-transforms) or the [FFTW interface](fftw.md).

## Error handling

All the functions that can fail return a value of type `adm_status`.

| Value | Code | Meaning |
|-------|------|---------|
| `ADM_SUCCESS` | 0 | The function succeeded. |
| `ADM_ERROR_NULL_POINTER` | -1 | A required pointer is null. |
| `ADM_ERROR_INVALID_SIZE` | -2 | The shape is null or has no dimensions, an extent is zero, or the array is too large. |
| `ADM_ERROR_OUT_OF_MEMORY` | -3 | There is not enough memory. |
| `ADM_ERROR_INVALID_PLAN` | -4 | The plan is null or has the other precision. |
| `ADM_ERROR_INVALID_OPTION` | -5 | The field `eff` has a value that is not in the enumeration `adm_effort`. |
| `ADM_ERROR_INTERNAL` | -6 | An unexpected error occurred in the library. |

```c
const char* adm_error_string(adm_status status);
```

Returns a description of a status code. The result is never null.

```c
adm_status adm_plan_status(adm_plan plan);
const char* adm_plan_error_message(adm_plan plan);
```

Return the status of the creation of a plan and the corresponding message.
The message is empty if the plan was created successfully, and it is valid until the plan is destroyed.
