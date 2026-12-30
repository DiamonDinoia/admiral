# Use admiral as FFTW

The library `admiral_fftw` exports a subset of the FFTW3 API.
An FFTW program uses it at build time or at run time.

## Link at build time

Include `<admiral/fftw3.h>` instead of `<fftw3.h>`.
Link `admiral::fftw` (shared) or `admiral::fftw_static` (static).
`find_package(admiral)` provides both. See [Install and use](install.md).
`examples/fftw_dropin.c` is a complete program.

## Preload at run time

On Linux, `LD_PRELOAD` puts the shim in front of FFTW in a program that links FFTW already.
The program needs no rebuild.
The command reads the library from `$PREFIX/lib`.
Install with `-DCMAKE_INSTALL_LIBDIR=lib` so that the library lands there.
Some distributions default to `lib64`.

```{literalinclude} ../test/preload/run.sh
:start-after: [doc:ld-preload]
:end-before: [doc:ld-preload-end]
```

CI runs this line on a program that calls 54 FFTW functions.
It checks that each call binds to the shim and that the output matches real FFTW.

## What the shim covers

The shared library exports every symbol that matches these patterns.

```{literalinclude} ../src/admiral_fftw.map
:start-at: global:
:dedent:
:end-before: local:
```

The header declares the symbols.

```{literalinclude} ../include/admiral/fftw3.h
:start-at: // Subset of FFTW
:end-before: typedef double fftw_complex
:language: c
```

The header shows the `fftw_` calls. The same calls exist with the prefix `fftwf_` for `float`.
The comments give the limits of the shim.

```{literalinclude} ../include/admiral/fftw3.h
:start-at: // FFTW_ESTIMATE routes from the cost model
:end-before: FFTW_C_API fftwf_plan fftwf_plan_dft_1d
:language: c
```

## Real transforms, DCT and DST

```{literalinclude} ../include/admiral/fftw3.h
:start-at: // Real transforms, with FFTW's layouts
:end-before: FFTW_C_API fftw_plan fftw_plan_dft_r2c_1d
:language: c
```

| FFTW kind | Transform | Logical size N of `n` points |
|-----------|-----------|------------------------------|
| `FFTW_REDFT00` | DCT-I, `n >= 2` | `2(n-1)` |
| `FFTW_REDFT10`, `FFTW_REDFT01`, `FFTW_REDFT11` | DCT-II, DCT-III, DCT-IV | `2n` |
| `FFTW_RODFT00` | DST-I | `2(n+1)` |
| `FFTW_RODFT10`, `FFTW_RODFT01`, `FFTW_RODFT11` | DST-II, DST-III, DST-IV | `2n` |

This part of `examples/fftw_dropin.c` does a DCT-I and its inverse in place.

```{literalinclude} ../examples/fftw_dropin.c
:start-after: [doc:r2r]
:end-before: [doc:r2r-end]
:language: c
:dedent:
```
