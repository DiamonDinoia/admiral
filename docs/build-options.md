# Build options

Give each option as `-DNAME=value` on the CMake configure line.
An option takes `ON` or `OFF` unless its description lists other values.
CI runs each example from `scripts/options.sh`. Each example configures the project and checks the effect.

## Library options

### `ADM_BUILD_TESTS`

Default: `ON` as top-level project. Builds the Catch2 test suite.

```{literalinclude} ../scripts/options.sh
:start-after: [doc:opt-ADM_BUILD_TESTS]
:end-before: [doc:opt-ADM_BUILD_TESTS-end]
```

### `ADM_BUILD_BENCHMARKS`

Default: `ON` as top-level project. Builds `admiral_benchmark`. Downloads ducc0 and nanobench. Where pkg-config finds system `fftw3` and `fftw3f`, the benchmark also builds the `--fftw-ab` FFTW reference, threaded like ducc0's.

```{literalinclude} ../scripts/options.sh
:start-after: [doc:opt-ADM_BUILD_BENCHMARKS]
:end-before: [doc:opt-ADM_BUILD_BENCHMARKS-end]
```

### `ADM_BUILD_EXAMPLES`

Default: `ON` as top-level project. Builds the programs in `examples/` and registers them with ctest.

```{literalinclude} ../scripts/options.sh
:start-after: [doc:opt-ADM_BUILD_EXAMPLES]
:end-before: [doc:opt-ADM_BUILD_EXAMPLES-end]
```

### `ADM_BUILD_PYTHON`

Default: `OFF`. Builds the Python module. Needs the development files of Python and numpy. `pip install .` sets it. See [Python API](python-api.md).

```{literalinclude} ../scripts/options.sh
:start-after: [doc:opt-ADM_BUILD_PYTHON]
:end-before: [doc:opt-ADM_BUILD_PYTHON-end]
```

### `ADM_CXX_STANDARD`

Default: `20`. C++ standard of the library and its public headers. The builds are not link-compatible. Values: `17`, `20`, `23`.

```{literalinclude} ../scripts/options.sh
:start-after: [doc:opt-ADM_CXX_STANDARD]
:end-before: [doc:opt-ADM_CXX_STANDARD-end]
```

### `ADM_ENABLE_THREADS`

Default: `ON`. `OFF` makes every plan serial and drops the threads library from the link.
Emscripten without `-pthread` cannot start a thread, so there `ON` also makes every plan serial.

```{literalinclude} ../scripts/options.sh
:start-after: [doc:opt-ADM_ENABLE_THREADS]
:end-before: [doc:opt-ADM_ENABLE_THREADS-end]
```

### `ADM_TARGET_ARCH`

Default: `native`. Sets the target CPU. Values: `native`, `none`, an architecture or CPU name. The example uses an x86-64 name. See the rules below.

```{literalinclude} ../scripts/options.sh
:start-after: [doc:opt-ADM_TARGET_ARCH]
:end-before: [doc:opt-ADM_TARGET_ARCH-end]
```

The flag follows these rules.

- `none` adds no flag on any compiler. `native` on a cross build adds no flag.
- GCC and Clang read `CMAKE_SYSTEM_PROCESSOR` to choose the flag. The flag gets the option value unchanged.
- The flag is `-mcpu=` when `CMAKE_SYSTEM_PROCESSOR` starts with `arm`, `powerpc` or `ppc`, and for `aarch64` on Apple.
- The flag is `-march=` for all other processors, including `aarch64` on Linux. With `native`, `-mtune=native` is also added.
- `cl` gets `/arch:AVX2` when `CMAKE_SYSTEM_PROCESSOR` is x86 or AMD64, unless the value is `x86-64`. Other `cl` targets, such as ARM64, get no flag.
- clang-cl gets `-march=`. It gets each floating-point option with the `/clang:` prefix, because it drops the GCC spelling.

### `ADM_USE_FAST_MATH`

Default: `ON`. Adds `-ffast-math`. `OFF` keeps strict IEEE semantics.

```{literalinclude} ../scripts/options.sh
:start-after: [doc:opt-ADM_USE_FAST_MATH]
:end-before: [doc:opt-ADM_USE_FAST_MATH-end]
```

### `ADM_DISPATCH`

Default: `OFF`. Compiles the engine once for each ISA tier above the floor (`cmake/tiers/`). Each plan runs the best tier that the CPU supports. `ADM_TARGET_ARCH` must name the floor tier (`x86-64` on x86-64). Needs `nm` and `objcopy`. On Windows it needs clang-cl. It does not work with `CMAKE_INTERPROCEDURAL_OPTIMIZATION`.

```{literalinclude} ../scripts/options.sh
:start-after: [doc:opt-ADM_DISPATCH]
:end-before: [doc:opt-ADM_DISPATCH-end]
```
