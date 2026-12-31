# Tests

The tests use Catch2 v3. Each source file makes one executable, and ctest runs each one.

```bash
cmake --preset dev
cmake --build --preset dev
ctest --preset dev
build/dev/test/test_api_fftw "[fftw]"    # one binary, Catch2 tag filter
```

The `release` preset does not build the tests unless you set `-DADM_BUILD_TESTS=ON`.

The script `scripts/validate.sh` runs further checks, which are digest, valgrind, tidy, cppcheck, receipt-coupling and granule-admission by default. To run only one of them, pass its name as the argument.

`test/package/run_routes.sh <src> <work> [route...]` builds the package consumers through every install route.
`test/preload/run.sh <prefix> <work>` runs an unmodified FFTW program on the shim through `LD_PRELOAD`.
`test/digest` holds the bit-identity digest (see its README).
