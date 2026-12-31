#!/usr/bin/env bash
# Configure once for each build option and assert the effect. docs/build-options.md quotes one
# command. Run it from the source root. It builds nothing. It needs ./build free, creates it and
# removes it on exit.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset NINJA_STATUS
export CMAKE_GENERATOR=Ninja
[[ ! -e build ]] || { echo "FAIL: ./build exists, this script would delete it. Move it first."; exit 1; }
trap 'rm -rf build' EXIT

skipped=()
skip() { echo "SKIP: $2"; skipped+=("$1"); }

# Control for the three BUILD_* blocks: they expect a target to be absent, so a wrong name would
# pass. At the default configure each of these targets must exist.
cmake -S . -B build >/dev/null
for t in test_api_fftw admiral_benchmark example_quickstart; do
    test "$(cmake --build build --target help | grep -c "^$t:")" -eq 1 ||
        { echo "FAIL: the default configure has no target $t"; exit 1; }
done

rm -rf build
# option ADM_BUILD_TESTS
cmake -S . -B build -DADM_BUILD_TESTS=OFF
test "$(cmake --build build --target help | grep -c '^test_api_fftw:')" -eq 0

rm -rf build
# option ADM_BUILD_BENCHMARKS
cmake -S . -B build -DADM_BUILD_BENCHMARKS=OFF
test "$(cmake --build build --target help | grep -c '^admiral_benchmark:')" -eq 0

rm -rf build
# option ADM_BUILD_EXAMPLES
cmake -S . -B build -DADM_BUILD_EXAMPLES=OFF
test "$(cmake --build build --target help | grep -c '^example_quickstart:')" -eq 0

rm -rf build
# option ADM_BUILD_PYTHON
cmake -S . -B build -DADM_BUILD_PYTHON=ON
test "$(cmake --build build --target help | grep -c '^admiral_python:')" -eq 1

rm -rf build
# option ADM_CXX_STANDARD
cmake -S . -B build -DADM_CXX_STANDARD=17
scripts/check_flags.sh build want:-std=c++17 not:-std=c++20

rm -rf build
# option ADM_ENABLE_THREADS
cmake -S . -B build -DADM_ENABLE_THREADS=OFF
grep -F '#define ADM_THREADS 0' build/src/generated/include/admiral/detail/config.hpp

if [[ $(uname -m) = x86_64 ]]; then
rm -rf build
# option ADM_TARGET_ARCH
# [doc:target-arch]
cmake -S . -B build -DADM_TARGET_ARCH=x86-64-v3
# [doc:target-arch-end]
scripts/check_flags.sh build want:-march=x86-64-v3 not:-march=native
else
    skip ADM_TARGET_ARCH "ADM_TARGET_ARCH example uses an x86-64 name"
fi

rm -rf build
# option ADM_USE_FAST_MATH
cmake -S . -B build -DADM_USE_FAST_MATH=OFF
scripts/check_flags.sh build not:-ffast-math

if [[ $(uname -m) = x86_64 ]]; then
rm -rf build
# option ADM_DISPATCH
cmake -S . -B build -DADM_DISPATCH=ON -DADM_TARGET_ARCH=x86-64
test "$(cmake --build build --target help | grep -c '^admiral_engine_v3:')" -eq 1
else
    skip ADM_DISPATCH "ADM_DISPATCH example uses the x86-64 tiers"
fi

total=$(grep -c '^# option ADM_[A-Z_]*$' "${BASH_SOURCE[0]}")
((total > 0))
echo "PASS: $((total - ${#skipped[@]})) options checked, ${#skipped[@]} skipped (${skipped[*]:-none})"
