#!/usr/bin/env bash
# Positive control of the route census and the batch census: plant one changed rule in a copy of
# the tree, rebuild test_route_census there and require a golden mismatch of that census. One
# plant per census, each in the same copy, each undone before the next.
# ctest runs the cheaper twins test_route_census_poison_*, which move an input of the test, not
# a rule of the library. This script plants a rule of the library and needs a rebuild.
#
# usage: scripts/route_census_control.sh SCRATCH_DIR   (SCRATCH_DIR is created, then deleted first)
# env:   JOBS (default 8). The caller sets the compiler and the assembler (module load, PATH),
#        and the CPU, priority and lock wrappers.
set -euo pipefail

scratch=${1:?usage: route_census_control.sh SCRATCH_DIR}
root=$(cd "$(dirname "$0")/.." && pwd)
jobs=${JOBS:-8}

rm -rf "$scratch"
mkdir -p "$scratch/src"
(cd "$root" && git ls-files -co --exclude-standard -z | tar --null -T - -cf -) |
    tar -xf - -C "$scratch/src"

cmake -S "$scratch/src" -B "$scratch/b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DADM_TARGET_ARCH=native -DADM_BUILD_TESTS=ON -DADM_BUILD_BENCHMARKS=OFF \
    -DADM_BUILD_EXAMPLES=OFF -DADM_CXX_STANDARD=20 -DADM_DISPATCH=OFF \
    -DADM_ENABLE_THREADS=ON -DADM_USE_FAST_MATH=ON -DCMAKE_CXX_FLAGS=-Werror > "$scratch/configure.log"

# plant NAME FILE FROM TO GOLDEN: FROM becomes TO in FILE of the copy. The census must fail on
# the golden table GOLDEN with a moved decision line. FILE gets its tree copy back at the end.
plant() {
    local name=$1 file=$2 from=$3 to=$4 golden=$5
    local log="$scratch/$name.log"
    grep -qF "$from" "$scratch/src/$file" || { echo "FAIL: the planted text is not in $file"; exit 1; }
    sed -i "s/$from/$to/" "$scratch/src/$file"
    grep -qF "$to" "$scratch/src/$file" || { echo "FAIL: the plant did not change $file"; exit 1; }
    cmp -s "$root/$file" "$scratch/src/$file" && { echo "FAIL: the planted copy equals the tree"; exit 1; }
    cmake --build "$scratch/b" --target test_route_census -j "$jobs" > "$scratch/$name.build.log"

    local status=0
    "$scratch/b/test/test_route_census" > "$log" 2>&1 || status=$?
    if [ "$status" -eq 0 ]; then
        echo "FAIL: the census passed with the $name plant (silent pass)"
        exit 1
    fi
    # A crash or a missing golden also exits nonzero. Only a table mismatch proves the control.
    # Catch2 wraps the golden path, so the file name can be on the line after "golden:".
    grep -q "golden:" "$log" && grep -Eq "$golden(\.[a-z0-9_-]+)?\.w[0-9]+\.txt" "$log" ||
        { echo "FAIL: exit $status without a mismatch of $golden"; exit 1; }
    grep -q "differing lines:" "$log" ||
        { echo "FAIL: exit $status without a differing-lines report"; exit 1; }
    grep -q "^  line [0-9]*$" "$log" ||
        { echo "FAIL: only header lines differ, no decision moved"; exit 1; }

    echo "PROVED: with $from planted as $to the census exits $status."
    grep -m1 "differing lines:" "$log"
    grep -m1 -A2 "^  line [0-9]*$" "$log"
    echo "PROVED: a line of $golden moved. The failure is a golden mismatch, not a build or run error."
    cp "$root/$file" "$scratch/src/$file"
}

# The threaded floor of the large route, f64: 370727 B (23170 elements). Lowered to 300000 B,
# the sizes 18750..23170 take the threaded split, so n = 20736 and 22500 move.
plant route include/admiral/detail/four_step_large.hpp \
    'kLargeRouteThreadFloorF64Bytes = 370727;' 'kLargeRouteThreadFloorF64Bytes = 300000;' route_census

# The real plan prices its new pool under effort::fast. Without that price, fast takes the width
# of estimate, so the real plan of 512x512 moves from 4 threads to 16.
plant batch include/admiral/detail/real_fft.hpp \
    'eff == admiral::effort::fast ? sat_elems(m.total_c' 'false ? sat_elems(m.total_c' batch_census
