#!/usr/bin/env bash
# check_emu_skip.sh ALL.lcov KEPT.lcov: fail if a library line (include/ or src/ of this repo) has
# hits in ALL (every test) and none in KEPT (every test without the emu-skip label). qemu and
# valgrind skip that label, so such a line has no test there. Lines only: branch hits depend on
# thread timing.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
covered() {
    awk -F'[:,]' -v r="$root" '
        /^SF:/ { f = (index($2, r "/include/") == 1 || index($2, r "/src/") == 1) ? $2 : "" }
        /^DA:/ && f != "" && $3 > 0 { print f ":" $2 }' "$1" | sort -u
}

# Control: of two lines with hits only in ALL, the library line is reported and the test line
# is not.
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
a=$root/include/a.hpp
printf 'SF:%s\nDA:1,1\nDA:2,3\nDA:3,0\nend_of_record\nSF:%s/test/t.cpp\nDA:4,1\nend_of_record\n' \
    "$a" "$root" > "$t/all"
printf 'SF:%s\nDA:1,2\nDA:2,0\nDA:3,0\nend_of_record\n' "$a" > "$t/kept"
[ "$(comm -23 <(covered "$t/all") <(covered "$t/kept"))" = "$a:2" ] ||
    { echo "control: the planted line $a:2 is not the one line reported"; exit 1; }
echo "control: a library line with hits only in emu-skip tests is reported, a test line is not"

covered "$1" > "$t/all.lines"
covered "$2" > "$t/kept.lines"
[ -s "$t/all.lines" ] || { echo "no covered lines in $1"; exit 1; }
comm -23 "$t/all.lines" "$t/kept.lines" > "$t/lost"
if [ -s "$t/lost" ]; then
    echo "library lines with hits only in emu-skip tests: $(wc -l < "$t/lost"). Remove [emu-skip]" \
         "from the test that reaches them:"
    head -n 50 "$t/lost"
    exit 1
fi
echo "each of $(wc -l < "$t/all.lines") covered lines has hits in a test without emu-skip"
