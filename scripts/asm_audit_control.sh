#!/usr/bin/env bash
# Planted control for scripts/asm_audit.py. The audit must pass identical libraries. It must fail,
# naming the function, on a changed body, on a renamed function without its map, and on a removed
# function. A pass on the real libraries says nothing until each of these four clauses has fired.
#
# Usage: scripts/asm_audit_control.sh
# CXX overrides the compiler (default g++).
set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
audit=(python3 -I "$here/asm_audit.py")
cxx=${CXX:-g++}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# gen NAME FB BODY CALLEE: libNAME.so with functions fa, FB (BODY) and fc, which calls CALLEE.
gen() {
    local name=$1 fb=$2 body=$3 callee=$4
    {
        echo '#define NOINLINE __attribute__((noinline))'
        echo 'NOINLINE int fa(int x) { return x * 3 + 1; }'
        [[ -n $fb ]] && echo "NOINLINE int $fb(int x) { return $body; }"
        echo "NOINLINE int fc(int x) { return fa(x) + $callee(x); }"
    } > "$tmp/$name.cpp"
    "$cxx" -std=c++20 -O1 -fPIC -shared -fno-inline "$tmp/$name.cpp" -o "$tmp/lib$name.so" || exit 2
}

gen base fb 'x * 5' fb
gen same fb 'x * 5' fb
gen body fb 'x * 7' fb
gen ren fb2 'x * 5' fb2
gen gone '' '' fa
printf 'fb(int)\tfb2(int)\n' > "$tmp/map.tsv"

rc=0
run() { # audit arguments; sets out and got
    out=$("${audit[@]}" "$@" 2>&1); got=$?
}
claim() { # claim text, then 0 when its clause held
    local text=$1 ok=$2
    if [[ $ok -eq 0 ]]; then
        echo "PASS: $text"
    else
        echo "FAIL: $text"
        echo "$out" | sed 's/^/    /'
        rc=1
    fi
}
# fired EXIT TEXT: 0 when the last audit run exited EXIT and printed TEXT.
fired() { [[ $got -eq $1 ]] && grep -qF -- "$2" <<<"$out"; echo $?; }

run "$tmp/libbase.so" "$tmp/libsame.so"
claim 'identical libraries pass' "$(fired 0 identical)"
run "$tmp/libbase.so" "$tmp/libbody.so"
claim 'a changed body of fb(int) fails and names fb(int)' "$(fired 1 'DIFFERS fb(int)')"
run "$tmp/libbase.so" "$tmp/libren.so"
nomap=$(fired 1 'REMOVED fb(int)')
run "$tmp/libbase.so" "$tmp/libren.so" --rename "$tmp/map.tsv"
claim 'a renamed fb(int) fails without the map and passes with it, call in fc(int) included' \
    $((nomap | $(fired 0 identical)))
run "$tmp/libbase.so" "$tmp/libgone.so"
claim 'a removed function fails and names fb(int)' "$(fired 1 'REMOVED fb(int)')"
exit $rc
