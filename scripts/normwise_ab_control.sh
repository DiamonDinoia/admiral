#!/usr/bin/env bash
# Planted control for scripts/normwise_ab.py. FAST and NOISE are drivers of one tree, built
# without and with scripts/normwise_ab/fpc0.sh (normwise_ab.py states the commands). The check
# must pass an identical pair and a pair at the noise floor. It must fail a planted loss of
# u ||y||_2 on the ratio clause alone and a planted swap of two outputs, in both runs, on the
# bound clause alone. It must refuse a NOISE run equal to BASE. The reference must pass its
# self-check. A verdict on real builds says nothing until each of these claims holds.
#
# Usage: scripts/normwise_ab_control.sh FAST NOISE
# Six runs of the case list; taskset sets the CPUs that the runs use.
set -uo pipefail

[[ $# -eq 2 ]] || { echo "usage: normwise_ab_control.sh FAST NOISE"; exit 2; }
fast=$1 noise=$2
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ab=(python3 -I "$here/normwise_ab.py")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

rc=0
claim() { # claim text, then 0 when it held
    if [[ $2 -eq 0 ]]; then
        echo "PASS: $1"
    else
        echo "FAIL: $1"
        echo "$out" | sed 's/^/    /'
        rc=1
    fi
}
# run NAME DRIVER [VAR=VALUE]: the case list into NAME.tsv
run() {
    env "${@:3}" "${ab[@]}" run "$2" "$tmp/$1.tsv" || { echo "FAIL: run $1"; exit 2; }
}
# compare BASE TIP NOISE, then fired EXIT TEXT...: 0 when it exited EXIT and printed each TEXT.
compare() { out=$("${ab[@]}" compare "$tmp/$1.tsv" "$tmp/$2.tsv" "$tmp/$3.tsv" 2>&1); got=$?; }
fired() {
    local code=$1 t
    shift
    [[ $got -eq $code ]] || { echo 1; return; }
    for t in "$@"; do grep -qF -- "$t" <<<"$out" || { echo 1; return; }; done
    echo 0
}

out=$("$fast" selfcheck 2>&1)
claim 'the reference agrees with the naive DFT and with exact twiddles' $?
run base "$fast"
run again "$fast"
run noise "$noise"
run loss "$fast" ADM_NORMWISE_PLANT=noise
run swap "$fast" ADM_NORMWISE_PLANT=swap

compare base again noise
claim 'two runs of one driver: NOT WORSE' "$(fired 0 'verdict: NOT WORSE')"
compare base noise noise
claim 'a change at the noise floor (the -ffp-contract=off build as TIP): NOT WORSE' \
    "$(fired 0 'verdict: NOT WORSE')"
compare base loss noise
claim 'a planted loss of u ||y||_2: WORSE on the ratio clause, inside the bound' \
    "$(fired 1 'ratio clause: FAIL' 'bound clause: PASS' 'verdict: WORSE')"
compare swap swap noise
claim 'a planted swap of two outputs in BASE and TIP: WORSE on the bound clause, ratio 1' \
    "$(fired 1 'ratio clause: PASS' 'bound clause: FAIL' 'verdict: WORSE')"
compare base base base
claim 'a NOISE run equal to BASE: refused, exit 2' "$(fired 2 'no noise floor')"
exit $rc
