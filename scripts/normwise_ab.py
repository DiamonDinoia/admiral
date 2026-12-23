"""Normwise error A/B check of two admiral builds against a measured noise floor.

usage: python3 -I normwise_ab.py run DRIVER OUT
       python3 -I normwise_ab.py compare BASE TIP NOISE

`run` runs the case list below with DRIVER and writes one line "TYPE SHAPE DIR SEED E" per
transform to OUT. It starts one driver per CPU of the affinity mask; set the mask with taskset.
E = ||y - y_ref||_2 / ||y_ref||_2 in units of u = eps / 2 of TYPE, against a reference of higher
precision (scripts/normwise_ab/driver.cpp).

`compare` reads three files of `run`: BASE and TIP are the two builds, NOISE is the BASE tree
built with -ffp-contract=off. Per class (size class and type), r = e_TIP / e_BASE on the same
input. The geometric mean of r and its 95 % t-interval on log r give the ratio clause: the upper
end must be at most 1 + delta. delta is the upper end of the same interval of e_NOISE / e_BASE,
minus 1, in that class or over all inputs, whichever is larger. A change of rounding only thus
passes. The bound clause: every e_TIP is at most 8 log2 N, the worst-case bound
4 eps log2 N of test/accuracy/test_norm_gate.cpp (Higham, Accuracy and Stability of Numerical
Algorithms, 2002, Thm 24.2). Exit 0: NOT WORSE. Exit 1: WORSE. Exit 2: bad input, such as
different inputs in the three files or a NOISE run equal to BASE.

The driver of a source tree TREE, with the admiral options of the builds under test:
  cmake -S scripts/normwise_ab -B B -G Ninja -DADM_SRC=TREE -DCMAKE_BUILD_TYPE=Release \\
      -DADM_TARGET_ARCH=x86-64-v3 && cmake --build B --target normwise
The noise build adds -DCMAKE_CXX_COMPILER_LAUNCHER=$PWD/scripts/normwise_ab/fpc0.sh.
scripts/normwise_ab_control.sh is the planted control of both clauses.
"""
import concurrent.futures
import math
import os
import statistics
import subprocess
import sys

SIZES = ([2 ** k for k in range(1, 13)]                                         # pow2
         + [6, 12, 15, 30, 45, 48, 60, 63, 90, 120, 210, 240, 360, 480, 1000, 1080,
            2100, 3465, 4000]                                                   # 7-smooth
         + [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 61, 67, 97, 101,
            127, 131, 257, 509, 521, 1009, 2053, 4093]                          # prime
         + [22, 26, 34, 39, 51, 65, 91, 143, 202, 254, 255, 381, 1018, 1023, 1025, 1028,
            2018, 3063, 4094, 4095]                                             # other
         + [100000, 131072, 917504, 1048576, 2097152])                          # large
SHAPES = [(n,) for n in SIZES] + [(64, 64), (100, 100), (101, 64), (1009, 32), (16, 16, 16),
                                  (97, 8, 8)]


def seeds(N):  # 30 Gaussian inputs per case; fewer where the reference costs a second
    return 30 if N <= 4096 else 10 if N <= 131072 else 3


def cases():
    for sh in SHAPES:
        N = math.prod(sh)
        for t in ('f32', 'f64', 'f80'):
            if t == 'f80' and N > 1024:  # the __float128 reference is slow
                continue
            for d in 'FIR':
                for s in range(1, seeds(N) + 1):
                    yield N, f"{t} {'x'.join(map(str, sh))} {d} {s}"


def die(msg):
    print(f'normwise_ab: {msg}', file=sys.stderr)
    sys.exit(2)


def run(driver, out):
    todo = sorted(cases(), reverse=True)  # largest first, for the balance of the pool
    chunks = [todo[i:i + 32] for i in range(0, len(todo), 32)]

    def one(chunk):
        p = subprocess.run([driver], input=''.join(c[1] + '\n' for c in chunk),
                           capture_output=True, text=True)
        if p.returncode != 0 or len(p.stdout.splitlines()) != len(chunk):
            raise RuntimeError(f'{driver} failed (exit {p.returncode}): {p.stderr.strip()}')
        return p.stdout

    with concurrent.futures.ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        try:
            lines = sorted(''.join(pool.map(one, chunks)).splitlines())
        except RuntimeError as e:
            die(e)
    with open(out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'normwise_ab run: {len(lines)} transforms of {driver} written to {out}')


def load(path):
    d = {}
    with open(path) as f:
        for ln in f:
            t, sh, dr, s, e = ln.split()
            d[(t, sh, dr, int(s))] = float(e)
    return d


def size_class(sh):
    dims = [int(x) for x in sh.split('x')]
    n = dims[0]
    if len(dims) > 1:
        return f'{len(dims)}-D'
    if n > 65536:
        return 'large'
    if n & (n - 1) == 0:
        return 'pow2'
    m, p = n, 2
    while p * p <= m:
        while m % p == 0 and m > p:
            m //= p
        p += 1
    return 'prime' if m == n else 'smooth' if m <= 7 else 'other'


def interval(lr):  # geometric mean and 95 % t-interval of exp(lr)
    m = statistics.fmean(lr)
    z, df = 1.959964, len(lr) - 1  # t quantile by Cornish-Fisher, to 1e-3 for df >= 5
    t = z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
    h = t * statistics.stdev(lr) / math.sqrt(len(lr))
    return math.exp(m), math.exp(m - h), math.exp(m + h)


def ratios(ks, a, b):  # log(e_b / e_a) per input: r = 1 where both are 0, left out where one is 0
    lr = [math.log(b[k] / a[k]) if a[k] > 0 else 0.0 for k in ks if (a[k] > 0) == (b[k] > 0)]
    return lr, len(ks) - len(lr)


def compare(pb, pt, pn):
    base, tip, noise = load(pb), load(pt), load(pn)
    if not base or base.keys() != tip.keys() or base.keys() != noise.keys():
        die('the three runs must have the same non-empty set of inputs')
    if base == noise:
        die('the NOISE run equals the BASE run, so it gives no noise floor')
    groups = {'ALL': []}
    for k in base:
        groups.setdefault(f'{size_class(k[1])} {k[0]}', []).append(k)
        groups['ALL'].append(k)
    bound = {k: 8 * math.log2(math.prod(map(int, k[1].split('x')))) for k in base}
    rows = {}
    for c, ks in groups.items():
        lt, out_t = ratios(ks, base, tip)
        ln, out_n = ratios(ks, base, noise)
        if min(len(lt), len(ln)) < 3:
            die(f'class {c} has fewer than 3 ratios')
        worst = max(ks, key=lambda k: tip[k] / bound[k])
        rows[c] = dict(n=len(lt), tip=interval(lt), noise=interval(ln), out=out_t + out_n,
                       emax=max(tip[k] for k in ks), worst=worst, frac=tip[worst] / bound[worst])
    print(f'normwise_ab compare: BASE {pb}, TIP {pt}, NOISE {pn}')
    print(f"{len(base)} inputs, the same in the three runs; {rows['ALL']['out']} ratios left out, "
          'where one of the two errors is 0')
    print('ratio clause: per class, the upper end of the 95% interval of e_tip / e_base '
          '<= 1 + delta')
    print('bound clause: e_tip <= 8 log2 N in units of u for every input')
    print('| class | inputs | tip/base geo-mean | 95% interval | noise/base 95% interval | delta '
          '| max e_tip (u) | max e_tip / 8 log2 N | at | ratio |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    d_all = max(0.0, rows['ALL']['noise'][2] - 1)
    bad = []
    for c in sorted(rows):
        r = rows[c]
        delta = max(d_all, r['noise'][2] - 1)
        ok = r['tip'][2] <= 1 + delta
        if not ok:
            bad.append(c)
        g, lo, hi = r['tip']
        print(f"| {c} | {r['n']} | {g:.4f} | [{lo:.4f}, {hi:.4f}] | [{r['noise'][1]:.4f}, "
              f"{r['noise'][2]:.4f}] | {delta:.4f} | {r['emax']:.3f} | {r['frac']:.3f} | "
              f"{' '.join(map(str, r['worst']))} | {'ok' if ok else 'WORSE'} |")
    frac = rows['ALL']['frac']
    print(f"ratio clause: {'FAIL in ' + ', '.join(bad) if bad else 'PASS'}")
    print(f"bound clause: {'PASS' if frac <= 1 else 'FAIL'} (max e_tip / 8 log2 N = {frac:.3f} "
          f"at {' '.join(map(str, rows['ALL']['worst']))})")
    worse = bad or frac > 1
    print('verdict: ' + ('WORSE' if worse else
                         'NOT WORSE: no class is above its noise floor and every error is inside '
                         'the worst-case bound'))
    return 1 if worse else 0


def main():
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == 'run':
        run(a[1], a[2])
        return 0
    if len(a) == 4 and a[0] == 'compare':
        return compare(*a[1:])
    die(__doc__)


if __name__ == '__main__':
    sys.exit(main())
