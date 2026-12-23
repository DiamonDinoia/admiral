"""Per-function disassembly audit of two shared libraries.

usage: python3 -I asm_audit.py A.so B.so [--rename FILE]

Each library goes through one objdump -d (AT&T syntax, demangled) and is split by function.
The text is normalized: addresses, rip displacements and jump targets are stripped, call
targets keep their symbol names, nops are dropped, and each [clone .cold] part joins its base
function. Functions with the same name in one library are told apart by their order.

FILE is a TSV of `old demangled name`, tab, `new demangled name`. The map renames the
functions of A, and the call targets inside them, before the comparison.

Exit 0: every function of A matches a function of B. Exit 1: a function differs, is added
or is removed, and each one is printed. Exit 2: a library has no function or the map is bad.
"""
import argparse
import collections
import re
import subprocess
import sys

COLD = re.compile(r' \[clone \.cold(\.\d+)?\]$')
HDR = re.compile(r'^([0-9a-f]+) <(.*)>:$')
TGT = re.compile(r'<(.*?)(\+0x[0-9a-f]+)?>\s*$')
RIP = re.compile(r'-?0x[0-9a-f]+\(%rip\)')
COMM = re.compile(r'\s+#.*$')
ADDR = re.compile(r'^\s*[0-9a-f]+:\t')
SUFFIX = re.compile(r'((?: \[clone [^\]]*\])*(?:@plt)?)$')


def disassemble(so):
    """Return {(function name, order): [normalized instruction, ...]}."""
    p = subprocess.Popen(['objdump', '-d', '-M', 'att', '--no-show-raw-insn', '--demangle', so],
                         stdout=subprocess.PIPE, text=True, errors='replace')
    funcs = {}
    cnt, ccnt = collections.Counter(), collections.Counter()
    cur = base = None
    for line in p.stdout:
        line = line.rstrip('\n')
        m = HDR.match(line)
        if m:
            full = m.group(2)
            if '@plt' in full:
                cur = None
                continue
            base = COLD.sub('', full)
            n = ccnt if full != base else cnt
            cur = funcs.setdefault((base, n[base]), [])
            n[base] += 1
            continue
        if cur is None or not ADDR.match(line):
            continue
        ins = line.split('\t', 1)[1].strip()
        if not ins or 'nop' in ins or ins.startswith(('data16', 'cs ', 'int3', 'xchg   %ax,%ax')):
            continue
        mn = ins.split(None, 1)[0]
        if mn in ('callq', 'jmpq', 'retq'):
            ins = mn[:-1] + ins[len(mn):]
            mn = mn[:-1]
        t = TGT.search(ins)
        if t and (mn.startswith('j') or mn == 'call') and not ins.split()[1].startswith('*'):
            ins = mn + (' L' if COLD.sub('', t.group(1)) == base else ' ' + t.group(1))
        else:
            ins = RIP.sub('RIP(%rip)', COMM.sub('', ins))
        cur.append(ins)
    if p.wait() != 0:
        sys.exit(f'asm_audit: objdump failed on {so}')
    return funcs


def load_map(path):
    rename = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip('\n')
            if not line:
                continue
            old, sep, new = line.partition('\t')
            if not sep or not old or not new or old in rename:
                print(f'asm_audit: bad line {n} in {path}: {line!r}')
                sys.exit(2)
            rename[old] = new
    return rename


def renamed(name, rename):
    base, suffix = SUFFIX.split(name)[:2]
    return rename.get(base, base) + suffix


def retarget(ins, rename):
    mn, _, ops = ins.partition(' ')
    if (mn == 'call' or mn.startswith('j')) and ops not in ('', 'L') and not ops.startswith('*'):
        return f'{mn} {renamed(ops, rename)}'
    return ins


def apply_map(funcs, rename):
    return {(renamed(name, rename), k): [retarget(i, rename) for i in insns]
            for (name, k), insns in funcs.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--rename')
    args = ap.parse_args()
    fa, fb = disassemble(args.a), disassemble(args.b)
    if not fa or not fb:
        print(f'asm_audit: no function found (A {len(fa)}, B {len(fb)})')
        return 2
    rename = load_map(args.rename) if args.rename else {}
    fa = apply_map(fa, rename)
    bad = 0
    for k in sorted(set(fa) | set(fb)):
        what = 'REMOVED' if k not in fb else 'ADDED' if k not in fa else None
        if what is None and fa[k] != fb[k]:
            what = 'DIFFERS'
            i = next((i for i, (x, y) in enumerate(zip(fa[k], fb[k])) if x != y), min(len(fa[k]), len(fb[k])))
            what += f' (instruction {i}: {fa[k][i] if i < len(fa[k]) else "-"!r} vs {fb[k][i] if i < len(fb[k]) else "-"!r})'
        if what:
            bad += 1
            print(f'{what.split()[0]} {k[0]} #{k[1]}' + what[len(what.split()[0]):])
    print(f'asm_audit: compared {len(fa)} functions of A against {len(fb)} of B, '
          f'{len(rename)} renames; {"identical" if not bad else f"{bad} differ, are added or are removed"}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
