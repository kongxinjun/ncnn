#!/usr/bin/env python3
"""Compare two layersweep --dump files (e.g. MSVC vs gcc, or two ISA profiles).

usage: xdiff.py <dumpA> <dumpB> [--tol 1e-4] [--top 40] [--md out.md]

Records are keyed by "<case>|<cfg>" and top index. For every key in both dumps the
normalized difference max|a-b| / max(|a|,|b|) over the sampled values (plus sum and abs sum)
is computed; keys above --tol are listed, worst first. Shape or count differences always list.
"""
import argparse
import math


def load(path):
    recs = {}
    for line in open(path, encoding='utf-8', errors='replace'):
        if not line.startswith('D\t'):
            continue
        f = line.rstrip('\n').split('\t')
        if len(f) < 8:
            continue
        key = f[1] + '#' + f[2]
        vals = f[7][2:]
        v = [float(x) for x in vals.split(',')] if vals else []
        recs[key] = (f[3], f[4], float(f[5][4:]), float(f[6][5:]), v)
    return recs


def ndiff(a, b):
    scale = max([abs(x) for x in a + b if math.isfinite(x)] + [1e-30])
    d = 0.0
    for x, y in zip(a, b):
        if math.isnan(x) and math.isnan(y):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            if x != y:
                return float('inf')
            continue
        d = max(d, abs(x - y))
    return d / scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--tol', type=float, default=1e-4)
    ap.add_argument('--top', type=int, default=40)
    ap.add_argument('--md')
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    common = sorted(set(A) & set(B))
    rows = []
    for k in common:
        sa, na, suma, asa, va = A[k]
        sb, nb, sumb, asb, vb = B[k]
        if sa != sb or na != nb:
            rows.append((float('inf'), k, f'shape {sa} {na} vs {sb} {nb}'))
            continue
        d = max(ndiff(va, vb), ndiff([asa], [asb]))
        if d > args.tol:
            rows.append((d, k, f'sum {suma:.6g} vs {sumb:.6g}'))
    rows.sort(key=lambda r: -r[0])
    out = [f'xdiff: {len(common)} common records, {len(set(A) - set(B))} only in A, {len(set(B) - set(A))} only in B, {len(rows)} above {args.tol}', '']
    if rows:
        out += ['| ndiff | record | note |', '|---|---|---|']
        out += [f'| {d:.3g} | `{k}` | {n} |' for d, k, n in rows[:args.top]]
    text = '\n'.join(out)
    print(text)
    if args.md:
        open(args.md, 'w', encoding='utf-8').write(text + '\n')


if __name__ == '__main__':
    main()
