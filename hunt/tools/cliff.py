#!/usr/bin/env python3
# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause
"""cliff.py: performance cliffs in layersweep --time output (Round 12).

usage: cliff.py <peaks.json> <layersweep out>... [--drop 0.3] [--jump 3]

Cases of one spec family that differ in exactly one grid variable form a series; ordered by the
minimum traffic + work of the case (roof.py's bytes and flops), a time that falls by more than
--drop while the case grows (not monotonic), or rises more than --jump times while the case grows
less than 2x, is printed as a cliff together with the neighbouring points. These are the places
where a different pipeline, a fallback or a bad dispatch geometry takes over.
"""
import collections
import json
import sys

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import roof  # noqa: E402


def main():
    args = [a for a in sys.argv[1:]]
    drop, jump = 0.3, 3.0
    if '--drop' in args:
        i = args.index('--drop')
        drop = float(args[i + 1])
        del args[i:i + 2]
    if '--jump' in args:
        i = args.index('--jump')
        jump = float(args[i + 1])
        del args[i:i + 2]
    peaks = json.load(open(args[0]))
    rows = roof.cmd_layer(peaks, args[1:])
    by = {}
    for r in rows:
        fam, _, vs = r['case'].partition(':')
        kv = dict(x.split('=', 1) for x in vs.split(',') if '=' in x)
        by[(r['cfg'], fam, tuple(sorted(kv.items())))] = r
    series = collections.defaultdict(list)
    for (cfg, fam, kv), r in by.items():
        d = dict(kv)
        for var in d:
            rest = tuple(sorted((k, v) for k, v in d.items() if k != var))
            series[(cfg, fam, var, rest)].append(r)
    out = []
    for (cfg, fam, var, rest), rs in series.items():
        if len(rs) < 3:
            continue
        rs.sort(key=lambda r: r['bytes'] + r['flops'] / 64.0)
        for a, b in zip(rs, rs[1:]):
            sa, sb = a['bytes'] + a['flops'] / 64.0, b['bytes'] + b['flops'] / 64.0
            if sb <= sa * 1.05 or a['us'] <= 0 or b['us'] <= 0:
                continue
            kind = None
            if b['us'] < a['us'] * (1 - drop) and a['us'] > 8:
                kind = 'drop'
            elif b['us'] > a['us'] * jump and sb < sa * 2 and b['us'] > 8:
                kind = 'jump'
            if kind:
                out.append((max(a['us'], b['us']), kind, cfg, fam, var, dict(rest), a, b))
    out.sort(key=lambda x: -x[0])
    for us, kind, cfg, fam, var, rest, a, b in out:
        print(f"CLIFF\t{kind}\t{cfg}\t{fam}\t{var}\t{a['case']} {a['us']:.1f}us -> {b['case']} {b['us']:.1f}us\tsize x{(b['bytes'] + b['flops'] / 64) / (a['bytes'] + a['flops'] / 64):.2f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
