#!/usr/bin/env python3
# abreport.py <out prefix>: per case / model, median over rounds of base and fix, speedup and the
# spread (max/min - 1 over the rounds) of each side; also flags fix outputs that FAIL.
import collections, glob, re, statistics, sys

pre = sys.argv[1]
t = collections.defaultdict(lambda: collections.defaultdict(list))
fails = collections.Counter()
for path in sorted(glob.glob(pre + '.*.txt')):
    if '.err.' in path:
        continue
    side = path[len(pre) + 1:].split('.')[0]
    for line in open(path, errors='replace'):
        # benchncnn_llm: "<model>  <prefill tok/s>  <decode tok/s>" -> ms per token
        m = re.match(r'^\s*(\S+)\s+([\d.]+)\s+([\d.]+)\s*$', line)
        if m and float(m.group(2)) > 0 and float(m.group(3)) > 0:
            t[('llm', m.group(1) + ' prefill_ms_per_tok')][side].append(1000.0 / float(m.group(2)))
            t[('llm', m.group(1) + ' decode_ms_per_tok')][side].append(1000.0 / float(m.group(3)))
            continue
        # benchncnn: "<model>  min = a  max = b  avg = c"
        m = re.match(r'^\s*(\S+)\s+min =\s*([\d.]+)\s+max =\s*([\d.]+)\s+avg =\s*([\d.]+)', line)
        if m:
            t[('bench', m.group(1) + ' avg_ms')][side].append(float(m.group(4)))
            t[('bench', m.group(1) + ' min_ms')][side].append(float(m.group(2)))
            continue
        f = line.rstrip('\n').split('\t')
        if f[0] == 'TIME':
            kv = dict(x.split('=', 1) for x in f[3:])
            v = float(kv['gpu_us']) if float(kv['gpu_us']) > 0 else float(kv['wall_us'])
            t[(f[1], f[2])][side].append(v)
        elif f[0] == 'NET':
            kv = dict(x.split('=', 1) for x in f[3:])
            t[(f[1], f[2] + ' wall_ms')][side].append(float(kv['wall_ms']))
            t[(f[1], f[2] + ' gpu_ms')][side].append(float(kv['gpu_ms']))
        elif f[0] in ('FAIL', 'ERR', 'PFAIL'):
            fails[(side, f[0])] += 1
print('cfg\tcase\tbase\tfix\tspeedup\tbase_spread\tfix_spread\tn')
for (cfg, case), d in t.items():
    if not d['base'] or not d['fix']:
        continue
    b, x = statistics.median(d['base']), statistics.median(d['fix'])
    sb = max(d['base']) / min(d['base']) - 1 if min(d['base']) > 0 else 0
    sx = max(d['fix']) / min(d['fix']) - 1 if min(d['fix']) > 0 else 0
    print(f'{cfg}\t{case}\t{b:.2f}\t{x:.2f}\t{b / x if x else 0:.2f}\t{sb:.2f}\t{sx:.2f}\t{len(d["base"])}/{len(d["fix"])}')
for k, v in sorted(fails.items()):
    print(f'# {k[0]} {k[1]} {v}', file=sys.stderr)
