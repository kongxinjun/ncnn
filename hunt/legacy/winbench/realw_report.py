#!/usr/bin/env python3
"""Turn realw outputs into JUnit + summary.md.

usage: report.py <raw-dir> <out-dir> [cpu-baseline-target]

<raw-dir> holds one realw stdout per run, named <model>@<WxH>__<target>.txt, and rc.tsv
(<model>@<WxH>__<target> TAB exit code). A target is a CPU feature profile (full, avx2, sse2)
or a GPU device (gpu0, gpu1).

Each (model, target, config) becomes one test case. It fails when a layer's error against the
naive reference is above the threshold for its precision, when a layer gives inf/nan where the
reference is finite, or when a layer cannot run. Differential cases compare the same layer
across targets: a CPU profile against the baseline profile, GPU devices against each other,
and coopmat on against off. They fail when one side is 5x worse than the other and above a
floor, which catches errors that the loose fp16/bf16 thresholds hide.
"""
import collections
import os
import re
import sys
from xml.sax.saxutils import escape, quoteattr


def threshold(cfg):
    base = cfg.split('-')[0]
    if base in ('c32p0', 'c32', 'g32'):
        return 1e-3
    if base in ('c16s', 'g16p', 'g16s'):
        return 5e-2
    return 0.15  # bf16 storage, fp16 arithmetic


def parse(path):
    """-> header lines, {config: {(layer idx, top name): row}}, {config: [e2e rows]}, notes"""
    head = {'CPU': None, 'GPU': None}
    layers = collections.defaultdict(dict)
    e2e = collections.defaultdict(list)
    notes = collections.defaultdict(list)
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            p = line.rstrip('\n').split('\t')
            if p[0] in ('CPU', 'GPU'):
                head[p[0]] = '\t'.join(p[1:])
            elif p[0] == 'LAYER':
                if len(p) not in (7, 14):
                    continue  # cut short by a crash
                cfg, idx, ltype, name = p[2], int(p[3]), p[4], p[5]
                if len(p) == 7:  # LAYER tag cfg idx type name RETn
                    notes[cfg].append(f'{ltype} {name}: extract returned {p[6]}')
                    continue
                layers[cfg][(idx, name)] = {
                    'type': ltype, 'name': name, 'shape': p[6], 'err': float(p[7]),
                    'nf': int(p[8]), 'shape_mismatch': int(p[9]), 'maxref': float(p[10]),
                }
            elif p[0] == 'E2E':
                e2e[p[2]].append(p[3:])
            elif p[0] == 'E2EMAX':
                e2e[p[2]].append(p[3:])
            elif p[0] == 'LOADFAIL':
                notes[p[2]].append('load_param/load_model failed')
    return head, layers, e2e, notes


def case_xml(name, failure=None):
    s = f'  <testcase classname="realw" name={quoteattr(name)}>'
    if failure:
        msg, body = failure
        s += f'<failure message={quoteattr(msg)}>{escape(body)}</failure>'
    return s + '</testcase>'


def main():
    raw, out = sys.argv[1], sys.argv[2]
    cpu_base = sys.argv[3] if len(sys.argv) > 3 else ''
    rcs = {}
    rc_path = os.path.join(raw, 'rc.tsv')
    if os.path.exists(rc_path):
        for line in open(rc_path, encoding='utf-8'):
            if '\t' in line:
                k, v = line.rstrip('\n').split('\t')
                rcs[k] = int(v)

    runs = {}  # (model, target) -> parsed
    for fn in sorted(os.listdir(raw)):
        m = re.match(r'(.+)__(.+)\.txt$', fn)
        if m:
            runs[(m.group(1), m.group(2))] = parse(os.path.join(raw, fn))

    cases, flagged, table, heads = [], [], [], {}
    for (model, target), (head, layers, e2e, notes) in sorted(runs.items()):
        heads.setdefault(target, head)
        rc = rcs.get(f'{model}__{target}', 0)
        if rc != 0:
            cases.append(case_xml(f'{model} {target} run', (f'realw exited with {rc}', 'crash or error; see raw/*.err')))
        for cfg in sorted(set(layers) | set(notes)):
            thr = threshold(cfg)
            bad = []
            for (idx, _), r in sorted(layers[cfg].items()):
                if r['shape_mismatch']:
                    bad.append(f"{r['type']} {r['name']} {r['shape']}: shape/layout mismatch")
                elif r['nf']:
                    bad.append(f"{r['type']} {r['name']} {r['shape']}: {r['nf']} non-finite where the reference is finite")
                elif r['err'] > thr:
                    bad.append(f"{r['type']} {r['name']} {r['shape']}: err {r['err']:.3g} > {thr:g}")
            bad += notes[cfg]
            worst = max(layers[cfg].values(), key=lambda r: (r['nf'] > 0, r['err']), default=None)
            table.append((model, target, cfg, len(layers[cfg]), worst, len(bad)))
            name = f'{model} {target} {cfg}'
            cases.append(case_xml(name, (f'{len(bad)} layer(s) wrong', '\n'.join(bad)) if bad else None))

    # differentials: same model + config + layer, two targets
    def compare(model, cfg, la, lb, ta, tb, label):
        floor = threshold(cfg) / 10
        bad = []
        for key in sorted(set(la) & set(lb)):
            ea, eb = la[key]['err'], lb[key]['err']
            if la[key]['nf'] or lb[key]['nf']:
                continue  # already a failure of its own case
            if ea > floor and ea > 5 * eb:
                bad.append(f"{la[key]['type']} {la[key]['name']} {la[key]['shape']}: {ta} {ea:.3g} vs {tb} {eb:.3g}")
            elif eb > floor and eb > 5 * ea:
                bad.append(f"{lb[key]['type']} {lb[key]['name']} {lb[key]['shape']}: {tb} {eb:.3g} vs {ta} {ea:.3g}")
        if la and lb:
            cases.append(case_xml(f'{model} {label} {cfg}', (f'{len(bad)} layer(s) differ', '\n'.join(bad)) if bad else None))
            flagged.extend((model, label, cfg, b) for b in bad)

    models = sorted({m for m, _ in runs})
    for model in models:
        targets = sorted(t for m, t in runs if m == model)
        cpu_t = [t for t in targets if not t.startswith('gpu')]
        gpu_t = [t for t in targets if t.startswith('gpu')]
        if cpu_base in cpu_t:
            for t in cpu_t:
                if t != cpu_base:
                    for cfg in runs[(model, t)][1]:
                        compare(model, cfg, runs[(model, t)][1][cfg], runs[(model, cpu_base)][1].get(cfg, {}), t, cpu_base, f'{t}-vs-{cpu_base}')
        for i, a in enumerate(gpu_t):
            for b in gpu_t[i + 1:]:
                for cfg in runs[(model, a)][1]:
                    compare(model, cfg, runs[(model, a)][1][cfg], runs[(model, b)][1].get(cfg, {}), a, b, f'{a}-vs-{b}')
        # coopmat on vs off on each device; record when the toggle changed nothing at all
        for t in gpu_t:
            layers = runs[(model, t)][1]
            for cfg in list(layers):
                # ncnn only takes the coopmat path with fp16 storage, so fp32 configs are expected to match
                if cfg.endswith('-cm0') or cfg + '-cm0' not in layers or cfg.startswith('g32'):
                    continue
                on, off = layers[cfg], layers[cfg + '-cm0']
                compare(model, cfg, on, off, 'cm1', 'cm0', f'{t}-coopmat-on-vs-off')
                same = all(on[k]['err'] == off[k]['err'] for k in set(on) & set(off))
                if same and 'coopmat=1' in (runs[(model, t)][0]['GPU'] or ''):
                    flagged.append((model, f'{t}-coopmat', cfg, 'coopmat on and off gave identical errors on every layer: the toggle probably did not change the path'))

    os.makedirs(out, exist_ok=True)
    nfail = sum('<failure' in c for c in cases)
    with open(os.path.join(out, 'realw.xml'), 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(f'<testsuite name="realw" tests="{len(cases)}" failures="{nfail}">\n')
        f.write('\n'.join(cases) + '\n</testsuite>\n')

    md = ['### realw: real weights, per-layer error against the naive reference', '']
    md.append('| target | features |')
    md.append('|---|---|')
    for t, h in sorted(heads.items()):
        feat = h['GPU'] if t.startswith('gpu') and h['GPU'] else (h['CPU'] or '?')
        if not t.startswith('gpu') and h['CPU']:
            # cpu_support_x86_* return the raw cpuid bit, so print the names of the nonzero ones
            feat = ' '.join(kv.split('=')[0] if not kv.startswith('l2=') else kv for kv in h['CPU'].split('\t') if not kv.endswith('=0'))
        md.append(f'| {t} | {feat.replace(chr(9), " ")} |')
    md += ['', '| model | target | config | layers | worst layer | err | failing |', '|---|---|---|---|---|---|---|']
    for model, target, cfg, n, w, nbad in table:
        werr = ('nonfinite' if w and w['nf'] else f"{w['err']:.3g}") if w else '-'
        wl = f"{w['type']} {w['name']}" if w else '-'
        md.append(f'| {model} | {target} | {cfg} | {n} | {wl} | {werr} | {nbad} |')
    if flagged:
        md += ['', f'#### Differential flags ({len(flagged)})', '']
        md += [f'- {m} {label} {cfg}: {b}' for m, label, cfg, b in flagged[:60]]
        if len(flagged) > 60:
            md.append(f'- ... {len(flagged) - 60} more in realw.xml')
    with open(os.path.join(out, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print(f'realw: {len(cases)} cases, {nfail} failing, {len(flagged)} differential flags')


if __name__ == '__main__':
    main()
