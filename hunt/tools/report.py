#!/usr/bin/env python3
"""Summarize layersweep / mwround outputs.

usage: report.py <out.md> <junit.xml> <known.txt> <label=file> [<label=file> ...]

Each file is the stdout of one probe run (label names the build/isa, e.g. msvc-avx2). Lines:
  CASE/RUN      progress, used to attribute crashes and validation messages
  ok|FAIL|ERR   results; inv = the naive reference rejected the case (not a test)
  CRASH         written by the runners when the probe died (last CASE/RUN attached)
  VAL           vulkan validation messages (runner prefixes them)
Failures matching a regex in known.txt (one "regex<TAB>note" per line) are listed separately.
"""
import collections
import re
import sys
from xml.sax.saxutils import escape, quoteattr


def load_known(path):
    known = []
    try:
        for line in open(path, encoding='utf-8'):
            line = line.rstrip('\n')
            if not line or line.startswith('#'):
                continue
            rx, _, note = line.partition('\t')
            known.append((re.compile(rx), note.strip()))
    except FileNotFoundError:
        pass
    return known


def kv(fields):
    d = {}
    for f in fields:
        k, eq, v = f.partition('=')
        if eq:
            d[k] = v
    return d


def main():
    out_md, out_xml, known_path = sys.argv[1:4]
    known = load_known(known_path)
    runs = [a.split('=', 1) for a in sys.argv[4:]]

    perf = []
    groups = collections.OrderedDict()   # (label, spec, cfg) -> stats
    crashes, vals, errs, known_hits = [], collections.Counter(), [], collections.Counter()
    headers = {}
    junit = []
    totals = collections.Counter()
    for label, path in runs:
        last_case, last_run = '', ''
        try:
            lines = open(path, encoding='utf-8', errors='replace').read().splitlines()
        except FileNotFoundError:
            crashes.append((label, '(no output file)', ''))
            continue
        for line in lines:
            f = line.split('\t')
            tag = f[0]
            if tag in ('CPU', 'GPU', 'BUILD'):
                headers.setdefault(label, []).append(line)
            elif tag in ('PEAK', 'SMI', 'NET'):
                # vkpeak / vkprof results (Round 12): listed as they are, tools/roof.py does the rest
                perf.append(line)
            elif tag == 'CASE':
                last_case, last_run = line, ''
            elif tag == 'RUN':
                last_run = line
            elif tag == 'CRASH':
                crashes.append((label, line, last_case + '\n' + last_run))
            elif tag == 'VALCHECK':
                headers.setdefault(label, []).append(line)
            elif tag == 'VAL':
                msg = '\t'.join(f[1:])
                vid = re.search(r'(VUID-[\w-]+|SYNC-[\w-]+|UNASSIGNED-[\w-]+)', msg)
                case_id = last_case.split('\t')[2] if last_case.count('\t') >= 2 else ''
                vals[(label, vid.group(1) if vid else msg[:80], case_id.split(':')[0])] += 1
            elif tag == 'PFAIL' and len(f) >= 3:
                # poison mismatch: same case and config differ between two fill patterns
                totals['PFAIL'] += 1
                key = (label, f[2].split(':')[0], f[1] + '/poison')
                g = groups.setdefault(key, {'ok': 0, 'FAIL': 0, 'ERR': 0, 'worst': 0.0, 'worst_case': '', 'known': 0, 'first': ''})
                note = ''
                for rx, n in known:
                    if rx.search(f'{label}\t{f[1]}/poison\t{f[2]}'):
                        note = n
                        break
                if note:
                    g['known'] += 1
                    known_hits[note] += 1
                else:
                    g['FAIL'] += 1
                    g['worst'] = float('inf')
                    g['worst_case'] = line
                    if not g['first']:
                        g['first'] = line
                    body = f'<failure message={quoteattr(" ".join(f[3:])[:300])}>{escape(line)}</failure>'
                    junit.append(f'  <testcase classname={quoteattr("hunt." + key[1])} name={quoteattr(label + " " + key[2] + " " + f[2])}>{body}</testcase>')
            elif tag == 'POISON':
                headers.setdefault(label, []).append(line)
            elif tag in ('ok', 'FAIL', 'ERR') and len(f) >= 3:
                cfg, case = f[1], f[2]
                spec = case.split(':')[0]
                stats = kv(f[3:])
                totals[tag] += 1
                key = (label, spec, cfg)
                g = groups.setdefault(key, {'ok': 0, 'FAIL': 0, 'ERR': 0, 'worst': 0.0, 'worst_case': '', 'known': 0, 'first': ''})
                status = tag
                note = ''
                if tag != 'ok':
                    for rx, n in known:
                        if rx.search(f'{label}\t{cfg}\t{case}'):
                            status, note = 'known', n
                            break
                if status == 'known':
                    g['known'] += 1
                    known_hits[note] += 1
                else:
                    g[status] += 1
                try:
                    v = float(stats.get('nerr', '0'))
                except ValueError:
                    v = float('inf')
                if tag == 'FAIL' and 'shape' in stats:
                    v = float('inf')
                if status in ('FAIL', 'ERR') and (v >= g['worst'] or not g['first']):
                    g['worst'] = max(g['worst'], v)
                    g['worst_case'] = line
                    if not g['first']:
                        g['first'] = line
                if tag == 'ERR':
                    errs.append((label, line))
                name = f'{label} {cfg} {case}'
                body = ''
                if status in ('FAIL', 'ERR'):
                    body = f'<failure message={quoteattr(" ".join(f[3:])[:300])}>{escape(line)}</failure>'
                junit.append(f'  <testcase classname={quoteattr("hunt." + spec)} name={quoteattr(name)}>{body}</testcase>')

    md = ['## hunt summary', '']
    if perf:
        md.append('### vkpeak / vkprof')
        md.append('')
        md.append('```')
        md.extend(perf[:400])
        md.append('```')
        md.append('')
    for label, h in headers.items():
        md.append(f'- **{label}**: ' + ' | '.join(x.replace('\t', ' ') for x in h))
    md.append('')
    md.append(f'results: ok={totals["ok"]} fail={totals["FAIL"]} poison_fail={totals["PFAIL"]} err={totals["ERR"]} crashes={len(crashes)} validation={sum(vals.values())} known={sum(known_hits.values())}')
    md.append('')
    bad = [(k, g) for k, g in groups.items() if g['FAIL'] or g['ERR']]
    if bad:
        md += ['### failures by (build, spec, config)', '', '| build | spec | cfg | fail | err | ok | worst nerr | example |', '|---|---|---|---|---|---|---|---|']
        for (label, spec, cfg), g in sorted(bad, key=lambda x: -(x[1]['FAIL'] + x[1]['ERR'])):
            ex = g['worst_case'].split('\t')
            md.append(f'| {label} | {spec} | {cfg} | {g["FAIL"]} | {g["ERR"]} | {g["ok"]} | {g["worst"]:.3g} | `{" ".join(ex[2:5])[:160]}` |')
        md.append('')
    if crashes:
        md += ['### crashes', '']
        for label, line, ctx in crashes[:50]:
            md.append(f'- {label}: `{line[:200]}`')
            for c in ctx.split('\n'):
                if c:
                    md.append(f'  - `{c[:300]}`')
        md.append('')
    if vals:
        md += ['### vulkan validation messages', '', '| build | id | spec | count |', '|---|---|---|---|']
        for (label, vid, spec), n in vals.most_common(60):
            md.append(f'| {label} | {vid} | {spec} | {n} |')
        md.append('')
    if known_hits:
        md += ['### known issues (suppressed)', '']
        for note, n in known_hits.most_common():
            md.append(f'- {n} x {note}')
        md.append('')
    open(out_md, 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    nfail = sum(1 for j in junit if '<failure' in j)
    with open(out_xml, 'w', encoding='utf-8') as x:
        x.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        x.write(f'<testsuite name="hunt" tests="{len(junit) + len(crashes)}" failures="{nfail + len(crashes)}">\n')
        # only failing cases and one summary case per group keep the junit small
        for j in junit:
            if '<failure' in j:
                x.write(j + '\n')
        for (label, spec, cfg), g in groups.items():
            name = '%s %s (%d ok)' % (label, cfg, g['ok'])
            x.write(f'  <testcase classname={quoteattr("hunt." + spec)} name={quoteattr(name)}></testcase>\n')
        for label, line, ctx in crashes:
            x.write(f'  <testcase classname="hunt.crash" name={quoteattr(label + " " + line[:120])}><failure message="crash">{escape(ctx)}</failure></testcase>\n')
        x.write('</testsuite>\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
