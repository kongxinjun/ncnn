import sys, collections
# usage: rw_report.py file.all [max-rows]
thr = lambda c: 1e-3 if c.startswith(('c32', 'g32')) else (5e-2 if '16sa' in c else 2e-2)
rows = []; e2e = collections.defaultdict(list); ret = []
for l in open(sys.argv[1], errors='ignore'):
    f = l.rstrip('\n').split('\t')
    if f[0] == 'LAYER':
        if len(f) < 9: ret.append(f); continue
        err = float(f[7]); nf = int(f[8]); shp = int(f[9])
        if err > thr(f[2]) or nf or shp: rows.append((f[1], f[2], f[4], f[5], f[6], err, nf, shp, f[10], f[11], f[12], f[13] if len(f) > 13 else ''))
    elif f[0] == 'E2E' and len(f) >= 8:
        e2e[f[2]].append((float(f[5]) if int(f[6]) == 0 else 9e9, f[1], f[3], f[6]))
    elif f[0] in ('E2E', 'LOADFAIL'): ret.append(f)
print('flagged layer results:', len(rows), ' RET/LOADFAIL:', len(ret))
for r in ret[:10]: print('  ', '\t'.join(r)[:150])
by = collections.Counter((r[1], r[2]) for r in rows)
print('by config/type:', sorted(by.items(), key=lambda x: -x[1])[:25])
lim = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rows.sort(key=lambda r: -(r[5] if not r[6] else 1e9))
for r in rows[:lim]:
    print('  %-22s %-9s %-20s %-28s out %-18s err=%-8.3g nf=%d shp=%d maxref=%s ref=%s got=%s in %s' % (r[0][:22], r[1], r[2], r[3][:28], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11]))
print('end-to-end worst per config:')
for c, v in sorted(e2e.items()):
    v.sort(reverse=True)
    print('  %-9s' % c, ' | '.join('%s:%s=%.3g%s' % (m[:18], b[:10], e, '(nf %s)' % nf if nf != '0' else '') for e, m, b, nf in v[:5]))
