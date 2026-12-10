import sys, re, collections
# usage: compare.py base_all.txt other_all.txt [noisy-types-to-skip,...]
def load(p):
    res = {}; begins = {}
    for l in open(p, errors='ignore'):
        f = l.rstrip('\n').split('\t')
        if len(f) > 2 and f[1] == 'BEGIN': begins[f[0]] = f
        if len(f) > 6 and f[1] == 'RESULT':
            v = {}
            for tok in f[5].split():
                k, _, val = tok.partition('=')
                v[k] = val
            res[f[0]] = (f, v)
    return res, begins
def num(s):
    m = re.match(r'^([0-9.]+(?:e[+-]?[0-9]+)?)', s)
    return float(m.group(1)) if m else None
base, bb = load(sys.argv[1]); oth, ob = load(sys.argv[2])
skip = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else set()
new = []
for idx, f in ob.items():
    if idx not in oth: new.append((idx, f[2], f[3], f[4], 'CRASH/NO RESULT', ''))
for idx, (f, v) in oth.items():
    if f[2] in skip: continue
    is_int8 = bool(re.search(r'(^| )8=\d', f[6])) or f[2] in ('Quantize', 'Requantize')
    bv = base.get(idx, (None, {}))[1]
    bad = []
    for k, val in v.items():
        e = num(val); b = num(bv.get(k, '')) if k in bv else None
        if e is None or 'NF' in val:
            if bv.get(k) != val: bad.append('%s=%s(base %s)' % (k, val, bv.get(k)))
            continue
        thr = 0.03 if '16sa' in k else (0.01 if ('16' in k) else 0.001)
        if is_int8: thr = max(thr, 0.06)
        if e > thr and (b is None or e > 2 * b + 1e-4):
            bad.append('%s=%s(base %s)' % (k, val, bv.get(k)))
    if bad: new.append((idx, f[2], f[3], f[4], ' '.join(bad), f[6]))
print(sys.argv[2], 'configs', len(oth), 'new-flagged', len(new))
c = collections.Counter(n[1] for n in new)
print('  by type:', dict(c))
lim = int(sys.argv[4]) if len(sys.argv) > 4 else 12
for n in new[:lim]:
    print('  %s %s %s %s\n      %s\n      %s' % (n[0], n[1], n[2][:50], n[3][:50], n[4][:260], n[5][:160]))
