import sys, re, subprocess, os, collections
lcov = sys.argv[1]
root = os.path.expanduser('~/orca/workspaces/ncnn/bug-hunt-r7/src/layer/arm')
cur = None; fns = collections.defaultdict(dict); fnline = {}
for line in open(lcov):
    line = line.strip()
    if line.startswith('SF:'): cur = line[3:]
    elif line.startswith('FN:'):
        parts = line[3:].split(',')
        fnline[(cur, parts[-1])] = int(parts[0])
    elif line.startswith('FNDA:'):
        c, name = line[5:].split(',', 1); fns[cur][name] = int(c)
src = {}
for f in os.listdir(root):
    src[f] = open(os.path.join(root, f), errors='ignore').read()
alltext = '\n'.join(src.values())
def demangle(names):
    out = subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True).stdout.split('\n')
    return out
for f, d in sorted(fns.items()):
    if '/layer/arm/' not in f: continue
    unc = [n for n, c in d.items() if c == 0]
    if not unc: continue
    if 'arm_usability' in f or 'neon_mathfun' in f: continue
    dm = demangle([n.split(':')[-1] if ':' in n else n for n in unc])
    rows = []
    for n, d_ in zip(unc, dm):
        base = re.sub(r'\(.*', '', d_).split('::')[-1].strip()
        if not base or '.omp' in d_ or 'omp_outlined' in n: continue
        refs = len(re.findall(r'\b' + re.escape(base) + r'\s*\(', alltext))
        rows.append((base, refs))
    if rows:
        print(os.path.basename(f))
        for b, r in sorted(set(rows)):
            print('   %-60s refs=%d%s' % (b, r, '  DEAD?' if r <= 1 else ''))
