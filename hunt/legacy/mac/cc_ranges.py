import sys, json, re, os
miss = json.load(open('/tmp/cc_arm_miss.json'))
root = os.path.expanduser('~/orca/workspaces/ncnn/bug-hunt-r7/')
gap = int(os.environ.get('GAP', '3'))
for name in sys.argv[1:]:
    key = [k for k in miss if k.endswith(name)][0]
    src = open(root + key, errors='ignore').read().split('\n')
    ls = miss[key]
    ranges = []
    for n in ls:
        if ranges and n - ranges[-1][1] <= gap: ranges[-1][1] = n; ranges[-1][2] += 1
        else: ranges.append([n, n, 1])
    print(key, 'missed', len(ls), 'ranges', len(ranges))
    for a, b, cnt in ranges:
        fn = ''
        for i in range(a - 1, 0, -1):
            s = src[i - 1]
            if s and not s[0].isspace() and '(' in s and not s.startswith(('#', '//', '}')):
                fn = re.sub(r'\(.*', '', s).split()[-1]; break
        ctx = ''
        for i in range(a - 1, max(a - 10, 0), -1):
            s = src[i - 1].strip()
            if s.startswith(('for', 'if', 'else', '#if', '#else', 'while')): ctx = s[:100]; break
        print('  %5d-%5d (%4d) %-48s | %s' % (a, b, cnt, fn[:48], ctx))
