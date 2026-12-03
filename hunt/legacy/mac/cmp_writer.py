import re, os, sys
src = sys.argv[1]
layer_dir = os.path.join(src, "src/layer")
mw = open(os.path.join(src, "tools/modelwriter.h")).read()

# map layer type -> written param ids in modelwriter
blocks = {}
for m in re.finditer(r'layer->type == "(\w+)"\)\s*\{', mw):
    start = m.end()
    # find matching block end by brace counting
    depth = 1; i = start
    while depth and i < len(mw):
        if mw[i] == '{': depth += 1
        elif mw[i] == '}': depth -= 1
        i += 1
    body = mw[start:i]
    ids = set(int(x) for x in re.findall(r'"\s*(-?\d+)=', body))
    # array params written as -233xx
    for x in re.findall(r'fprintf_param_(?:int|float)_array\((\d+)', body):
        ids.add(int(x))
    blocks[m.group(1)] = (ids, body)

# layer class name -> file
res = []
for fn in sorted(os.listdir(layer_dir)):
    if not fn.endswith(".cpp"): continue
    code = open(os.path.join(layer_dir, fn)).read()
    m = re.search(r'int (\w+)::load_param\(const ParamDict& pd\)\s*\{', code)
    if not m: continue
    cls = m.group(1)
    start = m.end(); depth = 1; i = start
    while depth and i < len(code):
        if code[i] == '{': depth += 1
        elif code[i] == '}': depth -= 1
        i += 1
    body = code[start:i]
    ids = set(int(x) for x in re.findall(r'pd\.get\((\d+)\s*,', body))
    if cls not in blocks:
        res.append((cls, "NOT IN MODELWRITER", sorted(ids)))
        continue
    wids = blocks[cls][0]
    missing = sorted(ids - wids)
    if missing:
        res.append((cls, "missing", missing))
for r in res:
    print("%-28s %-20s %s" % r)
