import os, re, sys
src = sys.argv[1] + '/src/layer'
for f in sorted(os.listdir(src + '/vulkan')):
    if not f.endswith('_vulkan.cpp'): continue
    base = f[:-len('_vulkan.cpp')]
    cpp = os.path.join(src, base + '.cpp')
    if not os.path.exists(cpp): continue
    code = open(cpp).read()
    m = re.search(r'load_param\s*\(const ParamDict& pd\)\s*\{(.*?)\n\}', code, re.S)
    if not m: continue
    params = re.findall(r'(\w+)\s*=\s*pd\.get\(\s*(\d+)', m.group(1))
    vk = open(os.path.join(src, 'vulkan', f)).read()
    shdir = os.path.join(src, 'vulkan', 'shader')
    shaders = ''.join(open(os.path.join(shdir, s)).read() for s in os.listdir(shdir) if s.startswith(base))
    missing = [f'{n}({i})' for n, i in params if not re.search(r'\b' + n + r'\b', vk) and not re.search(r'\b' + n + r'\b', shaders)]
    if missing: print(f'{base}: {", ".join(missing)}')
