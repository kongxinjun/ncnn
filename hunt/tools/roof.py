#!/usr/bin/env python3
# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause
"""roof.py: roofline table from vkprof (whole models) and layersweep --time (single layers).

usage:
  roof.py peaks <vkpeak output>...            -> peaks json on stdout (median over the runs)
  roof.py model <peaks.json> <vkprof out>...  -> per layer table, ranked by share x (1 - fraction)
  roof.py layer <peaks.json> <layersweep out>...  -> per case table

FLOPs and bytes come from the layer type, its params (read from the .param file for vkprof, from
the CASE line for layersweep) and the input / output shapes. Bytes = inputs + outputs + weights in
the tested storage type (fp32 4 bytes; fp16 / bf16 2; int8 weights 1), so they are the minimum
traffic of one forward, not what the kernel actually moves. Attainable = min(compute peak,
intensity x bandwidth), with bandwidth = 2 x vkpeak copy-d2d (vkpeak counts a copied byte once,
the memory sees a read and a write) and the compute peak of the arithmetic the config uses:
fp32 vec4 (g32, g16s, gbf16), fp16 vec4 (g16sa), and for GEMM-like layers on configs that allow
cooperative matrices the matrix peak of the accumulation type (see attainable()). fraction = achieved / attainable.
"""
import collections
import json
import math
import re
import statistics
import sys

GEMMLIKE = {'Convolution', 'Convolution1D', 'Convolution3D', 'Deconvolution', 'Deconvolution1D', 'Deconvolution3D',
            'InnerProduct', 'Gemm', 'MatMul', 'MultiHeadAttention', 'SDPA', 'ConvolutionDepthWise',
            'DeconvolutionDepthWise', 'ConvolutionDepthWise1D', 'ConvolutionDepthWise3D'}
MATRIX_OK = {'Convolution', 'Convolution1D', 'Convolution3D', 'Deconvolution', 'InnerProduct', 'Gemm', 'MatMul',
             'MultiHeadAttention', 'SDPA'}


def parse_shape(s):
    # 1:w 2:wxh 3:wxhxc 4:wxhxdxc
    if not s or s in ('?', 'empty'):
        return None
    d, rest = s.split(':', 1)
    return [int(x) for x in rest.split('x')]


def nelem(sh):
    return 0 if not sh else math.prod(sh)


def parse_params(text):
    p = {}
    for tok in text.split():
        if '=' not in tok:
            continue
        k, v = tok.split('=', 1)
        if k.startswith('-'):
            # array param -23300=n,v,v... -> key 23300 - (-k-23300)
            try:
                kk = -int(k) - 23300
            except ValueError:
                continue
            p[kk] = [float(x) for x in v.split(',')[1:]]
            continue
        if k.startswith('a'):
            k = k[1:]
        try:
            p[int(k)] = float(v.split(',')[0]) if ',' not in v else [float(x) for x in v.split(',')]
        except ValueError:
            pass
    return p


def gi(p, k, d=0):
    v = p.get(k, d)
    return int(v) if not isinstance(v, list) else d


def flops_of(ty, p, ins, outs):
    """multiply-adds x 2 for the GEMM-like layers, a nominal per-element count for the rest"""
    o = outs[0] if outs else None
    i0 = ins[0] if ins else None
    if ty in ('Convolution', 'ConvolutionDepthWise', 'Convolution1D', 'ConvolutionDepthWise1D', 'Convolution3D', 'ConvolutionDepthWise3D'):
        ws = gi(p, 6)
        cout = gi(p, 0, 1)
        if not o:
            return 0
        spatial = nelem(o) / max(1, cout) if len(o) >= 2 else 1
        return 2.0 * spatial * ws
    if ty in ('Deconvolution', 'DeconvolutionDepthWise', 'Deconvolution1D', 'Deconvolution3D', 'DeconvolutionDepthWise1D', 'DeconvolutionDepthWise3D'):
        ws = gi(p, 6)
        if not i0:
            return 0
        cin = i0[-1]
        spatial = nelem(i0) / max(1, cin) if len(i0) >= 2 else 1
        return 2.0 * spatial * ws
    if ty == 'InnerProduct':
        ws = gi(p, 2)
        rows = i0[1] if i0 and len(i0) == 2 else 1
        return 2.0 * ws * rows
    if ty == 'Gemm':
        if not o:
            return 0
        transA = gi(p, 2)
        constA = gi(p, 4)
        K = gi(p, 9)
        if not K or K <= 0:
            a = ins[0] if not constA and ins else None
            if a:
                K = a[1] if transA else a[0]
        return 2.0 * nelem(o) * max(K, 1)
    if ty == 'MatMul':
        if not o or not i0:
            return 0
        return 2.0 * nelem(o) * i0[0]
    if ty == 'SDPA':
        if len(ins) < 3 or not ins[0] or not ins[1]:
            return 0
        q, k = ins[0], ins[1]
        v = ins[2] if ins[2] else k
        # with a kv cache the attention runs over past + current: the k top
        if len(outs) >= 3 and outs[1]:
            k = outs[1]
            v = outs[2] or v
        heads = q[2] if len(q) > 2 else 1
        lq, lk = q[1], k[1]
        return 2.0 * heads * lq * lk * (q[0] + v[0]) + 5.0 * heads * lq * lk
    if ty == 'MultiHeadAttention':
        if not i0 or not o:
            return 0
        E = gi(p, 0)
        ws = gi(p, 2)
        lq = i0[1] if len(i0) > 1 else 1
        kin = ins[1] if len(ins) > 1 and ins[1] else i0
        lk = kin[1] if len(kin) > 1 else 1
        # q / out projections over lq, k / v over lk (weight_data_size = E x qdim each)
        return 2.0 * ws * (2 * lq + 2 * lk) + 4.0 * lq * lk * E
    n = nelem(o) if o else nelem(i0)
    per = {'Softmax': 5, 'LayerNorm': 8, 'RMSNorm': 6, 'GroupNorm': 8, 'InstanceNorm': 8, 'BatchNorm': 2,
           'Interp': 8, 'Pooling': 9, 'Swish': 4, 'GELU': 10, 'Sigmoid': 4, 'HardSwish': 4, 'RotaryEmbed': 4,
           'SwiGLU': 6}.get(ty, 1)
    return float(n * per)


def bytes_of(ty, ins, outs, wbytes_fp32, sbytes):
    b = 0.0
    for s in ins:
        b += nelem(s) * sbytes
    for s in outs:
        b += nelem(s) * sbytes
    return b + wbytes_fp32 * (sbytes / 4.0)


def weight_elems(ty, p):
    if ty in ('Convolution', 'ConvolutionDepthWise', 'Convolution1D', 'ConvolutionDepthWise1D', 'Convolution3D', 'ConvolutionDepthWise3D',
              'Deconvolution', 'DeconvolutionDepthWise', 'Deconvolution1D', 'Deconvolution3D'):
        return gi(p, 6) + (gi(p, 0) if gi(p, 5) else 0)
    if ty == 'InnerProduct':
        return gi(p, 2) + (gi(p, 0) if gi(p, 1) else 0)
    if ty == 'Gemm':
        M, N, K = gi(p, 7), gi(p, 8), gi(p, 9)
        n = 0
        if gi(p, 4):
            n += M * K
        if gi(p, 5):
            n += N * K
        return n
    if ty == 'MultiHeadAttention':
        return 4 * gi(p, 2)
    if ty in ('LayerNorm', 'GroupNorm', 'InstanceNorm', 'RMSNorm'):
        return 2 * gi(p, 0)
    if ty == 'BatchNorm':
        return 4 * gi(p, 0)
    return 0


def cfg_info(cfg):
    base = cfg.split('-')[0]
    mods = cfg.split('-')[1:]
    sbytes = 4 if base in ('g32', 'g32p0') else 2
    arith = 'fp16' if base == 'g16sa' else 'fp32'
    cm = 'cm0' not in mods
    return sbytes, arith, cm


def attainable(peaks, ty, cfg, flops, nbytes):
    sbytes, arith, cm = cfg_info(cfg)
    comp = peaks['fp16-vec4'] if arith == 'fp16' else peaks['fp32-vec4']
    base = cfg.split('-')[0]
    if cm and ty in MATRIX_OK and base not in ('g32', 'g32p0'):
        # ncnn's cooperative matrix accumulates in afp: fp16 under fp16 arithmetic (vkpeak
        # fp16-matrix), fp32 otherwise (no vkpeak scenario; bf16-matrix, also fp32 accumulation,
        # is the proxy), bf16 storage uses bf16 matrices
        if base.startswith('gbf16'):
            mat = peaks.get('bf16-matrix', 0)
        elif arith == 'fp16':
            mat = peaks.get('fp16-matrix', 0)
        else:
            mat = peaks.get('bf16-matrix', 0) or peaks.get('fp16-matrix', 0) / 2
        comp = max(comp, mat)
    bw = 2.0 * peaks['copy-d2d']  # GB/s
    ai = flops / nbytes if nbytes else 0
    att = min(comp, ai * bw)  # GFLOPS
    bound = 'mem' if ai * bw < comp else 'comp'
    return att, ai, bound, comp, bw


def load_peaks(paths):
    vals = collections.defaultdict(list)
    for path in paths:
        for line in open(path, encoding='utf-8', errors='replace'):
            m = re.match(r'^(\S+)\s+=\s+([\d.]+)\s+(\S+)', line.strip())
            if m:
                vals[m.group(1)].append(float(m.group(2)))
            f = line.rstrip('\n').split('\t')
            if f[0] == 'PEAK':
                vals[f[2]].append(float(f[3]))
    return {k: statistics.median(v) for k, v in vals.items()}


def read_param_params(path, cache={}):
    if path in cache:
        return cache[path]
    d = {}
    try:
        lines = open(path, encoding='utf-8', errors='replace').read().splitlines()
    except OSError:
        cache[path] = d
        return d
    for line in lines[2:]:
        t = line.split()
        if len(t) < 4:
            continue
        nb, nt = int(t[2]), int(t[3])
        d[t[1]] = ' '.join(t[4 + nb + nt:])
    cache[path] = d
    return d


def cmd_model(peaks, files, top=40, base_dir=''):
    layers = {}
    rows = []
    nets = {}
    for path in files:
        for line in open(path, encoding='utf-8', errors='replace'):
            f = line.rstrip('\n').split('\t')
            if f[0] == 'LAYER':
                model, idx, ty, name = f[1], int(f[2]), f[3], f[4]
                ins = [parse_shape(x) for x in f[5][3:].split(';')]
                outs = [parse_shape(x) for x in f[6][4:].split(';')]
                layers[(model, name)] = (ty, ins, outs)
            elif f[0] == 'LTIME':
                cfg, model, idx, ty, name = f[1], f[2], int(f[3]), f[4], f[5]
                us = float(f[6].split('=')[1])
                rows.append((cfg, model, idx, ty, name, us))
            elif f[0] == 'NET':
                nets[(f[1], f[2])] = {k: float(v) for k, v in (x.split('=') for x in f[3:])}
    out = []
    tot = collections.defaultdict(float)
    for cfg, model, idx, ty, name, us in rows:
        tot[(cfg, model)] += us
    for cfg, model, idx, ty, name, us in rows:
        lay = layers.get((model, name))
        if not lay:
            continue
        _, ins, outs = lay
        ins = [s for s in ins if s]
        outs_ = [s for s in outs if s]
        param_path = model.split('@')[0]
        ptxt = read_param_params(base_dir + param_path).get(name, '')
        p = parse_params(ptxt)
        sbytes, _, _ = cfg_info(cfg)
        fl = flops_of(ty, p, ins, outs)
        wb = weight_elems(ty, p) * 4.0
        nb = bytes_of(ty, ins, outs_, wb, sbytes)
        att, ai, bound, comp, bw = attainable(peaks, ty, cfg, fl, nb)
        achieved = fl / (us * 1e3) if us > 0 else 0  # GFLOPS
        frac = achieved / att if att > 0 else 0
        share = us / tot[(cfg, model)] if tot[(cfg, model)] else 0
        gbs = nb / (us * 1e3) if us > 0 else 0
        out.append(dict(cfg=cfg, model=model, idx=idx, type=ty, name=name, us=us, share=share, flops=fl, bytes=nb, ai=ai,
                        gflops=achieved, gbs=gbs, att=att, frac=frac, bound=bound, score=share * (1 - min(frac, 1)),
                        ins=';'.join('x'.join(map(str, s)) for s in ins), outs=';'.join('x'.join(map(str, s)) for s in outs_), params=ptxt))
    return out, nets


def cmd_layer(peaks, files):
    cases = {}
    out = []
    for path in files:
        for line in open(path, encoding='utf-8', errors='replace'):
            f = line.rstrip('\n').split('\t')
            if f[0] == 'CASE':
                cid = f[2]
                ty = f[3].split('=', 1)[1]
                ptxt = f[4].split('=', 1)[1]
                ins = []
                for s in f[5].split('=', 1)[1].split(';'):
                    dims = [int(x) for x in s.split(',') if x]
                    ins.append(dims)
                cases[cid] = (ty, ptxt, ins)
            elif f[0] == 'TIME':
                cfg, cid = f[1], f[2]
                kv = dict(x.split('=', 1) for x in f[3:])
                if cid not in cases:
                    continue
                ty, ptxt, ins = cases[cid]
                outs = [parse_shape(s) for s in kv['out'].split(';')]
                us = float(kv['gpu_us']) if float(kv['gpu_us']) > 0 else float(kv['wall_us'])
                p = parse_params(ptxt)
                sbytes, _, _ = cfg_info(cfg)
                fl = flops_of(ty, p, ins, outs)
                nb = bytes_of(ty, ins, [s for s in outs if s], float(kv['wbytes']), sbytes)
                att, ai, bound, comp, bw = attainable(peaks, ty, cfg, fl, nb)
                achieved = fl / (us * 1e3) if us > 0 else 0
                out.append(dict(cfg=cfg, case=cid, type=ty, us=us, wall_us=float(kv['wall_us']), min_us=float(kv.get('min_us', -1)),
                                max_us=float(kv.get('max_us', -1)), flops=fl, bytes=nb, ai=ai, gflops=achieved,
                                gbs=nb / (us * 1e3) if us > 0 else 0, att=att, frac=achieved / att if att > 0 else 0, bound=bound))
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    cmd = sys.argv[1]
    if cmd == 'peaks':
        print(json.dumps(load_peaks(sys.argv[2:]), indent=1, sort_keys=True))
        return 0
    peaks = json.load(open(sys.argv[2]))
    if cmd == 'model':
        rows, nets = cmd_model(peaks, sys.argv[3:])
        rows.sort(key=lambda r: -r['score'])
        print('cfg\tmodel\ttype\tname\tus\tshare\tGFLOP/s\tGB/s\tAI\tattain\tfrac\tbound\tscore\tin\tout\tparams')
        for r in rows:
            print(f"{r['cfg']}\t{r['model']}\t{r['type']}\t{r['name']}\t{r['us']:.1f}\t{r['share']:.3f}\t{r['gflops']:.1f}\t{r['gbs']:.1f}\t{r['ai']:.2f}\t{r['att']:.0f}\t{r['frac']:.3f}\t{r['bound']}\t{r['score']:.4f}\t{r['ins']}\t{r['outs']}\t{r['params']}")
        return 0
    if cmd == 'layer':
        rows = cmd_layer(peaks, sys.argv[3:])
        print('cfg\tcase\ttype\tus\tmin\tmax\twall\tGFLOP/s\tGB/s\tAI\tattain\tfrac\tbound')
        for r in rows:
            print(f"{r['cfg']}\t{r['case']}\t{r['type']}\t{r['us']:.2f}\t{r['min_us']:.2f}\t{r['max_us']:.2f}\t{r['wall_us']:.2f}\t{r['gflops']:.1f}\t{r['gbs']:.1f}\t{r['ai']:.2f}\t{r['att']:.0f}\t{r['frac']:.3f}\t{r['bound']}")
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main())
