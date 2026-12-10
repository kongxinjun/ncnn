#!/usr/bin/env python3
"""Pairwise (all-pairs) option combinations for layersweep configs (Round 11).

usage: pairwise.py cpu|gpu [--isa full,avx2,...] [--seed N]
cpu: prints one line per x86 ISA profile: "<isa>\t<cfg>,<cfg>,..." covering every pair of values
     of isa, storage, packing, threads, algorithm switch, lightmode and input feeding.
gpu: prints one line "gpu\t<cfg>,..." covering every pair of storage, cooperative matrix,
     subgroup ops, shader local memory, lightmode and input feeding.
Each config is a layersweep config name (hunt/common/hunt.cpp parse_config).
"""
import itertools
import random
import sys


def all_pairs(axes, seed):
    """Greedy all-pairs: keep adding the candidate row that covers the most uncovered pairs."""
    rnd = random.Random(seed)
    names = list(axes)
    uncovered = set()
    for (i, a), (j, b) in itertools.combinations(enumerate(names), 2):
        for va in axes[a]:
            for vb in axes[b]:
                uncovered.add((i, va, j, vb))
    rows = []
    while uncovered:
        best, best_n = None, -1
        for _ in range(400):
            # seed the row with an uncovered pair, fill the rest greedily
            i, va, j, vb = rnd.choice(sorted(uncovered, key=str))
            row = [None] * len(names)
            row[i], row[j] = va, vb
            for k in rnd.sample(range(len(names)), len(names)):
                if row[k] is not None:
                    continue
                def gain(v):
                    n = 0
                    for m in range(len(names)):
                        if m == k or row[m] is None:
                            continue
                        key = (k, v, m, row[m]) if k < m else (m, row[m], k, v)
                        n += key in uncovered
                    return n
                row[k] = max(axes[names[k]], key=lambda v: (gain(v), rnd.random()))
            n = sum(1 for (a, b) in itertools.combinations(range(len(names)), 2) if (a, row[a], b, row[b]) in uncovered)
            if n > best_n:
                best, best_n = row, n
        rows.append(best)
        for a, b in itertools.combinations(range(len(names)), 2):
            uncovered.discard((a, best[a], b, best[b]))
    return names, rows


def cpu_name(r):
    name = r['base']
    if r['pack'] == 'p0':
        name += '-p0'
    name += '-t' + r['threads']
    for k in ('algo', 'light', 'feed'):
        if r[k] != '-':
            name += '-' + r[k]
    return name


def gpu_name(r):
    name = r['base']
    for k in ('cm', 'sg', 'shm', 'light', 'feed'):
        if r[k] != '-':
            name += '-' + r[k]
    return name


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    isa = 'full,avx512,avx2vnni,avx2,avx,sse2'
    seed = 1
    a = sys.argv[2:]
    for i in range(len(a)):
        if a[i] == '--isa':
            isa = a[i + 1]
        if a[i] == '--seed':
            seed = int(a[i + 1])
    if kind == 'cpu':
        axes = {
            'isa': isa.split(','),
            'base': ['c32', 'c16s', 'c16sa', 'cbf16'],
            'pack': ['p', 'p0'],
            'threads': ['1', '3', '12'],
            'algo': ['-', 'wino0', 'sgemm0', 'w63off'],
            'light': ['-', 'light0'],
            'feed': ['-', 'any', 'hint'],
        }
        names, rows = all_pairs(axes, seed)
        by_isa = {}
        for row in rows:
            r = dict(zip(names, row))
            by_isa.setdefault(r['isa'], []).append(cpu_name(r))
        for k in axes['isa']:
            print(f"{k}\t{','.join(sorted(set(by_isa.get(k, []))))}")
    else:
        axes = {
            'base': ['g32', 'g16s', 'g16p', 'g16sa', 'gbf16'],
            'cm': ['-', 'cm0'],
            'sg': ['-', 'sg0'],
            'shm': ['-', 'shm0'],
            'light': ['-', 'light0'],
            'feed': ['-', 'any', 'hint'],
        }
        names, rows = all_pairs(axes, seed)
        print('gpu\t' + ','.join(sorted(set(gpu_name(dict(zip(names, row))) for row in rows))))


if __name__ == '__main__':
    main()
