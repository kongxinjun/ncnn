// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// casediff: elementwise diff of one spec case under one gpu config against the naive layer (inputs
// and weights rounded like layersweep does), printing the first differing positions with the
// input value there; for pinning down a layersweep FAIL.
//   casediff <spec> <case id> <gpu cfg> [max lines] [abs threshold]
// For GroupNorm / InstanceNorm / LayerNorm it also prints the error of the naive layer, the cpu
// layer (c32) and the gpu config against a double precision two-pass reference (ERR64 lines), for
// cases where the fp32 naive layer itself is not accurate (large mean, small variance).
#include "hunt.h"
#include "gpu.h"
#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <string.h>

// double precision two-pass reference of the norm layers on a float input
static bool norm_ref64(const std::string& type, const hunt::LayerData& d, ncnn::Mat& out)
{
    const ncnn::Mat& x = d.inputs[0];
    out.create_like(x);
    const int n = x.w * x.h * x.d;
    std::vector<std::vector<int> > groups; // list of (channel) per group, the whole channel each
    double eps = 0;
    int affine = 0;
    if (type == "GroupNorm")
    {
        const int g = d.pd.get(0, 1);
        eps = d.pd.get(2, 0.001f);
        affine = d.pd.get(3, 1);
        const int cpg = x.c / g;
        for (int i = 0; i < g; i++)
        {
            std::vector<int> v;
            for (int q = 0; q < cpg; q++) v.push_back(i * cpg + q);
            groups.push_back(v);
        }
    }
    else if (type == "InstanceNorm")
    {
        eps = d.pd.get(1, 0.001f);
        affine = d.pd.get(2, 1);
        for (int q = 0; q < x.c; q++) groups.push_back(std::vector<int>(1, q));
    }
    else
        return false;
    for (size_t gi = 0; gi < groups.size(); gi++)
    {
        double sum = 0;
        for (size_t k = 0; k < groups[gi].size(); k++)
            for (int i = 0; i < n; i++) sum += x.channel(groups[gi][k])[i];
        const double mean = sum / ((double)n * groups[gi].size());
        double sq = 0;
        for (size_t k = 0; k < groups[gi].size(); k++)
            for (int i = 0; i < n; i++)
            {
                const double v = x.channel(groups[gi][k])[i] - mean;
                sq += v * v;
            }
        const double inv = 1.0 / sqrt(sq / ((double)n * groups[gi].size()) + eps);
        for (size_t k = 0; k < groups[gi].size(); k++)
        {
            const int q = groups[gi][k];
            const double gm = affine ? ((const float*)d.weights[0])[q] : 1.0;
            const double bt = affine ? ((const float*)d.weights[1])[q] : 0.0;
            for (int i = 0; i < n; i++) out.channel(q)[i] = (float)((x.channel(q)[i] - mean) * inv * gm + bt);
        }
    }
    return true;
}

static double max_err(const ncnn::Mat& a, const ncnn::Mat& b)
{
    double e = 0, m = 0;
    const int n = a.w * a.h * a.d;
    for (int q = 0; q < a.c; q++)
        for (int i = 0; i < n; i++)
        {
            e = std::max(e, (double)fabs(a.channel(q)[i] - b.channel(q)[i]));
            m = std::max(m, (double)fabs(b.channel(q)[i]));
        }
    return e / (m > 0 ? m : 1);
}
int main(int argc, char** argv)
{
    // casediff <spec> <case id> <cfg> [maxprint]
    std::vector<hunt::Spec> specs;
    hunt::load_specs(argv[1], specs);
    std::string want = argv[2];
    hunt::Config cfg;
    hunt::parse_config(argv[3], cfg);
    int maxprint = argc > 4 ? atoi(argv[4]) : 20;
    const double thr = argc > 5 ? atof(argv[5]) : 0.05;
    std::string desc;
    int dev = hunt::pick_gpu("any", desc);
    for (size_t s = 0; s < specs.size(); s++)
    {
        std::vector<hunt::Case> cases;
        hunt::expand_cases(specs[s], cases, 1);
        for (size_t i = 0; i < cases.size(); i++)
        {
            if (cases[i].id != want) continue;
            hunt::LayerData d;
            std::string err;
            hunt::prepare_case(cases[i], d, 1, err);
            int rm = (cfg.dtype == 1 || cfg.dtype == 2) ? 1 : cfg.dtype == 3 ? 2 : 0;
            std::vector<ncnn::Mat> ref, out;
            hunt::run_naive(specs[s].type, d, rm, ref, err);
            d.top_shapes_hint.clear();
            int ret = hunt::run_gpu(specs[s].type, d, cfg, dev, out, err);
            printf("ret=%d %s shape %s\n", ret, err.c_str(), hunt::mat_shape_str(out[0]).c_str());
            const ncnn::Mat& a = out[0];
            const ncnn::Mat& b = ref[0];
            const ncnn::Mat& x = d.inputs[0];
            int n = a.w * a.h * a.d, printed = 0, bad = 0;
            for (int q = 0; q < a.c; q++)
                for (int k = 0; k < n; k++)
                {
                    float va = a.channel(q)[k], vb = b.channel(q)[k];
                    if (!(fabs(va - vb) <= thr))
                    {
                        bad++;
                        if (printed++ < maxprint) printf("c=%d i=%d (row %d col %d) out=%g ref=%g in=%.6f\n", q, k, k / a.w, k % a.w, va, vb, x.channel(q)[k]);
                    }
                }
            printf("bad=%d of %d\n", bad, n * a.c);
            ncnn::Mat r64;
            if (norm_ref64(specs[s].type, d, r64))
            {
                std::vector<ncnn::Mat> ref32, cpu;
                std::string impl;
                hunt::run_naive(specs[s].type, d, 0, ref32, err);
                hunt::Config c32;
                hunt::parse_config("c32", c32);
                hunt::run_cpu(specs[s].type, d, c32, cpu, impl, err);
                printf("ERR64\tnaive=%.3g\tc32=%.3g\t%s=%.3g\n", max_err(ref32[0], r64), max_err(cpu[0], r64), argv[3], max_err(a, r64));
            }
        }
    }
    ncnn::destroy_gpu_instance();
    return 0;
}
