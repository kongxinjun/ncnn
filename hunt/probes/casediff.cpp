// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// casediff: elementwise diff of one spec case under one gpu config against the naive layer (inputs
// and weights rounded like layersweep does), printing the first differing positions with the
// input value there; for pinning down a layersweep FAIL.
//   casediff <spec> <case id> <gpu cfg> [max lines] [abs threshold]
#include "hunt.h"
#include "gpu.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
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
        }
    }
    ncnn::destroy_gpu_instance();
    return 0;
}
