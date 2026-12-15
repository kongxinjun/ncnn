// One RotaryEmbed layer on a vulkan device vs ncnn's naive layer, over input ranks and shapes.
//   ropesweep <device> [seqlens] [heads] [dims]
//   e.g. ropesweep nvidia 1,2,3,4,5,8,300 0,1,4 64,128
// device: index or case-insensitive name substring ("nvidia" also matches vendor 0x10de); an AMD
// device is never used. heads 0 = a 2D input (embed_dim x seqlen, e.g. the shared k_pe of an MLA
// decoder), otherwise 3D (embed_dim x seqlen x heads). Every shape runs interleaved 0/1, half-width
// and full-width cos/sin, configs g32 / g16s / g16sa. FAIL when err (max abs error / max abs ref) > 1e-2.
#define _CRT_SECURE_NO_WARNINGS
#include "gpu.h"
#include "layer.h"
#include "net.h"

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

static uint32_t g_seed = 7;
static void fill(ncnn::Mat& m)
{
    float* p = m;
    for (size_t i = 0; i < m.total(); i++)
    {
        g_seed = g_seed * 1664525u + 1013904223u;
        p[i] = (g_seed >> 8) / 8388608.f - 1.f;
    }
}

static std::vector<int> ints(const char* s)
{
    std::vector<int> v;
    for (const char* p = s; *p;)
    {
        v.push_back(atoi(p));
        while (*p && *p != ',') p++;
        if (*p) p++;
    }
    return v;
}

static int run(const char* cfg, int interleaved, const ncnn::Mat& in, const ncnn::Mat& cosm, const ncnn::Mat& sinm, int gpu_device, ncnn::Mat& out)
{
    char param[512];
    snprintf(param, sizeof(param), "7767517\n4 4\nInput in0 0 1 in0\nInput in1 0 1 in1\nInput in2 0 1 in2\nRotaryEmbed rope 3 1 in0 in1 in2 out0 0=%d\n", interleaved);
    ncnn::Net net;
    const bool naive = strcmp(cfg, "naive") == 0;
    net.opt.use_vulkan_compute = !naive;
    net.opt.use_packing_layout = !naive;
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = strcmp(cfg, "g16s") == 0 || strcmp(cfg, "g16sa") == 0;
    net.opt.use_fp16_arithmetic = strcmp(cfg, "g16sa") == 0;
    net.opt.use_bf16_packed = net.opt.use_bf16_storage = false;
    if (naive)
        net.register_custom_layer("RotaryEmbed", [](void*) -> ncnn::Layer* { return ncnn::create_layer_naive("RotaryEmbed"); });
    else
        net.set_vulkan_device(gpu_device);
    if (net.load_param_mem(param)) return -1;
    net.load_model((const unsigned char*)"");
    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);
    ex.input("in1", cosm);
    ex.input("in2", sinm);
    return ex.extract("out0", out);
}

int main(int argc, char** argv)
{
    const std::string want = argc > 1 ? argv[1] : "nvidia";
    std::vector<int> seqlens = ints(argc > 2 ? argv[2] : "1,2,3,4,5,8,300");
    std::vector<int> heads = ints(argc > 3 ? argv[3] : "0,1,4");
    std::vector<int> dims = ints(argc > 4 ? argv[4] : "64");

    int dev = -1;
    for (int i = 0; i < ncnn::get_gpu_count(); i++)
    {
        const ncnn::GpuInfo& gi = ncnn::get_gpu_info(i);
        std::string name = gi.device_name();
        for (size_t k = 0; k < name.size(); k++) name[k] = (char)tolower(name[k]);
        const bool match = isdigit((unsigned char)want[0]) ? atoi(want.c_str()) == i : (want == "nvidia" && gi.vendor_id() == 0x10de) || name.find(want) != std::string::npos;
        const bool pick = match && gi.vendor_id() != 0x1002 && dev < 0;
        printf("GPU\t%d\t%s\tvendor=0x%04x\t%s\n", i, gi.device_name(), gi.vendor_id(), pick ? "<- selected" : "");
        if (pick) dev = i;
    }
    if (dev < 0)
    {
        printf("FAIL\tdevice\tno vulkan device matching %s\n", want.c_str());
        return 1;
    }

    const char* cfgs[] = {"g32", "g16s", "g16sa"};
    int nfail = 0, n = 0;
    for (size_t di = 0; di < dims.size(); di++)
        for (size_t hi = 0; hi < heads.size(); hi++)
            for (size_t si = 0; si < seqlens.size(); si++)
                for (int il = 0; il < 2; il++)
                    for (int full = 0; full < 2; full++)
                    {
                        const int d = dims[di], h = seqlens[si], c = heads[hi];
                        ncnn::Mat in = c == 0 ? ncnn::Mat(d, h) : ncnn::Mat(d, h, c);
                        fill(in);
                        const int cw = full && !il ? d : d / 2;
                        if (full && il) continue; // full-width cos only means something for the split-half form
                        ncnn::Mat cosm(cw, h), sinm(cw, h);
                        fill(cosm);
                        fill(sinm);
                        ncnn::Mat ref;
                        if (run("naive", il, in, cosm, sinm, dev, ref)) return 1;
                        for (int ci = 0; ci < 3; ci++)
                        {
                            ncnn::Mat out;
                            int ret = run(cfgs[ci], il, in, cosm, sinm, dev, out);
                            float maxref = 0.f, merr = 0.f;
                            bool shape = ret == 0 && out.w == ref.w && out.h == ref.h && out.c == ref.c && out.dims == ref.dims;
                            for (size_t i = 0; shape && i < ref.total(); i++)
                            {
                                const float* pr = ref;
                                const float* po = out;
                                maxref = std::max(maxref, fabsf(pr[i]));
                                merr = std::max(merr, isfinite(po[i]) ? fabsf(pr[i] - po[i]) : 1e9f);
                            }
                            const float err = shape ? merr / std::max(maxref, 1e-6f) : 1e9f;
                            const bool ok = err <= 1e-2f;
                            n++;
                            if (!ok) nfail++;
                            printf("%s\trope\t%dd\tw%d\th%d\tc%d\til%d\tcos%s\t%s\terr=%.3g\tret=%d\n", ok ? "ok" : "FAIL", c == 0 ? 2 : 3, d, h, c == 0 ? 1 : c, il, full ? "full" : "half", cfgs[ci], err, ret);
                        }
                    }
    printf("SUMMARY\tcases=%d\tfail=%d\n", n, nfail);
    ncnn::destroy_gpu_instance();
    return nfail ? 3 : 0;
}
