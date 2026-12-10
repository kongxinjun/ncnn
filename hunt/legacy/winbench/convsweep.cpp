// Sweep one Convolution layer over shapes on a vulkan device and compare with ncnn's naive layer.
//   convsweep <device> <ksize> <stride> <sizes a-b> <cin list> <cout list> [relu-input 0|1] [activation 0|1]
//   e.g. convsweep 1 3 1 4-40 16,64 16,64,256 1
// Configs: g16sa / g16sa-cm0 / g16s, each with winograd on and off. Prints one line per case
// with err = max abs error / max abs reference, and FAIL when err > 0.05 or non-finite.
#define _CRT_SECURE_NO_WARNINGS
#include "gpu.h"
#include "layer.h"
#include "net.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

static uint32_t g_seed = 1;
static float frand()
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return (g_seed >> 8) / 16777216.f; // [0, 1)
}

static std::vector<int> parse_list(const char* s)
{
    std::vector<int> v;
    const char* dash = strchr(s, '-');
    if (dash && !strchr(s, ','))
    {
        for (int i = atoi(s); i <= atoi(dash + 1); i++) v.push_back(i);
        return v;
    }
    for (const char* p = s; *p; p = strchr(p, ',') ? strchr(p, ',') + 1 : p + strlen(p))
        v.push_back(atoi(p));
    return v;
}

struct Model
{
    std::string param;
    std::vector<unsigned char> bin;
};

static Model make_model(int w, int h, int cin, int cout, int k, int s, int act)
{
    char buf[512];
    snprintf(buf, sizeof(buf), "7767517\n2 2\nInput in 0 1 in 0=%d 1=%d 2=%d\nConvolution conv 1 1 in out 0=%d 1=%d 3=%d 4=%d 5=1 6=%d 9=%d\n",
             w, h, cin, cout, k, s, k / 2, cout * cin * k * k, act);
    Model m;
    m.param = buf;
    const float scale = 1.f / sqrtf((float)cin * k * k);
    std::vector<float> f;
    f.push_back(0.f); // flag 0 = raw fp32 weights
    for (int i = 0; i < cout * cin * k * k; i++) f.push_back((frand() * 2 - 1) * scale);
    for (int i = 0; i < cout; i++) f.push_back((frand() * 2 - 1) * 0.1f);
    m.bin.resize(f.size() * 4);
    memcpy(m.bin.data(), f.data(), m.bin.size());
    return m;
}

static ncnn::Layer* naive_creator(void* userdata)
{
    return ncnn::create_layer_naive((int)(intptr_t)userdata);
}

static int run(const Model& m, const ncnn::Mat& in, ncnn::Mat& out, int device, int gpu, int fp16a, int fp16s, int cm, int wino)
{
    ncnn::Net net;
    net.opt.use_vulkan_compute = gpu;
    net.opt.use_fp16_packed = fp16s;
    net.opt.use_fp16_storage = fp16s;
    net.opt.use_fp16_arithmetic = fp16a;
    net.opt.use_cooperative_matrix = cm;
    net.opt.use_winograd_convolution = wino;
    net.opt.use_sgemm_convolution = gpu ? true : false;
    if (gpu)
        net.set_vulkan_device(device);
    else
    {
        net.opt.use_packing_layout = false;
        net.opt.use_winograd_convolution = false;
        net.opt.use_sgemm_convolution = false;
        net.register_custom_layer("Convolution", naive_creator, 0, (void*)(intptr_t)ncnn::layer_to_index("Convolution"));
    }
    if (net.load_param_mem(m.param.c_str())) return -1;
    const unsigned char* mem = m.bin.data();
    if (net.load_model(mem) <= 0) return -2;
    ncnn::Extractor ex = net.create_extractor();
    ex.input("in", in);
    return ex.extract("out", out);
}

static float diff(const ncnn::Mat& r, const ncnn::Mat& o, int& nf)
{
    nf = 0;
    if (r.w != o.w || r.h != o.h || r.c != o.c) return 1e9f;
    float maxref = 0.f, merr = 0.f;
    for (int q = 0; q < r.c; q++)
    {
        const float* pr = r.channel(q);
        const float* po = o.channel(q);
        for (int i = 0; i < r.w * r.h; i++)
        {
            maxref = std::max(maxref, fabsf(pr[i]));
            if (!isfinite(po[i])) { nf++; continue; }
            merr = std::max(merr, fabsf(pr[i] - po[i]));
        }
    }
    return merr / std::max(maxref, 1e-6f);
}

int main(int argc, char** argv)
{
    if (argc < 7)
    {
        fprintf(stderr, "usage: convsweep <device> <ksize> <stride> <sizes a-b|a,b> <cin list> <cout list> [relu-input]\n");
        return 1;
    }
    const int device = atoi(argv[1]);
    const int k = atoi(argv[2]);
    const int s = atoi(argv[3]);
    const std::vector<int> sizes = parse_list(argv[4]);
    const std::vector<int> cins = parse_list(argv[5]);
    const std::vector<int> couts = parse_list(argv[6]);
    const int relu_input = argc > 7 ? atoi(argv[7]) : 1;
    const int act = argc > 8 ? atoi(argv[8]) : 0;

    if (device >= ncnn::get_gpu_count()) { fprintf(stderr, "no vulkan device %d\n", device); return 2; }
    printf("GPU\t%d\t%s\n", device, ncnn::get_gpu_info(device).device_name());

    struct Cfg { const char* name; int fp16a, fp16s, cm, wino; };
    const Cfg cfgs[] = {
        {"g16sa", 1, 1, 1, 1}, {"g16sa-cm0", 1, 1, 0, 1}, {"g16s", 0, 1, 1, 1},
        {"g16sa-wino0", 1, 1, 1, 0}, {"g16sa-cm0-wino0", 1, 1, 0, 0}, {"g16s-wino0", 0, 1, 1, 0},
    };
    int fails = 0, cases = 0;
    for (size_t si = 0; si < sizes.size(); si++)
        for (size_t ci = 0; ci < cins.size(); ci++)
            for (size_t oi = 0; oi < couts.size(); oi++)
            {
                const int sz = sizes[si], cin = cins[ci], cout = couts[oi];
                g_seed = 1234567u + sz * 7919u + cin * 104729u + cout * 1299709u;
                Model m = make_model(sz, sz, cin, cout, k, s, act);
                ncnn::Mat in(sz, sz, cin);
                for (int q = 0; q < cin; q++)
                {
                    float* p = in.channel(q);
                    for (int i = 0; i < sz * sz; i++)
                    {
                        const float v = relu_input ? std::max(frand() * 4 - 2, 0.f) : frand() * 2 - 1;
                        p[i] = v;
                    }
                }
                ncnn::Mat ref;
                if (run(m, in, ref, device, 0, 0, 0, 0, 0)) { fprintf(stderr, "ref failed\n"); return 3; }
                for (size_t c = 0; c < sizeof(cfgs) / sizeof(cfgs[0]); c++)
                {
                    ncnn::Mat out;
                    const int ret = run(m, in, out, device, 1, cfgs[c].fp16a, cfgs[c].fp16s, cfgs[c].cm, cfgs[c].wino);
                    int nf = 0;
                    const float err = ret ? 1e9f : diff(ref, out, nf);
                    const bool fail = ret || nf || err > 0.05f;
                    cases++;
                    fails += fail;
                    printf("%s\tk%ds%da%d\t%dx%d\tcin=%d\tcout=%d\t%s\terr=%.3g\tnf=%d\n", fail ? "FAIL" : "ok", k, s, act, sz, sz, cin, cout, cfgs[c].name, err, nf);
                }
                fflush(stdout);
            }
    printf("SUMMARY\tcases=%d\tfail=%d\n", cases, fails);
    ncnn::destroy_gpu_instance();
    return 0;
}
