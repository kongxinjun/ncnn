// Sweep one Convolution3D layer over shapes on a vulkan device and compare with ncnn's naive layer.
//   conv3dsweep <device> <kernels> <strides> <dilations> <pads> <sizes> <cin list> <cout list> [bias list] [act list] [hint list] [cfgs]
//   e.g. conv3dsweep nvidia 1,3,1x3x3 1,2 1 1,-233 5,7x6x5 4,16 8,64 0,1 0,1 1 all
// device is an index or a case-insensitive substring of the device name.
// Lists are comma separated. A kernel / stride / dilation / size item is W, WxHxD or a-b (cubic range).
// A pad item is P (all six sides), -233 / -234 (SAME_UPPER / SAME_LOWER), or l.r.t.b.f.bh, optionally
// followed by @value (pad value). hint 1 gives the net the input shape (shape-specialized pipelines),
// 0 leaves it unknown. cfgs is "all" or a comma list of config names below.
// Configs: g32 / g16s / g16sa / g16sa-cm0, each with winograd on and off (the wino0 variant only runs where
// winograd222 applies: 3x3x3 s1 d1, cin >= 16, cout >= 16), plus g32-gemm0 / g16sa-gemm0 (sgemm off, direct
// shader). Each shape is also computed by an independent double-precision loop (truth; -233 / -234 follow
// TF / ONNX SAME on every axis, a negative total pad counts as 0). One line per case: errt = max abs error
// vs truth / max abs truth, err = the same vs ncnn's naive layer. A config FAILs when errt > 0.05 or
// non-finite; the "naive" line checks the naive layer itself and FAILs when errt > 1e-3.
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
#include <ctype.h>
#include <string>
#include <vector>

static uint32_t g_seed = 1;
static float frand()
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return (g_seed >> 8) / 16777216.f; // [0, 1)
}

static std::vector<std::string> split(const char* s, char sep)
{
    std::vector<std::string> v;
    std::string cur;
    for (const char* p = s; *p; p++)
    {
        if (*p == sep)
        {
            v.push_back(cur);
            cur.clear();
        }
        else
            cur += *p;
    }
    v.push_back(cur);
    return v;
}

struct Dim3
{
    int w, h, d;
};

// W | WxHxD | a-b (cubic range)
static std::vector<Dim3> parse_dims(const char* s)
{
    std::vector<Dim3> v;
    std::vector<std::string> items = split(s, ',');
    for (size_t i = 0; i < items.size(); i++)
    {
        const char* t = items[i].c_str();
        const char* dash = strchr(t + 1, '-');
        if (dash)
        {
            for (int x = atoi(t); x <= atoi(dash + 1); x++)
            {
                Dim3 d = {x, x, x};
                v.push_back(d);
            }
            continue;
        }
        std::vector<std::string> p = split(t, 'x');
        Dim3 d;
        d.w = atoi(p[0].c_str());
        d.h = p.size() == 3 ? atoi(p[1].c_str()) : d.w;
        d.d = p.size() == 3 ? atoi(p[2].c_str()) : d.w;
        v.push_back(d);
    }
    return v;
}

static std::vector<int> parse_ints(const char* s)
{
    std::vector<int> v;
    std::vector<std::string> items = split(s, ',');
    for (size_t i = 0; i < items.size(); i++)
    {
        const char* t = items[i].c_str();
        const char* dash = strchr(t + 1, '-');
        if (dash)
            for (int x = atoi(t); x <= atoi(dash + 1); x++) v.push_back(x);
        else
            v.push_back(atoi(t));
    }
    return v;
}

struct Pad
{
    int l, r, t, b, f, bh;
    float value;
    std::string name;
};

static std::vector<Pad> parse_pads(const char* s)
{
    std::vector<Pad> v;
    std::vector<std::string> items = split(s, ',');
    for (size_t i = 0; i < items.size(); i++)
    {
        Pad p;
        p.name = items[i];
        std::string body = items[i];
        p.value = 0.f;
        size_t at = body.find('@');
        if (at != std::string::npos)
        {
            p.value = (float)atof(body.c_str() + at + 1);
            body = body.substr(0, at);
        }
        std::vector<std::string> q = split(body.c_str(), '.');
        if (q.size() == 6)
        {
            p.l = atoi(q[0].c_str());
            p.r = atoi(q[1].c_str());
            p.t = atoi(q[2].c_str());
            p.b = atoi(q[3].c_str());
            p.f = atoi(q[4].c_str());
            p.bh = atoi(q[5].c_str());
        }
        else
            p.l = p.r = p.t = p.b = p.f = p.bh = atoi(body.c_str());
        v.push_back(p);
    }
    return v;
}

// output extent along one axis, <= 0 when the case is invalid
static int out_extent(int in, int k, int s, int dil, int pa, int pb)
{
    const int ext = dil * (k - 1) + 1;
    if (pa == -233 || pa == -234) return (in - 1) / s + 1;
    if (in + pa + pb < ext) return 0;
    return (in + pa + pb - ext) / s + 1;
}

struct Model
{
    std::string param;
    std::vector<unsigned char> bin;
    std::vector<float> weight, bias;
};

static Model make_model(const Dim3& sz, int cin, int cout, const Dim3& k, const Dim3& s, const Dim3& dl, const Pad& pad, int bias, int act, int hint)
{
    char input[128];
    if (hint)
        snprintf(input, sizeof(input), "Input in 0 1 in 0=%d 1=%d 11=%d 2=%d\n", sz.w, sz.h, sz.d, cin);
    else
        snprintf(input, sizeof(input), "Input in 0 1 in\n");
    const char* actp = act == 2 ? " -23310=1,0.1" : act == 3 ? " -23310=2,-0.5,0.5" : act == 6 ? " -23310=2,0.2,0.5" : "";
    const int maxk = k.w * k.h * k.d;
    char buf[1024];
    snprintf(buf, sizeof(buf), "7767517\n2 2\n%sConvolution3D conv 1 1 in out 0=%d 1=%d 11=%d 21=%d 2=%d 12=%d 22=%d 3=%d 13=%d 23=%d 4=%d 15=%d 14=%d 16=%d 24=%d 17=%d 18=%f 5=%d 6=%d 9=%d%s\n",
             input, cout, k.w, k.h, k.d, dl.w, dl.h, dl.d, s.w, s.h, s.d, pad.l, pad.r, pad.t, pad.b, pad.f, pad.bh, pad.value, bias, cout * cin * maxk, act, actp);
    Model m;
    m.param = buf;
    const float scale = 1.f / sqrtf((float)cin * maxk);
    std::vector<float> f;
    f.push_back(0.f); // flag 0 = raw fp32 weights
    for (int i = 0; i < cout * cin * maxk; i++) f.push_back((frand() * 2 - 1) * scale);
    m.weight.assign(f.begin() + 1, f.end());
    if (bias)
        for (int i = 0; i < cout; i++) f.push_back((frand() * 2 - 1) * 0.5f);
    m.bias.assign(f.begin() + 1 + m.weight.size(), f.end());
    m.bin.resize(f.size() * 4);
    memcpy(m.bin.data(), f.data(), m.bin.size());
    return m;
}

// independent reference in double: explicit pads as given; -233 / -234 follow TF / ONNX SAME_UPPER / SAME_LOWER
// on every axis, total = max(0, (out - 1) * stride + extent - in), the odd element at the end / at the beginning
static void same_pad(int in, int k, int s, int dil, int pa, int pb, int& head)
{
    if (pa != -233 && pa != -234)
    {
        head = pa;
        return;
    }
    const int out = (in - 1) / s + 1;
    const int total = std::max(0, (out - 1) * s + dil * (k - 1) + 1 - in);
    head = pa == -233 ? total / 2 : total - total / 2;
    (void)pb;
}

static double activate(double v, int act)
{
    if (act == 1) return v > 0 ? v : 0;
    if (act == 2) return v > 0 ? v : v * 0.1;
    if (act == 3) return v < -0.5 ? -0.5 : v > 0.5 ? 0.5 : v;
    if (act == 4) return 1.0 / (1.0 + exp(-v));
    if (act == 5) return v * tanh(log(exp(v) + 1.0));
    if (act == 6)
    {
        const double alpha = 0.2, beta = 0.5, lower = -beta / alpha, upper = (1.0 - beta) / alpha;
        return v < lower ? 0 : v > upper ? v : v * (v * alpha + beta);
    }
    return v;
}

static ncnn::Mat truth(const Model& m, const ncnn::Mat& in, int cout, const Dim3& k, const Dim3& s, const Dim3& dl, const Pad& pad, int act, int ow, int oh, int od)
{
    int hw, hh, hd;
    same_pad(in.w, k.w, s.w, dl.w, pad.l, pad.r, hw);
    same_pad(in.h, k.h, s.h, dl.h, pad.t, pad.b, hh);
    same_pad(in.d, k.d, s.d, dl.d, pad.f, pad.bh, hd);
    const int cin = in.c;
    ncnn::Mat out(ow, oh, od, cout);
    for (int q = 0; q < cout; q++)
    {
        float* po = out.channel(q);
        for (int z = 0; z < od; z++)
            for (int y = 0; y < oh; y++)
                for (int x = 0; x < ow; x++)
                {
                    double sum = m.bias.empty() ? 0.0 : m.bias[q];
                    for (int p = 0; p < cin; p++)
                    {
                        const ncnn::Mat ch = in.channel(p);
                        const float* wk = &m.weight[((size_t)q * cin + p) * k.w * k.h * k.d];
                        for (int kz = 0; kz < k.d; kz++)
                            for (int ky = 0; ky < k.h; ky++)
                                for (int kx = 0; kx < k.w; kx++)
                                {
                                    const int iz = z * s.d + kz * dl.d - hd;
                                    const int iy = y * s.h + ky * dl.h - hh;
                                    const int ix = x * s.w + kx * dl.w - hw;
                                    const double v = (iz < 0 || iz >= in.d || iy < 0 || iy >= in.h || ix < 0 || ix >= in.w) ? pad.value
                                                     : ((const float*)ch)[((size_t)iz * in.h + iy) * in.w + ix];
                                    sum += v * wk[(kz * k.h + ky) * k.w + kx];
                                }
                    }
                    po[(z * oh + y) * ow + x] = (float)activate(sum, act);
                }
    }
    return out;
}

static ncnn::Layer* naive_creator(void* userdata)
{
    return ncnn::create_layer_naive((int)(intptr_t)userdata);
}

struct Cfg
{
    const char* name;
    int fp32, fp16a, cm, wino, sgemm;
};

static int run(const Model& m, const ncnn::Mat& in, ncnn::Mat& out, int device, const Cfg* cfg)
{
    ncnn::Net net;
    net.opt.use_vulkan_compute = cfg != 0;
    if (cfg)
    {
        net.opt.use_fp16_packed = !cfg->fp32;
        net.opt.use_fp16_storage = !cfg->fp32;
        net.opt.use_fp16_arithmetic = cfg->fp16a;
        net.opt.use_bf16_storage = false;
        net.opt.use_bf16_packed = false;
        net.opt.use_cooperative_matrix = cfg->cm;
        net.opt.use_winograd_convolution = cfg->wino;
        net.opt.use_sgemm_convolution = cfg->sgemm;
        net.set_vulkan_device(device);
    }
    else
    {
        net.opt.use_packing_layout = false;
        net.opt.use_winograd_convolution = false;
        net.opt.use_sgemm_convolution = false;
        net.opt.use_fp16_storage = false;
        net.opt.use_fp16_packed = false;
        net.opt.use_fp16_arithmetic = false;
        net.opt.use_bf16_storage = false;
        net.register_custom_layer("Convolution3D", naive_creator, 0, (void*)(intptr_t)ncnn::layer_to_index("Convolution3D"));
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
    if (r.w != o.w || r.h != o.h || r.d != o.d || r.c != o.c) return 1e9f;
    float maxref = 0.f, merr = 0.f;
    for (int q = 0; q < r.c; q++)
    {
        const float* pr = r.channel(q);
        const float* po = o.channel(q);
        for (int i = 0; i < r.w * r.h * r.d; i++)
        {
            maxref = std::max(maxref, fabsf(pr[i]));
            if (!isfinite(po[i]))
            {
                nf++;
                continue;
            }
            merr = std::max(merr, fabsf(pr[i] - po[i]));
        }
    }
    return merr / std::max(maxref, 1e-6f);
}

static std::string dimstr(const Dim3& d)
{
    char b[64];
    snprintf(b, sizeof(b), "%dx%dx%d", d.w, d.h, d.d);
    return b;
}

int main(int argc, char** argv)
{
    if (argc < 9)
    {
        fprintf(stderr, "usage: conv3dsweep <device> <kernels> <strides> <dilations> <pads> <sizes> <cin list> <cout list> [bias list] [act list] [hint list] [cfgs]\n");
        return 1;
    }
    // device: an index, or a case-insensitive substring of the device name (e.g. nvidia)
    int device = -1;
    for (int i = 0; i < ncnn::get_gpu_count(); i++)
    {
        std::string name = ncnn::get_gpu_info(i).device_name();
        printf("DEVICE\t%d\t%s\n", i, name.c_str());
        std::string lower = name, want = argv[1];
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        std::transform(want.begin(), want.end(), want.begin(), ::tolower);
        if (device < 0 && !want.empty() && !isdigit((unsigned char)want[0]) && lower.find(want) != std::string::npos) device = i;
    }
    if (isdigit((unsigned char)argv[1][0])) device = atoi(argv[1]);
    const std::vector<Dim3> kernels = parse_dims(argv[2]);
    const std::vector<Dim3> strides = parse_dims(argv[3]);
    const std::vector<Dim3> dilations = parse_dims(argv[4]);
    const std::vector<Pad> pads = parse_pads(argv[5]);
    const std::vector<Dim3> sizes = parse_dims(argv[6]);
    const std::vector<int> cins = parse_ints(argv[7]);
    const std::vector<int> couts = parse_ints(argv[8]);
    const std::vector<int> biases = parse_ints(argc > 9 ? argv[9] : "1");
    const std::vector<int> acts = parse_ints(argc > 10 ? argv[10] : "0");
    const std::vector<int> hints = parse_ints(argc > 11 ? argv[11] : "1");
    const std::string cfgsel = argc > 12 ? argv[12] : "all";

    if (device < 0 || device >= ncnn::get_gpu_count())
    {
        fprintf(stderr, "no vulkan device %s\n", argv[1]);
        return 2;
    }
    {
        const ncnn::GpuInfo& info = ncnn::get_gpu_info(device);
        printf("GPU\t%d\t%s\tvendor=0x%04x\tcoopmat=%d\tfp16a=%d\tsubgroup=%u\n", device, info.device_name(), info.vendor_id(),
               info.support_cooperative_matrix(), info.support_fp16_arithmetic(), info.subgroup_size());
    }

    const Cfg all[] = {
        {"g32", 1, 0, 0, 1, 1},
        {"g32-wino0", 1, 0, 0, 0, 1},
        {"g16s", 0, 0, 1, 1, 1},
        {"g16s-wino0", 0, 0, 1, 0, 1},
        {"g16sa", 0, 1, 1, 1, 1},
        {"g16sa-wino0", 0, 1, 1, 0, 1},
        {"g16sa-cm0", 0, 1, 0, 1, 1},
        {"g16sa-cm0-wino0", 0, 1, 0, 0, 1},
        {"g32-gemm0", 1, 0, 0, 0, 0},
        {"g16sa-gemm0", 0, 1, 0, 0, 0},
    };
    std::vector<const Cfg*> cfgs;
    const std::vector<std::string> sel = split(cfgsel.c_str(), ',');
    for (size_t c = 0; c < sizeof(all) / sizeof(all[0]); c++)
        if (cfgsel == "all" || std::find(sel.begin(), sel.end(), all[c].name) != sel.end()) cfgs.push_back(&all[c]);

    int fails = 0, cases = 0, skipped = 0;
    for (size_t ki = 0; ki < kernels.size(); ki++)
        for (size_t sti = 0; sti < strides.size(); sti++)
            for (size_t di = 0; di < dilations.size(); di++)
                for (size_t pi = 0; pi < pads.size(); pi++)
                    for (size_t si = 0; si < sizes.size(); si++)
                        for (size_t ci = 0; ci < cins.size(); ci++)
                            for (size_t oi = 0; oi < couts.size(); oi++)
                                for (size_t bi = 0; bi < biases.size(); bi++)
                                    for (size_t ai = 0; ai < acts.size(); ai++)
                                        for (size_t hi = 0; hi < hints.size(); hi++)
                                        {
                                            const Dim3 &k = kernels[ki], &s = strides[sti], &dl = dilations[di], &sz = sizes[si];
                                            const Pad& pad = pads[pi];
                                            const int cin = cins[ci], cout = couts[oi], bias = biases[bi], act = acts[ai], hint = hints[hi];
                                            const int ow = out_extent(sz.w, k.w, s.w, dl.w, pad.l, pad.r);
                                            const int oh = out_extent(sz.h, k.h, s.h, dl.h, pad.t, pad.b);
                                            const int od = out_extent(sz.d, k.d, s.d, dl.d, pad.f, pad.bh);
                                            if (ow < 1 || oh < 1 || od < 1)
                                            {
                                                skipped++;
                                                continue;
                                            }
                                            const bool wino_applies = k.w == 3 && k.h == 3 && k.d == 3 && s.w == 1 && s.h == 1 && s.d == 1
                                                                      && dl.w == 1 && dl.h == 1 && dl.d == 1 && cin >= 16 && cout >= 16;

                                            g_seed = 1234567u + (sz.w * 31 + sz.h * 37 + sz.d * 41) * 7919u + cin * 104729u + cout * 1299709u + (k.w + k.h * 5 + k.d * 25) * 15485863u;
                                            Model m = make_model(sz, cin, cout, k, s, dl, pad, bias, act, hint);
                                            ncnn::Mat in(sz.w, sz.h, sz.d, cin);
                                            for (int q = 0; q < cin; q++)
                                            {
                                                float* p = in.channel(q);
                                                for (int i = 0; i < sz.w * sz.h * sz.d; i++) p[i] = frand() * 2 - 1;
                                            }
                                            ncnn::Mat ref;
                                            if (run(m, in, ref, device, 0))
                                            {
                                                fprintf(stderr, "ref failed\n");
                                                return 3;
                                            }
                                            char tag[256];
                                            snprintf(tag, sizeof(tag), "k%s_s%s_d%s_p%s\t%s\tcin=%d\tcout=%d\tb%da%dh%d", dimstr(k).c_str(), dimstr(s).c_str(), dimstr(dl).c_str(),
                                                     pad.name.c_str(), dimstr(sz).c_str(), cin, cout, bias, act, hint);
                                            // the naive layer itself against the double reference
                                            const ncnn::Mat tru = truth(m, in, cout, k, s, dl, pad, act, ow, oh, od);
                                            {
                                                int nf = 0;
                                                const float err = diff(tru, ref, nf);
                                                const bool fail = nf || !(err <= 1e-3f);
                                                cases++;
                                                fails += fail;
                                                printf("%s\t%s\tnaive\terrt=%.3g\tnf=%d\tout=%dx%dx%dx%d\n", fail ? "FAIL" : "ok", tag, err, nf, ref.w, ref.h, ref.d, ref.c);
                                            }
                                            for (size_t c = 0; c < cfgs.size(); c++)
                                            {
                                                if (!cfgs[c]->wino && cfgs[c]->sgemm && !wino_applies) continue; // same as the wino1 config
                                                ncnn::Mat out;
                                                const int ret = run(m, in, out, device, cfgs[c]);
                                                int nf = 0;
                                                const float err = ret ? 1e9f : diff(ref, out, nf);
                                                const float errt = ret ? 1e9f : diff(tru, out, nf);
                                                const bool fail = ret || nf || !(errt <= 0.05f);
                                                cases++;
                                                fails += fail;
                                                printf("%s\t%s\t%s\terrt=%.3g\terr=%.3g\tnf=%d\tret=%d\tout=%dx%dx%dx%d\n", fail ? "FAIL" : "ok", tag, cfgs[c]->name, errt, err, nf, ret,
                                                       out.w, out.h, out.d, out.c);
                                            }
                                            fflush(stdout);
                                        }
    printf("SUMMARY\tcases=%d\tfail=%d\tskipped_shapes=%d\n", cases, fails, skipped);
    ncnn::destroy_gpu_instance();
    return 0;
}
