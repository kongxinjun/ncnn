// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// netdiff: model-level per-blob differential (Round 11, item D). Runs a whole model on the cpu in
// fp32 (reference, lightmode off so every blob is kept) and under each vulkan / cpu config,
// extracts every blob and compares it with the reference. Prints, per config, the first blob in
// production order whose error jumps past the tolerance (the candidate layer) and the worst ones.
//
// usage: netdiff [--cfg g32,g16s,g16sa,gbf16,c16sa,...] [--gpu-device nvidia|any|N]
//                [--poison P] [--tol-scale X] [--repeat N] model.param[:model.bin] ...
//   no .bin: seeded random weights (see vklife); input shapes from the Input layers
//   config names as in vklife (g* = vulkan, c* = cpu): g32 g16s g16sa gbf16 c32 c16s c16sa cbf16,
//   suffixes -light0 -cm0 -p0 -sg0 -shm0 -tN
//   --repeat N runs every config N times in fresh Nets and also reports bit differences between
//   the repeats (nondeterminism)
// output: BLOB <cfg> <model> <idx> <layer type> <blob> nerr= maxabs= nonfin= ; FIRST / WORST / DET lines

#include "hunt.h"
#include "poison.h"

#include "datareader.h"
#include "gpu.h"
#include "net.h"
#include "layer/input.h"

#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

class RandomReader : public ncnn::DataReader
{
public:
    RandomReader(unsigned int seed)
        : s(seed * 2654435761u + 1)
    {
    }
    virtual size_t read(void* buf, size_t size) const
    {
        if (size == 4)
        {
            memset(buf, 0, 4);
            return 4;
        }
        float* p = (float*)buf;
        for (size_t i = 0; i < size / 4; i++)
        {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            p[i] = ((s >> 8) / 16777216.f - 0.5f) * 0.1f;
        }
        return size;
    }
    mutable unsigned int s;
};

static int g_device = -1;

static bool setup(ncnn::Net& net, const std::string& cfg)
{
    std::vector<std::string> t = hunt::split(cfg, '-');
    const std::string& base = t[0];
    const bool gpu = base[0] == 'g';
    net.opt.use_vulkan_compute = gpu;
    if (gpu) net.set_vulkan_device(g_device);
    net.opt.num_threads = 1;
    net.opt.lightmode = false;
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = net.opt.use_bf16_storage = false;
    if (base == "g16s" || base == "g16sa" || base == "c16s" || base == "c16sa") net.opt.use_fp16_packed = net.opt.use_fp16_storage = true;
    if (base == "g16sa" || base == "c16sa") net.opt.use_fp16_arithmetic = true;
    if (base == "gbf16" || base == "cbf16") net.opt.use_bf16_packed = net.opt.use_bf16_storage = true;
    if (base == "gbf16p") net.opt.use_bf16_packed = true;
    if (base == "g16p") net.opt.use_fp16_packed = true;
    for (size_t i = 1; i < t.size(); i++)
    {
        if (t[i] == "light1") net.opt.lightmode = true;
        if (t[i] == "cm0") net.opt.use_cooperative_matrix = false;
        if (t[i] == "p0") net.opt.use_packing_layout = false;
        if (t[i] == "sg0") net.opt.use_subgroup_ops = false;
        if (t[i] == "shm0") net.opt.use_shader_local_memory = false;
        if (t[i][0] == 't') net.opt.num_threads = atoi(t[i].c_str() + 1);
    }
    return gpu;
}

struct Model
{
    std::string param, bin;
    std::vector<std::string> in_names;
    std::vector<ncnn::Mat> inputs;
    std::vector<std::string> blob_names, blob_layer;
};

static bool prepare(const std::string& spec, Model& m)
{
    // model.param:model.bin; split after ".param", windows paths have drive colons
    const size_t colon = spec.find(".param:") == std::string::npos ? std::string::npos : spec.find(".param:") + 6;
    if (colon != std::string::npos)
    {
        m.param = spec.substr(0, colon);
        m.bin = spec.substr(colon + 1);
    }
    else
        m.param = spec;
    ncnn::Net net;
    if (net.load_param(m.param.c_str()) != 0) return false;
    for (size_t i = 0; i < net.input_names().size(); i++) m.in_names.push_back(net.input_names()[i]);
    for (size_t i = 0; i < net.blobs().size(); i++)
    {
        const ncnn::Blob& b = net.blobs()[i];
        bool is_input = false;
        for (size_t k = 0; k < m.in_names.size(); k++) is_input = is_input || m.in_names[k] == b.name;
        if (is_input) continue;
        m.blob_names.push_back(b.name);
        m.blob_layer.push_back(b.producer >= 0 ? net.layers()[b.producer]->type : "?");
    }
    unsigned int s = 12345;
    for (size_t i = 0; i < m.in_names.size(); i++)
    {
        int w = 224, h = 224, c = 3;
        for (size_t l = 0; l < net.layers().size(); l++)
        {
            const ncnn::Layer* layer = net.layers()[l];
            if (layer->type != "Input" || layer->tops.empty()) continue;
            if (net.blobs()[layer->tops[0]].name != m.in_names[i]) continue;
            const ncnn::Input* in = (const ncnn::Input*)layer;
            if (in->w > 0) w = in->w;
            if (in->h > 0) h = in->h;
            if (in->c > 0) c = in->c;
        }
        ncnn::Mat a(w, h, c);
        float* p = a;
        for (size_t k = 0; k < a.total(); k++)
        {
            s = s * 1664525u + 1013904223u;
            p[k] = (s >> 8) / 16777216.f * 2.f - 1.f;
        }
        m.inputs.push_back(a);
    }
    return true;
}

static int run(const Model& m, const std::string& cfg, std::vector<ncnn::Mat>& blobs)
{
    ncnn::Net net;
    setup(net, cfg);
    if (net.load_param(m.param.c_str()) != 0) return -1;
    if (m.bin.empty())
    {
        RandomReader rr(1);
        if (net.load_model(rr) != 0) return -1;
    }
    else if (net.load_model(m.bin.c_str()) != 0)
        return -1;
    blobs.assign(m.blob_names.size(), ncnn::Mat());
    ncnn::Extractor ex = net.create_extractor();
    for (size_t i = 0; i < m.in_names.size(); i++) ex.input(m.in_names[i].c_str(), m.inputs[i]);
    // extract the graph outputs first so the forward order is the model's, then every blob
    for (size_t i = 0; i < net.output_names().size(); i++)
    {
        ncnn::Mat o;
        ex.extract(net.output_names()[i], o);
    }
    for (size_t i = 0; i < m.blob_names.size(); i++)
    {
        ncnn::Mat o;
        if (ex.extract(m.blob_names[i].c_str(), o) != 0 || o.empty()) continue;
        ncnn::Option opt;
        opt.num_threads = 1;
        if (o.elempack != 1)
        {
            ncnn::Mat u;
            ncnn::convert_packing(o, u, 1, opt);
            o = u;
        }
        if (o.elembits() == 16)
        {
            ncnn::Mat f;
            if (net.opt.use_bf16_storage || net.opt.use_bf16_packed) ncnn::cast_bfloat16_to_float32(o, f, opt);
            else ncnn::cast_float16_to_float32(o, f, opt);
            o = f;
        }
        blobs[i] = o.clone();
    }
    return 0;
}

static double tol_of(const std::string& cfg)
{
    const std::string base = hunt::split(cfg, '-')[0];
    if (base == "g32" || base == "c32") return 1e-3;
    if (base == "g16s" || base == "c16s") return 1e-2;
    return 5e-2; // fp16 arithmetic, bf16
}

int main(int argc, char** argv)
{
    std::string cfgs_s = "g32,g16s,g16sa,gbf16";
    std::string want = "nvidia";
    int poison = 0, repeat = 1;
    double tol_scale = 1;
    std::vector<std::string> specs;
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "--cfg" && i + 1 < argc) cfgs_s = argv[++i];
        else if (a == "--gpu-device" && i + 1 < argc) want = argv[++i];
        else if (a == "--poison" && i + 1 < argc) poison = hunt::poison_from_name(argv[++i]);
        else if (a == "--tol-scale" && i + 1 < argc) tol_scale = atof(argv[++i]);
        else if (a == "--repeat" && i + 1 < argc) repeat = atoi(argv[++i]);
        else
            specs.push_back(a);
    }
    std::string desc;
    g_device = hunt::pick_gpu(want, desc);
    printf("GPU\t%s\n", desc.c_str());
    if (poison > 0)
    {
        hunt::set_poison(poison);
        printf("POISON\t%s\tfastmalloc_hook=%d\n", hunt::poison_name(poison), hunt::poison_hook_available() ? 1 : 0);
    }
    std::vector<std::string> cfgs = hunt::split(cfgs_s, ',');
    int nfail = 0;
    for (size_t mi = 0; mi < specs.size(); mi++)
    {
        Model m;
        if (!prepare(specs[mi], m))
        {
            printf("ERR\t%s\tload\n", specs[mi].c_str());
            continue;
        }
        std::vector<ncnn::Mat> ref;
        if (run(m, "c32", ref) != 0)
        {
            printf("ERR\t%s\treference run failed\n", specs[mi].c_str());
            continue;
        }
        for (size_t ci = 0; ci < cfgs.size(); ci++)
        {
            const std::string& cfg = cfgs[ci];
            if (cfg[0] == 'g' && g_device < 0) continue;
            std::vector<std::vector<ncnn::Mat> > outs(repeat);
            bool ok = true;
            for (int r = 0; r < repeat && ok; r++) ok = run(m, cfg, outs[r]) == 0;
            if (!ok)
            {
                printf("FAIL\t%s\t%s\trun failed\n", cfg.c_str(), m.param.c_str());
                nfail++;
                continue;
            }
            const double tol = tol_of(cfg) * tol_scale;
            int first = -1;
            std::vector<std::pair<double, int> > worst;
            for (size_t b = 0; b < m.blob_names.size(); b++)
            {
                const ncnn::Mat& x = outs[0][b];
                const ncnn::Mat& y = ref[b];
                if (x.empty() || y.empty()) continue;
                std::vector<ncnn::Mat> vx(1, x), vy(1, y);
                hunt::Stats st = hunt::compare(vx, vy, 0, 1e-3);
                const double e = st.shape_ok ? (st.nonfinite ? 1e30 : st.nerr) : 1e31;
                worst.push_back(std::make_pair(e, (int)b));
                if (e > tol && first < 0) first = (int)b;
                printf("BLOB\t%s\t%s\t%d\t%s\t%s\tnerr=%.3g\tmaxabs=%.3g\tnonfin=%ld%s\n", cfg.c_str(), m.param.c_str(), (int)b, m.blob_layer[b].c_str(), m.blob_names[b].c_str(), st.nerr, st.max_abs,
                       st.nonfinite, st.shape_ok ? "" : ("\tshape " + st.shape_msg).c_str());
            }
            std::sort(worst.rbegin(), worst.rend());
            if (first >= 0)
            {
                printf("FIRST\t%s\t%s\t%s\t%s\terr=%.3g\ttol=%.3g\n", cfg.c_str(), m.param.c_str(), m.blob_layer[first].c_str(), m.blob_names[first].c_str(), worst.empty() ? 0 : worst[0].first, tol);
                nfail++;
            }
            else
                printf("OK\t%s\t%s\tworst=%.3g\n", cfg.c_str(), m.param.c_str(), worst.empty() ? 0 : worst[0].first);
            for (size_t k = 0; k < worst.size() && k < 3; k++)
                printf("WORST\t%s\t%s\t%s\t%s\t%.3g\n", cfg.c_str(), m.param.c_str(), m.blob_layer[worst[k].second].c_str(), m.blob_names[worst[k].second].c_str(), worst[k].first);
            // determinism between repeats
            for (int r = 1; r < repeat; r++)
                for (size_t b = 0; b < m.blob_names.size(); b++)
                {
                    const ncnn::Mat& x = outs[0][b];
                    const ncnn::Mat& y = outs[r][b];
                    if (x.empty() || y.empty() || x.total() != y.total()) continue;
                    bool same = true;
                    for (int q = 0; q < x.c && same; q++) same = memcmp(x.channel(q).data, y.channel(q).data, (size_t)x.w * x.h * x.d * x.elemsize) == 0;
                    if (!same)
                    {
                        printf("DET\t%s\t%s\trepeat %d differs first at %s %s\n", cfg.c_str(), m.param.c_str(), r, m.blob_layer[b].c_str(), m.blob_names[b].c_str());
                        nfail++;
                        break;
                    }
                }
            fflush(stdout);
        }
    }
    printf("DONE\tfail=%d\n", nfail);
    fflush(stdout);
    ncnn::destroy_gpu_instance();
    return 0;
}
