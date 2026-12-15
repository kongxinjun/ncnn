// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// vkprof: per-layer vulkan time of whole models for the roofline analysis (Round 12). Needs ncnn
// built with NCNN_BENCHMARK=ON: Net then writes a timestamp before and after every vulkan layer
// and logs the gpu time of each layer at the end of an extract; vkprof captures that log, takes
// the median per layer over --reps extracts and joins it with the layer's input / output shapes
// from a cpu fp32 run (lightmode off, every blob kept).
//
// usage: vkprof [--cfg g32,g16s,g16sa,gbf16,...] [--gpu-device nvidia|any|N] [--reps N] [--warmup N]
//               model.param[:model.bin] ...
//   no .bin: seeded random weights; input shapes from the Input layers (224x224x3 when unset),
//   or --shape name=w,h,c (repeatable)
//   configs as in netdiff (-cm0 -p0 -sg0 -shm0 -light0), lightmode on by default like an app
//   --llm hidden,rope_half,P: the model is a benchmark/models/llm decoder (inputs in0..in3 and a
//   kv_cache Input, like benchncnn_llm): stage "prefill" runs P tokens without cache, stage "decode"
//   one token on the cpu fp32 kv cache of that prefill; each stage is reported as <param>@<stage>;
//   --llm auto,P takes hidden and rope_half from the benchncnn_llm table by file name
// output: LAYER <model> <idx> <type> <name> in=<shapes> out=<shapes>
//         LTIME <cfg> <model> <idx> <type> <name> us=<median> min=<min> n=<count>
//         NET <cfg> <model> wall_ms=<median extract> gpu_ms=<sum of layer medians> cpu_layers_ms=<...>
// tools/roof.py turns these into the roofline table.

#include "hunt.h"

#include "benchmark.h"
#include "datareader.h"
#include "gpu.h"
#include "net.h"
#include "layer/input.h"

#include <algorithm>
#include <fcntl.h>
#include <map>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <io.h>
#define dup _dup
#define dup2 _dup2
#define fileno _fileno
#else
#include <unistd.h>
#endif

#if !NCNN_BENCHMARK
#error vkprof needs ncnn built with -DNCNN_BENCHMARK=ON
#endif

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
static std::map<std::string, std::vector<int> > g_shapes;

static bool setup(ncnn::Net& net, const std::string& cfg)
{
    std::vector<std::string> t = hunt::split(cfg, '-');
    const std::string& base = t[0];
    const bool gpu = base[0] == 'g';
    net.opt.use_vulkan_compute = gpu;
    if (gpu) net.set_vulkan_device(g_device);
    net.opt.num_threads = 1;
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = net.opt.use_bf16_storage = false;
    if (base == "g16s" || base == "g16sa" || base == "c16s" || base == "c16sa") net.opt.use_fp16_packed = net.opt.use_fp16_storage = true;
    if (base == "g16sa" || base == "c16sa") net.opt.use_fp16_arithmetic = true;
    if (base == "gbf16" || base == "cbf16") net.opt.use_bf16_packed = net.opt.use_bf16_storage = true;
    if (base == "gbf16p") net.opt.use_bf16_packed = true;
    if (base == "g16p") net.opt.use_fp16_packed = true;
    if (base == "gi8") net.opt.use_int8_inference = true;
    for (size_t i = 1; i < t.size(); i++)
    {
        if (t[i] == "light0") net.opt.lightmode = false;
        if (t[i] == "cm0") net.opt.use_cooperative_matrix = false;
        if (t[i] == "p0") net.opt.use_packing_layout = false;
        if (t[i] == "sg0") net.opt.use_subgroup_ops = false;
        if (t[i] == "shm0") net.opt.use_shader_local_memory = false;
        if (t[i] == "wino0") net.opt.use_winograd_convolution = false;
        if (t[i][0] == 't') net.opt.num_threads = atoi(t[i].c_str() + 1);
    }
    return gpu;
}

struct Stage
{
    std::string tag;                                  // "" or prefill / decode
    std::vector<std::pair<int, ncnn::Mat> > inputs;   // blob index, value
};

struct Model
{
    std::string param, bin;
    std::vector<Stage> stages;
    std::string name(size_t s) const
    {
        return stages[s].tag.empty() ? param : param + "@" + stages[s].tag;
    }
};

static int g_llm_hidden = 0, g_llm_rope = 0, g_llm_len = 0;
static bool g_llm_auto = false;

static int load(ncnn::Net& net, const Model& m)
{
    if (net.load_param(m.param.c_str()) != 0) return -1;
    if (m.bin.empty())
    {
        RandomReader rr(1);
        return net.load_model(rr);
    }
    return net.load_model(m.bin.c_str());
}

static int blob_index(const ncnn::Net& net, const std::string& name)
{
    for (size_t b = 0; b < net.blobs().size(); b++)
        if (net.blobs()[b].name == name) return (int)b;
    return -1;
}

static ncnn::Mat random_mat(int w, int h, int c, unsigned int& s)
{
    ncnn::Mat a = c > 0 ? ncnn::Mat(w, h, c) : ncnn::Mat(w, h);
    float* p = a;
    for (size_t k = 0; k < a.total(); k++)
    {
        s = s * 1664525u + 1013904223u;
        p[k] = (s >> 8) / 16777216.f * 2.f - 1.f;
    }
    return a;
}

static ncnn::Mat llm_mask(int cur, int past)
{
    ncnn::Mat m(past + cur, cur);
    m.fill(0.f);
    for (int i = 0; i < cur; i++)
        for (int j = past + i + 1; j < past + cur; j++) m.row(i)[j] = -10000.f;
    return m;
}

static int run_stage(ncnn::Net& net, const Stage& st, std::vector<ncnn::Mat>* all_blobs, std::vector<int>* want, std::vector<ncnn::Mat>* got);

static bool llm_dims_by_name(const std::string& path, int& hidden, int& rope)
{
    // benchmark/benchncnn_llm.cpp model table
    static const struct { const char* name; int hidden, rope; } t[] = {
        {"hunyuan_0.5b", 1024, 64}, {"minicpm4_0.5b", 1024, 32}, {"qwen2.5_0.5b", 896, 32}, {"qwen3_0.6b", 1024, 64},
        {"llama3.2_1b", 2048, 32}, {"tinyllama_1.1b", 2048, 32}, {"youtu_llm_2b", 2048, 64}};
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++)
        if (path.find(t[i].name) != std::string::npos)
        {
            hidden = t[i].hidden;
            rope = t[i].rope;
            return true;
        }
    return false;
}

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
    unsigned int s = 12345;
    if (g_llm_len > 0)
    {
        const int P = g_llm_len;
        if (g_llm_auto && !llm_dims_by_name(m.param, g_llm_hidden, g_llm_rope)) return false;
        Stage pre;
        pre.tag = "prefill";
        pre.inputs.push_back(std::make_pair(blob_index(net, "in0"), random_mat(g_llm_hidden, P, 0, s)));
        pre.inputs.push_back(std::make_pair(blob_index(net, "in1"), llm_mask(P, 0)));
        ncnn::Mat cosc(g_llm_rope, P), sinc(g_llm_rope, P);
        cosc.fill(1.f);
        sinc.fill(0.f);
        pre.inputs.push_back(std::make_pair(blob_index(net, "in2"), cosc));
        pre.inputs.push_back(std::make_pair(blob_index(net, "in3"), sinc));
        // kv cache blobs: the last two bottoms / tops of every SDPA with three tops
        std::vector<int> cache_in, cache_out;
        for (size_t l = 0; l < net.layers().size(); l++)
        {
            const ncnn::Layer* op = net.layers()[l];
            if (op->type != "SDPA" || op->tops.size() != 3) continue;
            cache_in.push_back(op->bottoms[op->bottoms.size() - 2]);
            cache_in.push_back(op->bottoms[op->bottoms.size() - 1]);
            cache_out.push_back(op->tops[1]);
            cache_out.push_back(op->tops[2]);
        }
        m.stages.push_back(pre);
        // cpu fp32 prefill for the cache
        ncnn::Net cpu;
        cpu.opt.use_vulkan_compute = false;
        cpu.opt.num_threads = 4;
        cpu.opt.use_fp16_packed = cpu.opt.use_fp16_storage = cpu.opt.use_fp16_arithmetic = false;
        cpu.opt.use_bf16_packed = cpu.opt.use_bf16_storage = false;
        Model tmp = m;
        tmp.stages.resize(1);
        if (load(cpu, tmp) != 0) return false;
        std::vector<ncnn::Mat> caches;
        if (run_stage(cpu, pre, 0, &cache_out, &caches) != 0) return false;
        // the extracted blobs live in the Net's pool allocator, which dies with cpu
        for (size_t i = 0; i < caches.size(); i++) caches[i] = caches[i].clone();
        Stage dec;
        dec.tag = "decode";
        dec.inputs.push_back(std::make_pair(blob_index(net, "in0"), random_mat(g_llm_hidden, 1, 0, s)));
        dec.inputs.push_back(std::make_pair(blob_index(net, "in1"), llm_mask(1, P)));
        ncnn::Mat cosd(g_llm_rope, 1), sind(g_llm_rope, 1);
        cosd.fill(1.f);
        sind.fill(0.f);
        dec.inputs.push_back(std::make_pair(blob_index(net, "in2"), cosd));
        dec.inputs.push_back(std::make_pair(blob_index(net, "in3"), sind));
        for (size_t i = 0; i < cache_in.size(); i++) dec.inputs.push_back(std::make_pair(cache_in[i], caches[i]));
        m.stages.push_back(dec);
        return true;
    }
    Stage st;
    for (size_t i = 0; i < net.input_names().size(); i++)
    {
        const std::string in_name = net.input_names()[i];
        int w = 224, h = 224, c = 3;
        for (size_t l = 0; l < net.layers().size(); l++)
        {
            const ncnn::Layer* layer = net.layers()[l];
            if (layer->type != "Input" || layer->tops.empty()) continue;
            if (net.blobs()[layer->tops[0]].name != in_name) continue;
            const ncnn::Input* in = (const ncnn::Input*)layer;
            if (in->w > 0) w = in->w;
            if (in->h > 0) h = in->h;
            if (in->c > 0) c = in->c;
        }
        if (g_shapes.count(in_name))
        {
            const std::vector<int>& v = g_shapes[in_name];
            w = v[0];
            h = v.size() > 1 ? v[1] : 1;
            c = v.size() > 2 ? v[2] : 1;
        }
        st.inputs.push_back(std::make_pair(blob_index(net, in_name), random_mat(w, h, c, s)));
    }
    m.stages.push_back(st);
    return true;
}

// feed the stage, extract out0 / the graph outputs (that is what an app does), then optionally
// every blob (all_blobs) or some blobs (want -> got) of the same extractor
static int run_stage(ncnn::Net& net, const Stage& st, std::vector<ncnn::Mat>* all_blobs, std::vector<int>* want, std::vector<ncnn::Mat>* got)
{
    ncnn::Extractor ex = net.create_extractor();
    for (size_t i = 0; i < st.inputs.size(); i++) ex.input(st.inputs[i].first, st.inputs[i].second);
    for (size_t i = 0; i < net.output_names().size(); i++)
    {
        ncnn::Mat o;
        if (ex.extract(net.output_names()[i], o) != 0) return -1;
    }
    if (all_blobs)
    {
        all_blobs->assign(net.blobs().size(), ncnn::Mat());
        for (size_t i = 0; i < st.inputs.size(); i++) (*all_blobs)[st.inputs[i].first] = st.inputs[i].second;
        for (size_t b = 0; b < net.blobs().size(); b++)
            if ((*all_blobs)[b].empty()) ex.extract((int)b, (*all_blobs)[b]);
    }
    if (want)
    {
        got->resize(want->size());
        for (size_t i = 0; i < want->size(); i++)
            if (ex.extract((*want)[i], (*got)[i]) != 0) return -1;
    }
    return 0;
}

static std::string shape_of(const ncnn::Mat& m)
{
    return m.empty() ? std::string("?") : hunt::mat_shape_str(m);
}

// cpu fp32, lightmode off: every blob shape, printed per layer
static int print_layers(const Model& m, size_t si)
{
    ncnn::Net net;
    setup(net, "c32");
    net.opt.lightmode = false;
    net.opt.num_threads = 4;
    if (load(net, m) != 0) return -1;
    std::vector<ncnn::Mat> blobs;
    if (run_stage(net, m.stages[si], &blobs, 0, 0) != 0) return -1;
    for (size_t l = 0; l < net.layers().size(); l++)
    {
        const ncnn::Layer* layer = net.layers()[l];
        std::string in, out;
        for (size_t i = 0; i < layer->bottoms.size(); i++) in += (i ? ";" : "") + shape_of(blobs[layer->bottoms[i]]);
        for (size_t i = 0; i < layer->tops.size(); i++) out += (i ? ";" : "") + shape_of(blobs[layer->tops[i]]);
        printf("LAYER\t%s\t%d\t%s\t%s\tin=%s\tout=%s\n", m.name(si).c_str(), (int)l, layer->type.c_str(), layer->name.c_str(), in.c_str(), out.c_str());
    }
    return 0;
}

struct Capture
{
    std::string path;
    int saved;
    void begin()
    {
        fflush(stderr);
        saved = dup(fileno(stderr));
        FILE* f = fopen(path.c_str(), "wb");
        if (f) fclose(f);
        int fd = open(path.c_str(), O_WRONLY | O_TRUNC);
        dup2(fd, fileno(stderr));
        close(fd);
    }
    std::string end()
    {
        fflush(stderr);
        dup2(saved, fileno(stderr));
        close(saved);
        std::string s;
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return s;
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
        fclose(f);
        return s;
    }
};

static double median(std::vector<double> v)
{
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv)
{
    std::string cfgs_s = "g32,g16s,g16sa";
    std::string want = "nvidia";
    int reps = 10, warmup = 3;
    std::vector<std::string> specs;
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "--cfg" && i + 1 < argc) cfgs_s = argv[++i];
        else if (a == "--gpu-device" && i + 1 < argc) want = argv[++i];
        else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (a == "--llm" && i + 1 < argc)
        {
            std::vector<std::string> v = hunt::split(argv[++i], ',');
            g_llm_auto = v[0] == "auto";
            g_llm_hidden = atoi(v[0].c_str());
            g_llm_rope = atoi(v[1].c_str());
            g_llm_len = v.size() > 2 ? atoi(v[2].c_str()) : 256;
        }
        else if (a == "--shape" && i + 1 < argc)
        {
            std::string v = argv[++i];
            size_t eq = v.find('=');
            std::vector<std::string> d = hunt::split(v.substr(eq + 1), ',');
            std::vector<int> s;
            for (size_t k = 0; k < d.size(); k++) s.push_back(atoi(d[k].c_str()));
            g_shapes[v.substr(0, eq)] = s;
        }
        else
            specs.push_back(a);
    }
    std::string desc;
    g_device = hunt::pick_gpu(want, desc);
    printf("GPU\t%s\n", desc.c_str());
    if (g_device < 0) return 1;
    Capture cap;
    {
        char buf[256];
        const char* tmp = getenv("TMPDIR");
        if (!tmp) tmp = getenv("TEMP");
        snprintf(buf, sizeof(buf), "%s/vkprof-%d.log", tmp ? tmp : ".", (int)getpid());
        cap.path = buf;
    }
    std::vector<std::string> cfgs = hunt::split(cfgs_s, ',');
    for (size_t mi = 0; mi < specs.size(); mi++)
    {
        Model m;
        if (!prepare(specs[mi], m))
        {
            printf("ERR\t%s\tload\n", specs[mi].c_str());
            continue;
        }
        for (size_t si = 0; si < m.stages.size(); si++)
        {
            cap.begin();
            int r0 = print_layers(m, si);
            cap.end();
            if (r0 != 0)
            {
                printf("ERR\t%s\tcpu run failed\n", m.name(si).c_str());
                continue;
            }
        }
        fflush(stdout);
        for (size_t ci = 0; ci < cfgs.size(); ci++)
        {
            const std::string& cfg = cfgs[ci];
            ncnn::Net net;
            setup(net, cfg);
            if (load(net, m) != 0)
            {
                printf("ERR\t%s\t%s\tload\n", cfg.c_str(), m.param.c_str());
                continue;
            }
            std::map<std::string, std::string> type_of;
            std::map<std::string, int> idx_of;
            for (size_t l = 0; l < net.layers().size(); l++)
            {
                idx_of[net.layers()[l]->name] = (int)l;
                type_of[net.layers()[l]->name] = net.layers()[l]->type;
            }
            for (size_t si = 0; si < m.stages.size(); si++)
            {
                std::map<std::string, std::vector<double> > t;
                std::vector<double> wall;
                std::map<std::string, std::vector<double> > cpu_ms;
                bool failed = false;
                for (int r = 0; r < warmup + reps && !failed; r++)
                {
                    cap.begin();
                    double t0 = ncnn::get_current_time();
                    failed = run_stage(net, m.stages[si], 0, 0, 0) != 0;
                    double t1 = ncnn::get_current_time();
                    std::string log = cap.end();
                    if (r < warmup) continue;
                    wall.push_back(t1 - t0);
                    // "%-24s %-30s %8.2lfus    |" per vulkan layer, "...ms    |..." for cpu layers;
                    // intermediate submits print the layers before them again: keep the first one
                    std::map<std::string, bool> seen;
                    size_t p = 0;
                    while (p < log.size())
                    {
                        size_t e = log.find('\n', p);
                        if (e == std::string::npos) e = log.size();
                        std::string line = log.substr(p, e - p);
                        p = e + 1;
                        char ty[256], nm[256], unit[8];
                        double v;
                        if (sscanf(line.c_str(), "%255s %255s %lf%2s", ty, nm, &v, unit) != 4) continue;
                        if (seen[nm]) continue;
                        seen[nm] = true;
                        if (strcmp(unit, "us") == 0) t[nm].push_back(v);
                        else if (strcmp(unit, "ms") == 0) cpu_ms[nm].push_back(v);
                    }
                }
                if (failed)
                {
                    printf("ERR\t%s\t%s\tforward\n", cfg.c_str(), m.name(si).c_str());
                    continue;
                }
                double gsum = 0, csum = 0;
                std::vector<std::pair<int, std::string> > order;
                for (std::map<std::string, std::vector<double> >::const_iterator it = t.begin(); it != t.end(); ++it) order.push_back(std::make_pair(idx_of.count(it->first) ? idx_of[it->first] : -1, it->first));
                std::sort(order.begin(), order.end());
                for (size_t k = 0; k < order.size(); k++)
                {
                    const std::string& nm = order[k].second;
                    std::vector<double>& v = t[nm];
                    const double med = median(v);
                    gsum += med;
                    printf("LTIME\t%s\t%s\t%d\t%s\t%s\tus=%.2f\tmin=%.2f\tn=%d\n", cfg.c_str(), m.name(si).c_str(), order[k].first, type_of[nm].c_str(), nm.c_str(), med, *std::min_element(v.begin(), v.end()), (int)v.size());
                }
                for (std::map<std::string, std::vector<double> >::const_iterator it = cpu_ms.begin(); it != cpu_ms.end(); ++it)
                {
                    const double med = median(it->second);
                    csum += med;
                    printf("LCPU\t%s\t%s\t%d\t%s\t%s\tms=%.3f\n", cfg.c_str(), m.name(si).c_str(), idx_of.count(it->first) ? idx_of[it->first] : -1, type_of[it->first].c_str(), it->first.c_str(), med);
                }
                printf("NET\t%s\t%s\twall_ms=%.3f\tgpu_ms=%.3f\tcpu_layers_ms=%.3f\n", cfg.c_str(), m.name(si).c_str(), median(wall), gsum / 1000.0, csum);
                fflush(stdout);
            }
        }
    }
    remove(cap.path.c_str());
    printf("DONE\n");
    fflush(stdout);
    ncnn::destroy_gpu_instance();
    return 0;
}
