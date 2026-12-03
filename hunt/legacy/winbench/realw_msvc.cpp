// Real weights, real activations: per-layer and end-to-end differential inside a Net.
//   realw <model.param> <model.bin> <input-blob> <w> <h> <norm A|B|C|D|R> <image (bmp/png/jpg)> <tag>
// Reference: every layer replaced by its naive implementation, all optimizations off.
// Tested: the same net under each config. For the per-layer check, every layer gets the
// reference activations as input, so an error is attributed to the layer that produced it.
// Configs via RW_CONFIGS=,name,name, (default: all cpu configs; gpu ones when built with vulkan).
// RW_GPU_DEVICE=<index> picks the vulkan device (default: ncnn's default device).
// RW_LAYER=<name> checks one layer only, RW_REPEAT=<n> repeats each per-layer check.
// Copied from the ncnn bug hunt round 9 (research_notes, tools/r9/realw.cpp) for win-bench.
#define _CRT_SECURE_NO_WARNINGS
#include "cpu.h"
#include "gpu.h"
#include "layer.h"
#include "net.h"

#include <math.h>
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

static ncnn::Layer* naive_creator(void* userdata)
{
    return ncnn::create_layer_naive((int)(intptr_t)userdata);
}

static int load_image(const char* path, std::vector<unsigned char>& bgr, int& w, int& h)
{
    int c = 0;
    unsigned char* rgb = stbi_load(path, &w, &h, &c, 3);
    if (!rgb) return -1;
    bgr.resize((size_t)w * h * 3);
    for (size_t i = 0; i < (size_t)w * h; i++)
    {
        bgr[i * 3 + 0] = rgb[i * 3 + 2];
        bgr[i * 3 + 1] = rgb[i * 3 + 1];
        bgr[i * 3 + 2] = rgb[i * 3 + 0];
    }
    stbi_image_free(rgb);
    return 0;
}

static ncnn::Mat make_input(const std::vector<unsigned char>& bgr, int iw, int ih, int w, int h, char norm)
{
    // A: rgb / 255      B: (rgb - 127.5) / 127.5      C: bgr - (104, 117, 123)
    // D: rgb imagenet mean / std                     R: raw bgr 0..255
    const bool rgb = norm == 'A' || norm == 'B' || norm == 'D';
    ncnn::Mat in = ncnn::Mat::from_pixels_resize(bgr.data(), rgb ? ncnn::Mat::PIXEL_BGR2RGB : ncnn::Mat::PIXEL_BGR, iw, ih, w, h);
    if (norm == 'A')
    {
        const float n[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};
        in.substract_mean_normalize(0, n);
    }
    if (norm == 'B')
    {
        const float m[3] = {127.5f, 127.5f, 127.5f};
        const float n[3] = {1 / 127.5f, 1 / 127.5f, 1 / 127.5f};
        in.substract_mean_normalize(m, n);
    }
    if (norm == 'C')
    {
        const float m[3] = {104.f, 117.f, 123.f};
        in.substract_mean_normalize(m, 0);
    }
    if (norm == 'D')
    {
        const float m[3] = {123.675f, 116.28f, 103.53f};
        const float n[3] = {1 / 58.395f, 1 / 57.12f, 1 / 57.375f};
        in.substract_mean_normalize(m, n);
    }
    return in;
}

struct Config
{
    const char* name;
    int gpu, pack, fp16p, fp16s, fp16a, bf16p, bf16s, threads;
    int cm; // vulkan cooperative matrix (ncnn default on)
};

static const Config configs[] = {
    {"c32p0", 0, 0, 0, 0, 0, 0, 0, 1, 1},
    {"c32", 0, 1, 0, 0, 0, 0, 0, 1, 1},
    {"c16s", 0, 1, 0, 1, 0, 0, 0, 1, 1},
    {"c16sa", 0, 1, 0, 1, 1, 0, 0, 1, 1},
    {"c16sa-p0", 0, 0, 0, 1, 1, 0, 0, 1, 1},
    {"cbf16s", 0, 1, 0, 0, 0, 1, 1, 1, 1},
    {"c16sa-mt", 0, 1, 0, 1, 1, 0, 0, 4, 1},
    {"c32-mt", 0, 1, 0, 0, 0, 0, 0, 4, 1},
    {"cbf16s-mt", 0, 1, 0, 0, 0, 1, 1, 4, 1},
    {"c16s-p0", 0, 0, 0, 1, 0, 0, 0, 1, 1},
    {"cbf16s-p0", 0, 0, 0, 0, 0, 1, 1, 1, 1},
    {"g32", 1, 1, 0, 0, 0, 0, 0, 1, 1},
    {"g16p", 1, 1, 1, 0, 0, 0, 0, 1, 1},
    {"g16s", 1, 1, 1, 1, 0, 0, 0, 1, 1},
    {"g16sa", 1, 1, 1, 1, 1, 0, 0, 1, 1},
    {"g32-cm0", 1, 1, 0, 0, 0, 0, 0, 1, 0},
    {"g16s-cm0", 1, 1, 1, 1, 0, 0, 0, 1, 0},
    {"g16sa-cm0", 1, 1, 1, 1, 1, 0, 0, 1, 0},
};

static void set_opt(ncnn::Option& opt, const Config& c)
{
    opt.lightmode = false;
    opt.num_threads = c.threads;
    opt.use_vulkan_compute = c.gpu;
    opt.use_packing_layout = c.pack;
    opt.use_fp16_packed = c.fp16p;
    opt.use_fp16_storage = c.fp16s;
    opt.use_fp16_arithmetic = c.fp16a;
    opt.use_bf16_packed = c.bf16p;
    opt.use_bf16_storage = c.bf16s;
    opt.use_cooperative_matrix = c.cm;
    if (getenv("RD_A55")) opt.use_a53_a55_optimized_kernel = atoi(getenv("RD_A55"));
    if (getenv("RD_SGEMM")) opt.use_sgemm_convolution = atoi(getenv("RD_SGEMM"));
    if (getenv("RD_WINO"))
    {
        // 0 off, 23 / 43 / 63 only that one, 4323 = no F(6,3)
        const int wv = atoi(getenv("RD_WINO"));
        opt.use_winograd_convolution = wv != 0;
        opt.use_winograd23_convolution = wv == 23 || wv == 4323;
        opt.use_winograd43_convolution = wv == 43 || wv == 4323;
        opt.use_winograd63_convolution = wv == 63;
    }
}

struct Diff
{
    float err; // max abs error / max abs ref
    float maxref;
    int nf;      // finite in ref, not finite in out
    int shape;   // 1 = shape mismatch
    double mean_abs; // mean abs error
    int n10, n;      // elements with abs error above 10% of maxref, element count
    float worst_ref, worst_out;
};

static Diff diff(const ncnn::Mat& r, const ncnn::Mat& o)
{
    Diff d = {0.f, 0.f, 0, 0, 0.0, 0, 0, 0.f, 0.f};
    double sum = 0.0;
    if (r.dims != o.dims || r.w != o.w || r.h != o.h || r.d != o.d || r.c != o.c || r.elemsize != 4u || o.elemsize != 4u || r.elempack != 1 || o.elempack != 1)
    {
        d.shape = 1;
        return d;
    }
    float merr = 0.f;
    for (int q = 0; q < r.c; q++)
    {
        const float* pr = r.channel(q);
        const float* po = o.channel(q);
        const int size = r.w * r.h * r.d;
        for (int i = 0; i < size; i++)
        {
            if (!isfinite(pr[i])) continue;
            d.maxref = std::max(d.maxref, fabsf(pr[i]));
            if (!isfinite(po[i]))
            {
                d.nf++;
                continue;
            }
            const float e = fabsf(pr[i] - po[i]);
            sum += e;
            d.n++;
            if (e > merr)
            {
                merr = e;
                d.worst_ref = pr[i];
                d.worst_out = po[i];
            }
        }
    }
    d.err = merr / std::max(d.maxref, 1e-6f);
    d.mean_abs = d.n ? sum / d.n : 0.0;
    // second pass for the 10% count
    for (int q = 0; q < r.c; q++)
    {
        const float* pr = r.channel(q);
        const float* po = o.channel(q);
        const int size = r.w * r.h * r.d;
        for (int i = 0; i < size; i++)
            if (isfinite(pr[i]) && isfinite(po[i]) && fabsf(pr[i] - po[i]) > 0.1f * d.maxref) d.n10++;
    }
    return d;
}

static std::string shape_str(const ncnn::Mat& m)
{
    char buf[64];
    snprintf(buf, sizeof(buf), "%d:%d,%d,%d,%d", m.dims, m.w, m.h, m.d, m.c);
    return buf;
}

int main(int argc, char** argv)
{
    if (argc < 9) return 1;
    const char* param = argv[1];
    const char* bin = argv[2];
    const char* input_name = argv[3];
    const int w = atoi(argv[4]);
    const int h = atoi(argv[5]);
    const char norm = argv[6][0];
    const char* image = argv[7];
    const char* tag = argv[8];
    const char* only = getenv("RW_CONFIGS");

    std::vector<unsigned char> bgr;
    int iw = 0, ih = 0;
    if (load_image(image, bgr, iw, ih)) { fprintf(stderr, "load image failed\n"); return 1; }
    ncnn::Mat in = make_input(bgr, iw, ih, w, h, norm);

    // layer types used by this net
    std::set<int> types;
    {
        FILE* fp = fopen(param, "rb");
        if (!fp) return 1;
        char line[65536];
        int n = 0;
        while (fgets(line, sizeof(line), fp))
        {
            if (n++ < 2) continue;
            char type[256];
            if (sscanf(line, "%255s", type) == 1)
            {
                int ti = ncnn::layer_to_index(type);
                if (ti >= 0) types.insert(ti);
            }
        }
        fclose(fp);
    }

    // reference
    ncnn::Net ref;
    ref.opt = ncnn::Option();
    ref.opt.lightmode = false;
    ref.opt.num_threads = 1;
    ref.opt.use_vulkan_compute = false;
    ref.opt.use_packing_layout = false;
    ref.opt.use_fp16_packed = false;
    ref.opt.use_fp16_storage = false;
    ref.opt.use_fp16_arithmetic = false;
    ref.opt.use_bf16_packed = false;
    ref.opt.use_bf16_storage = false;
    ref.opt.use_sgemm_convolution = false;
    ref.opt.use_winograd_convolution = false;
    for (std::set<int>::iterator it = types.begin(); it != types.end(); ++it)
        ref.register_custom_layer(*it, naive_creator, 0, (void*)(intptr_t)*it);
    if (ref.load_param(param) || ref.load_model(bin)) { fprintf(stderr, "load ref failed\n"); return 1; }

    const std::vector<ncnn::Blob>& blobs = ref.blobs();
    const std::vector<ncnn::Layer*>& layers = ref.layers();
    int input_index = -1;
    for (size_t i = 0; i < blobs.size(); i++)
        if (blobs[i].name == input_name) input_index = (int)i;
    if (input_index < 0) return 1;

    std::vector<ncnn::Mat> rb(blobs.size());
    {
        ncnn::Extractor ex = ref.create_extractor();
        ex.input(input_index, in);
        for (size_t i = 0; i < blobs.size(); i++)
        {
            ncnn::Mat m;
            if (ex.extract((int)i, m) == 0) rb[i] = m.clone();
        }
    }

    // final outputs: blobs nobody consumes
    std::vector<int> outputs;
    for (size_t i = 0; i < blobs.size(); i++)
        if (blobs[i].consumer == -1 && !rb[i].empty()) outputs.push_back((int)i);

    printf("CPU\tavx=%d\tfma=%d\tf16c=%d\tavx2=%d\tavx_vnni=%d\tavx_vnni_int8=%d\tavx_ne_convert=%d\tavx512=%d\tavx512_vnni=%d\tavx512_bf16=%d\tavx512_fp16=%d\tl2=%d\n",
           ncnn::cpu_support_x86_avx(), ncnn::cpu_support_x86_fma(), ncnn::cpu_support_x86_f16c(), ncnn::cpu_support_x86_avx2(),
           ncnn::cpu_support_x86_avx_vnni(), ncnn::cpu_support_x86_avx_vnni_int8(), ncnn::cpu_support_x86_avx_ne_convert(),
           ncnn::cpu_support_x86_avx512(), ncnn::cpu_support_x86_avx512_vnni(), ncnn::cpu_support_x86_avx512_bf16(),
           ncnn::cpu_support_x86_avx512_fp16(), ncnn::get_cpu_level2_cache_size());
#if NCNN_VULKAN
    if (getenv("RW_GPU_DEVICE") && ncnn::get_gpu_count() > 0)
    {
        const int dev = atoi(getenv("RW_GPU_DEVICE"));
        if (dev < 0 || dev >= ncnn::get_gpu_count()) { fprintf(stderr, "no vulkan device %d (have %d)\n", dev, ncnn::get_gpu_count()); return 2; }
        const ncnn::GpuInfo& gi = ncnn::get_gpu_info(dev);
        printf("GPU\t%d\t%s\tfp16a=%d\tint8=%d\tsubgroup=%u\tcoopmat=%d\tcoopmat_int8=%d\n", dev, gi.device_name(),
               gi.support_fp16_arithmetic(), gi.support_int8_storage(), gi.subgroup_size(), gi.support_cooperative_matrix(), gi.support_int8_cooperative_matrix());
    }
#endif
    printf("MODEL\t%s\tlayers=%zu\tblobs=%zu\toutputs=%zu\tinput=%s\n", tag, layers.size(), blobs.size(), outputs.size(), shape_str(in).c_str());

    for (size_t ci = 0; ci < sizeof(configs) / sizeof(configs[0]); ci++)
    {
        const Config& c = configs[ci];
        if (only && !strstr(only, (std::string(",") + c.name + ",").c_str())) continue;
#if !NCNN_VULKAN
        if (c.gpu) continue;
#endif
        ncnn::Net net;
        set_opt(net.opt, c);
#if NCNN_VULKAN
        if (c.gpu && getenv("RW_GPU_DEVICE")) net.set_vulkan_device(atoi(getenv("RW_GPU_DEVICE")));
#endif
        if (net.load_param(param) || net.load_model(bin))
        {
            printf("LOADFAIL\t%s\t%s\n", tag, c.name);
            continue;
        }

        // per layer, reference activations as input
        // RW_LAYER=<name> checks only that layer (no end-to-end), RW_REPEAT=<n> runs it n times
        const char* only_layer = getenv("RW_LAYER");
        const int repeat = getenv("RW_REPEAT") ? atoi(getenv("RW_REPEAT")) : 1;
        for (size_t li = 0; li < layers.size(); li++)
            for (int rep = 0; rep < repeat; rep++)
        {
            const ncnn::Layer* layer = layers[li];
            if (only_layer && layer->name != only_layer) continue;
            if (layer->type == "Input" || layer->type == "Split" || layer->type == "MemoryData" || layer->type == "Noop") continue;
            if (layer->type == "DetectionOutput" || layer->type == "Yolov3DetectionOutput" || layer->type == "YoloDetectionOutput" || layer->type == "Proposal") continue;
            bool ok = !layer->bottoms.empty();
            for (size_t b = 0; b < layer->bottoms.size(); b++)
                if (rb[layer->bottoms[b]].empty()) ok = false;
            for (size_t t = 0; t < layer->tops.size(); t++)
                if (rb[layer->tops[t]].empty()) ok = false;
            if (!ok) continue;

            ncnn::Extractor ex = net.create_extractor();
            for (size_t b = 0; b < layer->bottoms.size(); b++)
                ex.input(layer->bottoms[b], rb[layer->bottoms[b]]);
            for (size_t t = 0; t < layer->tops.size(); t++)
            {
                ncnn::Mat out;
                int ret = ex.extract(layer->tops[t], out);
                if (ret != 0)
                {
                    printf("LAYER\t%s\t%s\t%zu\t%s\t%s\tRET%d\n", tag, c.name, li, layer->type.c_str(), layer->name.c_str(), ret);
                    continue;
                }
                Diff d = diff(rb[layer->tops[t]], out);
                printf("LAYER\t%s\t%s\t%zu\t%s\t%s\t%s\t%.3g\t%d\t%d\t%.4g\t%.6g\t%.6g\t%s\n", tag, c.name, li, layer->type.c_str(), layer->name.c_str(), shape_str(rb[layer->tops[t]]).c_str(), d.err, d.nf, d.shape, d.maxref, d.worst_ref, d.worst_out, shape_str(rb[layer->bottoms[0]]).c_str());
            }
        }

        // end to end
        if (!getenv("RW_LAYER"))
        {
            ncnn::Extractor ex = net.create_extractor();
            ex.input(input_index, in);
            for (size_t k = 0; k < outputs.size(); k++)
            {
                ncnn::Mat out;
                int ret = ex.extract(outputs[k], out);
                if (ret != 0)
                {
                    printf("E2E\t%s\t%s\t%s\tRET%d\n", tag, c.name, blobs[outputs[k]].name.c_str(), ret);
                    continue;
                }
                Diff d = diff(rb[outputs[k]], out);
                printf("E2E\t%s\t%s\t%s\t%s\t%.3g\t%d\t%d\t%.4g\tmean=%.3g\tn10=%d/%d\n", tag, c.name, blobs[outputs[k]].name.c_str(), shape_str(rb[outputs[k]]).c_str(), d.err, d.nf, d.shape, d.maxref, d.mean_abs, d.n10, d.n);
            }
            // where the end-to-end error first becomes large
            float worst = 0.f;
            int worst_i = -1, first_i = -1;
            for (size_t i = 0; i < blobs.size(); i++)
            {
                if (rb[i].empty()) continue;
                ncnn::Mat out;
                if (ex.extract((int)i, out) != 0) continue;
                Diff d = diff(rb[i], out);
                if (d.shape) continue;
                const float e = d.nf ? 1e9f : d.err;
                if (e > worst) { worst = e; worst_i = (int)i; }
                if (first_i < 0 && (e > 0.1f)) first_i = (int)i;
            }
            printf("E2EMAX\t%s\t%s\tworst=%.3g\tat=%s\tfirst>0.1=%s\n", tag, c.name, worst, worst_i >= 0 ? blobs[worst_i].name.c_str() : "-", first_i >= 0 ? blobs[first_i].name.c_str() : "-");
        }
        fflush(stdout);
    }

#if NCNN_VULKAN
    ncnn::destroy_gpu_instance();
#endif
    return 0;
}
