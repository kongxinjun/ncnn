// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Round 14 Framework 1: GGUF Q4_0 / Q4_K / Q6_K / ConvRot / Block W4A8 (#7458)
// Differential fuzzer + NaN memory poisoner across CPU (naive vs optimized, FP32/FP16/BF16/INT8,
// packing 0/1, threads 1/2/4/8) and Vulkan (g32, g16p, g16s, g16sa, gbf16, cm=0/1, sg=0/1, shm=0/1).

#include "hunt.h"
#include "poison.h"

#include "cpu.h"
#include "layer.h"
#include "layer_type.h"
#include "mat.h"
#include "modelbin.h"
#include "option.h"
#include "paramdict.h"
#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <string>
#include <vector>

namespace {

struct Rng
{
    uint64_t s;
    explicit Rng(uint64_t seed)
        : s(seed ? seed : 0x9e3779b97f4a7c15ull)
    {
    }
    uint32_t next()
    {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return (uint32_t)((x * 2685821657736338717ull) >> 32);
    }
    int range(int lo, int hi)
    {
        return lo + (int)(next() % (uint32_t)(hi - lo + 1));
    }
    float uniform(float lo, float hi)
    {
        return lo + (hi - lo) * ((float)(next() & 0xffffffu) / 16777216.f);
    }
};

class VecModelBin : public ncnn::ModelBin
{
public:
    explicit VecModelBin(const std::vector<ncnn::Mat>& ws)
        : weights(ws), idx(0)
    {
    }
    virtual ncnn::Mat load(int w, int type) const
    {
        (void)w;
        (void)type;
        if (idx >= weights.size())
            return ncnn::Mat();
        return weights[idx++].clone();
    }
    virtual ncnn::Mat load(int w, int h, int type) const
    {
        (void)type;
        if (idx >= weights.size())
            return ncnn::Mat();
        ncnn::Mat m = weights[idx++].clone();
        if (m.dims == 1 && m.w == w * h)
            m = m.reshape(w, h);
        return m;
    }

private:
    const std::vector<ncnn::Mat>& weights;
    mutable size_t idx;
};

struct BackendCfg
{
    std::string name;
    bool gpu;
    ncnn::Option opt;
    bool fp16_in;
    bool bf16_in;
    bool int8;
};

static std::vector<BackendCfg> build_configs(bool run_cpu, bool run_gpu, bool full_matrix)
{
    std::vector<BackendCfg> cfgs;
    auto add_cpu = [&](const char* name, bool pack, bool fp16p, bool fp16s, bool fp16a, bool bf16, bool int8, int threads) {
        BackendCfg c;
        c.name = name;
        c.gpu = false;
        c.fp16_in = fp16s;
        c.bf16_in = bf16;
        c.int8 = int8;
        c.opt.num_threads = threads;
        c.opt.use_packing_layout = pack;
        c.opt.use_fp16_packed = fp16p;
        c.opt.use_fp16_storage = fp16s;
        c.opt.use_fp16_arithmetic = fp16a;
        c.opt.use_bf16_packed = bf16;
        c.opt.use_bf16_storage = bf16;
        c.opt.use_int8_inference = int8;
        c.opt.use_vulkan_compute = false;
        cfgs.push_back(c);
    };

    if (run_cpu)
    {
        add_cpu("c32-fp-t1", true, false, false, false, false, false, 1);
        add_cpu("c32-i8-t1", true, false, false, false, false, true, 1);
        add_cpu("c32-pack0-fp-t1", false, false, false, false, false, false, 1);
        add_cpu("c32-pack0-i8-t1", false, false, false, false, false, true, 1);
        add_cpu("c32-fp-t4", true, false, false, false, false, false, 4);
        add_cpu("c32-i8-t4", true, false, false, false, false, true, 4);
        if (full_matrix)
        {
            add_cpu("c16s-i8-t2", true, true, true, false, false, true, 2);
            add_cpu("c16sa-i8-t2", true, true, true, true, false, true, 2);
            add_cpu("cbf16-i8-t2", true, false, false, false, true, true, 2);
            add_cpu("c16s-fp-t2", true, true, true, false, false, false, 2);
            add_cpu("cbf16-fp-t2", true, false, false, false, true, false, 2);
            add_cpu("c32-i8-t8", true, false, false, false, false, true, 8);
        }
    }

#if NCNN_VULKAN
    auto add_gpu = [&](const char* name, bool fp16p, bool fp16s, bool fp16a, bool bf16p, bool bf16s, bool int8, bool cm, bool sg, bool shm) {
        BackendCfg c;
        c.name = name;
        c.gpu = true;
        c.fp16_in = fp16s;
        c.bf16_in = bf16s;
        c.int8 = int8;
        c.opt.num_threads = 1;
        c.opt.use_vulkan_compute = true;
        c.opt.use_packing_layout = true;
        c.opt.use_fp16_packed = fp16p;
        c.opt.use_fp16_storage = fp16s;
        c.opt.use_fp16_arithmetic = fp16a;
        c.opt.use_bf16_packed = bf16p;
        c.opt.use_bf16_storage = bf16s;
        c.opt.use_int8_inference = int8;
        c.opt.use_cooperative_matrix = cm;
        c.opt.use_subgroup_ops = sg;
        c.opt.use_shader_local_memory = shm;
        cfgs.push_back(c);
    };

    if (run_gpu)
    {
        // Primary Vulkan matrix covering all 5 shaders (gemm_wq, gemm_wq_cm, gemm_wq_int8, gemm_wq_int8_cm, gemm_quantize_A_wq_int8)
        add_gpu("g32-fp", false, false, false, false, false, false, true, true, true);
        add_gpu("g32-i8", false, false, false, false, false, true, true, true, true);
        add_gpu("g32-fp-cm0", false, false, false, false, false, false, false, true, true);
        add_gpu("g32-i8-cm0", false, false, false, false, false, true, false, true, true);
        add_gpu("g16p-i8", true, false, false, false, false, true, true, true, true);
        add_gpu("g16s-fp", true, true, false, false, false, false, true, true, true);
        add_gpu("g16s-i8", true, true, false, false, false, true, true, true, true);
        add_gpu("g16sa-i8", true, true, true, false, false, true, true, true, true);
        add_gpu("gbf16-i8", false, false, false, true, true, true, true, true, true);
        if (full_matrix)
        {
            add_gpu("g32-i8-sg0", false, false, false, false, false, true, true, false, true);
            add_gpu("g32-i8-shm0", false, false, false, false, false, true, true, true, false);
            add_gpu("g16s-fp-cm0", true, true, false, false, false, false, false, true, true);
            add_gpu("g16s-i8-cm0", true, true, false, false, false, true, false, true, true);
            add_gpu("g16s-i8-sg0", true, true, false, false, false, true, true, false, true);
            add_gpu("g16s-i8-shm0", true, true, false, false, false, true, true, true, false);
            add_gpu("g16sa-fp", true, true, true, false, false, false, true, true, true);
            add_gpu("gbf16-fp", false, false, false, true, true, false, true, true, true);
            add_gpu("gbf16p-i8", false, false, false, true, false, true, true, true, true);
        }
    }
#endif
    return cfgs;
}

struct GemmCase
{
    std::string tag;
    int quantize_term;
    int M, N, K;
    int transA;
    int output_transpose;
    int constantC;
    int broadcast_type_C;
    int output_N1M;
    int output_elemtype;
    float alpha;
    float beta;
    int weight_rotation;
    int weight_group_size;
    int weight_scale_fp32;
    int extreme_mode; // 0=normal_grid, 1=random_float, 2=all_zero_rows, 3=tiny_subnormal, 4=large_val, 5=negative_scales
};

static void build_gemm_case_data(const GemmCase& tc, uint64_t seed, ncnn::ParamDict& pd, std::vector<ncnn::Mat>& weights, std::vector<ncnn::Mat>& inputs)
{
    Rng rng(seed);
    const int qt = tc.quantize_term;
    const bool convrot = (qt == 906 || qt == 907);
    const bool k_quant = (qt == 904 || qt == 905);
    const bool q4_0 = (qt == 903);
    const bool q8_0 = (qt == 900);
    const bool native_wq = (qt < 900);
    const int weight_bits = (q8_0 || qt == 901 || qt == 902 || qt / 100 == 8) ? 8 : (qt == 905 || qt / 100 == 6) ? 6 : 4;
    const int block_size = native_wq ? (32 << (qt % 10)) : (q4_0 || q8_0) ? 32 : convrot ? tc.K : 256;
    const bool has_input_scale = native_wq && ((qt % 100) / 10 == 1 || (qt % 100) / 10 == 3);

    pd = ncnn::ParamDict();
    pd.set(0, tc.alpha);
    pd.set(1, tc.beta);
    pd.set(2, tc.transA);
    pd.set(3, 1); // transB
    pd.set(4, 0); // constantA
    pd.set(5, 1); // constantB
    pd.set(6, tc.constantC);
    pd.set(7, tc.M);
    pd.set(8, tc.N);
    pd.set(9, tc.K);
    pd.set(10, tc.constantC ? tc.broadcast_type_C : -1);
    pd.set(11, tc.output_N1M);
    pd.set(13, tc.output_elemtype);
    pd.set(14, tc.output_transpose);
    pd.set(18, qt);
    if (native_wq)
        pd.set(22, block_size);
    if (convrot)
    {
        pd.set(23, tc.weight_rotation);
        pd.set(24, tc.weight_group_size);
        pd.set(25, tc.weight_scale_fp32);
    }

    weights.clear();

    // B_data
    const int packed_k_bytes = (int)(((uint64_t)tc.K * weight_bits + 7) / 8);
    ncnn::Mat B(packed_k_bytes, tc.N, (size_t)1u);
    unsigned char* bp = B;
    for (size_t i = 0; i < B.total(); i++)
    {
        if (tc.extreme_mode == 2 && (i / (size_t)packed_k_bytes) % 2 == 0)
            bp[i] = 0;
        else
            bp[i] = (unsigned char)(rng.next() & 0xffu);
    }
    weights.push_back(B);

    // Optional constant C
    auto make_C = [&]() -> ncnn::Mat {
        ncnn::Mat C;
        if (tc.broadcast_type_C == 0)
            C.create(1);
        else if (tc.broadcast_type_C == 1)
            C.create(tc.M);
        else if (tc.broadcast_type_C == 2)
            C.create(1, tc.M);
        else if (tc.broadcast_type_C == 3)
            C.create(tc.N, tc.M);
        else if (tc.broadcast_type_C == 4)
            C.create(tc.N, 1);
        float* cp = C;
        for (size_t i = 0; i < C.total(); i++)
            cp[i] = rng.uniform(-1.5f, 1.5f);
        return C;
    };

    if (tc.constantC == 1 && tc.broadcast_type_C != -1)
    {
        weights.push_back(make_C());
    }

    // Scales / descales / rel_scales / codebook
    const int blocks = (tc.K - 1) / block_size + 1;
    if (native_wq)
    {
        ncnn::Mat scales(blocks, tc.N);
        for (int n = 0; n < tc.N; n++)
        {
            float* sp = scales.row(n);
            for (int b = 0; b < blocks; b++)
            {
                if (tc.extreme_mode == 3)
                    sp[b] = 1e6f;
                else if (tc.extreme_mode == 4)
                    sp[b] = 0.05f;
                else
                    sp[b] = 8.f + (float)((n + b) % 5) * 8.f;
            }
        }
        weights.push_back(scales);
        if (has_input_scale)
        {
            ncnn::Mat iscales(tc.K);
            for (int k = 0; k < tc.K; k++)
                iscales[k] = (k % 3 == 0) ? 0.5f : (k % 3 == 1 ? 1.f : 2.f);
            weights.push_back(iscales);
        }
    }
    else if (q4_0 || q8_0)
    {
        ncnn::Mat descales(blocks * 2, tc.N, (size_t)1u);
        unsigned char* ptr = descales;
        for (int i = 0; i < tc.N * blocks; i++)
        {
            float d = (i % 5 == 0) ? 0.f : (i % 3 == 1 ? -0.03125f : 0.015625f);
            if (tc.extreme_mode == 3)
                d = 1e-4f;
            else if (tc.extreme_mode == 5)
                d = -0.0625f;
            unsigned short h = ncnn::float32_to_float16(d);
            *ptr++ = (unsigned char)(h & 0xff);
            *ptr++ = (unsigned char)(h >> 8);
        }
        weights.push_back(descales);
    }
    else if (k_quant)
    {
        ncnn::Mat descales(qt == 904 ? blocks * 2 : blocks, tc.N);
        ncnn::Mat rel_scales(tc.K / 16, tc.N, (size_t)1u);
        for (int n = 0; n < tc.N; n++)
        {
            float* dp = descales.row(n);
            for (int b = 0; b < blocks; b++)
            {
                if (qt == 904)
                {
                    dp[b * 2] = (tc.extreme_mode == 2 && n % 2 == 0) ? 0.f : ((b + 1) / 2048.f * (tc.extreme_mode == 5 ? -1.f : 1.f));
                    dp[b * 2 + 1] = (b + 2) / 1024.f;
                }
                else
                {
                    dp[b] = (tc.extreme_mode == 2 && n % 2 == 0) ? 0.f : (-(b + 1) / 16384.f);
                }
            }
            signed char* rp = rel_scales.row<signed char>(n);
            for (int g = 0; g < tc.K / 16; g++)
            {
                if (qt == 904)
                    rp[g] = (signed char)(rng.next() & 63);
                else
                    rp[g] = (signed char)(rng.range(-127, 127));
            }
        }
        weights.push_back(descales);
        weights.push_back(rel_scales);
    }
    else if (convrot)
    {
        ncnn::Mat descales(1, tc.N);
        ncnn::Mat rel_scales(tc.K / tc.weight_group_size, tc.N, (size_t)(tc.weight_scale_fp32 ? 4u : 1u));
        ncnn::Mat codebook(16);
        for (int i = 0; i < 16; i++)
            codebook[i] = (i - 7) * (i % 3 + 1.f);
        for (int n = 0; n < tc.N; n++)
        {
            descales[n] = (tc.extreme_mode == 2 && n % 2 == 0) ? 0.f : ((n + 1) / 1024.f * (tc.extreme_mode == 5 ? -1.f : 1.f));
            for (int g = 0; g < tc.K / tc.weight_group_size; g++)
            {
                if (tc.weight_scale_fp32)
                    rel_scales.row(n)[g] = (g % 3 == 0) ? 0.f : (g % 2 == 0 ? 1.5f : 16.f);
                else
                {
                    // valid FP8 E4M3 codes (avoid NaN 0x7f / 0xff)
                    static const unsigned char fp8_vals[] = {0x00, 0x38, 0x3c, 0x40, 0x48, 0x50, 0x58, 0x28};
                    rel_scales.row<unsigned char>(n)[g] = fp8_vals[(n + g) % 8];
                }
            }
        }
        weights.push_back(descales);
        weights.push_back(rel_scales);
        weights.push_back(codebook);
    }

    // Input A
    inputs.clear();
    ncnn::Mat A(tc.transA ? tc.M : tc.K, tc.transA ? tc.K : tc.M);
    for (int i = 0; i < tc.M; i++)
    {
        for (int k = 0; k < tc.K; k++)
        {
            float val = 0.f;
            if (tc.extreme_mode == 2 && i % 2 == 1)
            {
                val = 0.f;
            }
            else if (tc.extreme_mode == 3)
            {
                // Tiny subnormal / underflow stress (similar to #7447)
                val = (k % 2 == 0 ? 1.f : -1.f) * ((i % 2 == 0) ? 1e-38f : 1e-20f);
            }
            else if (tc.extreme_mode == 6)
            {
                // Sparse subnormal + zero: triggers 0.f * (127.f / 1e-38f) = 0.f * Inf = NaN if unguarded
                val = (k % 32 == 0) ? 1e-38f : 0.f;
            }
            else if (tc.extreme_mode == 4)
            {
                val = ((i + k) % 2 == 0 ? 1.f : -1.f) * 512.f;
            }
            else if (tc.extreme_mode == 1)
            {
                val = rng.uniform(-2.f, 2.f);
            }
            else
            {
                // Stable int8 grid to avoid tie-breaking noise between naive & optimized
                const float scale = (i == 1 && tc.M > 2) ? 0.f : (1.f / (128 << ((k / std::max(1, block_size)) % 3)));
                float v = (k % std::max(1, block_size) == 0) ? 127.f : (float)((i * 5 + k * 11) % 251 - 125);
                if (convrot)
                    v = (k % 16 == i % 16) ? ((k < 16 ? 127.f : 51.f) * 4.f) : 0.f;
                val = v * scale;
            }
            A.row(tc.transA ? k : i)[tc.transA ? i : k] = val;
        }
    }
    inputs.push_back(A);

    if (tc.constantC == 0 && tc.broadcast_type_C != -1)
    {
        inputs.push_back(make_C());
    }
}

static int run_layer_naive(const char* type, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
                           const std::vector<ncnn::Mat>& inputs, bool int8, ncnn::Mat& out, std::string& err)
{
    ncnn::Layer* op = ncnn::create_layer_naive(ncnn::layer_to_index(type));
    if (!op)
    {
        err = "create_layer_naive failed";
        return -1;
    }
    int r = op->load_param(pd);
    if (r != 0)
    {
        delete op;
        err = "naive load_param failed";
        return r;
    }
    VecModelBin mb(weights);
    r = op->load_model(mb);
    if (r != 0)
    {
        delete op;
        err = "naive load_model failed";
        return r;
    }
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    opt.use_int8_inference = int8;
    opt.use_vulkan_compute = false;

    r = op->create_pipeline(opt);
    if (r != 0)
    {
        delete op;
        err = "naive create_pipeline failed";
        return r;
    }

    if (op->one_blob_only)
    {
        r = op->forward(inputs[0], out, opt);
    }
    else
    {
        std::vector<ncnn::Mat> tops(1);
        r = op->forward(inputs, tops, opt);
        out = tops[0];
    }
    op->destroy_pipeline(opt);
    delete op;
    if (r != 0)
        err = "naive forward failed";
    return r;
}

static int run_layer_cfg(const char* type, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
                         const std::vector<ncnn::Mat>& inputs, const BackendCfg& cfg, int gpu_device,
                         ncnn::Mat& out, std::string& err)
{
    ncnn::Layer* op = ncnn::create_layer(ncnn::layer_to_index(type));
    if (!op)
    {
        err = "create_layer failed";
        return -1;
    }
#if NCNN_VULKAN
    ncnn::VulkanDevice* vkdev = nullptr;
    if (cfg.gpu)
    {
        vkdev = ncnn::get_gpu_device(gpu_device);
        op->vkdev = vkdev;
    }
#endif
    int r = op->load_param(pd);
    if (r != 0)
    {
        delete op;
        err = "load_param failed";
        return r;
    }
    VecModelBin mb(weights);
    r = op->load_model(mb);
    if (r != 0)
    {
        delete op;
        err = "load_model failed";
        return r;
    }

    ncnn::Option opt = cfg.opt;
    hunt::set_poison(hunt::POISON_NAN);
    hunt::PoisonAllocator palloc;
    opt.blob_allocator = &palloc;
    opt.workspace_allocator = &palloc;

    if (cfg.gpu)
    {
#if NCNN_VULKAN
        const ncnn::GpuInfo& info = vkdev->info;
        if (!info.support_fp16_packed()) opt.use_fp16_packed = false;
        if (!info.support_fp16_storage()) opt.use_fp16_storage = false;
        if (!info.support_fp16_arithmetic()) opt.use_fp16_arithmetic = false;
        if (!info.support_bf16_packed()) opt.use_bf16_packed = false;
        if (!info.support_bf16_storage()) opt.use_bf16_storage = false;
        if (!info.support_cooperative_matrix()) opt.use_cooperative_matrix = false;
        if (!info.support_subgroup_ops()) opt.use_subgroup_ops = false;
        if ((cfg.opt.use_fp16_storage && !opt.use_fp16_storage)
                || (cfg.opt.use_fp16_arithmetic && !opt.use_fp16_arithmetic)
                || (cfg.opt.use_bf16_storage && !opt.use_bf16_storage)
                || (cfg.opt.use_bf16_packed && !opt.use_bf16_packed))
        {
            delete op;
            return 233;
        }
#endif
        if (!op->support_vulkan)
        {
            delete op;
            return 233;
        }
    }

    r = op->create_pipeline(opt);
    if (r != 0)
    {
        delete op;
        err = "create_pipeline failed";
        return r;
    }

    if (!cfg.gpu)
    {
        std::vector<ncnn::Mat> ins(inputs.size());
        for (size_t i = 0; i < inputs.size(); i++)
        {
            ncnn::Mat m = inputs[i].clone();
            if (opt.use_fp16_storage && op->support_fp16_storage && m.elemsize == 4u)
            {
                ncnn::Mat tmp;
                ncnn::cast_float32_to_float16(m, tmp, opt);
                m = tmp;
            }
            else if (opt.use_bf16_storage && op->support_bf16_storage && m.elemsize == 4u)
            {
                ncnn::Mat tmp;
                ncnn::cast_float32_to_bfloat16(m, tmp, opt);
                m = tmp;
            }
            if (opt.use_packing_layout && op->support_packing && m.dims >= 2)
            {
                int elempack = 1;
                if (m.dims == 2)
                    elempack = m.h % 4 == 0 ? 4 : 1;
                ncnn::Mat tmp;
                ncnn::convert_packing(m, tmp, elempack, opt);
                m = tmp;
            }
            ins[i] = m;
        }
        ncnn::Mat raw_out;
        if (op->one_blob_only)
        {
            r = op->forward(ins[0], raw_out, opt);
        }
        else
        {
            std::vector<ncnn::Mat> tops(1);
            r = op->forward(ins, tops, opt);
            raw_out = tops[0];
        }
        if (r == 0)
        {
            if (raw_out.elempack > 1)
            {
                ncnn::Mat tmp;
                ncnn::convert_packing(raw_out, tmp, 1, opt);
                raw_out = tmp;
            }
            if (raw_out.elemsize == 2u)
            {
                ncnn::Option cast_opt = opt;
                cast_opt.blob_allocator = 0;
                cast_opt.workspace_allocator = 0;
                if (opt.use_fp16_storage && op->support_fp16_storage)
                    ncnn::cast_float16_to_float32(raw_out, out, cast_opt);
                else if (opt.use_bf16_storage && op->support_bf16_storage)
                    ncnn::cast_bfloat16_to_float32(raw_out, out, cast_opt);
                else
                    out = raw_out.clone();
            }
            else
            {
                out = raw_out.clone();
            }
        }
    }
#if NCNN_VULKAN
    else
    {
        ncnn::VkAllocator* blob_vkalloc = vkdev->acquire_blob_allocator();
        ncnn::VkAllocator* staging_vkalloc = vkdev->acquire_staging_allocator();
        opt.blob_vkallocator = blob_vkalloc;
        opt.workspace_vkallocator = blob_vkalloc;
        opt.staging_vkallocator = staging_vkalloc;

        {
            ncnn::VkTransfer cmd(vkdev);
            op->upload_model(cmd, opt);
            cmd.submit_and_wait();
        }

        std::vector<ncnn::VkMat> gpu_ins(inputs.size());
        std::vector<ncnn::VkMat> gpu_tops(1);
        ncnn::Mat raw_out;

        {
            ncnn::VkCompute cmd(vkdev);
            for (size_t i = 0; i < inputs.size(); i++)
            {
                cmd.record_upload(inputs[i], gpu_ins[i], opt);
            }
            if (op->one_blob_only)
                r = op->forward(gpu_ins[0], gpu_tops[0], cmd, opt);
            else
                r = op->forward(gpu_ins, gpu_tops, cmd, opt);
            if (r == 0)
                cmd.record_download(gpu_tops[0], raw_out, opt);
            if (r == 0)
                cmd.submit_and_wait();
        }

        if (r == 0)
        {
            if (raw_out.elempack > 1)
            {
                ncnn::Mat tmp;
                ncnn::convert_packing(raw_out, tmp, 1, opt);
                raw_out = tmp;
            }
            out = raw_out.clone();
        }

        gpu_ins.clear();
        gpu_tops.clear();
        vkdev->reclaim_blob_allocator(blob_vkalloc);
        vkdev->reclaim_staging_allocator(staging_vkalloc);
    }
#endif

    op->destroy_pipeline(opt);
    delete op;
    if (r != 0 && err.empty())
        err = "forward failed";
    return r;
}

static bool has_nonfinite(const ncnn::Mat& m)
{
    for (int q = 0; q < m.c; q++)
    {
        const ncnn::Mat ch = m.channel(q);
        for (int z = 0; z < ch.d; z++)
        {
            for (int y = 0; y < ch.h; y++)
            {
                const float* p = ch.depth(z).row(y);
                for (int x = 0; x < ch.w; x++)
                {
                    if (!isfinite(p[x]))
                        return true;
                }
            }
        }
    }
    return false;
}

static void check_diff(const ncnn::Mat& out, const ncnn::Mat& ref, double& max_abs, double& max_rel, long& nonfinite, bool& shape_ok)
{
    shape_ok = (out.dims == ref.dims && out.w == ref.w && out.h == ref.h && out.c == ref.c && out.d == ref.d);
    max_abs = 0.0;
    max_rel = 0.0;
    nonfinite = 0;
    if (!shape_ok)
        return;

    double ref_max = 0.0;
    for (int q = 0; q < ref.c; q++)
    {
        const ncnn::Mat rch = ref.channel(q);
        for (int z = 0; z < rch.d; z++)
        {
            for (int y = 0; y < rch.h; y++)
            {
                const float* rp = rch.depth(z).row(y);
                for (int x = 0; x < rch.w; x++)
                {
                    double rv = fabs((double)rp[x]);
                    if (isfinite(rv) && rv > ref_max)
                        ref_max = rv;
                }
            }
        }
    }
    double denom_floor = std::max(ref_max * 1e-3, 1e-6);
    for (int q = 0; q < ref.c; q++)
    {
        const ncnn::Mat och = out.channel(q);
        const ncnn::Mat rch = ref.channel(q);
        for (int z = 0; z < rch.d; z++)
        {
            for (int y = 0; y < rch.h; y++)
            {
                const float* op = och.depth(z).row(y);
                const float* rp = rch.depth(z).row(y);
                for (int x = 0; x < rch.w; x++)
                {
                    float ov = op[x];
                    float rv = rp[x];
                    if (!isfinite(ov) && isfinite(rv))
                    {
                        nonfinite++;
                        continue;
                    }
                    if (!isfinite(ov) && !isfinite(rv))
                        continue;
                    double d = fabs((double)ov - (double)rv);
                    if (d > max_abs)
                        max_abs = d;
                    double rel = d / (fabs((double)rv) + denom_floor);
                    if (rel > max_rel)
                        max_rel = rel;
                }
            }
        }
    }
}

static std::vector<GemmCase> build_gemm_cases(const std::string& mode)
{
    std::vector<GemmCase> cases;
    auto want = [&](const char* m) { return mode == "all" || mode == m; };

    // 1. Block W4A8 (420/421/422/430/431/432) + cross-check 400/600/800
    if (want("w4a8"))
    {
        const int terms[] = {420, 421, 422, 430, 431, 432, 400, 600, 800};
        const int shapes[][3] = {
            {1, 1, 1}, {1, 7, 32}, {2, 3, 35}, {3, 5, 48}, {4, 8, 64},
            {5, 9, 67}, {7, 12, 96}, {8, 15, 128}, {9, 16, 131},
            {15, 17, 256}, {16, 31, 288}, {17, 33, 304}, {33, 65, 512}
        };
        for (size_t ti = 0; ti < sizeof(terms) / sizeof(terms[0]); ti++)
        {
            int qt = terms[ti];
            for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++)
            {
                if (si >= 6 && (qt == 400 || qt == 600 || qt == 800))
                    continue;
                GemmCase c{};
                c.tag = "w4a8";
                c.quantize_term = qt;
                c.M = shapes[si][0];
                c.N = shapes[si][1];
                c.K = shapes[si][2];
                c.transA = (int)(si % 2);
                c.output_transpose = (int)((si / 2) % 2);
                c.constantC = (si % 3 == 0) ? 1 : 0;
                c.broadcast_type_C = (int)((si % 6) - 1); // -1,0,1,2,3,4
                c.output_N1M = (si % 5 == 0) ? 1 : 0;
                c.output_elemtype = (si % 4 == 0) ? 1 : 0;
                c.alpha = (si % 2 == 0) ? 0.5f : 1.0f;
                c.beta = (si % 2 == 0) ? 2.0f : 1.0f;
                c.extreme_mode = 0;
                cases.push_back(c);
            }
        }
    }

    // 2. GGUF Q4_0 (903) and Q8_0 (900)
    if (want("q4_0"))
    {
        const int terms[] = {903, 900};
        const int shapes[][3] = {
            {1, 1, 32}, {1, 7, 64}, {1, 37, 96}, {2, 9, 128}, {3, 15, 224},
            {4, 16, 256}, {5, 17, 288}, {7, 31, 320}, {8, 33, 512},
            {12, 19, 544}, {15, 7, 256}, {16, 32, 256}, {17, 65, 512}, {33, 23, 288}
        };
        for (int qt : terms)
        {
            for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++)
            {
                if (qt == 900 && si >= 7)
                    continue;
                GemmCase c{};
                c.tag = (qt == 903) ? "q4_0" : "q8_0";
                c.quantize_term = qt;
                c.M = shapes[si][0];
                c.N = shapes[si][1];
                c.K = shapes[si][2];
                c.transA = (int)(si % 2);
                c.output_transpose = (int)((si / 2) % 2);
                c.constantC = (si % 3 == 0) ? 1 : 0;
                c.broadcast_type_C = (int)((si % 6) - 1);
                c.output_N1M = (si % 7 == 0) ? 1 : 0;
                c.output_elemtype = (si % 5 == 0) ? 1 : 0;
                c.alpha = (si % 2 == 0) ? 0.5f : 1.f;
                c.beta = (si % 2 == 0) ? 2.f : 1.f;
                cases.push_back(c);
            }
        }
    }

    // 3. GGUF Q4_K (904) - K % 32 == 0, partial blocks < 256 and > 256
    if (want("q4_k"))
    {
        const int shapes[][3] = {
            {1, 1, 32}, {1, 7, 32}, {1, 13, 64}, {2, 9, 96}, {3, 15, 128},
            {4, 16, 224}, {5, 17, 256}, {7, 9, 288}, {8, 31, 320}, {9, 33, 416},
            {12, 19, 512}, {15, 9, 544}, {16, 16, 512}, {17, 13, 288}, {31, 23, 288}, {33, 65, 544}
        };
        for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++)
        {
            GemmCase c{};
            c.tag = "q4_k";
            c.quantize_term = 904;
            c.M = shapes[si][0];
            c.N = shapes[si][1];
            c.K = shapes[si][2];
            c.transA = (int)(si % 2);
            c.output_transpose = (int)((si / 2) % 2);
            c.constantC = (si % 3 == 0) ? 1 : 0;
            c.broadcast_type_C = (int)((si % 6) - 1);
            c.output_N1M = (si % 7 == 0) ? 1 : 0;
            c.output_elemtype = (si % 5 == 0) ? 1 : 0;
            c.alpha = (si % 2 == 0) ? 0.5f : 1.f;
            c.beta = (si % 2 == 0) ? 2.f : 1.f;
            cases.push_back(c);
        }
    }

    // 4. GGUF Q6_K (905) - K % 16 == 0, partial blocks
    if (want("q6_k"))
    {
        const int shapes[][3] = {
            {1, 1, 16}, {1, 7, 16}, {1, 11, 32}, {2, 9, 48}, {3, 15, 64},
            {4, 16, 96}, {5, 17, 128}, {7, 9, 240}, {8, 31, 256}, {9, 33, 272},
            {10, 11, 272}, {12, 19, 304}, {15, 9, 512}, {16, 16, 512}, {17, 23, 528}, {33, 65, 544}
        };
        for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++)
        {
            GemmCase c{};
            c.tag = "q6_k";
            c.quantize_term = 905;
            c.M = shapes[si][0];
            c.N = shapes[si][1];
            c.K = shapes[si][2];
            c.transA = (int)(si % 2);
            c.output_transpose = (int)((si / 2) % 2);
            c.constantC = (si % 3 == 0) ? 1 : 0;
            c.broadcast_type_C = (int)((si % 6) - 1);
            c.output_N1M = (si % 7 == 0) ? 1 : 0;
            c.output_elemtype = (si % 5 == 0) ? 1 : 0;
            c.alpha = (si % 2 == 0) ? 0.5f : 1.f;
            c.beta = (si % 2 == 0) ? 2.f : 1.f;
            cases.push_back(c);
        }
    }

    // 5. ConvRot codebook (906 W4A8, 907 W4 FP)
    if (want("convrot"))
    {
        struct CrCfg { int qt, M, N, K, rot, grp, fp32; };
        const CrCfg cfgs[] = {
            {906, 1, 1, 16, 4, 4, 0},
            {906, 1, 7, 32, 16, 16, 0},
            {906, 3, 7, 48, 16, 4, 0},
            {906, 5, 9, 64, 16, 8, 1},
            {906, 7, 15, 64, 64, 16, 0},
            {906, 8, 16, 128, 16, 32, 1},
            {906, 16, 16, 256, 16, 16, 0},
            {906, 16, 19, 256, 16, 32, 1},
            {906, 17, 33, 256, 64, 16, 0},
            {906, 33, 65, 512, 16, 16, 1},
            {907, 1, 7, 32, 16, 16, 0},
            {907, 3, 11, 48, 16, 8, 1},
            {907, 9, 11, 64, 16, 16, 0},
            {907, 9, 11, 64, 64, 8, 1},
            {907, 16, 19, 256, 16, 32, 1},
            {907, 17, 31, 256, 16, 16, 0}
        };
        for (size_t si = 0; si < sizeof(cfgs) / sizeof(cfgs[0]); si++)
        {
            GemmCase c{};
            c.tag = (cfgs[si].qt == 906) ? "convrot906" : "convrot907";
            c.quantize_term = cfgs[si].qt;
            c.M = cfgs[si].M;
            c.N = cfgs[si].N;
            c.K = cfgs[si].K;
            c.weight_rotation = cfgs[si].rot;
            c.weight_group_size = cfgs[si].grp;
            c.weight_scale_fp32 = cfgs[si].fp32;
            c.transA = (int)(si % 2);
            c.output_transpose = (int)((si / 2) % 2);
            c.constantC = (si % 3 == 0) ? 1 : 0;
            c.broadcast_type_C = (int)((si % 6) - 1);
            c.alpha = (si % 2 == 0) ? 0.5f : 1.f;
            c.beta = (si % 2 == 0) ? 2.f : 1.f;
            cases.push_back(c);
        }
    }

    // 6. Extreme numeric cases (all-zero, subnormals, large values, negative scales, random float, sparse subnormal+zero)
    if (want("extreme"))
    {
        const int terms[] = {420, 430, 903, 904, 905, 906, 907};
        for (int qt : terms)
        {
            for (int em = 1; em <= 6; em++)
            {
                GemmCase c{};
                c.tag = "extreme";
                c.quantize_term = qt;
                c.M = 9;
                c.N = 13;
                c.K = (qt == 905) ? 272 : 288;
                if (qt == 906 || qt == 907)
                {
                    c.K = 64;
                    c.weight_rotation = 16;
                    c.weight_group_size = 16;
                    c.weight_scale_fp32 = em % 2;
                }
                c.transA = em % 2;
                c.output_transpose = (em / 2) % 2;
                c.constantC = 1;
                c.broadcast_type_C = 4;
                c.alpha = 1.f;
                c.beta = 1.f;
                c.extreme_mode = em;
                cases.push_back(c);
            }
        }
    }

    return cases;
}

static int run_embed_tests(bool verbose)
{
    int fails = 0;
    const int terms[] = {900, 903, 904, 905};
    const int dims_q32[] = {32, 64, 96, 128, 224, 256, 288, 320, 512, 544};
    const int dims_q16[] = {16, 32, 48, 64, 240, 256, 272, 304, 512, 528};

    Rng rng(0x14e4bedull);
    for (int term : terms)
    {
        const int* dims = (term == 905) ? dims_q16 : dims_q32;
        const size_t ndims = (term == 905) ? (sizeof(dims_q16) / sizeof(dims_q16[0])) : (sizeof(dims_q32) / sizeof(dims_q32[0]));
        const bool k_quant = (term == 904 || term == 905);
        const int block_size = k_quant ? 256 : 32;
        const int weight_bits = (term == 900) ? 8 : (term == 905 ? 6 : 4);

        for (size_t di = 0; di < ndims; di++)
        {
            const int num_output = dims[di];
            const int input_dim = 5;
            const int bias = (int)(di % 2);
            const int block_count = (num_output - 1) / block_size + 1;
            const int weight_size = num_output * input_dim;

            ncnn::ParamDict pd;
            pd.set(0, num_output);
            pd.set(1, input_dim);
            pd.set(2, bias);
            pd.set(3, weight_size);
            pd.set(18, term);

            std::vector<ncnn::Mat> weights(2 + bias + (k_quant ? 1 : 0));
            weights[0].create(weight_size * weight_bits / 8, (size_t)1u);
            unsigned char* wp = weights[0];
            for (size_t i = 0; i < weights[0].total(); i++)
                wp[i] = (unsigned char)(rng.next() & 0xffu);

            if (bias)
            {
                weights[1].create(num_output);
                for (int i = 0; i < num_output; i++)
                    weights[1][i] = rng.uniform(-1.f, 1.f);
            }
            ncnn::Mat& descales = weights[1 + bias];
            if (k_quant)
            {
                descales.create(input_dim * block_count * (term == 904 ? 2 : 1));
                for (size_t i = 0; i < descales.total(); i++)
                    descales[i] = (i % 4 == 0) ? 0.f : rng.uniform(-0.25f, 0.25f);
                weights.back().create(weight_size / 16, (size_t)1u);
                signed char* rp = weights.back();
                for (int i = 0; i < weight_size / 16; i++)
                    rp[i] = (signed char)(term == 904 ? (rng.next() & 63) : rng.range(-127, 127));
            }
            else
            {
                descales.create(input_dim * block_count * 2, (size_t)1u);
                unsigned char* ptr = descales;
                for (int i = 0; i < input_dim * block_count; i++)
                {
                    float d = (i % 5 == 0) ? 0.f : rng.uniform(-0.5f, 0.5f);
                    unsigned short h = ncnn::float32_to_float16(d);
                    *ptr++ = (unsigned char)(h & 0xff);
                    *ptr++ = (unsigned char)(h >> 8);
                }
            }

            // Include negative, zero, valid, and out-of-bounds token indices
            ncnn::Mat tokens(7);
            int* tp = tokens;
            tp[0] = -100;
            tp[1] = -1;
            tp[2] = 0;
            tp[3] = 2;
            tp[4] = input_dim - 1;
            tp[5] = input_dim;
            tp[6] = 999999;

            std::vector<ncnn::Mat> ins(1, tokens);
            ncnn::Mat ref;
            std::string err;
            if (run_layer_naive("Embed", pd, weights, ins, false, ref, err) != 0)
            {
                fprintf(stderr, "FAIL embed naive term=%d num_output=%d bias=%d: %s\n", term, num_output, bias, err.c_str());
                fails++;
                continue;
            }

            // Test CPU optimized with packing=0/1, fp16, bf16, threads=1/4
            struct EmbedCfg { const char* name; bool pack; bool fp16; bool bf16; int threads; };
            const EmbedCfg ecfgs[] = {
                {"c32-p0-t1", false, false, false, 1},
                {"c32-p1-t1", true, false, false, 1},
                {"c32-p1-t4", true, false, false, 4},
                {"c16s-p1-t2", true, true, false, 2},
                {"cbf16-p1-t2", true, false, true, 2}
            };
            for (const auto& ec : ecfgs)
            {
                BackendCfg bc{};
                bc.name = ec.name;
                bc.gpu = false;
                bc.opt.num_threads = ec.threads;
                bc.opt.use_packing_layout = ec.pack;
                bc.opt.use_fp16_packed = ec.fp16;
                bc.opt.use_fp16_storage = ec.fp16;
                bc.opt.use_bf16_packed = ec.bf16;
                bc.opt.use_bf16_storage = ec.bf16;
                ncnn::Mat out;
                int r = run_layer_cfg("Embed", pd, weights, ins, bc, 0, out, err);
                if (r != 0)
                {
                    fprintf(stderr, "FAIL embed %s term=%d num_output=%d bias=%d: %s\n", ec.name, term, num_output, bias, err.c_str());
                    fails++;
                    continue;
                }
                double max_abs = 0, max_rel = 0;
                long nonfinite = 0;
                bool shape_ok = false;
                check_diff(out, ref, max_abs, max_rel, nonfinite, shape_ok);
                double tol = ec.bf16 ? 0.05 : (ec.fp16 ? 0.01 : 1e-4);
                if (!shape_ok || nonfinite > 0 || (max_abs > tol && max_rel > tol))
                {
                    fprintf(stderr, "FAIL embed %s term=%d num_output=%d bias=%d shape_ok=%d nonfinite=%ld max_abs=%.6g max_rel=%.6g\n",
                            ec.name, term, num_output, bias, shape_ok, nonfinite, max_abs, max_rel);
                    fails++;
                }
                else if (verbose)
                {
                    printf("OK embed %s term=%d num_output=%d max_abs=%.6g\n", ec.name, term, num_output, max_abs);
                }
            }
        }
    }
    return fails;
}

static int run_invalid_param_tests()
{
    int fails = 0;
    auto expect_reject_gemm = [&](const char* desc, int qt, int N, int K, int rot, int grp, int fp32) {
        ncnn::ParamDict pd;
        pd.set(3, 1);
        pd.set(5, 1);
        pd.set(6, 1);
        pd.set(8, N);
        pd.set(9, K);
        pd.set(10, -1);
        pd.set(18, qt);
        if (rot) pd.set(23, rot);
        if (grp) pd.set(24, grp);
        if (fp32) pd.set(25, fp32);
        ncnn::Layer* op = ncnn::create_layer(ncnn::layer_to_index("Gemm"));
        int r = op->load_param(pd);
        delete op;
        if (r == 0)
        {
            fprintf(stderr, "FAIL invalid Gemm accepted: %s (qt=%d N=%d K=%d rot=%d grp=%d fp32=%d)\n", desc, qt, N, K, rot, grp, fp32);
            fails++;
        }
    };

    expect_reject_gemm("q4_0 unaligned K=17", 903, 8, 17, 0, 0, 0);
    expect_reject_gemm("q4_0 unaligned K=31", 903, 8, 31, 0, 0, 0);
    expect_reject_gemm("q4_k unaligned K=16", 904, 8, 16, 0, 0, 0);
    expect_reject_gemm("q4_k unaligned K=48", 904, 8, 48, 0, 0, 0);
    expect_reject_gemm("q6_k unaligned K=15", 905, 8, 15, 0, 0, 0);
    expect_reject_gemm("q6_k unaligned K=24", 905, 8, 24, 0, 0, 0);
    expect_reject_gemm("convrot missing rot", 906, 8, 32, 0, 16, 0);
    expect_reject_gemm("convrot bad rot=8", 906, 8, 32, 8, 16, 0);
    expect_reject_gemm("convrot bad grp=12", 906, 8, 48, 16, 12, 0);
    expect_reject_gemm("convrot bad fp32=2", 906, 8, 32, 16, 16, 2);
    expect_reject_gemm("convrot K=24", 907, 8, 24, 4, 4, 0);
    expect_reject_gemm("zero K", 904, 8, 0, 0, 0, 0);
    expect_reject_gemm("negative N", 904, -4, 32, 0, 0, 0);

    // Invalid Embed params
    auto expect_reject_embed = [&](const char* desc, int qt, int num_output, int input_dim) {
        ncnn::ParamDict pd;
        pd.set(0, num_output);
        pd.set(1, input_dim);
        pd.set(2, 0);
        pd.set(3, num_output * input_dim);
        pd.set(18, qt);
        ncnn::Layer* op = ncnn::create_layer(ncnn::layer_to_index("Embed"));
        int r = op->load_param(pd);
        delete op;
        if (r == 0)
        {
            fprintf(stderr, "FAIL invalid Embed accepted: %s (qt=%d num_output=%d input_dim=%d)\n", desc, qt, num_output, input_dim);
            fails++;
        }
    };
    expect_reject_embed("embed q4_0 unaligned 16", 903, 16, 4);
    expect_reject_embed("embed q4_k unaligned 48", 904, 48, 4);
    expect_reject_embed("embed q6_k unaligned 24", 905, 24, 4);
    expect_reject_embed("embed convrot unsupported 906", 906, 32, 4);

    return fails;
}

} // namespace

int main(int argc, char** argv)
{
    bool run_cpu = true;
    bool run_gpu = false;
    bool full_matrix = true;
    bool verbose = false;
    std::string mode = "all";
    std::string gpu_want = "any";

    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "--cpu-only") { run_cpu = true; run_gpu = false; }
        else if (a == "--gpu-only") { run_cpu = false; run_gpu = true; }
        else if (a == "--gpu") { run_gpu = true; }
        else if (a == "--fast") { full_matrix = false; }
        else if (a == "--verbose") { verbose = true; }
        else if (a == "--mode" && i + 1 < argc) { mode = argv[++i]; }
        else if (a == "--gpu-device" && i + 1 < argc) { gpu_want = argv[++i]; run_gpu = true; }
    }

    int gpu_device = 0;
#if NCNN_VULKAN
    if (run_gpu)
    {
        ncnn::create_gpu_instance();
        std::string desc;
        gpu_device = hunt::pick_gpu(gpu_want, desc);
        if (gpu_device < 0)
        {
            fprintf(stderr, "ERROR: no matching Vulkan GPU for '%s'\n", gpu_want.c_str());
            ncnn::destroy_gpu_instance();
            return 2;
        }
        printf("Vulkan GPU selected: [%d] %s\n", gpu_device, desc.c_str());
    }
#else
    if (run_gpu)
    {
        fprintf(stderr, "WARNING: built without NCNN_VULKAN, disabling GPU tests\n");
        run_gpu = false;
    }
#endif

    int total_runs = 0;
    int total_skips = 0;
    int total_fails = 0;

    if (mode == "all" || mode == "invalid")
    {
        int f = run_invalid_param_tests();
        total_fails += f;
        printf("[invalid] fails=%d\n", f);
    }

    if (mode == "all" || mode == "embed")
    {
        int f = run_embed_tests(verbose);
        total_fails += f;
        printf("[embed] fails=%d\n", f);
    }

    if (mode != "embed" && mode != "invalid")
    {
        std::vector<GemmCase> cases = build_gemm_cases(mode);
        std::vector<BackendCfg> cfgs = build_configs(run_cpu, run_gpu, full_matrix);
        printf("Running %zu Gemm cases x %zu backend configs...\n", cases.size(), cfgs.size());

        for (size_t ci = 0; ci < cases.size(); ci++)
        {
            const GemmCase& tc = cases[ci];
            ncnn::ParamDict pd;
            std::vector<ncnn::Mat> weights;
            std::vector<ncnn::Mat> inputs;
            build_gemm_case_data(tc, 0x14000000ull + ci * 1315423911ull, pd, weights, inputs);

            ncnn::Mat ref_fp, ref_i8;
            std::string err;
            int rfp = run_layer_naive("Gemm", pd, weights, inputs, false, ref_fp, err);
            if (rfp != 0)
            {
                fprintf(stderr, "FAIL naive-fp %s qt=%d M=%d N=%d K=%d: %s\n", tc.tag.c_str(), tc.quantize_term, tc.M, tc.N, tc.K, err.c_str());
                total_fails++;
                continue;
            }
            int ri8 = run_layer_naive("Gemm", pd, weights, inputs, true, ref_i8, err);
            if (ri8 != 0)
            {
                fprintf(stderr, "FAIL naive-i8 %s qt=%d M=%d N=%d K=%d: %s\n", tc.tag.c_str(), tc.quantize_term, tc.M, tc.N, tc.K, err.c_str());
                total_fails++;
                continue;
            }

            if (has_nonfinite(ref_fp) || has_nonfinite(ref_i8))
            {
                fprintf(stderr, "FAIL naive nonfinite %s qt=%d M=%d N=%d K=%d extreme=%d (fp=%d i8=%d)\n",
                        tc.tag.c_str(), tc.quantize_term, tc.M, tc.N, tc.K, tc.extreme_mode,
                        (int)has_nonfinite(ref_fp), (int)has_nonfinite(ref_i8));
                total_fails++;
            }

            for (const auto& cfg : cfgs)
            {
                ncnn::Mat out;
                err.clear();
                int r = run_layer_cfg("Gemm", pd, weights, inputs, cfg, gpu_device, out, err);
                if (r == 233)
                {
                    total_skips++;
                    continue;
                }
                total_runs++;
                if (r != 0)
                {
                    fprintf(stderr, "FAIL run %s cfg=%s qt=%d M=%d N=%d K=%d tA=%d oT=%d cC=%d bC=%d rot=%d grp=%d fp32=%d em=%d: %s (r=%d)\n",
                            tc.tag.c_str(), cfg.name.c_str(), tc.quantize_term, tc.M, tc.N, tc.K,
                            tc.transA, tc.output_transpose, tc.constantC, tc.broadcast_type_C,
                            tc.weight_rotation, tc.weight_group_size, tc.weight_scale_fp32, tc.extreme_mode, err.c_str(), r);
                    total_fails++;
                    continue;
                }

                const ncnn::Mat& ref = cfg.int8 ? ref_i8 : ref_fp;
                double max_abs = 0, max_rel = 0;
                long nonfinite = 0;
                bool shape_ok = false;
                check_diff(out, ref, max_abs, max_rel, nonfinite, shape_ok);

                // Tight tolerance for exact FP32/INT8 paths, looser for FP16/BF16 storage or extreme random floats
                double tol_abs = 1e-3;
                double tol_rel = 1e-3;
                if (cfg.bf16_in) { tol_abs = 0.05; tol_rel = 0.03; }
                else if (cfg.fp16_in) { tol_abs = 0.02; tol_rel = 0.015; }
                if (tc.extreme_mode == 1)
                {
                    // random float activations can sit on int8 rounding ties between GPU roundEven & CPU round
                    tol_abs = cfg.int8 ? 0.15 : (cfg.fp16_in || cfg.bf16_in ? 0.05 : 1e-3);
                    tol_rel = cfg.int8 ? 0.05 : (cfg.fp16_in || cfg.bf16_in ? 0.03 : 1e-3);
                }
                else if (tc.extreme_mode == 4)
                {
                    // large values: fp16 storage can overflow to inf, only check fp32/bf16
                    if (cfg.fp16_in) continue;
                    tol_rel = 0.02;
                    tol_abs = 1e9; // rely on relative error for large values
                }

                bool bad = !shape_ok || nonfinite > 0 || (max_abs > tol_abs && max_rel > tol_rel);
                if (bad)
                {
                    fprintf(stderr, "DIFF %s cfg=%s qt=%d M=%d N=%d K=%d tA=%d oT=%d cC=%d bC=%d N1M=%d oET=%d rot=%d grp=%d fp32=%d em=%d | shape_ok=%d nonfinite=%ld max_abs=%.6g max_rel=%.6g\n",
                            tc.tag.c_str(), cfg.name.c_str(), tc.quantize_term, tc.M, tc.N, tc.K,
                            tc.transA, tc.output_transpose, tc.constantC, tc.broadcast_type_C, tc.output_N1M, tc.output_elemtype,
                            tc.weight_rotation, tc.weight_group_size, tc.weight_scale_fp32, tc.extreme_mode,
                            shape_ok, nonfinite, max_abs, max_rel);
                    total_fails++;
                }
                else if (verbose)
                {
                    printf("OK %s cfg=%s qt=%d M=%d N=%d K=%d max_abs=%.6g max_rel=%.6g\n",
                           tc.tag.c_str(), cfg.name.c_str(), tc.quantize_term, tc.M, tc.N, tc.K, max_abs, max_rel);
                }
            }
        }
    }

#if NCNN_VULKAN
    if (run_gpu)
        ncnn::destroy_gpu_instance();
#endif

    printf("SUMMARY: runs=%d skips=%d fails=%d\n", total_runs, total_skips, total_fails);
    return total_fails > 0 ? 1 : 0;
}
