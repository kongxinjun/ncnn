// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Round 13 Framework 1A: GGUF Q8_0 / DiT weight quantization (#7317) differential fuzzer
// Covers Gemm (quantize_term 900/901/902, 400/600/800 block quant, ConvRot, W8A8 vs FP)
// and Embed (quantize_term 900) against FP64 reference across CPU (naive, fp32, pack0/1,
// fp16s, fp16sa, bf16s, int8=0/1, threads=1/4) and Vulkan (g32, g16p, g16s, g16sa, gbf16,
// cm0, sg0, shm0, int8=0/1) with memory poisoning.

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
        (void)w;
        (void)h;
        (void)type;
        if (idx >= weights.size())
            return ncnn::Mat();
        return weights[idx++].clone();
    }

private:
    const std::vector<ncnn::Mat>& weights;
    mutable size_t idx;
};

static int convrot_sign(int i, int j, int group)
{
    int sign = 1;
    for (int g = group; g > 1; g /= 4)
    {
        if (i % 4 + j % 4 == 3)
            sign = -sign;
        i /= 4;
        j /= 4;
    }
    return sign;
}

static void pack_int4(const std::vector<signed char>& q, int K, int N, ncnn::Mat& out)
{
    const int row_bytes = (K * 4 + 7) / 8;
    out.create(row_bytes, N, (size_t)1u);
    memset(out.data, 0, out.total() * out.elemsize);
    for (int n = 0; n < N; n++)
    {
        unsigned char* p = out.row<unsigned char>(n);
        for (int k = 0; k < K; k++)
        {
            unsigned char v = (unsigned char)(q[(size_t)n * K + k] & 0xf);
            if (k & 1)
                p[k / 2] |= (unsigned char)(v << 4);
            else
                p[k / 2] |= v;
        }
    }
}

static void pack_int6(const std::vector<signed char>& q, int K, int N, ncnn::Mat& out)
{
    const int row_bytes = (K * 6 + 7) / 8;
    out.create(row_bytes, N, (size_t)1u);
    memset(out.data, 0, out.total() * out.elemsize);
    for (int n = 0; n < N; n++)
    {
        unsigned char* p = out.row<unsigned char>(n);
        for (int k = 0; k < K; k++)
        {
            unsigned int v = (unsigned int)(q[(size_t)n * K + k] & 0x3f);
            size_t bit = (size_t)k * 6;
            size_t byte = bit / 8;
            int shift = (int)(bit % 8);
            p[byte] |= (unsigned char)(v << shift);
            if (shift > 2)
                p[byte + 1] |= (unsigned char)(v >> (8 - shift));
        }
    }
}

struct BackendCfg
{
    std::string name;
    bool gpu;
    ncnn::Option opt;
    int threads;
    bool fp16_in;
    bool bf16_in;
    bool w8a8;
};

static std::vector<BackendCfg> build_configs(bool run_cpu, bool run_gpu)
{
    std::vector<BackendCfg> cfgs;
    auto add_cpu = [&](const char* name, bool pack, bool fp16p, bool fp16s, bool fp16a, bool bf16, bool int8, int threads) {
        BackendCfg c;
        c.name = name;
        c.gpu = false;
        c.threads = threads;
        c.fp16_in = fp16s;
        c.bf16_in = bf16;
        c.w8a8 = int8;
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
        add_cpu("c32-fp", true, false, false, false, false, false, 1);
        add_cpu("c32-i8", true, false, false, false, false, true, 1);
        add_cpu("c32p0-i8", false, false, false, false, false, true, 1);
        add_cpu("c32-i8-t4", true, false, false, false, false, true, 4);
        add_cpu("c16s-fp", true, true, true, false, false, false, 1);
        add_cpu("c16s-i8", true, true, true, false, false, true, 1);
        add_cpu("c16sa-fp", true, true, true, true, false, false, 1);
        add_cpu("c16sa-i8", true, true, true, true, false, true, 1);
        add_cpu("cbf16-fp", true, false, false, false, true, false, 1);
        add_cpu("cbf16-i8", true, false, false, false, true, true, 1);
        add_cpu("cbf16-i8-t4", true, false, false, false, true, true, 4);
    }

#if NCNN_VULKAN
    auto add_gpu = [&](const char* name, bool pack, bool fp16p, bool fp16s, bool fp16a, bool bf16, bool int8, bool cm, bool sg) {
        BackendCfg c;
        c.name = name;
        c.gpu = true;
        c.threads = 1;
        c.fp16_in = fp16s;
        c.bf16_in = bf16;
        c.w8a8 = int8;
        c.opt.use_vulkan_compute = true;
        c.opt.use_packing_layout = pack;
        c.opt.use_fp16_packed = fp16p;
        c.opt.use_fp16_storage = fp16s;
        c.opt.use_fp16_arithmetic = fp16a;
        c.opt.use_bf16_packed = bf16;
        c.opt.use_bf16_storage = bf16;
        c.opt.use_int8_inference = int8;
        c.opt.use_cooperative_matrix = cm;
        c.opt.use_subgroup_ops = sg;
        cfgs.push_back(c);
    };

    if (run_gpu)
    {
        add_gpu("g32-fp", true, false, false, false, false, false, true, true);
        add_gpu("g32-i8", true, false, false, false, false, true, true, true);
        add_gpu("g32p0-i8", false, false, false, false, false, true, true, true);
        add_gpu("g16p-i8", true, true, false, false, false, true, true, true);
        add_gpu("g16s-fp", true, true, true, false, false, false, true, true);
        add_gpu("g16s-i8", true, true, true, false, false, true, true, true);
        add_gpu("g16sa-fp", true, true, true, true, false, false, true, true);
        add_gpu("g16sa-i8", true, true, true, true, false, true, true, true);
        add_gpu("g16sa-i8-cm0", true, true, true, true, false, true, false, true);
        add_gpu("g16sa-i8-sg0", true, true, true, true, false, true, true, false);
        add_gpu("gbf16-fp", true, false, false, false, true, false, true, true);
        add_gpu("gbf16-i8", true, false, false, false, true, true, true, true);
    }
#else
    (void)run_gpu;
#endif
    return cfgs;
}

static int run_layer_cfg(const char* layer_type, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
                         const ncnn::Mat& in_fp32, const BackendCfg& cfg, int gpu_dev, ncnn::Mat& out_fp32, std::string& err)
{
    int type_idx = ncnn::layer_to_index(layer_type);
    if (type_idx < 0)
    {
        err = "unknown layer";
        return -1;
    }

    ncnn::Option opt = cfg.opt;
    hunt::set_poison(hunt::POISON_NAN);
    hunt::PoisonAllocator blob_alloc;
    hunt::PoisonAllocator ws_alloc;
    opt.blob_allocator = &blob_alloc;
    opt.workspace_allocator = &ws_alloc;

#if NCNN_VULKAN
    if (cfg.gpu)
    {
        ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(gpu_dev);
        if (!vkdev)
        {
            err = "no vkdev";
            return 233;
        }
        ncnn::Layer* op = ncnn::create_layer_vulkan(type_idx);
        if (!op)
            return 233;
        op->vkdev = vkdev;
        if (op->load_param(pd) != 0)
        {
            delete op;
            return 233;
        }
        VecModelBin mb(weights);
        if (op->load_model(mb) != 0)
        {
            delete op;
            err = "load_model failed";
            return -2;
        }
        ncnn::VkAllocator* vba = vkdev->acquire_blob_allocator();
        ncnn::VkAllocator* vsa = vkdev->acquire_staging_allocator();
        opt.blob_vkallocator = vba;
        opt.workspace_vkallocator = vba;
        opt.staging_vkallocator = vsa;

        if (!op->support_vulkan)
        {
            vkdev->reclaim_blob_allocator(vba);
            vkdev->reclaim_staging_allocator(vsa);
            delete op;
            return 233;
        }
        if (op->create_pipeline(opt) != 0)
        {
            vkdev->reclaim_blob_allocator(vba);
            vkdev->reclaim_staging_allocator(vsa);
            delete op;
            err = "create_pipeline failed";
            return -3;
        }

        ncnn::VkTransfer cmd_up(vkdev);
        ncnn::Option opt_up = opt;
        opt_up.blob_vkallocator = vba;
        opt_up.workspace_vkallocator = vba;
        opt_up.staging_vkallocator = vsa;
        op->upload_model(cmd_up, opt_up);
        cmd_up.submit_and_wait();

        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat in_gpu;
        ncnn::Mat in_packed;
        if (op->support_packing && opt.use_packing_layout)
        {
            int dst_ep = 1;
            int elemcount = in_fp32.dims == 1 ? in_fp32.w : (in_fp32.dims == 2 ? in_fp32.h : in_fp32.c);
            if (elemcount % 4 == 0)
                dst_ep = 4;
            ncnn::convert_packing(in_fp32, in_packed, dst_ep, opt);
        }
        else
        {
            in_packed = in_fp32.clone();
        }
        cmd.record_upload(in_packed, in_gpu, opt);

        ncnn::VkMat out_gpu;
        int fret = 0;
        if (op->one_blob_only)
            fret = op->forward(in_gpu, out_gpu, cmd, opt);
        else
        {
            std::vector<ncnn::VkMat> b(1, in_gpu), t(1);
            fret = op->forward(b, t, cmd, opt);
            out_gpu = t[0];
        }
        if (fret != 0)
        {
            op->destroy_pipeline(opt);
            vkdev->reclaim_blob_allocator(vba);
            vkdev->reclaim_staging_allocator(vsa);
            delete op;
            err = "vk forward failed";
            return -4;
        }

        ncnn::Mat out_host;
        cmd.record_download(out_gpu, out_host, opt);
        cmd.submit_and_wait();

        ncnn::convert_packing(out_host, out_fp32, 1, opt);
        op->destroy_pipeline(opt);
        vkdev->reclaim_blob_allocator(vba);
        vkdev->reclaim_staging_allocator(vsa);
        delete op;
        return 0;
    }
#else
    (void)gpu_dev;
#endif

    ncnn::Layer* op = ncnn::create_layer_cpu(type_idx);
    if (!op)
        return 233;
    if (op->load_param(pd) != 0)
    {
        delete op;
        return 233;
    }
    VecModelBin mb(weights);
    if (op->load_model(mb) != 0)
    {
        delete op;
        err = "cpu load_model failed";
        return -2;
    }
    if (op->create_pipeline(opt) != 0)
    {
        delete op;
        err = "cpu create_pipeline failed";
        return -3;
    }

    ncnn::Mat in_cur = in_fp32.clone();
    if (op->support_fp16_storage && opt.use_fp16_storage)
    {
        ncnn::Mat tmp;
        ncnn::cast_float32_to_float16(in_cur, tmp, opt);
        in_cur = tmp;
    }
    else if (op->support_bf16_storage && opt.use_bf16_storage)
    {
        ncnn::Mat tmp;
        ncnn::cast_float32_to_bfloat16(in_cur, tmp, opt);
        in_cur = tmp;
    }
    if (op->support_packing && opt.use_packing_layout)
    {
        int elemcount = in_cur.dims == 1 ? in_cur.w : (in_cur.dims == 2 ? in_cur.h : in_cur.c);
        int dst_ep = 1;
        if (elemcount % 8 == 0 && (in_cur.elemsize == 2u))
            dst_ep = 8;
        else if (elemcount % 4 == 0)
            dst_ep = 4;
        if (dst_ep > 1)
        {
            ncnn::Mat tmp;
            ncnn::convert_packing(in_cur, tmp, dst_ep, opt);
            in_cur = tmp;
        }
    }

    ncnn::Mat out_raw;
    int fret = 0;
    if (op->one_blob_only)
        fret = op->forward(in_cur, out_raw, opt);
    else
    {
        std::vector<ncnn::Mat> b(1, in_cur), t(1);
        fret = op->forward(b, t, opt);
        out_raw = t[0];
    }
    if (fret != 0)
    {
        op->destroy_pipeline(opt);
        delete op;
        err = "cpu forward failed";
        return -4;
    }

    ncnn::Mat out_unpacked;
    ncnn::convert_packing(out_raw, out_unpacked, 1, opt);
    if (out_unpacked.elemsize == 2u)
    {
        if (op->support_fp16_storage && opt.use_fp16_storage)
            ncnn::cast_float16_to_float32(out_unpacked, out_fp32, opt);
        else if (op->support_bf16_storage && opt.use_bf16_storage)
            ncnn::cast_bfloat16_to_float32(out_unpacked, out_fp32, opt);
        else
            out_fp32 = out_unpacked;
    }
    else
    {
        out_fp32 = out_unpacked;
    }
    op->destroy_pipeline(opt);
    delete op;
    return 0;
}

static int compare_mats(const ncnn::Mat& ref, const ncnn::Mat& got, double abs_tol, double rel_tol,
                        double& max_abs, double& max_rel, int& nonfin, int& first_idx)
{
    max_abs = 0.0;
    max_rel = 0.0;
    nonfin = 0;
    first_idx = -1;
    if (ref.dims != got.dims || ref.w != got.w || ref.h != got.h || ref.d != got.d || ref.c != got.c)
        return -1;

    int nerr = 0;
    int idx = 0;
    for (int q = 0; q < ref.c; q++)
    {
        const float* rp = ref.channel(q);
        const float* gp = got.channel(q);
        int sz = ref.w * ref.h * ref.d;
        for (int i = 0; i < sz; i++, idx++)
        {
            double rv = rp[i];
            double gv = gp[i];
            if (!isfinite(gv) || !isfinite(rv))
            {
                if (!(isnan(rv) && isnan(gv)) && rv != gv)
                {
                    nonfin++;
                    if (first_idx < 0)
                        first_idx = idx;
                }
                continue;
            }
            double da = fabs(rv - gv);
            double dr = da / fmax(fabs(rv), 1.0);
            if (da > max_abs)
                max_abs = da;
            if (dr > max_rel)
                max_rel = dr;
            if (da > abs_tol && dr > rel_tol)
            {
                nerr++;
                if (first_idx < 0)
                    first_idx = idx;
            }
        }
    }
    return nerr + nonfin;
}

struct Stats
{
    int total = 0;
    int pass = 0;
    int fail = 0;
    int skip = 0;
    int err = 0;
};

static void test_gemm_case(int qt, int M, int N, int K, int transA, int out_trans, int btypeC,
                           float alpha, float beta, int rot_group, int scale_mode,
                           const std::vector<BackendCfg>& cfgs, int gpu_dev, Rng& rng, Stats& st)
{
    const int is_q8_0 = (qt == 900);
    const int is_dit = (qt == 901 || qt == 902);
    const int bits = is_q8_0 || is_dit ? 8 : (qt / 100);
    const int has_in_scale = (!is_q8_0 && !is_dit && ((qt % 100) / 10 == 1));
    const int block_size = is_q8_0 ? 32 : (is_dit ? K : (qt % 10 == 0 ? 32 : (qt % 10 == 1 ? 64 : 128)));
    const int blocks = (K + block_size - 1) / block_size;

    // Build A (and FP64 reference A after rotation if any)
    ncnn::Mat A(transA ? M : K, transA ? K : M);
    std::vector<double> A_ref((size_t)M * K, 0.0);
    for (int m = 0; m < M; m++)
    {
        for (int k = 0; k < K; k++)
        {
            float v = 0.f;
            if (scale_mode == 1 && m == 0)
                v = 0.f;
            else if (scale_mode == 2)
                v = ((m + k) % 2 == 0 ? 1.f : -1.f) * 1e-4f;
            else if (scale_mode == 3)
                v = ((m * 3 + k * 7) % 17 - 8) * 0.25f;
            else
                v = rng.uniform(-1.5f, 1.5f);

            if (transA)
                A.row(k)[m] = v;
            else
                A.row(m)[k] = v;
            A_ref[(size_t)m * K + k] = (double)v;
        }
    }

    if (rot_group > 0)
    {
        double inv_sqrt = 1.0 / sqrt((double)rot_group);
        std::vector<double> A_rot((size_t)M * K, 0.0);
        for (int m = 0; m < M; m++)
        {
            for (int g0 = 0; g0 < K; g0 += rot_group)
            {
                for (int i = 0; i < rot_group; i++)
                {
                    double acc = 0.0;
                    for (int j = 0; j < rot_group; j++)
                        acc += A_ref[(size_t)m * K + g0 + j] * convrot_sign(i, j, rot_group);
                    A_rot[(size_t)m * K + g0 + i] = acc * inv_sqrt;
                }
            }
        }
        A_ref.swap(A_rot);
    }

    // Build quantized weights B
    const int qmax = (1 << (bits - 1)) - 1;
    const int qmin = -(1 << (bits - 1));
    std::vector<signed char> B_q((size_t)N * K);
    std::vector<double> B_deq((size_t)N * K);

    std::vector<ncnn::Mat> weights;
    ncnn::Mat w_q;
    if (bits == 8)
    {
        w_q.create(K, N, (size_t)1u);
        for (int n = 0; n < N; n++)
        {
            for (int k = 0; k < K; k++)
            {
                int qv = (scale_mode == 3) ? ((n + k) & 1 ? 127 : -128) : rng.range(qmin, qmax);
                B_q[(size_t)n * K + k] = (signed char)qv;
                w_q.row<signed char>(n)[k] = (signed char)qv;
            }
        }
    }
    else
    {
        for (int n = 0; n < N; n++)
            for (int k = 0; k < K; k++)
                B_q[(size_t)n * K + k] = (signed char)rng.range(qmin, qmax);
        if (bits == 4)
            pack_int4(B_q, K, N, w_q);
        else
            pack_int6(B_q, K, N, w_q);
    }
    weights.push_back(w_q);

    // Optional C
    ncnn::Mat C_mat;
    if (btypeC >= 0)
    {
        if (btypeC == 0)
            C_mat.create(1);
        else if (btypeC == 1)
            C_mat.create(M);
        else if (btypeC == 2)
            C_mat.create(1, M);
        else if (btypeC == 3)
            C_mat.create(N, M);
        else if (btypeC == 4)
            C_mat.create(N, 1);

        for (int i = 0; i < (int)C_mat.total(); i++)
            C_mat[i] = rng.uniform(-0.5f, 0.5f);
        weights.push_back(C_mat);
    }

    // Scales
    ncnn::Mat w_scales;
    if (is_q8_0)
    {
        w_scales.create(N * blocks * 2, (size_t)1u);
        unsigned char* sp = w_scales;
        for (int n = 0; n < N; n++)
        {
            for (int b = 0; b < blocks; b++)
            {
                float sc = 0.f;
                if (scale_mode == 1 && (n == 0 || b == 0))
                    sc = 0.f;
                else if (scale_mode == 2)
                    sc = 1e-4f;
                else if (scale_mode == 3)
                    sc = (b & 1) ? 0.5f : -0.5f;
                else
                    sc = rng.uniform(0.005f, 0.08f) * ((rng.next() & 1) ? 1.f : -1.f);
                unsigned short h16 = ncnn::float32_to_float16(sc);
                double sc_d = (double)ncnn::float16_to_float32(h16);
                int off = (n * blocks + b) * 2;
                sp[off] = (unsigned char)(h16 & 0xff);
                sp[off + 1] = (unsigned char)(h16 >> 8);
                for (int k = b * block_size; k < K && k < (b + 1) * block_size; k++)
                    B_deq[(size_t)n * K + k] = (double)B_q[(size_t)n * K + k] * sc_d;
            }
        }
    }
    else if (is_dit)
    {
        w_scales.create(1, N);
        for (int n = 0; n < N; n++)
        {
            float sc = (scale_mode == 1 && n == 0) ? 0.f : rng.uniform(0.005f, 0.05f);
            w_scales[n] = sc;
            for (int k = 0; k < K; k++)
                B_deq[(size_t)n * K + k] = (double)B_q[(size_t)n * K + k] * (double)sc;
        }
    }
    else
    {
        // block quant 400/600/800: scale_type 0 = fp32 divisor
        w_scales.create(blocks, N);
        for (int n = 0; n < N; n++)
        {
            float* sp = w_scales.row(n);
            for (int b = 0; b < blocks; b++)
            {
                float sc = rng.uniform(10.f, 64.f);
                sp[b] = sc;
                for (int k = b * block_size; k < K && k < (b + 1) * block_size; k++)
                    B_deq[(size_t)n * K + k] = (double)B_q[(size_t)n * K + k] / (double)sc;
            }
        }
    }
    weights.push_back(w_scales);

    if (has_in_scale)
    {
        ncnn::Mat in_sc(K);
        for (int k = 0; k < K; k++)
        {
            float s = rng.uniform(0.5f, 2.f);
            in_sc[k] = s;
            for (int m = 0; m < M; m++)
                A_ref[(size_t)m * K + k] *= (double)s;
            for (int n = 0; n < N; n++)
                B_deq[(size_t)n * K + k] /= (double)s;
        }
        weights.push_back(in_sc);
    }

    // Compute FP64 reference
    ncnn::Mat ref(out_trans ? M : N, out_trans ? N : M);
    for (int m = 0; m < M; m++)
    {
        for (int n = 0; n < N; n++)
        {
            double sum = 0.0;
            for (int k = 0; k < K; k++)
                sum += A_ref[(size_t)m * K + k] * B_deq[(size_t)n * K + k];
            double val = (double)alpha * sum;
            if (btypeC >= 0)
            {
                double cv = 0.0;
                if (btypeC == 0)
                    cv = C_mat[0];
                else if (btypeC == 1 || btypeC == 2)
                    cv = C_mat[m];
                else if (btypeC == 3)
                    cv = C_mat.row(m)[n];
                else if (btypeC == 4)
                    cv = C_mat[n];
                val += (double)beta * cv;
            }
            if (out_trans)
                ref.row(n)[m] = (float)val;
            else
                ref.row(m)[n] = (float)val;
        }
    }

    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);
    pd.set(2, transA);
    pd.set(3, 1); // transB
    pd.set(4, 0); // constantA
    pd.set(5, 1); // constantB
    pd.set(6, btypeC >= 0 ? 1 : 0);
    pd.set(7, M);
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, btypeC);
    pd.set(14, out_trans);
    pd.set(18, qt);
    if (rot_group > 0)
        pd.set(23, rot_group);

    // Also run naive layer as ground-truth for W8A8 dynamic quantization tolerance
    ncnn::Mat naive_fp, naive_i8;
    {
        int type_idx = ncnn::layer_to_index("Gemm");
        for (int i8 = 0; i8 < 2; i8++)
        {
            ncnn::Layer* op = ncnn::create_layer_naive(type_idx);
            if (op->load_param(pd) == 0)
            {
                VecModelBin mb(weights);
                if (op->load_model(mb) == 0)
                {
                    ncnn::Option o;
                    o.use_int8_inference = (i8 != 0);
                    o.use_packing_layout = false;
                    o.use_fp16_storage = false;
                    o.use_bf16_storage = false;
                    op->create_pipeline(o);
                    ncnn::Mat out;
                    op->forward(A, out, o);
                    if (i8 == 0)
                        naive_fp = out;
                    else
                        naive_i8 = out;
                    op->destroy_pipeline(o);
                }
            }
            delete op;
        }
    }

    // First verify naive_fp against FP64 reference!
    if (!naive_fp.empty())
    {
        double ma, mr;
        int nf, fidx;
        int nerr = compare_mats(ref, naive_fp, 1e-3, 1e-3, ma, mr, nf, fidx);
        st.total++;
        if (nerr != 0)
        {
            st.fail++;
            printf("FAIL\tnaive-fp\tgemm_qt%d_M%d_N%d_K%d_tA%d_oT%d_bC%d_rot%d_sm%d\tnerr=%d maxabs=%.6g maxrel=%.6g nf=%d idx=%d\n",
                   qt, M, N, K, transA, out_trans, btypeC, rot_group, scale_mode, nerr, ma, mr, nf, fidx);
        }
        else
            st.pass++;
    }

    for (size_t ci = 0; ci < cfgs.size(); ci++)
    {
        const BackendCfg& cfg = cfgs[ci];
        ncnn::Mat got;
        std::string err;
        int rc = run_layer_cfg("Gemm", pd, weights, A, cfg, gpu_dev, got, err);
        st.total++;
        if (rc == 233)
        {
            st.skip++;
            continue;
        }
        if (rc != 0)
        {
            st.err++;
            printf("ERR\t%s\tgemm_qt%d_M%d_N%d_K%d_tA%d_oT%d_bC%d_rot%d_sm%d\trc=%d msg=%s\n",
                   cfg.name.c_str(), qt, M, N, K, transA, out_trans, btypeC, rot_group, scale_mode, rc, err.c_str());
            continue;
        }

        // Compare against naive_i8 when dynamic W8A8 is active, else against FP64 ref
        const bool is_w8a8 = (!is_q8_0 && !is_dit) || (cfg.w8a8 && (qt == 900 || qt == 902));
        const ncnn::Mat& target = (is_w8a8 && !naive_i8.empty()) ? naive_i8 : ref;
        double abs_tol = cfg.bf16_in ? 0.15 : (cfg.fp16_in ? 0.05 : 0.02);
        double rel_tol = cfg.bf16_in ? 0.05 : (cfg.fp16_in ? 0.02 : 0.005);
        if (is_w8a8)
        {
            abs_tol = fmax(abs_tol, 0.12);
            rel_tol = fmax(rel_tol, 0.03);
        }
        if (scale_mode == 2)
            abs_tol = 1e-4;

        double ma, mr;
        int nf, fidx;
        int nerr = compare_mats(target, got, abs_tol, rel_tol, ma, mr, nf, fidx);
        if (nerr != 0)
        {
            st.fail++;
            printf("FAIL\t%s\tgemm_qt%d_M%d_N%d_K%d_tA%d_oT%d_bC%d_rot%d_sm%d\tnerr=%d maxabs=%.6g maxrel=%.6g nf=%d idx=%d\n",
                   cfg.name.c_str(), qt, M, N, K, transA, out_trans, btypeC, rot_group, scale_mode, nerr, ma, mr, nf, fidx);
        }
        else
        {
            st.pass++;
        }
    }
}

static void test_embed_q8_0(int num_output, int input_dim, int words, int bias_term, int scale_mode,
                            const std::vector<BackendCfg>& cfgs, int gpu_dev, Rng& rng, Stats& st)
{
    const int blocks = num_output / 32;
    ncnn::Mat in_idx(words);
    int* ip = (int*)in_idx.data;
    for (int i = 0; i < words; i++)
    {
        if (i == 0)
            ip[i] = -5; // out-of-range low clamp test
        else if (i == words - 1)
            ip[i] = input_dim + 7; // out-of-range high clamp test
        else
            ip[i] = rng.range(0, input_dim - 1);
    }

    std::vector<ncnn::Mat> weights;
    ncnn::Mat w_q(num_output * input_dim, (size_t)1u);
    signed char* wqp = w_q;
    for (int i = 0; i < num_output * input_dim; i++)
        wqp[i] = (signed char)rng.range(-128, 127);
    weights.push_back(w_q);

    ncnn::Mat bias;
    if (bias_term)
    {
        bias.create(num_output);
        for (int i = 0; i < num_output; i++)
            bias[i] = rng.uniform(-1.f, 1.f);
        weights.push_back(bias);
    }

    ncnn::Mat scales(num_output * input_dim / 32 * 2, (size_t)1u);
    unsigned char* sp = scales;
    for (int r = 0; r < input_dim; r++)
    {
        for (int b = 0; b < blocks; b++)
        {
            float sc = (scale_mode == 1 && b == 0) ? 0.f : rng.uniform(0.01f, 0.2f);
            unsigned short h16 = ncnn::float32_to_float16(sc);
            int off = (r * blocks + b) * 2;
            sp[off] = (unsigned char)(h16 & 0xff);
            sp[off + 1] = (unsigned char)(h16 >> 8);
        }
    }
    weights.push_back(scales);

    ncnn::Mat ref(num_output, words);
    for (int q = 0; q < words; q++)
    {
        int wi = ip[q];
        if (wi < 0)
            wi = 0;
        if (wi >= input_dim)
            wi = input_dim - 1;
        float* op = ref.row(q);
        for (int b = 0; b < blocks; b++)
        {
            int off = (wi * blocks + b) * 2;
            unsigned short h16 = (unsigned short)(sp[off] | (sp[off + 1] << 8));
            double sc = (double)ncnn::float16_to_float32(h16);
            for (int i = 0; i < 32; i++)
            {
                int p = b * 32 + i;
                double v = (double)wqp[wi * num_output + p] * sc + (bias_term ? (double)bias[p] : 0.0);
                op[p] = (float)v;
            }
        }
    }

    ncnn::ParamDict pd;
    pd.set(0, num_output);
    pd.set(1, input_dim);
    pd.set(2, bias_term);
    pd.set(3, num_output * input_dim);
    pd.set(18, 900);

    for (size_t ci = 0; ci < cfgs.size(); ci++)
    {
        const BackendCfg& cfg = cfgs[ci];
        if (cfg.gpu)
            continue; // Embed has no Vulkan impl; CPU covers all options
        ncnn::Mat got;
        std::string err;
        int rc = run_layer_cfg("Embed", pd, weights, in_idx, cfg, gpu_dev, got, err);
        st.total++;
        if (rc == 233)
        {
            st.skip++;
            continue;
        }
        if (rc != 0)
        {
            st.err++;
            printf("ERR\t%s\tembed_q8_0_out%d_dim%d_w%d_b%d\trc=%d msg=%s\n",
                   cfg.name.c_str(), num_output, input_dim, words, bias_term, rc, err.c_str());
            continue;
        }
        double ma, mr;
        int nf, fidx;
        int nerr = compare_mats(ref, got, 1e-4, 1e-4, ma, mr, nf, fidx);
        if (nerr != 0)
        {
            st.fail++;
            printf("FAIL\t%s\tembed_q8_0_out%d_dim%d_w%d_b%d\tnerr=%d maxabs=%.6g nf=%d idx=%d\n",
                   cfg.name.c_str(), num_output, input_dim, words, bias_term, nerr, ma, nf, fidx);
        }
        else
            st.pass++;
    }
}

} // namespace

int main(int argc, char** argv)
{
    bool run_cpu = true;
    bool run_gpu = true;
    std::string gpu_want = "any";
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--no-cpu") == 0)
            run_cpu = false;
        else if (strcmp(argv[i], "--no-gpu") == 0)
            run_gpu = false;
        else if (strcmp(argv[i], "--gpu-device") == 0 && i + 1 < argc)
            gpu_want = argv[++i];
    }

    int gpu_dev = -1;
#if NCNN_VULKAN
    if (run_gpu)
    {
        std::string desc;
        gpu_dev = hunt::pick_gpu(gpu_want, desc);
        if (gpu_dev < 0)
        {
            printf("INFO\tno vulkan device matched '%s', disabling gpu\n", gpu_want.c_str());
            run_gpu = false;
        }
        else
            printf("GPU\t%s\n", desc.c_str());
    }
#endif

    std::vector<BackendCfg> cfgs = build_configs(run_cpu, run_gpu);
    Rng rng(20261222ull);
    Stats st;

    // 1. Q8_0 (quantize_term=900) fine-grained edge shapes
    const int q8_Ms[] = {1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 33, 65};
    const int q8_Ns[] = {1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 97, 127, 129};
    const int q8_Ks[] = {32, 64, 96, 128, 256};

    for (int mi = 0; mi < (int)(sizeof(q8_Ms) / sizeof(q8_Ms[0])); mi++)
    {
        for (int ni = 0; ni < (int)(sizeof(q8_Ns) / sizeof(q8_Ns[0])); ni++)
        {
            int K = q8_Ks[(mi + ni) % 5];
            int transA = (mi + ni) % 2;
            int out_trans = (mi * 3 + ni) % 2;
            int btypeC = ((mi + ni) % 6) - 1; // -1, 0, 1, 2, 3, 4
            float alpha = ((mi + ni) % 3 == 0) ? 1.f : 0.75f;
            float beta = ((mi + ni) % 4 == 0) ? 1.f : 1.5f;
            int sm = (mi + ni) % 4;
            test_gemm_case(900, q8_Ms[mi], q8_Ns[ni], K, transA, out_trans, btypeC, alpha, beta, 0, sm, cfgs, gpu_dev, rng, st);
        }
    }

    // 2. DiT per-channel INT8 (901, 902) + ConvRot (0, 4, 16, 64) + non-32-aligned K!
    const int dit_Ms[] = {1, 2, 3, 7, 15, 17, 33};
    const int dit_Ns[] = {1, 3, 7, 8, 15, 16, 17, 31, 33, 65};
    const int dit_Ks[] = {1, 3, 4, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129};
    for (int qt : {901, 902})
    {
        for (int ki = 0; ki < (int)(sizeof(dit_Ks) / sizeof(dit_Ks[0])); ki++)
        {
            int K = dit_Ks[ki];
            int M = dit_Ms[ki % 7];
            int N = dit_Ns[ki % 10];
            int transA = ki % 2;
            int out_trans = (ki / 2) % 2;
            int btypeC = (ki % 6) - 1;
            int sm = ki % 4;
            test_gemm_case(qt, M, N, K, transA, out_trans, btypeC, 0.5f, 1.25f, 0, sm, cfgs, gpu_dev, rng, st);
            if (K % 4 == 0)
                test_gemm_case(qt, M, N, K, transA, out_trans, btypeC, 1.f, 1.f, 4, 0, cfgs, gpu_dev, rng, st);
            if (K % 16 == 0)
                test_gemm_case(qt, M, N, K, transA, out_trans, btypeC, 1.f, 1.f, 16, 0, cfgs, gpu_dev, rng, st);
            if (K % 64 == 0)
                test_gemm_case(qt, M, N, K, transA, out_trans, btypeC, 1.f, 1.f, 64, 0, cfgs, gpu_dev, rng, st);
        }
    }

    // 3. Block quant INT4 / INT6 / INT8 (400/410/600/610/800/810 + block 32/64/128) with non-aligned K/N/M
    const int bq_qts[] = {400, 401, 402, 410, 600, 601, 602, 610, 800, 801, 802, 810};
    const int bq_Ks[] = {1, 2, 3, 5, 7, 15, 17, 31, 32, 33, 63, 65, 95, 127, 129};
    for (int qi = 0; qi < (int)(sizeof(bq_qts) / sizeof(bq_qts[0])); qi++)
    {
        for (int ki = 0; ki < (int)(sizeof(bq_Ks) / sizeof(bq_Ks[0])); ki++)
        {
            int M = dit_Ms[(qi + ki) % 7];
            int N = dit_Ns[(qi * 2 + ki) % 10];
            int K = bq_Ks[ki];
            int transA = (qi + ki) % 2;
            int out_trans = (qi + ki / 2) % 2;
            int btypeC = ((qi + ki) % 6) - 1;
            test_gemm_case(bq_qts[qi], M, N, K, transA, out_trans, btypeC, 1.f, 1.f, 0, 0, cfgs, gpu_dev, rng, st);
        }
    }

    // 4. Embed Q8_0
    for (int num_output : {32, 64, 96, 128, 256})
        for (int input_dim : {1, 3, 17, 65})
            for (int words : {1, 4, 15})
                for (int bias_term : {0, 1})
                    test_embed_q8_0(num_output, input_dim, words, bias_term, (words & 1), cfgs, gpu_dev, rng, st);

    printf("DONE\tq8_0_dit_fuzz\ttotal=%d pass=%d fail=%d err=%d skip=%d\n",
           st.total, st.pass, st.fail, st.err, st.skip);
    return (st.fail + st.err) > 0 ? 1 : 0;
}
