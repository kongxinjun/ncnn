// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Round 14 Framework 2: MultiHeadAttention W4A8 (#7458) + SDPA KV-Cache (#7442)
// End-to-end LLM mini-graph differential fuzzer & multi-threaded TSan concurrency stress.

#include "hunt.h"
#include "poison.h"

#include "cpu.h"
#include "layer.h"
#include "layer_type.h"
#include "mat.h"
#include "modelbin.h"
#include "net.h"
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
#include <atomic>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Rng
{
    uint64_t s;
    explicit Rng(uint64_t seed)
        : s(seed ? seed : 0x517cc1b727220a95ull)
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

static void quantize_weight_block(const ncnn::Mat& w, int bits, int block_size, ncnn::Mat& qout, ncnn::Mat& sout)
{
    const int K = w.w;
    const int N = w.h;
    const int block_count = (K + block_size - 1) / block_size;
    qout.create((K * bits + 7) / 8, N, (size_t)1u);
    sout.create(block_count, N);
    memset(qout.data, 0, qout.total() * qout.elemsize);

    const int qmax = (1 << (bits - 1)) - 1;
    for (int n = 0; n < N; n++)
    {
        const float* ptr = w.row(n);
        float* sptr = sout.row(n);
        unsigned char* qptr = qout.row<unsigned char>(n);
        for (int b = 0; b < block_count; b++)
        {
            int k0 = b * block_size;
            int kk = std::min(block_size, K - k0);
            float absmax = 0.f;
            for (int k = 0; k < kk; k++)
                absmax = std::max(absmax, fabsf(ptr[k0 + k]));
            float scale = absmax == 0.f ? 1.f : (float)qmax / absmax;
            sptr[b] = scale;
            for (int k = 0; k < kk; k++)
            {
                int q = (int)roundf(ptr[k0 + k] * scale);
                q = std::max(-qmax, std::min(qmax, q));
                unsigned int v = (unsigned int)q & ((1u << bits) - 1u);
                int bit_off = (k0 + k) * bits;
                for (int bit = 0; bit < bits; bit++)
                {
                    if (v & (1u << bit))
                    {
                        int ob = bit_off + bit;
                        qptr[ob / 8] |= (unsigned char)(1u << (ob % 8));
                    }
                }
            }
        }
    }
}

struct MhaCase
{
    int quantize_term;
    int embed_dim;
    int num_heads;
    int qdim, kdim, vdim;
    int qlen, kvlen;
    int attn_mask;
    int kv_cache;
    int past_len;
};

static int test_mha_case(const MhaCase& tc, uint64_t seed, bool run_gpu, int gpu_device, bool verbose)
{
    Rng rng(seed);
    const int qt = tc.quantize_term;
    const int bits = qt / 100;
    const int fmt = (qt % 100) / 10;
    const int block_size = 32 << (qt % 10);
    const bool has_input_scale = (fmt == 1 || fmt == 3);

    ncnn::ParamDict pd;
    pd.set(0, tc.embed_dim);
    pd.set(1, tc.num_heads);
    pd.set(2, tc.embed_dim * tc.qdim);
    pd.set(3, tc.kdim);
    pd.set(4, tc.vdim);
    pd.set(5, tc.attn_mask);
    pd.set(6, 1.f / sqrtf((float)(tc.embed_dim / tc.num_heads)));
    pd.set(7, tc.kv_cache);
    pd.set(18, qt);

    const int ww[4] = {tc.qdim, tc.kdim, tc.vdim, tc.embed_dim};
    const int wh[4] = {tc.embed_dim, tc.embed_dim, tc.embed_dim, tc.qdim};

    std::vector<ncnn::Mat> weights;
    for (int i = 0; i < 4; i++)
    {
        ncnn::Mat wf(ww[i], wh[i]);
        for (size_t j = 0; j < wf.total(); j++)
            wf[j] = rng.uniform(-0.5f, 0.5f);
        ncnn::Mat qm, sm;
        quantize_weight_block(wf, bits, block_size, qm, sm);
        ncnn::Mat bias(wh[i]);
        for (int j = 0; j < wh[i]; j++)
            bias[j] = rng.uniform(-0.2f, 0.2f);

        weights.push_back(qm);
        weights.push_back(bias);
    }
    // Note: MultiHeadAttention load_model order: q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b, then scales & optional input_scales
    // Let's re-generate scales in the exact order MHA expects by storing them during the loop above
    std::vector<ncnn::Mat> scales_vec;
    std::vector<ncnn::Mat> iscales_vec;
    weights.clear();
    for (int i = 0; i < 4; i++)
    {
        ncnn::Mat wf(ww[i], wh[i]);
        for (size_t j = 0; j < wf.total(); j++)
            wf[j] = rng.uniform(-0.5f, 0.5f);
        ncnn::Mat qm, sm;
        quantize_weight_block(wf, bits, block_size, qm, sm);
        ncnn::Mat bias(wh[i]);
        for (int j = 0; j < wh[i]; j++)
            bias[j] = rng.uniform(-0.2f, 0.2f);
        weights.push_back(qm);
        weights.push_back(bias);
        scales_vec.push_back(sm);
        if (has_input_scale)
        {
            ncnn::Mat is(ww[i]);
            for (int k = 0; k < ww[i]; k++)
                is[k] = (k % 2 == 0) ? 0.5f : 2.f;
            iscales_vec.push_back(is);
        }
    }
    for (int i = 0; i < 4; i++)
        weights.push_back(scales_vec[i]);
    if (has_input_scale)
    {
        for (int i = 0; i < 4; i++)
            weights.push_back(iscales_vec[i]);
    }

    // Build inputs: Q (qdim, qlen), K (kdim, kvlen), V (vdim, kvlen), [attn_mask], [past_k, past_v]
    std::vector<ncnn::Mat> inputs;
    auto make_grid_mat = [&](int w, int h) {
        ncnn::Mat m(w, h);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                m.row(y)[x] = (float)((x * 7 + y * 13) % 127 - 63) / 64.f;
        return m;
    };
    inputs.push_back(make_grid_mat(tc.qdim, tc.qlen));
    inputs.push_back(make_grid_mat(tc.kdim, tc.kvlen));
    inputs.push_back(make_grid_mat(tc.vdim, tc.kvlen));
    if (tc.attn_mask)
    {
        int total_kv = tc.kvlen + (tc.kv_cache ? tc.past_len : 0);
        ncnn::Mat mask(total_kv, tc.qlen);
        for (int y = 0; y < tc.qlen; y++)
            for (int x = 0; x < total_kv; x++)
                mask.row(y)[x] = (x > y + tc.past_len) ? -1e4f : 0.f;
        inputs.push_back(mask);
    }
    if (tc.kv_cache)
    {
        const int embed_per_head = tc.embed_dim / tc.num_heads;
        ncnn::Mat pk(embed_per_head, tc.past_len, tc.num_heads);
        ncnn::Mat pv(embed_per_head, tc.past_len, tc.num_heads);
        for (size_t i = 0; i < pk.total(); i++) { pk[i] = rng.uniform(-0.5f, 0.5f); pv[i] = rng.uniform(-0.5f, 0.5f); }
        inputs.push_back(pk);
        inputs.push_back(pv);
    }

    int ntops = tc.kv_cache ? 3 : 1;

    auto run_mha = [&](bool naive, const ncnn::Option& base_opt, bool gpu, std::vector<ncnn::Mat>& tops) -> int {
        ncnn::Layer* op = naive ? ncnn::create_layer_naive(ncnn::layer_to_index("MultiHeadAttention"))
                                : ncnn::create_layer(ncnn::layer_to_index("MultiHeadAttention"));
        if (!op) return -1;
#if NCNN_VULKAN
        ncnn::VulkanDevice* vkdev = nullptr;
        if (gpu)
        {
            vkdev = ncnn::get_gpu_device(gpu_device);
            op->vkdev = vkdev;
        }
#endif
        if (op->load_param(pd) != 0) { delete op; return -2; }
        VecModelBin mb(weights);
        if (op->load_model(mb) != 0) { delete op; return -3; }
        if (gpu && !op->support_vulkan) { delete op; return 233; }

        ncnn::Option opt = base_opt;
        hunt::set_poison(hunt::POISON_NAN);
        hunt::PoisonAllocator palloc;
        opt.blob_allocator = &palloc;
        opt.workspace_allocator = &palloc;
        if (op->create_pipeline(opt) != 0) { delete op; return -4; }

        int r = 0;
        std::vector<ncnn::Mat> raw_tops(ntops);
        if (!gpu)
        {
            r = op->forward(inputs, raw_tops, opt);
            if (r == 0)
            {
                tops.resize(ntops);
                for (int t = 0; t < ntops; t++)
                    tops[t] = raw_tops[t].clone();
            }
        }
#if NCNN_VULKAN
        else
        {
            tops.resize(ntops);
            ncnn::VkAllocator* bva = vkdev->acquire_blob_allocator();
            ncnn::VkAllocator* sva = vkdev->acquire_staging_allocator();
            opt.blob_vkallocator = bva;
            opt.workspace_vkallocator = bva;
            opt.staging_vkallocator = sva;
            {
                ncnn::VkTransfer cmd(vkdev);
                op->upload_model(cmd, opt);
                cmd.submit_and_wait();
            }
            std::vector<ncnn::VkMat> gins(inputs.size()), gtops(ntops);
            {
                ncnn::VkCompute cmd(vkdev);
                for (size_t i = 0; i < inputs.size(); i++)
                    cmd.record_upload(inputs[i], gins[i], opt);
                r = op->forward(gins, gtops, cmd, opt);
                if (r == 0)
                    for (int t = 0; t < ntops; t++)
                        cmd.record_download(gtops[t], tops[t], opt);
                if (r == 0)
                    cmd.submit_and_wait();
            }
            gins.clear();
            gtops.clear();
            vkdev->reclaim_blob_allocator(bva);
            vkdev->reclaim_staging_allocator(sva);
        }
#endif
        op->destroy_pipeline(opt);
        delete op;
        return r;
    };

    int fails = 0;
    ncnn::Option ref_opt;
    ref_opt.num_threads = 1;
    ref_opt.use_packing_layout = false;
    ref_opt.use_fp16_packed = false;
    ref_opt.use_fp16_storage = false;
    ref_opt.use_fp16_arithmetic = false;
    ref_opt.use_bf16_packed = false;
    ref_opt.use_bf16_storage = false;
    ref_opt.use_int8_inference = true;
    ref_opt.use_vulkan_compute = false;

    std::vector<ncnn::Mat> ref_i8, ref_fp;
    int r1 = run_mha(true, ref_opt, false, ref_i8);
    ref_opt.use_int8_inference = false;
    int r0 = run_mha(true, ref_opt, false, ref_fp);
    if (r1 != 0 || r0 != 0)
    {
        fprintf(stderr, "FAIL mha naive qt=%d embed=%d heads=%d r0=%d r1=%d\n", qt, tc.embed_dim, tc.num_heads, r0, r1);
        return 1;
    }

    struct Cfg { const char* name; bool gpu; bool int8; bool fp16; bool cm; int threads; };
    std::vector<Cfg> cfgs = {
        {"c32-fp-t1", false, false, false, false, 1},
        {"c32-i8-t1", false, true, false, false, 1},
        {"c32-i8-t4", false, true, false, false, 4},
        {"c32-fp-t4", false, false, false, false, 4}
    };
    if (run_gpu)
    {
        cfgs.push_back({"g32-fp", true, false, false, true, 1});
        cfgs.push_back({"g32-i8", true, true, false, true, 1});
        cfgs.push_back({"g32-i8-cm0", true, true, false, false, 1});
        cfgs.push_back({"g16s-i8", true, true, true, true, 1});
    }

    for (const auto& c : cfgs)
    {
        ncnn::Option opt;
        opt.num_threads = c.threads;
        opt.use_vulkan_compute = c.gpu;
        opt.use_int8_inference = c.int8;
        opt.use_fp16_packed = c.fp16;
        opt.use_fp16_storage = c.fp16;
        opt.use_fp16_arithmetic = false;
        opt.use_bf16_packed = false;
        opt.use_bf16_storage = false;
        opt.use_cooperative_matrix = c.cm;
        std::vector<ncnn::Mat> outs;
        int r = run_mha(false, opt, c.gpu, outs);
        if (r == 233) continue;
        if (r != 0)
        {
            fprintf(stderr, "FAIL mha run %s qt=%d embed=%d heads=%d qlen=%d kvlen=%d mask=%d kvc=%d r=%d\n",
                    c.name, qt, tc.embed_dim, tc.num_heads, tc.qlen, tc.kvlen, tc.attn_mask, tc.kv_cache, r);
            fails++;
            continue;
        }
        const std::vector<ncnn::Mat>& ref = c.int8 ? ref_i8 : ref_fp;
        for (int t = 0; t < ntops; t++)
        {
            double max_abs = 0.0;
            long nonfinite = 0;
            bool shape_ok = (outs[t].dims == ref[t].dims && outs[t].w == ref[t].w && outs[t].h == ref[t].h && outs[t].c == ref[t].c);
            if (shape_ok)
            {
                for (int q = 0; q < ref[t].c; q++)
                {
                    const ncnn::Mat och = outs[t].channel(q);
                    const ncnn::Mat rch = ref[t].channel(q);
                    for (int y = 0; y < rch.h; y++)
                    {
                        const float* op = och.row(y);
                        const float* rp = rch.row(y);
                        for (int x = 0; x < rch.w; x++)
                        {
                            float ov = op[x];
                            float rv = rp[x];
                            if (!isfinite(ov)) { nonfinite++; continue; }
                            max_abs = std::max(max_abs, fabs((double)ov - (double)rv));
                        }
                    }
                }
            }
            double tol = c.fp16 ? 0.05 : 0.02;
            if (!shape_ok || nonfinite > 0 || max_abs > tol)
            {
                fprintf(stderr, "DIFF mha %s top=%d qt=%d embed=%d heads=%d qdim=%d kdim=%d vdim=%d qlen=%d kvlen=%d mask=%d kvc=%d shape_ok=%d nonfinite=%ld max_abs=%.6g\n",
                        c.name, t, qt, tc.embed_dim, tc.num_heads, tc.qdim, tc.kdim, tc.vdim, tc.qlen, tc.kvlen, tc.attn_mask, tc.kv_cache, shape_ok, nonfinite, max_abs);
                fails++;
            }
            else if (verbose)
            {
                printf("OK mha %s top=%d qt=%d embed=%d max_abs=%.6g\n", c.name, t, qt, tc.embed_dim, max_abs);
            }
        }
    }
    return fails;
}

// End-to-end LLM mini-graph: Embed(Q4_K) -> RMSNorm -> Gemm(Q4_K/Q6_K/ConvRot) + SDPA(#7442 kvcache)
// Tested for multi-step autoregressive decode and 8-thread concurrent Extractor safety (TSan).
static int test_e2e_llm_and_tsan(int num_worker_threads, bool verbose)
{
    const int vocab = 16;
    const int dim = 64; // divisible by 32 and 16
    const int heads = 4;
    const int head_dim = dim / heads;

    // Build param text for a tiny decoder block with Q4_K Embed, RMSNorm, Q4_K Gemm, Q6_K Gemm, ConvRot Gemm, SDPA with kvcache
    std::string param =
        "7767517\n"
        "13 17\n"
        "Input            in_tok   0 1 tok\n"
        "Input            in_pk    0 1 pk\n"
        "Input            in_pv    0 1 pv\n"
        "Embed            emb      1 1 tok h0 0=64 1=16 2=0 3=1024 18=904\n"
        "RMSNorm          norm     1 1 h0 h1 0=64 1=0.00001 2=0\n"
        "Split            sp       1 3 h1 h1_q h1_k h1_v\n"
        "Gemm             qproj    1 1 h1_q q0 3=1 5=1 6=1 8=64 9=64 10=-1 18=904\n"
        "Gemm             kproj    1 1 h1_k k0 3=1 5=1 6=1 8=64 9=64 10=-1 18=905\n"
        "Gemm             vproj    1 1 h1_v v0 3=1 5=1 6=1 8=64 9=64 10=-1 18=906 23=16 24=16 25=0\n"
        "Reshape          rq       1 1 q0 q1 0=16 1=-1 2=4\n"
        "Reshape          rk       1 1 k0 k1 0=16 1=-1 2=4\n"
        "Reshape          rv       1 1 v0 v1 0=16 1=-1 2=4\n"
        "SDPA             sdpa     5 3 q1 k1 v1 pk pv out ok ov 5=0 6=0.25 7=1\n";

    // Build binary weights matching exact layer order: emb (904), norm, qproj (904), kproj (905), vproj (906)
    Rng rng(0x74587442ull);
    std::vector<unsigned char> bin;
    auto push_bytes = [&](const void* p, size_t n) {
        const unsigned char* b = (const unsigned char*)p;
        bin.insert(bin.end(), b, b + n);
        // align to 4 bytes
        while (bin.size() % 4 != 0) bin.push_back(0);
    };
    auto push_f32 = [&](const std::vector<float>& v) { push_bytes(v.data(), v.size() * 4); };

    // 1. Embed 904: weight_data (dim/2 * vocab bytes), descales (2 * vocab floats), rel_scales (dim/16 * vocab bytes)
    {
        std::vector<unsigned char> w((size_t)(dim / 2) * vocab);
        for (auto& b : w) b = (unsigned char)(rng.next() & 0xffu);
        push_bytes(w.data(), w.size());
        std::vector<float> d(2 * vocab, 0.01f);
        push_f32(d);
        std::vector<unsigned char> r((size_t)(dim / 16) * vocab, 17);
        push_bytes(r.data(), r.size());
    }
    // 2. RMSNorm (affine=0, no weight)
    // 3. qproj Gemm 904: B_data (dim/2 * dim bytes), descales (2 * dim floats), rel_scales (dim/16 * dim bytes)
    {
        std::vector<unsigned char> w((size_t)(dim / 2) * dim);
        for (auto& b : w) b = (unsigned char)(rng.next() & 0xffu);
        push_bytes(w.data(), w.size());
        std::vector<float> d(2 * dim, 0.005f);
        push_f32(d);
        std::vector<unsigned char> r((size_t)(dim / 16) * dim, 13);
        push_bytes(r.data(), r.size());
    }
    // 4. kproj Gemm 905: B_data (dim*6/8 * dim bytes), descales (1 * dim floats), rel_scales (dim/16 * dim bytes)
    {
        std::vector<unsigned char> w((size_t)(dim * 6 / 8) * dim);
        for (auto& b : w) b = (unsigned char)(rng.next() & 0xffu);
        push_bytes(w.data(), w.size());
        std::vector<float> d(dim, 0.002f);
        push_f32(d);
        std::vector<signed char> r((size_t)(dim / 16) * dim, 9);
        push_bytes(r.data(), r.size());
    }
    // 5. vproj Gemm 906: B_data (dim/2 * dim bytes), descales (dim floats), rel_scales (dim/16 * dim bytes fp8), codebook (16 floats)
    {
        std::vector<unsigned char> w((size_t)(dim / 2) * dim);
        for (auto& b : w) b = (unsigned char)(rng.next() & 0xffu);
        push_bytes(w.data(), w.size());
        std::vector<float> d(dim, 0.004f);
        push_f32(d);
        std::vector<unsigned char> r((size_t)(dim / 16) * dim, 0x3c);
        push_bytes(r.data(), r.size());
        std::vector<float> cb(16);
        for (int i = 0; i < 16; i++) cb[i] = (float)(i - 7);
        push_f32(cb);
    }

    ncnn::Net net;
    net.opt.num_threads = 2;
    net.opt.use_int8_inference = true;
    net.opt.use_vulkan_compute = false;
    if (net.load_param_mem(param.c_str()) != 0)
    {
        fprintf(stderr, "FAIL e2e load_param_mem\n");
        return 1;
    }
    if (net.load_model(bin.data()) == 0)
    {
        fprintf(stderr, "FAIL e2e load_model\n");
        return 1;
    }

    // Run single-threaded reference 4-step autoregressive decode
    auto run_decode_steps = [&](ncnn::Mat& final_out) -> int {
        ncnn::Mat pk;
        ncnn::Mat pv;
        for (int step = 0; step < 4; step++)
        {
            int seq = (step == 0) ? 5 : 1;
            ncnn::Mat tok(seq);
            int* tp = tok;
            for (int i = 0; i < seq; i++) tp[i] = (step + i) % vocab;
            ncnn::Extractor ex = net.create_extractor();
            ex.input("tok", tok);
            ex.input("pk", pk);
            ex.input("pv", pv);
            ncnn::Mat out, ok, ov;
            int r_out = ex.extract("out", out);
            int r_ok = ex.extract("ok", ok);
            int r_ov = ex.extract("ov", ov);
            if (r_out != 0 || r_ok != 0 || r_ov != 0)
            {
                if (verbose)
                {
                    ncnn::Mat t0, t1, t2, t3;
                    fprintf(stderr, "e2e step=%d extract failed: out=%d ok=%d ov=%d (h0=%d h1=%d q0=%d q1=%d)\n",
                            step, r_out, r_ok, r_ov,
                            ex.extract("h0", t0), ex.extract("h1", t1), ex.extract("q0", t2), ex.extract("q1", t3));
                }
                return -1;
            }
            pk = ok;
            pv = ov;
            final_out = out;
        }
        return 0;
    };

    ncnn::Mat ref_final;
    if (run_decode_steps(ref_final) != 0)
    {
        fprintf(stderr, "FAIL e2e reference decode\n");
        return 1;
    }
    for (int q = 0; q < ref_final.c; q++)
        for (int y = 0; y < ref_final.h; y++)
            for (int x = 0; x < ref_final.w; x++)
                if (!isfinite(ref_final.channel(q).row(y)[x]))
                {
                    fprintf(stderr, "FAIL e2e nonfinite output\n");
                    return 1;
                }

    // Concurrent multi-thread stress (8 threads sharing same Net)
    std::atomic<int> err_count(0);
    std::vector<std::thread> threads;
    for (int t = 0; t < num_worker_threads; t++)
    {
        threads.emplace_back([&, t]() {
            for (int iter = 0; iter < 6; iter++)
            {
                ncnn::Mat out;
                if (run_decode_steps(out) != 0)
                {
                    err_count++;
                    return;
                }
                if (out.total() != ref_final.total())
                {
                    err_count++;
                    return;
                }
                for (size_t i = 0; i < out.total(); i++)
                {
                    if (fabsf(((const float*)out)[i] - ((const float*)ref_final)[i]) > 1e-3f)
                    {
                        err_count++;
                        return;
                    }
                }
            }
            (void)t;
        });
    }
    for (auto& th : threads) th.join();

    if (err_count.load() > 0)
    {
        fprintf(stderr, "FAIL e2e concurrent decode mismatches=%d\n", err_count.load());
        return 1;
    }
    if (verbose)
        printf("OK e2e LLM mini-graph + %d-thread concurrent decode\n", num_worker_threads);
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    bool run_gpu = false;
    bool tsan_only = false;
    bool verbose = false;
    int worker_threads = 8;
    std::string gpu_want = "any";

    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "--gpu") run_gpu = true;
        else if (a == "--tsan-only") tsan_only = true;
        else if (a == "--verbose") verbose = true;
        else if (a == "--gpu-device" && i + 1 < argc) { gpu_want = argv[++i]; run_gpu = true; }
        else if (a == "--threads" && i + 1 < argc) { worker_threads = atoi(argv[++i]); }
    }

    int gpu_device = 0;
#if NCNN_VULKAN
    if (run_gpu && !tsan_only)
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
    run_gpu = false;
#endif

    int fails = 0;

    if (!tsan_only)
    {
        const MhaCase cases[] = {
            // W4A8 block 32/64/128, with and without input scales, attn_mask, kv_cache, non-aligned dims
            {420, 16, 4, 16, 16, 16, 5, 5, 0, 0, 0},
            {420, 24, 3, 24, 16, 20, 7, 9, 1, 0, 0},
            {420, 32, 4, 35, 35, 35, 1, 1, 1, 1, 7},
            {421, 32, 4, 67, 67, 67, 3, 3, 1, 1, 5},
            {422, 64, 8, 128, 128, 128, 4, 4, 0, 1, 9},
            {430, 16, 4, 35, 35, 35, 5, 5, 1, 0, 0},
            {431, 32, 4, 64, 48, 48, 2, 2, 1, 1, 4},
            {432, 64, 4, 131, 131, 131, 3, 3, 0, 0, 0},
            // Cross-check W4 FP & W8
            {400, 16, 4, 32, 32, 32, 5, 5, 1, 0, 0},
            {800, 32, 4, 32, 32, 32, 4, 4, 1, 1, 3}
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
        {
            fails += test_mha_case(cases[i], 0x14a0000ull + i * 97, run_gpu, gpu_device, verbose);
        }
        printf("[mha_w4a8] cases=%zu fails=%d\n", sizeof(cases) / sizeof(cases[0]), fails);
    }

    int e2e_fail = test_e2e_llm_and_tsan(worker_threads, verbose);
    fails += e2e_fail;
    printf("[e2e_llm_tsan] fails=%d\n", e2e_fail);

#if NCNN_VULKAN
    if (run_gpu && !tsan_only)
        ncnn::destroy_gpu_instance();
#endif

    printf("SUMMARY: fails=%d\n", fails);
    return fails > 0 ? 1 : 0;
}
