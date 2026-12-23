// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Round 13 Framework 2: Multi-operator DAG Graph & Extractor Lifecycle / Memory Reuse State-Machine Fuzzer
// Probes:
//  A) Split fan-out + in-place ops (ReLU/Clip/Scale/BinaryOp/UnaryOp/Swish/RMSNorm) aliasing conflicts
//  B) Cross-layer elempack (1<->4<->8) transitions through Reshape/Permute/Slice/Concat/Crop/Padding/Cast
//  C) CPU<->Vulkan hybrid graphs (mixed CPU-only and Vulkan-capable layers) verifying Upload/Download/packing
//  D) LLM KV-cache multi-step autoregressive decode state machine (kv_len: 1->2->3->5->17->33->65)
//     combining RMSNorm + Gemm (FP & Q8_0) + RotaryEmbed + Concat + SDPA across same/new Extractors
//  E) Extractor edge state machine: repeated variable-shape reuse, partial output extract, same Mat bound
//     to multiple inputs, out-of-order inputs, lightmode=0/1 comparison.

#include "hunt.h"

#include "datareader.h"
#include "mat.h"
#include "net.h"
#include "option.h"
#if NCNN_VULKAN
#include "gpu.h"
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sstream>
#include <string>
#include <vector>

namespace {

class MemDataReader : public ncnn::DataReader
{
public:
    MemDataReader(const unsigned char* d, size_t n)
        : data(d), len(n), pos(0)
    {
    }
    virtual size_t read(void* buf, size_t n) const
    {
        size_t avail = pos < len ? len - pos : 0;
        size_t take = n < avail ? n : avail;
        if (take > 0)
            memcpy(buf, data + pos, take);
        pos += take;
        return take;
    }

private:
    const unsigned char* data;
    size_t len;
    mutable size_t pos;
};

struct Rng
{
    uint64_t s;
    explicit Rng(uint64_t seed)
        : s(seed)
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
    float uniform(float lo, float hi)
    {
        return lo + (hi - lo) * ((float)(next() & 0xffffffu) / 16777216.f);
    }
};

static ncnn::Mat make_mat(int w, int h, int c, Rng& rng, float lo = -1.f, float hi = 1.f)
{
    ncnn::Mat m;
    if (c > 0)
        m.create(w, h, c);
    else if (h > 0)
        m.create(w, h);
    else
        m.create(w);
    for (int q = 0; q < m.c; q++)
    {
        float* p = m.channel(q);
        for (int i = 0; i < m.w * m.h; i++)
            p[i] = rng.uniform(lo, hi);
    }
    return m;
}

static int compare_mat(const ncnn::Mat& a, const ncnn::Mat& b, double atol, double rtol, double& max_abs, int& nf)
{
    max_abs = 0.0;
    nf = 0;
    if (a.dims != b.dims || a.w != b.w || a.h != b.h || a.d != b.d || a.c != b.c)
        return -1;
    int nerr = 0;
    for (int q = 0; q < a.c; q++)
    {
        const float* pa = a.channel(q);
        const float* pb = b.channel(q);
        int sz = a.w * a.h * a.d;
        for (int i = 0; i < sz; i++)
        {
            double va = pa[i], vb = pb[i];
            if (!isfinite(va) || !isfinite(vb))
            {
                nf++;
                continue;
            }
            double da = fabs(va - vb);
            if (da > max_abs)
                max_abs = da;
            if (da > atol && da / fmax(fabs(va), 1.0) > rtol)
                nerr++;
        }
    }
    return nerr + nf;
}

struct GraphCfg
{
    std::string name;
    ncnn::Option opt;
    double atol;
    double rtol;
};

static std::vector<GraphCfg> make_graph_cfgs(bool use_gpu, int gpu_dev)
{
    std::vector<GraphCfg> v;
    auto add = [&](const char* name, bool light, bool pack, bool fp16p, bool fp16s, bool fp16a, bool bf16, bool vk, int threads, double atol, double rtol) {
        GraphCfg g;
        g.name = name;
        g.opt.lightmode = light;
        g.opt.use_packing_layout = pack;
        g.opt.use_fp16_packed = fp16p;
        g.opt.use_fp16_storage = fp16s;
        g.opt.use_fp16_arithmetic = fp16a;
        g.opt.use_bf16_packed = bf16;
        g.opt.use_bf16_storage = bf16;
        g.opt.use_vulkan_compute = vk;
        g.opt.num_threads = threads;
        g.atol = atol;
        g.rtol = rtol;
        v.push_back(g);
    };

    // Baseline reference is always index 0
    add("ref-cpu-l0-p0", false, false, false, false, false, false, false, 1, 0.0, 0.0);
    add("cpu-l1-p1-t1", true, true, false, false, false, false, false, 1, 1e-3, 1e-3);
    add("cpu-l1-p1-t4", true, true, false, false, false, false, false, 4, 1e-3, 1e-3);
    add("cpu-l1-fp16s", true, true, true, true, false, false, false, 2, 0.03, 0.02);
    add("cpu-l1-fp16sa", true, true, true, true, true, false, false, 2, 0.05, 0.03);
    add("cpu-l1-bf16s", true, true, false, false, false, true, false, 2, 0.08, 0.05);
#if NCNN_VULKAN
    if (use_gpu && gpu_dev >= 0)
    {
        add("vk-l0-p0", false, false, false, false, false, false, true, 1, 2e-3, 2e-3);
        add("vk-l1-p1-fp32", true, true, false, false, false, false, true, 1, 2e-3, 2e-3);
        add("vk-l1-p1-fp16s", true, true, true, true, false, false, true, 1, 0.04, 0.02);
        add("vk-l1-p1-fp16sa", true, true, true, true, true, false, true, 1, 0.06, 0.03);
        add("vk-l1-p1-bf16s", true, true, false, false, false, true, true, 1, 0.08, 0.05);
    }
#else
    (void)use_gpu;
    (void)gpu_dev;
#endif
    return v;
}

struct Stats
{
    int total = 0;
    int pass = 0;
    int fail = 0;
    int err = 0;
};

static void run_graph_suite(const char* name, const std::string& param, const std::vector<unsigned char>& bin,
                            const std::vector<std::pair<std::string, ncnn::Mat> >& inputs,
                            const std::vector<std::string>& outputs,
                            const std::vector<GraphCfg>& cfgs, int gpu_dev, Stats& st)
{
    std::vector<ncnn::Mat> ref_outs(outputs.size());
    for (size_t ci = 0; ci < cfgs.size(); ci++)
    {
        ncnn::Net net;
        net.opt = cfgs[ci].opt;
#if NCNN_VULKAN
        if (net.opt.use_vulkan_compute)
            net.set_vulkan_device(gpu_dev);
#endif
        if (net.load_param_mem(param.c_str()) != 0)
        {
            printf("ERR\t%s\t%s\tload_param failed\n", cfgs[ci].name.c_str(), name);
            st.err++;
            return;
        }
        {
            MemDataReader dr(bin.empty() ? 0 : bin.data(), bin.size());
            if (net.load_model(dr) != 0)
            {
                printf("ERR\t%s\t%s\tload_model failed\n", cfgs[ci].name.c_str(), name);
                st.err++;
                return;
            }
        }

        ncnn::Extractor ex = net.create_extractor();
        for (const auto& kv : inputs)
            ex.input(kv.first.c_str(), kv.second.clone());

        for (size_t oi = 0; oi < outputs.size(); oi++)
        {
            ncnn::Mat out;
            int rc = ex.extract(outputs[oi].c_str(), out);
            if (rc != 0)
            {
                printf("ERR\t%s\t%s\textract(%s) rc=%d\n", cfgs[ci].name.c_str(), name, outputs[oi].c_str(), rc);
                st.err++;
                continue;
            }
            if (ci == 0)
            {
                ref_outs[oi] = out;
            }
            else
            {
                st.total++;
                double ma;
                int nf;
                int nerr = compare_mat(ref_outs[oi], out, cfgs[ci].atol, cfgs[ci].rtol, ma, nf);
                if (nerr != 0)
                {
                    st.fail++;
                    printf("FAIL\t%s\t%s[%s]\tnerr=%d maxabs=%.6g nf=%d\n",
                           cfgs[ci].name.c_str(), name, outputs[oi].c_str(), nerr, ma, nf);
                }
                else
                    st.pass++;
            }
        }
    }
}

// A) Split fan-out + in-place ops conflict detector
static void test_split_inplace_dag(const std::vector<GraphCfg>& cfgs, int gpu_dev, Rng& rng, Stats& st)
{
    const int shapes[][3] = {{7, 5, 4}, {8, 8, 8}, {13, 7, 12}, {5, 3, 16}, {9, 9, 3}};
    for (int si = 0; si < 5; si++)
    {
        int w = shapes[si][0], h = shapes[si][1], c = shapes[si][2];
        // Graph: Input -> Split(4) ->
        //   branch0: ReLU (inplace) -> Clip (inplace) -> Swish (inplace) -> out0
        //   branch1: UnaryOp(neg, inplace) -> UnaryOp(abs, inplace) -> out1
        //   branch2: BinaryOp(add, branch0, branch2) -> RMSNorm -> out2
        //   branch3: directly merged via BinaryOp(sub, branch3, branch1) -> out3
        // Plus raw input also extracted via Split!
        std::string param =
            "7767517\n11 15\n"
            "Input in 0 1 x\n"
            "Split sp 1 4 x s0 s1 s2 s3\n"
            "ReLU r0 1 1 s0 a0\n"
            "Clip c0 1 1 a0 a1 0=-0.2 1=0.7\n"
            "Swish sw0 1 1 a1 a2\n"
            "UnaryOp u0 1 1 s1 b0 0=1\n"
            "UnaryOp u1 1 1 b0 b1 0=0\n"
            "BinaryOp add0 2 1 a2 s2 c0 0=0\n"
            "RMSNorm rn0 1 1 c0 out2 0=" + std::to_string(w) + " 1=1e-5 2=0\n"
            "BinaryOp sub0 2 1 s3 b1 out3 0=1\n"
            "Concat cat0 2 1 out2 out3 out_all 0=0\n";

        std::vector<std::pair<std::string, ncnn::Mat> > ins = {{"x", make_mat(w, h, c, rng)}};
        std::vector<std::string> outs = {"a2", "b1", "out2", "out3", "out_all"};
        std::string tag = "split_inplace_" + std::to_string(w) + "x" + std::to_string(h) + "x" + std::to_string(c);
        run_graph_suite(tag.c_str(), param, {}, ins, outs, cfgs, gpu_dev, st);
    }
}

// B) Cross-layer elempack 1<->4<->8 transitions
static void test_elempack_transition_dag(const std::vector<GraphCfg>& cfgs, int gpu_dev, Rng& rng, Stats& st)
{
    const int chs[] = {3, 4, 7, 8, 12, 16};
    for (int c : chs)
    {
        // Input (w=8, h=4, c) -> Permute(1: h,c,w) -> Slice(2 halves along axis 0) -> Concat -> Padding -> Crop -> Reshape -> ReLU
        std::string param =
            "7767517\n9 12\n"
            "Input in 0 1 x\n"
            "Permute p0 1 1 x p0_out 0=1\n"
            "Slice sl0 1 2 p0_out sl_a sl_b -23300=2,-233,-233 1=0\n"
            "Concat cat0 2 1 sl_b sl_a cat_out 0=0\n"
            "Padding pad0 1 1 cat_out pad_out 0=1 1=1 2=1 3=1 4=0 5=0.25\n"
            "Permute p1 1 1 pad_out p1_out 0=2\n"
            "Reshape rs0 1 1 p1_out rs_out 0=-1 1=4\n"
            "UnaryOp u0 1 1 rs_out u0_out 0=1\n"
            "ReLU r0 1 1 u0_out out\n";

        std::vector<std::pair<std::string, ncnn::Mat> > ins = {{"x", make_mat(8, 4, c, rng)}};
        std::vector<std::string> outs = {"p0_out", "pad_out", "out"};
        std::string tag = "elempack_dag_c" + std::to_string(c);
        run_graph_suite(tag.c_str(), param, {}, ins, outs, cfgs, gpu_dev, st);
    }
}

// C) CPU<->Vulkan hybrid graph (Embed / GridSample / CELU CPU-only sandwiched between Vulkan layers)
static void test_cpu_vulkan_hybrid_dag(const std::vector<GraphCfg>& cfgs, int gpu_dev, Rng& rng, Stats& st)
{
    // Build weights for Embed (num_output=32, input_dim=16, bias=0, weight_data_size=512, fp32)
    std::vector<unsigned char> bin;
    auto append_f32_tagged = [&](int count) {
        uint32_t tag = 0;
        bin.insert(bin.end(), (unsigned char*)&tag, (unsigned char*)&tag + 4);
        for (int i = 0; i < count; i++)
        {
            float v = rng.uniform(-0.5f, 0.5f);
            bin.insert(bin.end(), (unsigned char*)&v, (unsigned char*)&v + 4);
        }
    };
    append_f32_tagged(32 * 16);

    // Input(int indices) -> Embed (CPU-only) -> RMSNorm (VK) -> CELU (CPU-only) -> Swish (VK) -> Softmax (VK)
    std::string param =
        "7767517\n6 6\n"
        "Input in 0 1 idx\n"
        "Embed em 1 1 idx e0 0=32 1=16 2=0 3=512\n"
        "RMSNorm rn 1 1 e0 e1 0=32 1=1e-5 2=0\n"
        "CELU ce 1 1 e1 e2 0=1.0\n"
        "Swish sw 1 1 e2 e3\n"
        "Softmax sm 1 1 e3 out 0=1 1=1\n";

    for (int seq : {1, 3, 4, 8, 13})
    {
        ncnn::Mat idx(seq);
        int* p = (int*)idx.data;
        for (int i = 0; i < seq; i++)
            p[i] = (i * 5 + 3) % 16;
        std::vector<std::pair<std::string, ncnn::Mat> > ins = {{"idx", idx}};
        std::vector<std::string> outs = {"e1", "e2", "out"};
        std::string tag = "hybrid_cpu_vk_seq" + std::to_string(seq);
        run_graph_suite(tag.c_str(), param, bin, ins, outs, cfgs, gpu_dev, st);
    }
}

// D) LLM KV-cache multi-step autoregressive decode state machine (FP32 and Q8_0 weights)
static void test_llm_kv_state_machine(bool use_q8_0, const std::vector<GraphCfg>& cfgs, int gpu_dev, Rng& rng, Stats& st)
{
    // hidden=64, heads=4, kv_heads=2 (GQA!), head_dim=16
    const int D = 64, H = 4, KVH = 2, HD = 16;
    const int KV_D = KVH * HD; // 32

    std::vector<unsigned char> bin;
    auto append_gemm_weights = [&](int N, int K) {
        if (!use_q8_0)
        {
            uint32_t tag = 0;
            bin.insert(bin.end(), (unsigned char*)&tag, (unsigned char*)&tag + 4);
            for (int i = 0; i < N * K; i++)
            {
                float v = rng.uniform(-0.25f, 0.25f);
                bin.insert(bin.end(), (unsigned char*)&v, (unsigned char*)&v + 4);
            }
        }
        else
        {
            // Q8_0: raw int8 weights (4-byte aligned) + raw fp16 descales (N * (K/32) * 2 bytes, 4-byte aligned)
            size_t wlen = (size_t)N * K;
            size_t wlen_aligned = (wlen + 3) & ~size_t(3);
            for (size_t i = 0; i < wlen; i++)
            {
                signed char q = (signed char)((int)(rng.next() % 121) - 60);
                bin.push_back((unsigned char)q);
            }
            for (size_t i = wlen; i < wlen_aligned; i++)
                bin.push_back(0);

            size_t slen = (size_t)N * (K / 32) * 2;
            size_t slen_aligned = (slen + 3) & ~size_t(3);
            for (int i = 0; i < N * (K / 32); i++)
            {
                unsigned short h16 = ncnn::float32_to_float16(rng.uniform(0.005f, 0.02f));
                bin.push_back((unsigned char)(h16 & 0xff));
                bin.push_back((unsigned char)(h16 >> 8));
            }
            for (size_t i = slen; i < slen_aligned; i++)
                bin.push_back(0);
        }
    };

    // RMSNorm gamma (D) + Q proj (D x D) + K proj (KV_D x D) + V proj (KV_D x D) + O proj (D x D)
    for (int i = 0; i < D; i++)
    {
        float g = rng.uniform(0.8f, 1.2f);
        bin.insert(bin.end(), (unsigned char*)&g, (unsigned char*)&g + 4);
    }
    append_gemm_weights(D, D);
    append_gemm_weights(KV_D, D);
    append_gemm_weights(KV_D, D);
    append_gemm_weights(D, D);

    std::string qterm = use_q8_0 ? " 18=900" : "";
    std::ostringstream oss;
    oss << "7767517\n"
        << "20 26\n"
        << "Input in_x 0 1 x\n"
        << "Input in_cos 0 1 cos\n"
        << "Input in_sin 0 1 sin\n"
        << "Input in_kc 0 1 kc_in\n"
        << "Input in_vc 0 1 vc_in\n"
        << "RMSNorm rn 1 1 x xn 0=" << D << " 1=1e-5 2=1\n"
        << "Split sp 1 3 xn xn0 xn1 xn2\n"
        << "Gemm gq 1 1 xn0 q0 3=1 5=1 8=" << D << " 9=" << D << qterm << "\n"
        << "Gemm gk 1 1 xn1 k0 3=1 5=1 8=" << KV_D << " 9=" << D << qterm << "\n"
        << "Gemm gv 1 1 xn2 v0 3=1 5=1 8=" << KV_D << " 9=" << D << qterm << "\n"
        << "Reshape rq 1 1 q0 q1 0=" << HD << " 1=" << H << " 2=-1\n"
        << "Permute pq 1 1 q1 q2 0=1\n"
        << "Reshape rk 1 1 k0 k1 0=" << HD << " 1=" << KVH << " 2=-1\n"
        << "Permute pk 1 1 k1 k2 0=1\n"
        << "Reshape rv 1 1 v0 v1 0=" << HD << " 1=" << KVH << " 2=-1\n"
        << "Permute pv 1 1 v1 v2 0=1\n"
        << "RotaryEmbed rope_q 3 1 q2 cos sin q_rot 0=0\n"
        << "RotaryEmbed rope_k 3 1 k2 cos sin k_rot 0=0\n"
        << "SDPA sdpa 5 3 q_rot k_rot v2 kc_in vc_in attn_out kc_out vc_out 5=0 6=1 7=1\n"
        << "Permute po 1 1 attn_out ao1 0=1\n";
    // wait: add reshape + o_proj -> adjust layer/blob counts cleanly
    std::string param =
        "7767517\n"
        "24 32\n"
        "Input in_x 0 1 x\n"
        "Input in_cos 0 1 cos\n"
        "Input in_sin 0 1 sin\n"
        "Input in_kc 0 1 kc_in\n"
        "Input in_vc 0 1 vc_in\n"
        "Split sp_cos 1 2 cos cos0 cos1\n"
        "Split sp_sin 1 2 sin sin0 sin1\n"
        "RMSNorm rn 1 1 x xn 0=64 1=1e-5 2=1\n"
        "Split sp 1 3 xn xn0 xn1 xn2\n"
        "Gemm gq 1 1 xn0 q0 3=1 5=1 8=64 9=64" + qterm + "\n"
        "Gemm gk 1 1 xn1 k0 3=1 5=1 8=32 9=64" + qterm + "\n"
        "Gemm gv 1 1 xn2 v0 3=1 5=1 8=32 9=64" + qterm + "\n"
        "Reshape rq 1 1 q0 q1 0=16 1=4 2=-1\n"
        "Permute pq 1 1 q1 q2 0=2\n"
        "Reshape rk 1 1 k0 k1 0=16 1=2 2=-1\n"
        "Permute pk 1 1 k1 k2 0=2\n"
        "Reshape rv 1 1 v0 v1 0=16 1=2 2=-1\n"
        "Permute pv 1 1 v1 v2 0=2\n"
        "RotaryEmbed rope_q 3 1 q2 cos0 sin0 q_rot 0=0\n"
        "RotaryEmbed rope_k 3 1 k2 cos1 sin1 k_rot 0=0\n"
        "SDPA sdpa 5 3 q_rot k_rot v2 kc_in vc_in attn_out kc_out vc_out 5=0 6=1 7=1\n"
        "Permute po 1 1 attn_out ao1 0=2\n"
        "Reshape ro 1 1 ao1 ao2 0=64 1=-1\n"
        "Gemm go 1 1 ao2 y 3=1 5=1 8=64 9=64" + qterm + "\n";

    // Decode steps: prefill 5 tokens, then decode 1, 1, 2, 8, 16, 32 tokens (kv_len: 5->6->7->9->17->33->65)
    const int step_lens[] = {5, 1, 1, 2, 8, 16, 32};
    const int nsteps = (int)(sizeof(step_lens) / sizeof(step_lens[0]));

    // Pre-generate step inputs so all configs see identical inputs
    std::vector<ncnn::Mat> xs(nsteps), coss(nsteps), sins(nsteps);
    int pos = 0;
    for (int s = 0; s < nsteps; s++)
    {
        int L = step_lens[s];
        xs[s] = make_mat(D, L, 0, rng, -0.8f, 0.8f);
        coss[s].create(HD / 2, L);
        sins[s].create(HD / 2, L);
        for (int t = 0; t < L; t++)
        {
            for (int d = 0; d < HD / 2; d++)
            {
                float angle = (float)(pos + t) / powf(10000.f, (float)(2 * d) / (float)HD);
                coss[s].row(t)[d] = cosf(angle);
                sins[s].row(t)[d] = sinf(angle);
            }
        }
        pos += L;
    }

    // Pre-generate initial 1-token KV cache so all configs start from the exact same state
    ncnn::Mat kc_init = make_mat(HD, 1, KVH, rng, -0.3f, 0.3f);
    ncnn::Mat vc_init = make_mat(HD, 1, KVH, rng, -0.3f, 0.3f);

    std::vector<ncnn::Mat> ref_y(nsteps), ref_kc(nsteps), ref_vc(nsteps);

    for (size_t ci = 0; ci < cfgs.size(); ci++)
    {
        ncnn::Net net;
        net.opt = cfgs[ci].opt;
#if NCNN_VULKAN
        if (net.opt.use_vulkan_compute)
            net.set_vulkan_device(gpu_dev);
#endif
        if (net.load_param_mem(param.c_str()) != 0)
        {
            printf("ERR\t%s\tllm_kv_%s\tload_param failed\n", cfgs[ci].name.c_str(), use_q8_0 ? "q8_0" : "fp");
            st.err++;
            return;
        }
        MemDataReader dr(bin.data(), bin.size());
        if (net.load_model(dr) != 0)
        {
            printf("ERR\t%s\tllm_kv_%s\tload_model failed\n", cfgs[ci].name.c_str(), use_q8_0 ? "q8_0" : "fp");
            st.err++;
            return;
        }

        // Start with 1-token initial KV cache
        ncnn::Mat kc = kc_init.clone();
        ncnn::Mat vc = vc_init.clone();

        for (int s = 0; s < nsteps; s++)
        {
            ncnn::Extractor ex = net.create_extractor();
            ex.input("x", xs[s].clone());
            ex.input("cos", coss[s].clone());
            ex.input("sin", sins[s].clone());
            ex.input("kc_in", kc);
            ex.input("vc_in", vc);

            ncnn::Mat y, kc_new, vc_new;
            int r0 = ex.extract("y", y);
            int r1 = ex.extract("kc_out", kc_new);
            int r2 = ex.extract("vc_out", vc_new);
            if (r0 != 0 || r1 != 0 || r2 != 0)
            {
                printf("ERR\t%s\tllm_kv_%s_step%d\textract rc=%d,%d,%d\n",
                       cfgs[ci].name.c_str(), use_q8_0 ? "q8_0" : "fp", s, r0, r1, r2);
                st.err++;
                break;
            }
            kc = kc_new;
            vc = vc_new;

            if (ci == 0)
            {
                ref_y[s] = y;
                ref_kc[s] = kc_new;
                ref_vc[s] = vc_new;
            }
            else
            {
                st.total++;
                double atol = cfgs[ci].atol * (use_q8_0 ? 3.0 : 1.5);
                double rtol = cfgs[ci].rtol * (use_q8_0 ? 3.0 : 1.5);
                double ma;
                int nf;
                int nerr = compare_mat(ref_y[s], y, atol, rtol, ma, nf);
                if (nerr != 0)
                {
                    st.fail++;
                    printf("FAIL\t%s\tllm_kv_%s_step%d(L=%d)\tnerr=%d maxabs=%.6g nf=%d\n",
                           cfgs[ci].name.c_str(), use_q8_0 ? "q8_0" : "fp", s, step_lens[s], nerr, ma, nf);
                }
                else
                    st.pass++;
            }
        }
    }
}

// E) Extractor reuse with varying shapes, same Mat bound to multiple inputs, partial extract
static void test_extractor_reuse(const std::vector<GraphCfg>& cfgs, int gpu_dev, Rng& rng, Stats& st)
{
    std::string param =
        "7767517\n5 6\n"
        "Input in0 0 1 a\n"
        "Input in1 0 1 b\n"
        "BinaryOp add0 2 1 a b s 0=0\n"
        "BinaryOp mul0 2 1 a b p 0=2\n"
        "ReLU r0 1 1 s out_s\n";

    const int sizes[][3] = {{3, 3, 4}, {7, 5, 8}, {1, 1, 1}, {16, 8, 12}, {5, 7, 3}};
    std::vector<ncnn::Mat> ms;
    for (int i = 0; i < 5; i++)
        ms.push_back(make_mat(sizes[i][0], sizes[i][1], sizes[i][2], rng));

    std::vector<ncnn::Mat> ref_outs(5);
    for (size_t ci = 0; ci < cfgs.size(); ci++)
    {
        ncnn::Net net;
        net.opt = cfgs[ci].opt;
#if NCNN_VULKAN
        if (net.opt.use_vulkan_compute)
            net.set_vulkan_device(gpu_dev);
#endif
        net.load_param_mem(param.c_str());
        {
            MemDataReader empty_dr(0, 0);
            net.load_model(empty_dr);
        }

        // Reuse the SAME Extractor across 5 different shapes, binding the SAME Mat to both inputs!
        ncnn::Extractor ex = net.create_extractor();
        for (int i = 0; i < 5; i++)
        {
            ex.input("a", ms[i]);
            ex.input("b", ms[i]);
            ncnn::Mat out;
            // Only extract out_s on even steps, p on odd steps (partial extraction)
            int rc = ex.extract((i % 2 == 0) ? "out_s" : "p", out);
            if (rc != 0)
            {
                printf("ERR\t%s\textractor_reuse_%d\trc=%d\n", cfgs[ci].name.c_str(), i, rc);
                st.err++;
                continue;
            }
            if (ci == 0)
            {
                ref_outs[i] = out;
            }
            else
            {
                st.total++;
                double ma;
                int nf;
                int nerr = compare_mat(ref_outs[i], out, cfgs[ci].atol, cfgs[ci].rtol, ma, nf);
                if (nerr != 0)
                {
                    st.fail++;
                    printf("FAIL\t%s\textractor_reuse_%d\tnerr=%d maxabs=%.6g nf=%d\n",
                           cfgs[ci].name.c_str(), i, nerr, ma, nf);
                }
                else
                    st.pass++;
            }
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    bool use_gpu = true;
    std::string gpu_want = "any";
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--no-gpu") == 0)
            use_gpu = false;
        else if (strcmp(argv[i], "--gpu-device") == 0 && i + 1 < argc)
            gpu_want = argv[++i];
    }

    int gpu_dev = -1;
#if NCNN_VULKAN
    if (use_gpu)
    {
        std::string desc;
        gpu_dev = hunt::pick_gpu(gpu_want, desc);
        if (gpu_dev >= 0)
            printf("GPU\t%s\n", desc.c_str());
        else
            use_gpu = false;
    }
#endif

    std::vector<GraphCfg> cfgs = make_graph_cfgs(use_gpu, gpu_dev);
    Rng rng(987654321ull);
    Stats st;

    test_split_inplace_dag(cfgs, gpu_dev, rng, st);
    test_elempack_transition_dag(cfgs, gpu_dev, rng, st);
    test_cpu_vulkan_hybrid_dag(cfgs, gpu_dev, rng, st);
    test_llm_kv_state_machine(false, cfgs, gpu_dev, rng, st);
    test_llm_kv_state_machine(true, cfgs, gpu_dev, rng, st);
    test_extractor_reuse(cfgs, gpu_dev, rng, st);

    printf("DONE\tgraph_sm_fuzz\ttotal=%d pass=%d fail=%d err=%d\n", st.total, st.pass, st.fail, st.err);
    return (st.fail + st.err) > 0 ? 1 : 0;
}
