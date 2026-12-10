// LLM decoder differential: the decoders in ncnn's benchmark/models/llm with deterministic random
// weights, prefill + kv-cache decode steps, against ncnn's naive layers.
//   llmdiff key=value ...
//   models=qwen3_0.6b,llama3.2_1b|all   (benchmark/models/llm/<name>_decoder.ncnn.param under $WB_SRC
//                                        or dir=<path>)
//   blocks=2        decoder blocks kept (0 = all); the final RMSNorm is re-attached after the last kept block
//   prefill=1,37    prompt lengths; decode=4 single-token steps after each prompt, or chunks=1,5,1 for steps
//                   of those lengths (a chunk > 1 is a second prompt on top of the cache, like a chat turn)
//   isa=full,avx2,avx,sse2   x86 profiles, each a child process with NCNN_CPU_MASK (see _realw/cpu_mask.patch)
//   cpu=c32,c16s,cbf16s,c32-mt,c16s-mt,cbf16s-mt   gpu=g32,g16s,g16sa,g16sa-cm0
//   device=nvidia|none|<name substring>  vulkan device, picked by name / vendor 0x10de for nvidia; never an AMD one
//   kv=hint,free    hint: kvcache allocator (VkBlobAllocator on gpu) + max_seqlen_hint = prefill + 1 (cache grows
//                   during decode, like benchncnn_llm); free: no kvcache allocator, no hint (on gpu the cache then
//                   lives in the extractor's blob allocator, which kvcache.md advises against)
//   swiglu=0|1|0,1  1 rewrites Swish + BinaryOp mul into the SwiGLU layer
//   wq=0,800,802    Gemm weight block quantization (18=quantize_term, like benchncnn_llm int8g32 / int8g128);
//                   random int8 weights + per-block scales; cpu only (vulkan has no block quantized Gemm)
//   perlayer=1      per-layer check (every layer gets the reference activations; SDPA gets the cache this
//                   config built from reference inputs)  refthreads=8  mask=-10000 (causal mask value)
// Checks per (model, swiglu, prompt, isa, config, kv), err = max abs error / max abs reference:
//   layers@sN  worst layer of step N (s0 = prefill)        e2e@sN  logits of step N, own kv cache, vs reference
//   long       one prefill of prompt+decode tokens vs reference
//   cons       prefill-then-decode last logits vs one long prefill, same config (no reference involved)
//   ref        the naive reference itself: prefill-then-decode vs one long prefill (harness check)
// Lines: ok|FAIL <TAB> case fields <TAB> key=value ...; LFAIL lines name the failing layers.
#define _CRT_SECURE_NO_WARNINGS
#include "poison.h"

#include "cpu.h"
#include "gpu.h"
#include "layer.h"
#include "net.h"
#if NCNN_VULKAN
#include "command.h"
#endif

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#endif

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

// ---------------------------------------------------------------- args
static std::map<std::string, std::string> g_args;
static std::string arg(const char* k, const char* def)
{
    std::map<std::string, std::string>::const_iterator it = g_args.find(k);
    return it == g_args.end() ? std::string(def) : it->second;
}
static std::vector<std::string> split(const std::string& s, char sep)
{
    std::vector<std::string> v;
    std::string cur;
    for (size_t i = 0; i < s.size(); i++)
    {
        if (s[i] == sep)
        {
            if (!cur.empty()) v.push_back(cur);
            cur.clear();
        }
        else
            cur += s[i];
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}
static double now_s()
{
    return (double)clock() / CLOCKS_PER_SEC;
}

// ---------------------------------------------------------------- models
struct ModelInfo
{
    const char* name;
    int hidden;
    int rope_half; // cos/sin cache width (half the rotary dim)
    float theta;
};
static const ModelInfo g_models[] = {
    {"qwen3_0.6b", 1024, 64, 1000000.f},
    {"qwen2.5_0.5b", 896, 32, 1000000.f},
    {"llama3.2_1b", 2048, 32, 500000.f},
    {"hunyuan_0.5b_instruct", 1024, 64, 10000.f},
    {"minicpm4_0.5b", 1024, 32, 10000.f},
    {"tinyllama_1.1b", 2048, 32, 10000.f},
    {"youtu_llm_2b", 2048, 32, 10000.f}, // interleaved rope on the 64-dim rope part
};

struct PLayer
{
    std::string type, name;
    std::vector<std::string> bottoms, tops, params;
    std::string param(const char* id) const
    {
        const size_t n = strlen(id);
        for (size_t i = 0; i < params.size(); i++)
            if (params[i].compare(0, n, id) == 0 && params[i].size() > n && params[i][n] == '=') return params[i].substr(n + 1);
        return "";
    }
    int iparam(const char* id, int def) const
    {
        std::string v = param(id);
        return v.empty() ? def : atoi(v.c_str());
    }
};

static int read_param(const std::string& path, std::vector<PLayer>& layers)
{
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp) return -1;
    std::vector<char> line(1 << 20);
    int n = 0;
    while (fgets(line.data(), (int)line.size(), fp))
    {
        if (n++ < 2) continue;
        std::vector<std::string> t;
        for (char* tok = strtok(line.data(), " \t\r\n"); tok; tok = strtok(0, " \t\r\n")) t.push_back(tok);
        if (t.size() < 4) continue;
        PLayer l;
        l.type = t[0];
        l.name = t[1];
        const int nb = atoi(t[2].c_str()), nt = atoi(t[3].c_str());
        for (int i = 0; i < nb; i++) l.bottoms.push_back(t[4 + i]);
        for (int i = 0; i < nt; i++) l.tops.push_back(t[4 + nb + i]);
        for (size_t i = 4 + nb + nt; i < t.size(); i++) l.params.push_back(t[i]);
        layers.push_back(l);
    }
    fclose(fp);
    return 0;
}

static std::string write_param(const std::vector<PLayer>& layers)
{
    std::set<std::string> blobs;
    for (size_t i = 0; i < layers.size(); i++)
    {
        blobs.insert(layers[i].bottoms.begin(), layers[i].bottoms.end());
        blobs.insert(layers[i].tops.begin(), layers[i].tops.end());
    }
    char head[64];
    snprintf(head, sizeof(head), "7767517\n%d %d\n", (int)layers.size(), (int)blobs.size());
    std::string s = head;
    for (size_t i = 0; i < layers.size(); i++)
    {
        const PLayer& l = layers[i];
        char buf[64];
        snprintf(buf, sizeof(buf), " %d %d", (int)l.bottoms.size(), (int)l.tops.size());
        s += l.type + " " + l.name + buf;
        for (size_t j = 0; j < l.bottoms.size(); j++) s += " " + l.bottoms[j];
        for (size_t j = 0; j < l.tops.size(); j++) s += " " + l.tops[j];
        for (size_t j = 0; j < l.params.size(); j++) s += " " + l.params[j];
        s += "\n";
    }
    return s;
}

// keep the first `blocks` decoder blocks: cut before the input RMSNorm (0=hidden) of the next block and
// re-attach the final RMSNorm to the residual there
static int truncate_blocks(std::vector<PLayer>& layers, int blocks, int hidden)
{
    std::vector<size_t> sdpa;
    for (size_t i = 0; i < layers.size(); i++)
        if (layers[i].type == "SDPA") sdpa.push_back(i);
    if (blocks <= 0 || blocks >= (int)sdpa.size()) return (int)sdpa.size();
    char hs[32];
    snprintf(hs, sizeof(hs), "%d", hidden);
    int seen = 0;
    size_t cut = 0;
    for (size_t i = sdpa[blocks - 1] + 1; i < layers.size(); i++)
    {
        if (layers[i].type == "RMSNorm" && layers[i].param("0") == hs && ++seen == 2)
        {
            cut = i;
            break;
        }
    }
    if (!cut) return -1;
    PLayer final_norm = layers.back();
    if (final_norm.type != "RMSNorm" || final_norm.tops[0] != "out0") return -1;
    final_norm.bottoms[0] = layers[cut].bottoms[0];
    layers.resize(cut);
    layers.push_back(final_norm);
    return blocks;
}

// Swish(a) -> b, BinaryOp mul(b, c) -> d   =>   SwiGLU(a, c) -> d
static int fuse_swiglu(std::vector<PLayer>& layers)
{
    int n = 0;
    for (size_t i = 0; i < layers.size(); i++)
    {
        if (layers[i].type != "Swish") continue;
        const std::string b = layers[i].tops[0];
        for (size_t j = i + 1; j < layers.size(); j++)
        {
            PLayer& m = layers[j];
            if (m.type != "BinaryOp" || m.param("0") != "2" || m.bottoms.size() != 2 || m.bottoms[0] != b) continue;
            m.type = "SwiGLU";
            m.name = "swiglu_" + m.name;
            m.bottoms[0] = layers[i].bottoms[0];
            m.params.clear();
            layers.erase(layers.begin() + i);
            i--;
            n++;
            break;
        }
    }
    return n;
}

// deterministic random weights of sensible scale, laid out the way the layers' load_model reads them
static uint32_t g_seed = 1;
static float frand() // [-1, 1)
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return (g_seed >> 8) / 8388608.f - 1.f;
}

// 18=<term> on every Gemm that takes a constant transposed B, as benchncnn_llm does
static int set_weight_quant(std::vector<PLayer>& layers, int term)
{
    int n = 0;
    for (size_t i = 0; i < layers.size(); i++)
    {
        PLayer& l = layers[i];
        if (l.type != "Gemm" || l.iparam("4", 0) != 0 || l.iparam("5", 0) != 1 || l.iparam("3", 0) != 1 || l.iparam("2", 0) != 0 || !l.param("18").empty()) continue;
        char t[32];
        snprintf(t, sizeof(t), "18=%d", term);
        l.params.push_back(t);
        n++;
    }
    return n;
}

static void push_bytes(std::vector<float>& buf, const std::vector<signed char>& bytes)
{
    const size_t n = (bytes.size() + 3) / 4;
    const size_t old = buf.size();
    buf.resize(old + n, 0.f);
    memcpy(&buf[old], bytes.data(), bytes.size());
}

static int make_weights(const std::vector<PLayer>& layers, std::vector<float>& buf)
{
    for (size_t i = 0; i < layers.size(); i++)
    {
        const PLayer& l = layers[i];
        if (l.type == "Gemm")
        {
            if (l.iparam("4", 0) != 0 || l.iparam("5", 0) != 1) return -1;
            const int N = l.iparam("8", 0), K = l.iparam("9", 0), M = l.iparam("7", 0);
            const float a = sqrtf(3.f / K);
            const int term = l.iparam("18", 0);
            const int bits = term / 100;
            if (term && (term < 400 || (bits != 4 && bits != 6 && bits != 8))) return -1;
            if (bits)
            {
                // int8 / packed int4 / int6 codes, no flag; scales come after C
                const size_t kbytes = ((size_t)K * bits + 7) / 8;
                std::vector<signed char> q(kbytes * N);
                for (size_t k = 0; k < q.size(); k++) q[k] = (signed char)(bits == 8 ? (int)(frand() * 127.f) : (int)((frand() + 1.f) * 127.99f) - 128);
                push_bytes(buf, q);
            }
            else
            {
                buf.push_back(0.f); // raw fp32 flag
                for (size_t k = 0; k < (size_t)N * K; k++) buf.push_back(frand() * a);
            }
            const int bct = l.iparam("10", -1);
            if (l.iparam("6", 0) == 1 && bct != -1)
            {
                const size_t nc = bct == 0 ? 1 : bct == 1 || bct == 2 ? M : bct == 3 ? (size_t)N * M : N;
                buf.push_back(0.f);
                for (size_t k = 0; k < nc; k++) buf.push_back(frand() * 0.1f);
            }
            if (bits)
            {
                const int block = term % 10 == 0 ? 32 : term % 10 == 1 ? 64 : 128;
                const float qmax = bits == 8 ? 127.f : bits == 6 ? 31.f : 7.f;
                for (size_t k = 0; k < (size_t)((K + block - 1) / block) * N; k++) buf.push_back(qmax / a / (1.f + 0.5f * frand())); // q = w * scale
                if (term % 100 / 10 == 1)
                    for (int k = 0; k < K; k++) buf.push_back(1.f + 0.3f * frand());
            }
        }
        else if (l.type == "RMSNorm")
        {
            if (l.iparam("2", 1))
                for (int k = 0; k < l.iparam("0", 0); k++) buf.push_back(1.f + 0.2f * frand());
        }
        else if (l.type == "Convolution" || l.type == "InnerProduct" || l.type == "LayerNorm" || l.type == "MultiHeadAttention" || l.type == "MemoryData")
            return -1; // not in these decoders
    }
    return 0;
}

// ---------------------------------------------------------------- inputs
static float token_value(int pos, int i)
{
    uint32_t s = (uint32_t)pos * 2654435761u + (uint32_t)i * 40503u + 12345u;
    s ^= s >> 13;
    s *= 0x5bd1e995u;
    s ^= s >> 15;
    return ((s >> 8) / 8388608.f - 1.f) * 1.7320508f;
}

struct StepIn
{
    ncnn::Mat emb, mask, cosm, sinm;
};

static StepIn make_step(const ModelInfo& mi, int past, int cur, float maskv)
{
    StepIn s;
    s.emb.create(mi.hidden, cur);
    for (int t = 0; t < cur; t++)
        for (int i = 0; i < mi.hidden; i++) s.emb.row(t)[i] = token_value(past + t, i);
    s.mask.create(past + cur, cur);
    s.mask.fill(0.f);
    for (int t = 0; t < cur; t++)
        for (int j = past + t + 1; j < past + cur; j++) s.mask.row(t)[j] = maskv;
    s.cosm.create(mi.rope_half, cur);
    s.sinm.create(mi.rope_half, cur);
    for (int t = 0; t < cur; t++)
        for (int j = 0; j < mi.rope_half; j++)
        {
            const double inv = pow((double)mi.theta, -(double)j / mi.rope_half);
            const double a = (past + t) * inv;
            s.cosm.row(t)[j] = (float)cos(a);
            s.sinm.row(t)[j] = (float)sin(a);
        }
    return s;
}

// ---------------------------------------------------------------- compare
struct Diff
{
    float err, maxref;
    int nf, shape;
};

static Diff diff(const ncnn::Mat& r, const ncnn::Mat& o)
{
    Diff d = {0.f, 0.f, 0, 0};
    if (r.dims != o.dims || r.w != o.w || r.h != o.h || r.d != o.d || r.c != o.c || r.elemsize != 4u || o.elemsize != 4u || r.elempack != 1 || o.elempack != 1)
    {
        d.shape = 1;
        d.err = 1e9f;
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
            merr = std::max(merr, fabsf(pr[i] - po[i]));
        }
    }
    d.err = d.nf ? 1e9f : merr / std::max(d.maxref, 1e-6f);
    return d;
}

static int argmax(const ncnn::Mat& m)
{
    const float* p = m;
    int best = 0;
    for (int i = 1; i < (int)m.total(); i++)
        if (p[i] > p[best]) best = i;
    return best;
}

static std::string shape_str(const ncnn::Mat& m)
{
    char buf[64];
    snprintf(buf, sizeof(buf), "%d:%dx%dx%d", m.dims, m.w, m.h, m.c);
    return buf;
}

// ---------------------------------------------------------------- configs
struct Config
{
    const char* name;
    int gpu, fp16p, fp16s, fp16a, bf16s, threads, cm;
    float tl, te; // per-layer and end-to-end thresholds
    int light, sg, shm; // Round 11: lightmode, subgroup ops, shader local memory (1 = default on)
};

static const Config g_configs[] = {
    {"c32", 0, 0, 0, 0, 0, 1, 1, 1e-3f, 5e-3f},
    {"c16s", 0, 0, 1, 0, 0, 1, 1, 1e-2f, 5e-2f},
    {"cbf16s", 0, 0, 0, 0, 1, 1, 1, 3e-2f, 1e-1f},
    {"c32-mt", 0, 0, 0, 0, 0, 4, 1, 1e-3f, 5e-3f},
    {"c16s-mt", 0, 0, 1, 0, 0, 4, 1, 1e-2f, 5e-2f},
    {"cbf16s-mt", 0, 0, 0, 0, 1, 4, 1, 3e-2f, 1e-1f},
    {"g32", 1, 0, 0, 0, 0, 1, 1, 1e-3f, 5e-3f},
    {"g16s", 1, 1, 1, 0, 0, 1, 1, 1e-2f, 5e-2f},
    {"g16sa", 1, 1, 1, 1, 0, 1, 1, 3e-2f, 1e-1f},
    {"g32-cm0", 1, 0, 0, 0, 0, 1, 0, 1e-3f, 5e-3f},
    {"g16s-cm0", 1, 1, 1, 0, 0, 1, 0, 1e-2f, 5e-2f},
    {"g16sa-cm0", 1, 1, 1, 1, 0, 1, 0, 3e-2f, 1e-1f},
    // Round 11: bf16 storage on the gpu, lightmode off, subgroup / shader local memory off
    {"gbf16", 1, 0, 0, 0, 1, 1, 1, 3e-2f, 1e-1f},
    {"gbf16-cm0", 1, 0, 0, 0, 1, 1, 0, 3e-2f, 1e-1f},
    {"g32-light0", 1, 0, 0, 0, 0, 1, 1, 1e-3f, 5e-3f, 0, 1, 1},
    {"g16sa-light0", 1, 1, 1, 1, 0, 1, 1, 3e-2f, 1e-1f, 0, 1, 1},
    {"g16sa-sg0", 1, 1, 1, 1, 0, 1, 1, 3e-2f, 1e-1f, 1, 0, 1},
    {"g16sa-shm0", 1, 1, 1, 1, 0, 1, 1, 3e-2f, 1e-1f, 1, 1, 0},
    {"g32-shm0", 1, 0, 0, 0, 0, 1, 1, 1e-3f, 5e-3f, 1, 1, 0},
    {"c32-light0", 0, 0, 0, 0, 0, 1, 1, 1e-3f, 5e-3f, 0, 1, 1},
    {"c16sa", 0, 1, 1, 1, 0, 1, 1, 3e-2f, 1e-1f},
};

static const Config* find_config(const std::string& n)
{
    for (size_t i = 0; i < sizeof(g_configs) / sizeof(g_configs[0]); i++)
        if (n == g_configs[i].name) return &g_configs[i];
    return 0;
}

static bool explicit_flags(const Config& c)
{
    return c.light || c.sg || c.shm;
}

static void set_opt(ncnn::Option& opt, const Config& c)
{
    opt.lightmode = explicit_flags(c) ? c.light != 0 : true;
    if (explicit_flags(c))
    {
        opt.use_subgroup_ops = c.sg != 0;
        opt.use_shader_local_memory = c.shm != 0;
    }
    opt.num_threads = c.threads;
    opt.use_vulkan_compute = c.gpu;
    opt.use_packing_layout = true;
    opt.use_fp16_packed = c.fp16p || (c.fp16s && !c.gpu);
    opt.use_fp16_storage = c.fp16s;
    opt.use_fp16_arithmetic = c.fp16a;
    opt.use_bf16_packed = c.bf16s;
    opt.use_bf16_storage = c.bf16s;
    opt.use_cooperative_matrix = c.cm;
}

static ncnn::Layer* naive_creator(void* userdata)
{
    return ncnn::create_layer_naive((int)(intptr_t)userdata);
}

// ---------------------------------------------------------------- one model
struct Session
{
    // per-config kv cache state, cpu Mat or vulkan VkMat
    std::vector<ncnn::Mat> m;
#if NCNN_VULKAN
    std::vector<ncnn::VkMat> v;
#endif
    void release()
    {
        for (size_t i = 0; i < m.size(); i++) m[i].release();
#if NCNN_VULKAN
        for (size_t i = 0; i < v.size(); i++) v[i].release();
#endif
    }
};

struct KvSetup
{
    ncnn::Allocator* alloc;
#if NCNN_VULKAN
    ncnn::VkAllocator* valloc;
#endif
    int hint;
};

static void setup_extractor(ncnn::Extractor& ex, const KvSetup& kv)
{
    if (kv.alloc) ex.set_kvcache_allocator(kv.alloc);
#if NCNN_VULKAN
    if (kv.valloc) ex.set_kvcache_vkallocator(kv.valloc);
#endif
    if (kv.hint) ex.set_kvcache_max_seqlen_hint(kv.hint);
}

static int g_fail = 0;
static void result(bool ok, const std::string& name, const char* fmt, ...)
{
    if (!ok) g_fail++;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    printf("%s\t%s\t%s\n", ok ? "ok" : "FAIL", name.c_str(), buf);
    fflush(stdout);
}

static std::string fmt_case(const char* a, const std::string& b, const std::string& c, const std::string& d, const std::string& e)
{
    return std::string(a) + "\t" + b + "\t" + c + "\t" + d + "\t" + e;
}

struct Model
{
    ModelInfo mi;
    std::string tag; // name + blocks + swiglu
    std::string dec_param, proj_param;
    std::vector<float> dec_w, proj_w;
    std::vector<int> sdpa_layers; // layer indexes in the decoder
    int in_idx[4], out_idx;
    int wq;
};

static int run_model(Model& md, const std::vector<int>& prefills, const std::vector<int>& chunks, const std::vector<const Config*>& cfgs, const std::vector<std::string>& kvs, const std::string& isa, int gpu_device)
{
    const float maskv = (float)atof(arg("mask", "-10000").c_str());
    const bool perlayer = arg("perlayer", "1") == "1";

    std::set<int> types;
    {
        ncnn::Net probe;
        probe.load_param_mem(md.dec_param.c_str());
        for (size_t i = 0; i < probe.layers().size(); i++) types.insert(probe.layers()[i]->typeindex);
        types.insert(ncnn::layer_to_index("Gemm"));
    }

    // reference: every layer naive, fp32, no packing
    ncnn::Net ref, refp;
    ncnn::Net* refs[2] = {&ref, &refp};
    for (int r = 0; r < 2; r++)
    {
        ncnn::Net& n = *refs[r];
        n.opt.lightmode = false;
        n.opt.num_threads = atoi(arg("refthreads", "8").c_str());
        n.opt.use_vulkan_compute = false;
        n.opt.use_packing_layout = false;
        n.opt.use_fp16_packed = n.opt.use_fp16_storage = n.opt.use_fp16_arithmetic = false;
        n.opt.use_bf16_packed = n.opt.use_bf16_storage = false;
        for (std::set<int>::iterator it = types.begin(); it != types.end(); ++it)
            n.register_custom_layer(*it, naive_creator, 0, (void*)(intptr_t)*it);
    }
    if (ref.load_param_mem(md.dec_param.c_str()) || refp.load_param_mem(md.proj_param.c_str())) return -1;
    if (ref.load_model((const unsigned char*)md.dec_w.data()) != md.dec_w.size() * 4) return -2;
    if (refp.load_model((const unsigned char*)md.proj_w.data()) != md.proj_w.size() * 4) return -2;

    const std::vector<ncnn::Blob>& blobs = ref.blobs();
    const std::vector<ncnn::Layer*>& layers = ref.layers();
    const char* in_names[4] = {"in0", "in1", "in2", "in3"};
    for (int k = 0; k < 4; k++) md.in_idx[k] = -1;
    md.out_idx = -1;
    md.sdpa_layers.clear();
    for (size_t i = 0; i < blobs.size(); i++)
    {
        for (int k = 0; k < 4; k++)
            if (blobs[i].name == in_names[k]) md.in_idx[k] = (int)i;
        if (blobs[i].name == "out0") md.out_idx = (int)i;
    }
    for (size_t i = 0; i < layers.size(); i++)
        if (layers[i]->type == "SDPA" && layers[i]->tops.size() == 3) md.sdpa_layers.push_back((int)i);

    for (size_t pi = 0; pi < prefills.size(); pi++)
    {
        const int P = prefills[pi];
        const int nsteps = 1 + (int)chunks.size();
        std::vector<int> past_of(nsteps), cur_of(nsteps);
        int total = P;
        std::string ctag;
        for (int s = 0; s < nsteps; s++)
        {
            past_of[s] = s == 0 ? 0 : total;
            cur_of[s] = s == 0 ? P : chunks[s - 1];
            if (s > 0) total += cur_of[s];
            if (s > 0) ctag += (s > 1 ? "." : "") + std::to_string(cur_of[s]);
        }
        const int decode = total - P;
        char ptag[64];
        snprintf(ptag, sizeof(ptag), "p%d+%s", P, ctag.c_str());

        // ---- reference chain and long prefill
        double t0 = now_s();
        std::vector<std::vector<ncnn::Mat> > rb(nsteps);
        std::vector<ncnn::Mat> rlogits(nsteps);
        std::vector<StepIn> steps(nsteps);
        std::vector<ncnn::Mat> rcache(md.sdpa_layers.size() * 2);
        for (int s = 0; s < nsteps; s++)
        {
            const int past = past_of[s];
            const int cur = cur_of[s];
            steps[s] = make_step(md.mi, past, cur, maskv);
            ncnn::Extractor ex = ref.create_extractor();
            ex.input(md.in_idx[0], steps[s].emb);
            ex.input(md.in_idx[1], steps[s].mask);
            ex.input(md.in_idx[2], steps[s].cosm);
            ex.input(md.in_idx[3], steps[s].sinm);
            for (size_t c = 0; c < md.sdpa_layers.size(); c++)
            {
                const ncnn::Layer* l = layers[md.sdpa_layers[c]];
                if (!rcache[c * 2].empty())
                {
                    ex.input(l->bottoms[4], rcache[c * 2]);
                    ex.input(l->bottoms[5], rcache[c * 2 + 1]);
                }
            }
            rb[s].resize(blobs.size());
            for (size_t i = 0; i < blobs.size(); i++)
            {
                ncnn::Mat m;
                if (ex.extract((int)i, m) == 0 && !m.empty()) rb[s][i] = m.clone();
            }
            for (size_t c = 0; c < md.sdpa_layers.size(); c++)
            {
                const ncnn::Layer* l = layers[md.sdpa_layers[c]];
                rcache[c * 2] = rb[s][l->tops[1]];
                rcache[c * 2 + 1] = rb[s][l->tops[2]];
            }
            ncnn::Mat last = rb[s][md.out_idx].row_range(cur - 1, 1).clone();
            ncnn::Extractor ex2 = refp.create_extractor();
            ex2.input("in0", last);
            ex2.extract("out0", rlogits[s]);
            rlogits[s] = rlogits[s].clone();
        }
        ncnn::Mat rlong;
        {
            StepIn sl = make_step(md.mi, 0, P + decode, maskv);
            ncnn::Extractor ex = ref.create_extractor();
            ex.input("in0", sl.emb);
            ex.input("in1", sl.mask);
            ex.input("in2", sl.cosm);
            ex.input("in3", sl.sinm);
            ncnn::Mat h;
            ex.extract("out0", h);
            ncnn::Mat last = h.row_range(P + decode - 1, 1).clone();
            ncnn::Extractor ex2 = refp.create_extractor();
            ex2.input("in0", last);
            ex2.extract("out0", rlong);
            rlong = rlong.clone();
        }
        {
            Diff d = diff(rlong, rlogits[nsteps - 1]);
            // W8A8 quantizes activations per row: a 1e-7 difference between the prefill and decode kernels flips
            // int8 rounding ties, so even the naive layers disagree at the 1e-2 level there
            result(d.err < (md.wq >= 800 ? 5e-2f : 1e-4f), fmt_case(md.tag.c_str(), ptag, isa, "naive", "-") + "\tref", "err=%.3g\tmaxref=%.4g\targmax=%d/%d\tsecs=%.1f", d.err, d.maxref, argmax(rlong), argmax(rlogits[nsteps - 1]), now_s() - t0);
        }
        rcache.clear();

        // ---- tested configs
        for (size_t ci = 0; ci < cfgs.size(); ci++)
        {
            Config c = *cfgs[ci];
            if (md.wq >= 800)
            {
                // dynamic per-block activation quantization: a rounding tie can flip one int8 step
                c.tl = std::max(c.tl, 1e-2f);
                c.te = std::max(c.te, 5e-2f);
            }
            ncnn::Net net, netp;
            set_opt(net.opt, c);
            set_opt(netp.opt, c);
#if NCNN_VULKAN
            ncnn::VulkanDevice* vkdev = 0;
            if (c.gpu)
            {
                vkdev = ncnn::get_gpu_device(gpu_device);
                net.set_vulkan_device(vkdev);
                netp.set_vulkan_device(vkdev);
            }
#endif
            double tl0 = now_s();
            if (net.load_param_mem(md.dec_param.c_str()) || netp.load_param_mem(md.proj_param.c_str())
                    || net.load_model((const unsigned char*)md.dec_w.data()) != md.dec_w.size() * 4
                    || netp.load_model((const unsigned char*)md.proj_w.data()) != md.proj_w.size() * 4)
            {
                result(false, fmt_case(md.tag.c_str(), ptag, isa, c.name, "-") + "\tload", "load failed");
                continue;
            }
            const double load_secs = now_s() - tl0;

            for (size_t ki = 0; ki < kvs.size(); ki++)
            {
                const std::string& kvname = kvs[ki];
                const std::string base = fmt_case(md.tag.c_str(), ptag, isa, c.name, kvname);
                double tc0 = now_s();
                ncnn::UnlockedPoolAllocator kv_pool;
                kv_pool.set_size_compare_ratio(0.f);
                KvSetup kv = {0,
#if NCNN_VULKAN
                              0,
#endif
                              0};
#if NCNN_VULKAN
                ncnn::VkBlobAllocator* kv_vpool = c.gpu ? new ncnn::VkBlobAllocator(vkdev) : 0;
#endif
                if (kvname == "hint")
                {
                    kv.alloc = c.gpu ? 0 : &kv_pool;
#if NCNN_VULKAN
                    kv.valloc = kv_vpool;
#endif
                    kv.hint = P + 1;
                }

                // -- per layer: reference activations in, SDPA gets the cache this config built itself
                if (perlayer)
                {
                    Session pl;
                    pl.m.resize(md.sdpa_layers.size() * 2);
#if NCNN_VULKAN
                    pl.v.resize(md.sdpa_layers.size() * 2);
#endif
                    for (int s = 0; s < nsteps; s++)
                    {
                        float worst = 0.f;
                        std::string worst_name = "-";
                        int nbad = 0, nchecked = 0;
                        for (size_t li = 0; li < layers.size(); li++)
                        {
                            const ncnn::Layer* layer = layers[li];
                            if (layer->type == "Input" || layer->type == "Split") continue;
                            const bool is_sdpa = layer->type == "SDPA" && layer->tops.size() == 3;
                            const int sc = is_sdpa ? (int)(std::find(md.sdpa_layers.begin(), md.sdpa_layers.end(), (int)li) - md.sdpa_layers.begin()) : -1;
                            const size_t nb = is_sdpa ? layer->bottoms.size() - 2 : layer->bottoms.size();
                            bool ok = !rb[s][layer->tops[0]].empty();
                            for (size_t b = 0; b < nb; b++)
                                if (rb[s][layer->bottoms[b]].empty()) ok = false;
                            if (!ok) continue;

                            nchecked++;
                            ncnn::Extractor ex = net.create_extractor();
                            ex.set_light_mode(false);
                            setup_extractor(ex, kv);
                            for (size_t b = 0; b < nb; b++) ex.input(layer->bottoms[b], rb[s][layer->bottoms[b]]);
                            if (is_sdpa && s > 0)
                            {
                                if (c.gpu)
                                {
#if NCNN_VULKAN
                                    ex.input(layer->bottoms[4], pl.v[sc * 2]);
                                    ex.input(layer->bottoms[5], pl.v[sc * 2 + 1]);
                                    pl.v[sc * 2].release();
                                    pl.v[sc * 2 + 1].release();
#endif
                                }
                                else
                                {
                                    ex.input(layer->bottoms[4], pl.m[sc * 2]);
                                    ex.input(layer->bottoms[5], pl.m[sc * 2 + 1]);
                                    pl.m[sc * 2].release();
                                    pl.m[sc * 2 + 1].release();
                                }
                            }
                            ncnn::Mat out;
                            int ret = ex.extract(layer->tops[0], out);
                            for (size_t t = 1; !is_sdpa && ret == 0 && t < layer->tops.size(); t++)
                            {
                                // other tops (Slice): fold their error into the layer's
                                ncnn::Mat o2;
                                ret = ex.extract(layer->tops[t], o2);
                                Diff d2 = ret ? Diff{1e9f, 0.f, 0, 1} : diff(rb[s][layer->tops[t]], o2);
                                if (d2.err > c.tl)
                                    printf("LFAIL\t%s\tlayer\ts%d\t%zu\t%s\t%s:top%zu\tret=%d\terr=%.3g\tnf=%d\tshape=%d\tmaxref=%.4g\n", base.c_str(), s, li, layer->type.c_str(), layer->name.c_str(), t, ret, d2.err, d2.nf, d2.shape, d2.maxref);
                                if (d2.err > c.tl) nbad++;
                                if (d2.err > worst)
                                {
                                    worst = d2.err;
                                    worst_name = layer->type + ":" + layer->name;
                                }
                            }
                            if (is_sdpa && ret == 0)
                            {
                                if (c.gpu)
                                {
#if NCNN_VULKAN
                                    ncnn::VkCompute cmd(vkdev);
                                    ret = ex.extract(layer->tops[1], pl.v[sc * 2], cmd);
                                    if (ret == 0) ret = ex.extract(layer->tops[2], pl.v[sc * 2 + 1], cmd);
                                    if (ret == 0) ret = cmd.submit_and_wait();
#endif
                                }
                                else
                                {
                                    ret = ex.extract(layer->tops[1], pl.m[sc * 2], 1);
                                    if (ret == 0) ret = ex.extract(layer->tops[2], pl.m[sc * 2 + 1], 1);
                                }
                            }
                            Diff d = ret ? Diff{1e9f, 0.f, 0, 1} : diff(rb[s][layer->tops[0]], out);
                            if (d.err > c.tl)
                            {
                                nbad++;
                                printf("LFAIL\t%s\t%s\ts%d\t%zu\t%s\t%s\tret=%d\terr=%.3g\tnf=%d\tshape=%d\tmaxref=%.4g\tout=%s\tref=%s\tin=%s\n", base.c_str(), "layer", s, li, layer->type.c_str(), layer->name.c_str(), ret, d.err, d.nf, d.shape, d.maxref,
                                       ret ? "-" : shape_str(out).c_str(), shape_str(rb[s][layer->tops[0]]).c_str(), shape_str(rb[s][layer->bottoms[0]]).c_str());
                            }
                            if (d.err > worst || worst_name == "-")
                            {
                                worst = std::max(worst, d.err);
                                worst_name = layer->type + ":" + layer->name;
                            }
                        }
                        // lm head on the reference hidden state
                        {
                            const int cur = cur_of[s];
                            ncnn::Mat last = rb[s][md.out_idx].row_range(cur - 1, 1).clone();
                            ncnn::Extractor ex = netp.create_extractor();
                            ex.input("in0", last);
                            ncnn::Mat lg;
                            int ret = ex.extract("out0", lg);
                            Diff d = ret ? Diff{1e9f, 0.f, 0, 1} : diff(rlogits[s], lg);
                            if (d.err > c.tl)
                            {
                                nbad++;
                                printf("LFAIL\t%s\t%s\ts%d\t-\tGemm\tproj_out\tret=%d\terr=%.3g\tnf=%d\tshape=%d\tmaxref=%.4g\n", base.c_str(), "layer", s, ret, d.err, d.nf, d.shape, d.maxref);
                            }
                            if (d.err > worst)
                            {
                                worst = d.err;
                                worst_name = "Gemm:proj_out";
                            }
                        }
                        char cn[32];
                        snprintf(cn, sizeof(cn), "\tlayers@s%d", s);
                        result(nbad == 0, base + cn, "err=%.3g\tworst=%s\tbad=%d\tchecked=%d\tthr=%g", worst, worst_name.c_str(), nbad, nchecked + 1, c.tl);
                    }
                    pl.release();
                }

                // -- end to end, prefill then decode with the config's own cache
                ncnn::Mat last_logits;
                {
                    Session ses;
                    for (int s = 0; s < nsteps; s++)
                    {
                        const int cur = cur_of[s];
                        ncnn::Extractor ex = net.create_extractor();
                        setup_extractor(ex, kv);
                        ex.input("in0", steps[s].emb.clone());
                        ex.input("in1", steps[s].mask.clone());
                        ex.input("in2", steps[s].cosm.clone());
                        ex.input("in3", steps[s].sinm.clone());
                        int ret = 0;
                        ncnn::Mat hidden;
                        if (c.gpu)
                        {
#if NCNN_VULKAN
                            for (size_t i = 0; i < ses.v.size(); i++)
                            {
                                ex.input(layers[md.sdpa_layers[i / 2]]->bottoms[4 + i % 2], ses.v[i]);
                                ses.v[i].release();
                            }
                            ret = ex.extract("out0", hidden);
                            ncnn::VkCompute cmd(vkdev);
                            ses.v.resize(md.sdpa_layers.size() * 2);
                            for (size_t i = 0; ret == 0 && i < ses.v.size(); i++)
                                ret = ex.extract(layers[md.sdpa_layers[i / 2]]->tops[1 + i % 2], ses.v[i], cmd);
                            if (ret == 0) ret = cmd.submit_and_wait();
#endif
                        }
                        else
                        {
                            for (size_t i = 0; i < ses.m.size(); i++)
                            {
                                ex.input(layers[md.sdpa_layers[i / 2]]->bottoms[4 + i % 2], ses.m[i]);
                                ses.m[i].release();
                            }
                            ses.m.resize(md.sdpa_layers.size() * 2);
                            for (size_t i = 0; ret == 0 && i < ses.m.size(); i++)
                                ret = ex.extract(layers[md.sdpa_layers[i / 2]]->tops[1 + i % 2], ses.m[i], 1);
                            if (ret == 0) ret = ex.extract("out0", hidden);
                        }
                        ncnn::Mat lg;
                        if (ret == 0)
                        {
                            ncnn::Mat last = hidden.row_range(cur - 1, 1).clone();
                            ncnn::Extractor ex2 = netp.create_extractor();
                            ex2.input("in0", last);
                            ret = ex2.extract("out0", lg);
                        }
                        Diff d = ret ? Diff{1e9f, 0.f, 0, 1} : diff(rlogits[s], lg);
                        Diff dh = ret ? Diff{1e9f, 0.f, 0, 1} : diff(rb[s][md.out_idx].row_range(cur - 1, 1).clone(), hidden.row_range(cur - 1, 1).clone());
                        char cn[32];
                        snprintf(cn, sizeof(cn), "\te2e@s%d", s);
                        result(ret == 0 && d.err <= c.te, base + cn, "err=%.3g\thidden_err=%.3g\tret=%d\targmax=%d/%d\tthr=%g", d.err, dh.err, ret, ret ? -1 : argmax(lg), argmax(rlogits[s]), c.te);
                        if (s == nsteps - 1) last_logits = lg.clone();
                    }
                    ses.release();
                }

                // -- one long prefill of the same tokens
                {
                    StepIn sl = make_step(md.mi, 0, P + decode, maskv);
                    ncnn::Extractor ex = net.create_extractor();
                    setup_extractor(ex, kv);
                    ex.input("in0", sl.emb);
                    ex.input("in1", sl.mask);
                    ex.input("in2", sl.cosm);
                    ex.input("in3", sl.sinm);
                    ncnn::Mat h, lg;
                    int ret = ex.extract("out0", h);
                    if (ret == 0)
                    {
                        ncnn::Mat last = h.row_range(P + decode - 1, 1).clone();
                        ncnn::Extractor ex2 = netp.create_extractor();
                        ex2.input("in0", last);
                        ret = ex2.extract("out0", lg);
                    }
                    Diff d = ret ? Diff{1e9f, 0.f, 0, 1} : diff(rlong, lg);
                    result(ret == 0 && d.err <= c.te, base + "\tlong", "err=%.3g\tret=%d\targmax=%d/%d\tthr=%g", d.err, ret, ret ? -1 : argmax(lg), argmax(rlong), c.te);
                    Diff dc = (ret || last_logits.empty()) ? Diff{1e9f, 0.f, 0, 1} : diff(lg, last_logits);
                    result(ret == 0 && dc.err <= c.te, base + "\tcons", "err=%.3g\tthr=%g\tload_secs=%.1f\tsecs=%.1f", dc.err, c.te, load_secs, now_s() - tc0);
                }
#if NCNN_VULKAN
                delete kv_vpool;
#endif
            }
        }
    }
    return 0;
}

static int child_main(const std::string& isa)
{
    const std::string dir = g_args.count("dir") ? arg("dir", "") : std::string(getenv("WB_SRC") ? getenv("WB_SRC") : ".") + "/benchmark/models/llm";
    std::vector<std::string> names;
    if (arg("models", "qwen3_0.6b") == "all")
        for (size_t i = 0; i < sizeof(g_models) / sizeof(g_models[0]); i++) names.push_back(g_models[i].name);
    else
        names = split(arg("models", "qwen3_0.6b"), ',');
    std::vector<int> prefills;
    std::vector<std::string> ps = split(arg("prefill", "1,37"), ',');
    for (size_t i = 0; i < ps.size(); i++) prefills.push_back(atoi(ps[i].c_str()));
    std::vector<int> chunks;
    if (g_args.count("chunks"))
    {
        std::vector<std::string> cs = split(arg("chunks", ""), ',');
        for (size_t i = 0; i < cs.size(); i++) chunks.push_back(atoi(cs[i].c_str()));
    }
    else
        chunks.assign(atoi(arg("decode", "4").c_str()), 1);
    const int blocks = atoi(arg("blocks", "2").c_str());
    std::vector<std::string> kvs = split(arg("kv", "hint,free"), ',');
    std::vector<std::string> sw = split(arg("swiglu", "0"), ',');
    std::vector<std::string> wqs = split(arg("wq", "0"), ',');

    const bool gpu = isa == "gpu";
    std::vector<const Config*> cfgs;
    std::vector<std::string> cn = split(gpu ? arg("gpu", "g32,g16s,g16sa,g16sa-cm0") : arg("cpu", "c32,c16s,cbf16s,c32-mt,c16s-mt,cbf16s-mt"), ',');
    for (size_t i = 0; i < cn.size(); i++)
    {
        const Config* c = find_config(cn[i]);
        if (!c || c->gpu != (gpu ? 1 : 0))
        {
            printf("unknown %s config %s\n", gpu ? "gpu" : "cpu", cn[i].c_str());
            return 1;
        }
        cfgs.push_back(c);
    }

    printf("CPU\t%s\tavx=%d\tfma=%d\tf16c=%d\tavx2=%d\tavx_vnni=%d\tavx_ne_convert=%d\tavx512=%d\tavx512_bf16=%d\tavx512_fp16=%d\n", isa.c_str(),
           ncnn::cpu_support_x86_avx(), ncnn::cpu_support_x86_fma(), ncnn::cpu_support_x86_f16c(), ncnn::cpu_support_x86_avx2(),
           ncnn::cpu_support_x86_avx_vnni(), ncnn::cpu_support_x86_avx_ne_convert(), ncnn::cpu_support_x86_avx512(),
           ncnn::cpu_support_x86_avx512_bf16(), ncnn::cpu_support_x86_avx512_fp16());

    int gpu_device = -1;
    if (gpu)
    {
#if NCNN_VULKAN
        const std::string want = arg("device", "nvidia");
        for (int i = 0; i < ncnn::get_gpu_count(); i++)
        {
            const ncnn::GpuInfo& gi = ncnn::get_gpu_info(i);
            std::string name = gi.device_name();
            std::string lname = name;
            for (size_t k = 0; k < lname.size(); k++) lname[k] = (char)tolower(lname[k]);
            const bool match = want == "nvidia" ? gi.vendor_id() == 0x10de : lname.find(want) != std::string::npos;
            printf("GPU\t%d\t%s\tvendor=0x%04x\tfp16a=%d\tsubgroup=%u\tcoopmat=%d\t%s\n", i, name.c_str(), gi.vendor_id(), gi.support_fp16_arithmetic(), gi.subgroup_size(), gi.support_cooperative_matrix(), match && gi.vendor_id() != 0x1002 && gpu_device < 0 ? "<- selected" : "");
            if (match && gi.vendor_id() != 0x1002 && gpu_device < 0) gpu_device = i; // never the AMD integrated gpu
        }
#endif
        if (gpu_device < 0)
        {
            result(false, "gpu\tdevice", "no vulkan device matching '%s'", arg("device", "nvidia").c_str());
            return 1;
        }
    }

    for (size_t ni = 0; ni < names.size(); ni++)
    {
        const ModelInfo* mi = 0;
        for (size_t i = 0; i < sizeof(g_models) / sizeof(g_models[0]); i++)
            if (names[ni] == g_models[i].name) mi = &g_models[i];
        if (!mi)
        {
            printf("unknown model %s\n", names[ni].c_str());
            return 1;
        }
        for (size_t vi = 0; vi < sw.size() * wqs.size(); vi++)
        {
            const size_t si = vi / wqs.size();
            const int wq = atoi(wqs[vi % wqs.size()].c_str());
            if (gpu && wq) continue;
            Model md;
            md.mi = *mi;
            md.wq = wq;
            std::vector<PLayer> dec, proj;
            if (read_param(dir + "/" + mi->name + "_decoder.ncnn.param", dec) || read_param(dir + "/" + mi->name + "_proj_out.ncnn.param", proj))
            {
                result(false, std::string(mi->name) + "\tparam", "cannot read %s/%s_*.ncnn.param", dir.c_str(), mi->name);
                continue;
            }
            const int kept = truncate_blocks(dec, blocks, mi->hidden);
            const int fused = sw[si] == "1" ? fuse_swiglu(dec) : 0;
            if (wq && (set_weight_quant(dec, wq) == 0 || set_weight_quant(proj, wq) == 0))
            {
                result(false, std::string(mi->name) + "\tparam", "wq=%d applies to no Gemm", wq);
                continue;
            }
            if (kept < 0 || (sw[si] == "1" && fused == 0))
            {
                result(false, std::string(mi->name) + "\tparam", "truncate=%d swiglu=%d", kept, fused);
                continue;
            }
            char tag[128];
            snprintf(tag, sizeof(tag), "%s/b%d%s", mi->name, kept, sw[si] == "1" ? "/swiglu" : "");
            if (wq) snprintf(tag + strlen(tag), sizeof(tag) - strlen(tag), "/wq%d", wq);
            md.tag = tag;
            md.dec_param = write_param(dec);
            md.proj_param = write_param(proj);
            g_seed = 1;
            if (make_weights(dec, md.dec_w) || make_weights(proj, md.proj_w))
            {
                result(false, md.tag + "\tparam", "unsupported weight layout");
                continue;
            }
            printf("MODEL\t%s\tlayers=%zu\tdecoder_floats=%zu\tproj_floats=%zu\tswiglu_fused=%d\n", md.tag.c_str(), dec.size(), md.dec_w.size(), md.proj_w.size(), fused);
            fflush(stdout);
            int ret = run_model(md, prefills, chunks, cfgs, kvs, isa, gpu_device);
            if (ret) result(false, md.tag + "\trun", "ret=%d", ret);
        }
    }
#if NCNN_VULKAN
    ncnn::destroy_gpu_instance();
#endif
    return g_fail ? 3 : 0;
}

int main(int argc, char** argv)
{
    std::vector<std::string> pass;
    for (int i = 1; i < argc; i++)
    {
        const char* eq = strchr(argv[i], '=');
        if (!eq) continue;
        g_args[std::string(argv[i], eq - argv[i])] = eq + 1;
        if (strncmp(argv[i], "child=", 6) != 0) pass.push_back(argv[i]);
    }
    if (g_args.count("child"))
    {
        // Round 11: poison=<pattern> fills every fresh fastMalloc block (patches/poison_malloc.patch)
        if (arg("poison", "") != "") hunt::set_poison(hunt::poison_from_name(arg("poison", "")));
        return child_main(arg("child", ""));
    }

    // parent: one child per x86 profile (NCNN_CPU_MASK is read once at startup), one for the gpu
    struct Profile
    {
        const char* name;
        const char* mask;
    };
    static const Profile profiles[] = {
        {"full", ""},
        {"avx512", "avx512vnni,avx512bf16,avx512fp16"},
        {"avx2vnni", "avx512"},
        {"avx2", "avx512,avxvnni,avxneconvert"},
        {"avx", "avx2"},
        {"sse2", "avx"},
    };
    std::vector<std::string> runs = split(arg("isa", "full,avx2,avx,sse2"), ',');
    if (arg("device", "nvidia") != "none" && arg("gpu", "g32") != "none") runs.push_back("gpu");
    int bad = 0;
    for (size_t r = 0; r < runs.size(); r++)
    {
        const char* mask = 0;
        for (size_t i = 0; i < sizeof(profiles) / sizeof(profiles[0]); i++)
            if (runs[r] == profiles[i].name) mask = profiles[i].mask;
        if (!mask && runs[r] != "gpu")
        {
            printf("unknown isa profile %s\n", runs[r].c_str());
            return 1;
        }
        if (runs[r] != "gpu" && arg("cpu", "") == "none") continue;
#ifdef _WIN32
        _putenv_s("NCNN_CPU_MASK", mask ? mask : "");
#else
        setenv("NCNN_CPU_MASK", mask ? mask : "", 1);
#endif
        std::vector<std::string> a;
        a.push_back(argv[0]);
        a.push_back("child=" + runs[r]);
        a.insert(a.end(), pass.begin(), pass.end());
        fflush(stdout);
#ifdef _WIN32
        std::vector<const char*> av;
        for (size_t i = 0; i < a.size(); i++) av.push_back(a[i].c_str());
        av.push_back(0);
        intptr_t rc = _spawnv(_P_WAIT, argv[0], av.data());
#else
        std::string cmd;
        for (size_t i = 0; i < a.size(); i++) cmd += "'" + a[i] + "' ";
        int rc = system(cmd.c_str());
        rc = WIFEXITED(rc) ? WEXITSTATUS(rc) : 128;
#endif
        printf("CHILD\t%s\trc=%d\n", runs[r].c_str(), (int)rc);
        if (rc != 0 && rc != 3) printf("FAIL\t%s\tchild\tcrashed rc=%d\n", runs[r].c_str(), (int)rc);
        if (rc != 0) bad++;
    }
    printf("SUMMARY\truns=%zu\tbad=%d\n", runs.size(), bad);
    return bad ? 1 : 0;
}
