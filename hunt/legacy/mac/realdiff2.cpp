// Real-config per-layer differential test.
//   collect <model.param> <tag> name=w[,h[,c]] ...          CNN models, one forward on CPU fp32 for shapes
//   collectllm <decoder.param> <tag> hidden half_dim prefill  LLM decoder, prefill + one decode step
//   run <configs.tsv> <from> <to>                              test configs [from, to)
// Config line: type \t shapes \t ntop \t params \t source
// shape: dims:w,h,d,c  (0: = empty)
#include "testutil.h"

#include "datareader.h"
#include "gpu.h"
#include "layer.h"
#include "modelbin.h"
#include "net.h"
#include "pipelinecache.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct LayerLine
{
    std::string type, name;
    std::vector<std::string> bottoms, tops;
    std::string params;
};

static int parse_param(const char* path, std::vector<LayerLine>& layers)
{
    std::ifstream f(path);
    if (!f) return -1;
    std::string line;
    std::getline(f, line); // magic
    std::getline(f, line); // counts
    while (std::getline(f, line))
    {
        std::istringstream ss(line);
        LayerLine l;
        int nb = 0, nt = 0;
        if (!(ss >> l.type >> l.name >> nb >> nt)) continue;
        for (int i = 0; i < nb; i++) { std::string s; ss >> s; l.bottoms.push_back(s); }
        for (int i = 0; i < nt; i++) { std::string s; ss >> s; l.tops.push_back(s); }
        std::string tok;
        while (ss >> tok) { if (!l.params.empty()) l.params += " "; l.params += tok; }
        layers.push_back(l);
    }
    return 0;
}

class ZeroReader : public ncnn::DataReader
{
public:
    virtual int scan(const char*, void*) const { return 0; }
    virtual size_t read(void* buf, size_t size) const { memset(buf, 0, size); return size; }
};

static std::string shape_str(const ncnn::Mat& m)
{
    if (m.empty()) return "0:";
    char buf[128];
    int c = m.c, h = m.h, w = m.w;
    if (m.dims == 1) w *= m.elempack;
    if (m.dims == 2) h *= m.elempack;
    if (m.dims >= 3) c *= m.elempack;
    sprintf(buf, "%d:%d,%d,%d,%d", m.dims, w, h, m.d, c);
    return buf;
}

static ncnn::Mat shape_mat(const std::string& s)
{
    int dims = 0, w = 0, h = 0, d = 0, c = 0;
    sscanf(s.c_str(), "%d:%d,%d,%d,%d", &dims, &w, &h, &d, &c);
    if (dims == 1) return RandomMat(w);
    if (dims == 2) return RandomMat(w, h);
    if (dims == 3) return RandomMat(w, h, c);
    if (dims == 4) return RandomMat(w, h, d, c);
    return ncnn::Mat();
}

static void emit(const LayerLine& l, const std::map<std::string, ncnn::Mat>& blobs, const std::string& tag)
{
    if (l.type == "Input" || l.type == "Split" || l.type == "Noop") return;
    std::string shapes;
    for (size_t i = 0; i < l.bottoms.size(); i++)
    {
        std::map<std::string, ncnn::Mat>::const_iterator it = blobs.find(l.bottoms[i]);
        if (i) shapes += ";";
        shapes += it == blobs.end() ? std::string("0:") : shape_str(it->second);
    }
    printf("%s\t%s\t%d\t%s\t%s:%s\n", l.type.c_str(), shapes.c_str(), (int)l.tops.size(), l.params.c_str(), tag.c_str(), l.name.c_str());
}

static void setup_cpu_opt(ncnn::Net& net)
{
    net.opt.use_vulkan_compute = false;
    net.opt.use_packing_layout = false;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = false;
    net.opt.use_bf16_storage = false;
    net.opt.lightmode = false;
    net.opt.num_threads = 4;
}

static int collect(int argc, char** argv)
{
    const char* path = argv[2];
    std::string tag = argv[3];
    std::vector<LayerLine> layers;
    if (parse_param(path, layers)) return -1;

    ncnn::Net net;
    setup_cpu_opt(net);
    if (net.load_param(path)) return -1;
    ZeroReader zr;
    net.load_model(zr);

    ncnn::Extractor ex = net.create_extractor();
    for (int i = 4; i < argc; i++)
    {
        char name[64];
        int w = 0, h = 0, c = 0;
        int n = sscanf(argv[i], "%63[^=]=%d,%d,%d", name, &w, &h, &c);
        ncnn::Mat m = n == 2 ? ncnn::Mat(w) : n == 3 ? ncnn::Mat(w, h) : ncnn::Mat(w, h, c);
        m.fill(0.5f);
        ex.input(name, m);
    }
    std::map<std::string, ncnn::Mat> blobs;
    for (size_t i = 0; i < layers.size(); i++)
        for (size_t j = 0; j < layers[i].tops.size(); j++)
        {
            ncnn::Mat m;
            if (ex.extract(layers[i].tops[j].c_str(), m) == 0) blobs[layers[i].tops[j]] = m;
        }
    for (size_t i = 0; i < layers.size(); i++) emit(layers[i], blobs, tag);
    return 0;
}

static void make_mask(int cur, int past, ncnn::Mat& m)
{
    m.create(past + cur, cur);
    m.fill(0.f);
    for (int i = 0; i < cur; i++)
        for (int j = past + i + 1; j < past + cur; j++) m.row(i)[j] = -10000.f;
}

static int collectllm(int argc, char** argv)
{
    const char* path = argv[2];
    std::string tag = argv[3];
    const int hidden = atoi(argv[4]);
    const int half = atoi(argv[5]);
    const int P = atoi(argv[6]);
    std::vector<LayerLine> layers;
    if (parse_param(path, layers)) return -1;

    ncnn::Net net;
    setup_cpu_opt(net);
    if (net.load_param(path)) return -1;
    ZeroReader zr;
    net.load_model(zr);

    std::vector<std::string> cache_in, cache_out;
    for (size_t i = 0; i < layers.size(); i++)
        if (layers[i].type == "SDPA" && layers[i].tops.size() == 3)
        {
            size_t nb = layers[i].bottoms.size();
            cache_in.push_back(layers[i].bottoms[nb - 2]);
            cache_in.push_back(layers[i].bottoms[nb - 1]);
            cache_out.push_back(layers[i].tops[1]);
            cache_out.push_back(layers[i].tops[2]);
        }

    std::vector<ncnn::Mat> caches;
    for (int step = 0; step < 2; step++)
    {
        const int cur = step == 0 ? P : 1;
        const int past = step == 0 ? 0 : P;
        ncnn::Mat emb(hidden, cur), mask, cosc(half, cur), sinc(half, cur);
        emb.fill(0.01f);
        cosc.fill(1.f);
        sinc.fill(0.f);
        make_mask(cur, past, mask);
        ncnn::Extractor ex = net.create_extractor();
        ex.input("in0", emb);
        ex.input("in1", mask);
        ex.input("in2", cosc);
        ex.input("in3", sinc);
        for (size_t i = 0; i < caches.size(); i++) ex.input(cache_in[i].c_str(), caches[i]);
        std::map<std::string, ncnn::Mat> blobs;
        for (size_t i = 0; i < layers.size(); i++)
            for (size_t j = 0; j < layers[i].tops.size(); j++)
            {
                ncnn::Mat m;
                if (ex.extract(layers[i].tops[j].c_str(), m) == 0) blobs[layers[i].tops[j]] = m;
            }
        for (size_t i = 0; i < cache_in.size(); i++)
            if (step > 0) blobs[cache_in[i]] = caches[i];
        for (size_t i = 0; i < layers.size(); i++) emit(layers[i], blobs, tag + (step == 0 ? "/prefill" : "/decode"));
        caches.resize(cache_out.size());
        for (size_t i = 0; i < cache_out.size(); i++) caches[i] = blobs[cache_out[i]].clone();
    }
    return 0;
}

// ---------------------------------------------------------------- run

class RecMB : public ncnn::ModelBin
{
public:
    std::string type;
    int num_output, group, bias_term, int8_scale_term, constantK;
    mutable std::vector<ncnn::Mat> mats;

    mutable int quant_state = 0;

    virtual ncnn::Mat load(int w, int t) const
    {
        const int idx = (int)mats.size();
        if (t == 4 || t == 6 || t == 8)
        {
            ncnn::Mat q(w, (size_t)1u);
            unsigned char* p = (unsigned char*)q.data;
            for (int i = 0; i < w; i++) p[i] = (unsigned char)RandomInt(0, 255);
            quant_state = 1;
            mats.push_back(q);
            return q;
        }
        if (quant_state && t == 1)
        {
            ncnn::Mat s(w);
            if (quant_state == 1) Randomize(s, 1500.f, 3000.f);
            else Randomize(s, 0.5f, 2.f);
            quant_state++;
            mats.push_back(s);
            return s;
        }
        ncnn::Mat m(w);
        float a = 1.2f;
        bool done = false;
        if ((type == "Convolution" || type == "ConvolutionDepthWise" || type == "InnerProduct" || type == "Convolution1D") && int8_scale_term && idx >= 1 + (bias_term ? 1 : 0))
        {
            const int sidx = idx - 1 - (bias_term ? 1 : 0);
            if (sidx == 0)
            {
                // weight scales from the generated weight, per output channel or group
                const ncnn::Mat& wt = mats[0];
                const int slice = (int)(wt.w / w);
                for (int i = 0; i < w; i++)
                {
                    float mx = 0.f;
                    for (int k = 0; k < slice; k++) mx = std::max(mx, fabsf(wt[i * slice + k]));
                    m[i] = mx == 0.f ? 1.f : 127.f / mx;
                }
            }
            else if (sidx == 1)
            {
                for (int i = 0; i < w; i++) m[i] = 127.f / 1.2f;
            }
            else
            {
                for (int i = 0; i < w; i++) m[i] = 10.f;
            }
            done = true;
        }
        if (!done && type == "BatchNorm" && idx == 2)
        {
            Randomize(m, 0.1f, 1.5f);
            done = true;
        }
        if (!done)
        {
            int fan_in = 0;
            if (type == "Gemm" && constantK > 0 && w % constantK == 0 && w > constantK) fan_in = constantK;
            else if (num_output > 0 && w > num_output && w % num_output == 0) fan_in = w / num_output;
            if (fan_in > 1) a = std::min(1.2f, 2.f / sqrtf((float)fan_in));
            Randomize(m, -a, a);
        }
        mats.push_back(m);
        return m;
    }
};

static void split(const std::string& s, char sep, std::vector<std::string>& out)
{
    out.clear();
    std::string cur;
    for (size_t i = 0; i < s.size(); i++)
    {
        if (s[i] == sep) { out.push_back(cur); cur.clear(); }
        else cur += s[i];
    }
    out.push_back(cur);
}

static void round_mats(const std::vector<ncnn::Mat>& in, std::vector<ncnn::Mat>& out, int mode)
{
    // mode 0 none, 1 fp16, 2 bf16
    ncnn::Option opt;
    opt.num_threads = 1;
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); i++)
    {
        if (mode == 0 || in[i].empty() || in[i].elembits() != 32) { out[i] = in[i]; continue; }
        ncnn::Mat tmp;
        if (mode == 1) { ncnn::cast_float32_to_float16(in[i], tmp, opt); ncnn::cast_float16_to_float32(tmp, out[i], opt); }
        else { ncnn::cast_float32_to_bfloat16(in[i], tmp, opt); ncnn::cast_bfloat16_to_float32(tmp, out[i], opt); }
    }
}

static ncnn::Mat int8_to_float(const ncnn::Mat& m)
{
    ncnn::Mat f;
    f.create_like(m);
    if (m.dims == 1) f.create(m.w);
    if (m.dims == 2) f.create(m.w, m.h);
    if (m.dims == 3) f.create(m.w, m.h, m.c);
    if (m.dims == 4) f.create(m.w, m.h, m.d, m.c);
    for (int q = 0; q < m.c; q++)
    {
        const signed char* p = m.channel(q);
        float* o = f.channel(q);
        for (int i = 0; i < m.w * m.h * m.d; i++) o[i] = p[i];
    }
    return f;
}

// returns normalized max error, -1 shape mismatch; nf = count of finite ref but non-finite out
static float diff(const std::vector<ncnn::Mat>& ref, const std::vector<ncnn::Mat>& out, int& nf, std::string& where)
{
    nf = 0;
    float worst = 0.f;
    if (ref.size() != out.size()) return -1.f;
    for (size_t k = 0; k < ref.size(); k++)
    {
        ncnn::Mat r = ref[k], o = out[k];
        if (r.empty() && o.empty()) continue;
        if (r.elempack != 1) { ncnn::Mat t; ncnn::convert_packing(r, t, 1); r = t; }
        if (o.elempack != 1) { ncnn::Mat t; ncnn::convert_packing(o, t, 1); o = t; }
        if (r.elembits() == 8) r = int8_to_float(r);
        if (o.elembits() == 8) o = int8_to_float(o);
        if (r.dims != o.dims || r.w != o.w || r.h != o.h || r.d != o.d || r.c != o.c) { where = "shape " + shape_str(r) + " vs " + shape_str(o); return -1.f; }
        float mref = 0.f, merr = 0.f;
        int wi = -1, wq = -1;
        for (int q = 0; q < r.c; q++)
        {
            const float* pr = r.channel(q);
            const float* po = o.channel(q);
            const int size = r.w * r.h * r.d;
            for (int i = 0; i < size; i++)
            {
                if (!isfinite(pr[i])) continue;
                mref = std::max(mref, fabsf(pr[i]));
                if (!isfinite(po[i])) { nf++; continue; }
                float e = fabsf(pr[i] - po[i]);
                if (e > merr) { merr = e; wi = i; wq = q; }
            }
        }
        float ne = merr / std::max(mref, 1e-6f);
        if (ne > worst)
        {
            worst = ne;
            char buf[160];
            const float* pr = r.channel(wq);
            const float* po = o.channel(wq);
            sprintf(buf, "out%d q=%d i=%d ref=%g got=%g maxref=%g", (int)k, wq, wi, pr[wi], po[wi], mref);
            where = buf;
        }
    }
    return worst;
}

struct Variant
{
    const char* name;
    int gpu, pack, fp16p, fp16s, fp16a, bf16p, bf16s, flag;
};

static const Variant variants[] = {
    {"c32p0", 0, 0, 0, 0, 0, 0, 0, 0},
    {"c16s-p0", 0, 0, 0, 1, 0, 0, 0, 0},
    {"c16sa-p0", 0, 0, 0, 1, 1, 0, 0, 0},
    {"cbf16s-p0", 0, 0, 0, 0, 0, 0, 1, 0},
    {"c32", 0, 1, 0, 0, 0, 0, 0, 0},
    {"c16s", 0, 1, 0, 1, 0, 0, 0, 0},
    {"c16sa", 0, 1, 0, 1, 1, 0, 0, 0},
    {"cbf16s", 0, 1, 0, 0, 0, 0, 1, 0},
    {"c32-mt", 0, 1, 0, 0, 0, 0, 0, TEST_LAYER_ENABLE_THREADING},
    {"c16sa-mt", 0, 1, 0, 1, 1, 0, 0, TEST_LAYER_ENABLE_THREADING},
    {"g32p0", 1, 0, 0, 0, 0, 0, 0, 0},
    {"g32", 1, 1, 0, 0, 0, 0, 0, 0},
    {"g16p", 1, 1, 1, 0, 0, 0, 0, 0},
    {"g16pa", 1, 1, 1, 0, 1, 0, 0, 0},
    {"g16s", 1, 1, 0, 1, 0, 0, 0, 0},
    {"g16sa", 1, 1, 0, 1, 1, 0, 0, 0},
    {"gbf16p", 1, 1, 0, 0, 0, 1, 0, 0},
    {"gbf16s", 1, 1, 0, 0, 0, 0, 1, 0},
};

static int run(int argc, char** argv)
{
    std::ifstream f(argv[2]);
    const int from = atoi(argv[3]);
    const int to = atoi(argv[4]);
    const char* only = argc > 5 ? argv[5] : 0;
    std::string line;
    int idx = -1;
    while (std::getline(f, line))
    {
        idx++;
        if (idx < from || idx >= to) continue;
        std::vector<std::string> fields;
        split(line, '\t', fields);
        if (fields.size() < 5) continue;
        const std::string& type = fields[0];
        if (only && type != only) continue;
        std::vector<std::string> shapes;
        split(fields[1], ';', shapes);
        const int ntop = atoi(fields[2].c_str());
        const int typeindex = ncnn::layer_to_index(type.c_str());
        if (typeindex < 0) { printf("%d\t%s\tSKIP unknown\n", idx, type.c_str()); continue; }

        printf("%d\tBEGIN\t%s\t%s\t%s\n", idx, type.c_str(), fields[1].c_str(), fields[4].c_str());
        fflush(stdout);

        std::string pstr = fields[3];
        TestParamDict pd;
        pd.load_param(pstr.c_str());

        SRAND(idx + 7767517);
        RecMB mb;
        mb.type = type;
        mb.num_output = pd.get(0, 0);
        mb.group = pd.get(7, 1);
        mb.bias_term = pd.get(5, 0);
        mb.int8_scale_term = pd.get(8, 0);
        mb.constantK = type == "Gemm" ? pd.get(9, 0) : 0;
        if (type == "Gemm" || type == "MultiHeadAttention" || type == "SDPA") mb.int8_scale_term = 0;
        bool one_blob = false;
        {
            ncnn::Layer* l = ncnn::create_layer_naive(typeindex);
            l->load_param(pd);
            l->load_model(mb);
            one_blob = l->one_blob_only;
            delete l;
        }
        std::vector<ncnn::Mat> weights = mb.mats;

        std::vector<ncnn::Mat> a;
        for (size_t i = 0; i < shapes.size(); i++) a.push_back(shape_mat(shapes[i]));

        std::vector<ncnn::Mat> ref[3];
        int refret[3];
        for (int m = 0; m < 3; m++)
        {
            std::vector<ncnn::Mat> am, wm;
            round_mats(a, am, m);
            round_mats(weights, wm, m);
            if (one_blob)
            {
                ref[m].resize(1);
                refret[m] = test_layer_naive(typeindex, pd, wm, am[0], ref[m][0], 0);
            }
            else
                refret[m] = test_layer_naive(typeindex, pd, wm, am, ntop, ref[m], 0);
        }

        std::string summary;
        std::string details;
        for (size_t v = 0; v < sizeof(variants) / sizeof(variants[0]); v++)
        {
            const Variant& vt = variants[v];
            if (getenv("RD_VARIANTS") && !strstr(getenv("RD_VARIANTS"), (std::string(",") + vt.name + ",").c_str())) continue;
            const int m = (vt.bf16p || vt.bf16s) ? 2 : (vt.fp16p || vt.fp16s) ? 1 : 0;
            if (refret[m] != 0 && refret[m] != 233) { summary += std::string(" ") + vt.name + "=REFFAIL"; continue; }
            std::vector<ncnn::Mat> am, wm;
            round_mats(a, am, m);
            round_mats(weights, wm, m);
            ncnn::Option opt;
            opt.num_threads = 1;
            opt.use_packing_layout = vt.pack;
            opt.use_fp16_packed = vt.fp16p;
            opt.use_fp16_storage = vt.fp16s;
            opt.use_fp16_arithmetic = vt.fp16a;
            opt.use_bf16_packed = vt.bf16p;
            opt.use_bf16_storage = vt.bf16s;
            if (getenv("RD_A55")) opt.use_a53_a55_optimized_kernel = atoi(getenv("RD_A55"));
            if (getenv("RD_SGEMM")) opt.use_sgemm_convolution = atoi(getenv("RD_SGEMM"));
            if (getenv("RD_WINO")) {
                int wv = atoi(getenv("RD_WINO"));
                opt.use_winograd_convolution = wv != 0;
                opt.use_winograd23_convolution = wv == 1 || wv == 23;
                opt.use_winograd43_convolution = wv == 1 || wv == 43;
                opt.use_winograd63_convolution = wv == 1 || wv == 63;
            }
            std::vector<ncnn::Mat> out;
            int ret;
#if NCNN_VULKAN
            if (vt.gpu)
            {
                ncnn::PipelineCache pipeline_cache(ncnn::get_gpu_device());
                opt.pipeline_cache = &pipeline_cache;
                if (one_blob)
                {
                    out.resize(1);
                    ret = test_layer_gpu(typeindex, pd, wm, opt, am[0], out[0], ncnn::Mat(), vt.flag);
                }
                else
                    ret = test_layer_gpu(typeindex, pd, wm, opt, am, ntop, out, std::vector<ncnn::Mat>(), vt.flag);
            }
            else
#else
            if (vt.gpu) continue;
#endif
            {
                if (one_blob)
                {
                    out.resize(1);
                    ret = test_layer_cpu(typeindex, pd, wm, opt, am[0], out[0], ncnn::Mat(), vt.flag);
                }
                else
                    ret = test_layer_cpu(typeindex, pd, wm, opt, am, ntop, out, std::vector<ncnn::Mat>(), vt.flag);
            }
            char buf[96];
            if (ret == 233) continue;
            if (ret != 0) { sprintf(buf, " %s=RET%d", vt.name, ret); summary += buf; continue; }
            int nf = 0;
            std::string where;
            float e = diff(ref[m], out, nf, where);
            if (e < 0) { sprintf(buf, " %s=SHAPE", vt.name); summary += buf; details += std::string("  ") + vt.name + " " + where + "\n"; continue; }
            sprintf(buf, " %s=%.2g%s", vt.name, e, nf ? "+NF" : "");
            summary += buf;
            const float thr = vt.fp16a ? 0.03f : (m ? 0.01f : 0.001f);
            if (e > thr || nf) details += std::string("  ") + vt.name + " " + where + (nf ? " nonfinite" : "") + "\n";
        }
        printf("%d\tRESULT\t%s\t%s\t%s\t%s\t%s\n", idx, type.c_str(), fields[1].c_str(), fields[4].c_str(), summary.c_str(), pstr.c_str());
        if (!details.empty()) printf("%s", details.c_str());
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 3) return 1;
    int ret = 1;
    if (!strcmp(argv[1], "collect")) ret = collect(argc, argv);
    if (!strcmp(argv[1], "collectllm")) ret = collectllm(argc, argv);
    if (!strcmp(argv[1], "run")) ret = run(argc, argv);
#if NCNN_VULKAN
    ncnn::destroy_gpu_instance();
#endif
    return ret;
}
