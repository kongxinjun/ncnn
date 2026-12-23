// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "hunt.h"
#include "poison.h"

#include "benchmark.h"
#include "cpu.h"
#include "datareader.h"
#include "layer_type.h"
#include "modelbin.h"
#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#include "layer/vulkan/gemm_vulkan.h"
#endif

#include <algorithm>
#include <cmath>
#include <ctype.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <typeinfo>

namespace hunt {

// ============================================================ helpers

std::vector<std::string> split(const std::string& s, char sep)
{
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < s.size(); i++)
    {
        if (s[i] == sep)
        {
            out.push_back(cur);
            cur.clear();
        }
        else
            cur += s[i];
    }
    out.push_back(cur);
    return out;
}

static std::string trim(const std::string& s)
{
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char)s[a])) a++;
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

// split at sep outside parentheses, so expressions like (a ? b : c) or max(a,b) stay whole
static std::vector<std::string> split_top(const std::string& s, char sep)
{
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    for (size_t i = 0; i < s.size(); i++)
    {
        if (s[i] == '(') depth++;
        if (s[i] == ')') depth--;
        if (s[i] == sep && depth == 0)
        {
            out.push_back(cur);
            cur.clear();
        }
        else
            cur += s[i];
    }
    out.push_back(cur);
    return out;
}

static std::vector<std::string> split_ws(const std::string& s)
{
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < s.size(); i++)
    {
        if (isspace((unsigned char)s[i]))
        {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        }
        else
            cur += s[i];
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// xorshift, independent of testutil so cases are reproducible from (seed, case id)
struct Rng
{
    unsigned long long s;
    explicit Rng(unsigned long long seed)
        : s(seed * 2654435761ull + 0x9e3779b97f4a7c15ull)
    {
        if (!s) s = 1;
    }
    unsigned long long next()
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float uniform(float a, float b)
    {
        float v = a + (b - a) * (float)((next() >> 11) * (1.0 / 9007199254740992.0));
        // never exactly halfway between two bf16 / fp16 values: the arm / x86 cpu casts round
        // those to even, the vulkan shaders and float32_to_bfloat16 round them up, and a one ulp
        // input difference shows as a large error after a normalization (round 12, LayerNorm)
        unsigned int u;
        memcpy(&u, &v, 4);
        if ((u & 0xffff) == 0x8000 || (u & 0x1fff) == 0x1000) u += 1;
        memcpy(&v, &u, 4);
        return v;
    }
};

static unsigned long long hash_str(const std::string& s)
{
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < s.size(); i++)
    {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::string mat_shape_str(const ncnn::Mat& m)
{
    char buf[128];
    if (m.dims == 1) snprintf(buf, sizeof(buf), "1:%d", m.w);
    else if (m.dims == 2) snprintf(buf, sizeof(buf), "2:%dx%d", m.w, m.h);
    else if (m.dims == 3) snprintf(buf, sizeof(buf), "3:%dx%dx%d", m.w, m.h, m.c);
    else if (m.dims == 4) snprintf(buf, sizeof(buf), "4:%dx%dx%dx%d", m.w, m.h, m.d, m.c);
    else snprintf(buf, sizeof(buf), "empty");
    return buf;
}

// ============================================================ expressions

struct Parser
{
    const char* p;
    const Vars& vars;
    bool ok;

    Parser(const char* s, const Vars& v)
        : p(s), vars(v), ok(true)
    {
    }

    void ws()
    {
        while (*p && isspace((unsigned char)*p)) p++;
    }
    bool eat(const char* tok)
    {
        ws();
        size_t n = strlen(tok);
        if (strncmp(p, tok, n) == 0)
        {
            p += n;
            return true;
        }
        return false;
    }

    double primary()
    {
        ws();
        if (eat("("))
        {
            double v = ternary();
            if (!eat(")")) ok = false;
            return v;
        }
        if (eat("-")) return -primary();
        if (eat("!")) return primary() == 0 ? 1 : 0;
        if (isdigit((unsigned char)*p) || *p == '.')
        {
            char* end = 0;
            double v = strtod(p, &end);
            p = end;
            return v;
        }
        if (*p == '$') p++;
        if (isalpha((unsigned char)*p) || *p == '_')
        {
            std::string name;
            while (isalnum((unsigned char)*p) || *p == '_') name += *p++;
            ws();
            if (*p == '(')
            {
                p++;
                std::vector<double> args;
                if (!eat(")"))
                {
                    for (;;)
                    {
                        args.push_back(ternary());
                        if (eat(")")) break;
                        if (!eat(","))
                        {
                            ok = false;
                            return 0;
                        }
                    }
                }
                if (name == "min" && args.size() == 2) return std::min(args[0], args[1]);
                if (name == "max" && args.size() == 2) return std::max(args[0], args[1]);
                if (name == "abs" && args.size() == 1) return fabs(args[0]);
                if (name == "ceil" && args.size() == 1) return ceil(args[0]);
                if (name == "floor" && args.size() == 1) return floor(args[0]);
                if (name == "idiv" && args.size() == 2) return args[1] == 0 ? 0 : floor(args[0] / args[1]);
                ok = false;
                return 0;
            }
            Vars::const_iterator it = vars.find(name);
            if (it == vars.end())
            {
                ok = false;
                return 0;
            }
            return it->second;
        }
        ok = false;
        return 0;
    }
    double mul()
    {
        double v = primary();
        for (;;)
        {
            if (eat("*")) v *= primary();
            else if (eat("/")) v /= primary();
            else if (eat("%"))
            {
                double d = primary();
                v = d == 0 ? 0 : fmod(v, d);
            }
            else
                return v;
        }
    }
    double add()
    {
        double v = mul();
        for (;;)
        {
            if (eat("+")) v += mul();
            else if (eat("-")) v -= mul();
            else
                return v;
        }
    }
    double cmp()
    {
        double v = add();
        for (;;)
        {
            if (eat("==")) v = v == add();
            else if (eat("!=")) v = v != add();
            else if (eat("<=")) v = v <= add();
            else if (eat(">=")) v = v >= add();
            else if (eat("<")) v = v < add();
            else if (eat(">")) v = v > add();
            else
                return v;
        }
    }
    double land()
    {
        double v = cmp();
        while (eat("&&"))
        {
            double r = cmp();
            v = (v != 0 && r != 0) ? 1 : 0;
        }
        return v;
    }
    double lor()
    {
        double v = land();
        while (eat("||"))
        {
            double r = land();
            v = (v != 0 || r != 0) ? 1 : 0;
        }
        return v;
    }
    double ternary()
    {
        double c = lor();
        if (eat("?"))
        {
            double a = ternary();
            if (!eat(":")) ok = false;
            double b = ternary();
            return c != 0 ? a : b;
        }
        return c;
    }
};

double eval_expr(const std::string& expr, const Vars& vars, bool* ok)
{
    Parser ps(expr.c_str(), vars);
    double v = ps.ternary();
    ps.ws();
    if (*ps.p) ps.ok = false;
    if (ok) *ok = ps.ok;
    return v;
}

// ============================================================ specs

static int parse_input(const std::string& v, InputSpec& in)
{
    // "w,h,c" or "w,h,c : lo,hi" or "w,h,c : int lo,hi" or "w,h,c : s8"
    in.lo = "-1.2";
    in.hi = "1.2";
    in.kind = 0;
    std::vector<std::string> parts = split_top(v, ':');
    in.shape = split_top(trim(parts[0]), ',');
    for (size_t i = 0; i < in.shape.size(); i++) in.shape[i] = trim(in.shape[i]);
    if (in.shape.empty() || in.shape.size() > 4) return -1;
    if (parts.size() > 1)
    {
        std::string r = trim(parts[1]);
        if (r == "s8")
        {
            in.kind = 2;
            return 0;
        }
        if (r.compare(0, 4, "int ") == 0)
        {
            in.kind = 1;
            r = trim(r.substr(4));
        }
        std::vector<std::string> lh = split_top(r, ',');
        if (lh.size() != 2) return -1;
        in.lo = trim(lh[0]);
        in.hi = trim(lh[1]);
    }
    return 0;
}

int load_specs(const char* path, std::vector<Spec>& specs)
{
    FILE* fp = fopen(path, "rb");
    if (!fp)
    {
        fprintf(stderr, "cannot open %s\n", path);
        return -1;
    }
    char line[8192];
    Spec* cur = 0;
    int lineno = 0;
    while (fgets(line, sizeof(line), fp))
    {
        lineno++;
        std::string s = trim(line);
        if (s.empty() || s[0] == '#') continue;
        if (s[0] == '[')
        {
            specs.push_back(Spec());
            cur = &specs.back();
            cur->name = trim(s.substr(1, s.find(']') - 1));
            cur->sample = 0;
            cur->outs = 1;
            cur->flags = 0;
            continue;
        }
        size_t eq = s.find('=');
        if (!cur || eq == std::string::npos)
        {
            fprintf(stderr, "%s:%d: expected [name] or key = value\n", path, lineno);
            fclose(fp);
            return -1;
        }
        std::string k = trim(s.substr(0, eq));
        std::string v = trim(s.substr(eq + 1));
        if (k == "type") cur->type = v;
        else if (k == "param") cur->param = v;
        else if (k == "input")
        {
            InputSpec in;
            if (parse_input(v, in) != 0)
            {
                fprintf(stderr, "%s:%d: bad input\n", path, lineno);
                fclose(fp);
                return -1;
            }
            cur->inputs.push_back(in);
        }
        else if (k == "grid")
        {
            std::vector<std::string> axes = split_ws(v);
            for (size_t i = 0; i < axes.size(); i++)
            {
                size_t e = axes[i].find('=');
                if (e == std::string::npos) continue;
                std::string name = axes[i].substr(0, e);
                std::vector<std::string> vals = split_top(axes[i].substr(e + 1), ',');
                cur->grid.push_back(std::make_pair(name, vals));
            }
        }
        else if (k == "when") cur->when = v;
        else if (k == "sample") cur->sample = atoi(v.c_str());
        else if (k == "outs") cur->outs = atoi(v.c_str());
        else if (k == "cpu") cur->cpu = v;
        else if (k == "gpu") cur->gpu = v;
        else if (k == "nogpu") cur->flags |= atoi(v.c_str()) ? HUNT_SPEC_NO_GPU : 0;
        else if (k == "nocpu") cur->flags |= atoi(v.c_str()) ? HUNT_SPEC_NO_CPU : 0;
        else if (k == "tol")
        {
            std::vector<std::string> kv = split_ws(v);
            for (size_t i = 0; i < kv.size(); i++)
            {
                size_t c = kv[i].find(':');
                if (c != std::string::npos) cur->tol[kv[i].substr(0, c)] = atof(kv[i].substr(c + 1).c_str());
            }
        }
        else if (k.size() > 1 && k[0] == 'w' && isdigit((unsigned char)k[1]))
            cur->wgen[atoi(k.c_str() + 1)] = v;
        else
        {
            fprintf(stderr, "%s:%d: unknown key %s\n", path, lineno, k.c_str());
            fclose(fp);
            return -1;
        }
    }
    fclose(fp);
    return 0;
}

static std::string expand_param(const std::string& param, const Vars& vars, bool& ok)
{
    // each token id=v or id=v1,v2,... ; values containing $ or operators are evaluated
    std::string out;
    std::vector<std::string> toks = split_ws(param);
    ok = true;
    for (size_t i = 0; i < toks.size(); i++)
    {
        size_t e = toks[i].find('=');
        if (e == std::string::npos)
        {
            ok = false;
            return "";
        }
        std::string id = toks[i].substr(0, e);
        std::vector<std::string> vals = split(toks[i].substr(e + 1), ',');
        int id_num = atoi(id.c_str());
        std::string val;
        // array params are written as -23300-id=n,v...; we accept the shorter "a<id>=v1,v2" form too
        bool is_array = id[0] == 'a';
        if (is_array) id_num = atoi(id.c_str() + 1);
        for (size_t j = 0; j < vals.size(); j++)
        {
            const std::string& t = vals[j];
            // a value is written as float when it has a '.', an exponent literal or an f prefix (f$x)
            bool is_float = t[0] == 'f' || t.find('.') != std::string::npos;
            if (!is_float && t.find('$') == std::string::npos && t.find('e') != std::string::npos)
            {
                char* end = 0;
                strtod(t.c_str(), &end);
                is_float = end && *end == 0;
            }
            std::string t2 = t[0] == 'f' ? t.substr(1) : t;
            bool ok1 = true;
            double v = eval_expr(t2, vars, &ok1);
            if (!ok1)
            {
                ok = false;
                return "";
            }
            char buf[64];
            if (is_float)
            {
                snprintf(buf, sizeof(buf), "%.9e", v);
            }
            else
                snprintf(buf, sizeof(buf), "%d", (int)floor(v + 0.5));
            if (j) val += ",";
            val += buf;
        }
        char idbuf[32];
        if (is_array || vals.size() > 1)
            snprintf(idbuf, sizeof(idbuf), "%d=%d,", -23300 - id_num, (int)vals.size());
        else
            snprintf(idbuf, sizeof(idbuf), "%d=", id_num);
        if (!out.empty()) out += " ";
        out += idbuf + val;
    }
    return out;
}

static bool grid_vars(const Spec& spec, unsigned long long linear, Vars& vars, std::string* id)
{
    // decode a mixed-radix grid index (first axis fastest) and evaluate the axis values
    vars.clear();
    if (id) *id = spec.name;
    bool ok = true;
    for (size_t i = 0; i < spec.grid.size(); i++)
    {
        const std::vector<std::string>& vals = spec.grid[i].second;
        const std::string& vs = vals[linear % vals.size()];
        linear /= vals.size();
        bool ok1 = true;
        // grid values may reference earlier axes
        vars[spec.grid[i].first] = eval_expr(vs, vars, &ok1);
        ok = ok && ok1;
        if (id) *id += (i == 0 ? ":" : ",") + spec.grid[i].first + "=" + vs;
    }
    if (ok && !spec.when.empty())
    {
        bool ok1 = true;
        ok = eval_expr(spec.when, vars, &ok1) != 0 && ok1;
    }
    return ok;
}

static bool build_case(const Spec& spec, unsigned long long linear, Case& c)
{
    c.spec = &spec;
    if (!grid_vars(spec, linear, c.vars, &c.id)) return false;
    bool ok = true;
    c.param = expand_param(spec.param, c.vars, ok);
    for (size_t i = 0; ok && i < spec.inputs.size(); i++)
    {
        std::vector<int> shape;
        for (size_t j = 0; j < spec.inputs[i].shape.size(); j++)
        {
            bool ok1 = true;
            double v = eval_expr(spec.inputs[i].shape[j], c.vars, &ok1);
            if (!ok1 || v < 1) return false;
            shape.push_back((int)v);
        }
        c.shapes.push_back(shape);
        bool ok1 = true, ok2 = true;
        c.lo.push_back((float)eval_expr(spec.inputs[i].lo, c.vars, &ok1));
        c.hi.push_back((float)eval_expr(spec.inputs[i].hi, c.vars, &ok2));
        ok = ok && ok1 && ok2;
    }
    return ok;
}

void expand_cases(const Spec& spec, std::vector<Case>& cases, unsigned int seed)
{
    // pass 1: grid points that pass "when" (cheap, only the axis variables)
    unsigned long long total = 1;
    for (size_t i = 0; i < spec.grid.size(); i++) total *= spec.grid[i].second.size();
    std::vector<unsigned long long> points;
    Vars vars;
    for (unsigned long long l = 0; l < total; l++)
        if (grid_vars(spec, l, vars, 0)) points.push_back(l);

    // pass 2: deterministic subset that always keeps the first and the last point, then the
    // full expansion (param text, shapes) of the chosen points only
    if (spec.sample > 0 && (int)points.size() > spec.sample)
    {
        Rng rng(seed ^ hash_str(spec.name));
        std::vector<size_t> order(points.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = i;
        for (size_t i = order.size() - 1; i > 0; i--) std::swap(order[i], order[rng.next() % (i + 1)]);
        std::vector<size_t> keep(order.begin(), order.begin() + spec.sample);
        keep.push_back(0);
        keep.push_back(points.size() - 1);
        std::sort(keep.begin(), keep.end());
        keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
        std::vector<unsigned long long> chosen;
        for (size_t i = 0; i < keep.size(); i++) chosen.push_back(points[keep[i]]);
        points.swap(chosen);
    }
    for (size_t i = 0; i < points.size(); i++)
    {
        Case c;
        if (build_case(spec, points[i], c)) cases.push_back(c);
    }
}

// ============================================================ configs

bool parse_config(const std::string& name, Config& cfg)
{
    std::vector<std::string> toks = split(name, '-');
    const std::string& base = toks[0];
    cfg.name = name;
    cfg.gpu = base[0] == 'g';
    cfg.threads = 1;
    cfg.any_packing = false;
    cfg.shape_hint = false;
    ncnn::Option& opt = cfg.opt;
    opt = ncnn::Option();
    opt.lightmode = true;
    opt.use_packing_layout = true;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    opt.use_int8_inference = true;
    opt.use_vulkan_compute = cfg.gpu;
    cfg.dtype = 0;

    if (base == "c32" || base == "g32") ;
    else if (base == "c32p0" || base == "g32p0") opt.use_packing_layout = false;
    else if (base == "c16s" || base == "g16s")
    {
        opt.use_fp16_packed = opt.use_fp16_storage = true;
        cfg.dtype = 1;
    }
    else if (base == "g16p")
    {
        opt.use_fp16_packed = true;
        cfg.dtype = 1;
    }
    else if (base == "c16sa" || base == "g16sa")
    {
        opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = true;
        cfg.dtype = 2;
    }
    else if (base == "cbf16" || base == "gbf16")
    {
        opt.use_bf16_packed = opt.use_bf16_storage = true;
        cfg.dtype = 3;
    }
    else if (base == "gbf16p")
    {
        // bf16 packed without bf16 storage
        opt.use_bf16_packed = true;
        cfg.dtype = 3;
    }
    else if (base == "cbf16p0")
    {
        opt.use_bf16_packed = opt.use_bf16_storage = true;
        opt.use_packing_layout = false;
        cfg.dtype = 3;
    }
    else
        return false;

    for (size_t i = 1; i < toks.size(); i++)
    {
        const std::string& m = toks[i];
        if (m[0] == 't' && isdigit((unsigned char)m[1])) cfg.threads = atoi(m.c_str() + 1);
        else if (m == "any") cfg.any_packing = true;
        else if (m == "hint") cfg.shape_hint = true;
        else if (m == "wino0") opt.use_winograd_convolution = false;
        else if (m == "w23off") opt.use_winograd23_convolution = false;
        else if (m == "w43off") opt.use_winograd43_convolution = false;
        else if (m == "w63off") opt.use_winograd63_convolution = false;
        else if (m == "sgemm0") opt.use_sgemm_convolution = false;
        else if (m == "cm0") opt.use_cooperative_matrix = false;
        else if (m == "sg0") opt.use_subgroup_ops = false;
        else if (m == "shm0") opt.use_shader_local_memory = false;
        else if (m == "light0") opt.lightmode = false;
        else if (m == "i80") opt.use_int8_inference = false;
        else if (m == "a55") opt.use_a53_a55_optimized_kernel = true;
        else if (m == "p0") opt.use_packing_layout = false;
        else
            return false;
    }
    opt.num_threads = cfg.threads;
    return true;
}

double default_tol(int dtype)
{
    // normalized max error (max |out-ref| / max |ref|); the reference sees inputs and
    // float weights rounded to the tested storage type, so this is kernel error only
    switch (dtype)
    {
    case 0: return 1e-4;
    case 1: return 5e-3;
    case 2: return 3e-2;
    case 3: return 2e-2;
    case 4: return 5e-2;
    }
    return 1e-3;
}

// ============================================================ weights

class ParamDictText : public ncnn::ParamDict
{
public:
    int load_text(const char* str)
    {
        const unsigned char* mem = (const unsigned char*)str;
        ncnn::DataReaderFromMemory dr(mem);
        return ncnn::ParamDict::load_param(dr);
    }
};

// Records the weights a layer asks for, generating them on the fly.
class RecordModelBin : public ncnn::ModelBin
{
public:
    RecordModelBin(const std::map<int, std::string>& g, const ncnn::ParamDict& p, unsigned long long seed, float in_absmax)
        : gens(g), pd(p), rng(seed), input_absmax(in_absmax)
    {
    }

    const std::map<int, std::string>& gens;
    const ncnn::ParamDict& pd;
    mutable Rng rng;
    float input_absmax;
    mutable std::vector<ncnn::Mat> mats;
    mutable std::vector<int> types;

    ncnn::Mat gen_uniform(int w, float a, float b) const
    {
        ncnn::Mat m(w);
        for (int i = 0; i < w; i++) m[i] = rng.uniform(a, b);
        return m;
    }

    virtual ncnn::Mat load(int w, int type) const
    {
        const int idx = (int)mats.size();
        ncnn::Mat m;
        std::map<int, std::string>::const_iterator it = gens.find(idx);
        if (type == 4 || type == 6 || type == 8)
        {
            // packed block-quantized weight bytes
            m.create(w, (size_t)1u);
            unsigned char* p = (unsigned char*)m.data;
            for (int i = 0; i < w; i++) p[i] = (unsigned char)(rng.next() & 0xff);
        }
        else if (it != gens.end())
        {
            std::vector<std::string> g = split_ws(it->second);
            if (g[0] == "u" && g.size() == 3) m = gen_uniform(w, (float)atof(g[1].c_str()), (float)atof(g[2].c_str()));
            else if (g[0] == "c" && g.size() == 2)
            {
                m.create(w);
                m.fill((float)atof(g[1].c_str()));
            }
            else if (g[0] == "int" && g.size() == 3)
            {
                m.create(w);
                int a = atoi(g[1].c_str()), b = atoi(g[2].c_str());
                for (int i = 0; i < w; i++) m[i] = (float)(a + (int)(rng.next() % (unsigned long long)(b - a + 1)));
            }
            else if (g[0] == "s8")
            {
                // int8 weight as written by ncnn2int8 (elemsize 1)
                m.create(w, (size_t)1u);
                signed char* p = (signed char*)m.data;
                for (int i = 0; i < w; i++) p[i] = (signed char)((int)(rng.next() % 255) - 127);
            }
            else if (g[0] == "qs" && g.size() >= 2)
            {
                // int8 scale per slice of an earlier float weight: 127 / max |slice|
                const ncnn::Mat& src = mats[atoi(g[1].c_str())];
                m.create(w);
                const int total = src.w * src.h * src.d * src.c;
                const int slice = total / w;
                for (int i = 0; i < w; i++)
                {
                    float mx = 0.f;
                    for (int k = 0; k < slice; k++) mx = std::max(mx, fabsf(((const float*)src.data)[i * slice + k]));
                    m[i] = mx == 0.f ? 1.f : 127.f / mx;
                }
            }
            else if (g[0] == "qin")
            {
                // int8 scale of the input: 127 / max |input|
                m.create(w);
                m.fill(127.f / std::max(input_absmax, 1e-6f));
            }
            else
            {
                fprintf(stderr, "bad weight generator '%s'\n", it->second.c_str());
                m = gen_uniform(w, -1.f, 1.f);
            }
        }
        else
        {
            // default: uniform scaled by fan-in when the size looks like num_output x fan_in
            float a = 1.2f;
            int num_output = pd.get(0, 0);
            if (num_output > 0 && w > num_output && w % num_output == 0)
            {
                int fan_in = w / num_output;
                a = std::min(1.2f, 2.f / sqrtf((float)fan_in));
            }
            m = gen_uniform(w, -a, a);
        }
        mats.push_back(m);
        types.push_back(type);
        return m;
    }
};

int prepare_case(const Case& c, LayerData& d, unsigned int seed, std::string& err)
{
    const Spec& spec = *c.spec;
    ParamDictText pdt;
    if (pdt.load_text(c.param.c_str()) != 0)
    {
        err = "param parse failed: " + c.param;
        return -1;
    }
    d.pd = pdt;
    d.ntop = spec.outs;

    Rng rng(seed ^ hash_str(c.id));
    float absmax = 0.f;
    d.inputs.clear();
    d.input_kinds.clear();
    for (size_t i = 0; i < c.shapes.size(); i++)
    {
        const std::vector<int>& s = c.shapes[i];
        ncnn::Mat m;
        const int kind = spec.inputs[i].kind;
        size_t es = kind == 2 ? 1u : 4u;
        if (s.size() == 1) m.create(s[0], es);
        if (s.size() == 2) m.create(s[0], s[1], es);
        if (s.size() == 3) m.create(s[0], s[1], s[2], es);
        if (s.size() == 4) m.create(s[0], s[1], s[2], s[3], es);
        if (m.empty())
        {
            err = "input allocation failed";
            return -1;
        }
        const float lo = c.lo[i], hi = c.hi[i];
        for (int q = 0; q < m.c; q++)
        {
            const int n = m.w * m.h * m.d;
            if (kind == 2)
            {
                signed char* p = m.channel(q);
                for (int k = 0; k < n; k++) p[k] = (signed char)((int)(rng.next() % 255) - 127);
            }
            else
            {
                float* p = m.channel(q);
                for (int k = 0; k < n; k++)
                {
                    float v = rng.uniform(lo, hi);
                    if (kind == 1) v = floorf(v);
                    p[k] = v;
                }
            }
        }
        absmax = std::max(absmax, std::max(fabsf(lo), fabsf(hi)));
        d.inputs.push_back(m);
        d.input_kinds.push_back(kind);
    }

    ncnn::Layer* op = ncnn::create_layer_naive(spec.type.c_str());
    if (!op)
    {
        err = "unknown layer type " + spec.type;
        return -1;
    }
    int ret = op->load_param(d.pd);
    if (ret != 0)
    {
        delete op;
        err = "load_param failed";
        return -1;
    }
    RecordModelBin mb(spec.wgen, d.pd, seed ^ hash_str(c.id) ^ 0x5bd1e995ull, absmax);
    ret = op->load_model(mb);
    delete op;
    if (ret != 0)
    {
        err = "load_model failed";
        return -1;
    }
    d.weights = mb.mats;
    d.weight_types = mb.types;
    return 0;
}

// ============================================================ running

static ncnn::Option naive_opt()
{
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.lightmode = false;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    opt.use_vulkan_compute = false;
    return opt;
}

static int forward_cpu_layer(ncnn::Layer* op, const std::vector<ncnn::Mat>& in, std::vector<ncnn::Mat>& out, int ntop, const ncnn::Option& opt)
{
    out.resize(ntop);
    if (op->one_blob_only)
    {
        if (in.size() != 1 || ntop != 1) return -1;
        if (op->support_inplace)
        {
            out[0] = in[0].clone();
            return op->forward_inplace(out[0], opt);
        }
        return op->forward(in[0], out[0], opt);
    }
    if (op->support_inplace)
    {
        // in-place layers with several bottoms (Scale with a scale blob) write all of them
        out.resize(std::max(in.size(), out.size()));
        for (size_t i = 0; i < in.size(); i++) out[i] = in[i].clone();
        int ret = op->forward_inplace(out, opt);
        out.resize(ntop);
        return ret;
    }
    return op->forward(in, out, opt);
}

// round a fp32 mat through fp16 / bf16 with the same cast routines the layers' inputs go through
static ncnn::Mat round_mat(const ncnn::Mat& m, int mode)
{
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    ncnn::Mat h, f;
    if (mode == 1)
    {
        ncnn::cast_float32_to_float16(m, h, opt);
        ncnn::cast_float16_to_float32(h, f, opt);
    }
    else
    {
        ncnn::cast_float32_to_bfloat16(m, h, opt);
        ncnn::cast_bfloat16_to_float32(h, f, opt);
    }
    return f;
}

struct ParamDictView
{
    const ncnn::ParamDict& pd;
    explicit ParamDictView(const ncnn::ParamDict& p)
        : pd(p)
    {
    }
    int geti(int id, int def) const
    {
        return pd.get(id, def);
    }
    float getf(int id, float def) const
    {
        return pd.get(id, def);
    }
};

// double precision two-pass reference for the norm layers: the naive fp32 layers accumulate the
// whole group in float in input order, which drifts on large groups with a large mean (round 12:
// the generic GroupNorm is off by 50% at mean 1000 over 1M elements, the gpu one is not)
static bool norm_ref64(const std::string& type, const ParamDictView& pd, const std::vector<ncnn::Mat>& weights, const ncnn::Mat& x, ncnn::Mat& out)
{
    if (type != "GroupNorm" && type != "InstanceNorm" && type != "LayerNorm" && type != "RMSNorm")
        return false;
    if ((type == "GroupNorm" || type == "InstanceNorm") && x.dims < 3)
        return false;
    out = x.clone();
    const int channels = x.dims >= 3 ? x.c : 1;
    const int n = x.dims >= 3 ? x.w * x.h * x.d : x.w * x.h;
    // groups as (first channel, channel count, offset in channel, length)
    struct G
    {
        int c0, nc, off, len;
    };
    std::vector<G> groups;
    double eps = 0;
    int affine = 0, per_channel_affine = 0;
    bool rms = false;
    if (type == "GroupNorm")
    {
        const int g = pd.geti(0, 1);
        eps = pd.getf(2, 0.001f);
        affine = pd.geti(3, 1);
        per_channel_affine = 1;
        if (g <= 0 || channels % g) return false;
        for (int i = 0; i < g; i++)
        {
            G t = {i * (channels / g), channels / g, 0, n};
            groups.push_back(t);
        }
    }
    else if (type == "InstanceNorm")
    {
        eps = pd.getf(1, 0.001f);
        affine = pd.geti(2, 1);
        per_channel_affine = 1;
        for (int q = 0; q < channels; q++)
        {
            G t = {q, 1, 0, n};
            groups.push_back(t);
        }
    }
    else
    {
        const int affine_size = pd.geti(0, 0);
        eps = pd.getf(1, 0.001f);
        affine = pd.geti(2, 1);
        rms = type == "RMSNorm";
        if (affine_size <= 0 || n % affine_size) return false;
        for (int q = 0; q < channels; q++)
            for (int o = 0; o < n; o += affine_size)
            {
                G t = {q, 1, o, affine_size};
                groups.push_back(t);
            }
    }
    for (size_t gi = 0; gi < groups.size(); gi++)
    {
        const G& g = groups[gi];
        const double count = (double)g.nc * g.len;
        double mean = 0;
        if (!rms)
        {
            double sum = 0;
            for (int q = g.c0; q < g.c0 + g.nc; q++)
                for (int i = 0; i < g.len; i++) sum += ((const float*)x.channel(q))[g.off + i];
            mean = sum / count;
        }
        double sq = 0;
        for (int q = g.c0; q < g.c0 + g.nc; q++)
            for (int i = 0; i < g.len; i++)
            {
                const double v = ((const float*)x.channel(q))[g.off + i] - mean;
                sq += v * v;
            }
        const double inv = 1.0 / sqrt(sq / count + eps);
        for (int q = g.c0; q < g.c0 + g.nc; q++)
            for (int i = 0; i < g.len; i++)
            {
                double v = (((const float*)x.channel(q))[g.off + i] - mean) * inv;
                if (affine)
                {
                    const int wi = per_channel_affine ? q : i;
                    v *= ((const float*)weights[0])[wi];
                    if (!rms) v += ((const float*)weights[1])[wi];
                }
                ((float*)out.channel(q))[g.off + i] = (float)v;
            }
    }
    return true;
}

int run_naive(const std::string& type, const LayerData& d, int round_mode, std::vector<ncnn::Mat>& out, std::string& err)
{
    std::vector<ncnn::Mat> weights(d.weights.size());
    for (size_t i = 0; i < weights.size(); i++)
    {
        if (round_mode && d.weights[i].elemsize == 4u)
            weights[i] = round_mat(d.weights[i], round_mode);
        else
            weights[i] = d.weights[i];
    }
    std::vector<ncnn::Mat> in(d.inputs.size());
    for (size_t i = 0; i < in.size(); i++)
    {
        if (round_mode && d.inputs[i].elemsize == 4u && d.input_kinds[i] == 0)
            in[i] = round_mat(d.inputs[i], round_mode);
        else
            in[i] = d.inputs[i].clone();
    }

    if (in.size() == 1 && d.ntop == 1 && in[0].elemsize == 4u && in[0].elempack == 1)
    {
        ncnn::Mat r;
        if (norm_ref64(type, ParamDictView(d.pd), weights, in[0], r))
        {
            out.assign(1, r);
            return 0;
        }
    }

    ncnn::Layer* op = ncnn::create_layer_naive(type.c_str());
    op->load_param(d.pd);
    ncnn::ModelBinFromMatArray mb(weights.data());
    op->load_model(mb);
    ncnn::Option opt = naive_opt();
    op->create_pipeline(opt);
    int ret = forward_cpu_layer(op, in, out, d.ntop, opt);
    op->destroy_pipeline(opt);
    delete op;
    if (ret != 0)
    {
        char buf[64];
        snprintf(buf, sizeof(buf), "naive forward returned %d", ret);
        err = buf;
        return -1;
    }
    return 0;
}

static int cpu_elempack(int elemcount, int elembits, bool fp16a_pack8)
{
    // same rule as tests/testutil.cpp convert_to_optimal_layout on x86 and arm
    (void)fp16a_pack8;
#if NCNN_AVX512
    if (elemcount % 16 == 0 && ncnn::cpu_support_x86_avx512()) return 16;
#endif
#if NCNN_AVX
    if (elemcount % 8 == 0 && ncnn::cpu_support_x86_avx()) return 8;
#endif
#if NCNN_ARM82
    if (elembits == 16 && elemcount % 8 == 0 && fp16a_pack8) return 8;
#endif
    if (elembits == 8) return elemcount % 8 == 0 ? 8 : 1;
    if (elemcount % 4 == 0) return 4;
    return 1;
}

static int elemcount_of(const ncnn::Mat& m)
{
    if (m.dims == 1) return m.elempack * m.w;
    if (m.dims == 2) return m.elempack * m.h;
    return m.elempack * m.c;
}

int run_cpu(const std::string& type, const LayerData& d, const Config& cfg, std::vector<ncnn::Mat>& out, std::string& impl, std::string& err)
{
    ncnn::Layer* op = ncnn::create_layer_cpu(type.c_str());
    if (!op)
    {
        err = "no cpu layer";
        return -1;
    }
    try
    {
        impl = typeid(*op).name();
    }
    catch (...)
    {
        impl = "?";
    }

    ncnn::Option opt = cfg.opt;
    opt.use_vulkan_compute = false;
    opt.num_threads = cfg.threads;
    static PoisonAllocator poison_allocator;
    if (get_poison() != POISON_OFF)
    {
        opt.blob_allocator = &poison_allocator;
        opt.workspace_allocator = &poison_allocator;
    }

    op->load_param(d.pd);
    ncnn::ModelBinFromMatArray mb(d.weights.data());
    op->load_model(mb);

    // net.cpp: one 16bit storage type on the cpu, fp16 wins where the cpu stores fp16 blobs
    bool fp16_blobs = false;
#if NCNN_ARM82
    fp16_blobs = opt.use_fp16_storage && ncnn::cpu_support_arm_asimdhp();
#endif
    if (fp16_blobs)
        opt.use_bf16_storage = false;
    else if (opt.use_bf16_storage)
        opt.use_fp16_storage = false;

    int ret = op->create_pipeline(opt);
    if (ret != 0)
    {
        delete op;
        err = "create_pipeline failed";
        return -1;
    }

    // layers without fp16/bf16 or packing support still run, with fp32 / pack1 inputs, like in Net;
    // any packing only makes sense for layers that declare it
    if (cfg.any_packing && !(op->support_any_packing && opt.use_packing_layout && op->support_packing))
    {
        op->destroy_pipeline(opt);
        delete op;
        return 233;
    }
    std::vector<ncnn::Mat> in(d.inputs.size());
    for (size_t i = 0; i < in.size(); i++)
    {
        const ncnn::Mat& a = d.inputs[i];
        ncnn::Mat a4 = a;
        if (a.elemsize == 4u)
        {
            if (fp16_blobs && op->support_fp16_storage) ncnn::cast_float32_to_float16(a, a4, opt);
            else if (opt.use_bf16_storage && op->support_bf16_storage) ncnn::cast_float32_to_bfloat16(a, a4, opt);
        }
        if (opt.use_packing_layout && op->support_packing && !cfg.any_packing)
        {
            int ep = cpu_elempack(elemcount_of(a4), a4.elembits(), fp16_blobs && opt.use_fp16_arithmetic && op->support_fp16_storage);
            if (ep != 1)
            {
                ncnn::Mat p;
                ncnn::convert_packing(a4, p, ep, opt);
                a4 = p;
            }
        }
        in[i] = a4;
    }

    ret = forward_cpu_layer(op, in, out, d.ntop, opt);
    op->destroy_pipeline(opt);
    delete op;
    if (ret != 0)
    {
        char buf[64];
        snprintf(buf, sizeof(buf), "forward returned %d", ret);
        err = buf;
        return -1;
    }

    for (size_t i = 0; i < out.size(); i++)
    {
        ncnn::Mat o = out[i];
        if (o.empty()) continue;
        if (o.elempack != 1)
        {
            ncnn::Mat u;
            ncnn::convert_packing(o, u, 1, opt);
            o = u;
        }
        if (o.elembits() == 16)
        {
            ncnn::Mat f;
            if (fp16_blobs) ncnn::cast_float16_to_float32(o, f, opt);
            else ncnn::cast_bfloat16_to_float32(o, f, opt);
            o = f;
        }
        out[i] = o;
    }
    return 0;
}

#if NCNN_VULKAN
int pick_gpu(const std::string& want, std::string& desc)
{
    const int n = ncnn::get_gpu_count();
    int pick = -1;
    if (!want.empty() && isdigit((unsigned char)want[0]))
        pick = atoi(want.c_str()) < n ? atoi(want.c_str()) : -1;
    for (int i = 0; pick < 0 && i < n; i++)
    {
        const ncnn::GpuInfo& info = ncnn::get_gpu_info(i);
        if (want == "any" || (want == "nvidia" && info.vendor_id() == 0x10de)) pick = i;
    }
    char buf[256];
    if (pick >= 0)
    {
        const ncnn::GpuInfo& info = ncnn::get_gpu_info(pick);
        snprintf(buf, sizeof(buf), "%d %s vendor=0x%04x fp16s=%d fp16a=%d bf16s=%d int8s=%d coopmat=%d subgroup=%d", pick, info.device_name(), info.vendor_id(),
                 info.support_fp16_storage(), info.support_fp16_arithmetic(), info.support_bf16_storage(), info.support_int8_storage(), info.support_cooperative_matrix(), info.subgroup_size());
        desc = buf;
        // capability line for the vkpeak cross-check (round 12): what ncnn will actually use
        const VkPhysicalDeviceShaderIntegerDotProductProperties& dp = info.queryShaderIntegerDotProductProperties();
        snprintf(buf, sizeof(buf), "\tCAPS int8dot_ext=%d int8dot_feature=%d int8dot_4x8_signed_accel=%d bf16cm=%d int8cm=%d subgroup=%u..%u prefer_slm=%d max_wg=%u,%u,%u max_inv=%u shm=%u",
                 info.support_VK_KHR_shader_integer_dot_product(), info.queryShaderIntegerDotProductFeatures().shaderIntegerDotProduct ? 1 : 0, dp.integerDotProduct4x8BitPackedSignedAccelerated ? 1 : 0,
                 info.support_bf16_cooperative_matrix(), info.support_int8_cooperative_matrix(), info.min_subgroup_size(), info.max_subgroup_size(), info.prefer_shader_local_memory(),
                 info.max_workgroup_count_x(), info.max_workgroup_count_y(), info.max_workgroup_count_z(), info.max_workgroup_invocations(), info.max_shared_memory_size());
        desc += buf;
    }
    else
        desc = "none";
    return pick;
}

static ncnn::Mat packed_shape(const ncnn::Mat& shape, const ncnn::Option& opt)
{
    const int dims = shape.dims;
    int elempack = 1;
    if (dims == 1) elempack = shape.w % 4 == 0 ? 4 : 1;
    if (dims == 2) elempack = shape.h % 4 == 0 ? 4 : 1;
    if (dims == 3 || dims == 4) elempack = shape.c % 4 == 0 ? 4 : 1;
    size_t elemsize = (opt.use_fp16_storage || opt.use_fp16_packed || opt.use_bf16_storage || opt.use_bf16_packed) ? elempack * 2u : elempack * 4u;
    if (dims == 1) return ncnn::Mat(shape.w / elempack, (void*)0, elemsize, elempack);
    if (dims == 2) return ncnn::Mat(shape.w, shape.h / elempack, (void*)0, elemsize, elempack);
    if (dims == 3) return ncnn::Mat(shape.w, shape.h, shape.c / elempack, (void*)0, elemsize, elempack);
    return ncnn::Mat(shape.w, shape.h, shape.d, shape.c / elempack, (void*)0, elemsize, elempack);
}

GpuTiming g_gpu_timing = {0, 0, -1, -1, 0};

static void record_gpu_inputs(const ncnn::Layer* op, const LayerData& d, const Config& cfg, const ncnn::Option& opt, ncnn::VulkanDevice* vkdev, ncnn::VkCompute& cmd, std::vector<ncnn::VkMat>& a_gpu)
{
    a_gpu.resize(d.inputs.size());
    for (size_t i = 0; i < a_gpu.size(); i++)
    {
        const ncnn::Mat& a = d.inputs[i];
        if (a.elemsize == 1u)
        {
            ncnn::Option o2 = opt;
            o2.use_fp16_packed = o2.use_fp16_storage = o2.use_bf16_packed = o2.use_bf16_storage = false;
            cmd.record_clone(a, a_gpu[i], o2);
        }
        else
            cmd.record_upload(a, a_gpu[i], opt);
        int ep = 1;
        if (op->support_vulkan_packing && !(cfg.any_packing && op->support_vulkan_any_packing))
            ep = elemcount_of(a) % 4 == 0 ? 4 : 1;
        if (a_gpu[i].elempack != ep)
        {
            ncnn::VkMat p;
            vkdev->convert_packing(a_gpu[i], p, ep, cmd, opt);
            a_gpu[i] = p;
        }
    }
}

static int record_gpu_forward(const ncnn::Layer* op, std::vector<ncnn::VkMat>& a_gpu, std::vector<ncnn::VkMat>& d_gpu, int ntop, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    if (op->one_blob_only)
    {
        if (a_gpu.size() != 1 || ntop != 1) return -1;
        if (op->support_inplace)
        {
            int ret = op->forward_inplace(a_gpu[0], cmd, opt);
            d_gpu[0] = a_gpu[0];
            return ret;
        }
        return op->forward(a_gpu[0], d_gpu[0], cmd, opt);
    }
    if (op->support_inplace)
    {
        int ret = op->forward_inplace(a_gpu, cmd, opt);
        d_gpu = a_gpu;
        d_gpu.resize(ntop);
        return ret;
    }
    return op->forward(a_gpu, d_gpu, cmd, opt);
}

// --time: the layer's forward recorded iters times back to back in one command buffer between two
// timestamps (inputs uploaded before the first one), reps submits, median per forward; the wall
// time of the same submits is kept as a fallback for drivers with coarse timestamps
static void time_gpu_forward(const ncnn::Layer* op, const LayerData& d, const Config& cfg, const ncnn::Option& opt, ncnn::VulkanDevice* vkdev)
{
    GpuTiming& t = g_gpu_timing;
    std::vector<double> gpu, wall;
    for (int r = 0; r < t.reps + 1; r++)
    {
        ncnn::VkCompute cmd(vkdev);
#if NCNN_BENCHMARK
        const bool ts = cmd.create_query_pool(2) == 0;
#else
        const bool ts = false; // the query pool api is only built with NCNN_BENCHMARK
#endif
        std::vector<ncnn::VkMat> a_gpu;
        record_gpu_inputs(op, d, cfg, opt, vkdev, cmd, a_gpu);
        // inputs land before the first timestamp
        cmd.submit_and_wait();
        cmd.reset();
#if NCNN_BENCHMARK
        if (ts) cmd.record_write_timestamp(0);
#endif
        int ret = 0;
        for (int i = 0; i < t.iters && ret == 0; i++)
        {
            std::vector<ncnn::VkMat> d_gpu(d.ntop);
            ret = record_gpu_forward(op, a_gpu, d_gpu, d.ntop, cmd, opt);
            if (i == 0 && !d_gpu.empty()) t.top_elempack = d_gpu[0].elempack;
        }
#if NCNN_BENCHMARK
        if (ts) cmd.record_write_timestamp(1);
#endif
        double t0 = ncnn::get_current_time();
        if (ret == 0) ret = cmd.submit_and_wait();
        double t1 = ncnn::get_current_time();
        if (ret != 0) return;
        if (r == 0) continue; // warmup
        wall.push_back((t1 - t0) * 1000.0 / t.iters);
#if NCNN_BENCHMARK
        if (ts)
        {
            std::vector<uint64_t> q(2);
            if (cmd.get_query_pool_results(0, 2, q) == 0 && q[1] > q[0])
                gpu.push_back((double)(q[1] - q[0]) * vkdev->info.timestamp_period() / 1000.0 / t.iters);
        }
#endif
    }
    std::sort(gpu.begin(), gpu.end());
    std::sort(wall.begin(), wall.end());
    t.gpu_us = gpu.empty() ? -1 : gpu[gpu.size() / 2];
    t.wall_us = wall.empty() ? -1 : wall[wall.size() / 2];
    t.gpu_min_us = gpu.empty() ? -1 : gpu[0];
    t.gpu_max_us = gpu.empty() ? -1 : gpu[gpu.size() - 1];
}

int run_gpu(const std::string& type, const LayerData& d, const Config& cfg, int device, std::vector<ncnn::Mat>& out, std::string& err)
{
    ncnn::Layer* op = ncnn::create_layer_vulkan(type.c_str());
    if (!op) return 233;
    op->load_param(d.pd);
    if (!op->support_vulkan)
    {
        delete op;
        return 233;
    }

    if (cfg.any_packing && !(op->support_vulkan_packing && op->support_vulkan_any_packing))
    {
        delete op;
        return 233;
    }

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(device);
    op->vkdev = vkdev;

    ncnn::Option opt = cfg.opt;
    opt.use_vulkan_compute = true;
    opt.num_threads = cfg.threads;
    const ncnn::GpuInfo& info = vkdev->info;
    if (!info.support_fp16_packed()) opt.use_fp16_packed = false;
    if (!info.support_fp16_storage()) opt.use_fp16_storage = false;
    if (!info.support_fp16_uniform()) opt.use_fp16_uniform = false;
    if (!info.support_fp16_arithmetic()) opt.use_fp16_arithmetic = false;
    if (!info.support_int8_packed()) opt.use_int8_packed = false;
    if (!info.support_int8_storage()) opt.use_int8_storage = false;
    if (!info.support_int8_uniform()) opt.use_int8_uniform = false;
    if (!info.support_int8_arithmetic()) opt.use_int8_arithmetic = false;
    if (!info.support_bf16_packed()) opt.use_bf16_packed = false;
    if (!info.support_bf16_storage()) opt.use_bf16_storage = false;
    if (!info.support_cooperative_matrix()) opt.use_cooperative_matrix = false;
    if (!info.support_subgroup_ops()) opt.use_subgroup_ops = false;
    if ((cfg.opt.use_fp16_storage && !opt.use_fp16_storage) || (cfg.opt.use_fp16_arithmetic && !opt.use_fp16_arithmetic) || (cfg.opt.use_bf16_storage && !opt.use_bf16_storage))
    {
        delete op;
        return 233;
    }

    if (cfg.shape_hint)
    {
        // the naive reference already ran; top shapes come from its output
        op->bottom_shapes.resize(d.inputs.size());
        for (size_t i = 0; i < d.inputs.size(); i++) op->bottom_shapes[i] = d.inputs[i].shape();
        op->top_shapes = d.top_shapes_hint;
        if (op->support_vulkan_packing)
        {
            for (size_t i = 0; i < op->bottom_shapes.size(); i++) op->bottom_shapes[i] = packed_shape(op->bottom_shapes[i], opt);
            for (size_t i = 0; i < op->top_shapes.size(); i++) op->top_shapes[i] = packed_shape(op->top_shapes[i], opt);
        }
    }

    ncnn::ModelBinFromMatArray mb(d.weights.data());
    op->load_model(mb);

    ncnn::VkWeightAllocator weight_vkallocator(vkdev);
    ncnn::VkWeightStagingAllocator weight_staging_vkallocator(vkdev);
    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();
    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;
    // poison: fresh filled buffers for blobs, workspace and staging (weights stay on the real
    // weight allocator; their host side padding is poisoned by the fastMalloc hook)
    PoisonVkAllocator* poison_blob = 0;
    PoisonVkAllocator* poison_staging = 0;
    if (get_poison() != POISON_OFF)
    {
        poison_blob = new PoisonVkAllocator(vkdev, false);
        poison_staging = new PoisonVkAllocator(vkdev, true);
        opt.blob_vkallocator = poison_blob;
        opt.workspace_vkallocator = poison_blob;
        opt.staging_vkallocator = poison_staging;
    }

    int ret = op->create_pipeline(opt);
    if (ret == 0 && type == "Gemm" && dynamic_cast<const ncnn::Gemm_vulkan*>(op))
    {
        // which gemm path ran (#7304 bf16 emulation is chosen at create_pipeline)
        const ncnn::Gemm_vulkan* g = dynamic_cast<const ncnn::Gemm_vulkan*>(op);
        static std::string last;
        char buf[96];
        snprintf(buf, sizeof(buf), "cm=%d bf16emu=%d", g->use_cooperative_matrix ? 1 : 0, g->use_bf16_cooperative_matrix_emulation ? 1 : 0);
        const std::string key = cfg.name + " " + buf;
        if (key != last)
        {
            printf("PATH\t%s\tGemm\t%s\n", cfg.name.c_str(), buf);
            last = key;
        }
    }
    if (ret != 0 || !op->support_vulkan)
    {
        op->destroy_pipeline(opt);
        delete op;
        vkdev->reclaim_blob_allocator(blob_vkallocator);
        vkdev->reclaim_staging_allocator(staging_vkallocator);
        delete poison_blob;
        delete poison_staging;
        if (ret != 0)
        {
            err = "create_pipeline failed";
            return -1;
        }
        return 233;
    }

    {
        ncnn::VkTransfer cmd(vkdev);
        ncnn::Option opt_upload = opt;
        opt_upload.blob_vkallocator = &weight_vkallocator;
        opt_upload.workspace_vkallocator = &weight_vkallocator;
        opt_upload.staging_vkallocator = &weight_staging_vkallocator;
        op->upload_model(cmd, opt_upload);
        cmd.submit_and_wait();
        weight_vkallocator.finalize_weights();
    }

    out.resize(d.ntop);
    {
        ncnn::VkCompute cmd(vkdev);
        std::vector<ncnn::VkMat> a_gpu;
        record_gpu_inputs(op, d, cfg, opt, vkdev, cmd, a_gpu);
        std::vector<ncnn::VkMat> d_gpu(d.ntop);
        ret = record_gpu_forward(op, a_gpu, d_gpu, d.ntop, cmd, opt);
        if (ret == 0)
        {
            // with fp16 / bf16 packed or storage every vulkan blob of a float layer is 16-bit;
            // a 32-bit top is read as 16-bit by the next layer (PriorBox, round 11)
            if (opt.use_fp16_packed || opt.use_fp16_storage || opt.use_bf16_packed || opt.use_bf16_storage)
                for (size_t i = 0; i < d_gpu.size(); i++)
                    if (d_gpu[i].elembits() == 32 && type != "Cast" && type != "Dequantize" && type != "Requantize")
                    {
                        char buf[96];
                        snprintf(buf, sizeof(buf), "ELEM\ttop %d is %d-bit (elemsize %d elempack %d)", (int)i, d_gpu[i].elembits(), (int)d_gpu[i].elemsize, d_gpu[i].elempack);
                        err += err.empty() ? buf : std::string(" ") + buf;
                    }
            for (size_t i = 0; i < d_gpu.size(); i++) cmd.record_download(d_gpu[i], out[i], opt);
            ret = cmd.submit_and_wait();
        }
    }

    g_gpu_timing.gpu_us = g_gpu_timing.wall_us = -1;
    g_gpu_timing.top_elempack = 0;
    if (ret == 0 && g_gpu_timing.iters > 0)
        time_gpu_forward(op, d, cfg, opt, vkdev);

    op->destroy_pipeline(opt);
    delete op;
    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);
    delete poison_blob;
    delete poison_staging;
    weight_vkallocator.clear();
    weight_staging_vkallocator.clear();

    if (ret != 0)
    {
        char buf[64];
        snprintf(buf, sizeof(buf), "gpu forward returned %d", ret);
        err = buf;
        return -1;
    }
    for (size_t i = 0; i < out.size(); i++)
    {
        if (out[i].elempack != 1)
        {
            ncnn::Mat u;
            ncnn::convert_packing(out[i], u, 1, opt);
            out[i] = u;
        }
    }
    return 0;
}
#endif // NCNN_VULKAN

// ============================================================ comparing

static double ulp_of(double ref, int dtype)
{
    int e = 0;
    double a = fabs(ref);
    if (a < 1e-30) a = 1e-30;
    frexp(a, &e); // a = f * 2^e, f in [0.5,1)
    int mant = 23, emin = -125;
    if (dtype == 1 || dtype == 2)
    {
        mant = 10;
        emin = -13;
    }
    if (dtype == 3)
    {
        mant = 7;
        emin = -125;
    }
    if (dtype == 4) mant = 7;
    e = std::max(e, emin);
    return ldexp(1.0, e - 1 - mant);
}

Stats compare(const std::vector<ncnn::Mat>& out, const std::vector<ncnn::Mat>& ref, int dtype, double scale_floor)
{
    Stats s;
    s.max_abs = s.ref_max = s.nerr = s.max_rel = s.max_ulp = s.p99_ulp = 0;
    s.nonfinite = 0;
    s.count = 0;
    s.shape_ok = true;
    if (out.size() != ref.size())
    {
        s.shape_ok = false;
        s.shape_msg = "top count";
        return s;
    }
    std::vector<float> ulps;
    for (size_t i = 0; i < ref.size(); i++)
    {
        const ncnn::Mat& a = out[i];
        const ncnn::Mat& b = ref[i];
        if (a.dims != b.dims || a.w != b.w || a.h != b.h || a.d != b.d || a.c != b.c || a.elemsize != b.elemsize)
        {
            s.shape_ok = false;
            s.shape_msg = mat_shape_str(a) + " vs " + mat_shape_str(b);
            if (a.elemsize != b.elemsize)
            {
                char buf[64];
                snprintf(buf, sizeof(buf), " elemsize %d vs %d", (int)a.elemsize, (int)b.elemsize);
                s.shape_msg += buf;
            }
            return s;
        }
        const int n = b.w * b.h * b.d;
        for (int q = 0; q < b.c; q++)
        {
            for (int k = 0; k < n; k++)
            {
                double r, o;
                if (b.elemsize == 1u)
                {
                    r = ((const signed char*)b.channel(q))[k];
                    o = ((const signed char*)a.channel(q))[k];
                }
                else if (b.elemsize == 4u)
                {
                    r = ((const float*)b.channel(q))[k];
                    o = ((const float*)a.channel(q))[k];
                }
                else
                    continue;
                if (!std::isfinite(r) || fabs(r) >= 3.4e38) continue;
                s.ref_max = std::max(s.ref_max, fabs(r));
            }
        }
        for (int q = 0; q < b.c; q++)
        {
            for (int k = 0; k < n; k++)
            {
                double r, o;
                if (b.elemsize == 1u)
                {
                    r = ((const signed char*)b.channel(q))[k];
                    o = ((const signed char*)a.channel(q))[k];
                }
                else
                {
                    r = ((const float*)b.channel(q))[k];
                    o = ((const float*)a.channel(q))[k];
                }
                s.count++;
                // +-FLT_MAX is what max pooling writes for a window that lies entirely in the
                // padding; it has no meaningful value in fp16/bf16, skip it
                if (std::isfinite(r) && fabs(r) >= 3.4e38) continue;
                if (!std::isfinite(r))
                {
                    // non-finite reference: require the same class of value
                    if (!(std::isnan(r) ? std::isnan(o) : o == r)) s.nonfinite++;
                    continue;
                }
                if (!std::isfinite(o))
                {
                    s.nonfinite++;
                    continue;
                }
                double ad = fabs(o - r);
                s.max_abs = std::max(s.max_abs, ad);
                s.max_rel = std::max(s.max_rel, ad / (fabs(r) + s.ref_max * 1e-3 + 1e-30));
                double u = b.elemsize == 1u ? ad : ad / ulp_of(r, dtype);
                ulps.push_back((float)u);
            }
        }
    }
    s.nerr = s.max_abs / std::max(std::max(s.ref_max, scale_floor), 1e-30);
    // int8 outputs (requantize): +-1 is a rounding difference of the float rescale, not an error
    if (!ref.empty() && ref[0].elemsize == 1u) s.nerr = std::max(0.0, s.max_abs - 1) / std::max(s.ref_max, 1.0);
    // all-zero reference (e.g. LayerNorm over one element): absolute error, scaled down so
    // rounding noise around 0 does not count as a failure of the relative bound
    if (s.ref_max == 0 && scale_floor == 0) s.nerr = s.max_abs * 0.1;
    if (!ulps.empty())
    {
        size_t k = (size_t)(ulps.size() * 0.99);
        if (k >= ulps.size()) k = ulps.size() - 1;
        std::nth_element(ulps.begin(), ulps.begin() + k, ulps.end());
        s.p99_ulp = ulps[k];
        s.max_ulp = *std::max_element(ulps.begin(), ulps.end());
    }
    return s;
}

} // namespace hunt
