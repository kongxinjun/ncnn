// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// layersweep: run every case of one or more sweep specs (hunt/specs/*.spec) through the cpu and
// vulkan layer implementations under a list of option configs, and compare each output with the
// naive layer on the same inputs (rounded to the tested storage type).
//
// usage: layersweep [options] spec...
//   --cpu c32,c32p0,cbf16,...   cpu configs (default c32,c32p0,c32-t3,cbf16,c16s); "none" for no cpu
//   --gpu g32,g16s,g16sa,...    gpu configs (default g32,g16s,g16sa,g16sa-cm0); "none" for no gpu
//   --gpu-device nvidia|any|N   which vulkan device (default nvidia; nothing else is ever picked)
//   --only <substr>             only cases whose id contains substr (repeatable, any matches)
//   --seed N                    input / weight seed (default 1)
//   --start N --count N         case window (the runner resumes after a crash with --start)
//   --dump <file>               append a sampled signature of every output to a text dump (tools/xdiff.py)
//   --dump-cfg c32,...          only dump these configs (default: all), the naive reference always
//   --tol-scale X               multiply all tolerances
//   --poison nan,rand           run every config once per poison pattern (cpu fastMalloc hook +
//                               non-pooling blob/workspace allocator, fresh filled vulkan blob /
//                               workspace / staging buffers); outputs must be bit identical, a
//                               mismatch prints PFAIL with the count and first differing index
//   --list                      print cases and exit
//   --time N[,R]                gpu configs: also time the layer's forward, N forwards per command
//                               buffer between two timestamps, R submits (default 5) after a warmup,
//                               median per forward (needs NCNN_BENCHMARK for the timestamps, else
//                               wall time only); prints TIME lines for tools/roof.py
//
// output: one line per (case, config), tab separated:
//   ok|FAIL|ERR|skip <cfg> <case> nerr= maxabs= ulp= p99ulp= nonfin= [msg] [impl=]
// and CASE lines with the expanded param and input shapes before each case, so a crash can be
// attributed to the last CASE line.

#include "hunt.h"
#include "poison.h"

#include "cpu.h"
#include "layer_type.h"
#if NCNN_VULKAN
#include "gpu.h"
#endif

#include <math.h>
#include <map>
#include <set>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct CfgSummary
{
    int ok, fail, err, skip;
    double worst;
    std::string worst_case;
    CfgSummary()
        : ok(0), fail(0), err(0), skip(0), worst(0)
    {
    }
};

static void print_cpu_info()
{
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    printf("CPU\tx86\tavx=%d fma=%d f16c=%d avx2=%d avxvnni=%d avx512=%d avx512vnni=%d avx512bf16=%d avx512fp16=%d\n",
           ncnn::cpu_support_x86_avx(), ncnn::cpu_support_x86_fma(), ncnn::cpu_support_x86_f16c(), ncnn::cpu_support_x86_avx2(),
           ncnn::cpu_support_x86_avx_vnni(), ncnn::cpu_support_x86_avx512(), ncnn::cpu_support_x86_avx512_vnni(),
           ncnn::cpu_support_x86_avx512_bf16(), ncnn::cpu_support_x86_avx512_fp16());
#elif defined(__aarch64__) || defined(_M_ARM64)
    printf("CPU\tarm64\tasimdhp=%d asimddp=%d bf16=%d i8mm=%d\n", ncnn::cpu_support_arm_asimdhp(), ncnn::cpu_support_arm_asimddp(),
           ncnn::cpu_support_arm_bf16(), ncnn::cpu_support_arm_i8mm());
#endif
    printf("CPU\tcount=%d big=%d l2=%d\n", ncnn::get_cpu_count(), ncnn::get_physical_big_cpu_count(), ncnn::get_cpu_level2_cache_size());
#if defined(_MSC_VER) && !defined(__clang__)
    printf("BUILD\tmsvc %d\n", _MSC_VER);
#elif defined(__clang__)
    printf("BUILD\tclang %s\n", __clang_version__);
#elif defined(__GNUC__)
    printf("BUILD\tgcc %s\n", __VERSION__);
#endif
#if defined(__SANITIZE_ADDRESS__)
    printf("BUILD\tasan\n");
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
    printf("BUILD\tasan\n");
#endif
#endif
}

static unsigned long long weight_sum(const ncnn::Mat& m)
{
    // fnv-1a over the weight bytes
    unsigned long long h = 1469598103934665603ull;
    const unsigned char* p = (const unsigned char*)m.data;
    const size_t n = (size_t)m.w * m.h * m.d * m.c * m.elemsize;
    for (size_t i = 0; p && i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static void dump_out(FILE* fp, const std::string& key, const std::vector<ncnn::Mat>& out)
{
    // text record per top blob for tools/xdiff.py: key, shape, element count, sum, abs sum and
    // 64 values sampled evenly over the whole blob (enough to tell builds apart, small on disk)
    for (size_t i = 0; i < out.size(); i++)
    {
        const ncnn::Mat& m = out[i];
        const size_t n = m.elemsize == 4u ? (size_t)m.w * m.h * m.d * m.c : 0;
        double sum = 0, asum = 0;
        std::vector<float> flat;
        flat.reserve(n);
        for (int q = 0; n && q < m.c; q++)
        {
            const float* p = m.channel(q);
            for (int k = 0; k < m.w * m.h * m.d; k++)
            {
                flat.push_back(p[k]);
                sum += p[k];
                asum += fabs(p[k]);
            }
        }
        fprintf(fp, "D\t%s\t%d\t%s\tn=%d\tsum=%.9g\tasum=%.9g\tv=", key.c_str(), (int)i, hunt::mat_shape_str(m).c_str(), (int)n, sum, asum);
        const size_t step = n > 64 ? n / 64 : 1;
        for (size_t k = 0, j = 0; k < n && j < 64; k += step, j++) fprintf(fp, "%s%.9g", j ? "," : "", flat[k]);
        fprintf(fp, "\n");
    }
    fflush(fp);
}

int main(int argc, char** argv)
{
    std::string cpu_list = "c32,c32p0,c32-t3,cbf16,c16s";
    std::string gpu_list = "g32,g16s,g16sa,g16sa-cm0";
    std::string gpu_want = "nvidia";
    std::vector<std::string> only;
    std::vector<std::string> spec_files;
    unsigned int seed = 1;
    int start = 0, count = -1;
    const char* dump_path = 0;
    std::string dump_cfgs;
    double tol_scale = 1.0;
    bool list = false;
    std::vector<int> poisons;

    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "--cpu" && i + 1 < argc) cpu_list = argv[++i];
        else if (a == "--gpu" && i + 1 < argc) gpu_list = argv[++i];
        else if (a == "--gpu-device" && i + 1 < argc) gpu_want = argv[++i];
        else if (a == "--only" && i + 1 < argc) only.push_back(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = (unsigned int)atoi(argv[++i]);
        else if (a == "--start" && i + 1 < argc) start = atoi(argv[++i]);
        else if (a == "--count" && i + 1 < argc) count = atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dump_path = argv[++i];
        else if (a == "--dump-cfg" && i + 1 < argc) dump_cfgs = "," + std::string(argv[++i]) + ",";
        else if (a == "--tol-scale" && i + 1 < argc) tol_scale = atof(argv[++i]);
        else if (a == "--list") list = true;
#if NCNN_VULKAN
        else if (a == "--time" && i + 1 < argc)
        {
            std::vector<std::string> v = hunt::split(argv[++i], ',');
            hunt::g_gpu_timing.iters = atoi(v[0].c_str());
            hunt::g_gpu_timing.reps = v.size() > 1 ? atoi(v[1].c_str()) : 5;
        }
#endif
        else if (a == "--poison" && i + 1 < argc)
        {
            std::vector<std::string> ps = hunt::split(argv[++i], ',');
            for (size_t k = 0; k < ps.size(); k++)
            {
                int m = hunt::poison_from_name(ps[k]);
                if (m <= 0)
                {
                    fprintf(stderr, "unknown poison %s\n", ps[k].c_str());
                    return 2;
                }
                poisons.push_back(m);
            }
        }
        else if (a.size() > 2 && a[0] == '-' && a[1] == '-')
        {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
        else
            spec_files.push_back(a);
    }

    std::vector<hunt::Spec> specs;
    specs.reserve(256);
    for (size_t i = 0; i < spec_files.size(); i++)
    {
        if (hunt::load_specs(spec_files[i].c_str(), specs) != 0) return 2;
    }
    std::vector<hunt::Case> cases;
    for (size_t i = 0; i < specs.size(); i++) hunt::expand_cases(specs[i], cases, seed);
    if (!only.empty())
    {
        std::vector<hunt::Case> f;
        for (size_t i = 0; i < cases.size(); i++)
            for (size_t j = 0; j < only.size(); j++)
                if (cases[i].id.find(only[j]) != std::string::npos)
                {
                    f.push_back(cases[i]);
                    break;
                }
        cases.swap(f);
    }
    if (list)
    {
        for (size_t i = 0; i < cases.size(); i++) printf("%d\t%s\t%s\n", (int)i, cases[i].id.c_str(), cases[i].param.c_str());
        return 0;
    }

    print_cpu_info();
    if (!poisons.empty())
    {
        std::string names;
        for (size_t i = 0; i < poisons.size(); i++) names += std::string(i ? "," : "") + hunt::poison_name(poisons[i]);
        printf("POISON\t%s\tfastmalloc_hook=%d\n", names.c_str(), hunt::poison_hook_available() ? 1 : 0);
    }
    int gpu_device = -1;
#if NCNN_VULKAN
    if (gpu_list != "none" && gpu_want != "none")
    {
        std::string desc;
        gpu_device = hunt::pick_gpu(gpu_want, desc);
        printf("GPU\t%s\n", desc.c_str());
    }
#endif

    std::vector<hunt::Config> cpu_cfgs, gpu_cfgs;
    if (cpu_list != "none")
    {
        std::vector<std::string> names = hunt::split(cpu_list, ',');
        for (size_t i = 0; i < names.size(); i++)
        {
            hunt::Config c;
            if (!hunt::parse_config(names[i], c) || c.gpu)
            {
                fprintf(stderr, "bad cpu config %s\n", names[i].c_str());
                return 2;
            }
            cpu_cfgs.push_back(c);
        }
    }
    if (gpu_list != "none" && gpu_device >= 0)
    {
        std::vector<std::string> names = hunt::split(gpu_list, ',');
        for (size_t i = 0; i < names.size(); i++)
        {
            hunt::Config c;
            if (!hunt::parse_config(names[i], c) || !c.gpu)
            {
                fprintf(stderr, "bad gpu config %s\n", names[i].c_str());
                return 2;
            }
            gpu_cfgs.push_back(c);
        }
    }

    FILE* dump = dump_path ? fopen(dump_path, "a") : 0;
    std::map<std::string, CfgSummary> summary;
    std::set<std::string> impl_seen;
    int end = count < 0 ? (int)cases.size() : std::min((int)cases.size(), start + count);
    int total_fail = 0;
    printf("CASES\t%d\tstart=%d\tend=%d\n", (int)cases.size(), start, end);
    fflush(stdout);

    for (int ci = start; ci < end; ci++)
    {
        const hunt::Case& c = cases[ci];
        const hunt::Spec& spec = *c.spec;
        std::string shapes;
        for (size_t i = 0; i < c.shapes.size(); i++)
        {
            if (i) shapes += ";";
            for (size_t j = 0; j < c.shapes[i].size(); j++)
            {
                char b[16];
                snprintf(b, sizeof(b), "%s%d", j ? "," : "", c.shapes[i][j]);
                shapes += b;
            }
        }
        printf("CASE\t%d\t%s\ttype=%s\tparam=%s\tin=%s\n", ci, c.id.c_str(), spec.type.c_str(), c.param.c_str(), shapes.c_str());
        fflush(stdout);

        hunt::LayerData d;
        std::string err;
        if (hunt::prepare_case(c, d, seed, err) != 0)
        {
            printf("ERR\tprepare\t%s\tmsg=%s\n", c.id.c_str(), err.c_str());
            fflush(stdout);
            continue;
        }

        // references: fp32, and inputs/weights rounded to fp16 and bf16
        std::vector<ncnn::Mat> ref[3];
        bool have_ref[3] = {false, false, false};
        if (hunt::run_naive(spec.type, d, 0, ref[0], err) != 0)
        {
            // the reference rejects the case (output size <= 0 etc): not a test
            printf("inv\tnaive\t%s\tmsg=%s\n", c.id.c_str(), err.c_str());
            fflush(stdout);
            continue;
        }
        have_ref[0] = true;
        d.top_shapes_hint.clear();
        for (size_t i = 0; i < ref[0].size(); i++) d.top_shapes_hint.push_back(ref[0][i].shape());
        if (dump)
        {
            dump_out(dump, c.id + "|naive", ref[0]);
        }

        std::vector<const hunt::Config*> run;
        if (!(spec.flags & hunt::HUNT_SPEC_NO_CPU))
        {
            if (!spec.cpu.empty())
            {
                // spec-level override, intersected with nothing: the spec knows best
                static std::map<std::string, hunt::Config> extra;
                std::vector<std::string> names = hunt::split(spec.cpu, ',');
                for (size_t i = 0; i < names.size(); i++)
                {
                    if (cpu_list == "none") break;
                    if (!extra.count(names[i]))
                    {
                        hunt::Config cfg;
                        if (!hunt::parse_config(names[i], cfg)) continue;
                        extra[names[i]] = cfg;
                    }
                    run.push_back(&extra[names[i]]);
                }
            }
            else
                for (size_t i = 0; i < cpu_cfgs.size(); i++) run.push_back(&cpu_cfgs[i]);
        }
        if (!(spec.flags & hunt::HUNT_SPEC_NO_GPU) && gpu_device >= 0)
        {
            if (!spec.gpu.empty())
            {
                static std::map<std::string, hunt::Config> extra_gpu;
                std::vector<std::string> names = hunt::split(spec.gpu, ',');
                for (size_t i = 0; i < names.size(); i++)
                {
                    if (!extra_gpu.count(names[i]))
                    {
                        hunt::Config cfg;
                        if (!hunt::parse_config(names[i], cfg)) continue;
                        extra_gpu[names[i]] = cfg;
                    }
                    run.push_back(&extra_gpu[names[i]]);
                }
            }
            else
                for (size_t i = 0; i < gpu_cfgs.size(); i++) run.push_back(&gpu_cfgs[i]);
        }

        for (size_t k = 0; k < run.size(); k++)
        {
            const hunt::Config& cfg = *run[k];
            int round_mode = (cfg.dtype == 1 || cfg.dtype == 2) ? 1 : cfg.dtype == 3 ? 2 : 0;
            if (!cfg.gpu && round_mode)
            {
                // a cpu layer without that storage type keeps fp32 blobs and weights: plain reference
                static std::map<std::string, std::pair<bool, bool> > storage;
                if (!storage.count(spec.type))
                {
                    ncnn::Layer* l = ncnn::create_layer_cpu(spec.type.c_str());
                    l->load_param(d.pd);
                    storage[spec.type] = std::make_pair(l->support_fp16_storage, l->support_bf16_storage);
                    delete l;
                }
                const std::pair<bool, bool> st = storage[spec.type];
                if ((round_mode == 1 && !st.first) || (round_mode == 2 && !st.second)) round_mode = 0;
            }
            if (!have_ref[round_mode])
            {
                if (hunt::run_naive(spec.type, d, round_mode, ref[round_mode], err) != 0)
                {
                    printf("ERR\tnaive\t%s\tmsg=%s\n", c.id.c_str(), err.c_str());
                    break;
                }
                have_ref[round_mode] = true;
            }

            std::vector<ncnn::Mat> out;
            std::string impl, msg;
            int ret;
            printf("RUN\t%s\t%s\n", cfg.name.c_str(), c.id.c_str());
            fflush(stdout);
            if (!poisons.empty()) hunt::set_poison(poisons[0]);
            if (!cfg.gpu)
                ret = hunt::run_cpu(spec.type, d, cfg, out, impl, msg);
#if NCNN_VULKAN
            else
                ret = hunt::run_gpu(spec.type, d, cfg, gpu_device, out, msg);
#else
            else
                ret = 233;
#endif
            if (ret == 0 && msg.compare(0, 4, "ELEM") == 0)
            {
                // 32-bit vulkan top under fp16 / bf16 packed or storage
                summary[cfg.name + "/elem"].fail++;
                total_fail++;
                printf("ELEM\t%s\t%s\t%s\n", cfg.name.c_str(), c.id.c_str(), msg.c_str() + 5);
                fflush(stdout);
            }
            // poison: same case and config under the other patterns, must be bit identical
            for (size_t pi = 1; ret == 0 && pi < poisons.size(); pi++)
            {
                std::vector<ncnn::Mat> out2;
                std::string impl2, msg2;
                hunt::set_poison(poisons[pi]);
                int ret2;
                if (!cfg.gpu)
                    ret2 = hunt::run_cpu(spec.type, d, cfg, out2, impl2, msg2);
#if NCNN_VULKAN
                else
                    ret2 = hunt::run_gpu(spec.type, d, cfg, gpu_device, out2, msg2);
#else
                else
                    ret2 = 233;
#endif
                hunt::set_poison(hunt::POISON_OFF);
                long ndiff = 0, first = -1, nf1 = 0, nf2 = 0, total = 0;
                double v1 = 0, v2 = 0;
                bool same_shape = ret2 == 0 && out2.size() == out.size();
                for (size_t t = 0; same_shape && t < out.size(); t++)
                {
                    const ncnn::Mat& x = out[t];
                    const ncnn::Mat& y = out2[t];
                    if (x.dims != y.dims || x.w != y.w || x.h != y.h || x.d != y.d || x.c != y.c || x.elemsize != y.elemsize)
                    {
                        same_shape = false;
                        break;
                    }
                    const int n = x.w * x.h * x.d;
                    for (int q = 0; q < x.c; q++)
                    {
                        const unsigned char* px = (const unsigned char*)x.channel(q).data;
                        const unsigned char* py = (const unsigned char*)y.channel(q).data;
                        for (int k = 0; k < n; k++, total++)
                        {
                            const size_t es = x.elemsize;
                            if (es == 4)
                            {
                                float a = ((const float*)px)[k], b = ((const float*)py)[k];
                                if (a != a || fabs(a) == INFINITY) nf1++;
                                if (b != b || fabs(b) == INFINITY) nf2++;
                            }
                            if (memcmp(px + k * es, py + k * es, es) != 0)
                            {
                                if (first < 0)
                                {
                                    first = total;
                                    if (es == 4)
                                    {
                                        v1 = ((const float*)px)[k];
                                        v2 = ((const float*)py)[k];
                                    }
                                    else if (es == 1)
                                    {
                                        v1 = ((const signed char*)px)[k];
                                        v2 = ((const signed char*)py)[k];
                                    }
                                }
                                ndiff++;
                            }
                        }
                    }
                }
                CfgSummary& psm = summary[cfg.name + "/poison"];
                if (!same_shape || ndiff)
                {
                    psm.fail++;
                    total_fail++;
                    printf("PFAIL\t%s\t%s\tpoison=%s/%s\tdiff=%ld/%ld\tfirst=%ld\tv=%.6g/%.6g\tnonfin=%ld/%ld%s\n", cfg.name.c_str(), c.id.c_str(), hunt::poison_name(poisons[0]),
                           hunt::poison_name(poisons[pi]), ndiff, total, first, v1, v2, nf1, nf2, same_shape ? "" : (ret2 ? "\tsecond run failed" : "\tshape differs"));
                    fflush(stdout);
                }
                else
                    psm.ok++;
            }
            hunt::set_poison(hunt::POISON_OFF);
            {
                // the layers get the case's weights without a copy (ModelBinFromMatArray): a layer
                // that writes into them corrupts every later config of the same case
                static std::vector<unsigned long long> sums;
                if (k == 0)
                {
                    sums.clear();
                    for (size_t wi = 0; wi < d.weights.size(); wi++) sums.push_back(weight_sum(d.weights[wi]));
                }
                for (size_t wi = 0; wi < d.weights.size() && wi < sums.size(); wi++)
                {
                    const unsigned long long now = weight_sum(d.weights[wi]);
                    if (now != sums[wi])
                    {
                        printf("WMOD\t%s\t%s\tweight %d changed by this config\n", cfg.name.c_str(), c.id.c_str(), (int)wi);
                        sums[wi] = now;
                        total_fail++;
                    }
                }
            }
            CfgSummary& sm = summary[cfg.name];
            if (ret == 233)
            {
                sm.skip++;
                continue;
            }
            if (ret != 0)
            {
                sm.err++;
                total_fail++;
                printf("ERR\t%s\t%s\tmsg=%s\n", cfg.name.c_str(), c.id.c_str(), msg.c_str());
                fflush(stdout);
                continue;
            }
            if (dump && (dump_cfgs.empty() || dump_cfgs.find("," + cfg.name + ",") != std::string::npos)) dump_out(dump, c.id + "|" + cfg.name, out);
#if NCNN_VULKAN
            if (cfg.gpu && hunt::g_gpu_timing.iters > 0 && hunt::g_gpu_timing.wall_us > 0)
            {
                std::string oshapes;
                for (size_t i = 0; i < out.size(); i++) oshapes += (i ? ";" : "") + hunt::mat_shape_str(out[i]);
                double wbytes = 0;
                for (size_t i = 0; i < d.weights.size(); i++) wbytes += (double)d.weights[i].w * d.weights[i].h * d.weights[i].d * d.weights[i].c * d.weights[i].elemsize;
                const hunt::GpuTiming& t = hunt::g_gpu_timing;
                printf("TIME\t%s\t%s\tgpu_us=%.3f\twall_us=%.3f\tmin_us=%.3f\tmax_us=%.3f\tout=%s\twbytes=%.0f\tpack=%d\n", cfg.name.c_str(), c.id.c_str(), t.gpu_us, t.wall_us, t.gpu_min_us, t.gpu_max_us, oshapes.c_str(), wbytes, t.top_elempack);
                fflush(stdout);
            }
#endif

            double in_absmax = 0;
            for (size_t i = 0; i < c.lo.size(); i++)
                if (spec.inputs[i].kind == 0) in_absmax = std::max(in_absmax, (double)std::max(fabs(c.lo[i]), fabs(c.hi[i])));
            hunt::Stats st = hunt::compare(out, ref[round_mode], cfg.dtype, in_absmax * 1e-3);
            double tol = hunt::default_tol(cfg.dtype);
            static const char* dtype_names[] = {"fp32", "fp16s", "fp16a", "bf16", "int8"};
            std::map<std::string, double>::const_iterator ti = spec.tol.find(dtype_names[cfg.dtype]);
            if (ti != spec.tol.end()) tol = ti->second;
            tol *= tol_scale;
            const bool fail = !st.shape_ok || st.nonfinite > 0 || st.nerr > tol;
            if (fail)
            {
                sm.fail++;
                total_fail++;
            }
            else
                sm.ok++;
            if (st.nerr > sm.worst || !st.shape_ok || st.nonfinite)
            {
                sm.worst = st.shape_ok ? st.nerr : 1e30;
                sm.worst_case = c.id;
            }
            std::string impl_note;
            if (!impl.empty() && !impl_seen.count(spec.type + impl))
            {
                impl_seen.insert(spec.type + impl);
                impl_note = "\timpl=" + impl;
            }
            if (!st.shape_ok)
                printf("FAIL\t%s\t%s\tshape=%s%s\n", cfg.name.c_str(), c.id.c_str(), st.shape_msg.c_str(), impl_note.c_str());
            else
                printf("%s\t%s\t%s\tnerr=%.3g\tmaxabs=%.3g\tref=%.3g\tulp=%.3g\tp99ulp=%.3g\tnonfin=%ld\ttol=%.3g%s\n", fail ? "FAIL" : "ok", cfg.name.c_str(), c.id.c_str(), st.nerr,
                       st.max_abs, st.ref_max, st.max_ulp, st.p99_ulp, st.nonfinite, tol, impl_note.c_str());
            fflush(stdout);
        }
    }

    if (dump) fclose(dump);
    for (std::map<std::string, CfgSummary>::const_iterator it = summary.begin(); it != summary.end(); ++it)
    {
        const CfgSummary& s = it->second;
        printf("SUMMARY\t%s\tok=%d\tfail=%d\terr=%d\tskip=%d\tworst=%.3g\t%s\n", it->first.c_str(), s.ok, s.fail, s.err, s.skip, s.worst, s.worst_case.c_str());
    }
    printf("DONE\tfail=%d\n", total_fail);
    fflush(stdout);
#if NCNN_VULKAN
    // explicit teardown: the validation layer's own globals are gone by the time ncnn's static
    // destructor waits for the device idle, which crashes under syncval at exit
    ncnn::destroy_gpu_instance();
#endif
    return 0;
}
