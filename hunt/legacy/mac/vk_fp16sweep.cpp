// sweep layers with reductions under CPU fp32 / CPU fp16sa / GPU fp16s / GPU fp16a, realistic magnitudes
#include "net.h"
#include "gpu.h"
#include <stdio.h>
#include <math.h>
#include <string>
#include <vector>

static int run(const std::string& param, int mode, const ncnn::Mat& a, ncnn::Mat& out)
{
    // mode 0 cpu fp32, 1 cpu fp16sa, 2 gpu fp16s, 3 gpu fp16a
    ncnn::Net net;
    net.opt.num_threads = 4;
    net.opt.use_vulkan_compute = mode >= 2;
    net.opt.use_fp16_packed = mode >= 1;
    net.opt.use_fp16_storage = mode >= 1;
    net.opt.use_fp16_arithmetic = mode == 1 || mode == 3;
    net.opt.use_bf16_storage = false;
    net.opt.use_bf16_packed = false;
    if (net.load_param_mem(param.c_str())) return -1;
    net.load_model((const unsigned char*)"");
    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", a);
    int ret = ex.extract("out", out);
    if (ret == 0) { ncnn::Mat o; ncnn::convert_packing(out, o, 1); out = o.clone(); }
    return ret;
}

static void stats(const ncnn::Mat& ref, const ncnn::Mat& m, int& nonfinite, float& maxrel)
{
    nonfinite = 0; maxrel = 0.f;
    if (m.empty() || m.total() == 0) { nonfinite = -1; return; }
    for (int q = 0; q < ref.c; q++)
    {
        const float* p = ref.channel(q);
        const float* r = m.channel(q);
        for (int i = 0; i < ref.w * ref.h * ref.d; i++)
        {
            if (!isfinite(r[i]) && isfinite(p[i])) { nonfinite++; continue; }
            float rel = fabsf(p[i] - r[i]) / fmaxf(fabsf(p[i]), 1e-2f);
            if (rel > maxrel) maxrel = rel;
        }
    }
}

int main()
{
    struct Case { const char* name; std::string layer; int w, h, c; float lo, hi; };
    std::vector<Case> cases = {
        {"GlobalAvgPool 64x64 v~20", "Pooling op 1 1 in0 out 0=1 4=1", 64, 64, 32, 10.f, 30.f},
        {"GlobalAvgPool 128x128 v~5", "Pooling op 1 1 in0 out 0=1 4=1", 128, 128, 16, 0.f, 10.f},
        {"AdaptiveAvgPool 128x128->1", "Pooling op 1 1 in0 out 0=1 7=1 8=1 18=1", 128, 128, 16, 0.f, 10.f},
        {"AvgPool k=16 v~20", "Pooling op 1 1 in0 out 0=1 1=16 2=16", 64, 64, 16, 10.f, 30.f},
        {"Softmax w=100000 flat", "Softmax op 1 1 in0 out 0=0 1=1", 100000, 1, 1, 0.f, 0.01f},
        {"Softmax axis0 c=70000", "Softmax op 1 1 in0 out 0=0 1=1", 1, 1, 70000, 0.f, 0.01f},
        {"Reduction mean all 512x512", "Reduction op 1 1 in0 out 0=3 1=1 4=0", 512, 512, 1, 0.f, 2.f},
        {"Reduction mean axis2 w=100000", "Reduction op 1 1 in0 out 0=3 1=0 -23303=1,-1 4=0 5=1", 100000, 4, 1, 0.f, 2.f},
        {"Reduction sumsq 4096 v~5", "Reduction op 1 1 in0 out 0=2 1=0 -23303=1,-1 4=0 5=1", 4096, 4, 1, 3.f, 6.f},
        {"Reduction L2 4096 v~5", "Reduction op 1 1 in0 out 0=8 1=0 -23303=1,-1 4=0 5=1", 4096, 4, 1, 3.f, 6.f},
        {"Normalize across spatial v~20", "Normalize op 1 1 in0 out 0=1 1=0 2=1e-6 3=1 -23300=1,1.0", 64, 64, 8, 10.f, 30.f},
        {"LayerNorm 4096 v~20", "LayerNorm op 1 1 in0 out 0=4096 1=1e-5 2=0", 4096, 8, 1, 10.f, 30.f},
        {"RMSNorm 4096 v~20", "RMSNorm op 1 1 in0 out 0=4096 1=1e-5 2=0", 4096, 8, 1, 10.f, 30.f},
        {"InstanceNorm 128x128 v~20", "InstanceNorm op 1 1 in0 out 0=8 1=1e-5 2=0", 128, 128, 8, 10.f, 30.f},
        {"GroupNorm 128x128 v~20", "GroupNorm op 1 1 in0 out 0=2 1=8 2=1e-5 3=0", 128, 128, 8, 10.f, 30.f},
        {"LRN across v~20", "LRN op 1 1 in0 out 0=0 1=5 2=1e-4 3=0.75 4=1", 32, 32, 16, 10.f, 30.f},
        {"MVN v~20", "MVN op 1 1 in0 out 0=1 1=0 2=1e-5", 64, 64, 8, 10.f, 30.f},
        {"CumSum 70000 v~1", "CumulativeSum op 1 1 in0 out 0=0", 70000, 1, 1, 0.5f, 1.5f},
    };
    unsigned int s = 1;
    for (size_t k = 0; k < cases.size(); k++)
    {
        const Case& cs = cases[k];
        ncnn::Mat a(cs.w, cs.h, cs.c);
        if (cs.h == 1 && cs.c == 1) a = ncnn::Mat(cs.w);
        else if (cs.c == 1) a = ncnn::Mat(cs.w, cs.h);
        for (int q = 0; q < a.c; q++) { float* p = a.channel(q); for (int i = 0; i < a.w * a.h; i++) { s = s * 1664525u + 1013904223u; p[i] = cs.lo + (cs.hi - cs.lo) * ((s >> 8) & 0xffff) / 65535.f; } }
        std::string param = "7767517\n2 2\nInput in0 0 1 in0\n" + cs.layer + "\n";
        ncnn::Mat ref;
        int r0 = run(param, 0, a, ref);
        printf("%-30s cpu32 ret=%d", cs.name, r0);
        if (r0 != 0) { printf("\n"); continue; }
        const char* names[] = {"", "cpu16a", "gpu16s", "gpu16a"};
        for (int mode = 1; mode <= 3; mode++)
        {
            ncnn::Mat m;
            int r = run(param, mode, a, m);
            int nf; float mr;
            if (r == 0) stats(ref, m, nf, mr); else { nf = -2; mr = 0; }
            printf(" | %s nonfinite=%d maxrel=%.3g", names[mode], nf, mr);
        }
        printf("\n");
    }
    ncnn::destroy_gpu_instance();
    return 0;
}
