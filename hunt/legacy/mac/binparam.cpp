#include "net.h"
#include <stdio.h>
#include <math.h>
#include <string>
static int run(const std::string& base, bool bin, ncnn::Mat& out, bool fp16)
{
    ncnn::Net net;
    net.opt.num_threads = 1;
    net.opt.use_fp16_storage = fp16;
    net.opt.use_fp16_packed = fp16;
    net.opt.use_fp16_arithmetic = fp16;
    int r;
    if (bin) r = net.load_param_bin((base + ".param.bin").c_str());
    else r = net.load_param((base + ".param").c_str());
    if (r) { fprintf(stderr, "load_param %d\n", r); return r; }
    r = net.load_model((base + ".bin").c_str());
    if (r) { fprintf(stderr, "load_model %d\n", r); return r; }
    ncnn::Mat in(227, 227, 3);
    unsigned int s = 1;
    for (int i = 0; i < (int)in.total(); i++) { s = s * 1664525u + 1013904223u; in[i] = ((s >> 8) & 0xffff) / 65535.f * 200.f - 100.f; }
    ncnn::Extractor ex = net.create_extractor();
    ex.input(bin ? 0 : 0, in); // blob 0 is data in both
    if (bin) r = ex.extract(net.output_indexes().back(), out);
    else r = ex.extract("prob", out);
    return r;
}
int main(int argc, char** argv)
{
    for (int fp16 = 0; fp16 < 2; fp16++)
    {
        ncnn::Mat a, b;
        int ra = run(argv[1], false, a, fp16);
        int rb = run(argv[1], true, b, fp16);
        float m = 0.f; int am = 0, bm = 0;
        for (int i = 0; i < a.w; i++) { m = fmaxf(m, fabsf(a[i] - b[i])); if (a[i] > a[am]) am = i; if (b[i] > b[bm]) bm = i; }
        printf("%s fp16=%d ret %d/%d w=%d/%d maxdiff=%g top1 text=%d(%.4f) bin=%d(%.4f)\n", argv[1], fp16, ra, rb, a.w, b.w, m, am, a[am], bm, b[bm]);
    }
}
