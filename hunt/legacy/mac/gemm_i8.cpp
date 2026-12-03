// Targeted sweep: legacy int8 Gemm (int8_scale_term=2) with bias C on fp16/bf16/fp32 paths.
// Upstream tests never run the bias cases with fp16 storage.
//   gemm_i8 <seed> <count>
#include "testutil.h"
#include "layer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <vector>

#include "gemm_i8_helpers.h"

struct Variant { const char* name; int pack, fp16s, fp16a, bf16s; };
static const Variant variants[] = {
    {"c32p0", 0, 0, 0, 0}, {"c32", 1, 0, 0, 0}, {"c16s-p0", 0, 1, 0, 0}, {"c16s", 1, 1, 0, 0}, {"c16sa", 1, 1, 1, 0}, {"cbf16s", 1, 0, 0, 1},
};

static void round_mat(const ncnn::Mat& in, ncnn::Mat& out, int mode)
{
    ncnn::Option opt; opt.num_threads = 1;
    if (mode == 0 || in.empty()) { out = in; return; }
    ncnn::Mat tmp;
    if (mode == 1) { ncnn::cast_float32_to_float16(in, tmp, opt); ncnn::cast_float16_to_float32(tmp, out, opt); }
    else { ncnn::cast_float32_to_bfloat16(in, tmp, opt); ncnn::cast_bfloat16_to_float32(tmp, out, opt); }
}

static float diff(const ncnn::Mat& r0, const ncnn::Mat& o0, std::string& where)
{
    ncnn::Mat r = r0, o = o0;
    if (r.elempack != 1) { ncnn::Mat t; ncnn::convert_packing(r, t, 1); r = t; }
    if (o.elempack != 1) { ncnn::Mat t; ncnn::convert_packing(o, t, 1); o = t; }
    char buf[160];
    if (r.dims != o.dims || r.w != o.w || r.h != o.h || r.c != o.c) { sprintf(buf, "shape %d:%d,%d,%d vs %d:%d,%d,%d", r.dims, r.w, r.h, r.c, o.dims, o.w, o.h, o.c); where = buf; return -1.f; }
    float mref = 0.f, merr = 0.f; int wi = 0, wq = 0; float gr = 0, go = 0;
    for (int q = 0; q < r.c; q++)
    {
        const float* pr = r.channel(q); const float* po = o.channel(q);
        for (int i = 0; i < r.w * r.h * r.d; i++)
        {
            mref = std::max(mref, fabsf(pr[i]));
            float e = fabsf(pr[i] - po[i]);
            if (!(e <= merr)) { merr = e; wi = i; wq = q; gr = pr[i]; go = po[i]; }
        }
    }
    sprintf(buf, "q=%d i=%d ref=%g got=%g maxref=%g", wq, wi, gr, go, mref);
    where = buf;
    return merr / std::max(mref, 1e-6f);
}

int main(int argc, char** argv)
{
    const int seed = atoi(argv[1]);
    const int count = atoi(argv[2]);
    static const int Ms[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32};
    static const int Ns[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 23, 24, 32};
    static const int Ks[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 25, 32, 40};
    const int typeindex = ncnn::layer_to_index("Gemm");
    int nbad = 0, nrun = 0;
    for (int it = 0; it < count; it++)
    {
        SRAND(seed * 100003 + it);
        const int M = Ms[RandomInt(0, 14)], N = Ns[RandomInt(0, 14)], K = Ks[RandomInt(0, 14)];
        const int transA = RandomInt(0, 1), transB = RandomInt(0, 1);
        const int constantA = RandomInt(0, 1), constantB = RandomInt(0, 1);
        const int ctype = RandomInt(0, 6); // 0 none, 1 scalar, 2 M, 3 Mx1, 4 MxN, 5 1xN, 6 N
        const int constantC = ctype == 0 ? 1 : RandomInt(0, 1);
        const int output_transpose = RandomInt(0, 1);
        const int output_N1M = RandomInt(0, 1);
        const float alpha = RandomInt(0, 3) == 0 ? 1.f : RandomFloat(-3.f, 3.f);
        const float beta = RandomInt(0, 2) == 0 ? 1.f : RandomFloat(-2.f, 2.f);

        ncnn::Mat C;
        int bt = -1;
        if (ctype == 1) { C = RandomMat(1); bt = 0; }
        if (ctype == 2) { C = RandomMat(M); bt = 1; }
        if (ctype == 3) { C = RandomMat(1, M); bt = 2; }
        if (ctype == 4) { C = RandomMat(N, M); bt = 3; }
        if (ctype == 5) { C = RandomMat(N, 1); bt = 4; }
        if (ctype == 6) { C = RandomMat(N); bt = 4; }
        if (ctype == 6 && N == M) bt = 1; // ambiguous 1-d, follow upstream test order
        if (ctype == 2 && M == 1) bt = 0;
        if (ctype == 6 && N == 1) bt = 0;

        ncnn::ParamDict pd;
        pd.set(0, alpha); pd.set(1, beta); pd.set(2, transA); pd.set(3, transB);
        pd.set(4, constantA); pd.set(5, constantB); pd.set(6, constantC);
        pd.set(7, M); pd.set(8, N); pd.set(9, K); pd.set(10, bt);
        pd.set(11, output_N1M); pd.set(13, 0); pd.set(14, output_transpose); pd.set(18, 2);

        std::vector<ncnn::Mat> weights;
        if (constantA) weights.push_back(transA ? RandomS8Mat(M, K) : RandomS8Mat(K, M));
        if (constantB) weights.push_back(transB ? RandomS8Mat(K, N) : RandomS8Mat(N, K));
        if (constantC && ctype != 0) weights.push_back(C);
        if (constantA) weights.push_back(RandomMat(M, 10.f, 20.f));
        if (constantB) weights.push_back(RandomMat(1, 10.f, 20.f));

        std::vector<ncnn::Mat> a;
        if (!constantA)
        {
            a.push_back(transA ? (output_N1M ? ncnn::Mat(M, 1, K) : ncnn::Mat(M, K)) : (output_N1M ? ncnn::Mat(K, 1, M) : ncnn::Mat(K, M)));
            RandomizeA(a[a.size() - 1], transA, 10.f);
        }
        if (!constantB)
        {
            a.push_back(transB ? (output_N1M ? ncnn::Mat(K, 1, N) : ncnn::Mat(K, N)) : (output_N1M ? ncnn::Mat(N, 1, K) : ncnn::Mat(N, K)));
            RandomizeB(a[a.size() - 1], 10.f);
        }
        if (!constantC) a.push_back(C);
        if (a.empty()) continue;

        char desc[256];
        sprintf(desc, "it=%d M=%d N=%d K=%d tA=%d tB=%d cA=%d cB=%d cC=%d ctype=%d bt=%d otrans=%d N1M=%d alpha=%g beta=%g", it, M, N, K, transA, transB, constantA, constantB, constantC, ctype, bt, output_transpose, output_N1M, alpha, beta);

        std::vector<ncnn::Mat> ref[3]; int refret[3];
        for (int m = 0; m < 3; m++)
        {
            std::vector<ncnn::Mat> am(a.size());
            for (size_t i = 0; i < a.size(); i++) round_mat(a[i], am[i], m);
            refret[m] = test_layer_naive(typeindex, pd, weights, am, 1, ref[m], 0);
        }
        for (size_t v = 0; v < sizeof(variants) / sizeof(variants[0]); v++)
        {
            const Variant& vt = variants[v];
            const int m = vt.bf16s ? 2 : vt.fp16s ? 1 : 0;
            if (refret[m] != 0) { printf("REFFAIL %s %s ret=%d\n", vt.name, desc, refret[m]); continue; }
            std::vector<ncnn::Mat> am(a.size());
            for (size_t i = 0; i < a.size(); i++) round_mat(a[i], am[i], m);
            ncnn::Option opt;
            opt.num_threads = 1;
            opt.use_packing_layout = vt.pack;
            opt.use_fp16_packed = vt.fp16s; opt.use_fp16_storage = vt.fp16s; opt.use_fp16_arithmetic = vt.fp16a;
            opt.use_bf16_packed = vt.bf16s; opt.use_bf16_storage = vt.bf16s;
            std::vector<ncnn::Mat> out;
            int ret = test_layer_cpu(typeindex, pd, weights, opt, am, 1, out, std::vector<ncnn::Mat>(), 0);
            if (ret == 233) continue;
            nrun++;
            if (ret != 0) { printf("RET%d %s %s\n", ret, vt.name, desc); nbad++; continue; }
            std::string where;
            float e = diff(ref[m][0], out[0], where);
            const float thr = m ? 0.02f : 0.002f;
            if (e < 0 || e > thr) { printf("BAD %s e=%.3g %s | %s\n", vt.name, e, desc, where.c_str()); nbad++; }
        }
        fflush(stdout);
    }
    printf("DONE seed=%d runs=%d bad=%d\n", seed, nrun, nbad);
    return 0;
}
