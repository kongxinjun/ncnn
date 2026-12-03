#include "layer.h"
#include "mat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
// usage: same_pad_probe <Layer> w h c k s pack naive
int main(int argc, char** argv)
{
    const char* type = argv[1];
    int w = atoi(argv[2]), h = atoi(argv[3]), c = atoi(argv[4]), k = atoi(argv[5]), s = atoi(argv[6]);
    int pack = atoi(argv[7]);
    int naive = argc > 8 ? atoi(argv[8]) : 0;
    ncnn::Layer* op = naive ? ncnn::create_layer_naive(type) : ncnn::create_layer_cpu(type);
    ncnn::ParamDict pd;
    ncnn::Mat weights[2];
    if (!strcmp(type, "Pooling"))
    {
        pd.set(0, 0);
        pd.set(1, k);
        pd.set(2, s);
        pd.set(5, 2);
    }
    else
    {
        bool dw = !strcmp(type, "ConvolutionDepthWise");
        pd.set(0, c);
        pd.set(1, k);
        pd.set(3, s);
        pd.set(4, -233);
        pd.set(6, dw ? c * k * k : c * c * k * k);
        if (dw) pd.set(7, c);
        weights[0] = ncnn::Mat(dw ? c * k * k : c * c * k * k);
        weights[0].fill(0.1f);
    }
    op->load_param(pd);
    op->load_model(ncnn::ModelBinFromMatArray(weights));
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = pack;
    opt.use_fp16_storage = false;
    opt.use_bf16_storage = false;
    op->create_pipeline(opt);
    ncnn::Mat in(w, h, c);
    for (int i = 0; i < (int)in.total(); i++) in[i] = (float)(i % 13) - 6.f;
    ncnn::Mat inp;
    ncnn::convert_packing(in, inp, pack ? 4 : 1, opt);
    ncnn::Mat out;
    int ret = op->forward(inp, out, opt);
    ncnn::Mat o1;
    ncnn::convert_packing(out, o1, 1, opt);
    double sum = 0;
    for (int q = 0; q < o1.c; q++) { const float* p = o1.channel(q); for (int i = 0; i < o1.w * o1.h; i++) sum += p[i] * (1 + (i % 7)) * (1 + q % 5); }
    printf("%s naive=%d pack=%d ret=%d in %dx%dx%d out %dx%dx%d ep%d checksum=%.6g\n", type, naive, pack, ret, w, h, c, out.w, out.h, out.c, out.elempack, sum);
    op->destroy_pipeline(opt);
    delete op;
    return 0;
}
