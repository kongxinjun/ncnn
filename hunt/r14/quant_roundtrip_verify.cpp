// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Round 14 Framework 3 Helper: Load converted ncnn .param/.bin from quantize tools
// (gguf2ncnn / ncnnllm2int / ncnncomfy2int8) and verify inference against a raw FP32 input/output.

#include "net.h"
#include "mat.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        fprintf(stderr, "usage: %s <param> <bin> <in_w> <in_h> [embed_mode=0|1] [out_dump.bin]\n", argv[0]);
        return 2;
    }
    const char* param_path = argv[1];
    const char* bin_path = argv[2];
    int in_w = atoi(argv[3]);
    int in_h = atoi(argv[4]);
    int embed_mode = argc > 5 ? atoi(argv[5]) : 0;
    const char* out_dump = argc > 6 ? argv[6] : nullptr;

    ncnn::Net net;
    net.opt.num_threads = 2;
    net.opt.use_int8_inference = true;
    net.opt.use_vulkan_compute = false;

    if (net.load_param(param_path) != 0)
    {
        fprintf(stderr, "ERROR: load_param failed: %s\n", param_path);
        return 1;
    }
    if (net.load_model(bin_path) != 0)
    {
        fprintf(stderr, "ERROR: load_model failed: %s\n", bin_path);
        return 1;
    }

    ncnn::Mat in;
    if (embed_mode)
    {
        in.create(in_w);
        int* p = in;
        for (int i = 0; i < in_w; i++) p[i] = i % std::max(1, in_h);
    }
    else
    {
        in.create(in_w, in_h);
        for (int y = 0; y < in_h; y++)
            for (int x = 0; x < in_w; x++)
                in.row(y)[x] = (float)(((x * 7 + y * 13) % 127) - 63) / 64.f;
    }

    const auto& input_names = net.input_names();
    const auto& output_names = net.output_names();
    if (input_names.empty() || output_names.empty())
    {
        fprintf(stderr, "ERROR: empty input/output names\n");
        return 1;
    }

    ncnn::Extractor ex = net.create_extractor();
    if (ex.input(input_names[0], in) != 0)
    {
        fprintf(stderr, "ERROR: ex.input failed\n");
        return 1;
    }
    ncnn::Mat out;
    if (ex.extract(output_names[0], out) != 0)
    {
        fprintf(stderr, "ERROR: ex.extract failed\n");
        return 1;
    }

    for (size_t i = 0; i < out.total(); i++)
    {
        if (!isfinite(((const float*)out)[i]))
        {
            fprintf(stderr, "ERROR: nonfinite output at %zu\n", i);
            return 1;
        }
    }

    if (out_dump)
    {
        FILE* fp = fopen(out_dump, "wb");
        if (!fp) return 1;
        for (int q = 0; q < out.c; q++)
            for (int y = 0; y < out.h; y++)
                fwrite(out.channel(q).row(y), sizeof(float), out.w, fp);
        fclose(fp);
    }

    printf("OK w=%d h=%d c=%d total=%zu\n", out.w, out.h, out.c, out.total());
    return 0;
}
