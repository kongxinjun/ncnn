// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Round 13 Framework 4: Core Runtime, Param/Expression Parser & Pixel/Geometry Boundary Fuzzer (ASan + UBSan)
// Part A: Expression & ParamDict / Net parser edge cases (avoiding already-PR'd #7490 stack underflow):
//   - deep nested parentheses, div-by-zero / mod-by-zero, INT_MIN / -1 overflow, empty/long tokens,
//     malformed array params, illegal blob/layer counts & indices, cyclic/dangling graphs, duplicate blob names.
// Part B: Pixel & geometry preprocessing boundary fuzzer:
//   - Mat::from_pixels, from_pixels_resize, from_pixels_roi_resize, to_pixels, to_pixels_resize
//   - warpaffine_bilinear_c1..c4, yuv420sp2rgb, rgb2yuv420sp, copy_make_border, mat_pixel_rotate
//   - widths 1..19, odd strides, extreme aspect ratios (1x1 <-> 1024x1, 1000:1), edge ROIs, zero/negative args.

#include "expression.h"
#include "mat.h"
#include "net.h"
#include "paramdict.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

namespace {

static void test_expression_and_net_parser(bool skip_shift_ub)
{
    std::vector<ncnn::Mat> blobs(3);
    blobs[0].create(16, 8, 4);
    blobs[1].create(1, 1, 1);
    blobs[2].create(2147483647, 1); // shape-like descriptor only? avoid huge alloc!
    // Use small blobs for real eval
    blobs[2].create(3, 5, 7);

    // 1. Targeted expression edge cases (safe wrt #7490 underflow: always valid operand arity)
    std::vector<std::string> exprs = {
        "div(10,0)",
        "div(-2147483648,-1)",
        "floor_divide(-2147483648,-1)",
        "remainder(10,0)",
        "remainder(-2147483648,-1)",
        "add(2147483647,1)",
        "sub(-2147483648,1)",
        "mul(100000,100000)",
        "lshift(1,31)",
        "rshift(1,1)",
        "size(0,0)",
        "size(0,1)",
        "size(0,2)",
        "size(0,3)",
        "size(0,4)",
        "size(0,-1)",
        "size(99,0)",
        "size(-1,0)",
        "size(0,99)",
        "[]",
        "[size(0,0),div(size(0,1),0)]",
        "[add(1,2),sub(3,4),mul(5,6)]",
        "size(0,0",
        "unknown_op(1,2)",
        "",
        "   ",
        "(((((((((())))))))))",
    };

    // Deeply nested valid expression (200 levels)
    {
        std::string deep;
        for (int i = 0; i < 200; i++)
            deep += "add(1,";
        deep += "1";
        for (int i = 0; i < 200; i++)
            deep += ")";
        exprs.push_back(deep);
    }
    // Very long token
    exprs.push_back(std::string(4096, 'a') + "(1,2)");
    // Long list of integers
    {
        std::string list = "[";
        for (int i = 0; i < 512; i++)
            list += (i ? ",1" : "1");
        list += "]";
        exprs.push_back(list);
    }

    if (!skip_shift_ub)
    {
        exprs.push_back("lshift(1,32)");
        exprs.push_back("lshift(1,-1)");
        exprs.push_back("rshift(1,32)");
        exprs.push_back("rshift(1,-1)");
    }
    for (const auto& e : exprs)
    {
        std::vector<int> out;
        int rc = ncnn::eval_list_expression(e, blobs, out);
        (void)rc;
    }
    printf("OK\texpression_edge_cases\tcount=%zu\n", exprs.size());

    // 2. Malformed / adversarial .param graphs
    const char* bad_params[] = {
        // Duplicate blob names
        "7767517\n3 2\nInput in 0 1 a\nReLU r1 1 1 a a\nReLU r2 1 1 a a\n",
        // Cycle in graph
        "7767517\n3 3\nInput in 0 1 x\nBinaryOp b1 2 1 x y z 0=0\nReLU r1 1 1 z y\n",
        // Dangling bottom blob (never produced)
        "7767517\n2 2\nInput in 0 1 x\nReLU r1 1 1 ghost out\n",
        // Negative / zero layer & blob counts
        "7767517\n0 0\n",
        "7767517\n-1 -1\n",
        "7767517\n100000000 100000000\n",
        // Malformed array param (huge count, negative count, empty)
        "7767517\n2 2\nInput in 0 1 x\nSlice s 1 2 x a b -23300=99999999,1,2\n",
        "7767517\n2 2\nInput in 0 1 x\nSlice s 1 2 x a b -23300=-5,1,2\n",
        "7767517\n2 2\nInput in 0 1 x\nSlice s 1 2 x a b -23300=0\n",
        // Out-of-range param key id
        "7767517\n2 2\nInput in 0 1 x\nReLU r 1 1 x y 9999=1 -23399=1,1 -1=5\n",
        // Huge shape hint / expression param
        "7767517\n2 2\nInput in 0 1 x\nReshape rs 1 1 x y 0=-1 1=0 2=0 3=0\n",
        // Unknown layer type
        "7767517\n2 2\nInput in 0 1 x\nNonExistentLayer foo 1 1 x y 0=1\n",
        // Wrong magic
        "1234567\n1 1\nInput in 0 1 x\n",
        // Truncated lines
        "7767517\n2 2\nInput in 0 1 x\nReLU r 1 1\n",
    };

    for (size_t i = 0; i < sizeof(bad_params) / sizeof(bad_params[0]); i++)
    {
        ncnn::Net net;
        net.opt.use_vulkan_compute = false;
        int rc = net.load_param_mem(bad_params[i]);
        if (rc == 0)
        {
            ncnn::Extractor ex = net.create_extractor();
            ncnn::Mat x(4, 4, 2);
            x.fill(0.5f);
            ex.input("x", x);
            ncnn::Mat out;
            ex.extract("out", out);
            ex.extract("y", out);
            ex.extract("a", out);
        }
    }
    printf("OK\tmalformed_param_graphs\tcount=%zu\n", sizeof(bad_params) / sizeof(bad_params[0]));
}

static void test_pixel_geometry_boundaries(bool skip_known_pixel)
{
    const int pixel_types[] = {
        ncnn::Mat::PIXEL_RGB,
        ncnn::Mat::PIXEL_BGR,
        ncnn::Mat::PIXEL_GRAY,
        ncnn::Mat::PIXEL_RGBA,
        ncnn::Mat::PIXEL_BGRA,
        ncnn::Mat::PIXEL_RGB2BGR,
        ncnn::Mat::PIXEL_BGR2RGB,
        ncnn::Mat::PIXEL_RGB2GRAY,
        ncnn::Mat::PIXEL_GRAY2RGB,
        ncnn::Mat::PIXEL_RGBA2RGB,
        ncnn::Mat::PIXEL_RGBA2BGR,
        ncnn::Mat::PIXEL_RGBA2GRAY,
        ncnn::Mat::PIXEL_RGB2RGBA,
    };

    // 1. Extreme widths 1..19 + odd strides + extreme aspect ratios
    const int widths[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 19, 64};
    const int heights[] = {1, 2, 3, 5, 8, 17};

    for (int w : widths)
    {
        for (int h : heights)
        {
            int stride_extra = (w & 1) ? 3 : 1; // intentionally unaligned stride
            int stride = w * 4 + stride_extra;
            std::vector<unsigned char> buf((size_t)stride * h + 64, 127);
            for (size_t i = 0; i < buf.size(); i++)
                buf[i] = (unsigned char)((i * 37) & 0xff);

            for (int pt : pixel_types)
            {
                int src_bpp = 3;
                int base = pt & ncnn::Mat::PIXEL_CONVERT_MASK;
                if (base == ncnn::Mat::PIXEL_GRAY)
                    src_bpp = 1;
                else if (base == ncnn::Mat::PIXEL_RGBA || base == ncnn::Mat::PIXEL_BGRA)
                    src_bpp = 4;
                int st = w * src_bpp + ((w & 1) ? 1 : 3);

                ncnn::Mat m = ncnn::Mat::from_pixels(buf.data(), pt, w, h, st);
                if (!m.empty())
                {
                    std::vector<unsigned char> dst((size_t)m.w * m.h * 4 + 64, 0);
                    m.to_pixels(dst.data(), pt);
                }
            }

            // Resize to extreme targets (skip srcw==1 or srch==1 when --skip-shift-ub is set)
            const int tws[] = {1, 2, 3, 17, 128};
            const int ths[] = {1, 2, 3, 17};
            if (!skip_known_pixel || (w > 1 && h > 1))
            for (int ti = 0; ti < 5; ti++)
            {
                int tw = tws[ti], th = ths[ti % 4];
                ncnn::Mat r = ncnn::Mat::from_pixels_resize(buf.data(), ncnn::Mat::PIXEL_RGB, w, h, w * 3 + 1, tw, th);
                if (!r.empty())
                {
                    std::vector<unsigned char> dst((size_t)w * h * 3 + 32, 0);
                    if (!skip_known_pixel || (tw > 1 && th > 1))
                        r.to_pixels_resize(dst.data(), ncnn::Mat::PIXEL_RGB, w, h);
                }
                // ROI at edges
                int rx = w > 2 ? w - 2 : 0;
                int ry = h > 2 ? h - 2 : 0;
                int rw = skip_known_pixel ? (w > 1 ? 2 : 1) : 1;
                int rh = skip_known_pixel ? (h > 1 ? 2 : 1) : 1;
                ncnn::Mat roi = ncnn::Mat::from_pixels_roi_resize(buf.data(), ncnn::Mat::PIXEL_RGBA2RGB, w, h, w * 4 + 3, rx, ry, rw, rh, tw, th);
                (void)roi;
            }
        }
    }
    printf("OK\tpixel_from_to_resize\n");

    // 2. Extreme aspect ratio 1x1 <-> 1024x1 and 1000:1 downscale
    if (!skip_known_pixel)
    {
        std::vector<unsigned char> big(1024 * 4 * 4, 42);
        ncnn::Mat a = ncnn::Mat::from_pixels_resize(big.data(), ncnn::Mat::PIXEL_RGB, 1024, 1, 1, 1);
        ncnn::Mat b = ncnn::Mat::from_pixels_resize(big.data(), ncnn::Mat::PIXEL_RGB, 1, 1, 1024, 1);
        ncnn::Mat c = ncnn::Mat::from_pixels_resize(big.data(), ncnn::Mat::PIXEL_GRAY, 1000, 1, 1, 1);
        ncnn::Mat d = ncnn::Mat::from_pixels_resize(big.data(), ncnn::Mat::PIXEL_RGBA, 1, 1000, 1, 1);
        (void)a;
        (void)b;
        (void)c;
        (void)d;
    }

    // 3. YUV420sp (NV21/NV12) with small even dimensions 2..18
    for (int w : {2, 4, 6, 8, 10, 14, 16, 18})
    {
        for (int h : {2, 4, 6, 10})
        {
            std::vector<unsigned char> yuv((size_t)w * h * 3 / 2, 128);
            std::vector<unsigned char> rgb((size_t)w * h * 3, 0);
            ncnn::yuv420sp2rgb(yuv.data(), w, h, rgb.data());
            ncnn::yuv420sp2rgb_nv12(yuv.data(), w, h, rgb.data());
            ncnn::Mat m = ncnn::Mat::from_pixels_resize(rgb.data(), ncnn::Mat::PIXEL_RGB, w, h, w / 2 + 1, h / 2 + 1);
            (void)m;
        }
    }
    printf("OK\tyuv420sp_boundaries\n");

    // 4. warpaffine_bilinear_c1..c4 with identity, rotation, out-of-bounds, degenerate singular matrix
    const float tms[][6] = {
        {1.f, 0.f, 0.f, 0.f, 1.f, 0.f},
        {0.f, -1.f, 5.f, 1.f, 0.f, -2.f},
        {0.001f, 0.f, 1000.f, 0.f, 0.001f, -1000.f},
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, // singular
        {100.f, 50.f, -20.f, -50.f, 100.f, 30.f},
    };
    for (int w : {1, 2, 3, 7, 15, 17})
    {
        for (int h : {1, 2, 3, 9})
        {
            std::vector<unsigned char> src((size_t)w * h * 4, 99);
            std::vector<unsigned char> dst(19 * 13 * 4, 0);
            for (const auto& tm : tms)
            {
                ncnn::warpaffine_bilinear_c1(src.data(), w, h, dst.data(), 19, 13, tm, -233, 0);
                ncnn::warpaffine_bilinear_c2(src.data(), w, h, dst.data(), 19, 13, tm, 0, 0);
                ncnn::warpaffine_bilinear_c3(src.data(), w, h, dst.data(), 19, 13, tm, 128, 0);
                ncnn::warpaffine_bilinear_c4(src.data(), w, h, dst.data(), 19, 13, tm, 255, 0);
            }
        }
    }
    printf("OK\twarpaffine_boundaries\n");

    // 5. copy_make_border & mat_pixel_rotate
    for (int w : {1, 2, 3, 7, 15})
    {
        for (int h : {1, 2, 3, 9})
        {
            ncnn::Mat src(w, h, 3);
            src.fill(1.25f);
            for (int type : {ncnn::BORDER_CONSTANT, ncnn::BORDER_REPLICATE, ncnn::BORDER_REFLECT})
            {
                ncnn::Mat dst;
                ncnn::copy_make_border(src, dst, 3, 2, 5, 1, type, 0.5f);
                // Reflect with border larger than image size!
                ncnn::copy_make_border(src, dst, 7, 7, 7, 7, type, 0.5f);
            }

            std::vector<unsigned char> psrc((size_t)w * h * 4, 77);
            std::vector<unsigned char> pdst((size_t)w * h * 4, 0);
            for (int rot = 1; rot <= 8; rot++)
            {
                ncnn::kanna_rotate_c1(psrc.data(), w, h, pdst.data(), (rot >= 5) ? h : w, (rot >= 5) ? w : h, rot);
                ncnn::kanna_rotate_c3(psrc.data(), w, h, pdst.data(), (rot >= 5) ? h : w, (rot >= 5) ? w : h, rot);
                ncnn::kanna_rotate_c4(psrc.data(), w, h, pdst.data(), (rot >= 5) ? h : w, (rot >= 5) ? w : h, rot);
            }
        }
    }
    printf("OK\tcopy_make_border_and_rotate\n");
}

} // namespace

int main(int argc, char** argv)
{
    bool skip_shift_ub = false;
    bool only_pixel = false;
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--skip-shift-ub") == 0)
            skip_shift_ub = true;
        else if (strcmp(argv[i], "--only-pixel") == 0)
            only_pixel = true;
    }
    printf("START\truntime_pixel_fuzz\n");
    if (!only_pixel)
        test_expression_and_net_parser(skip_shift_ub);
    test_pixel_geometry_boundaries(skip_shift_ub);
    printf("DONE\truntime_pixel_fuzz\n");
    return 0;
}
