// randomized ASan fuzz of ncnn pixel helpers with exact-size heap buffers
#include "mat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned int g_s = 1;
static int rnd(int lo, int hi) { g_s = g_s * 1664525u + 1013904223u; return lo + (int)((g_s >> 8) % (unsigned)(hi - lo + 1)); }
static unsigned char* buf(size_t n) { unsigned char* p = (unsigned char*)malloc(n ? n : 1); for (size_t i = 0; i < n; i++) p[i] = (unsigned char)rnd(0, 255); return p; }

int main(int argc, char** argv)
{
    const char* which = argc > 1 ? argv[1] : "all";
    int iters = argc > 2 ? atoi(argv[2]) : 2000;
    g_s = argc > 3 ? atoi(argv[3]) : 1;
    bool all = !strcmp(which, "all");
    for (int it = 0; it < iters; it++)
    {
        if (all || !strcmp(which, "resize"))
        {
            int c = rnd(1, 4);
            int sw = rnd(1, 40), sh = rnd(1, 40), w = rnd(1, 40), h = rnd(1, 40);
            unsigned char* s = buf((size_t)sw * sh * c);
            unsigned char* d = buf((size_t)w * h * c);
            if (c == 1) ncnn::resize_bilinear_c1(s, sw, sh, d, w, h);
            if (c == 2) ncnn::resize_bilinear_c2(s, sw, sh, d, w, h);
            if (c == 3) ncnn::resize_bilinear_c3(s, sw, sh, d, w, h);
            if (c == 4) ncnn::resize_bilinear_c4(s, sw, sh, d, w, h);
            free(s); free(d);
        }
        if (all || !strcmp(which, "resizeyuv"))
        {
            int sw = rnd(1, 20) * 2, sh = rnd(1, 20) * 2, w = rnd(1, 20) * 2, h = rnd(1, 20) * 2;
            unsigned char* s = buf((size_t)sw * sh * 3 / 2);
            unsigned char* d = buf((size_t)w * h * 3 / 2);
            ncnn::resize_bilinear_yuv420sp(s, sw, sh, d, w, h);
            free(s); free(d);
        }
        if (all || !strcmp(which, "rotate"))
        {
            int c = rnd(1, 4), type = rnd(1, 8);
            int sw = rnd(1, 40), sh = rnd(1, 40);
            int w = type >= 5 ? sh : sw, h = type >= 5 ? sw : sh;
            unsigned char* s = buf((size_t)sw * sh * c);
            unsigned char* d = buf((size_t)w * h * c);
            if (c == 1) ncnn::kanna_rotate_c1(s, sw, sh, d, w, h, type);
            if (c == 2) ncnn::kanna_rotate_c2(s, sw, sh, d, w, h, type);
            if (c == 3) ncnn::kanna_rotate_c3(s, sw, sh, d, w, h, type);
            if (c == 4) ncnn::kanna_rotate_c4(s, sw, sh, d, w, h, type);
            free(s); free(d);
        }
        if (all || !strcmp(which, "rotateyuv"))
        {
            int type = rnd(1, 8);
            int sw = rnd(1, 20) * 2, sh = rnd(1, 20) * 2;
            int w = type >= 5 ? sh : sw, h = type >= 5 ? sw : sh;
            unsigned char* s = buf((size_t)sw * sh * 3 / 2);
            unsigned char* d = buf((size_t)w * h * 3 / 2);
            ncnn::kanna_rotate_yuv420sp(s, sw, sh, d, w, h, type);
            free(s); free(d);
        }
        if (all || !strcmp(which, "warp"))
        {
            int c = rnd(1, 4);
            int sw = rnd(1, 40), sh = rnd(1, 40), w = rnd(1, 40), h = rnd(1, 40);
            float tm[6];
            float angle = rnd(-180, 180), scale = rnd(1, 300) / 100.f;
            ncnn::get_rotation_matrix(angle, scale, rnd(-60, 60), rnd(-60, 60), tm);
            int type = rnd(0, 2) == 0 ? -233 : rnd(0, 1);
            unsigned char* s = buf((size_t)sw * sh * c);
            unsigned char* d = buf((size_t)w * h * c);
            if (c == 1) ncnn::warpaffine_bilinear_c1(s, sw, sh, d, w, h, tm, type, 0x80808080);
            if (c == 2) ncnn::warpaffine_bilinear_c2(s, sw, sh, d, w, h, tm, type, 0x80808080);
            if (c == 3) ncnn::warpaffine_bilinear_c3(s, sw, sh, d, w, h, tm, type, 0x80808080);
            if (c == 4) ncnn::warpaffine_bilinear_c4(s, sw, sh, d, w, h, tm, type, 0x80808080);
            free(s); free(d);
        }
        if (all || !strcmp(which, "warpyuv"))
        {
            int sw = rnd(1, 20) * 2, sh = rnd(1, 20) * 2, w = rnd(1, 20) * 2, h = rnd(1, 20) * 2;
            float tm[6];
            ncnn::get_rotation_matrix(rnd(-180, 180), rnd(1, 300) / 100.f, rnd(-40, 40), rnd(-40, 40), tm);
            unsigned char* s = buf((size_t)sw * sh * 3 / 2);
            unsigned char* d = buf((size_t)w * h * 3 / 2);
            ncnn::warpaffine_bilinear_yuv420sp(s, sw, sh, d, w, h, tm, rnd(0, 1) ? -233 : 0, 0x80808080);
            free(s); free(d);
        }
        if (all || !strcmp(which, "draw"))
        {
            int c = rnd(1, 4);
            int w = rnd(1, 40), h = rnd(1, 40);
            unsigned char* p = buf((size_t)w * h * c);
            int kind = rnd(0, 3);
            int th = rnd(0, 3) == 0 ? -1 : rnd(1, 6);
            int x0 = rnd(-60, 100), y0 = rnd(-60, 100), x1 = rnd(-60, 100), y1 = rnd(-60, 100);
            if (kind == 0)
            {
                if (c == 1) ncnn::draw_rectangle_c1(p, w, h, x0, y0, rnd(-10, 60), rnd(-10, 60), 0xff00ff, th);
                if (c == 2) ncnn::draw_rectangle_c2(p, w, h, x0, y0, rnd(-10, 60), rnd(-10, 60), 0xff00ff, th);
                if (c == 3) ncnn::draw_rectangle_c3(p, w, h, x0, y0, rnd(-10, 60), rnd(-10, 60), 0xff00ff, th);
                if (c == 4) ncnn::draw_rectangle_c4(p, w, h, x0, y0, rnd(-10, 60), rnd(-10, 60), 0xff00ff, th);
            }
            if (kind == 1)
            {
                int r = rnd(0, 60);
                if (c == 1) ncnn::draw_circle_c1(p, w, h, x0, y0, r, 0xff00ff, th);
                if (c == 2) ncnn::draw_circle_c2(p, w, h, x0, y0, r, 0xff00ff, th);
                if (c == 3) ncnn::draw_circle_c3(p, w, h, x0, y0, r, 0xff00ff, th);
                if (c == 4) ncnn::draw_circle_c4(p, w, h, x0, y0, r, 0xff00ff, th);
            }
            if (kind == 2)
            {
                int t = rnd(1, 6);
                if (c == 1) ncnn::draw_line_c1(p, w, h, x0, y0, x1, y1, 0xff00ff, t);
                if (c == 2) ncnn::draw_line_c2(p, w, h, x0, y0, x1, y1, 0xff00ff, t);
                if (c == 3) ncnn::draw_line_c3(p, w, h, x0, y0, x1, y1, 0xff00ff, t);
                if (c == 4) ncnn::draw_line_c4(p, w, h, x0, y0, x1, y1, 0xff00ff, t);
            }
            if (kind == 3)
            {
                const char* texts[] = {"hello", "a\nbc d", "", "ncnn 12.5%", "\n\n", "x"};
                const char* t = texts[rnd(0, 5)];
                int fs = rnd(1, 30);
                if (c == 1) ncnn::draw_text_c1(p, w, h, t, x0, y0, fs, 0xff00ff);
                if (c == 2) ncnn::draw_text_c2(p, w, h, t, x0, y0, fs, 0xff00ff);
                if (c == 3) ncnn::draw_text_c3(p, w, h, t, x0, y0, fs, 0xff00ff);
                if (c == 4) ncnn::draw_text_c4(p, w, h, t, x0, y0, fs, 0xff00ff);
            }
            free(p);
        }
        if (all || !strcmp(which, "drawyuv"))
        {
            int w = rnd(1, 20) * 2, h = rnd(1, 20) * 2;
            unsigned char* p = buf((size_t)w * h * 3 / 2);
            int kind = rnd(0, 3);
            int th = rnd(0, 3) == 0 ? -1 : rnd(1, 6);
            int x0 = rnd(-60, 100), y0 = rnd(-60, 100), x1 = rnd(-60, 100), y1 = rnd(-60, 100);
            if (kind == 0) ncnn::draw_rectangle_yuv420sp(p, w, h, x0, y0, rnd(-10, 60), rnd(-10, 60), 0xff00ff, th);
            if (kind == 1) ncnn::draw_circle_yuv420sp(p, w, h, x0, y0, rnd(0, 60), 0xff00ff, th);
            if (kind == 2) ncnn::draw_line_yuv420sp(p, w, h, x0, y0, x1, y1, 0xff00ff, rnd(1, 6));
            if (kind == 3) ncnn::draw_text_yuv420sp(p, w, h, "ab\ncd", x0, y0, rnd(1, 30), 0xff00ff);
            free(p);
        }
        if (all || !strcmp(which, "yuv"))
        {
            int w = rnd(1, 20) * 2, h = rnd(1, 20) * 2;
            unsigned char* s = buf((size_t)w * h * 3 / 2);
            int k = rnd(0, 2);
            unsigned char* d = buf(k == 2 ? (size_t)(w / 2) * (h / 2) * 3 : (size_t)w * h * 3);
            if (k == 0) ncnn::yuv420sp2rgb(s, w, h, d);
            if (k == 1) ncnn::yuv420sp2rgb_nv12(s, w, h, d);
            if (k == 2) ncnn::yuv420sp2rgb_half(s, w, h, d);
            free(s); free(d);
        }
        if (all || !strcmp(which, "frompixels"))
        {
            const int types[] = {ncnn::Mat::PIXEL_RGB, ncnn::Mat::PIXEL_BGR, ncnn::Mat::PIXEL_GRAY, ncnn::Mat::PIXEL_RGBA, ncnn::Mat::PIXEL_BGRA,
                                 ncnn::Mat::PIXEL_RGB2BGR, ncnn::Mat::PIXEL_RGB2GRAY, ncnn::Mat::PIXEL_RGB2RGBA, ncnn::Mat::PIXEL_GRAY2RGB, ncnn::Mat::PIXEL_GRAY2RGBA, ncnn::Mat::PIXEL_RGBA2RGB, ncnn::Mat::PIXEL_RGBA2GRAY, ncnn::Mat::PIXEL_BGRA2RGB};
            const int incs[] = {3, 3, 1, 4, 4, 3, 3, 3, 1, 1, 4, 4, 4};
            int k = rnd(0, 12);
            int w = rnd(1, 40), h = rnd(1, 40);
            int stride = w * incs[k] + rnd(0, 7);
            unsigned char* s = buf((size_t)stride * h);
            int mode = rnd(0, 3);
            if (mode == 0) { ncnn::Mat m = ncnn::Mat::from_pixels(s, types[k], w, h, stride); }
            if (mode == 1) { ncnn::Mat m = ncnn::Mat::from_pixels_resize(s, types[k], w, h, stride, rnd(1, 40), rnd(1, 40)); }
            if (mode == 2)
            {
                int rx = rnd(0, w - 1), ry = rnd(0, h - 1);
                int rw = rnd(1, w - rx), rh = rnd(1, h - ry);
                ncnn::Mat m = ncnn::Mat::from_pixels_roi(s, types[k], w, h, stride, rx, ry, rw, rh);
            }
            if (mode == 3)
            {
                int rx = rnd(0, w - 1), ry = rnd(0, h - 1);
                int rw = rnd(1, w - rx), rh = rnd(1, h - ry);
                ncnn::Mat m = ncnn::Mat::from_pixels_roi_resize(s, types[k], w, h, stride, rx, ry, rw, rh, rnd(1, 40), rnd(1, 40));
            }
            free(s);
        }
        if (all || !strcmp(which, "topixels"))
        {
            const int types[] = {ncnn::Mat::PIXEL_RGB, ncnn::Mat::PIXEL_BGR, ncnn::Mat::PIXEL_GRAY, ncnn::Mat::PIXEL_RGBA, ncnn::Mat::PIXEL_RGB2BGR, ncnn::Mat::PIXEL_RGB2RGBA, ncnn::Mat::PIXEL_BGR2RGBA, ncnn::Mat::PIXEL_GRAY2RGB, ncnn::Mat::PIXEL_GRAY2RGBA, ncnn::Mat::PIXEL_RGBA2BGRA};
            const int cin[] = {3, 3, 1, 4, 3, 3, 3, 1, 1, 4};
            const int cout[] = {3, 3, 1, 4, 3, 4, 4, 3, 4, 4};
            int k = rnd(0, 9);
            int w = rnd(1, 40), h = rnd(1, 40);
            ncnn::Mat m(w, h, cin[k]);
            for (int i = 0; i < (int)m.total(); i++) ((float*)m)[i] = rnd(0, 255);
            if (rnd(0, 1))
            {
                int stride = w * cout[k] + rnd(0, 7);
                unsigned char* d = buf((size_t)stride * h);
                m.to_pixels(d, types[k], stride);
                free(d);
            }
            else
            {
                int tw = rnd(1, 40), th = rnd(1, 40);
                int stride = tw * cout[k] + rnd(0, 7);
                unsigned char* d = buf((size_t)stride * th);
                m.to_pixels_resize(d, types[k], tw, th, stride);
                free(d);
            }
        }
    }
    printf("done %s\n", which);
    return 0;
}
