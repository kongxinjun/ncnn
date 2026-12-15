// Multi-step SDPA kv-cache on Vulkan vs naive SDPA over the concatenated keys.
#include "testutil.h"

#include "allocator.h"
#include "command.h"
#include "gpu.h"
#include "layer.h"
#include "net.h"

#include <math.h>
#include <stdio.h>
#include <string>
#include <vector>

static const char* param_str = "7767517\n"
                               "6 9\n"
                               "Input q 0 1 q\n"
                               "Input k 0 1 k\n"
                               "Input v 0 1 v\n"
                               "Input mask 0 1 mask\n"
                               "Input kv 0 2 cache_k cache_v\n"
                               "SDPA sdpa 6 3 q k v mask cache_k cache_v out out_cache_k out_cache_v 5=1 7=1\n";

static ncnn::Mat concat_h(const ncnn::Mat& a, const ncnn::Mat& b)
{
    if (a.empty()) return b.clone();
    ncnn::Mat c(a.w, a.h + b.h, a.c);
    for (int q = 0; q < a.c; q++)
    {
        memcpy(c.channel(q), a.channel(q), a.w * a.h * sizeof(float));
        memcpy((float*)c.channel(q) + a.w * a.h, b.channel(q), b.w * b.h * sizeof(float));
    }
    return c;
}

static float maxdiff(const ncnn::Mat& ref, const ncnn::Mat& got0, float& mref)
{
    ncnn::Mat got = got0;
    if (got.elempack != 1) { ncnn::Mat t; ncnn::convert_packing(got, t, 1); got = t; }
    if (got.elembits() == 16) { ncnn::Mat t; ncnn::cast_float16_to_float32(got, t); got = t; }
    if (ref.w != got.w || ref.h != got.h || ref.c != got.c) { printf("    shape mismatch ref %dx%dx%d got %dx%dx%d\n", ref.w, ref.h, ref.c, got.w, got.h, got.c); return 1e9; }
    float m = 0.f;
    mref = 0.f;
    for (int q = 0; q < ref.c; q++)
        for (int i = 0; i < ref.w * ref.h; i++)
        {
            float r = ref.channel(q)[i], g = got.channel(q)[i];
            mref = std::max(mref, fabsf(r));
            if (!isfinite(g)) return 1e9;
            m = std::max(m, fabsf(r - g));
        }
    return m;
}

// mode: 0 gpu fp32, 1 gpu fp16s, 2 gpu fp16sa ; cache_mode: 0 VkMat round trip, 1 CPU Mat round trip ; alloc: use kvcache vkallocator
static int run_case(int qdim, int vdim, int heads, int kvheads, int mode, int cache_mode, int use_kv_alloc, int hint, const std::vector<int>& steps)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    ncnn::Net net;
    net.opt.use_vulkan_compute = true;
    net.opt.use_fp16_packed = mode >= 1;
    net.opt.use_fp16_storage = mode >= 1;
    net.opt.use_fp16_arithmetic = mode == 2;
    net.opt.use_bf16_packed = false;
    net.opt.use_bf16_storage = false;
    net.load_param_mem(param_str);
    net.load_model((const unsigned char*)"");

    ncnn::Layer* naive = ncnn::create_layer_naive("SDPA");
    ncnn::ParamDict pd;
    pd.set(5, 1);
    naive->load_param(pd);
    ncnn::Option nopt;
    nopt.num_threads = 1;
    nopt.use_packing_layout = false;
    nopt.use_fp16_storage = false;
    nopt.use_fp16_packed = false;
    nopt.use_bf16_storage = false;
    naive->create_pipeline(nopt);

    ncnn::VkBlobAllocator kv_alloc(vkdev);
    ncnn::Mat allK, allV;
    std::vector<ncnn::VkMat> vcache(2);
    std::vector<ncnn::Mat> ccache(2);
    float worst = 0.f, worst_cache = 0.f;
    int worst_step = -1;
    int past = 0;
    for (size_t s = 0; s < steps.size(); s++)
    {
        const int cur = steps[s];
        ncnn::Mat q = RandomMat(qdim, cur, heads);
        ncnn::Mat k = RandomMat(qdim, cur, kvheads);
        ncnn::Mat v = RandomMat(vdim, cur, kvheads);
        ncnn::Mat mask(past + cur, cur);
        for (int i = 0; i < cur; i++)
            for (int j = 0; j < past + cur; j++) mask.row(i)[j] = j > past + i ? -10000.f : RandomFloat(-0.5f, 0.5f);
        if (mode >= 1)
        {
            // round inputs to fp16 so the reference sees the same values
            ncnn::Mat t;
            ncnn::cast_float32_to_float16(q, t); ncnn::cast_float16_to_float32(t, q);
            ncnn::cast_float32_to_float16(k, t); ncnn::cast_float16_to_float32(t, k);
            ncnn::cast_float32_to_float16(v, t); ncnn::cast_float16_to_float32(t, v);
        }
        allK = concat_h(allK, k);
        allV = concat_h(allV, v);

        // reference
        std::vector<ncnn::Mat> rin(4), rout(1);
        rin[0] = q; rin[1] = allK; rin[2] = allV; rin[3] = mask;
        naive->forward(rin, rout, nopt);

        // gpu
        ncnn::Extractor ex = net.create_extractor();
        if (use_kv_alloc) ex.set_kvcache_vkallocator(&kv_alloc);
        ex.set_kvcache_max_seqlen_hint(hint);
        ex.input("q", q);
        ex.input("k", k);
        ex.input("v", v);
        ex.input("mask", mask);
        if (s > 0)
        {
            if (cache_mode == 0) { ex.input("cache_k", vcache[0]); ex.input("cache_v", vcache[1]); vcache[0].release(); vcache[1].release(); }
            else { ex.input("cache_k", ccache[0]); ex.input("cache_v", ccache[1]); }
        }
        ncnn::Mat out;
        int ret = ex.extract("out", out);
        if (ret != 0) { printf("    step %d extract out ret=%d\n", (int)s, ret); return -1; }
        ncnn::Mat ck, cv;
        if (cache_mode == 0)
        {
            ncnn::VkCompute cmd(vkdev);
            int r1 = ex.extract("out_cache_k", vcache[0], cmd);
            int r2 = ex.extract("out_cache_v", vcache[1], cmd);
            cmd.submit_and_wait();
            if (r1 || r2 || vcache[0].empty() || vcache[1].empty()) { printf("    step %d extract cache VkMat ret=%d %d empty=%d %d\n", (int)s, r1, r2, vcache[0].empty(), vcache[1].empty()); return -1; }
            ncnn::VkCompute cmd2(vkdev);
            ncnn::Option o = net.opt;
            o.blob_allocator = 0;
            ncnn::VkAllocator* sa = vkdev->acquire_staging_allocator();
            o.staging_vkallocator = sa;
            ncnn::VkAllocator* ba = vkdev->acquire_blob_allocator();
            o.blob_vkallocator = ba;
            cmd2.record_download(vcache[0], ck, o);
            cmd2.record_download(vcache[1], cv, o);
            cmd2.submit_and_wait();
            if (getenv("KV_CLONE") && s >= 1)
            {
                ncnn::VkCompute c3(vkdev);
                ncnn::Option o3 = o;
                o3.blob_vkallocator = ba;
                o3.staging_vkallocator = vkdev->acquire_staging_allocator();
                ncnn::Mat host_clone;
                ncnn::VkMat vk_clone;
                c3.record_clone(vcache[0], host_clone, o3);
                c3.record_clone(vcache[0], vk_clone, o3);
                c3.submit_and_wait();
                ncnn::VkCompute c4(vkdev);
                ncnn::Mat vk_clone_host;
                c4.record_download(vk_clone, vk_clone_host, o3);
                c4.submit_and_wait();
                vkdev->reclaim_staging_allocator(o3.staging_vkallocator);
                float m1, m2;
                float e1 = maxdiff(allK, host_clone, m1) / std::max(m1, 1e-6f);
                float e2 = maxdiff(allK, vk_clone_host, m2) / std::max(m2, 1e-6f);
                fprintf(stderr, "  clone step %d mode=%d: record_clone VkMat->Mat err=%.3g  VkMat->VkMat err=%.3g (src cstep=%zu, clone cstep=%zu)\n", (int)s, mode, e1, e2, vcache[0].cstep, vk_clone.cstep);
            }
            if (getenv("KV_DEBUG") && s >= 1)
                fprintf(stderr, "  dbg step %d src w=%d h=%d c=%d elempack=%d cstep=%zu alloc_is_kv=%d blob_alloc=%d | dst w=%d h=%d c=%d elempack=%d cstep=%zu\n", (int)s, vcache[0].w, vcache[0].h, vcache[0].c, vcache[0].elempack, vcache[0].cstep, vcache[0].allocator == &kv_alloc, vcache[0].allocator == ba, ck.w, ck.h, ck.c, ck.elempack, ck.cstep);
            vkdev->reclaim_staging_allocator(sa);
            vkdev->reclaim_blob_allocator(ba);
        }
        else
        {
            ex.extract("out_cache_k", ccache[0]);
            ex.extract("out_cache_v", ccache[1]);
            ck = ccache[0];
            cv = ccache[1];
        }
        float mref, mrk, mrv;
        float e = maxdiff(rout[0], out, mref) / std::max(mref, 1e-6f);
        float ek = maxdiff(allK, ck, mrk) / std::max(mrk, 1e-6f);
        float ev = maxdiff(allV, cv, mrv) / std::max(mrv, 1e-6f);
        if (e > worst) { worst = e; worst_step = (int)s; }
        worst_cache = std::max(worst_cache, std::max(ek, ev));
        past += cur;
    }
    naive->destroy_pipeline(nopt);
    delete naive;
    const float thr = mode == 0 ? 1e-3f : 3e-2f;
    printf("%s qdim=%d vdim=%d heads=%d kv=%d mode=%d cache=%s alloc=%d hint=%d  out_err=%.3g(step %d) cache_err=%.3g\n",
           (worst > thr || worst_cache > thr) ? "FAIL" : "ok  ", qdim, vdim, heads, kvheads, mode, cache_mode ? "Mat" : "VkMat", use_kv_alloc, hint, worst, worst_step, worst_cache);
    return 0;
}

int main()
{
    if (getenv("KV_ONLY"))
    {
        SRAND(7767517);
        std::vector<int> st2;
        st2.push_back(13); st2.push_back(1); st2.push_back(1);
        run_case(64, 64, 14, 2, 0, 0, 1, 0, st2);
        run_case(64, 64, 32, 8, 0, 0, 1, 0, st2);
        run_case(64, 64, 14, 2, 1, 0, 1, 0, st2);
        run_case(64, 64, 32, 8, 1, 0, 1, 0, st2);
        ncnn::destroy_gpu_instance();
        return 0;
    }
    SRAND(7767517);
    std::vector<int> steps;
    const int st[] = {13, 1, 1, 1, 1, 5, 17, 1, 40, 1};
    for (int i = 0; i < 10; i++) steps.push_back(st[i]);
    const int shapes[][4] = {{128, 128, 16, 8}, {64, 64, 32, 8}, {64, 64, 14, 2}, {192, 128, 16, 16}, {64, 64, 32, 4}, {48, 40, 6, 3}, {32, 32, 5, 5}};
    for (int s = 0; s < 7; s++)
        for (int mode = 0; mode < 3; mode++)
            for (int cache_mode = 0; cache_mode < 2; cache_mode++)
                for (int alloc = 0; alloc < 2; alloc++)
                {
                    int hints[] = {0, 32};
                    for (int h = 0; h < (alloc ? 2 : 1); h++)
                        run_case(shapes[s][0], shapes[s][1], shapes[s][2], shapes[s][3], mode, cache_mode, alloc, hints[h], steps);
                }
    ncnn::destroy_gpu_instance();
    return 0;
}
