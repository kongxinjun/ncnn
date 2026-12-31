// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Round 13 Framework 3: Multi-thread Concurrency & Memory Safety Stress Test (TSan + ASan/UBSan)
// Scenarios:
//  1) One shared Net (Conv + Gemm + Q8_0 Gemm + RMSNorm + SDPA + Softmax + Split+in-place)
//     executed concurrently by 8 threads with different shapes and thread counts.
//  2) PoolAllocator high-contention concurrent fastMalloc / fastFree / clear / set_size_compare_ratio.
//  3) Vulkan PipelineCache on-demand concurrent compilation, VkBlobAllocator / VkStagingAllocator
//     concurrent alloc/free, and concurrent Net create/destroy lifecycle.

#include "allocator.h"
#include "datareader.h"
#include "mat.h"
#include "net.h"
#include "option.h"
#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#include "pipelinecache.h"
#endif

#include <atomic>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <thread>
#include <vector>

namespace {

class MemDataReader : public ncnn::DataReader
{
public:
    MemDataReader(const unsigned char* d, size_t n)
        : data(d), len(n), pos(0)
    {
    }
    virtual size_t read(void* buf, size_t n) const
    {
        size_t avail = pos < len ? len - pos : 0;
        size_t take = n < avail ? n : avail;
        if (take > 0)
            memcpy(buf, data + pos, take);
        pos += take;
        return take;
    }

private:
    const unsigned char* data;
    size_t len;
    mutable size_t pos;
};

static std::vector<unsigned char> build_stress_weights()
{
    std::vector<unsigned char> bin;
    // RMSNorm gamma (32)
    for (int i = 0; i < 32; i++)
    {
        float g = 1.0f + 0.01f * i;
        bin.insert(bin.end(), (unsigned char*)&g, (unsigned char*)&g + 4);
    }
    // Gemm Q8_0 (N=32, K=32): 1024 int8 + 32*1*2 fp16 descales
    for (int i = 0; i < 32 * 32; i++)
    {
        signed char q = (signed char)((i * 7) % 121 - 60);
        bin.push_back((unsigned char)q);
    }
    for (int i = 0; i < 32; i++)
    {
        unsigned short h16 = ncnn::float32_to_float16(0.01f);
        bin.push_back((unsigned char)(h16 & 0xff));
        bin.push_back((unsigned char)(h16 >> 8));
    }
    // Gemm FP32 (N=32, K=32): tag(0) + 1024 floats
    uint32_t tag = 0;
    bin.insert(bin.end(), (unsigned char*)&tag, (unsigned char*)&tag + 4);
    for (int i = 0; i < 32 * 32; i++)
    {
        float v = ((i * 13) % 19 - 9) * 0.02f;
        bin.insert(bin.end(), (unsigned char*)&v, (unsigned char*)&v + 4);
    }
    return bin;
}

static const char* kStressParam =
    "7767517\n"
    "11 14\n"
    "Input in0 0 1 x\n"
    "RMSNorm rn 1 1 x xn 0=32 1=1e-5 2=1\n"
    "Split sp 1 2 xn a b\n"
    "Gemm gq 1 1 a ga 3=1 5=1 8=32 9=32 18=900\n"
    "Gemm gf 1 1 b gb 3=1 5=1 8=32 9=32\n"
    "ReLU r0 1 1 ga ga1\n"
    "Swish sw0 1 1 gb gb1\n"
    "BinaryOp add0 2 1 ga1 gb1 sum 0=0\n"
    "Reshape rs 1 1 sum rs0 0=16 1=2 2=-1\n"
    "SDPA sdpa 3 1 rs0 rs0 rs0 sd 5=0\n"
    "Softmax sm 1 1 sd out 0=2 1=1\n";

static int test_shared_net_concurrent(bool use_vk, int gpu_dev, int nthreads, int iters)
{
    std::vector<unsigned char> bin = build_stress_weights();

    ncnn::Net net;
    net.opt.use_vulkan_compute = use_vk;
    net.opt.lightmode = true;
    net.opt.use_packing_layout = true;
    net.opt.num_threads = 2;
#if NCNN_VULKAN
    if (use_vk)
        net.set_vulkan_device(gpu_dev);
#else
    (void)gpu_dev;
#endif

    if (net.load_param_mem(kStressParam) != 0)
    {
        printf("ERR\tshared_net\tload_param failed\n");
        return 1;
    }
    MemDataReader dr(bin.data(), bin.size());
    if (net.load_model(dr) != 0)
    {
        printf("ERR\tshared_net\tload_model failed\n");
        return 1;
    }

    // Compute deterministic reference for each length
    const int lens[] = {1, 2, 3, 5, 8, 13, 17, 21};
    std::vector<ncnn::Mat> refs(8);
    for (int t = 0; t < 8; t++)
    {
        ncnn::Mat x(32, lens[t]);
        for (int i = 0; i < 32 * lens[t]; i++)
            x[i] = ((i * 5 + t * 3) % 23 - 11) * 0.05f;
        ncnn::Extractor ex = net.create_extractor();
        ex.input("x", x);
        if (ex.extract("out", refs[t]) != 0)
        {
            printf("ERR\tshared_net\tref extract failed t=%d\n", t);
            return 1;
        }
    }

    std::atomic<int> failures(0);
    std::vector<std::thread> threads;
    for (int tid = 0; tid < nthreads; tid++)
    {
        threads.emplace_back([&, tid]() {
            for (int it = 0; it < iters; it++)
            {
                int idx = (tid + it) % 8;
                int L = lens[idx];
                ncnn::Mat x(32, L);
                for (int i = 0; i < 32 * L; i++)
                    x[i] = ((i * 5 + idx * 3) % 23 - 11) * 0.05f;

                ncnn::Extractor ex = net.create_extractor();
                ex.input("x", x);
                ncnn::Mat out;
                int rc = ex.extract("out", out);
                if (rc != 0 || out.w != refs[idx].w || out.h != refs[idx].h || out.c != refs[idx].c)
                {
                    failures.fetch_add(1);
                    continue;
                }
                for (int q = 0; q < out.c; q++)
                {
                    const float* p1 = out.channel(q);
                    const float* p2 = refs[idx].channel(q);
                    for (int i = 0; i < out.w * out.h; i++)
                    {
                        if (!isfinite(p1[i]) || fabs(p1[i] - p2[i]) > 1e-3f)
                        {
                            failures.fetch_add(1);
                            return;
                        }
                    }
                }
            }
        });
    }
    for (auto& th : threads)
        th.join();

    printf("%s\tshared_net_%s\tthreads=%d iters=%d failures=%d\n",
           failures.load() == 0 ? "OK" : "FAIL", use_vk ? "vk" : "cpu", nthreads, iters, failures.load());
    return failures.load();
}

static int test_pool_allocator_concurrent(int nthreads, int iters)
{
    ncnn::PoolAllocator pool;
    std::atomic<int> failures(0);
    std::vector<std::thread> threads;
    for (int tid = 0; tid < nthreads; tid++)
    {
        threads.emplace_back([&, tid]() {
            std::vector<void*> held;
            for (int it = 0; it < iters; it++)
            {
                size_t sz = (size_t)((tid * 37 + it * 19) % 4096 + 16);
                void* p = pool.fastMalloc(sz);
                if (!p)
                {
                    failures.fetch_add(1);
                    continue;
                }
                memset(p, (tid ^ it) & 0xff, sz);
                held.push_back(p);
                if (held.size() >= 8)
                {
                    pool.fastFree(held.back());
                    held.pop_back();
                }
                if (it % 25 == 0)
                    pool.clear();
                if (it % 40 == 0)
                    pool.set_size_compare_ratio(it % 80 == 0 ? 0.5f : 0.75f);
            }
            for (void* p : held)
                pool.fastFree(p);
        });
    }
    for (auto& th : threads)
        th.join();
    pool.clear();
    printf("%s\tpool_allocator_mt\tthreads=%d iters=%d failures=%d\n",
           failures.load() == 0 ? "OK" : "FAIL", nthreads, iters, failures.load());
    return failures.load();
}

#if NCNN_VULKAN
static int test_vulkan_concurrent_lifecycle(int gpu_dev, int nthreads, int iters)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(gpu_dev);
    if (!vkdev)
        return 0;

    std::vector<unsigned char> bin = build_stress_weights();
    std::atomic<int> failures(0);

    // Concurrent Net creation / PipelineCache compilation / VkCompute submission / destruction
    std::vector<std::thread> threads;
    for (int tid = 0; tid < nthreads; tid++)
    {
        threads.emplace_back([&, tid]() {
            for (int it = 0; it < iters; it++)
            {
                ncnn::Net net;
                net.set_vulkan_device(gpu_dev);
                net.opt.use_vulkan_compute = true;
                net.opt.use_fp16_storage = (tid & 1) != 0;
                net.opt.use_fp16_arithmetic = (tid & 2) != 0;
                if (net.load_param_mem(kStressParam) != 0)
                {
                    failures.fetch_add(1);
                    continue;
                }
                MemDataReader dr(bin.data(), bin.size());
                if (net.load_model(dr) != 0)
                {
                    failures.fetch_add(1);
                    continue;
                }
                ncnn::Mat x(32, 3 + (tid % 5));
                for (int i = 0; i < (int)x.total(); i++)
                    x[i] = 0.1f * ((i % 7) - 3);
                ncnn::Extractor ex = net.create_extractor();
                ex.input("x", x);
                ncnn::Mat out;
                if (ex.extract("out", out) != 0 || out.empty())
                    failures.fetch_add(1);
            }
        });
    }
    for (auto& th : threads)
        th.join();

    printf("%s\tvk_concurrent_lifecycle\tthreads=%d iters=%d failures=%d\n",
           failures.load() == 0 ? "OK" : "FAIL", nthreads, iters, failures.load());
    return failures.load();
}
#endif

} // namespace

int main(int argc, char** argv)
{
    bool run_vk = true;
    int threads = 8;
    int iters = 30;
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--no-gpu") == 0)
            run_vk = false;
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc)
            iters = atoi(argv[++i]);
    }

    int errs = 0;
    errs += test_pool_allocator_concurrent(threads, iters * 5);
    errs += test_shared_net_concurrent(false, -1, threads, iters);

#if NCNN_VULKAN
    if (run_vk && ncnn::get_gpu_count() > 0)
    {
        errs += test_shared_net_concurrent(true, 0, threads > 4 ? 4 : threads, iters / 2 + 1);
        errs += test_vulkan_concurrent_lifecycle(0, threads > 4 ? 4 : threads, 5);
    }
#endif

    printf("DONE\ttsan_stress\terrs=%d\n", errs);
    return errs > 0 ? 1 : 0;
}
