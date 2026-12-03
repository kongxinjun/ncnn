// How does a GPU's fp16 cooperative matrix accumulate?
//   cmround [devices=0,1]
// For every device: list the fp16-input coopmat shapes the driver offers and which accumulator
// ncnn picks with fp16 arithmetic on (get_optimal_cooperative_matrix_mnk). Then run one subgroup
// tile C += A*B over KT (several MMAs of depth K) with fp16 and fp32 accumulators, and compare the
// fp16-accumulator result bit by bit with host emulations of candidate rounding schemes:
//   once  : exact sum inside one MMA, one RNE rounding to fp16 per MMA
//   fma   : sequential c = rne(c + a*b) over k
//   mul   : sequential c = rne(c + rne(a*b)) (no fused multiply-add)
//   rtz   : sequential c = rtz(c + a*b)
//   dot2  : c = rne(c + a0*b0 + a1*b1) per pair of k
//   fmarev: like fma but k in reverse order
// Datasets: uniform [-1,1]; "cancel" = pairs of large nearly equal activations times (w, -w),
// which leaves a small result after large partial sums (what the bad real layers look like).
#define _CRT_SECURE_NO_WARNINGS
#include "command.h"
#include "gpu.h"
#include "mat.h"
#include "pipeline.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

static uint32_t g_seed = 1;
static double frand() // [0, 1)
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return (g_seed >> 8) / 16777216.0;
}

static float to_fp16_value(double x)
{
    return ncnn::float16_to_float32(ncnn::float32_to_float16((float)x));
}

// round to the fp16 grid, ties to even (rtz = 0) or toward zero (rtz = 1)
static double round_h(double x, int rtz)
{
    if (x == 0 || !isfinite(x)) return x;
    const double ax = fabs(x);
    int e;
    frexp(ax, &e); // ax = m * 2^e, m in [0.5, 1)
    int ulp_exp = e - 11;
    if (ulp_exp < -24) ulp_exp = -24;
    const double q = ldexp(ax, -ulp_exp);
    double r = rtz ? floor(q) : nearbyint(q);
    double v = ldexp(r, ulp_exp);
    if (v > 65504) v = rtz ? 65504 : INFINITY;
    return copysign(v, x);
}

enum
{
    EMU_ONCE,
    EMU_FMA,
    EMU_MUL,
    EMU_RTZ,
    EMU_DOT2,
    EMU_FMAREV,
    EMU_COUNT
};
static const char* emu_names[EMU_COUNT] = {"once", "fma", "mul", "rtz", "dot2", "fmarev"};

static double emulate(int emu, const std::vector<float>& A, const std::vector<float>& B, int N, int KT, int K, int i, int j)
{
    double c = 0;
    for (int k0 = 0; k0 < KT; k0 += K)
    {
        if (emu == EMU_ONCE)
        {
            double s = c;
            for (int k = k0; k < k0 + K; k++) s += (double)A[i * KT + k] * B[k * N + j];
            c = round_h(s, 0);
        }
        else if (emu == EMU_DOT2)
        {
            for (int k = k0; k < k0 + K; k += 2)
                c = round_h(c + (double)A[i * KT + k] * B[k * N + j] + (double)A[i * KT + k + 1] * B[(k + 1) * N + j], 0);
        }
        else
        {
            for (int kk = 0; kk < K; kk++)
            {
                const int k = emu == EMU_FMAREV ? k0 + K - 1 - kk : k0 + kk;
                const double p = (double)A[i * KT + k] * B[k * N + j];
                if (emu == EMU_MUL)
                    c = round_h(c + round_h(p, 0), 0);
                else
                    c = round_h(c + p, emu == EMU_RTZ);
            }
        }
    }
    return c;
}

static int run_tile(ncnn::VulkanDevice* vkdev, int M, int N, int K, int sgs, int KT, bool acc16,
                    const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& D)
{
    const char* acc = acc16 ? "float16_t" : "float";
    char src[4096];
    snprintf(src, sizeof(src),
             "#version 450\n"
             "#extension GL_KHR_memory_scope_semantics : require\n"
             "#extension GL_EXT_shader_16bit_storage : require\n"
             "#extension GL_EXT_shader_explicit_arithmetic_types : require\n"
             "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n"
             "#extension GL_KHR_cooperative_matrix : require\n"
             "layout(binding = 0) readonly buffer A_blob { float16_t A[]; };\n"
             "layout(binding = 1) readonly buffer B_blob { float16_t B[]; };\n"
             "layout(binding = 2) writeonly buffer D_blob { %s D[]; };\n"
             "void main()\n"
             "{\n"
             "    coopmat<%s, gl_ScopeSubgroup, %d, %d, gl_MatrixUseAccumulator> c = coopmat<%s, gl_ScopeSubgroup, %d, %d, gl_MatrixUseAccumulator>(0.f);\n"
             "    for (uint k = 0; k < %d; k += %d)\n"
             "    {\n"
             "        coopmat<float16_t, gl_ScopeSubgroup, %d, %d, gl_MatrixUseA> a;\n"
             "        coopmat<float16_t, gl_ScopeSubgroup, %d, %d, gl_MatrixUseB> b;\n"
             "        coopMatLoad(a, A, k, %d, gl_CooperativeMatrixLayoutRowMajor);\n"
             "        coopMatLoad(b, B, k * %d, %d, gl_CooperativeMatrixLayoutRowMajor);\n"
             "        c = coopMatMulAdd(a, b, c);\n"
             "    }\n"
             "    coopMatStore(c, D, 0, %d, gl_CooperativeMatrixLayoutRowMajor);\n"
             "}\n",
             acc, acc, M, N, acc, M, N, KT, K, M, K, K, N, KT, N, N, N);

    ncnn::Option opt;
    opt.vulkan_device_index = vkdev->info.device_index();
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(src, opt, spirv) != 0)
        return -1;

    ncnn::Pipeline pipeline(vkdev);
    pipeline.set_subgroup_size(sgs);
    pipeline.set_local_size_xyz(sgs, 1, 1);
    std::vector<ncnn::vk_specialization_type> specializations;
    if (pipeline.create(spirv.data(), spirv.size() * 4, specializations) != 0)
        return -2;

    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();
    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    {
        ncnn::Mat a(M * KT, (size_t)2u);
        ncnn::Mat b(KT * N, (size_t)2u);
        for (int i = 0; i < M * KT; i++) ((unsigned short*)a.data)[i] = ncnn::float32_to_float16(A[i]);
        for (int i = 0; i < KT * N; i++) ((unsigned short*)b.data)[i] = ncnn::float32_to_float16(B[i]);

        ncnn::VkMat a_gpu, b_gpu, d_gpu;
        d_gpu.create(M * N, acc16 ? (size_t)2u : (size_t)4u, blob_vkallocator);

        ncnn::VkCompute cmd(vkdev);
        cmd.record_clone(a, a_gpu, opt);
        cmd.record_clone(b, b_gpu, opt);

        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = a_gpu;
        bindings[1] = b_gpu;
        bindings[2] = d_gpu;
        std::vector<ncnn::vk_constant_type> constants;
        ncnn::VkMat dispatcher;
        dispatcher.w = sgs;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(&pipeline, bindings, constants, dispatcher);

        ncnn::Mat d;
        cmd.record_clone(d_gpu, d, opt);
        if (cmd.submit_and_wait() != 0)
            return -3;

        D.resize(M * N);
        for (int i = 0; i < M * N; i++)
            D[i] = acc16 ? ncnn::float16_to_float32(((const unsigned short*)d.data)[i]) : ((const float*)d.data)[i];
    }

    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);
    return 0;
}

static void make_dataset(int kind, int M, int N, int KT, std::vector<float>& A, std::vector<float>& B)
{
    A.resize(M * KT);
    B.resize(KT * N);
    if (kind == 0)
    {
        for (int i = 0; i < M * KT; i++) A[i] = to_fp16_value(frand() * 2 - 1);
        for (int i = 0; i < KT * N; i++) B[i] = to_fp16_value(frand() * 2 - 1);
        return;
    }
    // cancel: A[i][2p] = big, A[i][2p+1] = big + small; B[2p][j] = w, B[2p+1][j] = -w
    for (int i = 0; i < M; i++)
    {
        for (int p = 0; p < KT / 2; p++)
        {
            const double big = 100 + frand() * 700;
            A[i * KT + 2 * p] = to_fp16_value(big);
            A[i * KT + 2 * p + 1] = to_fp16_value(big + (frand() * 4 - 2));
        }
    }
    for (int p = 0; p < KT / 2; p++)
    {
        for (int j = 0; j < N; j++)
        {
            const float w = to_fp16_value((frand() * 2 - 1) * 0.1);
            B[(2 * p) * N + j] = w;
            B[(2 * p + 1) * N + j] = -w;
        }
    }
}

static const char* type_name(VkComponentTypeKHR t)
{
    switch (t)
    {
    case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
    case VK_COMPONENT_TYPE_SINT8_KHR: return "s8";
    case VK_COMPONENT_TYPE_SINT32_KHR: return "s32";
    default: return "other";
    }
}

static int probe_device(int device)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(device);
    const ncnn::GpuInfo& info = vkdev->info;
    printf("GPU\t%d\t%s\tid=%04x:%04x\tdriver=%s %s\tsubgroup=%u\n", device, info.device_name(), info.vendor_id(), info.device_id(),
           info.queryDriverProperties().driverName, info.queryDriverProperties().driverInfo, info.querySubgroupProperties().subgroupSize);

    const std::vector<VkCooperativeMatrixPropertiesKHR>& props = info.queryCooperativeMatrixSubProperties();
    for (size_t i = 0; i < props.size(); i++)
    {
        const VkCooperativeMatrixPropertiesKHR& p = props[i];
        if (p.AType != VK_COMPONENT_TYPE_FLOAT16_KHR) continue;
        printf("GPU\t%d\tcoopmat %ux%ux%u %sx%s+%s->%s scope=%d\n", device, p.MSize, p.NSize, p.KSize, type_name(p.AType), type_name(p.BType),
               type_name(p.CType), type_name(p.ResultType), (int)p.scope);
    }
    const std::vector<VkCooperativeMatrixProperties2EXT>& props2 = info.queryCooperativeMatrixSubProperties2EXT();
    for (size_t i = 0; i < props2.size(); i++)
    {
        const VkCooperativeMatrixProperties2EXT& p = props2[i];
        if (p.AType != VK_COMPONENT_TYPE_FLOAT16_KHR) continue;
        printf("GPU\t%d\tcoopmat2 granularity %ux%ux%u %s+%s->%s\n", device, p.MGranularity, p.NGranularity, p.KGranularity, type_name(p.AType),
               type_name(p.CType), type_name(p.ResultType));
    }

    int ret = 0;
    for (int acc16 = 1; acc16 >= 0; acc16--)
    {
        int M, N, K, sgs;
        VkComponentTypeKHR got;
        info.get_optimal_cooperative_matrix_mnk(1024, 64, 64, VK_COMPONENT_TYPE_FLOAT16_KHR, acc16 ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR,
                                                VK_SCOPE_SUBGROUP_KHR, M, N, K, sgs, got);
        printf("GPU\t%d\tncnn asks acc=%s -> gets %dx%dx%d acc=%s subgroup=%d\n", device, acc16 ? "f16" : "f32", M, N, K, type_name(got), sgs);
        if (M == 0)
        {
            printf("ok\t%d acc%s\tno coopmat\n", device, acc16 ? "16" : "32");
            continue;
        }
        if (acc16 && got != VK_COMPONENT_TYPE_FLOAT16_KHR)
        {
            printf("SUMMARY\t%d\tno fp16 accumulator; ncnn falls back to fp32 accumulation\n", device);
            continue;
        }

        // directed cases on row 0 / column 0, all other entries 0
        for (int dcase = 0; dcase < 2; dcase++)
        {
            const int KT = K;
            std::vector<float> A(M * KT, 0.f), B(KT * N, 0.f), D;
            const float small = dcase == 0 ? ldexpf(1.f, -11) : 0.75f * ldexpf(1.f, -10);
            A[0] = 1.f;
            for (int k = 1; k < K; k++) A[k] = small;
            for (int k = 0; k < K; k++) B[k * N] = 1.f;
            if (run_tile(vkdev, M, N, K, sgs, KT, acc16, A, B, D) != 0)
            {
                printf("FAIL\t%d acc%s directed\trun failed\n", device, acc16 ? "16" : "32");
                ret = 1;
                continue;
            }
            printf("SUMMARY\t%d\tacc%s directed %s: gpu=%.9g  once=%.9g fma=%.9g rtz=%.9g exact=%.9g\n", device, acc16 ? "16" : "32",
                   dcase == 0 ? "1+(K-1)*2^-11" : "1+(K-1)*0.75*2^-10", D[0],
                   emulate(EMU_ONCE, A, B, N, KT, K, 0, 0), emulate(EMU_FMA, A, B, N, KT, K, 0, 0), emulate(EMU_RTZ, A, B, N, KT, K, 0, 0),
                   1.0 + (K - 1) * (double)small);
        }

        for (int kind = 0; kind < 2; kind++)
        {
            const int KT = K * 36; // 576 for K=16, like a 3x3 conv over 64 channels
            std::vector<float> A, B, D;
            g_seed = 7767517 + kind;
            make_dataset(kind, M, N, KT, A, B);
            if (run_tile(vkdev, M, N, K, sgs, KT, acc16, A, B, D) != 0)
            {
                printf("FAIL\t%d acc%s %s\trun failed\n", device, acc16 ? "16" : "32", kind ? "cancel" : "uniform");
                ret = 1;
                continue;
            }

            double maxref = 0, err_gpu = 0, err_emu[EMU_COUNT] = {0};
            int match[EMU_COUNT] = {0};
            for (int i = 0; i < M; i++)
            {
                for (int j = 0; j < N; j++)
                {
                    double exact = 0;
                    for (int k = 0; k < KT; k++) exact += (double)A[i * KT + k] * B[k * N + j];
                    maxref = fmax(maxref, fabs(exact));
                    const double g = D[i * N + j];
                    err_gpu = fmax(err_gpu, fabs(g - exact));
                    for (int e = 0; e < EMU_COUNT; e++)
                    {
                        const double v = emulate(e, A, B, N, KT, K, i, j);
                        err_emu[e] = fmax(err_emu[e], fabs(v - exact));
                        if ((float)v == (float)g) match[e]++;
                    }
                }
            }
            std::string line;
            char buf[128];
            for (int e = 0; e < EMU_COUNT; e++)
            {
                snprintf(buf, sizeof(buf), " %s=%d%%/%.3g", emu_names[e], match[e] * 100 / (M * N), err_emu[e] / maxref);
                line += buf;
            }
            printf("SUMMARY\t%d\tacc%s %-7s KT=%d gpu err=%.3g | bit-match%%/err:%s\n", device, acc16 ? "16" : "32", kind ? "cancel" : "uniform", KT,
                   err_gpu / maxref, line.c_str());
            printf("ok\t%d acc%s %s\terr=%.3g\n", device, acc16 ? "16" : "32", kind ? "cancel" : "uniform", err_gpu / maxref);
        }
    }
    return ret;
}

int main(int argc, char** argv)
{
    const int gpu_count = ncnn::get_gpu_count();
    std::vector<int> devices;
    if (argc > 1)
    {
        for (const char* p = argv[1]; *p; p = strchr(p, ',') ? strchr(p, ',') + 1 : p + strlen(p))
            devices.push_back(atoi(p));
    }
    else
    {
        for (int i = 0; i < gpu_count; i++) devices.push_back(i);
    }

    int ret = 0;
    for (size_t i = 0; i < devices.size(); i++)
    {
        if (devices[i] >= gpu_count)
        {
            printf("FAIL\tdevice %d\tonly %d gpus\n", devices[i], gpu_count);
            ret = 1;
            continue;
        }
        ret |= probe_device(devices[i]);
    }

    ncnn::destroy_gpu_instance();
    return ret;
}
