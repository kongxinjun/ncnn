// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// vklife: Vulkan lifecycle, memory and synchronization stress for whole models (Round 11).
// Targets the weight / blob allocator rework (#7390 exclusive weight buffers, #7391 command
// helpers, #7381 / #7375 device-only memory, #7351, #7303, #7167 tiered weight storage).
//
// Every scenario compares every output bit for bit with the first forward of the same model and
// options, and prints process RSS and Vulkan heap usage (VK_EXT_memory_budget) so monotonic
// growth over many iterations shows up as a leak.
//
// usage: vklife [options] model.param[:model.bin] ...
//   (no .bin: weights come from a seeded random reader, enough for a structural / determinism test)
//   --scenario reload,multi,threads,chain,xstorage   (default all but xstorage)
//   --iters N          reload / multi iterations (default 200)
//   --threads N        threads for the threads scenario (default 4), --per-thread M (default 20)
//   --storage dev,host,disk,tier   weight storage modes (default dev,host,disk,tier)
//   --cfg g32,g16sa    options per mode: g32 fp32, g16s fp16 storage, g16sa fp16 arith, gbf16,
//                      suffix -light0 (lightmode off), -cm0 (no coopmat), -p0 (no packing)
//   --gpu-device nvidia|any|N
//   --poison <pattern> blob/workspace/staging allocators from common/poison.h for every forward
//   --report N         print memory every N iterations (default 50)
// output lines: MEM, OK/FAIL <scenario> <model> <storage> <cfg> ..., DONE fail=N

#include "hunt.h"
#include "poison.h"

#include "command.h"
#include "datareader.h"
#include "gpu.h"
#include "net.h"
#include "layer/input.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#else
#include <unistd.h>
#endif

#include <thread>

static double rss_mb()
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return pmc.WorkingSetSize / 1048576.0;
    return -1;
#elif defined(__APPLE__)
    mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) return info.resident_size / 1048576.0;
    return -1;
#else
    FILE* fp = fopen("/proc/self/statm", "r");
    long pages = 0, res = 0;
    if (fp)
    {
        if (fscanf(fp, "%ld %ld", &pages, &res) != 2) res = 0;
        fclose(fp);
    }
    return res * (double)sysconf(_SC_PAGESIZE) / 1048576.0;
#endif
}

// device-local heap usage in MB from VK_EXT_memory_budget, -1 when unavailable
static double vk_usage_mb(const ncnn::VulkanDevice* vkdev)
{
    const ncnn::GpuInfo& info = vkdev->info;
    if (!info.support_VK_EXT_memory_budget()) return -1;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget;
    memset(&budget, 0, sizeof(budget));
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2KHR props;
    memset(&props, 0, sizeof(props));
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2_KHR;
    props.pNext = &budget;
    ncnn::vkGetPhysicalDeviceMemoryProperties2KHR(info.physicalDevice(), &props);
    double used = 0;
    for (uint32_t i = 0; i < props.memoryProperties.memoryHeapCount; i++)
        if (props.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) used += budget.heapUsage[i];
    return used / 1048576.0;
}

// random weights for a param without a bin: 4-byte reads are the ModelBin type tag (0 = raw
// fp32) or one float, everything else is uniform in [-a, a]
class RandomReader : public ncnn::DataReader
{
public:
    RandomReader(unsigned int seed)
        : s(seed * 2654435761u + 1)
    {
    }
    virtual size_t read(void* buf, size_t size) const
    {
        if (size == 4)
        {
            memset(buf, 0, 4);
            return 4;
        }
        float* p = (float*)buf;
        for (size_t i = 0; i < size / 4; i++)
        {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            p[i] = ((s >> 8) / 16777216.f - 0.5f) * 0.1f;
        }
        return size;
    }
    mutable unsigned int s;
};

struct Model
{
    std::string param, bin;
    std::vector<std::string> in_names, out_names;
    std::vector<ncnn::Mat> inputs;
};

struct Cfg
{
    std::string name;
    std::string storage;
};

static int g_device = -1;
static const std::vector<std::string>* g_names = 0; // output names for diff messages (single model runs)
static int g_poison = 0;

static void setup_net(ncnn::Net& net, const std::string& storage, const std::string& cfg)
{
    net.opt.use_vulkan_compute = true;
    net.set_vulkan_device(g_device);
    net.opt.num_threads = 1;
    std::vector<std::string> t = hunt::split(cfg, '-');
    const std::string& base = t[0];
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = net.opt.use_bf16_storage = false;
    if (base == "g16s" || base == "g16sa") net.opt.use_fp16_packed = net.opt.use_fp16_storage = true;
    if (base == "g16sa") net.opt.use_fp16_arithmetic = true;
    if (base == "gbf16") net.opt.use_bf16_packed = net.opt.use_bf16_storage = true;
    for (size_t i = 1; i < t.size(); i++)
    {
        if (t[i] == "light0") net.opt.lightmode = false;
        if (t[i] == "cm0") net.opt.use_cooperative_matrix = false;
        if (t[i] == "p0") net.opt.use_packing_layout = false;
        if (t[i] == "sg0") net.opt.use_subgroup_ops = false;
    }
    if (storage == "host") net.opt.use_weights_in_host_memory = true;
    if (storage == "disk") net.opt.use_weights_in_disk = true;
    if (storage == "tier")
    {
        // a small device tier and a small host tier, the rest in the file
        net.opt.use_weights_in_disk = true;
        net.opt.weight_device_memory_limit = 1024 * 1024;
        net.opt.weight_host_memory_limit = 2 * 1024 * 1024;
    }
}

static int load_net(ncnn::Net& net, const Model& m, unsigned int seed)
{
    if (net.load_param(m.param.c_str()) != 0) return -1;
    if (m.bin.empty())
    {
        RandomReader rr(seed);
        if (net.load_model(rr) != 0) return -1;
    }
    else if (net.load_model(m.bin.c_str()) != 0)
        return -1;
    return 0;
}

struct PoisonScope
{
    hunt::PoisonVkAllocator* blob;
    hunt::PoisonVkAllocator* staging;
    PoisonScope(ncnn::Extractor& ex, const ncnn::VulkanDevice* vkdev)
        : blob(0), staging(0)
    {
        if (!g_poison) return;
        blob = new hunt::PoisonVkAllocator(vkdev, false);
        staging = new hunt::PoisonVkAllocator(vkdev, true);
        ex.set_blob_vkallocator(blob);
        ex.set_workspace_vkallocator(blob);
        ex.set_staging_vkallocator(staging);
    }
    ~PoisonScope()
    {
        delete blob;
        delete staging;
    }
};

static int run_once(const ncnn::Net& net, const Model& m, std::vector<ncnn::Mat>& outs)
{
    outs.clear();
    std::vector<ncnn::Mat> res(m.out_names.size());
    {
        ncnn::Extractor ex = net.create_extractor();
        PoisonScope ps(ex, net.vulkan_device());
        for (size_t i = 0; i < m.in_names.size(); i++)
            if (ex.input(m.in_names[i].c_str(), m.inputs[i]) != 0) return -1;
        for (size_t i = 0; i < m.out_names.size(); i++)
        {
            int r = ex.extract(m.out_names[i].c_str(), res[i]);
            if (r != 0) return r;
            res[i] = res[i].clone();
        }
    }
    outs = res;
    return 0;
}

// bit difference count and a float summary
static long diff_bits(const std::vector<ncnn::Mat>& a, const std::vector<ncnn::Mat>& b, std::string& msg)
{
    if (a.size() != b.size())
    {
        msg = "output count";
        return -1;
    }
    long nd = 0;
    double maxabs = 0;
    int first_out = -1;
    long first_word = -1;
    float first_a = 0, first_b = 0;
    std::string per;
    for (size_t i = 0; i < a.size(); i++)
    {
        const long nd_before = nd;
        const ncnn::Mat& x = a[i];
        const ncnn::Mat& y = b[i];
        struct PerOut
        {
            std::string& s;
            const long& now;
            long before;
            size_t i;
            ~PerOut()
            {
                if (now != before && g_names && i < g_names->size()) s += " " + (*g_names)[i] + ":" + std::to_string(now - before);
            }
        } per_out = {per, nd, nd_before, i};
        if (x.dims != y.dims || x.w != y.w || x.h != y.h || x.d != y.d || x.c != y.c || x.elemsize != y.elemsize || x.elempack != y.elempack)
        {
            msg = "shape " + hunt::mat_shape_str(x) + " vs " + hunt::mat_shape_str(y);
            return -1;
        }
        for (int q = 0; q < x.c; q++)
        {
            const unsigned char* px = (const unsigned char*)x.channel(q).data;
            const unsigned char* py = (const unsigned char*)y.channel(q).data;
            const size_t n = (size_t)x.w * x.h * x.d * x.elemsize;
            if (memcmp(px, py, n) == 0) continue;
            for (size_t k = 0; k + 4 <= n; k += 4)
            {
                if (memcmp(px + k, py + k, 4) == 0) continue;
                if (first_out < 0)
                {
                    first_out = (int)i;
                    first_word = (long)(q * x.cstep * x.elemsize + k) / 4;
                    first_a = *(const float*)(px + k);
                    first_b = *(const float*)(py + k);
                }
                nd++;
                if (x.elemsize / x.elempack == 4) maxabs = std::max(maxabs, (double)fabs(*(const float*)(px + k) - *(const float*)(py + k)));
            }
        }
    }
    char buf[256];
    char buf2[200] = "";
    if (first_out >= 0) snprintf(buf2, sizeof(buf2), " out=%d word=%ld %.9g/%.9g", first_out, first_word, first_a, first_b);
    if (first_out >= 0 && g_names && first_out < (int)g_names->size()) snprintf(buf2 + strlen(buf2), sizeof(buf2) - strlen(buf2), " blob=%s", (*g_names)[first_out].c_str());
    snprintf(buf, sizeof(buf), "words=%ld maxabs=%.3g%s", nd, maxabs, buf2);
    msg = buf + (per.empty() ? std::string() : " per" + per);
    return nd;
}

static long count_nonfinite(const std::vector<ncnn::Mat>& a)
{
    long n = 0;
    for (size_t i = 0; i < a.size(); i++)
    {
        const ncnn::Mat& x = a[i];
        if (x.elemsize / x.elempack != 4) continue;
        for (int q = 0; q < x.c; q++)
        {
            const float* p = x.channel(q);
            for (int k = 0; k < x.w * x.h * x.d * x.elempack; k++)
                if (!(fabs(p[k]) <= 3.4e38f)) n++;
        }
    }
    return n;
}

static int g_fail = 0;

static void report(const char* tag, const char* scen, const Model& m, const std::string& storage, const std::string& cfg, const std::string& msg)
{
    printf("%s\t%s\t%s\t%s\t%s\t%s\n", tag, scen, m.param.c_str(), storage.c_str(), cfg.c_str(), msg.c_str());
    fflush(stdout);
    if (strcmp(tag, "FAIL") == 0) g_fail++;
}

static void mem_line(const char* scen, int iter)
{
    printf("MEM\t%s\titer=%d\trss_mb=%.1f\tvk_mb=%.1f\n", scen, iter, rss_mb(), vk_usage_mb(ncnn::get_gpu_device(g_device)));
    fflush(stdout);
}

static bool golden(const Model& m, const std::string& storage, const std::string& cfg, std::vector<ncnn::Mat>& ref)
{
    ncnn::Net net;
    setup_net(net, storage, cfg);
    if (load_net(net, m, 1) != 0)
    {
        report("ERR", "golden", m, storage, cfg, "load failed");
        return false;
    }
    if (run_once(net, m, ref) != 0)
    {
        report("ERR", "golden", m, storage, cfg, "forward failed");
        return false;
    }
    char buf[64];
    snprintf(buf, sizeof(buf), "nonfinite=%ld", count_nonfinite(ref));
    report("INFO", "golden", m, storage, cfg, buf);
    return true;
}

// load, forward, destroy, again and again
static void scen_reload(const Model& m, const std::string& storage, const std::string& cfg, int iters, int every)
{
    std::vector<ncnn::Mat> ref;
    if (!golden(m, storage, cfg, ref)) return;
    mem_line("reload-start", 0);
    long bad = 0;
    std::string first;
    for (int it = 0; it < iters; it++)
    {
        ncnn::Net net;
        setup_net(net, storage, cfg);
        std::vector<ncnn::Mat> out;
        if (load_net(net, m, 1) != 0 || run_once(net, m, out) != 0)
        {
            report("FAIL", "reload", m, storage, cfg, "load/forward failed at iter " + std::to_string(it));
            return;
        }
        std::string msg;
        if (diff_bits(ref, out, msg) != 0)
        {
            if (!bad) first = "iter " + std::to_string(it) + " " + msg;
            bad++;
        }
        if (every && (it + 1) % every == 0) mem_line("reload", it + 1);
    }
    report(bad ? "FAIL" : "OK", "reload", m, storage, cfg, bad ? std::to_string(bad) + " iters differ, first " + first : "iters=" + std::to_string(iters));
}

// several nets alive on one device with different storage, forwards interleaved, one recreated
// every few rounds while the others keep running
static void scen_multi(const std::vector<Model>& models, const std::vector<std::string>& storages, const std::string& cfg, int iters, int every)
{
    struct Slot
    {
        const Model* m;
        std::string storage;
        std::vector<ncnn::Mat> ref;
        ncnn::Net* net;
        long bad;
    };
    std::vector<Slot> slots;
    for (size_t i = 0; i < models.size(); i++)
        for (size_t j = 0; j < storages.size(); j++)
        {
            Slot s;
            s.m = &models[i];
            s.storage = storages[j];
            s.bad = 0;
            s.net = 0;
            if (!golden(*s.m, s.storage, cfg, s.ref)) continue;
            slots.push_back(s);
        }
    mem_line("multi-start", 0);
    for (size_t i = 0; i < slots.size(); i++)
    {
        slots[i].net = new ncnn::Net;
        setup_net(*slots[i].net, slots[i].storage, cfg);
        load_net(*slots[i].net, *slots[i].m, 1);
    }
    for (int it = 0; it < iters; it++)
    {
        for (size_t i = 0; i < slots.size(); i++)
        {
            Slot& s = slots[(i + it) % slots.size()];
            if ((it + (int)i) % 7 == 3)
            {
                delete s.net;
                s.net = new ncnn::Net;
                setup_net(*s.net, s.storage, cfg);
                load_net(*s.net, *s.m, 1);
            }
            std::vector<ncnn::Mat> out;
            std::string msg;
            if (run_once(*s.net, *s.m, out) != 0 || diff_bits(s.ref, out, msg) != 0)
            {
                if (!s.bad) report("FAIL", "multi", *s.m, s.storage, cfg, "iter " + std::to_string(it) + " " + msg);
                s.bad++;
            }
        }
        if (every && (it + 1) % every == 0) mem_line("multi", it + 1);
    }
    for (size_t i = 0; i < slots.size(); i++)
    {
        if (!slots[i].bad) report("OK", "multi", *slots[i].m, slots[i].storage, cfg, "iters=" + std::to_string(iters));
        delete slots[i].net;
    }
}

// one net, many threads with their own extractors
static void scen_threads(const Model& m, const std::string& storage, const std::string& cfg, int nthreads, int per)
{
    std::vector<ncnn::Mat> ref;
    if (!golden(m, storage, cfg, ref)) return;
    ncnn::Net net;
    setup_net(net, storage, cfg);
    if (load_net(net, m, 1) != 0) return;
    std::vector<long> bad(nthreads, 0);
    std::vector<std::string> first(nthreads);
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; t++)
        ts.push_back(std::thread([&, t]() {
            for (int k = 0; k < per; k++)
            {
                std::vector<ncnn::Mat> out;
                std::string msg;
                if (run_once(net, m, out) != 0) msg = "forward failed";
                else if (diff_bits(ref, out, msg) == 0)
                    continue;
                if (!bad[t]) first[t] = "k=" + std::to_string(k) + " " + msg;
                bad[t]++;
            }
        }));
    for (size_t t = 0; t < ts.size(); t++) ts[t].join();
    long total = 0;
    std::string f;
    for (int t = 0; t < nthreads; t++)
    {
        total += bad[t];
        if (bad[t] && f.empty()) f = "thread " + std::to_string(t) + " " + first[t];
    }
    report(total ? "FAIL" : "OK", "threads", m, storage, cfg, total ? std::to_string(total) + " forwards differ, " + f : "threads=" + std::to_string(nthreads) + " per=" + std::to_string(per));
    mem_line("threads", nthreads * per);
}

// two nets with different weight storage recorded into one external VkCompute: net A's first
// output feeds nothing, we only check both nets' outputs extracted as VkMat in one command match
// their separate host extraction
static void scen_chain(const std::vector<Model>& models, const std::vector<std::string>& storages, const std::string& cfg)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(g_device);
    std::vector<ncnn::Net*> nets;
    std::vector<const Model*> ms;
    std::vector<std::string> sts;
    std::vector<std::vector<ncnn::Mat> > refs;
    for (size_t i = 0; i < models.size(); i++)
        for (size_t j = 0; j < storages.size(); j++)
        {
            std::vector<ncnn::Mat> ref;
            if (!golden(models[i], storages[j], cfg, ref)) continue;
            ncnn::Net* n = new ncnn::Net;
            setup_net(*n, storages[j], cfg);
            load_net(*n, models[i], 1);
            nets.push_back(n);
            ms.push_back(&models[i]);
            sts.push_back(storages[j]);
            refs.push_back(ref);
        }
    for (int round = 0; round < 3; round++)
    {
        ncnn::VkAllocator* blob = vkdev->acquire_blob_allocator();
        ncnn::VkAllocator* staging = vkdev->acquire_staging_allocator();
        std::vector<std::vector<ncnn::Mat> > outs(nets.size());
        {
            ncnn::VkCompute cmd(vkdev);
            std::vector<std::vector<ncnn::VkMat> > vouts(nets.size());
            std::vector<ncnn::Extractor> exs;
            for (size_t i = 0; i < nets.size(); i++) exs.push_back(nets[i]->create_extractor());
            for (size_t i = 0; i < nets.size(); i++)
            {
                ncnn::Extractor& ex = exs[i];
                ex.set_blob_vkallocator(blob);
                ex.set_workspace_vkallocator(blob);
                ex.set_staging_vkallocator(staging);
                const Model& m = *ms[i];
                for (size_t k = 0; k < m.in_names.size(); k++)
                {
                    ncnn::VkMat vin;
                    ncnn::Option o = nets[i]->opt;
                    o.blob_vkallocator = blob;
                    o.staging_vkallocator = staging;
                    cmd.record_upload(m.inputs[k], vin, o);
                    ex.input(m.in_names[k].c_str(), vin);
                }
                vouts[i].resize(m.out_names.size());
                for (size_t k = 0; k < m.out_names.size(); k++)
                {
                    int r = ex.extract(m.out_names[k].c_str(), vouts[i][k], cmd);
                    // a blob produced by a cpu-only layer (DetectionOutput, ...) comes back as an
                    // empty VkMat with ret 0; noted in the report, skip it here
                    if (r == 0 && vouts[i][k].empty() && round == 0) printf("NOTE\tchain\t%s\t%s\textract(VkMat) returned 0 with an empty VkMat\n", m.param.c_str(), m.out_names[k].c_str());
                }
            }
            for (size_t i = 0; i < nets.size(); i++)
            {
                outs[i].resize(vouts[i].size());
                ncnn::Option o = nets[i]->opt;
                o.blob_vkallocator = blob;
                o.staging_vkallocator = staging;
                for (size_t k = 0; k < vouts[i].size(); k++)
                    if (!vouts[i][k].empty()) cmd.record_download(vouts[i][k], outs[i][k], o);
            }
            int r = cmd.submit_and_wait();
            if (r != 0) printf("FAIL\tchain\tsubmit_and_wait=%d\n", r);
        }
        for (size_t i = 0; i < nets.size(); i++)
        {
            // host extraction of a net returns fp32 pack1; the downloaded VkMat keeps the gpu
            // packing / storage, so unify before comparing
            for (size_t k = 0; k < outs[i].size(); k++)
            {
                ncnn::Mat o = outs[i][k];
                ncnn::Option opt;
                opt.num_threads = 1;
                if (o.elempack != 1)
                {
                    ncnn::Mat u;
                    ncnn::convert_packing(o, u, 1, opt);
                    o = u;
                }
                if (o.elembits() == 16)
                {
                    ncnn::Mat f;
                    if (nets[i]->opt.use_bf16_storage) ncnn::cast_bfloat16_to_float32(o, f, opt);
                    else ncnn::cast_float16_to_float32(o, f, opt);
                    o = f;
                }
                outs[i][k] = o;
            }
            std::vector<ncnn::Mat> ref2 = refs[i];
            for (size_t k = 0; k < outs[i].size() && k < ref2.size(); k++)
                if (outs[i][k].empty()) ref2[k] = ncnn::Mat();
            std::string msg;
            long d = diff_bits(ref2, outs[i], msg);
            report(d ? "FAIL" : "OK", "chain", *ms[i], sts[i], cfg, "round " + std::to_string(round) + " nets=" + std::to_string(nets.size()) + " " + msg);
        }
        vkdev->reclaim_blob_allocator(blob);
        vkdev->reclaim_staging_allocator(staging);
    }
    for (size_t i = 0; i < nets.size(); i++) delete nets[i];
}

// the same model and options with every weight storage must give bit-identical outputs: host,
// disk and tier weights go through the per-command temporary weight upload (resolve_weights),
// dev weights are bound directly
static void scen_xstorage(const Model& m, const std::vector<std::string>& storages, const std::string& cfg)
{
    std::vector<ncnn::Mat> base;
    if (!golden(m, storages[0], cfg, base)) return;
    for (size_t j = 1; j < storages.size(); j++)
    {
        std::vector<ncnn::Mat> out;
        if (!golden(m, storages[j], cfg, out)) continue;
        std::string msg;
        long d = diff_bits(base, out, msg);
        report(d ? "FAIL" : "OK", "xstorage", m, storages[j] + "_vs_" + storages[0], cfg, msg);
    }
}

static bool prepare_model(const std::string& spec, Model& m)
{
    // model.param:model.bin; split after ".param", windows paths have drive colons
    const size_t colon = spec.find(".param:") == std::string::npos ? std::string::npos : spec.find(".param:") + 6;
    if (colon != std::string::npos)
    {
        m.param = spec.substr(0, colon);
        m.bin = spec.substr(colon + 1);
    }
    else
        m.param = spec;
    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    if (net.load_param(m.param.c_str()) != 0) return false;
    for (size_t i = 0; i < net.input_names().size(); i++) m.in_names.push_back(net.input_names()[i]);
    for (size_t i = 0; i < net.output_names().size(); i++) m.out_names.push_back(net.output_names()[i]);
    static int model_index = 0;
    if (getenv("HUNT_OUTS") && model_index == 0)
    {
        // explicit comma separated output blob list for the first model
        m.out_names = hunt::split(getenv("HUNT_OUTS"), ',');
    }
    model_index++;
    if (getenv("HUNT_ALL_BLOBS"))
    {
        // every blob in production order, so the first differing one names the layer
        m.out_names.clear();
        for (size_t i = 0; i < net.blobs().size(); i++)
        {
            const char* n = net.blobs()[i].name.c_str();
            bool is_input = false;
            for (size_t k = 0; k < m.in_names.size(); k++) is_input = is_input || m.in_names[k] == n;
            if (!is_input) m.out_names.push_back(n);
        }
    }
    // input shapes from the Input layers, 224x224x3 when unspecified
    unsigned int s = 12345;
    for (size_t i = 0; i < m.in_names.size(); i++)
    {
        int w = 224, h = 224, c = 3;
        for (size_t l = 0; l < net.layers().size(); l++)
        {
            const ncnn::Layer* layer = net.layers()[l];
            if (layer->type != "Input" || layer->tops.empty()) continue;
            if (strcmp(net.blobs()[layer->tops[0]].name.c_str(), m.in_names[i].c_str()) != 0) continue;
            const ncnn::Input* in = (const ncnn::Input*)layer;
            if (in->w > 0) w = in->w;
            if (in->h > 0) h = in->h;
            if (in->c > 0) c = in->c;
        }
        ncnn::Mat a(w, h, c);
        float* p = a;
        for (size_t k = 0; k < a.total(); k++)
        {
            s = s * 1664525u + 1013904223u;
            p[k] = (s >> 8) / 16777216.f * 2.f - 1.f;
        }
        m.inputs.push_back(a);
    }
    return !m.in_names.empty() && !m.out_names.empty();
}

int main(int argc, char** argv)
{
    std::string scen = "reload,multi,threads,chain";
    std::string storages_s = "dev,host,disk,tier";
    std::string cfgs_s = "g32,g16sa";
    std::string want = "nvidia";
    int iters = 200, nthreads = 4, per = 20, every = 50;
    std::vector<std::string> specs;
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "--scenario" && i + 1 < argc) scen = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (a == "--per-thread" && i + 1 < argc) per = atoi(argv[++i]);
        else if (a == "--storage" && i + 1 < argc) storages_s = argv[++i];
        else if (a == "--cfg" && i + 1 < argc) cfgs_s = argv[++i];
        else if (a == "--gpu-device" && i + 1 < argc) want = argv[++i];
        else if (a == "--poison" && i + 1 < argc) g_poison = hunt::poison_from_name(argv[++i]);
        else if (a == "--report" && i + 1 < argc) every = atoi(argv[++i]);
        else
            specs.push_back(a);
    }
    std::string desc;
    g_device = hunt::pick_gpu(want, desc);
    printf("GPU\t%s\tmemory_budget=%d\n", desc.c_str(), g_device >= 0 ? ncnn::get_gpu_device(g_device)->info.support_VK_EXT_memory_budget() : 0);
    if (g_device < 0) return 1;
    if (g_poison > 0)
    {
        hunt::set_poison(g_poison);
        printf("POISON\t%s\tfastmalloc_hook=%d\n", hunt::poison_name(g_poison), hunt::poison_hook_available() ? 1 : 0);
    }

    std::vector<Model> models;
    for (size_t i = 0; i < specs.size(); i++)
    {
        Model m;
        if (!prepare_model(specs[i], m))
        {
            printf("ERR\tmodel\t%s\tcannot load or no inputs/outputs\n", specs[i].c_str());
            continue;
        }
        models.push_back(m);
    }
    if (models.size() == 1 || getenv("HUNT_ALL_BLOBS") || getenv("HUNT_OUTS")) g_names = &models.front().out_names;
    std::vector<std::string> storages = hunt::split(storages_s, ',');
    std::vector<std::string> cfgs = hunt::split(cfgs_s, ',');
    std::string sc = "," + scen + ",";
    mem_line("start", 0);
    for (size_t c = 0; c < cfgs.size(); c++)
    {
        if (sc.find(",reload,") != std::string::npos)
            for (size_t i = 0; i < models.size(); i++)
                for (size_t j = 0; j < storages.size(); j++) scen_reload(models[i], storages[j], cfgs[c], iters, every);
        if (sc.find(",multi,") != std::string::npos) scen_multi(models, storages, cfgs[c], iters / 4 + 1, every);
        if (sc.find(",threads,") != std::string::npos)
            for (size_t i = 0; i < models.size(); i++)
                for (size_t j = 0; j < storages.size(); j++) scen_threads(models[i], storages[j], cfgs[c], nthreads, per);
        if (sc.find(",chain,") != std::string::npos) scen_chain(models, storages, cfgs[c]);
        if (sc.find(",xstorage,") != std::string::npos)
            for (size_t i = 0; i < models.size(); i++) scen_xstorage(models[i], storages, cfgs[c]);
    }
    mem_line("end", 0);
    printf("DONE\tfail=%d\n", g_fail);
    fflush(stdout);
#if NCNN_VULKAN
    // explicit teardown: the validation layer's own globals are gone by the time ncnn's static
    // destructor waits for the device idle, which crashes under syncval at exit
    ncnn::destroy_gpu_instance();
#endif
    return 0;
}
