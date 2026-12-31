// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "poison.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif

#include <stdint.h>
#include <string.h>

namespace hunt {

static int g_poison = POISON_OFF;

int poison_from_name(const std::string& name)
{
    if (name == "off" || name == "0") return POISON_OFF;
    if (name == "nan") return POISON_NAN;
    if (name == "ff") return POISON_FF;
    if (name == "zero") return POISON_ZERO;
    if (name == "rand") return POISON_RAND;
    if (name == "big") return POISON_BIG;
    return -1;
}

const char* poison_name(int mode)
{
    static const char* names[] = {"off", "nan", "ff", "zero", "rand", "big"};
    return mode >= 0 && mode <= 5 ? names[mode] : "?";
}

void poison_fill(void* ptr, size_t size, int mode)
{
    unsigned char* p = (unsigned char*)ptr;
    switch (mode)
    {
    case POISON_NAN:
    case POISON_BIG:
    {
        const uint32_t v = mode == POISON_NAN ? 0x7fc07fc0u : 0x477f477fu;
        size_t i = 0;
        for (; i + 4 <= size; i += 4) memcpy(p + i, &v, 4);
        for (; i < size; i++) p[i] = (unsigned char)(v >> (8 * (i & 3)));
        break;
    }
    case POISON_FF:
        memset(p, 0xff, size);
        break;
    case POISON_ZERO:
        memset(p, 0, size);
        break;
    case POISON_RAND:
    {
        // differs per block, deterministic per (address, size) so threads need no shared state
        uint64_t s = (uint64_t)(size_t)ptr * 0x9e3779b97f4a7c15ull ^ (uint64_t)size * 0xbf58476d1ce4e5b9ull ^ 0x94d049bb133111ebull;
        for (size_t i = 0; i < size; i++)
        {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            p[i] = (unsigned char)(s >> 24);
        }
        break;
    }
    default:
        break;
    }
}

#if HUNT_HAVE_POISON_HOOK
static void hook(void* ptr, size_t size)
{
    poison_fill(ptr, size, g_poison);
}
#endif

void set_poison(int mode)
{
    g_poison = mode;
#if HUNT_HAVE_POISON_HOOK
    ncnn::g_hunt_poison_fill = mode == POISON_OFF ? 0 : hook;
#endif
}

int get_poison()
{
    return g_poison;
}

bool poison_hook_available()
{
#if HUNT_HAVE_POISON_HOOK
    return true;
#else
    return false;
#endif
}

void* PoisonAllocator::fastMalloc(size_t size)
{
    void* p = ncnn::fastMalloc(size);
#if !HUNT_HAVE_POISON_HOOK
    if (p) poison_fill(p, size, g_poison);
#endif
    return p;
}

void PoisonAllocator::fastFree(void* ptr)
{
    ncnn::fastFree(ptr);
}

#if NCNN_VULKAN
// hands out one given buffer, used to upload the poison pattern into a fresh device-only buffer
class OneShotVkAllocator : public ncnn::VkAllocator
{
public:
    OneShotVkAllocator(const ncnn::VulkanDevice* _vkdev, ncnn::VkBufferMemory* p, const ncnn::VkAllocator* like)
        : ncnn::VkAllocator(_vkdev), ptr(p)
    {
        buffer_memory_type_index = like->buffer_memory_type_index;
        mappable = like->mappable;
        coherent = like->coherent;
        cached = like->cached;
    }
    virtual ncnn::VkBufferMemory* fastMalloc(size_t size)
    {
        return size <= ptr->capacity ? ptr : 0;
    }
    virtual void fastFree(ncnn::VkBufferMemory*)
    {
    }
    virtual ncnn::VkImageMemory* fastMalloc(int, int, int, size_t, int)
    {
        return 0;
    }
    virtual void fastFree(ncnn::VkImageMemory*)
    {
    }
    ncnn::VkBufferMemory* ptr;
};

PoisonVkAllocator::PoisonVkAllocator(const ncnn::VulkanDevice* _vkdev, bool _staging)
    : ncnn::VkAllocator(_vkdev), allocated_bytes(0), allocations(0), staging(_staging)
{
    // learn the memory type and flags the real allocator of this kind picks on this device
    if (staging)
    {
        ncnn::VkStagingAllocator real(vkdev);
        ncnn::VkBufferMemory* m = real.fastMalloc(64);
        buffer_memory_type_index = real.buffer_memory_type_index;
        real.fastFree(m);
        mappable = true;
        coherent = true;
        cached = false;
    }
    else
    {
        ncnn::VkBlobAllocator real(vkdev);
        ncnn::VkBufferMemory* m = real.fastMalloc(64);
        buffer_memory_type_index = real.buffer_memory_type_index;
        mappable = real.mappable;
        coherent = real.coherent;
        cached = real.cached;
        real.fastFree(m);
    }
    offset_alignment = vkdev->info.buffer_offset_alignment();
}

PoisonVkAllocator::~PoisonVkAllocator()
{
    clear();
}

void PoisonVkAllocator::clear()
{
    dead.splice(dead.end(), live);
    for (std::list<ncnn::VkBufferMemory*>::iterator it = dead.begin(); it != dead.end(); ++it)
    {
        ncnn::VkBufferMemory* p = *it;
        if (p->mapped_ptr) ncnn::vkUnmapMemory(vkdev->vkdevice(), p->memory);
        ncnn::vkDestroyBuffer(vkdev->vkdevice(), p->buffer, 0);
        ncnn::vkFreeMemory(vkdev->vkdevice(), p->memory, 0);
        delete p;
    }
    dead.clear();
}

ncnn::VkBufferMemory* PoisonVkAllocator::fastMalloc(size_t size)
{
    const size_t cap = ncnn::alignSize(size < 16 ? 16 : size, 16);
    ncnn::VkBufferMemory* p = new ncnn::VkBufferMemory;
    p->buffer = create_buffer(cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    VkMemoryRequirements req;
    ncnn::vkGetBufferMemoryRequirements(vkdev->vkdevice(), p->buffer, &req);
    p->memory = allocate_memory(req.size, buffer_memory_type_index);
    if (!p->memory)
    {
        ncnn::vkDestroyBuffer(vkdev->vkdevice(), p->buffer, 0);
        delete p;
        return 0;
    }
    ncnn::vkBindBufferMemory(vkdev->vkdevice(), p->buffer, p->memory, 0);
    p->offset = 0;
    p->capacity = cap;
    p->mapped_ptr = 0;
    p->memory_type_index = buffer_memory_type_index;
    p->access_flags = 0;
    p->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    p->storage_type = 0;
    p->refcount = 0;
    if (vkdev->is_mappable(buffer_memory_type_index))
        ncnn::vkMapMemory(vkdev->vkdevice(), p->memory, 0, cap, 0, &p->mapped_ptr);

    if (g_poison != POISON_OFF)
    {
        if (p->mapped_ptr)
        {
            poison_fill(p->mapped_ptr, cap, g_poison);
            if (!vkdev->is_coherent(buffer_memory_type_index))
            {
                VkMappedMemoryRange r = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, 0, p->memory, 0, VK_WHOLE_SIZE};
                ncnn::vkFlushMappedMemoryRanges(vkdev->vkdevice(), 1, &r);
            }
            p->access_flags = VK_ACCESS_HOST_WRITE_BIT;
            p->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
        }
        else
        {
            // device only: upload the pattern through staging on a separate submission; the
            // buffer is brand new, nothing recorded elsewhere can be using it yet
            const int saved = g_poison;
            ncnn::Mat pat((int)(cap / 4), (size_t)4u);
            poison_fill(pat.data, cap, saved);
            ncnn::VkStagingAllocator stg(vkdev);
            OneShotVkAllocator one(vkdev, p, this);
            ncnn::Option o;
            o.use_fp16_packed = o.use_fp16_storage = o.use_bf16_packed = o.use_bf16_storage = false;
            o.blob_vkallocator = &one;
            o.workspace_vkallocator = &one;
            o.staging_vkallocator = &stg;
            {
                ncnn::VkCompute cmd(vkdev);
                ncnn::VkMat dst;
                cmd.record_clone(pat, dst, o);
                cmd.submit_and_wait();
            }
        }
    }
    allocated_bytes += cap;
    allocations++;
    live.push_back(p);
    return p;
}

void PoisonVkAllocator::fastFree(ncnn::VkBufferMemory* ptr)
{
    // keep it until clear(): commands recorded before the release may still use it
    for (std::list<ncnn::VkBufferMemory*>::iterator it = live.begin(); it != live.end(); ++it)
        if (*it == ptr)
        {
            live.erase(it);
            break;
        }
    dead.push_back(ptr);
}

ncnn::VkImageMemory* PoisonVkAllocator::fastMalloc(int, int, int, size_t, int)
{
    return 0;
}

void PoisonVkAllocator::fastFree(ncnn::VkImageMemory*)
{
}
#endif // NCNN_VULKAN

} // namespace hunt
