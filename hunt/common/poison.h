// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// hunt poison: fill every freshly allocated cpu / vulkan buffer with a pattern, so a run under
// two patterns gives bit-identical outputs only if no kernel reads memory it did not write and
// every output element is written. Test only; see hunt/README.md "Round 11".
//
// cpu: hunt/patches/poison_malloc.patch adds a hook to ncnn::fastMalloc (every Mat with a null
// allocator, every create_pipeline weight transform, overread tail included); PoisonAllocator is
// a non-pooling allocator for opt.blob_allocator / workspace_allocator (Net keeps pooling
// otherwise and reuses stale but valid data).
// vulkan: PoisonVkAllocator hands out a fresh buffer per allocation (never reused before
// clear()) in the same memory type the blob allocator picks and fills it before returning,
// through a one-shot upload, so it also works for device-only memory; as staging allocator it
// fills host-visible memory directly.

#ifndef HUNT_POISON_H
#define HUNT_POISON_H

#include "allocator.h"
#include "mat.h"

#include <list>
#include <string>

namespace hunt {

enum
{
    POISON_OFF = 0,
    POISON_NAN = 1,  // 0x7fc07fc0: NaN as fp32, fp16 and bf16
    POISON_FF = 2,   // all bits set: NaN as float, -1 as int8
    POISON_ZERO = 3, // what freshly mapped pages look like
    POISON_RAND = 4, // random bytes (finite and non-finite mixed)
    POISON_BIG = 5,  // 0x477f477f: 65407 / 1.7e38-ish, finite large values
};

int poison_from_name(const std::string& name); // -1 for unknown
const char* poison_name(int mode);
// set the mode for everything allocated from now on (cpu hook and the allocators below)
void set_poison(int mode);
int get_poison();
bool poison_hook_available(); // poison_malloc.patch applied to this ncnn build
void poison_fill(void* ptr, size_t size, int mode);

class PoisonAllocator : public ncnn::Allocator
{
public:
    virtual void* fastMalloc(size_t size);
    virtual void fastFree(void* ptr);
};

#if NCNN_VULKAN
class PoisonVkAllocator : public ncnn::VkAllocator
{
public:
    // staging = host visible, like VkStagingAllocator; otherwise the blob allocator memory type
    PoisonVkAllocator(const ncnn::VulkanDevice* vkdev, bool staging);
    virtual ~PoisonVkAllocator();
    virtual void clear();
    virtual ncnn::VkBufferMemory* fastMalloc(size_t size);
    virtual void fastFree(ncnn::VkBufferMemory* ptr);
    virtual ncnn::VkImageMemory* fastMalloc(int w, int h, int c, size_t elemsize, int elempack);
    virtual void fastFree(ncnn::VkImageMemory* ptr);

    size_t allocated_bytes;
    int allocations;

private:
    bool staging;
    size_t offset_alignment;
    std::list<ncnn::VkBufferMemory*> live, dead;
};
#endif

} // namespace hunt

#endif // HUNT_POISON_H
