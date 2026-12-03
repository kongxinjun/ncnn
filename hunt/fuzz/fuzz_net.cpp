// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// fuzz target for the model loaders: Net::load_param_mem / load_param_bin + load_model, and
// optionally one forward pass on small inputs.
//
// input layout: <param text> '\0' <model bin>        (HUNT_FUZZ_FORMAT unset or "text")
//               <param bin> <model bin>              (HUNT_FUZZ_FORMAT=bin, split by load_param_bin)
// HUNT_FUZZ_FORWARD=1 also runs every output blob with 1-4 dim inputs of a few elements.
// Allocations are capped (HUNT_FUZZ_MEM_MB, default 256) so huge shapes fail instead of OOM.
//
// Built as a libFuzzer target with clang (-fsanitize=fuzzer), or with fuzz_driver.cpp as a
// plain mutation loop for gcc + ASan.

#include "allocator.h"
#include "datareader.h"
#include "net.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

class CappedAllocator : public ncnn::Allocator
{
public:
    explicit CappedAllocator(size_t cap)
        : cap_(cap)
    {
    }
    virtual void* fastMalloc(size_t size)
    {
        if (size > cap_) return 0;
        return ncnn::fastMalloc(size);
    }
    virtual void fastFree(void* ptr)
    {
        ncnn::fastFree(ptr);
    }

private:
    size_t cap_;
};

static bool env_on(const char* name)
{
    const char* v = getenv(name);
    return v && v[0] == '1';
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
    static size_t cap = (size_t)(getenv("HUNT_FUZZ_MEM_MB") ? atoi(getenv("HUNT_FUZZ_MEM_MB")) : 256) << 20;
    static bool forward = env_on("HUNT_FUZZ_FORWARD");
    static bool binfmt = getenv("HUNT_FUZZ_FORMAT") && strcmp(getenv("HUNT_FUZZ_FORMAT"), "bin") == 0;

    CappedAllocator blob_alloc(cap), ws_alloc(cap);
    // holds the model bin; weights may reference it, so it outlives the net
    std::vector<unsigned int> aligned;

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = 1;
    net.opt.blob_allocator = &blob_alloc;
    net.opt.workspace_allocator = &ws_alloc;

    const unsigned char* model_ptr = 0;
    size_t model_size = 0;
    if (!binfmt)
    {
        size_t n = 0;
        while (n < size && data[n]) n++;
        std::string text((const char*)data, n);
        if (net.load_param_mem(text.c_str()) != 0) return 0;
        model_ptr = n < size ? data + n + 1 : data + size;
        model_size = n < size ? size - n - 1 : 0;
    }
    else
    {
        const unsigned char* p = data;
        ncnn::DataReaderFromMemory dr(p, size);
        if (net.load_param_bin(dr) != 0) return 0;
        model_ptr = p;
        model_size = size - (size_t)(p - data);
    }

    {
        // a model bin is loaded from 4-byte aligned memory in real use (weights are referenced
        // in place); copy it so the fuzz input layout does not produce misaligned loads
        aligned.resize((model_size + 3) / 4 + 1);
        if (model_size) memcpy(&aligned[0], model_ptr, model_size);
        const unsigned char* p = (const unsigned char*)&aligned[0];
        ncnn::DataReaderFromMemory dr(p, model_size);
        if (net.load_model(dr) != 0) return 0;
    }

    if (!forward) return 0;

    const std::vector<int>& inputs = net.input_indexes();
    const std::vector<int>& outputs = net.output_indexes();
    for (int dims = 1; dims <= 4; dims++)
    {
        ncnn::Extractor ex = net.create_extractor();
        for (size_t i = 0; i < inputs.size(); i++)
        {
            ncnn::Mat m;
            if (dims == 1) m.create(7);
            if (dims == 2) m.create(5, 3);
            if (dims == 3) m.create(5, 4, 3);
            if (dims == 4) m.create(3, 4, 2, 3);
            for (size_t k = 0; k < m.total(); k++) ((float*)m.data)[k] = (float)((int)(k * 37 % 11) - 5) * 0.25f;
            ex.input(inputs[i], m);
        }
        for (size_t i = 0; i < outputs.size(); i++)
        {
            ncnn::Mat out;
            ex.extract(outputs[i], out);
        }
    }
    return 0;
}
