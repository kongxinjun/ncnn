// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Round 13 Framework 1B: ModelBin (#7414) & Layer load_model malformed binary fuzzer (ASan + UBSan)
// Tests:
//  1) ModelBinFromDataReader (reference vs read-only paths), ModelBinFromMemory, ModelBinFromStdio
//     with truncated streams, odd sizes + 4-byte alignment padding, all quantization tags
//     (0x01306B47, 0x000D4B38, 0x0002C056, 0x000F4240, 0, 0xFFFFFFFF, random),
//     all load types (0, 1, 2, 3, 4, 6, 8, -1, 99), zero/negative/overflow dimensions.
//  2) Full Net::load_param_mem + Net::load_model on truncated / mutated binary weights across
//     weight-bearing layers (Convolution, InnerProduct, Gemm Q8_0/DiT/int8, Embed Q8_0/int8,
//     BatchNorm, Scale, Deconvolution, LSTM, GRU, MultiHeadAttention, LayerNorm, RMSNorm)
//     to catch null-Mat dereferences, OOB reads/writes, and integer overflows.

#include "datareader.h"
#include "mat.h"
#include "modelbin.h"
#include "net.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

namespace {

// DataReader that forbids reference() so ModelBin takes the direct-read path (#7414)
class NoRefDataReader : public ncnn::DataReader
{
public:
    NoRefDataReader(const unsigned char* data, size_t len)
        : ptr(data), size(len), pos(0)
    {
    }
    virtual size_t read(void* buf, size_t n) const
    {
        size_t avail = pos < size ? size - pos : 0;
        size_t take = n < avail ? n : avail;
        if (take > 0)
            memcpy(buf, ptr + pos, take);
        pos += take;
        return take;
    }

private:
    const unsigned char* ptr;
    size_t size;
    mutable size_t pos;
};

struct Rng
{
    uint64_t s;
    explicit Rng(uint64_t seed)
        : s(seed)
    {
    }
    uint32_t next()
    {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return (uint32_t)((x * 2685821657736338717ull) >> 32);
    }
};

static void test_direct_modelbin(bool skip_neg_w)
{
    const uint32_t tags[] = {
        0x00000000u,
        0x01306B47u, // fp16
        0x000D4B38u, // int8
        0x0002C056u, // bf16
        0x000F4240u, // quantized 256-entry LUT
        0x00000001u,
        0xFFFFFFFFu,
        0x7FFFFFFFu,
        0x80000000u
    };
    const int types[] = {0, 1, 2, 3, 4, 6, 8, -1, 99};
    const int widths[] = {-10, -1, 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 65, 129, 1025};

    Rng rng(1337);

    // 1. Systematic tag x type x width x truncation length
    for (uint32_t tag : tags)
    {
        for (int type : types)
        {
            for (int w : widths)
            {
                if (skip_neg_w && w < 0)
                    continue;
                // Allocate buffer with various truncation lengths
                const size_t lens[] = {0, 1, 3, 4, 5, 7, 8, 16, 64, 256, 1100, 4200};
                for (size_t len : lens)
                {
                    std::vector<unsigned char> buf(len);
                    for (size_t i = 0; i < len; i++)
                        buf[i] = (unsigned char)(rng.next() & 0xff);
                    if (len >= 4)
                        memcpy(buf.data(), &tag, 4);

                    // Path A: ModelBinFromDataReader (NoRef -> direct read into Mat, #7414)
                    {
                        NoRefDataReader dr(buf.data(), buf.size());
                        ncnn::ModelBinFromDataReader mb(dr);
                        ncnn::Mat m = mb.load(w, type);
                        if (!m.empty() && m.data)
                        {
                            // Touch first and last byte to trigger ASan if OOB
                            volatile unsigned char c0 = ((unsigned char*)m.data)[0];
                            volatile unsigned char c1 = ((unsigned char*)m.data)[m.total() * m.elemsize - 1];
                            (void)c0;
                            (void)c1;
                        }
                    }

                    // Path B: ModelBinFromDataReader (DataReaderFromMemory -> reference path)
                    {
                        const unsigned char* p = buf.empty() ? 0 : buf.data();
                        if (p)
                        {
                            ncnn::DataReaderFromMemory dr(p);
                            ncnn::ModelBinFromDataReader mb(dr);
                            // Only call when buffer is large enough to avoid valid-by-contract unbounded mem read
                            if (w > 0 && w <= 64 && len >= 4200)
                            {
                                ncnn::Mat m = mb.load(w, type);
                                (void)m;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. 2D/3D/4D overflow dimensions (via ModelBin base class overloads)
    {
        std::vector<unsigned char> buf(64, 0);
        NoRefDataReader dr(buf.data(), buf.size());
        ncnn::ModelBinFromDataReader mb(dr);
        ncnn::ModelBin& base_mb = mb;
        (void)base_mb.load(65536, 65536, 1);
        (void)base_mb.load(100000, 100000, 3);
        (void)base_mb.load(1024, 1024, 1024, 1);
        (void)base_mb.load(1000, 1000, 1000, 1000, 1);
        if (!skip_neg_w)
            (void)base_mb.load(-5, 10, 1);
        (void)base_mb.load(0, 10, 1);
        (void)base_mb.load(10, 0, 1);
    }

    // 3. ModelBinFromStdio with truncated tmpfile
    {
        FILE* fp = tmpfile();
        if (fp)
        {
            unsigned char data[16] = {0x38, 0x4b, 0x0d, 0x00, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
            fwrite(data, 1, sizeof(data), fp);
            for (int w : {1, 2, 3, 4, 5, 11, 12, 13, 100})
            {
                for (int t : {0, 1, 3, 4, 6, 8})
                {
                    rewind(fp);
                    ncnn::DataReaderFromStdio dr(fp);
                    ncnn::ModelBinFromDataReader mb(dr);
                    ncnn::Mat m = mb.load(w, t);
                    (void)m;
                }
            }
            fclose(fp);
        }
    }
}

struct LayerParamCase
{
    const char* name;
    const char* param;
};

static void test_truncated_layer_models()
{
    const LayerParamCase cases[] = {
        {
            "embed_int8",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=4\n"
            "Embed em 1 1 data out 0=8 1=4 2=1 3=32 18=1\n"
        },
        {
            "embed_q8_0",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=4\n"
            "Embed em 1 1 data out 0=32 1=4 2=1 3=128 18=900\n"
        },
        {
            "gemm_q8_0",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=32 1=2\n"
            "Gemm g 1 1 data out 3=1 5=1 6=1 8=8 9=32 10=4 18=900\n"
        },
        {
            "gemm_dit_901",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=16 1=2\n"
            "Gemm g 1 1 data out 3=1 5=1 6=1 8=8 9=16 10=4 18=901 23=4\n"
        },
        {
            "gemm_dit_902",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=16 1=2\n"
            "Gemm g 1 1 data out 3=1 5=1 6=1 8=8 9=16 10=4 18=902\n"
        },
        {
            "gemm_bq410",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=32 1=2\n"
            "Gemm g 1 1 data out 3=1 5=1 6=1 8=8 9=32 10=4 18=410\n"
        },
        {
            "conv_int8",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=8 1=8 2=4\n"
            "Convolution c 1 1 data out 0=4 1=3 5=1 6=144 8=1\n"
        },
        {
            "convdw_int8",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=8 1=8 2=4\n"
            "ConvolutionDepthWise c 1 1 data out 0=4 1=3 5=1 6=36 7=4 8=1\n"
        },
        {
            "innerproduct_int8",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=8\n"
            "InnerProduct ip 1 1 data out 0=4 1=1 2=32 8=1\n"
        },
        {
            "deconv",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=4 1=4 2=4\n"
            "Deconvolution d 1 1 data out 0=4 1=3 5=1 6=144\n"
        },
        {
            "batchnorm",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=4 1=4 2=4\n"
            "BatchNorm bn 1 1 data out 0=4\n"
        },
        {
            "scale",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=4 1=4 2=4\n"
            "Scale sc 1 1 data out 0=4 1=1\n"
        },
        {
            "lstm",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=4 1=2\n"
            "LSTM l 1 1 data out 0=4 1=64 2=0\n"
        },
        {
            "gru",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=4 1=2\n"
            "GRU g 1 1 data out 0=4 1=48 2=0\n"
        },
        {
            "mha",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=8 1=2\n"
            "MultiHeadAttention m 1 1 data out 0=8 1=2 2=64\n"
        },
        {
            "layernorm",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=8 1=2\n"
            "LayerNorm ln 1 1 data out 0=8 2=1\n"
        },
        {
            "rmsnorm",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=8 1=2\n"
            "RMSNorm rn 1 1 data out 0=8 2=1\n"
        },
        {
            "gemm_int8_legacy",
            "7767517\n2 2\n"
            "Input in 0 1 data 0=8 1=2\n"
            "Gemm g 1 1 data out 3=1 5=1 6=1 8=4 9=8 10=4 18=1\n"
        }
    };

    // Prepare a valid-looking byte stream and truncate at every boundary!
    std::vector<unsigned char> full_bin(4096, 0);
    // Fill with non-zero float 1.0f (0x3f800000) so scales aren't zero
    for (size_t i = 0; i + 4 <= full_bin.size(); i += 4)
    {
        float one = 1.0f;
        memcpy(&full_bin[i], &one, 4);
    }

    for (const auto& c : cases)
    {
        // Test truncation at every 4-byte step up to 512 bytes, plus 0, 1, 2, 3, 5, 7
        std::vector<size_t> cuts = {0, 1, 2, 3, 5, 7};
        for (size_t l = 4; l <= 600; l += 4)
            cuts.push_back(l);

        for (size_t cut : cuts)
        {
            ncnn::Net net;
            net.opt.use_vulkan_compute = false;
            if (net.load_param_mem(c.param) != 0)
            {
                printf("WARN\tparam failed for %s\n", c.name);
                break;
            }
            NoRefDataReader dr(full_bin.data(), cut);
            int ret = net.load_model(dr);
            (void)ret;
        }

        // Also test with int8 tag 0x000D4B38 at offset 0
        std::vector<unsigned char> tagged = full_bin;
        uint32_t int8_tag = 0x000D4B38u;
        memcpy(tagged.data(), &int8_tag, 4);
        for (size_t cut : {0, 4, 8, 16, 36, 64, 148, 200, 300})
        {
            ncnn::Net net;
            net.opt.use_vulkan_compute = false;
            if (net.load_param_mem(c.param) == 0)
            {
                NoRefDataReader dr(tagged.data(), cut);
                int ret = net.load_model(dr);
                (void)ret;
            }
        }
        printf("OK\ttruncated_load_model\t%s\n", c.name);
        fflush(stdout);
    }
}

} // namespace

int main(int argc, char** argv)
{
    bool skip_neg_w = false;
    bool only_layers = false;
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--skip-neg-w") == 0)
            skip_neg_w = true;
        else if (strcmp(argv[i], "--only-layers") == 0)
            only_layers = true;
    }
    printf("START\tmodelbin_fuzz\n");
    fflush(stdout);
    if (!only_layers)
    {
        test_direct_modelbin(skip_neg_w);
        printf("OK\tdirect_modelbin\n");
        fflush(stdout);
    }
    test_truncated_layer_models();
    printf("DONE\tmodelbin_fuzz\n");
    return 0;
}
