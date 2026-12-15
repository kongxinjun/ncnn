// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// mwround: tools/modelwriter.h round trip oracle (the writer behind ncnnoptimize and ncnn2int8).
// For every case of the given sweep specs it builds a one-layer model (Input -> layer) with the
// generated weights, runs it, saves it through ModelWriter, loads the saved model and runs it
// again. Any difference in the outputs (or a load failure) means the writer lost or changed a
// parameter or a weight. Cpu only, fp32, so both runs take exactly the same code path.
//
// usage: mwround [--only substr] [--keep dir] [--emit-corpus dir] [--poison nan] [--repeat N] spec...
// Round 11: on a mismatch both outputs are also compared with the naive layer (nerr_a for the
// model loaded from memory, nerr_b for the saved one) and the original model is run again in a
// fresh Net (nerr_a2), so a failure says which side is wrong and whether it is the writer at all.
// --poison fills fresh cpu memory and uses a non-pooling blob allocator (see common/poison.h);
// --tight <pattern> puts the in-memory model right before poison bytes (zero-copy over-reads);
// --repeat runs every case N times (lead 6: failures moved between cases from run to run).
// --emit-corpus also writes every one-layer model as "<param text>\0<bin>" seeds for fuzz_net
// output: ok|FAIL <case> diff= msg= ; SUMMARY line at the end

#include "hunt.h"
#include "poison.h"

#include "datareader.h"
#include "net.h"

#include "modelwriter.h"

#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

static std::string build_param(const hunt::Case& c, int ninput)
{
    std::string s = "7767517\n";
    char buf[256];
    snprintf(buf, sizeof(buf), "%d %d\n", ninput + 1, ninput + c.spec->outs);
    s += buf;
    for (int i = 0; i < ninput; i++)
    {
        snprintf(buf, sizeof(buf), "Input in%d 0 1 in%d\n", i, i);
        s += buf;
    }
    snprintf(buf, sizeof(buf), "%s L %d %d", c.spec->type.c_str(), ninput, c.spec->outs);
    s += buf;
    for (int i = 0; i < ninput; i++)
    {
        snprintf(buf, sizeof(buf), " in%d", i);
        s += buf;
    }
    for (int i = 0; i < c.spec->outs; i++)
    {
        snprintf(buf, sizeof(buf), " out%d", i);
        s += buf;
    }
    s += " " + c.param + "\n";
    return s;
}

static std::vector<unsigned char> build_bin(const hunt::LayerData& d)
{
    std::vector<unsigned char> bin;
    for (size_t i = 0; i < d.weights.size(); i++)
    {
        const ncnn::Mat& m = d.weights[i];
        const int t = d.weight_types[i];
        // the element count, not total(): a 1D Mat's cstep is aligned to 16 bytes, and writing
        // the padding shifted every later weight by up to 3 elements of uninitialized memory
        // (round 11 lead 6: random round trip mismatches on MSVC, where that memory is not zero)
        size_t n = (size_t)m.w * m.h * m.d * m.c * m.elemsize;
        if (t == 0)
        {
            unsigned int flag = m.elemsize == 1u ? 0x000D4B38 : 0; // int8 or raw float32
            bin.insert(bin.end(), (unsigned char*)&flag, (unsigned char*)&flag + 4);
        }
        const unsigned char* p = (const unsigned char*)m.data;
        bin.insert(bin.end(), p, p + n);
        while (bin.size() % 4) bin.push_back(0);
    }
    return bin;
}

static int run_net(ncnn::Net& net, const hunt::LayerData& d, std::vector<ncnn::Mat>& out, int outs)
{
    ncnn::Extractor ex = net.create_extractor();
    char name[32];
    for (size_t i = 0; i < d.inputs.size(); i++)
    {
        snprintf(name, sizeof(name), "in%d", (int)i);
        if (ex.input(name, d.inputs[i]) != 0) return -1;
    }
    out.resize(outs);
    for (int i = 0; i < outs; i++)
    {
        snprintf(name, sizeof(name), "out%d", i);
        if (ex.extract(name, out[i]) != 0) return -1;
    }
    return 0;
}

int main(int argc, char** argv)
{
    std::vector<std::string> only;
    std::vector<std::string> files;
    std::string keep, corpus;
    int start = 0;
    int poison = 0, repeat = 1, tight = 0;
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "--only" && i + 1 < argc) only.push_back(argv[++i]);
        else if (a == "--keep" && i + 1 < argc) keep = argv[++i];
        else if (a == "--emit-corpus" && i + 1 < argc) corpus = argv[++i];
        else if (a == "--start" && i + 1 < argc) start = atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) ++i;
        else if (a == "--poison" && i + 1 < argc) poison = hunt::poison_from_name(argv[++i]);
        else if (a == "--repeat" && i + 1 < argc) repeat = atoi(argv[++i]);
        else if (a == "--tight" && i + 1 < argc) tight = hunt::poison_from_name(argv[++i]);
        else
            files.push_back(a);
    }
    std::vector<hunt::Spec> specs;
    specs.reserve(256);
    for (size_t i = 0; i < files.size(); i++)
        if (hunt::load_specs(files[i].c_str(), specs) != 0) return 2;
    std::vector<hunt::Case> cases;
    for (size_t i = 0; i < specs.size(); i++) hunt::expand_cases(specs[i], cases, 1);

    std::string tmpdir = keep.empty() ? "." : keep;
    int nfail = 0, nok = 0, nerr = 0;
    std::string last_type;
    if (poison > 0) printf("POISON\t%s\tfastmalloc_hook=%d\n", hunt::poison_name(poison), hunt::poison_hook_available() ? 1 : 0);
    hunt::PoisonAllocator poison_allocator;
    for (size_t cr = (size_t)start * repeat; cr < cases.size() * repeat; cr++)
    {
        const size_t ci = cr / repeat;
        const hunt::Case& c = cases[ci];
        bool sel = only.empty();
        for (size_t j = 0; j < only.size(); j++) sel = sel || c.id.find(only[j]) != std::string::npos;
        if (!sel) continue;
        printf("CASE\t%d\t%s\tparam=%s\n", (int)ci, c.id.c_str(), c.param.c_str());
        fflush(stdout);

        hunt::LayerData d;
        std::string err;
        if (hunt::prepare_case(c, d, 1, err) != 0)
        {
            printf("ERR\tmw\t%s\tmsg=%s\n", c.id.c_str(), err.c_str());
            nerr++;
            continue;
        }
        const std::string param = build_param(c, (int)d.inputs.size());
        const std::vector<unsigned char> bin = build_bin(d);
        // --tight: the in-memory model sits in a buffer that ends right after the weights and is
        // followed by 4 KB of poison, like a model embedded with ncnn2mem; zero-copy weights
        // read past their end see the poison instead of whatever the heap had there
        std::vector<unsigned char> tight_buf;
        const unsigned char* membin = bin.empty() ? (const unsigned char*)"" : &bin[0];
        if (tight)
        {
            tight_buf.resize(bin.size() + 4096 + 16);
            unsigned char* p = &tight_buf[0];
            p += (16 - ((size_t)p & 15)) & 15;
            if (!bin.empty()) memcpy(p, &bin[0], bin.size());
            hunt::poison_fill(p + bin.size(), 4096, tight);
            membin = p;
        }
        if (!corpus.empty())
        {
            char name[64];
            snprintf(name, sizeof(name), "/%05d.seed", (int)ci);
            FILE* fp = fopen((corpus + name).c_str(), "wb");
            if (fp)
            {
                fwrite(param.c_str(), 1, param.size() + 1, fp);
                if (!bin.empty()) fwrite(&bin[0], 1, bin.size(), fp);
                fclose(fp);
            }
        }

        // outputs live longer than both nets: they come from the nets' pool allocators
        std::vector<ncnn::Mat> out_a, out_b;
        if (poison > 0) hunt::set_poison(poison);
        ncnn::Net a;
        a.opt.use_vulkan_compute = false;
        a.opt.use_fp16_storage = a.opt.use_fp16_packed = a.opt.use_fp16_arithmetic = false;
        a.opt.num_threads = 1;
        if (poison > 0)
        {
            a.opt.blob_allocator = &poison_allocator;
            a.opt.workspace_allocator = &poison_allocator;
        }
        if (a.load_param_mem(param.c_str()) != 0 || a.load_model(membin) < 0 || run_net(a, d, out_a, c.spec->outs) != 0)
        {
            // the layer rejects the case itself (output size <= 0 etc): not a test
            printf("inv\tmw\t%s\tmsg=original model does not run\n", c.id.c_str());
            continue;
        }

        const std::string pp = tmpdir + "/mwround.param", bp = tmpdir + "/mwround.bin";
        {
            ModelWriter mw;
            mw.storage_type = 0;
            mw.load_param_mem(param.c_str());
            mw.load_model(bin.empty() ? (const unsigned char*)"" : &bin[0]);
            if (mw.save(pp.c_str(), bp.c_str()) != 0)
            {
                printf("FAIL\tmw\t%s\tmsg=save failed\n", c.id.c_str());
                nfail++;
                continue;
            }
        }
        ncnn::Net b;
        b.opt = a.opt;
        if (b.load_param(pp.c_str()) != 0 || b.load_model(bp.c_str()) != 0)
        {
            printf("FAIL\tmw\t%s\tmsg=saved model does not load\n", c.id.c_str());
            nfail++;
            continue;
        }
        if (run_net(b, d, out_b, c.spec->outs) != 0)
        {
            printf("FAIL\tmw\t%s\tmsg=saved model does not run\n", c.id.c_str());
            nfail++;
            continue;
        }
        // max |a-b| relative to max |a|; bit differences below 1e-5 are float text rounding in
        // the saved param (ModelWriter prints floats with %e) and are reported as "prec"
        double diff = 0, amax = 0;
        bool shape_ok = true;
        for (size_t i = 0; i < out_a.size(); i++)
        {
            const ncnn::Mat& x = out_a[i];
            const ncnn::Mat& y = out_b[i];
            if (x.dims != y.dims || x.w != y.w || x.h != y.h || x.d != y.d || x.c != y.c || x.elemsize != y.elemsize)
            {
                shape_ok = false;
                break;
            }
            if (x.elemsize != 4) continue;
            for (int q = 0; q < x.c; q++)
            {
                const float* px = x.channel(q);
                const float* py = y.channel(q);
                for (int k = 0; k < x.w * x.h * x.d; k++)
                {
                    const bool na = px[k] != px[k], nb = py[k] != py[k];
                    if (na != nb) diff = 1e30;
                    else if (!na)
                    {
                        diff = std::max(diff, (double)fabs((double)px[k] - (double)py[k]));
                        amax = std::max(amax, (double)fabs(px[k]));
                    }
                }
            }
        }
        const double rdiff = diff / std::max(amax, 1e-30);
        if (shape_ok && diff > 0 && rdiff <= 1e-5)
        {
            printf("prec\tmw\t%s\trdiff=%.3g\n", c.id.c_str(), rdiff);
            nok++;
        }
        else if (!shape_ok || diff > 0)
        {
            // show which param lines differ
            FILE* fp = fopen(pp.c_str(), "rb");
            char line[4096] = {0};
            std::string saved;
            while (fp && fgets(line, sizeof(line), fp))
                if (strncmp(line, c.spec->type.c_str(), c.spec->type.size()) == 0) saved = line;
            if (fp) fclose(fp);
            if (!saved.empty() && saved[saved.size() - 1] == '\n') saved.erase(saved.size() - 1);
            // which side is wrong: both against the naive layer, and the original model again
            hunt::set_poison(hunt::POISON_OFF);
            std::vector<ncnn::Mat> ref, out_a2;
            std::string e2;
            double na = -1, nb = -1, na2 = -1;
            if (hunt::run_naive(c.spec->type, d, 0, ref, e2) == 0)
            {
                na = hunt::compare(out_a, ref, 0).nerr;
                nb = hunt::compare(out_b, ref, 0).nerr;
            }
            {
                if (poison > 0) hunt::set_poison(poison);
                ncnn::Net a2;
                a2.opt = a.opt;
                if (a2.load_param_mem(param.c_str()) == 0 && a2.load_model(membin) >= 0 && run_net(a2, d, out_a2, c.spec->outs) == 0 && !ref.empty())
                    na2 = hunt::compare(out_a2, ref, 0).nerr;
                hunt::set_poison(hunt::POISON_OFF);
            }
            printf("FAIL\tmw\t%s\tnerr=%.3g\tshape_ok=%d\tnerr_a=%.3g\tnerr_b=%.3g\tnerr_a2=%.3g\tsaved=%s\n", c.id.c_str(), rdiff, shape_ok ? 1 : 0, na, nb, na2, saved.c_str());
            nfail++;
        }
        else
        {
            if (getenv("HUNT_MW_REF"))
            {
                // also check the original model against the naive layer (lead 6)
                hunt::set_poison(hunt::POISON_OFF);
                std::vector<ncnn::Mat> ref;
                std::string e2;
                double na = -1;
                if (hunt::run_naive(c.spec->type, d, 0, ref, e2) == 0) na = hunt::compare(out_a, ref, 0).nerr;
                printf("ok\tmw\t%s\tnerr_a=%.3g\n", c.id.c_str(), na);
            }
            else
                printf("ok\tmw\t%s\n", c.id.c_str());
            nok++;
        }
        hunt::set_poison(hunt::POISON_OFF);
        fflush(stdout);
    }
    printf("SUMMARY\tmwround\tok=%d\tfail=%d\terr=%d\n", nok, nfail, nerr);
    printf("DONE\tfail=%d\n", nfail);
    return 0;
}
