// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// Plain mutation loop for LLVMFuzzerTestOneInput targets when libFuzzer is not available
// (gcc + ASan in WSL). Not coverage guided: it mutates seed files with byte and token level
// edits that suit ncnn's text param format (numbers replaced by boundary values, tokens
// duplicated or dropped, array lengths changed).
//
// usage: fuzz_xxx [-runs=N] [-seed=N] [-max_len=N] [-crash=<file>] seed_file_or_dir...
// Before every run the current input is written to the -crash file (default hunt-fuzz-current.bin),
// so after a sanitizer abort that file is the reproducer. A single file argument with -runs=0
// just runs that file once.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#endif

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size);

static uint64_t g_rng = 88172645463325252ull;
static uint64_t rnd()
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}

static bool read_file(const std::string& path, std::vector<uint8_t>& out)
{
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp) return false;
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    out.resize(n > 0 ? n : 0);
    if (n > 0 && fread(&out[0], 1, n, fp) != (size_t)n) out.clear();
    fclose(fp);
    return true;
}

static void list_inputs(const std::string& path, std::vector<std::string>& files)
{
#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA((path + "\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE)
    {
        files.push_back(path);
        return;
    }
    do
    {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) files.push_back(path + "\\" + fd.cFileName);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR* dir = opendir(path.c_str());
    if (!dir)
    {
        files.push_back(path);
        return;
    }
    struct dirent* e;
    while ((e = readdir(dir)))
    {
        std::string f = path + "/" + e->d_name;
        struct stat st;
        if (stat(f.c_str(), &st) == 0 && S_ISREG(st.st_mode)) files.push_back(f);
    }
    closedir(dir);
#endif
}

static const char* const k_values[] = {"0", "-1", "1", "2", "3", "4", "7", "8", "16", "17", "255", "256", "65535", "65536", "2147483647", "-2147483648",
                                       "-233", "-234", "1e30", "-1e30", "nan", "inf", "0.5", "1073741824", "-23300", "-23301=3,1,2,3", "4294967295"};

static void mutate(std::vector<uint8_t>& d, size_t max_len)
{
    const int n_edits = 1 + (int)(rnd() % 4);
    for (int e = 0; e < n_edits; e++)
    {
        int op = (int)(rnd() % 8);
        if (d.empty()) op = 5;
        size_t pos = d.empty() ? 0 : rnd() % d.size();
        if (op == 0)
        {
            d[pos] ^= (uint8_t)(1u << (rnd() % 8));
        }
        else if (op == 1)
        {
            d[pos] = (uint8_t)rnd();
        }
        else if (op == 2 || op == 3)
        {
            // replace a number token with a boundary value
            size_t a = pos;
            while (a < d.size() && !(d[a] == '-' || (d[a] >= '0' && d[a] <= '9'))) a++;
            if (a >= d.size()) continue;
            size_t b = a + 1;
            while (b < d.size() && ((d[b] >= '0' && d[b] <= '9') || d[b] == '.' || d[b] == 'e')) b++;
            const char* v = k_values[rnd() % (sizeof(k_values) / sizeof(k_values[0]))];
            d.erase(d.begin() + a, d.begin() + b);
            d.insert(d.begin() + a, v, v + strlen(v));
        }
        else if (op == 4)
        {
            // drop a whitespace separated token
            size_t a = pos;
            while (a > 0 && d[a - 1] != ' ' && d[a - 1] != '\n') a--;
            size_t b = pos;
            while (b < d.size() && d[b] != ' ' && d[b] != '\n') b++;
            d.erase(d.begin() + a, d.begin() + b);
        }
        else if (op == 5)
        {
            // duplicate a chunk
            if (d.empty()) d.push_back('0');
            size_t len = 1 + rnd() % std::min((size_t)64, d.size());
            size_t a = rnd() % (d.size() - len + 1);
            std::vector<uint8_t> chunk(d.begin() + a, d.begin() + a + len);
            d.insert(d.begin() + (rnd() % (d.size() + 1)), chunk.begin(), chunk.end());
        }
        else if (op == 6)
        {
            // erase a chunk
            size_t len = 1 + rnd() % std::min((size_t)32, d.size());
            if (pos + len > d.size()) len = d.size() - pos;
            d.erase(d.begin() + pos, d.begin() + pos + len);
        }
        else
        {
            // overwrite 4 bytes with an interesting int (binary formats)
            static const uint32_t ints[] = {0, 1, 0xffffffffu, 0x7fffffffu, 0x80000000u, 0x01306B47u, 65535, 65536, 0x00010000u};
            if (d.size() < 4) continue;
            uint32_t v = ints[rnd() % (sizeof(ints) / sizeof(ints[0]))];
            size_t p = rnd() % (d.size() - 3);
            memcpy(&d[p], &v, 4);
        }
    }
    if (d.size() > max_len) d.resize(max_len);
}

int main(int argc, char** argv)
{
    long runs = 10000;
    size_t max_len = 1 << 20;
    std::string crash = "hunt-fuzz-current.bin";
    std::vector<std::string> files;
    for (int i = 1; i < argc; i++)
    {
        if (strncmp(argv[i], "-runs=", 6) == 0) runs = atol(argv[i] + 6);
        else if (strncmp(argv[i], "-seed=", 6) == 0) g_rng = 0x9e3779b97f4a7c15ull * (uint64_t)(atol(argv[i] + 6) + 1);
        else if (strncmp(argv[i], "-max_len=", 9) == 0) max_len = (size_t)atol(argv[i] + 9);
        else if (strncmp(argv[i], "-crash=", 7) == 0) crash = argv[i] + 7;
        else if (argv[i][0] == '-') fprintf(stderr, "ignoring %s\n", argv[i]);
        else
            list_inputs(argv[i], files);
    }
    std::vector<std::vector<uint8_t> > seeds;
    for (size_t i = 0; i < files.size(); i++)
    {
        std::vector<uint8_t> d;
        if (read_file(files[i], d)) seeds.push_back(d);
    }
    if (seeds.empty()) seeds.push_back(std::vector<uint8_t>());
    fprintf(stderr, "fuzz_driver: %d seeds, %ld runs\n", (int)seeds.size(), runs);

    for (size_t i = 0; i < seeds.size(); i++)
        LLVMFuzzerTestOneInput(seeds[i].empty() ? (const uint8_t*)"" : &seeds[i][0], seeds[i].size());

    for (long r = 0; r < runs; r++)
    {
        std::vector<uint8_t> d = seeds[rnd() % seeds.size()];
        mutate(d, max_len);
        FILE* fp = fopen(crash.c_str(), "wb");
        if (fp)
        {
            if (!d.empty()) fwrite(&d[0], 1, d.size(), fp);
            fclose(fp);
        }
        LLVMFuzzerTestOneInput(d.empty() ? (const uint8_t*)"" : &d[0], d.size());
        if ((r + 1) % 1000 == 0) fprintf(stderr, "fuzz_driver: %ld runs\n", r + 1);
    }
    remove(crash.c_str());
    fprintf(stderr, "fuzz_driver: done, no crash\n");
    return 0;
}
