// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// LDS bank-conflict probe host: times lds_probe (one code object per access class, compiled ahead with jitkc) on
// every access pattern of the GPU's processor and writes one JSON line per pattern. HIP runtime only (no jitkc
// library), so the GPU node needs nothing but a ROCm runtime.
//
//   host <code-object dir> <patterns dir> <out.jsonl> [cls:pattern,...]
//
// <code-object dir>/<gfx>/manifest.txt: one line per class: "<cls> <file> <symbol> <kernarg bytes> <offset of
// out> <offset of addrs> <offset of iters> <wave size>". <patterns dir>/<gfx>.txt: kb/tools/jitkc_lds.py
// --gen-patterns. Per class: iters is calibrated on the first (lane-contiguous) pattern so one launch takes about
// 0.5 ms; before the first timed pattern the GPU runs about a second (clock ramp); every pattern gets 2 warm-up
// launches and 3 timed groups of 5 launches; the address check reads back
// workgroup 0's output; the contiguous pattern is timed again at the end of the class ("contig_end": drift).
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace
{
constexpr int THREADS = 256;
constexpr int TIMED_GROUPS = 3;
constexpr int LAUNCHES_PER_GROUP = 5;
constexpr float TARGET_MS = 0.5F;
constexpr float WARMUP_MS = 1000.0F;

void check(hipError_t e, const char* what, int line)
{
    if(e != hipSuccess)
    {
        std::fprintf(stderr, "host.cpp:%d: %s: %s\n", line, what, hipGetErrorString(e));
        std::exit(2);
    }
}
#define CHECK(x) check((x), #x, __LINE__)

struct ClassEntry
{
    std::string cls;
    std::string file;
    std::string symbol;
    size_t kernargBytes = 0;
    size_t offOut = 0;
    size_t offAddrs = 0;
    size_t offIters = 0;
    int wave = 0;
};

struct Pattern
{
    std::string cls;
    std::string name;
    std::vector<int> addrs;
};

struct Kernel
{
    hipFunction_t fn = nullptr;
    const ClassEntry* e = nullptr;
    std::vector<uint8_t> args;
};

std::string baseName(const char* arch)
{
    const std::string s(arch);
    return s.substr(0, s.find(':'));
}

// Mean time of one launch over n launches, in ms.
float launch(Kernel& k, void* out, void* addrs, int iters, int nwg, int n)
{
    std::memcpy(k.args.data() + k.e->offOut, static_cast<const void*>(&out), sizeof(void*));
    std::memcpy(k.args.data() + k.e->offAddrs, static_cast<const void*>(&addrs), sizeof(void*));
    std::memcpy(k.args.data() + k.e->offIters, &iters, sizeof(int));
    size_t sz = k.args.size();
    std::array<void*, 5> cfg = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                k.args.data(),
                                HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                &sz,
                                HIP_LAUNCH_PARAM_END};
    hipEvent_t e0 = nullptr;
    hipEvent_t e1 = nullptr;
    CHECK(hipEventCreate(&e0));
    CHECK(hipEventCreate(&e1));
    CHECK(hipEventRecord(e0, nullptr));
    for(int i = 0; i < n; ++i)
    {
        CHECK(
            hipModuleLaunchKernel(k.fn, nwg, 1, 1, THREADS, 1, 1, 0, nullptr, nullptr, cfg.data()));
    }
    CHECK(hipEventRecord(e1, nullptr));
    CHECK(hipEventSynchronize(e1));
    float ms = 0;
    CHECK(hipEventElapsedTime(&ms, e0, e1));
    CHECK(hipEventDestroy(e0));
    CHECK(hipEventDestroy(e1));
    return ms / static_cast<float>(n);
}

// Workgroup 0's output against the pattern: a read class sees its first dword's index (the LDS holds dword i = i),
// a write class its own lane + 1. Sub-dword classes (read_b8 / b16, write_b8 / b16) see the byte or 16-bit half at
// the lane's own address of that: byte k of dword i is (i >> 8k) & 0xff (reads), (lane + 1) truncated (writes). The
// transposing reads (read_tr*) move data between lanes: not checked.
const char* checkPattern(const Pattern& p, const std::vector<int>& got, int wave)
{
    if(p.cls.rfind("read_tr", 0) == 0)
    {
        return "n/a";
    }
    const bool write = p.cls.rfind("write", 0) == 0;
    const bool b8 = p.cls == "read_b8" || p.cls == "write_b8";
    const bool b16 = p.cls == "read_b16" || p.cls == "write_b16";
    const int mask = b8 ? 0xff : (b16 ? 0xffff : -1);
    for(int t = 0; t < THREADS; ++t)
    {
        const int lane = t % wave;
        const int a = p.addrs[static_cast<size_t>(lane)];
        int want = write ? lane + 1 : a / 4;
        if(b8 || b16)
        {
            want = write ? (lane + 1) & mask
                         : static_cast<int>((static_cast<unsigned>(a / 4) >> (8 * (a % 4))) & mask);
        }
        if(got[static_cast<size_t>(t)] != want)
        {
            return "FAIL";
        }
    }
    return "ok";
}

std::vector<ClassEntry> readManifest(const std::string& path)
{
    std::vector<ClassEntry> classes;
    std::ifstream mf(path);
    ClassEntry e;
    while(mf >> e.cls >> e.file >> e.symbol >> e.kernargBytes >> e.offOut >> e.offAddrs
          >> e.offIters >> e.wave)
    {
        classes.push_back(e);
    }
    return classes;
}

std::vector<Pattern> readPatterns(const std::string& path)
{
    std::vector<Pattern> pats;
    std::ifstream pf(path);
    std::string line;
    while(std::getline(pf, line))
    {
        if(line.empty() || line[0] == '#')
        {
            continue;
        }
        std::istringstream ls(line);
        Pattern p;
        ls >> p.cls >> p.name;
        int a = 0;
        while(ls >> a)
        {
            p.addrs.push_back(a);
        }
        pats.push_back(p);
    }
    return pats;
}
} // namespace

int main(int argc, char** argv)
{
    if(argc != 4 && argc != 5)
    {
        std::fprintf(stderr,
                     "usage: %s <code-object dir> <patterns dir> <out.jsonl> [cls:pattern,...]\n",
                     argv[0]);
        return 1;
    }
    const std::vector<std::string> args(argv + 1, argv + argc);
    // optional 4th argument: only these "cls:pattern" entries (e.g. one pattern a run under a counter profiler)
    std::vector<std::string> only;
    if(args.size() == 4)
    {
        std::stringstream ss(args[3]);
        std::string item;
        while(std::getline(ss, item, ','))
        {
            only.push_back(item);
        }
    }
    const auto selected = [&only](const Pattern& p) {
        return only.empty()
               || std::find(only.begin(), only.end(), p.cls + ":" + p.name) != only.end();
    };
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    const std::string gfx = baseName(prop.gcnArchName);
    const std::string coDir = args[0] + "/" + gfx;
    const std::vector<ClassEntry> classes = readManifest(coDir + "/manifest.txt");
    const std::vector<Pattern> pats = readPatterns(args[1] + "/" + gfx + ".txt");
    if(classes.empty() || pats.empty())
    {
        std::fprintf(stderr, "no code objects or no patterns for %s\n", gfx.c_str());
        return 1;
    }
    FILE* out = std::fopen(args[2].c_str(), "a");
    if(out == nullptr)
    {
        std::fprintf(stderr, "cannot open %s\n", args[2].c_str());
        return 1;
    }
    hipUUID uuid;
    std::array<char, 40> uuidText{};
    if(hipDeviceGetUuid(&uuid, 0) == hipSuccess)
    {
        for(size_t i = 0; i < 8; ++i)
        {
            std::snprintf(uuidText.data() + (2 * i),
                          3,
                          "%02x",
                          static_cast<unsigned>(static_cast<unsigned char>(uuid.bytes[i])));
        }
    }
    std::array<char, 16> date{};
    const std::time_t now = std::time(nullptr);
    std::strftime(date.data(), date.size(), "%Y-%m-%d", std::gmtime(&now));
    const int nwg = prop.multiProcessorCount * 8;
    std::fprintf(
        out,
        "{\"kind\":\"device\",\"target\":\"%s\",\"product\":\"%s\",\"cus\":%d,\"uuid\":\"%s\","
        "\"date\":\"%s\",\"nwg\":%d}\n",
        gfx.c_str(),
        static_cast<const char*>(prop.name),
        prop.multiProcessorCount,
        uuidText.data(),
        date.data(),
        nwg);
    std::fflush(out);

    void* dOut = nullptr;
    void* dAddrs = nullptr;
    CHECK(hipMalloc(&dOut, static_cast<size_t>(nwg) * THREADS * sizeof(int)));
    CHECK(hipMalloc(&dAddrs, 64 * sizeof(int)));
    std::vector<int> got(THREADS);
    int failures = 0;
    bool warmed = false;
    for(const auto& e : classes)
    {
        hipModule_t mod = nullptr;
        if(hipModuleLoad(&mod, (coDir + "/" + e.file).c_str()) != hipSuccess)
        {
            std::fprintf(stderr, "%s: cannot load %s\n", e.cls.c_str(), e.file.c_str());
            ++failures;
            continue;
        }
        Kernel k;
        k.e = &e;
        k.args.assign(e.kernargBytes, 0);
        CHECK(hipModuleGetFunction(&k.fn, mod, e.symbol.c_str()));
        int iters = 0;
        const Pattern* first = nullptr;
        const auto run = [&](const Pattern& p, const std::string& name) {
            if(static_cast<int>(p.addrs.size()) != e.wave)
            {
                std::fprintf(stderr,
                             "%s %s: %zu addresses for wave %d\n",
                             p.cls.c_str(),
                             name.c_str(),
                             p.addrs.size(),
                             e.wave);
                ++failures;
                return;
            }
            CHECK(hipMemcpy(dAddrs,
                            p.addrs.data(),
                            static_cast<size_t>(e.wave) * sizeof(int),
                            hipMemcpyHostToDevice));
            if(!warmed)
            {
                // the GPU's clocks ramp up over the first launches: run about a second before timing anything
                warmed = true;
                for(float spent = 0; spent < WARMUP_MS;)
                {
                    spent += 10.0F * launch(k, dOut, dAddrs, 256, nwg, 10);
                }
            }
            if(iters == 0)
            {
                launch(k, dOut, dAddrs, 32, nwg, 2);
                const float t = launch(k, dOut, dAddrs, 32, nwg, 3);
                iters = std::clamp(
                    static_cast<int>(32.0F * TARGET_MS / std::max(t, 1e-4F)), 16, 1 << 16);
            }
            launch(k, dOut, dAddrs, iters, nwg, 2);
            std::array<float, TIMED_GROUPS> ms{};
            for(float& m : ms)
            {
                m = launch(k, dOut, dAddrs, iters, nwg, LAUNCHES_PER_GROUP);
            }
            CHECK(hipMemcpy(got.data(), dOut, THREADS * sizeof(int), hipMemcpyDeviceToHost));
            const char* c = checkPattern(p, got, e.wave);
            if(std::strcmp(c, "FAIL") == 0)
            {
                ++failures;
            }
            std::fprintf(
                out,
                "{\"target\":\"%s\",\"cls\":\"%s\",\"pattern\":\"%s\",\"iters\":%d,\"nwg\":%d,"
                "\"ms\":[%.5f,%.5f,%.5f],\"check\":\"%s\"}\n",
                gfx.c_str(),
                p.cls.c_str(),
                name.c_str(),
                iters,
                nwg,
                static_cast<double>(ms[0]),
                static_cast<double>(ms[1]),
                static_cast<double>(ms[2]),
                c);
            std::fflush(out);
        };
        for(const auto& p : pats)
        {
            if(p.cls != e.cls || !selected(p))
            {
                continue;
            }
            if(first == nullptr)
            {
                first = &p;
            }
            run(p, p.name);
        }
        if(first != nullptr && only.empty())
        {
            run(*first, first->name + "_end");
        }
        CHECK(hipModuleUnload(mod));
    }
    CHECK(hipFree(dOut));
    CHECK(hipFree(dAddrs));
    std::fclose(out);
    std::printf("%s: %zu classes, %d failures\n", gfx.c_str(), classes.size(), failures);
    return failures != 0 ? 3 : 0;
}
