// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// A4 stress test: concurrent compiles must give the same bytes as one thread (RFC 0023 A4).
//
//   jitkc_robust_concurrency <kernels-dir> [threads=8] [rounds=3]
//
// Builds a job list (every kernel in <kernels-dir> with default knobs on a few targets, fused
// variants, and jobs that fail in the Lua front end, the intrinsic table and LLVM's fatal-error
// path), compiles it once on one thread as the baseline, then runs it from N threads in three
// modes, comparing every artifact's code object, key and metadata with the baseline:
//   shared   one jitkcContext_t and one set of jitkcKernel_t handles for all threads
//   separate a jitkcContext_t and freshly loaded kernels per thread
//   cache    one context, the in-process artifact cache warm (concurrent readers; shared/separate start cold)
// Each thread walks the job list from a different offset so different kernels overlap in time.
// CPU only; run it under `nice taskset -c 0,1` on a shared machine.
#include "jitkc/jitkc.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;

namespace
{

struct Job
{
    std::string desc; // descriptor path
    std::string target;
    std::string fusion; // "" = unfused
    std::string inject; // Lua line injected at the top of the code section ("" = none)
    std::string label;
};

struct Result
{
    jitkcStatus_t status = JITKC_STATUS_SUCCESS;
    std::vector<uint8_t> bytes;
    std::string key, metadata, diag;
};

std::string readText(const std::string& p)
{
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

jitkcStatus_t loadJobKernel(jitkcContext_t* ctx, const Job& j, jitkcKernel_t** k, std::string& diag)
{
    jitkcDiag_t* d = nullptr;
    jitkcStatus_t s;
    if(j.inject.empty())
    {
        s = jitkcKernelLoadFile(ctx, j.desc.c_str(), k, &d);
    }
    else
    {
        const std::string desc = readText(j.desc);
        const fs::path dir = fs::path(j.desc).parent_path();
        const std::string kname = dir.filename().string() + ".jitkc";
        std::string text = readText((dir / kname).string());
        const size_t at = text.find("code:\n");
        text.insert(at + 6, "  " + j.inject + "\n");
        s = jitkcKernelLoad(ctx, desc.c_str(), text.c_str(), k, &d);
    }
    if(d != nullptr)
    {
        diag = jitkcDiagMessage(d);
        jitkcDiagDestroy(d);
    }
    return s;
}

Result compileJob(jitkcContext_t* ctx, const jitkcKernel_t* k, const Job& j)
{
    Result r;
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(k, &kn);
    const jitkcCompileOptions_t o{.structSize = sizeof(jitkcCompileOptions_t),
                                  .emit = 0,
                                  .fusionJson = j.fusion.empty() ? nullptr : j.fusion.c_str()};
    jitkcArtifact_t* a = nullptr;
    jitkcDiag_t* d = nullptr;
    r.status = jitkcCompile(ctx, k, kn, j.target.c_str(), &o, &a, &d);
    if(d != nullptr)
    {
        r.diag = jitkcDiagMessage(d);
        jitkcDiagDestroy(d);
    }
    if(r.status == JITKC_STATUS_SUCCESS)
    {
        const void* p = nullptr;
        size_t n = 0;
        jitkcArtifactCodeObject(a, &p, &n);
        r.bytes.assign(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
        r.key = jitkcArtifactKey(a);
        r.metadata = jitkcArtifactMetadataJson(a);
        jitkcArtifactDestroy(a);
    }
    jitkcKnobsDestroy(kn);
    return r;
}

bool same(const Result& a, const Result& b)
{
    // A failed job must fail the same way; the diagnostic text must match too (no torn state).
    return a.status == b.status && a.bytes == b.bytes && a.key == b.key && a.metadata == b.metadata
           && a.diag == b.diag;
}

} // namespace

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        std::fprintf(stderr, "usage: %s <kernels-dir> [threads=8] [rounds=3]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int threads = argc > 2 ? std::atoi(argv[2]) : 8;
    int rounds = argc > 3 ? std::atoi(argv[3]) : 3;

    std::vector<Job> jobs;
    std::vector<std::string> descs;
    for(const auto& e : fs::directory_iterator(kdir))
    {
        for(const auto& f : fs::directory_iterator(e.path()))
        {
            if(f.path().string().size() > 10 && f.path().string().ends_with(".jitkcd.json"))
            {
                descs.push_back(f.path().string());
            }
        }
    }
    std::ranges::sort(descs);
    for(const std::string& d : descs)
    {
        for(const char* t : {"gfx1151", "gfx942", "gfx1201"})
        {
            jobs.push_back({.desc = d,
                            .target = t,
                            .fusion = "",
                            .inject = "",
                            .label = fs::path(d).filename().string() + "@" + t});
        }
    }
    const std::string va = kdir + "/vadd/vadd.jitkcd.json";
    const std::string conv = kdir + "/stencil2d/stencil2d.jitkcd.json";
    jobs.push_back({.desc = va,
                    .target = "gfx1151",
                    .fusion = R"({"schema":"jitkc.fusion/v0","hooks":{"c":[{"op":"relu"}]}})",
                    .inject = "",
                    .label = "vadd+relu"});
    jobs.push_back(
        {.desc = conv,
         .target = "gfx1151",
         .fusion
         = R"({"schema":"jitkc.fusion/v0","params":[{"name":"scale","type":"ptr<f32,global>"}],)"
           R"("hooks":{"y":[{"op":"mul","rhs":{"param":"scale","index":["k"]}},{"op":"gelu"}]}})",
         .inject = "",
         .label = "stencil+scale+gelu"});
    // Failure paths run concurrently too: Lua error, budget, intrinsic table, LLVM fatal error.
    jobs.push_back({.desc = va,
                    .target = "gfx1151",
                    .fusion = "",
                    .inject = "error('boom')",
                    .label = "lua-error"});
    jobs.push_back({.desc = va,
                    .target = "gfx1151",
                    .fusion = "",
                    .inject = "for i = 1, 1e9 do end",
                    .label = "lua-budget"});
    jobs.push_back({.desc = va,
                    .target = "gfx90a",
                    .fusion = "",
                    .inject = "jitkc.intrinsic('llvm.amdgcn.permlane64.i32', 'i32', 1)",
                    .label = "intrinsic-table"});
    jobs.push_back({.desc = va,
                    .target = "gfx1151",
                    .fusion = "",
                    .inject = "jitkc.fn_attr('amdgpu-num-vgpr', '1')",
                    .label = "regalloc-error"});

    // Baseline: one thread, one context.
    jitkcContext_t* base = nullptr;
    jitkcContextCreate(nullptr, &base);
    std::vector<Result> want(jobs.size());
    std::vector<jitkcKernel_t*> shared(jobs.size(), nullptr);
    const auto t0 = std::chrono::steady_clock::now();
    for(size_t i = 0; i < jobs.size(); ++i)
    {
        std::string diag;
        if(loadJobKernel(base, jobs[i], &shared[i], diag) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "cannot load %s: %s\n", jobs[i].label.c_str(), diag.c_str());
            return 1;
        }
        want[i] = compileJob(base, shared[i], jobs[i]);
    }
    const double baseS
        = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int okJobs = 0;
    for(const Result& r : want)
    {
        okJobs += static_cast<int>(r.status == JITKC_STATUS_SUCCESS);
    }
    std::printf("baseline: %zu jobs (%d compile, %zu fail by design) in %.2f s on one thread\n",
                jobs.size(),
                okJobs,
                jobs.size() - okJobs,
                baseS);

    int failures = 0;
    for(const char* mode : {"shared", "separate", "cache"})
    {
        jitkcContext_t* sharedCtx = nullptr;
        if(std::strcmp(mode, "cache") != 0)
        {
            jitkcArtifactCacheClear(); // shared / separate: concurrent compiles of the same keys, then hits
        }
        jitkcContextCreate(nullptr, &sharedCtx);
        std::atomic<int> mismatches{0};
        std::atomic<int> done{0};
        std::mutex printMu;
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(std::max(threads, 0)));
        for(int t = 0; t < threads; ++t)
        {
            pool.emplace_back([&, t] {
                jitkcContext_t* ctx = sharedCtx;
                std::vector<jitkcKernel_t*> own(jobs.size(), nullptr);
                if(!std::strcmp(mode, "separate"))
                {
                    jitkcContextCreate(nullptr, &ctx);
                    for(size_t i = 0; i < jobs.size(); ++i)
                    {
                        std::string d;
                        loadJobKernel(ctx, jobs[i], &own[i], d);
                    }
                }
                for(int r = 0; r < rounds; ++r)
                {
                    for(size_t n = 0; n < jobs.size(); ++n)
                    {
                        const size_t i = (n + size_t(t) * 7 + size_t(r) * 3) % jobs.size();
                        const jitkcKernel_t* k = own[i] ? own[i] : shared[i];
                        const Result got = compileJob(ctx, k, jobs[i]);
                        ++done;
                        if(!same(got, want[i]))
                        {
                            ++mismatches;
                            const std::lock_guard<std::mutex> lock(printMu);
                            std::printf("  MISMATCH %s thread %d job %s: status %d vs %d, %zu vs "
                                        "%zu bytes, key %s vs %s\n    %s\n",
                                        mode,
                                        t,
                                        jobs[i].label.c_str(),
                                        got.status,
                                        want[i].status,
                                        got.bytes.size(),
                                        want[i].bytes.size(),
                                        got.key.c_str(),
                                        want[i].key.c_str(),
                                        got.diag.substr(0, 200).c_str());
                        }
                    }
                }
                for(jitkcKernel_t* k : own)
                {
                    jitkcKernelDestroy(k);
                }
                if(ctx != sharedCtx)
                {
                    jitkcContextDestroy(ctx);
                }
            });
        }
        for(auto& th : pool)
        {
            th.join();
        }
        const double s
            = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::printf("%-8s %d threads x %d rounds: %d compiles in %.2f s, %d mismatches\n",
                    mode,
                    threads,
                    rounds,
                    done.load(),
                    s,
                    mismatches.load());
        failures += mismatches;
        jitkcContextDestroy(sharedCtx);
    }
    for(jitkcKernel_t* k : shared)
    {
        jitkcKernelDestroy(k);
    }
    jitkcContextDestroy(base);
    std::printf(
        (failures != 0)
            ? "FAIL\n"
            : "PASS: every concurrent artifact is byte-identical to the single-thread baseline\n");
    return (failures != 0) ? 1 : 0;
}
