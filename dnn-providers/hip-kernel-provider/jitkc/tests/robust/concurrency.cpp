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
//   shared   one jitkc_context and one set of jitkc_kernel handles for all threads
//   separate a jitkc_context and freshly loaded kernels per thread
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
    jitkc_status status = JITKC_OK;
    std::vector<uint8_t> bytes;
    std::string key, metadata, diag;
};

std::string readText(const std::string& p)
{
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

jitkc_status loadJobKernel(jitkc_context* ctx, const Job& j, jitkc_kernel** k, std::string& diag)
{
    jitkc_diag* d = nullptr;
    jitkc_status s;
    if(j.inject.empty())
        s = jitkc_kernel_load_file(ctx, j.desc.c_str(), k, &d);
    else
    {
        std::string desc = readText(j.desc);
        fs::path dir = fs::path(j.desc).parent_path();
        std::string kname = dir.filename().string() + ".jitkc";
        std::string text = readText((dir / kname).string());
        size_t at = text.find("code:\n");
        text.insert(at + 6, "  " + j.inject + "\n");
        s = jitkc_kernel_load(ctx, desc.c_str(), text.c_str(), k, &d);
    }
    if(d)
    {
        diag = jitkc_diag_message(d);
        jitkc_diag_destroy(d);
    }
    return s;
}

Result compileJob(jitkc_context* ctx, const jitkc_kernel* k, const Job& j)
{
    Result r;
    jitkc_knobs* kn = nullptr;
    jitkc_knobs_create(k, &kn);
    jitkc_compile_options o{
        sizeof(jitkc_compile_options), 0, j.fusion.empty() ? nullptr : j.fusion.c_str()};
    jitkc_artifact* a = nullptr;
    jitkc_diag* d = nullptr;
    r.status = jitkc_compile(ctx, k, kn, j.target.c_str(), &o, &a, &d);
    if(d)
    {
        r.diag = jitkc_diag_message(d);
        jitkc_diag_destroy(d);
    }
    if(r.status == JITKC_OK)
    {
        const void* p = nullptr;
        size_t n = 0;
        jitkc_artifact_code_object(a, &p, &n);
        r.bytes.assign(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
        r.key = jitkc_artifact_key(a);
        r.metadata = jitkc_artifact_metadata_json(a);
        jitkc_artifact_destroy(a);
    }
    jitkc_knobs_destroy(kn);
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
    std::string kdir = argv[1];
    int threads = argc > 2 ? std::atoi(argv[2]) : 8;
    int rounds = argc > 3 ? std::atoi(argv[3]) : 3;

    std::vector<Job> jobs;
    std::vector<std::string> descs;
    for(const auto& e : fs::directory_iterator(kdir))
        for(const auto& f : fs::directory_iterator(e.path()))
            if(f.path().string().size() > 10 && f.path().string().ends_with(".jitkcd.json"))
                descs.push_back(f.path().string());
    std::sort(descs.begin(), descs.end());
    for(const std::string& d : descs)
        for(const char* t : {"gfx1151", "gfx942", "gfx1201"})
            jobs.push_back({d, t, "", "", fs::path(d).filename().string() + "@" + t});
    std::string va = kdir + "/vadd/vadd.jitkcd.json";
    std::string conv = kdir + "/stencil2d/stencil2d.jitkcd.json";
    jobs.push_back({va,
                    "gfx1151",
                    R"({"schema":"jitkc.fusion/v0","hooks":{"c":[{"op":"relu"}]}})",
                    "",
                    "vadd+relu"});
    jobs.push_back(
        {conv,
         "gfx1151",
         R"({"schema":"jitkc.fusion/v0","params":[{"name":"scale","type":"ptr<f32,global>"}],)"
         R"("hooks":{"y":[{"op":"mul","rhs":{"param":"scale","index":["k"]}},{"op":"gelu"}]}})",
         "",
         "stencil+scale+gelu"});
    // Failure paths run concurrently too: Lua error, budget, intrinsic table, LLVM fatal error.
    jobs.push_back({va, "gfx1151", "", "error('boom')", "lua-error"});
    jobs.push_back({va, "gfx1151", "", "for i = 1, 1e9 do end", "lua-budget"});
    jobs.push_back({va,
                    "gfx90a",
                    "",
                    "jitkc.intrinsic('llvm.amdgcn.permlane64.i32', 'i32', 1)",
                    "intrinsic-table"});
    jobs.push_back({va, "gfx1151", "", "jitkc.fn_attr('amdgpu-num-vgpr', '1')", "regalloc-error"});

    // Baseline: one thread, one context.
    jitkc_context* base = nullptr;
    jitkc_context_create(nullptr, &base);
    std::vector<Result> want(jobs.size());
    std::vector<jitkc_kernel*> shared(jobs.size(), nullptr);
    auto t0 = std::chrono::steady_clock::now();
    for(size_t i = 0; i < jobs.size(); ++i)
    {
        std::string diag;
        if(loadJobKernel(base, jobs[i], &shared[i], diag) != JITKC_OK)
        {
            std::fprintf(stderr, "cannot load %s: %s\n", jobs[i].label.c_str(), diag.c_str());
            return 1;
        }
        want[i] = compileJob(base, shared[i], jobs[i]);
    }
    double baseS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int okJobs = 0;
    for(const Result& r : want)
        okJobs += r.status == JITKC_OK;
    std::printf("baseline: %zu jobs (%d compile, %zu fail by design) in %.2f s on one thread\n",
                jobs.size(),
                okJobs,
                jobs.size() - okJobs,
                baseS);

    int failures = 0;
    for(const char* mode : {"shared", "separate", "cache"})
    {
        jitkc_context* sharedCtx = nullptr;
        if(std::strcmp(mode, "cache"))
            jitkc_artifact_cache_clear(); // shared / separate: concurrent compiles of the same keys, then hits
        jitkc_context_create(nullptr, &sharedCtx);
        std::atomic<int> mismatches{0}, done{0};
        std::mutex printMu;
        auto t1 = std::chrono::steady_clock::now();
        std::vector<std::thread> pool;
        for(int t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                jitkc_context* ctx = sharedCtx;
                std::vector<jitkc_kernel*> own(jobs.size(), nullptr);
                if(!std::strcmp(mode, "separate"))
                {
                    jitkc_context_create(nullptr, &ctx);
                    for(size_t i = 0; i < jobs.size(); ++i)
                    {
                        std::string d;
                        loadJobKernel(ctx, jobs[i], &own[i], d);
                    }
                }
                for(int r = 0; r < rounds; ++r)
                    for(size_t n = 0; n < jobs.size(); ++n)
                    {
                        size_t i = (n + size_t(t) * 7 + size_t(r) * 3) % jobs.size();
                        const jitkc_kernel* k = own[i] ? own[i] : shared[i];
                        Result got = compileJob(ctx, k, jobs[i]);
                        ++done;
                        if(!same(got, want[i]))
                        {
                            ++mismatches;
                            std::lock_guard<std::mutex> lock(printMu);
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
                for(jitkc_kernel* k : own)
                    jitkc_kernel_destroy(k);
                if(ctx != sharedCtx)
                    jitkc_context_destroy(ctx);
            });
        for(auto& th : pool)
            th.join();
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::printf("%-8s %d threads x %d rounds: %d compiles in %.2f s, %d mismatches\n",
                    mode,
                    threads,
                    rounds,
                    done.load(),
                    s,
                    mismatches.load());
        failures += mismatches;
        jitkc_context_destroy(sharedCtx);
    }
    for(jitkc_kernel* k : shared)
        jitkc_kernel_destroy(k);
    jitkc_context_destroy(base);
    std::printf(
        failures
            ? "FAIL\n"
            : "PASS: every concurrent artifact is byte-identical to the single-thread baseline\n");
    return failures ? 1 : 0;
}
