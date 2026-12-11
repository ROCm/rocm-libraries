// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// LLVM option isolation: LLVM's command-line options are process-global, and other LLVM users in
// the process leave them changed (comgr, under the HIP runtime, leaves
// --amdhsa-code-object-version=5 behind after building its blit kernels). Every compile must still
// give the bytes it gives in a clean process.
//
//   jitkc_robust_option_isolation <kernels-dir>
//
// Compiles a few kernels (one with jitkc.llvm_option rows) cleanly, then again after polluting LLVM's
// options the way a host can, and after each other in mixed order; every code object must be
// byte-identical to its clean compile, and gfx11-generic must stay code object v6 (ELF ABI version 4).
#include "jitkc/jitkc.h"

#include <llvm-c/Support.h>

#include <array>
#include <cstdio>
#include <string>
#include <vector>

namespace
{

struct Job
{
    std::string desc, target;
};

bool compile(jitkcContext_t* ctx,
             const std::string& desc,
             const std::string& target,
             std::vector<uint8_t>& co,
             std::string& err)
{
    jitkcDiag_t* d = nullptr;
    jitkcKernel_t* k = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &k, &d) != JITKC_STATUS_SUCCESS)
    {
        err = jitkcDiagMessage(d);
        jitkcDiagDestroy(d);
        return false;
    }
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(k, &kn);
    jitkcArtifact_t* a = nullptr;
    const bool ok
        = jitkcCompile(ctx, k, kn, target.c_str(), nullptr, &a, &d) == JITKC_STATUS_SUCCESS;
    if(ok)
    {
        const void* p = nullptr;
        size_t n = 0;
        jitkcArtifactCodeObject(a, &p, &n);
        co.assign(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
        jitkcArtifactDestroy(a);
    }
    else
    {
        err = jitkcDiagMessage(d);
        jitkcDiagDestroy(d);
    }
    jitkcKnobsDestroy(kn);
    jitkcKernelDestroy(k);
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        std::fprintf(stderr, "usage: %s <kernels-dir>\n", argv[0]);
        return 2;
    }
    const std::string k = argv[1];
    const std::vector<Job> jobs = {
        {.desc = k + "/vadd/vadd.jitkcd.json", .target = "gfx11-generic"},
        {.desc = k + "/vadd/vadd.jitkcd.json", .target = "gfx1151"},
        {.desc = k + "/llvm_opts/llvm_opts.jitkcd.json",
         .target = "gfx11-generic"}, // sets jitkc.llvm_option rows
        {.desc = k + "/rownorm/rownorm.jitkcd.json", .target = "gfx12-generic"},
    };
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    std::vector<std::vector<uint8_t>> clean(jobs.size());
    std::string err;
    for(size_t i = 0; i < jobs.size(); ++i)
    {
        if(!compile(ctx, jobs[i].desc, jobs[i].target, clean[i], err))
        {
            std::printf("clean compile %s %s failed: %s\n",
                        jobs[i].desc.c_str(),
                        jobs[i].target.c_str(),
                        err.c_str());
            return 1;
        }
    }
    // What a host's other LLVM users leave behind (comgr's -mcode-object-version=5, a -mllvm option).
    const std::array<const char*, 4> pollute = {"host",
                                                "--amdhsa-code-object-version=5",
                                                "-enable-post-misched=false",
                                                "-lsr-drop-solution=true"};
    int bad = 0;
    for(int round = 0; round < 2; ++round)
    {
        for(size_t i = 0; i < jobs.size(); ++i)
        {
            if(round == 0)
            {
                LLVMParseCommandLineOptions(
                    static_cast<int>(pollute.size()), pollute.data(), nullptr);
            }
            std::vector<uint8_t> co;
            const size_t j
                = round == 0 ? i : jobs.size() - 1 - i; // round 1: reverse order, no pollution
            const bool ok = compile(ctx, jobs[j].desc, jobs[j].target, co, err);
            const bool same = ok && co == clean[j];
            const bool v6 = ok && co.size() > 8 && co[8] == 4;
            std::string verdict;
            if(!ok)
            {
                verdict = "FAILED: " + err;
            }
            else
            {
                verdict = same ? "identical" : "DIFFERS";
            }
            std::printf("%-6s %-40s %-14s %s%s\n",
                        round == 0 ? "dirty" : "mixed",
                        jobs[j].desc.substr(k.size()).c_str(),
                        jobs[j].target.c_str(),
                        verdict.c_str(),
                        v6 || !ok ? "" : "  NOT v6");
            bad += static_cast<int>(!same || !v6);
        }
    }
    jitkcContextDestroy(ctx);
    std::printf("%s\n", (bad != 0) ? "FAIL" : "PASS");
    return (bad != 0) ? 1 : 0;
}
