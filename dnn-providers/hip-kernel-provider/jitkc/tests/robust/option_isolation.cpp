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

#include <cstdio>
#include <string>
#include <vector>

namespace
{

struct Job
{
    std::string desc, target;
};

bool compile(jitkc_context* ctx,
             const std::string& desc,
             const std::string& target,
             std::vector<uint8_t>& co,
             std::string& err)
{
    jitkc_diag* d = nullptr;
    jitkc_kernel* k = nullptr;
    if(jitkc_kernel_load_file(ctx, desc.c_str(), &k, &d) != JITKC_OK)
    {
        err = jitkc_diag_message(d);
        jitkc_diag_destroy(d);
        return false;
    }
    jitkc_knobs* kn = nullptr;
    jitkc_knobs_create(k, &kn);
    jitkc_artifact* a = nullptr;
    bool ok = jitkc_compile(ctx, k, kn, target.c_str(), nullptr, &a, &d) == JITKC_OK;
    if(ok)
    {
        const void* p = nullptr;
        size_t n = 0;
        jitkc_artifact_code_object(a, &p, &n);
        co.assign(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
        jitkc_artifact_destroy(a);
    }
    else
    {
        err = jitkc_diag_message(d);
        jitkc_diag_destroy(d);
    }
    jitkc_knobs_destroy(kn);
    jitkc_kernel_destroy(k);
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
    const std::string K = argv[1];
    const std::vector<Job> jobs = {
        {K + "/vadd/vadd.jitkcd.json", "gfx11-generic"},
        {K + "/vadd/vadd.jitkcd.json", "gfx1151"},
        {K + "/llvm_opts/llvm_opts.jitkcd.json", "gfx11-generic"}, // sets jitkc.llvm_option rows
        {K + "/rownorm/rownorm.jitkcd.json", "gfx12-generic"},
    };
    jitkc_context* ctx = nullptr;
    jitkc_context_create(nullptr, &ctx);
    std::vector<std::vector<uint8_t>> clean(jobs.size());
    std::string err;
    for(size_t i = 0; i < jobs.size(); ++i)
        if(!compile(ctx, jobs[i].desc, jobs[i].target, clean[i], err))
        {
            std::printf("clean compile %s %s failed: %s\n",
                        jobs[i].desc.c_str(),
                        jobs[i].target.c_str(),
                        err.c_str());
            return 1;
        }
    // What a host's other LLVM users leave behind (comgr's -mcode-object-version=5, a -mllvm option).
    const char* pollute[] = {"host",
                             "--amdhsa-code-object-version=5",
                             "-enable-post-misched=false",
                             "-lsr-drop-solution=true"};
    int bad = 0;
    for(int round = 0; round < 2; ++round)
        for(size_t i = 0; i < jobs.size(); ++i)
        {
            if(round == 0)
                LLVMParseCommandLineOptions(4, pollute, nullptr);
            std::vector<uint8_t> co;
            const size_t j
                = round == 0 ? i : jobs.size() - 1 - i; // round 1: reverse order, no pollution
            bool ok = compile(ctx, jobs[j].desc, jobs[j].target, co, err);
            bool same = ok && co == clean[j];
            bool v6 = ok && co.size() > 8 && co[8] == 4;
            std::printf("%-6s %-40s %-14s %s%s\n",
                        round == 0 ? "dirty" : "mixed",
                        jobs[j].desc.substr(K.size()).c_str(),
                        jobs[j].target.c_str(),
                        ok ? (same ? "identical" : "DIFFERS") : ("FAILED: " + err).c_str(),
                        v6 || !ok ? "" : "  NOT v6");
            bad += !same || !v6;
        }
    jitkc_context_destroy(ctx);
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
