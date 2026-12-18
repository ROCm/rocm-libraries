// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The kernel tree example's GPU test: jitkc's test kernel rownorm (tests/kernels/rownorm, an RMSNorm) through the
// public C API (JIT), across dtypes and knob variants, unfused and with an epilogue fusion request
// (y = relu(rmsnorm(x) * scale[col])), against a CPU reference. It builds through the jitkc package interface only
// (jitkc::jitkc, jitkc::test_support), as a test in any kernel tree does.
#include "common/error_budget.h"
#include "jitkc/jitkc.h"

#include <hip/hip_runtime_api.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "common/test_util.h"

using namespace jitkc_test;

namespace
{

const char* kFusion = R"JSON({"schema": "jitkc.fusion/v0",
  "params": [{"name": "scale", "type": "ptr<f32,global>", "readonly": true}],
  "hooks": {"y": [{"op": "mul", "rhs": {"param": "scale", "index": ["col"]}}, {"op": "relu"}]}})JSON";

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "tests/kernels";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    jitkc_test::requireJit(ctx, "test_rownorm");
    jitkcKernel_t* k;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, (root + "/rownorm/rownorm.jitkcd.json").c_str(), &k, &d)
       != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    struct Case
    {
        std::string dt;
        int block, vec;
        bool fused;
    };
    const std::vector<Case> cases = {{.dt = "f16", .block = 256, .vec = 4, .fused = false},
                                     {.dt = "bf16", .block = 256, .vec = 8, .fused = false},
                                     {.dt = "f32", .block = 128, .vec = 4, .fused = false},
                                     {.dt = "f16", .block = 64, .vec = 1, .fused = false},
                                     {.dt = "bf16", .block = 512, .vec = 8, .fused = true},
                                     {.dt = "f32", .block = 256, .vec = 2, .fused = true}};
    const int rows = 37;
    const int cols = 4096 + 64;
    const float eps = 1e-5f;
    int failures = 0;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-2.f, 2.f);
    for(const Case& c : cases)
    {
        jitkcKnobs_t* kn;
        jitkcKnobsCreate(k, &kn);
        KNOB_OK(jitkcKnobsSetEnum(kn, "dtype", c.dt.c_str(), nullptr));
        KNOB_OK(jitkcKnobsSetInt(kn, "block", c.block, nullptr));
        KNOB_OK(jitkcKnobsSetInt(kn, "vec", c.vec, nullptr));
        jitkcArtifact_t* art = nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                         .emit = 0,
                                         .fusionJson = c.fused ? kFusion : nullptr};
        const jitkcStatus_t s = jitkcCompile(ctx, k, kn, target.c_str(), &opts, &art, &d);
        const double ms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                  .count();
        if(s != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "compile %s: %s\n", c.dt.c_str(), jitkcDiagMessage(d));
            return 1;
        }
        Buf x(c.dt, size_t(rows) * cols);
        Buf g(c.dt, cols);
        Buf y(c.dt, size_t(rows) * cols);
        Buf scale("f32", cols);
        for(size_t i = 0; i < x.n; ++i)
        {
            x.set(i, u(rng));
        }
        for(size_t i = 0; i < g.n; ++i)
        {
            g.set(i, u(rng));
        }
        for(size_t i = 0; i < scale.n; ++i)
        {
            scale.set(i, u(rng));
        }
        x.up();
        g.up();
        scale.up();
        jitkcArgs_t* a;
        jitkcArgsCreate(&a);
        jitkcArgsSetPtr(a, "x", x.dev);
        jitkcArgsSetPtr(a, "gamma", g.dev);
        jitkcArgsSetPtr(a, "y", y.dev);
        jitkcArgsSetPtr(a, "scale", scale.dev);
        jitkcArgsSetInt(a, "rows", rows);
        jitkcArgsSetInt(a, "cols", cols);
        jitkcArgsSetFloat(a, "eps", eps);
        if(jitkcArtifactCheckArgs(art, a, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "check: %s\n", jitkcDiagMessage(d));
            return 1;
        }
        size_t ks;
        jitkcArtifactPackKernargs(art, a, nullptr, 0, &ks, nullptr);
        std::vector<uint8_t> kbuf(ks);
        jitkcArtifactPackKernargs(art, a, kbuf.data(), ks, &ks, nullptr);
        std::array<uint32_t, 3> grid{};
        std::array<uint32_t, 3> block{};
        uint32_t lds;
        jitkcArtifactLaunchDims(art, a, grid.data(), block.data(), &lds, nullptr);
        const void* co;
        size_t cosz;
        jitkcArtifactCodeObject(art, &co, &cosz);
        hipModule_t mod;
        hipFunction_t fn;
        HIP_OK(hipModuleLoadData(&mod, co));
        HIP_OK(hipModuleGetFunction(&fn, mod, jitkcArtifactSymbol(art)));
        std::array<void*, 5> cfg = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                    kbuf.data(),
                                    HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                    &ks,
                                    HIP_LAUNCH_PARAM_END};
        HIP_OK(hipModuleLaunchKernel(fn,
                                     grid[0],
                                     grid[1],
                                     grid[2],
                                     block[0],
                                     block[1],
                                     block[2],
                                     lds,
                                     nullptr,
                                     nullptr,
                                     cfg.data()));
        HIP_OK(hipDeviceSynchronize());
        y.down();
        double maxErr = 0;
        // Tolerance policy norm/<dt> scaled by cols (kb/policy/tolerances.md).
        const double tol = jitkc_test::policy::ErrorBudget(
                               jitkc_test::policy::tolerance(
                                   root + "/rownorm/rownorm.jitkcd.json", "norm", c.dt, cols))
                               .limit();
        bool ok = true;
        for(int r = 0; r < rows; ++r)
        {
            double ss = 0;
            for(int j = 0; j < cols; ++j)
            {
                ss += double(x.get(size_t(r) * cols + j)) * x.get(size_t(r) * cols + j);
            }
            const double inv = 1.0 / std::sqrt(ss / cols + eps);
            for(int j = 0; j < cols; ++j)
            {
                double ref = x.get(size_t(r) * cols + j) * inv * g.get(j);
                if(c.fused)
                {
                    ref = std::max(0.0, ref * scale.get(j));
                }
                const double got = y.get(size_t(r) * cols + j);
                const double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
                maxErr = jitkc_test::policy::maxErr(maxErr, err);
                if(!(err <= tol))
                {
                    ok = false;
                }
            }
        }
        std::printf("rownorm %-4s block=%-4d vec=%d %-7s compile %6.1f ms  max rel err %.2e  %s\n",
                    c.dt.c_str(),
                    c.block,
                    c.vec,
                    c.fused ? "fused" : "unfused",
                    ms,
                    maxErr,
                    ok ? "PASS" : "FAIL");
        failures += static_cast<int>(!ok);
        (void)hipModuleUnload(mod);
        jitkcArgsDestroy(a);
        jitkcArtifactDestroy(art);
        jitkcKnobsDestroy(kn);
    }
    // Applicability: cols not divisible by vec is refused before launch.
    {
        jitkcKnobs_t* kn;
        jitkcKnobsCreate(k, &kn);
        KNOB_OK(jitkcKnobsSetInt(kn, "vec", 8, nullptr));
        jitkcArtifact_t* art;
        jitkcCompile(ctx, k, kn, target.c_str(), nullptr, &art, nullptr);
        jitkcArgs_t* a;
        jitkcArgsCreate(&a);
        for(const char* p : {"x", "gamma", "y"})
        {
            jitkcArgsSetPtr(a, p, nullptr);
        }
        jitkcArgsSetInt(a, "rows", 4);
        jitkcArgsSetInt(a, "cols", 1001);
        jitkcArgsSetFloat(a, "eps", eps);
        const jitkcStatus_t s = jitkcArtifactCheckArgs(art, a, &d);
        std::printf("applicability cols=1001 vec=8: %s (%s)\n",
                    s == JITKC_STATUS_UNSUPPORTED ? "refused as expected" : "NOT refused",
                    s != JITKC_STATUS_SUCCESS ? jitkcDiagMessage(d) : "");
        failures += static_cast<int>(s != JITKC_STATUS_UNSUPPORTED);
    }
    // A knob outside its domain or violating a constraint never reaches codegen.
    {
        jitkcKnobs_t* kn;
        jitkcKnobsCreate(k, &kn);
        KNOB_OK(jitkcKnobsSetEnum(kn, "dtype", "f32", nullptr));
        KNOB_OK(jitkcKnobsSetInt(kn, "vec", 8, nullptr));
        const jitkcStatus_t s = jitkcCheck(k, kn, target.c_str(), &d);
        std::printf("constraint dtype=f32 vec=8: %s (%s)\n",
                    s == JITKC_STATUS_UNSUPPORTED ? "refused as expected" : "NOT refused",
                    s != JITKC_STATUS_SUCCESS ? jitkcDiagMessage(d) : "");
        failures += static_cast<int>(s != JITKC_STATUS_UNSUPPORTED);
    }
    std::printf("%s\n", (failures != 0) ? "FAILED" : "ALL PASS");
    return static_cast<int>(failures != 0);
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        return runTest(argc, argv);
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
    }
    catch(...)
    {
        std::fprintf(stderr, "error: unknown exception\n");
    }
    return 1;
}
