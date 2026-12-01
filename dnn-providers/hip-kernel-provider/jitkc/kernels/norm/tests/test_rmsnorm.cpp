// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// M1 gate: RMSNorm from kernels/rmsnorm (descriptor + Lua kernel file) through the public C API
// (JIT), across dtypes and knob variants, unfused and with an epilogue fusion request
// (y = relu(rmsnorm(x) * scale[col])). Checks against a CPU reference.
#include "common/error_budget.h"
#include "jitkc/jitkc.h"

#include <hip/hip_runtime_api.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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

} // namespace

int main(int argc, char** argv)
{
    std::string root = argc > 1 ? argv[1] : "kernels/norm";
    std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    jitkc_kernel* k;
    jitkc_diag* d = nullptr;
    if(jitkc_kernel_load_file(ctx, (root + "/rmsnorm/rmsnorm.jitkcd.json").c_str(), &k, &d)
       != JITKC_OK)
    {
        std::fprintf(stderr, "load: %s\n", jitkc_diag_message(d));
        return 1;
    }
    struct Case
    {
        std::string dt;
        int block, vec;
        bool fused;
    };
    std::vector<Case> cases = {{"f16", 256, 4, false},
                               {"bf16", 256, 8, false},
                               {"f32", 128, 4, false},
                               {"f16", 64, 1, false},
                               {"bf16", 512, 8, true},
                               {"f32", 256, 2, true}};
    const int rows = 37, cols = 4096 + 64;
    const float eps = 1e-5f;
    int failures = 0;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> U(-2.f, 2.f);
    for(const Case& c : cases)
    {
        jitkc_knobs* kn;
        jitkc_knobs_create(k, &kn);
        jitkc_knobs_set_enum(kn, "dtype", c.dt.c_str(), nullptr);
        jitkc_knobs_set_int(kn, "block", c.block, nullptr);
        jitkc_knobs_set_int(kn, "vec", c.vec, nullptr);
        jitkc_artifact* art = nullptr;
        auto t0 = std::chrono::steady_clock::now();
        jitkc_compile_options opts{sizeof(jitkc_compile_options), 0, c.fused ? kFusion : nullptr};
        jitkc_status s = jitkc_compile(ctx, k, kn, target.c_str(), &opts, &art, &d);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
        if(s != JITKC_OK)
        {
            std::fprintf(stderr, "compile %s: %s\n", c.dt.c_str(), jitkc_diag_message(d));
            return 1;
        }
        Buf x(c.dt, size_t(rows) * cols), g(c.dt, cols), y(c.dt, size_t(rows) * cols),
            scale("f32", cols);
        for(size_t i = 0; i < x.n; ++i)
            x.set(i, U(rng));
        for(size_t i = 0; i < g.n; ++i)
            g.set(i, U(rng));
        for(size_t i = 0; i < scale.n; ++i)
            scale.set(i, U(rng));
        x.up();
        g.up();
        scale.up();
        jitkc_args* a;
        jitkc_args_create(&a);
        jitkc_args_set_ptr(a, "x", x.dev);
        jitkc_args_set_ptr(a, "gamma", g.dev);
        jitkc_args_set_ptr(a, "y", y.dev);
        jitkc_args_set_ptr(a, "scale", scale.dev);
        jitkc_args_set_int(a, "rows", rows);
        jitkc_args_set_int(a, "cols", cols);
        jitkc_args_set_float(a, "eps", eps);
        if(jitkc_artifact_check_args(art, a, &d) != JITKC_OK)
        {
            std::fprintf(stderr, "check: %s\n", jitkc_diag_message(d));
            return 1;
        }
        size_t ks;
        jitkc_artifact_pack_kernargs(art, a, nullptr, 0, &ks, nullptr);
        std::vector<uint8_t> kbuf(ks);
        jitkc_artifact_pack_kernargs(art, a, kbuf.data(), ks, &ks, nullptr);
        uint32_t grid[3], block[3], lds;
        jitkc_artifact_launch_dims(art, a, grid, block, &lds, nullptr);
        const void* co;
        size_t cosz;
        jitkc_artifact_code_object(art, &co, &cosz);
        hipModule_t mod;
        hipFunction_t fn;
        HIP_OK(hipModuleLoadData(&mod, co));
        HIP_OK(hipModuleGetFunction(&fn, mod, jitkc_artifact_symbol(art)));
        void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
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
                                     cfg));
        HIP_OK(hipDeviceSynchronize());
        y.down();
        double maxErr = 0;
        // Tolerance policy norm/<dt> scaled by cols (kb/policy/tolerances.md).
        const double tol = jitkc_test::policy::ErrorBudget(
                               jitkc_test::policy::tolerance(
                                   root + "/rmsnorm/rmsnorm.jitkcd.json", "norm", c.dt, cols))
                               .limit();
        bool ok = true;
        for(int r = 0; r < rows; ++r)
        {
            double ss = 0;
            for(int j = 0; j < cols; ++j)
                ss += double(x.get(size_t(r) * cols + j)) * x.get(size_t(r) * cols + j);
            double inv = 1.0 / std::sqrt(ss / cols + eps);
            for(int j = 0; j < cols; ++j)
            {
                double ref = x.get(size_t(r) * cols + j) * inv * g.get(j);
                if(c.fused)
                    ref = std::max(0.0, ref * scale.get(j));
                double got = y.get(size_t(r) * cols + j);
                double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
                maxErr = std::max(maxErr, err);
                if(err > tol)
                    ok = false;
            }
        }
        std::printf("rmsnorm %-4s block=%-4d vec=%d %-7s compile %6.1f ms  max rel err %.2e  %s\n",
                    c.dt.c_str(),
                    c.block,
                    c.vec,
                    c.fused ? "fused" : "unfused",
                    ms,
                    maxErr,
                    ok ? "PASS" : "FAIL");
        failures += !ok;
        (void)hipModuleUnload(mod);
        jitkc_args_destroy(a);
        jitkc_artifact_destroy(art);
        jitkc_knobs_destroy(kn);
    }
    // Applicability: cols not divisible by vec is refused before launch.
    {
        jitkc_knobs* kn;
        jitkc_knobs_create(k, &kn);
        jitkc_knobs_set_int(kn, "vec", 8, nullptr);
        jitkc_artifact* art;
        jitkc_compile(ctx, k, kn, target.c_str(), nullptr, &art, nullptr);
        jitkc_args* a;
        jitkc_args_create(&a);
        for(const char* p : {"x", "gamma", "y"})
            jitkc_args_set_ptr(a, p, nullptr);
        jitkc_args_set_int(a, "rows", 4);
        jitkc_args_set_int(a, "cols", 1001);
        jitkc_args_set_float(a, "eps", eps);
        jitkc_status s = jitkc_artifact_check_args(art, a, &d);
        std::printf("applicability cols=1001 vec=8: %s (%s)\n",
                    s == JITKC_ERROR_UNSUPPORTED ? "refused as expected" : "NOT refused",
                    s != JITKC_OK ? jitkc_diag_message(d) : "");
        failures += s != JITKC_ERROR_UNSUPPORTED;
    }
    // A knob outside its domain or violating a constraint never reaches codegen.
    {
        jitkc_knobs* kn;
        jitkc_knobs_create(k, &kn);
        jitkc_knobs_set_enum(kn, "dtype", "f32", nullptr);
        jitkc_knobs_set_int(kn, "vec", 8, nullptr);
        jitkc_status s = jitkc_check(k, kn, target.c_str(), &d);
        std::printf("constraint dtype=f32 vec=8: %s (%s)\n",
                    s == JITKC_ERROR_UNSUPPORTED ? "refused as expected" : "NOT refused",
                    s != JITKC_OK ? jitkc_diag_message(d) : "");
        failures += s != JITKC_ERROR_UNSUPPORTED;
    }
    std::printf("%s\n", failures ? "FAILED" : "ALL PASS");
    return failures != 0;
}
