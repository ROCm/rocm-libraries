// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// RFC 0023 fusion POC shape (F1-F3) on one NHWC conv template:
//   unfused; conv -> mul(scale[k]) (epilogue); mul(scale[c]) -> conv (prologue);
//   F2: prologue x*scale[c] + 1 (f(0) != 0) with padding, where padded taps must stay 0;
//   the vector prologue's three operand forms: contiguous along the vector axis (scale[c], one
//   vector load), lane-invariant (scale[n], one load + splat), strided (scale[2c], per-lane
//   gather), plus a vectorized unary op (silu).
// fp16 and bf16, against a CPU reference. All variants come from the same kernel file.
#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace jitkc_test;

namespace
{

struct Shape
{
    int n, h, w, c, k, r, s, stride, pad, dil;
    int p() const
    {
        return (h + 2 * pad - dil * (r - 1) - 1) / stride + 1;
    }
    int q() const
    {
        return (w + 2 * pad - dil * (s - 1) - 1) / stride + 1;
    }
};

enum class Fuse
{
    NONE,
    EPI_SCALE,
    PRO_SCALE,
    PRO_SCALE_ADD_ONE,
    PRO_BCAST_ADD_QUARTER, // x * scale[n] + 0.25: lane-invariant operand on a vector hook (F2 too)
    PRO_SILU_GATHER // silu(x) * scale[2c]: unary vector op, strided (gathered) operand
};

const char* fusionJson(Fuse f)
{
    switch(f)
    {
    case Fuse::NONE:
        return nullptr;
    case Fuse::EPI_SCALE:
        return R"JSON({"schema":"jitkc.fusion/v0","params":[{"name":"scale","type":"ptr<f32,global>"}],
          "hooks":{"y":[{"op":"mul","rhs":{"param":"scale","index":["k"]}}]}})JSON";
    case Fuse::PRO_SCALE:
        return R"JSON({"schema":"jitkc.fusion/v0","params":[{"name":"scale","type":"ptr<f32,global>"}],
          "hooks":{"x":[{"op":"mul","rhs":{"param":"scale","index":["c"]}}]}})JSON";
    case Fuse::PRO_SCALE_ADD_ONE:
        return R"JSON({"schema":"jitkc.fusion/v0","params":[{"name":"scale","type":"ptr<f32,global>"}],
          "hooks":{"x":[{"op":"mul","rhs":{"param":"scale","index":["c"]}},{"op":"add","rhs":1.0}]}})JSON";
    case Fuse::PRO_BCAST_ADD_QUARTER:
        return R"JSON({"schema":"jitkc.fusion/v0","params":[{"name":"scale","type":"ptr<f32,global>"}],
          "hooks":{"x":[{"op":"mul","rhs":{"param":"scale","index":["n"]}},{"op":"add","rhs":0.25}]}})JSON";
    case Fuse::PRO_SILU_GATHER:
        return R"JSON({"schema":"jitkc.fusion/v0","params":[{"name":"scale","type":"ptr<f32,global>"}],
          "hooks":{"x":[{"op":"silu"},{"op":"mul","rhs":{"param":"scale","index":["c"],"strides":[2]}}]}})JSON";
    }
    return nullptr;
}

const char* fuseName(Fuse f)
{
    static const auto s_n = std::to_array<const char*>({"unfused",
                                                        "conv->mul(scale[k])",
                                                        "mul(scale[c])->conv",
                                                        "x*scale[c]+1 -> conv (F2)",
                                                        "x*scale[n]+.25 -> conv (bcast)",
                                                        "silu(x)*scale[2c] -> conv (gather)"});
    return s_n[static_cast<size_t>(f)];
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "kernels/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    const std::string desc = root + "/direct/conv2d_fwd_nhwc.jitkcd.json";
    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    jitkc_test::requireJit(ctx, "test_conv_fusion");
    jitkcKernel_t* kern;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    const std::vector<Shape> shapes = {{.n = 2,
                                        .h = 17,
                                        .w = 13,
                                        .c = 32,
                                        .k = 24,
                                        .r = 3,
                                        .s = 3,
                                        .stride = 1,
                                        .pad = 1,
                                        .dil = 1},
                                       {.n = 1,
                                        .h = 15,
                                        .w = 15,
                                        .c = 16,
                                        .k = 8,
                                        .r = 3,
                                        .s = 3,
                                        .stride = 2,
                                        .pad = 1,
                                        .dil = 1},
                                       {.n = 2,
                                        .h = 9,
                                        .w = 11,
                                        .c = 8,
                                        .k = 16,
                                        .r = 1,
                                        .s = 1,
                                        .stride = 1,
                                        .pad = 0,
                                        .dil = 1}};
    int failures = 0;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(const std::string dt : {"f16", "bf16"})
    {
        for(const Shape& sh : shapes)
        {
            for(const Fuse fz : {Fuse::NONE,
                                 Fuse::EPI_SCALE,
                                 Fuse::PRO_SCALE,
                                 Fuse::PRO_SCALE_ADD_ONE,
                                 Fuse::PRO_BCAST_ADD_QUARTER,
                                 Fuse::PRO_SILU_GATHER})
            {
                jitkcKnobs_t* kn;
                jitkcKnobsCreate(kern, &kn);
                KNOB_OK(jitkcKnobsSetEnum(kn, "dtype", dt.c_str(), nullptr));
                KNOB_OK(jitkcKnobsSetInt(kn, "R", sh.r, nullptr));
                KNOB_OK(jitkcKnobsSetInt(kn, "S", sh.s, nullptr));
                KNOB_OK(jitkcKnobsSetInt(kn, "stride", sh.stride, nullptr));
                KNOB_OK(jitkcKnobsSetInt(kn, "pad", sh.pad, nullptr));
                KNOB_OK(jitkcKnobsSetInt(kn, "dil", sh.dil, nullptr));
                KNOB_OK(jitkcKnobsSetInt(kn, "vec", sh.c % 8 == 0 ? 8 : 4, nullptr));
                const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                                 .emit = 0,
                                                 .fusionJson = fusionJson(fz)};
                jitkcArtifact_t* art = nullptr;
                const auto t0 = std::chrono::steady_clock::now();
                if(jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &art, &d)
                   != JITKC_STATUS_SUCCESS)
                {
                    std::fprintf(stderr, "compile: %s\n", jitkcDiagMessage(d));
                    return 1;
                }
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
                const int outP = sh.p();
                const int outQ = sh.q();
                Buf x(dt, size_t(sh.n) * sh.h * sh.w * sh.c);
                Buf w(dt, size_t(sh.k) * sh.r * sh.s * sh.c);
                Buf y(dt, size_t(sh.n) * outP * outQ * sh.k);
                Buf scale("f32", std::max(2 * sh.c, sh.k));
                for(size_t i = 0; i < x.n; ++i)
                {
                    x.set(i, u(rng));
                }
                for(size_t i = 0; i < w.n; ++i)
                {
                    w.set(i, u(rng));
                }
                for(size_t i = 0; i < scale.n; ++i)
                {
                    scale.set(i, 0.5f + u(rng));
                }
                x.up();
                w.up();
                scale.up();
                jitkcArgs_t* a;
                jitkcArgsCreate(&a);
                jitkcArgsSetPtr(a, "x", x.dev);
                jitkcArgsSetPtr(a, "w", w.dev);
                jitkcArgsSetPtr(a, "y", y.dev);
                jitkcArgsSetPtr(a, "scale", scale.dev);
                for(auto [name, v] : {std::pair{"N", sh.n},
                                      {"H", sh.h},
                                      {"W", sh.w},
                                      {"C", sh.c},
                                      {"K", sh.k},
                                      {"P", outP},
                                      {"Q", outQ}})
                {
                    jitkcArgsSetInt(a, name, v);
                }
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
                for(int n = 0; n < sh.n; ++n)
                {
                    for(int p = 0; p < outP; ++p)
                    {
                        for(int q = 0; q < outQ; ++q)
                        {
                            for(int k = 0; k < sh.k; ++k)
                            {
                                double acc = 0;
                                for(int r = 0; r < sh.r; ++r)
                                {
                                    for(int s = 0; s < sh.s; ++s)
                                    {
                                        const int h = p * sh.stride - sh.pad + r * sh.dil;
                                        const int ww = q * sh.stride - sh.pad + s * sh.dil;
                                        if(h < 0 || h >= sh.h || ww < 0 || ww >= sh.w)
                                        {
                                            continue; // padding contributes 0, never f(0)
                                        }
                                        for(int c = 0; c < sh.c; ++c)
                                        {
                                            const float xin = x.get(
                                                ((size_t(n) * sh.h + h) * sh.w + ww) * sh.c + c);
                                            // The kernel widens its loads to f32 before the
                                            // prologue, so the result is not rounded (operand f32).
                                            auto pro = [&](auto chain) -> double {
                                                return prologueRef(xin, "f32", chain);
                                            };
                                            double xv = xin;
                                            if(fz == Fuse::PRO_SCALE)
                                            {
                                                xv = pro([&](float a) { return a * scale.get(c); });
                                            }
                                            if(fz == Fuse::PRO_SCALE_ADD_ONE)
                                            {
                                                xv = pro([&](float a) {
                                                    return std::fma(a, scale.get(c), 1.0f);
                                                });
                                            }
                                            if(fz == Fuse::PRO_BCAST_ADD_QUARTER)
                                            {
                                                xv = pro([&](float a) {
                                                    return std::fma(a, scale.get(n), 0.25f);
                                                });
                                            }
                                            if(fz == Fuse::PRO_SILU_GATHER)
                                            {
                                                xv = pro([&](float a) {
                                                    return a / (1.0f + std::exp(-a))
                                                           * scale.get(2 * size_t(c));
                                                });
                                            }
                                            acc += xv
                                                   * w.get(
                                                       (((size_t(k) * sh.r + r) * sh.s + s) * sh.c)
                                                       + c);
                                        }
                                    }
                                }
                                if(fz == Fuse::EPI_SCALE)
                                {
                                    acc *= scale.get(k);
                                }
                                const double got
                                    = y.get(((size_t(n) * outP + p) * outQ + q) * sh.k + k);
                                maxErr = jitkc_test::policy::maxErr(
                                    maxErr, std::fabs(got - acc) / std::max(1.0, std::fabs(acc)));
                            }
                        }
                    }
                }
                // Tolerance policy dot/<dt> (kb/policy/tolerances.md), against the f64 CPU
                // reference (B = 0).
                const bool ok = jitkc_test::policy::ErrorBudget(
                                    jitkc_test::policy::tolerance(desc, "dot", dt))
                                    .ok(maxErr);
                failures += static_cast<int>(!ok);
                std::printf("%-4s N%d H%d W%d C%d K%d %dx%d s%d p%d  %-34s compile %5.1f ms  max "
                            "rel err %.2e  %s\n",
                            dt.c_str(),
                            sh.n,
                            sh.h,
                            sh.w,
                            sh.c,
                            sh.k,
                            sh.r,
                            sh.s,
                            sh.stride,
                            sh.pad,
                            fuseName(fz),
                            ms,
                            maxErr,
                            ok ? "PASS" : "FAIL");
                (void)hipModuleUnload(mod);
                jitkcArgsDestroy(a);
                jitkcArtifactDestroy(art);
                jitkcKnobsDestroy(kn);
            }
        }
    }
    // A fusion request naming a hook the kernel does not declare is refused.
    {
        jitkcKnobs_t* kn;
        jitkcKnobsCreate(kern, &kn);
        const char* bad = R"({"schema":"jitkc.fusion/v0","hooks":{"w":[{"op":"relu"}]}})";
        const jitkcCompileOptions_t opts{
            .structSize = sizeof(jitkcCompileOptions_t), .emit = 0, .fusionJson = bad};
        jitkcArtifact_t* art = nullptr;
        const jitkcStatus_t s = jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &art, &d);
        std::printf("fusion on undeclared hook 'w': %s (%s)\n",
                    s == JITKC_STATUS_UNSUPPORTED ? "refused as expected" : "NOT refused",
                    s != JITKC_STATUS_SUCCESS ? jitkcDiagMessage(d) : "");
        failures += static_cast<int>(s != JITKC_STATUS_UNSUPPORTED);
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
        jitkcKnobsDestroy(kn);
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
