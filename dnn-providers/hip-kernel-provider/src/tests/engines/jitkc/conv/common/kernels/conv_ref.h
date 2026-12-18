// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Shared pieces of the conv kernel tests: problem shape, CPU reference (NHWC x, K R S C/g w,
// NHWC y, groups), the fusion requests they exercise, and a C-API compile+launch helper.
#pragma once

#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace jitkc_test
{

struct ConvShape
{
    int n, h, w, c, k, r, s, sh, sw, ph, pw, dh, dw, g = 1;
    int d = 1, t = 1, pd = 0, sd = 1, dd = 1; // depth axis (2-D: all 1 / 0)
    int z() const
    {
        return (d + 2 * pd - dd * (t - 1) - 1) / sd + 1;
    }
    int p() const
    {
        return (h + 2 * ph - dh * (r - 1) - 1) / sh + 1;
    }
    int q() const
    {
        return (w + 2 * pw - dw * (s - 1) - 1) / sw + 1;
    }
    std::string str() const
    {
        std::array<char, 160> b{};
        std::snprintf(b.data(),
                      b.size(),
                      "N%d H%dxW%d C%d K%d %dx%d s%d,%d p%d,%d d%d,%d g%d",
                      n,
                      h,
                      w,
                      c,
                      k,
                      r,
                      s,
                      sh,
                      sw,
                      ph,
                      pw,
                      dh,
                      dw,
                      g);
        std::string out = b.data();
        if(d > 1 || t > 1)
        {
            std::snprintf(b.data(), b.size(), " D%d T%d sd%d pd%d dd%d", d, t, sd, pd, dd);
            out += b.data();
        }
        return out;
    }
};

enum class ConvFuse
{
    NONE,
    EPI_SCALE_BIAS_RELU, // y = relu(conv * scale[k] + bias[k])
    PRO_SCALE_ADD_ONE // x' = x * scale[c] + 1 inside the image; padding stays 0 (F2)
};

inline const char* convFuseName(ConvFuse f)
{
    static const auto s_n = std::to_array<const char*>(
        {"unfused", "conv*scale[k]+bias[k]->relu", "x*scale[c]+1->conv (F2)"});
    return s_n[static_cast<size_t>(f)];
}

inline const char* convFuseJson(ConvFuse f)
{
    switch(f)
    {
    case ConvFuse::NONE:
        return nullptr;
    case ConvFuse::EPI_SCALE_BIAS_RELU:
        return R"JSON({"schema":"jitkc.fusion/v0",
          "params":[{"name":"scale","type":"ptr<f32,global>","readonly":true},{"name":"bias","type":"ptr<f32,global>","readonly":true}],
          "hooks":{"y":[{"op":"mul","rhs":{"param":"scale","index":["k"]}},{"op":"add","rhs":{"param":"bias","index":["k"]}},{"op":"relu"}]}})JSON";
    case ConvFuse::PRO_SCALE_ADD_ONE:
        return R"JSON({"schema":"jitkc.fusion/v0",
          "params":[{"name":"scale","type":"ptr<f32,global>","readonly":true}],
          "hooks":{"x":[{"op":"mul","rhs":{"param":"scale","index":["c"]}},{"op":"add","rhs":1.0}]}})JSON";
    }
    return nullptr;
}

/// y[n][z][p][q][k] in double, from the device-rounded inputs. x NDHWC, w [K][T][R][S][C/G].
inline std::vector<double> convRef(
    const ConvShape& s, const Buf& x, const Buf& w, const Buf& scale, const Buf& bias, ConvFuse fz)
{
    const int outP = s.p();
    const int outQ = s.q();
    const int outZ = s.z();
    const int cg = s.c / s.g;
    const int kg = s.k / s.g;
    std::vector<double> y(size_t(s.n) * outZ * outP * outQ * s.k);
    std::vector<double> xs(x.n);
    for(size_t i = 0; i < x.n; ++i)
    {
        double v = x.get(i);
        if(fz == ConvFuse::PRO_SCALE_ADD_ONE)
        {
            v = ((float(v) * scale.get(i % s.c)) + 1.0f);
        }
        xs[i] = v;
    }
    for(int n = 0; n < s.n; ++n)
    {
        for(int z = 0; z < outZ; ++z)
        {
            for(int p = 0; p < outP; ++p)
            {
                for(int q = 0; q < outQ; ++q)
                {
                    for(int k = 0; k < s.k; ++k)
                    {
                        const int g = k / kg;
                        double acc = 0;
                        for(int tt = 0; tt < s.t; ++tt)
                        {
                            const int dz = z * s.sd - s.pd + tt * s.dd;
                            if(dz < 0 || dz >= s.d)
                            {
                                continue;
                            }
                            for(int r = 0; r < s.r; ++r)
                            {
                                const int h = p * s.sh - s.ph + r * s.dh;
                                if(h < 0 || h >= s.h)
                                {
                                    continue;
                                }
                                for(int t = 0; t < s.s; ++t)
                                {
                                    const int ww = q * s.sw - s.pw + t * s.dw;
                                    if(ww < 0 || ww >= s.w)
                                    {
                                        continue; // padding contributes 0, never f(0)
                                    }
                                    const double* xp
                                        = &xs[(((size_t(n) * s.d + dz) * s.h + h) * s.w + ww) * s.c
                                              + size_t(g) * cg];
                                    const size_t wb
                                        = (((size_t(k) * s.t + tt) * s.r + r) * s.s + t) * cg;
                                    for(int c = 0; c < cg; ++c)
                                    {
                                        acc += xp[c] * w.get(wb + c);
                                    }
                                }
                            }
                        }
                        if(fz == ConvFuse::EPI_SCALE_BIAS_RELU)
                        {
                            acc = std::max(0.0, acc * scale.get(k) + bias.get(k));
                        }
                        y[(((size_t(n) * outZ + z) * outP + p) * outQ + q) * s.k + k] = acc;
                    }
                }
            }
        }
    }
    return y;
}

/// Compiles `kern` with `setKnobs` + fusion, launches once on (x, w, y, scale, bias) with the
/// int params, and returns the compile time in ms (negative on failure, diag printed).
struct ConvRun
{
    jitkcArtifact_t* art = nullptr;
    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    std::vector<uint8_t> kargs;
    std::array<uint32_t, 3> grid{};
    std::array<uint32_t, 3> block{};
    uint32_t lds = 0;
    double compileMs = 0;
    ~ConvRun()
    {
        if(mod != nullptr)
        {
            (void)hipModuleUnload(mod);
        }
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
    }
    bool build(jitkcContext_t* ctx,
               jitkcKernel_t* kern,
               const std::function<void(jitkcKnobs_t*)>& setKnobs,
               const char* fusion,
               const std::string& target,
               const std::vector<std::pair<const char*, void*>>& ptrs,
               const std::vector<std::pair<const char*, int>>& ints,
               const std::vector<std::pair<const char*, double>>& floats = {})
    {
        jitkcDiag_t* d = nullptr;
        jitkcKnobs_t* kn;
        jitkcKnobsCreate(kern, &kn);
        setKnobs(kn);
        const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                         .emit = 0,
                                         .fusionJson = fusion,
                                         .flags = 0};
        const auto t0 = std::chrono::steady_clock::now();
        const jitkcStatus_t st = jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &art, &d);
        compileMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
        jitkcKnobsDestroy(kn);
        if(st != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "compile: %s\n", jitkcDiagMessage(d));
            return false;
        }
        jitkcArgs_t* a;
        jitkcArgsCreate(&a);
        for(auto& [n, p] : ptrs)
        {
            jitkcArgsSetPtr(a, n, p);
        }
        for(auto& [n, v] : ints)
        {
            jitkcArgsSetInt(a, n, v);
        }
        for(auto& [n, v] : floats)
        {
            jitkcArgsSetFloat(a, n, v);
        }
        if(jitkcArtifactCheckArgs(art, a, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "check: %s\n", jitkcDiagMessage(d));
            jitkcArgsDestroy(a);
            return false;
        }
        size_t ks;
        jitkcArtifactPackKernargs(art, a, nullptr, 0, &ks, nullptr);
        kargs.resize(ks);
        jitkcArtifactPackKernargs(art, a, kargs.data(), ks, &ks, nullptr);
        jitkcArtifactLaunchDims(art, a, grid.data(), block.data(), &lds, nullptr);
        jitkcArgsDestroy(a);
        const void* co;
        size_t cosz;
        jitkcArtifactCodeObject(art, &co, &cosz);
        HIP_OK(hipModuleLoadData(&mod, co));
        HIP_OK(hipModuleGetFunction(&fn, mod, jitkcArtifactSymbol(art)));
        return true;
    }
    void launch(hipStream_t s = nullptr)
    {
        size_t ks = kargs.size();
        std::array<void*, 5> cfg = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                    kargs.data(),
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
                                     s,
                                     nullptr,
                                     cfg.data()));
    }
};

/// Max error of y against the reference, relative to max(1, |ref|).
inline double convMaxErr(const Buf& y, const std::vector<double>& ref)
{
    double e = 0;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        e = std::max(e, std::fabs(y.get(i) - ref[i]) / std::max(1.0, std::fabs(ref[i])));
    }
    return e;
}

/// Tolerance policy row dot/<dt> for the kernel `desc` (its descriptor path; kb/policy/tolerances.md); the conv
/// tests' reductions (C/G*T*R*S) stay below n_ref.
inline double convTol(const std::string& dt, const std::string& desc)
{
    return policy::tolerance(desc, "dot", dt);
}
/// err (relmax1 against the f64 CPU reference, B = 0) within the policy budget.
inline bool convOk(double err, const std::string& dt, const std::string& desc)
{
    return policy::ErrorBudget(convTol(dt, desc)).ok(err);
}

} // namespace jitkc_test
