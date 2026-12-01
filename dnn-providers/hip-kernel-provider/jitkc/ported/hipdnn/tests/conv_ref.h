// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Shared pieces of the conv kernel tests: problem shape, CPU reference (NHWC x, K R S C/g w,
// NHWC y, groups), the fusion requests they exercise, and a C-API compile+launch helper.
#pragma once

#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <algorithm>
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
    int N, H, W, C, K, R, S, sh, sw, ph, pw, dh, dw, G = 1;
    int D = 1, T = 1, pd = 0, sd = 1, dd = 1; // depth axis (2-D: all 1 / 0)
    int Z() const
    {
        return (D + 2 * pd - dd * (T - 1) - 1) / sd + 1;
    }
    int P() const
    {
        return (H + 2 * ph - dh * (R - 1) - 1) / sh + 1;
    }
    int Q() const
    {
        return (W + 2 * pw - dw * (S - 1) - 1) / sw + 1;
    }
    std::string str() const
    {
        char b[160];
        std::snprintf(b,
                      sizeof b,
                      "N%d H%dxW%d C%d K%d %dx%d s%d,%d p%d,%d d%d,%d g%d",
                      N,
                      H,
                      W,
                      C,
                      K,
                      R,
                      S,
                      sh,
                      sw,
                      ph,
                      pw,
                      dh,
                      dw,
                      G);
        std::string r = b;
        if(D > 1 || T > 1)
        {
            std::snprintf(b, sizeof b, " D%d T%d sd%d pd%d dd%d", D, T, sd, pd, dd);
            r += b;
        }
        return r;
    }
};

enum class ConvFuse
{
    None,
    EpiScaleBiasRelu, // y = relu(conv * scale[k] + bias[k])
    ProScaleAddOne // x' = x * scale[c] + 1 inside the image; padding stays 0 (F2)
};

inline const char* convFuseName(ConvFuse f)
{
    static const char* n[] = {"unfused", "conv*scale[k]+bias[k]->relu", "x*scale[c]+1->conv (F2)"};
    return n[static_cast<int>(f)];
}

inline const char* convFuseJson(ConvFuse f)
{
    switch(f)
    {
    case ConvFuse::None:
        return nullptr;
    case ConvFuse::EpiScaleBiasRelu:
        return R"JSON({"schema":"jitkc.fusion/v0",
          "params":[{"name":"scale","type":"ptr<f32,global>","readonly":true},{"name":"bias","type":"ptr<f32,global>","readonly":true}],
          "hooks":{"y":[{"op":"mul","rhs":{"param":"scale","index":["k"]}},{"op":"add","rhs":{"param":"bias","index":["k"]}},{"op":"relu"}]}})JSON";
    case ConvFuse::ProScaleAddOne:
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
    const int P = s.P(), Q = s.Q(), Z = s.Z(), cg = s.C / s.G, kg = s.K / s.G;
    std::vector<double> y(size_t(s.N) * Z * P * Q * s.K);
    std::vector<double> xs(x.n);
    for(size_t i = 0; i < x.n; ++i)
    {
        double v = x.get(i);
        if(fz == ConvFuse::ProScaleAddOne)
            v = float(float(float(v) * scale.get(i % s.C)) + 1.0f);
        xs[i] = v;
    }
    for(int n = 0; n < s.N; ++n)
        for(int z = 0; z < Z; ++z)
            for(int p = 0; p < P; ++p)
                for(int q = 0; q < Q; ++q)
                    for(int k = 0; k < s.K; ++k)
                    {
                        const int g = k / kg;
                        double acc = 0;
                        for(int tt = 0; tt < s.T; ++tt)
                        {
                            const int dz = z * s.sd - s.pd + tt * s.dd;
                            if(dz < 0 || dz >= s.D)
                                continue;
                            for(int r = 0; r < s.R; ++r)
                            {
                                const int h = p * s.sh - s.ph + r * s.dh;
                                if(h < 0 || h >= s.H)
                                    continue;
                                for(int t = 0; t < s.S; ++t)
                                {
                                    const int ww = q * s.sw - s.pw + t * s.dw;
                                    if(ww < 0 || ww >= s.W)
                                        continue; // padding contributes 0, never f(0)
                                    const double* xp
                                        = &xs[(((size_t(n) * s.D + dz) * s.H + h) * s.W + ww) * s.C
                                              + size_t(g) * cg];
                                    const size_t wb
                                        = (((size_t(k) * s.T + tt) * s.R + r) * s.S + t) * cg;
                                    for(int c = 0; c < cg; ++c)
                                        acc += xp[c] * w.get(wb + c);
                                }
                            }
                        }
                        if(fz == ConvFuse::EpiScaleBiasRelu)
                            acc = std::max(0.0, acc * scale.get(k) + bias.get(k));
                        y[(((size_t(n) * Z + z) * P + p) * Q + q) * s.K + k] = acc;
                    }
    return y;
}

/// Compiles `kern` with `setKnobs` + fusion, launches once on (x, w, y, scale, bias) with the
/// int params, and returns the compile time in ms (negative on failure, diag printed).
struct ConvRun
{
    jitkc_artifact* art = nullptr;
    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    std::vector<uint8_t> kargs;
    uint32_t grid[3], block[3], lds = 0;
    double compileMs = 0;
    ~ConvRun()
    {
        if(mod)
            (void)hipModuleUnload(mod);
        if(art)
            jitkc_artifact_destroy(art);
    }
    bool build(jitkc_context* ctx,
               jitkc_kernel* kern,
               const std::function<void(jitkc_knobs*)>& setKnobs,
               const char* fusion,
               const std::string& target,
               const std::vector<std::pair<const char*, void*>>& ptrs,
               const std::vector<std::pair<const char*, int>>& ints,
               const std::vector<std::pair<const char*, double>>& floats = {})
    {
        jitkc_diag* d = nullptr;
        jitkc_knobs* kn;
        jitkc_knobs_create(kern, &kn);
        setKnobs(kn);
        jitkc_compile_options opts{sizeof(jitkc_compile_options), 0, fusion};
        auto t0 = std::chrono::steady_clock::now();
        jitkc_status st = jitkc_compile(ctx, kern, kn, target.c_str(), &opts, &art, &d);
        compileMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
        jitkc_knobs_destroy(kn);
        if(st != JITKC_OK)
        {
            std::fprintf(stderr, "compile: %s\n", jitkc_diag_message(d));
            return false;
        }
        jitkc_args* a;
        jitkc_args_create(&a);
        for(auto& [n, p] : ptrs)
            jitkc_args_set_ptr(a, n, p);
        for(auto& [n, v] : ints)
            jitkc_args_set_int(a, n, v);
        for(auto& [n, v] : floats)
            jitkc_args_set_float(a, n, v);
        if(jitkc_artifact_check_args(art, a, &d) != JITKC_OK)
        {
            std::fprintf(stderr, "check: %s\n", jitkc_diag_message(d));
            jitkc_args_destroy(a);
            return false;
        }
        size_t ks;
        jitkc_artifact_pack_kernargs(art, a, nullptr, 0, &ks, nullptr);
        kargs.resize(ks);
        jitkc_artifact_pack_kernargs(art, a, kargs.data(), ks, &ks, nullptr);
        jitkc_artifact_launch_dims(art, a, grid, block, &lds, nullptr);
        jitkc_args_destroy(a);
        const void* co;
        size_t cosz;
        jitkc_artifact_code_object(art, &co, &cosz);
        HIP_OK(hipModuleLoadData(&mod, co));
        HIP_OK(hipModuleGetFunction(&fn, mod, jitkc_artifact_symbol(art)));
        return true;
    }
    void launch(hipStream_t s = nullptr)
    {
        size_t ks = kargs.size();
        void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                       kargs.data(),
                       HIP_LAUNCH_PARAM_BUFFER_SIZE,
                       &ks,
                       HIP_LAUNCH_PARAM_END};
        HIP_OK(hipModuleLaunchKernel(
            fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], lds, s, nullptr, cfg));
    }
};

/// Max error of y against the reference, relative to max(1, |ref|).
inline double convMaxErr(const Buf& y, const std::vector<double>& ref)
{
    double e = 0;
    for(size_t i = 0; i < ref.size(); ++i)
        e = std::max(e, std::fabs(y.get(i) - ref[i]) / std::max(1.0, std::fabs(ref[i])));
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
