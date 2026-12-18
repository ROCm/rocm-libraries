// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The conv CPU reference's fused prologue (kernels/conv/tests/conv_ref_host.h, prologueRef in
// tests/common/host_dtype.h) on the host. The WMMA convs apply the x*scale[c]+1 prologue to their loaded f16 /
// bf16 values in f32 and round the result once to the operand dtype before the MMA. A simulated device result
// that does exactly that (f32 prologue, one rounding to dt, f32 accumulation, dt output) must exceed the policy
// budget against a reference that keeps the prologue unrounded, and stay within it against the reference the
// tests use, which rounds the prologue like the kernel. Shapes: test_conv_group_wmma's f16 case 1 and bf16 case 0.
#include "common/error_budget.h"
#include "common/host_dtype.h"
#include "conv_ref_host.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace
{

using jitkc_test::ConvFuse;
using jitkc_test::ConvShape;

int g_failures = 0;

void check(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    g_failures += static_cast<int>(!ok);
}

/// Host values stored in dt (the GPU tests' Buf without the device copy).
struct HostBuf
{
    std::string dt;
    size_t n;
    std::vector<float> v;
    HostBuf(std::string d, size_t count)
        : dt(std::move(d))
        , n(count)
        , v(count)
    {
    }
    void set(size_t i, float f)
    {
        v[i] = jitkc_test::roundTo(f, dt);
    }
    float get(size_t i) const
    {
        return v[i];
    }
};

/// What the WMMA kernels compute: x' = rn_dt(fma(x, scale[c], 1)) inside the image (padding 0), products
/// accumulated in f32, the output rounded to dt.
HostBuf
    simulatedDevice(const ConvShape& s, const HostBuf& x, const HostBuf& w, const HostBuf& scale)
{
    const int outP = s.p();
    const int outQ = s.q();
    const int cg = s.c / s.g;
    const int kg = s.k / s.g;
    std::vector<float> xs(x.n);
    for(size_t i = 0; i < x.n; ++i)
    {
        xs[i] = jitkc_test::roundTo(std::fma(x.get(i), scale.get(i % s.c), 1.0f), x.dt);
    }
    HostBuf y(x.dt, size_t(s.n) * outP * outQ * s.k);
    for(int n = 0; n < s.n; ++n)
    {
        for(int p = 0; p < outP; ++p)
        {
            for(int q = 0; q < outQ; ++q)
            {
                for(int k = 0; k < s.k; ++k)
                {
                    const int g = k / kg;
                    float acc = 0;
                    for(int r = 0; r < s.r; ++r)
                    {
                        const int h = p * s.sh - s.ph + r * s.dh;
                        for(int t = 0; t < s.s; ++t)
                        {
                            const int ww = q * s.sw - s.pw + t * s.dw;
                            if(h < 0 || h >= s.h || ww < 0 || ww >= s.w)
                            {
                                continue;
                            }
                            for(int c = 0; c < cg; ++c)
                            {
                                acc = std::fma(xs[((size_t(n) * s.h + h) * s.w + ww) * s.c
                                                  + size_t(g) * cg + c],
                                               w.get(((size_t(k) * s.r + r) * s.s + t) * cg + c),
                                               acc);
                            }
                        }
                    }
                    y.set(((size_t(n) * outP + p) * outQ + q) * s.k + k, acc);
                }
            }
        }
    }
    return y;
}

void runCase(const ConvShape& s, const std::string& dt, const std::string& desc)
{
    // Inputs in [-1, 1) from the mt19937 bit stream (portable, unlike std::uniform_real_distribution).
    std::mt19937 rng(5);
    auto u = [&rng] { return float(double(rng() >> 8) * 0x1p-23 - 1.0); };
    HostBuf x(dt, size_t(s.n) * s.h * s.w * s.c);
    HostBuf w(dt, size_t(s.k) * s.r * s.s * (s.c / s.g));
    HostBuf scale("f32", s.c);
    HostBuf bias("f32", s.k);
    for(size_t i = 0; i < x.n; ++i)
    {
        x.set(i, u());
    }
    for(size_t i = 0; i < w.n; ++i)
    {
        w.set(i, u());
    }
    for(size_t i = 0; i < scale.n; ++i)
    {
        scale.set(i, 0.5f + u());
    }
    const HostBuf y = simulatedDevice(s, x, w, scale);
    const double tol = jitkc_test::convTol(dt, desc);
    const double errUnrounded = jitkc_test::convMaxErr(
        y, jitkc_test::convRef(s, x, w, scale, bias, ConvFuse::PRO_SCALE_ADD_ONE, "f32"));
    const double errRounded = jitkc_test::convMaxErr(
        y, jitkc_test::convRef(s, x, w, scale, bias, ConvFuse::PRO_SCALE_ADD_ONE, dt));
    std::printf("%s %s: tolerance %.2e, err vs unrounded prologue %.2e, vs rounded %.2e\n",
                dt.c_str(),
                s.str().c_str(),
                tol,
                errUnrounded,
                errRounded);
    check(!jitkc_test::convOk(errUnrounded, dt, desc),
          dt + " " + s.str() + ": an unrounded-prologue reference fails a correct kernel");
    check(jitkc_test::convOk(errRounded, dt, desc),
          dt + " " + s.str() + ": the rounded-prologue reference passes it");
}

} // namespace

int main(int argc, char** argv)
{
    // The tolerance rows of conv_fwd_group_wmma (its descriptor path; the policy default without one).
    const std::string desc = argc > 1 ? argv[1] : "";

    // prologueRef: one rounding of the f32 chain result to the operand dtype, none for f32.
    const auto addOne = [](float a) { return a + 1.0f; };
    check(jitkc_test::prologueRef(0x1p-11f, "f16", addOne) == 1.0f,
          "f16: 1 + 2^-11 rounds to even (1)");
    check(jitkc_test::prologueRef(0x3p-11f, "f16", addOne) == 1.0f + 0x1p-9f,
          "f16: 1 + 3 * 2^-11 rounds to even (1 + 2^-9)");
    check(jitkc_test::prologueRef(0x1p-8f, "bf16", addOne) == 1.0f,
          "bf16: 1 + 2^-8 rounds to even (1)");
    check(jitkc_test::prologueRef(0x1p-11f, "f32", addOne) == 1.0f + 0x1p-11f,
          "f32 operand: no rounding");

    runCase({.n = 1,
             .h = 14,
             .w = 14,
             .c = 128,
             .k = 128,
             .r = 3,
             .s = 3,
             .sh = 1,
             .sw = 1,
             .ph = 1,
             .pw = 1,
             .dh = 1,
             .dw = 1,
             .g = 8},
            "f16",
            desc);
    runCase({.n = 2,
             .h = 13,
             .w = 11,
             .c = 64,
             .k = 64,
             .r = 3,
             .s = 3,
             .sh = 1,
             .sw = 1,
             .ph = 1,
             .pw = 1,
             .dh = 1,
             .dw = 1,
             .g = 8},
            "bf16",
            desc);
    std::printf("%s\n", (g_failures != 0) ? "FAILED" : "ALL PASS");
    return static_cast<int>(g_failures != 0);
}
