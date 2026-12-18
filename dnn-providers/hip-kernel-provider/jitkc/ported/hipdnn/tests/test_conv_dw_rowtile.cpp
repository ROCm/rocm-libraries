// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_fwd_dw_rowtile: depthwise NHWC forward against a CPU reference, through the C API JIT.
// f16 / bf16 / f32; 3x3, 5x5, 7x7 at stride 1 and 3x3, 5x5 at stride 2; padding 0 to R/2 and
// asymmetric images; tile edges in every direction; one fused epilogue chain
// (conv*scale[k]+bias[k]->relu) and the F2 prologue (x*scale[c]+1 with zero padding).
#include "conv_ref.h"

#include <cstdio>
#include <exception>
#include <random>

using namespace jitkc_test;

namespace
{

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "ported/hipdnn";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    jitkcKernel_t* kern;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(
           ctx, (root + "/conv_fwd_dw_rowtile/conv_fwd_dw_rowtile.jitkcd.json").c_str(), &kern, &d)
       != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    struct Case
    {
        ConvShape s;
        int th, tw, vec;
    };
    // N H W C K R S sh sw ph pw dh dw G
    std::vector<Case> cases = {
        {.s = {.n = 2,
               .h = 17,
               .w = 13,
               .c = 40,
               .k = 40,
               .r = 3,
               .s = 3,
               .sh = 1,
               .sw = 1,
               .ph = 1,
               .pw = 1,
               .dh = 1,
               .dw = 1,
               .g = 40},
         .th = 4,
         .tw = 8,
         .vec = 1},
        {.s = {.n = 1,
               .h = 14,
               .w = 14,
               .c = 96,
               .k = 96,
               .r = 3,
               .s = 3,
               .sh = 1,
               .sw = 1,
               .ph = 1,
               .pw = 1,
               .dh = 1,
               .dw = 1,
               .g = 96},
         .th = 2,
         .tw = 8,
         .vec = 2},
        {.s = {.n = 2,
               .h = 9,
               .w = 23,
               .c = 66,
               .k = 66,
               .r = 3,
               .s = 3,
               .sh = 1,
               .sw = 1,
               .ph = 0,
               .pw = 0,
               .dh = 1,
               .dw = 1,
               .g = 66},
         .th = 7,
         .tw = 7,
         .vec = 2},
        {.s = {.n = 1,
               .h = 19,
               .w = 15,
               .c = 72,
               .k = 72,
               .r = 5,
               .s = 5,
               .sh = 1,
               .sw = 1,
               .ph = 2,
               .pw = 2,
               .dh = 1,
               .dw = 1,
               .g = 72},
         .th = 4,
         .tw = 4,
         .vec = 1},
        {.s = {.n = 1,
               .h = 11,
               .w = 30,
               .c = 130,
               .k = 130,
               .r = 7,
               .s = 7,
               .sh = 1,
               .sw = 1,
               .ph = 3,
               .pw = 3,
               .dh = 1,
               .dw = 1,
               .g = 130},
         .th = 2,
         .tw = 14,
         .vec = 2},
        {.s = {.n = 2,
               .h = 7,
               .w = 7,
               .c = 64,
               .k = 64,
               .r = 7,
               .s = 7,
               .sh = 1,
               .sw = 1,
               .ph = 3,
               .pw = 3,
               .dh = 1,
               .dw = 1,
               .g = 64},
         .th = 7,
         .tw = 7,
         .vec = 1},
        {.s = {.n = 2,
               .h = 21,
               .w = 18,
               .c = 48,
               .k = 48,
               .r = 3,
               .s = 3,
               .sh = 2,
               .sw = 2,
               .ph = 1,
               .pw = 1,
               .dh = 1,
               .dw = 1,
               .g = 48},
         .th = 4,
         .tw = 8,
         .vec = 2},
        {.s = {.n = 1,
               .h = 16,
               .w = 17,
               .c = 34,
               .k = 34,
               .r = 5,
               .s = 5,
               .sh = 2,
               .sw = 2,
               .ph = 2,
               .pw = 2,
               .dh = 1,
               .dw = 1,
               .g = 34},
         .th = 2,
         .tw = 8,
         .vec = 1},
        {.s = {.n = 1,
               .h = 12,
               .w = 12,
               .c = 32,
               .k = 32,
               .r = 3,
               .s = 3,
               .sh = 2,
               .sw = 2,
               .ph = 0,
               .pw = 0,
               .dh = 1,
               .dw = 1,
               .g = 32},
         .th = 4,
         .tw = 4,
         .vec = 1},
    };
    int failures = 0;
    int runs = 0;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(const std::string dt : {"f16", "bf16", "f32"})
    {
        for(const Case& cs : cases)
        {
            for(const ConvFuse fz :
                {ConvFuse::NONE, ConvFuse::EPI_SCALE_BIAS_RELU, ConvFuse::PRO_SCALE_ADD_ONE})
            {
                const ConvShape& s = cs.s;
                if(fz != ConvFuse::NONE && &cs - cases.data() > 2 && dt != "f16")
                {
                    continue; // fused chains on a subset; every shape in f16
                }
                const int p = s.p();
                const int q = s.q();
                Buf x(dt, size_t(s.n) * s.h * s.w * s.c);
                Buf w(dt, size_t(s.k) * s.r * s.s);
                Buf y(dt, size_t(s.n) * p * q * s.k);
                Buf scale("f32", s.c);
                Buf bias("f32", s.c);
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
                    bias.set(i, 0.5f * u(rng));
                }
                x.up();
                w.up();
                scale.up();
                bias.up();
                HIP_OK(
                    hipMemset(y.dev, 0x7f, y.host.size())); // poison: every output must be written
                ConvRun run;
                const bool built
                    = run.build(ctx,
                                kern,
                                [&](jitkcKnobs_t* kn) {
                                    KNOB_OK(jitkcKnobsSetEnum(kn, "dtype", dt.c_str(), nullptr));
                                    KNOB_OK(jitkcKnobsSetInt(kn, "R", s.r, nullptr));
                                    KNOB_OK(jitkcKnobsSetInt(kn, "S", s.s, nullptr));
                                    KNOB_OK(jitkcKnobsSetInt(kn, "stride", s.sh, nullptr));
                                    KNOB_OK(jitkcKnobsSetInt(kn, "th", cs.th, nullptr));
                                    KNOB_OK(jitkcKnobsSetInt(kn, "tw", cs.tw, nullptr));
                                    KNOB_OK(jitkcKnobsSetInt(kn, "vec", cs.vec, nullptr));
                                },
                                convFuseJson(fz),
                                target,
                                {{"x", x.dev},
                                 {"w", w.dev},
                                 {"y", y.dev},
                                 {"scale", scale.dev},
                                 {"bias", bias.dev}},
                                {{"N", s.n},
                                 {"C", s.c},
                                 {"H", s.h},
                                 {"W", s.w},
                                 {"K", s.k},
                                 {"P", p},
                                 {"Q", q},
                                 {"pad_h", s.ph},
                                 {"pad_w", s.pw},
                                 {"stride_h", s.sh},
                                 {"stride_w", s.sw},
                                 {"dil_h", s.dh},
                                 {"dil_w", s.dw}});
                ++runs;
                if(!built)
                {
                    ++failures;
                    continue;
                }
                run.launch();
                HIP_OK(hipDeviceSynchronize());
                y.down();
                // Depthwise: the reference's w is [K][R][S][1].
                // The kernel widens its loads to f32 before the prologue: the result is not rounded.
                const double err = convMaxErr(y, convRef(s, x, w, scale, bias, fz, "f32"));
                const bool ok = convOk(
                    err, dt, root + "/conv_fwd_dw_rowtile/conv_fwd_dw_rowtile.jitkcd.json");
                failures += static_cast<int>(!ok);
                std::printf("%-4s %-40s t%dx%d v%d  %-28s compile %6.1f ms  max err %.2e  %s\n",
                            dt.c_str(),
                            s.str().c_str(),
                            cs.th,
                            cs.tw,
                            cs.vec,
                            convFuseName(fz),
                            run.compileMs,
                            err,
                            ok ? "PASS" : "FAIL");
            }
        }
    }
    std::printf("%d runs, %s\n", runs, (failures != 0) ? "FAILED" : "ALL PASS");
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
