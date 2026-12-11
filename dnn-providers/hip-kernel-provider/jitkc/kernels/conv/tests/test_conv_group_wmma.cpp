// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_fwd_group_wmma: grouped channels-last forward for small groups (C/G = K/G in {2,4,8,16}) on
// block-diagonal WMMA, against a CPU reference through the C API JIT. f16 / bf16; 3x3 and 1x1,
// stride 1/2, padding, dilation, M tails, 3-D; every group width; both epilogues; fused
// conv*scale[k]+bias[k]->relu and the F2 prologue (x*scale[c]+1 with zero padding).
#include "conv_ref.h"

#include <cstdio>
#include <exception>
#include <random>

using namespace jitkc_test;

namespace
{

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "kernels/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    requireWmmaLayout(target, {"gfx11", "gfx12"});
    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    jitkc_test::requireJit(ctx, "test_conv_group_wmma");
    jitkcKernel_t* kern;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(
           ctx, (root + "/grouped/conv_fwd_group_wmma.jitkcd.json").c_str(), &kern, &d)
       != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    struct Tile
    {
        int bm, bn, wm, wn, epi;
    };
    const std::vector<Tile> tiles = {{.bm = 128, .bn = 64, .wm = 4, .wn = 2, .epi = 1},
                                     {.bm = 64, .bn = 32, .wm = 2, .wn = 1, .epi = 0},
                                     {.bm = 32, .bn = 16, .wm = 1, .wn = 1, .epi = 1},
                                     {.bm = 128, .bn = 128, .wm = 2, .wn = 4, .epi = 1},
                                     {.bm = 256, .bn = 64, .wm = 8, .wn = 1, .epi = 0}};
    struct Case
    {
        ConvShape s;
        int tile;
    };
    // N H W C K R S sh sw ph pw dh dw G [D T pd sd dd]
    std::vector<Case> cases = {
        // cg 8
        {.s = {.n = 2,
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
         .tile = 0},
        // cg 16
        {.s = {.n = 1,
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
         .tile = 1},
        // cg 4, stride 2
        {.s = {.n = 2,
               .h = 9,
               .w = 10,
               .c = 32,
               .k = 32,
               .r = 3,
               .s = 3,
               .sh = 2,
               .sw = 2,
               .ph = 1,
               .pw = 1,
               .dh = 1,
               .dw = 1,
               .g = 8},
         .tile = 2},
        // cg 2, dilation 2
        {.s = {.n = 1,
               .h = 17,
               .w = 15,
               .c = 64,
               .k = 64,
               .r = 3,
               .s = 3,
               .sh = 1,
               .sw = 1,
               .ph = 2,
               .pw = 2,
               .dh = 2,
               .dw = 2,
               .g = 32},
         .tile = 0},
        // cg 8, 1x1
        {.s = {.n = 1,
               .h = 12,
               .w = 13,
               .c = 256,
               .k = 256,
               .r = 1,
               .s = 1,
               .sh = 1,
               .sw = 1,
               .ph = 0,
               .pw = 0,
               .dh = 1,
               .dw = 1,
               .g = 32},
         .tile = 3},
        // cg 8, wide M tile
        {.s = {.n = 2,
               .h = 15,
               .w = 16,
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
               .g = 16},
         .tile = 4},
        // 3-D cg 16
        {.s = {.n = 1,
               .h = 7,
               .w = 9,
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
               .g = 4,
               .d = 5,
               .t = 3,
               .pd = 1,
               .sd = 1,
               .dd = 1},
         .tile = 1},
    };
    int failures = 0;
    int runs = 0;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(const std::string dt : {"f16", "bf16"})
    {
        for(size_t ci = 0; ci < cases.size(); ++ci)
        {
            for(const ConvFuse fz :
                {ConvFuse::NONE, ConvFuse::EPI_SCALE_BIAS_RELU, ConvFuse::PRO_SCALE_ADD_ONE})
            {
                const ConvShape& s = cases[ci].s;
                const Tile t = tiles[cases[ci].tile];
                if(fz != ConvFuse::NONE && ci > 3 && dt != "f16")
                {
                    continue;
                }
                const int p = s.p();
                const int q = s.q();
                const int z = s.z();
                Buf x(dt, size_t(s.n) * s.d * s.h * s.w * s.c);
                Buf w(dt, size_t(s.k) * s.t * s.r * s.s * (s.c / s.g));
                Buf y(dt, size_t(s.n) * z * p * q * s.k);
                Buf scale("f32", std::max(s.c, s.k));
                Buf bias("f32", s.k);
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
                for(size_t i = 0; i < bias.n; ++i)
                {
                    bias.set(i, 0.5f * u(rng));
                }
                x.up();
                w.up();
                scale.up();
                bias.up();
                HIP_OK(hipMemset(y.dev, 0x7f, y.host.size()));
                ConvRun run;
                const bool built = run.build(
                    ctx,
                    kern,
                    [&](jitkcKnobs_t* kn) {
                        jitkcKnobsSetEnum(kn, "dtype", dt.c_str(), nullptr);
                        for(auto [n, v] : {std::pair{"cg", s.c / s.g},
                                           {"bm", t.bm},
                                           {"bn", t.bn},
                                           {"waves_m", t.wm},
                                           {"waves_n", t.wn},
                                           {"epi", t.epi}})
                        {
                            jitkcKnobsSetInt(kn, n, v, nullptr);
                        }
                    },
                    convFuseJson(fz),
                    target,
                    {{"x", x.dev},
                     {"w", w.dev},
                     {"y", y.dev},
                     {"scale", scale.dev},
                     {"bias", bias.dev}},
                    {{"N", s.n},         {"C", s.c},         {"D", s.d},         {"H", s.h},
                     {"W", s.w},         {"K", s.k},         {"G", s.g},         {"Z", z},
                     {"P", p},           {"Q", q},           {"T", s.t},         {"R", s.r},
                     {"S", s.s},         {"pad_d", s.pd},    {"pad_h", s.ph},    {"pad_w", s.pw},
                     {"stride_d", s.sd}, {"stride_h", s.sh}, {"stride_w", s.sw}, {"dil_d", s.dd},
                     {"dil_h", s.dh},    {"dil_w", s.dw}});
                ++runs;
                if(!built)
                {
                    ++failures;
                    continue;
                }
                run.launch();
                HIP_OK(hipDeviceSynchronize());
                y.down();
                // Relative to the reduction's scale: sqrt(R S C) terms of magnitude ~1.
                const int channelsPerGroup = s.c / s.g;
                const double scaleN = std::sqrt(double(s.t) * s.r * s.s * channelsPerGroup);
                const double err
                    = convMaxErr(y, convRef(s, x, w, scale, bias, fz)) / std::max(1.0, scaleN / 4);
                const bool ok = convOk(err, dt, root + "/grouped/conv_fwd_group_wmma.jitkcd.json");
                failures += static_cast<int>(!ok);
                std::printf("%-4s %-40s %dx%d w%dx%d epi%d  %-28s compile %6.1f ms  err %.2e  %s\n",
                            dt.c_str(),
                            s.str().c_str(),
                            t.bm,
                            t.bn,
                            t.wm,
                            t.wn,
                            t.epi,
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
