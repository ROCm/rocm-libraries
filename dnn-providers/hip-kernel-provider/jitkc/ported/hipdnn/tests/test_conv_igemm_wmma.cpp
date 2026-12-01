// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_fwd_igemm_wmma: implicit-GEMM channels-last forward (gfx11 WMMA) against a CPU reference,
// through the C API JIT. f16 / bf16 (the original's 16-bit WMMA path; fp32 runs on its FMA kernel,
// not ported); 1x1, 3x3, 5x5, 7x7 stem; stride 1/2, padding, dilation 2, channel and K tails, M
// tails; groups (2, 16, 32); 3-D and 1-D; plain and swizzled tiles, both epilogues; fused
// conv*scale[k]+bias[k]->relu and the F2 prologue (x*scale[c]+1 with zero padding).
#include "conv_ref.h"

#include <random>

using namespace jitkc_test;

int main(int argc, char** argv)
{
    std::string root = argc > 1 ? argv[1] : "ported/hipdnn";
    std::string target = argc > 2 ? argv[2] : "gfx1151";
    requireWmmaLayout(target, {"gfx11"});
    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    jitkc_kernel* kern;
    jitkc_diag* d = nullptr;
    if(jitkc_kernel_load_file(
           ctx, (root + "/conv_fwd_igemm_wmma/conv_fwd_igemm_wmma.jitkcd.json").c_str(), &kern, &d)
       != JITKC_OK)
    {
        std::fprintf(stderr, "load: %s\n", jitkc_diag_message(d));
        return 1;
    }
    struct Tile
    {
        int bm, bn, bk, wm, wn, vec, swz, epi, wpe;
    };
    const std::vector<Tile> tiles = {{128, 128, 32, 2, 4, 8, 0, 1, 0},
                                     {128, 128, 64, 4, 2, 8, 1, 1, 4},
                                     {64, 64, 32, 2, 2, 8, 1, 0, 0},
                                     {128, 32, 32, 4, 2, 4, 0, 1, 0},
                                     {128, 16, 16, 8, 1, 8, 0, 0, 0},
                                     {256, 64, 32, 8, 1, 8, 1, 1, 0},
                                     {128, 64, 64, 2, 2, 8, 0, 1, 0},
                                     {64, 128, 32, 2, 2, 8, 1, 1, 0}};
    struct Case
    {
        ConvShape s;
        int tile;
    };
    // N H W C K R S sh sw ph pw dh dw
    std::vector<Case> cases = {
        {{2, 13, 11, 64, 96, 3, 3, 1, 1, 1, 1, 1, 1}, 0},
        {{1, 14, 14, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1}, 1},
        {{2, 9, 10, 40, 72, 1, 1, 1, 1, 0, 0, 1, 1}, 2},
        {{1, 17, 15, 36, 40, 3, 3, 2, 2, 1, 1, 1, 1}, 3},
        {{1, 12, 13, 24, 20, 5, 5, 1, 1, 2, 2, 1, 1}, 4},
        {{2, 15, 16, 48, 64, 3, 3, 1, 1, 2, 2, 2, 2}, 5},
        {{1, 23, 21, 8, 64, 7, 7, 2, 2, 3, 3, 1, 1}, 0},
        {{1, 8, 9, 136, 200, 3, 1, 1, 2, 1, 0, 1, 1}, 1},
        // groups (ResNeXt-like 32 groups of 8 / 4, and 2 groups of 64)
        {{2, 14, 14, 256, 256, 3, 3, 1, 1, 1, 1, 1, 1, 32}, 4},
        {{1, 13, 11, 128, 96, 3, 3, 2, 2, 1, 1, 1, 1, 2}, 2},
        {{1, 9, 9, 128, 64, 1, 1, 1, 1, 0, 0, 1, 1, 16}, 4},
        // 3-D (video / medical): 3x3x3 same, strided depth, 1-D as H = R = 1
        {{1, 10, 9, 32, 48, 3, 3, 1, 1, 1, 1, 1, 1, 1, 6, 3, 1, 1, 1}, 0},
        {{2, 8, 8, 16, 32, 3, 3, 2, 2, 1, 1, 1, 1, 1, 7, 3, 1, 2, 1}, 2},
        {{2, 1, 50, 64, 64, 1, 5, 1, 1, 0, 2, 1, 1}, 3},
        // the 4-wave tiles (K and M tails)
        {{2, 15, 13, 64, 80, 3, 3, 1, 1, 1, 1, 1, 1}, 6},
        {{1, 9, 11, 32, 144, 1, 1, 1, 1, 0, 0, 1, 1}, 7},
    };
    int failures = 0, runs = 0;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    // Every case with the single-stage LDS loop (the original) and the double-buffered one
    // (stages = 2) when the two stages fit in LDS.
    for(int st : {1, 2})
        for(const std::string dt : {"f16", "bf16"})
            for(size_t ci = 0; ci < cases.size(); ++ci)
                for(ConvFuse fz :
                    {ConvFuse::None, ConvFuse::EpiScaleBiasRelu, ConvFuse::ProScaleAddOne})
                {
                    const ConvShape& s = cases[ci].s;
                    Tile t = tiles[cases[ci].tile];
                    if((s.C / s.G) % t.vec != 0 || (t.epi && (s.K / s.G) % t.vec != 0))
                        t.vec = 4, t.swz = 0;
                    if(fz != ConvFuse::None && ci > 3 && dt != "f16")
                        continue;
                    if(st * (t.bm + t.bn) * (t.bk + 8 * (1 - t.swz)) * 2 > 65536)
                        continue;
                    const int P = s.P(), Q = s.Q();
                    const int Z = s.Z();
                    Buf x(dt, size_t(s.N) * s.D * s.H * s.W * s.C),
                        w(dt, size_t(s.K) * s.T * s.R * s.S * (s.C / s.G)),
                        y(dt, size_t(s.N) * Z * P * Q * s.K);
                    Buf scale("f32", std::max(s.C, s.K)), bias("f32", s.K);
                    for(size_t i = 0; i < x.n; ++i)
                        x.set(i, U(rng));
                    for(size_t i = 0; i < w.n; ++i)
                        w.set(i, U(rng));
                    for(size_t i = 0; i < scale.n; ++i)
                        scale.set(i, 0.5f + U(rng));
                    for(size_t i = 0; i < bias.n; ++i)
                        bias.set(i, 0.5f * U(rng));
                    x.up();
                    w.up();
                    scale.up();
                    bias.up();
                    HIP_OK(hipMemset(y.dev, 0x7f, y.host.size()));
                    ConvRun run;
                    bool built
                        = run.build(ctx,
                                    kern,
                                    [&](jitkc_knobs* kn) {
                                        jitkc_knobs_set_enum(kn, "dtype", dt.c_str(), nullptr);
                                        for(auto [n, v] : {std::pair{"bm", t.bm},
                                                           {"bn", t.bn},
                                                           {"bk", t.bk},
                                                           {"waves_m", t.wm},
                                                           {"waves_n", t.wn},
                                                           {"vec", t.vec},
                                                           {"swz", t.swz},
                                                           {"epi", t.epi},
                                                           {"wpe", t.wpe},
                                                           {"stages", st}})
                                            jitkc_knobs_set_int(kn, n, v, nullptr);
                                    },
                                    convFuseJson(fz),
                                    target,
                                    {{"x", x.dev},
                                     {"w", w.dev},
                                     {"y", y.dev},
                                     {"scale", scale.dev},
                                     {"bias", bias.dev}},
                                    {{"N", s.N},         {"C", s.C},         {"D", s.D},
                                     {"H", s.H},         {"W", s.W},         {"K", s.K},
                                     {"G", s.G},         {"Z", Z},           {"P", P},
                                     {"Q", Q},           {"T", s.T},         {"R", s.R},
                                     {"S", s.S},         {"pad_d", s.pd},    {"pad_h", s.ph},
                                     {"pad_w", s.pw},    {"stride_d", s.sd}, {"stride_h", s.sh},
                                     {"stride_w", s.sw}, {"dil_d", s.dd},    {"dil_h", s.dh},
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
                    // Relative to the reduction's scale: sqrt(R S C) terms of magnitude ~1.
                    const double scaleN = std::sqrt(double(s.T) * s.R * s.S * (s.C / s.G));
                    double err = convMaxErr(y, convRef(s, x, w, scale, bias, fz))
                                 / std::max(1.0, scaleN / 4);
                    bool ok = convOk(
                        err, dt, root + "/conv_fwd_igemm_wmma/conv_fwd_igemm_wmma.jitkcd.json");
                    failures += !ok;
                    std::printf("%-4s %-40s %dx%dx%d w%dx%d v%d swz%d epi%d st%d  %-28s compile "
                                "%6.1f ms  err %.2e  %s\n",
                                dt.c_str(),
                                s.str().c_str(),
                                t.bm,
                                t.bn,
                                t.bk,
                                t.wm,
                                t.wn,
                                t.vec,
                                t.swz,
                                t.epi,
                                st,
                                convFuseName(fz),
                                run.compileMs,
                                err,
                                ok ? "PASS" : "FAIL");
                }
    std::printf("%d runs, %s\n", runs, failures ? "FAILED" : "ALL PASS");
    return failures != 0;
}
