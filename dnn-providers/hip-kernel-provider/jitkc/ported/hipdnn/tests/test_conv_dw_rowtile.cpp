// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_fwd_dw_rowtile: depthwise NHWC forward against a CPU reference, through the C API JIT.
// f16 / bf16 / f32; 3x3, 5x5, 7x7 at stride 1 and 3x3, 5x5 at stride 2; padding 0 to R/2 and
// asymmetric images; tile edges in every direction; one fused epilogue chain
// (conv*scale[k]+bias[k]->relu) and the F2 prologue (x*scale[c]+1 with zero padding).
#include "conv_ref.h"

#include <random>

using namespace jitkc_test;

int main(int argc, char** argv)
{
    std::string root = argc > 1 ? argv[1] : "ported/hipdnn";
    std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    jitkc_kernel* kern;
    jitkc_diag* d = nullptr;
    if(jitkc_kernel_load_file(
           ctx, (root + "/conv_fwd_dw_rowtile/conv_fwd_dw_rowtile.jitkcd.json").c_str(), &kern, &d)
       != JITKC_OK)
    {
        std::fprintf(stderr, "load: %s\n", jitkc_diag_message(d));
        return 1;
    }
    struct Case
    {
        ConvShape s;
        int th, tw, vec;
    };
    // N H W C K R S sh sw ph pw dh dw G
    std::vector<Case> cases = {
        {{2, 17, 13, 40, 40, 3, 3, 1, 1, 1, 1, 1, 1, 40}, 4, 8, 1},
        {{1, 14, 14, 96, 96, 3, 3, 1, 1, 1, 1, 1, 1, 96}, 2, 8, 2},
        {{2, 9, 23, 66, 66, 3, 3, 1, 1, 0, 0, 1, 1, 66}, 7, 7, 2},
        {{1, 19, 15, 72, 72, 5, 5, 1, 1, 2, 2, 1, 1, 72}, 4, 4, 1},
        {{1, 11, 30, 130, 130, 7, 7, 1, 1, 3, 3, 1, 1, 130}, 2, 14, 2},
        {{2, 7, 7, 64, 64, 7, 7, 1, 1, 3, 3, 1, 1, 64}, 7, 7, 1},
        {{2, 21, 18, 48, 48, 3, 3, 2, 2, 1, 1, 1, 1, 48}, 4, 8, 2},
        {{1, 16, 17, 34, 34, 5, 5, 2, 2, 2, 2, 1, 1, 34}, 2, 8, 1},
        {{1, 12, 12, 32, 32, 3, 3, 2, 2, 0, 0, 1, 1, 32}, 4, 4, 1},
    };
    int failures = 0, runs = 0;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    for(const std::string dt : {"f16", "bf16", "f32"})
        for(const Case& cs : cases)
            for(ConvFuse fz :
                {ConvFuse::None, ConvFuse::EpiScaleBiasRelu, ConvFuse::ProScaleAddOne})
            {
                const ConvShape& s = cs.s;
                if(fz != ConvFuse::None && &cs - &cases[0] > 2 && dt != "f16")
                    continue; // fused chains on a subset; every shape in f16
                const int P = s.P(), Q = s.Q();
                Buf x(dt, size_t(s.N) * s.H * s.W * s.C), w(dt, size_t(s.K) * s.R * s.S),
                    y(dt, size_t(s.N) * P * Q * s.K);
                Buf scale("f32", s.C), bias("f32", s.C);
                for(size_t i = 0; i < x.n; ++i)
                    x.set(i, U(rng));
                for(size_t i = 0; i < w.n; ++i)
                    w.set(i, U(rng));
                for(size_t i = 0; i < scale.n; ++i)
                {
                    scale.set(i, 0.5f + U(rng));
                    bias.set(i, 0.5f * U(rng));
                }
                x.up();
                w.up();
                scale.up();
                bias.up();
                HIP_OK(
                    hipMemset(y.dev, 0x7f, y.host.size())); // poison: every output must be written
                ConvRun run;
                bool built = run.build(ctx,
                                       kern,
                                       [&](jitkc_knobs* kn) {
                                           jitkc_knobs_set_enum(kn, "dtype", dt.c_str(), nullptr);
                                           jitkc_knobs_set_int(kn, "R", s.R, nullptr);
                                           jitkc_knobs_set_int(kn, "S", s.S, nullptr);
                                           jitkc_knobs_set_int(kn, "stride", s.sh, nullptr);
                                           jitkc_knobs_set_int(kn, "th", cs.th, nullptr);
                                           jitkc_knobs_set_int(kn, "tw", cs.tw, nullptr);
                                           jitkc_knobs_set_int(kn, "vec", cs.vec, nullptr);
                                       },
                                       convFuseJson(fz),
                                       target,
                                       {{"x", x.dev},
                                        {"w", w.dev},
                                        {"y", y.dev},
                                        {"scale", scale.dev},
                                        {"bias", bias.dev}},
                                       {{"N", s.N},
                                        {"C", s.C},
                                        {"H", s.H},
                                        {"W", s.W},
                                        {"K", s.K},
                                        {"P", P},
                                        {"Q", Q},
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
                double err = convMaxErr(y, convRef(s, x, w, scale, bias, fz));
                bool ok = convOk(
                    err, dt, root + "/conv_fwd_dw_rowtile/conv_fwd_dw_rowtile.jitkcd.json");
                failures += !ok;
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
    std::printf("%d runs, %s\n", runs, failures ? "FAILED" : "ALL PASS");
    return failures != 0;
}
