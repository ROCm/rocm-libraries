// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc_bench_conv: times a jitkc conv kernel against the HIP original it was ported from, on
// one shape, over a list of tile configs (each side's best and each config side by side).
//
//   jitkc_bench_conv_vs_hip <src/engines/jitkc/conv dir> <igemm|dw> <hip_co_dir> <cfg_file> <dtype> N H W C K R S stride pad
//
// cfg_file: one config per line, "tag knob=v knob=v ..." (jitkc knob names). The HIP code object
// for a line is <hip_co_dir>/<mode>_<dtype>_<tag>.co (compiled by tools/conv_hip_baseline.sh with the
// same tile). Random inputs; both sides write the same y buffer. Per config and side: 3 warm-up
// launches, then 3 x 20 launches between hipEvents, fastest mean; two rounds in alternating order
// (jitkc-hip, hip-jitkc), best per side. Run under flock /tmp/jitkc-gpu.lock.
#include "conv_ref.h"

#include <array>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <thread>

using namespace jitkc_test;

namespace
{
// The HIP originals' argument blocks (ConvIgemmArgs.h K1Args, ConvDepthwiseValuArgs.h).
struct K1Args
{
    void* x;
    const void* w;
    void* y;
    int n, c, k, groups;
    int di, hi, wi;
    int dout, ho, wo;
    int ft, fr, fs;
    int sd, sh, sw;
    int pd, ph, pw;
    int dd, dh, dw;
    long long m;
    int splits;
    int tileBase;
    float* partial;
    long long outElems;
    long long wRowStride;
    long long wTapStride;
    int patchT;
    int patchR;
};
struct DwArgs
{
    const void* in;
    const void* filter;
    void* out;
    int n, c, hi, wi, ho, wo, kh, kw, ph, pw, sh, sw, dh, dw, di, dOut, kd, pd, sd, dd;
};

template <class F>
double timeIt(F&& launch)
{
    // The iGPU boosts after idle and throttles within ~10 ms of heavy work: each side starts from
    // the same idle state, so neither inherits the other's heat.
    HIP_OK(hipDeviceSynchronize());
    std::this_thread::sleep_for(std::chrono::milliseconds(
        std::getenv("JITKC_BENCH_IDLE_MS") ? std::atoi(std::getenv("JITKC_BENCH_IDLE_MS")) : 200));
    hipEvent_t a;
    hipEvent_t b;
    HIP_OK(hipEventCreate(&a));
    HIP_OK(hipEventCreate(&b));
    for(int i = 0; i < 3; ++i)
    {
        launch();
    }
    double best = 1e30;
    for(int rep = 0; rep < 3; ++rep)
    {
        HIP_OK(hipEventRecord(a));
        for(int i = 0; i < 20; ++i)
        {
            launch();
        }
        HIP_OK(hipEventRecord(b));
        HIP_OK(hipEventSynchronize(b));
        float ms;
        HIP_OK(hipEventElapsedTime(&ms, a, b));
        best = std::min(best, double(ms) / 20);
    }
    (void)hipEventDestroy(a);
    (void)hipEventDestroy(b);
    return best * 1000.0; // us
}

int ceilDiv(int a, int b)
{
    return (a + b - 1) / b;
}
} // namespace

int main(int argc, char** argv)
{
    if(argc < 15)
    {
        std::fprintf(stderr,
                     "usage: %s hipdnn_ports_dir igemm|dw hip_co_dir cfg_file dtype N H W C K R S "
                     "stride pad [G [D T [stride_d [pad_d]]]]\n",
                     argv[0]);
        return 2;
    }
    const std::string root = argv[1];
    const std::string mode = argv[2];
    const std::string coDir = argv[3];
    const std::string cfgFile = argv[4];
    std::string dt = argv[5];
    ConvShape s{};
    s.n = std::atoi(argv[6]);
    s.h = std::atoi(argv[7]);
    s.w = std::atoi(argv[8]);
    s.c = std::atoi(argv[9]);
    s.k = std::atoi(argv[10]);
    s.r = std::atoi(argv[11]);
    s.s = std::atoi(argv[12]);
    s.sh = s.sw = std::atoi(argv[13]);
    s.ph = s.pw = std::atoi(argv[14]);
    s.dh = s.dw = 1;
    const bool dw = mode == "dw";
    s.g = 1;
    if(dw)
    {
        s.g = s.c;
    }
    else if(argc > 15)
    {
        s.g = std::atoi(argv[15]);
    }
    if(argc > 17)
    {
        s.d = std::atoi(argv[16]);
        s.t = std::atoi(argv[17]);
        s.sd = argc > 18 ? std::atoi(argv[18]) : 1;
        s.pd = argc > 19 ? std::atoi(argv[19]) : s.t / 2;
    }
    const int p = s.p();
    const int q = s.q();
    const int z = s.z();
    const int channelsPerGroup = s.c / s.g;
    const double flops = 2.0 * s.n * z * p * q * s.k * s.t * s.r * s.s * channelsPerGroup;

    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    jitkcKernel_t* kern;
    jitkcDiag_t* d = nullptr;
    // dw: the rowtile variant of the depthwise VALU forward engine.
    // igemm: the implicit-GEMM forward engine on the wmma atom (the HIP original's wmma11 tiles).
    const std::string name = dw ? "conv_depthwise_valu_fwd" : "conv_igemm_fwd";
    const std::string desc
        = root
          + (dw ? "/depthwise/kernels/conv_depthwise_valu_fwd/conv_depthwise_valu_fwd.jitkcd.json"
                : "/igemm/kernels/conv_igemm/conv_igemm_fwd.jitkcd.json");
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    Buf x(dt, size_t(s.n) * s.d * s.h * s.w * s.c);
    Buf w(dt, size_t(s.k) * s.t * s.r * s.s * (s.c / s.g));
    Buf y(dt, size_t(s.n) * z * p * q * s.k);
    Buf yh(dt, y.n);
    for(size_t i = 0; i < x.n; ++i)
    {
        x.set(i, u(rng));
    }
    for(size_t i = 0; i < w.n; ++i)
    {
        w.set(i, u(rng));
    }
    x.up();
    w.up();

    std::printf(
        "%s %s %s  (%.2f GFLOP)\n", name.c_str(), dt.c_str(), s.str().c_str(), flops * 1e-9);
    std::ifstream in(cfgFile);
    std::string line;
    double bestB = 1e30;
    double bestH = 1e30;
    std::string bestBTag;
    std::string bestHTag;
    while(std::getline(in, line))
    {
        if(line.empty() || line[0] == '#')
        {
            continue;
        }
        std::istringstream ls(line);
        std::string tag;
        std::string kv;
        ls >> tag;
        std::map<std::string, int> knobs;
        while(ls >> kv)
        {
            knobs[kv.substr(0, kv.find('='))] = std::atoi(kv.substr(kv.find('=') + 1).c_str());
        }
        if(((knobs.contains("R")) && knobs["R"] != s.r)
           || ((knobs.contains("stride")) && knobs["stride"] != s.sh))
        {
            continue; // a config for another filter bucket
        }
        // jitkc side.
        double tb = -1;
        double th = -1;
        double err = -1;
        ConvRun run;
        bool jitkcOk = false;
        {
            std::vector<std::pair<const char*, int>> ints = {{"N", s.n},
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
                                                             {"dil_h", 1},
                                                             {"dil_w", 1}};
            if(dw)
            {
                // Packed NHWC strides for the descriptor's layout check, and its other names.
                for(const auto kv :
                    std::vector<std::pair<const char*, int>>{{"R", s.r},
                                                             {"S", s.s},
                                                             {"G", s.g},
                                                             {"D", 1},
                                                             {"Z", 1},
                                                             {"T", 1},
                                                             {"pad_d", 0},
                                                             {"stride_d", 1},
                                                             {"dil_d", 1},
                                                             {"flip", 0},
                                                             {"x_sn", s.h * s.w * s.c},
                                                             {"x_sc", 1},
                                                             {"x_sd", s.h * s.w * s.c},
                                                             {"x_sh", s.w * s.c},
                                                             {"x_sw", s.c},
                                                             {"w_sk", s.r * s.s},
                                                             {"w_sc", s.r * s.s},
                                                             {"w_sd", s.r * s.s},
                                                             {"w_sh", s.s},
                                                             {"w_sw", 1},
                                                             {"y_sn", p * q * s.k},
                                                             {"y_sk", 1},
                                                             {"y_sz", p * q * s.k},
                                                             {"y_sp", q * s.k},
                                                             {"y_sq", s.k}})
                {
                    ints.push_back(kv);
                }
            }
            if(!dw)
            {
                for(const auto kv : std::vector<std::pair<const char*, int>>{{"R", s.r},
                                                                             {"S", s.s},
                                                                             {"G", s.g},
                                                                             {"D", s.d},
                                                                             {"Z", z},
                                                                             {"T", s.t},
                                                                             {"pad_d", s.pd},
                                                                             {"stride_d", s.sd},
                                                                             {"dil_d", 1},
                                                                             {"xcds", 1}})
                {
                    ints.push_back(kv);
                }
            }
            const bool ok = run.build(
                ctx,
                kern,
                [&](jitkcKnobs_t* kn) {
                    KNOB_OK(jitkcKnobsSetEnum(kn, "dtype", dt.c_str(), nullptr));
                    if(dw)
                    {
                        // The cfg's R S stride th tw vec as the descriptor's knobs.
                        KNOB_OK(jitkcKnobsSetEnum(kn, "variant", "rowtile", nullptr));
                        KNOB_OK(jitkcKnobsSetInt(kn, "k", s.r, nullptr));
                        KNOB_OK(jitkcKnobsSetInt(kn, "stride", s.sh, nullptr));
                        const std::string tile
                            = "t" + std::to_string(knobs["th"]) + "x" + std::to_string(knobs["tw"]);
                        KNOB_OK(jitkcKnobsSetEnum(kn, "tile", tile.c_str(), nullptr));
                        KNOB_OK(jitkcKnobsSetInt(kn, "vec", knobs["vec"], nullptr));
                        return;
                    }
                    KNOB_OK(jitkcKnobsSetEnum(kn, "atom", "wmma", nullptr));
                    for(auto& [k, v] : knobs)
                    {
                        KNOB_OK(jitkcKnobsSetInt(kn, k.c_str(), v, nullptr));
                    }
                },
                nullptr,
                "gfx1151",
                {{"x", x.dev}, {"w", w.dev}, {"y", y.dev}},
                ints);
            jitkcOk = ok && (std::getenv("JITKC_BENCH_HIP_ONLY") == nullptr);
        }
        // HIP original.
        std::string co = coDir;
        co.append("/").append(mode).append("_").append(dt).append("_").append(tag).append(".co");
        hipModule_t mod;
        if(hipModuleLoad(&mod, co.c_str()) == hipSuccess)
        {
            hipFunction_t fn;
            HIP_OK(hipModuleGetFunction(&fn, mod, dw ? "ConvDepthwiseValu" : "ConvIgemm"));
            std::vector<uint8_t> blob;
            std::array<uint32_t, 3> grid{};
            uint32_t block;
            if(dw)
            {
                DwArgs a{.in = x.dev,
                         .filter = w.dev,
                         .out = y.dev,
                         .n = s.n,
                         .c = s.c,
                         .hi = s.h,
                         .wi = s.w,
                         .ho = p,
                         .wo = q,
                         .kh = s.r,
                         .kw = s.s,
                         .ph = s.ph,
                         .pw = s.pw,
                         .sh = s.sh,
                         .sw = s.sw,
                         .dh = 1,
                         .dw = 1,
                         .di = 1,
                         .dOut = 1,
                         .kd = 1,
                         .pd = 0,
                         .sd = 1,
                         .dd = 1};
                blob.assign(reinterpret_cast<uint8_t*>(&a),
                            reinterpret_cast<uint8_t*>(&a) + sizeof a);
                const int rowTile = knobs["th"];
                const int tw = knobs["tw"];
                const int vec = knobs["vec"];
                grid[0] = ceilDiv(q, tw), grid[1] = ceilDiv(s.c / vec, 64),
                grid[2] = s.n * ceilDiv(p, rowTile);
                block = 64;
            }
            else
            {
                K1Args a{};
                a.x = x.dev, a.w = w.dev, a.y = y.dev;
                a.n = s.n, a.c = s.c, a.k = s.k, a.groups = s.g;
                a.di = s.d, a.hi = s.h, a.wi = s.w, a.dout = z, a.ho = p, a.wo = q;
                a.ft = s.t, a.fr = s.r, a.fs = s.s, a.sd = s.sd, a.sh = s.sh, a.sw = s.sw,
                a.pd = s.pd, a.ph = s.ph, a.pw = s.pw;
                a.dd = 1, a.dh = 1, a.dw = 1, a.m = (long long)s.n * z * p * q, a.splits = 1;
                blob.assign(reinterpret_cast<uint8_t*>(&a),
                            reinterpret_cast<uint8_t*>(&a) + sizeof a);
                grid[0] = ceilDiv(s.n * z * p * q, knobs["bm"]),
                grid[1] = ceilDiv(s.k / s.g, knobs["bn"]), grid[2] = s.g;
                block = 32 * knobs["wm"] * knobs["wn"];
            }
            size_t bs = blob.size();
            std::array<void*, 5> cfg = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                        blob.data(),
                                        HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                        &bs,
                                        HIP_LAUNCH_PARAM_END};
            const auto hipLaunch = [&] {
                HIP_OK(hipModuleLaunchKernel(
                    fn, grid[0], grid[1], grid[2], block, 1, 1, 0, nullptr, nullptr, cfg.data()));
            };
            // Two rounds in alternating order (jitkc-hip, hip-jitkc), best of each side: the iGPU's
            // clock drifts within a run, which otherwise favours whichever side goes second.
            th = 1e30;
            tb = jitkcOk ? 1e30 : -1;
            const int rounds = (std::getenv("JITKC_BENCH_ONE_ROUND") != nullptr) ? 1 : 2;
            const bool hipFirst = std::getenv("JITKC_BENCH_HIP_FIRST") != nullptr;
            for(int round = hipFirst ? 1 : 0; round < (hipFirst ? 1 + rounds : rounds); ++round)
            {
                if(round == 1)
                {
                    th = std::min(th, timeIt(hipLaunch));
                }
                if(jitkcOk)
                {
                    tb = std::min(tb, timeIt([&] { run.launch(); }));
                }
                if(round == 0)
                {
                    th = std::min(th, timeIt(hipLaunch));
                }
            }
            // Both write the same y (equal cache footprint); results compared from one launch each.
            hipLaunch();
            HIP_OK(hipDeviceSynchronize());
            HIP_OK(hipMemcpy(yh.host.data(), y.dev, y.host.size(), hipMemcpyDeviceToHost));
            if(jitkcOk)
            {
                run.launch();
                HIP_OK(hipDeviceSynchronize());
                y.down();
            }
            (void)hipModuleUnload(mod);
            if(tb > 0)
            {
                err = 0;
                for(size_t i = 0; i < y.n; ++i)
                {
                    err = jitkc_test::policy::maxErr(
                        err,
                        double(std::fabs(y.get(i) - yh.get(i)))
                            / std::max(1.0, double(std::fabs(yh.get(i)))));
                }
            }
        }
        if(tb < 0 && jitkcOk)
        {
            tb = timeIt([&] { run.launch(); }); // no HIP code object for this config
        }
        std::printf("  %-28s jitkc %9.1f us %6.2f TF   hip %9.1f us %6.2f TF   hip/jitkc %5.2f   "
                    "|jitkc-hip| %.1e\n",
                    tag.c_str(),
                    tb,
                    tb > 0 ? flops / tb * 1e-6 : 0,
                    th,
                    th > 0 ? flops / th * 1e-6 : 0,
                    (tb > 0 && th > 0) ? th / tb : 0,
                    err);
        if(tb > 0 && tb < bestB)
        {
            bestB = tb, bestBTag = tag;
        }
        if(th > 0 && th < bestH)
        {
            bestH = th, bestHTag = tag;
        }
    }
    std::printf("BEST %s %s %s  jitkc %.1f us (%s)  hip %.1f us (%s)  hip/jitkc %.3f\n",
                name.c_str(),
                dt.c_str(),
                s.str().c_str(),
                bestB,
                bestBTag.c_str(),
                bestH,
                bestHTag.c_str(),
                bestH / bestB);
    return 0;
}
