// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc_bench_conv: times a jitkc conv kernel against the HIP original it was ported from, on
// one shape, over a list of tile configs (each side's best and each config side by side).
//
//   jitkc_bench_conv_vs_hip <ported/hipdnn dir> <igemm|dw> <hip_co_dir> <cfg_file> <dtype> N H W C K R S stride pad
//
// cfg_file: one config per line, "tag knob=v knob=v ..." (jitkc knob names). The HIP code object
// for a line is <hip_co_dir>/<mode>_<dtype>_<tag>.co (compiled by tools/conv_hip_baseline.sh with the
// same tile). Random inputs; both sides write the same y buffer. Per config and side: 3 warm-up
// launches, then 3 x 20 launches between hipEvents, fastest mean; two rounds in alternating order
// (jitkc-hip, hip-jitkc), best per side. Run under flock /tmp/jitkc-gpu.lock.
#include "conv_ref.h"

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
    hipEvent_t a, b;
    HIP_OK(hipEventCreate(&a));
    HIP_OK(hipEventCreate(&b));
    for(int i = 0; i < 3; ++i)
        launch();
    double best = 1e30;
    for(int rep = 0; rep < 3; ++rep)
    {
        HIP_OK(hipEventRecord(a));
        for(int i = 0; i < 20; ++i)
            launch();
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
    std::string root = argv[1], mode = argv[2], coDir = argv[3], cfgFile = argv[4], dt = argv[5];
    ConvShape s{};
    s.N = std::atoi(argv[6]);
    s.H = std::atoi(argv[7]);
    s.W = std::atoi(argv[8]);
    s.C = std::atoi(argv[9]);
    s.K = std::atoi(argv[10]);
    s.R = std::atoi(argv[11]);
    s.S = std::atoi(argv[12]);
    s.sh = s.sw = std::atoi(argv[13]);
    s.ph = s.pw = std::atoi(argv[14]);
    s.dh = s.dw = 1;
    const bool dw = mode == "dw";
    s.G = dw ? s.C : (argc > 15 ? std::atoi(argv[15]) : 1);
    if(argc > 17)
    {
        s.D = std::atoi(argv[16]);
        s.T = std::atoi(argv[17]);
        s.sd = argc > 18 ? std::atoi(argv[18]) : 1;
        s.pd = argc > 19 ? std::atoi(argv[19]) : s.T / 2;
    }
    const int P = s.P(), Q = s.Q(), Z = s.Z();
    const double flops = 2.0 * s.N * Z * P * Q * s.K * s.T * s.R * s.S * (s.C / s.G);

    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    jitkc_kernel* kern;
    jitkc_diag* d = nullptr;
    std::string name = dw ? "conv_fwd_dw_rowtile" : "conv_fwd_igemm_wmma";
    if(jitkc_kernel_load_file(
           ctx, (root + "/" + name + "/" + name + ".jitkcd.json").c_str(), &kern, &d)
       != JITKC_OK)
    {
        std::fprintf(stderr, "load: %s\n", jitkc_diag_message(d));
        return 1;
    }
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    Buf x(dt, size_t(s.N) * s.D * s.H * s.W * s.C),
        w(dt, size_t(s.K) * s.T * s.R * s.S * (s.C / s.G)), y(dt, size_t(s.N) * Z * P * Q * s.K),
        yh(dt, y.n);
    for(size_t i = 0; i < x.n; ++i)
        x.set(i, U(rng));
    for(size_t i = 0; i < w.n; ++i)
        w.set(i, U(rng));
    x.up();
    w.up();

    std::printf(
        "%s %s %s  (%.2f GFLOP)\n", name.c_str(), dt.c_str(), s.str().c_str(), flops * 1e-9);
    std::ifstream in(cfgFile);
    std::string line;
    double bestB = 1e30, bestH = 1e30;
    std::string bestBTag, bestHTag;
    while(std::getline(in, line))
    {
        if(line.empty() || line[0] == '#')
            continue;
        std::istringstream ls(line);
        std::string tag, kv;
        ls >> tag;
        std::map<std::string, int> knobs;
        while(ls >> kv)
            knobs[kv.substr(0, kv.find('='))] = std::atoi(kv.substr(kv.find('=') + 1).c_str());
        if((knobs.count("R") && knobs["R"] != s.R)
           || (knobs.count("stride") && knobs["stride"] != s.sh))
            continue; // a config for another filter bucket
        // jitkc side.
        double tb = -1, th = -1, err = -1;
        ConvRun run;
        bool jitkcOk = false;
        {
            std::vector<std::pair<const char*, int>> ints = {{"N", s.N},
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
                                                             {"dil_h", 1},
                                                             {"dil_w", 1}};
            if(!dw)
                for(auto kv : std::vector<std::pair<const char*, int>>{{"R", s.R},
                                                                       {"S", s.S},
                                                                       {"G", s.G},
                                                                       {"D", s.D},
                                                                       {"Z", Z},
                                                                       {"T", s.T},
                                                                       {"pad_d", s.pd},
                                                                       {"stride_d", s.sd},
                                                                       {"dil_d", 1}})
                    ints.push_back(kv);
            bool ok = run.build(
                ctx,
                kern,
                [&](jitkc_knobs* kn) {
                    jitkc_knobs_set_enum(kn, "dtype", dt.c_str(), nullptr);
                    if(dw)
                    {
                        jitkc_knobs_set_int(kn, "R", s.R, nullptr);
                        jitkc_knobs_set_int(kn, "S", s.S, nullptr);
                        jitkc_knobs_set_int(kn, "stride", s.sh, nullptr);
                    }
                    for(auto& [k, v] : knobs)
                        jitkc_knobs_set_int(kn, k.c_str(), v, nullptr);
                },
                nullptr,
                "gfx1151",
                {{"x", x.dev}, {"w", w.dev}, {"y", y.dev}},
                ints);
            jitkcOk = ok && !std::getenv("JITKC_BENCH_HIP_ONLY");
        }
        // HIP original.
        std::string co = coDir + "/" + mode + "_" + dt + "_" + tag + ".co";
        hipModule_t mod;
        if(hipModuleLoad(&mod, co.c_str()) == hipSuccess)
        {
            hipFunction_t fn;
            HIP_OK(hipModuleGetFunction(&fn, mod, dw ? "ConvDepthwiseValu" : "ConvIgemm"));
            std::vector<uint8_t> blob;
            uint32_t grid[3], block;
            if(dw)
            {
                DwArgs a{x.dev, w.dev, y.dev, s.N, s.C, s.H, s.W, P, Q, s.R, s.S, s.ph,
                         s.pw,  s.sh,  s.sw,  1,   1,   1,   1,   1, 0, 1,   1};
                blob.assign(reinterpret_cast<uint8_t*>(&a),
                            reinterpret_cast<uint8_t*>(&a) + sizeof a);
                const int th_ = knobs["th"], tw = knobs["tw"], vec = knobs["vec"];
                grid[0] = ceilDiv(Q, tw), grid[1] = ceilDiv(s.C / vec, 64),
                grid[2] = s.N * ceilDiv(P, th_);
                block = 64;
            }
            else
            {
                K1Args a{};
                a.x = x.dev, a.w = w.dev, a.y = y.dev;
                a.n = s.N, a.c = s.C, a.k = s.K, a.groups = s.G;
                a.di = s.D, a.hi = s.H, a.wi = s.W, a.dout = Z, a.ho = P, a.wo = Q;
                a.ft = s.T, a.fr = s.R, a.fs = s.S, a.sd = s.sd, a.sh = s.sh, a.sw = s.sw,
                a.pd = s.pd, a.ph = s.ph, a.pw = s.pw;
                a.dd = 1, a.dh = 1, a.dw = 1, a.m = (long long)s.N * Z * P * Q, a.splits = 1;
                blob.assign(reinterpret_cast<uint8_t*>(&a),
                            reinterpret_cast<uint8_t*>(&a) + sizeof a);
                grid[0] = ceilDiv(s.N * Z * P * Q, knobs["bm"]),
                grid[1] = ceilDiv(s.K / s.G, knobs["bn"]), grid[2] = s.G;
                block = 32 * knobs["waves_m"] * knobs["waves_n"];
            }
            size_t bs = blob.size();
            void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                           blob.data(),
                           HIP_LAUNCH_PARAM_BUFFER_SIZE,
                           &bs,
                           HIP_LAUNCH_PARAM_END};
            auto hipLaunch = [&] {
                HIP_OK(hipModuleLaunchKernel(
                    fn, grid[0], grid[1], grid[2], block, 1, 1, 0, nullptr, nullptr, cfg));
            };
            // Two rounds in alternating order (jitkc-hip, hip-jitkc), best of each side: the iGPU's
            // clock drifts within a run, which otherwise favours whichever side goes second.
            th = 1e30;
            tb = jitkcOk ? 1e30 : -1;
            const int rounds = std::getenv("JITKC_BENCH_ONE_ROUND") ? 1 : 2;
            const bool hipFirst = std::getenv("JITKC_BENCH_HIP_FIRST") != nullptr;
            for(int round = hipFirst ? 1 : 0; round < (hipFirst ? 1 + rounds : rounds); ++round)
            {
                if(round == 1)
                    th = std::min(th, timeIt(hipLaunch));
                if(jitkcOk)
                    tb = std::min(tb, timeIt([&] { run.launch(); }));
                if(round == 0)
                    th = std::min(th, timeIt(hipLaunch));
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
                    err = std::max(err,
                                   double(std::fabs(y.get(i) - yh.get(i)))
                                       / std::max(1.0, double(std::fabs(yh.get(i)))));
            }
        }
        if(tb < 0 && jitkcOk)
            tb = timeIt([&] { run.launch(); }); // no HIP code object for this config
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
            bestB = tb, bestBTag = tag;
        if(th > 0 && th < bestH)
            bestH = th, bestHTag = tag;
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
