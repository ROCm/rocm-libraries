// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU checks of jitkc_launch / jitkc_artifact_prepare (launch on the caller's stream).
//   jitkc_test_launch <kernels dir> [target]
// - 8 threads launch one fresh artifact at once, each on its own stream: one module per device (the
//   process-wide cache), every result correct;
// - the null stream;
// - a launch during stream capture of an artifact not loaded on the device is a diagnostic that names
//   jitkc_artifact_prepare; after prepare the captured graph replays correctly;
// - a launch with an argument that violates a descriptor fact is refused before any HIP call.
#include "common/rowwise_test_util.h"

#include <atomic>
#include <thread>

using rw::DevBuf;

namespace
{

jitkc_artifact* compileVecadd(jitkc_context* ctx, jitkc_kernel* k, const char* target, int block)
{
    jitkc_knobs* kn;
    jitkc_knobs_create(k, &kn);
    jitkc_diag* d = nullptr;
    jitkc_knobs_set_int(kn, "block", block, &d);
    jitkc_knobs_set_enum(kn, "dtype", "f32", &d);
    jitkc_compile_options o{sizeof(jitkc_compile_options), 0, nullptr};
    jitkc_artifact* a = nullptr;
    if(jitkc_compile(ctx, k, kn, target, &o, &a, &d) != JITKC_OK)
    {
        std::printf("compile failed: %s\n", jitkc_diag_message(d));
        std::exit(1);
    }
    jitkc_knobs_destroy(kn);
    return a;
}

jitkc_args* argsFor(const DevBuf& a, const DevBuf& b, const DevBuf& c, int n)
{
    jitkc_args* args;
    jitkc_args_create(&args);
    jitkc_args_set_ptr(args, "a", a.p);
    jitkc_args_set_ptr(args, "b", b.p);
    jitkc_args_set_ptr(args, "c", c.p);
    jitkc_args_set_int(args, "n", n);
    return args;
}

} // namespace

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        std::fprintf(stderr, "usage: %s <kernels dir> [target]\n", argv[0]);
        return 2;
    }
    const char* target = argc > 2 ? argv[2] : "gfx1151";
    std::string desc = std::string(argv[1]) + "/vadd/vadd.jitkcd.json";
    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    jitkc_kernel* k;
    jitkc_diag* d = nullptr;
    if(jitkc_kernel_load_file(ctx, desc.c_str(), &k, &d) != JITKC_OK)
    {
        std::printf("load failed: %s\n", jitkc_diag_message(d));
        return 1;
    }
    int fails = 0;
    auto check = [&](const char* what, bool ok, const std::string& detail) {
        std::printf("  %-58s %s %s\n", what, ok ? "PASS" : "FAIL", detail.c_str());
        fails += !ok;
    };
    std::printf("C API %d\n", jitkc_api_version());
    check("JITKC_API_VERSION 5", jitkc_api_version() == 5, "");

    const int n = 1 << 16, T = 8;
    std::vector<float> ha(n), hb(n);
    for(int i = 0; i < n; ++i)
    {
        ha[i] = (float)(i % 251) - 100.0f;
        hb[i] = 0.5f * (float)(i % 7);
    }
    DevBuf da(n * 4), db(n * 4);
    da.upload(std::vector<uint8_t>(reinterpret_cast<uint8_t*>(ha.data()),
                                   reinterpret_cast<uint8_t*>(ha.data()) + n * 4));
    db.upload(std::vector<uint8_t>(reinterpret_cast<uint8_t*>(hb.data()),
                                   reinterpret_cast<uint8_t*>(hb.data()) + n * 4));
    auto correct = [&](const DevBuf& c) {
        std::vector<uint8_t> raw = c.download();
        const float* g = reinterpret_cast<const float*>(raw.data());
        for(int i = 0; i < n; ++i)
            if(g[i] != ha[i] + hb[i])
                return false;
        return true;
    };

    // 1. Concurrent first launches of one artifact from 8 threads, one stream each.
    jitkc_artifact* art = compileVecadd(ctx, k, target, 256);
    std::vector<std::unique_ptr<DevBuf>> outs;
    std::vector<hipStream_t> streams(T);
    for(int t = 0; t < T; ++t)
    {
        outs.push_back(std::make_unique<DevBuf>(n * 4));
        outs.back()->fill(0xff);
        RW_HIP(hipStreamCreate(&streams[t]));
    }
    std::atomic<int> launchFails{0};
    std::string firstErr;
    std::vector<std::thread> th;
    std::atomic<bool> go{false};
    for(int t = 0; t < T; ++t)
        th.emplace_back([&, t] {
            RW_HIP(hipSetDevice(0));
            while(!go)
                std::this_thread::yield();
            jitkc_args* args = argsFor(da, db, *outs[t], n);
            jitkc_diag* e = nullptr;
            if(jitkc_launch(art, args, streams[t], &e) != JITKC_OK)
            {
                if(!launchFails++)
                    firstErr = jitkc_diag_message(e);
            }
            jitkc_diag_destroy(e);
            jitkc_args_destroy(args);
        });
    go = true;
    for(auto& x : th)
        x.join();
    RW_HIP(hipDeviceSynchronize());
    int good = 0;
    for(int t = 0; t < T; ++t)
        good += correct(*outs[t]);
    check("8 threads, 8 streams, one fresh artifact",
          launchFails == 0 && good == T,
          std::to_string(good) + "/8 correct " + firstErr);

    // 2. The null stream.
    DevBuf c0(n * 4);
    c0.fill(0xff);
    jitkc_args* args = argsFor(da, db, c0, n);
    jitkc_status s = jitkc_launch(art, args, nullptr, &d);
    RW_HIP(hipDeviceSynchronize());
    check("null stream", s == JITKC_OK && correct(c0), s == JITKC_OK ? "" : jitkc_diag_message(d));
    jitkc_args_destroy(args);

    // 3. Capture without prepare: a diagnostic; prepare, then capture and replay.
    jitkc_artifact* fresh = compileVecadd(ctx, k, target, 128);
    DevBuf c1(n * 4);
    c1.fill(0xff);
    args = argsFor(da, db, c1, n);
    hipStream_t cs = streams[0];
    hipGraph_t graph = nullptr;
    RW_HIP(hipStreamBeginCapture(cs, hipStreamCaptureModeGlobal));
    jitkc_diag* e = nullptr;
    s = jitkc_launch(fresh, args, cs, &e);
    RW_HIP(hipStreamEndCapture(cs, &graph));
    if(graph)
        RW_HIP(hipGraphDestroy(graph));
    const std::string msg = e ? jitkc_diag_message(e) : "";
    check("capture before prepare is a diagnostic",
          s == JITKC_ERROR_RUNTIME && msg.find("jitkc_artifact_prepare") != std::string::npos,
          msg);
    jitkc_diag_destroy(e);
    s = jitkc_artifact_prepare(fresh, 0, &d);
    check("prepare on device 0", s == JITKC_OK, s == JITKC_OK ? "" : jitkc_diag_message(d));
    RW_HIP(hipStreamBeginCapture(cs, hipStreamCaptureModeGlobal));
    s = jitkc_launch(fresh, args, cs, &d);
    RW_HIP(hipStreamEndCapture(cs, &graph));
    hipGraphExec_t exec;
    RW_HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    RW_HIP(hipGraphLaunch(exec, cs));
    RW_HIP(hipStreamSynchronize(cs));
    check("captured launch replays",
          s == JITKC_OK && correct(c1),
          s == JITKC_OK ? "" : jitkc_diag_message(d));
    RW_HIP(hipGraphExecDestroy(exec));
    RW_HIP(hipGraphDestroy(graph));
    jitkc_args_destroy(args);

    // 4. A fact violation is refused before HIP is called (vadd: n >= 1).
    args = argsFor(da, db, c1, 0);
    s = jitkc_launch(fresh, args, nullptr, &e);
    check("fact violation refused",
          s != JITKC_OK && s != JITKC_ERROR_RUNTIME,
          e ? jitkc_diag_message(e) : "");
    jitkc_diag_destroy(e);
    jitkc_args_destroy(args);

    for(hipStream_t st : streams)
        RW_HIP(hipStreamDestroy(st));
    jitkc_artifact_destroy(fresh);
    jitkc_artifact_destroy(art);
    jitkc_kernel_destroy(k);
    jitkc_context_destroy(ctx);
    std::printf("%s\n", fails ? "FAILED" : "ALL PASSED");
    return fails != 0;
}
