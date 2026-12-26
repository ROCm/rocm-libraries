// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU checks of jitkcLaunch / jitkcArtifactPrepare (launch on the caller's stream).
//   jitkc_test_launch <kernels dir> [target]
// - 8 threads launch one fresh artifact at once, each on its own stream: one module per device (the
//   process-wide cache), every result correct;
// - the null stream;
// - a launch during stream capture of an artifact not loaded on the device is a diagnostic that names
//   jitkcArtifactPrepare; after prepare the captured graph replays correctly;
// - a launch with an argument that violates a descriptor fact is refused before any HIP call.
#include "common/rowwise_test_util.h"
#include "common/test_util.h"

#include <atomic>
#include <thread>

using rw::DevBuf;

namespace
{

jitkcArtifact_t* compileVecadd(jitkcContext_t* ctx, jitkcKernel_t* k, const char* target, int block)
{
    jitkcKnobs_t* kn;
    jitkcKnobsCreate(k, &kn);
    jitkcDiag_t* d = nullptr;
    KNOB_OK(jitkcKnobsSetInt(kn, "block", block, &d));
    KNOB_OK(jitkcKnobsSetEnum(kn, "dtype", "f32", &d));
    const jitkcCompileOptions_t o{
        .structSize = sizeof(jitkcCompileOptions_t), .emit = 0, .fusionJson = nullptr};
    jitkcArtifact_t* a = nullptr;
    if(jitkcCompile(ctx, k, kn, target, &o, &a, &d) != JITKC_STATUS_SUCCESS)
    {
        std::printf("compile failed: %s\n", jitkcDiagMessage(d));
        std::exit(1);
    }
    jitkcKnobsDestroy(kn);
    return a;
}

jitkcArgs_t* argsFor(const DevBuf& a, const DevBuf& b, const DevBuf& c, int n)
{
    jitkcArgs_t* args;
    jitkcArgsCreate(&args);
    jitkcArgsSetPtr(args, "a", a.p);
    jitkcArgsSetPtr(args, "b", b.p);
    jitkcArgsSetPtr(args, "c", c.p);
    jitkcArgsSetInt(args, "n", n);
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
    const std::string desc = std::string(argv[1]) + "/vadd/vadd.jitkcd.json";
    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    jitkc_test::requireJit(ctx, "test_launch");
    jitkcKernel_t* k;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &k, &d) != JITKC_STATUS_SUCCESS)
    {
        std::printf("load failed: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    int fails = 0;
    const auto check = [&](const char* what, bool ok, const std::string& detail) {
        std::printf("  %-58s %s %s\n", what, ok ? "PASS" : "FAIL", detail.c_str());
        fails += !ok;
    };
    std::printf("C API %d\n", jitkcApiVersion());
    check("JITKC_API_VERSION 9", jitkcApiVersion() == 9, "");

    const int n = 1 << 16;
    const size_t bytes = static_cast<size_t>(n) * 4;
    const int threads = 8;
    std::vector<float> ha(n);
    std::vector<float> hb(n);
    for(int i = 0; i < n; ++i)
    {
        ha[i] = (float)(i % 251) - 100.0f;
        hb[i] = 0.5f * (float)(i % 7);
    }
    DevBuf da(bytes);
    DevBuf db(bytes);
    da.upload(std::vector<uint8_t>(reinterpret_cast<uint8_t*>(ha.data()),
                                   reinterpret_cast<uint8_t*>(ha.data()) + bytes));
    db.upload(std::vector<uint8_t>(reinterpret_cast<uint8_t*>(hb.data()),
                                   reinterpret_cast<uint8_t*>(hb.data()) + bytes));
    const auto correct = [&](const DevBuf& c) {
        std::vector<uint8_t> raw = c.download();
        const auto* g = reinterpret_cast<const float*>(raw.data());
        for(int i = 0; i < n; ++i)
        {
            if(g[i] != ha[i] + hb[i])
            {
                return false;
            }
        }
        return true;
    };

    // 1. Concurrent first launches of one artifact from 8 threads, one stream each.
    jitkcArtifact_t* art = compileVecadd(ctx, k, target, 256);
    std::vector<std::unique_ptr<DevBuf>> outs;
    std::vector<hipStream_t> streams(threads);
    for(int t = 0; t < threads; ++t)
    {
        outs.push_back(std::make_unique<DevBuf>(bytes));
        outs.back()->fill(0xff);
        RW_HIP(hipStreamCreate(&streams[t]));
    }
    std::atomic<int> launchFails{0};
    std::string firstErr;
    std::vector<std::thread> th;
    th.reserve(threads);
    std::atomic<bool> go{false};
    for(int t = 0; t < threads; ++t)
    {
        th.emplace_back([&, t] {
            RW_HIP(hipSetDevice(0));
            while(!go)
            {
                std::this_thread::yield();
            }
            jitkcArgs_t* args = argsFor(da, db, *outs[t], n);
            jitkcDiag_t* e = nullptr;
            if(jitkcLaunch(art, args, streams[t], &e) != JITKC_STATUS_SUCCESS)
            {
                if(!launchFails++)
                {
                    firstErr = jitkcDiagMessage(e);
                }
            }
            jitkcDiagDestroy(e);
            jitkcArgsDestroy(args);
        });
    }
    go = true;
    for(auto& x : th)
    {
        x.join();
    }
    RW_HIP(hipDeviceSynchronize());
    int good = 0;
    for(int t = 0; t < threads; ++t)
    {
        good += static_cast<int>(correct(*outs[t]));
    }
    check("8 threads, 8 streams, one fresh artifact",
          launchFails == 0 && good == threads,
          std::to_string(good) + "/8 correct " + firstErr);

    // 2. The null stream.
    DevBuf c0(bytes);
    c0.fill(0xff);
    jitkcArgs_t* args = argsFor(da, db, c0, n);
    jitkcStatus_t s = jitkcLaunch(art, args, nullptr, &d);
    RW_HIP(hipDeviceSynchronize());
    check("null stream",
          s == JITKC_STATUS_SUCCESS && correct(c0),
          s == JITKC_STATUS_SUCCESS ? "" : jitkcDiagMessage(d));
    jitkcArgsDestroy(args);

    // 3. Capture without prepare: a diagnostic; prepare, then capture and replay.
    jitkcArtifact_t* fresh = compileVecadd(ctx, k, target, 128);
    DevBuf c1(bytes);
    c1.fill(0xff);
    args = argsFor(da, db, c1, n);
    hipStream_t cs = streams[0];
    hipGraph_t graph = nullptr;
    RW_HIP(hipStreamBeginCapture(cs, hipStreamCaptureModeGlobal));
    jitkcDiag_t* e = nullptr;
    s = jitkcLaunch(fresh, args, cs, &e);
    RW_HIP(hipStreamEndCapture(cs, &graph));
    if(graph != nullptr)
    {
        RW_HIP(hipGraphDestroy(graph));
    }
    const std::string msg = (e != nullptr) ? jitkcDiagMessage(e) : "";
    check("capture before prepare is a diagnostic",
          s == JITKC_STATUS_RUNTIME_ERROR && msg.find("jitkcArtifactPrepare") != std::string::npos,
          msg);
    jitkcDiagDestroy(e);
    s = jitkcArtifactPrepare(fresh, 0, &d);
    check("prepare on device 0",
          s == JITKC_STATUS_SUCCESS,
          s == JITKC_STATUS_SUCCESS ? "" : jitkcDiagMessage(d));
    RW_HIP(hipStreamBeginCapture(cs, hipStreamCaptureModeGlobal));
    s = jitkcLaunch(fresh, args, cs, &d);
    RW_HIP(hipStreamEndCapture(cs, &graph));
    hipGraphExec_t exec;
    RW_HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    RW_HIP(hipGraphLaunch(exec, cs));
    RW_HIP(hipStreamSynchronize(cs));
    check("captured launch replays",
          s == JITKC_STATUS_SUCCESS && correct(c1),
          s == JITKC_STATUS_SUCCESS ? "" : jitkcDiagMessage(d));
    RW_HIP(hipGraphExecDestroy(exec));
    RW_HIP(hipGraphDestroy(graph));
    jitkcArgsDestroy(args);

    // 4. A fact violation is refused before HIP is called (vadd: n >= 1).
    args = argsFor(da, db, c1, 0);
    s = jitkcLaunch(fresh, args, nullptr, &e);
    check("fact violation refused",
          s != JITKC_STATUS_SUCCESS && s != JITKC_STATUS_RUNTIME_ERROR,
          (e != nullptr) ? jitkcDiagMessage(e) : "");
    jitkcDiagDestroy(e);
    jitkcArgsDestroy(args);

    for(hipStream_t st : streams)
    {
        RW_HIP(hipStreamDestroy(st));
    }
    jitkcArtifactDestroy(fresh);
    jitkcArtifactDestroy(art);
    jitkcKernelDestroy(k);
    jitkcContextDestroy(ctx);
    std::printf("%s\n", (fails != 0) ? "FAILED" : "ALL PASSED");
    return static_cast<int>(fails != 0);
}
