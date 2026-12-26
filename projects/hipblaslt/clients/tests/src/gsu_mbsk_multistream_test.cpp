/*******************************************************************************
 *
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/

// Regression for the shared GSU synchronizer (ROCM-36514, ROCM-31842, #13316).
//
// A GSU>1 MultipleBufferSingleKernel kernel uses one flag block and then clears
// it. GSU=2 busy-waits until that flag is 1. GSU>2 only uses atomic_dec to
// elect the reducer, so a shared flag returns a wrong result instead of
// hanging. The flag block is carved from that launch's workspace when the
// workspace is large enough, and cleared on the stream that runs the kernel.
// Two launches that do not share a workspace therefore do not share flags,
// including two hipGraphs captured on one stream and replayed together, and
// two extension-API Gemms initialized on the default stream.
//
// gfx942 only. A is ones. Each launch has its own B, so the partials in the
// workspace differ: the MBSK reduction does not apply alpha, and alpha is
// multiplied only when D is written. Each launch also has its own D segment,
// filled with a sentinel first, and is compared with a one-at-a-time run.
// A solution whose reported workspace is 0 did not carve flags (GSU=1,
// including an auto-GSU solution that runs as 1) and is skipped. GSU=2 can
// wedge the queue; on a stall the process exits without hipFree.
//
// The tests above prefer GSU=2, the case that hangs. The SplitK3 tests force
// GSU=3 through GemmTuning, for fp16 and bf16, to cover the wrong results.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace
{
    struct Shape
    {
        int64_t m, n, k;
    };
    constexpr Shape kShapes[] = {
        {256, 64, 8192},
        {256, 128, 8192},
        {128, 128, 4096},
        {512, 64, 4096},
        {64, 64, 4096},
    };

    constexpr int      kThreads      = 2;
    constexpr int      kIterations   = 32;
    constexpr int      kGraphReps    = 32;
    constexpr int      kExtIters     = 32;
    constexpr int      kStallSeconds = 45;
    constexpr uint16_t kFp16One      = 0x3c00;

    bool gpuAvailable()
    {
        int deviceCount = 0;
        return hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0;
    }

    int parseFixedGsu(const std::string& name)
    {
        const auto marker = name.find("_GSUAMBSK_");
        if(marker == std::string::npos || marker == 0)
            return 0;
        const auto token = name.rfind("_GSU", marker - 1);
        if(token == std::string::npos)
            return 0;
        if(name.compare(token, 5, "_GSUn") == 0)
            return -1;
        int gsu = 0;
        if(std::sscanf(name.c_str() + token, "_GSU%d", &gsu) != 1 || gsu <= 0)
            return 0;
        return gsu;
    }

    struct Resources
    {
        hipblasLtHandle_t        handle = nullptr;
        hipblasLtMatmulDesc_t    desc   = nullptr;
        hipblasLtMatrixLayout_t  layA = nullptr, layB = nullptr, layD = nullptr;
        void*                    dA = nullptr;
        std::vector<void*>       dD, dB, dWs;
        std::vector<hipStream_t> streams;

        ~Resources()
        {
            for(auto s : streams)
                if(s)
                    static_cast<void>(hipStreamDestroy(s));
            for(auto p : dD)
                static_cast<void>(hipFree(p));
            for(auto p : dB)
                static_cast<void>(hipFree(p));
            for(auto p : dWs)
                static_cast<void>(hipFree(p));
            static_cast<void>(hipFree(dA));
            if(layA)
                hipblasLtMatrixLayoutDestroy(layA);
            if(layB)
                hipblasLtMatrixLayoutDestroy(layB);
            if(layD)
                hipblasLtMatrixLayoutDestroy(layD);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
            if(handle)
                hipblasLtDestroy(handle);
        }
    };

    struct Chosen
    {
        hipblasLtMatmulAlgo_t algo{};
        std::string           name;
        size_t                workspace = 0;
        Shape                 shape{};
        int                   gsu = 0;
    };

    bool pickSolution(Resources& r, Chosen& out)
    {
        std::vector<hipblasLtMatmulHeuristicResult_t> algos;
        if(hipblaslt_ext::getAllAlgos(r.handle,
                                      hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                      HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      HIP_R_16F,
                                      HIP_R_16F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIPBLAS_COMPUTE_32F,
                                      algos)
               != HIPBLAS_STATUS_SUCCESS
           || algos.empty())
            return false;

        hipblasLtMatmulHeuristicResult_t* best = nullptr;
        int                               bestGsu = 0;
        std::string                       bestName;
        size_t                            bestWs = 0;
        Shape                             bestShape{};
        const float                       alpha = 1.f, beta = 0.f;
        for(const Shape& shape : kShapes)
        {
            if(r.layA)
                hipblasLtMatrixLayoutDestroy(r.layA);
            if(r.layB)
                hipblasLtMatrixLayoutDestroy(r.layB);
            if(r.layD)
                hipblasLtMatrixLayoutDestroy(r.layD);
            r.layA = r.layB = r.layD = nullptr;
            if(hipblasLtMatrixLayoutCreate(&r.layA, HIP_R_16F, shape.m, shape.k, shape.m)
                   != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatrixLayoutCreate(&r.layB, HIP_R_16F, shape.k, shape.n, shape.k)
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatrixLayoutCreate(&r.layD, HIP_R_32F, shape.m, shape.n, shape.m)
                      != HIPBLAS_STATUS_SUCCESS)
                continue;
            for(auto& candidate : algos)
            {
                const std::string name
                    = hipblaslt_ext::getSolutionNameFromAlgo(r.handle, candidate.algo);
                if(name.find("_GSUAMBSK_") == std::string::npos
                   || name.find("ISA942") == std::string::npos)
                    continue;
                const int gsu = parseFixedGsu(name);
                if(gsu == 1 || gsu == 0)
                    continue;
                size_t workspace = 0;
                if(hipblaslt_ext::matmulIsAlgoSupported(r.handle,
                                                        r.desc,
                                                        &alpha,
                                                        r.layA,
                                                        r.layB,
                                                        &beta,
                                                        r.layD,
                                                        r.layD,
                                                        candidate.algo,
                                                        workspace)
                   != HIPBLAS_STATUS_SUCCESS)
                    continue;
                // GSU=1, including auto-GSU that will run as GSU=1, reports no
                // flag bytes. Those kernels never touch the synchronizer.
                if(workspace == 0)
                    continue;
                const bool better = best == nullptr || (gsu == 2 && bestGsu != 2);
                if(!better)
                    continue;
                best      = &candidate;
                bestGsu   = gsu;
                bestName  = name;
                bestWs    = workspace;
                bestShape = shape;
                if(gsu == 2)
                    break;
            }
            if(best && bestGsu == 2)
                break;
        }
        if(!best)
            return false;
        out.algo      = best->algo;
        out.name      = bestName;
        out.workspace = bestWs;
        out.shape     = bestShape;
        out.gsu       = bestGsu;
        return true;
    }

    void logChosen(const char* which, const hipDeviceProp_t& prop, const Chosen& chosen)
    {
        std::fprintf(stderr,
                     "[GsuMbsk_pre_checkin] %s CUs=%d shape=%ldx%ldx%ld GSU=%d workspace=%zu %s\n",
                     which,
                     prop.multiProcessorCount,
                     static_cast<long>(chosen.shape.m),
                     static_cast<long>(chosen.shape.n),
                     static_cast<long>(chosen.shape.k),
                     chosen.gsu,
                     chosen.workspace,
                     chosen.name.c_str());
    }

    // 0 run, 1 skip, 2 failure already recorded.
    int prepare(Resources& r, Chosen& chosen, const char* which, std::string& skip)
    {
        if(!gpuAvailable())
        {
            skip = "No GPU available";
            return 1;
        }
        hipDeviceProp_t prop{};
        if(hipGetDeviceProperties(&prop, 0) != hipSuccess)
        {
            ADD_FAILURE() << "hipGetDeviceProperties failed";
            return 2;
        }
        if(std::string(prop.gcnArchName).find("gfx942") == std::string::npos)
        {
            skip = std::string("scoped to gfx942, this device is ") + prop.gcnArchName;
            return 1;
        }
        if(hipblasLtCreate(&r.handle) != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatmulDescCreate(&r.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F)
                  != HIPBLAS_STATUS_SUCCESS)
        {
            ADD_FAILURE() << "hipBLASLt setup failed";
            return 2;
        }
        const hipblasOperation_t opN = HIPBLAS_OP_N;
        hipblasLtMatmulDescSetAttribute(r.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
        hipblasLtMatmulDescSetAttribute(r.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        if(!pickSolution(r, chosen))
        {
            skip = "No gfx942 GSU>1 GSUAMBSK solution with a non-zero workspace";
            return 1;
        }
        logChosen(which, prop, chosen);
        const size_t          nA = static_cast<size_t>(chosen.shape.m * chosen.shape.k);
        std::vector<uint16_t> onesA(nA, kFp16One);
        if(hipMalloc(&r.dA, nA * sizeof(uint16_t)) != hipSuccess
           || hipMemcpy(r.dA, onesA.data(), nA * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess)
        {
            ADD_FAILURE() << "A/B allocation failed";
            return 2;
        }
        return 0;
    }

    void* segment(void* base, size_t index, size_t elements)
    {
        return static_cast<unsigned char*>(base) + index * elements * sizeof(float);
    }

    void stallExit(const char* what)
    {
        std::fprintf(stderr,
                     "\n[  FAILED  ] GsuMbsk_pre_checkin %s wedged.\n"
                     "  See ROCM-36514 / ROCM-31842 / #13316. Exiting without cleanup because hipFree would block.\n\n",
                     what);
        std::fflush(stderr);
        std::_Exit(1);
    }

    bool drain(const std::vector<hipStream_t>& streams, const char* what)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kStallSeconds);
        for(;;)
        {
            bool pending = false;
            for(auto stream : streams)
            {
                const hipError_t query = hipStreamQuery(stream);
                if(query == hipErrorNotReady)
                {
                    pending = true;
                    static_cast<void>(hipGetLastError());
                }
                else if(query != hipSuccess)
                    return false;
            }
            if(!pending)
                return true;
            if(std::chrono::steady_clock::now() > deadline)
            {
                stallExit(what);
                return false;
            }
        }
    }

    __global__ void hold(unsigned long long ticks)
    {
        unsigned long long t0 = wall_clock64();
        while(wall_clock64() - t0 < ticks)
        {
        }
    }

    // Exact fp16 for integers 1..1024.
    uint16_t fp16PositiveInt(int value)
    {
        int shift = 0;
        int x     = value;
        while(x > 1)
        {
            x >>= 1;
            ++shift;
        }
        const int stored   = shift + 15;
        const int mantissa = (value << (10 - shift)) & 0x3ff;
        return static_cast<uint16_t>((stored << 10) | mantissa);
    }

    void allocateDistinctB(Resources& r, int count, size_t nB, std::vector<void*>& out)
    {
        out.assign(static_cast<size_t>(count), nullptr);
        for(int i = 0; i < count; ++i)
        {
            std::vector<uint16_t> host(nB, fp16PositiveInt(1 + i));
            ASSERT_EQ(hipMalloc(&out[static_cast<size_t>(i)], nB * sizeof(uint16_t)), hipSuccess);
            r.dB.push_back(out[static_cast<size_t>(i)]);
            ASSERT_EQ(hipMemcpy(out[static_cast<size_t>(i)],
                                host.data(),
                                nB * sizeof(uint16_t),
                                hipMemcpyHostToDevice),
                      hipSuccess);
        }
    }

    void serialReferences(Resources&                    r,
                          const Chosen&                chosen,
                          const std::vector<float>&    alphas,
                          const std::vector<void*>&    bPtrs,
                          std::vector<std::vector<float>>& out)
    {
        const size_t nD     = static_cast<size_t>(chosen.shape.m * chosen.shape.n);
        void*        d      = nullptr;
        void*        ws     = nullptr;
        hipStream_t  stream = nullptr;
        ASSERT_EQ(hipMalloc(&d, nD * sizeof(float)), hipSuccess);
        if(chosen.workspace)
            ASSERT_EQ(hipMalloc(&ws, chosen.workspace), hipSuccess);
        ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
        out.assign(alphas.size(), {});
        const float beta = 0.f;
        for(size_t i = 0; i < alphas.size(); ++i)
        {
            float alpha = alphas[i];
            ASSERT_EQ(hipMemsetAsync(d, 0xff, nD * sizeof(float), stream), hipSuccess);
            ASSERT_EQ(hipblasLtMatmul(r.handle,
                                      r.desc,
                                      &alpha,
                                      r.dA,
                                      r.layA,
                                      bPtrs[i],
                                      r.layB,
                                      &beta,
                                      d,
                                      r.layD,
                                      d,
                                      r.layD,
                                      &chosen.algo,
                                      ws,
                                      chosen.workspace,
                                      stream),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            out[i].resize(nD);
            ASSERT_EQ(hipMemcpy(out[i].data(), d, nD * sizeof(float), hipMemcpyDeviceToHost),
                      hipSuccess);
        }
        static_cast<void>(hipStreamDestroy(stream));
        static_cast<void>(hipFree(d));
        static_cast<void>(hipFree(ws));
    }

    void expectSegment(void* device, const std::vector<float>& ref, const std::string& what)
    {
        std::vector<float> got(ref.size());
        ASSERT_EQ(hipMemcpy(got.data(), device, ref.size() * sizeof(float), hipMemcpyDeviceToHost),
                  hipSuccess);
        size_t bad      = 0;
        float  firstGot = 0.f, firstRef = 0.f;
        for(size_t i = 0; i < ref.size(); ++i)
        {
            if(got[i] != ref[i])
            {
                if(bad == 0)
                {
                    firstGot = got[i];
                    firstRef = ref[i];
                }
                ++bad;
            }
        }
        EXPECT_EQ(bad, 0u) << what << " first got " << firstGot << " ref " << firstRef;
    }

    void fillAlphas(std::vector<float>& alphas, int streams, int count)
    {
        alphas.resize(static_cast<size_t>(streams * count));
        for(int idx = 0; idx < streams; ++idx)
            for(int i = 0; i < count; ++i)
                alphas[static_cast<size_t>(idx * count + i)] = static_cast<float>(1 + i + idx * 1000);
    }

    TEST(GsuMbsk_pre_checkin, OverlappingStreamsMatchReference)
    {
        Resources   r;
        Chosen      chosen;
        std::string skip;
        const int   prep = prepare(r, chosen, "OverlappingStreams", skip);
        if(prep == 1)
            GTEST_SKIP() << skip;
        if(prep != 0)
            return;

        const size_t       nD = static_cast<size_t>(chosen.shape.m * chosen.shape.n);
        const size_t       nB = static_cast<size_t>(chosen.shape.k * chosen.shape.n);
        std::vector<float> alphas;
        std::vector<void*> bPtrs;
        fillAlphas(alphas, kThreads, kIterations);
        allocateDistinctB(r, kThreads * kIterations, nB, bPtrs);
        if(HasFailure())
            return;
        std::vector<std::vector<float>> refs;
        serialReferences(r, chosen, alphas, bPtrs, refs);
        if(HasFailure())
            return;

        for(int idx = 0; idx < kThreads; ++idx)
        {
            void* d  = nullptr;
            void* ws = nullptr;
            ASSERT_EQ(hipMalloc(&d, static_cast<size_t>(kIterations) * nD * sizeof(float)), hipSuccess);
            if(chosen.workspace)
                ASSERT_EQ(hipMalloc(&ws, chosen.workspace), hipSuccess);
            r.dD.push_back(d);
            r.dWs.push_back(ws);
            hipStream_t stream = nullptr;
            ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
            r.streams.push_back(stream);
        }

        const float              beta = 0.f;
        std::mutex               apiLock;
        std::atomic<bool>        launchFailed{false};
        std::vector<std::thread> threads;
        for(int idx = 0; idx < kThreads; ++idx)
        {
            threads.emplace_back([&, idx] {
                for(int iter = 0; iter < kIterations; ++iter)
                {
                    void* out = segment(r.dD[idx], static_cast<size_t>(iter), nD);
                    if(hipMemsetAsync(out, 0xff, nD * sizeof(float), r.streams[idx]) != hipSuccess)
                    {
                        launchFailed.store(true);
                        return;
                    }
                    const size_t                alphaIndex = static_cast<size_t>(idx * kIterations + iter);
                    std::lock_guard<std::mutex> lock(apiLock);
                    if(hipblasLtMatmul(r.handle,
                                       r.desc,
                                       &alphas[alphaIndex],
                                       r.dA,
                                       r.layA,
                                       bPtrs[alphaIndex],
                                       r.layB,
                                       &beta,
                                       out,
                                       r.layD,
                                       out,
                                       r.layD,
                                       &chosen.algo,
                                       r.dWs[idx],
                                       chosen.workspace,
                                       r.streams[idx])
                       != HIPBLAS_STATUS_SUCCESS)
                        launchFailed.store(true);
                }
            });
        }
        for(auto& thread : threads)
            thread.join();
        ASSERT_FALSE(launchFailed.load());
        ASSERT_TRUE(drain(r.streams, "overlapping streams"));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        for(int idx = 0; idx < kThreads; ++idx)
            for(int iter = 0; iter < kIterations; ++iter)
                expectSegment(segment(r.dD[idx], static_cast<size_t>(iter), nD),
                              refs[static_cast<size_t>(idx * kIterations + iter)],
                              "stream " + std::to_string(idx) + " iter " + std::to_string(iter));
    }

    TEST(GsuMbsk_pre_checkin, GraphsCapturedOnOneStreamMatchReference)
    {
        Resources   r;
        Chosen      chosen;
        std::string skip;
        const int   prep = prepare(r, chosen, "GraphsCapturedOnOneStream", skip);
        if(prep == 1)
            GTEST_SKIP() << skip;
        if(prep != 0)
            return;

        const size_t       nD = static_cast<size_t>(chosen.shape.m * chosen.shape.n);
        const size_t       nB = static_cast<size_t>(chosen.shape.k * chosen.shape.n);
        std::vector<float> alphas;
        std::vector<void*> bPtrs;
        fillAlphas(alphas, kThreads, kGraphReps);
        allocateDistinctB(r, kThreads * kGraphReps, nB, bPtrs);
        if(HasFailure())
            return;
        std::vector<std::vector<float>> refs;
        serialReferences(r, chosen, alphas, bPtrs, refs);
        if(HasFailure())
            return;

        for(int idx = 0; idx < kThreads; ++idx)
        {
            void* d  = nullptr;
            void* ws = nullptr;
            ASSERT_EQ(hipMalloc(&d, static_cast<size_t>(kGraphReps) * nD * sizeof(float)), hipSuccess);
            if(chosen.workspace)
                ASSERT_EQ(hipMalloc(&ws, chosen.workspace), hipSuccess);
            r.dD.push_back(d);
            r.dWs.push_back(ws);
            hipStream_t stream = nullptr;
            ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
            r.streams.push_back(stream);
        }

        {
            const float beta  = 0.f;
            float       alpha = alphas[0];
            ASSERT_EQ(hipblasLtMatmul(r.handle,
                                      r.desc,
                                      &alpha,
                                      r.dA,
                                      r.layA,
                                      bPtrs[0],
                                      r.layB,
                                      &beta,
                                      r.dD[0],
                                      r.layD,
                                      r.dD[0],
                                      r.layD,
                                      &chosen.algo,
                                      r.dWs[0],
                                      chosen.workspace,
                                      r.streams[0]),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipStreamSynchronize(r.streams[0]), hipSuccess);
        }

        const float                 beta = 0.f;
        std::vector<hipGraphExec_t> execs(static_cast<size_t>(kThreads * kGraphReps), nullptr);
        for(int idx = 0; idx < kThreads; ++idx)
            for(int rep = 0; rep < kGraphReps; ++rep)
            {
                const size_t slot  = static_cast<size_t>(idx * kGraphReps + rep);
                void*        out   = segment(r.dD[idx], static_cast<size_t>(rep), nD);
                hipGraph_t   graph = nullptr;
                ASSERT_EQ(hipStreamBeginCapture(r.streams[0], hipStreamCaptureModeGlobal), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(out, 0xff, nD * sizeof(float), r.streams[0]), hipSuccess);
                ASSERT_EQ(hipblasLtMatmul(r.handle,
                                          r.desc,
                                          &alphas[slot],
                                          r.dA,
                                          r.layA,
                                          bPtrs[slot],
                                          r.layB,
                                          &beta,
                                          out,
                                          r.layD,
                                          out,
                                          r.layD,
                                          &chosen.algo,
                                          r.dWs[idx],
                                          chosen.workspace,
                                          r.streams[0]),
                          HIPBLAS_STATUS_SUCCESS);
                ASSERT_EQ(hipStreamEndCapture(r.streams[0], &graph), hipSuccess);
                size_t nodes = 0;
                ASSERT_EQ(hipGraphGetNodes(graph, nullptr, &nodes), hipSuccess);
                ASSERT_GE(nodes, 2u);
                ASSERT_EQ(hipGraphInstantiate(&execs[slot], graph, nullptr, nullptr, 0), hipSuccess);
                ASSERT_EQ(hipGraphDestroy(graph), hipSuccess);
            }

        int wall = 0;
        ASSERT_EQ(hipDeviceGetAttribute(&wall, hipDeviceAttributeWallClockRate, 0), hipSuccess);
        const unsigned long long ticks = static_cast<unsigned long long>(wall) * 20;
        // One hold aligns the streams. Further holds would leave only one GEMM
        // in flight on each stream, and a single pair still completes.
        hold<<<1, 1, 0, r.streams[0]>>>(ticks);
        hold<<<1, 1, 0, r.streams[1]>>>(ticks);
        for(int rep = 0; rep < kGraphReps; ++rep)
        {
            ASSERT_EQ(hipGraphLaunch(execs[static_cast<size_t>(rep)], r.streams[0]), hipSuccess);
            ASSERT_EQ(hipGraphLaunch(execs[static_cast<size_t>(kGraphReps + rep)], r.streams[1]),
                      hipSuccess);
        }
        ASSERT_TRUE(drain(r.streams, "graph replay"));
        for(int idx = 0; idx < kThreads; ++idx)
            for(int rep = 0; rep < kGraphReps; ++rep)
                expectSegment(segment(r.dD[idx], static_cast<size_t>(rep), nD),
                              refs[static_cast<size_t>(idx * kGraphReps + rep)],
                              "graph " + std::to_string(idx) + " rep " + std::to_string(rep));
        for(auto exec : execs)
            EXPECT_EQ(hipGraphExecDestroy(exec), hipSuccess);
    }

    TEST(GsuMbsk_pre_checkin, ExtensionInitOnStreamZeroRunsOnTwoStreams)
    {
        Resources   r;
        Chosen      chosen;
        std::string skip;
        const int   prep = prepare(r, chosen, "ExtensionInitOnStreamZero", skip);
        if(prep == 1)
            GTEST_SKIP() << skip;
        if(prep != 0)
            return;

        const size_t       nD = static_cast<size_t>(chosen.shape.m * chosen.shape.n);
        const size_t       nB = static_cast<size_t>(chosen.shape.k * chosen.shape.n);
        std::vector<float> alphas;
        std::vector<void*> bPtrs;
        fillAlphas(alphas, kThreads, kExtIters);
        allocateDistinctB(r, kThreads * kExtIters, nB, bPtrs);
        if(HasFailure())
            return;
        std::vector<std::vector<float>> refs;
        serialReferences(r, chosen, alphas, bPtrs, refs);
        if(HasFailure())
            return;

        for(int idx = 0; idx < kThreads; ++idx)
        {
            void* d  = nullptr;
            void* ws = nullptr;
            ASSERT_EQ(hipMalloc(&d, static_cast<size_t>(kExtIters) * nD * sizeof(float)), hipSuccess);
            if(chosen.workspace)
                ASSERT_EQ(hipMalloc(&ws, chosen.workspace), hipSuccess);
            r.dD.push_back(d);
            r.dWs.push_back(ws);
            hipStream_t stream = nullptr;
            ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
            r.streams.push_back(stream);
        }

        const float beta = 0.f;
        std::vector<hipblaslt_ext::Gemm> gemms0;
        std::vector<hipblaslt_ext::Gemm> gemms1;
        gemms0.reserve(kExtIters);
        gemms1.reserve(kExtIters);
        for(int iter = 0; iter < kExtIters; ++iter)
        {
            gemms0.emplace_back(r.handle, HIPBLAS_OP_N, HIPBLAS_OP_N, HIP_R_16F, HIP_R_16F,
                                HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F);
            gemms1.emplace_back(r.handle, HIPBLAS_OP_N, HIPBLAS_OP_N, HIP_R_16F, HIP_R_16F,
                                HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F);
            hipblaslt_ext::Gemm* pair[kThreads] = {&gemms0.back(), &gemms1.back()};
            for(int idx = 0; idx < kThreads; ++idx)
            {
                const size_t slot = static_cast<size_t>(idx * kExtIters + iter);
                void*        out  = segment(r.dD[idx], static_cast<size_t>(iter), nD);
                pair[idx]->setMaxWorkspaceBytes(chosen.workspace);
                ASSERT_EQ(pair[idx]->setProblem(r.desc, &alphas[slot], r.dA, r.layA, bPtrs[slot], r.layB,
                                                &beta, out, r.layD, out, r.layD),
                          HIPBLAS_STATUS_SUCCESS);
                // initialize on the default stream; run below uses the other streams.
                ASSERT_EQ(pair[idx]->initialize(chosen.algo, r.dWs[idx], false, nullptr),
                          HIPBLAS_STATUS_SUCCESS);
                ASSERT_EQ(hipMemsetAsync(out, 0xff, nD * sizeof(float), r.streams[idx]), hipSuccess);
            }
        }
        int wall = 0;
        ASSERT_EQ(hipDeviceGetAttribute(&wall, hipDeviceAttributeWallClockRate, 0), hipSuccess);
        const unsigned long long ticks = static_cast<unsigned long long>(wall) * 20;
        hold<<<1, 1, 0, r.streams[0]>>>(ticks);
        hold<<<1, 1, 0, r.streams[1]>>>(ticks);
        std::atomic<int> failures{0};
        std::thread      t0([&] {
            for(int iter = 0; iter < kExtIters; ++iter)
                if(gemms0[iter].run(r.streams[0]) != HIPBLAS_STATUS_SUCCESS)
                    failures.fetch_add(1);
        });
        std::thread t1([&] {
            for(int iter = 0; iter < kExtIters; ++iter)
                if(gemms1[iter].run(r.streams[1]) != HIPBLAS_STATUS_SUCCESS)
                    failures.fetch_add(1);
        });
        t0.join();
        t1.join();
        ASSERT_TRUE(drain(r.streams, "extension run"));
        ASSERT_EQ(failures.load(), 0);
        for(int idx = 0; idx < kThreads; ++idx)
            for(int iter = 0; iter < kExtIters; ++iter)
                expectSegment(segment(r.dD[idx], static_cast<size_t>(iter), nD),
                              refs[static_cast<size_t>(idx * kExtIters + iter)],
                              "ext " + std::to_string(idx) + " iter " + std::to_string(iter));
    }

    struct SplitKCase
    {
        const char*        name;
        hipblasOperation_t opA;
        hipDataType        typeAB, typeD;
        uint16_t           one; // 1.0 in typeAB
        std::vector<Shape> shapes; // k is a power of two, so k * b is exact in typeD
    };

    // Exact bf16 for integers 1..256.
    uint16_t bf16PositiveInt(int value)
    {
        const float f = static_cast<float>(value);
        uint32_t    bits;
        std::memcpy(&bits, &f, sizeof(bits));
        return static_cast<uint16_t>(bits >> 16);
    }

    float decodeD(const unsigned char* d, size_t i, hipDataType type)
    {
        float value;
        if(type == HIP_R_32F)
        {
            std::memcpy(&value, d + i * sizeof(float), sizeof(value));
            return value;
        }
        uint16_t half;
        std::memcpy(&half, d + i * sizeof(half), sizeof(half));
        const uint32_t bits = static_cast<uint32_t>(half) << 16;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    // Two streams on one handle, one workspace per stream, every launch at the
    // given GSU. A is ones and B is the constant b, so D is k * b. b differs
    // per launch, so partials left by another launch give a wrong D.
    void runSplitK(const SplitKCase& c, uint16_t splitK)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        hipDeviceProp_t prop{};
        ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
        if(std::string(prop.gcnArchName).find("gfx942") == std::string::npos)
            GTEST_SKIP() << "scoped to gfx942, this device is " << prop.gcnArchName;

        Resources r;
        ASSERT_EQ(hipblasLtCreate(&r.handle), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        const hipblasOperation_t opB = HIPBLAS_OP_N;
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      r.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &c.opA, sizeof(c.opA)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      r.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)),
                  HIPBLAS_STATUS_SUCCESS);

        std::vector<hipblasLtMatmulHeuristicResult_t> algos;
        ASSERT_EQ(hipblaslt_ext::getAllAlgos(r.handle,
                                             hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                             c.opA,
                                             opB,
                                             c.typeAB,
                                             c.typeAB,
                                             c.typeD,
                                             c.typeD,
                                             HIPBLAS_COMPUTE_32F,
                                             algos),
                  HIPBLAS_STATUS_SUCCESS);

        const float               alpha = 1.f, beta = 0.f;
        hipblaslt_ext::GemmTuning tuning;
        tuning.setSplitK(splitK);
        Chosen chosen;
        for(const Shape& shape : c.shapes)
        {
            const bool    transA = c.opA != HIPBLAS_OP_N;
            const int64_t rowsA  = transA ? shape.k : shape.m;
            const int64_t colsA  = transA ? shape.m : shape.k;
            for(auto* layout : {&r.layA, &r.layB, &r.layD})
                if(*layout)
                {
                    hipblasLtMatrixLayoutDestroy(*layout);
                    *layout = nullptr;
                }
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.layA, c.typeAB, rowsA, colsA, rowsA),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.layB, c.typeAB, shape.k, shape.n, shape.k),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.layD, c.typeD, shape.m, shape.n, shape.m),
                      HIPBLAS_STATUS_SUCCESS);
            hipblaslt_ext::Gemm query(
                r.handle, c.opA, opB, c.typeAB, c.typeAB, c.typeD, c.typeD, HIPBLAS_COMPUTE_32F);
            // setProblem rejects null; the query never reads the buffers.
            void* const unread = &r;
            ASSERT_EQ(query.setProblem(r.desc,
                                       &alpha,
                                       unread,
                                       r.layA,
                                       unread,
                                       r.layB,
                                       &beta,
                                       unread,
                                       r.layD,
                                       unread,
                                       r.layD),
                      HIPBLAS_STATUS_SUCCESS);
            for(auto& candidate : algos)
            {
                const std::string name
                    = hipblaslt_ext::getSolutionNameFromAlgo(r.handle, candidate.algo);
                size_t workspace = 0;
                if(name.find("_GSUAMBSK_") == std::string::npos
                   || name.find("ISA942") == std::string::npos
                   || query.isAlgoSupported(candidate.algo, tuning, workspace)
                          != HIPBLAS_STATUS_SUCCESS
                   || workspace == 0)
                    continue;
                chosen.algo      = candidate.algo;
                chosen.name      = name;
                chosen.workspace = workspace;
                chosen.shape     = shape;
                chosen.gsu       = splitK;
                break;
            }
            if(chosen.workspace)
                break;
        }
        if(!chosen.workspace)
            GTEST_SKIP() << "No gfx942 GSUAMBSK solution runs " << c.name << " at GSU=" << splitK;
        logChosen(c.name, prop, chosen);

        const size_t sizeD  = c.typeD == HIP_R_32F ? sizeof(float) : sizeof(uint16_t);
        const size_t nA     = static_cast<size_t>(chosen.shape.m * chosen.shape.k);
        const size_t nB     = static_cast<size_t>(chosen.shape.k * chosen.shape.n);
        const size_t nD     = static_cast<size_t>(chosen.shape.m * chosen.shape.n);
        const int    total  = kThreads * kExtIters;
        const size_t bytesD = nD * sizeD;

        std::vector<uint16_t> hostA(nA, c.one);
        std::vector<uint16_t> hostB(static_cast<size_t>(total) * nB);
        for(int i = 0; i < total; ++i)
            std::fill_n(hostB.begin() + static_cast<size_t>(i) * nB,
                        nB,
                        c.typeAB == HIP_R_16BF ? bf16PositiveInt(1 + i) : fp16PositiveInt(1 + i));
        ASSERT_EQ(hipMalloc(&r.dA, nA * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMemcpy(r.dA, hostA.data(), nA * sizeof(uint16_t), hipMemcpyHostToDevice),
                  hipSuccess);
        void* dB = nullptr;
        ASSERT_EQ(hipMalloc(&dB, hostB.size() * sizeof(uint16_t)), hipSuccess);
        r.dB.push_back(dB);
        ASSERT_EQ(
            hipMemcpy(dB, hostB.data(), hostB.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
            hipSuccess);
        for(int idx = 0; idx < kThreads; ++idx)
        {
            void*       d      = nullptr;
            void*       ws     = nullptr;
            hipStream_t stream = nullptr;
            ASSERT_EQ(hipMalloc(&d, static_cast<size_t>(kExtIters) * bytesD), hipSuccess);
            r.dD.push_back(d);
            ASSERT_EQ(hipMalloc(&ws, chosen.workspace), hipSuccess);
            r.dWs.push_back(ws);
            ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
            r.streams.push_back(stream);
        }

        const auto outOf = [&](int idx, int iter) {
            return static_cast<unsigned char*>(r.dD[idx]) + static_cast<size_t>(iter) * bytesD;
        };
        std::vector<hipblaslt_ext::Gemm> gemms;
        gemms.reserve(static_cast<size_t>(total));
        for(int slot = 0; slot < total; ++slot)
        {
            const int idx = slot / kExtIters;
            void*     out = outOf(idx, slot % kExtIters);
            gemms.emplace_back(
                r.handle, c.opA, opB, c.typeAB, c.typeAB, c.typeD, c.typeD, HIPBLAS_COMPUTE_32F);
            auto& gemm = gemms.back();
            gemm.setMaxWorkspaceBytes(chosen.workspace);
            ASSERT_EQ(gemm.setProblem(r.desc,
                                      &alpha,
                                      r.dA,
                                      r.layA,
                                      static_cast<uint16_t*>(dB) + static_cast<size_t>(slot) * nB,
                                      r.layB,
                                      &beta,
                                      out,
                                      r.layD,
                                      out,
                                      r.layD),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(gemm.initialize(chosen.algo, tuning, r.dWs[idx], false, r.streams[idx]),
                      HIPBLAS_STATUS_SUCCESS);
        }

        const auto wrongOutputs = [&](std::string& first) {
            int                        wrong = 0;
            std::vector<unsigned char> host(bytesD);
            for(int slot = 0; slot < total; ++slot)
            {
                if(hipMemcpy(host.data(),
                             outOf(slot / kExtIters, slot % kExtIters),
                             bytesD,
                             hipMemcpyDeviceToHost)
                   != hipSuccess)
                {
                    first = "hipMemcpy failed";
                    return -1;
                }
                const float want = static_cast<float>(chosen.shape.k * (1 + slot));
                for(size_t i = 0; i < nD; ++i)
                {
                    const float got = decodeD(host.data(), i, c.typeD);
                    if(got == want)
                        continue;
                    if(wrong++ == 0)
                        first = "stream " + std::to_string(slot / kExtIters) + " launch "
                                + std::to_string(slot % kExtIters) + " got " + std::to_string(got)
                                + " want " + std::to_string(want);
                    break;
                }
            }
            return wrong;
        };
        const auto clearD = [&] {
            for(void* d : r.dD)
                ASSERT_EQ(hipMemset(d, 0xff, static_cast<size_t>(kExtIters) * bytesD), hipSuccess);
        };

        // One launch at a time first: the kernel itself has to be right.
        std::string first;
        clearD();
        if(::testing::Test::HasFatalFailure())
            return;
        for(int slot = 0; slot < total; ++slot)
        {
            const hipStream_t stream = r.streams[slot / kExtIters];
            ASSERT_EQ(gemms[slot].run(stream), HIPBLAS_STATUS_SUCCESS);
            ASSERT_TRUE(drain({stream}, c.name));
        }
        ASSERT_EQ(wrongOutputs(first), 0) << "launches run one at a time: " << first;

        // Then both streams at once, queued behind a hold kernel.
        clearD();
        if(::testing::Test::HasFatalFailure())
            return;
        int wall = 0;
        ASSERT_EQ(hipDeviceGetAttribute(&wall, hipDeviceAttributeWallClockRate, 0), hipSuccess);
        const unsigned long long ticks = static_cast<unsigned long long>(wall) * 20;
        hold<<<1, 1, 0, r.streams[0]>>>(ticks);
        hold<<<1, 1, 0, r.streams[1]>>>(ticks);
        for(int iter = 0; iter < kExtIters; ++iter)
            for(int idx = 0; idx < kThreads; ++idx)
                ASSERT_EQ(gemms[idx * kExtIters + iter].run(r.streams[idx]),
                          HIPBLAS_STATUS_SUCCESS);
        ASSERT_TRUE(drain(r.streams, c.name));
        EXPECT_EQ(wrongOutputs(first), 0)
            << "of " << total << " outputs are wrong with two streams in flight; first: " << first;
    }

    TEST(GsuMbsk_pre_checkin, SplitK3Fp16MatchesExactResult)
    {
        runSplitK({"SplitK3Fp16",
                   HIPBLAS_OP_N,
                   HIP_R_16F,
                   HIP_R_32F,
                   kFp16One,
                   {{2048, 64, 2048}, {4096, 64, 1024}, {1024, 128, 2048}}},
                  3);
    }

    TEST(GsuMbsk_pre_checkin, SplitK3Bf16MatchesExactResult)
    {
        runSplitK({"SplitK3Bf16",
                   HIPBLAS_OP_T,
                   HIP_R_16BF,
                   HIP_R_16BF,
                   bf16PositiveInt(1),
                   {{6144, 8, 4096}, {4096, 8, 4096}, {2048, 64, 2048}}},
                  3);
    }
} // namespace
