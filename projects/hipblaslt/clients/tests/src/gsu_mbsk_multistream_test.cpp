/*******************************************************************************
 *
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/

// Regression test for the GSU MBSK synchronizer race (ROCM-31842, #13316).
//
// A GSU>1 MultipleBufferSingleKernel kernel busy-waits on a flag block and
// then clears it. The flag block is carved from that launch's workspace when
// the workspace is large enough, and cleared on the stream that runs the
// kernel. Two launches that do not share a workspace therefore do not share
// flags, including two hipGraphs captured on one stream and replayed together.
// When the workspace cannot hold the flags, the kernel uses the handle's
// shared buffer.
//
// gfx942 only. A and B are ones, so every output is K. A wrong reduction or a
// shared flag changes that value. GSU=2 can also wedge the queue; on a stall
// the process exits without hipFree, which would block too.
//
// The suite name contains pre_checkin so the shared CI filter
// (*smoke*:*quick*:*pre_checkin*:*nightly*-*known_bug*) selects it.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include "handle.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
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
    constexpr int      kIterations   = 200;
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
        void *                   dA = nullptr, *dB = nullptr;
        std::vector<void*>       dD, dWs;
        std::vector<hipStream_t> streams;

        ~Resources()
        {
            for(auto s : streams)
                if(s)
                    static_cast<void>(hipStreamDestroy(s));
            for(auto p : dD)
                static_cast<void>(hipFree(p));
            for(auto p : dWs)
                static_cast<void>(hipFree(p));
            static_cast<void>(hipFree(dA));
            static_cast<void>(hipFree(dB));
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
                if(name.find("_GSUAMBSK_") == std::string::npos || name.find("ISA942") == std::string::npos)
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

    void fillOnes(void* device, size_t elements)
    {
        std::vector<uint16_t> host(elements, kFp16One);
        ASSERT_EQ(hipMemcpy(device, host.data(), elements * sizeof(uint16_t), hipMemcpyHostToDevice),
                  hipSuccess);
    }

    size_t mismatchCount(void* device, size_t elements, float expected, float& first)
    {
        std::vector<float> host(elements);
        if(hipMemcpy(host.data(), device, elements * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
        {
            first = 0.f;
            return elements + 1;
        }
        size_t bad = 0;
        for(float value : host)
        {
            if(value != expected)
            {
                if(bad == 0)
                    first = value;
                ++bad;
            }
        }
        return bad;
    }

    // hipFree on a wedged queue blocks, so a stall ends the process.
    void stallExit(const char* what)
    {
        std::fprintf(stderr,
                     "\n[  FAILED  ] GsuMbsk_pre_checkin %s wedged.\n"
                     "  See ROCM-31842 / #13316. Exiting without cleanup because hipFree would block.\n\n",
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

    TEST(GsuFlagSlots_pre_checkin, HostIndexPastSixteenIsNull)
    {
        // No device allocation. gsuFlagsForProblem only reads Synchronizer.
        // The constructor calls hipGetDevice. This case only needs the slot
        // lookup, so the object is not constructed and no device is used.
        auto* raw = static_cast<_rocblaslt_handle*>(::operator new(sizeof(_rocblaslt_handle)));
        // Full slot table is about 25 MiB; keep it off the stack.
        std::vector<unsigned char> flags(_rocblaslt_handle::c_syncGsuSlots
                                         * _rocblaslt_handle::c_syncGsuSlotBytes);
        raw->Synchronizer = flags.data();

        EXPECT_EQ(raw->gsuFlagsForProblem(0), static_cast<void*>(flags.data()));
        void* previous = flags.data();
        for(size_t i = 1; i < _rocblaslt_handle::c_syncGsuSlots; ++i)
        {
            void* slot = raw->gsuFlagsForProblem(i);
            EXPECT_EQ(slot,
                      static_cast<void*>(flags.data() + i * _rocblaslt_handle::c_syncGsuSlotBytes));
            EXPECT_NE(slot, previous);
            previous = slot;
        }
        // A grouped GEMM wider than the slots used to be rejected even when the
        // solution never reads the flags. The slot lookup returns null, and the
        // grouped path keeps going.
        EXPECT_EQ(raw->gsuFlagsForProblem(16), nullptr);
        EXPECT_EQ(raw->gsuFlagsForProblem(32), nullptr);
        EXPECT_EQ(raw->gsuFlagsForProblem(64), nullptr);
        ::operator delete(raw);
    }

    TEST(GsuMbsk_pre_checkin, OverlappingStreamsMatchReference)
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
        const hipblasOperation_t opN = HIPBLAS_OP_N;
        hipblasLtMatmulDescSetAttribute(r.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
        hipblasLtMatmulDescSetAttribute(r.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

        Chosen chosen;
        if(!pickSolution(r, chosen))
            GTEST_SKIP() << "No gfx942 GSU>1 GSUAMBSK solution for the candidate shapes";

        std::fprintf(stderr,
                     "[GsuMbsk_pre_checkin] CUs=%d shape=%ldx%ldx%ld GSU=%d workspace=%zu %s\n",
                     prop.multiProcessorCount,
                     static_cast<long>(chosen.shape.m),
                     static_cast<long>(chosen.shape.n),
                     static_cast<long>(chosen.shape.k),
                     chosen.gsu,
                     chosen.workspace,
                     chosen.name.c_str());

        const size_t nA = static_cast<size_t>(chosen.shape.m * chosen.shape.k);
        const size_t nB = static_cast<size_t>(chosen.shape.k * chosen.shape.n);
        const size_t nD = static_cast<size_t>(chosen.shape.m * chosen.shape.n);
        ASSERT_EQ(hipMalloc(&r.dA, nA * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMalloc(&r.dB, nB * sizeof(uint16_t)), hipSuccess);
        fillOnes(r.dA, nA);
        fillOnes(r.dB, nB);

        for(int i = 0; i < kThreads; ++i)
        {
            void* d = nullptr;
            void* ws = nullptr;
            ASSERT_EQ(hipMalloc(&d, nD * sizeof(float)), hipSuccess);
            if(chosen.workspace)
                ASSERT_EQ(hipMalloc(&ws, chosen.workspace), hipSuccess);
            r.dD.push_back(d);
            r.dWs.push_back(ws);
            hipStream_t stream = nullptr;
            ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
            r.streams.push_back(stream);
        }

        const float             alpha = 1.f, beta = 0.f;
        std::mutex              apiLock;
        std::atomic<bool>       launchFailed{false};
        std::vector<std::thread> threads;
        for(int idx = 0; idx < kThreads; ++idx)
        {
            threads.emplace_back([&, idx] {
                for(int iter = 0; iter < kIterations; ++iter)
                {
                    std::lock_guard<std::mutex> lock(apiLock);
                    const hipblasStatus_t       status = hipblasLtMatmul(r.handle,
                                                                   r.desc,
                                                                   &alpha,
                                                                   r.dA,
                                                                   r.layA,
                                                                   r.dB,
                                                                   r.layB,
                                                                   &beta,
                                                                   r.dD[idx],
                                                                   r.layD,
                                                                   r.dD[idx],
                                                                   r.layD,
                                                                   &chosen.algo,
                                                                   r.dWs[idx],
                                                                   chosen.workspace,
                                                                   r.streams[idx]);
                    if(status != HIPBLAS_STATUS_SUCCESS)
                        launchFailed.store(true);
                }
            });
        }
        for(auto& thread : threads)
            thread.join();
        ASSERT_FALSE(launchFailed.load());
        ASSERT_TRUE(drain(r.streams, "overlapping streams"));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        const float expected = static_cast<float>(chosen.shape.k);
        float       first    = 0.f;
        EXPECT_EQ(mismatchCount(r.dD[0], nD, expected, first), 0u)
            << "stream 0 expected " << expected << " first " << first;
        EXPECT_EQ(mismatchCount(r.dD[1], nD, expected, first), 0u)
            << "stream 1 expected " << expected << " first " << first;
    }

    TEST(GsuMbsk_pre_checkin, GraphsCapturedOnOneStreamMatchReference)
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
        const hipblasOperation_t opN = HIPBLAS_OP_N;
        hipblasLtMatmulDescSetAttribute(r.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
        hipblasLtMatmulDescSetAttribute(r.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        Chosen chosen;
        if(!pickSolution(r, chosen))
            GTEST_SKIP() << "No gfx942 GSU>1 GSUAMBSK solution for the candidate shapes";

        const size_t nA = static_cast<size_t>(chosen.shape.m * chosen.shape.k);
        const size_t nB = static_cast<size_t>(chosen.shape.k * chosen.shape.n);
        const size_t nD = static_cast<size_t>(chosen.shape.m * chosen.shape.n);
        ASSERT_EQ(hipMalloc(&r.dA, nA * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMalloc(&r.dB, nB * sizeof(uint16_t)), hipSuccess);
        fillOnes(r.dA, nA);
        fillOnes(r.dB, nB);
        void* d1 = nullptr;
        void* d2 = nullptr;
        void* w1 = nullptr;
        void* w2 = nullptr;
        ASSERT_EQ(hipMalloc(&d1, nD * sizeof(float)), hipSuccess);
        ASSERT_EQ(hipMalloc(&d2, nD * sizeof(float)), hipSuccess);
        r.dD.push_back(d1);
        r.dD.push_back(d2);
        if(chosen.workspace)
        {
            ASSERT_EQ(hipMalloc(&w1, chosen.workspace), hipSuccess);
            ASSERT_EQ(hipMalloc(&w2, chosen.workspace), hipSuccess);
        }
        r.dWs.push_back(w1);
        r.dWs.push_back(w2);
        hipStream_t s1 = nullptr, s2 = nullptr;
        ASSERT_EQ(hipStreamCreate(&s1), hipSuccess);
        ASSERT_EQ(hipStreamCreate(&s2), hipSuccess);
        r.streams.push_back(s1);
        r.streams.push_back(s2);

        const float alpha = 1.f, beta = 0.f;
        // Load the code object before capture. A module load during capture fails.
        ASSERT_EQ(hipblasLtMatmul(r.handle,
                                  r.desc,
                                  &alpha,
                                  r.dA,
                                  r.layA,
                                  r.dB,
                                  r.layB,
                                  &beta,
                                  d1,
                                  r.layD,
                                  d1,
                                  r.layD,
                                  &chosen.algo,
                                  w1,
                                  chosen.workspace,
                                  s1),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipStreamSynchronize(s1), hipSuccess);

        auto capture = [&](void* out, void* ws, hipGraphExec_t* exec) {
            hipGraph_t graph = nullptr;
            ASSERT_EQ(hipStreamBeginCapture(s1, hipStreamCaptureModeGlobal), hipSuccess);
            ASSERT_EQ(hipblasLtMatmul(r.handle,
                                      r.desc,
                                      &alpha,
                                      r.dA,
                                      r.layA,
                                      r.dB,
                                      r.layB,
                                      &beta,
                                      out,
                                      r.layD,
                                      out,
                                      r.layD,
                                      &chosen.algo,
                                      ws,
                                      chosen.workspace,
                                      s1),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipStreamEndCapture(s1, &graph), hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(exec, graph, nullptr, nullptr, 0), hipSuccess);
            ASSERT_EQ(hipGraphDestroy(graph), hipSuccess);
        };
        hipGraphExec_t e1 = nullptr, e2 = nullptr;
        capture(d1, w1, &e1);
        capture(d2, w2, &e2);

        int wall = 0;
        ASSERT_EQ(hipDeviceGetAttribute(&wall, hipDeviceAttributeWallClockRate, 0), hipSuccess);
        const unsigned long long ticks = static_cast<unsigned long long>(wall) * 20;
        const float              expected = static_cast<float>(chosen.shape.k);
        for(int rep = 0; rep < 8; ++rep)
        {
            ASSERT_EQ(hipMemset(d1, 0xff, nD * sizeof(float)), hipSuccess);
            ASSERT_EQ(hipMemset(d2, 0xff, nD * sizeof(float)), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            hold<<<1, 1, 0, s1>>>(ticks);
            hold<<<1, 1, 0, s2>>>(ticks);
            ASSERT_EQ(hipGraphLaunch(e1, s1), hipSuccess);
            ASSERT_EQ(hipGraphLaunch(e2, s2), hipSuccess);
            ASSERT_TRUE(drain(r.streams, "graph replay")) << "graph replay " << rep;
            float first = 0.f;
            EXPECT_EQ(mismatchCount(d1, nD, expected, first), 0u)
                << "graph A rep " << rep << " expected " << expected << " first " << first;
            EXPECT_EQ(mismatchCount(d2, nD, expected, first), 0u)
                << "graph B rep " << rep << " expected " << expected << " first " << first;
        }
        EXPECT_EQ(hipGraphExecDestroy(e1), hipSuccess);
        EXPECT_EQ(hipGraphExecDestroy(e2), hipSuccess);
    }
} // namespace
