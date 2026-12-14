// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Helpers shared by the GEMM+A2A tests: the contract tests in contract_gemm_a2a_gtest.cpp and
// the other tests in ../fused_a2a_gtest.cpp. Stand-in copy-engine queues are enough: the
// library only stores their addresses.
//
// Part of the contract of experimental feature GEMM_A2A: the contract tests' results depend on
// these helpers, so changing this file needs a revision bump, as changing a contract test does
// (tools/scripts/check_experimental_api.py checks both).

#pragma once

#if !defined(ROCM_ENABLE_EXPERIMENTAL_APIS) || !ROCM_ENABLE_EXPERIMENTAL_APIS
#error "contract_gemm_a2a_helpers.hpp needs ROCM_ENABLE_EXPERIMENTAL_APIS defined to 1"
#endif
#include <hipblaslt/hipblaslt-experimental.h>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gemm_a2a_test
{
    inline bool gpuAvailable()
    {
        int deviceCount = 0;
        return hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0;
    }

    inline bool onGfx1250()
    {
        int             device = 0;
        hipDeviceProp_t prop{};
        return hipGetDevice(&device) == hipSuccess
               && hipGetDeviceProperties(&prop, device) == hipSuccess
               && std::string(prop.gcnArchName).find("gfx1250") != std::string::npos;
    }

    // A zeroed, fine-grained flag region on the current device, sized for
    // nChannels, as hipblasLtExperimentalSetDeviceComm_v2 requires of the caller.
    struct FlagRegion
    {
        explicit FlagRegion(uint32_t nChannels)
        {
            size_t bytes = 0;
            if(hipblasLtExperimentalDeviceCommFlagBytes(nChannels, &bytes) != HIPBLAS_STATUS_SUCCESS
               || hipExtMallocWithFlags(&ptr, bytes, hipDeviceMallocFinegrained) != hipSuccess)
                ptr = nullptr;
            else if(hipMemset(ptr, 0, bytes) != hipSuccess)
                ADD_FAILURE() << "hipMemset failed";
        }

        ~FlagRegion()
        {
            if(ptr)
                (void)hipFree(ptr);
        }

        FlagRegion(const FlagRegion&)            = delete;
        FlagRegion& operator=(const FlagRegion&) = delete;

        void* ptr = nullptr;
    };

    // Four plausible-looking addresses. The library stores a queue's fields
    // without interpreting them, so a test only needs them to be non-null.
    inline hipblasLtExperimentalSdmaQueue_t fakeQueue(uintptr_t base)
    {
        hipblasLtExperimentalSdmaQueue_t q{};
        q.queueBuf = reinterpret_cast<void*>(base);
        q.rptr     = reinterpret_cast<void*>(base + 0x100);
        q.wptr     = reinterpret_cast<void*>(base + 0x200);
        q.doorbell = reinterpret_cast<void*>(base + 0x300);
        return q;
    }

    /************************************************************************
     * Builder: lifecycle, the single-stage family rule, and attributes.
     * None of this needs a device.
     ***********************************************************************/

    class FusedA2ABuilder : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            ASSERT_EQ(hipblasLtExperimentalFusionCreate(&fused), HIPBLAS_STATUS_SUCCESS);
            ASSERT_NE(fused, nullptr);
        }

        void TearDown() override
        {
            if(fused)
                EXPECT_EQ(hipblasLtExperimentalFusionDestroy(fused), HIPBLAS_STATUS_SUCCESS);
        }

        hipblasStatus_t addA2A()
        {
            return hipblasLtExperimentalFusionAddEpilogue(
                fused, HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX);
        }

        hipblasStatus_t setExtent(int64_t am)
        {
            return hipblasLtExperimentalFusionSetAttribute(
                fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT, &am, sizeof(am));
        }

        hipblasStatus_t setRecvPtrs(const std::vector<void*>& ptrs)
        {
            return hipblasLtExperimentalFusionSetAttribute(
                fused,
                HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS,
                ptrs.data(),
                ptrs.size() * sizeof(void*));
        }

        hipblasStatus_t setQueues(const std::vector<hipblasLtExperimentalSdmaQueue_t>& queues)
        {
            return hipblasLtExperimentalFusionSetAttribute(
                fused,
                HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES,
                queues.data(),
                queues.size() * sizeof(hipblasLtExperimentalSdmaQueue_t));
        }

        hipblasStatus_t addPrologue()
        {
            return hipblasLtExperimentalFusionAddPrologue(
                fused, HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX);
        }

        hipblasStatus_t setPeerBPtrs(const std::vector<void*>& ptrs)
        {
            return hipblasLtExperimentalFusionSetAttribute(
                fused,
                HIPBLASLT_EXPERIMENTAL_FUSION_A2A_PEER_B_PTRS,
                ptrs.data(),
                ptrs.size() * sizeof(void*));
        }

        hipblasStatus_t setStagingBuffer(uintptr_t address)
        {
            void* buffer = reinterpret_cast<void*>(address);
            return hipblasLtExperimentalFusionSetAttribute(
                fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_BUFFER, &buffer, sizeof(buffer));
        }

        hipblasLtExperimentalFusionDescriptor_t fused = nullptr;
    };

    /************************************************************************
     * Attach: the descriptor stops being a work in progress here, so this is
     * where a stage's required parameters must all be present.
     ***********************************************************************/

    class FusedA2AAttach : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            ASSERT_EQ(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtExperimentalFusionCreate(&fused), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtExperimentalFusionAddEpilogue(
                          fused, HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            if(fused)
                EXPECT_EQ(hipblasLtExperimentalFusionDestroy(fused), HIPBLAS_STATUS_SUCCESS);
            if(matmulDesc)
                EXPECT_EQ(hipblasLtMatmulDescDestroy(matmulDesc), HIPBLAS_STATUS_SUCCESS);
        }

        // Fills in everything a one-rank all-to-all needs.
        void completeForOneRank()
        {
            const int64_t am = 512;
            ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                          fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT, &am, sizeof(am)),
                      HIPBLAS_STATUS_SUCCESS);
            void* recv = reinterpret_cast<void*>(0x1000);
            ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                          fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, &recv, sizeof(recv)),
                      HIPBLAS_STATUS_SUCCESS);
            hipblasLtExperimentalSdmaQueue_t queue = fakeQueue(0x2000);
            ASSERT_EQ(
                hipblasLtExperimentalFusionSetAttribute(
                    fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES, &queue, sizeof(queue)),
                HIPBLAS_STATUS_SUCCESS);
        }

        hipblasStatus_t attach()
        {
            return hipblasLtMatmulDescSetAttribute(
                matmulDesc,
                HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE,
                &fused,
                sizeof(fused));
        }

        hipblasLtMatmulDesc_t                   matmulDesc = nullptr;
        hipblasLtExperimentalFusionDescriptor_t fused      = nullptr;
    };

    /************************************************************************
     * Communicator registration.
     ***********************************************************************/

    class FusedA2AComm : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if(!gpuAvailable())
                GTEST_SKIP() << "No GPU available";
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            ASSERT_NE(flags.ptr, nullptr);
        }

        void TearDown() override
        {
            if(handle)
                EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        }

        hipblasLtHandle_t handle = nullptr;
        // Sized for the most channels any test below registers.
        FlagRegion flags{4};
    };

    struct DeviceBuffer
    {
        explicit DeviceBuffer(size_t bytes)
        {
            if(bytes == 0 || hipMalloc(&ptr, bytes) != hipSuccess)
                ptr = nullptr;
            else if(hipMemset(ptr, 0, bytes) != hipSuccess)
                ADD_FAILURE() << "hipMemset failed";
        }

        ~DeviceBuffer()
        {
            if(ptr)
                (void)hipFree(ptr);
        }

        DeviceBuffer(const DeviceBuffer&)            = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        void* ptr = nullptr;
    };

    /************************************************************************
     * Dispatch: the shape and layout requirements, checked where both the
     * communicator and D's layout are in hand.
     ***********************************************************************/

    class FusedA2ADispatch : public ::testing::Test
    {
    protected:
        static constexpr int64_t kM   = 1024;
        static constexpr int64_t kN   = 512;
        static constexpr int64_t kK   = 256;
        static constexpr int64_t kLdd = kM;

        void SetUp() override
        {
            if(!gpuAvailable())
                GTEST_SKIP() << "No GPU available";
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtExperimentalFusionCreate(&fused), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtExperimentalFusionAddEpilogue(
                          fused, HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX),
                      HIPBLAS_STATUS_SUCCESS);

            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, kM, kK, kM),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Bdesc, HIP_R_16BF, kK, kN, kK),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            for(hipblasLtMatrixLayout_t layout : {Adesc, Bdesc, Ddesc})
                if(layout)
                    EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layout), HIPBLAS_STATUS_SUCCESS);
            if(fused)
                EXPECT_EQ(hipblasLtExperimentalFusionDestroy(fused), HIPBLAS_STATUS_SUCCESS);
            if(pref)
                EXPECT_EQ(hipblasLtMatmulPreferenceDestroy(pref), HIPBLAS_STATUS_SUCCESS);
            if(matmulDesc)
                EXPECT_EQ(hipblasLtMatmulDescDestroy(matmulDesc), HIPBLAS_STATUS_SUCCESS);
            if(handle)
                EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        }

        void registerOneRank(const hipblasLtExperimentalPeerRelation_t* relation = nullptr)
        {
            ASSERT_NE(flags.ptr, nullptr);
            void* const one[1] = {flags.ptr};
            ASSERT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 1, one, relation),
                      HIPBLAS_STATUS_SUCCESS);
        }

        // A descriptor a one-rank group can actually run, so each test can move
        // exactly one thing out of range.
        void completeAndAttach(int64_t am = 512)
        {
            ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                          fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT, &am, sizeof(am)),
                      HIPBLAS_STATUS_SUCCESS);
            void* recv = reinterpret_cast<void*>(0x1000);
            ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                          fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, &recv, sizeof(recv)),
                      HIPBLAS_STATUS_SUCCESS);
            hipblasLtExperimentalSdmaQueue_t queue = fakeQueue(0x2000);
            ASSERT_EQ(
                hipblasLtExperimentalFusionSetAttribute(
                    fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES, &queue, sizeof(queue)),
                HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(
                hipblasLtMatmulDescSetAttribute(matmulDesc,
                                                HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE,
                                                &fused,
                                                sizeof(fused)),
                HIPBLAS_STATUS_SUCCESS);
        }

        void makeD(hipDataType type = HIP_R_16BF, int64_t m = kM, int64_t ld = kLdd)
        {
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Ddesc, type, m, kN, ld), HIPBLAS_STATUS_SUCCESS);
        }

        void transposeA()
        {
            const hipblasOperation_t op = HIPBLAS_OP_T;
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          matmulDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Adesc), HIPBLAS_STATUS_SUCCESS);
            Adesc = nullptr;
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, kK, kM, kK),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void detach()
        {
            hipblasLtExperimentalFusionDescriptor_t none = nullptr;
            ASSERT_EQ(
                hipblasLtMatmulDescSetAttribute(matmulDesc,
                                                HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE,
                                                &none,
                                                sizeof(none)),
                HIPBLAS_STATUS_SUCCESS);
        }

        hipblasStatus_t heuristic(hipblasLtMatmulHeuristicResult_t* result   = nullptr,
                                  int*                              returned = nullptr)
        {
            hipblasLtMatmulHeuristicResult_t scratch[1] = {};
            int                              count      = 0;
            return hipblasLtMatmulAlgoGetHeuristic(handle,
                                                   matmulDesc,
                                                   Adesc,
                                                   Bdesc,
                                                   Ddesc,
                                                   Ddesc,
                                                   pref,
                                                   1,
                                                   result ? result : scratch,
                                                   returned ? returned : &count);
        }

        hipblasLtHandle_t                       handle     = nullptr;
        hipblasLtMatmulDesc_t                   matmulDesc = nullptr;
        hipblasLtMatmulPreference_t             pref       = nullptr;
        hipblasLtExperimentalFusionDescriptor_t fused      = nullptr;
        hipblasLtMatrixLayout_t                 Adesc      = nullptr;
        hipblasLtMatrixLayout_t                 Bdesc      = nullptr;
        hipblasLtMatrixLayout_t                 Ddesc      = nullptr;
        FlagRegion                              flags{1};
    };

    /************************************************************************
     * Prologue dispatch: B is gathered across ranks before the main loop.
     ***********************************************************************/

    class FusedA2APrologueDispatch : public ::testing::Test
    {
    protected:
        static constexpr int64_t kM = 256;
        static constexpr int64_t kN = 256;
        static constexpr int64_t kK = 512;

        void SetUp() override
        {
            if(!gpuAvailable())
                GTEST_SKIP() << "No GPU available";
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            const hipblasOperation_t opA = HIPBLAS_OP_T;
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          matmulDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtExperimentalFusionCreate(&prologue), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtExperimentalFusionAddPrologue(
                          prologue, HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, kK, kM, kK),
                      HIPBLAS_STATUS_SUCCESS);
            makeB();
            makeD();
        }

        void TearDown() override
        {
            for(hipblasLtMatrixLayout_t layout : {Adesc, Bdesc, Ddesc})
                if(layout)
                    EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layout), HIPBLAS_STATUS_SUCCESS);
            for(hipblasLtExperimentalFusionDescriptor_t desc : {prologue, epilogue})
                if(desc)
                    EXPECT_EQ(hipblasLtExperimentalFusionDestroy(desc), HIPBLAS_STATUS_SUCCESS);
            if(pref)
                EXPECT_EQ(hipblasLtMatmulPreferenceDestroy(pref), HIPBLAS_STATUS_SUCCESS);
            if(matmulDesc)
                EXPECT_EQ(hipblasLtMatmulDescDestroy(matmulDesc), HIPBLAS_STATUS_SUCCESS);
            if(handle)
                EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        }

        void makeB(int64_t k = kK, int64_t n = kN, int64_t ldb = kK)
        {
            if(Bdesc)
                ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Bdesc), HIPBLAS_STATUS_SUCCESS);
            Bdesc = nullptr;
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Bdesc, HIP_R_16BF, k, n, ldb),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void makeD(hipDataType type = HIP_R_16BF, int64_t m = kM, int64_t n = kN)
        {
            if(Ddesc)
                ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Ddesc), HIPBLAS_STATUS_SUCCESS);
            Ddesc = nullptr;
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Ddesc, type, m, n, m), HIPBLAS_STATUS_SUCCESS);
        }

        void registerOneRank(uint32_t channels = 1)
        {
            flags = std::make_unique<FlagRegion>(channels);
            ASSERT_NE(flags->ptr, nullptr);
            void* const one[1] = {flags->ptr};
            ASSERT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, channels, one, nullptr),
                      HIPBLAS_STATUS_SUCCESS);
        }

        hipblasStatus_t setPeerBPtrs(const std::vector<void*>& ptrs)
        {
            return hipblasLtExperimentalFusionSetAttribute(
                prologue,
                HIPBLASLT_EXPERIMENTAL_FUSION_A2A_PEER_B_PTRS,
                ptrs.data(),
                ptrs.size() * sizeof(void*));
        }

        hipblasStatus_t setStagingBuffer(void* buffer)
        {
            return hipblasLtExperimentalFusionSetAttribute(
                prologue, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_BUFFER, &buffer, sizeof(buffer));
        }

        hipblasStatus_t setQueues(const std::vector<hipblasLtExperimentalSdmaQueue_t>& queues)
        {
            return hipblasLtExperimentalFusionSetAttribute(
                prologue,
                HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES,
                queues.data(),
                queues.size() * sizeof(hipblasLtExperimentalSdmaQueue_t));
        }

        hipblasStatus_t setExtent(int64_t extent)
        {
            return hipblasLtExperimentalFusionSetAttribute(
                prologue, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT, &extent, sizeof(extent));
        }

        hipblasStatus_t attach(hipblasLtMatmulDescAttributes_t         attr,
                               hipblasLtExperimentalFusionDescriptor_t desc)
        {
            return hipblasLtMatmulDescSetAttribute(matmulDesc, attr, &desc, sizeof(desc));
        }

        // A descriptor a one-rank group can run.
        void completeAndAttach(void* b      = reinterpret_cast<void*>(0x100000),
                               void* gather = reinterpret_cast<void*>(0x200000))
        {
            ASSERT_EQ(setPeerBPtrs({b}), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(setStagingBuffer(gather), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(setQueues({fakeQueue(0x2000)}), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, prologue),
                      HIPBLAS_STATUS_SUCCESS);
        }

        // A complete epilogue all-to-all for a one-rank group.
        void makeEpilogue()
        {
            ASSERT_EQ(hipblasLtExperimentalFusionCreate(&epilogue), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtExperimentalFusionAddEpilogue(
                          epilogue, HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX),
                      HIPBLAS_STATUS_SUCCESS);
            const int64_t am = kM;
            ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                          epilogue, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT, &am, sizeof(am)),
                      HIPBLAS_STATUS_SUCCESS);
            void* recv = reinterpret_cast<void*>(0x1000);
            ASSERT_EQ(
                hipblasLtExperimentalFusionSetAttribute(
                    epilogue, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, &recv, sizeof(recv)),
                HIPBLAS_STATUS_SUCCESS);
            hipblasLtExperimentalSdmaQueue_t queue = fakeQueue(0x2000);
            ASSERT_EQ(
                hipblasLtExperimentalFusionSetAttribute(
                    epilogue, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES, &queue, sizeof(queue)),
                HIPBLAS_STATUS_SUCCESS);
        }

        hipblasStatus_t heuristic(int* returned = nullptr)
        {
            hipblasLtMatmulHeuristicResult_t result[1] = {};
            int                              count     = 0;
            return hipblasLtMatmulAlgoGetHeuristic(handle,
                                                   matmulDesc,
                                                   Adesc,
                                                   Bdesc,
                                                   Ddesc,
                                                   Ddesc,
                                                   pref,
                                                   1,
                                                   result,
                                                   returned ? returned : &count);
        }

        bool firstAlgo(hipblasLtMatmulAlgo_t& algo)
        {
            hipblasLtMatmulHeuristicResult_t result   = {};
            int                              returned = 0;
            if(hipblasLtMatmulAlgoGetHeuristic(
                   handle, matmulDesc, Adesc, Bdesc, Ddesc, Ddesc, pref, 1, &result, &returned)
                   != HIPBLAS_STATUS_SUCCESS
               || returned == 0)
                return false;
            algo = result.algo;
            return true;
        }

        hipblasStatus_t isAlgoSupported(hipblasLtMatmulAlgo_t& algo)
        {
            const float alpha     = 1.f;
            const float beta      = 0.f;
            size_t      workspace = 0;
            return hipblaslt_ext::matmulIsAlgoSupported(
                handle, matmulDesc, &alpha, Adesc, Bdesc, &beta, Ddesc, Ddesc, algo, workspace);
        }

        hipblasStatus_t matmul(const void* a, const void* b, void* d)
        {
            const float alpha = 1.f;
            const float beta  = 0.f;
            return hipblasLtMatmul(handle,
                                   matmulDesc,
                                   &alpha,
                                   a,
                                   Adesc,
                                   b,
                                   Bdesc,
                                   &beta,
                                   d,
                                   Ddesc,
                                   d,
                                   Ddesc,
                                   nullptr,
                                   nullptr,
                                   0,
                                   nullptr);
        }

        hipblasLtHandle_t                       handle     = nullptr;
        hipblasLtMatmulDesc_t                   matmulDesc = nullptr;
        hipblasLtMatmulPreference_t             pref       = nullptr;
        hipblasLtExperimentalFusionDescriptor_t prologue   = nullptr;
        hipblasLtExperimentalFusionDescriptor_t epilogue   = nullptr;
        hipblasLtMatrixLayout_t                 Adesc      = nullptr;
        hipblasLtMatrixLayout_t                 Bdesc      = nullptr;
        hipblasLtMatrixLayout_t                 Ddesc      = nullptr;
        std::unique_ptr<FlagRegion>             flags;
    };
}
