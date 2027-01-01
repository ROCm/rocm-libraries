// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "hipblaslt_arguments.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <thread>
#include <vector>

// Defined in matmul_gtest.cpp; testing_matmul.hpp holds definitions and can be included only once.
void testing_matmul(const Arguments& arg);

namespace
{
    bool no_device()
    {
        int devices = 0;
        return hipGetDeviceCount(&devices) != hipSuccess || devices == 0;
    }

    // A small unit-checked GEMM through testing_matmul, which creates its own descriptor.
    Arguments small_unit_check_case(hipDataType type)
    {
        Arguments arg{};
        arg.init();
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = type;
        arg.initialization                                = hipblaslt_initialization::rand_int;
        arg.unit_check                                    = 1;
        arg.fast_check                                    = 0;
        arg.transA = arg.transB = 'N';
        arg.M[0]                = 64;
        arg.N[0]                = 64;
        arg.K[0]                = 16;
        arg.lda[0]              = 64;
        arg.ldb[0]              = 16;
        arg.ldc[0] = arg.ldd[0] = 64;
        return arg;
    }

    // Uses a descriptor for a half-precision GEMM with a bias vector of `biasType`: several
    // heuristic results, the algo-support query and a launch of each result. The descriptor is
    // returned still alive so the caller decides where it is destroyed.
    hipblasLtMatmulDesc_t use_bias_descriptor(hipDataType biasType)
    {
        const int64_t m = 1024, n = 512, k = 1024;
        size_t        workspaceBytes = size_t{32} << 20;
        float         alpha = 1.0f, beta = 0.0f;

        hipblasLtHandle_t           handle = nullptr;
        hipblasLtMatrixLayout_t     layA = nullptr, layB = nullptr, layD = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        hipblasLtMatmulDesc_t       desc = nullptr;
        void *dA = nullptr, *dB = nullptr, *dD = nullptr, *dBias = nullptr, *dWorkspace = nullptr;

        EXPECT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutCreate(&layA, HIP_R_16F, m, k, m), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutCreate(&layB, HIP_R_16F, k, n, k), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutCreate(&layD, HIP_R_16F, m, n, m), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &workspaceBytes,
                                                        sizeof(workspaceBytes)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipMalloc(&dA, m * k * sizeof(uint16_t)), hipSuccess);
        EXPECT_EQ(hipMalloc(&dB, k * n * sizeof(uint16_t)), hipSuccess);
        EXPECT_EQ(hipMalloc(&dD, m * n * sizeof(uint16_t)), hipSuccess);
        EXPECT_EQ(hipMalloc(&dBias, m * sizeof(uint16_t)), hipSuccess);
        EXPECT_EQ(hipMalloc(&dWorkspace, workspaceBytes), hipSuccess);
        EXPECT_EQ(hipMemset(dA, 0, m * k * sizeof(uint16_t)), hipSuccess);
        EXPECT_EQ(hipMemset(dB, 0, k * n * sizeof(uint16_t)), hipSuccess);
        std::vector<uint16_t> bias(m, biasType == HIP_R_16BF ? 0x3F80 : 0x3C00);
        EXPECT_EQ(hipMemcpy(dBias, bias.data(), m * sizeof(uint16_t), hipMemcpyHostToDevice),
                  hipSuccess);

        EXPECT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_BIAS;
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &dBias, sizeof(dBias)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType)),
                  HIPBLAS_STATUS_SUCCESS);

        std::vector<hipblasLtMatmulHeuristicResult_t> results(4);
        int                                           returned = 0;
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(handle,
                                                  desc,
                                                  layA,
                                                  layB,
                                                  layD,
                                                  layD,
                                                  pref,
                                                  static_cast<int>(results.size()),
                                                  results.data(),
                                                  &returned),
                  HIPBLAS_STATUS_SUCCESS);
        if(biasType == HIP_R_16F)
            EXPECT_GT(returned, 0);
        for(int i = 0; i < returned; ++i)
        {
            size_t workspace = 0;
            static_cast<void>(hipblaslt_ext::matmulIsAlgoSupported(
                handle, desc, &alpha, layA, layB, &beta, layD, layD, results[i].algo, workspace));
            EXPECT_EQ(hipblasLtMatmul(handle,
                                      desc,
                                      &alpha,
                                      dA,
                                      layA,
                                      dB,
                                      layB,
                                      &beta,
                                      dD,
                                      layD,
                                      dD,
                                      layD,
                                      &results[i].algo,
                                      dWorkspace,
                                      workspaceBytes,
                                      nullptr),
                      HIPBLAS_STATUS_SUCCESS);
        }
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);

        hipblasLtMatmulPreferenceDestroy(pref);
        for(auto layout : {layA, layB, layD})
            hipblasLtMatrixLayoutDestroy(layout);
        hipblasLtDestroy(handle);
        for(auto buffer : {dA, dB, dD, dBias, dWorkspace})
            static_cast<void>(hipFree(buffer));
        return desc;
    }
}

TEST(MatmulDescRecycle, smoke_CreateAndDestroyDuringThreadExit)
{
    struct ThreadDescriptor
    {
        hipblasLtMatmulDesc_t desc = nullptr;

        ~ThreadDescriptor()
        {
            if(desc)
                EXPECT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);

            hipblasLtMatmulDesc_t fresh = nullptr;
            EXPECT_EQ(hipblasLtMatmulDescCreate(&fresh, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            if(fresh)
                EXPECT_EQ(hipblasLtMatmulDescDestroy(fresh), HIPBLAS_STATUS_SUCCESS);
        }
    };
    std::thread([] {
        // Register the caller's cleanup before creation initializes the thread cache.
        thread_local ThreadDescriptor owner;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&owner.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
    }).join();
}

TEST(MatmulDescRecycle, smoke_NewDescriptorAfterADestroyedBiasDescriptor)
{
    if(no_device())
        GTEST_SKIP() << "No GPU available";

    for(hipDataType biasType : {HIP_R_16F, HIP_R_16BF})
    {
        EXPECT_EQ(hipblasLtMatmulDescDestroy(use_bias_descriptor(biasType)),
                  HIPBLAS_STATUS_SUCCESS);
        for(hipDataType type : {HIP_R_32F, HIP_R_16F})
        {
            testing_matmul(small_unit_check_case(type));
            if(HasFatalFailure())
                return;
        }
    }
}

TEST(MatmulDescRecycle, smoke_DescriptorDestroyedOnAnotherThread)
{
    if(no_device())
        GTEST_SKIP() << "No GPU available";

    for(int round = 0; round < 4; ++round)
    {
        hipblasLtMatmulDesc_t desc = nullptr;
        std::thread([&] { desc = use_bias_descriptor(HIP_R_16F); }).join();
        ASSERT_NE(desc, nullptr);
        std::thread([&] {
            // Open a slot in this thread and keep it empty until desc is destroyed.
            hipblasLtMatmulDesc_t receiver = nullptr;
            EXPECT_EQ(hipblasLtMatmulDescCreate(&receiver, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
            testing_matmul(small_unit_check_case(HIP_R_32F));
            if(receiver)
                EXPECT_EQ(hipblasLtMatmulDescDestroy(receiver), HIPBLAS_STATUS_SUCCESS);
        }).join();
        testing_matmul(small_unit_check_case(HIP_R_16F));
        if(HasFatalFailure())
            return;
    }
}
