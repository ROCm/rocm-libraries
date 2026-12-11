// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// CONTRACT TESTS for the deferred completion mode of experimental feature GEMM_A2A and
// hipblasLtExperimentalDeviceCommWait. Same rules as contract_gemm_a2a_gtest.cpp.
//
// Tests that need a pending deferred launch run in the multi-process suite
// FusedA2ADeferredRecords_multi_gpu.

#define ROCM_ENABLE_EXPERIMENTAL_APIS 1
#include "contract_gemm_a2a_helpers.hpp"

using namespace gemm_a2a_test;

using pre_checkin_gemm_a2a_deferred_contract_builder  = gemm_a2a_test::FusedA2ABuilder;
using pre_checkin_gemm_a2a_deferred_contract_comm     = gemm_a2a_test::FusedA2AComm;
using pre_checkin_gemm_a2a_deferred_contract_prologue = gemm_a2a_test::FusedA2APrologueDispatch;

TEST_F(pre_checkin_gemm_a2a_deferred_contract_builder, CompletionModeAcceptsDeferred)
{
    hipblasLtExperimentalA2ACompletionMode_t mode = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED;
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE, &mode, sizeof(mode)),
              HIPBLAS_STATUS_SUCCESS);

    mode = static_cast<hipblasLtExperimentalA2ACompletionMode_t>(0);
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE, &mode, sizeof(mode)),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(pre_checkin_gemm_a2a_deferred_contract, WaitRejectsNullHandle)
{
    EXPECT_EQ(hipblasLtExperimentalDeviceCommWait(nullptr, 0, 0, nullptr),
              HIPBLAS_STATUS_NOT_INITIALIZED);
}

TEST_F(pre_checkin_gemm_a2a_deferred_contract_comm, WaitRejectsMissingCommunicator)
{
    EXPECT_EQ(hipblasLtExperimentalDeviceCommWait(handle, 0, 0, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_deferred_contract_comm, WaitRejectsChannelOutsideTheCommunicator)
{
    void* const one[1] = {flags.ptr};
    ASSERT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 2, one, nullptr),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(hipblasLtExperimentalDeviceCommWait(handle, 2, 0, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_deferred_contract_comm, WaitRejectsNonzeroFlags)
{
    void* const one[1] = {flags.ptr};
    ASSERT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 2, one, nullptr),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(hipblasLtExperimentalDeviceCommWait(handle, 0, 1, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_deferred_contract_comm, WaitRejectsAChannelWithNothingPending)
{
    void* const one[1] = {flags.ptr};
    ASSERT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 2, one, nullptr),
              HIPBLAS_STATUS_SUCCESS);
    for(uint32_t channel = 0; channel < 2; ++channel)
        EXPECT_EQ(hipblasLtExperimentalDeviceCommWait(handle, channel, 0, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_deferred_contract_prologue, RejectsDeferredOnAPrologue)
{
    registerOneRank();
    DeviceBuffer a(kK * kM * 2), b(kK * kN * 2), d(kM * kN * 2), gather(kK * kN * 2);
    ASSERT_TRUE(a.ptr && b.ptr && d.ptr && gather.ptr);
    completeAndAttach(b.ptr, gather.ptr);

    const hipblasLtExperimentalA2ACompletionMode_t mode
        = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED;
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  prologue, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE, &mode, sizeof(mode)),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(matmul(a.ptr, b.ptr, d.ptr), HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalDeviceCommWait(handle, 0, 0, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);
}
