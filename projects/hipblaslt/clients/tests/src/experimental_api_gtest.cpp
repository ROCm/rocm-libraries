// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#define ROCM_ENABLE_EXPERIMENTAL_APIS 1
#include <hipblaslt/hipblaslt-experimental.h>

#include <gtest/gtest.h>

#include <limits>

namespace
{
    // Experimental enumerators are cast to stable (int-sized) enum types, so the
    // marker bit must stay a positive int.
    static_assert(HIPBLASLT_EXPERIMENTAL_ENUM_BIT > 0
                      && HIPBLASLT_EXPERIMENTAL_ENUM_BIT <= std::numeric_limits<int>::max(),
                  "HIPBLASLT_EXPERIMENTAL_ENUM_BIT must fit in a positive int");

    // A stable enum that takes experimental values reserves their range with this enumerator.
    static_assert(HIPBLASLT_MATMUL_DESC_EXPERIMENTAL_RESERVED == HIPBLASLT_EXPERIMENTAL_ENUM_BIT,
                  "HIPBLASLT_MATMUL_DESC_EXPERIMENTAL_RESERVED must equal the experimental bit");

    TEST(ExperimentalApiSmoke, RuntimeRevisionMatchesHeader)
    {
        // In-tree tests always track the current revision; consumers compare against the
        // literal revision they wrote their code for.
        EXPECT_EQ(hipblasLtExperimentalGetFeatureRevision("PARTITIONED_GEMM"),
                  HIPBLASLT_EXPERIMENTAL_PARTITIONED_GEMM);
        EXPECT_EQ(hipblasLtExperimentalGetFeatureRevision("GEMM_A2A"),
                  HIPBLASLT_EXPERIMENTAL_GEMM_A2A);
    }

    TEST(ExperimentalApiSmoke, UnknownFeatureHasRevisionZero)
    {
        EXPECT_EQ(hipblasLtExperimentalGetFeatureRevision("NO_SUCH_FEATURE"), 0);
        EXPECT_EQ(hipblasLtExperimentalGetFeatureRevision("partitioned_gemm"), 0);
        EXPECT_EQ(hipblasLtExperimentalGetFeatureRevision(""), 0);
        EXPECT_EQ(hipblasLtExperimentalGetFeatureRevision(nullptr), 0);
    }

    TEST(ExperimentalApiSmoke, StableEpiloguesDoNotUseExperimentalBit)
    {
        // hipblasLtEpilogue_t is the stable enum with the largest values; guard
        // its highest current enumerators against colliding with the marker bit.
        for(int e : {static_cast<int>(HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT),
                     static_cast<int>(HIPBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT)})
        {
            EXPECT_EQ(e & HIPBLASLT_EXPERIMENTAL_ENUM_BIT, 0);
        }
    }

    TEST(ExperimentalApiSmoke, ExperimentalMatmulDescAttributesUseTheExperimentalBit)
    {
        EXPECT_EQ(static_cast<int>(HIPBLASLT_MATMUL_DESC_MAX) & HIPBLASLT_EXPERIMENTAL_ENUM_BIT, 0);
        for(int a : {static_cast<int>(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE),
                     static_cast<int>(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE)})
        {
            EXPECT_NE(a & HIPBLASLT_EXPERIMENTAL_ENUM_BIT, 0);
        }
    }

    TEST(ExperimentalApiSmoke, ReservedMatmulDescAttributeIsRejected)
    {
        hipblasLtMatmulDesc_t matmulDesc = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);

        void*  value   = nullptr;
        size_t written = 0;
        EXPECT_EQ(
            hipblasLtMatmulDescSetAttribute(
                matmulDesc, HIPBLASLT_MATMUL_DESC_EXPERIMENTAL_RESERVED, &value, sizeof(value)),
            HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtMatmulDescGetAttribute(matmulDesc,
                                                  HIPBLASLT_MATMUL_DESC_EXPERIMENTAL_RESERVED,
                                                  &value,
                                                  sizeof(value),
                                                  &written),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtMatmulDescDestroy(matmulDesc), HIPBLAS_STATUS_SUCCESS);
    }
}
