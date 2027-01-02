// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "hipblaslt_datatype2string.hpp"
#include "w4a16_datagen.hpp"
#include <hipblaslt/client/MatmulPreparation.hpp>

#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <stdexcept>

namespace
{
    Arguments baseArguments()
    {
        Arguments arguments{};
        arguments.init();
        arguments.transA = 'N';
        arguments.transB = 'N';
        arguments.a_type = HIP_R_16F;
        arguments.b_type = HIP_R_16BF;
        arguments.c_type = HIP_R_32F;
        arguments.d_type = HIP_R_32F;
        arguments.M[0]   = 3;
        arguments.N[0]   = 5;
        arguments.K[0]   = 7;
        arguments.lda[0] = 4;
        arguments.ldb[0] = 8;
        arguments.ldc[0] = 6;
        arguments.ldd[0] = 9;
        arguments.lde[0] = 10;
        return arguments;
    }

    hipblaslt::client::MatmulPreparation
        prepare(const Arguments&                              arguments,
                bool                                          swizzleA = false,
                bool                                          swizzleB = false,
                hipblaslt::hostnumerics::MxScaleStorageLayout scaleLayoutA
                = hipblaslt::hostnumerics::MxScaleStorageLayout::Natural,
                hipblaslt::hostnumerics::MxScaleStorageLayout scaleLayoutB
                = hipblaslt::hostnumerics::MxScaleStorageLayout::Natural)
    {
        const auto problems  = hipblaslt::client::normalizeMatmulProblems(arguments);
        const auto dataTypes = hipblaslt::client::resolveMatmulDataTypes(arguments);
        return hipblaslt::client::prepareMatmulProblems(
            arguments, problems, dataTypes, swizzleA, swizzleB, scaleLayoutA, scaleLayoutB, 950);
    }

    void expectMatrix(const hipblaslt::client::MatmulMatrix& matrix,
                      hipDataType                            type,
                      size_t                                 rows,
                      size_t                                 columns,
                      size_t                                 batches,
                      ptrdiff_t                              leadingDimension,
                      ptrdiff_t                              batchStride,
                      size_t                                 allocationElements)
    {
        EXPECT_EQ(matrix.apiType, type);
        ASSERT_EQ(matrix.layout.shape().rank(), 3);
        EXPECT_EQ(matrix.layout.shape().extent(0), rows);
        EXPECT_EQ(matrix.layout.shape().extent(1), columns);
        EXPECT_EQ(matrix.layout.shape().extent(2), batches);
        EXPECT_EQ(matrix.layout.stride(0), 1);
        EXPECT_EQ(matrix.layout.stride(1), leadingDimension);
        EXPECT_EQ(matrix.layout.stride(2), batchStride);
        EXPECT_EQ(matrix.allocationElements, allocationElements);
    }
} // namespace

TEST(HostUnitMatmulPreparation, smoke_DirectHplRequiresDenseUncheckedInputs)
{
    auto arg           = baseArguments();
    arg.timing         = true;
    arg.initialization = hipblaslt_initialization::hpl;
    arg.a_type         = HIP_R_32F;
    arg.b_type         = HIP_R_16BF;
    arg.lda[0]         = arg.M[0];
    arg.ldb[0]         = arg.K[0];
    arg.batch_count    = 2;
    arg.stride_a[0]    = arg.lda[0] * arg.K[0];
    arg.stride_b[0]    = arg.ldb[0] * arg.N[0];
    const auto direct  = [&](bool checksOutput = false) {
        return hipblaslt::client::canGenerateDenseHplInputs(
            arg, hipblaslt::client::normalizeMatmulProblems(arg), checksOutput);
    };
    ASSERT_TRUE(direct());
    EXPECT_FALSE(direct(true));
    ++arg.lda[0];
    EXPECT_FALSE(direct());
    --arg.lda[0];
    arg.stride_a[0] = 0;
    EXPECT_FALSE(direct());
}

TEST(HostUnitMatmulProblem, smoke_NormalizesLogicalMatrixGeometry)
{
    auto arguments   = baseArguments();
    arguments.transB = 'T';

    const auto problems = hipblaslt::client::normalizeMatmulProblems(arguments);

    ASSERT_EQ(problems.size(), 1);
    const auto& problem = problems.front();
    EXPECT_EQ(problem.m, 3);
    EXPECT_EQ(problem.n, 5);
    EXPECT_EQ(problem.k, 7);
    EXPECT_EQ(problem.operationA, HIPBLAS_OP_N);
    EXPECT_EQ(problem.operationB, HIPBLAS_OP_T);
    EXPECT_EQ(problem.batchMode, HIPBLASLT_BATCH_MODE_STRIDED);
    EXPECT_EQ(problem.batchCount, 1);
    expectMatrix(problem.a, HIP_R_16F, 3, 7, 1, 4, 28, 28);
    expectMatrix(problem.b, HIP_R_16BF, 5, 7, 1, 8, 56, 56);
    expectMatrix(problem.c, HIP_R_32F, 3, 5, 1, 6, 30, 30);
    expectMatrix(problem.d, HIP_R_32F, 3, 5, 1, 9, 45, 45);
    EXPECT_FALSE(problem.auxiliary);
}

TEST(HostUnitMatmulProblem, smoke_KeepsDistinctStridedBatchGeometry)
{
    auto arguments        = baseArguments();
    arguments.batch_count = 4;
    arguments.stride_a[0] = 0;
    arguments.stride_b[0] = 202;
    arguments.stride_c[0] = 303;
    arguments.stride_d[0] = 404;
    arguments.stride_e[0] = 505;
    arguments.use_e       = true;
    arguments.aux_type    = HIP_R_16F;

    const auto  problems = hipblaslt::client::normalizeMatmulProblems(arguments);
    const auto& problem  = problems.front();

    expectMatrix(problem.a, HIP_R_16F, 3, 7, 4, 4, 0, 112);
    expectMatrix(problem.b, HIP_R_16BF, 7, 5, 4, 8, 202, 808);
    expectMatrix(problem.c, HIP_R_32F, 3, 5, 4, 6, 303, 1212);
    expectMatrix(problem.d, HIP_R_32F, 3, 5, 4, 9, 404, 1616);
    ASSERT_TRUE(problem.auxiliary);
    expectMatrix(*problem.auxiliary, HIP_R_16F, 3, 5, 4, 10, 505, 2020);
}

TEST(HostUnitMatmulProblem, smoke_DefaultsAuxiliaryBatchStrideToTheFullMatrix)
{
    auto arguments        = baseArguments();
    arguments.batch_count = 2;
    arguments.stride_e[0] = 0;
    arguments.use_e       = true;
    arguments.aux_type    = HIP_R_16F;

    const auto problems = hipblaslt::client::normalizeMatmulProblems(arguments);

    ASSERT_TRUE(problems.front().auxiliary);
    expectMatrix(*problems.front().auxiliary, HIP_R_16F, 3, 5, 2, 10, 50, 100);
}

TEST(HostUnitMatmulProblem, smoke_AllocatesOverlappingPositiveBatchStrides)
{
    auto arguments        = baseArguments();
    arguments.batch_count = 4;
    arguments.stride_a[0] = 2;

    const auto  problems = hipblaslt::client::normalizeMatmulProblems(arguments);
    const auto& problem  = problems.front();

    // A occupies 28 elements per matrix. The fourth overlapping view starts
    // at element 6, so its last addressed element requires 34 elements total.
    expectMatrix(problem.a, HIP_R_16F, 3, 7, 4, 4, 2, 34);
}

TEST(HostUnitMatmulProblem, smoke_PointerArraysUseCanonicalLogicalBatchOffsets)
{
    auto arguments        = baseArguments();
    arguments.batch_mode  = HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
    arguments.batch_count = 3;
    arguments.stride_a[0] = 101;
    arguments.stride_b[0] = 202;
    arguments.stride_c[0] = 303;
    arguments.stride_d[0] = 404;

    const auto  problems = hipblaslt::client::normalizeMatmulProblems(arguments);
    const auto& problem  = problems.front();

    EXPECT_EQ(problem.batchMode, HIPBLASLT_BATCH_MODE_POINTER_ARRAY);
    expectMatrix(problem.a, HIP_R_16F, 3, 7, 3, 4, 28, 28);
    expectMatrix(problem.b, HIP_R_16BF, 7, 5, 3, 8, 40, 40);
    expectMatrix(problem.c, HIP_R_32F, 3, 5, 3, 6, 30, 30);
    expectMatrix(problem.d, HIP_R_32F, 3, 5, 3, 9, 45, 45);
}

TEST(HostUnitMatmulProblem, smoke_NormalizesEachGroupedProblem)
{
    auto arguments         = baseArguments();
    arguments.grouped_gemm = 2;
    arguments.batch_count  = 2;
    arguments.M[1]         = 11;
    arguments.N[1]         = 13;
    arguments.K[1]         = 17;
    arguments.lda[1]       = 12;
    arguments.ldb[1]       = 18;
    arguments.ldc[1]       = 14;
    arguments.ldd[1]       = 15;
    arguments.lde[1]       = 16;
    arguments.stride_a[1]  = 1001;
    arguments.stride_b[1]  = 1002;
    arguments.stride_c[1]  = 1003;
    arguments.stride_d[1]  = 1004;
    arguments.stride_e[1]  = 1005;

    const auto problems = hipblaslt::client::normalizeMatmulProblems(arguments);

    ASSERT_EQ(problems.size(), 2);
    EXPECT_EQ(problems[1].m, 11);
    EXPECT_EQ(problems[1].n, 13);
    EXPECT_EQ(problems[1].k, 17);
    expectMatrix(problems[1].a, HIP_R_16F, 11, 17, 2, 12, 1001, 2002);
    expectMatrix(problems[1].b, HIP_R_16BF, 17, 13, 2, 18, 1002, 2004);
    expectMatrix(problems[1].c, HIP_R_32F, 11, 13, 2, 14, 1003, 2006);
    expectMatrix(problems[1].d, HIP_R_32F, 11, 13, 2, 15, 1004, 2008);
}

TEST(HostUnitMatmulProblem, smoke_MakesCEqualsDExplicit)
{
    auto arguments        = baseArguments();
    arguments.c_equal_d   = true;
    arguments.batch_count = 2;
    arguments.stride_c[0] = 303;
    arguments.stride_d[0] = 404;

    const auto  problems = hipblaslt::client::normalizeMatmulProblems(arguments);
    const auto& problem  = problems.front();

    EXPECT_TRUE(problem.cEqualsD);
    EXPECT_EQ(problem.c.layout, problem.d.layout);
    EXPECT_EQ(problem.d.layout.stride(1), arguments.ldc[0]);
    EXPECT_EQ(problem.d.layout.stride(2), arguments.stride_c[0]);
}

TEST(HostUnitMatmulProblem, smoke_RejectsInvalidSerializedGeometry)
{
    auto arguments       = baseArguments();
    arguments.batch_mode = 2;
    EXPECT_THROW(hipblaslt::client::normalizeMatmulProblems(arguments), std::invalid_argument);

    arguments              = baseArguments();
    arguments.grouped_gemm = MAX_SUPPORTED_NUM_PROBLEMS + 1;
    EXPECT_THROW(hipblaslt::client::normalizeMatmulProblems(arguments), std::invalid_argument);

    arguments      = baseArguments();
    arguments.M[0] = -1;
    EXPECT_THROW(hipblaslt::client::normalizeMatmulProblems(arguments), std::invalid_argument);

    arguments           = baseArguments();
    arguments.c_equal_d = true;
    arguments.d_type    = HIP_R_16F;
    EXPECT_THROW(hipblaslt::client::normalizeMatmulProblems(arguments), std::invalid_argument);

    arguments             = baseArguments();
    arguments.batch_count = -1;
    EXPECT_THROW(hipblaslt::client::normalizeMatmulProblems(arguments), std::invalid_argument);
}

TEST(HostUnitMatmulDataTypes, smoke_ResolvesDefaultsOnce)
{
    const auto dataTypes = hipblaslt::client::resolveMatmulDataTypes(baseArguments());

    EXPECT_EQ(dataTypes.computeScalar, HIP_R_32F);
    EXPECT_EQ(dataTypes.computeInputA, HIP_R_32F);
    EXPECT_EQ(dataTypes.computeInputB, HIP_R_32F);
    EXPECT_EQ(dataTypes.coefficient, HIP_R_32F);
    EXPECT_EQ(dataTypes.bias, HIP_R_32F);
    EXPECT_EQ(dataTypes.biasStorage, HIP_R_32F);
    EXPECT_EQ(dataTypes.auxiliary, HIP_R_32F);
}

TEST(HostUnitMatmulDataTypes, smoke_PreservesImplicitComplexComputeInputs)
{
    auto arguments   = baseArguments();
    arguments.a_type = HIP_C_32F;
    arguments.b_type = HIP_C_32F;
    arguments.c_type = HIP_C_32F;
    arguments.d_type = HIP_C_32F;

    const auto dataTypes = hipblaslt::client::resolveMatmulDataTypes(arguments);

    EXPECT_EQ(dataTypes.computeScalar, HIP_R_32F);
    EXPECT_EQ(dataTypes.computeInputA, HIP_C_32F);
    EXPECT_EQ(dataTypes.computeInputB, HIP_C_32F);
    EXPECT_EQ(dataTypes.coefficient, HIP_C_32F);

    arguments.a_type           = HIP_C_64F;
    arguments.b_type           = HIP_C_64F;
    arguments.c_type           = HIP_C_64F;
    arguments.d_type           = HIP_C_64F;
    arguments.compute_type     = HIPBLAS_COMPUTE_64F;
    const auto doubleDataTypes = hipblaslt::client::resolveMatmulDataTypes(arguments);
    EXPECT_EQ(doubleDataTypes.computeScalar, HIP_R_64F);
    EXPECT_EQ(doubleDataTypes.computeInputA, HIP_C_64F);
    EXPECT_EQ(doubleDataTypes.computeInputB, HIP_C_64F);
    EXPECT_EQ(doubleDataTypes.coefficient, HIP_C_64F);
}

// The device keeps the real compute input type; alpha and beta are complex FP32.
TEST(HostUnitMatmulDataTypes, smoke_ComplexLowPrecisionTakesComplexFloatCoefficients)
{
    for(const hipDataType type : {HIP_C_16F, HIP_C_16BF})
    {
        auto arguments   = baseArguments();
        arguments.a_type = type;
        arguments.b_type = type;
        arguments.c_type = type;
        arguments.d_type = type;
        arguments.alpha  = 2;
        arguments.alphai = -3;
        arguments.beta   = 0.5;
        arguments.betai  = 4;

        const auto dataTypes = hipblaslt::client::resolveMatmulDataTypes(arguments);
        EXPECT_EQ(dataTypes.computeInputA, HIP_R_32F);
        EXPECT_EQ(dataTypes.computeInputB, HIP_R_32F);
        EXPECT_EQ(dataTypes.coefficient, HIP_C_32F);

        const auto preparation = prepare(arguments);
        ASSERT_EQ(preparation.problems.size(), 1);
        EXPECT_EQ(preparation.problems.front().alpha.cf, std::complex<float>(2.0f, -3.0f));
        EXPECT_EQ(preparation.problems.front().beta.cf, std::complex<float>(0.5f, 4.0f));
    }
}

TEST(HostUnitMatmulProblem, smoke_PreservesZeroBatchAsEmptyWork)
{
    auto arguments        = baseArguments();
    arguments.batch_count = 0;

    const auto problems = hipblaslt::client::normalizeMatmulProblems(arguments);

    ASSERT_EQ(problems.size(), 1);
    const auto& problem = problems.front();
    EXPECT_EQ(problem.batchCount, 0);
    expectMatrix(problem.a, HIP_R_16F, 3, 7, 0, 4, 28, 0);
    expectMatrix(problem.b, HIP_R_16BF, 7, 5, 0, 8, 40, 0);
    expectMatrix(problem.c, HIP_R_32F, 3, 5, 0, 6, 30, 0);
    expectMatrix(problem.d, HIP_R_32F, 3, 5, 0, 9, 45, 0);
}

TEST(HostUnitMatmulPreparation, smoke_ComputesLogicalStorageAndScalarState)
{
    const auto preparation = prepare(baseArguments());

    ASSERT_EQ(preparation.problems.size(), 1);
    const auto& preparedProblem = preparation.problems.front();
    EXPECT_EQ(preparedProblem.a.elements, 28);
    EXPECT_EQ(preparedProblem.b.elements, 40);
    EXPECT_EQ(preparedProblem.outputCopyElements, 45);
    EXPECT_EQ(preparedProblem.alpha.f32, 1.0f);
    EXPECT_EQ(preparedProblem.beta.f32, 0.0f);
    EXPECT_EQ(preparation.rotatingBytes, 316);
}

TEST(HostUnitMatmulPreparation, smoke_KeepsCForSignedZeroAndScaledBeta)
{
    using hipblaslt::client::needsMatmulHostC;
    auto arguments           = baseArguments();
    arguments.initialization = hipblaslt_initialization::hpl;
    arguments.timing         = 1;
    arguments.beta           = 0.0;
    arguments.betai          = 0.0;
    ASSERT_FALSE(needsMatmulHostC(arguments, false));
    EXPECT_TRUE(needsMatmulHostC(arguments, true));

    arguments.beta = -0.0;
    EXPECT_TRUE(needsMatmulHostC(arguments, false));
    arguments.beta  = 0.0;
    arguments.betai = -0.0;
    EXPECT_TRUE(needsMatmulHostC(arguments, false));
    arguments.betai  = 0.0;
    arguments.scaleC = true;
    EXPECT_TRUE(needsMatmulHostC(arguments, false));
}

TEST(HostUnitMatmulPreparation, smoke_CountsPointerArrayStoragePerBatch)
{
    auto arguments        = baseArguments();
    arguments.batch_mode  = HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
    arguments.batch_count = 3;

    const auto preparation = prepare(arguments);

    ASSERT_EQ(preparation.problems.size(), 1);
    EXPECT_EQ(preparation.problems.front().a.elements, 28);
    EXPECT_EQ(preparation.problems.front().b.elements, 40);
    EXPECT_EQ(preparation.rotatingBytes, 948);
}

TEST(HostUnitMatmulPreparation, smoke_SaturatesUnrepresentableRotatingFootprint)
{
    auto arguments   = baseArguments();
    arguments.M[0]   = int64_t{1} << 62;
    arguments.N[0]   = 1;
    arguments.K[0]   = 1;
    arguments.lda[0] = arguments.M[0];
    arguments.ldb[0] = 1;
    arguments.ldc[0] = arguments.M[0];
    arguments.ldd[0] = arguments.M[0];

    const auto preparation = prepare(arguments);

    EXPECT_EQ(preparation.rotatingBytes, std::numeric_limits<int64_t>::max());
}

TEST(HostUnitMatmulPreparation, smoke_CountsDistinctCAndDStorageTypes)
{
    auto arguments   = baseArguments();
    arguments.c_type = HIP_R_16F;
    arguments.d_type = HIP_R_32F;
    arguments.beta   = 1.0;

    const auto preparation = prepare(arguments);

    ASSERT_EQ(preparation.problems.size(), 1);
    EXPECT_EQ(preparation.rotatingBytes, 376);
}

TEST(HostUnitMatmulPreparation, smoke_CountsAuxiliaryStorageUsingItsOwnType)
{
    auto arguments            = baseArguments();
    arguments.use_e           = true;
    arguments.aux_type        = HIP_R_16F;
    arguments.activation_type = hipblaslt_activation_type::relu;

    const auto preparation = prepare(arguments);

    // Base storage is 316 bytes. E has 10 * 5 half elements, independently
    // of the Float32 D storage type.
    EXPECT_EQ(preparation.rotatingBytes, 416);
}

TEST(HostUnitMatmulPreparation, smoke_IsolatesSwizzledDeviceGeometry)
{
    auto arguments        = baseArguments();
    arguments.batch_count = 4;
    arguments.stride_a[0] = 29;

    const auto preparation = prepare(arguments, true);

    ASSERT_EQ(preparation.problems.size(), 1);
    const auto& preparedA = preparation.problems.front().a;
    EXPECT_EQ(preparedA.batchStride, 512);
    EXPECT_EQ(preparedA.elements, 2048);
    EXPECT_TRUE(preparedA.replacedUnsupportedBatchStride);
}

TEST(HostUnitMatmulPreparation, smoke_MakesScaleAlphaVectorAUnitScalarEpilogue)
{
    auto arguments              = baseArguments();
    arguments.alpha             = 3.0;
    arguments.scaleAlpha_vector = true;

    const auto preparation = prepare(arguments);

    ASSERT_EQ(preparation.problems.size(), 1);
    const auto& preparedProblem = preparation.problems.front();
    EXPECT_EQ(preparedProblem.scaleAlphaElements, 3);
    EXPECT_EQ(preparedProblem.alpha.f32, 1.0f);
    EXPECT_TRUE(preparedProblem.epilogueEnabled);
}

TEST(HostUnitMatmulPreparation, smoke_PassesClampLimitsScalesAndAuxLayoutToExtEpilogue)
{
    auto arguments            = baseArguments();
    arguments.batch_count     = 2;
    arguments.activation_type = hipblaslt_activation_type::clamp;
    arguments.activation_arg1 = -2.5f;
    arguments.activation_arg2 = 4.25f;
    arguments.use_e           = true;
    arguments.aux_type        = HIP_R_16F;
    arguments.bias_vector     = true;
    arguments.bias_type       = HIP_R_32F;
    arguments.scaleA          = hipblaslt_scaling_format::Vector;
    arguments.scaleB          = hipblaslt_scaling_format::Block_32_UE8M0;
    arguments.stride_e[0]     = 63;
    auto const problems       = hipblaslt::client::normalizeMatmulProblems(arguments);
    auto       epilogue       = hipblaslt::client::makeExtEpilogue(
        arguments, problems.front(), hipblaslt::client::matmulEpilogue(arguments));

    EXPECT_EQ(epilogue.getMode(), HIPBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT);
    EXPECT_EQ(epilogue.getAct0(), -2.5f);
    EXPECT_EQ(epilogue.getAct1(), 4.25f);
    EXPECT_EQ(epilogue.getBiasDataType(), HIP_R_32F);
    EXPECT_EQ(epilogue.getAuxDataType(), HIP_R_16F);
    EXPECT_EQ(epilogue.getAuxLeadingDimension(), arguments.lde[0]);
    EXPECT_EQ(epilogue.getAuxBatchStride(), arguments.stride_e[0]);
    EXPECT_EQ(epilogue.getScalingAType(), HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F);
    EXPECT_EQ(epilogue.getScalingBType(), HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
}

TEST(HostUnitMatmulPreparation, smoke_EncodesWidePackedAuxiliaryStrideWithoutNarrowing)
{
    auto arguments            = baseArguments();
    arguments.batch_count     = 2;
    arguments.use_e           = true;
    arguments.aux_type        = HIP_R_16F;
    arguments.activation_type = hipblaslt_activation_type::gelu;
    arguments.lde[0]          = (int64_t{1} << 30) + 1;
    arguments.stride_e[0]     = 0;

    auto makeEpilogue = [&] {
        const auto problems = hipblaslt::client::normalizeMatmulProblems(arguments);
        return hipblaslt::client::makeExtEpilogue(
            arguments, problems.front(), hipblaslt::client::matmulEpilogue(arguments));
    };
    auto epilogue = makeEpilogue();
    EXPECT_EQ(epilogue.getAuxLeadingDimension(), arguments.lde[0]);
    EXPECT_EQ(epilogue.getAuxBatchStride(), 0);

    arguments.stride_e[0] = arguments.lde[0] * arguments.N[0] + 1;
    EXPECT_THROW(makeEpilogue(), std::overflow_error);
    arguments.stride_e[0] = 0;
    arguments.lde[0]      = int64_t{1} << 31;
    EXPECT_THROW(makeEpilogue(), std::overflow_error);
}

TEST(HostUnitMatmulPreparation, smoke_UsesPhysicalMxScaleStoragePlansForEveryTranspose)
{
    using hipblaslt::hostnumerics::MxScaleStorageLayout;

    auto arguments   = baseArguments();
    arguments.M[0]   = 17;
    arguments.N[0]   = 33;
    arguments.K[0]   = 256;
    arguments.ldc[0] = 17;
    arguments.ldd[0] = 17;
    arguments.scaleA = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
    arguments.scaleB = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;

    for(char transA : {'N', 'T'})
    {
        for(char transB : {'N', 'T'})
        {
            SCOPED_TRACE(::testing::Message() << "transA=" << transA << " transB=" << transB);
            arguments.transA       = transA;
            arguments.transB       = transB;
            arguments.lda[0]       = transA == 'T' ? 272 : 25;
            arguments.ldb[0]       = transB == 'N' ? 272 : 41;
            const auto preparation = prepare(arguments,
                                             false,
                                             false,
                                             MxScaleStorageLayout::Tile32x8,
                                             MxScaleStorageLayout::Tile32x8);
            ASSERT_EQ(preparation.problems.size(), 1);
            const auto& prepared = preparation.problems.front();
            ASSERT_TRUE(prepared.a.mxKMajorScalePlan);
            ASSERT_TRUE(prepared.b.mxKMajorScalePlan);
            EXPECT_EQ(prepared.a.mxKMajorScalePlan->naturalShape(), (std::array<size_t, 2>{17, 8}));
            EXPECT_EQ(prepared.b.mxKMajorScalePlan->naturalShape(), (std::array<size_t, 2>{33, 8}));
            EXPECT_EQ(prepared.a.scaleElements, 256);
            EXPECT_EQ(prepared.b.scaleElements, 512);
        }
    }
}

TEST(HostUnitMatmulPreparation, smoke_Selects128x4TilesIndependentlyForEachOperand)
{
    using hipblaslt::hostnumerics::MxScaleStorageLayout;
    auto arg   = baseArguments();
    arg.transA = 'T';
    arg.M[0]   = 256;
    arg.N[0]   = 127;
    arg.K[0]   = 256;
    arg.lda[0] = arg.ldb[0] = arg.K[0];
    arg.ldc[0] = arg.ldd[0] = arg.M[0];
    arg.scaleA              = hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT;
    arg.scaleB              = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
    const auto preparation  = prepare(
        arg, false, false, MxScaleStorageLayout::Tile128x4, MxScaleStorageLayout::Tile32x8);
    const auto& problem = preparation.problems.front();
    ASSERT_TRUE(problem.a.mxKMajorScalePlan);
    ASSERT_TRUE(problem.b.mxKMajorScalePlan);
    EXPECT_EQ(problem.a.scaleElements, 256 * 8);
    EXPECT_EQ(problem.b.scaleElements, 128 * 8);
    EXPECT_EQ(problem.a.mxKMajorScalePlan->transform().physicalIndex(4), 256 * 4);
    EXPECT_EQ(problem.b.mxKMajorScalePlan->transform().physicalIndex(4), 2);

    // The partial row tile is legal only with the padded 32x8 layout.
    arg.scaleB = arg.scaleA;
    EXPECT_THROW(
        prepare(
            arg, false, false, MxScaleStorageLayout::Tile128x4, MxScaleStorageLayout::Tile128x4),
        std::invalid_argument);
}

TEST(HostUnitMatmulPreparation, smoke_CountsEveryBatchOfByteEncodedMxScales)
{
    using hipblaslt::hostnumerics::MxScaleStorageLayout;

    auto arguments        = baseArguments();
    arguments.a_type      = HIP_R_4F_E2M1;
    arguments.b_type      = HIP_R_6F_E2M3;
    arguments.batch_count = 3;
    arguments.stride_a[0] = 28;
    arguments.stride_b[0] = 40;
    arguments.stride_c[0] = 30;
    arguments.stride_d[0] = 45;
    arguments.scaleA      = hipblaslt_scaling_format::Block_32_UE8M0;
    arguments.scaleB      = hipblaslt_scaling_format::Block_32_UE8M0;

    const auto problems    = hipblaslt::client::normalizeMatmulProblems(arguments);
    const auto preparation = prepare(
        arguments, false, false, MxScaleStorageLayout::Natural, MxScaleStorageLayout::Natural);
    const auto&  problem       = problems.front();
    const auto&  prepared      = preparation.problems.front();
    EXPECT_FALSE(prepared.a.mxKMajorScalePlan);
    EXPECT_FALSE(prepared.b.mxKMajorScalePlan);
    EXPECT_EQ(prepared.a.scaleElements, 3u);
    EXPECT_EQ(prepared.b.scaleElements, 5u);
    const size_t expectedBytes = prepared.a.elements * realDataTypeSize(arguments.a_type)
                                 + prepared.b.elements * realDataTypeSize(arguments.b_type)
                                 + problem.d.allocationElements * realDataTypeSize(arguments.d_type)
                                 + (prepared.a.scaleElements + prepared.b.scaleElements)
                                       * static_cast<size_t>(problem.batchCount);

    EXPECT_EQ(preparation.rotatingBytes, expectedBytes);
}

TEST(HostUnitMatmulPreparation, smoke_PreservesInt4GroupScaleModesAndAllocation)
{
    for(auto bType : {HIP_R_16F, HIP_R_16BF})
        for(int group = 0; group < 3; ++group)
            for(bool zeroPoint : {false, true})
            {
                auto arguments   = baseArguments();
                arguments.transA = 'T';
                arguments.a_type = static_cast<hipDataType>(HIP_R_4I);
                arguments.b_type = arguments.c_type = arguments.d_type = bType;
                arguments.M[0]                                         = 9;
                arguments.K[0]                                         = 384;
                arguments.lda[0]                                       = 384;
                arguments.ldb[0]                                       = 384;
                arguments.ldc[0] = arguments.ldd[0] = 9;
                const int firstMode                 = bType == HIP_R_16BF
                                                          ? HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT
                                                          : HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_EXT;
                const int mode                      = firstMode + group + (zeroPoint ? 3 : 0);
                arguments.scaleA                    = static_cast<hipblaslt_scaling_format>(mode);
                const auto   preparation            = prepare(arguments);
                const size_t scaleBytes
                    = w4a16::scaleBytes(9, 384 / w4a16GroupSize(arguments.scaleA), zeroPoint);
                EXPECT_EQ(hipblaslt::client::matmulScaleMode(arguments.scaleA), mode);
                EXPECT_EQ(preparation.problems.front().a.scaleElements, scaleBytes);
                EXPECT_FALSE(preparation.problems.front().a.mxKMajorScalePlan);
                arguments.scaleA = hipblaslt_scaling_format::none;
                EXPECT_EQ(preparation.rotatingBytes - prepare(arguments).rotatingBytes, scaleBytes);
            }
}
