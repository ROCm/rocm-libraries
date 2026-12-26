// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace TensileLite;

namespace
{
    ContractionProblemGemm makeGemm(size_t m, size_t n, size_t k, size_t batch = 1)
    {
        auto problem = ContractionProblemGemm::GEMM(false, false, m, n, k, m, k, m, 1.0, false, batch);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        return problem;
    }
}

TEST(ContractionProblemSetup, ColumnMajorGemmIsRejected)
{
    EXPECT_THROW(ContractionProblemGemm::GEMM(false, false, 4, 4, 4, 4, 4, 4, 1.0, true, 1),
                 std::runtime_error);
}

TEST(ContractionProblemSetup, DescriptorGemmHonoursTransposes)
{
    for(bool transA : {false, true})
        for(bool transB : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "transA=" << transA << " transB=" << transB);
            const size_t     m = 8, n = 12, k = 16;
            std::vector<size_t> aSizes = transA ? std::vector<size_t>{k, m, 1} : std::vector<size_t>{m, k, 1};
            std::vector<size_t> bSizes = transB ? std::vector<size_t>{n, k, 1} : std::vector<size_t>{k, n, 1};
            TensorDescriptor    a("a", rocisa::DataType::Float, aSizes.begin(), aSizes.end());
            TensorDescriptor    b("b", rocisa::DataType::Float, bSizes.begin(), bSizes.end());
            TensorDescriptor c("c", rocisa::DataType::Float, {m, n, 1});
            TensorDescriptor d("d", rocisa::DataType::Float, {m, n, 1});
            TensorOps        nop;

            auto problem
                = ContractionProblemGemm::GEMM(transA, transB, a, nop, b, nop, c, nop, d, nop, 1.0);
            EXPECT_EQ(problem.freeSizeA(0), m);
            EXPECT_EQ(problem.freeSizeB(0), n);
            EXPECT_EQ(problem.boundSize(0), k);
            EXPECT_EQ(problem.transA(), transA);
            EXPECT_EQ(problem.transB(), transB);
            // toAPos/toBPos translate a D index (or a bound index) to a tensor position.
            EXPECT_EQ(problem.toAPos(0), transA ? 1u : 0u);
            EXPECT_EQ(problem.toBPos(1), transB ? 0u : 1u);
            EXPECT_EQ(problem.toAPos(3), transA ? 0u : 1u);
            EXPECT_EQ(problem.toBPos(3), transB ? 1u : 0u);
        }
}

TEST(ContractionProblemSetup, IdentifierToIndicesParsesConjugatesAndRejectsMalformed)
{
    ContractionProblemGemm::FreeIndices  free;
    ContractionProblemGemm::BatchIndices batch;
    ContractionProblemGemm::BoundIndices bound;
    TensorOps                            aOps, bOps, cOps, dOps;

    ContractionProblemGemm::IdentifierToIndices(
        "Contraction_l_AilkC_BjlkC_CijkC_DijkC", free, batch, bound, aOps, bOps, cOps, dOps);
    EXPECT_EQ(free.size(), 2u);
    EXPECT_EQ(batch.size(), 1u);
    EXPECT_EQ(bound.size(), 1u);
    ASSERT_EQ(aOps.size(), 1u);
    ASSERT_EQ(bOps.size(), 1u);
    ASSERT_EQ(cOps.size(), 1u);
    ASSERT_EQ(dOps.size(), 1u);
    EXPECT_EQ(aOps[0].type, TensorOp::Type::ComplexConjugate);
    EXPECT_EQ(dOps[0].type, TensorOp::Type::ComplexConjugate);

    for(std::string bad : {"Gemm_l_Ailk_Bjlk_Cijk_Dijk",
                           "Contraction_l_Xilk_Bjlk_Cijk_Dijk",
                           "Contraction_l_Ailk_Xjlk_Cijk_Dijk",
                           "Contraction_l_Ailk_Bjlk_Xijk_Dijk",
                           "Contraction_l_Ailk_Bjlk_Cijk_Xijk",
                           "Contraction_l_Ailk_Bjlk_Cijk_Dijk_extra"})
    {
        SCOPED_TRACE(bad);
        ContractionProblemGemm::FreeIndices  f;
        ContractionProblemGemm::BatchIndices ba;
        ContractionProblemGemm::BoundIndices bo;
        TensorOps                            o1, o2, o3, o4;
        EXPECT_THROW(
            ContractionProblemGemm::IdentifierToIndices(bad, f, ba, bo, o1, o2, o3, o4),
            std::runtime_error);
    }
}

TEST(ContractionProblemSetup, ConjugateOnRealTensorsIsDroppedByConsistencyCheck)
{
    // A conjugate request on a real tensor is meaningless and is normalised away.
    auto problem = ContractionProblemGemm::FromIndexSizes("Contraction_l_AilkC_BjlkC_CijkC_DijkC",
                                                          {4, 4, 1, 8},
                                                          rocisa::DataType::Float,
                                                          {},
                                                          rocisa::DataType::Float,
                                                          {},
                                                          rocisa::DataType::Float,
                                                          {},
                                                          rocisa::DataType::Float,
                                                          {},
                                                          1.0);
    EXPECT_EQ(problem.operationIdentifier(), "Contraction_l_Ailk_Bjlk_Cijk_Dijk");
    for(auto const& op : problem.aOps())
        EXPECT_EQ(op.type, TensorOp::Type::None);
    for(auto const& op : problem.dOps())
        EXPECT_EQ(op.type, TensorOp::Type::None);
}

TEST(ContractionProblemSetup, TensorDescriptorConstructorAndUpdate)
{
    const size_t     m = 16, n = 8, k = 32;
    TensorDescriptor a("a", rocisa::DataType::Float, {m, k, 1});
    TensorDescriptor b("b", rocisa::DataType::Float, {k, n, 1});
    TensorDescriptor c("c", rocisa::DataType::Float, {m, n, 1});
    TensorDescriptor d("d", rocisa::DataType::Float, {m, n, 1});
    TensorDescriptor e("e"), bias("bias"), sA("scaleA"), sB("scaleB"), sC("scaleC"), sD("scaleD"),
        sAlpha("scaleAlphaVec");

    ContractionProblemGemm::FreeIndices free(2);
    free[0].isA = true;
    free[0].i = free[0].c = free[0].d = 0;
    free[1].isA                       = false;
    free[1].i                         = 1;
    free[1].c = free[1].d = 1;
    ContractionProblemGemm::BatchIndices batch{{2, 2, 2, 2}};
    ContractionProblemGemm::BoundIndices bound(1);
    bound[0].a = 1;
    bound[0].b = 0;

    ContractionProblemGemm problem(
        a, b, c, d, e, bias, sA, sB, sC, sD, sAlpha, free, batch, bound, 2.0, size_t(1024));
    EXPECT_EQ(problem.freeSizeA(0), m);
    EXPECT_EQ(problem.freeSizeB(0), n);
    EXPECT_EQ(problem.boundSize(0), k);
    EXPECT_EQ(problem.workspaceSize(), 1024u);
    EXPECT_EQ(problem.computeInputTypeA(), rocisa::DataType::Float);
    EXPECT_EQ(problem.beta(), 2.0);

    // updateProblem replaces beta and the workspace size.
    problem.updateProblem(free, batch, bound, 1.0, 2048);
    EXPECT_EQ(problem.workspaceSize(), 2048u);
    EXPECT_EQ(problem.beta(), 1.0);

    // A gate residual without a type of its own takes A's type.
    problem.setUseGateResidual(true);
    problem.setGateResidual(rocisa::DataType::None, problem.d().sizes(), problem.d().strides());
    EXPECT_EQ(problem.tensor(ContractionProblemGemm::TENSOR::GATE_RESIDUAL).dataType(),
              rocisa::DataType::Float);
}

TEST(ContractionProblemSetup, IndexStructsParseFromText)
{
    // The client reads these from comma-separated option values.
    ContractionProblemGemm::FreeIndex  rf;
    ContractionProblemGemm::BatchIndex rb;
    ContractionProblemGemm::BoundIndex rbo;
    std::istringstream                 in1("1,7,8,9");
    in1 >> rf;
    EXPECT_TRUE(rf.isA);
    EXPECT_EQ(rf.i, 7u);
    EXPECT_EQ(rf.c, 8u);
    EXPECT_EQ(rf.d, 9u);
    std::istringstream in2("3,4,5,6");
    in2 >> rb;
    EXPECT_EQ(rb.a, 3u);
    EXPECT_EQ(rb.b, 4u);
    EXPECT_EQ(rb.c, 5u);
    EXPECT_EQ(rb.d, 6u);
    std::istringstream in3("10,11");
    in3 >> rbo;
    EXPECT_EQ(rbo.a, 10u);
    EXPECT_EQ(rbo.b, 11u);
}

TEST(ContractionProblemSetup, CreateDefaultProblem)
{
    std::vector<rocisa::DataType> biasTypes{rocisa::DataType::Half};
    std::vector<int>              biasSrc{static_cast<int>(ContractionProblemGemm::TENSOR::D)};
    std::vector<rocisa::DataType> gateTypes{rocisa::DataType::BFloat16};
    TensorOps                     nop;
    for(bool transA : {false, true})
        for(bool transB : {false, true})
            for(bool grouped : {false, true})
            {
                SCOPED_TRACE(::testing::Message()
                             << transA << transB << " grouped=" << grouped);
                auto problem = ContractionProblemGemm::createDefaultProblem(transA,
                                                                            transB,
                                                                            rocisa::DataType::Half,
                                                                            rocisa::DataType::Half,
                                                                            rocisa::DataType::Half,
                                                                            rocisa::DataType::Half,
                                                                            rocisa::DataType::Float,
                                                                            rocisa::DataType::Float,
                                                                            rocisa::DataType::Half,
                                                                            rocisa::DataType::Half,
                                                                            rocisa::DataType::Float,
                                                                            1.0,
                                                                            0.0,
                                                                            true,
                                                                            false,
                                                                            biasTypes,
                                                                            biasSrc,
                                                                            grouped,
                                                                            4096,
                                                                            nop,
                                                                            nop,
                                                                            nop,
                                                                            nop,
                                                                            true,
                                                                            gateTypes);
                EXPECT_EQ(problem.transA(), transA);
                EXPECT_EQ(problem.transB(), transB);
                EXPECT_EQ(problem.alphaType(), rocisa::DataType::Float);
                EXPECT_EQ(problem.betaType(), rocisa::DataType::Float);
                EXPECT_EQ(problem.computeInputTypeA(), rocisa::DataType::Half);
                EXPECT_TRUE(problem.highPrecisionAccumulate());
                EXPECT_TRUE(problem.stridedBatched());
                EXPECT_EQ(problem.groupedGemm(), grouped);
                EXPECT_EQ(problem.getUseDeviceUserArguments(), grouped);
                EXPECT_EQ(problem.alphaRestriction(), ScalarValue::One);
                EXPECT_FALSE(problem.cEqualsD());
                EXPECT_EQ(problem.biasSrc(), ContractionProblemGemm::TENSOR::D);
                EXPECT_TRUE(problem.useGateResidual());
                EXPECT_EQ(problem.tensor(ContractionProblemGemm::TENSOR::GATE_RESIDUAL).dataType(),
                          rocisa::DataType::BFloat16);
                EXPECT_EQ(problem.workspaceSize(), 4096u);
            }
}

TEST(ContractionProblemSetup, AdaptiveAccumulationPicksMultipleBuffer)
{
    AMDGPU      hardware(AMDGPU::Processor::gfx942, 304, "gfx942");
    SizeMapping sm;
    sm.macroTile          = TensileLite::dim3(256, 256, 1);
    sm.depthU             = 64;
    sm.globalAccumulation = 3;

    // Without AdaptiveGemmGSUA the compiled mode is returned unchanged.
    auto smallMN = makeGemm(256, 256, 64 * 128);
    EXPECT_EQ(smallMN.getAccumulation(hardware, sm, 4), 3u);

    sm.adaptiveGemmGSUA = 1;
    // 1 tile, 128 iterations: MB is preferred.
    EXPECT_EQ(smallMN.getAccumulation(hardware, sm, 4), 2u);
    // Large GSU picks MB for a problem that has many tiles.
    auto bigMN = makeGemm(8192, 8192, 128);
    EXPECT_EQ(bigMN.getAccumulation(hardware, sm, 64), 2u);
    // Otherwise the compiled mode is kept.
    EXPECT_EQ(bigMN.getAccumulation(hardware, sm, 4), 3u);
}

TEST(ContractionProblemSetup, PersistentKernelEligibility)
{
    AMDGPU              hardware(AMDGPU::Processor::gfx942, 4, "gfx942");
    ContractionSolution solution;
    solution.sizeMapping.macroTile    = TensileLite::dim3(64, 64, 1);
    solution.sizeMapping.globalSplitU = 1;

    auto problem = makeGemm(1024, 1024, 64, 2);

    // PK disabled: always eligible.
    solution.sizeMapping.persistentKernel = 0;
    problem.checkPersistentKernelEligibility(solution, hardware);
    EXPECT_TRUE(problem.getPersistentKernelEligibility());

    // 16x16 tiles = 256 >> 4 CUs * PK 1.
    solution.sizeMapping.persistentKernel = 1;
    problem.checkPersistentKernelEligibility(solution, hardware);
    EXPECT_TRUE(problem.getPersistentKernelEligibility());

    // PK groups >= tiles: behaves like non-PK and is not eligible.
    solution.sizeMapping.persistentKernel = 128;
    problem.checkPersistentKernelEligibility(solution, hardware);
    EXPECT_FALSE(problem.getPersistentKernelEligibility());

    // Along-batch PK multiplies tiles by the batch count; packed batches fold into x/y.
    solution.sizeMapping.persistentKernel           = 64;
    solution.sizeMapping.persistentKernelAlongBatch = true;
    problem.checkPersistentKernelEligibility(solution, hardware);
    EXPECT_TRUE(problem.getPersistentKernelEligibility());

    // Packing the batch into both x and y quadruples the tiles (1024 > 4 * 128).
    solution.sizeMapping.persistentKernel           = 128;
    solution.sizeMapping.persistentKernelAlongBatch = false;
    solution.sizeMapping.packBatchDims              = 3;
    problem.checkPersistentKernelEligibility(solution, hardware);
    EXPECT_TRUE(problem.getPersistentKernelEligibility());

    // PK = -1 derives the factor from the tile count: 5 * (1024 / 4) / 8 = 160 => 640 < 1024.
    solution.sizeMapping.persistentKernel = -1;
    problem.checkPersistentKernelEligibility(solution, hardware);
    EXPECT_TRUE(problem.getPersistentKernelEligibility());
}

TEST(ContractionProblemSetup, NumTilesHonoursPackedBatches)
{
    // M = 96 is not a multiple of the tile, so packing the batch into M or into N gives
    // different tile counts and a mix-up of the two axes shows.
    auto        problem = makeGemm(96, 128, 64, 4);
    SizeMapping sm;
    sm.macroTile = TensileLite::dim3(64, 64, 1);
    sm.depthU    = 32;
    // Batch not packed and not persistent: only the MN tiles, ceil(96/64) * (128/64).
    EXPECT_EQ(problem.getNumTiles(sm, 1), 2u * 2u);
    EXPECT_EQ(problem.getNumTiles(sm, 2), 2u * 4u);
    // Batch packed into M: ceil(96*4/64) = 6 by 2.
    sm.packBatchDims = 1;
    EXPECT_EQ(problem.getNumTiles(sm, 1), 6u * 2u);
    // Batch packed into N: 2 by (128*4/64) = 8.
    sm.packBatchDims = 2;
    EXPECT_EQ(problem.getNumTiles(sm, 1), 2u * 8u);
    EXPECT_EQ(problem.getItersPerTile(sm), 2u);
}

TEST(ContractionProblemSetup, SparseBTransposedCompressesK)
{
    const size_t m = 32, n = 64, k = 128;
    auto         problem = ContractionProblemGemm::GEMM(false, true, m, n, k, m, n, m, 1.0, false, 1);
    problem.setSparse(2, 0);
    // transB: B is n x k, the compressed tensor halves K and metadata packs 4 per byte.
    EXPECT_EQ(problem.compressed().sizes()[0], n);
    EXPECT_EQ(problem.compressed().sizes()[1], k / 2);
    EXPECT_EQ(problem.metadata().sizes()[0], k / 2 / 4);
    EXPECT_EQ(problem.metadata().sizes()[1], n);
}
