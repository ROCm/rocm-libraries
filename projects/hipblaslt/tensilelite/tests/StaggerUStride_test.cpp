// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// calculateAutoStaggerU on gfx1151: when the caller pads an A/B leading dimension that would
// alias DRAM channels (multiple of 2048 B) when packed, the solution's StaggerU is disabled;
// a bf16/fp16 TN GEMM with aliased weight rows starts its stagger from the M tile index instead
// of the N tile index when that spreads the start offsets over more memory channels.
// Host-only, no device library required.

#include <gtest/gtest.h>

#include <limits>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/hip/HipHardware.hpp>

using namespace TensileLite;

namespace
{
    using StaggerParams = std::tuple<size_t, size_t, size_t>; // mapping, StaggerU, stride shift

    constexpr size_t        kTunedStagger = 16;
    constexpr StaggerParams kTuned{StaggerUMapping::WG1, kTunedStagger, 2};
    constexpr StaggerParams kNoStagger{StaggerUMapping::WG0, 0, 0};

    hip::HipAMDGPU makeDevice(AMDGPU::Processor processor)
    {
        hip::HipAMDGPU device;
        device.processor        = processor;
        device.computeUnitCount = 40;
        return device;
    }

    void initSolution(ContractionSolution& solution, size_t staggerU)
    {
        solution.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::None;
        solution.sizeMapping.staggerU               = staggerU;
        solution.sizeMapping.staggerUMapping        = std::get<0>(kTuned);
        solution.sizeMapping.staggerStrideShift     = std::get<2>(kTuned);
        solution.sizeMapping.macroTile.x            = 64;
        solution.sizeMapping.macroTile.y            = 64;
        solution.sizeMapping.depthU                 = 64;
    }

    // Float GEMM, n = 256. TN: packed lda = ldb = k. NN: packed lda = m, ldb = k.
    ContractionProblemGemm makeProblem(
        size_t k, size_t lda, size_t ldb, bool transA = true, size_t m = 256, bool transB = false)
    {
        auto problem
            = ContractionProblemGemm::GEMM(transA, transB, m, 256, k, lda, ldb, m, 1.0, false, 1);
        problem.setParams().setUniformSummationOrder(0);
        return problem;
    }

    StaggerParams staggerFor(ContractionProblemGemm const& problem,
                             AMDGPU::Processor             processor = AMDGPU::Processor::gfx1151,
                             size_t                        staggerU  = kTunedStagger)
    {
        auto                device = makeDevice(processor);
        ContractionSolution solution;
        initSolution(solution, staggerU);
        return solution.calculateAutoStaggerU(problem, &device, 0, 1);
    }
}

TEST(StaggerUStrideTest, PackedAliasedStridesKeepTunedStagger)
{
    // 512 floats = 2048 B: aliased, as tuned.
    EXPECT_EQ(staggerFor(makeProblem(512, 512, 512)), kTuned);
}

TEST(StaggerUStrideTest, PaddedAwayAliasingDisablesStagger)
{
    EXPECT_EQ(staggerFor(makeProblem(512, 528, 528)), kNoStagger);
    // NN, m = 500: only B would alias when packed.
    EXPECT_EQ(staggerFor(makeProblem(512, 500, 528, false, 500)), kNoStagger);
}

TEST(StaggerUStrideTest, RemainingAliasedStrideKeepsTunedStagger)
{
    EXPECT_EQ(staggerFor(makeProblem(512, 528, 512)), kTuned);
    EXPECT_EQ(staggerFor(makeProblem(512, 512, 528)), kTuned);
}

TEST(StaggerUStrideTest, PaddingUnaliasedPackedStrideKeepsTunedStagger)
{
    // 500 floats = 2000 B is not aliased when packed, so padding changes nothing.
    EXPECT_EQ(staggerFor(makeProblem(500, 516, 516)), kTuned);
}

TEST(StaggerUStrideTest, TTLayoutKeepsTunedStagger)
{
    // TT: packed lda = k = 512 floats = 2048 B, padded; ldb = n = 256 is packed.
    EXPECT_EQ(staggerFor(makeProblem(512, 528, 256, true, 256, true)), kTuned);
}

// Leading dimensions above 2^24 are not representable in float, where elementBytes() lives.
TEST(StaggerUStrideTest, LargeStridesUseExactByteArithmetic)
{
    constexpr size_t k = size_t{1} << 24;
    // Packed k + 1 floats = 2^26 + 4 B is not aliased (float math rounds it to 2^26 and would
    // fire); padding by 16 does not change that.
    EXPECT_EQ(staggerFor(makeProblem(k + 1, k + 16, k + 16)), kTuned);
    // Packed 2^24 floats = 2^26 B is aliased; the padded k + 1 is not (float math rounds the
    // padded stride back to 2^26 and would keep the stagger).
    EXPECT_EQ(staggerFor(makeProblem(k, k + 1, k + 1)), kNoStagger);
}

TEST(StaggerUStrideTest, RuleLimitedToGfx1151AndStaggeredSolutions)
{
    auto padded = makeProblem(512, 528, 528);
    EXPECT_EQ(staggerFor(padded, AMDGPU::Processor::gfx950), kTuned);
    EXPECT_EQ(std::get<1>(staggerFor(padded, AMDGPU::Processor::gfx1151, 0)), 0u);
    EXPECT_EQ(std::get<0>(staggerFor(padded, AMDGPU::Processor::gfx1151, 0)), std::get<0>(kTuned));
}

namespace
{
    // Launch values of the shipped gfx1151 bf16/fp16 solutions: StaggerU 32, stride shift 1,
    // DepthU 64, so consecutive start offsets are (1 << 1) x 64 x 2 B = 256 B apart.
    struct MappingCase
    {
        size_t            mt0      = 64;
        size_t            mt1      = 64;
        size_t            depthU   = 64;
        size_t            staggerU = 32;
        size_t            shift    = 1;
        size_t            mapping  = StaggerUMapping::WG1;
        AMDGPU::Processor target   = AMDGPU::Processor::gfx1151;
        size_t                 batch        = 1;
        TileProcessingStrategy strategy     = TileProcessingStrategy::None;
        size_t                 fixedMapping = std::numeric_limits<size_t>::max();
        size_t                 fixedStaggerU = std::numeric_limits<size_t>::max();
        size_t                 fixedShift    = std::numeric_limits<size_t>::max();
    };

    // TN GEMM, 16-bit inputs and output, packed ldb = k and ldc = m.
    ContractionProblemGemm makeHalfProblem(size_t           m,
                                           size_t           n,
                                           size_t           k,
                                           size_t           lda,
                                           rocisa::DataType type   = rocisa::DataType::BFloat16,
                                           bool             transA = true,
                                           size_t           batch  = 1)
    {
        auto problem = ContractionProblemGemm::GEMM_Strides(transA,
                                                            false,
                                                            type,
                                                            type,
                                                            type,
                                                            type,
                                                            m,
                                                            n,
                                                            k,
                                                            batch,
                                                            lda,
                                                            lda * (transA ? m : k),
                                                            k,
                                                            k * n,
                                                            m,
                                                            m * n,
                                                            m,
                                                            m * n,
                                                            0.0);
        problem.setParams().setUniformSummationOrder(0);
        return problem;
    }

    StaggerParams mappingFor(ContractionProblemGemm const& problem, MappingCase const& c = {})
    {
        auto device                 = makeDevice(c.target);
        device.fixedStaggerUMapping = c.fixedMapping;
        device.fixedStaggerU        = c.fixedStaggerU;
        device.fixedStaggerUStrideShift = c.fixedShift;
        ContractionSolution solution;
        solution.sizeMapping.tileProcessingStrategy = c.strategy;
        solution.sizeMapping.staggerU               = c.staggerU;
        solution.sizeMapping.staggerUMapping        = c.mapping;
        solution.sizeMapping.staggerStrideShift     = c.shift;
        solution.sizeMapping.macroTile.x            = c.mt0;
        solution.sizeMapping.macroTile.y            = c.mt1;
        solution.sizeMapping.depthU                 = c.depthU;
        return solution.calculateAutoStaggerU(problem, &device, 0, 1);
    }

    StaggerParams tuned(MappingCase const& c = {})
    {
        return {c.mapping, c.staggerU, c.shift};
    }

    StaggerParams byMTile(MappingCase const& c = {})
    {
        return {StaggerUMapping::WG0, c.staggerU, c.shift};
    }
}

TEST(StaggerUMappingTest, FewNTilesStartFromTheMTile)
{
    // k = 2048 x 2 B = 4096 B: aliased. 32 M tiles, 2 N tiles: mapping 1 covers 2 of 8 channels.
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 128, 2048, 2048)), byMTile());
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 128, 2048, 2048, rocisa::DataType::Half)),
              byMTile());
}

TEST(StaggerUMappingTest, KeepsTunedMappingWhenMTilesAddNoChannels)
{
    // 64x64x8192 with a 64x16 tile: 1 M tile, 4 N tiles; mapping 0 would leave one offset.
    MappingCase thin{.mt0 = 64, .mt1 = 16};
    EXPECT_EQ(mappingFor(makeHalfProblem(64, 64, 8192, 8192, rocisa::DataType::Half), thin),
              tuned(thin));
    // 4 x 4 tiles: both mappings cover 4 channels.
    EXPECT_EQ(mappingFor(makeHalfProblem(256, 256, 2048, 2048)), tuned());
}

TEST(StaggerUMappingTest, SwitchesOnlyWhileMapping1CoversAtMostHalfTheChannels)
{
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 256, 2048, 2048)), byMTile()); // 4 N tiles
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 320, 2048, 2048)), tuned()); // 5 N tiles
}

TEST(StaggerUMappingTest, CountsChannelsNotOffsets)
{
    // Shift 2: offsets 512 B apart reach only every other channel, 4 at most. With 2 N tiles
    // mapping 1 covers 2 channels and mapping 0 covers 4, so it switches; with 4 N tiles both
    // cover 4, so it does not, although mapping 0 has more offsets.
    MappingCase wide{.shift = 2};
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 128, 2048, 2048), wide), byMTile(wide));
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 256, 2048, 2048), wide), tuned(wide));
}

TEST(StaggerUMappingTest, UsesTheStaggerTheKernelApplies)
{
    // k = 1024 with DepthU 512: 2 unroll iterations, so the kernel reduces StaggerU 32 to 1 and
    // both mappings start every workgroup at the same offset.
    MappingCase deep{.depthU = 512};
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 64, 1024, 1024), deep), tuned(deep));
}

TEST(StaggerUMappingTest, KeepsTunedMappingForAKSplit)
{
    // The unsplit launch switches. With an 8-way round-robin split the kernel advances the read by
    // 8 x 64 x 2 B per iteration, so the offsets are not the 256 B apart the model assumes (they
    // are 2048 B apart, one channel), and the tile limit was fitted on unsplit launches only.
    auto problem = makeHalfProblem(2048, 128, 8192, 8192);
    EXPECT_EQ(mappingFor(problem), byMTile());
    problem.setParams().setGSU(8);
    EXPECT_EQ(mappingFor(problem), tuned());
}

TEST(StaggerUMappingTest, FewerThan256Tiles)
{
    EXPECT_EQ(mappingFor(makeHalfProblem(5376, 192, 2048, 2048)), byMTile()); // 84 x 3 = 252
    EXPECT_EQ(mappingFor(makeHalfProblem(8128, 128, 2048, 2048)), byMTile()); // 127 x 2 = 254
    EXPECT_EQ(mappingFor(makeHalfProblem(4096, 256, 2048, 2048)), tuned()); // 64 x 4 = 256
}

TEST(StaggerUMappingTest, OnlyWhereTheWeightAliases)
{
    // k = 2000 x 2 B = 4000 B: the packed stride does not alias.
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 128, 2000, 2000)), tuned());
    // Padded weight stride (4224 B): the weight no longer aliases, so the mapping is not changed
    // (B is still packed and aliased, so the padded-stride rule keeps the stagger too).
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 128, 2048, 2112)), tuned());
}

TEST(StaggerUMappingTest, LimitedToHalfTypeTNOnGfx1151WithTunedMapping1)
{
    auto problem = makeHalfProblem(2048, 128, 2048, 2048);
    MappingCase other{.target = AMDGPU::Processor::gfx950};
    EXPECT_EQ(mappingFor(problem, other), tuned(other));
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 128, 2048, 2048, rocisa::DataType::BFloat16, false)),
              tuned()); // NN
    EXPECT_EQ(staggerFor(makeProblem(512, 512, 512)), kTuned); // float, aliased, n = 256
    MappingCase unstaggered{.staggerU = 0};
    EXPECT_EQ(mappingFor(problem, unstaggered), tuned(unstaggered));
    MappingCase serial{.mapping = StaggerUMapping::WGSerial};
    EXPECT_EQ(mappingFor(problem, serial), tuned(serial));
    MappingCase persistent{.strategy = TileProcessingStrategy::DataParallel};
    EXPECT_EQ(mappingFor(problem, persistent), tuned(persistent));
    EXPECT_EQ(
        mappingFor(makeHalfProblem(2048, 128, 2048, 2048, rocisa::DataType::BFloat16, true, 2)),
        tuned()); // batched
}

TEST(StaggerUMappingTest, FixedMappingOverrideWins)
{
    MappingCase pinned{.fixedMapping = StaggerUMapping::WG1};
    EXPECT_EQ(mappingFor(makeHalfProblem(2048, 128, 2048, 2048), pinned), tuned(pinned));
}

TEST(StaggerUMappingTest, FixedStaggerUOrStrideShiftKeepsTunedMapping)
{
    // The overrides replace the values the rule judges, so the tuned mapping stays.
    auto problem = makeHalfProblem(2048, 128, 2048, 2048);
    MappingCase fixedCount{.fixedStaggerU = 2};
    EXPECT_EQ(std::get<0>(mappingFor(problem, fixedCount)), StaggerUMapping::WG1);
    MappingCase fixedShift{.fixedShift = 0};
    EXPECT_EQ(std::get<0>(mappingFor(problem, fixedShift)), StaggerUMapping::WG1);
}

TEST(StaggerUMappingTest, UniformSummationOrderStillDisablesStagger)
{
    auto problem = makeHalfProblem(2048, 128, 2048, 2048);
    problem.setParams().setUniformSummationOrder(1);
    EXPECT_EQ(mappingFor(problem), kNoStagger);
}
