// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace
{
    using namespace TensileLite;

    struct Shape
    {
        size_t rows, columns, batches;
    };

    struct Kernel
    {
        uint32_t tileRows, tileColumns, depth, threads;
        uint32_t synchronizer = 0;
        int      groupSize    = 0;
        int      packBatch    = 0;
        bool     alongBatch   = false;
    };

    uint32_t split(Shape shape, Kernel kernel, int computeUnits, uint32_t reduction)
    {
        auto problem = ContractionProblemGemm::GEMM(false,
                                                    false,
                                                    shape.rows,
                                                    shape.columns,
                                                    reduction,
                                                    shape.rows,
                                                    reduction,
                                                    shape.rows,
                                                    1.0,
                                                    false,
                                                    shape.batches);
        problem.setGroupedGemm(kernel.groupSize != 0);
        problem.setGroupedGemmCount(kernel.groupSize);
        AMDGPU              gpu(AMDGPU::Processor::gfx942, computeUnits, "gfx942");
        ContractionSolution solution;
        auto&               mapping   = solution.sizeMapping;
        mapping.macroTile             = TensileLite::dim3(kernel.tileRows, kernel.tileColumns, 1);
        mapping.depthU                = kernel.depth;
        mapping.workGroupSize         = TensileLite::dim3(kernel.threads / 8, 4, 2);
        mapping.globalSplitU          = -1;
        mapping.globalAccumulation    = kernel.synchronizer ? 3 : 0;
        mapping.synchronizerSizePerWG = kernel.synchronizer;
        mapping.packBatchDims         = kernel.packBatch;
        mapping.persistentKernelAlongBatch = kernel.alongBatch;
        return solution.calculateAutoGSU(problem, &gpu);
    }

    constexpr std::array reductions = {1,
                                       95,
                                       96,
                                       191,
                                       192,
                                       383,
                                       384,
                                       960,
                                       2048,
                                       4096,
                                       8192,
                                       16384,
                                       32768,
                                       65536,
                                       16908286,
                                       16908287,
                                       16908288};
    constexpr std::array batches    = {1u, 3u, 7u};
    constexpr std::array devices    = {38, 120, 228, 304, 4096, 1 << 30};

    struct Launch
    {
        Shape                                                            shape;
        Kernel                                                           kernel;
        int                                                              computeUnits;
        std::array<uint32_t, reductions.size()>                          expected;
        std::array<std::array<uint32_t, devices.size()>, batches.size()> rowMaxima;
    };

    // Expected splits from calculateAutoGSU. expected has one split per entry of
    // reductions for the launch as given. rowMaxima has the largest split for
    // each entry of batches (outer) and devices (inner).
    constexpr Launch launches[] = {
        {{0, 32, 1},
         {16, 32, 64, 256},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
         {{{1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}}}},
        {{16, 32, 1},
         {16, 32, 64, 256},
         304,
         {1, 1, 1, 1, 1, 1, 2, 5, 10, 21, 42, 85, 170, 304, 304, 304, 304},
         {{{38, 120, 228, 304, 4096, 704512},
           {12, 40, 76, 101, 1365, 704512},
           {5, 17, 32, 43, 585, 704512}}}},
        {{17, 32, 1},
         {16, 32, 64, 256},
         304,
         {1, 1, 1, 1, 1, 1, 2, 5, 10, 21, 42, 85, 152, 152, 152, 152, 152},
         {{{19, 60, 114, 152, 2048, 704512},
           {6, 20, 38, 50, 682, 704512},
           {2, 8, 16, 21, 292, 704512}}}},
        {{17, 33, 1},
         {16, 32, 64, 256},
         304,
         {1, 1, 1, 1, 1, 1, 2, 5, 10, 21, 42, 76, 76, 76, 76, 76, 76},
         {{{9, 30, 57, 76, 1024, 704512},
           {3, 10, 19, 25, 341, 704512},
           {1, 4, 8, 10, 146, 599186}}}},
        {{64, 1, 5},
         {16, 32, 64, 256},
         304,
         {1, 1, 1, 1, 1, 1, 2, 5, 10, 15, 15, 15, 15, 15, 15, 15, 15},
         {{{9, 30, 57, 76, 1024, 704512},
           {3, 10, 19, 25, 341, 704512},
           {1, 4, 8, 10, 146, 599186}}}},
        {{65, 1, 5},
         {16, 32, 64, 256},
         304,
         {1, 1, 1, 1, 1, 1, 2, 5, 10, 12, 12, 12, 12, 12, 12, 12, 12},
         {{{7, 24, 45, 60, 819, 704512}, {2, 8, 15, 20, 273, 704512}, {1, 3, 6, 8, 117, 479349}}}},
        {{1, 33, 2},
         {16, 32, 64, 256},
         38,
         {1, 1, 1, 1, 1, 1, 2, 5, 9, 9, 9, 9, 9, 9, 9, 9, 9},
         {{{19, 60, 114, 152, 2048, 704512},
           {6, 20, 38, 50, 682, 704512},
           {2, 8, 16, 21, 292, 704512}}}},
        {{1, 33, 2},
         {16, 32, 64, 256, 0, 0, 1},
         38,
         {1, 1, 1, 1, 1, 1, 2, 5, 10, 19, 19, 19, 19, 19, 19, 19, 19},
         {{{19, 60, 114, 152, 2048, 704512},
           {19, 60, 114, 152, 2048, 704512},
           {19, 60, 114, 152, 2048, 704512}}}},
        {{1, 33, 2},
         {16, 32, 64, 256, 0, 0, 2},
         38,
         {1, 1, 1, 1, 1, 1, 2, 5, 10, 12, 12, 12, 12, 12, 12, 12, 12},
         {{{19, 60, 114, 152, 2048, 704512},
           {9, 30, 57, 76, 1024, 704512},
           {4, 15, 28, 38, 512, 704512}}}},
        {{1, 33, 2},
         {16, 32, 64, 256, 0, 0, 3},
         38,
         {1, 1, 1, 1, 1, 1, 2, 5, 10, 12, 12, 12, 12, 12, 12, 12, 12},
         {{{19, 60, 114, 152, 2048, 704512},
           {9, 30, 57, 76, 1024, 704512},
           {4, 15, 28, 38, 512, 704512}}}},
        {{48, 384, 3},
         {32, 128, 32, 128},
         228,
         {1, 1, 1, 1, 2, 3, 4, 10, 12, 12, 12, 12, 12, 12, 12, 12, 12},
         {{{6, 20, 38, 50, 682, 704512}, {2, 6, 12, 16, 227, 704512}, {1, 2, 5, 7, 97, 399457}}}},
        {{256, 256, 8},
         {32, 16, 16, 128},
         120,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
         {{{1, 1, 1, 2, 32, 131072}, {1, 1, 1, 1, 10, 43690}, {1, 1, 1, 1, 4, 18724}}}},
        {{74240, 1, 1},
         {256, 32, 128, 256},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
         {{{1, 1, 1, 1, 14, 57852}, {1, 1, 1, 1, 4, 19284}, {1, 1, 1, 1, 2, 8264}}}},
        {{2, 5888, 1},
         {16, 96, 512, 256, 24},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 4, 4, 4, 4, 4, 4, 4},
         {{{1, 1, 3, 4, 66, 270600}, {1, 1, 1, 1, 22, 90200}, {1, 1, 1, 1, 9, 38657}}}},
        {{8, 11264, 1},
         {16, 80, 512, 256},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2},
         {{{1, 1, 1, 2, 29, 118987}, {1, 1, 1, 1, 9, 39662}, {1, 1, 1, 1, 4, 16998}}}},
        {{16, 117760, 1},
         {16, 112, 256, 256, 28},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
         {{{1, 1, 1, 1, 3, 15947}, {1, 1, 1, 1, 1, 5315}, {1, 1, 1, 1, 1, 2278}}}},
        {{1088, 1, 1},
         {32, 16, 256, 256, 8},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 2, 5, 8, 8, 8, 8, 8, 8, 8},
         {{{1, 3, 6, 8, 120, 493447}, {1, 1, 2, 2, 40, 164482}, {1, 1, 1, 1, 17, 70492}}}},
        {{2944, 8, 1},
         {32, 16, 256, 256, 8},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3},
         {{{1, 1, 2, 3, 44, 182361}, {1, 1, 1, 1, 14, 60787}, {1, 1, 1, 1, 6, 26051}}}},
        {{16, 32, 1},
         {16, 32, 65536, 256},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 85, 86, 86},
         {{{38, 120, 228, 304, 4096, 704512},
           {12, 40, 76, 101, 1365, 704512},
           {5, 17, 32, 43, 585, 704512}}}},
        {{400, 32, 2},
         {16, 16, 64, 256, 65536},
         304,
         {1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3},
         {{{1, 2, 4, 6, 81, 335544}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}}}},
        {{401, 32, 2},
         {16, 16, 64, 256, 65536},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
         {{{1, 2, 4, 5, 78, 322638}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}}}},
        {{400, 32, 2},
         {16, 16, 64, 256, 65536, 0, 0, true},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
         {{{1, 2, 4, 6, 81, 335544}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}}}},
        {{400, 32, 2},
         {16, 16, 64, 256, 4096, 16},
         304,
         {1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3},
         {{{1, 2, 4, 6, 81, 335544}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}}}},
        {{400, 32, 2},
         {16, 16, 64, 256, 4097, 16},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
         {{{1, 2, 4, 6, 81, 335544}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}}}},
        {{400, 32, 2},
         {16, 16, 64, 256, 4096, 17},
         304,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
         {{{1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}}}},
        {{1024, 512, 2},
         {1, 1, 16, 64},
         1 << 30,
         {1, 1, 2, 3, 4, 7, 8, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16},
         {{{1, 1, 1, 1, 1, 32}, {1, 1, 1, 1, 1, 10}, {1, 1, 1, 1, 1, 4}}}},
        {{1024, 512, 2},
         {1, 1, 16, 1024},
         1 << 30,
         {1, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3},
         {{{1, 1, 1, 1, 1, 7}, {1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1}}}},
        {{2048, 2048, 1},
         {1, 1, 16, 1024},
         1 << 30,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
         {{{1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}}}},
        {{65536, 65536, 1},
         {1, 1, 16, 1024},
         1 << 30,
         {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
         {{{1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}}}},
    };

    TEST(AutoGSU, KnownSplitsAcrossReductionSizes)
    {
        for(auto const& launch : launches)
        {
            for(size_t column = 0; column < reductions.size(); ++column)
                EXPECT_EQ(
                    split(launch.shape, launch.kernel, launch.computeUnits, reductions[column]),
                    launch.expected[column])
                    << "launch " << (&launch - launches) << ": " << launch.shape.rows << 'x'
                    << launch.shape.columns << " batch " << launch.shape.batches
                    << " K = " << reductions[column] << " CUs = " << launch.computeUnits;
        }
    }

    // The matrix has a row per launch, batch count and CU count and a column per
    // DepthU and K. Each expected split is the smaller of its row maximum
    // (rowMaxima) and its column maximum (columnMaxima).
    constexpr std::array matrixReductions
        = {1, 191, 192, 383, 384, 512, 960, 1024, 4096, 32768, 65536, 16908287};
    struct ReductionRow
    {
        uint32_t                                      depth;
        std::array<uint32_t, matrixReductions.size()> columnMaxima;
    };
    constexpr ReductionRow reductionRows[] = {
        {8, {1, 7, 8, 15, 16, 21, 40, 42, 170, 1365, 2730, 704512}},
        {32, {1, 1, 2, 3, 4, 5, 10, 10, 42, 341, 682, 176128}},
        {64, {1, 1, 1, 1, 2, 2, 5, 5, 21, 170, 341, 88064}},
        {128, {1, 1, 1, 1, 1, 1, 2, 2, 10, 85, 170, 44032}},
        {256, {1, 1, 1, 1, 1, 1, 1, 1, 5, 42, 85, 22016}},
        {512, {1, 1, 1, 1, 1, 1, 1, 1, 2, 21, 42, 11008}},
        {65536, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 86}},
    };

    void checkMatrixRow(Launch const& launch, size_t batch, size_t device)
    {
        auto shape    = launch.shape;
        shape.batches = batches[batch];
        auto kernel   = launch.kernel;
        for(auto const& row : reductionRows)
        {
            kernel.depth = row.depth;
            for(size_t column = 0; column < matrixReductions.size(); ++column)
            {
                auto const reduction = matrixReductions[column];
                auto const expected
                    = std::min(launch.rowMaxima[batch][device], row.columnMaxima[column]);
                EXPECT_EQ(split(shape, kernel, devices[device], reduction), expected)
                    << "launch " << (&launch - launches) << ": " << shape.rows << 'x'
                    << shape.columns << " batch " << shape.batches << " K = " << reduction
                    << " DepthU = " << kernel.depth << " CUs = " << devices[device];
            }
        }
    }

    TEST(AutoGSU, KnownSplitsAcrossBatchCountsCuCountsAndDepths)
    {
        for(auto const& launch : launches)
            for(size_t batch = 0; batch < batches.size(); ++batch)
                for(size_t device = 0; device < devices.size(); ++device)
                    checkMatrixRow(launch, batch, device);
    }

    TEST(AutoGSU, BatchPackingChangesTheSplit)
    {
        Kernel kernel{16, 32, 64, 256};
        for(auto expected : {9u, 19u, 12u, 12u})
        {
            EXPECT_EQ(split({1, 33, 2}, kernel, 38, 4096), expected) << kernel.packBatch;
            ++kernel.packBatch;
        }

        // Here packing along both dimensions differs from packing along N only.
        kernel.packBatch = 0;
        for(auto expected : {8u, 20u, 15u, 5u})
        {
            EXPECT_EQ(split({5, 33, 7}, kernel, 120, 4096), expected) << kernel.packBatch;
            ++kernel.packBatch;
        }
    }

    TEST(AutoGSU, NoSplitPastTheSynchronizerCapacityOrGroupSlots)
    {
        Shape  shape{400, 32, 2};
        Kernel kernel{16, 16, 64, 256, 65536};
        EXPECT_EQ(split(shape, kernel, 304, 4096), 3u);
        EXPECT_EQ(split({401, 32, 2}, kernel, 304, 4096), 1u);
        kernel.alongBatch = true;
        EXPECT_EQ(split(shape, kernel, 304, 4096), 1u);

        kernel = {16, 16, 64, 256, 4096, 16};
        EXPECT_EQ(split(shape, kernel, 304, 4096), 3u);
        ++kernel.synchronizer;
        EXPECT_EQ(split(shape, kernel, 304, 4096), 1u);
        --kernel.synchronizer;
        ++kernel.groupSize;
        EXPECT_EQ(split(shape, kernel, 304, 4096), 1u);
    }

    TEST(AutoGSU, WorkgroupAndGridLimitsCapTheSplit)
    {
        // With 2^30 CUs the workgroup limit or the grid limit is the smallest
        // bound in the first three cases. In the last one the 32-bit workgroup
        // count is zero.
        constexpr int manyUnits = 1 << 30;
        EXPECT_EQ(split({1024, 512, 2}, {1, 1, 16, 64}, manyUnits, 65536), 16u);
        EXPECT_EQ(split({1024, 512, 2}, {1, 1, 16, 1024}, manyUnits, 65536), 3u);
        EXPECT_EQ(split({2048, 2048, 1}, {1, 1, 16, 1024}, manyUnits, 65536), 1u);
        EXPECT_EQ(split({65536, 65536, 1}, {1, 1, 16, 1024}, manyUnits, 65536), 1u);
    }

    TEST(AutoGSU, ReductionRoundsToSinglePrecisionBeforeDivision)
    {
        Shape  shape{16, 32, 1};
        Kernel kernel{16, 32, 65536, 256};
        EXPECT_EQ(split(shape, kernel, 304, 16908286), 85u);
        EXPECT_EQ(split(shape, kernel, 304, 16908287), 86u);
        EXPECT_EQ(split(shape, kernel, 304, 16908288), 86u);

        // K / DepthU is a single-precision quotient. 27000008 / 3 rounds up to
        // 9000003, and a third of that is the split.
        EXPECT_EQ(split(shape, {16, 32, 3, 256}, 1 << 30, 27000008), 3000001u);
    }

    TEST(AutoGSU, TileCountThatWrapsToZeroGivesNoSplit)
    {
        // Rounding up to whole tiles wraps for M above 2^32 - 16 and for N above
        // 2^32 - 32.
        Kernel const kernel{16, 32, 64, 256};
        EXPECT_EQ(split({UINT32_MAX, 32, 1}, kernel, 304, 4096), 1u);
        EXPECT_EQ(split({UINT32_MAX - 14, 32, 1}, kernel, 304, 4096), 1u);
        EXPECT_EQ(split({16, UINT32_MAX, 1}, kernel, 304, 4096), 1u);
        EXPECT_EQ(split({16, UINT32_MAX - 30, 1}, kernel, 304, 4096), 1u);
        EXPECT_EQ(split({UINT32_MAX, 32, 3}, kernel, 304, 4096), 1u);

        // A size of 2^32 truncates to 0 in the 32-bit M or N, which gives zero tiles.
        constexpr size_t wide = size_t{1} << 32;
        EXPECT_EQ(split({wide, 32, 1}, kernel, 304, 4096), 1u);
        EXPECT_EQ(split({16, wide, 1}, kernel, 304, 4096), 1u);

        // With 2^30 CUs the CU and K bounds allow a split above 1, and the
        // workgroup limit takes it to 0 for the 16-row tile and to 2 for the
        // 512-row tile.
        EXPECT_EQ(split({UINT32_MAX, 32, 1}, kernel, 1 << 30, 4096), 1u);
        EXPECT_EQ(split({UINT32_MAX - 510, 32, 1}, {512, 32, 64, 256}, 1 << 30, 4096), 1u);

        // With a packed batch, 2^15 tiles times a batch of 2^17 wraps to zero
        // and the workgroup count does not.
        EXPECT_EQ(split({131069, 1, 131072}, {4, 1, 64, 256, 0, 0, 1}, 304, 4096), 1u);
    }

    TEST(AutoGSU, LargestSizesBelowTheWrapKeepTheirSplit)
    {
        Kernel const kernel{16, 32, 64, 256};
        EXPECT_EQ(split({UINT32_MAX - 15, 32, 1}, kernel, 304, 4096), 1u);
        EXPECT_EQ(split({16, UINT32_MAX - 31, 1}, kernel, 304, 4096), 1u);

        // 2^23 - 1 tiles of 512 rows leave room for a split of 2 at 2^30 CUs.
        EXPECT_EQ(split({UINT32_MAX - 511, 32, 1}, {512, 32, 64, 256}, 1 << 30, 4096), 2u);
    }
}
