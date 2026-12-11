// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <hipblaslt/hostnumerics/HipblasltDataInitialization.hpp>

namespace
{
    namespace hn     = roc::hostnumerics;
    namespace client = hipblaslt::hostnumerics;
    using Init       = hipblaslt_initialization;
    using Plan       = hn::amd_gpu_layout::MxScaleStoragePlan;

    TEST(HostUnitMXDataGenKAlongColumns, smoke_IsTheTransposeOfTheKAlongRowsOperand)
    {
        struct Format
        {
            hipDataType data, scale;
            size_t      block;
        };
        const Format formats[] = {{HIP_R_8F_E4M3, HIP_R_8F_UE8M0, 32},
                                  {HIP_R_8F_E5M2, HIP_R_8F_UE8M0, 32},
                                  {HIP_R_6F_E2M3, HIP_R_8F_UE8M0, 32},
                                  {HIP_R_6F_E3M2, HIP_R_8F_UE8M0, 32},
                                  {static_cast<hipDataType>(HIP_R_4F_E2M1), HIP_R_8F_UE8M0, 32},
                                  {static_cast<hipDataType>(HIP_R_4F_E2M1), HIP_R_8F_E4M3, 16}};
        for(const auto format : formats)
            for(auto mode : {Init::hpl,
                             Init::norm_dist,
                             Init::rand_int,
                             Init::uniform_low_precision,
                             Init::trig_float,
                             Init::integer_exact,
                             Init::maf2_0,
                             Init::maf2_0_unit_scale})
                for(auto role : {client::MatrixRole::A, client::MatrixRole::B})
                {
                    if((mode == Init::integer_exact && format.data == HIP_R_4F_E2M1)
                       || (mode == Init::maf2_0_unit_scale
                           && (format.data == HIP_R_6F_E2M3 || format.data == HIP_R_6F_E3M2)))
                        continue;
                    constexpr size_t mn = 33, k = 130;
                    SCOPED_TRACE(::testing::Message() << int(format.data) << " init " << int(mode)
                                                      << " role " << int(role));
                    const auto rows = client::generateMxData(format.data,
                                                             format.scale,
                                                             {k, mn},
                                                             k,
                                                             0,
                                                             format.block,
                                                             mode,
                                                             client::mxDefaultSeed,
                                                             role);
                    const auto cols = client::generateMxData(format.data,
                                                             format.scale,
                                                             {mn, k},
                                                             mn + 8,
                                                             1,
                                                             format.block,
                                                             mode,
                                                             client::mxDefaultSeed,
                                                             role);
                    // Compare the complete encodings in the same coordinate order, including signed zeros.
                    const auto transposed
                        = rows.data.copyWithPermutedDimensions(hn::Permutation{1, 0});
                    const auto compact
                        = cols.data.copyWithPermutedDimensions(hn::Permutation{0, 1});
                    EXPECT_TRUE(std::ranges::equal(compact.rawEncodedBackingStorage(),
                                                   transposed.rawEncodedBackingStorage()));
                    const size_t blocks = (k + format.block - 1) / format.block;
                    ASSERT_EQ(cols.scales.shape(), (hn::Shape{blocks, mn}));
                    ASSERT_EQ(rows.scales.shape(), (hn::Shape{mn, blocks}));
                    for(size_t kb = 0; kb < blocks; ++kb)
                        for(size_t m = 0; m < mn; ++m)
                            ASSERT_EQ(cols.scales.rawEncodedBackingStorage()[kb * mn + m],
                                      rows.scales.rawEncodedBackingStorage()[m * blocks + kb]);
                }
    }

    TEST(HostUnitMXDataGenKAlongColumns, smoke_DeviceTilesUseKBlocksInBothOrientations)
    {
        constexpr size_t mn = 50, k = 161, blocks = 6, dimk = 4;
        for(size_t axis : {0u, 1u})
            for(bool gfx950 : {false, true})
            {
                const hn::Shape shape = axis == 0 ? hn::Shape{k, mn} : hn::Shape{mn, k};
                const auto      mx = client::generateMxData(static_cast<hipDataType>(HIP_R_4F_E2M1),
                                                       HIP_R_8F_UE8M0,
                                                       shape,
                                                       shape[0],
                                                       axis,
                                                       32,
                                                       Init::maf2_0,
                                                       client::mxDefaultSeed,
                                                       client::MatrixRole::A);
                const auto      plan  = gfx950 ? Plan::tile32x8({mn, blocks})
                                               : Plan::fastDimensionTiles({mn, blocks}, dimk);
                const auto      bytes = client::mxScaleBytesForDevice(
                    mx,
                    axis,
                    plan,
                    gfx950 ? client::MxScaleStorageLayout::Tile32x8
                                : client::MxScaleStorageLayout::FastDimensionTiles);
                const auto             natural = mx.scales.rawEncodedBackingStorage();
                std::vector<std::byte> expected((gfx950 ? 64 : mn) * 8);
                for(size_t m = 0; m < mn; ++m)
                    for(size_t kb = 0; kb < blocks; ++kb)
                    {
                        const size_t address
                            = gfx950 ? (((m / 32 * 4 + kb % 4) * 16 + m % 16) * 2 + kb / 4) * 2
                                           + m / 16 % 2
                                     : kb / dimk * mn * dimk + m * dimk + kb % dimk;
                        expected[address] = natural[axis == 0 ? m * blocks + kb : kb * mn + m];
                    }
                EXPECT_EQ(bytes, expected);
            }
    }
}
