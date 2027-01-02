// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <hipblaslt/hostnumerics/HipblasltDataInitialization.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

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
                std::vector<std::byte> bytes(plan.physicalByteCount(), std::byte{0xff});
                client::copyMxScalesForDevice(mx, plan, bytes);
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

    TEST(HostUnitMXDataGenKAlongColumns, smoke_SquareScalesKeepTheirOrientation)
    {
        // Both orders have shape [2, 2]. Block axis 1 puts K blocks first in
        // the generated storage, while a device plan always takes them last.
        auto mx = hn::MxTensor::allocate(
            {2, 64}, hn::ScalarType::Float8E4M3, hn::ScalarType::E8M0, 2, 1, 32);
        const std::array natural{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
        std::ranges::copy(natural, mx.scales.rawEncodedBackingStorage().begin());
        std::array<std::byte, 4> output{};
        client::copyMxScalesForDevice(mx, std::nullopt, output);
        EXPECT_EQ(output, natural);
        client::copyMxScalesForDevice(mx, Plan::natural({2, 2}), output);
        EXPECT_EQ(output, (std::array{std::byte{1}, std::byte{3}, std::byte{2}, std::byte{4}}));

        // A view can have the right shape and byte count but a different logical order.
        mx.scales = mx.scales.permute(hn::Permutation{1, 0});
        EXPECT_THROW(client::copyMxScalesForDevice(mx, Plan::natural({2, 2}), output),
                     std::invalid_argument);
        EXPECT_THROW(client::copyMxScalesForDevice(mx, std::nullopt, output),
                     std::invalid_argument);
    }

    TEST(HostUnitMXDataGenKAlongColumns, smoke_RejectsInvalidOrientationBeforeWriting)
    {
        auto mx = hn::MxTensor::allocate(
            {3, 64}, hn::ScalarType::Float8E4M3, hn::ScalarType::E8M0, 3, 1, 32);
        const auto             plan = Plan::tile32x8({2, 3});
        std::vector<std::byte> output(plan.physicalByteCount(), std::byte{0xff});
        // The stored shape [2, 3] matches this plan only for block axis 0.
        EXPECT_THROW(client::copyMxScalesForDevice(mx, plan, output), std::invalid_argument);
        mx.blockAxis = 2;
        EXPECT_THROW(client::copyMxScalesForDevice(mx, plan, output), std::invalid_argument);
        mx.blockAxis = 0;
        mx.scales    = hn::Tensor(hn::ScalarType::Float16, hn::Shape{2, 3});
        EXPECT_THROW(client::copyMxScalesForDevice(mx, plan, output), std::invalid_argument);
        EXPECT_TRUE(std::ranges::all_of(output, [](std::byte b) { return b == std::byte{0xff}; }));
    }
}
