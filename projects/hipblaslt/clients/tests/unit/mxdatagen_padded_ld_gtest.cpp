// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <hipblaslt/hostnumerics/HipblasltDataInitialization.hpp>

namespace
{
    namespace hn     = roc::hostnumerics;
    namespace client = hipblaslt::hostnumerics;
    using Init       = hipblaslt_initialization;

    TEST(HostUnitMXDataGenPaddedLd, smoke_PaddedColumnsMatchTheDenseMatrix)
    {
        constexpr size_t    rows = 33, cols = 17, ld = 40;
        constexpr std::byte sentinel{0xa5};
        for(hipDataType type : {HIP_R_8F_E4M3,
                                HIP_R_8F_E5M2,
                                HIP_R_6F_E2M3,
                                HIP_R_6F_E3M2,
                                static_cast<hipDataType>(HIP_R_4F_E2M1)})
            for(auto mode : {Init::hpl, Init::maf1_0, Init::maf2_0, Init::maf2_0_unit_scale})
                for(size_t axis : {0u, 1u})
                {
                    if(mode == Init::maf2_0_unit_scale
                       && (type == HIP_R_6F_E2M3 || type == HIP_R_6F_E3M2))
                        continue;
                    SCOPED_TRACE(::testing::Message()
                                 << int(type) << " init " << int(mode) << " axis " << axis);
                    const auto generate = [&](size_t stride) {
                        return client::generateMxData(type,
                                                      HIP_R_8F_UE8M0,
                                                      {rows, cols},
                                                      stride,
                                                      axis,
                                                      32,
                                                      mode,
                                                      client::mxDefaultSeed,
                                                      client::MatrixRole::A);
                    };
                    const auto   dense = generate(rows), padded = generate(ld);
                    const size_t scaleCount
                        = axis == 0 ? cols * ((rows + 31) / 32) : rows * ((cols + 31) / 32);
                    const auto scales = padded.scales.rawEncodedBackingStorage();
                    ASSERT_EQ(scales.size(), scaleCount);
                    EXPECT_TRUE(
                        std::ranges::equal(scales, dense.scales.rawEncodedBackingStorage()));
                    if(mode == Init::maf1_0)
                        EXPECT_TRUE(std::ranges::all_of(
                            scales, [](std::byte b) { return b == std::byte{0x7e}; }));

                    // Match testing_matmul's copy into client-owned data. No trailing LD padding
                    // is allocated. A packed tail shares its last byte with unwritten bits.
                    const hn::Layout layout({rows, cols}, {1, ld}, 0);
                    const auto       bytes = hn::storageBytesForLayout(padded.data.type(), layout);
                    const size_t     bits
                        = type == HIP_R_4F_E2M1
                              ? 4
                              : (type == HIP_R_6F_E2M3 || type == HIP_R_6F_E3M2 ? 6 : 8);
                    ASSERT_EQ(bytes, ((ld * (cols - 1) + rows) * bits + 7) / 8);
                    auto  owner   = std::make_shared<std::vector<std::byte>>(bytes + 1, sentinel);
                    auto& storage = *owner;
                    auto  buffer  = hn::Tensor::shareExternalMutableBackingStorage(
                        padded.data.type(), layout, owner, std::span(storage).first(bytes));
                    buffer.copyLogicalElementsFrom(padded.data);
                    EXPECT_EQ(storage.back(), sentinel);
                    const auto reference = dense.data.rawEncodedBackingStorage();
                    for(size_t column = 0; column < cols; ++column)
                        for(size_t row = 0; row < (column + 1 == cols ? rows : ld); ++row)
                            for(size_t bit = 0; bit < bits; ++bit)
                            {
                                const size_t dst = (column * ld + row) * bits + bit;
                                const size_t src = (column * rows + row) * bits + bit;
                                const auto   expected
                                    = row < rows ? (std::to_integer<unsigned>(reference[src / 8])
                                                    >> (src % 8))
                                                       & 1
                                                 : (0xa5u >> (dst % 8)) & 1;
                                ASSERT_EQ((std::to_integer<unsigned>(storage[dst / 8]) >> (dst % 8))
                                              & 1,
                                          expected);
                            }
                    for(size_t bit = (ld * (cols - 1) + rows) * bits; bit < bytes * 8; ++bit)
                        EXPECT_EQ((std::to_integer<unsigned>(storage[bit / 8]) >> (bit % 8)) & 1,
                                  (0xa5u >> (bit % 8)) & 1);
                }
    }

    TEST(HostUnitMXDataGenPaddedLd, smoke_LeadingDimensionBelowTheRowsIsRefused)
    {
        for(size_t axis : {0u, 1u})
            EXPECT_THROW(client::generateMxData(HIP_R_8F_E4M3,
                                                HIP_R_8F_UE8M0,
                                                {64, 2},
                                                32,
                                                axis,
                                                32,
                                                Init::hpl,
                                                client::mxDefaultSeed,
                                                client::MatrixRole::A),
                         std::invalid_argument);
    }
}
