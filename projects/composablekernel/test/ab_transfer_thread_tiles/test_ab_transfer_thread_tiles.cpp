// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <vector>
#include <gtest/gtest.h>

#include "ck/ck.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/gpu/grid/gridwise_ab_transfer_thread_tiles.hpp"

using namespace ck;

using Row = tensor_layout::gemm::RowMajor;
using Col = tensor_layout::gemm::ColumnMajor;

// The LDS size of a kernel is the element space size of the block descriptors. Each element of a
// tile needs its own address below that size, otherwise writes to LDS are lost.
template <typename Layout,
          typename DataType,
          index_t BlockSize,
          index_t MNPerBlock,
          index_t KPerBlock,
          index_t KThreads,
          index_t MNThreads>
void CheckBlockDescriptor()
{
    constexpr index_t K1 = 8;

    using Transfer = ABTransferThreadTiles<Layout,
                                           Col,
                                           DataType,
                                           BlockSize,
                                           MNPerBlock,
                                           KPerBlock,
                                           16,
                                           K1,
                                           16,
                                           1,
                                           8,
                                           false,
                                           false,
                                           Sequence<KThreads, MNThreads, 1>,
                                           Sequence<0, 2, 1>,
                                           Sequence<0, 2, 1>,
                                           1,
                                           MNPerBlock / MNThreads,
                                           K1,
                                           false,
                                           false>;

    static_assert(KThreads * MNThreads == BlockSize);

    const auto desc = Transfer::GetBlockDescriptor(get_device_arch());
    const index_t n = MNPerBlock * KPerBlock;
    ASSERT_GE(desc.GetElementSpaceSize(), n);

    std::vector<bool> is_used(desc.GetElementSpaceSize(), false);
    for(index_t k0 = 0; k0 < KPerBlock / K1; ++k0)
        for(index_t mn = 0; mn < MNPerBlock; ++mn)
            for(index_t k1 = 0; k1 < K1; ++k1)
            {
                const index_t offset = desc.CalculateOffset(make_tuple(k0, mn, k1));
                ASSERT_GE(offset, 0);
                ASSERT_LT(offset, desc.GetElementSpaceSize());
                ASSERT_FALSE(is_used[offset]) << "k0 " << k0 << " mn " << mn << " k1 " << k1;
                is_used[offset] = true;
            }
}

// The layout has a permutation if the major dimension of the tensor is not the one of the transfer.
TEST(ABTransferThreadTiles, PermutedLayoutKThreadsNotDivisibleByReadThreads)
{
    CheckBlockDescriptor<Row, bhalf_t, 96, 96, 48, 6, 16>();
    CheckBlockDescriptor<Row, half_t, 96, 96, 48, 6, 16>();
    CheckBlockDescriptor<Row, half_t, 96, 64, 48, 6, 16>();
}

TEST(ABTransferThreadTiles, PermutedLayoutKThreadsDivisibleByReadThreads)
{
    CheckBlockDescriptor<Row, bhalf_t, 64, 96, 32, 4, 16>();
    CheckBlockDescriptor<Row, half_t, 64, 64, 64, 8, 8>();
    CheckBlockDescriptor<Row, half_t, 128, 128, 64, 8, 16>();
    CheckBlockDescriptor<Row, half_t, 256, 128, 128, 16, 16>();
    CheckBlockDescriptor<Row, half_t, 192, 96, 192, 24, 8>();
}

TEST(ABTransferThreadTiles, NotPermutedLayout)
{
    CheckBlockDescriptor<Col, bhalf_t, 64, 96, 32, 4, 16>();
    CheckBlockDescriptor<Col, half_t, 128, 128, 64, 8, 16>();
}
