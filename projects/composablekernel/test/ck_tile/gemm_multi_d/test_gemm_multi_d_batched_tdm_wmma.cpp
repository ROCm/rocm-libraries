// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Batched GEMM with D tensors (BatchedGemmKernel) on the TDM pipelines with TdmMultiDEpilogue,
// full tile and staged, with full and row-broadcast D tensors (gfx1250).

#include <tuple>

#include "gtest/gtest.h"

#include "ck_tile/host.hpp"
#include "test_gemm_multi_d_util.hpp"

using F16  = ck_tile::half_t;
using BF16 = ck_tile::bf16_t;
using F32  = float;

using Row = ck_tile::tensor_layout::gemm::RowMajor;
using Col = ck_tile::tensor_layout::gemm::ColumnMajor;

using NoTransC = std::false_type;

using Tile64  = ck_tile::sequence<64, 64, 32>;
using Tile128 = ck_tile::sequence<128, 128, 64>;

// DsRowBroadcastMask of the epilogue: bit i set = D_i is a row-broadcast N-vector (stride 0).
template <ck_tile::index_t Mask>
using DsRowBcast = std::integral_constant<ck_tile::index_t, Mask>;
using D0Full     = DsRowBcast<0>;
using D0Row      = DsRowBcast<1>;
using D01Row     = DsRowBcast<3>;

// clang-format off
using KernelTypes = ::testing::Types<
    //          ALayout, BLayout, D0Layout, D1Layout, ELayout, ADataType, BDataType, D0DataType, D1DataType, AccDataType, EDataType, CDElementWiseFn,   Pipeline,          TransposeC, Tile,    D0
    std::tuple<    Row,     Col,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, MultiDTdmV1,       NoTransC,   Tile128, D0Full>,
    std::tuple<    Row,     Row,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, MultiDTdmV2,       NoTransC,   Tile128, D0Full>,
    std::tuple<    Col,     Row,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, MultiDTdmPC,       NoTransC,   Tile128, D0Full>,
    std::tuple<    Row,     Col,     Row,      Row,      Row,      F16,       F16,       F16,        F16,        F32,        F16,  MultiplyMultiply,  MultiDTdmV1,       NoTransC,   Tile64,  D0Full>,
    std::tuple<    Row,     Col,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, MultiDTdmV1Staged, NoTransC,   Tile128, D0Full>,
    // Row-broadcast D0 (a bias), and both Ds row-broadcast.
    std::tuple<    Row,     Col,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, MultiDTdmV1,       NoTransC,   Tile128, D0Row>,
    std::tuple<    Row,     Row,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, MultiDTdmV2,       NoTransC,   Tile64,  D0Row>,
    std::tuple<    Col,     Row,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, MultiDTdmV1Staged, NoTransC,   Tile128, D0Row>,
    std::tuple<    Row,     Col,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, MultiDTdmPC,       NoTransC,   Tile128, D01Row>
    >;
// clang-format on

TYPED_TEST_SUITE(TestCkTileGemmMultiD, KernelTypes);

#include "test_gemm_multi_d_batched_cases.inc"
