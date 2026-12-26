// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Batched GEMM with D tensors (BatchedGemmKernel), CompV3 pipeline and CShuffleEpilogue.

#include <tuple>

#include "gtest/gtest.h"

#include "ck_tile/host.hpp"
#include "test_gemm_multi_d_util.hpp"

using F16  = ck_tile::half_t;
using BF16 = ck_tile::bf16_t;
using F32  = float;

using Row = ck_tile::tensor_layout::gemm::RowMajor;
using Col = ck_tile::tensor_layout::gemm::ColumnMajor;

// clang-format off
using KernelTypes = ::testing::Types<
    //          ALayout, BLayout, D0Layout, D1Layout, ELayout, ADataType, BDataType, D0DataType, D1DataType, AccDataType, EDataType, CDElementWiseFn,   UseCshuffleEpilog
    std::tuple<    Row,     Col,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, std::true_type>,
    std::tuple<    Row,     Row,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, std::true_type>,
    std::tuple<    Col,     Row,     Row,      Row,      Row,      BF16,      BF16,      BF16,       BF16,       F32,        BF16, ElementWiseAddAdd, std::true_type>,
    std::tuple<    Row,     Col,     Row,      Row,      Row,      F16,       F16,       F16,        F16,        F32,        F16,  MultiplyMultiply,  std::true_type>
    >;
// clang-format on

TYPED_TEST_SUITE(TestCkTileGemmMultiD, KernelTypes);

#include "test_gemm_multi_d_batched_cases.inc"
