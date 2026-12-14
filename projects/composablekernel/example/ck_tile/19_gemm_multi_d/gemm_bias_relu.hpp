// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/elementwise/binary_elementwise_operation.hpp"
#include "ck_tile/ops/epilogue/cshuffle_epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"

namespace gemm_bias_relu {

using namespace ck_tile;
using Row         = tensor_layout::gemm::RowMajor;
using Col         = tensor_layout::gemm::ColumnMajor;
using Shape       = TileGemmShape<sequence<128, 128, 64>, sequence<2, 2, 1>, sequence<32, 32, 16>>;
using Partitioner = GemmSpatiallyLocalTilePartitioner<Shape, 8, 9>;
using Traits      = TileGemmUniversalTraits<true, true, true, false, Row, Col, Row>;
using Pipeline =
    GemmPipelineAgBgCrCompV3<UniversalGemmPipelineProblem<bf16_t, bf16_t, float, Shape, Traits>>;
using AddRelu = element_wise::Compose<element_wise::Add, element_wise::Relu, true>;
using Problem = CShuffleEpilogueProblem<bf16_t,
                                        bf16_t,
                                        tuple<bf16_t>,
                                        float,
                                        bf16_t,
                                        tuple<Row>,
                                        Row,
                                        AddRelu,
                                        Shape::kM,
                                        Shape::kN,
                                        Shape::BlockWarps::at(number<0>{}),
                                        Shape::BlockWarps::at(number<1>{}),
                                        Shape::WarpTile::at(number<0>{}),
                                        Shape::WarpTile::at(number<1>{}),
                                        Shape::WarpTile::at(number<2>{}),
                                        Traits::TransposeC>;
using Kernel =
    GemmKernelMultiD<Partitioner, Pipeline, CShuffleEpilogue<Problem, CShuffleRowBroadcast>>;

// X[M,K] and W[N,K] are both contiguous: view W as column-major B[K,N].
// One N-element D with row stride zero supplies the bias for every row.
inline float run(const void* x,
                 const void* w,
                 const void* bias,
                 void* y,
                 index_t m,
                 index_t n,
                 index_t k,
                 const stream_config& stream = {})
{
    const auto args = Kernel::MakeKernelArgs({x, w, {bias}, y, 1, m, n, k, k, k, {0}, n});
    if(m <= 0 || n <= 0 || k <= 0 || !Kernel::IsSupportedArgument(args))
        throw std::invalid_argument("Unsupported GEMM shape: N and K must be multiples of 8");

    return launch_kernel(
        stream, make_kernel<1>(Kernel{}, Kernel::GridSize(m, n, 1), Kernel::BlockSize(), 0, args));
}

} // namespace gemm_bias_relu
