// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/host/reference/reference_gemm.hpp"
#include "ck_tile/host/reference/reference_permute.hpp"
#include "ck_tile/host/tensor_shuffle_utils.hpp"
#include "ck_tile/ops/elementwise/binary_elementwise_operation.hpp"
#include "ck_tile/ops/epilogue/cshuffle_epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"

namespace gemm_bias_relu {

using namespace ck_tile;
using Row       = tensor_layout::gemm::RowMajor;
using Col       = tensor_layout::gemm::ColumnMajor;
using RawShape  = TileGemmShape<sequence<128, 128, 64>, sequence<2, 2, 1>, sequence<32, 32, 16>>;
using RawTraits = TileGemmUniversalTraits<true, true, true, false, Row, Col, Row>;
using Pipeline  = GemmPipelineAgBgCrCompV3<
     UniversalGemmPipelineProblem<bf16_t, bf16_t, float, RawShape, RawTraits>>;
using PackedShape = TileGemmShape<sequence<64, 128, 64>, sequence<1, 4, 1>, sequence<16, 16, 32>>;
using PackedTraits =
    TileGemmUniversalTraits<false, false, false, true, Row, Col, Row, false, false, false, 1, true>;
using PackedPipeline = WeightPreshufflePipelineAGmemBGmemCRegV2<
    UniversalGemmPipelineProblem<bf16_t,
                                 bf16_t,
                                 float,
                                 PackedShape,
                                 PackedTraits,
                                 GemmPipelineScheduler::Default>>;

static_assert(RawTraits::TransposeC == PackedTraits::TransposeC);
using AddRelu = element_wise::Compose<element_wise::Add, element_wise::Relu, true>;
template <typename Shape>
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
                                        RawTraits::TransposeC>;
template <typename Shape, typename GemmPipeline>
using BiasReluKernel = GemmKernelMultiD<GemmSpatiallyLocalTilePartitioner<Shape, 8, 9>,
                                        GemmPipeline,
                                        CShuffleEpilogue<Problem<Shape>, CShuffleRowBroadcast>>;
using Kernel         = BiasReluKernel<RawShape, Pipeline>;
using PackedKernel   = BiasReluKernel<PackedShape, PackedPipeline>;

struct WeightLayout
{
    static constexpr int N_Warp_Tile = PackedShape::WarpTile::at(number<1>{});
    static constexpr int K_Warp_Tile = PackedShape::WarpTile::at(number<2>{});
};

// One N-element D with row stride zero supplies the bias for every row.
template <typename Gemm>
inline auto make_args(index_t m,
                      index_t n,
                      index_t k,
                      const void* x    = nullptr,
                      const void* w    = nullptr,
                      const void* bias = nullptr,
                      void* y          = nullptr)
{
    return Gemm::MakeKernelArgs({x, w, {bias}, y, 1, m, n, k, k, k, {0}, n});
}

// Check the same shape, stride and address limits before host packing and at launch.
template <typename Gemm>
inline bool is_supported(const typename Gemm::UniversalGemmKernel::KernelArgs& args)
{
    if(args.M <= 0 || args.N <= 0 || args.K <= 0)
        return false;
    if constexpr(std::is_same_v<Gemm, PackedKernel>)
    {
        if(args.M % PackedShape::kM || args.N % PackedShape::kN || args.K % PackedShape::kK ||
           !is_gfx95_supported())
            return false;
    }
    return Gemm::IsSupportedArgument(args);
}

// Raw W is column-major B[K,N]. PackedKernel consumes shuffle_b_v0<WeightLayout>(B).
template <typename Gemm = Kernel>
inline float run(const void* x,
                 const void* w,
                 const void* bias,
                 void* y,
                 index_t m,
                 index_t n,
                 index_t k,
                 const stream_config& stream = {})
{
    const auto args = make_args<Gemm>(m, n, k, x, w, bias, y);
    if(!is_supported<Gemm>(args))
        throw std::invalid_argument("Unsupported GEMM bias ReLU arguments for selected W layout");

    return launch_kernel(
        stream, make_kernel<1>(Gemm{}, Gemm::GridSize(m, n, 1), Gemm::BlockSize(), 0, args));
}

// Compare every bit of Y with a host FP32 GEMM of X and raw W (B[K,N]) followed by the same
// bias add, ReLU and rounding. Prints the first mismatch.
inline bool verify(const HostTensor<bf16_t>& x,
                   const HostTensor<bf16_t>& w,
                   const HostTensor<bf16_t>& bias,
                   const HostTensor<bf16_t>& y)
{
    const auto m = y.get_length(0), n = y.get_length(1);
    HostTensor<float> acc({m, n});
    reference_gemm<bf16_t, bf16_t, float>(x, w, acc);
    for(std::size_t i = 0; i < m; ++i)
        for(std::size_t j = 0; j < n; ++j)
        {
            const auto expected =
                float_to_bf16_rtn_raw(std::max(0.f, acc(i, j) + bf16_to_float(bias(j))));
            if(bit_cast<uint16_t>(y(i, j)) != expected)
            {
                std::cerr << "Y[" << i << "," << j << "] expected " << bf16_to_float_raw(expected)
                          << ", got " << bf16_to_float(y(i, j)) << '\n';
                return false;
            }
        }
    return true;
}

} // namespace gemm_bias_relu
