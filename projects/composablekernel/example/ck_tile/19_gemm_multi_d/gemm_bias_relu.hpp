// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/host/reference/reference_permute.hpp"
#include "ck_tile/host/tensor_shuffle_utils.hpp"
#include "ck_tile/ops/elementwise/binary_elementwise_operation.hpp"
#include "ck_tile/ops/epilogue/cshuffle_epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"

namespace gemm_bias_relu {

using namespace ck_tile;
using Row         = tensor_layout::gemm::RowMajor;
using Col         = tensor_layout::gemm::ColumnMajor;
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

using AddRelu = element_wise::Compose<element_wise::Add, element_wise::Relu, true>;
template <typename Shape, typename Traits, typename Op = AddRelu, bool DoubleBuffer = false>
using Problem = CShuffleEpilogueProblem<bf16_t,
                                        bf16_t,
                                        tuple<bf16_t>,
                                        float,
                                        bf16_t,
                                        tuple<Row>,
                                        Row,
                                        Op,
                                        Shape::kM,
                                        Shape::kN,
                                        Shape::BlockWarps::at(number<0>{}),
                                        Shape::BlockWarps::at(number<1>{}),
                                        Shape::WarpTile::at(number<0>{}),
                                        Shape::WarpTile::at(number<1>{}),
                                        Shape::WarpTile::at(number<2>{}),
                                        Traits::TransposeC,
                                        1,
                                        false,
                                        1,
                                        1,
                                        DoubleBuffer>;

template <typename Arch>
struct BiasReluPolicy;

struct Gfx9
{
};

template <>
struct BiasReluPolicy<Gfx9>
{
    using Shape    = TileGemmShape<sequence<128, 128, 64>, sequence<2, 2, 1>, sequence<32, 32, 16>>;
    using Traits   = TileGemmUniversalTraits<true, true, true, false, Row, Col, Row>;
    using Pipeline = GemmPipelineAgBgCrCompV3<
        UniversalGemmPipelineProblem<bf16_t, bf16_t, float, Shape, Traits>>;
    using Epilogue = CShuffleEpilogue<Problem<Shape, Traits>, CShuffleRowBroadcast>;
    static constexpr bool SupportsPrepack = true;

    static bool IsSupportedDevice()
    {
        const auto name = get_device_name();
        return name == "gfx942" || name == "gfx950";
    }
};

template <typename Arch>
using BiasReluKernel =
    GemmKernelMultiD<GemmSpatiallyLocalTilePartitioner<typename BiasReluPolicy<Arch>::Shape, 8, 9>,
                     typename BiasReluPolicy<Arch>::Pipeline,
                     typename BiasReluPolicy<Arch>::Epilogue>;

using Kernel = BiasReluKernel<Gfx9>;
using PackedKernel =
    GemmKernelMultiD<GemmSpatiallyLocalTilePartitioner<PackedShape, 8, 9>,
                     PackedPipeline,
                     CShuffleEpilogue<Problem<PackedShape, PackedTraits>, CShuffleRowBroadcast>>;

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
    // TDM clips partial tiles in hardware. Keep the example's vector and buffer limits
    // even when the underlying TDM store can address larger output tensors.
    if constexpr(Gemm::kIsTdmPipeline)
    {
        if(args.N % 8 || args.K % 8 || static_cast<std::size_t>(args.M) * args.N >= (1u << 30))
            return false;
    }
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

} // namespace gemm_bias_relu
