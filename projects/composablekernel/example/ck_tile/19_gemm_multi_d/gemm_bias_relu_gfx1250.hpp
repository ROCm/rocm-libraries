// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "gemm_bias_relu.hpp"
#include "ck_tile/ops/epilogue/tdm_multi_d_epilogue.hpp"

namespace gemm_bias_relu {

struct Gfx1250
{
};

template <>
struct BiasReluPolicy<Gfx1250>
{
    // The TDM epilogue requests a BF16 output. Keep the composed add and ReLU in FP32
    // and round only the final result, just as CShuffleRowBroadcast does.
    struct StoreAddRelu
    {
        CK_TILE_HOST_DEVICE void operator()(bf16_t& y, const float& acc, const bf16_t& bias) const
        {
            float result;
            AddRelu{}(result, acc, type_convert<float>(bias));
            y = type_convert<bf16_t>(result);
        }
    };

    using Shape = TileGemmShape<sequence<128, 128, 64>, sequence<2, 2, 1>, sequence<16, 16, 32>>;
    // TDM clips loads and stores to the real extents; do not pad the descriptors.
    using Traits = TileGemmUniversalTraits<false, false, false, true, Row, Col, Row>;
    // Fill the next K tile while the waves read the current one from the other LDS slot.
    using Pipeline = GemmPipelineAgBgCrCompTDMRunAhead<
        UniversalGemmPipelineProblem<bf16_t, bf16_t, float, Shape, Traits>,
        GemmPipelineAgBgCrCompTDMRunAheadPolicy<2, 1>>;
    // Bit 0 broadcasts D0 (the bias) down the rows of the accumulator tile.
    using Epilogue = TdmMultiDEpilogue<Problem<Shape, Traits, StoreAddRelu, true>, 1>;
    static constexpr bool SupportsPrepack = false;

    static bool IsSupportedDevice() { return get_device_name() == "gfx1250"; }
};

} // namespace gemm_bias_relu
