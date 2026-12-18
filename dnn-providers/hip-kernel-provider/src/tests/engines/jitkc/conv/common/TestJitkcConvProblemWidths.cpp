// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlanTestSpec.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvProblemWidths.cpp
 * @brief The parameter-width checks every jitkc convolution engine shares: sizesFitInt32 (one
 *        mutation per size field), offsetsFitInt32 (per tensor), and the spec gate I32_SIZES.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using jitkc_conv::ConvProblem;

constexpr int64_t I32_MAX = std::numeric_limits<int32_t>::max();

/// A small 2-D problem padded to 3-D, NCHW-packed.
ConvProblem smallProblem()
{
    ConvProblem p;
    p.n = 2;
    p.c = 4;
    p.k = 6;
    p.groups = 1;
    p.in = {1, 7, 6};
    p.out = {1, 5, 5};
    p.filter = {1, 3, 2};
    p.prePadding = {0, 0, 0};
    p.postPadding = {0, 0, 0};
    p.stride = {1, 1, 1};
    p.dilation = {1, 1, 1};
    p.xStrides = {168, 42, 0, 6, 1};
    p.wStrides = {24, 6, 0, 2, 1};
    p.yStrides = {150, 25, 0, 5, 1};
    return p;
}

TEST(TestJitkcConvProblemWidths, ASmallProblemFits)
{
    EXPECT_TRUE(jitkc_conv::sizesFitInt32(smallProblem()));
    EXPECT_TRUE(jitkc_conv::offsetsFitInt32(smallProblem()));
}

TEST(TestJitkcConvProblemWidths, EachSizeFieldPastI32IsRefusedAndAtI32Accepted)
{
    const std::vector<std::function<int64_t&(ConvProblem&)>> fields{
        [](ConvProblem& p) -> int64_t& { return p.n; },
        [](ConvProblem& p) -> int64_t& { return p.c; },
        [](ConvProblem& p) -> int64_t& { return p.k; },
        [](ConvProblem& p) -> int64_t& { return p.groups; },
        [](ConvProblem& p) -> int64_t& { return p.in[1]; },
        [](ConvProblem& p) -> int64_t& { return p.out[2]; },
        [](ConvProblem& p) -> int64_t& { return p.filter[0]; },
        [](ConvProblem& p) -> int64_t& { return p.prePadding[1]; },
        [](ConvProblem& p) -> int64_t& { return p.postPadding[2]; },
        [](ConvProblem& p) -> int64_t& { return p.stride[1]; },
        [](ConvProblem& p) -> int64_t& { return p.dilation[2]; },
    };
    for(size_t i = 0; i < fields.size(); ++i)
    {
        auto atMax = smallProblem();
        fields[i](atMax) = I32_MAX;
        EXPECT_TRUE(jitkc_conv::sizesFitInt32(atMax)) << "field " << i;
        auto past = smallProblem();
        fields[i](past) = I32_MAX + 1;
        EXPECT_FALSE(jitkc_conv::sizesFitInt32(past)) << "field " << i;
    }
}

TEST(TestJitkcConvProblemWidths, EachTensorsLargestOffsetPastI32IsRefused)
{
    // x's batch stride, w's filter-row stride, y's channel stride: each alone past 2^31 elements.
    auto x = smallProblem();
    x.xStrides[0] = I32_MAX; // (n - 1) * stride = I32_MAX, plus the rest of the image
    EXPECT_FALSE(jitkc_conv::offsetsFitInt32(x));
    auto w = smallProblem();
    w.wStrides[3] = I32_MAX / 2 + 1; // (R - 1) * stride, R = 3
    EXPECT_FALSE(jitkc_conv::offsetsFitInt32(w));
    auto y = smallProblem();
    y.yStrides[1] = I32_MAX / 5 + 1; // (K - 1) * stride, K = 6
    EXPECT_FALSE(jitkc_conv::offsetsFitInt32(y));
    // Exactly at the limit: x's largest offset is I32_MAX.
    auto edge = smallProblem();
    edge.xStrides = {I32_MAX - (3 * 42 + 6 * 6 + 5), 42, 0, 6, 1};
    EXPECT_TRUE(jitkc_conv::offsetsFitInt32(edge));
}

TEST(TestJitkcConvProblemWidths, AnEngineWithI32SizesDeclinesABatchPastI32)
{
    ConvShape shape;
    shape.n = I32_MAX + 1;
    shape.c = 1;
    shape.k = 1;
    shape.input = {1, 1};
    shape.filter = {1, 1};
    const GraphFixture fixture(buildGraph(specFor(shape, jitkc_conv::ConvDirection::FORWARD)));
    // TwiceForward states no I32_SIZES: the default holds.
    EXPECT_FALSE(jitkc_conv::graphMatches<jitkc_conv_plan_test::TwiceForward>(fixture.context())
                     .has_value());
    shape.n = I32_MAX;
    const GraphFixture atMax(buildGraph(specFor(shape, jitkc_conv::ConvDirection::FORWARD)));
    EXPECT_TRUE(
        jitkc_conv::graphMatches<jitkc_conv_plan_test::TwiceForward>(atMax.context()).has_value());
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
