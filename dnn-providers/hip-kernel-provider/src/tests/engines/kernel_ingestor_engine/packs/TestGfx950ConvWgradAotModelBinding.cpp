// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_wrw_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

#include "tests/engines/kernel_ingestor_engine/packs/ConvAotModelBindingTestSupport.hpp"

/**
 * @file TestGfx950ConvWgradAotModelBinding.cpp
 * @brief Census of the trained kernel ranker hipkernel:Gfx950ConvWgradAot binds in its UED
 *        (under the gfx950 key): it must survive the loader's pre-flight, and it must score
 *        every kernel the packed catalog ships -- a categorical value the model has no code
 *        for (a direct_variant it was not trained on) fails here rather than degrading the
 *        engine's ranking to priority order at run time -- on a dense and a depthwise 3x3
 *        backward-weight convolution of each dtype. The checks, and why they fail the build,
 *        are ConvAotModelBindingTestSupport.hpp's.
 *
 * Hand-written, not generated: it belongs to the census binary beside
 * TestGfx950ConvWgradAotPacks, and is registered with its own hkp_register_census_tests()
 * call in src/tests/CMakeLists.txt.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot_model_binding_test;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

constexpr CensusEngine GFX950_CONV_WGRAD_AOT{
    "hipkernel:Gfx950ConvWgradAot", "gfx950", 64, "gfx950"};

/// dims [N, C, H, W] stored packed NHWC.
std::array<std::vector<int64_t>, 2> nhwc(int64_t n, int64_t c, int64_t h, int64_t w)
{
    return {std::vector<int64_t>{n, c, h, w}, std::vector<int64_t>{h * w * c, 1, w * c, c}};
}

/// A 3x3, stride 1, padding 1 wgrad graph: dY (uid 1) and X (uid 2) [n, c, h, w], dW (uid 3)
/// [c, c / groups, 3, 3], all packed NHWC in @p dtype.
flatbuffers::FlatBufferBuilder
    wgradGraph(int64_t n, int64_t c, int64_t hw, int64_t groups, data_objects::DataType dtype)
{
    flatbuffers::FlatBufferBuilder builder;
    const std::array<std::array<std::vector<int64_t>, 2>, 3> layouts{
        nhwc(n, c, hw, hw), nhwc(n, c, hw, hw), nhwc(c, c / groups, 3, 3)};
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    for(size_t i = 0; i < layouts.size(); ++i)
    {
        const auto dims = builder.CreateVector(layouts[i][0]);
        const auto strides = builder.CreateVector(layouts[i][1]);
        data_objects::TensorAttributesBuilder tensor(builder);
        tensor.add_uid(static_cast<int64_t>(i + 1));
        tensor.add_data_type(dtype);
        tensor.add_dims(dims);
        tensor.add_strides(strides);
        tensor.add_virtual_(false);
        tensor.add_alignment(16);
        tensors.push_back(tensor.Finish());
    }
    const std::vector<int64_t> one{1, 1};
    const auto attributes = data_objects::CreateConvolutionWrwAttributesDirect(
                                builder,
                                /*x_tensor_uid=*/2,
                                /*dy_tensor_uid=*/1,
                                /*dw_tensor_uid=*/3,
                                &one,
                                &one,
                                &one,
                                &one,
                                data_objects::ConvMode::CROSS_CORRELATION)
                                .Union();
    const std::vector<flatbuffers::Offset<data_objects::Node>> nodes{
        data_objects::CreateNodeDirect(builder,
                                       "gfx950_conv_wgrad_model_binding",
                                       data_objects::DataType::FLOAT,
                                       data_objects::NodeAttributes::ConvolutionWrwAttributes,
                                       attributes)};
    const auto tensorVector = builder.CreateVector(tensors);
    const auto nodeVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graph(builder);
    graph.add_tensors(tensorVector);
    graph.add_nodes(nodeVector);
    builder.Finish(graph.Finish());
    return builder;
}

/// A dense and a depthwise 3x3 backward-weight convolution in @p dtype. Every shipped
/// kernel is scored on both, whether the graph admits it or not.
std::vector<ScoredGraph> scoredGraphs(data_objects::DataType dtype)
{
    std::vector<ScoredGraph> graphs;
    graphs.push_back({"dense 3x3 (64 -> 64 channels)", wgradGraph(2, 64, 28, 1, dtype)});
    graphs.push_back({"depthwise 3x3 (64 groups)", wgradGraph(2, 64, 28, 64, dtype)});
    return graphs;
}

TEST(TestGfx950ConvWgradAotModelBinding, TheBoundL2KernelRankerLoads)
{
    expectBoundRankerLoads(GFX950_CONV_WGRAD_AOT);
}

TEST(TestGfx950ConvWgradAotModelBinding, TheBoundL2KernelRankerScoresEveryShippedKernel)
{
    expectBoundRankerScoresEveryShippedKernel(GFX950_CONV_WGRAD_AOT, "conv wgrad", scoredGraphs);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
