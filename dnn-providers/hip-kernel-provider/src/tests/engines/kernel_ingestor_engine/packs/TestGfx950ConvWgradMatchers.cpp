// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_wrw_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGfx950ConvWgradMatchers.cpp
 * @brief hipkernel:Gfx950ConvWgradAot's graph matcher, reached through the registry by the
 *        name its descriptors carry: the problem it binds, and the host gates on the graph
 *        that feed device bounds (dY's dims against the problem, packed NHWC strides on
 *        every tensor, one storage dtype) refusing everything outside its contract.
 *        Host-only.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

constexpr PackSymbols GFX950_CONV_WGRAD_AOT{"hipkernel:Gfx950ConvWgradAot",
                                            "hipkernel.gfx950_conv_wgrad_aot.graph_match",
                                            "",
                                            "hipkernel.gfx950_conv_wgrad_aot.kernel_match",
                                            "hipkernel.gfx950_conv_wgrad_aot.score",
                                            "hipkernel.gfx950_conv_wgrad_aot.dispatch",
                                            "gfx950_conv_wgrad.dy.uid",
                                            "gfx950_conv_wgrad.x.uid",
                                            "gfx950_conv_wgrad.dw.uid"};
constexpr std::string_view PROBLEM_TOKEN = "_gfx950_conv_wgrad.problem";

struct TensorSpec
{
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    data_objects::DataType dtype = data_objects::DataType::HALF;
    bool isVirtual = false;
};

/// dims [N, C, H, W] with packed NHWC strides.
TensorSpec nhwc(int64_t n, int64_t c, int64_t h, int64_t w)
{
    return TensorSpec{{n, c, h, w}, {h * w * c, 1, w * c, c}};
}

/// A wgrad graph: dY (uid 1) [2, 32, 14, 14], X (uid 2) [2, 32, 14, 14] and dW (uid 3)
/// [32, 32, 3, 3], all packed NHWC; 3x3, stride 1, padding 1.
struct GraphSpec
{
    std::array<TensorSpec, 3> tensors{nhwc(2, 32, 14, 14), nhwc(2, 32, 14, 14), nhwc(32, 32, 3, 3)};
    std::vector<int64_t> stride{1, 1};
    std::vector<int64_t> dilation{1, 1};
    std::vector<int64_t> prePadding{1, 1};
    std::vector<int64_t> postPadding{1, 1};
};

flatbuffers::FlatBufferBuilder buildGraph(const GraphSpec& spec)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    for(size_t i = 0; i < spec.tensors.size(); ++i)
    {
        const auto& tensor = spec.tensors[i];
        const auto dims = builder.CreateVector(tensor.dims);
        const auto strides = builder.CreateVector(tensor.strides);
        data_objects::TensorAttributesBuilder tensorBuilder(builder);
        tensorBuilder.add_uid(static_cast<int64_t>(i + 1));
        tensorBuilder.add_data_type(tensor.dtype);
        tensorBuilder.add_dims(dims);
        tensorBuilder.add_strides(strides);
        tensorBuilder.add_virtual_(tensor.isVirtual);
        tensorBuilder.add_alignment(16);
        tensors.push_back(tensorBuilder.Finish());
    }
    const auto attributes = data_objects::CreateConvolutionWrwAttributesDirect(
                                builder,
                                /*x_tensor_uid=*/2,
                                /*dy_tensor_uid=*/1,
                                /*dw_tensor_uid=*/3,
                                &spec.prePadding,
                                &spec.postPadding,
                                &spec.stride,
                                &spec.dilation,
                                data_objects::ConvMode::CROSS_CORRELATION)
                                .Union();
    const std::vector<flatbuffers::Offset<data_objects::Node>> nodes{
        data_objects::CreateNodeDirect(builder,
                                       "gfx950_conv_wgrad_test",
                                       data_objects::DataType::FLOAT,
                                       data_objects::NodeAttributes::ConvolutionWrwAttributes,
                                       attributes)};
    const auto tensorVector = builder.CreateVector(tensors);
    const auto nodeVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graphBuilder(builder);
    graphBuilder.add_tensors(tensorVector);
    graphBuilder.add_nodes(nodeVector);
    builder.Finish(graphBuilder.Finish());
    return builder;
}

TEST(TestGfx950ConvWgradGraphMatcher, BindsTheBackwardWeightTensorsAndTheProblem)
{
    for(const auto dtype : {data_objects::DataType::HALF, data_objects::DataType::BFLOAT16})
    {
        GraphSpec spec;
        for(auto& tensor : spec.tensors)
        {
            tensor.dtype = dtype;
        }
        const GraphFixture fixture(buildGraph(spec), gfx950Properties());
        const auto bound = matchesGraph(GFX950_CONV_WGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        EXPECT_EQ(tryGetBoundInt(*bound, GFX950_CONV_WGRAD_AOT.inputAToken), 1);
        EXPECT_EQ(tryGetBoundInt(*bound, GFX950_CONV_WGRAD_AOT.inputBToken), 2);
        EXPECT_EQ(tryGetBoundInt(*bound, GFX950_CONV_WGRAD_AOT.outputToken), 3);
        const auto problem = bound->find(std::string(PROBLEM_TOKEN));
        ASSERT_NE(problem, bound->end());
        const auto* values = std::get_if<std::vector<int64_t>>(&problem->second);
        ASSERT_NE(values, nullptr);
        // dY, X, dW, then N, Hi, Wi, C, K, Y, X, sH, sW, pH, pW, dH, dW, groups, dtype.
        EXPECT_EQ(*values,
                  (std::vector<int64_t>{1,
                                        2,
                                        3,
                                        2,
                                        14,
                                        14,
                                        32,
                                        32,
                                        3,
                                        3,
                                        1,
                                        1,
                                        1,
                                        1,
                                        1,
                                        1,
                                        1,
                                        static_cast<int64_t>(dtype)}));
    }
}

struct RefusalCase
{
    const char* name;
    std::function<void(GraphSpec&)> change;
};

TEST(TestGfx950ConvWgradGraphMatcher, RefusesTensorsThatDisagreeWithTheProblem)
{
    const std::vector<RefusalCase> cases{
        // One storage dtype across dY, X and dW.
        {"bf16 dW", [](auto& s) { s.tensors[2].dtype = data_objects::DataType::BFLOAT16; }},
        {"bf16 X", [](auto& s) { s.tensors[1].dtype = data_objects::DataType::BFLOAT16; }},
        {"float tensors",
         [](auto& s) {
             for(auto& tensor : s.tensors)
             {
                 tensor.dtype = data_objects::DataType::FLOAT;
             }
         }},
        // Packed NHWC strides on every tensor.
        {"NCHW dY", [](auto& s) { s.tensors[0].strides = {6272, 196, 14, 1}; }},
        {"NCHW X", [](auto& s) { s.tensors[1].strides = {6272, 196, 14, 1}; }},
        {"NCHW dW", [](auto& s) { s.tensors[2].strides = {288, 9, 3, 1}; }},
        {"padded X row", [](auto& s) { s.tensors[1].strides = {7168, 1, 512, 32}; }},
        {"padded dY row", [](auto& s) { s.tensors[0].strides = {7168, 1, 512, 32}; }},
        // dY's dims against the problem X and dW state.
        {"dY batch mismatch", [](auto& s) { s.tensors[0] = nhwc(3, 32, 14, 14); }},
        {"dY channels mismatch", [](auto& s) { s.tensors[0] = nhwc(2, 16, 14, 14); }},
        {"dY height mismatch", [](auto& s) { s.tensors[0] = nhwc(2, 32, 13, 14); }},
        {"dY width mismatch", [](auto& s) { s.tensors[0] = nhwc(2, 32, 14, 15); }},
        {"dW channels do not divide X channels",
         [](auto& s) { s.tensors[2] = nhwc(32, 12, 3, 3); }},
        {"virtual dW", [](auto& s) { s.tensors[2].isVirtual = true; }},
        // Pre- and post-padding must agree per axis (the kernels take one padding each).
        {"post padding wider on H", [](auto& s) { s.postPadding = {2, 1}; }},
        {"post padding narrower on W", [](auto& s) { s.postPadding = {1, 0}; }},
        {"pre padding wider on W", [](auto& s) { s.prePadding = {1, 2}; }},
        // Two spatial axes only.
        {"3-D stride", [](auto& s) { s.stride = {1, 1, 1}; }},
        {"1-D dilation", [](auto& s) { s.dilation = {1}; }},
    };
    {
        const GraphFixture accepted(buildGraph(GraphSpec{}), gfx950Properties());
        ASSERT_TRUE(matchesGraph(GFX950_CONV_WGRAD_AOT, accepted.context()));
    }
    for(const auto& [name, change] : cases)
    {
        SCOPED_TRACE(name);
        GraphSpec spec;
        change(spec);
        const GraphFixture fixture(buildGraph(spec), gfx950Properties());
        EXPECT_FALSE(matchesGraph(GFX950_CONV_WGRAD_AOT, fixture.context()));
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
