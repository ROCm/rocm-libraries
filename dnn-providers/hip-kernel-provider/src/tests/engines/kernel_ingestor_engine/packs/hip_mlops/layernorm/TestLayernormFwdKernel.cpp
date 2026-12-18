// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/kernel_ingestor_engine/packs/hip_mlops/layernorm/LayernormFwdKernel.hpp"
#include "engines/kernel_ingestor_engine/packs/hip_mlops/layernorm/LayernormUtilities.hpp"
#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

#include <algorithm>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::layernorm;

TEST(TestLayernormFwdParams, InitializesAllTensorsFromValidGraph)
{
    // Create a valid layernorm graph
    const auto builder = hipdnn_test_sdk::utilities::createValidLayernormFpropGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the layernorm node and attributes
    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_LayernormAttributes();
    ASSERT_NE(attrs, nullptr);

    // Expect that params construction doesn't throw
    EXPECT_NO_THROW(LayernormFwdParams(*attrs, graph.getTensorMap()));
}

TEST(TestLayernormFwdParams, HasCorrectTensorPointersForSingleNode)
{
    // Create a valid layernorm graph
    const auto builder = hipdnn_test_sdk::utilities::createValidLayernormFpropGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the layernorm node and attributes
    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_LayernormAttributes();
    ASSERT_NE(attrs, nullptr);

    const LayernormFwdParams params(*attrs, graph.getTensorMap());

    EXPECT_NE(params.x(), nullptr);
    EXPECT_NE(params.y(), nullptr);
    EXPECT_NE(params.scale(), nullptr);
    EXPECT_EQ(params.mean(), nullptr);
}

TEST(TestLayernormFwdParams, TensorPointersMatchExpectedUids)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidLayernormFpropGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_LayernormAttributes();
    ASSERT_NE(attrs, nullptr);

    const LayernormFwdParams params(*attrs, graph.getTensorMap());

    EXPECT_EQ(params.x()->uid(), attrs->x_tensor_uid());
    EXPECT_EQ(params.y()->uid(), attrs->y_tensor_uid());
    EXPECT_EQ(params.scale()->uid(), attrs->scale_tensor_uid());
}

TEST(TestLayernormFwdParams, IsMoveConstructible)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidLayernormFpropGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_LayernormAttributes();

    LayernormFwdParams params(attr, graph.getTensorMap());
    const LayernormFwdParams moved(std::move(params));

    EXPECT_NE(moved.x(), nullptr);
    EXPECT_NE(moved.y(), nullptr);
}

TEST(TestLayernormFwdParams, IsNotCopyConstructible)
{
    EXPECT_FALSE(std::is_copy_constructible_v<LayernormFwdParams>);
}

TEST(TestLayernormProblemDescription, ComputesExecutionGeometry)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidLayernormFpropGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    const auto& attr = *graph.getNode(0).attributes_as_LayernormAttributes();
    const LayernormFwdParams params(attr, graph.getTensorMap());

    const ProblemDescription problem(params.x(), params.scale(), params.mean(), Direction::FORWARD);

    EXPECT_EQ(problem.direction(), Direction::FORWARD);
    EXPECT_EQ(problem.normalizedDim(), 1);
    EXPECT_EQ(problem.outerSize(), 1);
    EXPECT_EQ(problem.innerSize(), 588);
    EXPECT_EQ(problem.stride(), 1);
}

namespace
{

std::pair<flatbuffers::FlatBufferBuilder, LayernormFwdParams>
    createParamsFromGraph(const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
                          const std::vector<int64_t>& dims = {1, 3, 224, 224},
                          hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
                          = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    auto builder
        = hipdnn_test_sdk::utilities::createValidLayernormFpropGraph(strides, dims, inputDataType);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_LayernormAttributes();

    LayernormFwdParams params(attr, graph.getTensorMap());
    return {std::move(builder), std::move(params)};
}

/// A forward graph over an NHWC x of NCHW-ordered @p dims that normalizes W alone, so the C rows
/// of one outer index are neighbours in memory: stride C, inner size W, N * H rows.
std::pair<flatbuffers::FlatBufferBuilder, LayernormFwdParams>
    createStridedParams(const std::vector<int64_t>& dims)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder builder;
    const std::vector<int64_t> strides{dims[1] * dims[2] * dims[3], 1, dims[3] * dims[1], dims[1]};
    const std::vector<int64_t> affineDims{1, 1, 1, dims[3]};
    const std::vector<int64_t> affineStrides{dims[3], 1, dims[3], 1};
    const std::vector<int64_t> statDims{dims[0], dims[1], dims[2], 1};
    const std::vector<int64_t> statStrides{dims[1] * dims[2], 1, dims[1], dims[1]};
    const std::vector<int64_t> scalarDims{1};

    std::vector<flatbuffers::Offset<data::TensorAttributes>> tensors;
    const auto add = [&](int64_t uid,
                         const std::vector<int64_t>& tensorDims,
                         const std::vector<int64_t>& tensorStrides) {
        tensors.push_back(data::CreateTensorAttributesDirect(
            builder, uid, nullptr, data::DataType::FLOAT, &tensorStrides, &tensorDims));
    };
    add(1, dims, strides);
    add(2, dims, strides);
    add(3, affineDims, affineStrides);
    add(4, affineDims, affineStrides);
    add(6, statDims, statStrides);
    add(7, statDims, statStrides);
    const data::Float32Value epsilon(1e-5f);
    tensors.push_back(data::CreateTensorAttributesDirect(builder,
                                                         5,
                                                         nullptr,
                                                         data::DataType::FLOAT,
                                                         &scalarDims,
                                                         &scalarDims,
                                                         false,
                                                         data::TensorValue::Float32Value,
                                                         builder.CreateStruct(epsilon).Union()));
    const auto attributes = data::CreateLayernormAttributes(builder, 1, 3, 4, 5, 2, 1, 6, 7);
    std::vector<flatbuffers::Offset<data::Node>> nodes;
    nodes.push_back(data::CreateNodeDirect(builder,
                                           "layernorm",
                                           data::DataType::FLOAT,
                                           data::NodeAttributes::LayernormAttributes,
                                           attributes.Union()));
    builder.Finish(data::CreateGraphDirect(builder,
                                           "test",
                                           data::DataType::FLOAT,
                                           data::DataType::HALF,
                                           data::DataType::BFLOAT16,
                                           &tensors,
                                           &nodes));

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    LayernormFwdParams params(*graph.getNode(0).attributes_as_LayernormAttributes(),
                              graph.getTensorMap());
    return {std::move(builder), std::move(params)};
}

/// The compile options buildLayernormFwdKernel() bakes for @p params on gfx942, with the
/// default configuration.
std::vector<std::string> defaultBuildOptions(const LayernormFwdParams& params)
{
    return buildLayernormFwdKernel(params, "gfx942", defaultLayernormFwdConfig(params)).options;
}

bool hasOption(const std::vector<std::string>& options, const std::string& option)
{
    return std::find(options.begin(), options.end(), option) != options.end();
}

} // namespace

TEST(TestLayernormFwdKernel, BuildLaunchesTheLayernormFwdEntryPoint)
{
    auto [fbb, params] = createParamsFromGraph();

    const auto build = buildLayernormFwdKernel(params, "gfx942", defaultLayernormFwdConfig(params));
    ASSERT_EQ(build.launches.size(), 1u);
    EXPECT_EQ(std::string(build.launches[0].entryPoint), "LayernormFwd");
    EXPECT_EQ(build.launches[0].blockSize, 1024u);
    EXPECT_EQ(build.launches[0].gridSize, 1u);

    const auto shapes = layernormFwdLaunchShapes(params, defaultLayernormFwdConfig(params));
    ASSERT_EQ(shapes.size(), 1u);
    EXPECT_EQ(std::string(shapes[0].kernelName), "LayernormFwd");
    EXPECT_EQ(shapes[0].blocks, 1);
    EXPECT_EQ(shapes[0].threadsPerBlock, 1024);
}

TEST(TestLayernormFwdKernel, BuildIncludesOffloadArchOption)
{
    auto [fbb, params] = createParamsFromGraph();

    EXPECT_TRUE(hasOption(defaultBuildOptions(params), "--offload-arch=gfx942"));
}

TEST(TestLayernormFwdKernelFp32, BuildSetsCorrectDefines)
{
    auto [fbb, params] = createParamsFromGraph();
    const auto options = defaultBuildOptions(params);

    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_INPUT_TYPE=float"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_OUTPUT_TYPE=float"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_SCALE_BIAS_TYPE=float"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_MEAN_INV_VARIANCE_TYPE=float"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_INNER_SIZE=150528"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_OUTER_SIZE=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_LOCAL_SIZE=1024"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_STRIDE=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_BLOCK_Y=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_VEC_SIZE=4"));
}

TEST(TestLayernormFwdKernelFp16, BuildSetsCorrectDefines)
{
    auto [fbb, params]
        = createParamsFromGraph({150528, 50176, 224, 1},
                                {1, 3, 224, 224},
                                hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);
    const auto options = defaultBuildOptions(params);

    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_INPUT_TYPE=half"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_OUTPUT_TYPE=half"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_SCALE_BIAS_TYPE=half"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_MEAN_INV_VARIANCE_TYPE=half"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_INNER_SIZE=150528"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_OUTER_SIZE=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_LOCAL_SIZE=1024"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_STRIDE=1"));
}

TEST(TestLayernormFwdKernelBfp16, BuildSetsCorrectDefines)
{
    auto [fbb, params]
        = createParamsFromGraph({150528, 50176, 224, 1},
                                {1, 3, 224, 224},
                                hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16);
    const auto options = defaultBuildOptions(params);

    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_INPUT_TYPE=__bf16"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_OUTPUT_TYPE=__bf16"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_SCALE_BIAS_TYPE=__bf16"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_MEAN_INV_VARIANCE_TYPE=__bf16"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_INNER_SIZE=150528"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_OUTER_SIZE=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_LOCAL_SIZE=1024"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_STRIDE=1"));
}

TEST(TestLayernormFwdKernel, BuildWithUnsupportedDimensionThrows)
{
    // 3D tensor is not supported
    auto [fbb, params] = createParamsFromGraph(
        {12, 4, 1}, {1, 3, 4}, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);

    EXPECT_THROW(buildLayernormFwdKernel(params, "gfx942", defaultLayernormFwdConfig(params)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestLayernormFwdKernel, BuildWithThreadCountAtLimitThrows)
{
    // 67108864 blocks of 64 threads reach 2^32 threads
    auto [fbb, params] = createParamsFromGraph({4, 1, 1, 1}, {67108864, 4, 1, 1});

    EXPECT_THROW(buildLayernormFwdKernel(params, "gfx942", defaultLayernormFwdConfig(params)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestLayernormFwdKernel, DefaultLocalSizeFollowsRowLength)
{
    // One thread per 4 elements of a power-of-two row, between 64 and 1024 threads.
    EXPECT_EQ(rowLocalSize(12), 64);
    EXPECT_EQ(rowLocalSize(768), 256);
    EXPECT_EQ(rowLocalSize(4096), 1024);
    EXPECT_EQ(rowLocalSize(1 << 20), 1024);

    auto [fbb, params] = createParamsFromGraph({12, 3, 1, 1}, {1, 4, 3, 1});
    EXPECT_EQ(defaultLayernormFwdConfig(params).localSize, rowLocalSize(12));
}

TEST(TestLayernormFwdKernel, VectorSizeNeedsContiguousEvenRows)
{
    EXPECT_EQ(rowVectorSize(768, 1, 4), 4);
    EXPECT_EQ(rowVectorSize(50, 1, 4), 2);
    EXPECT_EQ(rowVectorSize(49, 1, 4), 1);
    EXPECT_EQ(rowVectorSize(768, 32, 4), 1);
}

TEST(TestLayernormFwdKernel, VectorSizeFillsASixteenByteAccess)
{
    // 8 half-precision elements, or 4 single-precision ones, per access
    EXPECT_EQ(rowVectorSize(4096, 1, 2), 8);
    EXPECT_EQ(rowVectorSize(4096, 1, 4), 4);
    // The widest that divides the row
    EXPECT_EQ(rowVectorSize(12, 1, 2), 4);
    EXPECT_EQ(rowVectorSize(50, 1, 2), 2);
    EXPECT_EQ(rowVectorSize(49, 1, 2), 1);
    EXPECT_EQ(rowVectorSize(4096, 32, 2), 1);
}

TEST(TestLayernormFwdKernel, DefaultLocalSizeOfWideAccessesHasOneThreadPerAccess)
{
    // 4096 half-precision elements are 512 accesses of 8
    EXPECT_EQ(defaultFwdLocalSize(4096, 1, 2), 512);
    EXPECT_EQ(defaultFwdLocalSize(4096, 1, 4), 1024);
    EXPECT_EQ(defaultFwdLocalSize(1024, 1, 2), 128);
    EXPECT_EQ(defaultFwdLocalSize(1 << 20, 1, 2), 1024);
    // A row that only vectorizes by 2 keeps 4 elements per thread: 1026 rounds up to 2048, which
    // dividing by 4 (not vec alone, which would give 1024) distinguishes from the clamp
    EXPECT_EQ(defaultFwdLocalSize(1026, 1, 2), 512);
}

TEST(TestLayernormFwdKernelBfp16, WideRowsLoadSixteenBytesPerThread)
{
    auto [fbb, params] = createParamsFromGraph(
        {4096, 1, 1, 1}, {1, 4096, 1, 1}, hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16);
    const auto options = defaultBuildOptions(params);

    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_VEC_SIZE=8"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_LOCAL_SIZE=512"));
}

TEST(TestLayernormFwdKernelFp16, WideRowsLoadSixteenBytesPerThread)
{
    auto [fbb, params] = createParamsFromGraph(
        {4096, 1, 1, 1}, {1, 4096, 1, 1}, hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);
    const auto options = defaultBuildOptions(params);

    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_VEC_SIZE=8"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_LOCAL_SIZE=512"));
}

TEST(TestLayernormFwdKernel, StridedShortRowsShareOneBlockPerOuterIndex)
{
    // 12 elements with stride 32: a 4 x 32 block covers every row of one outer index, each
    // thread taking up to 4 elements of its row.
    const auto block = rowBlockShape(12, 32, 1024);
    EXPECT_EQ(block.x, 4);
    EXPECT_EQ(block.y, 32);

    const auto shapes = layernormFwdLaunchShapes(/*outerSize=*/10, 12, 32, 1024);
    ASSERT_EQ(shapes.size(), 1u);
    EXPECT_EQ(shapes[0].blocks, 10);
    EXPECT_EQ(shapes[0].threadsPerBlock, 4 * 32);
}

TEST(TestLayernormFwdKernel, LongOrWideStridedRowsKeepOneBlockPerRow)
{
    // Too long for a 2D block to cover with a few elements per thread.
    EXPECT_EQ(rowBlockShape(50176, 64, 1024).y, 1);
    // Stride larger than the workgroup.
    EXPECT_EQ(rowBlockShape(4, 2048, 1024).y, 1);
    EXPECT_EQ(rowBlockShape(4, 128, 64).y, 1);
    // Contiguous rows.
    EXPECT_EQ(rowBlockShape(12, 1, 64).y, 1);
    EXPECT_EQ(rowBlockShape(12, 1, 64).x, 64);
}

TEST(TestLayernormFwdKernel, DefaultLocalSizeTakesTheStrideIntoAccount)
{
    // A short strided row shares a 2D block, which needs the widest budget.
    EXPECT_EQ(defaultFwdLocalSize(12, 32, 4), 1024);
    EXPECT_EQ(defaultFwdLocalSize(128, 32, 4), 1024);
    // Too long for the 2D block, or a stride wider than the budget, or contiguous: the row.
    EXPECT_EQ(defaultFwdLocalSize(129, 32, 4), rowLocalSize(129));
    EXPECT_EQ(defaultFwdLocalSize(12, 2048, 4), rowLocalSize(12));
    EXPECT_EQ(defaultFwdLocalSize(12, 1, 4), rowLocalSize(12));
}

TEST(TestLayernormFwdKernel, StridedGraphDefaultsToTheTwoDimensionalBlock)
{
    // 12 elements per row, a stride of 32, 6 rows
    auto [fbb, params] = createStridedParams({2, 32, 3, 12});
    const ProblemDescription problem(params.x(), params.scale(), params.mean(), Direction::FORWARD);
    ASSERT_EQ(problem.stride(), 32);
    ASSERT_EQ(problem.innerSize(), 12);
    ASSERT_EQ(problem.outerSize(), 6);

    EXPECT_EQ(defaultLayernormFwdConfig(params).localSize, 1024);
    const auto build = buildLayernormFwdKernel(params, "gfx942", defaultLayernormFwdConfig(params));
    ASSERT_EQ(build.launches.size(), 1u);
    EXPECT_EQ(build.launches[0].blockSize, 4u);
    EXPECT_EQ(build.launches[0].blockSizeY, 32u);
    EXPECT_EQ(build.launches[0].gridSize, 6u);
    EXPECT_TRUE(hasOption(build.options, "-DHIP_PLUGIN_LAYERNORM_LOCAL_SIZE=4"));
    EXPECT_TRUE(hasOption(build.options, "-DHIP_PLUGIN_LAYERNORM_BLOCK_Y=32"));
    EXPECT_TRUE(hasOption(build.options, "-DHIP_PLUGIN_LAYERNORM_VEC_SIZE=1"));

    // Pinning a workgroup that cannot hold the rows of one outer index keeps them apart: one
    // block per row.
    const auto pinned = buildLayernormFwdKernel(params, "gfx942", {64});
    ASSERT_EQ(pinned.launches.size(), 1u);
    EXPECT_EQ(pinned.launches[0].blockSize, 64u);
    EXPECT_EQ(pinned.launches[0].blockSizeY, 1u);
    EXPECT_EQ(pinned.launches[0].gridSize, 192u);
    EXPECT_TRUE(hasOption(pinned.options, "-DHIP_PLUGIN_LAYERNORM_BLOCK_Y=1"));
}

TEST(TestLayernormFwdKernel, VectorSizeFollowsTheInnerSizeOfAContiguousRow)
{
    // Inner sizes 8, 6 and 7 of a contiguous row: 4, 2 and 1 elements per access.
    for(const auto& [inner, vec] : {std::pair<int64_t, int64_t>{8, 4}, {6, 2}, {7, 1}})
    {
        SCOPED_TRACE(inner);
        auto [fbb, params] = createParamsFromGraph({inner, 1, 1, 1}, {1, inner, 1, 1});
        const auto options = defaultBuildOptions(params);
        EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_VEC_SIZE=" + std::to_string(vec)));
        EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYERNORM_BLOCK_Y=1"));
    }
}

TEST(TestLayernormFwdKernel, RowBlockShapeStaysWithinTheBudget)
{
    // Whatever the shape, the block fits the budget, and a 2D block is one row per stride
    // position with a power-of-two row width.
    for(const int64_t localSize : {64, 128, 256, 512, 1024})
    {
        for(int64_t stride = 1; stride <= localSize + 1; ++stride)
        {
            for(const int64_t inner : {1, 2, 3, 4, 7, 16, 31, 32, 33, 64, 128, 129, 1024})
            {
                SCOPED_TRACE(testing::Message() << "local " << localSize << " stride " << stride
                                                << " inner " << inner);
                const auto block = rowBlockShape(inner, stride, localSize);
                EXPECT_LE(block.x * block.y, localSize);
                EXPECT_GE(block.x, 1);
                if(block.y > 1)
                {
                    EXPECT_EQ(block.y, stride);
                    EXPECT_EQ(block.x & (block.x - 1), 0);
                }
                else
                {
                    EXPECT_EQ(block.x, localSize);
                }
            }
        }
    }
}

TEST(TestLayernormFwdKernel, RowBlockShapeBoundaries)
{
    // The stride just fits the budget, and just exceeds it.
    EXPECT_EQ(rowBlockShape(4, 1024, 1024).y, 1024);
    EXPECT_EQ(rowBlockShape(4, 1024, 1024).x, 1);
    EXPECT_EQ(rowBlockShape(4, 1025, 1024).y, 1);
    // A row of 4 elements per thread fits the 2D block, one more does not. At stride 32 the row
    // takes at most 32 threads: 128 elements.
    EXPECT_EQ(rowBlockShape(128, 32, 1024).y, 32);
    EXPECT_EQ(rowBlockShape(129, 32, 1024).y, 1);
    // Each thread covers up to 4 elements of its row: the row length rounded up to a power of
    // two, over 4, and at least one thread.
    EXPECT_EQ(rowBlockShape(128, 32, 1024).x, 32);
    EXPECT_EQ(rowBlockShape(12, 32, 1024).x, 4);
    EXPECT_EQ(rowBlockShape(6, 32, 1024).x, 2);
    EXPECT_EQ(rowBlockShape(1, 32, 1024).x, 1);
}
