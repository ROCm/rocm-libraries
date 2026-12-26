// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_fwd_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Container.hpp"
#include "engines/kernel_ingestor_engine/packs/hip_mlops/resample/ResampleBwdKernel.hpp"
#include "engines/kernel_ingestor_engine/packs/hip_mlops/resample/ResampleFwdKernel.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/hip_mlops/HipMlopsTestSupport.hpp"

/**
 * @file TestHipMlopsResamplePack.cpp
 * @brief The HIP MLOps Resample engines on the kernel ingestor (ALMIOPEN-3075):
 *        hipkernel:ResampleFwd and hipkernel:ResampleBwd are each offered under their own
 *        name and id, each accepts what its family's applicability checks accept (up to the
 *        launch thread limit) and declines override shapes, and they compute forward and
 *        backward resampling as CPU references do.
 *
 *        Each ships a kernel per block size (ALMIOPEN-3066), addressed by the knob
 *        `block_size`: the default (ResampleConfig{}) ranks first, a wider one whose grid
 *        reaches the thread limit is not admitted, and each, pinned through the knob, computes
 *        as the reference does.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::hip_mlops;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

constexpr int64_t SOURCE_UID = 1; // x (forward) or dy (backward)
constexpr int64_t RESULT_UID = 2; // y (forward) or dx (backward)
constexpr int64_t INDEX_UID = 3;

// NCHW [2, 3, 6, 7], 3x3 window, stride 2, padding 1 on each side: output [2, 3, 3, 4].
constexpr int64_t N = 2;
constexpr int64_t C = 3;
constexpr int64_t IN_H = 6;
constexpr int64_t IN_W = 7;
constexpr int64_t OUT_H = 3;
constexpr int64_t OUT_W = 4;
constexpr int64_t WINDOW = 3;
constexpr int64_t STRIDE = 2;
constexpr int64_t PAD = 1;

const std::vector<int64_t> INPUT_DIMS = {N, C, IN_H, IN_W};
const std::vector<int64_t> OUTPUT_DIMS = {N, C, OUT_H, OUT_W};

struct ResampleGraph
{
    bool backward = false;
    data_objects::ResampleMode mode = data_objects::ResampleMode::MAXPOOL;
    data_objects::PaddingMode padding = data_objects::PaddingMode::NEG_INF_PAD;
    bool withIndex = false;
    bool overrideShape = false;
    bool sourceVirtual = false;
    data_objects::DataType computeType = data_objects::DataType::FLOAT;
    bool twoNodes = false;
    data_objects::DataType indexType = data_objects::DataType::INT32;
    // The forward's x and y (the backward's dx and dy), and the window over them.
    std::vector<int64_t> inputDims = INPUT_DIMS;
    std::vector<int64_t> outputDims = OUTPUT_DIMS;
    int64_t window = WINDOW;
    int64_t stride = STRIDE;
    int64_t pad = PAD;
};

flatbuffers::FlatBufferBuilder buildResampleGraph(const ResampleGraph& spec)
{
    flatbuffers::FlatBufferBuilder builder;
    // Forward reads the input shape and writes the output shape; backward the reverse.
    const auto& sourceDims = spec.backward ? spec.outputDims : spec.inputDims;
    const auto& resultDims = spec.backward ? spec.inputDims : spec.outputDims;
    const auto sourceStrides = packedStrides(sourceDims);
    const auto resultStrides = packedStrides(resultDims);
    const auto indexStrides = packedStrides(spec.outputDims);

    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    tensors.push_back(data_objects::CreateTensorAttributesDirect(builder,
                                                                 SOURCE_UID,
                                                                 nullptr,
                                                                 data_objects::DataType::FLOAT,
                                                                 &sourceStrides,
                                                                 &sourceDims,
                                                                 spec.sourceVirtual));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(builder,
                                                                 RESULT_UID,
                                                                 nullptr,
                                                                 data_objects::DataType::FLOAT,
                                                                 &resultStrides,
                                                                 &resultDims,
                                                                 false));
    if(spec.withIndex)
    {
        tensors.push_back(data_objects::CreateTensorAttributesDirect(
            builder, INDEX_UID, nullptr, spec.indexType, &indexStrides, &spec.outputDims, false));
    }

    const std::vector<int64_t> pads = {spec.pad, spec.pad};
    const std::vector<int64_t> strides = {spec.stride, spec.stride};
    const std::vector<int64_t> window = {spec.window, spec.window};
    const flatbuffers::Optional<int64_t> index
        = spec.withIndex ? flatbuffers::Optional<int64_t>(INDEX_UID) : flatbuffers::nullopt;

    flatbuffers::Offset<void> attributes;
    data_objects::NodeAttributes type{};
    if(spec.backward)
    {
        attributes = data_objects::CreateResampleBwdAttributesDirect(builder,
                                                                     SOURCE_UID,
                                                                     RESULT_UID,
                                                                     index,
                                                                     &pads,
                                                                     &pads,
                                                                     &strides,
                                                                     &window,
                                                                     spec.mode,
                                                                     spec.padding)
                         .Union();
        type = data_objects::NodeAttributes::ResampleBwdAttributes;
    }
    else
    {
        attributes = data_objects::CreateResampleFwdAttributesDirect(
                         builder,
                         SOURCE_UID,
                         RESULT_UID,
                         index,
                         &pads,
                         &pads,
                         &strides,
                         &window,
                         spec.mode,
                         spec.padding,
                         spec.withIndex ? flatbuffers::Optional<bool>(true) : flatbuffers::nullopt)
                         .Union();
        type = data_objects::NodeAttributes::ResampleFwdAttributes;
    }

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    nodes.push_back(
        data_objects::CreateNodeDirect(builder, "resample", spec.computeType, type, attributes));
    if(spec.twoNodes)
    {
        nodes.push_back(data_objects::CreateNodeDirect(
            builder, "resample2", spec.computeType, type, attributes));
    }

    const auto name = builder.CreateString("hip_mlops_resample");
    const auto tensorsVector = builder.CreateVector(tensors);
    const auto nodesVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graphBuilder(builder);
    graphBuilder.add_name(name);
    graphBuilder.add_tensors(tensorsVector);
    graphBuilder.add_nodes(nodesVector);
    graphBuilder.add_is_override_shape_enabled(spec.overrideShape);
    builder.Finish(graphBuilder.Finish());
    return builder;
}

/// The engine that serves @p spec's direction.
const MlopsEngine& engineFor(const ResampleGraph& spec)
{
    return spec.backward ? RESAMPLE_BWD_ENGINE : RESAMPLE_FWD_ENGINE;
}

auto match(const ResampleGraph& spec)
{
    return matchGraph(engineFor(spec), buildResampleGraph(spec));
}

// ---------------------------------------------------------------------------
// Identity: each direction is its own engine
// ---------------------------------------------------------------------------

TEST(TestHipMlopsResamplePack, EachDirectionIsOfferedUnderItsOwnNameAndId)
{
    expectOfferedUnderItsOwnNameAndId(RESAMPLE_FWD_ENGINE);
    expectOfferedUnderItsOwnNameAndId(RESAMPLE_BWD_ENGINE);
}

// ---------------------------------------------------------------------------
// Graph match
// ---------------------------------------------------------------------------

TEST(TestHipMlopsResampleGraphMatch, RoutesEachDirectionToItsEngineAlone)
{
    EXPECT_THAT(acceptingEngines(buildResampleGraph({})),
                ::testing::ElementsAre(RESAMPLE_FWD_ENGINE.name));
    EXPECT_EQ(boundOperation(match({})), "RESAMPLE_FWD");

    ResampleGraph withIndex;
    withIndex.withIndex = true;
    EXPECT_THAT(acceptingEngines(buildResampleGraph(withIndex)),
                ::testing::ElementsAre(RESAMPLE_FWD_ENGINE.name));
    EXPECT_EQ(boundOperation(match(withIndex)), "RESAMPLE_FWD");

    ResampleGraph backward;
    backward.backward = true;
    backward.mode = data_objects::ResampleMode::AVGPOOL_INCLUDE_PADDING;
    backward.padding = data_objects::PaddingMode::ZERO_PAD;
    EXPECT_THAT(acceptingEngines(buildResampleGraph(backward)),
                ::testing::ElementsAre(RESAMPLE_BWD_ENGINE.name));
    EXPECT_EQ(boundOperation(match(backward)), "RESAMPLE_BWD");
}

struct RefusalCase
{
    const char* name;
    ResampleGraph spec;
};

ResampleGraph edited(void (*edit)(ResampleGraph&))
{
    ResampleGraph spec;
    edit(spec);
    return spec;
}

class TestHipMlopsResampleRefusal : public ::testing::TestWithParam<RefusalCase>
{
};

TEST_P(TestHipMlopsResampleRefusal, EveryEngineDeclines)
{
    EXPECT_THAT(acceptingEngines(buildResampleGraph(GetParam().spec)), ::testing::IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestHipMlopsResampleRefusal,
    ::testing::Values(
        // The deliberate difference from the retired HIP_MLOPS_ENGINE's builders.
        RefusalCase{"OverrideShapes", edited([](auto& s) { s.overrideShape = true; })},
        // The applicability checks' refusals.
        RefusalCase{"TwoNodes", edited([](auto& s) { s.twoNodes = true; })},
        RefusalCase{"HalfCompute",
                    edited([](auto& s) { s.computeType = data_objects::DataType::HALF; })},
        RefusalCase{"VirtualInput", edited([](auto& s) { s.sourceVirtual = true; })},
        RefusalCase{"IndexWithoutMaxpool", edited([](auto& s) {
                        s.withIndex = true;
                        s.mode = data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING;
                    })},
        RefusalCase{"BackwardMaxpoolWithoutIndex", edited([](auto& s) { s.backward = true; })}),
    [](const ::testing::TestParamInfo<RefusalCase>& info) { return info.param.name; });

// ---------------------------------------------------------------------------
// Launch thread limit
// ---------------------------------------------------------------------------

/// A 1x1 window at stride 1 over [1, 1, height, width]: the plan launches a thread per element
/// of y (forward) or dx (backward), in blocks of 256. The backward averages, as maxpool needs
/// an index.
ResampleGraph elementwise(bool backward, int64_t height, int64_t width)
{
    ResampleGraph spec;
    spec.backward = backward;
    spec.inputDims = {1, 1, height, width};
    spec.outputDims = spec.inputDims;
    spec.window = 1;
    spec.stride = 1;
    spec.pad = 0;
    if(backward)
    {
        spec.mode = data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING;
        spec.padding = data_objects::PaddingMode::ZERO_PAD;
    }
    return spec;
}

// The launch boundary at the default block (resample/TestResample*Kernel.cpp,
// BuildRejectsBlockCountReachingThreadLimit): 16777215 * 256 = 2^32 - 256 elements is
// 2^24 - 1 blocks of 256 threads.
TEST(TestHipMlopsResampleGraphMatch, ServesALaunchBelowTheThreadLimit)
{
    for(const bool backward : {false, true})
    {
        SCOPED_TRACE(backward ? "backward" : "forward");
        const auto spec = elementwise(backward, 16777215, 256);
        EXPECT_THAT(acceptingEngines(buildResampleGraph(spec)),
                    ::testing::ElementsAre(engineFor(spec).name));
    }
}

// 401 * 10710641 = 2^32 - 255 elements needs 2^24 blocks, which is 2^32 threads: declined by
// the graph match rather than failing at prepare.
TEST(TestHipMlopsResampleGraphMatch, DeclinesALaunchReachingTheThreadLimit)
{
    for(const bool backward : {false, true})
    {
        SCOPED_TRACE(backward ? "backward" : "forward");
        EXPECT_THAT(acceptingEngines(buildResampleGraph(elementwise(backward, 401, 10710641))),
                    ::testing::IsEmpty());
    }
}

// ---------------------------------------------------------------------------
// Knob: one kernel per block size, in each direction
// ---------------------------------------------------------------------------

/// The block sizes each direction ships a kernel for, those a screening kept: the forward's
/// 128 and 256, the backward's 256, 512 and 1024. The default (ResampleConfig{}) is 256.
const std::set<int64_t> FWD_BLOCK_SIZES = {128, 256};
const std::set<int64_t> BWD_BLOCK_SIZES = {256, 512, 1024};
constexpr int64_t DEFAULT_BLOCK_SIZE = 256;

/// The block sizes @p backward's direction ships a kernel for.
const std::set<int64_t>& blockSizesOf(bool backward)
{
    return backward ? BWD_BLOCK_SIZES : FWD_BLOCK_SIZES;
}

const std::vector<std::string> KNOBS = {"block_size"};

/// A graph of @p backward's direction: forward maxpool, or backward averaging (the maxpool
/// backward needs an index).
ResampleGraph directionOf(bool backward)
{
    ResampleGraph spec;
    spec.backward = backward;
    if(backward)
    {
        spec.mode = data_objects::ResampleMode::AVGPOOL_INCLUDE_PADDING;
        spec.padding = data_objects::PaddingMode::ZERO_PAD;
    }
    return spec;
}

// The graph-level checks every engine runs before the Resample checks.
TEST(TestHipMlopsResampleGraphMatch, DeclinesARaggedOrMisalignedTensor)
{
    for(const bool backward : {false, true})
    {
        SCOPED_TRACE(backward ? "backward" : "forward");
        const auto spec = directionOf(backward);
        expectEachEngineCheckDeclines(engineFor(spec), buildResampleGraph(spec), SOURCE_UID);
    }
}

TEST(TestHipMlopsResampleKnob, EachDirectionShipsAKernelPerBlockSize)
{
    for(const bool backward : {false, true})
    {
        const auto& engine = engineFor(directionOf(backward));
        SCOPED_TRACE(std::string(engine.name));
        EXPECT_EQ(engineKnobs(engine), KNOBS);
        std::set<int64_t> blockSizes;
        for(const auto& kernel : loadedKernels(engine))
        {
            EXPECT_TRUE(blockSizes.insert(kernel.getIntMetadata("block_size")).second)
                << kernel.name;
        }
        EXPECT_EQ(blockSizes, blockSizesOf(backward));
    }
}

TEST(TestHipMlopsResampleKnob, TheDefaultBlockRanksFirst)
{
    for(const bool backward : {false, true})
    {
        SCOPED_TRACE(backward ? "backward" : "forward");
        const auto spec = directionOf(backward);
        const auto kernels = rankedKernels(engineFor(spec), buildResampleGraph(spec));
        expectUniqueTuples(kernels, KNOBS);
        const auto offered = knobValues(kernels, "block_size");
        ASSERT_EQ(offered.size(), blockSizesOf(backward).size());
        EXPECT_EQ(offered.front(), DEFAULT_BLOCK_SIZE);
        EXPECT_EQ(std::set<int64_t>(offered.begin(), offered.end()), blockSizesOf(backward));
    }
}

TEST(TestHipMlopsResampleKnob, PinningABlockBuildsIt)
{
    for(const bool backward : {false, true})
    {
        SCOPED_TRACE(backward ? "backward" : "forward");
        const auto spec = directionOf(backward);
        const auto kernels = rankedKernels(engineFor(spec), buildResampleGraph(spec));
        for(const int64_t blockSize : blockSizesOf(backward))
        {
            EXPECT_EQ(pinnedTuple(kernels, KNOBS, {{"block_size", blockSize}}),
                      (KnobSettings{{"block_size", blockSize}}));
        }
    }
}

// The launch boundary above: 2^32 - 256 elements fit a grid of blocks of 256
// threads or fewer, while blocks of 512 or 1024 round the grid up to 2^32 threads, so only the
// narrower blocks are admitted: the forward's 128 and 256, the backward's 256.
TEST(TestHipMlopsResampleKnob, ABlockReachingTheThreadLimitIsNotAdmitted)
{
    for(const bool backward : {false, true})
    {
        SCOPED_TRACE(backward ? "backward" : "forward");
        const auto spec = elementwise(backward, 16777215, 256);
        const auto offered
            = knobValues(rankedKernels(engineFor(spec), buildResampleGraph(spec)), "block_size");
        ASSERT_FALSE(offered.empty());
        EXPECT_EQ(offered.front(), DEFAULT_BLOCK_SIZE);
        EXPECT_EQ(std::set<int64_t>(offered.begin(), offered.end()),
                  backward ? std::set<int64_t>{256} : FWD_BLOCK_SIZES);
    }
}

// ---------------------------------------------------------------------------
// Numerics through the engine
// ---------------------------------------------------------------------------

/// Packed NCHW offset.
size_t at(int64_t n, int64_t c, int64_t h, int64_t w, int64_t height, int64_t width)
{
    return static_cast<size_t>(((n * C + c) * height + h) * width + w);
}

/// The forward reference, mirroring ResampleFwd.cpp's semantics: maxpool skips padding,
/// AVGPOOL_EXCLUDE_PADDING divides by the in-bounds count, INCLUDE_PADDING by the window.
std::vector<float> forwardReference(const std::vector<float>& x, data_objects::ResampleMode mode)
{
    std::vector<float> y(elementCount(OUTPUT_DIMS));
    for(int64_t n = 0; n < N; ++n)
    {
        for(int64_t c = 0; c < C; ++c)
        {
            for(int64_t oh = 0; oh < OUT_H; ++oh)
            {
                for(int64_t ow = 0; ow < OUT_W; ++ow)
                {
                    float sum = 0.0f;
                    float best = -std::numeric_limits<float>::max();
                    int64_t valid = 0;
                    for(int64_t kh = 0; kh < WINDOW; ++kh)
                    {
                        for(int64_t kw = 0; kw < WINDOW; ++kw)
                        {
                            const int64_t ih = oh * STRIDE + kh - PAD;
                            const int64_t iw = ow * STRIDE + kw - PAD;
                            if(ih < 0 || ih >= IN_H || iw < 0 || iw >= IN_W)
                            {
                                continue;
                            }
                            const float value = x[at(n, c, ih, iw, IN_H, IN_W)];
                            best = std::max(best, value);
                            sum += value;
                            ++valid;
                        }
                    }
                    float result = best;
                    if(mode == data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING)
                    {
                        result = sum / static_cast<float>(valid);
                    }
                    else if(mode == data_objects::ResampleMode::AVGPOOL_INCLUDE_PADDING)
                    {
                        result = sum / static_cast<float>(WINDOW * WINDOW);
                    }
                    y[at(n, c, oh, ow, OUT_H, OUT_W)] = result;
                }
            }
        }
    }
    return y;
}

/// The backward reference: each output window scatters dy back onto the inputs it covered,
/// divided as the forward divided (average), or onto the one input its index names (max).
std::vector<float> backwardReference(const std::vector<float>& dy,
                                     data_objects::ResampleMode mode,
                                     const std::vector<int32_t>& index)
{
    std::vector<float> dx(elementCount(INPUT_DIMS), 0.0f);
    for(int64_t n = 0; n < N; ++n)
    {
        for(int64_t c = 0; c < C; ++c)
        {
            for(int64_t oh = 0; oh < OUT_H; ++oh)
            {
                for(int64_t ow = 0; ow < OUT_W; ++ow)
                {
                    const auto o = at(n, c, oh, ow, OUT_H, OUT_W);
                    if(mode == data_objects::ResampleMode::MAXPOOL)
                    {
                        const int64_t flat = index[o];
                        dx[at(n, c, flat / IN_W, flat % IN_W, IN_H, IN_W)] += dy[o];
                        continue;
                    }
                    int64_t valid = 0;
                    for(int64_t k = 0; k < WINDOW * WINDOW; ++k)
                    {
                        const int64_t ih = oh * STRIDE + k / WINDOW - PAD;
                        const int64_t iw = ow * STRIDE + k % WINDOW - PAD;
                        valid += (ih >= 0 && ih < IN_H && iw >= 0 && iw < IN_W) ? 1 : 0;
                    }
                    const float divisor
                        = mode == data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING
                              ? static_cast<float>(valid)
                              : static_cast<float>(WINDOW * WINDOW);
                    for(int64_t k = 0; k < WINDOW * WINDOW; ++k)
                    {
                        const int64_t ih = oh * STRIDE + k / WINDOW - PAD;
                        const int64_t iw = ow * STRIDE + k % WINDOW - PAD;
                        if(ih >= 0 && ih < IN_H && iw >= 0 && iw < IN_W)
                        {
                            dx[at(n, c, ih, iw, IN_H, IN_W)] += dy[o] / divisor;
                        }
                    }
                }
            }
        }
    }
    return dx;
}

void expectNear(const std::vector<float>& actual, const std::vector<float>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for(size_t i = 0; i < actual.size(); ++i)
    {
        EXPECT_NEAR(actual[i], expected[i], 1e-5f) << "element " << i;
    }
}

TEST(TestHipMlopsResampleDevice, ForwardMatchesTheReferenceForEveryMode)
{
    SKIP_IF_NO_DEVICES();

    const auto x = deterministicValues(elementCount(INPUT_DIMS), 0.3f);
    for(const auto mode : {data_objects::ResampleMode::MAXPOOL,
                           data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                           data_objects::ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        SCOPED_TRACE(data_objects::EnumNameResampleMode(mode));
        ResampleGraph spec;
        spec.mode = mode;
        spec.padding = mode == data_objects::ResampleMode::MAXPOOL
                           ? data_objects::PaddingMode::NEG_INF_PAD
                           : data_objects::PaddingMode::ZERO_PAD;

        const DeviceBuffer<float> dx(elementCount(INPUT_DIMS), x);
        const DeviceBuffer<float> dy(elementCount(OUTPUT_DIMS));
        ASSERT_NO_FATAL_FAILURE(
            executeThroughTheEngine(RESAMPLE_FWD_ENGINE,
                                    buildResampleGraph(spec),
                                    {{SOURCE_UID, dx.get()}, {RESULT_UID, dy.get()}}));

        expectNear(dy.read(), forwardReference(x, mode));
    }
}

TEST(TestHipMlopsResampleDevice, MaxpoolIndexAndBackwardMatchTheReference)
{
    SKIP_IF_NO_DEVICES();

    // Forward with an index: every index names the input that holds the maximum.
    const auto x = deterministicValues(elementCount(INPUT_DIMS), 0.9f);
    ResampleGraph forward;
    forward.withIndex = true;
    const DeviceBuffer<float> xBuffer(elementCount(INPUT_DIMS), x);
    const DeviceBuffer<float> yBuffer(elementCount(OUTPUT_DIMS));
    const DeviceBuffer<int32_t> indexBuffer(elementCount(OUTPUT_DIMS));
    ASSERT_NO_FATAL_FAILURE(executeThroughTheEngine(RESAMPLE_FWD_ENGINE,
                                                    buildResampleGraph(forward),
                                                    {{SOURCE_UID, xBuffer.get()},
                                                     {RESULT_UID, yBuffer.get()},
                                                     {INDEX_UID, indexBuffer.get()}}));
    const auto y = yBuffer.read();
    const auto index = indexBuffer.read();
    expectNear(y, forwardReference(x, data_objects::ResampleMode::MAXPOOL));
    for(int64_t n = 0; n < N; ++n)
    {
        for(int64_t c = 0; c < C; ++c)
        {
            for(int64_t o = 0; o < OUT_H * OUT_W; ++o)
            {
                const auto out = at(n, c, o / OUT_W, o % OUT_W, OUT_H, OUT_W);
                const int32_t flat = index[out];
                ASSERT_GE(flat, 0);
                ASSERT_LT(flat, IN_H * IN_W);
                EXPECT_EQ(x[at(n, c, flat / IN_W, flat % IN_W, IN_H, IN_W)], y[out]);
            }
        }
    }

    // Backward, through that index.
    const auto dyValues = deterministicValues(elementCount(OUTPUT_DIMS), 1.7f);
    ResampleGraph backward;
    backward.backward = true;
    backward.withIndex = true;
    const DeviceBuffer<float> dy(elementCount(OUTPUT_DIMS), dyValues);
    const DeviceBuffer<float> dx(elementCount(INPUT_DIMS));
    ASSERT_NO_FATAL_FAILURE(executeThroughTheEngine(
        RESAMPLE_BWD_ENGINE,
        buildResampleGraph(backward),
        {{SOURCE_UID, dy.get()}, {RESULT_UID, dx.get()}, {INDEX_UID, indexBuffer.get()}}));
    expectNear(dx.read(), backwardReference(dyValues, data_objects::ResampleMode::MAXPOOL, index));
}

// MIOpen's 1-byte index reaches the engines as DataType::INT8. A 15 x 17 identity max pool gives
// every position its own index, 0..254, so forward writes and backward reads positions above 127
// through the byte and the gradient must land back where it came from.
TEST(TestHipMlopsResampleDevice, Int8IndexCarriesPositionsAbove127ThroughForwardAndBackward)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t H = 15;
    constexpr int64_t W = 17;
    const std::vector<int64_t> dims = {1, 1, H, W};
    const auto count = elementCount(dims);
    ASSERT_EQ(count, 255U);

    ResampleGraph forward;
    forward.withIndex = true;
    forward.indexType = data_objects::DataType::INT8;
    forward.inputDims = dims;
    forward.outputDims = dims;
    forward.window = 1;
    forward.stride = 1;
    forward.pad = 0;

    const auto x = deterministicValues(count, 0.9f);
    const DeviceBuffer<float> xBuffer(count, x);
    const DeviceBuffer<float> yBuffer(count);
    const DeviceBuffer<uint8_t> indexBuffer(count);
    ASSERT_NO_FATAL_FAILURE(executeThroughTheEngine(RESAMPLE_FWD_ENGINE,
                                                    buildResampleGraph(forward),
                                                    {{SOURCE_UID, xBuffer.get()},
                                                     {RESULT_UID, yBuffer.get()},
                                                     {INDEX_UID, indexBuffer.get()}}));
    expectNear(yBuffer.read(), x);
    const auto index = indexBuffer.read();
    for(size_t i = 0; i < index.size(); ++i)
    {
        EXPECT_EQ(index[i], i) << "position " << i;
    }

    auto backward = forward;
    backward.backward = true;
    const auto dyValues = deterministicValues(count, 1.7f);
    const DeviceBuffer<float> dy(count, dyValues);
    const DeviceBuffer<float> dx(count);
    ASSERT_NO_FATAL_FAILURE(executeThroughTheEngine(
        RESAMPLE_BWD_ENGINE,
        buildResampleGraph(backward),
        {{SOURCE_UID, dy.get()}, {RESULT_UID, dx.get()}, {INDEX_UID, indexBuffer.get()}}));
    expectNear(dx.read(), dyValues);
}

TEST(TestHipMlopsResampleDevice, TheProviderAdvertisesTheBlockKnob)
{
    SKIP_IF_NO_DEVICES();

    for(const bool backward : {false, true})
    {
        SCOPED_TRACE(backward ? "backward" : "forward");
        const auto spec = directionOf(backward);
        const auto knobs = advertisedKnobs(engineFor(spec), buildResampleGraph(spec));
        ASSERT_EQ(knobs.size(), 1U);
        EXPECT_EQ(knobs[0].name, "block_size");
        EXPECT_EQ(knobs[0].defaultValue, DEFAULT_BLOCK_SIZE);
        EXPECT_EQ(std::set<int64_t>(knobs[0].validValues.begin(), knobs[0].validValues.end()),
                  blockSizesOf(backward));
    }
}

TEST(TestHipMlopsResampleDevice, EachBlockPinnedThroughTheKnobMatchesTheReference)
{
    SKIP_IF_NO_DEVICES();

    // 72 output elements and 252 dx elements: a partial block of every size, so the kernels'
    // tail guard runs.
    const auto x = deterministicValues(elementCount(INPUT_DIMS), 0.3f);
    const auto dyValues = deterministicValues(elementCount(OUTPUT_DIMS), 2.3f);
    for(const int64_t blockSize : FWD_BLOCK_SIZES)
    {
        SCOPED_TRACE("forward, block " + std::to_string(blockSize));
        const KnobSettings pins = {{"block_size", blockSize}};

        ResampleGraph forward;
        forward.mode = data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING;
        forward.padding = data_objects::PaddingMode::ZERO_PAD;
        const DeviceBuffer<float> xBuffer(elementCount(INPUT_DIMS), x);
        const DeviceBuffer<float> yBuffer(elementCount(OUTPUT_DIMS));
        ASSERT_NO_FATAL_FAILURE(
            executeThroughTheEngine(RESAMPLE_FWD_ENGINE,
                                    buildResampleGraph(forward),
                                    {{SOURCE_UID, xBuffer.get()}, {RESULT_UID, yBuffer.get()}},
                                    nullptr,
                                    pins));
        expectNear(yBuffer.read(), forwardReference(x, forward.mode));
    }
    for(const int64_t blockSize : BWD_BLOCK_SIZES)
    {
        SCOPED_TRACE("backward, block " + std::to_string(blockSize));
        const KnobSettings pins = {{"block_size", blockSize}};

        const auto backward = directionOf(true);
        const DeviceBuffer<float> dy(elementCount(OUTPUT_DIMS), dyValues);
        const DeviceBuffer<float> dx(elementCount(INPUT_DIMS));
        ASSERT_NO_FATAL_FAILURE(
            executeThroughTheEngine(RESAMPLE_BWD_ENGINE,
                                    buildResampleGraph(backward),
                                    {{SOURCE_UID, dy.get()}, {RESULT_UID, dx.get()}},
                                    nullptr,
                                    pins));
        expectNear(dx.read(), backwardReference(dyValues, backward.mode, {}));
    }
}

/// The compile options the direction's build function gives @p spec's graph on this device
/// with @p config.
std::vector<std::string> buildOptions(const ResampleGraph& spec,
                                      const resample::ResampleConfig& config)
{
    return buildOptionsOnThisDevice(
        buildResampleGraph(spec), [&](const hipdnn_plugin_sdk::ingestor::MatchContext& context) {
            const auto& node = context.graph.getNodeWrapper(0);
            const auto& tensorMap = context.graph.getTensorMap();
            const auto& arch = context.deviceProperties.gcnArchName;
            if(spec.backward)
            {
                const resample::ResampleBwdParams params(
                    node.attributesAs<data_objects::ResampleBwdAttributes>(),
                    tensorMap,
                    node.computeDataType());
                return std::vector<std::string>(
                    resample::buildResampleBwdKernel(params, arch, config).options);
            }
            const resample::ResampleFwdParams params(
                node.attributesAs<data_objects::ResampleFwdAttributes>(),
                tensorMap,
                node.computeDataType());
            return std::vector<std::string>(
                resample::buildResampleFwdKernel(params, arch, config).options);
        });
}

TEST(TestHipMlopsResampleDevice, APinnedBlockReachesTheBuild)
{
    SKIP_IF_NO_DEVICES();

    const auto x = deterministicValues(elementCount(INPUT_DIMS), 0.3f);
    const auto dyValues = deterministicValues(elementCount(OUTPUT_DIMS), 2.3f);
    for(const bool backward : {false, true})
    {
        SCOPED_TRACE(backward ? "backward" : "forward");
        // Each direction's block furthest from the default 256.
        const unsigned int block = backward ? 1024 : 128;
        const KnobSettings pins = {{"block_size", block}};
        const auto spec = directionOf(backward);
        const DeviceBuffer<float> source(elementCount(backward ? OUTPUT_DIMS : INPUT_DIMS),
                                         backward ? dyValues : x);
        const DeviceBuffer<float> result(elementCount(backward ? INPUT_DIMS : OUTPUT_DIMS));
        EngineRun run;
        ASSERT_NO_FATAL_FAILURE(
            executeThroughTheEngine(engineFor(spec),
                                    buildResampleGraph(spec),
                                    {{SOURCE_UID, source.get()}, {RESULT_UID, result.get()}},
                                    &run,
                                    pins));

        ASSERT_TRUE(run.kernel.has_value());
        EXPECT_EQ(knobTuple(*run.kernel, KNOBS), pins);
        expectNear(result.read(),
                   backward ? backwardReference(dyValues, spec.mode, {})
                            : forwardReference(x, spec.mode));
        // The block is a compile option the kernel does not read; it keys the program in the
        // module cache, so the pinned block's program is there.
        expectThePinnedConfigurationWasCompiled(engineFor(spec),
                                                buildOptions(spec, resample::ResampleConfig{block}),
                                                buildOptions(spec, resample::ResampleConfig{}));
    }
}

TEST(TestHipMlopsResampleDevice, AveragingBackwardMatchesTheReference)
{
    SKIP_IF_NO_DEVICES();

    const auto dyValues = deterministicValues(elementCount(OUTPUT_DIMS), 2.3f);
    for(const auto mode : {data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                           data_objects::ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        SCOPED_TRACE(data_objects::EnumNameResampleMode(mode));
        ResampleGraph spec;
        spec.backward = true;
        spec.mode = mode;
        spec.padding = data_objects::PaddingMode::ZERO_PAD;

        const DeviceBuffer<float> dy(elementCount(OUTPUT_DIMS), dyValues);
        const DeviceBuffer<float> dx(elementCount(INPUT_DIMS));
        ASSERT_NO_FATAL_FAILURE(
            executeThroughTheEngine(RESAMPLE_BWD_ENGINE,
                                    buildResampleGraph(spec),
                                    {{SOURCE_UID, dy.get()}, {RESULT_UID, dx.get()}}));

        expectNear(dx.read(), backwardReference(dyValues, mode, {}));
    }
}

} // namespace
