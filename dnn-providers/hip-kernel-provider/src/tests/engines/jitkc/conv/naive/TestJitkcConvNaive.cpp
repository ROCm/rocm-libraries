// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/naive/JitkcConvNaive.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvNaive.cpp
 * @brief Host-only checks of the shared jitkc convolution parse (JitkcConvProblem) in every
 *        direction, and of jitkc:conv_naive_{fwd,bwd,wrw}: what they accept, the problem they
 *        derive, one refusal per gated field, the workload gate, the engine wiring (each
 *        kernel matcher against its real jitkc descriptor, without compiling) and their order
 *        after the provider's other conv engines. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using jitkc_conv::ConvDirection;
using jitkc_conv::parseConvProblem;

constexpr std::array<ConvDirection, 3> ALL_DIRECTIONS
    = {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS};

std::optional<jitkc_conv::ConvProblem> parse(const ConvGraphSpec& spec)
{
    const GraphFixture fixture(buildGraph(spec));
    return parseConvProblem(fixture.context(), spec.direction);
}

std::string directionLabel(ConvDirection direction)
{
    return std::string(jitkc_conv::directionName(direction));
}

// ---------------------------------------------------------------------------
// Accepted shapes
// ---------------------------------------------------------------------------

struct AcceptCase
{
    std::string name;
    ConvShape shape;
};

std::vector<AcceptCase> acceptCases()
{
    std::vector<AcceptCase> cases;
    cases.push_back({"Nchw2d", ConvShape{}});

    ConvShape nhwc;
    nhwc.channelsLast = true;
    cases.push_back({"Nhwc2d", nhwc});

    ConvShape oneD;
    oneD.input = {9};
    oneD.filter = {3};
    oneD.prePadding = {1};
    oneD.postPadding = {1};
    oneD.stride = {2};
    oneD.dilation = {1};
    cases.push_back({"OneD", oneD});

    ConvShape threeD;
    threeD.input = {4, 5, 6};
    threeD.filter = {2, 3, 2};
    threeD.prePadding = {0, 1, 1};
    threeD.postPadding = {0, 1, 0};
    threeD.stride = {1, 2, 1};
    threeD.dilation = {1, 1, 2};
    threeD.channelsLast = true;
    cases.push_back({"ThreeDChannelsLast", threeD});

    ConvShape grouped;
    grouped.c = 6;
    grouped.k = 9;
    grouped.groups = 3;
    cases.push_back({"Grouped", grouped});

    ConvShape depthwise;
    depthwise.c = 5;
    depthwise.k = 5;
    depthwise.groups = 5;
    cases.push_back({"Depthwise", depthwise});

    ConvShape padded;
    padded.prePadding = {2, 0};
    padded.postPadding = {1, 3};
    padded.stride = {2, 3};
    padded.dilation = {2, 1};
    cases.push_back({"AsymmetricPaddingStrideDilation", padded});

    ConvShape convolution;
    convolution.mode = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CONVOLUTION;
    cases.push_back({"ConvolutionMode", convolution});

    ConvShape half;
    half.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
    cases.push_back({"Half", half});

    ConvShape bfloat;
    bfloat.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16;
    cases.push_back({"BFloat16", bfloat});
    return cases;
}

class TestJitkcConvNaiveAccepts
    : public ::testing::TestWithParam<std::tuple<AcceptCase, ConvDirection>>
{
};

TEST_P(TestJitkcConvNaiveAccepts, EveryDirection)
{
    const auto& [acceptCase, direction] = GetParam();
    const auto problem = parse(specFor(acceptCase.shape, direction));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->direction, direction);
    EXPECT_EQ(problem->operands.x, X_UID);
    EXPECT_EQ(problem->operands.w, W_UID);
    EXPECT_EQ(problem->operands.y, Y_UID);
    EXPECT_EQ(problem->groups, acceptCase.shape.groups);
    EXPECT_EQ(problem->flipFilter,
              acceptCase.shape.mode == hipdnn_flatbuffers_sdk::data_objects::ConvMode::CONVOLUTION);
}

INSTANTIATE_TEST_SUITE_P(,
                         TestJitkcConvNaiveAccepts,
                         ::testing::Combine(::testing::ValuesIn(acceptCases()),
                                            ::testing::ValuesIn(ALL_DIRECTIONS)),
                         [](const auto& info) {
                             return std::get<0>(info.param).name + "_"
                                    + std::to_string(static_cast<int>(std::get<1>(info.param)));
                         });

// ---------------------------------------------------------------------------
// The problem a kernel takes
// ---------------------------------------------------------------------------

TEST(TestJitkcConvNaiveArgs, PadsATwoDProblemToThreeD)
{
    ConvShape shape;
    shape.prePadding = {1, 2};
    shape.postPadding = {1, 0};
    shape.stride = {2, 1};
    shape.dilation = {1, 2};
    const auto problem = parse(specFor(shape, ConvDirection::FORWARD));
    ASSERT_TRUE(problem.has_value());
    const auto& args = *problem;
    const auto output = shape.output();

    EXPECT_EQ(problem->spatialRank, 2);
    EXPECT_EQ(args.in[0], 1);
    EXPECT_EQ(args.out[0], 1);
    EXPECT_EQ(args.filter[0], 1);
    EXPECT_EQ(args.prePadding[0], 0);
    EXPECT_EQ(args.stride[0], 1);
    EXPECT_EQ(args.dilation[0], 1);
    EXPECT_EQ(args.xStrides[2], 0);
    EXPECT_EQ(args.wStrides[2], 0);
    EXPECT_EQ(args.yStrides[2], 0);

    EXPECT_EQ(args.in[1], shape.input[0]);
    EXPECT_EQ(args.in[2], shape.input[1]);
    EXPECT_EQ(args.out[1], output[0]);
    EXPECT_EQ(args.out[2], output[1]);
    EXPECT_EQ(args.filter[1], shape.filter[0]);
    EXPECT_EQ(args.filter[2], shape.filter[1]);
    EXPECT_EQ(args.prePadding[1], 1);
    EXPECT_EQ(args.prePadding[2], 2);
    EXPECT_EQ(args.stride[1], 2);
    EXPECT_EQ(args.dilation[2], 2);
}

TEST(TestJitkcConvNaiveArgs, CopiesEveryOperandStrideInNcOrder)
{
    ConvShape shape;
    shape.channelsLast = true;
    const auto spec = specFor(shape, ConvDirection::FORWARD);
    const auto problem = parse(spec);
    ASSERT_TRUE(problem.has_value());
    const auto& args = *problem;
    for(size_t axis = 0; axis < 2; ++axis)
    {
        EXPECT_EQ(args.xStrides[axis], spec.x.strides[axis]);
        EXPECT_EQ(args.wStrides[axis], spec.w.strides[axis]);
        EXPECT_EQ(args.yStrides[axis], spec.y.strides[axis]);
    }
    for(size_t axis = 2; axis < 4; ++axis)
    {
        EXPECT_EQ(args.xStrides[axis + 1], spec.x.strides[axis]);
        EXPECT_EQ(args.wStrides[axis + 1], spec.w.strides[axis]);
        EXPECT_EQ(args.yStrides[axis + 1], spec.y.strides[axis]);
    }
}

TEST(TestJitkcConvNaiveArgs, CountsOneThreadPerWrittenElementAndTheSameWorkInEveryDirection)
{
    ConvShape shape;
    shape.c = 6;
    shape.k = 4;
    shape.groups = 2;
    const auto output = shape.output();
    const int64_t outElements = output[0] * output[1];
    const int64_t inElements = shape.input[0] * shape.input[1];
    const int64_t filterElements = shape.filter[0] * shape.filter[1];
    const int64_t macs
        = shape.n * shape.k * outElements * (shape.c / shape.groups) * filterElements;

    const auto fwd = parse(specFor(shape, ConvDirection::FORWARD));
    const auto bwd = parse(specFor(shape, ConvDirection::BACKWARD_DATA));
    const auto wrw = parse(specFor(shape, ConvDirection::BACKWARD_WEIGHTS));
    ASSERT_TRUE(fwd.has_value() && bwd.has_value() && wrw.has_value());

    EXPECT_EQ(fwd->writtenElements, shape.n * shape.k * outElements);
    EXPECT_EQ(bwd->writtenElements, shape.n * shape.c * inElements);
    EXPECT_EQ(wrw->writtenElements, shape.k * (shape.c / shape.groups) * filterElements);
    EXPECT_EQ(fwd->multiplyAccumulates, macs);
    EXPECT_EQ(bwd->multiplyAccumulates, macs);
    EXPECT_EQ(wrw->multiplyAccumulates, macs);
}

// ---------------------------------------------------------------------------
// One refusal per gated field
// ---------------------------------------------------------------------------

struct RefusalCase
{
    std::string name;
    std::function<void(ConvGraphSpec&)> mutate;
};

using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

/// The tensor the direction writes, in forward roles.
TensorSpec& written(ConvGraphSpec& spec)
{
    switch(spec.direction)
    {
    case ConvDirection::FORWARD:
        return spec.y;
    case ConvDirection::BACKWARD_DATA:
        return spec.x;
    case ConvDirection::BACKWARD_WEIGHTS:
        return spec.w;
    default:
        break;
    }
    return spec.y;
}

std::vector<RefusalCase> refusalCases()
{
    return {
        // Graph
        {"OverrideShapeEnabled", [](ConvGraphSpec& s) { s.overrideShapeEnabled = true; }},
        // Node
        {"ComputeTypeDouble", [](ConvGraphSpec& s) { s.computeType = DataType::DOUBLE; }},
        {"ComputeTypeInt32", [](ConvGraphSpec& s) { s.computeType = DataType::INT32; }},
        {"ModeUnset", [](ConvGraphSpec& s) { s.mode = ConvMode::UNSET; }},
        {"OutputAliasesInput", [](ConvGraphSpec& s) { s.yUid = s.xUid; }},
        {"MissingTensor", [](ConvGraphSpec& s) { s.omitW = true; }},
        // Tensor fields
        {"VirtualOperand", [](ConvGraphSpec& s) { s.x.isVirtual = true; }},
        {"RuntimePassByValue", [](ConvGraphSpec& s) { s.w.runtimePassByValue = true; }},
        {"RaggedOffset", [](ConvGraphSpec& s) { s.y.raggedOffsetUid = 7; }},
        {"RaggedMultiplier", [](ConvGraphSpec& s) { s.y.raggedOffsetMultiplier = 2; }},
        {"UnderAligned", [](ConvGraphSpec& s) { s.x.alignment = 2; }},
        {"Int8",
         [](ConvGraphSpec& s) { s.x.dataType = s.w.dataType = s.y.dataType = DataType::INT8; }},
        {"Double",
         [](ConvGraphSpec& s) { s.x.dataType = s.w.dataType = s.y.dataType = DataType::DOUBLE; }},
        {"MixedDtype", [](ConvGraphSpec& s) { s.w.dataType = DataType::HALF; }},
        {"StridesRankMismatch", [](ConvGraphSpec& s) { s.x.strides.pop_back(); }},
        {"RankTwo",
         [](ConvGraphSpec& s) {
             s.x.dims = {2, 4};
             s.x.strides = {4, 1};
         }},
        {"RankSix",
         [](ConvGraphSpec& s) {
             // A consistent 4-D-spatial problem: every operand and parameter one axis longer
             // twice over, so rank is the only thing refused.
             for(auto* tensor : {&s.x, &s.w, &s.y})
             {
                 tensor->dims.insert(tensor->dims.end(), {1, 1});
                 tensor->strides = packedStrides(tensor->dims, false);
             }
             for(auto* parameter : {&s.prePadding, &s.postPadding})
             {
                 parameter->insert(parameter->end(), {0, 0});
             }
             for(auto* parameter : {&s.stride, &s.dilation})
             {
                 parameter->insert(parameter->end(), {1, 1});
             }
         }},
        {"OperandRanksDiffer",
         [](ConvGraphSpec& s) {
             s.w.dims.push_back(1);
             s.w.strides.push_back(1);
         }},
        {"ZeroExtent", [](ConvGraphSpec& s) { s.x.dims[0] = 0; }},
        {"NegativeStride", [](ConvGraphSpec& s) { s.x.strides[3] = -1; }},
        {"OverlappingOutput",
         [](ConvGraphSpec& s) {
             auto& out = written(s);
             out.strides[out.strides.size() - 1] = 0;
         }},
        // Convolution parameters
        {"PaddingWrongLength", [](ConvGraphSpec& s) { s.prePadding.push_back(0); }},
        {"NegativePadding", [](ConvGraphSpec& s) { s.postPadding[0] = -1; }},
        {"ZeroStride", [](ConvGraphSpec& s) { s.stride[1] = 0; }},
        {"ZeroDilation", [](ConvGraphSpec& s) { s.dilation[0] = 0; }},
        {"StrideWrongLength", [](ConvGraphSpec& s) { s.stride.pop_back(); }},
        {"DilationWrongLength", [](ConvGraphSpec& s) { s.dilation.push_back(1); }},
        // Shapes
        {"FilterChannelsDoNotDivideInput", [](ConvGraphSpec& s) { s.w.dims[1] = 3; }},
        {"OutputChannelsDoNotDivideGroups",
         [](ConvGraphSpec& s) {
             // c=4, filter channels 2: two groups, and k=5 does not split in two.
             s.w.dims = {5, 2, 3, 2};
             s.w.strides = packedStrides(s.w.dims, false);
             s.y.dims[1] = 5;
             s.y.strides = packedStrides(s.y.dims, false);
         }},
        {"BatchMismatch",
         [](ConvGraphSpec& s) {
             s.y.dims[0] = 3;
             s.y.strides = packedStrides(s.y.dims, false);
         }},
        {"OutputChannelMismatch",
         [](ConvGraphSpec& s) {
             s.y.dims[1] = 7;
             s.y.strides = packedStrides(s.y.dims, false);
         }},
        {"WrongOutputExtent",
         [](ConvGraphSpec& s) {
             s.y.dims[2] += 1;
             s.y.strides = packedStrides(s.y.dims, false);
         }},
        {"FilterLargerThanPaddedInput",
         [](ConvGraphSpec& s) {
             s.w.dims[2] = 9;
             s.w.strides = packedStrides(s.w.dims, false);
         }},
    };
}

class TestJitkcConvNaiveRefuses
    : public ::testing::TestWithParam<std::tuple<RefusalCase, ConvDirection>>
{
};

TEST_P(TestJitkcConvNaiveRefuses, OneField)
{
    const auto& [refusal, direction] = GetParam();
    auto spec = specFor(ConvShape{}, direction);
    // The unmutated spec is accepted, so the mutation alone is what is refused.
    ASSERT_TRUE(parse(spec).has_value());
    refusal.mutate(spec);
    EXPECT_FALSE(parse(spec).has_value());
}

INSTANTIATE_TEST_SUITE_P(,
                         TestJitkcConvNaiveRefuses,
                         ::testing::Combine(::testing::ValuesIn(refusalCases()),
                                            ::testing::ValuesIn(ALL_DIRECTIONS)),
                         [](const auto& info) {
                             return std::get<0>(info.param).name + "_"
                                    + std::to_string(static_cast<int>(std::get<1>(info.param)));
                         });

TEST(TestJitkcConvNaiveDirection, RefusesAGraphOfAnotherDirection)
{
    for(const auto built : ALL_DIRECTIONS)
    {
        const GraphFixture fixture(buildGraph(specFor(ConvShape{}, built)));
        for(const auto asked : ALL_DIRECTIONS)
        {
            EXPECT_EQ(parseConvProblem(fixture.context(), asked).has_value(), built == asked)
                << directionLabel(built) << " graph asked as " << directionLabel(asked);
        }
    }
}

TEST(TestJitkcConvNaiveComputeType, ServesCudnnsComputeTypesPerElementType)
{
    for(const auto direction : ALL_DIRECTIONS)
    {
        expectCudnnComputeTypes(ConvShape{},
                                {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16},
                                [direction](const ConvShape& shape) {
                                    return parse(specFor(shape, direction)).has_value();
                                });
    }
}

// ---------------------------------------------------------------------------
// Workload gate
// ---------------------------------------------------------------------------

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceWithComputeUnits(int computeUnits)
{
    auto properties = testDeviceProperties();
    properties.multiProcessorCount = computeUnits;
    return properties;
}

TEST(TestJitkcConvNaiveWorkload, AcceptsASmallProblem)
{
    const auto problem = parse(specFor(ConvShape{}, ConvDirection::FORWARD));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(jitkc_conv::withinNaiveWorkloadBudget(*problem, deviceWithComputeUnits(4)));
}

TEST(TestJitkcConvNaiveWorkload, DeclinesAProblemOverBudget)
{
    // 3x3, C = K = 128, 56x56: 462 M multiply-accumulates, past the budget of any device.
    ConvShape shape;
    shape.n = 1;
    shape.c = 128;
    shape.k = 128;
    shape.input = {56, 56};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    for(const auto direction : ALL_DIRECTIONS)
    {
        const auto problem = parse(specFor(shape, direction));
        ASSERT_TRUE(problem.has_value());
        EXPECT_FALSE(jitkc_conv::withinNaiveWorkloadBudget(*problem, deviceWithComputeUnits(256)))
            << directionLabel(direction);
    }
}

TEST(TestJitkcConvNaiveWorkload, BudgetsByTheLanesTheProblemCanOccupy)
{
    // Few output elements: the budget is per lane. A weight gradient's dw element is one block
    // of 256 lanes, so one element over 64 images of 64 x 64 (262144 multiply-accumulates) is
    // 1024 a lane, and of 256 x 256 (4.2 M) 16384, past the budget.
    ConvShape shape;
    shape.n = 64;
    shape.c = 1;
    shape.k = 1;
    shape.input = {64, 64};
    shape.filter = {1, 1};
    const auto wrw = parse(specFor(shape, ConvDirection::BACKWARD_WEIGHTS));
    const auto fwd = parse(specFor(shape, ConvDirection::FORWARD));
    ASSERT_TRUE(wrw.has_value() && fwd.has_value());
    EXPECT_EQ(wrw->writtenElements, 1);
    EXPECT_TRUE(jitkc_conv::withinNaiveWorkloadBudget(*wrw, deviceWithComputeUnits(64)));
    EXPECT_TRUE(jitkc_conv::withinNaiveWorkloadBudget(*fwd, deviceWithComputeUnits(64)));
    shape.input = {256, 256};
    const auto wide = parse(specFor(shape, ConvDirection::BACKWARD_WEIGHTS));
    ASSERT_TRUE(wide.has_value());
    EXPECT_FALSE(jitkc_conv::withinNaiveWorkloadBudget(*wide, deviceWithComputeUnits(64)));
    // The device's lanes still bound it: 1-D, 8 images of 1024, 16 -> 16 channels, 3 taps
    // (768 dw elements, 6.3 M multiply-accumulates) is 1536 a lane on 64 CUs.
    ConvShape line;
    line.n = 8;
    line.c = 16;
    line.k = 16;
    line.input = {1024};
    line.filter = {3};
    line.prePadding = {1};
    line.postPadding = {1};
    line.stride = {1};
    line.dilation = {1};
    const auto oneD = parse(specFor(line, ConvDirection::BACKWARD_WEIGHTS));
    ASSERT_TRUE(oneD.has_value());
    EXPECT_TRUE(jitkc_conv::withinNaiveWorkloadBudget(*oneD, deviceWithComputeUnits(64)));
    EXPECT_FALSE(jitkc_conv::withinNaiveWorkloadBudget(*oneD, deviceWithComputeUnits(4)));
}

TEST(TestJitkcConvNaiveWorkload, AssumesFallbackComputeUnitsWhenTheDeviceDoesNotSay)
{
    const auto problem = parse(specFor(ConvShape{}, ConvDirection::FORWARD));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(jitkc_conv::withinNaiveWorkloadBudget(*problem, deviceWithComputeUnits(0)),
              jitkc_conv::withinNaiveWorkloadBudget(
                  *problem, deviceWithComputeUnits(jitkc_conv::FALLBACK_COMPUTE_UNITS)));
}

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(const std::string& arch, int units)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = units;
    return properties;
}

TEST(TestJitkcConvNaiveWorkload, CountsTwoComputeUnitsPerReportedRdnaWorkgroupProcessor)
{
    // 3x3, C 32, K 64, 32x32: 18.9 M multiply-accumulates over 64 K outputs, about 6 K per lane
    // on 48 CUs (3 K lanes) and 3 K on 96. HIP reports a 96-CU gfx1100 as 48 WGPs.
    ConvShape shape;
    shape.n = 1;
    shape.c = 32;
    shape.k = 64;
    shape.input = {32, 32};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    const auto problem = parse(specFor(shape, ConvDirection::FORWARD));
    ASSERT_TRUE(problem.has_value());
    EXPECT_FALSE(
        jitkc_conv::withinNaiveWorkloadBudget(*problem, deviceOf("gfx942:sramecc+:xnack-", 48)));
    EXPECT_TRUE(
        jitkc_conv::withinNaiveWorkloadBudget(*problem, deviceOf("gfx942:sramecc+:xnack-", 96)));
    EXPECT_TRUE(jitkc_conv::withinNaiveWorkloadBudget(*problem, deviceOf("gfx1100", 48)));
    EXPECT_TRUE(jitkc_conv::withinNaiveWorkloadBudget(*problem, deviceOf("gfx1201", 48)));
}

// ---------------------------------------------------------------------------
// Device units (DeviceUnits.hpp): what HIP's multiProcessorCount counts
// ---------------------------------------------------------------------------

TEST(TestJitkcConvDeviceUnits, MeasuredWgpTargetsAndCuReportingTargets)
{
    for(const char* arch : {"gfx1030",
                            "gfx1100",
                            "gfx1151",
                            "gfx1201",
                            "gfx1201:xnack-",
                            "gfx11-generic",
                            "gfx10-3-generic"})
    {
        EXPECT_TRUE(device_units::reportsWorkgroupProcessors(arch)) << arch;
    }
    for(const char* arch : {"gfx906",
                            "gfx908",
                            "gfx90a",
                            "gfx942:sramecc+:xnack-",
                            "gfx950",
                            "gfx1250",
                            "gfx1250:xnack-",
                            "gfx9-4-generic",
                            "",
                            "gfx000",
                            "gfx1"})
    {
        EXPECT_FALSE(device_units::reportsWorkgroupProcessors(arch)) << arch;
    }
}

TEST(TestJitkcConvDeviceUnits, ComputeUnitsArePhysicalAndUnknownCountsAreZero)
{
    EXPECT_EQ(device_units::dispatchUnits(deviceOf("gfx1100", 48)), 48);
    EXPECT_EQ(device_units::computeUnits(deviceOf("gfx1100", 48)), 96);
    EXPECT_EQ(device_units::computeUnits(deviceOf("gfx1151", 20)), 40);
    EXPECT_EQ(device_units::dispatchUnits(deviceOf("gfx942", 304)), 304);
    EXPECT_EQ(device_units::computeUnits(deviceOf("gfx942", 304)), 304);
    // Observed HIP reported and physical counts are both 256 on gfx1250.
    EXPECT_EQ(device_units::dispatchUnits(deviceOf("gfx1250", 256)), 256);
    EXPECT_EQ(device_units::computeUnits(deviceOf("gfx1250:xnack-", 256)), 256);
    EXPECT_EQ(device_units::dispatchUnits(deviceOf("gfx1100", 0)), 0);
    EXPECT_EQ(device_units::computeUnits(deviceOf("gfx1100", 0)), 0);
    EXPECT_EQ(device_units::dispatchUnits(deviceOf("gfx942", -1)), 0);
    EXPECT_EQ(device_units::computeUnits(deviceOf("gfx1100", -3)), 0);
}

TEST(TestJitkcConvDeviceUnits, XcdCountFollowsTheDieSizeOfTheArchitecture)
{
    EXPECT_EQ(device_units::xcdCount(deviceOf("gfx942:sramecc+:xnack-", 304)), 8); // MI300X/MI325X
    EXPECT_EQ(device_units::xcdCount(deviceOf("gfx942", 228)), 6); // MI300A
    EXPECT_EQ(device_units::xcdCount(deviceOf("gfx942", 80)), 4); // MI308X
    EXPECT_EQ(device_units::xcdCount(deviceOf("gfx942", 38)), 1); // one die
    EXPECT_EQ(device_units::xcdCount(deviceOf("gfx950", 256)), 8);
    EXPECT_EQ(device_units::xcdCount(deviceOf("gfx950", 32)), 1);
    EXPECT_EQ(device_units::xcdCount(deviceOf("gfx942", 90)), 1); // no die size divides it
    EXPECT_EQ(device_units::xcdCount(deviceOf("gfx90a", 104)), 1);
    EXPECT_EQ(device_units::xcdCount(deviceOf("gfx1151", 20)), 1);
    EXPECT_EQ(device_units::xcdCount(deviceOf("gfx942", 0)), 1);
}

// ---------------------------------------------------------------------------
// Engine wiring: jitkc:conv_naive_fwd through the symbols its descriptor names
// ---------------------------------------------------------------------------

/// The engine of each direction, by the symbols its descriptor names.
PackSymbols naivePack(ConvDirection direction)
{
    static const std::array<std::string, 3> s_names{
        "conv_naive_fwd", "conv_naive_bwd", "conv_naive_wrw"};
    static const std::array<std::array<std::string, 5>, 3> s_symbols = [] {
        std::array<std::array<std::string, 5>, 3> symbols{};
        for(size_t i = 0; i < 3; ++i)
        {
            symbols.at(i) = {"jitkc:" + s_names.at(i),
                             "jitkc." + s_names.at(i) + ".graph_match",
                             "jitkc." + s_names.at(i) + ".kernel_match",
                             "jitkc." + s_names.at(i) + ".score",
                             "jitkc." + s_names.at(i) + ".dispatch"};
        }
        return symbols;
    }();
    const auto& sym = s_symbols.at(static_cast<size_t>(direction));
    return {sym[0],
            sym[1],
            "",
            sym[2],
            sym[3],
            sym[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

std::string naiveName(ConvDirection direction)
{
    static const std::array<std::string, 3> s_names{
        "conv_naive_fwd", "conv_naive_bwd", "conv_naive_wrw"};
    return s_names.at(static_cast<size_t>(direction));
}

/// The direction's descriptor directory in the jitkc source tree; empty when this binary
/// runs without the source tree beside it.
std::filesystem::path naiveDirectory(ConvDirection direction)
{
#ifdef HKP_JITKC_ENGINES_DIR
    std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                      / "naive" / "kernels" / naiveName(direction);
    if(std::filesystem::is_regular_file(directory / (naiveName(direction) + ".jitkcd.json")))
    {
        return directory;
    }
#endif
    (void)direction;
    return {};
}

/// A `jitkc` UKD of the direction's descriptor: its knob vector is the dtype.
hipdnn_plugin_sdk::ingestor::KernelDefinition naiveKernel(ConvDirection direction,
                                                          const std::string& dtype)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = naiveName(direction) + ".dtype=" + dtype;
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = naiveName(direction) + ".jitkcd.json";
    kernel.metadata = {{"dtype", dtype}};
    kernel.originDirectory = naiveDirectory(direction);
    kernel.treeRoot = kernel.originDirectory.parent_path();
    return kernel;
}

TEST(TestJitkcConvNaiveEngine, EachGraphMatcherServesOnlyItsDirection)
{
    for(const auto built : ALL_DIRECTIONS)
    {
        const GraphFixture fixture(buildGraph(specFor(ConvShape{}, built)),
                                   deviceWithComputeUnits(16));
        for(const auto asked : ALL_DIRECTIONS)
        {
            const auto pack = naivePack(asked);
            const auto bound = matchesGraph(pack, fixture.context());
            EXPECT_EQ(bound.has_value(), built == asked)
                << directionLabel(built) << " graph asked as " << directionLabel(asked);
            if(bound.has_value())
            {
                EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, pack.inputAToken),
                          X_UID);
                EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, pack.inputBToken),
                          W_UID);
                EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, pack.outputToken),
                          Y_UID);
            }
        }
    }
}

TEST(TestJitkcConvNaiveEngine, GraphMatcherAppliesTheWorkloadGate)
{
    ConvShape shape;
    shape.n = 1;
    shape.c = 128;
    shape.k = 128;
    shape.input = {56, 56};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    for(const auto direction : ALL_DIRECTIONS)
    {
        const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                   deviceWithComputeUnits(256));
        EXPECT_FALSE(matchesGraph(naivePack(direction), fixture.context()).has_value())
            << directionLabel(direction);
    }
}

TEST(TestJitkcConvNaiveEngine, GraphMatcherDeclinesASizePastTheKernelsI32Params)
{
    // Sizes are i32 params (strides i64): a stride of 2^31 over a one-pixel output is tiny work
    // but does not fit; 2^31 - 1 does.
    for(const int64_t stride : {(int64_t{1} << 31) - 1, int64_t{1} << 31})
    {
        ConvShape shape;
        shape.n = 1;
        shape.c = 1;
        shape.k = 1;
        shape.input = {4, 4};
        shape.filter = {1, 1};
        shape.stride = {stride, stride};
        for(const auto direction : ALL_DIRECTIONS)
        {
            const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                       deviceWithComputeUnits(256));
            EXPECT_EQ(matchesGraph(naivePack(direction), fixture.context()).has_value(),
                      stride < (int64_t{1} << 31))
                << directionLabel(direction) << " stride " << stride;
        }
    }
}

TEST(TestJitkcConvNaiveEngine, KernelMatcherRequiresTheGraphDtypeAndTheDescriptorsApplicability)
{
    for(const auto direction : ALL_DIRECTIONS)
    {
        if(naiveDirectory(direction).empty())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
        for(const auto dataType : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
        {
            ConvShape shape;
            shape.dataType = dataType;
            shape.channelsLast = dataType == DataType::HALF;
            shape.mode = ConvMode::CONVOLUTION;
            // A real processor: the kernel matcher evaluates the descriptor for the device's
            // target, and the CPU-only test device (gfx000) is no target jitkc knows.
            const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                       deviceOf("gfx950", 16));
            const auto pack = naivePack(direction);
            const auto bound = matchesGraph(pack, fixture.context());
            ASSERT_TRUE(bound.has_value()) << directionLabel(direction);
            const std::string own(jitkc_conv::jitkcDataTypeName(dataType));
            for(const std::string dtype : {"f32", "f16", "bf16"})
            {
                EXPECT_EQ(
                    matchesKernel(pack, fixture.context(), naiveKernel(direction, dtype), *bound),
                    dtype == own)
                    << directionLabel(direction) << ": " << own << " graph, " << dtype << " kernel";
            }
        }
    }
}

TEST(TestJitkcConvNaiveEngine, DispatchNeedsNoWorkspaceAndScoresEveryVariantAlike)
{
    for(const auto direction : ALL_DIRECTIONS)
    {
        const GraphFixture fixture(buildGraph(specFor(ConvShape{}, direction)),
                                   deviceWithComputeUnits(16));
        const auto pack = naivePack(direction);
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value()) << directionLabel(direction);
        const auto kernel = naiveKernel(direction, "f32");
        EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel), 0u);
        EXPECT_EQ(scoreKernel(pack, fixture.context(), kernel, *bound), 1.0);
    }
}

// ---------------------------------------------------------------------------
// Order: each naive engine is the coverage floor of its direction. The names are literals, so
// no constant or spec edit can make these pass.
// ---------------------------------------------------------------------------

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvNaiveOrder, ForwardComesAfterEveryForwardConvEngine)
{
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_fwd");
    const auto aot = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvFwdAot");
    const auto igemm = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_igemm_fwd");
    const auto dw = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_depthwise_valu_fwd");
    std::vector<int64_t> ids{naive, 0x41, dw, igemm, 0x42, aot};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    for(const auto engine : {aot, igemm, dw})
    {
        EXPECT_LT(position(ids, engine), position(ids, naive));
    }
}

TEST(TestJitkcConvNaiveOrder, BackwardDataComesAfterEveryBackwardDataConvEngine)
{
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_bwd");
    const auto gfx950 = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvDgradAot");
    const auto gfx1250
        = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx1250ConvDgradAot");
    std::vector<int64_t> ids{naive, 0x41, gfx1250, 0x42, gfx950};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, gfx950), position(ids, naive));
    EXPECT_LT(position(ids, gfx1250), position(ids, naive));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
