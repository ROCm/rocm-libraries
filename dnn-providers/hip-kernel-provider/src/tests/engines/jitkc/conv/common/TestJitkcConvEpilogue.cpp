// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/jitkc/conv/common/JitkcConvEpilogue.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvEpilogue.cpp
 * @brief Host-only checks of the shared jitkc convolution epilogue (JitkcConvEpilogue.hpp): the
 *        chains and operand forms it reads, one refusal per gated field, the fusion request it
 *        writes for a kernel hook, and the forward parse taking a fused graph only when asked.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test;
using jitkc_conv::ConvDirection;
using jitkc_conv::ConvEpilogue;
using jitkc_conv::EpilogueOperand;
using Form = jitkc_conv::EpilogueOperand::Form;

ConvShape shape2d(bool channelsLast = false)
{
    ConvShape shape;
    shape.channelsLast = channelsLast;
    return shape;
}

std::optional<ConvEpilogue>
    parse(const FusedGraphSpec& spec, std::string* why = nullptr, bool convLast = false)
{
    const GraphFixture fixture(buildFusedGraph(spec, convLast));
    const uint32_t convNode = convLast ? static_cast<uint32_t>(spec.nodes.size()) : 0;
    return jitkc_conv::parseConvEpilogue(
        fixture.context(), convNode, spec.conv.yUid, spec.conv.y.dims, why);
}

// ---------------------------------------------------------------------------
// What it reads
// ---------------------------------------------------------------------------

TEST(TestJitkcConvEpilogue, ASingleNodeGraphHasAnEmptyEpilogue)
{
    const auto spec = fusedSpecFor(shape2d(), {});
    const GraphFixture fixture(jitkc_conv_test::buildGraph(spec.conv));
    const auto epilogue
        = jitkc_conv::parseConvEpilogue(fixture.context(), 0, spec.conv.yUid, spec.conv.y.dims);
    ASSERT_TRUE(epilogue.has_value());
    EXPECT_TRUE(epilogue->empty());
    EXPECT_EQ(epilogue->outputUid, spec.conv.yUid);
    EXPECT_EQ(jitkc_conv::fusionRequest(*epilogue), "");
}

TEST(TestJitkcConvEpilogue, ReadsBiasThenRelu)
{
    for(const bool channelsLast : {false, true})
    {
        const auto epilogue = parse(fusedSpecFor(shape2d(channelsLast), {bias(), relu()}));
        ASSERT_TRUE(epilogue.has_value());
        EXPECT_EQ(epilogue->text(), "add>relu");
        EXPECT_EQ(epilogue->outputUid, outputUid(2));
        ASSERT_EQ(epilogue->operands.size(), 1u);
        EXPECT_EQ(epilogue->operands[0].form, Form::PER_CHANNEL);
        EXPECT_EQ(epilogue->operands[0].uid, operandUid(0));
        EXPECT_EQ(epilogue->operands[0].channelStride, 1);
        EXPECT_TRUE(epilogue->steps[1].attrs.empty()); // plain relu: one max, no params
        EXPECT_TRUE(epilogue->scalars.empty());
    }
}

TEST(TestJitkcConvEpilogue, ReadsAResidualAddInAnyLayoutAsPerElementStridesPaddedToThreeD)
{
    for(const bool channelsLast : {false, true})
    {
        for(const bool otherLayout : {false, true})
        {
            auto step = residual(DataType::HALF);
            step.otherLayout = otherLayout;
            const auto spec = fusedSpecFor(shape2d(channelsLast), {step});
            const auto epilogue = parse(spec);
            ASSERT_TRUE(epilogue.has_value());
            ASSERT_EQ(epilogue->operands.size(), 1u);
            const auto& operand = epilogue->operands[0];
            EXPECT_EQ(operand.form, Form::PER_ELEMENT);
            EXPECT_EQ(operand.dataType, DataType::HALF);
            const auto& strides = spec.tensors[0].tensor.strides; // n, k, h, w
            EXPECT_EQ(operand.strides[0], strides[0]);
            EXPECT_EQ(operand.strides[1], strides[1]);
            EXPECT_EQ(operand.strides[2], 0); // d: the 2-D problem's missing axis
            EXPECT_EQ(operand.strides[3], strides[2]);
            EXPECT_EQ(operand.strides[4], strides[3]);
        }
    }
}

TEST(TestJitkcConvEpilogue, ReadsScalarsAsDeviceElementConstantOrRuntimeValues)
{
    auto constant = binary(PointwiseMode::MUL, OperandKind::CONSTANT);
    constant.value = 0.5F;
    auto runtime = binary(PointwiseMode::ADD, OperandKind::RUNTIME);
    runtime.value = 2.0F;
    const auto epilogue = parse(fusedSpecFor(
        shape2d(), {binary(PointwiseMode::ADD, OperandKind::DEVICE_SCALAR), constant, runtime}));
    ASSERT_TRUE(epilogue.has_value());
    ASSERT_EQ(epilogue->operands.size(), 1u);
    EXPECT_EQ(epilogue->operands[0].form, Form::ELEMENT0);
    ASSERT_EQ(epilogue->scalars.size(), 2u);
    EXPECT_EQ(epilogue->steps[1].scalar, 0);
    EXPECT_FLOAT_EQ(epilogue->scalars[0].value, 0.5F);
    EXPECT_FALSE(epilogue->scalars[0].runtime.has_value());
    EXPECT_EQ(epilogue->steps[2].scalar, 1);
    EXPECT_TRUE(epilogue->scalars[1].runtime.has_value());
}

TEST(TestJitkcConvEpilogue, ReadsAnOperandOnTheLeftAsReverse)
{
    auto step = binary(PointwiseMode::SUB, OperandKind::PER_CHANNEL);
    step.operandFirst = true;
    const auto epilogue = parse(fusedSpecFor(shape2d(), {step}));
    ASSERT_TRUE(epilogue.has_value());
    EXPECT_EQ(epilogue->steps[0].op, "sub");
    EXPECT_TRUE(epilogue->steps[0].reverse);
}

TEST(TestJitkcConvEpilogue, ReadsActivationAttributesAsValueParams)
{
    Step swish = unary(PointwiseMode::SWISH_FWD);
    swish.swishBeta = 1.5F;
    Step elu = unary(PointwiseMode::ELU_FWD);
    elu.eluAlpha = 0.5F;
    Step softplus = unary(PointwiseMode::SOFTPLUS_FWD);
    softplus.softplusBeta = 2.0F;
    const auto epilogue
        = parse(fusedSpecFor(shape2d(), {relu(-1.0F, 6.0F, 0.1F), swish, elu, softplus}));
    ASSERT_TRUE(epilogue.has_value());
    EXPECT_EQ(epilogue->text(), "relu>swish>elu>softplus");
    ASSERT_EQ(epilogue->steps[0].attrs.size(), 3u); // lo, slope, hi
    ASSERT_EQ(epilogue->scalars.size(), 6u);
    EXPECT_FLOAT_EQ(epilogue->scalars[0].value, -1.0F);
    EXPECT_FLOAT_EQ(epilogue->scalars[1].value, 0.1F);
    EXPECT_FLOAT_EQ(epilogue->scalars[2].value, 6.0F);
    EXPECT_FLOAT_EQ(epilogue->scalars[3].value, 1.5F);
    EXPECT_FLOAT_EQ(epilogue->scalars[4].value, 0.5F);
    EXPECT_FLOAT_EQ(epilogue->scalars[5].value, 2.0F);
}

TEST(TestJitkcConvEpilogue, ReadsEveryUnaryModeOfTheVocabulary)
{
    for(const auto mode : {PointwiseMode::GELU_FWD,
                           PointwiseMode::GELU_APPROX_TANH_FWD,
                           PointwiseMode::SIGMOID_FWD,
                           PointwiseMode::TANH_FWD,
                           PointwiseMode::ABS,
                           PointwiseMode::NEG,
                           PointwiseMode::EXP,
                           PointwiseMode::LOG,
                           PointwiseMode::SQRT,
                           PointwiseMode::RSQRT,
                           PointwiseMode::RECIPROCAL,
                           PointwiseMode::ERF,
                           PointwiseMode::IDENTITY})
    {
        EXPECT_TRUE(parse(fusedSpecFor(shape2d(), {unary(mode)})).has_value())
            << data_objects::EnumNamePointwiseMode(mode);
    }
}

TEST(TestJitkcConvEpilogue, FindsTheChainWhereverTheConvolutionNodeIsListed)
{
    const auto spec = fusedSpecFor(shape2d(), {bias(), relu()});
    const auto epilogue = parse(spec, nullptr, true);
    ASSERT_TRUE(epilogue.has_value());
    EXPECT_EQ(epilogue->text(), "add>relu");
}

// ---------------------------------------------------------------------------
// One refusal per gated field
// ---------------------------------------------------------------------------

struct RefuseCase
{
    std::string name;
    std::function<FusedGraphSpec()> make;
};

FusedGraphSpec biasRelu()
{
    return fusedSpecFor(shape2d(), {bias(), relu()});
}

std::vector<RefuseCase> refuseCases()
{
    std::vector<RefuseCase> cases;
    cases.push_back({"NodeWithoutAttributes", [] {
                         auto spec = biasRelu();
                         spec.nodes[1].pointwise = false;
                         return spec;
                     }});
    cases.push_back({"MoreThanEightNodes",
                     [] { return fusedSpecFor(shape2d(), std::vector<Step>(9, relu())); }});
    cases.push_back({"In2", [] {
                         auto spec = biasRelu();
                         spec.nodes[1].in2 = operandUid(0);
                         return spec;
                     }});
    cases.push_back({"Axis", [] {
                         auto spec = biasRelu();
                         spec.nodes[1].axis = operandUid(0);
                         return spec;
                     }});
    cases.push_back({"ReluClipOnAnotherMode", [] {
                         auto spec = fusedSpecFor(shape2d(), {unary(PointwiseMode::TANH_FWD)});
                         spec.nodes[0].upperClip = 1.0F;
                         return spec;
                     }});
    cases.push_back({"SwishBetaOnRelu", [] {
                         auto spec = biasRelu();
                         spec.nodes[1].swishBeta = 1.0F;
                         return spec;
                     }});
    cases.push_back(
        {"NanAttribute",
         [] { return fusedSpecFor(shape2d(), {relu(std::numeric_limits<float>::quiet_NaN())}); }});
    cases.push_back({"SoftplusBetaZero", [] {
                         Step step = unary(PointwiseMode::SOFTPLUS_FWD);
                         step.softplusBeta = 0.0F;
                         return fusedSpecFor(shape2d(), {step});
                     }});
    cases.push_back({"ModeOutsideTheVocabulary", [] {
                         return fusedSpecFor(
                             shape2d(), {binary(PointwiseMode::CMP_GT, OperandKind::PER_CHANNEL)});
                     }});
    cases.push_back({"BinaryWithoutIn1", [] {
                         auto spec = biasRelu();
                         spec.nodes[0].in1.reset();
                         return spec;
                     }});
    cases.push_back({"BinaryReadingTheRunningValueTwice", [] {
                         auto spec = biasRelu();
                         spec.nodes[0].in1 = spec.nodes[0].in0;
                         return spec;
                     }});
    cases.push_back({"UnaryWithASecondInput", [] {
                         auto spec = biasRelu();
                         spec.nodes[1].in1 = operandUid(0);
                         return spec;
                     }});
    cases.push_back({"RunningValueFeedsTwoNodes", [] {
                         auto spec = biasRelu();
                         spec.nodes[1].in0 = spec.nodes[0].in0;
                         return spec;
                     }});
    cases.push_back({"IntermediateNotVirtual", [] {
                         auto spec = biasRelu();
                         entryOf(spec, OUT_UID).tensor.isVirtual = false;
                         return spec;
                     }});
    cases.push_back({"IntermediateOtherDims", [] {
                         auto spec = biasRelu();
                         entryOf(spec, OUT_UID).tensor.dims[2] += 1;
                         return spec;
                     }});
    cases.push_back({"IntermediateNotFloat", [] {
                         auto spec = biasRelu();
                         entryOf(spec, OUT_UID).tensor.dataType = DataType::INT32;
                         return spec;
                     }});
    cases.push_back({"OperandVirtual", [] {
                         auto spec = biasRelu();
                         entryOf(spec, operandUid(0)).tensor.isVirtual = true;
                         return spec;
                     }});
    cases.push_back({"OperandRagged", [] {
                         auto spec = biasRelu();
                         entryOf(spec, operandUid(0)).tensor.raggedOffsetMultiplier = 2;
                         return spec;
                     }});
    cases.push_back({"OperandOtherRank", [] {
                         auto spec = biasRelu();
                         auto& t = entryOf(spec, operandUid(0)).tensor;
                         t.dims.pop_back();
                         t.strides.pop_back();
                         return spec;
                     }});
    cases.push_back({"OperandNotFloat", [] {
                         auto spec = biasRelu();
                         entryOf(spec, operandUid(0)).tensor.dataType = DataType::INT32;
                         return spec;
                     }});
    cases.push_back({"OperandUnderAligned", [] {
                         auto spec = biasRelu();
                         entryOf(spec, operandUid(0)).tensor.alignment = 2;
                         return spec;
                     }});
    cases.push_back({"OperandNegativeStride", [] {
                         auto spec = biasRelu();
                         entryOf(spec, operandUid(0)).tensor.strides[1] = -1;
                         return spec;
                     }});
    cases.push_back({"OperandBroadcastPattern", [] {
                         auto spec = biasRelu();
                         auto& t = entryOf(spec, operandUid(0)).tensor;
                         t.dims[2] = spec.conv.y.dims[2]; // [1, K, H, 1]
                         t.strides = jitkc_conv_test::packedStrides(t.dims, false);
                         return spec;
                     }});
    cases.push_back({"RuntimeOperandNotScalar", [] {
                         auto spec = biasRelu();
                         entryOf(spec, operandUid(0)).tensor.runtimePassByValue = true;
                         return spec;
                     }});
    cases.push_back({"PointwiseComputeType", [] {
                         auto spec = biasRelu();
                         spec.nodes[1].compute = DataType::INT32;
                         return spec;
                     }});
    cases.push_back({"PointwiseHalfComputeOverFloatData", [] {
                         auto spec = biasRelu();
                         spec.nodes[1].compute = DataType::HALF;
                         return spec;
                     }});
    cases.push_back({"MoreThanFourOperands",
                     [] { return fusedSpecFor(shape2d(), std::vector<Step>(5, bias())); }});
    cases.push_back({"ChainWritesATensorOfTheChain", [] {
                         auto spec = biasRelu();
                         spec.nodes[1].out = spec.nodes[0].out;
                         return spec;
                     }});
    return cases;
}

class TestJitkcConvEpilogueRefuses : public ::testing::TestWithParam<RefuseCase>
{
};

TEST_P(TestJitkcConvEpilogueRefuses, OneField)
{
    std::string why;
    EXPECT_FALSE(parse(GetParam().make(), &why).has_value());
    EXPECT_FALSE(why.empty());
}

INSTANTIATE_TEST_SUITE_P(Fields,
                         TestJitkcConvEpilogueRefuses,
                         ::testing::ValuesIn(refuseCases()),
                         [](const auto& info) { return info.param.name; });

// ---------------------------------------------------------------------------
// The fusion request for a kernel hook
// ---------------------------------------------------------------------------

TEST(TestJitkcConvEpilogueRequest, BiasReluOnTheNaiveHook)
{
    const auto epilogue = parse(fusedSpecFor(shape2d(), {bias(), relu()}));
    ASSERT_TRUE(epilogue.has_value());
    EXPECT_EQ(jitkc_conv::fusionRequest(*epilogue),
              R"({"schema":"jitkc.fusion/v0","params":[{"name":"t0","type":"ptr<f32,global>"}],)"
              R"("hooks":{"y":[{"op":"add","rhs":{"param":"t0","index":["k"],"strides":[1]}},)"
              R"({"op":"relu"}]}})");
}

TEST(TestJitkcConvEpilogueRequest, AResidualIndexesEveryHookCoordinateByStrideParams)
{
    const auto epilogue = parse(fusedSpecFor(shape2d(), {residual(DataType::BFLOAT16)}));
    ASSERT_TRUE(epilogue.has_value());
    jitkc_conv::EpilogueHook hook;
    hook.name = "c";
    hook.coords = {"n", "k", "d", "h", "w"};
    hook.strideType = "i32";
    EXPECT_EQ(jitkc_conv::fusionRequest(*epilogue, hook),
              R"({"schema":"jitkc.fusion/v0","params":[{"name":"t0","type":"ptr<bf16,global>"},)"
              R"({"name":"t0_sn","type":"i32"},{"name":"t0_sk","type":"i32"},)"
              R"({"name":"t0_sd","type":"i32"},{"name":"t0_sh","type":"i32"},)"
              R"({"name":"t0_sw","type":"i32"}],"hooks":{"c":[{"op":"add","rhs":{"param":"t0",)"
              R"("index":["n","k","d","h","w"],"strides":["t0_sn","t0_sk","t0_sd","t0_sh",)"
              R"("t0_sw"]}}]}})");
}

TEST(TestJitkcConvEpilogueRequest, AnEpilogueLaunchWithItsOwnHookIsRequestedThere)
{
    // A split plan: the main kernel, then a reduce whose hook has other coordinates and i32
    // strides; only the reduce writes y. A sliced one: two launches at the engine's hook.
    const auto epilogue = parse(fusedSpecFor(shape2d(), {residual(DataType::BFLOAT16)}));
    ASSERT_TRUE(epilogue.has_value());
    jitkc_conv::EpilogueHook engine;
    engine.strideType = "i32";
    jitkc_conv::EpilogueHook reduce;
    reduce.name = "o";
    reduce.coords = {"i0", "i1", "i2", "i3", "i4"};
    reduce.strideType = "i32";
    jitkc_conv::ConvPlan split;
    split.launches.resize(2);
    split.epilogueLaunches = {{1, 0, reduce}};
    const auto parts = jitkc_conv::launchEpilogues(split, *epilogue, engine);
    ASSERT_EQ(parts.size(), 2u);
    EXPECT_FALSE(parts[0].applies);
    EXPECT_EQ(parts[0].fusion, "");
    EXPECT_TRUE(parts[1].applies);
    EXPECT_EQ(parts[1].hook.name, "o");
    EXPECT_EQ(parts[1].hook.coords, reduce.coords);
    EXPECT_EQ(parts[1].fusion, jitkc_conv::fusionRequest(*epilogue, reduce));
    EXPECT_NE(parts[1].fusion.find(R"("hooks":{"o":)"), std::string::npos) << parts[1].fusion;
    EXPECT_NE(parts[1].fusion.find(R"("index":["i0","i1","i2","i3","i4"])"), std::string::npos)
        << parts[1].fusion;

    jitkc_conv::ConvPlan sliced;
    sliced.launches.resize(2);
    sliced.epilogueLaunches = {{0, 0}, {1, 4}};
    const auto slices = jitkc_conv::launchEpilogues(sliced, *epilogue, engine);
    ASSERT_EQ(slices.size(), 2u);
    for(const auto& part : slices)
    {
        EXPECT_TRUE(part.applies);
        EXPECT_EQ(part.hook.name, "y");
        EXPECT_EQ(part.fusion, jitkc_conv::fusionRequest(*epilogue, engine));
    }
    EXPECT_EQ(slices[1].firstImage, 4);

    // No epilogue in the graph: no launch applies one.
    const auto none = jitkc_conv::launchEpilogues(split, ConvEpilogue{}, engine);
    EXPECT_FALSE(none[1].applies);
    EXPECT_EQ(none[1].firstImage, 0);
    EXPECT_EQ(none[1].fusion, "");
}

TEST(TestJitkcConvEpilogueRequest, ValuesAndAttributesAreParamsNotConstants)
{
    auto sub = binary(PointwiseMode::SUB, OperandKind::CONSTANT);
    sub.value = 3.0F;
    sub.operandFirst = true;
    const auto epilogue = parse(fusedSpecFor(shape2d(), {sub, relu(0.0F, 6.0F)}));
    ASSERT_TRUE(epilogue.has_value());
    EXPECT_EQ(jitkc_conv::fusionRequest(*epilogue),
              R"({"schema":"jitkc.fusion/v0","params":[{"name":"s0","type":"f32"},)"
              R"({"name":"s1","type":"f32"}],"hooks":{"y":[{"op":"sub","rhs":{"param":"s0"},)"
              R"("reverse":true},{"op":"relu","hi":{"param":"s1"}}]}})");
}

// ---------------------------------------------------------------------------
// The forward parse with an epilogue
// ---------------------------------------------------------------------------

TEST(TestJitkcConvEpilogueProblem, TheForwardParseTakesAFusedGraphOnlyWhenAsked)
{
    const auto spec = fusedSpecFor(shape2d(true), {bias(), relu()});
    const GraphFixture fixture(buildFusedGraph(spec));
    std::string why;
    EXPECT_FALSE(
        jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD, &why).has_value());
    const auto problem
        = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD, &why, true);
    ASSERT_TRUE(problem.has_value()) << why;
    EXPECT_EQ(problem->operands.y, outputUid(2));
    EXPECT_EQ(problem->epilogue.text(), "add>relu");
    // The written tensor is the chain's output: its strides are y's.
    EXPECT_EQ(problem->yStrides[1], 1); // channels-last
}

TEST(TestJitkcConvEpilogueProblem, AnUnfusedGraphParsesAlikeEitherWay)
{
    const auto spec = jitkc_conv_test::specFor(shape2d(), ConvDirection::FORWARD);
    const GraphFixture fixture(jitkc_conv_test::buildGraph(spec));
    const auto plain = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD);
    const auto fused
        = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD, nullptr, true);
    ASSERT_TRUE(plain.has_value());
    ASSERT_TRUE(fused.has_value());
    EXPECT_TRUE(fused->epilogue.empty());
    EXPECT_EQ(plain->operands.y, fused->operands.y);
}

TEST(TestJitkcConvEpilogueProblem, BackwardDirectionsNeverTakeAnEpilogue)
{
    const auto spec = fusedSpecFor(shape2d(), {relu()});
    const GraphFixture fixture(buildFusedGraph(spec));
    for(const auto direction : {ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
    {
        EXPECT_FALSE(
            jitkc_conv::parseConvProblem(fixture.context(), direction, nullptr, true).has_value());
    }
}

TEST(TestJitkcConvEpilogueProblem, AFusedGraphsOutputIsCheckedAsTheConvolutionsY)
{
    auto spec = fusedSpecFor(shape2d(), {relu()});
    entryOf(spec, outputUid(1)).tensor.dataType = DataType::HALF; // x and w are f32
    const GraphFixture fixture(buildFusedGraph(spec));
    EXPECT_FALSE(
        jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD, nullptr, true)
            .has_value());
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
