// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <iterator>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/PointwiseRules.hpp>

using namespace hipdnn_test_sdk::utilities::reference_rules;
using namespace hipdnn_flatbuffers_sdk::data_objects;

namespace
{

// in0, in1, in2, out, compute
using Tuple = std::tuple<DataType, DataType, DataType, DataType, DataType>;

constexpr DataType NONE = DataType::UNSET;

const std::vector<DataType>& floatStorage()
{
    static const std::vector<DataType> s_types = {DataType::FLOAT,
                                                  DataType::DOUBLE,
                                                  DataType::HALF,
                                                  DataType::BFLOAT16,
                                                  DataType::FP8_E4M3,
                                                  DataType::FP8_E5M2,
                                                  DataType::FP8_E4M3_FNUZ,
                                                  DataType::FP8_E5M2_FNUZ};
    return s_types;
}

const std::vector<DataType>& genIndexStorage()
{
    static const std::vector<DataType> s_types = []() {
        auto types = floatStorage();
        types.push_back(DataType::INT32);
        return types;
    }();
    return s_types;
}

const std::vector<DataType>& allComputeTypes()
{
    static const std::vector<DataType> s_types
        = {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16};
    return s_types;
}

const std::vector<DataType>& genIndexComputeTypes()
{
    static const std::vector<DataType> s_types = []() {
        auto types = allComputeTypes();
        types.push_back(DataType::INT32);
        return types;
    }();
    return s_types;
}

const std::vector<DataType>& wideComputeTypes()
{
    static const std::vector<DataType> s_types = {DataType::FLOAT, DataType::DOUBLE};
    return s_types;
}

// The tuples of `mode` the rule accepts. A tensor a mode does not take is only probed as UNSET
// (a unary mode ignores in1 and in2, a binary one in2: see TheRuleIgnoresTensorsAMode...).
std::set<Tuple> acceptedTuples(PointwiseMode mode)
{
    // The arity ternaries below need one container type for both branches.
    const auto& values = EnumValuesDataType();
    const std::vector<DataType> types(std::begin(values), std::end(values));
    const int arity = pointwiseArity(mode);
    const std::vector<DataType> unused = {NONE};
    const auto& in1Types = arity >= 2 ? types : unused;
    const auto& in2Types = arity >= 3 ? types : unused;

    std::set<Tuple> accepted;
    for(const auto in0 : types)
    {
        for(const auto in1 : in1Types)
        {
            for(const auto in2 : in2Types)
            {
                for(const auto out : types)
                {
                    for(const auto compute : types)
                    {
                        if(acceptsPointwise(mode, {in0, in1, in2, out, compute}))
                        {
                            accepted.emplace(in0, in1, in2, out, compute);
                        }
                    }
                }
            }
        }
    }
    return accepted;
}

// Every in0 -> out pair of floating-point storage, for each of `computes`.
std::set<Tuple> unaryFloatTuples(const std::vector<DataType>& computes)
{
    std::set<Tuple> tuples;
    for(const auto in0 : floatStorage())
    {
        for(const auto out : floatStorage())
        {
            for(const auto compute : computes)
            {
                tuples.emplace(in0, NONE, NONE, out, compute);
            }
        }
    }
    return tuples;
}

std::set<Tuple> binaryFloatTuples(const std::vector<DataType>& computes)
{
    std::set<Tuple> tuples;
    for(const auto in0 : floatStorage())
    {
        for(const auto in1 : floatStorage())
        {
            for(const auto out : floatStorage())
            {
                for(const auto compute : computes)
                {
                    tuples.emplace(in0, in1, NONE, out, compute);
                }
            }
        }
    }
    return tuples;
}

flatbuffers::FlatBufferBuilder pointwiseGraph(
    PointwiseMode mode, DataType in0, DataType in1, DataType in2, DataType out, DataType compute)
{
    const std::vector<int64_t> dims = {1, 2, 3, 4};
    const std::vector<int64_t> strides = {24, 12, 4, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder, 1, "in0", in0, &strides, &dims));
    tensors.push_back(CreateTensorAttributesDirect(builder, 2, "out", out, &strides, &dims));
    flatbuffers::Optional<int64_t> in1Uid = flatbuffers::nullopt;
    if(in1 != NONE)
    {
        tensors.push_back(CreateTensorAttributesDirect(builder, 3, "in1", in1, &strides, &dims));
        in1Uid = 3;
    }
    flatbuffers::Optional<int64_t> in2Uid = flatbuffers::nullopt;
    if(in2 != NONE)
    {
        tensors.push_back(CreateTensorAttributesDirect(builder, 4, "in2", in2, &strides, &dims));
        in2Uid = 4;
    }
    const auto attributes = CreatePointwiseAttributes(builder,
                                                      mode,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      1,
                                                      in1Uid,
                                                      in2Uid,
                                                      2);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        builder, "pointwise", compute, NodeAttributes::PointwiseAttributes, attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "rules", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
    return builder;
}

} // namespace

// The sets below are a contract: a change here changes what the CPU and GPU references grade.

TEST(TestPointwiseRules, ArithmeticUnaryAcceptsFloatStorageInAnyCombination)
{
    // ABS computes in any reference compute type, and has no integer form.
    EXPECT_EQ(acceptedTuples(PointwiseMode::ABS), unaryFloatTuples(allComputeTypes()));
    EXPECT_EQ(acceptedTuples(PointwiseMode::NEG), unaryFloatTuples(allComputeTypes()));
}

TEST(TestPointwiseRules, ArithmeticUnaryAcceptsIntegerStorageOnlyForRelu)
{
    // Integers compute in FLOAT or DOUBLE, never in a 16-bit type.
    std::set<Tuple> expected = unaryFloatTuples(allComputeTypes());
    for(const auto compute : wideComputeTypes())
    {
        expected.emplace(DataType::INT32, NONE, NONE, DataType::INT32, compute);
    }
    EXPECT_EQ(acceptedTuples(PointwiseMode::RELU_FWD), expected);
}

TEST(TestPointwiseRules, ArithmeticUnaryNeedsWideComputeWhereTheDeviceHasNoNarrowOverload)
{
    for(const auto mode : {PointwiseMode::GELU_FWD,
                           PointwiseMode::LOG,
                           PointwiseMode::SQRT,
                           PointwiseMode::RSQRT,
                           PointwiseMode::SIN,
                           PointwiseMode::TAN,
                           PointwiseMode::ERF,
                           PointwiseMode::CEIL,
                           PointwiseMode::FLOOR})
    {
        EXPECT_FALSE(acceptsNarrowCompute(mode)) << EnumNamePointwiseMode(mode);
        EXPECT_EQ(acceptedTuples(mode), unaryFloatTuples(wideComputeTypes()))
            << EnumNamePointwiseMode(mode);
    }
    for(const auto mode : {PointwiseMode::IDENTITY,
                           PointwiseMode::SIGMOID_FWD,
                           PointwiseMode::TANH_FWD,
                           PointwiseMode::SWISH_FWD,
                           PointwiseMode::EXP,
                           PointwiseMode::RECIPROCAL,
                           PointwiseMode::GELU_APPROX_TANH_FWD,
                           PointwiseMode::ELU_FWD,
                           PointwiseMode::SOFTPLUS_FWD})
    {
        EXPECT_TRUE(acceptsNarrowCompute(mode)) << EnumNamePointwiseMode(mode);
        EXPECT_EQ(acceptedTuples(mode), unaryFloatTuples(allComputeTypes()))
            << EnumNamePointwiseMode(mode);
    }
}

TEST(TestPointwiseRules, ArithmeticBinaryAcceptsFloatStorageInAnyCombination)
{
    // DIV and the backward modes have no integer form; every binary mode computes narrow.
    for(const auto mode : {PointwiseMode::DIV,
                           PointwiseMode::ADD_SQUARE,
                           PointwiseMode::RELU_BWD,
                           PointwiseMode::SIGMOID_BWD,
                           PointwiseMode::GELU_BWD,
                           PointwiseMode::SOFTPLUS_BWD})
    {
        EXPECT_EQ(acceptedTuples(mode), binaryFloatTuples(allComputeTypes()))
            << EnumNamePointwiseMode(mode);
    }
}

TEST(TestPointwiseRules, ArithmeticBinaryAcceptsIntegerStorageForTheArithmeticModes)
{
    std::set<Tuple> expected = binaryFloatTuples(allComputeTypes());
    for(const auto compute : wideComputeTypes())
    {
        expected.emplace(DataType::INT32, DataType::INT32, NONE, DataType::INT32, compute);
    }
    for(const auto mode : {PointwiseMode::ADD,
                           PointwiseMode::SUB,
                           PointwiseMode::MUL,
                           PointwiseMode::MAX_OP,
                           PointwiseMode::MIN_OP})
    {
        EXPECT_EQ(acceptedTuples(mode), expected) << EnumNamePointwiseMode(mode);
    }
}

TEST(TestPointwiseRules, ComparisonYieldsBooleanFromFloatPairsOrIntegerPairs)
{
    std::set<Tuple> expected;
    for(const auto in0 : floatStorage())
    {
        for(const auto in1 : floatStorage())
        {
            for(const auto compute : allComputeTypes())
            {
                expected.emplace(in0, in1, NONE, DataType::BOOLEAN, compute);
            }
        }
    }
    for(const auto compute : wideComputeTypes())
    {
        expected.emplace(DataType::INT32, DataType::INT32, NONE, DataType::BOOLEAN, compute);
    }

    for(const auto mode : {PointwiseMode::CMP_EQ,
                           PointwiseMode::CMP_NEQ,
                           PointwiseMode::CMP_GT,
                           PointwiseMode::CMP_GE,
                           PointwiseMode::CMP_LT,
                           PointwiseMode::CMP_LE})
    {
        EXPECT_EQ(acceptedTuples(mode), expected) << EnumNamePointwiseMode(mode);
    }
}

TEST(TestPointwiseRules, LogicalModesAreBooleanThroughout)
{
    std::set<Tuple> binary;
    std::set<Tuple> unary;
    for(const auto compute : allComputeTypes())
    {
        binary.emplace(DataType::BOOLEAN, DataType::BOOLEAN, NONE, DataType::BOOLEAN, compute);
        unary.emplace(DataType::BOOLEAN, NONE, NONE, DataType::BOOLEAN, compute);
    }
    EXPECT_EQ(acceptedTuples(PointwiseMode::LOGICAL_AND), binary);
    EXPECT_EQ(acceptedTuples(PointwiseMode::LOGICAL_OR), binary);
    EXPECT_EQ(acceptedTuples(PointwiseMode::LOGICAL_NOT), unary);
}

TEST(TestPointwiseRules, GenIndexWritesIntegerIndicesShapedLikeAFloatInput)
{
    std::set<Tuple> expected;
    for(const auto in0 : genIndexStorage())
    {
        for(const auto compute : genIndexComputeTypes())
        {
            expected.emplace(in0, NONE, NONE, DataType::INT32, compute);
        }
    }
    EXPECT_EQ(acceptedTuples(PointwiseMode::GEN_INDEX), expected);
}

TEST(TestPointwiseRules, BinarySelectTakesOneDataTypeAndABooleanMask)
{
    std::vector<DataType> selected = floatStorage();
    selected.push_back(DataType::INT32);
    selected.push_back(DataType::BOOLEAN);

    std::set<Tuple> expected;
    for(const auto type : selected)
    {
        for(const auto compute : allComputeTypes())
        {
            expected.emplace(type, type, DataType::BOOLEAN, type, compute);
        }
    }
    EXPECT_EQ(acceptedTuples(PointwiseMode::BINARY_SELECT), expected);
}

TEST(TestPointwiseRules, TheRuleIgnoresTensorsAModeDoesNotTake)
{
    const auto f = DataType::FLOAT;
    // A unary mode ignores in1 and in2, a binary mode in2.
    EXPECT_TRUE(
        acceptsPointwise(PointwiseMode::ABS, {f, DataType::BOOLEAN, DataType::INT32, f, f}));
    EXPECT_TRUE(acceptsPointwise(PointwiseMode::ADD, {f, f, DataType::INT32, f, f}));
    EXPECT_TRUE(
        acceptsPointwise(PointwiseMode::CMP_GT, {f, f, DataType::INT32, DataType::BOOLEAN, f}));
    // but a binary mode needs its second tensor and a select its mask
    EXPECT_FALSE(acceptsPointwise(PointwiseMode::ADD, {f, NONE, NONE, f, f}));
    EXPECT_FALSE(acceptsPointwise(PointwiseMode::BINARY_SELECT, {f, f, NONE, f, f}));
}

TEST(TestPointwiseRules, EveryModeHasAClass)
{
    for(const auto mode : EnumValuesPointwiseMode())
    {
        if(mode == PointwiseMode::UNSET)
        {
            EXPECT_EQ(pointwiseArity(mode), 0);
            EXPECT_EQ(pointwiseModeClass(mode), PointwiseModeClass::UNSUPPORTED);
            EXPECT_TRUE(acceptedTuples(mode).empty());
            continue;
        }
        EXPECT_NE(pointwiseArity(mode), 0) << EnumNamePointwiseMode(mode);
        EXPECT_NE(pointwiseModeClass(mode), PointwiseModeClass::UNSUPPORTED)
            << EnumNamePointwiseMode(mode);
    }

    EXPECT_EQ(pointwiseModeClass(PointwiseMode::CMP_GT), PointwiseModeClass::COMPARISON);
    EXPECT_EQ(pointwiseModeClass(PointwiseMode::LOGICAL_NOT), PointwiseModeClass::LOGICAL);
    EXPECT_EQ(pointwiseModeClass(PointwiseMode::GEN_INDEX), PointwiseModeClass::GEN_INDEX);
    EXPECT_EQ(pointwiseModeClass(PointwiseMode::BINARY_SELECT), PointwiseModeClass::SELECT);
    EXPECT_EQ(pointwiseModeClass(PointwiseMode::ADD), PointwiseModeClass::ARITHMETIC);
    EXPECT_EQ(pointwiseModeClass(PointwiseMode::RELU_FWD), PointwiseModeClass::ARITHMETIC);
    EXPECT_EQ(pointwiseArity(PointwiseMode::GEN_INDEX), 1);
    EXPECT_EQ(pointwiseArity(PointwiseMode::ABS), 1);
    EXPECT_EQ(pointwiseArity(PointwiseMode::ADD), 2);
    EXPECT_EQ(pointwiseArity(PointwiseMode::BINARY_SELECT), 3);
}

TEST(TestPointwiseRules, DataTypesReadsEveryRoleAndMapsAbsentTensorsToUnset)
{
    const auto ternary = pointwiseGraph(PointwiseMode::BINARY_SELECT,
                                        DataType::HALF,
                                        DataType::BFLOAT16,
                                        DataType::BOOLEAN,
                                        DataType::DOUBLE,
                                        DataType::FLOAT);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper ternaryWrap(
        ternary.GetBufferPointer(), ternary.GetSize());
    const auto types = pointwiseDataTypes(ternaryWrap.getNode(0), ternaryWrap.getTensorMap());
    EXPECT_EQ(types.in0, DataType::HALF);
    EXPECT_EQ(types.in1, DataType::BFLOAT16);
    EXPECT_EQ(types.in2, DataType::BOOLEAN);
    EXPECT_EQ(types.out, DataType::DOUBLE);
    EXPECT_EQ(types.compute, DataType::FLOAT);

    const auto unary = pointwiseGraph(
        PointwiseMode::ABS, DataType::FLOAT, NONE, NONE, DataType::HALF, DataType::DOUBLE);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper unaryWrap(
        unary.GetBufferPointer(), unary.GetSize());
    const auto unaryTypes = pointwiseDataTypes(unaryWrap.getNode(0), unaryWrap.getTensorMap());
    EXPECT_EQ(unaryTypes.in0, DataType::FLOAT);
    EXPECT_EQ(unaryTypes.in1, NONE);
    EXPECT_EQ(unaryTypes.in2, NONE);
    EXPECT_EQ(unaryTypes.out, DataType::HALF);
    EXPECT_EQ(unaryTypes.compute, DataType::DOUBLE);
}

TEST(TestPointwiseRules, DataTypesThrowsForAMissingTensorOrAnotherOperation)
{
    const auto graph = pointwiseGraph(PointwiseMode::ADD,
                                      DataType::FLOAT,
                                      DataType::FLOAT,
                                      NONE,
                                      DataType::FLOAT,
                                      DataType::FLOAT);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrap(graph.GetBufferPointer(),
                                                                          graph.GetSize());
    for(const int64_t uid : {1, 2, 3})
    {
        auto withoutTensor = wrap.getTensorMap();
        withoutTensor.erase(uid);
        EXPECT_THROW(pointwiseDataTypes(wrap.getNode(0), withoutTensor), std::invalid_argument)
            << "tensor " << uid;
    }

    flatbuffers::FlatBufferBuilder builder;
    const std::vector<flatbuffers::Offset<TensorAttributes>> noTensors;
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        builder, "other", DataType::FLOAT, NodeAttributes::NONE, flatbuffers::Offset<void>()));
    builder.Finish(CreateGraphDirect(
        builder, "other", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &noTensors, &nodes));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper otherWrap(
        builder.GetBufferPointer(), builder.GetSize());
    EXPECT_THROW(pointwiseDataTypes(otherWrap.getNode(0), otherWrap.getTensorMap()),
                 std::invalid_argument);
}
