// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <set>
#include <string>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/RaggedSdpaGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/RaggedSdpaTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/SdpaDataTypeTestGraphs.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/SdpaRaggedFwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/SdpaRules.hpp>

#include "ReferenceDataTypeTestUtils.hpp"
#include "harness/gpu-graph-executor/detail/GpuSdpaRaggedFwdPlan.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::test_utils::reference_types;
using hipdnn_integration_tests::gpu_graph_executor::detail::GpuSdpaRaggedFwdPlanBuilder;
using hipdnn_test_sdk::detail::SdpaRaggedFwdPlanBuilder;
using hipdnn_test_sdk::utilities::createRaggedSdpaFwdGraph;
using hipdnn_test_sdk::utilities::raggedDims;
using hipdnn_test_sdk::utilities::RaggedSdpaFwdGraphOptions;
using hipdnn_test_sdk::utilities::reference_rules::acceptsSdpaBwd;
using hipdnn_test_sdk::utilities::reference_rules::acceptsSdpaFwd;
using hipdnn_test_sdk::utilities::reference_rules::acceptsSdpaRaggedFwd;
using hipdnn_test_sdk::utilities::reference_rules::SdpaBwdDataTypes;
using hipdnn_test_sdk::utilities::reference_rules::SdpaFwdDataTypes;
namespace graphs = hipdnn_test_sdk::utilities::sdpa_type_test;

namespace
{

// A sample of the types a graph can name that a reference could plausibly be asked about: the
// float types, an integer type, two fp8 types (OCP and FNUZ) and UNSET. The rule test covers every
// enumerator.
const std::vector<DataType>& inputTypes()
{
    static const std::vector<DataType> s_types = {DataType::UNSET,
                                                  DataType::FLOAT,
                                                  DataType::HALF,
                                                  DataType::BFLOAT16,
                                                  DataType::DOUBLE,
                                                  DataType::INT8,
                                                  DataType::FP8_E4M3,
                                                  DataType::FP8_E5M2_FNUZ};
    return s_types;
}

const std::vector<DataType>& sharedKeyValueTypes()
{
    static const std::vector<DataType> s_types
        = {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16, DataType::FP8_E4M3};
    return s_types;
}

const std::vector<DataType>& maskTypes()
{
    static const std::vector<DataType> s_types
        = {DataType::UNSET, DataType::FLOAT, DataType::HALF, DataType::BFLOAT16, DataType::INT8};
    return s_types;
}

const std::vector<DataType>& computeTypes()
{
    static const std::vector<DataType> s_types = {DataType::FLOAT, DataType::UNSET};
    return s_types;
}

} // namespace

// Both executors accept a dense SDPA forward graph exactly when the shared rule accepts its data
// types, so neither can drift from the other or from the rule. A combination is (q, k = v, o, mask,
// compute); the node's compute type does not matter.
TEST(TestGpuSdpaDataTypeParity, FwdBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {inputTypes(), sharedKeyValueTypes(), inputTypes(), maskTypes(), computeTypes()},
        [](const TypeCombo& combo) {
            return graphs::makeSdpaFwdTypeGraph(
                {combo[0], combo[1], combo[1], combo[2], combo[3], combo[4]});
        },
        [](const TypeCombo& combo) {
            return acceptsSdpaFwd({combo[0], combo[1], combo[1], combo[2], combo[3], combo[4]});
        });

    // The probe reaches the accepted set, not only declines: q = k = v in four types, O in five
    // (FLOAT, HALF, BFLOAT16, two fp8 types), a mask of three types or none, two compute types.
    EXPECT_EQ(accepted, 4U * 5U * 4U * 2U);
}

// The attention sink of a forward graph: absent, or of any probed type, with Q in four types. Both
// executors accept it exactly when the rule does: FLOAT, or Q's own type for a 16-bit or FLOAT Q.
TEST(TestGpuSdpaDataTypeParity, FwdSinkBothExecutorsFollowRule)
{
    const std::vector<DataType> sinkTypes = {DataType::UNSET,
                                             DataType::FLOAT,
                                             DataType::HALF,
                                             DataType::BFLOAT16,
                                             DataType::DOUBLE,
                                             DataType::INT8,
                                             DataType::FP8_E4M3};
    const auto types = [](const TypeCombo& c) {
        return SdpaFwdDataTypes{c[0], c[0], c[0], DataType::BFLOAT16, DataType::UNSET, c[2], c[1]};
    };
    const auto accepted = expectExecutorsFollowRule(
        {sharedKeyValueTypes(), sinkTypes, computeTypes()},
        [&](const TypeCombo& combo) { return graphs::makeSdpaFwdTypeGraph(types(combo)); },
        [&](const TypeCombo& combo) { return acceptsSdpaFwd(types(combo)); });

    // FLOAT Q: no sink or FLOAT; HALF and BFLOAT16 Q: no sink, FLOAT or its own type; fp8 Q: no
    // sink or FLOAT; two compute types.
    EXPECT_EQ(accepted, (2U + 3U + 3U + 2U) * 2U);
}

// The same for a backward graph with a sink and a sink gradient. A combination is (q = every
// operand, sink, dSink). The gradient needs a sink and has its type.
TEST(TestGpuSdpaDataTypeParity, BwdSinkBothExecutorsFollowRule)
{
    const std::vector<DataType> qTypes
        = {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16, DataType::FP8_E4M3};
    const std::vector<DataType> sinkTypes
        = {DataType::UNSET, DataType::FLOAT, DataType::HALF, DataType::BFLOAT16};
    const std::vector<DataType> dSinkTypes
        = {DataType::UNSET, DataType::FLOAT, DataType::HALF, DataType::BFLOAT16, DataType::INT8};
    const auto types = [](const TypeCombo& c) {
        return SdpaBwdDataTypes{c[0],
                                c[0],
                                c[0],
                                c[0],
                                c[0],
                                c[0],
                                c[0],
                                c[0],
                                DataType::UNSET,
                                DataType::UNSET,
                                DataType::FLOAT,
                                c[1],
                                c[2]};
    };
    const auto accepted = expectExecutorsFollowRule(
        {qTypes, sinkTypes, dSinkTypes},
        [&](const TypeCombo& combo) { return graphs::makeSdpaBwdTypeGraph(types(combo)); },
        [&](const TypeCombo& combo) { return acceptsSdpaBwd(types(combo)); });

    // FLOAT Q: no sink, FLOAT sink with no gradient or FLOAT; HALF and BFLOAT16 Q: the same, and
    // a sink of Q's own type with no gradient or the same; fp8 Q: none.
    EXPECT_EQ(accepted, size_t{3 + 5 + 5});
}

// Both executors accept a backward graph exactly when the rule does. A combination is (q = k = v,
// O, dO, dQ = dK = dV, mask, dBias, compute); the gradients and the bias gradient take their own
// types.
TEST(TestGpuSdpaDataTypeParity, BwdBothExecutorsFollowRule)
{
    const std::vector<DataType> qTypes = {
        DataType::UNSET, DataType::FLOAT, DataType::BFLOAT16, DataType::FP8_E4M3, DataType::INT8};
    const std::vector<DataType> oTypes = {DataType::FLOAT, DataType::HALF, DataType::DOUBLE};
    const std::vector<DataType> dOTypes = {DataType::FLOAT, DataType::BFLOAT16};
    const std::vector<DataType> gradientTypes
        = {DataType::UNSET, DataType::FLOAT, DataType::HALF, DataType::FP8_E5M2};
    const std::vector<DataType> biasMaskTypes
        = {DataType::UNSET, DataType::FLOAT, DataType::BFLOAT16, DataType::INT8};
    const std::vector<DataType> biasGradientTypes
        = {DataType::UNSET, DataType::FLOAT, DataType::BFLOAT16};

    const auto types = [](const TypeCombo& c) {
        return SdpaBwdDataTypes{c[0], c[0], c[0], c[1], c[2], c[3], c[3], c[3], c[4], c[5], c[6]};
    };
    const auto accepted = expectExecutorsFollowRule(
        {qTypes, oTypes, dOTypes, gradientTypes, biasMaskTypes, biasGradientTypes, computeTypes()},
        [&](const TypeCombo& combo) { return graphs::makeSdpaBwdTypeGraph(types(combo)); },
        [&](const TypeCombo& combo) { return acceptsSdpaBwd(types(combo)); });

    // q in two types, O in two, dO in two, gradients in two, and five (mask, dBias) pairs: none,
    // FLOAT with none or FLOAT, BFLOAT16 with none or BFLOAT16; two compute types.
    EXPECT_EQ(accepted, 2U * 2U * 2U * 2U * 5U * 2U);
}

// The native ragged builders accept a ragged graph exactly when acceptsSdpaRaggedFwd does. The
// executors cannot show this: a ragged graph the native plan declines still runs through the
// dense rewrite, so a builder is asked directly. A combination is (q = k = v, o).
TEST(TestGpuSdpaDataTypeParity, RaggedFwdBothBuildersFollowRule)
{
    const SdpaRaggedFwdPlanBuilder cpuBuilder;
    const GpuSdpaRaggedFwdPlanBuilder gpuBuilder;
    const std::vector<DataType> oTypes = {DataType::FLOAT,
                                          DataType::HALF,
                                          DataType::BFLOAT16,
                                          DataType::DOUBLE,
                                          DataType::INT8,
                                          DataType::FP8_E4M3};

    const auto dims = raggedDims(1, 8, 2, 16);
    size_t accepted = 0;
    for(const auto q : inputTypes())
    {
        for(const auto o : oTypes)
        {
            RaggedSdpaFwdGraphOptions options;
            options.oDataType = o;
            const auto graph = createRaggedSdpaFwdGraph(
                1, 2, 3, 4, 20, 21, /*batch=*/1, dims, dims, dims, dims, q, options);
            const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
                graph.GetBufferPointer(), graph.GetSize());

            const bool expected
                = acceptsSdpaRaggedFwd({q, q, q, o, DataType::UNSET, DataType::FLOAT});
            accepted += expected ? 1 : 0;
            EXPECT_EQ(cpuBuilder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()), expected)
                << "CPU " << describe({q, o});
            EXPECT_EQ(gpuBuilder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()), expected)
                << "GPU " << describe({q, o});
        }
    }
    // BFLOAT16 in and out; fp8 E4M3 in with BFLOAT16 out.
    EXPECT_EQ(accepted, 2U);
}

namespace
{

// The tolerance of an output in `type`: both references convert the same float accumulation to
// the type, so they differ only where the two accumulation orders round across a step of the
// type.
AgreementOptions sdpaAgreementOptions(DataType outputType)
{
    AgreementOptions options;
    options.low = -1.0;
    options.high = 1.0;
    switch(outputType)
    {
    case DataType::HALF:
        options.atol = 1e-3;
        options.rtol = 3e-3;
        break;
    case DataType::BFLOAT16:
        options.atol = 2e-3;
        options.rtol = 1.5e-2;
        break;
    case DataType::FP8_E4M3:
    case DataType::FP8_E4M3_FNUZ:
        options.atol = 2e-2;
        options.rtol = 0.15;
        break;
    case DataType::FP8_E5M2:
    case DataType::FP8_E5M2_FNUZ:
        options.atol = 2e-2;
        options.rtol = 0.3;
        break;
    default:
        options.atol = 1e-4;
        options.rtol = 1e-3;
        break;
    }
    // Descales scale a dequantized operand, so keep them away from zero and from sign changes.
    for(const auto uid :
        {int64_t{graphs::DESCALE_Q}, int64_t{graphs::DESCALE_K}, int64_t{graphs::DESCALE_V}})
    {
        options.inputRanges[uid] = {0.5, 1.5};
    }
    // The forward LSE of a backward graph: ln of a sum of a few exponentials of small scores.
    options.inputRanges[graphs::STATS] = {1.0, 2.0};
    return options;
}

// One dense forward graph on both executors from the same random operands; O must agree within
// the tolerance of its type.
void expectFwdExecutorsAgree(DataType q,
                             DataType o,
                             DataType mask = DataType::UNSET,
                             DataType compute = DataType::FLOAT,
                             DataType sink = DataType::UNSET)
{
    SCOPED_TRACE(describe({q, o, mask, compute, sink}));
    const auto graph = graphs::makeSdpaFwdTypeGraph({q, q, q, o, mask, compute, sink});
    expectExecutorsAgree(graph, {graphs::O}, sdpaAgreementOptions(o));
}

} // namespace

namespace
{

// The types in the order of a case, joined for a test name.
std::string typesName(std::initializer_list<DataType> types)
{
    std::string name;
    for(const auto type : types)
    {
        name += name.empty() ? "" : "_";
        name += EnumNameDataType(type);
    }
    return name;
}

// A dense forward combination, in the order expectFwdExecutorsAgree takes it: q = k = v, o, mask,
// compute, sink. The compute type of the node is ignored by both executors.
struct FwdCase
{
    DataType q, o, mask, compute, sink;
};

constexpr DataType UNSET = DataType::UNSET;
constexpr DataType FP32 = DataType::FLOAT;
constexpr DataType FP16 = DataType::HALF;
constexpr DataType BF16 = DataType::BFLOAT16;
constexpr DataType E4M3 = DataType::FP8_E4M3;
constexpr DataType E5M2_FNUZ = DataType::FP8_E5M2_FNUZ;

// One HipRTC compile each. Each fp8 type has a case of its own; the third covers HALF, FLOAT and
// BFLOAT16 (as Q, O, mask and sink) in one compile.
std::vector<FwdCase> standardFwdCases()
{
    return {{E4M3, BF16, UNSET, FP32, UNSET},
            {E5M2_FNUZ, E5M2_FNUZ, UNSET, FP32, UNSET},
            {FP16, FP32, BF16, FP32, FP16}};
}

// A sample of the dense forward combinations the rule accepts, then the attention sink in FLOAT and
// in Q's own type. The fifth names a HALF compute type, which both references ignore.
std::vector<FwdCase> comprehensiveFwdCases()
{
    return {{FP32, FP32, UNSET, FP32, UNSET},
            {FP16, FP16, BF16, FP32, UNSET},
            {BF16, FP32, FP32, FP32, UNSET},
            {FP32, BF16, UNSET, FP32, UNSET},
            {FP16, FP32, FP16, FP16, UNSET},
            {BF16, E4M3, UNSET, FP32, UNSET},
            {BF16, BF16, UNSET, FP32, FP32},
            {BF16, BF16, UNSET, FP32, BF16}};
}

std::string fwdCaseName(const testing::TestParamInfo<FwdCase>& info)
{
    const auto& c = info.param;
    return typesName({c.q, c.o, c.mask, c.compute, c.sink});
}

class TestGpuSdpaFwdDataTypeAgreementDevice : public testing::TestWithParam<FwdCase>
{
};

} // namespace

TEST_P(TestGpuSdpaFwdDataTypeAgreementDevice, OutputAgrees)
{
    SKIP_IF_NO_DEVICES();

    const auto& c = GetParam();
    expectFwdExecutorsAgree(c.q, c.o, c.mask, c.compute, c.sink);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuSdpaFwdDataTypeAgreementDevice,
                         testing::ValuesIn(standardFwdCases()),
                         fwdCaseName);

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuSdpaFwdDataTypeAgreementDevice,
                         testing::ValuesIn(comprehensiveFwdCases()),
                         fwdCaseName);

namespace
{

// One backward graph on both executors from the same random operands; dQ, dK, dV (and dBias)
// must agree within the tolerance of the least precise gradient type.
void expectBwdExecutorsAgree(const SdpaBwdDataTypes& types)
{
    SCOPED_TRACE(describe(
        {types.q, types.o, types.dO, types.dQ, types.mask, types.dBias, types.sink, types.dSink}));
    const auto graph = graphs::makeSdpaBwdTypeGraph(types);
    std::set<int64_t> outputs = {graphs::DQ, graphs::DK, graphs::DV};
    if(types.dBias != DataType::UNSET)
    {
        outputs.insert(graphs::DBIAS);
    }
    if(types.dSink != DataType::UNSET)
    {
        outputs.insert(graphs::DSINK);
    }
    expectExecutorsAgree(graph, outputs, sdpaAgreementOptions(types.dQ));
}

} // namespace

namespace
{

// q = k = v, O, dO and dQ = dK = dV all take `type`; no mask, bias gradient or sink. The compute
// type is FLOAT.
SdpaBwdDataTypes uniformBwdTypes(DataType type)
{
    return {type,
            type,
            type,
            type,
            type,
            type,
            type,
            type,
            DataType::UNSET,
            DataType::UNSET,
            DataType::FLOAT};
}

SdpaBwdDataTypes sinkedBwdTypes(DataType type, DataType sink, DataType dSink)
{
    auto types = uniformBwdTypes(type);
    types.sink = sink;
    types.dSink = dSink;
    return types;
}

// Standard: HALF, BFLOAT16 and FLOAT, in two cases.
std::vector<SdpaBwdDataTypes> standardBwdCases()
{
    // BFLOAT16 inputs with FLOAT gradients.
    auto mixed = uniformBwdTypes(DataType::BFLOAT16);
    mixed.dQ = mixed.dK = mixed.dV = DataType::FLOAT;

    // A HALF mask with its HALF bias gradient.
    auto biased = uniformBwdTypes(DataType::HALF);
    biased.mask = DataType::HALF;
    biased.dBias = DataType::HALF;

    return {mixed, biased};
}

// FLOAT everywhere, and the attention sink in FLOAT and in Q's own type with the sink gradient (or
// none). The LSE input is random here, so the gradients are checked for CPU-GPU agreement, not
// against a softmax-consistent oracle (the CPU reference tests do that).
std::vector<SdpaBwdDataTypes> comprehensiveBwdCases()
{
    return {uniformBwdTypes(DataType::FLOAT),
            sinkedBwdTypes(DataType::BFLOAT16, DataType::FLOAT, DataType::FLOAT),
            sinkedBwdTypes(DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16),
            sinkedBwdTypes(DataType::HALF, DataType::HALF, DataType::HALF),
            // A sink without a gradient.
            sinkedBwdTypes(DataType::HALF, DataType::HALF, DataType::UNSET)};
}

// The types that differ between cases: q, O, dO, dQ, mask, bias gradient, sink, sink gradient.
std::string bwdCaseName(const testing::TestParamInfo<SdpaBwdDataTypes>& info)
{
    const auto& t = info.param;
    return typesName({t.q, t.o, t.dO, t.dQ, t.mask, t.dBias, t.sink, t.dSink});
}

class TestGpuSdpaBwdDataTypeAgreementDevice : public testing::TestWithParam<SdpaBwdDataTypes>
{
};

} // namespace

TEST_P(TestGpuSdpaBwdDataTypeAgreementDevice, GradientsAgree)
{
    SKIP_IF_NO_DEVICES();

    expectBwdExecutorsAgree(GetParam());
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuSdpaBwdDataTypeAgreementDevice,
                         testing::ValuesIn(standardBwdCases()),
                         bwdCaseName);

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuSdpaBwdDataTypeAgreementDevice,
                         testing::ValuesIn(comprehensiveBwdCases()),
                         bwdCaseName);
