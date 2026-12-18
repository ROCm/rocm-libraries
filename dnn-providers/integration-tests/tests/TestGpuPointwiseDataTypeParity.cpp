// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Pointwise data types are decided in one place, the shared rule (reference_rules/
// PointwiseRules.hpp). Both executors accept a pointwise graph exactly when the rule accepts its
// data types. Which modes a reference implements is the one other thing that decides: both
// references run every mode, but a mode one of them lacked would narrow the rule for that
// reference alone (isGpuPointwiseMode lists the GPU's).
//
//   TestGpuPointwiseDataTypeParity         no device: the executors follow the rule and the limit
//   TestGpuPointwiseDataTypeParityDevice   device: type combinations run on both executors and the
//                                          outputs compared; the Standard instantiation keeps one
//                                          per data type, the Comprehensive one the rest

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_test_sdk/utilities/ReferenceComputePolicy.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/PointwiseRules.hpp>

#include "ReferenceDataTypeTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"
#include "harness/gpu-graph-executor/detail/GpuPointwisePlan.hpp"
#include "harness/reference-validation/ReferenceOpCoverage.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter;
using hipdnn_integration_tests::ReferenceExecutorType;
using hipdnn_integration_tests::bundle::referenceSupportedOps;
using hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor;
using hipdnn_integration_tests::gpu_graph_executor::detail::isGpuPointwiseMode;
using hipdnn_test_sdk::utilities::reference_rules::acceptsPointwise;
using hipdnn_test_sdk::utilities::reference_rules::pointwiseArity;
using hipdnn_test_sdk::utilities::reference_rules::PointwiseDataTypes;

namespace ref_types = hipdnn_integration_tests::test_utils::reference_types;

namespace
{

constexpr DataType NONE = DataType::UNSET;
constexpr int64_t IN0_UID = 1;
constexpr int64_t OUT_UID = 2;
constexpr int64_t IN1_UID = 3;
constexpr int64_t IN2_UID = 4;

// The types a role is probed with: the float and integer families, one fp8 type, BOOLEAN and UNSET.
const std::vector<DataType>& probedTypes()
{
    static const std::vector<DataType> s_probed = {NONE,
                                                   DataType::FLOAT,
                                                   DataType::HALF,
                                                   DataType::BFLOAT16,
                                                   DataType::DOUBLE,
                                                   DataType::INT32,
                                                   DataType::FP8_E4M3,
                                                   DataType::BOOLEAN};
    return s_probed;
}

// A single-node pointwise graph. `dims` is the first input and the output, `operandDims` the other
// inputs; an operand whose type is UNSET is not part of the graph.
flatbuffers::FlatBufferBuilder pointwiseGraph(PointwiseMode mode,
                                              const PointwiseDataTypes& types,
                                              const std::vector<int64_t>& dims,
                                              const std::vector<int64_t>& operandDims)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims);
    const auto operandStrides = hipdnn_data_sdk::utilities::generateStrides(operandDims);

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, IN0_UID, "in0", types.in0, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, OUT_UID, "out", types.out, &strides, &dims));

    flatbuffers::Optional<int64_t> in1Uid = flatbuffers::nullopt;
    if(types.in1 != NONE)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, IN1_UID, "in1", types.in1, &operandStrides, &operandDims));
        in1Uid = IN1_UID;
    }
    flatbuffers::Optional<int64_t> in2Uid = flatbuffers::nullopt;
    if(types.in2 != NONE)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, IN2_UID, "in2", types.in2, &operandStrides, &operandDims));
        in2Uid = IN2_UID;
    }

    // GEN_INDEX is declined without an axis, whatever its data types.
    flatbuffers::Optional<int64_t> axis = flatbuffers::nullopt;
    if(mode == PointwiseMode::GEN_INDEX)
    {
        axis = int64_t{0};
    }

    const auto attributes = CreatePointwiseAttributes(builder,
                                                      mode,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      axis,
                                                      IN0_UID,
                                                      in1Uid,
                                                      in2Uid,
                                                      OUT_UID);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "pointwise",
                                     types.compute,
                                     NodeAttributes::PointwiseAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(builder,
                                     "pointwise_parity",
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     &tensors,
                                     &nodes));
    return builder;
}

// The roles a mode takes, in the order of a TypeCombo: in0, [in1], [in2], out, compute.
PointwiseDataTypes typesOf(PointwiseMode mode, const ref_types::TypeCombo& combo)
{
    switch(pointwiseArity(mode))
    {
    case 1:
        return {combo[0], NONE, NONE, combo[1], combo[2]};
    case 2:
        return {combo[0], combo[1], NONE, combo[2], combo[3]};
    default:
        return {combo[0], combo[1], combo[2], combo[3], combo[4]};
    }
}

// Both executors accept the graph of every probed type combination of `mode` exactly when the rule
// does (and, on the GPU, when the mode has a kernel). Returns how many the rule accepted.
size_t expectExecutorsFollowRuleFor(PointwiseMode mode)
{
    const size_t roles = static_cast<size_t>(pointwiseArity(mode)) + 2;
    const std::vector<std::vector<DataType>> probed(roles, probedTypes());
    const std::vector<int64_t> dims = {1, 2, 3, 4};

    return ref_types::expectExecutorsFollowRule(
        probed,
        [&](const ref_types::TypeCombo& combo) {
            return pointwiseGraph(mode, typesOf(mode, combo), dims, dims);
        },
        [&](const ref_types::TypeCombo& combo) {
            return acceptsPointwise(mode, typesOf(mode, combo));
        },
        [&](const ref_types::TypeCombo&) { return isGpuPointwiseMode(mode); });
}

// The first probed combination of `mode` the rule accepts: a graph both references would take
// were it not for a mode limit.
std::optional<PointwiseDataTypes> firstAcceptedTypes(PointwiseMode mode)
{
    const auto& probed = probedTypes();
    const size_t roles = static_cast<size_t>(pointwiseArity(mode)) + 2;
    ref_types::TypeCombo combo(roles);
    std::vector<size_t> index(roles, 0);
    while(true)
    {
        for(size_t role = 0; role < roles; ++role)
        {
            combo[role] = probed[index[role]];
        }
        const auto candidate = typesOf(mode, combo);
        if(acceptsPointwise(mode, candidate))
        {
            return candidate;
        }
        size_t role = roles;
        while(role > 0)
        {
            --role;
            if(++index[role] < probed.size())
            {
                break;
            }
            index[role] = 0;
            if(role == 0)
            {
                return std::nullopt;
            }
        }
    }
}

} // namespace

// The probe reaches accepted combinations, not only declines, for one mode of every class: the
// representatives span the unary, binary, ternary and gen index modes and each rule branch.
TEST(TestGpuPointwiseDataTypeParity, ExecutorsFollowTheRuleForEveryModeClass)
{
    for(const auto mode : {PointwiseMode::ABS,
                           PointwiseMode::LOG,
                           PointwiseMode::RELU_FWD,
                           PointwiseMode::LOGICAL_NOT,
                           PointwiseMode::GEN_INDEX,
                           PointwiseMode::ADD,
                           PointwiseMode::DIV,
                           PointwiseMode::SIGMOID_BWD,
                           PointwiseMode::CMP_GT,
                           PointwiseMode::CMP_EQ,
                           PointwiseMode::LOGICAL_AND,
                           PointwiseMode::BINARY_SELECT})
    {
        EXPECT_GT(expectExecutorsFollowRuleFor(mode), 0U) << EnumNamePointwiseMode(mode);
    }
}

// Every mode has a data-type combination the rule accepts. The CPU reference accepts that graph; the
// GPU reference does exactly when the mode has a kernel. The rule reads the node's own compute
// type, so the executors keep it: they run with the GRAPH policy.
TEST(TestPointwiseReferenceParity, EveryModeIsAcceptedByEachExecutorWithAKernel)
{
    CpuReferenceGraphExecutorAdapter cpuExecutor(
        hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH);
    GpuReferenceGraphExecutor gpuExecutor(
        hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH);
    const std::vector<int64_t> dims = {1, 2, 3, 4};

    for(const auto mode : EnumValuesPointwiseMode())
    {
        if(mode == PointwiseMode::UNSET)
        {
            continue;
        }
        const auto accepted = firstAcceptedTypes(mode);
        ASSERT_TRUE(accepted.has_value()) << EnumNamePointwiseMode(mode);

        const auto graph = pointwiseGraph(mode, *accepted, dims, dims);
        EXPECT_TRUE(cpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()))
            << "CPU " << EnumNamePointwiseMode(mode) << " " << *accepted;
        EXPECT_EQ(gpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()),
                  isGpuPointwiseMode(mode))
            << "GPU " << EnumNamePointwiseMode(mode) << " " << *accepted;
    }
}

// ERF computes in FLOAT or DOUBLE only by the rule. A node that names 16-bit compute for it is
// declined by both executors under the GRAPH policy, which keeps the compute type, and accepted
// under the default policy, which raises 16-bit compute to FLOAT.
TEST(TestPointwiseReferenceParity, DefaultComputePolicyAcceptsNarrowComputeTheRuleDeclines)
{
    using hipdnn_test_sdk::utilities::ReferenceComputePolicy;
    const std::vector<int64_t> dims = {1, 2, 3, 4};

    for(const auto compute : {DataType::HALF, DataType::BFLOAT16})
    {
        const PointwiseDataTypes narrow{DataType::FLOAT, NONE, NONE, DataType::FLOAT, compute};
        ASSERT_FALSE(acceptsPointwise(PointwiseMode::ERF, narrow)) << compute;
        const auto graph = pointwiseGraph(PointwiseMode::ERF, narrow, dims, dims);

        CpuReferenceGraphExecutorAdapter cpuDefault;
        GpuReferenceGraphExecutor gpuDefault;
        EXPECT_TRUE(cpuDefault.isApplicable(graph.GetBufferPointer(), graph.GetSize()))
            << "CPU default policy, compute=" << compute;
        EXPECT_TRUE(gpuDefault.isApplicable(graph.GetBufferPointer(), graph.GetSize()))
            << "GPU default policy, compute=" << compute;

        CpuReferenceGraphExecutorAdapter cpuGraph(ReferenceComputePolicy::GRAPH);
        GpuReferenceGraphExecutor gpuGraph(ReferenceComputePolicy::GRAPH);
        EXPECT_FALSE(cpuGraph.isApplicable(graph.GetBufferPointer(), graph.GetSize()))
            << "CPU GRAPH policy, compute=" << compute;
        EXPECT_FALSE(gpuGraph.isApplicable(graph.GetBufferPointer(), graph.GetSize()))
            << "GPU GRAPH policy, compute=" << compute;
    }
}

// A probe that answered "no" to everything would pass every check above; both references take plain
// FP32 ADD.
TEST(TestPointwiseReferenceParity, TheProbeSeesAGraphBothReferencesTake)
{
    CpuReferenceGraphExecutorAdapter cpuExecutor;
    GpuReferenceGraphExecutor gpuExecutor;
    const std::vector<int64_t> dims = {1, 2, 3, 4};
    const PointwiseDataTypes add{
        DataType::FLOAT, DataType::FLOAT, NONE, DataType::FLOAT, DataType::FLOAT};
    const auto graph = pointwiseGraph(PointwiseMode::ADD, add, dims, dims);

    EXPECT_TRUE(cpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
    EXPECT_TRUE(gpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
}

// gpuSupportedOps() is a commitment with no skip path, so it can list Pointwise only once the GPU
// lacks nothing the CPU has, and has to by then.
TEST(TestPointwiseReferenceParity, RequiredOpSetIncludesPointwiseExactlyWhenNothingIsCpuOnly)
{
    bool gpuLacksSomething = false;
    for(const auto mode : EnumValuesPointwiseMode())
    {
        // The CPU reference runs every implemented mode.
        gpuLacksSomething = gpuLacksSomething
                            || (mode != PointwiseMode::UNSET && pointwiseArity(mode) != 0
                                && !isGpuPointwiseMode(mode));
    }
    const auto& gpuRequiredOps = referenceSupportedOps(ReferenceExecutorType::GPU);
    const bool pointwiseIsRequired = gpuRequiredOps.count(NodeAttributes::PointwiseAttributes) != 0;

    if(gpuLacksSomething)
    {
        EXPECT_FALSE(pointwiseIsRequired)
            << "PointwiseAttributes is in gpuSupportedOps() (ReferenceOpCoverage.cpp), but the\n"
               "GPU reference still has no kernel for pointwise modes the CPU runs: see\n"
               "isGpuPointwiseMode() in GpuPointwisePlan.hpp.";
    }
    else
    {
        EXPECT_TRUE(pointwiseIsRequired)
            << "The GPU reference now runs every pointwise mode the CPU does. Add\n"
               "NodeAttributes::PointwiseAttributes to gpuSupportedOps() in\n"
               "ReferenceOpCoverage.cpp, so Convolution Forward + Pointwise bundles stop\n"
               "reporting OUTSIDE_OP_SET.";
    }
}

// The GPU kernels address at most GpuReferencePointwise::MAX_DIMS dimensions and the CPU has no
// such limit, so the GPU has to decline deeper graphs up front for the harness to fall through.
TEST(TestPointwiseReferenceParity, FiveDimensionCapDeclinesDeeperGraphsWhileTheCpuAccepts)
{
    CpuReferenceGraphExecutorAdapter cpuExecutor;
    GpuReferenceGraphExecutor gpuExecutor;

    const auto f = DataType::FLOAT;
    const std::vector<std::pair<PointwiseMode, PointwiseDataTypes>> cases = {
        {PointwiseMode::ABS, {f, NONE, NONE, f, f}},
        {PointwiseMode::ADD, {f, f, NONE, f, f}},
        {PointwiseMode::BINARY_SELECT, {f, f, DataType::BOOLEAN, f, f}},
        {PointwiseMode::GEN_INDEX, {f, NONE, NONE, DataType::INT32, f}},

    };
    const std::vector<int64_t> dimsAtCap = {2, 3, 2, 2, 2};
    const std::vector<int64_t> broadcastAtCap = {1, 3, 1, 1, 1};
    const std::vector<int64_t> dimsOverCap = {2, 3, 2, 2, 2, 2};
    const std::vector<int64_t> broadcastOverCap = {1, 3, 1, 1, 1, 1};

    for(const auto& [mode, dataTypes] : cases)
    {
        const auto atCap = pointwiseGraph(mode, dataTypes, dimsAtCap, broadcastAtCap);
        const auto overCap = pointwiseGraph(mode, dataTypes, dimsOverCap, broadcastOverCap);

        EXPECT_TRUE(gpuExecutor.isApplicable(atCap.GetBufferPointer(), atCap.GetSize()))
            << EnumNamePointwiseMode(mode) << " at 5-D";
        EXPECT_TRUE(cpuExecutor.isApplicable(atCap.GetBufferPointer(), atCap.GetSize()))
            << EnumNamePointwiseMode(mode) << " at 5-D";
        EXPECT_FALSE(gpuExecutor.isApplicable(overCap.GetBufferPointer(), overCap.GetSize()))
            << EnumNamePointwiseMode(mode) << " at 6-D";
        EXPECT_TRUE(cpuExecutor.isApplicable(overCap.GetBufferPointer(), overCap.GetSize()))
            << EnumNamePointwiseMode(mode) << " at 6-D";
    }
}

// =============================================================
// Device: CPU and GPU agree
// =============================================================

namespace
{

struct AgreementCase
{
    const char* name;
    PointwiseMode mode;
    PointwiseDataTypes types;
    // Tolerance for |cpu - gpu| (absolute and relative): 16-bit compute rounds after every
    // operation on the CPU and natively on the GPU, which agree within a few units in the last place.
    double tolerance;
};

constexpr DataType F = DataType::FLOAT;
constexpr DataType H = DataType::HALF;
constexpr DataType BF = DataType::BFLOAT16;
constexpr DataType D = DataType::DOUBLE;
constexpr DataType I = DataType::INT32;
constexpr DataType E4 = DataType::FP8_E4M3;
constexpr DataType E4F = DataType::FP8_E4M3_FNUZ;
constexpr DataType B = DataType::BOOLEAN;

// Each distinct type combination is one HipRTC compile, so the cases sample the families rather
// than cross them: wide and 16-bit compute, mixed operand and output types, integers, fp8, the
// BOOLEAN output and the select. Standard keeps the fewest cases that still cover every data type
// (FLOAT, HALF, BFLOAT16, DOUBLE, INT32, FP8_E4M3 and BOOLEAN); Comprehensive keeps the rest.
const std::vector<AgreementCase>& standardAgreementCases()
{
    static const std::vector<AgreementCase> s_cases = {
        {"AddHalf", PointwiseMode::ADD, {H, H, NONE, H, H}, 1e-2},
        {"SubBfloat16", PointwiseMode::SUB, {BF, F, NONE, BF, F}, 1e-2},
        {"AddDouble", PointwiseMode::ADD, {D, D, NONE, D, D}, 1e-12},
        {"MaxFp8E4m3", PointwiseMode::MAX_OP, {E4, E4, NONE, E4, F}, 0.0},
        {"BinarySelectInt32", PointwiseMode::BINARY_SELECT, {I, I, B, I, F}, 0.0},
        {"SigmoidFwdHalfBfloatCompute", PointwiseMode::SIGMOID_FWD, {H, NONE, NONE, H, BF}, 5e-2},
        {"ReluFwdBfloatHalfCompute", PointwiseMode::RELU_FWD, {BF, NONE, NONE, BF, H}, 2e-2},
        {"AddHalfBfloatCompute", PointwiseMode::ADD, {H, BF, NONE, H, BF}, 5e-2},
        {"CmpGtHalfBfloatCompute", PointwiseMode::CMP_GT, {H, BF, NONE, B, H}, 0.0},
        {"AddFloatHalfCompute", PointwiseMode::ADD, {F, F, NONE, F, H}, 0.0},
    };
    return s_cases;
}

const std::vector<AgreementCase>& comprehensiveAgreementCases()
{
    static const std::vector<AgreementCase> s_cases = {
        {"AddFloat", PointwiseMode::ADD, {F, F, NONE, F, F}, 1e-5},
        {"MulFloatHalfCompute", PointwiseMode::MUL, {F, H, NONE, F, H}, 1e-2},
        {"AddInt32", PointwiseMode::ADD, {I, I, NONE, I, F}, 0.0},
        {"AbsHalfToFloat", PointwiseMode::ABS, {H, NONE, NONE, F, F}, 1e-5},
        {"SigmoidFwdFloatToHalf", PointwiseMode::SIGMOID_FWD, {F, NONE, NONE, H, H}, 1e-2},
        {"ReluFwdInt32", PointwiseMode::RELU_FWD, {I, NONE, NONE, I, F}, 0.0},
        {"CmpGtBoolean", PointwiseMode::CMP_GT, {F, H, NONE, B, F}, 0.0},
        {"EluFwdHalfBfloatCompute", PointwiseMode::ELU_FWD, {H, NONE, NONE, H, BF}, 5e-2},
        {"SoftplusFwdHalfBfloatCompute", PointwiseMode::SOFTPLUS_FWD, {H, NONE, NONE, H, BF}, 5e-2},
        {"MulBfloatHalfCompute", PointwiseMode::MUL, {BF, H, NONE, BF, H}, 5e-2},
        {"DivFp8HalfCompute", PointwiseMode::DIV, {E4, H, NONE, H, H}, 1e-2},
        {"AddHalfToFp8E4m3FnuzHalfCompute", PointwiseMode::ADD, {H, H, NONE, E4F, H}, 0.25},
        {"AddSquareHalfBfloatCompute", PointwiseMode::ADD_SQUARE, {H, BF, NONE, BF, BF}, 5e-2},
        {"CmpEqFp8HalfCompute", PointwiseMode::CMP_EQ, {E4, H, NONE, B, H}, 0.0},
        {"GeluBwdHalfBfloatCompute", PointwiseMode::GELU_BWD, {H, BF, NONE, BF, BF}, 1e-1},
        {"LogicalAndBoolean", PointwiseMode::LOGICAL_AND, {B, B, NONE, B, F}, 0.0},
        {"GenIndexInt32", PointwiseMode::GEN_INDEX, {F, NONE, NONE, I, F}, 0.0},
    };
    return s_cases;
}

class TestGpuPointwiseDataTypeParityDevice : public ::testing::TestWithParam<AgreementCase>
{
};

std::string agreementCaseName(const ::testing::TestParamInfo<AgreementCase>& info)
{
    return info.param.name;
}

} // namespace

TEST_P(TestGpuPointwiseDataTypeParityDevice, ExecutorsAgree)
{
    const auto& testCase = GetParam();
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = pointwiseGraph(testCase.mode, testCase.types, dims, dims);

    ref_types::AgreementOptions options;
    options.low = -4.0;
    options.high = 4.0;
    options.atol = testCase.tolerance;
    options.rtol = testCase.tolerance;
    ref_types::expectExecutorsAgree(graph, {OUT_UID}, options);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseDataTypeParityDevice,
                         ::testing::ValuesIn(standardAgreementCases()),
                         agreementCaseName);

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseDataTypeParityDevice,
                         ::testing::ValuesIn(comprehensiveAgreementCases()),
                         agreementCaseName);

// 2048.0f + 1.0f rounds to 2048.0f in IEEE-754 HALF compute (ULP = 2 at 2048), whereas widening
// compute to FLOAT yields 2049.0f.
TEST(TestGpuPointwiseNarrowComputeParityDevice, PrecisionAgreesWithCpu)
{
    SKIP_IF_NO_DEVICES();

    using hipdnn_test_sdk::utilities::ReferenceComputePolicy;
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const size_t count = size_t{2} * size_t{3} * size_t{4} * size_t{4};
    const auto graph = pointwiseGraph(PointwiseMode::ADD, {F, F, NONE, F, H}, dims, dims);
    auto* buffer = graph.GetBufferPointer();
    const size_t size = graph.GetSize();

    CpuReferenceGraphExecutorAdapter cpuExecutor(ReferenceComputePolicy::GRAPH);
    GpuReferenceGraphExecutor gpuExecutor(ReferenceComputePolicy::GRAPH);
    ASSERT_TRUE(cpuExecutor.isApplicable(buffer, size));
    ASSERT_TRUE(gpuExecutor.isApplicable(buffer, size));

    std::vector<float> in0Host(count, 2048.0f);
    std::vector<float> in1Host(count, 1.0f);
    std::vector<float> cpuOutHost(count, 0.0f);
    std::vector<float> gpuOutHost(count, 0.0f);

    const size_t bytes = count * sizeof(float);
    const hipdnn_data_sdk::utilities::Workspace<> in0Dev(bytes);
    const hipdnn_data_sdk::utilities::Workspace<> in1Dev(bytes);
    const hipdnn_data_sdk::utilities::Workspace<> outDev(bytes);

    ASSERT_EQ(hipMemcpy(in0Dev.get(), in0Host.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(in1Dev.get(), in1Host.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemset(outDev.get(), 0, bytes), hipSuccess);

    const std::unordered_map<int64_t, void*> cpuPack{
        {IN0_UID, in0Host.data()},
        {IN1_UID, in1Host.data()},
        {OUT_UID, cpuOutHost.data()},
    };
    const std::unordered_map<int64_t, void*> gpuPack{
        {IN0_UID, in0Dev.get()},
        {IN1_UID, in1Dev.get()},
        {OUT_UID, outDev.get()},
    };

    cpuExecutor.execute(buffer, size, cpuPack);
    gpuExecutor.execute(buffer, size, gpuPack);
    ASSERT_EQ(hipMemcpy(gpuOutHost.data(), outDev.get(), bytes, hipMemcpyDeviceToHost), hipSuccess);

    for(size_t i = 0; i < count; ++i)
    {
        EXPECT_EQ(cpuOutHost[i], 2048.0f) << "CPU mismatch at index " << i;
        EXPECT_EQ(gpuOutHost[i], 2048.0f) << "GPU mismatch at index " << i;
    }
}
