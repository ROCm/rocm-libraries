// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/ReferenceDataTypeRules.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/MatmulRules.hpp>

#include "MatmulGraphTestUtils.hpp"
#include "ReferenceDataTypeTestUtils.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::test_utils::reference_types;
using hipdnn_data_sdk::utilities::generateStrides;
using hipdnn_test_sdk::utilities::reference_rules::acceptsMatmul;
using hipdnn_test_sdk::utilities::reference_rules::acceptsMoeGroupedMatmul;
using hipdnn_test_sdk::utilities::reference_rules::acceptsMoeGroupedMatmulBwd;

namespace
{

constexpr int64_t A_UID = 10;
constexpr int64_t B_UID = 11;
constexpr int64_t C_UID = 12;

// The types a routing tensor could be given: absent, the accepted one, and a wider integer.
const std::vector<DataType>& probedRoutingTypes()
{
    static const std::vector<DataType> s_types
        = {DataType::UNSET, DataType::INT32, DataType::INT64};
    return s_types;
}

flatbuffers::FlatBufferBuilder matmulGraph(
    DataType aType, DataType bType, DataType cType, DataType computeType, bool broadcastB = false)
{
    const std::vector<int64_t> aDims = {2, 4, 8};
    const std::vector<int64_t> bDims = {broadcastB ? 1 : 2, 8, 6};
    const std::vector<int64_t> cDims = {2, 4, 6};
    return createMatmulGraph(A_UID,
                             B_UID,
                             C_UID,
                             aDims,
                             generateStrides(aDims),
                             bDims,
                             generateStrides(bDims),
                             cDims,
                             generateStrides(cDims),
                             aType,
                             bType,
                             cType,
                             computeType);
}

// A forward MoE grouped matmul: token [1, 4, 3], weight [2, 3, 5], first_token_offset [2, 1, 1],
// output [1, 4, 5], with optional token_index / token_ks [1, 4, 1] per routing mode.
flatbuffers::FlatBufferBuilder moeGraph(DataType tokenType,
                                        DataType weightType,
                                        DataType outputType,
                                        DataType firstTokenOffsetType,
                                        DataType computeType,
                                        MoeGroupedMatmulMode mode = MoeGroupedMatmulMode::NONE)
{
    const std::vector<int64_t> tokenDims = {1, 4, 3};
    const std::vector<int64_t> tokenStrides = {12, 3, 1};
    const std::vector<int64_t> weightDims = {2, 3, 5};
    const std::vector<int64_t> weightStrides = {15, 5, 1};
    const std::vector<int64_t> offsetDims = {2, 1, 1};
    const std::vector<int64_t> offsetStrides = {1, 1, 1};
    const std::vector<int64_t> routingDims = {1, 4, 1};
    const std::vector<int64_t> routingStrides = {4, 1, 1};
    const std::vector<int64_t> outputDims = {1, 4, 5};
    const std::vector<int64_t> outputStrides = {20, 5, 1};

    const bool hasTokenIndex = mode != MoeGroupedMatmulMode::NONE;
    const bool hasTokenKs = mode == MoeGroupedMatmulMode::SCATTER;
    const int32_t topK = (mode == MoeGroupedMatmulMode::SCATTER) ? 2 : 0;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 1, "token", tokenType, &tokenStrides, &tokenDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 2, "weight", weightType, &weightStrides, &weightDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 3, "first_token_offset", firstTokenOffsetType, &offsetStrides, &offsetDims));
    if(hasTokenIndex)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 4, "token_index", DataType::INT32, &routingStrides, &routingDims));
    }
    if(hasTokenKs)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 5, "token_ks", DataType::INT32, &routingStrides, &routingDims));
    }
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 6, "output", outputType, &outputStrides, &outputDims));
    const auto attributes = CreateMoeGroupedMatmulAttributes(
        builder,
        1,
        2,
        3,
        hasTokenIndex ? flatbuffers::Optional<int64_t>(4) : flatbuffers::nullopt,
        hasTokenKs ? flatbuffers::Optional<int64_t>(5) : flatbuffers::nullopt,
        6,
        mode,
        topK);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "moe_grouped_matmul",
                                     computeType,
                                     NodeAttributes::MoeGroupedMatmulAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "moe_parity", computeType, computeType, tokenType, &tensors, &nodes));
    return builder;
}

// A backward MoE grouped matmul: doutput [1, 4, 5], token [1, 4, 3], first_token_offset
// [2, 1, 1], dweight [2, 3, 5].
flatbuffers::FlatBufferBuilder moeBwdGraph(DataType doutputType,
                                           DataType tokenType,
                                           DataType dweightType,
                                           DataType firstTokenOffsetType,
                                           DataType computeType)
{
    const std::vector<int64_t> doutputDims = {1, 4, 5};
    const std::vector<int64_t> doutputStrides = {20, 5, 1};
    const std::vector<int64_t> tokenDims = {1, 4, 3};
    const std::vector<int64_t> tokenStrides = {12, 3, 1};
    const std::vector<int64_t> offsetDims = {2, 1, 1};
    const std::vector<int64_t> offsetStrides = {1, 1, 1};
    const std::vector<int64_t> dweightDims = {2, 3, 5};
    const std::vector<int64_t> dweightStrides = {15, 5, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 1, "doutput", doutputType, &doutputStrides, &doutputDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 2, "token", tokenType, &tokenStrides, &tokenDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 3, "first_token_offset", firstTokenOffsetType, &offsetStrides, &offsetDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 4, "dweight", dweightType, &dweightStrides, &dweightDims));
    const auto attributes = CreateMoeGroupedMatmulBwdAttributes(builder, 1, 2, 3, 4);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "moe_grouped_matmul_bwd",
                                     computeType,
                                     NodeAttributes::MoeGroupedMatmulBwdAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "moe_bwd_parity", computeType, computeType, tokenType, &tensors, &nodes));
    return builder;
}

} // namespace

// Both executors accept a matmul graph exactly when the shared rule accepts its data types, so
// neither can drift from the other or from the rule. A combination is (a, b, c, compute).
TEST(TestGpuMatmulDataTypeParity, MatmulBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {commonProbedTypes(), commonProbedTypes(), commonProbedTypes(), commonProbedTypes()},
        [](const TypeCombo& combo) { return matmulGraph(combo[0], combo[1], combo[2], combo[3]); },
        [](const TypeCombo& combo) {
            return acceptsMatmul({combo[0], combo[1], combo[2], combo[3]});
        });

    // The probe reaches the accepted set, not only declines: five storage types in each of
    // three roles (FLOAT, HALF, BFLOAT16 and two fp8 types) and four compute types.
    EXPECT_EQ(accepted, 5U * 5U * 5U * 4U);
}

// Both executors accept a forward MoE grouped matmul graph exactly when the shared rule
// accepts its data types. A combination is (token, weight, output, first_token_offset, compute).
TEST(TestGpuMatmulDataTypeParity, MoeGroupedMatmulBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {commonProbedTypes(),
         commonProbedTypes(),
         commonProbedTypes(),
         probedRoutingTypes(),
         commonProbedTypes()},
        [](const TypeCombo& combo) {
            return moeGraph(combo[0], combo[1], combo[2], combo[3], combo[4]);
        },
        [](const TypeCombo& combo) {
            return acceptsMoeGroupedMatmul({combo[0],
                                            combo[1],
                                            combo[3],
                                            DataType::UNSET,
                                            DataType::UNSET,
                                            combo[2],
                                            combo[4]});
        });

    // Five storage types in each of three roles, INT32 offsets and four compute types.
    EXPECT_EQ(accepted, 5U * 5U * 5U * 4U);
}

// As above for the backward node. A combination is (doutput, token, dweight, first_token_offset,
// compute).
TEST(TestGpuMatmulDataTypeParity, MoeGroupedMatmulBwdBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {commonProbedTypes(),
         commonProbedTypes(),
         commonProbedTypes(),
         probedRoutingTypes(),
         commonProbedTypes()},
        [](const TypeCombo& combo) {
            return moeBwdGraph(combo[0], combo[1], combo[2], combo[3], combo[4]);
        },
        [](const TypeCombo& combo) {
            return acceptsMoeGroupedMatmulBwd({combo[0], combo[1], combo[3], combo[2], combo[4]});
        });

    EXPECT_EQ(accepted, 5U * 5U * 5U * 4U);
}

// ---------------------------------------------------------------------------------------------
// CPU and GPU executors on the same random inputs
// ---------------------------------------------------------------------------------------------

namespace
{

struct MatmulAgreementCase
{
    /// The instance name: letters and digits only.
    const char* name;
    DataType a;
    DataType b;
    DataType c;
    DataType compute;
    /// |cpu - gpu| <= atol + rtol * |cpu|. The two sides run the same arithmetic in the compute
    /// type, but not bit for bit: the GPU contracts a multiply and an add, and a result that
    /// lands near a rounding boundary of its storage type rounds one step apart. The tolerance is
    /// set by that step: one unit in the last place of c, and for a narrow compute type the
    /// rounding every accumulation step adds.
    double atol;
    double rtol;
};

std::ostream& operator<<(std::ostream& os, const MatmulAgreementCase& testCase)
{
    return os << "(a=" << testCase.a << ", b=" << testCase.b << ", c=" << testCase.c
              << ", compute=" << testCase.compute << ")";
}

std::string matmulAgreementCaseName(const ::testing::TestParamInfo<MatmulAgreementCase>& info)
{
    return info.param.name;
}

} // namespace

class TestGpuMatmulDataTypeParityDevice : public ::testing::TestWithParam<MatmulAgreementCase>
{
};

// One graph per case run on both executors; every distinct combination is one HipRTC compile.
// The batch of B is broadcast, so the broadcast indexing is exercised on both sides.
TEST_P(TestGpuMatmulDataTypeParityDevice, ExecutorsAgree)
{
    const auto& testCase = GetParam();
    SCOPED_TRACE(::testing::PrintToString(testCase));

    const auto graph = matmulGraph(testCase.a, testCase.b, testCase.c, testCase.compute, true);

    AgreementOptions options;
    options.low = -1.0;
    options.high = 1.0;
    options.atol = testCase.atol;
    options.rtol = testCase.rtol;
    expectExecutorsAgree(graph, {C_UID}, options);
}

// The families an op's rule opens, sampled: the storage widths against each other, the compute
// types (wide, double, narrow), and fp8 in and out. Twelve combinations; Standard keeps the three
// that cover every data type (FLOAT, HALF, BFLOAT16, DOUBLE and the fp8 types) and Comprehensive
// the other nine.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuMatmulDataTypeParityDevice,
                         ::testing::Values(
                             // Double compute over float storage.
                             MatmulAgreementCase{"FloatStorageDoubleCompute",
                                                 DataType::FLOAT,
                                                 DataType::FLOAT,
                                                 DataType::FLOAT,
                                                 DataType::DOUBLE,
                                                 1e-4,
                                                 1e-4},
                             // fp8 in, mixed with half, float output.
                             MatmulAgreementCase{"Fp8InputsFloatOutput",
                                                 DataType::FP8_E4M3,
                                                 DataType::FP8_E5M2,
                                                 DataType::FLOAT,
                                                 DataType::FLOAT,
                                                 1e-4,
                                                 1e-4},
                             // fp8 out (FNUZ), half and bfloat16 in: one fp8 step in c.
                             MatmulAgreementCase{"HalfBfloat16InputsFp8FnuzOutput",
                                                 DataType::HALF,
                                                 DataType::BFLOAT16,
                                                 DataType::FP8_E4M3_FNUZ,
                                                 DataType::FLOAT,
                                                 1e-2,
                                                 3e-1}),
                         matmulAgreementCaseName);

INSTANTIATE_TEST_SUITE_P(
    Comprehensive,
    TestGpuMatmulDataTypeParityDevice,
    ::testing::Values(
        // Wide storage, wide compute: only the summation order differs.
        MatmulAgreementCase{"FloatStorage",
                            DataType::FLOAT,
                            DataType::FLOAT,
                            DataType::FLOAT,
                            DataType::FLOAT,
                            1e-4,
                            1e-4},
        // Half storage in and out, float compute (one half step in c).
        MatmulAgreementCase{"HalfStorage",
                            DataType::HALF,
                            DataType::HALF,
                            DataType::HALF,
                            DataType::FLOAT,
                            2e-3,
                            2e-3},
        // The same for bfloat16 (one bfloat16 step in c).
        MatmulAgreementCase{"Bfloat16Storage",
                            DataType::BFLOAT16,
                            DataType::BFLOAT16,
                            DataType::BFLOAT16,
                            DataType::FLOAT,
                            1e-2,
                            1e-2},
        // Narrow inputs, wide output.
        MatmulAgreementCase{"HalfInputsFloatOutput",
                            DataType::HALF,
                            DataType::HALF,
                            DataType::FLOAT,
                            DataType::FLOAT,
                            1e-4,
                            1e-4},
        MatmulAgreementCase{"Bfloat16InputsFloatOutput",
                            DataType::BFLOAT16,
                            DataType::BFLOAT16,
                            DataType::FLOAT,
                            DataType::FLOAT,
                            1e-4,
                            1e-4},
        // Wide inputs, narrow output.
        MatmulAgreementCase{"FloatInputsHalfOutput",
                            DataType::FLOAT,
                            DataType::FLOAT,
                            DataType::HALF,
                            DataType::FLOAT,
                            2e-3,
                            2e-3},
        MatmulAgreementCase{"FloatInputsBfloat16Output",
                            DataType::FLOAT,
                            DataType::FLOAT,
                            DataType::BFLOAT16,
                            DataType::FLOAT,
                            1e-2,
                            1e-2},
        // Half and bfloat16 compute: every accumulation step rounds to the compute type, and the
        // CPU and GPU round the products differently.
        MatmulAgreementCase{"HalfStorageHalfCompute",
                            DataType::HALF,
                            DataType::HALF,
                            DataType::HALF,
                            DataType::HALF,
                            4e-2,
                            4e-2},
        MatmulAgreementCase{"Bfloat16StorageBfloat16Compute",
                            DataType::BFLOAT16,
                            DataType::BFLOAT16,
                            DataType::BFLOAT16,
                            DataType::BFLOAT16,
                            2e-1,
                            1e-1}),
    matmulAgreementCaseName);

namespace
{

struct MoeFwdAgreementCase
{
    const char* name;
    MoeGroupedMatmulMode mode;
    DataType token;
    DataType weight;
    DataType output;
    DataType compute;
    double atol;
    double rtol;
};

std::ostream& operator<<(std::ostream& os, const MoeFwdAgreementCase& testCase)
{
    return os << "(mode=" << EnumNameMoeGroupedMatmulMode(testCase.mode)
              << ", token=" << testCase.token << ", weight=" << testCase.weight
              << ", output=" << testCase.output << ", compute=" << testCase.compute << ")";
}

std::string moeFwdAgreementCaseName(const ::testing::TestParamInfo<MoeFwdAgreementCase>& info)
{
    return info.param.name;
}

struct MoeBwdAgreementCase
{
    const char* name;
    DataType doutput;
    DataType token;
    DataType dweight;
    DataType compute;
    double atol;
    double rtol;
};

std::ostream& operator<<(std::ostream& os, const MoeBwdAgreementCase& testCase)
{
    return os << "(doutput=" << testCase.doutput << ", token=" << testCase.token
              << ", dweight=" << testCase.dweight << ", compute=" << testCase.compute << ")";
}

std::string moeBwdAgreementCaseName(const ::testing::TestParamInfo<MoeBwdAgreementCase>& info)
{
    return info.param.name;
}

std::vector<uint8_t> int32Bytes(const std::vector<int32_t>& values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(int32_t));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

void expectMoeExecutorsAgree(const flatbuffers::FlatBufferBuilder& graph,
                             int64_t outputUid,
                             const std::unordered_map<int64_t, std::vector<int32_t>>& routingValues,
                             const AgreementOptions& options)
{
    auto* buffer = graph.GetBufferPointer();
    const size_t size = graph.GetSize();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(buffer, size);

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor(options.policy);
    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor gpuExecutor(
        options.policy);
    ASSERT_TRUE(cpuExecutor.isApplicable(buffer, size));
    ASSERT_TRUE(gpuExecutor.isApplicable(buffer, size));

    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
    {
        GTEST_SKIP() << "no device";
    }

    std::unordered_map<int64_t, std::vector<uint8_t>> host;
    std::unordered_map<int64_t, void*> cpuPack;
    std::unordered_map<int64_t, void*> gpuPack;
    std::vector<hipdnn_data_sdk::utilities::Workspace<>> device;
    device.reserve(wrapper.getTensorMap().size());

    for(const auto& [uid, tensor] : wrapper.getTensorMap())
    {
        const auto count = elementSpace(*tensor);
        std::vector<uint8_t> bytes;
        if(uid == outputUid)
        {
            bytes.assign(static_cast<size_t>(count) * elementBytes(tensor->data_type()), 0);
        }
        else if(const auto routingIt = routingValues.find(uid); routingIt != routingValues.end())
        {
            bytes = int32Bytes(routingIt->second);
            ASSERT_EQ(bytes.size(), static_cast<size_t>(count) * sizeof(int32_t));
        }
        else
        {
            bytes = randomBytes(tensor->data_type(),
                                count,
                                options.seed + static_cast<uint32_t>(uid),
                                options.low,
                                options.high);
        }

        device.emplace_back(std::max<size_t>(bytes.size(), 1));
        ASSERT_EQ(hipMemcpy(device.back().get(), bytes.data(), bytes.size(), hipMemcpyHostToDevice),
                  hipSuccess);
        gpuPack[uid] = device.back().get();
        host[uid] = std::move(bytes);
        cpuPack[uid] = host[uid].data();
    }

    gpuExecutor.execute(buffer, size, gpuPack);
    cpuExecutor.execute(buffer, size, cpuPack);

    const auto* outputTensor = wrapper.getTensorMap().at(outputUid);
    const auto& cpuBytes = host.at(outputUid);
    std::vector<uint8_t> gpuBytes(cpuBytes.size());
    ASSERT_EQ(
        hipMemcpy(gpuBytes.data(), gpuPack.at(outputUid), gpuBytes.size(), hipMemcpyDeviceToHost),
        hipSuccess);
    const auto expected = toDoubles(outputTensor->data_type(), cpuBytes);
    const auto actual = toDoubles(outputTensor->data_type(), gpuBytes);
    size_t reported = 0;
    for(size_t i = 0; i < expected.size(); ++i)
    {
        const double e = expected[i];
        const double a = actual[i];
        const bool same = (std::isnan(e) && std::isnan(a)) || e == a
                          || std::fabs(e - a) <= options.atol + options.rtol * std::fabs(e);
        if(!same && reported++ < 10)
        {
            ADD_FAILURE() << "output " << outputUid << " element " << i << ": CPU " << e << ", GPU "
                          << a;
        }
    }
}

} // namespace

class TestGpuMoeGroupedMatmulDataTypeParityDevice
    : public ::testing::TestWithParam<MoeFwdAgreementCase>
{
};

TEST_P(TestGpuMoeGroupedMatmulDataTypeParityDevice, ExecutorsAgree)
{
    const auto& testCase = GetParam();
    SCOPED_TRACE(::testing::PrintToString(testCase));

    const auto graph = moeGraph(testCase.token,
                                testCase.weight,
                                testCase.output,
                                DataType::INT32,
                                testCase.compute,
                                testCase.mode);

    std::unordered_map<int64_t, std::vector<int32_t>> routingValues;
    routingValues[3] = {0, 2};
    if(testCase.mode == MoeGroupedMatmulMode::GATHER)
    {
        routingValues[4] = {3, 1, 0, 2};
    }
    else if(testCase.mode == MoeGroupedMatmulMode::SCATTER)
    {
        routingValues[4] = {1, 0, 0, 1};
        routingValues[5] = {1, 0, 1, 0};
    }

    AgreementOptions options;
    options.low = -1.0;
    options.high = 1.0;
    options.atol = testCase.atol;
    options.rtol = testCase.rtol;
    expectMoeExecutorsAgree(graph, 6, routingValues, options);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuMoeGroupedMatmulDataTypeParityDevice,
                         ::testing::Values(MoeFwdAgreementCase{"NoneFloatStorageDoubleCompute",
                                                               MoeGroupedMatmulMode::NONE,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::DOUBLE,
                                                               1e-4,
                                                               1e-4},
                                           MoeFwdAgreementCase{"GatherFp8InputsFloatOutput",
                                                               MoeGroupedMatmulMode::GATHER,
                                                               DataType::FP8_E4M3,
                                                               DataType::FP8_E5M2,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               1e-4,
                                                               1e-4},
                                           MoeFwdAgreementCase{
                                               "ScatterHalfBfloat16InputsFp8FnuzOutput",
                                               MoeGroupedMatmulMode::SCATTER,
                                               DataType::HALF,
                                               DataType::BFLOAT16,
                                               DataType::FP8_E4M3_FNUZ,
                                               DataType::FLOAT,
                                               1e-2,
                                               3e-1}),
                         moeFwdAgreementCaseName);

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuMoeGroupedMatmulDataTypeParityDevice,
                         ::testing::Values(MoeFwdAgreementCase{"NoneFloatStorage",
                                                               MoeGroupedMatmulMode::NONE,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               1e-4,
                                                               1e-4},
                                           MoeFwdAgreementCase{"GatherHalfStorage",
                                                               MoeGroupedMatmulMode::GATHER,
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               DataType::FLOAT,
                                                               2e-3,
                                                               2e-3},
                                           MoeFwdAgreementCase{"ScatterBfloat16Storage",
                                                               MoeGroupedMatmulMode::SCATTER,
                                                               DataType::BFLOAT16,
                                                               DataType::BFLOAT16,
                                                               DataType::BFLOAT16,
                                                               DataType::FLOAT,
                                                               1e-2,
                                                               1e-2},
                                           MoeFwdAgreementCase{"NoneHalfInputsFloatOutput",
                                                               MoeGroupedMatmulMode::NONE,
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               1e-4,
                                                               1e-4},
                                           MoeFwdAgreementCase{"GatherBfloat16InputsFloatOutput",
                                                               MoeGroupedMatmulMode::GATHER,
                                                               DataType::BFLOAT16,
                                                               DataType::BFLOAT16,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               1e-4,
                                                               1e-4},
                                           MoeFwdAgreementCase{"ScatterFloatInputsHalfOutput",
                                                               MoeGroupedMatmulMode::SCATTER,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::HALF,
                                                               DataType::FLOAT,
                                                               2e-3,
                                                               2e-3},
                                           MoeFwdAgreementCase{"NoneFloatInputsBfloat16Output",
                                                               MoeGroupedMatmulMode::NONE,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::BFLOAT16,
                                                               DataType::FLOAT,
                                                               1e-2,
                                                               1e-2},
                                           MoeFwdAgreementCase{"GatherHalfStorageHalfCompute",
                                                               MoeGroupedMatmulMode::GATHER,
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               4e-2,
                                                               4e-2},
                                           MoeFwdAgreementCase{
                                               "ScatterBfloat16StorageBfloat16Compute",
                                               MoeGroupedMatmulMode::SCATTER,
                                               DataType::BFLOAT16,
                                               DataType::BFLOAT16,
                                               DataType::BFLOAT16,
                                               DataType::BFLOAT16,
                                               2e-1,
                                               1e-1}),
                         moeFwdAgreementCaseName);

class TestGpuMoeGroupedMatmulBwdDataTypeParityDevice
    : public ::testing::TestWithParam<MoeBwdAgreementCase>
{
};

TEST_P(TestGpuMoeGroupedMatmulBwdDataTypeParityDevice, ExecutorsAgree)
{
    const auto& testCase = GetParam();
    SCOPED_TRACE(::testing::PrintToString(testCase));

    const auto graph = moeBwdGraph(
        testCase.doutput, testCase.token, testCase.dweight, DataType::INT32, testCase.compute);

    const std::unordered_map<int64_t, std::vector<int32_t>> routingValues = {{3, {0, 2}}};

    AgreementOptions options;
    options.low = -1.0;
    options.high = 1.0;
    options.atol = testCase.atol;
    options.rtol = testCase.rtol;
    expectMoeExecutorsAgree(graph, 4, routingValues, options);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuMoeGroupedMatmulBwdDataTypeParityDevice,
                         ::testing::Values(MoeBwdAgreementCase{"FloatStorageDoubleCompute",
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::DOUBLE,
                                                               1e-4,
                                                               1e-4},
                                           MoeBwdAgreementCase{"Fp8InputsFloatOutput",
                                                               DataType::FP8_E4M3,
                                                               DataType::FP8_E5M2,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               1e-4,
                                                               1e-4},
                                           MoeBwdAgreementCase{"HalfBfloat16InputsFp8FnuzOutput",
                                                               DataType::HALF,
                                                               DataType::BFLOAT16,
                                                               DataType::FP8_E4M3_FNUZ,
                                                               DataType::FLOAT,
                                                               1e-2,
                                                               3e-1}),
                         moeBwdAgreementCaseName);

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuMoeGroupedMatmulBwdDataTypeParityDevice,
                         ::testing::Values(MoeBwdAgreementCase{"FloatStorage",
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               1e-4,
                                                               1e-4},
                                           MoeBwdAgreementCase{"HalfStorage",
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               DataType::FLOAT,
                                                               2e-3,
                                                               2e-3},
                                           MoeBwdAgreementCase{"Bfloat16Storage",
                                                               DataType::BFLOAT16,
                                                               DataType::BFLOAT16,
                                                               DataType::BFLOAT16,
                                                               DataType::FLOAT,
                                                               1e-2,
                                                               1e-2},
                                           MoeBwdAgreementCase{"HalfInputsFloatOutput",
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               1e-4,
                                                               1e-4},
                                           MoeBwdAgreementCase{"Bfloat16InputsFloatOutput",
                                                               DataType::BFLOAT16,
                                                               DataType::BFLOAT16,
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               1e-4,
                                                               1e-4},
                                           MoeBwdAgreementCase{"FloatInputsHalfOutput",
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::HALF,
                                                               DataType::FLOAT,
                                                               2e-3,
                                                               2e-3},
                                           MoeBwdAgreementCase{"FloatInputsBfloat16Output",
                                                               DataType::FLOAT,
                                                               DataType::FLOAT,
                                                               DataType::BFLOAT16,
                                                               DataType::FLOAT,
                                                               1e-2,
                                                               1e-2},
                                           MoeBwdAgreementCase{"HalfStorageHalfCompute",
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               DataType::HALF,
                                                               4e-2,
                                                               4e-2},
                                           MoeBwdAgreementCase{"Bfloat16StorageBfloat16Compute",
                                                               DataType::BFLOAT16,
                                                               DataType::BFLOAT16,
                                                               DataType::BFLOAT16,
                                                               DataType::BFLOAT16,
                                                               2e-1,
                                                               1e-1}),
                         moeBwdAgreementCaseName);
