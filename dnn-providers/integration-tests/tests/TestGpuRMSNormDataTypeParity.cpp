// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/RMSNormRules.hpp>

#include "ReferenceDataTypeTestUtils.hpp"
#include "ScalarTestUtils.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::test_utils::reference_types;
using namespace hipdnn_data_sdk::utilities;
using hipdnn_test_sdk::utilities::reference_rules::acceptsRMSNormBwd;
using hipdnn_test_sdk::utilities::reference_rules::acceptsRMSNormFwd;
using hipdnn_test_sdk::utilities::reference_rules::resolveRMSNormBwdDataTypes;
using hipdnn_test_sdk::utilities::reference_rules::resolveRMSNormFwdDataTypes;

namespace
{

constexpr int64_t X_UID = 1;
constexpr int64_t Y_UID = 2;
constexpr int64_t SCALE_UID = 3;
constexpr int64_t EPSILON_UID = 4;
constexpr int64_t BIAS_UID = 5;
constexpr int64_t INV_RMS_UID = 6;

constexpr int64_t DY_UID = 11;
constexpr int64_t DX_UID = 12;
constexpr int64_t DSCALE_UID = 13;
constexpr int64_t DBIAS_UID = 14;

constexpr double EPSILON = 1e-5;

const std::vector<int64_t> IO_DIMS = {2, 3, 4, 5};
// The scale is [1, C, H, W]: the statistics reduce over C, H and W
const std::vector<int64_t> SCALE_DIMS = {1, 3, 4, 5};
const std::vector<int64_t> INV_RMS_DIMS = {2, 1, 1, 1};

using Types = std::vector<DataType>;

// A sample of the types a graph can name that a reference could plausibly be asked about, chosen
// per role so that the ties between roles (scale and bias, the inverse RMS and the compute type)
// are exercised as well: the float types, an fp8 type, integer types and a wider float the
// references do not take in that role, and UNSET. The rule test covers every enumerator.
const Types& activationTypes()
{
    static const Types s_types
        = {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16, DataType::FP8_E4M3, DataType::INT8};
    return s_types;
}

const Types& scaleTypes()
{
    static const Types s_types
        = {DataType::FLOAT, DataType::HALF, DataType::FP8_E5M2, DataType::INT32, DataType::UNSET};
    return s_types;
}

const Types& biasTypes()
{
    static const Types s_types = {DataType::FLOAT, DataType::HALF, DataType::FP8_E5M2};
    return s_types;
}

const Types& invRmsTypes()
{
    static const Types s_types = {DataType::FLOAT, DataType::HALF, DataType::DOUBLE};
    return s_types;
}

const Types& computeTypes()
{
    static const Types s_types
        = {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16, DataType::INT32};
    return s_types;
}

// A forward graph; `bias` and `invRms` UNSET drop those tensors.
flatbuffers::FlatBufferBuilder rmsNormFwdGraph(DataType x,
                                               DataType scale,
                                               DataType bias,
                                               DataType y,
                                               DataType invRms,
                                               DataType compute,
                                               const TensorLayout& layout = TensorLayout::NCHW)
{
    const auto ioStrides = generateStrides(IO_DIMS, layout.strideOrder);
    const auto scaleStrides = generateStrides(SCALE_DIMS, layout.strideOrder);
    const auto invRmsStrides = generateStrides(INV_RMS_DIMS, layout.strideOrder);

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder, X_UID, "x", x, &ioStrides, &IO_DIMS));
    tensors.push_back(CreateTensorAttributesDirect(builder, Y_UID, "y", y, &ioStrides, &IO_DIMS));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, SCALE_UID, "scale", scale, &scaleStrides, &SCALE_DIMS));
    tensors.push_back(
        createScalarTensorAttributes(builder, EPSILON_UID, EPSILON, DataType::FLOAT, "epsilon"));
    std::optional<int64_t> biasUid;
    if(bias != DataType::UNSET)
    {
        biasUid = BIAS_UID;
        tensors.push_back(CreateTensorAttributesDirect(
            builder, BIAS_UID, "bias", bias, &scaleStrides, &SCALE_DIMS));
    }
    std::optional<int64_t> invRmsUid;
    if(invRms != DataType::UNSET)
    {
        invRmsUid = INV_RMS_UID;
        tensors.push_back(CreateTensorAttributesDirect(
            builder, INV_RMS_UID, "inv_rms", invRms, &invRmsStrides, &INV_RMS_DIMS));
    }

    const auto attributes = CreateRMSNormAttributes(
        builder, X_UID, SCALE_UID, EPSILON_UID, Y_UID, biasUid, invRmsUid);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        builder, "rmsnorm_fwd", compute, NodeAttributes::RMSNormAttributes, attributes.Union()));
    builder.Finish(
        CreateGraphDirect(builder, "rmsnorm_fwd_types", compute, scale, x, &tensors, &nodes));
    return builder;
}

// A backward graph with every role typed on its own; `dbias` UNSET drops that tensor.
flatbuffers::FlatBufferBuilder rmsNormBwdGraph(DataType dy,
                                               DataType x,
                                               DataType scale,
                                               DataType invRms,
                                               DataType dx,
                                               DataType dscale,
                                               DataType dbias,
                                               DataType compute,
                                               const TensorLayout& layout = TensorLayout::NCHW)
{
    const auto ioStrides = generateStrides(IO_DIMS, layout.strideOrder);
    const auto scaleStrides = generateStrides(SCALE_DIMS, layout.strideOrder);
    const auto invRmsStrides = generateStrides(INV_RMS_DIMS, layout.strideOrder);

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, DY_UID, "dy", dy, &ioStrides, &IO_DIMS));
    tensors.push_back(CreateTensorAttributesDirect(builder, X_UID, "x", x, &ioStrides, &IO_DIMS));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, SCALE_UID, "scale", scale, &scaleStrides, &SCALE_DIMS));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, INV_RMS_UID, "inv_rms", invRms, &invRmsStrides, &INV_RMS_DIMS));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, DX_UID, "dx", dx, &ioStrides, &IO_DIMS));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, DSCALE_UID, "dscale", dscale, &scaleStrides, &SCALE_DIMS));
    std::optional<int64_t> dbiasUid;
    if(dbias != DataType::UNSET)
    {
        dbiasUid = DBIAS_UID;
        tensors.push_back(CreateTensorAttributesDirect(
            builder, DBIAS_UID, "dbias", dbias, &scaleStrides, &SCALE_DIMS));
    }

    const auto attributes = CreateRMSNormBackwardAttributes(
        builder, DY_UID, X_UID, SCALE_UID, INV_RMS_UID, DX_UID, DSCALE_UID, dbiasUid);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "rmsnorm_bwd",
                                     compute,
                                     NodeAttributes::RMSNormBackwardAttributes,
                                     attributes.Union()));
    builder.Finish(
        CreateGraphDirect(builder, "rmsnorm_bwd_types", compute, scale, dx, &tensors, &nodes));
    return builder;
}

} // namespace

// Both executors accept an RMSNorm forward graph exactly when the shared rule accepts its data
// types, so neither can drift from the other or from the rule. A combination is (x, scale, bias,
// y, inverse RMS, compute), with the bias and the inverse RMS present.
TEST(TestGpuRMSNormDataTypeParity, FwdBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {activationTypes(),
         scaleTypes(),
         biasTypes(),
         activationTypes(),
         invRmsTypes(),
         computeTypes()},
        [](const TypeCombo& combo) {
            return rmsNormFwdGraph(combo[0], combo[1], combo[2], combo[3], combo[4], combo[5]);
        },
        [](const TypeCombo& combo) {
            return acceptsRMSNormFwd(resolveRMSNormFwdDataTypes(
                {combo[0], combo[1], combo[2], combo[3], combo[4], combo[5]}));
        });

    // The probe reaches the accepted set, not only declines: x and y in FLOAT, HALF, BFLOAT16 or
    // fp8 (four each); scale and bias equal in FLOAT or HALF (two pairs); the inverse RMS in
    // FLOAT, HALF or DOUBLE (three) independent of the compute type in FLOAT, DOUBLE, HALF or
    // BFLOAT16 (four).
    EXPECT_EQ(accepted, 4U * 4U * 2U * 3U * 4U);
}

// The same without the bias and the inverse RMS, which then take the scale's and the compute
// type. A combination is (x, scale, y, compute).
TEST(TestGpuRMSNormDataTypeParity, FwdWithoutOptionalTensorsBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {activationTypes(), scaleTypes(), activationTypes(), computeTypes()},
        [](const TypeCombo& combo) {
            return rmsNormFwdGraph(
                combo[0], combo[1], DataType::UNSET, combo[2], DataType::UNSET, combo[3]);
        },
        [](const TypeCombo& combo) {
            return acceptsRMSNormFwd(resolveRMSNormFwdDataTypes(
                {combo[0], combo[1], DataType::UNSET, combo[2], DataType::UNSET, combo[3]}));
        });

    EXPECT_EQ(accepted, 4U * 2U * 4U * 4U);
}

namespace
{

const Types& gradientInputTypes()
{
    static const Types s_types = activationTypes();
    return s_types;
}

const Types& inputTypes()
{
    static const Types s_types = {DataType::FLOAT, DataType::BFLOAT16};
    return s_types;
}

const Types& backwardScaleTypes()
{
    static const Types s_types
        = {DataType::FLOAT, DataType::HALF, DataType::UNSET, DataType::FP8_E5M2};
    return s_types;
}

const Types& backwardInvRmsTypes()
{
    static const Types s_types = {DataType::FLOAT, DataType::HALF};
    return s_types;
}

const Types& gradientOutputTypes()
{
    static const Types s_types = {DataType::FLOAT, DataType::HALF, DataType::INT8};
    return s_types;
}

const Types& backwardComputeTypes()
{
    static const Types s_types
        = {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::INT32};
    return s_types;
}

} // namespace

// Both executors accept an RMSNorm backward graph exactly when the shared rule accepts its data
// types; dy, x and dx are typed independently. A combination is (dy, x, scale, inverse RMS, dx,
// dscale, dbias, compute), with the dbias present.
TEST(TestGpuRMSNormDataTypeParity, BwdBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {gradientInputTypes(),
         inputTypes(),
         backwardScaleTypes(),
         backwardInvRmsTypes(),
         gradientOutputTypes(),
         biasTypes(),
         biasTypes(),
         backwardComputeTypes()},
        [](const TypeCombo& combo) {
            return rmsNormBwdGraph(
                combo[0], combo[1], combo[2], combo[3], combo[4], combo[5], combo[6], combo[7]);
        },
        [](const TypeCombo& combo) {
            return acceptsRMSNormBwd(resolveRMSNormBwdDataTypes(
                {combo[0], combo[1], combo[2], combo[3], combo[4], combo[5], combo[6], combo[7]}));
        });

    // dy in FLOAT, HALF, BFLOAT16 or fp8 (four), x in FLOAT or BFLOAT16 (two), scale with dscale
    // and dbias equal in FLOAT or HALF (two), dx in FLOAT or HALF (two), the inverse RMS in FLOAT
    // or HALF (two) independent of the compute type in FLOAT, DOUBLE or HALF (three).
    EXPECT_EQ(accepted, 4U * 2U * 2U * 2U * 2U * 3U);
}

// The same without the dbias, which then takes the scale's type. A combination is (dy, x, scale,
// inverse RMS, dx, dscale, compute).
TEST(TestGpuRMSNormDataTypeParity, BwdWithoutDbiasBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {gradientInputTypes(),
         inputTypes(),
         backwardScaleTypes(),
         backwardInvRmsTypes(),
         gradientOutputTypes(),
         biasTypes(),
         backwardComputeTypes()},
        [](const TypeCombo& combo) {
            return rmsNormBwdGraph(combo[0],
                                   combo[1],
                                   combo[2],
                                   combo[3],
                                   combo[4],
                                   combo[5],
                                   DataType::UNSET,
                                   combo[6]);
        },
        [](const TypeCombo& combo) {
            return acceptsRMSNormBwd(resolveRMSNormBwdDataTypes({combo[0],
                                                                 combo[1],
                                                                 combo[2],
                                                                 combo[3],
                                                                 combo[4],
                                                                 combo[5],
                                                                 DataType::UNSET,
                                                                 combo[6]}));
        });

    EXPECT_EQ(accepted, 4U * 2U * 2U * 2U * 2U * 3U);
}

namespace
{

struct Tolerance
{
    double atol;
    double rtol;
};

double unitRoundoff(DataType type)
{
    switch(type)
    {
    case DataType::DOUBLE:
        return 1e-12;
    case DataType::HALF:
        return 1e-3;
    case DataType::BFLOAT16:
        return 8e-3;
    case DataType::FP8_E4M3:
        return 0.125;
    case DataType::FP8_E5M2:
        return 0.25;
    default:
        return 1e-6;
    }
}

bool isNarrow(DataType type)
{
    return type == DataType::HALF || type == DataType::BFLOAT16;
}

bool isQuantized(DataType type)
{
    return type == DataType::FP8_E4M3 || type == DataType::FP8_E5M2;
}

// What two executors that round differently can differ by: the unit roundoff of the narrowest
// type in the node times a margin. A narrow compute type accumulates rounding over the
// normalized elements (the CPU rounds after every operation, the GPU reduces in a tree), and a
// quantized output can land one code away at a rounding boundary.
Tolerance agreementTolerance(const Types& storageTypes, DataType compute)
{
    double roundoff = unitRoundoff(compute);
    bool quantized = false;
    for(const auto type : storageTypes)
    {
        roundoff = std::max(roundoff, unitRoundoff(type));
        quantized = quantized || isQuantized(type);
    }
    double margin = 4.0;
    if(isNarrow(compute))
    {
        margin = 40.0;
    }
    else if(quantized)
    {
        margin = 2.0;
    }
    return {margin * roundoff + 1e-4, margin * roundoff + 1e-4};
}

AgreementOptions agreementOptions(const Types& storageTypes, DataType compute)
{
    const auto tolerance = agreementTolerance(storageTypes, compute);
    AgreementOptions options;
    options.atol = tolerance.atol;
    options.rtol = tolerance.rtol;
    // The backward node's inverse RMS: a plausible inverse root mean square, not arbitrary values
    options.inputRanges[INV_RMS_UID] = {0.5, 2.0};
    return options;
}

// One forward graph on both executors from the same random operands; y and the inverse RMS must
// agree within the tolerance for their types and compute type.
void expectFwdExecutorsAgreeWithInvRms(DataType x,
                                       DataType scale,
                                       DataType bias,
                                       DataType y,
                                       DataType invRms,
                                       DataType compute,
                                       const TensorLayout& layout = TensorLayout::NCHW)
{
    SCOPED_TRACE(describe({x, scale, bias, y, invRms, compute}));
    const auto graph = rmsNormFwdGraph(x, scale, bias, y, invRms, compute, layout);
    expectExecutorsAgree(
        graph, {Y_UID, INV_RMS_UID}, agreementOptions({x, scale, bias, y, invRms}, compute));
}

// The same with the inverse RMS in the compute type.
void expectFwdExecutorsAgree(DataType x,
                             DataType scale,
                             DataType bias,
                             DataType y,
                             DataType compute,
                             const TensorLayout& layout = TensorLayout::NCHW)
{
    expectFwdExecutorsAgreeWithInvRms(x, scale, bias, y, compute, compute, layout);
}

// One backward graph on both executors from the same random operands; dx, dscale and dbias must
// agree within the tolerance for their types and compute type. dscale and dbias are of the
// scale's type.
void expectBwdExecutorsAgreeWithInvRms(DataType dy,
                                       DataType x,
                                       DataType scale,
                                       DataType invRms,
                                       DataType dx,
                                       DataType compute,
                                       const TensorLayout& layout = TensorLayout::NCHW)
{
    SCOPED_TRACE(describe({dy, x, scale, invRms, dx, compute}));
    const auto graph = rmsNormBwdGraph(dy, x, scale, invRms, dx, scale, scale, compute, layout);
    expectExecutorsAgree(graph,
                         {DX_UID, DSCALE_UID, DBIAS_UID},
                         agreementOptions({dy, x, scale, invRms, dx}, compute));
}

// The same with the inverse RMS in the compute type.
void expectBwdExecutorsAgree(DataType dy,
                             DataType x,
                             DataType scale,
                             DataType dx,
                             DataType compute,
                             const TensorLayout& layout = TensorLayout::NCHW)
{
    expectBwdExecutorsAgreeWithInvRms(dy, x, scale, compute, dx, compute, layout);
}

} // namespace

namespace
{

struct FwdAgreementCase
{
    const char* name;
    DataType x;
    DataType scale;
    DataType bias;
    DataType y;
    DataType invRms;
    DataType compute;
    TensorLayout layout;
};

class TestGpuRMSNormFwdDataTypeAgreementDevice : public testing::TestWithParam<FwdAgreementCase>
{
};

template <typename Case>
std::string caseName(const testing::TestParamInfo<Case>& info)
{
    return info.param.name;
}

} // namespace

// The CPU and GPU references compute the same y and inverse RMS, one HipRTC compile per case.
// HALF and BFLOAT16 compute round in that type on both sides, as the node asks; the CPU already
// computed these in that type and the GPU always passed the node's compute type. The inverse RMS
// is a tensor of its own type, whatever the compute type: the kernels read and write it in that
// type.
TEST_P(TestGpuRMSNormFwdDataTypeAgreementDevice, ExecutorsAgree)
{
    const auto& param = GetParam();
    expectFwdExecutorsAgreeWithInvRms(
        param.x, param.scale, param.bias, param.y, param.invRms, param.compute, param.layout);
}

// One case per data type: DOUBLE compute (which also covers FLOAT), BFLOAT16 compute, and HALF
// compute with a FLOAT inverse RMS, which differs from the compute type.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormFwdDataTypeAgreementDevice,
                         testing::Values(FwdAgreementCase{"FloatComputeDouble",
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::DOUBLE,
                                                          DataType::DOUBLE,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"AllBfloat",
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"HalfComputeFloatInverseRms",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::HALF,
                                                          TensorLayout::NCHW}),
                         caseName<FwdAgreementCase>);

// The rest of the sample, as the cases of the standard tier cover each data type already: float
// compute, mixed precision (half activations with float scale and no bias, and y typed
// differently from x), HALF compute with the inverse RMS in the compute type, and FLOAT compute
// with a HALF inverse RMS.
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuRMSNormFwdDataTypeAgreementDevice,
                         testing::Values(FwdAgreementCase{"AllFloat",
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"HalfActivationsFloatScaleNoBias",
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::UNSET,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"BfloatInputFloatOutputNhwc",
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          TensorLayout::NHWC},
                                         FwdAgreementCase{"AllHalf",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"FloatComputeHalfInverseRms",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          TensorLayout::NCHW}),
                         caseName<FwdAgreementCase>);

TEST(TestGpuRMSNormDataTypeAgreementDevice, FwdQuantizedOperands)
{
    expectFwdExecutorsAgree(
        DataType::FP8_E4M3, DataType::HALF, DataType::UNSET, DataType::FP8_E5M2, DataType::FLOAT);
}

namespace
{

struct BwdAgreementCase
{
    const char* name;
    DataType dy;
    DataType x;
    DataType scale;
    DataType invRms;
    DataType dx;
    DataType compute;
    TensorLayout layout;
};

class TestGpuRMSNormBwdDataTypeAgreementDevice : public testing::TestWithParam<BwdAgreementCase>
{
};

} // namespace

// The CPU and GPU references compute the same dx, dscale and dbias, one HipRTC compile per case.
// HALF and BFLOAT16 compute round in that type on both sides, as the node asks. The inverse RMS
// input is read in its own type, not the compute type.
TEST_P(TestGpuRMSNormBwdDataTypeAgreementDevice, ExecutorsAgree)
{
    const auto& param = GetParam();
    expectBwdExecutorsAgreeWithInvRms(
        param.dy, param.x, param.scale, param.invRms, param.dx, param.compute, param.layout);
}

// One case per data type: DOUBLE compute (which also covers FLOAT), BFLOAT16 compute, and HALF
// compute with a FLOAT inverse RMS, which differs from the compute type.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormBwdDataTypeAgreementDevice,
                         testing::Values(BwdAgreementCase{"FloatComputeDouble",
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::DOUBLE,
                                                          DataType::FLOAT,
                                                          DataType::DOUBLE,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"AllBfloat",
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"HalfComputeFloatInverseRms",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          TensorLayout::NCHW}),
                         caseName<BwdAgreementCase>);

// The rest of the sample, as the cases of the standard tier cover each data type already: float
// compute, mixed precision (half activations with float scale, and dx typed differently from x),
// HALF compute with the inverse RMS in the compute type, and FLOAT compute with a HALF inverse
// RMS.
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuRMSNormBwdDataTypeAgreementDevice,
                         testing::Values(BwdAgreementCase{"AllFloat",
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"HalfActivationsFloatScale",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"BfloatInputHalfGradInputNhwc",
                                                          DataType::FLOAT,
                                                          DataType::BFLOAT16,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          TensorLayout::NHWC},
                                         BwdAgreementCase{"AllHalf",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"FloatComputeHalfInverseRms",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          TensorLayout::NCHW}),
                         caseName<BwdAgreementCase>);

TEST(TestGpuRMSNormDataTypeAgreementDevice, BwdQuantizedOperands)
{
    expectBwdExecutorsAgree(DataType::FP8_E5M2,
                            DataType::FP8_E4M3,
                            DataType::HALF,
                            DataType::FP8_E4M3,
                            DataType::FLOAT);
}

TEST(TestGpuRMSNormDataTypeAgreementDevice, FwdAndBwd2DAnd6DNonPacked)
{
    const std::vector<int64_t> dims = {2, 2, 2, 2, 3, 4};
    const std::vector<int64_t> scaleDims = {1, 1, 2, 2, 3, 4};
    const std::vector<int64_t> invRmsDims = {2, 2, 1, 1, 1, 1};
    const auto ioStrides = generateStrides(dims, {2, 0, 4, 1, 5, 3});
    const auto scaleStrides = generateStrides(scaleDims);
    const auto invRmsStrides = generateStrides(invRmsDims);

    flatbuffers::FlatBufferBuilder fwdBuilder;
    std::vector<flatbuffers::Offset<TensorAttributes>> fwdTensors;
    fwdTensors.push_back(
        CreateTensorAttributesDirect(fwdBuilder, X_UID, "x", DataType::FLOAT, &ioStrides, &dims));
    fwdTensors.push_back(
        CreateTensorAttributesDirect(fwdBuilder, Y_UID, "y", DataType::FLOAT, &ioStrides, &dims));
    fwdTensors.push_back(CreateTensorAttributesDirect(
        fwdBuilder, SCALE_UID, "scale", DataType::FLOAT, &scaleStrides, &scaleDims));
    fwdTensors.push_back(CreateTensorAttributesDirect(
        fwdBuilder, BIAS_UID, "bias", DataType::FLOAT, &scaleStrides, &scaleDims));
    fwdTensors.push_back(CreateTensorAttributesDirect(
        fwdBuilder, INV_RMS_UID, "inv_rms", DataType::FLOAT, &invRmsStrides, &invRmsDims));
    fwdTensors.push_back(createScalarTensorAttributes(
        fwdBuilder, EPSILON_UID, EPSILON, DataType::DOUBLE, "epsilon"));

    const auto fwdAttrs = CreateRMSNormAttributes(
        fwdBuilder, X_UID, SCALE_UID, EPSILON_UID, Y_UID, BIAS_UID, INV_RMS_UID);
    std::vector<flatbuffers::Offset<Node>> fwdNodes;
    fwdNodes.push_back(CreateNodeDirect(fwdBuilder,
                                        "rmsnorm_fwd_6d",
                                        DataType::FLOAT,
                                        NodeAttributes::RMSNormAttributes,
                                        fwdAttrs.Union()));
    fwdBuilder.Finish(CreateGraphDirect(fwdBuilder,
                                        "rmsnorm_fwd_6d",
                                        DataType::FLOAT,
                                        DataType::FLOAT,
                                        DataType::FLOAT,
                                        &fwdTensors,
                                        &fwdNodes));
    expectExecutorsAgree(fwdBuilder, {Y_UID, INV_RMS_UID});

    const std::vector<int64_t> dims2d = {4, 12};
    const std::vector<int64_t> scale2d = {1, 12};
    const std::vector<int64_t> invRms2d = {4, 1};
    const std::vector<int64_t> strides2d = {16, 1};
    const std::vector<int64_t> scaleStrides2d = {16, 1};
    const std::vector<int64_t> invRmsStrides2d = {2, 1};

    flatbuffers::FlatBufferBuilder bwdBuilder;
    std::vector<flatbuffers::Offset<TensorAttributes>> bwdTensors;
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwdBuilder, DY_UID, "dy", DataType::HALF, &strides2d, &dims2d));
    bwdTensors.push_back(
        CreateTensorAttributesDirect(bwdBuilder, X_UID, "x", DataType::HALF, &strides2d, &dims2d));
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwdBuilder, SCALE_UID, "scale", DataType::FLOAT, &scaleStrides2d, &scale2d));
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwdBuilder, INV_RMS_UID, "inv_rms", DataType::FLOAT, &invRmsStrides2d, &invRms2d));
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwdBuilder, DX_UID, "dx", DataType::HALF, &strides2d, &dims2d));
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwdBuilder, DSCALE_UID, "dscale", DataType::FLOAT, &scaleStrides2d, &scale2d));
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwdBuilder, DBIAS_UID, "dbias", DataType::FLOAT, &scaleStrides2d, &scale2d));

    const auto bwdAttrs = CreateRMSNormBackwardAttributes(
        bwdBuilder, DY_UID, X_UID, SCALE_UID, INV_RMS_UID, DX_UID, DSCALE_UID, DBIAS_UID);
    std::vector<flatbuffers::Offset<Node>> bwdNodes;
    bwdNodes.push_back(CreateNodeDirect(bwdBuilder,
                                        "rmsnorm_bwd_2d",
                                        DataType::FLOAT,
                                        NodeAttributes::RMSNormBackwardAttributes,
                                        bwdAttrs.Union()));
    bwdBuilder.Finish(CreateGraphDirect(bwdBuilder,
                                        "rmsnorm_bwd_2d",
                                        DataType::FLOAT,
                                        DataType::FLOAT,
                                        DataType::HALF,
                                        &bwdTensors,
                                        &bwdNodes));
    expectExecutorsAgree(bwdBuilder,
                         {DX_UID, DSCALE_UID, DBIAS_UID},
                         agreementOptions({DataType::HALF, DataType::FLOAT}, DataType::FLOAT));
}
