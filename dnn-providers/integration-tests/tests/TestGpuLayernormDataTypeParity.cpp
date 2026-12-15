// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/LayernormRules.hpp>

#include "LayernormFwdGraphTestUtils.hpp"
#include "ReferenceDataTypeTestUtils.hpp"
#include "ScalarTestUtils.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::test_utils::reference_types;
using namespace hipdnn_data_sdk::utilities;
using hipdnn_test_sdk::utilities::reference_rules::acceptsLayernormBwd;
using hipdnn_test_sdk::utilities::reference_rules::acceptsLayernormFwd;
using hipdnn_test_sdk::utilities::reference_rules::resolveLayernormBwdDataTypes;
using hipdnn_test_sdk::utilities::reference_rules::resolveLayernormFwdDataTypes;

namespace
{

constexpr int64_t X_UID = 1;
constexpr int64_t Y_UID = 2;
constexpr int64_t SCALE_UID = 3;
constexpr int64_t BIAS_UID = 4;
constexpr int64_t EPS_UID = 5;
constexpr int64_t MEAN_UID = 6;
constexpr int64_t INV_VARIANCE_UID = 7;

constexpr int64_t DY_UID = 11;
constexpr int64_t DX_UID = 12;
constexpr int64_t DSCALE_UID = 13;
constexpr int64_t DBIAS_UID = 14;

const std::vector<int64_t> IO_DIMS = {2, 3, 4, 5};
constexpr int64_t NORMALIZED_DIM_COUNT = 3;

using Types = std::vector<DataType>;

// A sample of the types a graph can name that a reference could plausibly be asked about, chosen
// per role so that the ties between roles (scale and bias, the two statistics) are exercised as
// well: the float types, an fp8 type, integer types and a wider float the references do not take
// in that role, and UNSET. The rule test covers every enumerator.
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

const Types& statisticsTypes()
{
    static const Types s_types
        = {DataType::FLOAT, DataType::HALF, DataType::DOUBLE, DataType::INT8, DataType::FP8_E4M3};
    return s_types;
}

const Types& computeTypes()
{
    static const Types s_types
        = {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16, DataType::INT32};
    return s_types;
}

// A forward graph; `statistics` UNSET drops the mean and inverse variance tensors.
flatbuffers::FlatBufferBuilder layernormFwdGraph(DataType x,
                                                 DataType scaleBias,
                                                 DataType statistics,
                                                 DataType y,
                                                 DataType compute,
                                                 const TensorLayout& layout = TensorLayout::NCHW)
{
    const bool hasStatistics = statistics != DataType::UNSET;
    return createLayernormFwdGraph(
        X_UID,
        Y_UID,
        SCALE_UID,
        BIAS_UID,
        EPS_UID,
        hasStatistics ? std::optional<int64_t>(MEAN_UID) : std::nullopt,
        hasStatistics ? std::optional<int64_t>(INV_VARIANCE_UID) : std::nullopt,
        IO_DIMS,
        layout,
        LAYERNORM_DEFAULT_EPSILON,
        NORMALIZED_DIM_COUNT,
        x,
        y,
        scaleBias,
        hasStatistics ? std::optional<DataType>(statistics) : std::nullopt,
        compute,
        DataType::FLOAT);
}

// A backward graph with every role typed on its own; `statistics` UNSET drops the mean and
// inverse variance tensors.
flatbuffers::FlatBufferBuilder layernormBwdGraph(DataType dy,
                                                 DataType x,
                                                 DataType scale,
                                                 DataType dx,
                                                 DataType dscale,
                                                 DataType dbias,
                                                 DataType statistics,
                                                 DataType compute,
                                                 const TensorLayout& layout = TensorLayout::NCHW)
{
    const int64_t normalizedDim = static_cast<int64_t>(IO_DIMS.size()) - NORMALIZED_DIM_COUNT;
    std::vector<int64_t> normDims(IO_DIMS.size(), 1);
    std::vector<int64_t> batchDims(IO_DIMS.size(), 1);
    for(size_t i = 0; i < IO_DIMS.size(); ++i)
    {
        if(static_cast<int64_t>(i) < normalizedDim)
        {
            batchDims[i] = IO_DIMS[i];
        }
        else
        {
            normDims[i] = IO_DIMS[i];
        }
    }
    const auto ioStrides = generateStrides(IO_DIMS, layout.strideOrder);
    const auto normStrides = generateStrides(normDims, layout.strideOrder);
    const auto batchStrides = generateStrides(batchDims, layout.strideOrder);

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, DY_UID, "dy", dy, &ioStrides, &IO_DIMS));
    tensors.push_back(CreateTensorAttributesDirect(builder, X_UID, "x", x, &ioStrides, &IO_DIMS));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, SCALE_UID, "scale", scale, &normStrides, &normDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, DX_UID, "dx", dx, &ioStrides, &IO_DIMS));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, DSCALE_UID, "dscale", dscale, &normStrides, &normDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, DBIAS_UID, "dbias", dbias, &normStrides, &normDims));
    tensors.push_back(createScalarTensorAttributes(
        builder, EPS_UID, LAYERNORM_DEFAULT_EPSILON, DataType::FLOAT, "epsilon"));
    std::optional<int64_t> meanUid;
    std::optional<int64_t> invVarianceUid;
    if(statistics != DataType::UNSET)
    {
        meanUid = MEAN_UID;
        invVarianceUid = INV_VARIANCE_UID;
        tensors.push_back(CreateTensorAttributesDirect(
            builder, MEAN_UID, "mean", statistics, &batchStrides, &batchDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, INV_VARIANCE_UID, "inv_variance", statistics, &batchStrides, &batchDims));
    }

    const auto attributes = CreateLayernormBackwardAttributes(builder,
                                                              DY_UID,
                                                              X_UID,
                                                              SCALE_UID,
                                                              meanUid,
                                                              invVarianceUid,
                                                              EPS_UID,
                                                              DX_UID,
                                                              DSCALE_UID,
                                                              DBIAS_UID,
                                                              NORMALIZED_DIM_COUNT);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "layernorm_bwd",
                                     compute,
                                     NodeAttributes::LayernormBackwardAttributes,
                                     attributes.Union()));
    builder.Finish(
        CreateGraphDirect(builder, "layernorm_bwd_types", compute, scale, dx, &tensors, &nodes));
    return builder;
}

} // namespace

// Both executors accept a LayerNorm forward graph exactly when the shared rule accepts its data
// types, so neither can drift from the other or from the rule. A combination is (x, scale and
// bias, statistics, y, compute), with the mean and inverse variance present.
TEST(TestGpuLayernormDataTypeParity, FwdBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {activationTypes(), scaleTypes(), statisticsTypes(), activationTypes(), computeTypes()},
        [](const TypeCombo& combo) {
            return layernormFwdGraph(combo[0], combo[1], combo[2], combo[3], combo[4]);
        },
        [](const TypeCombo& combo) {
            return acceptsLayernormFwd(resolveLayernormFwdDataTypes(
                {combo[0], combo[1], combo[1], combo[3], combo[2], combo[2], combo[4]}));
        });

    // The probe reaches the accepted set, not only declines: x and y in FLOAT, HALF, BFLOAT16 or
    // fp8 (four each), scale in FLOAT or HALF (two), statistics in FLOAT or HALF (two) and four
    // compute types.
    EXPECT_EQ(accepted, 4U * 4U * 2U * 2U * 4U);
}

// The same without the statistics, which then take scale's type. A combination is (x, scale and
// bias, y, compute).
TEST(TestGpuLayernormDataTypeParity, FwdWithoutStatisticsBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {activationTypes(), scaleTypes(), activationTypes(), computeTypes()},
        [](const TypeCombo& combo) {
            return layernormFwdGraph(combo[0], combo[1], DataType::UNSET, combo[2], combo[3]);
        },
        [](const TypeCombo& combo) {
            return acceptsLayernormFwd(resolveLayernormFwdDataTypes({combo[0],
                                                                     combo[1],
                                                                     combo[1],
                                                                     combo[2],
                                                                     DataType::UNSET,
                                                                     DataType::UNSET,
                                                                     combo[3]}));
        });

    EXPECT_EQ(accepted, 4U * 4U * 2U * 4U);
}

namespace
{

const Types& gradientInputTypes()
{
    static const Types s_types = {DataType::FLOAT, DataType::INT8, DataType::FP8_E5M2};
    return s_types;
}

const Types& inputTypes()
{
    static const Types s_types = {DataType::FLOAT, DataType::BFLOAT16};
    return s_types;
}

const Types& gradientOutputTypes()
{
    static const Types s_types = {DataType::FLOAT, DataType::HALF, DataType::INT8};
    return s_types;
}

const Types& scaleGradientTypes()
{
    static const Types s_types = {DataType::FLOAT, DataType::HALF};
    return s_types;
}

const Types& backwardScaleTypes()
{
    static const Types s_types
        = {DataType::FLOAT, DataType::HALF, DataType::UNSET, DataType::FP8_E5M2};
    return s_types;
}

const Types& backwardStatisticsTypes()
{
    static const Types s_types = {DataType::FLOAT, DataType::DOUBLE, DataType::FP8_E4M3};
    return s_types;
}

const Types& backwardComputeTypes()
{
    static const Types s_types
        = {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::INT32};
    return s_types;
}

} // namespace

// Both executors accept a LayerNorm backward graph exactly when the shared rule accepts its data
// types; dy, x and dx are typed independently. A combination is (dy, x, scale, dx, dscale,
// dbias, statistics, compute), with the mean and inverse variance present.
TEST(TestGpuLayernormDataTypeParity, BwdBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {gradientInputTypes(),
         inputTypes(),
         backwardScaleTypes(),
         gradientOutputTypes(),
         scaleGradientTypes(),
         scaleGradientTypes(),
         backwardStatisticsTypes(),
         backwardComputeTypes()},
        [](const TypeCombo& combo) {
            return layernormBwdGraph(
                combo[0], combo[1], combo[2], combo[3], combo[4], combo[5], combo[6], combo[7]);
        },
        [](const TypeCombo& combo) {
            return acceptsLayernormBwd(resolveLayernormBwdDataTypes({combo[0],
                                                                     combo[1],
                                                                     combo[2],
                                                                     combo[3],
                                                                     combo[4],
                                                                     combo[5],
                                                                     combo[6],
                                                                     combo[6],
                                                                     combo[7]}));
        });

    // dy in FLOAT or fp8 (two), x in FLOAT or BFLOAT16 (two), scale in FLOAT or HALF (two), dx in
    // FLOAT or HALF (two), dscale and dbias equal to scale (one each), statistics in FLOAT (one)
    // and compute in FLOAT, DOUBLE or HALF (three).
    EXPECT_EQ(accepted, 2U * 2U * 2U * 2U * 1U * 1U * 1U * 3U);
}

// The same without the statistics, which then take scale's type. A combination is (dy, x, scale,
// dscale, dbias, compute).
TEST(TestGpuLayernormDataTypeParity, BwdWithoutStatisticsBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {gradientInputTypes(),
         inputTypes(),
         backwardScaleTypes(),
         gradientOutputTypes(),
         scaleGradientTypes(),
         scaleGradientTypes(),
         backwardComputeTypes()},
        [](const TypeCombo& combo) {
            return layernormBwdGraph(combo[0],
                                     combo[1],
                                     combo[2],
                                     combo[3],
                                     combo[4],
                                     combo[5],
                                     DataType::UNSET,
                                     combo[6]);
        },
        [](const TypeCombo& combo) {
            return acceptsLayernormBwd(resolveLayernormBwdDataTypes({combo[0],
                                                                     combo[1],
                                                                     combo[2],
                                                                     combo[3],
                                                                     combo[4],
                                                                     combo[5],
                                                                     DataType::UNSET,
                                                                     DataType::UNSET,
                                                                     combo[6]}));
        });

    EXPECT_EQ(accepted, 2U * 2U * 2U * 2U * 1U * 1U * 3U);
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
    // Statistics given as inputs of the backward node: a plausible mean and inverse standard
    // deviation, not arbitrary values
    options.inputRanges[MEAN_UID] = {-0.5, 0.5};
    options.inputRanges[INV_VARIANCE_UID] = {0.5, 2.0};
    return options;
}

// One forward graph on both executors from the same random operands; y and the statistics must
// agree within the tolerance for their types and compute type.
void expectFwdExecutorsAgree(DataType x,
                             DataType scaleBias,
                             DataType statistics,
                             DataType y,
                             DataType compute,
                             const TensorLayout& layout = TensorLayout::NCHW)
{
    SCOPED_TRACE(describe({x, scaleBias, statistics, y, compute}));
    const auto graph = layernormFwdGraph(x, scaleBias, statistics, y, compute, layout);
    std::set<int64_t> outputs = {Y_UID};
    if(statistics != DataType::UNSET)
    {
        outputs.insert(MEAN_UID);
        outputs.insert(INV_VARIANCE_UID);
    }
    expectExecutorsAgree(graph, outputs, agreementOptions({x, scaleBias, statistics, y}, compute));
}

// One backward graph on both executors from the same random operands; dx, dscale and dbias must
// agree within the tolerance for their types and compute type.
void expectBwdExecutorsAgree(DataType dy,
                             DataType x,
                             DataType scale,
                             DataType dx,
                             DataType statistics,
                             DataType compute,
                             const TensorLayout& layout = TensorLayout::NCHW)
{
    SCOPED_TRACE(describe({dy, x, scale, dx, statistics, compute}));
    const auto graph
        = layernormBwdGraph(dy, x, scale, dx, scale, scale, statistics, compute, layout);
    expectExecutorsAgree(graph,
                         {DX_UID, DSCALE_UID, DBIAS_UID},
                         agreementOptions({dy, x, scale, dx, statistics}, compute));
}

} // namespace

namespace
{

struct FwdAgreementCase
{
    const char* name;
    DataType x;
    DataType scaleBias;
    DataType statistics;
    DataType y;
    DataType compute;
    TensorLayout layout;
};

class TestGpuLayernormFwdDataTypeAgreementDevice : public testing::TestWithParam<FwdAgreementCase>
{
};

template <typename Case>
std::string caseName(const testing::TestParamInfo<Case>& info)
{
    return info.param.name;
}

} // namespace

// The CPU and GPU references compute the same y, mean and inverse variance, one HipRTC compile
// per case. HALF and BFLOAT16 compute round in that type on both sides, as the node asks; the
// CPU used to compute these in FLOAT whatever the node said.
TEST_P(TestGpuLayernormFwdDataTypeAgreementDevice, ExecutorsAgree)
{
    const auto& param = GetParam();
    expectFwdExecutorsAgree(
        param.x, param.scaleBias, param.statistics, param.y, param.compute, param.layout);
}

// One case per data type: DOUBLE compute (which also covers FLOAT), and HALF and BFLOAT16 in
// every role.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormFwdDataTypeAgreementDevice,
                         testing::Values(FwdAgreementCase{"FloatComputeDouble",
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::DOUBLE,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"AllHalf",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"AllBfloat",
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"HalfStorageBfloatCompute",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::BFLOAT16,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"BfloatStorageHalfCompute",
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::HALF,
                                                          TensorLayout::NCHW}),
                         caseName<FwdAgreementCase>);

// The rest of the sample, as the cases of the standard tier cover each data type already: float
// compute, mixed precision (half or bfloat16 activations with float scale and statistics), and
// the inference phase, whose statistics take scale's type. The BFLOAT16 cases without statistics
// have float scale and bias.
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuLayernormFwdDataTypeAgreementDevice,
                         testing::Values(FwdAgreementCase{"AllFloat",
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"HalfActivationsFloatScale",
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          TensorLayout::NCHW},
                                         FwdAgreementCase{"BfloatNoStatisticsFloatComputeNhwc",
                                                          DataType::BFLOAT16,
                                                          DataType::FLOAT,
                                                          DataType::UNSET,
                                                          DataType::BFLOAT16,
                                                          DataType::FLOAT,
                                                          TensorLayout::NHWC},
                                         FwdAgreementCase{"BfloatNoStatisticsBfloatComputeNhwc",
                                                          DataType::BFLOAT16,
                                                          DataType::FLOAT,
                                                          DataType::UNSET,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          TensorLayout::NHWC}),
                         caseName<FwdAgreementCase>);

TEST(TestGpuLayernormDataTypeAgreementDevice, FwdQuantizedOperands)
{
    expectFwdExecutorsAgree(
        DataType::FP8_E4M3, DataType::HALF, DataType::FLOAT, DataType::FP8_E5M2, DataType::FLOAT);
}

namespace
{

struct BwdAgreementCase
{
    const char* name;
    DataType dy;
    DataType x;
    DataType scale;
    DataType dx;
    DataType statistics;
    DataType compute;
    TensorLayout layout;
};

class TestGpuLayernormBwdDataTypeAgreementDevice : public testing::TestWithParam<BwdAgreementCase>
{
};

} // namespace

TEST_P(TestGpuLayernormBwdDataTypeAgreementDevice, ExecutorsAgree)
{
    const auto& param = GetParam();
    expectBwdExecutorsAgree(
        param.dy, param.x, param.scale, param.dx, param.statistics, param.compute, param.layout);
}

// One case per data type: DOUBLE compute (which also covers FLOAT), and HALF and BFLOAT16 compute
// without the statistics, which the references recompute from x in the compute type and which runs
// the kernel's reciprocal square root.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormBwdDataTypeAgreementDevice,
                         testing::Values(BwdAgreementCase{"FloatComputeDouble",
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::DOUBLE,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"HalfNoStatistics",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::UNSET,
                                                          DataType::HALF,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"BfloatNoStatisticsNhwc",
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::UNSET,
                                                          DataType::BFLOAT16,
                                                          TensorLayout::NHWC},
                                         BwdAgreementCase{"HalfStorageBfloatCompute",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::BFLOAT16,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"BfloatStorageHalfComputeNoStatistics",
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::UNSET,
                                                          DataType::HALF,
                                                          TensorLayout::NCHW}),
                         caseName<BwdAgreementCase>);

// The rest of the sample, as the cases of the standard tier cover each data type already. The
// mixed-precision cases (half or bfloat16 activations with float scale and statistics) and the
// cases whose statistics come with the node run the same kernels with other types.
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuLayernormBwdDataTypeAgreementDevice,
                         testing::Values(BwdAgreementCase{"HalfActivationsFloatScale",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"BfloatNoStatisticsFloatComputeNhwc",
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::FLOAT,
                                                          DataType::BFLOAT16,
                                                          DataType::UNSET,
                                                          DataType::FLOAT,
                                                          TensorLayout::NHWC},
                                         BwdAgreementCase{"HalfStatisticsFloatCompute",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"AllHalf",
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          DataType::HALF,
                                                          TensorLayout::NCHW},
                                         BwdAgreementCase{"AllBfloat",
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          DataType::BFLOAT16,
                                                          TensorLayout::NCHW}),
                         caseName<BwdAgreementCase>);

// dx typed differently from x (Jira ALMIOPEN-3614): both references read x and write dx in their
// own types.
TEST(TestGpuLayernormDataTypeAgreementDevice, BwdGradientTypeDifferentFromInputType)
{
    expectBwdExecutorsAgree(DataType::FLOAT,
                            DataType::HALF,
                            DataType::FLOAT,
                            DataType::FLOAT,
                            DataType::FLOAT,
                            DataType::FLOAT);
}

TEST(TestGpuLayernormDataTypeAgreementDevice, BwdQuantizedOperands)
{
    expectBwdExecutorsAgree(DataType::FP8_E5M2,
                            DataType::FP8_E4M3,
                            DataType::HALF,
                            DataType::FP8_E4M3,
                            DataType::FLOAT,
                            DataType::FLOAT);
}

TEST(TestGpuLayernormDataTypeAgreementDevice, FwdAndBwd2DAnd6DAndNonPacked)
{
    const std::vector<int64_t> dims2d = {4, 12};
    const std::vector<int64_t> norm2d = {12};
    const std::vector<int64_t> stat2d = {4};
    const std::vector<int64_t> strides2d = {16, 1};
    const std::vector<int64_t> normStrides2d = {1};
    const std::vector<int64_t> statStrides2d = {2};

    const auto fwd2d = createLayernormFwdGraph(X_UID,
                                               Y_UID,
                                               SCALE_UID,
                                               BIAS_UID,
                                               EPS_UID,
                                               MEAN_UID,
                                               INV_VARIANCE_UID,
                                               dims2d,
                                               dims2d,
                                               norm2d,
                                               norm2d,
                                               stat2d,
                                               stat2d,
                                               strides2d,
                                               strides2d,
                                               normStrides2d,
                                               normStrides2d,
                                               statStrides2d,
                                               statStrides2d,
                                               LAYERNORM_DEFAULT_EPSILON,
                                               1,
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               DataType::FLOAT);
    expectExecutorsAgree(fwd2d, {Y_UID, MEAN_UID, INV_VARIANCE_UID});

    const std::vector<int64_t> dims6d = {2, 2, 2, 2, 3, 4};
    const std::vector<int64_t> norm6d = {1, 1, 2, 2, 3, 4};
    const std::vector<int64_t> stat6d = {2, 2, 1, 1, 1, 1};
    const auto strides6d = generateStrides(dims6d, {2, 0, 4, 1, 5, 3});
    const auto normStrides6d = generateStrides(norm6d);
    const auto statStrides6d = generateStrides(stat6d);

    const auto fwd6d = createLayernormFwdGraph(X_UID,
                                               Y_UID,
                                               SCALE_UID,
                                               BIAS_UID,
                                               EPS_UID,
                                               MEAN_UID,
                                               INV_VARIANCE_UID,
                                               dims6d,
                                               dims6d,
                                               norm6d,
                                               norm6d,
                                               stat6d,
                                               stat6d,
                                               strides6d,
                                               strides6d,
                                               normStrides6d,
                                               normStrides6d,
                                               statStrides6d,
                                               statStrides6d,
                                               LAYERNORM_DEFAULT_EPSILON,
                                               4,
                                               DataType::HALF,
                                               DataType::HALF,
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               DataType::DOUBLE);
    expectExecutorsAgree(fwd6d,
                         {Y_UID, MEAN_UID, INV_VARIANCE_UID},
                         agreementOptions({DataType::HALF, DataType::FLOAT}, DataType::FLOAT));

    flatbuffers::FlatBufferBuilder bwd2dBuilder;
    std::vector<flatbuffers::Offset<TensorAttributes>> bwdTensors;
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwd2dBuilder, DY_UID, "dy", DataType::FLOAT, &strides2d, &dims2d));
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwd2dBuilder, X_UID, "x", DataType::FLOAT, &strides2d, &dims2d));
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwd2dBuilder, SCALE_UID, "scale", DataType::FLOAT, &normStrides2d, &norm2d));
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwd2dBuilder, DX_UID, "dx", DataType::FLOAT, &strides2d, &dims2d));
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwd2dBuilder, DSCALE_UID, "dscale", DataType::FLOAT, &normStrides2d, &norm2d));
    bwdTensors.push_back(CreateTensorAttributesDirect(
        bwd2dBuilder, DBIAS_UID, "dbias", DataType::FLOAT, &normStrides2d, &norm2d));
    bwdTensors.push_back(createScalarTensorAttributes(
        bwd2dBuilder, EPS_UID, LAYERNORM_DEFAULT_EPSILON, DataType::FLOAT, "epsilon"));

    const auto bwdAttrs = CreateLayernormBackwardAttributes(bwd2dBuilder,
                                                            DY_UID,
                                                            X_UID,
                                                            SCALE_UID,
                                                            flatbuffers::nullopt,
                                                            flatbuffers::nullopt,
                                                            EPS_UID,
                                                            DX_UID,
                                                            DSCALE_UID,
                                                            DBIAS_UID,
                                                            1);
    std::vector<flatbuffers::Offset<Node>> bwdNodes;
    bwdNodes.push_back(CreateNodeDirect(bwd2dBuilder,
                                        "layernorm_bwd_2d",
                                        DataType::FLOAT,
                                        NodeAttributes::LayernormBackwardAttributes,
                                        bwdAttrs.Union()));
    bwd2dBuilder.Finish(CreateGraphDirect(bwd2dBuilder,
                                          "layernorm_bwd_2d",
                                          DataType::FLOAT,
                                          DataType::FLOAT,
                                          DataType::FLOAT,
                                          &bwdTensors,
                                          &bwdNodes));
    expectExecutorsAgree(bwd2dBuilder, {DX_UID, DSCALE_UID, DBIAS_UID});
}
