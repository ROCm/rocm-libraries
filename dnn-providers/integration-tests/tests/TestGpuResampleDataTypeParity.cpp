// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/reference_rules/ResampleRules.hpp>

#include "ReferenceDataTypeTestUtils.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::test_utils::reference_types;
using hipdnn_data_sdk::utilities::generateStrides;
using hipdnn_test_sdk::utilities::reference_rules::acceptsResampleBwd;
using hipdnn_test_sdk::utilities::reference_rules::acceptsResampleFwd;

namespace
{

constexpr int64_t FIRST_UID = 1;
constexpr int64_t SECOND_UID = 2;
constexpr int64_t INDEX_UID = 3;

// The tensors of a pooling node, NCHW. Forward is x (big) -> y (small); backward is dy (small)
// -> dx (big). The index tensor shares the small tensor's shape. A 3x3 window, stride 2 and
// padding 1 turn a 9x9 plane into 5x5, so edge windows are partial.
struct PoolShapes
{
    std::vector<int64_t> bigDims = {2, 3, 9, 9};
    std::vector<int64_t> smallDims = {2, 3, 5, 5};
    std::vector<int64_t> prePadding = {1, 1};
    std::vector<int64_t> postPadding = {1, 1};
    std::vector<int64_t> stride = {2, 2};
    std::vector<int64_t> window = {3, 3};
};

// A forward pooling graph. An index tensor of type `indexType` is part of the graph unless
// `indexType` is UNSET.
flatbuffers::FlatBufferBuilder resampleFwdGraph(
    DataType xType, DataType yType, DataType indexType, DataType computeType, ResampleMode mode)
{
    const PoolShapes shapes;
    const auto bigStrides = generateStrides(shapes.bigDims);
    const auto smallStrides = generateStrides(shapes.smallDims);
    const bool hasIndex = indexType != DataType::UNSET;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, FIRST_UID, "x", xType, &bigStrides, &shapes.bigDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, SECOND_UID, "y", yType, &smallStrides, &shapes.smallDims));
    if(hasIndex)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, INDEX_UID, "index", indexType, &smallStrides, &shapes.smallDims));
    }
    const auto attributes = CreateResampleFwdAttributesDirect(
        builder,
        FIRST_UID,
        SECOND_UID,
        hasIndex ? flatbuffers::Optional<int64_t>(INDEX_UID) : flatbuffers::nullopt,
        &shapes.prePadding,
        &shapes.postPadding,
        &shapes.stride,
        &shapes.window,
        mode,
        PaddingMode::ZERO_PAD,
        hasIndex ? flatbuffers::Optional<bool>(true) : flatbuffers::nullopt);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "resample_fwd",
                                     computeType,
                                     NodeAttributes::ResampleFwdAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "resample_fwd_parity", computeType, computeType, xType, &tensors, &nodes));
    return builder;
}

// A backward pooling graph. An index tensor of type `indexType` is part of the graph unless
// `indexType` is UNSET.
flatbuffers::FlatBufferBuilder resampleBwdGraph(
    DataType dyType, DataType dxType, DataType indexType, DataType computeType, ResampleMode mode)
{
    const PoolShapes shapes;
    const auto bigStrides = generateStrides(shapes.bigDims);
    const auto smallStrides = generateStrides(shapes.smallDims);
    const bool hasIndex = indexType != DataType::UNSET;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(
        builder, FIRST_UID, "dy", dyType, &smallStrides, &shapes.smallDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, SECOND_UID, "dx", dxType, &bigStrides, &shapes.bigDims));
    if(hasIndex)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, INDEX_UID, "index", indexType, &smallStrides, &shapes.smallDims));
    }
    const auto attributes = CreateResampleBwdAttributesDirect(
        builder,
        FIRST_UID,
        SECOND_UID,
        hasIndex ? flatbuffers::Optional<int64_t>(INDEX_UID) : flatbuffers::nullopt,
        &shapes.prePadding,
        &shapes.postPadding,
        &shapes.stride,
        &shapes.window,
        mode,
        PaddingMode::ZERO_PAD);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "resample_bwd",
                                     computeType,
                                     NodeAttributes::ResampleBwdAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "resample_bwd_parity", computeType, computeType, dyType, &tensors, &nodes));
    return builder;
}

// A sample of the storage and compute types a graph can name that a reference could plausibly
// be asked about: the float types, an integer type, two fp8 types (OCP and FNUZ) and UNSET. The
// rule test covers every enumerator.
const std::vector<DataType>& probedStorageTypes()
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

// The types an index tensor could be given: absent, the accepted one, and two others.
const std::vector<DataType>& probedIndexTypes()
{
    static const std::vector<DataType> s_types
        = {DataType::UNSET, DataType::INT32, DataType::INT64, DataType::FLOAT};
    return s_types;
}

const std::vector<DataType>& probedComputeTypes()
{
    static const std::vector<DataType> s_types = {DataType::UNSET,
                                                  DataType::FLOAT,
                                                  DataType::HALF,
                                                  DataType::BFLOAT16,
                                                  DataType::DOUBLE,
                                                  DataType::INT32};
    return s_types;
}

// Max pooling produces an index and its backward pass needs one; average pooling takes none. So
// a probed combination without an index tensor pools by average and one with an index tensor by
// maximum, and the data-type rule is the only thing that tells the combinations apart.
ResampleMode modeFor(DataType indexType)
{
    return indexType == DataType::UNSET ? ResampleMode::AVGPOOL_EXCLUDE_PADDING
                                        : ResampleMode::MAXPOOL;
}

} // namespace

// Both executors accept a resample forward graph exactly when the shared rule accepts its data
// types, so neither can drift from the other or from the rule. A combination is
// (x, y, index, compute).
TEST(TestGpuResampleDataTypeParity, FwdBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {probedStorageTypes(), probedStorageTypes(), probedIndexTypes(), probedComputeTypes()},
        [](const TypeCombo& combo) {
            return resampleFwdGraph(combo[0], combo[1], combo[2], combo[3], modeFor(combo[2]));
        },
        [](const TypeCombo& combo) {
            return acceptsResampleFwd({combo[0], combo[1], combo[2], combo[3]});
        });

    // The probe reaches the accepted set, not only declines: five storage types in each of two
    // roles (FLOAT, HALF, BFLOAT16 and two fp8 types), an absent or INT32 index and four
    // compute types.
    EXPECT_EQ(accepted, 5U * 5U * 2U * 4U);
}

// A combination is (dy, dx, index, compute).
TEST(TestGpuResampleDataTypeParity, BwdBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {probedStorageTypes(), probedStorageTypes(), probedIndexTypes(), probedComputeTypes()},
        [](const TypeCombo& combo) {
            return resampleBwdGraph(combo[0], combo[1], combo[2], combo[3], modeFor(combo[2]));
        },
        [](const TypeCombo& combo) {
            return acceptsResampleBwd({combo[0], combo[1], combo[2], combo[3]});
        });

    EXPECT_EQ(accepted, 5U * 5U * 2U * 4U);
}

TEST(TestGpuResampleDataTypeParity, BothExecutorsAgreeOnGeometryAndIndexApplicability)
{
    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor(
        hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH);
    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor gpuExecutor(
        hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH);

    const auto expectParity = [&](const flatbuffers::FlatBufferBuilder& builder, bool expected) {
        EXPECT_EQ(cpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()),
                  expected);
        EXPECT_EQ(gpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()),
                  expected);
    };

    // AVGPOOL with index declined on both
    expectParity(resampleFwdGraph(DataType::FLOAT,
                                  DataType::FLOAT,
                                  DataType::INT32,
                                  DataType::FLOAT,
                                  ResampleMode::AVGPOOL_EXCLUDE_PADDING),
                 false);
    expectParity(resampleBwdGraph(DataType::FLOAT,
                                  DataType::FLOAT,
                                  DataType::INT32,
                                  DataType::FLOAT,
                                  ResampleMode::AVGPOOL_INCLUDE_PADDING),
                 false);

    // generate_index = false with index present declined on both
    {
        const auto base = resampleFwdGraph(DataType::FLOAT,
                                           DataType::FLOAT,
                                           DataType::INT32,
                                           DataType::FLOAT,
                                           ResampleMode::MAXPOOL);
        const std::unique_ptr<GraphT> graphT(GetGraph(base.GetBufferPointer())->UnPack());
        graphT->nodes[0]->attributes.AsResampleFwdAttributes()->generate_index = false;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        expectParity(fbb, false);
    }

    // Invalid post_padding (>= window) declined on both
    {
        const auto base = resampleFwdGraph(DataType::FLOAT,
                                           DataType::FLOAT,
                                           DataType::UNSET,
                                           DataType::FLOAT,
                                           ResampleMode::AVGPOOL_EXCLUDE_PADDING);
        const std::unique_ptr<GraphT> graphT(GetGraph(base.GetBufferPointer())->UnPack());
        graphT->nodes[0]->attributes.AsResampleFwdAttributes()->post_padding = {3, 1};
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        expectParity(fbb, false);
    }

    // 1D spatial (rank 3) accepted on both (Fwd + Bwd)
    {
        const auto base = resampleFwdGraph(DataType::FLOAT,
                                           DataType::FLOAT,
                                           DataType::INT32,
                                           DataType::FLOAT,
                                           ResampleMode::MAXPOOL);
        const std::unique_ptr<GraphT> graphT(GetGraph(base.GetBufferPointer())->UnPack());
        graphT->tensors[0]->dims = {2, 3, 9};
        graphT->tensors[0]->strides = {27, 9, 1};
        graphT->tensors[1]->dims = {2, 3, 5};
        graphT->tensors[1]->strides = {15, 5, 1};
        graphT->tensors[2]->dims = {2, 3, 5};
        graphT->tensors[2]->strides = {15, 5, 1};
        auto* attrs = graphT->nodes[0]->attributes.AsResampleFwdAttributes();
        attrs->pre_padding = {1};
        attrs->post_padding = {1};
        attrs->stride = {2};
        attrs->window = {3};
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        expectParity(fbb, true);
    }
    {
        const auto base = resampleBwdGraph(DataType::FLOAT,
                                           DataType::FLOAT,
                                           DataType::INT32,
                                           DataType::FLOAT,
                                           ResampleMode::MAXPOOL);
        const std::unique_ptr<GraphT> graphT(GetGraph(base.GetBufferPointer())->UnPack());
        graphT->tensors[0]->dims = {2, 3, 5};
        graphT->tensors[0]->strides = {15, 5, 1};
        graphT->tensors[1]->dims = {2, 3, 9};
        graphT->tensors[1]->strides = {27, 9, 1};
        graphT->tensors[2]->dims = {2, 3, 5};
        graphT->tensors[2]->strides = {15, 5, 1};
        auto* attrs = graphT->nodes[0]->attributes.AsResampleBwdAttributes();
        attrs->pre_padding = {1};
        attrs->post_padding = {1};
        attrs->stride = {2};
        attrs->window = {3};
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        expectParity(fbb, true);
    }
}

namespace
{

// |cpu - gpu| <= atol + rtol * |cpu| on every output. The arithmetic matches (same compute type,
// the same window order on both executors), so the comparison is tight except where y is an fp8
// type, whose coarse steps turn a last-bit difference into a whole step.
AgreementOptions poolingTolerance(double atol, double rtol)
{
    AgreementOptions options;
    options.atol = atol;
    options.rtol = rtol;
    return options;
}

void expectFwdAgree(DataType xType,
                    DataType yType,
                    DataType computeType,
                    ResampleMode mode,
                    bool withIndex,
                    double atol,
                    double rtol)
{
    std::set<int64_t> outputs = {SECOND_UID};
    if(withIndex)
    {
        outputs.insert(INDEX_UID);
    }
    expectExecutorsAgree(
        resampleFwdGraph(
            xType, yType, withIndex ? DataType::INT32 : DataType::UNSET, computeType, mode),
        outputs,
        poolingTolerance(atol, rtol));
}

void expectBwdAgree(DataType dyType,
                    DataType dxType,
                    DataType computeType,
                    ResampleMode mode,
                    double atol,
                    double rtol)
{
    const bool withIndex = mode == ResampleMode::MAXPOOL;
    auto options = poolingTolerance(atol, rtol);
    // The index tensor holds flattened positions in the 9x9 plane.
    options.inputRanges[INDEX_UID] = {0, 80};
    expectExecutorsAgree(
        resampleBwdGraph(
            dyType, dxType, withIndex ? DataType::INT32 : DataType::UNSET, computeType, mode),
        {SECOND_UID},
        options);
}

// One forward comparison on both executors: (x, y, compute) types, the mode, whether the graph
// has an index tensor, and the tolerance.
struct FwdAgreementCase
{
    const char* name;
    DataType xType;
    DataType yType;
    DataType computeType;
    ResampleMode mode;
    bool withIndex;
    double atol;
    double rtol;
};

// One backward comparison: (dy, dx, compute) types, the mode and the tolerance. MAXPOOL carries
// an index tensor.
struct BwdAgreementCase
{
    const char* name;
    DataType dyType;
    DataType dxType;
    DataType computeType;
    ResampleMode mode;
    double atol;
    double rtol;
};

// The comparisons sample the type families: narrow and fp8 storage on either side, every compute
// type, with and without an index tensor. Each combination compiles its own HipRTC kernels, so
// the standard tier keeps the fewest per direction that still cover every data type (FLOAT,
// DOUBLE, HALF, BFLOAT16, the fp8 types the direction uses, and the INT32 index); the
// comprehensive tier runs the rest.
const std::vector<FwdAgreementCase> STANDARD_FWD_CASES = {
    {"BrainFloatDoubleCompute",
     DataType::BFLOAT16,
     DataType::BFLOAT16,
     DataType::DOUBLE,
     ResampleMode::AVGPOOL_EXCLUDE_PADDING,
     /*withIndex=*/false,
     1e-2,
     1e-2},
    {"EightBitInputHalfOutput",
     DataType::FP8_E4M3,
     DataType::HALF,
     DataType::FLOAT,
     ResampleMode::MAXPOOL,
     /*withIndex=*/true,
     1e-6,
     1e-6},
    {"FloatInputEightBitOutput",
     DataType::FLOAT,
     DataType::FP8_E5M2,
     DataType::FLOAT,
     ResampleMode::AVGPOOL_INCLUDE_PADDING,
     /*withIndex=*/false,
     1e-1,
     1.5e-1},
    {"EightBitFnuzInputMaxpool",
     DataType::FP8_E4M3_FNUZ,
     DataType::FP8_E4M3_FNUZ,
     DataType::FLOAT,
     ResampleMode::MAXPOOL,
     /*withIndex=*/false,
     1e-6,
     1e-6},
};

const std::vector<FwdAgreementCase> COMPREHENSIVE_FWD_CASES = {
    {"HalfInputFloatCompute",
     DataType::HALF,
     DataType::FLOAT,
     DataType::FLOAT,
     ResampleMode::MAXPOOL,
     /*withIndex=*/true,
     1e-6,
     1e-6},
    {"HalfComputeAverage",
     DataType::HALF,
     DataType::HALF,
     DataType::HALF,
     ResampleMode::AVGPOOL_INCLUDE_PADDING,
     /*withIndex=*/false,
     2e-2,
     1e-2},
};

const std::vector<BwdAgreementCase> STANDARD_BWD_CASES = {
    {"HalfInputFloatCompute",
     DataType::HALF,
     DataType::FLOAT,
     DataType::FLOAT,
     ResampleMode::MAXPOOL,
     1e-6,
     1e-6},
    {"FloatInputBrainFloatOutputDoubleCompute",
     DataType::FLOAT,
     DataType::BFLOAT16,
     DataType::DOUBLE,
     ResampleMode::AVGPOOL_EXCLUDE_PADDING,
     1e-2,
     1e-2},
    {"EightBitInputHalfOutput",
     DataType::FP8_E4M3,
     DataType::HALF,
     DataType::FLOAT,
     ResampleMode::AVGPOOL_INCLUDE_PADDING,
     2e-3,
     2e-3},
};

const std::vector<BwdAgreementCase> COMPREHENSIVE_BWD_CASES = {
    {"HalfComputeAverage",
     DataType::HALF,
     DataType::HALF,
     DataType::HALF,
     ResampleMode::AVGPOOL_INCLUDE_PADDING,
     2e-2,
     1e-2},
    {"BrainFloatInputMaxpool",
     DataType::BFLOAT16,
     DataType::BFLOAT16,
     DataType::FLOAT,
     ResampleMode::MAXPOOL,
     1e-6,
     1e-6},
};

template <typename Case>
std::string agreementCaseName(const testing::TestParamInfo<Case>& info)
{
    return info.param.name;
}

} // namespace

class TestGpuResampleFwdDataTypeAgreementDevice : public testing::TestWithParam<FwdAgreementCase>
{
};

TEST_P(TestGpuResampleFwdDataTypeAgreementDevice, ExecutorsAgree)
{
    const auto& param = GetParam();
    expectFwdAgree(param.xType,
                   param.yType,
                   param.computeType,
                   param.mode,
                   param.withIndex,
                   param.atol,
                   param.rtol);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuResampleFwdDataTypeAgreementDevice,
                         testing::ValuesIn(STANDARD_FWD_CASES),
                         agreementCaseName<FwdAgreementCase>);
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuResampleFwdDataTypeAgreementDevice,
                         testing::ValuesIn(COMPREHENSIVE_FWD_CASES),
                         agreementCaseName<FwdAgreementCase>);

class TestGpuResampleBwdDataTypeAgreementDevice : public testing::TestWithParam<BwdAgreementCase>
{
};

TEST_P(TestGpuResampleBwdDataTypeAgreementDevice, ExecutorsAgree)
{
    const auto& param = GetParam();
    expectBwdAgree(
        param.dyType, param.dxType, param.computeType, param.mode, param.atol, param.rtol);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuResampleBwdDataTypeAgreementDevice,
                         testing::ValuesIn(STANDARD_BWD_CASES),
                         agreementCaseName<BwdAgreementCase>);
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuResampleBwdDataTypeAgreementDevice,
                         testing::ValuesIn(COMPREHENSIVE_BWD_CASES),
                         agreementCaseName<BwdAgreementCase>);
