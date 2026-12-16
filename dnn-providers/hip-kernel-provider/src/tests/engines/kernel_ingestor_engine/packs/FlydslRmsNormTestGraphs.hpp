// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/rmsnorm_attributes_generated.h>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>

#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

/// The third engine, split from Pointwise and ConvFwd by graph node type. One pack, so
/// `operationMatcher` is empty -- `RMSNormAttributes` is its own union arm, so admitting
/// the node type IS the operation test and the graph matcher does it in one pass.
///
/// The three operand tokens are x/scale/y; epsilon, rows and columns are bound too but
/// the shared harness only names three, and those are the three that carry pointers.
inline constexpr PackSymbols FLYDSL_RMSNORM{"hipkernel:flydsl_rmsnorm",
                                            "hipkernel.flydsl_rmsnorm.graph_match",
                                            "",
                                            "hipkernel.flydsl_rmsnorm.kernel_match",
                                            "hipkernel.flydsl_rmsnorm.score",
                                            "hipkernel.flydsl_rmsnorm.dispatch",
                                            "flydsl_rmsnorm.x.uid",
                                            "flydsl_rmsnorm.scale.uid",
                                            "flydsl_rmsnorm.y.uid"};

/// The two tokens the matcher binds that are neither uids nor named by PackSymbols.
constexpr const char* FLYDSL_ROWS_TOKEN = "flydsl_rmsnorm.rows";
constexpr const char* FLYDSL_COLUMNS_TOKEN = "flydsl_rmsnorm.columns";
constexpr const char* FLYDSL_EPSILON_TOKEN = "flydsl_rmsnorm.epsilon.uid";
constexpr const char* FLYDSL_INV_RMS_TOKEN = "flydsl_rmsnorm.inv_rms.uid";

/// The kernel-metadata fields the flydsl KMD declares. Distinct from the pointwise pack's
/// BLOCK_SIZE/DTYPE/OPERATION triple, so the shared makeKernel() cannot serve this pack.
constexpr const char* FLYDSL_DTYPE_FIELD = "dtype";
constexpr const char* FLYDSL_N_FIELD = "N";
constexpr const char* FLYDSL_BLOCK_THREADS_FIELD = "block_threads";
/// 1 for an object that reads gamma as f32 beside bf16/f16 x, else 0.
constexpr const char* FLYDSL_SCALE_F32_FIELD = "scale_f32";
/// 1 for an object that also writes inv_rms (the training forward), else 0.
constexpr const char* FLYDSL_STORE_RSTD_FIELD = "store_rstd";

/// `N: 0` in a UKD means "takes the width as a kernarg". Mirrored from the pack's own
/// GENERIC_N_SENTINEL rather than shared, so a change there has to be made twice and is
/// seen -- the value is a wire contract with the descriptors, not an implementation
/// detail either side may move alone.
constexpr int64_t FLYDSL_GENERIC_N = 0;

/// The epsilon the test graphs carry unless a case sets its own: PyTorch's and the
/// frontend's usual 1e-5. The kernels take epsilon as an argument, so it is a default
/// here, not a constraint.
constexpr float FLYDSL_TEST_EPSILON = 1e-5f;

/// Tensor uids buildFlydslRmsNormGraph() uses, in kernel argument order.
constexpr int64_t FLYDSL_X_UID = 1;
constexpr int64_t FLYDSL_SCALE_UID = 2;
constexpr int64_t FLYDSL_EPSILON_UID = 3;
constexpr int64_t FLYDSL_Y_UID = 4;
constexpr int64_t FLYDSL_BIAS_UID = 5;
constexpr int64_t FLYDSL_INV_RMS_UID = 6;

/// @p values[field] when it is present and holds a T, else nullptr.
///
/// Looked up rather than indexed: a kernel missing the field is a finding for the case
/// that checks the field, not an out_of_range from a helper three frames away.
///
/// Shared rather than file-local because the FlyDSL RMS-norm and SDPA-backward suites read
/// kernel metadata the same way; FlydslSdpaBwdTestGraphs.hpp includes this header for it.
template <typename T>
const T* tryGetMetadataField(const hipdnn_plugin_sdk::ingestor::MetadataValues& values,
                             const char* field)
{
    const auto it = values.find(std::string(field));
    return it == values.end() ? nullptr : std::get_if<T>(&it->second);
}

/// @brief Row-major packed strides for @p dims. The kernel takes one row stride and an
/// implied innermost stride of 1, so a graph whose strides are not these is refused
/// outright rather than approximated.
inline std::vector<int64_t> flydslPackedStrides(const std::vector<int64_t>& dims)
{
    std::vector<int64_t> strides(dims.size(), 1);
    for(size_t i = dims.size(); i-- > 1;)
    {
        strides[i - 1] = strides[i] * dims[i];
    }
    return strides;
}

/**
 * @brief Builds a single-node RMS-norm-forward graph, parameterized on everything this
 *        pack's graph matcher gates.
 *
 * Defaults to the shape the shipped instances serve: a packed row-major rank-2 x/y in a
 * supported dtype, a gamma vector exactly as wide as the normalised axis, and the baked
 * epsilon as a compile-time constant. Every other parameter exists for one refusal case.
 *
 * The stock hipdnn_test_sdk::utilities::createValidRMSNormGraph() cannot stand in: it
 * hard-codes epsilon at 1e-5 with no way to vary it, types x as FLOAT, and gives gamma
 * x's full rank-4 shape -- three of the conditions under test here.
 *
 * @param scaleDims Overrides gamma's shape away from the normalised axis, for the
 *        broadcast-gamma refusal.
 * @param scaleDataType Overrides gamma's dtype away from @p dataType, for the
 *        cross-operand dtype-mismatch refusal.
 * @param xStridesOverride Overrides x's strides away from packed row-major.
 * @param epsilon The baked epsilon. Ignored when @p runtimeEpsilon is true, in which case
 *        the tensor carries no value and the caller supplies one at execute.
 */
/// The fields buildFlydslRmsNormGraph()'s positional parameters do not reach: the node's
/// compute type, each tensor's declared alignment, virtual flag, ragged offset and
/// pass-by-value value, epsilon's shape, gamma's strides, y's dtype, shape and strides, a
/// second node, and the graph's override-shape flag. Each exists for a case that pins the
/// matcher's reading of it.
struct RmsNormGraphExtras
{
    /// The node's compute type; unset means x's dtype, as the defaults always wrote.
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> computeDataType;
    std::map<int64_t, int64_t> alignment;
    std::set<int64_t> virtualTensors;
    std::set<int64_t> raggedTensors;
    /// Tensors that carry a host value, so they are pass-by-value scalars rather than
    /// device operands.
    std::set<int64_t> passByValueTensors;
    /// y's dtype, shape and strides; unset means x's dtype and shape, packed.
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> yDataType;
    std::optional<std::vector<int64_t>> yDims;
    std::optional<std::vector<int64_t>> yStrides;
    /// A second RMS-norm node after the first, over the same tensors.
    bool secondNode = false;
    std::vector<int64_t> epsilonDims;
    /// A baked epsilon carried as a DOUBLE tensor with this value, in place of the f32 one;
    /// the only way to express an epsilon no f32 can hold.
    std::optional<double> epsilonF64;
    /// Gamma's strides; unset means packed for its shape.
    std::optional<std::vector<int64_t>> scaleStrides;
    bool overrideShapeEnabled = false;
    /// inv_rms's shape, strides and dtype; unset means the frontend's: x's extent on every
    /// row axis and 1 on every normalised one, packed, FLOAT.
    std::optional<std::vector<int64_t>> invRmsDims;
    std::optional<std::vector<int64_t>> invRmsStrides;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> invRmsDataType;
};

inline flatbuffers::FlatBufferBuilder buildFlydslRmsNormGraph(
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
    const std::vector<int64_t>& xDims = {8, 4096},
    float epsilon = FLYDSL_TEST_EPSILON,
    bool runtimeEpsilon = false,
    const std::optional<std::vector<int64_t>>& scaleDims = std::nullopt,
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> scaleDataType = std::nullopt,
    const std::optional<std::vector<int64_t>>& xStridesOverride = std::nullopt,
    bool withBias = false,
    bool withInvRms = false,
    hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase forwardPhase
    = hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase::NOT_SET,
    const RmsNormGraphExtras& extras = {})
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    // Every tensor through here, so the extras reach each by uid.
    const auto tensor
        = [&extras](flatbuffers::FlatBufferBuilder& fbb,
                    int64_t uid,
                    const char* name,
                    data_objects::DataType type,
                    const std::vector<int64_t>* strides,
                    const std::vector<int64_t>* dims,
                    data_objects::TensorValue valueType = data_objects::TensorValue::NONE,
                    flatbuffers::Offset<void> value = 0,
                    bool runtime = false) {
              const auto declared = extras.alignment.find(uid);
              if(valueType == data_objects::TensorValue::NONE && !runtime
                 && extras.passByValueTensors.count(uid) != 0)
              {
                  const data_objects::Float32Value hostValue(1.0F);
                  valueType = data_objects::TensorValue::Float32Value;
                  value = fbb.CreateStruct(hostValue).Union();
              }
              return data_objects::CreateTensorAttributesDirect(
                  fbb,
                  uid,
                  name,
                  type,
                  strides,
                  dims,
                  extras.virtualTensors.count(uid) != 0,
                  valueType,
                  value,
                  runtime,
                  extras.raggedTensors.count(uid) != 0 ? flatbuffers::Optional<int64_t>(99)
                                                       : flatbuffers::nullopt,
                  declared == extras.alignment.end() ? 16 : declared->second);
          };

    // Gamma defaults to the innermost extent of x, whatever rank x has: the normalised
    // axes are the trailing run where gamma matches x, so that one axis is the normalised
    // width unless a case gives gamma more.
    const auto resolvedScaleDims
        = scaleDims.has_value() ? *scaleDims : std::vector<int64_t>{xDims.back()};
    const auto resolvedScaleDataType = scaleDataType.value_or(dataType);

    const auto xStrides = xStridesOverride.value_or(flydslPackedStrides(xDims));
    const auto yDims = extras.yDims.value_or(xDims);
    const auto yStrides = extras.yStrides.value_or(flydslPackedStrides(yDims));
    const auto scaleStrides = extras.scaleStrides.value_or(flydslPackedStrides(resolvedScaleDims));

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    tensors.push_back(tensor(builder, FLYDSL_X_UID, "x", dataType, &xStrides, &xDims));
    tensors.push_back(tensor(builder,
                             FLYDSL_SCALE_UID,
                             "scale",
                             resolvedScaleDataType,
                             &scaleStrides,
                             &resolvedScaleDims));
    tensors.push_back(
        tensor(builder, FLYDSL_Y_UID, "y", extras.yDataType.value_or(dataType), &yStrides, &yDims));

    // Epsilon is pass-by-value either way: baked carries a Float32Value, runtime carries
    // the is_runtime_pass_by_value flag and no value at all. Both make
    // isPassByValueTensor() true, which is what keeps it out of isDeviceOperand().
    const std::vector<int64_t> scalarDims
        = extras.epsilonDims.empty() ? std::vector<int64_t>{1} : extras.epsilonDims;
    if(extras.epsilonF64.has_value() && !runtimeEpsilon)
    {
        const data_objects::Float64Value epsilonValue(*extras.epsilonF64);
        tensors.push_back(tensor(builder,
                                 FLYDSL_EPSILON_UID,
                                 "epsilon",
                                 data_objects::DataType::DOUBLE,
                                 &scalarDims,
                                 &scalarDims,
                                 data_objects::TensorValue::Float64Value,
                                 builder.CreateStruct(epsilonValue).Union()));
    }
    else
    {
        const data_objects::Float32Value epsilonValue(epsilon);
        tensors.push_back(tensor(builder,
                                 FLYDSL_EPSILON_UID,
                                 "epsilon",
                                 data_objects::DataType::FLOAT,
                                 &scalarDims,
                                 &scalarDims,
                                 runtimeEpsilon ? data_objects::TensorValue::NONE
                                                : data_objects::TensorValue::Float32Value,
                                 runtimeEpsilon ? flatbuffers::Offset<void>(0)
                                                : builder.CreateStruct(epsilonValue).Union(),
                                 runtimeEpsilon));
    }

    if(withBias)
    {
        tensors.push_back(data_objects::CreateTensorAttributesDirect(builder,
                                                                     FLYDSL_BIAS_UID,
                                                                     "bias",
                                                                     resolvedScaleDataType,
                                                                     &scaleStrides,
                                                                     &resolvedScaleDims));
    }
    if(withInvRms)
    {
        // One stat per row, shaped as the frontend shapes it (RMSNormNode): x's extent where
        // gamma, aligned at the innermost axis, is 1, and 1 where gamma spans the axis.
        std::vector<int64_t> defaultDims(xDims.size(), 1);
        const auto offset = xDims.size() - std::min(xDims.size(), resolvedScaleDims.size());
        for(size_t axis = 0; axis < xDims.size(); ++axis)
        {
            const int64_t scaleExtent = axis < offset ? 1 : resolvedScaleDims[axis - offset];
            defaultDims[axis] = scaleExtent == 1 ? xDims[axis] : 1;
        }
        const auto invRmsDims = extras.invRmsDims.value_or(defaultDims);
        const auto invRmsStrides = extras.invRmsStrides.value_or(flydslPackedStrides(invRmsDims));
        tensors.push_back(tensor(builder,
                                 FLYDSL_INV_RMS_UID,
                                 "inv_rms",
                                 extras.invRmsDataType.value_or(data_objects::DataType::FLOAT),
                                 &invRmsStrides,
                                 &invRmsDims));
    }

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    for(int node = 0; node < (extras.secondNode ? 2 : 1); ++node)
    {
        const auto attributes = data_objects::CreateRMSNormAttributes(
            builder,
            FLYDSL_X_UID,
            FLYDSL_SCALE_UID,
            FLYDSL_EPSILON_UID,
            FLYDSL_Y_UID,
            withBias ? flatbuffers::Optional<int64_t>(FLYDSL_BIAS_UID) : flatbuffers::nullopt,
            withInvRms ? flatbuffers::Optional<int64_t>(FLYDSL_INV_RMS_UID) : flatbuffers::nullopt,
            forwardPhase);
        nodes.push_back(
            data_objects::CreateNodeDirect(builder,
                                           "rmsnorm",
                                           extras.computeDataType.value_or(dataType),
                                           data_objects::NodeAttributes::RMSNormAttributes,
                                           attributes.Union()));
    }

    const auto name = builder.CreateString("flydsl_rmsnorm_test");
    const auto tensorsVector = builder.CreateVector(tensors);
    const auto nodesVector = builder.CreateVector(nodes);

    data_objects::GraphBuilder graphBuilder(builder);
    graphBuilder.add_name(name);
    graphBuilder.add_tensors(tensorsVector);
    graphBuilder.add_nodes(nodesVector);
    graphBuilder.add_is_override_shape_enabled(extras.overrideShapeEnabled);
    builder.Finish(graphBuilder.Finish());

    return builder;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
