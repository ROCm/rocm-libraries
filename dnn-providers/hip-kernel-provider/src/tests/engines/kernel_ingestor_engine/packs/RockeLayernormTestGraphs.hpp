// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/layernorm_attributes_generated.h>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>

#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

/// RockeLayernormFwdInference is a single-pack engine whose graph matcher admits the node
/// type itself (like FlyDSL's RMS-norm pack), so `operationMatcher` is empty. The operand
/// tokens the shared harness names are x/scale/y; bias, epsilon, rows and columns are bound
/// too but read through their own token constants below, the same pattern FlyDSL RMS-norm
/// uses for its extra bindings.
inline constexpr PackSymbols ROCKE_LAYERNORM_FWD_INFERENCE{
    "hipkernel:RockeLayernormFwdInference",
    "hipkernel.rocke_layernorm_fwd_inference.graph_match",
    "",
    "hipkernel.rocke_layernorm_fwd_inference.kernel_match",
    "hipkernel.rocke_layernorm_fwd_inference.score",
    "hipkernel.rocke_layernorm_fwd_inference.dispatch",
    "rocke_layernorm_fwd_inference.x.uid",
    "rocke_layernorm_fwd_inference.scale.uid",
    "rocke_layernorm_fwd_inference.y.uid"};

/// hipkernel:RockeLayernormFwdTraining, the training-phase twin: same single-pack shape, plus
/// the two saved statistics it binds (ROCKE_LN_TRAINING_*_TOKEN).
inline constexpr PackSymbols ROCKE_LAYERNORM_FWD_TRAINING{
    "hipkernel:RockeLayernormFwdTraining",
    "hipkernel.rocke_layernorm_fwd_training.graph_match",
    "",
    "hipkernel.rocke_layernorm_fwd_training.kernel_match",
    "hipkernel.rocke_layernorm_fwd_training.score",
    "hipkernel.rocke_layernorm_fwd_training.dispatch",
    "rocke_layernorm_fwd_training.x.uid",
    "rocke_layernorm_fwd_training.scale.uid",
    "rocke_layernorm_fwd_training.y.uid"};

constexpr const char* ROCKE_LN_TRAINING_MEAN_TOKEN = "rocke_layernorm_fwd_training.mean.uid";
constexpr const char* ROCKE_LN_TRAINING_INV_VARIANCE_TOKEN
    = "rocke_layernorm_fwd_training.inv_variance.uid";
constexpr const char* ROCKE_LN_TRAINING_ROWS_TOKEN = "rocke_layernorm_fwd_training.rows";
constexpr const char* ROCKE_LN_TRAINING_COLUMNS_TOKEN = "rocke_layernorm_fwd_training.columns";

constexpr const char* ROCKE_LN_BIAS_TOKEN = "rocke_layernorm_fwd_inference.bias.uid";
constexpr const char* ROCKE_LN_EPSILON_TOKEN = "rocke_layernorm_fwd_inference.epsilon.uid";
constexpr const char* ROCKE_LN_ROWS_TOKEN = "rocke_layernorm_fwd_inference.rows";
constexpr const char* ROCKE_LN_COLUMNS_TOKEN = "rocke_layernorm_fwd_inference.columns";

/// The kernel-metadata fields both packs' KMDs declare (rocke_layernorm_fwd_{inference,training}.kmd.json).
constexpr const char* ROCKE_LN_DTYPE_FIELD = "dtype";
constexpr const char* ROCKE_LN_BLOCK_THREADS_FIELD = "block_threads";
/// Training KMD only: 1 for a kernel that saves f32 statistics, 0 for one saving x's dtype.
constexpr const char* ROCKE_LN_STATS_F32_FIELD = "stats_f32";
constexpr const char* ROCKE_LN_VEC_FIELD = "vec";
constexpr const char* ROCKE_LN_FAST_REDUCE_FIELD = "fast_reduce";
constexpr const char* ROCKE_LN_CHEAP_REDUCE_FIELD = "cheap_reduce";

/// @p values[field] when it is present and holds a T, else nullptr. Mirrors
/// FlydslRmsNormTestGraphs.hpp's helper of the same name; duplicated rather than shared
/// because that header's copy lives behind no engine-agnostic seam, and this file must
/// not depend on a FlyDSL-specific one.
template <typename T>
const T* tryGetMetadataField(const hipdnn_plugin_sdk::ingestor::MetadataValues& values,
                             const char* field)
{
    const auto it = values.find(std::string(field));
    return it == values.end() ? nullptr : std::get_if<T>(&it->second);
}

/// The epsilon the test graphs carry unless a case sets its own.
constexpr float ROCKE_LN_TEST_EPSILON = 1e-5f;

/// Tensor uids buildRockeLayernormGraph() uses, in the kernel's argument order
/// (X, Gamma, Beta, Y), plus epsilon, mean and inv_variance.
constexpr int64_t ROCKE_LN_X_UID = 1;
constexpr int64_t ROCKE_LN_SCALE_UID = 2;
constexpr int64_t ROCKE_LN_BIAS_UID = 3;
constexpr int64_t ROCKE_LN_EPSILON_UID = 4;
constexpr int64_t ROCKE_LN_Y_UID = 5;
constexpr int64_t ROCKE_LN_MEAN_UID = 6;
constexpr int64_t ROCKE_LN_INV_VARIANCE_UID = 7;

/// Row-major packed strides for @p dims, the one layout this pack's dynamic kernel serves.
inline std::vector<int64_t> rockeLayernormPackedStrides(const std::vector<int64_t>& dims)
{
    std::vector<int64_t> strides(dims.size(), 1);
    for(size_t i = dims.size(); i-- > 1;)
    {
        strides[i - 1] = strides[i] * dims[i];
    }
    return strides;
}

/// Every field this pack's graph_match reads that buildRockeLayernormGraph()'s positional
/// parameters do not reach: statistics outputs (which this engine must decline), strides
/// overrides, alignment, device/virtual/pass-by-value flags, and the node/graph-scoped
/// toggles used to build a graph the matcher must reject.
struct LayernormGraphExtras
{
    /// Present means the graph saves that statistic. The inference engine must decline a
    /// graph that sets either one, independent of forward_phase; the training engine needs
    /// both.
    bool withMean = false;
    bool withInvVariance = false;
    /// Overrides for the saved statistics' tensors (default: f32, x's row extents then 1s,
    /// packed).
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> statsDataType;
    /// The inverse variance's own dtype, when it should differ from the mean's.
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> invVarianceDataType;
    std::optional<std::vector<int64_t>> meanDims;
    std::optional<std::vector<int64_t>> meanStrides;
    std::optional<std::vector<int64_t>> invVarianceDims;
    bool virtualMean = false;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> computeDataType;
    std::optional<std::vector<int64_t>> xStrides;
    std::optional<std::vector<int64_t>> yStrides;
    std::optional<std::vector<int64_t>> scaleDims;
    std::optional<std::vector<int64_t>> scaleStrides;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> scaleDataType;
    std::optional<std::vector<int64_t>> biasDims;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> biasDataType;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> yDataType;
    std::optional<std::vector<int64_t>> yDims;
    int64_t alignment = 16;
    bool virtualX = false;
    bool overrideShapeEnabled = false;
    bool secondNode = false;
    /// A runtime (host-supplied) epsilon in place of the baked constant.
    bool runtimeEpsilon = false;
};

/**
 * @brief Builds a single-node LayerNorm-forward graph, parameterized on everything
 *        RockeLayernormFwdInferenceNative.cpp's graph matcher gates.
 *
 * Defaults to the shape the shipped instances serve: a packed row-major rank-2 x/y in a
 * supported dtype, gamma/beta exactly as wide as the normalized axis, NOT_SET phase, no
 * saved statistics, and a baked epsilon.
 */
inline flatbuffers::FlatBufferBuilder
    buildRockeLayernormGraph(hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
                             const std::vector<int64_t>& xDims = {8, 4096},
                             int64_t normalizedDimCount = 1,
                             hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase forwardPhase
                             = hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase::NOT_SET,
                             float epsilon = ROCKE_LN_TEST_EPSILON,
                             const LayernormGraphExtras& extras = {})
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

    const auto rank = xDims.size();
    const auto resolvedScaleDims = extras.scaleDims.value_or(std::vector<int64_t>(
        xDims.begin() + static_cast<long>(rank) - static_cast<long>(normalizedDimCount),
        xDims.end()));
    const auto resolvedScaleDataType = extras.scaleDataType.value_or(dataType);
    const auto resolvedBiasDims = extras.biasDims.value_or(resolvedScaleDims);
    const auto resolvedBiasDataType = extras.biasDataType.value_or(dataType);

    const auto xStrides = extras.xStrides.value_or(rockeLayernormPackedStrides(xDims));
    const auto yDims = extras.yDims.value_or(xDims);
    const auto yStrides = extras.yStrides.value_or(rockeLayernormPackedStrides(yDims));
    const auto scaleStrides
        = extras.scaleStrides.value_or(rockeLayernormPackedStrides(resolvedScaleDims));
    const auto biasStrides = rockeLayernormPackedStrides(resolvedBiasDims);

    flatbuffers::FlatBufferBuilder builder;

    const auto makeTensor = [&builder](int64_t uid,
                                       const char* name,
                                       data_objects::DataType type,
                                       const std::vector<int64_t>& strides,
                                       const std::vector<int64_t>& dims,
                                       bool isVirtual = false,
                                       int64_t alignment = 16) {
        return data_objects::CreateTensorAttributesDirect(builder,
                                                          uid,
                                                          name,
                                                          type,
                                                          &strides,
                                                          &dims,
                                                          isVirtual,
                                                          data_objects::TensorValue::NONE,
                                                          0,
                                                          false,
                                                          flatbuffers::nullopt,
                                                          alignment);
    };

    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    tensors.push_back(makeTensor(
        ROCKE_LN_X_UID, "x", dataType, xStrides, xDims, extras.virtualX, extras.alignment));
    tensors.push_back(makeTensor(ROCKE_LN_SCALE_UID,
                                 "scale",
                                 resolvedScaleDataType,
                                 scaleStrides,
                                 resolvedScaleDims,
                                 false,
                                 extras.alignment));
    tensors.push_back(makeTensor(ROCKE_LN_BIAS_UID,
                                 "bias",
                                 resolvedBiasDataType,
                                 biasStrides,
                                 resolvedBiasDims,
                                 false,
                                 extras.alignment));

    const std::vector<int64_t> scalarDims{1};
    const data_objects::Float32Value epsilonValue(epsilon);
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder,
        ROCKE_LN_EPSILON_UID,
        "epsilon",
        data_objects::DataType::FLOAT,
        &scalarDims,
        &scalarDims,
        false,
        extras.runtimeEpsilon ? data_objects::TensorValue::NONE
                              : data_objects::TensorValue::Float32Value,
        extras.runtimeEpsilon ? flatbuffers::Offset<void>(0)
                              : builder.CreateStruct(epsilonValue).Union(),
        extras.runtimeEpsilon,
        flatbuffers::nullopt,
        16));

    tensors.push_back(makeTensor(ROCKE_LN_Y_UID,
                                 "y",
                                 extras.yDataType.value_or(dataType),
                                 yStrides,
                                 yDims,
                                 false,
                                 extras.alignment));

    if(extras.withMean)
    {
        std::vector<int64_t> defaultMeanDims(xDims.begin(),
                                             xDims.begin() + static_cast<long>(rank)
                                                 - static_cast<long>(normalizedDimCount));
        defaultMeanDims.insert(defaultMeanDims.end(), static_cast<size_t>(normalizedDimCount), 1);
        const auto meanDims = extras.meanDims.value_or(defaultMeanDims);
        tensors.push_back(
            makeTensor(ROCKE_LN_MEAN_UID,
                       "mean",
                       extras.statsDataType.value_or(data_objects::DataType::FLOAT),
                       extras.meanStrides.value_or(rockeLayernormPackedStrides(meanDims)),
                       meanDims,
                       extras.virtualMean));
    }
    if(extras.withInvVariance)
    {
        std::vector<int64_t> defaultInvVarDims(xDims.begin(),
                                               xDims.begin() + static_cast<long>(rank)
                                                   - static_cast<long>(normalizedDimCount));
        defaultInvVarDims.insert(
            defaultInvVarDims.end(), static_cast<size_t>(normalizedDimCount), 1);
        const auto invVarDims = extras.invVarianceDims.value_or(defaultInvVarDims);
        tensors.push_back(
            makeTensor(ROCKE_LN_INV_VARIANCE_UID,
                       "inv_variance",
                       extras.invVarianceDataType.value_or(
                           extras.statsDataType.value_or(data_objects::DataType::FLOAT)),
                       rockeLayernormPackedStrides(invVarDims),
                       invVarDims));
    }

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    for(int node = 0; node < (extras.secondNode ? 2 : 1); ++node)
    {
        auto attributes = data_objects::CreateLayernormAttributes(
            builder,
            ROCKE_LN_X_UID,
            ROCKE_LN_SCALE_UID,
            ROCKE_LN_BIAS_UID,
            ROCKE_LN_EPSILON_UID,
            ROCKE_LN_Y_UID,
            normalizedDimCount,
            extras.withMean ? flatbuffers::Optional<int64_t>(ROCKE_LN_MEAN_UID)
                            : flatbuffers::nullopt,
            extras.withInvVariance ? flatbuffers::Optional<int64_t>(ROCKE_LN_INV_VARIANCE_UID)
                                   : flatbuffers::nullopt,
            forwardPhase);
        nodes.push_back(data_objects::CreateNodeDirect(
            builder,
            "layernorm",
            extras.computeDataType.value_or(data_objects::DataType::FLOAT),
            data_objects::NodeAttributes::LayernormAttributes,
            attributes.Union()));
    }

    auto name = builder.CreateString("rocke_layernorm_fwd_test");
    auto tensorsVector = builder.CreateVector(tensors);
    auto nodesVector = builder.CreateVector(nodes);

    data_objects::GraphBuilder graphBuilder(builder);
    graphBuilder.add_name(name);
    graphBuilder.add_tensors(tensorsVector);
    graphBuilder.add_nodes(nodesVector);
    graphBuilder.add_is_override_shape_enabled(extras.overrideShapeEnabled);
    builder.Finish(graphBuilder.Finish());

    return builder;
}

/// The graph the training engine serves: TRAINING phase saving f32 mean and inverse variance
/// (one per row), over the same operands buildRockeLayernormGraph() builds.
inline flatbuffers::FlatBufferBuilder
    buildRockeLayernormTrainingGraph(hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                                     = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
                                     const std::vector<int64_t>& xDims = {8, 4096},
                                     int64_t normalizedDimCount = 1,
                                     float epsilon = ROCKE_LN_TEST_EPSILON,
                                     LayernormGraphExtras extras = {})
{
    extras.withMean = true;
    extras.withInvVariance = true;
    return buildRockeLayernormGraph(dataType,
                                    xDims,
                                    normalizedDimCount,
                                    hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase::TRAINING,
                                    epsilon,
                                    extras);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
