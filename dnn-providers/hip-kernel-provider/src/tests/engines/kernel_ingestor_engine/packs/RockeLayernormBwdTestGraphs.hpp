// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <optional>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/layernorm_backward_attributes_generated.h>

#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/RockeLayernormTestGraphs.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

/// hipkernel:RockeLayernormBwd is one engine with two slots; each slot has its own kernel
/// matcher and dispatch symbol and shares the graph matcher. The harness's operand tokens name
/// dy / x / dx; the rest are read through the constants below.
inline constexpr PackSymbols ROCKE_LAYERNORM_BWD_DX{"hipkernel:RockeLayernormBwd",
                                                    "hipkernel.rocke_layernorm_bwd.graph_match",
                                                    "",
                                                    "hipkernel.rocke_layernorm_bwd.dx.kernel_match",
                                                    "",
                                                    "hipkernel.rocke_layernorm_bwd.dx.dispatch",
                                                    "rocke_layernorm_bwd.dy.uid",
                                                    "rocke_layernorm_bwd.x.uid",
                                                    "rocke_layernorm_bwd.dx.uid"};

inline constexpr PackSymbols ROCKE_LAYERNORM_BWD_DWDB{
    "hipkernel:RockeLayernormBwd",
    "hipkernel.rocke_layernorm_bwd.graph_match",
    "",
    "hipkernel.rocke_layernorm_bwd.dwdb.kernel_match",
    "",
    "hipkernel.rocke_layernorm_bwd.dwdb.dispatch",
    "rocke_layernorm_bwd.dy.uid",
    "rocke_layernorm_bwd.x.uid",
    "rocke_layernorm_bwd.dx.uid"};

constexpr const char* ROCKE_LN_BWD_SCALE_TOKEN = "rocke_layernorm_bwd.scale.uid";
constexpr const char* ROCKE_LN_BWD_MEAN_TOKEN = "rocke_layernorm_bwd.mean.uid";
constexpr const char* ROCKE_LN_BWD_INV_VARIANCE_TOKEN = "rocke_layernorm_bwd.inv_variance.uid";
constexpr const char* ROCKE_LN_BWD_DSCALE_TOKEN = "rocke_layernorm_bwd.dscale.uid";
constexpr const char* ROCKE_LN_BWD_DBIAS_TOKEN = "rocke_layernorm_bwd.dbias.uid";
constexpr const char* ROCKE_LN_BWD_ROWS_TOKEN = "rocke_layernorm_bwd.rows";
constexpr const char* ROCKE_LN_BWD_COLUMNS_TOKEN = "rocke_layernorm_bwd.columns";

/// The `unroll` knob of the dwdb slot's KMD (rocke_layernorm_bwd/dwdb.kmd.json).
constexpr const char* ROCKE_LN_UNROLL_FIELD = "unroll";

/// Tensor uids buildRockeLayernormBwdGraph() uses.
constexpr int64_t ROCKE_LN_BWD_DY_UID = 1;
constexpr int64_t ROCKE_LN_BWD_X_UID = 2;
constexpr int64_t ROCKE_LN_BWD_SCALE_UID = 3;
constexpr int64_t ROCKE_LN_BWD_MEAN_UID = 4;
constexpr int64_t ROCKE_LN_BWD_INV_VARIANCE_UID = 5;
constexpr int64_t ROCKE_LN_BWD_DX_UID = 6;
constexpr int64_t ROCKE_LN_BWD_DSCALE_UID = 7;
constexpr int64_t ROCKE_LN_BWD_DBIAS_UID = 8;
constexpr int64_t ROCKE_LN_BWD_EPSILON_UID = 9;

/// Every field the graph matcher reads that buildRockeLayernormBwdGraph()'s positional
/// parameters do not reach, to build a graph the matcher must reject.
struct LayernormBwdGraphExtras
{
    /// The saved statistics: present by default (the engine needs both).
    bool withMean = true;
    bool withInvVariance = true;
    /// Overrides for the statistics (default: f32, x's row extents then 1s, packed).
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> statsDataType;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> invVarianceDataType;
    std::optional<std::vector<int64_t>> meanDims;
    std::optional<std::vector<int64_t>> meanStrides;
    std::optional<std::vector<int64_t>> invVarianceDims;
    bool virtualMean = false;

    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> computeDataType;
    std::optional<std::vector<int64_t>> xStrides;
    std::optional<std::vector<int64_t>> dyStrides;
    std::optional<std::vector<int64_t>> dxStrides;
    std::optional<std::vector<int64_t>> dxDims;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> dyDataType;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> dxDataType;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> scaleDataType;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> dscaleDataType;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> dbiasDataType;
    std::optional<std::vector<int64_t>> scaleDims;
    std::optional<std::vector<int64_t>> dscaleDims;
    std::optional<std::vector<int64_t>> dbiasDims;
    int64_t alignment = 16;
    bool virtualDy = false;
    bool overrideShapeEnabled = false;
    bool secondNode = false;
    /// A baked epsilon tensor, which the engine ignores.
    bool withEpsilon = false;
};

/**
 * @brief Builds a single-node LayerNorm-backward graph, parameterized on everything
 *        RockeLayernormBwdNative.cpp's graph matcher gates.
 *
 * Defaults to the shape the shipped instances serve: packed row-major rank-2 dy/x/dx in a
 * supported dtype, scale/dscale/dbias exactly as wide as the normalized axis, and both f32
 * statistics, one per row.
 */
inline flatbuffers::FlatBufferBuilder
    buildRockeLayernormBwdGraph(hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                                = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
                                const std::vector<int64_t>& xDims = {8, 4096},
                                int64_t normalizedDimCount = 1,
                                const LayernormBwdGraphExtras& extras = {})
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

    const auto rank = xDims.size();
    const std::vector<int64_t> affineDims(xDims.begin() + static_cast<long>(rank)
                                              - static_cast<long>(normalizedDimCount),
                                          xDims.end());
    std::vector<int64_t> statsDims(xDims.begin(),
                                   xDims.begin() + static_cast<long>(rank)
                                       - static_cast<long>(normalizedDimCount));
    statsDims.insert(statsDims.end(), static_cast<size_t>(normalizedDimCount), 1);

    const auto resolvedDxDims = extras.dxDims.value_or(xDims);
    const auto scaleDims = extras.scaleDims.value_or(affineDims);
    const auto dscaleDims = extras.dscaleDims.value_or(affineDims);
    const auto dbiasDims = extras.dbiasDims.value_or(affineDims);
    const auto resolvedMeanDims = extras.meanDims.value_or(statsDims);
    const auto resolvedInvVarianceDims = extras.invVarianceDims.value_or(statsDims);
    const auto statsType = extras.statsDataType.value_or(data_objects::DataType::FLOAT);

    flatbuffers::FlatBufferBuilder builder;

    const auto makeTensor = [&builder](int64_t uid,
                                       const char* name,
                                       data_objects::DataType type,
                                       const std::vector<int64_t>& strides,
                                       const std::vector<int64_t>& dims,
                                       bool isVirtual,
                                       int64_t alignment) {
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
    const auto& a = extras.alignment;

    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    tensors.push_back(makeTensor(ROCKE_LN_BWD_DY_UID,
                                 "dy",
                                 extras.dyDataType.value_or(dataType),
                                 extras.dyStrides.value_or(rockeLayernormPackedStrides(xDims)),
                                 xDims,
                                 extras.virtualDy,
                                 a));
    tensors.push_back(makeTensor(ROCKE_LN_BWD_X_UID,
                                 "x",
                                 dataType,
                                 extras.xStrides.value_or(rockeLayernormPackedStrides(xDims)),
                                 xDims,
                                 false,
                                 a));
    tensors.push_back(makeTensor(ROCKE_LN_BWD_SCALE_UID,
                                 "scale",
                                 extras.scaleDataType.value_or(dataType),
                                 rockeLayernormPackedStrides(scaleDims),
                                 scaleDims,
                                 false,
                                 a));
    tensors.push_back(
        makeTensor(ROCKE_LN_BWD_DX_UID,
                   "dx",
                   extras.dxDataType.value_or(dataType),
                   extras.dxStrides.value_or(rockeLayernormPackedStrides(resolvedDxDims)),
                   resolvedDxDims,
                   false,
                   a));
    tensors.push_back(makeTensor(ROCKE_LN_BWD_DSCALE_UID,
                                 "dscale",
                                 extras.dscaleDataType.value_or(dataType),
                                 rockeLayernormPackedStrides(dscaleDims),
                                 dscaleDims,
                                 false,
                                 a));
    tensors.push_back(makeTensor(ROCKE_LN_BWD_DBIAS_UID,
                                 "dbias",
                                 extras.dbiasDataType.value_or(dataType),
                                 rockeLayernormPackedStrides(dbiasDims),
                                 dbiasDims,
                                 false,
                                 a));
    if(extras.withMean)
    {
        tensors.push_back(
            makeTensor(ROCKE_LN_BWD_MEAN_UID,
                       "mean",
                       statsType,
                       extras.meanStrides.value_or(rockeLayernormPackedStrides(resolvedMeanDims)),
                       resolvedMeanDims,
                       extras.virtualMean,
                       16));
    }
    if(extras.withInvVariance)
    {
        tensors.push_back(makeTensor(ROCKE_LN_BWD_INV_VARIANCE_UID,
                                     "inv_variance",
                                     extras.invVarianceDataType.value_or(statsType),
                                     rockeLayernormPackedStrides(resolvedInvVarianceDims),
                                     resolvedInvVarianceDims,
                                     false,
                                     16));
    }
    if(extras.withEpsilon)
    {
        const std::vector<int64_t> scalarDims{1};
        const data_objects::Float32Value epsilonValue(ROCKE_LN_TEST_EPSILON);
        tensors.push_back(
            data_objects::CreateTensorAttributesDirect(builder,
                                                       ROCKE_LN_BWD_EPSILON_UID,
                                                       "epsilon",
                                                       data_objects::DataType::FLOAT,
                                                       &scalarDims,
                                                       &scalarDims,
                                                       false,
                                                       data_objects::TensorValue::Float32Value,
                                                       builder.CreateStruct(epsilonValue).Union(),
                                                       false,
                                                       flatbuffers::nullopt,
                                                       16));
    }

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    for(int node = 0; node < (extras.secondNode ? 2 : 1); ++node)
    {
        data_objects::LayernormBackwardAttributesBuilder attributes(builder);
        attributes.add_dy_tensor_uid(ROCKE_LN_BWD_DY_UID);
        attributes.add_x_tensor_uid(ROCKE_LN_BWD_X_UID);
        attributes.add_scale_tensor_uid(ROCKE_LN_BWD_SCALE_UID);
        if(extras.withMean)
        {
            attributes.add_mean_tensor_uid(ROCKE_LN_BWD_MEAN_UID);
        }
        if(extras.withInvVariance)
        {
            attributes.add_inv_variance_tensor_uid(ROCKE_LN_BWD_INV_VARIANCE_UID);
        }
        if(extras.withEpsilon)
        {
            attributes.add_epsilon_tensor_uid(ROCKE_LN_BWD_EPSILON_UID);
        }
        attributes.add_dx_tensor_uid(ROCKE_LN_BWD_DX_UID);
        attributes.add_dscale_tensor_uid(ROCKE_LN_BWD_DSCALE_UID);
        attributes.add_dbias_tensor_uid(ROCKE_LN_BWD_DBIAS_UID);
        attributes.add_normalized_dim_count(normalizedDimCount);
        const auto node_attributes = attributes.Finish();
        nodes.push_back(data_objects::CreateNodeDirect(
            builder,
            "layernorm_bwd",
            extras.computeDataType.value_or(data_objects::DataType::FLOAT),
            data_objects::NodeAttributes::LayernormBackwardAttributes,
            node_attributes.Union()));
    }

    auto name = builder.CreateString("rocke_layernorm_bwd_test");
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

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
