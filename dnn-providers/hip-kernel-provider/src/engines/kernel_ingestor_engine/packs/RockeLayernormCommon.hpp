// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

/**
 * @file RockeLayernormCommon.hpp
 * @brief What the rocke LayerNorm forward packs share: the (rows, columns) split driven by
 *        `normalized_dim_count` (LayerNorm states it explicitly, unlike RMS-norm which infers
 *        it from gamma's shape), the packed-layout rules, and the dtype vocabulary. Modeled on
 *        `FlydslRmsNormCommon.hpp`; kept separate because the kernel ABI, the split rule, and
 *        the extra bias operand differ enough that sharing one header would blur both.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::rocke_layernorm
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_plugin_sdk::ingestor::MatchContext;

inline const data_objects::TensorAttributes* findTensor(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    auto it = tensors.find(uid);
    return it == tensors.end() ? nullptr : it->second;
}

inline const data_objects::TensorAttributes& requireTensor(const MatchContext& context, int64_t uid)
{
    const auto* tensor = findTensor(context, uid);
    if(tensor == nullptr)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "matched rocke layernorm graph has no tensor for uid " + std::to_string(uid));
    }
    return *tensor;
}

/// Runs on an unvalidated graph, so must be total.
inline bool hasUsableShape(const data_objects::TensorAttributes& tensor, uint32_t minimumRank)
{
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    return dims != nullptr && strides != nullptr && strides->size() == dims->size()
           && dims->size() >= minimumRank;
}

/// Dense row-major: innermost stride 1 and every outer stride the product of the extents
/// inside it. An axis of extent 1 is never stepped along, so its stride is not checked.
inline bool isPackedRowMajor(const data_objects::TensorAttributes& tensor)
{
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    int64_t expected = 1;
    for(auto axis = static_cast<int64_t>(dims->size()) - 1; axis >= 0; --axis)
    {
        const auto index = static_cast<flatbuffers::uoffset_t>(axis);
        const int64_t extent = dims->Get(index);
        if((extent != 1 && strides->Get(index) != expected) || extent <= 0
           || expected > std::numeric_limits<int64_t>::max() / extent)
        {
            return false;
        }
        expected *= extent;
    }
    return true;
}

inline bool sameShape(const data_objects::TensorAttributes& lhs,
                      const data_objects::TensorAttributes& rhs)
{
    const auto* lhsDims = lhs.dims();
    const auto* rhsDims = rhs.dims();
    if(lhsDims->size() != rhsDims->size())
    {
        return false;
    }
    for(flatbuffers::uoffset_t axis = 0; axis < lhsDims->size(); ++axis)
    {
        if(lhsDims->Get(axis) != rhsDims->Get(axis))
        {
            return false;
        }
    }
    return true;
}

inline bool isDeviceOperand(const data_objects::TensorAttributes& tensor)
{
    return !tensor.virtual_() && !hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&tensor)
           && !tensor.ragged_offset_tensor_uid().has_value();
}

inline bool declaresVectorAlignment(const data_objects::TensorAttributes& tensor)
{
    constexpr int64_t VECTOR_BYTES = 16;
    return tensor.alignment() >= VECTOR_BYTES && tensor.alignment() % VECTOR_BYTES == 0;
}

inline bool isSupportedDataType(data_objects::DataType dataType)
{
    return dataType == data_objects::DataType::BFLOAT16 || dataType == data_objects::DataType::HALF;
}

inline int64_t elementBytes(data_objects::DataType /*dataType*/)
{
    // Both supported dtypes (f16, bf16) are 2 bytes; a future fp32 lane (plan §1.3, option B)
    // would make this a real switch.
    return 2;
}

/// The kernel metadata spelling of a graph dtype: the descriptors say `bf16`/`f16`, the
/// flatbuffer enum says `BFLOAT16`/`HALF`.
inline std::optional<std::string> kernelDataTypeName(data_objects::DataType dataType)
{
    switch(dataType)
    {
    case data_objects::DataType::BFLOAT16:
        return std::string("bf16");
    case data_objects::DataType::HALF:
        return std::string("f16");
    default:
        return std::nullopt;
    }
}

/// The largest operand the kernel addresses: M and N reach it as int32 kernel arguments.
constexpr int64_t MAX_OPERAND_BYTES = 2147483647LL;

inline int64_t extentProduct(const flatbuffers::Vector<int64_t>& dims,
                             flatbuffers::uoffset_t begin,
                             flatbuffers::uoffset_t end)
{
    int64_t product = 1;
    for(auto axis = begin; axis < end; ++axis)
    {
        const int64_t extent = dims.Get(axis);
        if(extent <= 0 || product > MAX_OPERAND_BYTES / extent)
        {
            return -1;
        }
        product *= extent;
    }
    return product;
}

/// x as the rocke kernel sees it: `rows` independent rows of `columns` normalized elements.
struct RowSplit
{
    int64_t rows = 0;
    int64_t columns = 0;
    /// The first normalized axis: axes before it are rows, it and those after are columns.
    flatbuffers::uoffset_t start = 0;
};

/// The split `LayernormAttributes::normalized_dim_count` states explicitly: the trailing
/// `normalizedDimCount` axes of x are the normalized block (rocke's packed layernorm2d
/// requires them contiguous at the end of memory, which isPackedRowMajor(x) already
/// enforces), everything before them is rows. Unlike RMS-norm's `normalisedSplit`, this
/// does not infer the split point from gamma's shape -- LayerNorm's graph states it, so
/// gamma/beta are instead checked against it (affineMatchesSplit).
inline std::optional<RowSplit> explicitNormalizedSplit(const data_objects::TensorAttributes& x,
                                                       int64_t normalizedDimCount)
{
    const auto& xDims = *x.dims();
    const auto rank = static_cast<int64_t>(xDims.size());
    if(normalizedDimCount <= 0 || normalizedDimCount >= rank)
    {
        return std::nullopt;
    }
    const auto start = static_cast<flatbuffers::uoffset_t>(rank - normalizedDimCount);
    const RowSplit split{extentProduct(xDims, 0, start),
                         extentProduct(xDims, start, static_cast<flatbuffers::uoffset_t>(rank)),
                         start};
    if(split.rows <= 0 || split.columns <= 0)
    {
        return std::nullopt;
    }
    return split;
}

/// Whether @p affine (gamma or beta) covers exactly the normalized axes of @p split: 1 on
/// every row axis, x's own extent on every normalized axis -- the shape the frontend gives
/// scale/bias (cuDNN's `gamma {1,...,1,D0,...,Dk}` beside `x {B,...,D0,...,Dk}`). A lower-
/// rank affine tensor is aligned at the innermost axis, its missing leading axes read as 1.
inline bool affineMatchesSplit(const data_objects::TensorAttributes& x,
                               const data_objects::TensorAttributes& affine,
                               const RowSplit& split)
{
    const auto& xDims = *x.dims();
    const auto& affineDims = *affine.dims();
    const auto rank = xDims.size();
    if(affineDims.size() > rank)
    {
        return false;
    }
    const auto offset = rank - affineDims.size();
    const auto affineExtent = [&](flatbuffers::uoffset_t axis) -> int64_t {
        return axis < offset ? 1 : affineDims.Get(axis - offset);
    };
    for(flatbuffers::uoffset_t axis = 0; axis < rank; ++axis)
    {
        const int64_t expected = axis < split.start ? 1 : xDims.Get(axis);
        if(affineExtent(axis) != expected)
        {
            return false;
        }
    }
    return isPackedRowMajor(affine);
}

/// Whether @p stats (the saved mean or inverse variance) is one value per row of @p split: x's
/// own extent on every row axis, 1 on every normalized axis -- the shape the frontend gives
/// them (`{B,...,1,...,1}` beside `x {B,...,D0,...,Dk}`), packed so that element r is row r's.
inline bool statsMatchSplit(const data_objects::TensorAttributes& x,
                            const data_objects::TensorAttributes& stats,
                            const RowSplit& split)
{
    const auto& xDims = *x.dims();
    const auto& statsDims = *stats.dims();
    if(statsDims.size() != xDims.size())
    {
        return false;
    }
    for(flatbuffers::uoffset_t axis = 0; axis < xDims.size(); ++axis)
    {
        const int64_t expected = axis < split.start ? xDims.Get(axis) : 1;
        if(statsDims.Get(axis) != expected)
        {
            return false;
        }
    }
    return isPackedRowMajor(stats);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::rocke_layernorm

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
