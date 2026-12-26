// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/ApplicabilityUtils.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/CumulativeSeqLenUtils.hpp>
#include <hipdnn_test_sdk/utilities/PhiloxDropoutMask.hpp>

/// Result of extracting diagonal band mask parameters from SDPA node attributes.
struct DiagonalBandParams
{
    int64_t leftBound;
    int64_t rightBound;
    bool topLeftAlignment;
};

/// Extracts diagonal band mask parameters from SDPA attributes (forward or backward).
/// A deprecated causal_mask / causal_mask_bottom_right flag is merged the way cuDNN's setters
/// compose: it sets right_bound=0 (and BOTTOM_RIGHT alignment for causal_mask_bottom_right), then
/// any left_bound, right_bound other than -1, and (for causal_mask) diagonal_alignment apply on
/// top. Setting both flags is rejected.
/// Works with both SdpaAttributes and SdpaBackwardAttributes FlatBuffers types
/// (they expose identical accessor signatures for mask fields).
template <typename SdpaAttributesType>
DiagonalBandParams extractDiagonalBandParams(const SdpaAttributesType& nodeAttributes,
                                             const char* planName)
{
    const int64_t leftBound
        = nodeAttributes.left_bound().has_value() ? nodeAttributes.left_bound().value() : -1;
    const int64_t rightBound
        = nodeAttributes.right_bound().has_value() ? nodeAttributes.right_bound().value() : -1;

    if(leftBound < -1 || rightBound < -1)
    {
        throw std::invalid_argument(
            std::string(planName) + ": left_bound and right_bound must be >= -1 (got left_bound="
            + std::to_string(leftBound) + ", right_bound=" + std::to_string(rightBound) + ")");
    }
    // left_bound counts the diagonal key. 0 is outside hipDNN's band domain in both directions
    // (cuDNN's backward rejects it too).
    if(leftBound == 0)
    {
        throw std::invalid_argument(std::string(planName)
                                    + ": left_bound must be positive or -1 (unbounded); 0 keeps "
                                      "no keys");
    }

    const bool isTopLeft = nodeAttributes.diagonal_alignment()
                           == hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::TOP_LEFT;
    const bool causalDeprecated = nodeAttributes.causal_mask();
    const bool bottomRightDeprecated = nodeAttributes.causal_mask_bottom_right();

    if(causalDeprecated && bottomRightDeprecated)
    {
        throw std::invalid_argument(std::string(planName)
                                    + ": cannot set both causal_mask and causal_mask_bottom_right. "
                                      "Use diagonal_alignment={TOP_LEFT|BOTTOM_RIGHT} with "
                                      "left_bound=-1, right_bound=0 instead.");
    }

    if(causalDeprecated || bottomRightDeprecated)
    {
        return {leftBound, rightBound >= 0 ? rightBound : 0, causalDeprecated && isTopLeft};
    }

    return {leftBound, rightBound, isTopLeft};
}

/// cuDNN ALiBi is supported only as cuDNN defines it: with top-left causal masking (right bound 0
/// once the deprecated flags are resolved, top-left alignment), SdpaSemanticsRegister SEM-021.
/// Works for forward and backward attributes; never throws.
template <typename SdpaAttributesType>
bool isSupportedSdpaAlibi(const SdpaAttributesType& nodeAttributes)
{
    if(!nodeAttributes.alibi_mask())
    {
        return true;
    }
    try
    {
        const auto band = extractDiagonalBandParams(nodeAttributes, "SDPA ALiBi");
        return band.rightBound == 0 && band.topLeftAlignment;
    }
    catch(const std::invalid_argument&)
    {
        return false;
    }
}

/// The raw pointer an options setter takes, or nullptr. (Calling get() inline inside the
/// templated options chains trips clang-tidy's readability-redundant-smartptr-get, a false
/// positive in dependent calls that clang-tidy 23 still reports.)
template <typename T>
T* rawPointer(const std::unique_ptr<T>& owner)
{
    return owner.get();
}

/// Whether the SDPA node's padding attributes are ones the references implement. Padding is
/// given by seq_len_q / seq_len_kv (INT32 [B, 1, 1, 1]) or, for forward nodes,
/// cu_seq_len_q / cu_seq_len_kv (INT32 [B + 1, 1, 1, 1] with stride 1).
/// - Each side (Q, KV) uses either seq_len_* or cu_seq_len_*, never both.
/// - When either side uses cu_seq_len_*: padding_mask must be true, and both sides must have a
///   length tensor (seq_len_* or cu_seq_len_*).
/// - When neither side uses cu_seq_len_*: both seq_len_q and seq_len_kv must be present together,
///   or neither (padding_mask without them is declined; tensors without padding_mask are accepted
///   per SEM-008).
/// Works for forward and backward attributes.
template <typename SdpaAttributesType, typename TensorMap>
bool isSupportedSdpaPadding(const SdpaAttributesType& nodeAttributes, const TensorMap& tensorMap)
{
    const auto seqLenQ = nodeAttributes.seq_len_q_tensor_uid();
    const auto seqLenKv = nodeAttributes.seq_len_kv_tensor_uid();
    const std::optional<int64_t> cuSeqLenQ = [&]() -> std::optional<int64_t> {
        if constexpr(std::is_same_v<SdpaAttributesType,
                                    hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes>)
        {
            return nodeAttributes.cu_seq_len_q_tensor_uid();
        }
        return std::nullopt;
    }();
    const std::optional<int64_t> cuSeqLenKv = [&]() -> std::optional<int64_t> {
        if constexpr(std::is_same_v<SdpaAttributesType,
                                    hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes>)
        {
            return nodeAttributes.cu_seq_len_kv_tensor_uid();
        }
        return std::nullopt;
    }();

    if((seqLenQ.has_value() && cuSeqLenQ.has_value())
       || (seqLenKv.has_value() && cuSeqLenKv.has_value()))
    {
        return false;
    }

    const bool hasAnyCu = cuSeqLenQ.has_value() || cuSeqLenKv.has_value();
    const bool hasQ = seqLenQ.has_value() || cuSeqLenQ.has_value();
    const bool hasKv = seqLenKv.has_value() || cuSeqLenKv.has_value();

    if(!hasQ && !hasKv)
    {
        return !nodeAttributes.padding_mask();
    }
    if(!hasQ || !hasKv)
    {
        return false;
    }
    if(hasAnyCu && !nodeAttributes.padding_mask())
    {
        return false;
    }

    const auto qIt = tensorMap.find(nodeAttributes.q_tensor_uid());
    if(qIt == tensorMap.end() || qIt->second->dims() == nullptr || qIt->second->dims()->size() == 0)
    {
        return false;
    }
    const auto batch = qIt->second->dims()->Get(0);
    for(const auto& optUid : {seqLenQ, seqLenKv})
    {
        if(!optUid.has_value())
        {
            continue;
        }
        const auto it = tensorMap.find(*optUid);
        if(it == tensorMap.end()
           || it->second->data_type() != hipdnn_flatbuffers_sdk::data_objects::DataType::INT32
           || it->second->dims() == nullptr || it->second->dims()->size() == 0
           || it->second->dims()->Get(0) != batch)
        {
            return false;
        }
        int64_t count = 1;
        for(const auto dim : *it->second->dims())
        {
            count *= dim;
        }
        if(count != batch)
        {
            return false;
        }
    }

    for(const auto& optUid : {cuSeqLenQ, cuSeqLenKv})
    {
        if(!optUid.has_value())
        {
            continue;
        }
        const auto it = tensorMap.find(*optUid);
        if(it == tensorMap.end())
        {
            return false;
        }
        if(!hipdnn_test_sdk::utilities::isCumulativeSeqLenTensor(it->second, batch))
        {
            return false;
        }
    }

    return true;
}

/// Logical key extent of a paged SDPA forward node, inferred as cuDNN does
/// (scaled_dot_product_flash_attention.h): max_seq_len_kv when set; else a non-paged K's (then
/// V's) sequence length; else the bias's last dim; else rng_dump's last dim; else the smaller
/// tableSize * blockSize of the two sides. Returns -1 when the node is
/// not a paging layout the references implement:
/// - paging needs padding (both seq_len tensors), as cuDNN requires;
/// - each page table is INT32 [B, 1, tableSize, 1] over a rank-4 [blocks, H, blockSize, D]
///   container;
/// - max_seq_len_kv must fit every page table, whose size must be exactly
///   ceil(max_seq_len_kv / blockSize) as in cuDNN;
/// - a non-paged K or V must already be dense [B, H, maxSeqKv, D];
/// - a bias's last dim must be maxSeqKv or 1.
/// Returns 0 for a non-paged node, which must not set max_seq_len_kv (cuDNN rejects it).
template <typename TensorMap>
int64_t sdpaPagedMaxSeqKv(const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& attrs,
                          const TensorMap& tensorMap)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto pageK = attrs.page_table_k_tensor_uid();
    const auto pageV = attrs.page_table_v_tensor_uid();
    if(!pageK.has_value() && !pageV.has_value())
    {
        return attrs.max_seq_len_kv().has_value() ? -1 : 0;
    }
    if(!attrs.seq_len_q_tensor_uid().has_value() || !attrs.seq_len_kv_tensor_uid().has_value())
    {
        return -1;
    }
    const auto dimsOf = [&tensorMap](int64_t uid) -> std::vector<int64_t> {
        const auto it = tensorMap.find(uid);
        if(it == tensorMap.end() || it->second->dims() == nullptr)
        {
            return {};
        }
        return {it->second->dims()->begin(), it->second->dims()->end()};
    };
    const auto qDims = dimsOf(attrs.q_tensor_uid());
    if(qDims.size() != 4)
    {
        return -1;
    }
    const auto batch = qDims[0];

    // Capacity (tableSize * blockSize) of one paged side, or -1 if its layout is unsupported.
    const auto pagedCapacity = [&](int64_t tableUid, int64_t containerUid) -> int64_t {
        const auto it = tensorMap.find(tableUid);
        const auto tableDims = dimsOf(tableUid);
        const auto containerDims = dimsOf(containerUid);
        if(it == tensorMap.end() || it->second->data_type() != DataType::INT32
           || tableDims.size() != 4 || tableDims[0] != batch || tableDims[1] != 1
           || tableDims[3] != 1 || containerDims.size() != 4)
        {
            return -1;
        }
        return tableDims[2] * containerDims[2];
    };
    int64_t capacityK = -1;
    int64_t capacityV = -1;
    if(pageK.has_value())
    {
        capacityK = pagedCapacity(pageK.value(), attrs.k_tensor_uid());
        if(capacityK < 0)
        {
            return -1;
        }
    }
    if(pageV.has_value())
    {
        capacityV = pagedCapacity(pageV.value(), attrs.v_tensor_uid());
        if(capacityV < 0)
        {
            return -1;
        }
    }

    const auto lastDimOf = [&dimsOf](std::optional<int64_t> uid) -> int64_t {
        const auto dims = uid.has_value() ? dimsOf(uid.value()) : std::vector<int64_t>{};
        return dims.size() == 4 ? dims[3] : -1;
    };
    int64_t maxSeqKv = -1;
    if(attrs.max_seq_len_kv().has_value())
    {
        maxSeqKv = static_cast<int64_t>(attrs.max_seq_len_kv().value());
    }
    else if(!pageK.has_value() || !pageV.has_value())
    {
        const auto dense = dimsOf(pageK.has_value() ? attrs.v_tensor_uid() : attrs.k_tensor_uid());
        maxSeqKv = dense.size() == 4 ? dense[2] : -1;
    }
    else if(attrs.attn_mask_tensor_uid().has_value())
    {
        maxSeqKv = lastDimOf(attrs.attn_mask_tensor_uid());
    }
    else if(attrs.rng_dump_tensor_uid().has_value())
    {
        maxSeqKv = lastDimOf(attrs.rng_dump_tensor_uid());
    }
    else
    {
        maxSeqKv = std::min(capacityK, capacityV);
    }
    if(maxSeqKv <= 0 || (pageK.has_value() && maxSeqKv > capacityK)
       || (pageV.has_value() && maxSeqKv > capacityV))
    {
        return -1;
    }
    for(const auto& [paged, uid] : {std::pair{pageK.has_value(), attrs.k_tensor_uid()},
                                    std::pair{pageV.has_value(), attrs.v_tensor_uid()}})
    {
        const auto dims = dimsOf(uid);
        if(!paged && (dims.size() != 4 || dims[0] != batch || dims[2] != maxSeqKv))
        {
            return -1;
        }
    }
    // cuDNN's paged cache load takes a table of exactly ceil(maxSeqKv / blockSize) entries per batch
    // (cudnn-frontend paged_cache_load.h); a wider one is declined.
    for(const auto& [table, container] :
        {std::pair{pageK, attrs.k_tensor_uid()}, std::pair{pageV, attrs.v_tensor_uid()}})
    {
        if(table.has_value())
        {
            const auto blockSize = dimsOf(container)[2];
            if(blockSize <= 0 || dimsOf(table.value())[2] != (maxSeqKv + blockSize - 1) / blockSize)
            {
                return -1;
            }
        }
    }
    if(attrs.attn_mask_tensor_uid().has_value())
    {
        const auto maskDims = dimsOf(attrs.attn_mask_tensor_uid().value());
        if(maskDims.empty() || (maskDims.back() != maxSeqKv && maskDims.back() != 1))
        {
            return -1;
        }
    }
    return maxSeqKv;
}

/// Whether an SDPA node's attention sink is one the references implement: absent, or a tensor
/// [1, H, 1, 1] with H the query head count (cuDNN's shape). The data type (FLOAT, or the Q dtype
/// as a hipDNN extension) is the rule's: reference_rules::isSdpaSinkType. Works for forward and
/// backward attributes.
template <typename SdpaAttributesType, typename TensorMap>
bool isSupportedSdpaSink(const SdpaAttributesType& attrs, const TensorMap& tensorMap)
{
    if(!attrs.sink_token_tensor_uid().has_value())
    {
        return true;
    }
    const auto sinkIt = tensorMap.find(attrs.sink_token_tensor_uid().value());
    const auto qIt = tensorMap.find(attrs.q_tensor_uid());
    if(sinkIt == tensorMap.end() || qIt == tensorMap.end() || sinkIt->second->dims() == nullptr
       || qIt->second->dims() == nullptr || qIt->second->dims()->size() != 4)
    {
        return false;
    }
    const std::vector<int64_t> dims(sinkIt->second->dims()->begin(), sinkIt->second->dims()->end());
    return dims == std::vector<int64_t>{1, qIt->second->dims()->Get(1), 1, 1};
}

/// Whether an SDPA backward node's sink gradient is one the references implement: absent, or
/// with the sink present, a tensor of the sink's shape. The data type is the rule's.
template <typename TensorMap>
bool isSupportedSdpaDSink(const hipdnn_flatbuffers_sdk::data_objects::SdpaBackwardAttributes& attrs,
                          const TensorMap& tensorMap)
{
    if(!attrs.dsink_token_tensor_uid().has_value())
    {
        return true;
    }
    if(!attrs.sink_token_tensor_uid().has_value())
    {
        return false;
    }
    const auto dSinkIt = tensorMap.find(attrs.dsink_token_tensor_uid().value());
    const auto sinkIt = tensorMap.find(attrs.sink_token_tensor_uid().value());
    if(dSinkIt == tensorMap.end() || sinkIt == tensorMap.end() || dSinkIt->second->dims() == nullptr
       || sinkIt->second->dims() == nullptr)
    {
        return false;
    }
    return std::equal(dSinkIt->second->dims()->begin(),
                      dSinkIt->second->dims()->end(),
                      sinkIt->second->dims()->begin(),
                      sinkIt->second->dims()->end());
}

/// Whether an SDPA node's attention scale is one the references can read: a finite baked
/// attn_scale_value, or a runtime scale that is absent or one element that is baked, pass-by-value,
/// or an ordinary FLOAT tensor. Works for forward and backward attributes.
template <typename SdpaAttributesType, typename TensorMap>
bool isSupportedSdpaScaleOperand(const SdpaAttributesType& attrs, const TensorMap& tensorMap)
{
    // A non-finite scale turns every output into NaN, which no engine result can be graded against.
    if(attrs.attn_scale_value().has_value() && !std::isfinite(attrs.attn_scale_value().value()))
    {
        return false;
    }
    if(!attrs.scale_tensor_uid().has_value())
    {
        return true;
    }
    const auto it = tensorMap.find(attrs.scale_tensor_uid().value());
    if(it == tensorMap.end() || it->second == nullptr || it->second->dims() == nullptr)
    {
        return false;
    }
    int64_t count = 1;
    for(const auto d : *it->second->dims())
    {
        count *= d;
    }
    return count == 1
           && (hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(it->second)
               || it->second->data_type() == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
}

/// Whether an SDPA node's dropout is one the references implement: none, or cuDNN's custom
/// dropout with an explicit FLOAT mask [B or 1, H or 1, Sq, Skv] and a single-element FLOAT
/// dropout_scale. Philox dropout (dropout_probability / seed / offset) is not this form; see
/// isSdpaPhiloxDropoutDrawn. Works for forward and backward attributes; the backward's
/// dropout_scale_inv is checked by the caller.
template <typename SdpaAttributesType, typename TensorMap>
bool isSupportedSdpaDropout(const SdpaAttributesType& attrs, const TensorMap& tensorMap)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(attrs.dropout_probability().has_value() || attrs.seed_tensor_uid().has_value()
       || attrs.offset_tensor_uid().has_value())
    {
        return false;
    }
    const auto maskUid = attrs.dropout_mask_tensor_uid();
    const auto scaleUid = attrs.dropout_scale_tensor_uid();
    if(!maskUid.has_value())
    {
        return !scaleUid.has_value();
    }
    if(!scaleUid.has_value())
    {
        return false;
    }
    const auto maskIt = tensorMap.find(maskUid.value());
    const auto scaleIt = tensorMap.find(scaleUid.value());
    const auto qIt = tensorMap.find(attrs.q_tensor_uid());
    const auto kIt = tensorMap.find(attrs.k_tensor_uid());
    if(maskIt == tensorMap.end() || scaleIt == tensorMap.end() || qIt == tensorMap.end()
       || kIt == tensorMap.end() || maskIt->second->dims() == nullptr
       || scaleIt->second->dims() == nullptr || qIt->second->dims() == nullptr
       || kIt->second->dims() == nullptr || maskIt->second->data_type() != DataType::FLOAT
       || scaleIt->second->data_type() != DataType::FLOAT)
    {
        return false;
    }
    int64_t scaleCount = 1;
    for(const auto dim : *scaleIt->second->dims())
    {
        scaleCount *= dim;
    }
    const auto* m = maskIt->second->dims();
    const auto* q = qIt->second->dims();
    const auto* k = kIt->second->dims();
    if(m->size() != 4 || q->size() != 4 || k->size() != 4)
    {
        return false;
    }
    // A paged K's dim 2 is its block size; the mask spans the paged key extent.
    const int64_t seqKv = [&]() -> int64_t {
        if constexpr(std::is_same_v<SdpaAttributesType,
                                    hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes>)
        {
            const auto paged = sdpaPagedMaxSeqKv(attrs, tensorMap);
            if(paged > 0)
            {
                return paged;
            }
        }
        return k->Get(2);
    }();
    return scaleCount == 1 && (m->Get(0) == q->Get(0) || m->Get(0) == 1)
           && (m->Get(1) == q->Get(1) || m->Get(1) == 1) && m->Get(2) == q->Get(2)
           && m->Get(3) == seqKv;
}

/// cuDNN's block-sparse mask as the references implement it (SEM-025): UINT8
/// [B, H_q, ceil(Sq / 128), ceil(ceil(Skv / 128) / 8)], where Skv is the paged key extent when K/V
/// are paged. Absent is supported.
template <typename TensorMap>
bool isSupportedSdpaBlockMask(const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& attrs,
                              const TensorMap& tensorMap)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto uid = attrs.block_mask_tensor_uid();
    if(!uid.has_value())
    {
        return true;
    }
    const auto maskIt = tensorMap.find(uid.value());
    const auto qIt = tensorMap.find(attrs.q_tensor_uid());
    const auto kIt = tensorMap.find(attrs.k_tensor_uid());
    if(maskIt == tensorMap.end() || qIt == tensorMap.end() || kIt == tensorMap.end()
       || maskIt->second->data_type() != DataType::UINT8 || maskIt->second->dims() == nullptr
       || qIt->second->dims() == nullptr || kIt->second->dims() == nullptr
       || maskIt->second->dims()->size() != 4 || qIt->second->dims()->size() != 4
       || kIt->second->dims()->size() != 4)
    {
        return false;
    }
    constexpr int64_t TILE = 128;
    const auto paged = sdpaPagedMaxSeqKv(attrs, tensorMap);
    const int64_t seqKv = paged > 0 ? paged : kIt->second->dims()->Get(2);
    const auto* q = qIt->second->dims();
    const auto* m = maskIt->second->dims();
    const auto tilesKv = (seqKv + TILE - 1) / TILE;
    return m->Get(0) == q->Get(0) && m->Get(1) == q->Get(1)
           && m->Get(2) == (q->Get(2) + TILE - 1) / TILE && m->Get(3) == (tilesKv + 7) / 8;
}

template <typename TensorMap>
bool isSdpaZeroProbabilityDropout(const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& attrs,
                                  const TensorMap& tensorMap);

/// The cuDNN sdpa_fp8 softmax / output scaling the references implement (SEM-024): with fp8
/// inputs, scale_s and descale_s together, scale_o, and the amax_s / amax_o outputs, each a
/// one-element FLOAT tensor; none of them for other inputs. Dropout does not combine with them,
/// except probability-0 dropout, which is no dropout (isSdpaZeroProbabilityDropout).
template <typename TensorMap>
bool isSupportedSdpaFp8Scaling(const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& attrs,
                               const TensorMap& tensorMap,
                               bool fp8Input)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    bool any = false;
    for(const auto uid : {attrs.scale_s_tensor_uid(),
                          attrs.descale_s_tensor_uid(),
                          attrs.scale_o_tensor_uid(),
                          attrs.amax_s_tensor_uid(),
                          attrs.amax_o_tensor_uid()})
    {
        if(!uid.has_value())
        {
            continue;
        }
        any = true;
        const auto it = tensorMap.find(uid.value());
        if(it == tensorMap.end() || it->second->data_type() != DataType::FLOAT
           || it->second->dims() == nullptr)
        {
            return false;
        }
        int64_t count = 1;
        for(const auto dim : *it->second->dims())
        {
            count *= dim;
        }
        if(count != 1)
        {
            return false;
        }
    }
    if(!any)
    {
        return true;
    }
    const bool dropout
        = (attrs.dropout_mask_tensor_uid().has_value() || attrs.dropout_probability().has_value())
          && !isSdpaZeroProbabilityDropout(attrs, tensorMap);
    return fp8Input && !dropout
           && attrs.scale_s_tensor_uid().has_value() == attrs.descale_s_tensor_uid().has_value();
}

/// A one-element FLOAT operand of a CPU plan: a pass-by-value or baked scalar, or an ordinary
/// tensor whose host pointer is in the variant pack (the CPU executor binds host memory).
inline float
    resolveHostScalarOperand(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attrs,
                             const std::unordered_map<int64_t, void*>& variantPack,
                             const char* name)
{
    if(attrs.is_runtime_pass_by_value || attrs.value.value != nullptr)
    {
        return hipdnn_flatbuffers_sdk::utilities::resolveScalarFromVariantPack<float>(
            attrs, variantPack, name);
    }
    const auto it = variantPack.find(attrs.uid);
    if(it == variantPack.end() || it->second == nullptr)
    {
        throw std::runtime_error(std::string(name) + " tensor missing from the variant pack");
    }
    return *static_cast<const float*>(it->second);
}

/// Whether the seed and offset tensors a Philox node names are in the graph, INT32 or INT64, one
/// element.
template <typename SdpaAttributesType, typename TensorMap>
bool isPhiloxSeedOffsetIntScalars(const SdpaAttributesType& attrs, const TensorMap& tensorMap)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    for(const auto uid : {attrs.seed_tensor_uid().value(), attrs.offset_tensor_uid().value()})
    {
        const auto it = tensorMap.find(uid);
        if(it == tensorMap.end() || it->second == nullptr || it->second->dims() == nullptr)
        {
            return false;
        }
        const auto dataType = it->second->data_type();
        if(dataType != DataType::INT64 && dataType != DataType::INT32)
        {
            return false;
        }
        int64_t count = 1;
        for(const auto d : *it->second->dims())
        {
            count *= d;
        }
        if(count != 1)
        {
            return false;
        }
    }
    return true;
}

/// Whether @p dims and @p strides describe a valid rank-4 non-overlapping strided layout: positive
/// extents, non-negative strides (positive on every axis with extent > 1), no two distinct indices
/// aliasing the same offset, and a total element span that fits in int64_t.
inline bool isValidNonOverlappingRank4Layout(const std::array<int64_t, 4>& dims,
                                             const std::array<int64_t, 4>& strides)
{
    std::array<size_t, 4> active{};
    size_t activeCount = 0;
    for(size_t i = 0; i < 4; ++i)
    {
        if(dims[i] <= 0 || strides[i] < 0)
        {
            return false;
        }
        if(dims[i] > 1)
        {
            if(strides[i] <= 0)
            {
                return false;
            }
            active[activeCount++] = i;
        }
    }
    std::sort(active.begin(),
              active.begin() + static_cast<std::ptrdiff_t>(activeCount),
              [&strides](size_t a, size_t b) { return strides[a] < strides[b]; });
    int64_t span = 1;
    for(size_t i = 0; i < activeCount; ++i)
    {
        const size_t axis = active[i];
        if(strides[axis] < span)
        {
            return false;
        }
        if((dims[axis] - 1) > (std::numeric_limits<int64_t>::max() - span) / strides[axis])
        {
            return false;
        }
        span += (dims[axis] - 1) * strides[axis];
    }
    return true;
}

inline bool isValidNonOverlappingRank4Layout(const std::vector<int64_t>& dims,
                                             const std::vector<int64_t>& strides)
{
    if(dims.size() != 4 || strides.size() != 4)
    {
        return false;
    }
    return isValidNonOverlappingRank4Layout(
        std::array<int64_t, 4>{dims[0], dims[1], dims[2], dims[3]},
        std::array<int64_t, 4>{strides[0], strides[1], strides[2], strides[3]});
}

inline bool isValidNonOverlappingRank4Layout(const flatbuffers::Vector<int64_t>* dims,
                                             const flatbuffers::Vector<int64_t>* strides)
{
    if(dims == nullptr || strides == nullptr || dims->size() != 4 || strides->size() != 4)
    {
        return false;
    }
    return isValidNonOverlappingRank4Layout(
        std::array<int64_t, 4>{dims->Get(0), dims->Get(1), dims->Get(2), dims->Get(3)},
        std::array<int64_t, 4>{strides->Get(0), strides->Get(1), strides->Get(2), strides->Get(3)});
}

/// Copies a packed row-major rank-4 float buffer into @p dst using @p dims and @p strides.
/// Caller must have validated @p dims and @p strides with isValidNonOverlappingRank4Layout.
inline void copyPackedFloatToStridedRank4(const float* src,
                                          float* dst,
                                          const std::vector<int64_t>& dims,
                                          const std::vector<int64_t>& strides)
{
    bool isPacked = true;
    int64_t packed = 1;
    for(size_t i = 4; i-- > 0;)
    {
        isPacked = isPacked && (dims[i] == 1 || strides[i] == packed);
        packed *= dims[i];
    }
    if(isPacked)
    {
        std::memcpy(dst, src, static_cast<size_t>(packed) * sizeof(float));
        return;
    }
    const int64_t s0 = strides[0];
    const int64_t s1 = strides[1];
    const int64_t s2 = strides[2];
    const int64_t s3 = strides[3];
    size_t at = 0;
    for(int64_t b = 0; b < dims[0]; ++b)
    {
        const int64_t bOff = b * s0;
        for(int64_t h = 0; h < dims[1]; ++h)
        {
            const int64_t hOff = bOff + (h * s1);
            for(int64_t i = 0; i < dims[2]; ++i)
            {
                const int64_t iOff = hOff + (i * s2);
                for(int64_t j = 0; j < dims[3]; ++j)
                {
                    dst[iOff + (j * s3)] = src[at++];
                }
            }
        }
    }
}

/// The Philox-with-RNG_DUMP dropout test shared by forward and backward attributes: the plan draws
/// the mask from the seed, offset and probability and writes it into the dump.
template <typename SdpaAttributesType, typename TensorMap>
bool isPhiloxDropoutWithDump(const SdpaAttributesType& attrs, const TensorMap& tensorMap)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(!attrs.dropout_probability().has_value() || !attrs.seed_tensor_uid().has_value()
       || !attrs.offset_tensor_uid().has_value() || !attrs.rng_dump_tensor_uid().has_value()
       || attrs.dropout_mask_tensor_uid().has_value()
       || attrs.dropout_scale_tensor_uid().has_value())
    {
        return false;
    }
    const auto p = attrs.dropout_probability().value();
    if(std::isnan(p) || p < 0.0F || p >= 1.0F)
    {
        return false;
    }
    if(!isPhiloxSeedOffsetIntScalars(attrs, tensorMap))
    {
        return false;
    }
    const auto dumpIt = tensorMap.find(attrs.rng_dump_tensor_uid().value());
    const auto qIt = tensorMap.find(attrs.q_tensor_uid());
    const auto kIt = tensorMap.find(attrs.k_tensor_uid());
    if(dumpIt == tensorMap.end() || qIt == tensorMap.end() || kIt == tensorMap.end()
       || dumpIt->second->dims() == nullptr || dumpIt->second->strides() == nullptr
       || qIt->second->dims() == nullptr || kIt->second->dims() == nullptr
       || dumpIt->second->data_type() != DataType::FLOAT)
    {
        return false;
    }
    const auto* d = dumpIt->second->dims();
    const auto* q = qIt->second->dims();
    const auto* k = kIt->second->dims();
    return isValidNonOverlappingRank4Layout(d, dumpIt->second->strides()) && q->size() == 4
           && k->size() == 4 && d->Get(0) == q->Get(0) && d->Get(1) == q->Get(1)
           && d->Get(2) == q->Get(2) && d->Get(3) == k->Get(2);
}

/// Whether an SDPA forward node is Philox dropout with an RNG_DUMP: dropout_probability in
/// [0, 1), seed and offset given, no explicit mask, K and V not paged, and an rng_dump output FLOAT
/// [B, H_q, Sq, Skv]. The references draw the mask from the seed, offset and probability, write it
/// to rng_dump and apply it with scale 1 / (1 - p).
template <typename TensorMap>
bool isSdpaPhiloxDropoutWithDump(const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& attrs,
                                 const TensorMap& tensorMap)
{
    return isPhiloxDropoutWithDump(attrs, tensorMap) && sdpaPagedMaxSeqKv(attrs, tensorMap) == 0;
}

/// The backward counterpart: the references write the keep mask they draw to the backward
/// rng_dump and apply it with scale 1 / (1 - p) and scale_inv (1 - p).
/// Philox without an rng_dump is isSdpaBwdPhiloxDropoutDrawn's case.
template <typename TensorMap>
bool isSdpaBwdPhiloxDropoutWithDump(
    const hipdnn_flatbuffers_sdk::data_objects::SdpaBackwardAttributes& attrs,
    const TensorMap& tensorMap)
{
    return isPhiloxDropoutWithDump(attrs, tensorMap);
}

/// The Philox dropout test shared by forward and backward attributes when the reference draws
/// the mask itself: dropout_probability in (0, 1), seed and offset tensors that are INT32 or INT64
/// single elements, and neither an explicit mask, a dropout_scale nor an rng_dump.
template <typename SdpaAttributesType, typename TensorMap>
bool isPhiloxDropoutDrawn(const SdpaAttributesType& attrs, const TensorMap& tensorMap)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(!attrs.dropout_probability().has_value() || !attrs.seed_tensor_uid().has_value()
       || !attrs.offset_tensor_uid().has_value() || attrs.rng_dump_tensor_uid().has_value()
       || attrs.dropout_mask_tensor_uid().has_value()
       || attrs.dropout_scale_tensor_uid().has_value())
    {
        return false;
    }
    const auto p = attrs.dropout_probability().value();
    if(std::isnan(p) || p <= 0.0F || p >= 1.0F)
    {
        return false;
    }
    if(!isPhiloxSeedOffsetIntScalars(attrs, tensorMap))
    {
        return false;
    }
    const auto qIt = tensorMap.find(attrs.q_tensor_uid());
    const auto kIt = tensorMap.find(attrs.k_tensor_uid());
    return qIt != tensorMap.end() && kIt != tensorMap.end() && qIt->second->dims() != nullptr
           && kIt->second->dims() != nullptr && qIt->second->dims()->size() == 4
           && kIt->second->dims()->size() == 4;
}

/// Whether an SDPA forward node is Philox dropout whose mask the references draw from the seed
/// and offset (SEM-015), without an rng_dump. K and V are not paged: the mask's key extent is
/// the graph's declared extent.
template <typename TensorMap>
bool isSdpaPhiloxDropoutDrawn(const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& attrs,
                              const TensorMap& tensorMap)
{
    return isPhiloxDropoutDrawn(attrs, tensorMap) && sdpaPagedMaxSeqKv(attrs, tensorMap) == 0;
}

/// The backward counterpart; dropout_scale_inv must be absent.
template <typename TensorMap>
bool isSdpaBwdPhiloxDropoutDrawn(
    const hipdnn_flatbuffers_sdk::data_objects::SdpaBackwardAttributes& attrs,
    const TensorMap& tensorMap)
{
    return !attrs.dropout_scale_inv_tensor_uid().has_value()
           && isPhiloxDropoutDrawn(attrs, tensorMap);
}

/// A seed or offset of a Philox graph as 64 bits (INT32 sign-extended, or INT64): the baked value
/// of a scalar that has one, else the host value in the variant pack (a pass-by-value scalar or an
/// ordinary tensor).
inline uint64_t
    resolveHostInt64Operand(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attrs,
                            const std::unordered_map<int64_t, void*>& variantPack,
                            const char* name)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(attrs.data_type != DataType::INT64 && attrs.data_type != DataType::INT32)
    {
        throw std::invalid_argument(std::string(name) + " tensor must be INT32 or INT64");
    }
    if(attrs.value.value != nullptr)
    {
        if(attrs.data_type == DataType::INT32)
        {
            const auto value
                = hipdnn_flatbuffers_sdk::utilities::extractValueFromTensorValue<int32_t>(attrs,
                                                                                          name);
            return static_cast<uint64_t>(static_cast<int64_t>(value));
        }
        return static_cast<uint64_t>(
            hipdnn_flatbuffers_sdk::utilities::extractValueFromTensorValue<int64_t>(attrs, name));
    }
    const auto it = variantPack.find(attrs.uid);
    if(it == variantPack.end() || it->second == nullptr)
    {
        throw std::runtime_error(std::string(name) + " tensor missing from the variant pack");
    }
    if(attrs.data_type == DataType::INT32)
    {
        const auto value = *static_cast<const int32_t*>(it->second);
        return static_cast<uint64_t>(static_cast<int64_t>(value));
    }
    return static_cast<uint64_t>(*static_cast<const int64_t*>(it->second));
}

/// What a plan keeps of a Philox graph whose mask it draws: the seed and offset tensors, the
/// drop probability and the rng_dump tensor if the graph has one.
struct PhiloxDrawParams
{
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT seed;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT offset;
    float probability;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> dump;
};

/// The draw parameters of an SDPA node (forward or backward attributes) with Philox dropout;
/// @p unpack maps a tensor uid to its TensorAttributesT.
template <typename Attrs, typename Unpack>
PhiloxDrawParams makePhiloxDrawParams(const Attrs& attrs, const Unpack& unpack)
{
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> dump;
    if(attrs.rng_dump_tensor_uid().has_value())
    {
        dump = unpack(attrs.rng_dump_tensor_uid().value());
    }
    return PhiloxDrawParams{unpack(attrs.seed_tensor_uid().value()),
                            unpack(attrs.offset_tensor_uid().value()),
                            attrs.dropout_probability().value(),
                            std::move(dump)};
}

/// The keep mask FLOAT [B, H_q, Sq, Skv] of a Philox graph (SEM-015), drawn at the extents
/// (dims[2]) of @p q and @p k. A graph with an rng_dump gets the mask written into the dump
/// buffer, whatever it held; probability 0 drops nothing, so its mask is all ones.
inline std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<float>>
    drawPhiloxKeepMask(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& q,
                       const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& k,
                       const PhiloxDrawParams& draw,
                       const std::unordered_map<int64_t, void*>& variantPack)
{
    const hipdnn_test_sdk::utilities::PhiloxMaskShape shape{
        q.dims[0], q.dims[1], q.dims[2], k.dims[2]};
    auto mask = std::make_unique<hipdnn_data_sdk::utilities::Tensor<float>>(
        std::vector<int64_t>{shape.batch, shape.heads, shape.seqLenQ, shape.seqLenKv});
    if(draw.probability == 0.0F)
    {
        mask->fillWithValue(1.0F);
    }
    else
    {
        hipdnn_test_sdk::utilities::fillPhiloxKeepMask(
            mask->memory().hostData(),
            resolveHostInt64Operand(draw.seed, variantPack, "SDPA dropout seed"),
            resolveHostInt64Operand(draw.offset, variantPack, "SDPA dropout offset"),
            draw.probability,
            shape);
    }
    if(draw.dump.has_value())
    {
        if(!isValidNonOverlappingRank4Layout(draw.dump->dims, draw.dump->strides)
           || draw.dump->dims[0] != shape.batch || draw.dump->dims[1] != shape.heads
           || draw.dump->dims[2] != shape.seqLenQ || draw.dump->dims[3] != shape.seqLenKv)
        {
            throw std::invalid_argument(
                "SDPA rng_dump needs positive extents and non-overlapping positive strides");
        }
        copyPackedFloatToStridedRank4(mask->memory().hostData(),
                                      static_cast<float*>(variantPack.at(draw.dump->uid)),
                                      draw.dump->dims,
                                      draw.dump->strides);
    }
    return mask;
}

/// Whether a seed or offset an SDPA node names is in the graph; an absent one is fine because
/// probability-0 dropout does not read it. Shared by the forward and backward attributes.
template <typename Attrs, typename TensorMap>
bool sdpaDropoutSeedOffsetPresent(const Attrs& attrs, const TensorMap& tensorMap)
{
    for(const auto uid : {attrs.seed_tensor_uid(), attrs.offset_tensor_uid()})
    {
        if(uid.has_value() && tensorMap.find(uid.value()) == tensorMap.end())
        {
            return false;
        }
    }
    return true;
}

/// Whether an SDPA forward node's dropout is probability 0 with nothing to check or apply: no
/// rng_dump, no explicit mask and no dropout_scale. Probability 0 drops no element, so the
/// references compute the undropped result, as cudnn-frontend builds no dropout at probability 0
/// (SEM-015). A seed or offset may be given or absent; it is not read, but a named one must be in
/// the graph.
template <typename TensorMap>
bool isSdpaZeroProbabilityDropout(const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& attrs,
                                  const TensorMap& tensorMap)
{
    if(!attrs.dropout_probability().has_value() || attrs.dropout_probability().value() != 0.0F
       || attrs.rng_dump_tensor_uid().has_value() || attrs.dropout_mask_tensor_uid().has_value()
       || attrs.dropout_scale_tensor_uid().has_value())
    {
        return false;
    }
    return sdpaDropoutSeedOffsetPresent(attrs, tensorMap);
}

/// The backward overload: probability 0 with no explicit mask, dropout_scale or
/// dropout_scale_inv. The seed and offset rule is the forward's.
template <typename TensorMap>
bool isSdpaZeroProbabilityDropout(
    const hipdnn_flatbuffers_sdk::data_objects::SdpaBackwardAttributes& attrs,
    const TensorMap& tensorMap)
{
    if(!attrs.dropout_probability().has_value() || attrs.dropout_probability().value() != 0.0F
       || attrs.dropout_mask_tensor_uid().has_value()
       || attrs.dropout_scale_tensor_uid().has_value()
       || attrs.dropout_scale_inv_tensor_uid().has_value())
    {
        return false;
    }
    return sdpaDropoutSeedOffsetPresent(attrs, tensorMap);
}

#define CHECK_TENSOR_EXISTS(tensor_map, tensor_uid)      \
    do                                                   \
    {                                                    \
        const auto it = (tensor_map).find((tensor_uid)); \
        if(it == (tensor_map).end())                     \
        {                                                \
            return false;                                \
        }                                                \
    } while(0)

#define CHECK_TENSOR_TYPE(tensor_map, tensor_uid, datatype_enum) \
    do                                                           \
    {                                                            \
        auto tensor = (tensor_map).at((tensor_uid));             \
        if(tensor->data_type() != (datatype_enum))               \
        {                                                        \
            return false;                                        \
        }                                                        \
    } while(0)

#define CHECK_OPTIONAL_TENSOR_EXISTS(tensor_map, optional_tensor_uid) \
    do                                                                \
    {                                                                 \
        if(!(optional_tensor_uid).has_value())                        \
        {                                                             \
            return false;                                             \
        }                                                             \
        CHECK_TENSOR_EXISTS(tensor_map, *(optional_tensor_uid));      \
    } while(0)

#define CHECK_OPTIONAL_TENSOR_TYPE(tensor_map, optional_tensor_uid, datatype_enum) \
    CHECK_TENSOR_TYPE(tensor_map, *(optional_tensor_uid), datatype_enum)

// For reference plans that do not support ragged tensors: a graph containing one makes the plan
// builder report not applicable.
#define CHECK_NO_RAGGED_TENSORS(tensor_map)                                        \
    do                                                                             \
    {                                                                              \
        if(!hipdnn_flatbuffers_sdk::utilities::hasNoRaggedTensorIds((tensor_map))) \
        {                                                                          \
            return false;                                                          \
        }                                                                          \
    } while(0)

/// Element count of a serialized tensor: the product of its dims, one for absent or empty dims (a
/// scalar), as elementCount gives for the unpacked tensor.
inline int64_t
    sdpaOperandElementCount(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tensor)
{
    int64_t count = 1;
    if(tensor.dims() != nullptr)
    {
        for(const auto dim : *tensor.dims())
        {
            count *= dim;
        }
    }
    return count;
}

/// Whether an SDPA node's attention mask matches a plan builder keyed on maskDataType: UNSET
/// builds only mask-free graphs, every other builder only graphs whose mask tensor has exactly
/// that dtype. Works for forward and backward attributes.
template <typename SdpaAttributesType, typename TensorMap>
bool isSupportedSdpaMaskDataType(const SdpaAttributesType& attrs,
                                 const TensorMap& tensorMap,
                                 hipdnn_flatbuffers_sdk::data_objects::DataType maskDataType)
{
    if(maskDataType == hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET)
    {
        return !attrs.attn_mask_tensor_uid().has_value();
    }
    if(!attrs.attn_mask_tensor_uid().has_value())
    {
        return false;
    }
    CHECK_TENSOR_EXISTS(tensorMap, attrs.attn_mask_tensor_uid().value());
    CHECK_TENSOR_TYPE(tensorMap, attrs.attn_mask_tensor_uid().value(), maskDataType);
    return true;
}

/// The dense SDPA forward gate shared by the CPU and GPU reference plan builders, except the
/// Q/K/V/O data type checks, which depend on each builder's registered types (the ragged gate is
/// isSupportedRaggedSdpaFwdNode). Never throws.
/// - maskDataType: the builder's attention-mask dtype (see isSupportedSdpaMaskDataType).
/// - fp8Input: whether the builder's Q is fp8. fp8 inputs need all three Q/K/V descales and allow
///   the sdpa_fp8 softmax / output scaling; other inputs allow neither.
/// - requireScalarPagedDescale: whether a paged K or V side needs a one-element descale. The GPU
///   reference reads a paged container in place, whose blocks are not batches; the CPU reference
///   gathers the pages before dequantizing, so it also takes a per-batch descale.
template <typename TensorMap>
bool isSupportedSdpaFwdNode(const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& attrs,
                            const TensorMap& tensorMap,
                            hipdnn_flatbuffers_sdk::data_objects::DataType maskDataType,
                            bool fp8Input,
                            bool requireScalarPagedDescale)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    CHECK_TENSOR_EXISTS(tensorMap, attrs.q_tensor_uid());
    CHECK_TENSOR_EXISTS(tensorMap, attrs.k_tensor_uid());
    CHECK_TENSOR_EXISTS(tensorMap, attrs.v_tensor_uid());
    CHECK_TENSOR_EXISTS(tensorMap, attrs.o_tensor_uid());

    if(!isSupportedSdpaMaskDataType(attrs, tensorMap, maskDataType))
    {
        return false;
    }

    // Ragged tensors need the ragged plan; read as dense they would give wrong results.
    CHECK_NO_RAGGED_TENSORS(tensorMap);

    if(!isSupportedSdpaAlibi(attrs))
    {
        return false;
    }

    // Padding: seq_len_* and/or cu_seq_len_* (one per side when cumulative, both or neither).
    if(!isSupportedSdpaPadding(attrs, tensorMap))
    {
        return false;
    }

    // Dropout: cuDNN's explicit-mask form, Philox dropout with an RNG_DUMP (the plan draws the
    // mask and writes it to the dump), or Philox dropout whose mask the plan draws from the seed
    // and offset. Other Philox forms are declined, except at probability 0, which is no dropout
    // (isSdpaZeroProbabilityDropout).
    const bool philoxWithDump = isSdpaPhiloxDropoutWithDump(attrs, tensorMap);
    const bool drawnFromSeed = isSdpaPhiloxDropoutDrawn(attrs, tensorMap);
    if(!philoxWithDump && !drawnFromSeed && !isSdpaZeroProbabilityDropout(attrs, tensorMap)
       && (!isSupportedSdpaDropout(attrs, tensorMap) || attrs.rng_dump_tensor_uid().has_value()))
    {
        return false;
    }

    // Paged KV cache: cuDNN layout, which needs padding; see sdpaPagedMaxSeqKv.
    if(sdpaPagedMaxSeqKv(attrs, tensorMap) < 0)
    {
        return false;
    }

    // cuDNN block-sparse mask: UINT8, one bit per 128 x 128 score tile.
    if(!isSupportedSdpaBlockMask(attrs, tensorMap))
    {
        return false;
    }

    // Attention sink: [1, H, 1, 1] (the data type is the rule's: reference_rules::isSdpaSinkType).
    if(!isSupportedSdpaSink(attrs, tensorMap))
    {
        return false;
    }

    // The scale may be baked, pass-by-value or device-resident. It must be one element, and an
    // ordinary scale tensor must be FLOAT since it is read back as one float.
    if(!isSupportedSdpaScaleOperand(attrs, tensorMap))
    {
        return false;
    }

    // FP8 quantization: descales are required for fp8 inputs (mirrors AITER's requirement that
    // q/k/v descales are all provided for fp8) and rejected for non-fp8 inputs. Descales are
    // read as float.
    int numQkvDescales = 0;
    for(const auto uid :
        {attrs.descale_q_tensor_uid(), attrs.descale_k_tensor_uid(), attrs.descale_v_tensor_uid()})
    {
        if(uid.has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, uid.value());
            CHECK_TENSOR_TYPE(tensorMap, uid.value(), DataType::FLOAT);
            // A pass-by-value descale is staged as one value, so it must be one element.
            const auto* descale = tensorMap.at(uid.value());
            if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(descale)
               && sdpaOperandElementCount(*descale) != 1)
            {
                return false;
            }
            ++numQkvDescales;
        }
    }
    if((fp8Input && numQkvDescales != 3) || (!fp8Input && numQkvDescales != 0))
    {
        return false;
    }
    // A paged container's blocks are not batches, so where the reference reads the pages in place
    // a paged side needs a scalar descale.
    if(requireScalarPagedDescale)
    {
        for(const auto& [tableUid, descaleUid] :
            {std::pair{attrs.page_table_k_tensor_uid(), attrs.descale_k_tensor_uid()},
             std::pair{attrs.page_table_v_tensor_uid(), attrs.descale_v_tensor_uid()}})
        {
            if(tableUid.has_value() && descaleUid.has_value()
               && sdpaOperandElementCount(*tensorMap.at(descaleUid.value())) != 1)
            {
                return false;
            }
        }
    }

    // cuDNN sdpa_fp8 softmax / output scaling and amax outputs (fp8 inputs only).
    if(!isSupportedSdpaFp8Scaling(attrs, tensorMap, fp8Input))
    {
        return false;
    }

    // cuDNN Max / Sum_exp row statistics: FLOAT outputs (the references check [B, H, Sq, 1]).
    for(const auto uid : {attrs.max_tensor_uid(), attrs.sum_exp_tensor_uid()})
    {
        if(uid.has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, uid.value());
            CHECK_TENSOR_TYPE(tensorMap, uid.value(), DataType::FLOAT);
        }
    }

    // Supported: log-sum-exp output via the stats tensor. It must exist in the map and be FLOAT
    // (LSE is always float). The rank reconciliation to [B, H, Sq] is enforced in execute().
    if(attrs.stats_tensor_uid().has_value())
    {
        CHECK_TENSOR_EXISTS(tensorMap, attrs.stats_tensor_uid().value());
        CHECK_TENSOR_TYPE(tensorMap, attrs.stats_tensor_uid().value(), DataType::FLOAT);
    }

    return true;
}

/// The dense SDPA backward gate shared by the CPU and GPU reference plan builders, except the
/// Q/K/V/O/dO/dQ/dK/dV data type checks, which depend on each builder's registered types. Never
/// throws. maskDataType is the builder's attention-mask dtype (see isSupportedSdpaMaskDataType).
template <typename TensorMap>
bool isSupportedSdpaBwdNode(
    const hipdnn_flatbuffers_sdk::data_objects::SdpaBackwardAttributes& attrs,
    const TensorMap& tensorMap,
    hipdnn_flatbuffers_sdk::data_objects::DataType maskDataType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    for(const auto uid : {attrs.q_tensor_uid(),
                          attrs.k_tensor_uid(),
                          attrs.v_tensor_uid(),
                          attrs.o_tensor_uid(),
                          attrs.do_tensor_uid(),
                          attrs.stats_tensor_uid(),
                          attrs.dq_tensor_uid(),
                          attrs.dk_tensor_uid(),
                          attrs.dv_tensor_uid()})
    {
        CHECK_TENSOR_EXISTS(tensorMap, uid);
    }

    // Stats: FLOAT, rank-3 [B, H, Sq] or rank-4 [B, H, Sq, 1].
    {
        const auto* stats = tensorMap.at(attrs.stats_tensor_uid());
        const auto* statsDims = stats->dims();
        if(stats->data_type() != DataType::FLOAT || statsDims == nullptr
           || (statsDims->size() != 3 && (statsDims->size() != 4 || statsDims->Get(3) != 1)))
        {
            return false;
        }
    }

    if(!isSupportedSdpaMaskDataType(attrs, tensorMap, maskDataType))
    {
        return false;
    }

    if(!isSupportedSdpaAlibi(attrs))
    {
        return false;
    }

    // Padding: both seq_len tensors (INT32, one value per batch) or neither.
    if(!isSupportedSdpaPadding(attrs, tensorMap))
    {
        return false;
    }

    // Bias gradient: cuDNN's dBias has the bias tensor's shape, so it needs a mask, the same
    // dims, and (as the builder is keyed on the mask dtype) the mask's dtype.
    if(attrs.dbias_tensor_uid().has_value())
    {
        if(!attrs.attn_mask_tensor_uid().has_value())
        {
            return false;
        }
        CHECK_TENSOR_EXISTS(tensorMap, attrs.dbias_tensor_uid().value());
        const auto* dBias = tensorMap.at(attrs.dbias_tensor_uid().value());
        const auto* mask = tensorMap.at(attrs.attn_mask_tensor_uid().value());
        if(dBias->data_type() != mask->data_type() || dBias->dims() == nullptr
           || mask->dims() == nullptr
           || !std::equal(dBias->dims()->begin(),
                          dBias->dims()->end(),
                          mask->dims()->begin(),
                          mask->dims()->end()))
        {
            return false;
        }
    }

    // Dropout: cuDNN's explicit-mask form (dropout_scale_inv must be one FLOAT element),
    // probability 0, which is no dropout (isSdpaZeroProbabilityDropout), Philox dropout with the
    // backward RNG_DUMP (the plan draws the mask and writes it to the dump), or Philox dropout
    // whose mask the plan draws from the seed and offset. Other Philox forms are declined; an
    // rng_dump alongside anything else is declined (it would be read as nothing).
    if(!isSdpaBwdPhiloxDropoutWithDump(attrs, tensorMap)
       && !isSdpaBwdPhiloxDropoutDrawn(attrs, tensorMap)
       && (attrs.rng_dump_tensor_uid().has_value()
           || (!isSdpaZeroProbabilityDropout(attrs, tensorMap)
               && !isSupportedSdpaDropout(attrs, tensorMap))))
    {
        return false;
    }

    // Attention sink and its gradient: [1, H, 1, 1], dSink with the sink's shape (the data types
    // are the rule's: reference_rules::isSdpaSinkType).
    if(!isSupportedSdpaSink(attrs, tensorMap) || !isSupportedSdpaDSink(attrs, tensorMap))
    {
        return false;
    }
    if(attrs.dropout_scale_inv_tensor_uid().has_value())
    {
        CHECK_TENSOR_EXISTS(tensorMap, attrs.dropout_scale_inv_tensor_uid().value());
        const auto* inv = tensorMap.at(attrs.dropout_scale_inv_tensor_uid().value());
        if(sdpaOperandElementCount(*inv) != 1 || inv->data_type() != DataType::FLOAT
           || !attrs.dropout_mask_tensor_uid().has_value())
        {
            return false;
        }
    }

    // Ragged tensors need the ragged plan; read as dense they would give wrong results.
    CHECK_NO_RAGGED_TENSORS(tensorMap);

    // The scale may be baked, pass-by-value or device-resident. It must be one element, and an
    // ordinary scale tensor must be FLOAT since it is read back as one float.
    return isSupportedSdpaScaleOperand(attrs, tensorMap);
}
