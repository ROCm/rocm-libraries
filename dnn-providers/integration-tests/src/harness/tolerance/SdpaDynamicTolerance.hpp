// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <type_traits>
#include <variant>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesSdpa.hpp>

#include "harness/tolerance/DynamicToleranceCommon.hpp"

namespace hipdnn_integration_tests::tolerance
{

/// Error scale of a standalone SDPA forward, standalone SDPA backward, or chained Fwd->Bwd output.
using SdpaErrorScale = std::variant<hipdnn_test_sdk::utilities::sdpa::SdpaFwdToleranceParams,
                                    hipdnn_test_sdk::utilities::sdpa::SdpaBwdToleranceParams>;

namespace sdpa_detail
{

struct SdpaBand
{
    int64_t leftBound = -1;
    int64_t rightBound = -1;
    bool topLeft = true;
};

template <typename Attrs>
std::optional<SdpaBand> extractSdpaBand(const Attrs& attrs)
{
    const int64_t leftBound = attrs.left_bound().has_value() ? *attrs.left_bound() : -1;
    const int64_t rightBound = attrs.right_bound().has_value() ? *attrs.right_bound() : -1;

    if(leftBound < -1 || rightBound < -1 || leftBound == 0)
    {
        return std::nullopt;
    }
    if(attrs.causal_mask() && attrs.causal_mask_bottom_right())
    {
        return std::nullopt;
    }

    const bool isTopLeftAttr
        = (attrs.diagonal_alignment()
           == hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::TOP_LEFT);
    if(attrs.causal_mask() || attrs.causal_mask_bottom_right())
    {
        return SdpaBand{
            leftBound, (rightBound >= 0) ? rightBound : 0, attrs.causal_mask() && isTopLeftAttr};
    }
    return SdpaBand{leftBound, rightBound, isTopLeftAttr};
}

inline double computeEffectiveSeqKv(int64_t sq, int64_t skv, const SdpaBand& band)
{
    int64_t eff = skv;
    if(band.leftBound > 0 && band.rightBound >= 0)
    {
        const int64_t width
            = (band.leftBound > skv - band.rightBound) ? skv : (band.leftBound + band.rightBound);
        eff = std::min(eff, std::max<int64_t>(1, width));
    }
    else if(band.rightBound >= 0 && band.topLeft)
    {
        const int64_t topLeftMax = (sq > skv - band.rightBound) ? skv : (sq + band.rightBound);
        eff = std::min(eff, std::max<int64_t>(1, topLeftMax));
    }
    return static_cast<double>(std::max<int64_t>(1, eff));
}

inline std::optional<double>
    sdpaScalarMagnitude(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                        const std::set<int64_t>& produced,
                        const InputMomentsLookup& momentsFor,
                        int64_t uid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    const auto& tensorMap = wrapper.getTensorMap();
    const auto it = tensorMap.find(uid);
    if(it == tensorMap.end() || it->second->virtual_() || produced.count(uid) != 0)
    {
        return std::nullopt;
    }
    const auto* tensor = it->second;
    if(!tensor->is_runtime_pass_by_value() && tensor->value_type() != data::TensorValue::NONE)
    {
        const auto m = bakedMoments(*tensor);
        if(!m || !std::isfinite(m->maxAbs) || m->maxAbs < 0.0)
        {
            return std::nullopt;
        }
        return m->maxAbs;
    }
    const auto m = momentsFor(uid);
    if(!m || !std::isfinite(m->maxAbs) || m->maxAbs < 0.0)
    {
        return std::nullopt;
    }
    return m->maxAbs;
}

inline std::optional<double>
    sdpaInputRms(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                 const std::set<int64_t>& produced,
                 const InputMomentsLookup& momentsFor,
                 int64_t uid)
{
    const auto m = graphInputMoments(wrapper, produced, momentsFor, uid);
    if(!m.has_value())
    {
        return std::nullopt;
    }
    return detail::extractRms(*m);
}

template <typename Attrs>
std::optional<double>
    extractSdpaScale(const Attrs& attrs,
                     const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                     const std::set<int64_t>& produced,
                     const InputMomentsLookup& momentsFor)
{
    if(attrs.scale_tensor_uid().has_value())
    {
        return sdpaScalarMagnitude(wrapper, produced, momentsFor, *attrs.scale_tensor_uid());
    }
    if(attrs.attn_scale_value().has_value())
    {
        const auto v = static_cast<double>(*attrs.attn_scale_value());
        if(!std::isfinite(v))
        {
            return std::nullopt;
        }
        return std::abs(v);
    }
    return 1.0;
}

inline bool hasPositiveDims(const flatbuffers::Vector<int64_t>* dims)
{
    return dims != nullptr
           && std::all_of(dims->begin(), dims->end(), [](int64_t extent) { return extent > 0; });
}

template <typename TensorMap>
bool validateRaggedTensorBounds(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor,
    int64_t batch,
    const TensorMap& tensorMap)
{
    if(tensor == nullptr)
    {
        return false;
    }
    if(!tensor->ragged_offset_tensor_uid().has_value())
    {
        return true;
    }
    const auto offsetIt = tensorMap.find(*tensor->ragged_offset_tensor_uid());
    if(offsetIt == tensorMap.end())
    {
        return false;
    }
    const auto* offsetDims = offsetIt->second->dims();
    if(offsetDims == nullptr || offsetDims->empty() || offsetDims->Get(0) != batch + 1)
    {
        return false;
    }
    return hasPositiveDims(offsetDims);
}

template <typename Attrs>
std::optional<double> extractDropoutRmsScale(
    const Attrs& attrs,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
    const std::set<int64_t>& produced,
    const InputMomentsLookup& momentsFor)
{
    if(attrs.dropout_probability().has_value())
    {
        const auto p = static_cast<double>(*attrs.dropout_probability());
        if(!std::isfinite(p) || p < 0.0 || p >= 1.0)
        {
            return std::nullopt;
        }
        if(p > 0.0)
        {
            if(!attrs.rng_dump_tensor_uid().has_value()
               && !attrs.dropout_mask_tensor_uid().has_value())
            {
                return std::nullopt;
            }
            return 1.0 / std::sqrt(1.0 - p);
        }
    }
    if(attrs.dropout_mask_tensor_uid().has_value())
    {
        const auto maskRms
            = sdpaInputRms(wrapper, produced, momentsFor, *attrs.dropout_mask_tensor_uid());
        if(!maskRms)
        {
            return std::nullopt;
        }
        double scaleMag = 1.0;
        if(attrs.dropout_scale_tensor_uid().has_value())
        {
            const auto scale = sdpaScalarMagnitude(
                wrapper, produced, momentsFor, *attrs.dropout_scale_tensor_uid());
            if(!scale)
            {
                return std::nullopt;
            }
            scaleMag = *scale;
        }
        const double result = *maskRms * scaleMag;
        if(!std::isfinite(result))
        {
            return std::nullopt;
        }
        return result;
    }
    if(attrs.dropout_scale_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    return 1.0;
}

inline std::optional<uint64_t> checkedMulU64(uint64_t a, uint64_t b)
{
    if(a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
    {
        return std::nullopt;
    }
    return a * b;
}

inline std::optional<hipdnn_test_sdk::utilities::sdpa::SdpaOutputKind>
    classifyFwdOutput(const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& fwd,
                      int64_t outputUid)
{
    using hipdnn_test_sdk::utilities::sdpa::SdpaOutputKind;
    if(outputUid == fwd.o_tensor_uid())
    {
        return SdpaOutputKind::O;
    }
    if(fwd.stats_tensor_uid().has_value() && outputUid == *fwd.stats_tensor_uid())
    {
        return SdpaOutputKind::STATS;
    }
    if(fwd.max_tensor_uid().has_value() && outputUid == *fwd.max_tensor_uid())
    {
        return SdpaOutputKind::MAX;
    }
    if(fwd.sum_exp_tensor_uid().has_value() && outputUid == *fwd.sum_exp_tensor_uid())
    {
        return SdpaOutputKind::SUM_EXP;
    }
    return std::nullopt;
}

inline std::optional<hipdnn_test_sdk::utilities::sdpa::SdpaBwdOutputKind>
    classifyBwdOutput(const hipdnn_flatbuffers_sdk::data_objects::SdpaBackwardAttributes& bwd,
                      int64_t outputUid)
{
    using hipdnn_test_sdk::utilities::sdpa::SdpaBwdOutputKind;
    if(outputUid == bwd.dq_tensor_uid())
    {
        return SdpaBwdOutputKind::DQ;
    }
    if(outputUid == bwd.dk_tensor_uid())
    {
        return SdpaBwdOutputKind::DK;
    }
    if(outputUid == bwd.dv_tensor_uid())
    {
        return SdpaBwdOutputKind::DV;
    }
    if(bwd.dbias_tensor_uid().has_value() && outputUid == *bwd.dbias_tensor_uid())
    {
        return SdpaBwdOutputKind::DBIAS;
    }
    if(bwd.dsink_token_tensor_uid().has_value() && outputUid == *bwd.dsink_token_tensor_uid())
    {
        return SdpaBwdOutputKind::DSINK;
    }
    return std::nullopt;
}

inline std::optional<SdpaErrorScale> extractSdpaFwdErrorScale(
    const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& fwd,
    hipdnn_test_sdk::utilities::sdpa::SdpaOutputKind kind,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
    const std::set<int64_t>& produced,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* outTensor,
    const InputMomentsLookup& momentsFor)
{
    namespace sdk = hipdnn_test_sdk::utilities::sdpa;

    if(fwd.cu_seq_len_q_tensor_uid().has_value() || fwd.cu_seq_len_kv_tensor_uid().has_value())
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto qIt = tensorMap.find(fwd.q_tensor_uid());
    const auto kIt = tensorMap.find(fwd.k_tensor_uid());
    const auto vIt = tensorMap.find(fwd.v_tensor_uid());
    if(qIt == tensorMap.end() || kIt == tensorMap.end() || vIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto* qTensor = qIt->second;
    const auto* kTensor = kIt->second;
    const auto* vTensor = vIt->second;
    const auto* qDims = qTensor->dims();
    const auto* kDims = kTensor->dims();
    const auto* vDims = vTensor->dims();
    if(!hasPositiveDims(qDims) || !hasPositiveDims(kDims) || !hasPositiveDims(vDims)
       || qDims->size() != 4 || kDims->size() != 4 || vDims->size() != 4)
    {
        return std::nullopt;
    }

    const int64_t b = qDims->Get(0);
    const int64_t hq = qDims->Get(1);
    const int64_t sq = qDims->Get(2);
    const int64_t dqk = qDims->Get(3);
    const int64_t hkv = kDims->Get(1);
    if(hq % hkv != 0 || kDims->Get(3) != dqk || vDims->Get(1) != hkv)
    {
        return std::nullopt;
    }

    if(!validateRaggedTensorBounds(qTensor, b, tensorMap)
       || !validateRaggedTensorBounds(kTensor, b, tensorMap)
       || !validateRaggedTensorBounds(vTensor, b, tensorMap)
       || !validateRaggedTensorBounds(outTensor, b, tensorMap))
    {
        return std::nullopt;
    }

    int64_t skv = 0;
    const auto pageK = fwd.page_table_k_tensor_uid();
    const auto pageV = fwd.page_table_v_tensor_uid();
    if(pageK.has_value() || pageV.has_value())
    {
        if(kTensor->ragged_offset_tensor_uid().has_value()
           || vTensor->ragged_offset_tensor_uid().has_value())
        {
            return std::nullopt;
        }
        const auto pagedCapacity
            = [&](int64_t tableUid,
                  const flatbuffers::Vector<int64_t>& containerDims) -> std::optional<int64_t> {
            const auto tableIt = tensorMap.find(tableUid);
            if(tableIt == tensorMap.end()
               || tableIt->second->ragged_offset_tensor_uid().has_value())
            {
                return std::nullopt;
            }
            const auto* tableDims = tableIt->second->dims();
            if(tableDims == nullptr || tableDims->size() != 4 || tableDims->Get(0) != b
               || tableDims->Get(1) != 1 || tableDims->Get(3) != 1 || tableDims->Get(2) <= 0)
            {
                return std::nullopt;
            }
            const int64_t blockSize = containerDims.Get(2);
            if(tableDims->Get(2) > std::numeric_limits<int64_t>::max() / blockSize)
            {
                return std::nullopt;
            }
            return tableDims->Get(2) * blockSize;
        };

        std::optional<int64_t> capK;
        if(pageK.has_value())
        {
            capK = pagedCapacity(*pageK, *kDims);
            if(!capK.has_value())
            {
                return std::nullopt;
            }
        }
        std::optional<int64_t> capV;
        if(pageV.has_value())
        {
            capV = pagedCapacity(*pageV, *vDims);
            if(!capV.has_value())
            {
                return std::nullopt;
            }
        }

        if(fwd.max_seq_len_kv().has_value())
        {
            skv = static_cast<int64_t>(*fwd.max_seq_len_kv());
            if(skv <= 0 || (capK.has_value() && skv > *capK) || (capV.has_value() && skv > *capV))
            {
                return std::nullopt;
            }
            if(!capK.has_value() && (kDims->Get(0) != b || kDims->Get(2) != skv))
            {
                return std::nullopt;
            }
            if(!capV.has_value() && (vDims->Get(0) != b || vDims->Get(2) != skv))
            {
                return std::nullopt;
            }
        }
        else
        {
            if(capK.has_value() && capV.has_value())
            {
                if(*capK != *capV)
                {
                    return std::nullopt;
                }
                skv = *capK;
            }
            else if(capK.has_value())
            {
                if(vDims->Get(0) != b || vDims->Get(2) != *capK)
                {
                    return std::nullopt;
                }
                skv = *capK;
            }
            else
            {
                if(kDims->Get(0) != b || kDims->Get(2) != *capV)
                {
                    return std::nullopt;
                }
                skv = *capV;
            }
        }
        if(skv <= 0)
        {
            return std::nullopt;
        }
    }
    else
    {
        if(kDims->Get(0) != b || vDims->Get(0) != b || kDims->Get(2) != vDims->Get(2))
        {
            return std::nullopt;
        }
        skv = kDims->Get(2);
    }

    const bool hasFp8P
        = fwd.scale_s_tensor_uid().has_value() || fwd.descale_s_tensor_uid().has_value();
    if(hasFp8P && skv > 128)
    {
        return std::nullopt;
    }

    const auto band = extractSdpaBand(fwd);
    const auto scale = extractSdpaScale(fwd, wrapper, produced, momentsFor);
    const auto dropoutScale = extractDropoutRmsScale(fwd, wrapper, produced, momentsFor);
    if(!band || !scale || !dropoutScale)
    {
        return std::nullopt;
    }

    const auto optionalScalar = [&](flatbuffers::Optional<int64_t> uid) -> std::optional<double> {
        if(!uid.has_value())
        {
            return 1.0;
        }
        return sdpaScalarMagnitude(wrapper, produced, momentsFor, *uid);
    };
    const auto descaleQ = optionalScalar(fwd.descale_q_tensor_uid());
    const auto descaleK = optionalScalar(fwd.descale_k_tensor_uid());
    const auto descaleV = optionalScalar(fwd.descale_v_tensor_uid());
    const auto scaleO = optionalScalar(fwd.scale_o_tensor_uid());
    if(!descaleQ || !descaleK || !descaleV || !scaleO)
    {
        return std::nullopt;
    }

    const auto rmsQ = sdpaInputRms(wrapper, produced, momentsFor, fwd.q_tensor_uid());
    const auto rmsK = sdpaInputRms(wrapper, produced, momentsFor, fwd.k_tensor_uid());
    const auto rmsV = sdpaInputRms(wrapper, produced, momentsFor, fwd.v_tensor_uid());
    if(!rmsQ || !rmsK || !rmsV)
    {
        return std::nullopt;
    }

    const double rmsQEff = *descaleQ * *rmsQ;
    const double rmsKEff = *descaleK * *rmsK;
    const double rmsVEff = *descaleV * *rmsV * *scaleO * *dropoutScale;
    const double sigmaS = *scale * std::sqrt(static_cast<double>(dqk)) * rmsQEff * rmsKEff;
    if(!std::isfinite(sigmaS) || !std::isfinite(rmsVEff))
    {
        return std::nullopt;
    }

    return SdpaErrorScale{sdk::SdpaFwdToleranceParams{kind,
                                                      static_cast<uint64_t>(dqk),
                                                      computeEffectiveSeqKv(sq, skv, *band),
                                                      sigmaS,
                                                      rmsVEff,
                                                      hasFp8P,
                                                      std::nullopt}};
}

inline std::optional<SdpaErrorScale> extractSdpaBwdErrorScale(
    const hipdnn_flatbuffers_sdk::data_objects::SdpaBackwardAttributes& bwd,
    hipdnn_test_sdk::utilities::sdpa::SdpaBwdOutputKind kind,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
    const std::set<int64_t>& produced,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* outTensor,
    const InputMomentsLookup& momentsFor)
{
    namespace sdk = hipdnn_test_sdk::utilities::sdpa;

    const auto& tensorMap = wrapper.getTensorMap();
    const auto qIt = tensorMap.find(bwd.q_tensor_uid());
    const auto kIt = tensorMap.find(bwd.k_tensor_uid());
    const auto vIt = tensorMap.find(bwd.v_tensor_uid());
    const auto doIt = tensorMap.find(bwd.do_tensor_uid());
    if(qIt == tensorMap.end() || kIt == tensorMap.end() || vIt == tensorMap.end()
       || doIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto* qTensor = qIt->second;
    const auto* kTensor = kIt->second;
    const auto* vTensor = vIt->second;
    const auto* doTensor = doIt->second;
    const auto* qDims = qTensor->dims();
    const auto* kDims = kTensor->dims();
    const auto* vDims = vTensor->dims();
    const auto* doDims = doTensor->dims();
    if(!hasPositiveDims(qDims) || !hasPositiveDims(kDims) || !hasPositiveDims(vDims)
       || !hasPositiveDims(doDims) || qDims->size() != 4 || kDims->size() != 4 || vDims->size() != 4
       || doDims->size() != 4)
    {
        return std::nullopt;
    }

    const int64_t b = qDims->Get(0);
    const int64_t hq = qDims->Get(1);
    const int64_t sq = qDims->Get(2);
    const int64_t dqk = qDims->Get(3);
    const int64_t hkv = kDims->Get(1);
    const int64_t skv = kDims->Get(2);
    const int64_t dv = vDims->Get(3);
    if(kDims->Get(0) != b || vDims->Get(0) != b || doDims->Get(0) != b || doDims->Get(1) != hq
       || doDims->Get(2) != sq || doDims->Get(3) != dv || kDims->Get(3) != dqk
       || vDims->Get(1) != hkv || vDims->Get(2) != skv || hq % hkv != 0)
    {
        return std::nullopt;
    }

    if(!validateRaggedTensorBounds(qTensor, b, tensorMap)
       || !validateRaggedTensorBounds(kTensor, b, tensorMap)
       || !validateRaggedTensorBounds(vTensor, b, tensorMap)
       || !validateRaggedTensorBounds(doTensor, b, tensorMap)
       || !validateRaggedTensorBounds(outTensor, b, tensorMap))
    {
        return std::nullopt;
    }
    if(const auto oIt = tensorMap.find(bwd.o_tensor_uid());
       oIt != tensorMap.end() && !validateRaggedTensorBounds(oIt->second, b, tensorMap))
    {
        return std::nullopt;
    }

    const auto band = extractSdpaBand(bwd);
    const auto scale = extractSdpaScale(bwd, wrapper, produced, momentsFor);
    const auto dropoutScale = extractDropoutRmsScale(bwd, wrapper, produced, momentsFor);
    if(!band || !scale || !dropoutScale)
    {
        return std::nullopt;
    }

    const auto rmsQ = sdpaInputRms(wrapper, produced, momentsFor, bwd.q_tensor_uid());
    const auto rmsK = sdpaInputRms(wrapper, produced, momentsFor, bwd.k_tensor_uid());
    const auto rmsV = sdpaInputRms(wrapper, produced, momentsFor, bwd.v_tensor_uid());
    const auto rmsDo = sdpaInputRms(wrapper, produced, momentsFor, bwd.do_tensor_uid());
    if(!rmsQ || !rmsK || !rmsV || !rmsDo)
    {
        return std::nullopt;
    }

    const bool hasWindowOrCausal = (band->leftBound > 0) || (band->rightBound >= 0);
    uint64_t dBiasBroadcastFactor = 1;
    if(kind == sdk::SdpaBwdOutputKind::DBIAS)
    {
        const auto* outDims = outTensor->dims();
        if(!hasPositiveDims(outDims) || outDims->size() != 4)
        {
            return std::nullopt;
        }
        const int64_t d0 = outDims->Get(0);
        const int64_t d1 = outDims->Get(1);
        const int64_t d2 = outDims->Get(2);
        const int64_t d3 = outDims->Get(3);
        if(b % d0 != 0 || hq % d1 != 0 || sq % d2 != 0 || skv % d3 != 0)
        {
            return std::nullopt;
        }
        const auto m01
            = checkedMulU64(static_cast<uint64_t>(b / d0), static_cast<uint64_t>(hq / d1));
        const auto m23
            = checkedMulU64(static_cast<uint64_t>(sq / d2), static_cast<uint64_t>(skv / d3));
        const auto factor = (m01 && m23) ? checkedMulU64(*m01, *m23) : std::nullopt;
        if(!factor)
        {
            return std::nullopt;
        }
        dBiasBroadcastFactor = *factor;
    }

    const double rmsDoEff = *rmsDo * *dropoutScale;
    if(!std::isfinite(rmsDoEff))
    {
        return std::nullopt;
    }

    return SdpaErrorScale{sdk::SdpaBwdToleranceParams{kind,
                                                      static_cast<uint64_t>(sq),
                                                      static_cast<uint64_t>(skv),
                                                      static_cast<uint64_t>(dqk),
                                                      static_cast<uint64_t>(dv),
                                                      static_cast<uint64_t>(hq / hkv),
                                                      static_cast<uint64_t>(b),
                                                      dBiasBroadcastFactor,
                                                      *scale,
                                                      *rmsQ,
                                                      *rmsK,
                                                      *rmsV,
                                                      rmsDoEff,
                                                      hasWindowOrCausal,
                                                      std::nullopt}};
}

} // namespace sdpa_detail

/// Computes the error scale of `outputUid` for a standalone SDPA forward, standalone SDPA
/// backward, or chained Fwd->Bwd graph. Returns nullopt for unmodeled outputs (including FP8
/// outputs, Amax_S/Amax_O, Rng_dump, SEM-024 FP8 P-quantization at Skv > 128, Philox dropout
/// without rng_dump, and unbounded packed/ragged shapes).
inline std::optional<SdpaErrorScale>
    sdpaErrorScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                   const InputMomentsLookup& momentsFor,
                   int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;

    const uint32_t nodeCount = wrapper.nodeCount();
    const data::SdpaAttributes* fwd = nullptr;
    const data::SdpaBackwardAttributes* bwd = nullptr;

    if(nodeCount == 1)
    {
        const auto& node = wrapper.getNode(0);
        if(node.attributes_type() == data::NodeAttributes::SdpaAttributes)
        {
            fwd = node.attributes_as_SdpaAttributes();
        }
        else if(node.attributes_type() == data::NodeAttributes::SdpaBackwardAttributes)
        {
            bwd = node.attributes_as_SdpaBackwardAttributes();
        }
        else
        {
            return std::nullopt;
        }
    }
    else if(nodeCount == 2)
    {
        for(uint32_t i = 0; i < nodeCount; ++i)
        {
            const auto& node = wrapper.getNode(i);
            if(node.attributes_type() == data::NodeAttributes::SdpaAttributes && fwd == nullptr)
            {
                fwd = node.attributes_as_SdpaAttributes();
            }
            else if(node.attributes_type() == data::NodeAttributes::SdpaBackwardAttributes
                    && bwd == nullptr)
            {
                bwd = node.attributes_as_SdpaBackwardAttributes();
            }
            else
            {
                return std::nullopt;
            }
        }
        if(fwd == nullptr || bwd == nullptr || bwd->o_tensor_uid() != fwd->o_tensor_uid()
           || !fwd->stats_tensor_uid().has_value()
           || bwd->stats_tensor_uid() != *fwd->stats_tensor_uid())
        {
            return std::nullopt;
        }
    }
    else
    {
        return std::nullopt;
    }

    if(fwd == nullptr && bwd == nullptr)
    {
        return std::nullopt;
    }

    std::set<int64_t> produced;
    const auto insertOpt = [&](flatbuffers::Optional<int64_t> uid) {
        if(uid.has_value())
        {
            produced.insert(*uid);
        }
    };
    if(fwd != nullptr)
    {
        produced.insert(fwd->o_tensor_uid());
        insertOpt(fwd->stats_tensor_uid());
        insertOpt(fwd->max_tensor_uid());
        insertOpt(fwd->sum_exp_tensor_uid());
        insertOpt(fwd->rng_dump_tensor_uid());
        insertOpt(fwd->amax_s_tensor_uid());
        insertOpt(fwd->amax_o_tensor_uid());
    }
    if(bwd != nullptr)
    {
        produced.insert(bwd->dq_tensor_uid());
        produced.insert(bwd->dk_tensor_uid());
        produced.insert(bwd->dv_tensor_uid());
        insertOpt(bwd->dbias_tensor_uid());
        insertOpt(bwd->dsink_token_tensor_uid());
        insertOpt(bwd->rng_dump_tensor_uid());
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto outIt = tensorMap.find(outputUid);
    if(outIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto* outTensor = outIt->second;
    if(outTensor->virtual_() || !hasDynamicToleranceFor(outTensor->data_type()))
    {
        return std::nullopt;
    }

    if(bwd != nullptr)
    {
        if(const auto bwdKind = sdpa_detail::classifyBwdOutput(*bwd, outputUid))
        {
            return sdpa_detail::extractSdpaBwdErrorScale(
                *bwd, *bwdKind, wrapper, produced, outTensor, momentsFor);
        }
    }
    if(fwd != nullptr)
    {
        if(const auto fwdKind = sdpa_detail::classifyFwdOutput(*fwd, outputUid))
        {
            return sdpa_detail::extractSdpaFwdErrorScale(
                *fwd, *fwdKind, wrapper, produced, outTensor, momentsFor);
        }
    }
    return std::nullopt;
}

/// Computes the dynamic tolerance for an SDPA forward output tensor of `outputType`,
/// optionally tightening `SdpaOutputKind::O` with `refMaxAbs`.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> sdpaFwdOutputTolerance(
    const hipdnn_test_sdk::utilities::sdpa::SdpaFwdToleranceParams& params,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::sdpa::SdpaFwdToleranceCoefficients& coeffs = {},
    std::optional<double> refMaxAbs = std::nullopt)
{
    namespace sdk = hipdnn_test_sdk::utilities::sdpa;
    sdk::SdpaFwdToleranceParams resolved = params;
    if(refMaxAbs.has_value())
    {
        resolved.refMaxAbs = refMaxAbs;
    }
    return detail::dispatchOutputTolerance(outputType, [&](auto tag) {
        using OutputType = typename decltype(tag)::type;
        return sdk::calculateSdpaFwdOutputTolerance<OutputType>(resolved, coeffs);
    });
}

/// Computes the dynamic tolerance for an SDPA backward output tensor of `outputType`,
/// optionally tightening with `refMaxAbs`.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> sdpaBwdOutputTolerance(
    const hipdnn_test_sdk::utilities::sdpa::SdpaBwdToleranceParams& params,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::sdpa::SdpaBwdToleranceCoefficients& coeffs = {},
    std::optional<double> refMaxAbs = std::nullopt)
{
    namespace sdk = hipdnn_test_sdk::utilities::sdpa;
    sdk::SdpaBwdToleranceParams resolved = params;
    if(refMaxAbs.has_value())
    {
        resolved.refMaxAbs = refMaxAbs;
    }
    return detail::dispatchOutputTolerance(outputType, [&](auto tag) {
        using OutputType = typename decltype(tag)::type;
        return sdk::calculateSdpaBwdOutputTolerance<OutputType>(resolved, coeffs);
    });
}

/// Computes the pure O(1) dynamic tolerance for an SDPA forward or backward output tensor of
/// `outputType`, or nullopt when `outputType` is not modeled; SDK range/argument errors propagate.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance>
    sdpaOutputTolerance(const SdpaErrorScale& scale,
                        hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                        const hipdnn_test_sdk::utilities::OpToleranceCoefficients& coeffs = {})
{
    namespace sdk = hipdnn_test_sdk::utilities::sdpa;
    return std::visit(
        [&](const auto& params) -> std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> {
            using Params = std::decay_t<decltype(params)>;
            if constexpr(std::is_same_v<Params, sdk::SdpaFwdToleranceParams>)
            {
                return sdpaFwdOutputTolerance(params, outputType, coeffs);
            }
            else
            {
                return sdpaBwdOutputTolerance(params, outputType, coeffs);
            }
        },
        scale);
}

} // namespace hipdnn_integration_tests::tolerance
