// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <array>
#include <cstdint>
#include <limits>
#include <optional>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaCommon.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_gfx1250
{
using namespace flydsl_sdpa_rdna;

// The caller owns allocation extents: PluginDeviceBuffer carries uid + ptr, not
// a byte count. Check descriptor arithmetic without querying device allocations.
inline bool tensorSpanFits(const data_objects::TensorAttributes& tensor)
{
    if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&tensor))
    {
        return true;
    }
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    if(dims == nullptr || strides == nullptr || dims->size() != strides->size())
    {
        return false;
    }
    int64_t last = 0;
    for(flatbuffers::uoffset_t axis = 0; axis < dims->size(); ++axis)
    {
        if(dims->Get(axis) <= 1)
        {
            continue;
        }
        const auto term = checkedProduct({dims->Get(axis) - 1, strides->Get(axis)});
        if(!term.has_value() || *term > std::numeric_limits<int64_t>::max() - last)
        {
            return false;
        }
        last += *term;
    }
    int64_t bytes = 4;
    if(tensor.data_type() == data_objects::DataType::INT64)
    {
        bytes = 8;
    }
    else if(tensor.data_type() == data_objects::DataType::HALF
            || tensor.data_type() == data_objects::DataType::BFLOAT16)
    {
        bytes = 2;
    }
    return last < std::numeric_limits<int64_t>::max()
           && checkedProduct({last + 1, bytes}).has_value();
}

inline bool gfx1250PackedVarlenSupported(const MatchContext& context,
                                         const FlydslSdpaRdnaBinding& binding)
{
    if(!binding.packed())
    {
        return true;
    }
    if(binding.raggedOffsetO != binding.raggedOffsetQ
       || binding.raggedOffsetV != binding.raggedOffsetK
       || (binding.stats != NO_STATS && binding.raggedOffsetStats != binding.raggedOffsetQ))
    {
        return false;
    }
    const auto seqStrideMatches = [&](int64_t uid, int64_t mul) {
        const auto* tensor = findTensor(context, uid);
        return tensor != nullptr && tensor->strides() != nullptr
               && tensor->strides()->size() > SEQ_AXIS && mul == tensor->strides()->Get(SEQ_AXIS);
    };
    return seqStrideMatches(binding.q, binding.mulQ) && seqStrideMatches(binding.k, binding.mulK)
           && seqStrideMatches(binding.v, binding.mulV) && seqStrideMatches(binding.o, binding.mulO)
           && (binding.stats == NO_STATS || seqStrideMatches(binding.stats, binding.mulStats));
}

inline std::optional<BoundTokens>
    graphMatches(const MatchContext& context, bool servesF32, bool allowCuSeqLen = false)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return std::nullopt;
    }
    // The broad family's query-tile bound depends on the selected object. Here
    // only check that a row fits; the kernel matcher checks the actual tile
    // (or the whole plane for legacy objects).
    auto bound = flydslSdpaRdnaGraphMatchesFor(
        context, servesF32, BiasAccess::QUERY_TILE_SCALAR, allowCuSeqLen);
    if(!bound.has_value())
    {
        return std::nullopt;
    }
    // Both gfx1250 algorithms scale scores before the online maximum. Unlike
    // legacy RDNA, zero/negative/runtime scales never need a dummy bias object.
    (*bound)[std::string(ZERO_BIAS_TOKEN)] = int64_t{0};
    const auto binding = flydslSdpaRdnaBinding(*bound);
    if(!gfx1250PackedVarlenSupported(context, binding)
       || (binding.dropsOut() && binding.sink != NO_SINK))
    {
        return std::nullopt;
    }
    const std::array<int64_t, 3> outputs{binding.o, binding.stats, binding.rngDump};
    const std::array<int64_t, 15> inputs{binding.q,
                                         binding.k,
                                         binding.v,
                                         binding.bias,
                                         binding.sink,
                                         binding.seqLenQ,
                                         binding.seqLenKv,
                                         binding.raggedOffsetQ,
                                         binding.raggedOffsetK,
                                         binding.raggedOffsetV,
                                         binding.raggedOffsetO,
                                         binding.raggedOffsetStats,
                                         binding.dropoutSeed,
                                         binding.dropoutOffset,
                                         binding.scaleSource == ScaleSource::TENSOR ? binding.scale
                                                                                    : NO_BIAS};
    for(size_t i = 0; i < outputs.size(); ++i)
    {
        if(outputs[i] == NO_STATS)
        {
            continue;
        }
        for(const auto input : inputs)
        {
            if(outputs[i] == input)
            {
                return std::nullopt;
            }
        }
        for(size_t j = 0; j < i; ++j)
        {
            if(outputs[i] == outputs[j])
            {
                return std::nullopt;
            }
        }
    }
    const auto spansFit = [&context](const auto& uids) {
        for(const auto uid : uids)
        {
            const auto* tensor = uid == NO_BIAS ? nullptr : findTensor(context, uid);
            if(tensor != nullptr && !tensorSpanFits(*tensor))
            {
                return false;
            }
        }
        return true;
    };
    if(!spansFit(inputs) || !spansFit(outputs))
    {
        return std::nullopt;
    }
    return bound;
}

inline void validateBuffers(const FlydslSdpaRdnaBinding& binding,
                            const hipdnnPluginDeviceBuffer_t* buffers,
                            uint32_t count,
                            const PhiloxSources& philox = {})
{
    const auto aligned = [buffers, count](int64_t uid, size_t alignment) -> void* {
        if(uid == NO_BIAS)
        {
            return nullptr;
        }
        void* pointer = hipdnn_plugin_sdk::findDeviceBuffer(uid, buffers, count).ptr;
        if(pointer == nullptr || reinterpret_cast<uintptr_t>(pointer) % alignment != 0)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "flydsl_sdpa_gfx1250: unaligned or null operand");
        }
        return pointer;
    };
    const std::array<void*, 3> outputs{aligned(binding.o, VECTOR_BYTES),
                                       aligned(binding.stats, sizeof(float)),
                                       aligned(binding.rngDump, sizeof(float))};
    const std::array<void*, 11> inputs{
        aligned(binding.q, VECTOR_BYTES),
        aligned(binding.k, VECTOR_BYTES),
        aligned(binding.v, VECTOR_BYTES),
        aligned(binding.bias, VECTOR_BYTES),
        aligned(binding.sink,
                binding.sinkFloat ? sizeof(float) : static_cast<size_t>(BYTES_PER_ELEMENT)),
        aligned(binding.seqLenQ, sizeof(int32_t)),
        aligned(binding.seqLenKv, sizeof(int32_t)),
        aligned(binding.raggedOffsetQ, sizeof(int32_t)),
        aligned(binding.raggedOffsetK, sizeof(int32_t)),
        binding.dropsOut() && !philox.seedValue.has_value()
            ? aligned(binding.dropoutSeed, sizeof(uint64_t))
            : nullptr,
        binding.dropsOut() && !philox.offsetValue.has_value()
            ? aligned(binding.dropoutOffset, sizeof(uint64_t))
            : nullptr};
    for(size_t i = 0; i < outputs.size(); ++i)
    {
        if(outputs[i] == nullptr)
        {
            continue;
        }
        for(const auto input : inputs)
        {
            if(outputs[i] == input)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM, "flydsl_sdpa_gfx1250: output aliases an input");
            }
        }
        for(size_t j = 0; j < i; ++j)
        {
            if(outputs[i] == outputs[j])
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM, "flydsl_sdpa_gfx1250: outputs alias");
            }
        }
    }
}
} // namespace hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_gfx1250

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
