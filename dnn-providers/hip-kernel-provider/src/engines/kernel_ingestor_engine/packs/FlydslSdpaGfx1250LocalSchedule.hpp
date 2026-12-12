// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaShared.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_local_schedule
{
using namespace flydsl_sdpa;

// Staged catalogs alone opt in. No shape field is added to the shipped schemas.
inline const std::string SHAPE_FIELD = "gfx1250_local_schedule_shape";

// Four entries are the original BF16 BSHD profile. New profiles must opt in with a fifth entry.
enum class Profile : int64_t
{
    LEGACY_BF16_BSHD = 0,
    FWD_BF16_BHSD = 1,
    BWD_FP16_BSHD = 2,
    FWD_BF16_CAUSAL_GQA_BSHD = 3,
    BWD_BF16_RECT_BSHD = 4,
    FWD_FP32_WIDE_BSHD = 5,
    FWD_FP32_WIDE_QGROUP32_BSHD = 6,
    FWD_FP32_MATERIALIZED_BSHD = 7,
    FWD_FP32_MATERIALIZED_SPLIT_BSHD = 8,
    BWD_FP32_SHORT_BSHD = 9,
};

inline const MetadataValue* shapeOf(const KernelDefinition& kernel)
{
    const auto it = kernel.metadata.find(SHAPE_FIELD);
    if(it == kernel.metadata.end())
    {
        return nullptr;
    }
    const auto* shape = std::get_if<std::vector<int64_t>>(&it->second);
    return shape != nullptr && shape->empty() ? nullptr : &it->second;
}

inline bool matchesShape(const MetadataValue& value,
                         int64_t seqQ,
                         int64_t seqKv,
                         int64_t width,
                         bool causal,
                         Profile profile = Profile::LEGACY_BF16_BSHD)
{
    const auto* shape = std::get_if<std::vector<int64_t>>(&value);
    const bool legacy = profile == Profile::LEGACY_BF16_BSHD;
    return shape != nullptr && shape->size() == (legacy ? 4U : 5U) && (*shape)[0] == seqQ
           && (*shape)[1] == seqKv && (*shape)[2] == width
           && (*shape)[3] == static_cast<int64_t>(causal)
           && (legacy || (*shape)[4] == static_cast<int64_t>(profile));
}

// BSHD data and BSH1 statistics. Ignore the stride of a unit axis; it is not stepped.
inline bool matchesOperand(const MatchContext& context,
                           int64_t uid,
                           int64_t heads,
                           int64_t seq,
                           int64_t width,
                           data_objects::DataType dtype = data_objects::DataType::BFLOAT16)
{
    const auto* tensor = findTensor(context, uid);
    if(tensor == nullptr || tensor->ragged_offset_tensor_uid().has_value()
       || tensor->data_type() != dtype || tensor->dims() == nullptr || tensor->strides() == nullptr
       || tensor->dims()->size() != SDPA_RANK || tensor->strides()->size() != SDPA_RANK)
    {
        return false;
    }
    const auto& dims = *tensor->dims();
    const auto& strides = *tensor->strides();
    return dims.Get(BATCH_AXIS) == 1 && dims.Get(HEAD_AXIS) == heads && dims.Get(SEQ_AXIS) == seq
           && dims.Get(HEAD_DIM_AXIS) == width && strides.Get(HEAD_AXIS) == width
           && strides.Get(SEQ_AXIS) == heads * width
           && (width == 1 || strides.Get(HEAD_DIM_AXIS) == 1);
}

// Dense BHSD data and BHSD statistics; all but the statistics' last axis are stepped.
inline bool matchesBhsdOperand(const MatchContext& context,
                               int64_t uid,
                               int64_t heads,
                               int64_t width,
                               data_objects::DataType dtype = data_objects::DataType::BFLOAT16)
{
    constexpr int64_t BATCH = 4;
    constexpr int64_t SEQ = 2048;
    const auto* tensor = findTensor(context, uid);
    if(tensor == nullptr || tensor->ragged_offset_tensor_uid().has_value()
       || tensor->data_type() != dtype || tensor->dims() == nullptr || tensor->strides() == nullptr
       || tensor->dims()->size() != SDPA_RANK || tensor->strides()->size() != SDPA_RANK)
    {
        return false;
    }
    const auto& dims = *tensor->dims();
    const auto& strides = *tensor->strides();
    return dims.Get(BATCH_AXIS) == BATCH && dims.Get(HEAD_AXIS) == heads
           && dims.Get(SEQ_AXIS) == SEQ && dims.Get(HEAD_DIM_AXIS) == width
           && strides.Get(BATCH_AXIS) == heads * SEQ * width
           && strides.Get(HEAD_AXIS) == SEQ * width && strides.Get(SEQ_AXIS) == width
           && (width == 1 || strides.Get(HEAD_DIM_AXIS) == 1);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_local_schedule
