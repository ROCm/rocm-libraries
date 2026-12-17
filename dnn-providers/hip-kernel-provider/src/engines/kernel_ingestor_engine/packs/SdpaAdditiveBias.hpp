// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"

/**
 * @file SdpaAdditiveBias.hpp
 * @brief The additive-bias layout rule every ingestor SDPA pack shares: which hipDNN
 *        attn_mask tensors the rocKE attention kernels can read, and the three runtime
 *        strides they read it with.
 *
 * hipDNN's attn_mask is an additive bias on the scaled scores. The kernels read it as
 * [B|1, Hq|1, Sq|1, Skv] with a unit-stride key axis, indexed by the query head, through
 * one runtime stride per leading axis. The rule, one place for every pack:
 *
 * - The tensor is a rank-4 graph operand with positive extents, not virtual, not ragged and
 *   not pass-by-value.
 * - The key extent is Skv, and a unit stride along it unless Skv is 1 (a single key is
 *   never stepped along).
 * - Each leading axis has extent 1 or the problem's extent. An extent-1 axis broadcasts:
 *   its stride is ignored, whatever its value, and the kernel is given 0. A full axis has
 *   a stride of at least 0.
 * - The largest element index the launch reaches, (Skv - 1) plus (extent - 1) * stride for
 *   each full axis, is at most the caller's limit. Past it the bias is too big for the
 *   kernel's 32-bit addressing, which is a size limit and not a malformed layout.
 *
 * The element type stays with the caller (the dense packs read FP32; the RDNA packs read
 * FP32 or the Q dtype), and so does the limit: a kernel that addresses the bias in 32-bit
 * element offsets takes MAX_BIAS_INDEX; one that scales the offset into 32-bit byte offsets
 * takes maxBiasIndexForByteOffsets(elementBytes). rocKE states the same rule in
 * kernels/common/_attention_additive_bias.py (additive_bias_layout_strides), and
 * src/tests/fixtures/additive_bias_layout_cases.json runs one case list against both.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::sdpa_graph
{

/// The largest bias element index a launch may reach when the kernel takes each stride as an
/// int32_t and addresses the bias with 32-bit element offsets. rocKE states the same bound as
/// ADDITIVE_BIAS_INDEX_LIMIT (an exclusive 2^31) in kernels/common/_attention_additive_bias.py;
/// test_registry_regeneration.py ties the two.
inline constexpr int64_t MAX_BIAS_INDEX = std::numeric_limits<int32_t>::max();

/// The largest element index a kernel may reach when it scales a 32-bit element offset into a
/// 32-bit byte offset: the bias's byte extent, (index + 1) * elementBytes, must fit an int32_t.
constexpr int64_t maxBiasIndexForByteOffsets(int64_t elementBytes)
{
    return MAX_BIAS_INDEX / elementBytes - 1;
}

/// The problem extents the bias is read against.
struct AdditiveBiasExtents
{
    int64_t batch = 0;
    int64_t numQueryHeads = 0;
    int64_t seqLenQ = 0;
    int64_t seqLenKv = 0;
};

/// The largest bias element index a launch reaches: (seqLenKv - 1) plus, for each leading
/// axis, (extent - 1) * stride, with the problem's batch, query-head and query-row extents.
/// nullopt when a product or the sum overflows int64_t.
///
/// Not checkedProduct: that one refuses a non-positive factor, and a broadcast axis has a
/// zero stride (and an extent of 1 makes the other factor zero), both legitimate here.
inline std::optional<int64_t> largestAdditiveBiasIndex(const AdditiveBiasExtents& extents,
                                                       const std::array<int64_t, 3>& strides)
{
    const std::array<int64_t, 3> leading{extents.batch, extents.numQueryHeads, extents.seqLenQ};
    int64_t largest = extents.seqLenKv - 1;
    for(size_t axis = 0; axis < leading.size(); ++axis)
    {
        int64_t reach = 0;
        if(__builtin_mul_overflow(leading[axis] - 1, strides[axis], &reach)
           || __builtin_add_overflow(largest, reach, &largest))
        {
            return std::nullopt;
        }
    }
    return largest;
}

/// Why a bias was refused.
enum class AdditiveBiasRefusal
{
    NONE, ///< Accepted.
    OPERAND, ///< Not a well-formed graph operand (see the rule above).
    KEY_AXIS, ///< The key extent is not Skv, or its stride is not 1 with Skv > 1.
    LEADING_AXIS, ///< A leading axis has a bad extent, or a full axis a negative stride.
    SIZE_LIMIT, ///< The launch reaches past the caller's element-index limit.
};

/// The result of readAdditiveBiasLayout().
struct AdditiveBiasLayout
{
    /// The batch, query-head and query-row strides the kernel is launched with; 0 on a
    /// broadcast axis. Valid when refusal is NONE.
    std::array<int32_t, 3> strides{0, 0, 0};
    AdditiveBiasRefusal refusal = AdditiveBiasRefusal::NONE;
    /// The leading axis (0..2) that LEADING_AXIS names.
    uint32_t axis = 0;

    bool accepted() const
    {
        return refusal == AdditiveBiasRefusal::NONE;
    }
};

/**
 * @brief The strides the kernel reads @p tensor with, or why it cannot.
 *
 * Applies the rule in this file's header comment, over an UNVALIDATED graph: @p tensor may
 * be null. @p maxIndex is the caller's limit on the largest element index the launch
 * reaches (inclusive); it must be at most MAX_BIAS_INDEX, which is what makes narrowing the
 * strides to int32_t safe (a full axis's stride never exceeds the reach). The element type
 * is not checked.
 */
inline AdditiveBiasLayout readAdditiveBiasLayout(const data_objects::TensorAttributes* tensor,
                                                 const AdditiveBiasExtents& extents,
                                                 int64_t maxIndex)
{
    maxIndex = std::min(maxIndex, MAX_BIAS_INDEX); // keeps the int32 narrowing below safe
    AdditiveBiasLayout layout;
    const auto refuse = [&layout](AdditiveBiasRefusal refusal, uint32_t axis = 0) {
        layout.refusal = refusal;
        layout.axis = axis;
        return layout;
    };

    if(tensor == nullptr || !isWellFormedOperand(*tensor)
       || tensor->ragged_offset_tensor_uid().has_value())
    {
        return refuse(AdditiveBiasRefusal::OPERAND);
    }
    const auto* dims = tensor->dims();
    const auto* strides = tensor->strides();
    if(dims->Get(HEAD_SIZE_AXIS) != extents.seqLenKv
       || (extents.seqLenKv > 1 && strides->Get(HEAD_SIZE_AXIS) != 1))
    {
        return refuse(AdditiveBiasRefusal::KEY_AXIS);
    }

    const std::array<int64_t, 3> leading{extents.batch, extents.numQueryHeads, extents.seqLenQ};
    std::array<int64_t, 3> launched{0, 0, 0};
    for(uint32_t axis = 0; axis < leading.size(); ++axis)
    {
        const int64_t extent = dims->Get(axis);
        if(extent == 1)
        {
            continue; // broadcasts: the stride is never stepped along, so any value is fine
        }
        if(extent != leading[axis] || strides->Get(axis) < 0)
        {
            return refuse(AdditiveBiasRefusal::LEADING_AXIS, axis);
        }
        launched[axis] = strides->Get(axis);
    }

    const auto largest = largestAdditiveBiasIndex(extents, launched);
    if(!largest.has_value() || *largest > maxIndex)
    {
        return refuse(AdditiveBiasRefusal::SIZE_LIMIT);
    }
    for(size_t axis = 0; axis < launched.size(); ++axis)
    {
        layout.strides[axis] = static_cast<int32_t>(launched[axis]);
    }
    return layout;
}

/// The stable decline cause (see DeclinedBy) of a refused bias: "size_limit" for a bias
/// that is too big, "attn_mask" for one the kernels cannot read.
inline std::string_view additiveBiasCause(AdditiveBiasRefusal refusal)
{
    return refusal == AdditiveBiasRefusal::SIZE_LIMIT ? "size_limit" : "attn_mask";
}

/// The reason line for a refused bias. Builds a string, so call it only inside
/// HIPDNN_PLUGIN_LOG_INFO's argument (see "Decline logging" in SdpaGraphMatch.hpp).
/// @p uid is the attn_mask tensor's uid; @p tensor may be null.
inline std::string describeAdditiveBiasRefusal(const AdditiveBiasLayout& layout,
                                               int64_t uid,
                                               const data_objects::TensorAttributes* tensor,
                                               const AdditiveBiasExtents& extents,
                                               int64_t maxIndex)
{
    std::ostringstream out;
    if(layout.refusal == AdditiveBiasRefusal::OPERAND)
    {
        out << "the attn_mask tensor (uid " << uid
            << ") must be a rank-4 tensor in the graph with positive extents, not virtual, "
               "not ragged and not pass-by-value";
    }
    else if(layout.refusal == AdditiveBiasRefusal::KEY_AXIS)
    {
        out << describeOperand("attn_mask", *tensor)
            << " must be rank-4 [B|1, Hq|1, Sq|1, Skv] with Skv = " << extents.seqLenKv
            << " at unit stride";
    }
    else if(layout.refusal == AdditiveBiasRefusal::LEADING_AXIS)
    {
        const std::array<int64_t, 3> leading{extents.batch, extents.numQueryHeads, extents.seqLenQ};
        out << describeOperand("attn_mask", *tensor) << " axis " << layout.axis
            << " must have extent 1 or " << leading[layout.axis]
            << " and, when it is not 1, a stride of at least 0";
    }
    else if(layout.refusal == AdditiveBiasRefusal::SIZE_LIMIT)
    {
        out << describeOperand("attn_mask", *tensor) << " reaches an element index past "
            << maxIndex << "; the kernel addresses the bias with 32-bit offsets";
    }
    return out.str();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::sdpa_graph
