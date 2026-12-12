// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>
#include <memory>
#include <optional>

#include "core/Handle.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine
{

using Plan = hipdnn_plugin_sdk::IPlan<Handle>;
using MatchContext = hipdnn_plugin_sdk::ingestor::MatchContext;

std::optional<size_t> forwardWorkspace(const MatchContext& context, size_t cap);
std::unique_ptr<Plan> makeForwardPlan(const MatchContext& context, size_t cap);
std::unique_ptr<Plan>
    makeBackwardPlan(const Handle& handle, const MatchContext& context, size_t cap);
std::optional<size_t> shortMhaBackwardWorkspace(const MatchContext& context);
std::unique_ptr<Plan> makeShortMhaBackwardPlan(const MatchContext& context, size_t cap);

enum class BackwardTier
{
    GROUPED,
    ROW_DELTA,
    SCALAR,
    SINGLE_VISIBLE_KEY,
    PADDED_SINGLE_VISIBLE_KEY,
    SHORT_MHA
};
// A rocBLAS-free preview. Grouped is a preference, not a guarantee that
// rocBLAS's exact scratch requirement will fit the cap.
struct BackwardPreview
{
    BackwardTier preferredTier;
    size_t maxWorkspaceBytes;
};
std::optional<BackwardPreview> previewBackward(const MatchContext& context, size_t cap);
std::optional<size_t> fp32FallbackWorkspace(const MatchContext& context, size_t cap);
std::unique_ptr<Plan> makeFp32FallbackPlan(const MatchContext& context, size_t cap);

} // namespace hip_kernel_provider::gfx1250_sdpa_engine
