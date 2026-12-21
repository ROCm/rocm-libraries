// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>
#include <memory>
#include <optional>

#include "core/Handle.hpp"

namespace hip_kernel_provider::compilation
{
class KpackProgram;
}

namespace hip_kernel_provider::gfx1250_sdpa_engine
{

using Plan = hipdnn_plugin_sdk::IPlan<Handle>;
using MatchContext = hipdnn_plugin_sdk::ingestor::MatchContext;

std::optional<size_t> forwardWorkspace(const MatchContext& context, size_t cap);

enum class ForwardModule
{
    SPLIT_KV,
    FP32_PREFIX,
};

std::optional<size_t> forwardWorkspaceForCandidate(const MatchContext& context,
                                                   ForwardModule module,
                                                   int splits,
                                                   size_t maxCap);
std::unique_ptr<Plan>
    makeForwardPlanForCandidate(const MatchContext& context,
                                ForwardModule module,
                                int splits,
                                size_t maxCap,
                                std::shared_ptr<const compilation::KpackProgram> program);
std::optional<size_t> shortMhaBackwardWorkspace(const MatchContext& context);
std::unique_ptr<Plan>
    makeShortMhaBackwardPlan(const MatchContext& context,
                             size_t cap,
                             std::shared_ptr<const compilation::KpackProgram> program);
bool matchSingleVisibleBackward(const MatchContext& context);
std::unique_ptr<Plan>
    makeSingleVisibleBackwardPlan(const MatchContext& context,
                                  std::shared_ptr<const compilation::KpackProgram> program);

enum class Fp32BackwardTier
{
    BIAS_PARTIALS,
    ROW_DELTA,
    SCALAR,
};
std::optional<size_t>
    fp32BackwardWorkspaceForTier(const MatchContext& context, Fp32BackwardTier tier, size_t maxCap);

enum class BackwardTier
{
    ROW_DELTA,
    SCALAR,
    SINGLE_VISIBLE_KEY,
    PADDED_SINGLE_VISIBLE_KEY,
    SHORT_MHA
};
// Preview of the pure-HIP backward tiers.
struct BackwardPreview
{
    BackwardTier preferredTier;
    size_t maxWorkspaceBytes;
};
std::optional<BackwardPreview> previewBackward(const MatchContext& context, size_t cap);
std::optional<size_t> fp32FallbackWorkspace(const MatchContext& context, size_t cap);
std::unique_ptr<Plan>
    makeFp32FallbackPlan(const MatchContext& context,
                         size_t cap,
                         std::shared_ptr<const compilation::KpackProgram> program);

} // namespace hip_kernel_provider::gfx1250_sdpa_engine
