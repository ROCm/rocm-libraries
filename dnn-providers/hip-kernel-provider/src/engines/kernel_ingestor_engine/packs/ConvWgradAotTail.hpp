// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"

/// How hipkernel:Gfx950ConvWgradAot's two-stage reduce fuses into dW's NCHW tail
/// (ConvNchwTail), and when a ws-store plan may drop its workspace zero fill because of it.
/// The engine (ConvWgradAotNative.cpp) decides both here, so its matcher, its prepare() and
/// the host tests read one rule.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_aot
{

/// The NCHW tail source of @p plan's last step when that step is the two-stage reduce and
/// @p staging fuses its fold with dW's transpose (conv_nchw::wgradFoldTailSource); a
/// ws-store plan's tail folds only the plan.wsStoreSlabs slabs Stage 1 wrote.
inline std::optional<conv_nchw::TailSource> reduceTailSource(const Plan& plan,
                                                             const conv_nchw::Staging& staging,
                                                             int64_t reduceWsReplicas,
                                                             const std::string& dtype)
{
    if(plan.steps.empty() || plan.steps.back().kernel != PlanKernel::HELPER_REDUCE
       || plan.steps.back().abi != Abi::WGRAD_REDUCE || plan.steps.back().values.size() != 5
       || reduceWsReplicas <= 0)
    {
        return std::nullopt;
    }
    const auto& values = plan.steps.back().values;
    auto source = conv_nchw::wgradFoldTailSource(
        staging, reduceWsReplicas, values[0], values[1], values[4], dtype == "bf16");
    if(source && plan.wsStoreSlabs > 0)
    {
        source->slabs = plan.wsStoreSlabs;
    }
    return source;
}

/// Whether @p plan is a ws-store plan whose reduce runs as dW's NCHW tail in @p engine's
/// @p archive: the tail folds only the plan.wsStoreSlabs slabs Stage 1 wrote whole, so the
/// workspace needs no zero fill. The check is conv_nchw::findTail, the one prepareTail runs:
/// when the archive ships no ConvNchwTail, or planTail refuses dW (past TAIL_MAX_ELEMENTS,
/// or its partials past TAIL_MAX_PARTIALS), the plain reduce folds every one of the
/// workspace's replicas and the slabs Stage 1 did not write must read zero.
inline bool wsStoreFoldTail(const Plan& plan,
                            const conv_nchw::Staging& staging,
                            int64_t reduceWsReplicas,
                            const std::string& dtype,
                            std::string_view engine,
                            const std::string& archive)
{
    if(plan.wsStoreSlabs <= 0)
    {
        return false;
    }
    const auto source = reduceTailSource(plan, staging, reduceWsReplicas, dtype);
    return source && conv_nchw::findTail(engine, archive, staging, *source).has_value();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_aot
