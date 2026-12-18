// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <memory>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/serialization/IngestorPlanPayload.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{

inline constexpr std::string_view SDPA_BWD_DECODE_SLOT = "decode";

/// Provider-side extension for a slot that may own more than one device launch.
/// Restore uses saved code, not descriptor discovery or kernel ranking.
class ISlottedDispatchSerialization
{
public:
    virtual ~ISlottedDispatchSerialization() = default;

    virtual std::string_view savedSlotName() const = 0;

    virtual serialization::SlotStagePayload
        captureSlot(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                    const hipdnn_plugin_sdk::ingestor::PreparedDispatch& prepared,
                    size_t scratchBytes) const
        = 0;

    virtual std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch>
        restoreSlot(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                    serialization::SlotStagePayload stage) const
        = 0;

    virtual size_t
        alignedSharedBytes(const hipdnn_plugin_sdk::ingestor::MatchContext& context) const
        = 0;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
