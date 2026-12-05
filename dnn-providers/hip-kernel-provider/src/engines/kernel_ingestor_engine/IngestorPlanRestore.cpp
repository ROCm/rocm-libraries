// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/kernel_ingestor_engine/IngestorPlanRestore.hpp"

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <string>
#include <string_view>
#include <utility>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>

#include "engines/kernel_ingestor_engine/CodeObjectTarget.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/RestoredIngestorPlan.hpp"
#include "engines/kernel_ingestor_engine/SlottedDispatchSerialization.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanCodec.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanHeader.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanPayload.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{

namespace
{

using serialization::IngestorPlanRefusal;

namespace sdk = hipdnn_plugin_sdk::ingestor;

class RestoredSlotProgram final : public hipdnn_plugin_sdk::IPlan<Handle>
{
public:
    struct Stage
    {
        const sdk::IKernelDispatchHandler<Handle>* handler = nullptr;
        std::unique_ptr<sdk::PreparedDispatch> prepared;
    };
    static constexpr std::array<std::string_view, 3> SLOT_NAMES{"prep", "dkdv", "dq"};

    RestoredSlotProgram(std::array<Stage, SLOT_NAMES.size()> stages, size_t workspaceBytes)
        : _stages(std::move(stages))
        , _workspaceBytes(workspaceBytes)
    {
    }

    size_t getWorkspaceSize(const Handle&) const override
    {
        return _workspaceBytes;
    }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* buffers,
                 uint32_t numBuffers,
                 void* workspace) const override
    {
        if(_workspaceBytes != 0 && workspace == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INVALID_VALUE, "restored split backward requires workspace");
        }
        for(const auto& stage : _stages)
        {
            stage.handler->launch(handle, *stage.prepared, buffers, numBuffers, workspace);
        }
    }

private:
    std::array<Stage, SLOT_NAMES.size()> _stages;
    size_t _workspaceBytes;
};

std::unique_ptr<hipdnn_plugin_sdk::IPlan<Handle>>
    restoreSlotProgram(const uint8_t* data,
                       size_t size,
                       const Handle& handle,
                       const sdk::IDeviceResolver<Handle>& resolver)
{
    auto payload = serialization::decodeSlotProgram(data, size);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(payload.graph.data(),
                                                                           payload.graph.size());
    if(!graph.isValid())
    {
        serialization::refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                                          "invalid graph in saved slot program");
    }
    const auto device = resolver.deviceId(handle);
    if(device < 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "cannot resolve device for saved slot program");
    }
    const auto& props = resolver.deviceProperties(device);
    const sdk::MatchContext context{graph, device, props};
    constexpr auto& names = RestoredSlotProgram::SLOT_NAMES;
    if(payload.stages.size() != names.size())
    {
        serialization::refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE,
                                          "saved split backward requires exactly three slots");
    }

    registerNativeIngestorSymbols();
    std::array<const ISlottedDispatchSerialization*, names.size()> dispatches;
    std::array<RestoredSlotProgram::Stage, names.size()> stages;
    for(size_t i = 0; i < names.size(); ++i)
    {
        const auto& stage = payload.stages[i];
        auto& restored = stages[i];
        restored.handler = sdk::DispatchRegistry<Handle>::tryResolve(stage.dispatch.dispatchSymbol);
        dispatches[i] = dynamic_cast<const ISlottedDispatchSerialization*>(restored.handler);
        if(dispatches[i] == nullptr || stage.name != names[i]
           || dispatches[i]->savedSlotName() != names[i])
        {
            serialization::refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE,
                                              "saved split backward slot or dispatch out of order");
        }
        for(const auto& launch : stage.launches)
        {
            const auto& code = launch.second;
            if(!isCodeObjectTargetCompatible(code.sourceKind, code.target, props.gcnArchName))
            {
                serialization::refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE,
                                                  "saved slot code target does not match device");
            }
        }
    }
    for(size_t i = 0; i < names.size(); ++i)
    {
        if(dispatches[i]->alignedSharedBytes(context) != payload.alignedSharedBytes)
        {
            serialization::refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE,
                                              "saved shared workspace does not match the graph");
        }
        stages[i].prepared = dispatches[i]->restoreSlot(context, std::move(payload.stages[i]));
    }
    return std::make_unique<RestoredSlotProgram>(std::move(stages), payload.workspaceBytes);
}

} // namespace

std::unique_ptr<hipdnn_plugin_sdk::IPlan<Handle>>
    restoreIngestorPlan(const uint8_t* data,
                        size_t size,
                        const Handle& handle,
                        const IngestorPlanRestoreEnvironment& environment)
{
    if(environment.deviceResolver == nullptr)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "an ingestor plan restore needs a device resolver");
    }

    if(serialization::decodeIngestorPlanHeader(data, size).kind
       == serialization::IngestorPlanKind::SLOT_PROGRAM)
    {
        return restoreSlotProgram(data, size, handle, *environment.deviceResolver);
    }

    // Header, body digest, verifier and field structure.
    serialization::IngestorPlanPayload payload = serialization::decodeIngestorPlan(data, size);
    const std::string kernel
        = "saved kernel " + hipdnn_plugin_sdk::ingestor::toString(payload.kernelDescriptorId);
    const std::string dispatch = serialization::ingestorPlanMessageText(payload.dispatchSymbol);

    const auto deviceOrdinal = environment.deviceResolver->deviceId(handle);
    if(deviceOrdinal < 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "cannot resolve the handle's device to restore " + kernel);
    }

    const std::string deviceArch
        = environment.deviceResolver->deviceProperties(deviceOrdinal).gcnArchName;
    if(!isCodeObjectTargetCompatible(payload.sourceKind, payload.target, deviceArch))
    {
        serialization::refuseIngestorPlan(
            IngestorPlanRefusal::INCOMPATIBLE,
            kernel + " holds a " + hipdnn_plugin_sdk::ingestor::toString(payload.sourceKind)
                + " plan saved for '" + payload.target + "', which cannot run on device "
                + std::to_string(deviceOrdinal) + " ('" + deviceArch + "')");
    }

    // Registration is idempotent. It makes the dispatch names resolvable whichever entry
    // point ran first.
    registerNativeIngestorSymbols();
    const auto* handler
        = hipdnn_plugin_sdk::ingestor::DispatchRegistry<Handle>::tryResolve(payload.dispatchSymbol);
    if(handler == nullptr)
    {
        serialization::refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE,
                                          "no dispatch handler is registered under '" + dispatch
                                              + "', which " + kernel + " names");
    }

    hipdnn_plugin_sdk::ingestor::SavedLaunchInputs inputs;
    inputs.dispatchSymbol = payload.dispatchSymbol;
    inputs.values = std::move(payload.launchValues);

    hipdnn_plugin_sdk::ingestor::SavedKernelCode code;
    code.kernelId = payload.kernelDescriptorId;
    code.sourceKind = payload.sourceKind;
    code.symbol = std::move(payload.symbol);
    code.target = std::move(payload.target);
    code.sha256 = std::move(payload.sha256);
    code.recordedSignature = std::move(payload.recordedSignature);
    code.codeObject = std::move(payload.codeObject);

    // The recorded signature, the launch values and the module load.
    auto prepared = handler->restoreLaunch(inputs, std::move(code), deviceOrdinal);
    if(prepared == nullptr)
    {
        serialization::refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE,
                                          "the dispatch handler registered under '" + dispatch
                                              + "' does not support restoring " + kernel);
    }

    return std::make_unique<RestoredIngestorPlan<Handle>>(
        *handler,
        std::move(prepared),
        static_cast<size_t>(payload.workspaceBytes),
        kernel + " (dispatch '" + dispatch + "')");
}

std::unique_ptr<hipdnn_plugin_sdk::IPlan<Handle>>
    restoreIngestorPlan(const uint8_t* data, size_t size, const Handle& handle)
{
    IngestorPlanRestoreEnvironment environment;
    environment.deviceResolver = &deviceResolver();
    return restoreIngestorPlan(data, size, handle, environment);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
