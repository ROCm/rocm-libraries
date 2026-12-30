// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dIgGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dIgNative.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_ig
{

namespace
{

using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::PreparedDispatch;

constexpr std::string_view ENGINE_NAME = "hipkernel:Gfx950ConvFwdAot";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.gfx950_conv3d_ig_fwd.dispatch";
constexpr uintptr_t ALIGNMENT = 16;

[[noreturn]] void refuse(std::string_view message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        std::string(ENGINE_NAME) + " 3-D implicit-GEMM dispatch " + std::string(message));
}

/// Whether @p kernel is one of the pack's: its label starts as no other pack's does.
bool isPackKernel(const KernelDefinition& kernel)
{
    const auto* label = conv_aot::KernelMetadata{kernel}.stringField("instance_id");
    return label != nullptr && label->rfind(LABEL_PREFIX, 0) == 0;
}

/// The 3-D problem @p bound holds when it is one of this pack's.
std::optional<conv_aot::Match3d> servedMatch(const BoundTokens& bound)
{
    auto match = conv_aot::match3dFromBound(bound);
    return match && match->direction == conv_aot::Direction::FWD && conv_aot::servesDense3d(*match)
               ? match
               : std::nullopt;
}

std::optional<Plan> kernelPlan(const conv_aot::Match3d& match, const KernelDefinition& kernel)
{
    const conv_aot::KernelMetadata metadata{kernel};
    const auto* label = metadata.stringField("instance_id");
    const auto* dtype = metadata.stringField("dtype");
    const auto instance = label == nullptr ? std::nullopt : parseInstance(*label);
    if(!instance || dtype == nullptr || *dtype != conv_aot::dtypeName(match.dtype))
    {
        return std::nullopt;
    }
    return makePlan(*instance, match.problem);
}

struct Prepared : PreparedDispatch
{
    std::array<int64_t, 3> uids; ///< X, W, Y
    std::array<int64_t, 3> graphBytes;
    std::vector<int32_t> values;
    IngestorKernelCode code;

    Prepared(std::array<int64_t, 3> uids_, const Plan& plan, IngestorKernelCode code_)
        : uids(uids_)
        , graphBytes(plan.graphBytes)
        , code(std::move(code_))
    {
        for(const auto& argument : plan.arguments)
        {
            values.push_back(static_cast<int32_t>(argument.value));
        }
    }
};

class DispatchHandler : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    /// @p loader must outlive the handler.
    explicit DispatchHandler(const compilation::KpackKernelLoader& loader)
        : _loader(loader)
    {
    }

    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto match = servedMatch(bound);
        const auto plan = match ? kernelPlan(*match, kernel) : std::nullopt;
        if(!plan)
        {
            refuse("got a graph or kernel outside its contract");
        }
        std::vector<conv_aot::ArgumentSpec> arguments{{"A", true}, {"B", true}, {"D", true}};
        for(const auto& argument : plan->arguments)
        {
            arguments.push_back({argument.name, false});
        }
        return std::make_unique<Prepared>(
            match->uids,
            *plan,
            conv_aot::loadStepKernel(
                _loader, context, kernel, plan->launch, conv_aot::kernelSignature(arguments)));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& preparedDispatch,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& prepared = dynamic_cast<const Prepared&>(preparedDispatch);
        if(deviceBuffers == nullptr)
        {
            refuse("requires device buffers");
        }
        std::array<void*, 3> tensors{};
        std::array<uintptr_t, 3> addresses{};
        for(size_t i = 0; i < tensors.size(); ++i)
        {
            tensors[i] = hipdnn_plugin_sdk::findDeviceBuffer(
                             prepared.uids[i], deviceBuffers, numDeviceBuffers)
                             .ptr;
            addresses[i] = reinterpret_cast<uintptr_t>(tensors[i]);
            if(addresses[i] == 0 || addresses[i] % ALIGNMENT != 0)
            {
                refuse("requires non-null device pointers aligned to 16 bytes");
            }
        }
        if(!conv_aot::bufferRangesDoNotOverlap(addresses, prepared.graphBytes))
        {
            refuse("requires nonoverlapping input, weight, and output storage");
        }
        std::vector<void*> params;
        params.reserve(tensors.size() + prepared.values.size());
        for(auto& tensor : tensors)
        {
            params.push_back(static_cast<void*>(&tensor));
        }
        for(const auto& value : prepared.values)
        {
            params.push_back(const_cast<int32_t*>(&value));
        }
        const auto stream = handle.getStream();
        prepared.code.kernelForStream(stream).launchWithParams(stream, params.data());
    }

private:
    const compilation::KpackKernelLoader& _loader;
};

} // namespace

void registerFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const compilation::KpackKernelLoader s_loader(gfx950ConvFwdAotKpackModuleCache());
    static const DispatchHandler s_handler(s_loader);
    scope.add(std::string(DISPATCH_SYMBOL), &s_handler);
}

std::optional<bool> admission(const BoundTokens& bound, const KernelDefinition& kernel)
{
    if(!isPackKernel(kernel))
    {
        return std::nullopt;
    }
    const auto match = servedMatch(bound);
    return match && kernelPlan(*match, kernel).has_value();
}

std::optional<double> fallbackScore(const BoundTokens& bound, const KernelDefinition& kernel)
{
    if(!isPackKernel(kernel))
    {
        return std::nullopt;
    }
    const auto match = servedMatch(bound);
    const auto plan = match ? kernelPlan(*match, kernel) : std::nullopt;
    return plan ? 1.0 / (1.0 + plan->cost / 1.0e6) : -1.0;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_ig

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
