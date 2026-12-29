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
#include "engines/kernel_ingestor_engine/packs/Conv3dGroupedGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dGroupedNative.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_grouped
{

namespace
{

using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::PreparedDispatch;

constexpr uintptr_t ALIGNMENT = 16;

std::string_view engineName(Direction direction)
{
    switch(direction)
    {
    case Direction::DGRAD:
        return "hipkernel:Gfx950ConvDgradAot";
    case Direction::WGRAD:
        return "hipkernel:Gfx950ConvWgradAot";
    case Direction::FWD:
    default:
        return "hipkernel:Gfx950ConvFwdAot";
    }
}

[[noreturn]] void refuse(Direction direction, std::string_view message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        std::string(engineName(direction)) + " 3-D grouped dispatch " + std::string(message));
}

/// The 3-D problem @p bound holds when it is one of these packs'.
std::optional<Match3d> servedMatch(const BoundTokens& bound)
{
    auto match = conv_aot::match3dFromBound(bound);
    return match && conv_aot::servesGrouped3d(*match) ? match : std::nullopt;
}

std::optional<Instance> instanceOf(const KernelDefinition& kernel)
{
    const auto* label = conv_aot::KernelMetadata{kernel}.stringField("instance_id");
    return label == nullptr ? std::nullopt : parseInstance(*label);
}

/// The plan of @p kernel on @p match, when the copies it needs ship in the kernel's archive.
std::optional<Plan> kernelPlan(const Match3d& match, const KernelDefinition& kernel)
{
    const auto instance = instanceOf(kernel);
    auto plan = instance ? makePlan(*instance, match) : std::nullopt;
    if(!plan)
    {
        return std::nullopt;
    }
    const auto engine = engineName(match.direction);
    const auto archive = conv_aot::archiveOf(kernel);
    const bool copies
        = plan->tail ? conv_nchw::findTail(engine, archive, plan->staging, *plan->tail).has_value()
                     : conv_nchw::stagingVariants(engine, archive, plan->staging).has_value();
    return copies ? std::move(plan) : std::nullopt;
}

bool kernelMatches(const MatchContext& /*context*/,
                   const BoundTokens& bound,
                   const KernelDefinition& kernel)
{
    const auto match = servedMatch(bound);
    return match && kernelPlan(*match, kernel).has_value();
}

/// The forward direct kernels' signature, plus the two depths (dgrad runs the same kernels).
const std::vector<KernelArgument>& forwardSignature()
{
    static const auto s_signature = [] {
        auto arguments = conv_aot::directArguments(conv_aot::FWD_LEADING_KERNARG_NAMES,
                                                   conv_aot::DIRECT_KERNARG_NAMES);
        arguments.push_back({"p_Di", false});
        arguments.push_back({"p_Do", false});
        return conv_aot::kernelSignature(arguments);
    }();
    return s_signature;
}

const std::vector<KernelArgument>& wgradSignature()
{
    static const auto s_signature = [] {
        std::vector<conv_aot::ArgumentSpec> arguments{{"dY", true}, {"X", true}, {"dW", true}};
        for(const auto name : WGRAD_KERNARG_NAMES)
        {
            arguments.push_back({name, false});
        }
        return conv_aot::kernelSignature(arguments);
    }();
    return s_signature;
}

struct Prepared : PreparedDispatch
{
    Direction direction;
    Plan plan;
    IngestorKernelCode conv;
    std::vector<conv_nchw::PreparedTranspose> transposes;
    std::optional<conv_nchw::PreparedPrep> prep;
    std::optional<conv_nchw::PreparedTail> tail;

    Prepared(Direction direction_, Plan plan_, IngestorKernelCode conv_)
        : direction(direction_)
        , plan(std::move(plan_))
        , conv(std::move(conv_))
    {
    }
};

class DispatchHandler : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    /// @p loader must outlive the handler.
    DispatchHandler(const compilation::KpackKernelLoader& loader, Direction direction)
        : _loader(loader)
        , _direction(direction)
    {
    }

    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& bound,
                          const KernelDefinition& kernel) const override
    {
        const auto match = servedMatch(bound);
        const auto plan = match ? kernelPlan(*match, kernel) : std::nullopt;
        return plan ? static_cast<size_t>(plan->staging.workspaceBytes) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto match = servedMatch(bound);
        auto plan = match ? kernelPlan(*match, kernel) : std::nullopt;
        if(!plan || match->direction != _direction)
        {
            refuse(_direction, "got a graph or kernel outside its contract");
        }
        const bool wgrad = _direction == Direction::WGRAD;
        if(wgrad && context.deviceProperties.xcdCount > 0)
        {
            // The block order follows the device's XCDs; any count computes the same dW.
            plan->args.at(WGRAD_NUM_XCDS_ARG)
                = static_cast<int32_t>(context.deviceProperties.xcdCount);
        }
        auto conv = conv_aot::loadStepKernel(
            _loader, context, kernel, plan->conv, wgrad ? wgradSignature() : forwardSignature());
        auto prepared = std::make_unique<Prepared>(_direction, std::move(*plan), std::move(conv));
        const auto& staging = prepared->plan.staging;
        const auto engine = engineName(_direction);
        const auto archive = conv_aot::archiveOf(kernel);
        if(prepared->plan.tail)
        {
            prepared->tail = conv_nchw::prepareTail(
                _loader, context, engine, archive, staging, *prepared->plan.tail);
            if(!prepared->tail)
            {
                refuse(_direction, "has no fold kernel for the slabs");
            }
            return prepared;
        }
        prepared->transposes
            = conv_nchw::prepareTransposes(_loader, context, engine, archive, staging);
        prepared->prep = conv_nchw::preparePrep(_loader, context, engine, archive, staging, 0, {});
        return prepared;
    }

    void launch(const Handle& handle,
                const PreparedDispatch& preparedDispatch,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& prepared = dynamic_cast<const Prepared&>(preparedDispatch);
        const auto& plan = prepared.plan;
        if(deviceBuffers == nullptr)
        {
            refuse(_direction, "requires device buffers");
        }
        std::array<void*, 3> tensors{};
        std::array<uintptr_t, 3> addresses{};
        for(size_t i = 0; i < tensors.size(); ++i)
        {
            tensors[i]
                = hipdnn_plugin_sdk::findDeviceBuffer(plan.uids[i], deviceBuffers, numDeviceBuffers)
                      .ptr;
            addresses[i] = reinterpret_cast<uintptr_t>(tensors[i]);
            if(addresses[i] == 0 || addresses[i] % ALIGNMENT != 0)
            {
                refuse(_direction, "requires non-null device pointers aligned to 16 bytes");
            }
        }
        const auto scratch = reinterpret_cast<uintptr_t>(workspace);
        if(!conv_aot::bufferRangesDoNotOverlap(addresses, plan.bytes) || scratch == 0
           || scratch % ALIGNMENT != 0
           || !conv_aot::workspaceOverlapsNoTensor(
               addresses, plan.bytes, scratch, plan.staging.workspaceBytes))
        {
            refuse(_direction, "requires nonoverlapping tensors and an aligned workspace");
        }
        const auto stream = handle.getStream();
        if(prepared.prep)
        {
            conv_nchw::launchPrep(*prepared.prep, stream, tensors, workspace, nullptr, nullptr);
        }
        else
        {
            conv_nchw::launchInputTransposes(prepared.transposes, stream, tensors, workspace);
        }
        auto pointers = conv_nchw::kernelOperands(plan.staging, tensors, workspace);
        std::vector<void*> params;
        params.reserve(pointers.size() + plan.args.size());
        for(auto& pointer : pointers)
        {
            params.push_back(static_cast<void*>(&pointer));
        }
        for(const auto& value : plan.args)
        {
            params.push_back(const_cast<int32_t*>(&value));
        }
        prepared.conv.kernelForStream(stream).launchWithParams(stream, params.data());
        if(prepared.tail)
        {
            conv_nchw::launchTail(*prepared.tail, stream, workspace, tensors);
        }
        else
        {
            conv_nchw::launchOutputTransposes(prepared.transposes, stream, tensors, workspace);
        }
    }

private:
    const compilation::KpackKernelLoader& _loader;
    Direction _direction;
};

/// The handler of @p DIRECTION's pack over its engine's module cache.
template <Direction DIRECTION>
const DispatchHandler& dispatchHandler(compilation::KpackModuleCache& cache)
{
    static const compilation::KpackKernelLoader s_loader(cache);
    static const DispatchHandler s_handler(s_loader, DIRECTION);
    return s_handler;
}

} // namespace

void registerSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope, Direction direction)
{
    const auto add = [&scope](std::string_view name, const DispatchHandler& handler) {
        const auto prefix = "hipkernel.gfx950_conv3d_grouped_" + std::string(name);
        scope.add(prefix + ".kernel_match", &kernelMatches);
        scope.add(prefix + ".dispatch", &handler);
    };
    switch(direction)
    {
    case Direction::FWD:
        add("fwd", dispatchHandler<Direction::FWD>(gfx950ConvFwdAotKpackModuleCache()));
        break;
    case Direction::DGRAD:
        add("dgrad", dispatchHandler<Direction::DGRAD>(gfx950ConvDgradAotKpackModuleCache()));
        break;
    case Direction::WGRAD:
    default:
        add("wgrad", dispatchHandler<Direction::WGRAD>(gfx950ConvWgradAotKpackModuleCache()));
        break;
    }
}

std::optional<double> fallbackScore(const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto match = servedMatch(bound);
    if(!match)
    {
        return std::nullopt;
    }
    const auto instance = instanceOf(kernel);
    return instance && makePlan(*instance, *match) ? planScore(*instance) : -1.0;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_grouped

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
