// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dGroupedGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dGroupedNative.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dGroupedNcdhwGeometry.hpp"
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

/// The engines that ship these packs, one per direction on each architecture.
enum class Arch
{
    GFX950,
    GFX942,
};

std::string_view engineName(Arch arch, Direction direction)
{
    const bool gfx942 = arch == Arch::GFX942;
    switch(direction)
    {
    case Direction::DGRAD:
        return gfx942 ? "hipkernel:Gfx942ConvDgradAot" : "hipkernel:Gfx950ConvDgradAot";
    case Direction::WGRAD:
        return gfx942 ? "hipkernel:Gfx942ConvWgradAot" : "hipkernel:Gfx950ConvWgradAot";
    case Direction::FWD:
    default:
        return gfx942 ? "hipkernel:Gfx942ConvFwdAot" : "hipkernel:Gfx950ConvFwdAot";
    }
}

/// The architecture @p kernel's descriptor names.
Arch archOf(const KernelDefinition& kernel)
{
    return std::find(kernel.arch.begin(), kernel.arch.end(), "gfx942") != kernel.arch.end()
               ? Arch::GFX942
               : Arch::GFX950;
}

[[noreturn]] void refuse(std::string_view engine, std::string_view message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   std::string(engine) + " 3-D grouped dispatch "
                                                       + std::string(message));
}

/// The 3-D problem @p bound holds when it is one of these packs'.
std::optional<Match3d> servedMatch(const BoundTokens& bound)
{
    auto match = conv_aot::match3dFromBound(bound);
    return match && conv_aot::servesGrouped3d(*match) ? match : std::nullopt;
}

/// An instance of either pack: one that works on copies, or on the graph's own tensors.
using AnyInstance = std::variant<Instance, NcdhwInstance>;

std::optional<AnyInstance> instanceOf(const KernelDefinition& kernel)
{
    const auto* label = conv_aot::KernelMetadata{kernel}.stringField("instance_id");
    if(label == nullptr)
    {
        return std::nullopt;
    }
    if(auto staged = parseInstance(*label))
    {
        return AnyInstance(*staged);
    }
    const auto ncdhw = parseNcdhwInstance(*label);
    return ncdhw ? std::optional<AnyInstance>(*ncdhw) : std::nullopt;
}

std::optional<Plan> planOf(const AnyInstance& instance, const Match3d& match)
{
    return std::visit([&match](const auto& s) { return makePlan(s, match); }, instance);
}

/// The plan of @p kernel on @p match, when the copies it needs ship in the kernel's archive.
std::optional<Plan> kernelPlan(const Match3d& match, const KernelDefinition& kernel)
{
    const auto instance = instanceOf(kernel);
    auto plan = instance ? planOf(*instance, match) : std::nullopt;
    if(!plan || (!plan->tail && plan->staging.operands.empty()))
    {
        return plan;
    }
    const auto engine = engineName(archOf(kernel), match.direction);
    const auto archive = conv_aot::archiveOf(kernel);
    const bool copies
        = plan->tail ? conv_nchw::findTail(engine, archive, plan->staging, *plan->tail).has_value()
                     : conv_nchw::stagingVariants(engine, archive, plan->staging).has_value();
    return copies ? std::move(plan) : std::nullopt;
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

/// The signature of an instance that reads and writes the graph's own tensors.
template <size_t N>
std::vector<KernelArgument> ncdhwSignature(const std::array<std::string_view, 3>& pointers,
                                           const std::array<std::string_view, N>& integers)
{
    std::vector<conv_aot::ArgumentSpec> arguments;
    for(const auto name : pointers)
    {
        arguments.push_back({name, true});
    }
    for(const auto name : integers)
    {
        arguments.push_back({name, false});
    }
    return conv_aot::kernelSignature(arguments);
}

const std::vector<KernelArgument>& signatureOf(const AnyInstance& instance, bool wgrad)
{
    if(std::holds_alternative<Instance>(instance))
    {
        return wgrad ? wgradSignature() : forwardSignature();
    }
    static const auto s_forward = ncdhwSignature({"A", "B", "D"}, NCDHW_KERNARG_NAMES);
    static const auto s_wgrad = ncdhwSignature({"X", "dY", "dW"}, NCDHW_WGRAD_KERNARG_NAMES);
    return wgrad ? s_wgrad : s_forward;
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
    DispatchHandler(const compilation::KpackKernelLoader& loader, Arch arch, Direction direction)
        : _loader(loader)
        , _engine(engineName(arch, direction))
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
            refuse(_engine, "got a graph or kernel outside its contract");
        }
        const bool wgrad = _direction == Direction::WGRAD;
        const auto instance = instanceOf(kernel);
        if(wgrad && std::holds_alternative<Instance>(*instance)
           && context.deviceProperties.xcdCount > 0)
        {
            // The block order follows the device's XCDs; any count computes the same dW.
            plan->args.at(WGRAD_NUM_XCDS_ARG)
                = static_cast<int32_t>(context.deviceProperties.xcdCount);
        }
        auto conv = conv_aot::loadStepKernel(
            _loader, context, kernel, plan->conv, signatureOf(*instance, wgrad));
        auto prepared = std::make_unique<Prepared>(_direction, std::move(*plan), std::move(conv));
        const auto& staging = prepared->plan.staging;
        const auto archive = conv_aot::archiveOf(kernel);
        if(prepared->plan.tail)
        {
            prepared->tail = conv_nchw::prepareTail(
                _loader, context, _engine, archive, staging, *prepared->plan.tail);
            if(!prepared->tail)
            {
                refuse(_engine, "has no fold kernel for the slabs");
            }
            return prepared;
        }
        if(staging.operands.empty())
        {
            return prepared;
        }
        prepared->transposes
            = conv_nchw::prepareTransposes(_loader, context, _engine, archive, staging);
        prepared->prep = conv_nchw::preparePrep(_loader, context, _engine, archive, staging, 0, {});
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
            refuse(_engine, "requires device buffers");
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
                refuse(_engine, "requires non-null device pointers aligned to 16 bytes");
            }
        }
        const auto scratch = reinterpret_cast<uintptr_t>(workspace);
        const bool staged = plan.staging.workspaceBytes > 0;
        if(!conv_aot::bufferRangesDoNotOverlap(addresses, plan.bytes)
           || (staged
               && (scratch == 0 || scratch % ALIGNMENT != 0
                   || !conv_aot::workspaceOverlapsNoTensor(
                       addresses, plan.bytes, scratch, plan.staging.workspaceBytes))))
        {
            refuse(_engine, "requires nonoverlapping tensors and an aligned workspace");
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
    std::string_view _engine;
    Direction _direction;
};

/// The handler of @p DIRECTION's pack on @p ARCH over its engine's module cache.
template <Arch ARCH, Direction DIRECTION>
const DispatchHandler& dispatchHandler(compilation::KpackModuleCache& cache)
{
    static const compilation::KpackKernelLoader s_loader(cache);
    static const DispatchHandler s_handler(s_loader, ARCH, DIRECTION);
    return s_handler;
}

template <Arch ARCH, Direction DIRECTION>
void add(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope,
         const std::string& name,
         compilation::KpackModuleCache& cache)
{
    scope.add("hipkernel." + name + ".dispatch", &dispatchHandler<ARCH, DIRECTION>(cache));
}

} // namespace

void registerSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope, Direction direction)
{
    switch(direction)
    {
    case Direction::FWD:
        add<Arch::GFX950, Direction::FWD>(
            scope, "gfx950_conv3d_grouped_fwd", gfx950ConvFwdAotKpackModuleCache());
        break;
    case Direction::DGRAD:
        add<Arch::GFX950, Direction::DGRAD>(
            scope, "gfx950_conv3d_grouped_dgrad", gfx950ConvDgradAotKpackModuleCache());
        break;
    case Direction::WGRAD:
    default:
        add<Arch::GFX950, Direction::WGRAD>(
            scope, "gfx950_conv3d_grouped_wgrad", gfx950ConvWgradAotKpackModuleCache());
        break;
    }
}

void registerGfx942Symbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope,
                           Direction direction)
{
    switch(direction)
    {
    case Direction::FWD:
        add<Arch::GFX942, Direction::FWD>(
            scope, "gfx942_conv3d_grouped_fwd", gfx942ConvFwdAotKpackModuleCache());
        break;
    case Direction::DGRAD:
        add<Arch::GFX942, Direction::DGRAD>(
            scope, "gfx942_conv3d_grouped_dgrad", gfx942ConvDgradAotKpackModuleCache());
        break;
    case Direction::WGRAD:
    default:
        add<Arch::GFX942, Direction::WGRAD>(
            scope, "gfx942_conv3d_grouped_wgrad", gfx942ConvWgradAotKpackModuleCache());
        break;
    }
}

std::optional<bool> kernelMatches(const BoundTokens& bound, const KernelDefinition& kernel)
{
    if(!instanceOf(kernel))
    {
        return std::nullopt;
    }
    const auto match = servedMatch(bound);
    return match && kernelPlan(*match, kernel).has_value();
}

std::optional<double> fallbackScore(const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto match = servedMatch(bound);
    if(!match)
    {
        return std::nullopt;
    }
    const auto instance = instanceOf(kernel);
    const auto plan = instance ? planOf(*instance, *match) : std::nullopt;
    if(!plan)
    {
        return -1.0;
    }
    const auto* ncdhw = std::get_if<NcdhwInstance>(&*instance);
    return ncdhw != nullptr ? planScore(*ncdhw, *plan, match->computeUnits)
                            : planScore(std::get<Instance>(*instance));
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_grouped

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
