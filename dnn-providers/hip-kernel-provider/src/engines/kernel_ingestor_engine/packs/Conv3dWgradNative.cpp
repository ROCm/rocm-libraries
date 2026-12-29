// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dWgradGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dWgradNative.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wgrad
{

namespace
{

using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::PreparedDispatch;

constexpr std::string_view ENGINE_NAME = "hipkernel:Gfx950ConvWgradAot";
constexpr std::string_view SYMBOL_PREFIX = "hipkernel.gfx950_conv3d_wgrad";
/// The instance_id prefix of the pack's kernels, which no 2-D instance carries.
constexpr std::string_view INSTANCE_PREFIX = "wgrad3d-";
constexpr uintptr_t ALIGNMENT = 16;

[[noreturn]] void refuse(std::string_view message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   std::string(ENGINE_NAME) + " 3-D dispatch "
                                                       + std::string(message));
}

/// The 3-D problem @p bound holds when it is one of this pack's.
std::optional<conv_aot::Match3d> servedMatch(const BoundTokens& bound)
{
    auto match = conv_aot::match3dFromBound(bound);
    return match && conv_aot::servesDenseWgrad3d(*match) ? match : std::nullopt;
}

/// The plan of @p kernel on @p match, whose launches are the ones the kernel packages.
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
    auto plan = makePlan(*instance, match.problem);
    if(plan && plan->foldLaunch.empty() != kernel.sources.empty())
    {
        return std::nullopt;
    }
    return plan;
}

/// The two launches' signatures (conv_direct_arg_names for wgrad with `kd`'s p_Do, and
/// wgrad_slab_fold_signature).
const std::vector<KernelArgument>& convSignature()
{
    static const auto s_signature = [] {
        std::vector<conv_aot::ArgumentSpec> arguments{{"A", true}, {"B", true}, {"D", true}};
        for(const auto name : CONV_KERNARG_NAMES)
        {
            arguments.push_back({name, false});
        }
        return conv_aot::kernelSignature(arguments);
    }();
    return s_signature;
}

const std::vector<KernelArgument>& foldSignature()
{
    static const auto s_signature = [] {
        std::vector<conv_aot::ArgumentSpec> arguments{{"A", true}, {"D", true}};
        for(const auto name : FOLD_KERNARG_NAMES)
        {
            arguments.push_back({name, false});
        }
        return conv_aot::kernelSignature(arguments);
    }();
    return s_signature;
}

struct Prepared : PreparedDispatch
{
    std::array<int64_t, 3> uids; ///< dY, X, dW
    Plan plan;
    IngestorKernelCode conv;
    std::optional<IngestorKernelCode> fold;

    Prepared(std::array<int64_t, 3> uids_, Plan plan_, IngestorKernelCode conv_)
        : uids(uids_)
        , plan(std::move(plan_))
        , conv(std::move(conv_))
    {
    }
};

void launchStep(const IngestorKernelCode& code,
                hipStream_t stream,
                std::vector<void*> pointers,
                const std::vector<int32_t>& values)
{
    std::vector<void*> params;
    params.reserve(pointers.size() + values.size());
    for(auto& pointer : pointers)
    {
        params.push_back(static_cast<void*>(&pointer));
    }
    for(const auto& value : values)
    {
        params.push_back(const_cast<int32_t*>(&value));
    }
    code.kernelForStream(stream).launchWithParams(stream, params.data());
}

/// The handler of one of the pack's two KDPs: the gradient kernel alone, or with the slab
/// folds (two slice counts, one of which a plan launches).
class DispatchHandler : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    /// @p loader must outlive the handler.
    DispatchHandler(const compilation::KpackKernelLoader& loader, bool folds)
        : _loader(loader)
        , _folds(folds)
    {
    }

    std::set<std::string> launchNames() const override
    {
        return _folds ? std::set<std::string>{CONV_LAUNCH, FOLD2_LAUNCH, FOLD8_LAUNCH}
                      : std::set<std::string>{};
    }

    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& bound,
                          const KernelDefinition& kernel) const override
    {
        const auto match = servedMatch(bound);
        const auto plan = match ? kernelPlan(*match, kernel) : std::nullopt;
        return plan ? static_cast<size_t>(plan->workspaceBytes) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto match = servedMatch(bound);
        auto plan = match ? kernelPlan(*match, kernel) : std::nullopt;
        if(!plan || plan->foldLaunch.empty() == _folds)
        {
            refuse("got a graph or kernel outside its contract");
        }
        auto conv = conv_aot::loadStepKernel(_loader,
                                             context,
                                             _folds ? launchKernelDefinition(kernel, CONV_LAUNCH)
                                                    : kernel,
                                             plan->conv,
                                             convSignature());
        // Match3d's roles are X, dW, dY.
        auto prepared = std::make_unique<Prepared>(
            std::array<int64_t, 3>{match->uids[2], match->uids[0], match->uids[1]},
            std::move(*plan),
            std::move(conv));
        if(_folds)
        {
            prepared->fold = conv_aot::loadStepKernel(
                _loader,
                context,
                launchKernelDefinition(kernel, prepared->plan.foldLaunch),
                prepared->plan.fold,
                foldSignature());
        }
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
        if(!conv_aot::bufferRangesDoNotOverlap(addresses, plan.graphBytes))
        {
            refuse("requires nonoverlapping gradient, input, and weight-gradient storage");
        }
        const auto stream = handle.getStream();
        const auto [dy, x, dw] = tensors;
        if(!prepared.fold)
        {
            launchStep(prepared.conv, stream, {dy, x, dw}, plan.convArgs);
            return;
        }
        const auto scratch = reinterpret_cast<uintptr_t>(workspace);
        if(scratch == 0 || scratch % ALIGNMENT != 0
           || !conv_aot::workspaceOverlapsNoTensor(
               addresses, plan.graphBytes, scratch, plan.workspaceBytes))
        {
            refuse("requires a workspace aligned to 16 bytes that overlaps no tensor");
        }
        launchStep(prepared.conv, stream, {dy, x, workspace}, plan.convArgs);
        launchStep(*prepared.fold, stream, {workspace, dw}, plan.foldArgs);
    }

private:
    const compilation::KpackKernelLoader& _loader;
    bool _folds;
};

} // namespace

void registerSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const compilation::KpackKernelLoader s_loader(gfx950ConvWgradAotKpackModuleCache());
    static const DispatchHandler s_single(s_loader, false);
    static const DispatchHandler s_fold(s_loader, true);
    const std::string prefix(SYMBOL_PREFIX);
    scope.add(prefix + ".single_dispatch", &s_single);
    scope.add(prefix + ".fold_dispatch", &s_fold);
}

std::optional<bool> admission(const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto* label = conv_aot::KernelMetadata{kernel}.stringField("instance_id");
    const bool packKernel = label != nullptr && label->rfind(INSTANCE_PREFIX, 0) == 0;
    const auto match = servedMatch(bound);
    if(!packKernel && !match)
    {
        return std::nullopt;
    }
    return packKernel && match && kernelPlan(*match, kernel).has_value();
}

std::optional<double> fallbackScore(const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto match = servedMatch(bound);
    if(!match)
    {
        return std::nullopt;
    }
    const auto plan = kernelPlan(*match, kernel);
    return plan ? 1.0 / (1.0 + plan->cost / 1.0e6) : -1.0;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wgrad

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
