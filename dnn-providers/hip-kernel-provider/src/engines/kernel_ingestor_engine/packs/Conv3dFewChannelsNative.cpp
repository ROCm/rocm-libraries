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
#include <tuple>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dFewChannelsGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dFewChannelsNative.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_few_channels
{

namespace
{

using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::PreparedDispatch;

constexpr std::string_view SYMBOL_PREFIX = "hipkernel.gfx942_conv3d_few_channels_";
constexpr uintptr_t ALIGNMENT = 16;
const std::string CONV_LAUNCH = "conv";
const std::string FOLD_LAUNCH = "fold";

[[noreturn]] void refuse(std::string_view message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        "gfx942 three-channel 3x3x3 convolution dispatch " + std::string(message));
}

/// Whether @p kernel is one of the pack's.
bool owns(const KernelDefinition& kernel)
{
    const auto* label = conv_aot::KernelMetadata{kernel}.stringField("instance_id");
    return label != nullptr && label->rfind(LABEL_PREFIX, 0) == 0;
}

/// The launches of @p kernel on the graph @p bound describes, if it serves it.
std::optional<Plan> planOf(const BoundTokens& bound, const KernelDefinition& kernel)
{
    const conv_aot::KernelMetadata metadata{kernel};
    const auto* label = metadata.stringField("instance_id");
    const auto* dtype = metadata.stringField("dtype");
    const auto instance = label == nullptr ? std::nullopt : parseInstance(*label);
    const auto match = instance ? conv_aot::match3dFromBound(bound) : std::nullopt;
    if(!match || dtype == nullptr || *dtype != conv_aot::dtypeName(match->dtype))
    {
        return std::nullopt;
    }
    const auto plan = makePlan(*instance, *match);
    // A backward-weight instance packages its two launches, any other its kernel.
    return plan && (plan->workspaceBytes > 0) == !kernel.sources.empty() ? plan : std::nullopt;
}

struct Prepared : PreparedDispatch
{
    std::array<int64_t, 3> uids; ///< X, W, Y, by forward role
    Plan plan;
    IngestorKernelCode conv;
    std::optional<IngestorKernelCode> fold;

    Prepared(std::array<int64_t, 3> uids_, const Plan& plan_, IngestorKernelCode conv_)
        : uids(uids_)
        , plan(plan_)
        , conv(std::move(conv_))
    {
    }
};

/// The handler of an engine's KDP. @p folds: its kernels carry the slab fold.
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
        return _folds ? std::set<std::string>{CONV_LAUNCH, FOLD_LAUNCH} : std::set<std::string>{};
    }

    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& bound,
                          const KernelDefinition& kernel) const override
    {
        const auto plan = planOf(bound, kernel);
        return plan ? static_cast<size_t>(plan->workspaceBytes) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto plan = planOf(bound, kernel);
        if(!plan || (plan->workspaceBytes > 0) != _folds)
        {
            refuse("got a graph or kernel outside its contract");
        }
        // POINTERS, then Plan::args (SCALARS of conv3d_few_channels.py).
        const auto signature = [](const char* second, const char* third) {
            return conv_aot::kernelSignature({{"X", true},
                                              {second, true},
                                              {third, true},
                                              {"Di", false},
                                              {"Hi", false},
                                              {"Wi", false},
                                              {"box_z", false},
                                              {"box_y", false},
                                              {"boxes", false},
                                              {"wgs", false}});
        };
        static const auto s_conv = signature("W", "Y");
        static const auto s_convToSlabs = signature("Y", "S");
        static const auto s_fold
            = conv_aot::kernelSignature({{"S", true}, {"W", true}, {"wgs", false}});
        auto prepared = std::make_unique<Prepared>(
            conv_aot::match3dFromBound(bound)->uids,
            *plan,
            conv_aot::loadStepKernel(_loader,
                                     context,
                                     _folds ? launchKernelDefinition(kernel, CONV_LAUNCH) : kernel,
                                     plan->conv,
                                     _folds ? s_convToSlabs : s_conv));
        if(_folds)
        {
            prepared->fold = conv_aot::loadStepKernel(
                _loader, context, launchKernelDefinition(kernel, FOLD_LAUNCH), plan->fold, s_fold);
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
        if(!conv_aot::bufferRangesDoNotOverlap(addresses, plan.bytes))
        {
            refuse("requires nonoverlapping input, weight, and output storage");
        }
        void* const x = tensors[0];
        void* const w = tensors[1];
        void* const y = tensors[2];
        const auto stream = handle.getStream();
        auto& conv = prepared.conv.kernelForStream(stream);
        if(!prepared.fold)
        {
            std::apply([&](const auto&... args) { conv.launch(stream, x, w, y, args...); },
                       plan.args);
            return;
        }
        const auto scratch = reinterpret_cast<uintptr_t>(workspace);
        if(scratch == 0 || scratch % ALIGNMENT != 0
           || !conv_aot::workspaceOverlapsNoTensor(
               addresses, plan.bytes, scratch, plan.workspaceBytes))
        {
            refuse("requires a workspace aligned to 16 bytes that overlaps no tensor");
        }
        std::apply([&](const auto&... args) { conv.launch(stream, x, y, workspace, args...); },
                   plan.args);
        prepared.fold->kernelForStream(stream).launch(stream, workspace, w, plan.args.back());
    }

private:
    const compilation::KpackKernelLoader& _loader;
    bool _folds;
};

std::string symbol(std::string_view direction)
{
    return std::string(SYMBOL_PREFIX) + std::string(direction) + ".dispatch";
}

} // namespace

void registerFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const compilation::KpackKernelLoader s_loader(gfx942ConvFwdAotKpackModuleCache());
    static const DispatchHandler s_handler(s_loader, false);
    scope.add(symbol("fwd"), &s_handler);
}

void registerDgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const compilation::KpackKernelLoader s_loader(gfx942ConvDgradAotKpackModuleCache());
    static const DispatchHandler s_handler(s_loader, false);
    scope.add(symbol("dgrad"), &s_handler);
}

void registerWgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const compilation::KpackKernelLoader s_loader(gfx942ConvWgradAotKpackModuleCache());
    static const DispatchHandler s_handler(s_loader, true);
    scope.add(symbol("wgrad"), &s_handler);
}

std::optional<bool> admission(const BoundTokens& bound, const KernelDefinition& kernel)
{
    return owns(kernel) ? std::optional<bool>(planOf(bound, kernel).has_value()) : std::nullopt;
}

std::optional<double> fallbackScore(const BoundTokens& bound, const KernelDefinition& kernel)
{
    if(!owns(kernel))
    {
        return std::nullopt;
    }
    const auto plan = planOf(bound, kernel);
    constexpr double FLOOR = 0.99;
    return plan ? FLOOR + (1.0 - FLOOR) / (1.0 + plan->cost) : -1.0;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_few_channels

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
