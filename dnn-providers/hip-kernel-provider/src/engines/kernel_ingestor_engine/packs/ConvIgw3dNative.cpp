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
#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvIgw3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvIgw3dGeometry.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv_igw3d
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

constexpr uintptr_t ALIGNMENT = 16;

[[noreturn]] void refuse(const std::string& what)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   "conv3d_igw " + what);
}

/// The instance @p kernel packages; nullopt for a kernel of another pack.
std::optional<Instance> instanceOf(const KernelDefinition& kernel)
{
    const conv_aot::KernelMetadata metadata{kernel};
    const auto* id = metadata.stringField("instance_id");
    if(kernel.source.kind != KernelSourceKind::KPACK && kernel.sources.empty())
    {
        return std::nullopt;
    }
    if(id == nullptr || metadata.intField("wave_size") != std::optional<int64_t>(WAVE_SIZE))
    {
        return std::nullopt;
    }
    const auto instance = parseInstance(*id);
    // A split instance packages its two launches, a single one its kernel.
    return instance && instance->split == !kernel.sources.empty() ? instance : std::nullopt;
}

/// The arguments of a kernel: its pointers, then its integers.
template <size_t P, size_t N>
std::vector<conv_aot::ArgumentSpec> arguments(const std::array<std::string_view, P>& pointers,
                                              const std::array<std::string_view, N>& integers)
{
    std::vector<conv_aot::ArgumentSpec> specs;
    for(const auto name : pointers)
    {
        specs.push_back({name, true});
    }
    for(const auto name : integers)
    {
        specs.push_back({name, false});
    }
    return specs;
}

/// The launches of @p kernel on the graph @p bound describes, if it serves it.
std::optional<Plan> planOf(const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto instance = instanceOf(kernel);
    const auto match = instance ? conv_aot::match3dFromBound(bound) : std::nullopt;
    return match ? plan(*instance, *match) : std::nullopt;
}

struct PreparedConvIgw3d : PreparedDispatch
{
    std::array<int64_t, 3> uids; ///< X, dY, dW
    Plan plan;
    IngestorKernelCode conv;
    std::optional<IngestorKernelCode> fold;

    PreparedConvIgw3d(std::array<int64_t, 3> uids_, const Plan& plan_, IngestorKernelCode conv_)
        : uids(uids_)
        , plan(plan_)
        , conv(std::move(conv_))
    {
    }
};

/// The handler of one of the pack's two KDPs: one launch, or one with the fold after it.
class ConvIgw3dDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    /// @p loader must outlive the handler.
    ConvIgw3dDispatchHandler(const compilation::KpackKernelLoader& loader, bool folds)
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
        const auto launches = planOf(bound, kernel);
        return launches ? static_cast<size_t>(launches->workspaceBytes) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto launches = planOf(bound, kernel);
        if(!launches || (launches->workspaceBytes > 0) != _folds)
        {
            refuse("graph or packaged kernel does not satisfy the convolution contract");
        }
        static const auto s_conv = conv_aot::kernelSignature(
            arguments(std::array<std::string_view, 3>{"A", "B", "D"}, KERNARG_NAMES));
        static const auto s_fold = conv_aot::kernelSignature(
            arguments(std::array<std::string_view, 2>{"S", "D"}, FOLD_KERNARG_NAMES));
        const auto match = conv_aot::match3dFromBound(bound);
        const auto [x, w, y] = match->uids;
        auto prepared = std::make_unique<PreparedConvIgw3d>(
            std::array<int64_t, 3>{x, y, w},
            *launches,
            conv_aot::loadStepKernel(_loader,
                                     context,
                                     _folds ? launchKernelDefinition(kernel, CONV_LAUNCH) : kernel,
                                     launches->conv,
                                     s_conv));
        if(_folds)
        {
            prepared->fold = conv_aot::loadStepKernel(_loader,
                                                      context,
                                                      launchKernelDefinition(kernel, FOLD_LAUNCH),
                                                      launches->fold,
                                                      s_fold);
        }
        return prepared;
    }

    void launch(const Handle& handle,
                const PreparedDispatch& preparedDispatch,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& prepared = dynamic_cast<const PreparedConvIgw3d&>(preparedDispatch);
        const auto& launches = prepared.plan;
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
        if(!conv_aot::bufferRangesDoNotOverlap(addresses, launches.bytes))
        {
            refuse("requires nonoverlapping input, gradient, and weight-gradient storage");
        }
        void* output = tensors[2];
        if(prepared.fold)
        {
            const auto scratch = reinterpret_cast<uintptr_t>(workspace);
            if(scratch == 0 || scratch % ALIGNMENT != 0
               || !conv_aot::workspaceOverlapsNoTensor(
                   addresses, launches.bytes, scratch, launches.workspaceBytes))
            {
                refuse("requires a workspace aligned to 16 bytes that overlaps no tensor");
            }
            output = workspace;
        }
        const auto stream = handle.getStream();
        auto& conv = prepared.conv.kernelForStream(stream);
        std::apply(
            [&](const auto&... args) {
                conv.launch(stream, tensors[0], tensors[1], output, args...);
            },
            launches.args);
        if(prepared.fold)
        {
            auto& fold = prepared.fold->kernelForStream(stream);
            std::apply(
                [&](const auto&... args) { fold.launch(stream, workspace, tensors[2], args...); },
                launches.foldArgs);
        }
    }

private:
    const compilation::KpackKernelLoader& _loader;
    bool _folds;
};

/// The handlers of an engine's two KDPs. The registries retain non-owning pointers: an
/// engine's object lives for the process.
struct Handlers
{
    compilation::KpackKernelLoader loader;
    ConvIgw3dDispatchHandler single{loader, false};
    ConvIgw3dDispatchHandler split{loader, true};

    explicit Handlers(compilation::KpackModuleCache& cache)
        : loader(cache)
    {
    }
    Handlers(const Handlers&) = delete;
    Handlers& operator=(const Handlers&) = delete;
};

} // namespace

void registerSymbols(SymbolScope<Handle>& scope)
{
    static const Handlers s_handlers(gfx950ConvWgradAotKpackModuleCache());
    scope.add("hipkernel.gfx950_conv_wgrad_aot.ncdhw_igw_single_dispatch", &s_handlers.single);
    scope.add("hipkernel.gfx950_conv_wgrad_aot.ncdhw_igw_split_dispatch", &s_handlers.split);
}

void registerGfx942Symbols(SymbolScope<Handle>& scope)
{
    static const Handlers s_handlers(gfx942ConvWgradAotKpackModuleCache());
    scope.add("hipkernel.gfx942_conv_wgrad_aot.ncdhw_igw_single_dispatch", &s_handlers.single);
    scope.add("hipkernel.gfx942_conv_wgrad_aot.ncdhw_igw_split_dispatch", &s_handlers.split);
}

bool serves(const conv_aot::Match3d& match)
{
    return covers(match);
}

bool owns(const KernelDefinition& kernel)
{
    return instanceOf(kernel).has_value();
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
    const auto launches = planOf(bound, kernel);
    return launches ? score(*launches) : -1.0;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_igw3d

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
