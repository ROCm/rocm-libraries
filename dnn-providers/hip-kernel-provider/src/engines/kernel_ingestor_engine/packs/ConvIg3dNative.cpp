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
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvIg3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvIg3dGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvIg3dSpatialGeometry.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv_ig3d
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

[[noreturn]] void refuse(const std::string& what)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   "conv3d_ig " + what);
}

/// The pack's two kernels: depth filters, and 1x3x3 ones.
using AnyInstance = std::variant<Instance, spatial::Instance>;

/// The instance @p kernel packages; nullopt for a kernel of another pack.
std::optional<AnyInstance> instanceOf(const KernelDefinition& kernel)
{
    const conv_aot::KernelMetadata metadata{kernel};
    const auto* id = metadata.stringField("instance_id");
    if(kernel.source.kind != KernelSourceKind::KPACK || id == nullptr
       || metadata.intField("wave_size") != std::optional<int64_t>(WAVE_SIZE))
    {
        return std::nullopt;
    }
    if(const auto depth = parseInstance(*id))
    {
        return *depth;
    }
    if(const auto inPlane = spatial::parseInstance(*id))
    {
        return *inPlane;
    }
    return std::nullopt;
}

/// The kernel's arguments: A, B, D, then @p names.
std::vector<conv_aot::ArgumentSpec>
    arguments(const std::array<std::string_view, KERNARG_NAMES.size()>& names)
{
    std::vector<conv_aot::ArgumentSpec> specs{{"A", true}, {"B", true}, {"D", true}};
    for(const auto name : names)
    {
        specs.push_back({name, false});
    }
    return specs;
}

/// The launch of @p kernel on the graph @p bound describes, if it serves it.
std::optional<Plan> planOf(const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto match = conv_aot::match3dFromBound(bound);
    const auto instance = match ? instanceOf(kernel) : std::nullopt;
    return instance ? std::visit([&](const auto& s) { return plan(s, *match); }, *instance)
                    : std::nullopt;
}

class PreparedConvIg3d : public PreparedDispatch
{
public:
    PreparedConvIg3d(IngestorKernelCode code, std::array<int64_t, 3> uids, const Plan& plan)
        : _code(std::move(code))
        , _uids(uids)
        , _plan(plan)
    {
    }

    const IngestorKernelCode& code() const
    {
        return _code;
    }
    /// The tensors behind A, B and D.
    const std::array<int64_t, 3>& uids() const
    {
        return _uids;
    }
    const Plan& plan() const
    {
        return _plan;
    }

private:
    IngestorKernelCode _code;
    std::array<int64_t, 3> _uids;
    Plan _plan;
};

class ConvIg3dDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    explicit ConvIg3dDispatchHandler(const compilation::KpackKernelLoader& loader)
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
        const auto launch = planOf(bound, kernel);
        if(!launch)
        {
            refuse("graph or packaged kernel does not satisfy the convolution contract");
        }
        static const auto s_depth = conv_aot::kernelSignature(arguments(KERNARG_NAMES));
        static const auto s_inPlane
            = conv_aot::kernelSignature(arguments(spatial::SPATIAL_KERNARG_NAMES));
        const auto instance = instanceOf(kernel);
        const auto& signature
            = std::holds_alternative<spatial::Instance>(*instance) ? s_inPlane : s_depth;
        const auto match = conv_aot::match3dFromBound(bound);
        const auto [x, w, y] = match->uids;
        const auto uids = match->direction == conv_aot::Direction::DGRAD
                              ? std::array<int64_t, 3>{y, w, x}
                              : std::array<int64_t, 3>{x, w, y};
        return std::make_unique<PreparedConvIg3d>(
            conv_aot::loadStepKernel(_loader, context, kernel, *launch, signature), uids, *launch);
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& conv = dynamic_cast<const PreparedConvIg3d&>(prepared);
        if(deviceBuffers == nullptr)
        {
            refuse("requires device buffers");
        }
        std::array<void*, 3> pointers{};
        std::array<uintptr_t, 3> addresses{};
        for(size_t i = 0; i < pointers.size(); ++i)
        {
            pointers[i] = hipdnn_plugin_sdk::findDeviceBuffer(
                              conv.uids()[i], deviceBuffers, numDeviceBuffers)
                              .ptr;
            addresses[i] = reinterpret_cast<uintptr_t>(pointers[i]);
            if(addresses[i] == 0 || addresses[i] % 16 != 0)
            {
                refuse("requires non-null device pointers aligned to 16 bytes");
            }
        }
        if(!conv_aot::bufferRangesDoNotOverlap(addresses, conv.plan().bytes))
        {
            refuse("requires nonoverlapping input, filter, and output storage");
        }
        const auto stream = handle.getStream();
        auto& kernel = conv.code().kernelForStream(stream);
        std::apply(
            [&](const auto&... args) {
                kernel.launch(stream, pointers[0], pointers[1], pointers[2], args...);
            },
            conv.plan().args);
    }

private:
    const compilation::KpackKernelLoader& _loader;
};

template <compilation::KpackModuleCache& (*Cache)()>
const ConvIg3dDispatchHandler& dispatchHandler()
{
    // The registries retain non-owning pointers: both live for the process.
    static const compilation::KpackKernelLoader s_loader(Cache());
    static const ConvIg3dDispatchHandler s_handler(s_loader);
    return s_handler;
}

template <compilation::KpackModuleCache& (*Cache)()>
void registerSymbols(SymbolScope<Handle>& scope, const std::string& engine)
{
    scope.add("hipkernel." + engine + ".ncdhw_ig_dispatch", &dispatchHandler<Cache>());
}

} // namespace

bool serves(const conv_aot::Match3d& match)
{
    return covers(match) || spatial::covers(match);
}

void registerFwdSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<&gfx950ConvFwdAotKpackModuleCache>(scope, "gfx950_conv_fwd_aot");
}

void registerDgradSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<&gfx950ConvDgradAotKpackModuleCache>(scope, "gfx950_conv_dgrad_aot");
}

void registerGfx942FwdSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<&gfx942ConvFwdAotKpackModuleCache>(scope, "gfx942_conv_fwd_aot");
}

void registerGfx942DgradSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<&gfx942ConvDgradAotKpackModuleCache>(scope, "gfx942_conv_dgrad_aot");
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
    const auto launch = planOf(bound, kernel);
    return launch ? score(*launch) : -1.0;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_ig3d

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
