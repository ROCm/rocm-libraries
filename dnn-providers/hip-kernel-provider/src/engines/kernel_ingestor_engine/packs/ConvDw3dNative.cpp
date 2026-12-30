// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvDw3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvDw3dGeometry.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv_dw3d
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

[[noreturn]] void refuse(const std::string& what)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   "conv3d_dw " + what);
}

/// The instance @p kernel packages; nullopt for a kernel of another pack.
std::optional<Instance> instanceOf(const KernelDefinition& kernel)
{
    const conv_aot::KernelMetadata metadata{kernel};
    const auto* id = metadata.stringField("instance_id");
    if(kernel.source.kind != KernelSourceKind::KPACK || id == nullptr
       || metadata.intField("wave_size") != std::optional<int64_t>(WAVE_SIZE))
    {
        return std::nullopt;
    }
    return parseInstance(*id);
}

/// The launch of @p kernel on the graph @p bound describes, if it serves it.
std::optional<Plan> planOf(const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto match = conv_aot::match3dFromBound(bound);
    const auto instance = match ? instanceOf(kernel) : std::nullopt;
    return instance ? plan(*instance, *match) : std::nullopt;
}

class PreparedConvDw3d : public PreparedDispatch
{
public:
    PreparedConvDw3d(IngestorKernelCode code,
                     std::array<int64_t, 3> uids,
                     std::array<int32_t, 11> args)
        : _code(std::move(code))
        , _uids(uids)
        , _args(args)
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
    const std::array<int32_t, 11>& args() const
    {
        return _args;
    }

private:
    IngestorKernelCode _code;
    std::array<int64_t, 3> _uids;
    std::array<int32_t, 11> _args;
};

class ConvDw3dDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    explicit ConvDw3dDispatchHandler(const compilation::KpackKernelLoader& loader)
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
        static const auto s_signature
            = conv_aot::kernelSignature(conv_aot::directArguments(LEADING_NAMES, KERNARG_NAMES));
        const auto match = conv_aot::match3dFromBound(bound);
        const auto [x, w, y] = match->uids;
        std::array<int64_t, 3> uids{x, w, y};
        if(match->direction == conv_aot::Direction::DGRAD)
        {
            uids = {y, w, x};
        }
        else if(match->direction == conv_aot::Direction::WGRAD)
        {
            uids = {y, x, w};
        }
        return std::make_unique<PreparedConvDw3d>(
            conv_aot::loadStepKernel(_loader, context, kernel, *launch, s_signature),
            uids,
            launch->args);
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& conv = dynamic_cast<const PreparedConvDw3d&>(prepared);
        if(deviceBuffers == nullptr)
        {
            refuse("requires device buffers");
        }
        std::array<void*, 3> pointers{};
        for(size_t i = 0; i < pointers.size(); ++i)
        {
            pointers[i] = hipdnn_plugin_sdk::findDeviceBuffer(
                              conv.uids()[i], deviceBuffers, numDeviceBuffers)
                              .ptr;
            if(pointers[i] == nullptr || reinterpret_cast<uintptr_t>(pointers[i]) % 16 != 0)
            {
                refuse("requires non-null device pointers aligned to 16 bytes");
            }
        }
        const auto stream = handle.getStream();
        auto& kernel = conv.code().kernelForStream(stream);
        std::apply(
            [&](const auto&... args) {
                kernel.launch(stream, pointers[0], pointers[1], pointers[2], args...);
            },
            conv.args());
    }

private:
    const compilation::KpackKernelLoader& _loader;
};

template <compilation::KpackModuleCache& (*Cache)()>
const ConvDw3dDispatchHandler& dispatchHandler()
{
    // The registries retain non-owning pointers: both live for the process.
    static const compilation::KpackKernelLoader s_loader(Cache());
    static const ConvDw3dDispatchHandler s_handler(s_loader);
    return s_handler;
}

template <compilation::KpackModuleCache& (*Cache)()>
void registerSymbols(SymbolScope<Handle>& scope, const std::string& engine)
{
    scope.add("hipkernel." + engine + ".ncdhw_dw_dispatch", &dispatchHandler<Cache>());
}

} // namespace

bool serves(const conv_aot::Match3d& match)
{
    return covers(match);
}

void registerFwdSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<&gfx950ConvFwdAotKpackModuleCache>(scope, "gfx950_conv_fwd_aot");
}

void registerDgradSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<&gfx950ConvDgradAotKpackModuleCache>(scope, "gfx950_conv_dgrad_aot");
}

void registerWgradSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<&gfx950ConvWgradAotKpackModuleCache>(scope, "gfx950_conv_wgrad_aot");
}

void registerGfx942FwdSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<&gfx942ConvFwdAotKpackModuleCache>(scope, "gfx942_conv_fwd_aot");
}

void registerGfx942DgradSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<&gfx942ConvDgradAotKpackModuleCache>(scope, "gfx942_conv_dgrad_aot");
}

void registerGfx942WgradSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<&gfx942ConvWgradAotKpackModuleCache>(scope, "gfx942_conv_wgrad_aot");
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
    const auto instance = instanceOf(kernel);
    if(!instance)
    {
        return std::nullopt;
    }
    const auto launch = planOf(bound, kernel);
    return launch ? score(*instance, *launch) : -1.0;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_dw3d

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
