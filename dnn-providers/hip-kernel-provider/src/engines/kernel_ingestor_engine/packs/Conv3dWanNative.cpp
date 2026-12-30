// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dWanGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dWanNative.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wan
{

namespace
{

using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::PreparedDispatch;

constexpr std::string_view PACK_NAME = "hipkernel:gfx942 NDHWC 3x3x3 convolution";
constexpr std::string_view SYMBOL_PREFIX = "hipkernel.gfx942_conv3d_wan_";
constexpr uintptr_t ALIGNMENT = 16;
const std::string CONV_LAUNCH = "conv";
/// The fold of n slabs is the launch "fold<n>"; the fold of backward-data slots is "fold".
const std::string FOLD_LAUNCH = "fold";

std::string foldLaunch(int64_t slabs)
{
    return slabs == 0 ? FOLD_LAUNCH : FOLD_LAUNCH + std::to_string(slabs);
}

[[noreturn]] void refuse(std::string_view message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   std::string(PACK_NAME) + " dispatch "
                                                       + std::string(message));
}

/// The 3-D problem @p bound holds when it is one of this pack's.
std::optional<conv_aot::Match3d> servedMatch(const BoundTokens& bound)
{
    auto match = conv_aot::match3dFromBound(bound);
    return match && (conv_aot::servesDense3d(*match) || conv_aot::servesDenseWgrad3d(*match))
               ? match
               : std::nullopt;
}

/// The plan of @p kernel on @p match, whose launches are the ones the kernel packages.
std::optional<Plan> kernelPlan(const conv_aot::Match3d& match,
                               const KernelDefinition& kernel,
                               bool withTable = false)
{
    const conv_aot::KernelMetadata metadata{kernel};
    const auto* label = metadata.stringField("instance_id");
    const auto* dtype = metadata.stringField("dtype");
    const auto instance = label == nullptr ? std::nullopt : parseInstance(*label);
    if(!instance || instance->direction != match.direction || dtype == nullptr
       || *dtype != conv_aot::dtypeName(match.dtype))
    {
        return std::nullopt;
    }
    auto plan = makePlan(*instance, match.problem, match.computeUnits, withTable);
    return plan && plan->foldArguments.empty() == kernel.sources.empty() ? std::move(plan)
                                                                         : std::nullopt;
}

/// A host table's copy in device memory, uploaded by the first launch and owned by the
/// prepared dispatch: the backward-data tables list every pixel of dX (megabytes), more than
/// a launch can pass by value.
class DeviceTable
{
public:
    explicit DeviceTable(std::vector<int32_t> words)
        : _words(std::move(words))
    {
    }
    ~DeviceTable()
    {
        if(_device != nullptr)
        {
            static_cast<void>(hipFree(_device));
        }
    }
    DeviceTable(const DeviceTable&) = delete;
    DeviceTable& operator=(const DeviceTable&) = delete;

    void* onDeviceOf(hipStream_t stream)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        hipDevice_t device = 0;
        conv_aot::checkHip(hipStreamGetDevice(stream, &device), PACK_NAME, "hipStreamGetDevice");
        if(_device == nullptr)
        {
            int current = 0;
            conv_aot::checkHip(hipGetDevice(&current), PACK_NAME, "hipGetDevice");
            conv_aot::checkHip(hipSetDevice(device), PACK_NAME, "hipSetDevice");
            const auto bytes = _words.size() * sizeof(int32_t);
            void* memory = nullptr;
            auto status = hipMalloc(&memory, bytes);
            if(status == hipSuccess)
            {
                status = hipMemcpy(memory, _words.data(), bytes, hipMemcpyHostToDevice);
                if(status != hipSuccess)
                {
                    static_cast<void>(hipFree(memory));
                }
            }
            static_cast<void>(hipSetDevice(current));
            conv_aot::checkHip(status, PACK_NAME, "the record table upload");
            _device = memory;
            _owner = device;
        }
        if(_owner != device)
        {
            refuse("was prepared for another device");
        }
        return _device;
    }

private:
    std::mutex _mutex;
    std::vector<int32_t> _words;
    void* _device = nullptr;
    hipDevice_t _owner = 0;
};

std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>
    signatureOf(const std::vector<Argument>& arguments)
{
    std::vector<conv_aot::ArgumentSpec> specs;
    for(const auto& argument : arguments)
    {
        specs.push_back({argument.name, argument.slot != Slot::VALUE});
    }
    return conv_aot::kernelSignature(specs);
}

struct Prepared : PreparedDispatch
{
    std::array<int64_t, 3> uids; ///< The kernel's first, second and third tensor.
    Plan plan;
    IngestorKernelCode conv;
    std::optional<IngestorKernelCode> fold;
    std::unique_ptr<DeviceTable> table;

    Prepared(std::array<int64_t, 3> uids_, Plan plan_, IngestorKernelCode conv_)
        : uids(uids_)
        , plan(std::move(plan_))
        , conv(std::move(conv_))
    {
        if(!plan.table.empty())
        {
            table = std::make_unique<DeviceTable>(std::move(plan.table));
        }
    }
};

void launchStep(const IngestorKernelCode& code,
                hipStream_t stream,
                const std::vector<Argument>& arguments,
                const std::array<void*, 6>& pointers)
{
    std::array<void*, 6> slots = pointers;
    std::vector<int32_t> values(arguments.size());
    std::vector<void*> params;
    params.reserve(arguments.size());
    for(size_t i = 0; i < arguments.size(); ++i)
    {
        values[i] = static_cast<int32_t>(arguments[i].value);
        params.push_back(arguments[i].slot == Slot::VALUE
                             ? static_cast<void*>(&values[i])
                             : static_cast<void*>(&slots[static_cast<size_t>(arguments[i].slot)]));
    }
    code.kernelForStream(stream).launchWithParams(stream, params.data());
}

class DispatchHandler : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    /// @p loader must outlive the handler. @p folds: the slab counts the kernels carry a
    /// second launch for (0: the one of the backward-data slots); none for a single launch.
    DispatchHandler(const compilation::KpackKernelLoader& loader, std::vector<int64_t> folds)
        : _loader(loader)
        , _slabs(std::move(folds))
        , _folds(!_slabs.empty())
    {
    }

    std::set<std::string> launchNames() const override
    {
        std::set<std::string> names;
        if(_folds)
        {
            names.insert(CONV_LAUNCH);
            for(const auto slabs : _slabs)
            {
                names.insert(foldLaunch(slabs));
            }
        }
        return names;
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
        auto plan = match ? kernelPlan(*match, kernel, true) : std::nullopt;
        if(!plan || plan->foldArguments.empty() == _folds
           || (_folds && std::find(_slabs.begin(), _slabs.end(), plan->slabs) == _slabs.end()))
        {
            refuse("got a graph or kernel outside its contract");
        }
        auto conv = conv_aot::loadStepKernel(_loader,
                                             context,
                                             _folds ? launchKernelDefinition(kernel, CONV_LAUNCH)
                                                    : kernel,
                                             plan->launch,
                                             signatureOf(plan->arguments));
        // Match3d's roles are X, W, Y.
        const auto& u = match->uids;
        const auto uids = match->direction == conv_aot::Direction::FWD ? u
                          : match->direction == conv_aot::Direction::DGRAD
                              ? std::array<int64_t, 3>{u[2], u[1], u[0]}
                              : std::array<int64_t, 3>{u[2], u[0], u[1]};
        auto prepared = std::make_unique<Prepared>(uids, std::move(*plan), std::move(conv));
        if(_folds)
        {
            prepared->fold = conv_aot::loadStepKernel(
                _loader,
                context,
                launchKernelDefinition(kernel, foldLaunch(prepared->plan.slabs)),
                prepared->plan.fold,
                signatureOf(prepared->plan.foldArguments));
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
        std::array<uintptr_t, 3> addresses{};
        // In Slot order.
        std::array<void*, 6> pointers{};
        for(size_t i = 0; i < addresses.size(); ++i)
        {
            pointers[i + 1] = hipdnn_plugin_sdk::findDeviceBuffer(
                                  prepared.uids[i], deviceBuffers, numDeviceBuffers)
                                  .ptr;
            addresses[i] = reinterpret_cast<uintptr_t>(pointers[i + 1]);
            if(addresses[i] == 0 || addresses[i] % ALIGNMENT != 0)
            {
                refuse("requires non-null device pointers aligned to 16 bytes");
            }
        }
        if(!conv_aot::bufferRangesDoNotOverlap(addresses, plan.graphBytes))
        {
            refuse("requires nonoverlapping input, weight, and output storage");
        }
        const auto stream = handle.getStream();
        if(prepared.fold)
        {
            const auto scratch = reinterpret_cast<uintptr_t>(workspace);
            if(scratch == 0 || scratch % ALIGNMENT != 0
               || !conv_aot::workspaceOverlapsNoTensor(
                   addresses, plan.graphBytes, scratch, plan.workspaceBytes))
            {
                refuse("requires a workspace aligned to 16 bytes that overlaps no tensor");
            }
            pointers[static_cast<size_t>(Slot::WORKSPACE)] = workspace;
        }
        if(plan.zeroWorkspace)
        {
            conv_aot::checkHip(
                hipMemsetAsync(workspace, 0, static_cast<size_t>(plan.workspaceBytes), stream),
                PACK_NAME,
                "the workspace zero fill");
        }
        if(plan.zeroOutput)
        {
            conv_aot::checkHip(hipMemsetAsync(pointers[static_cast<size_t>(Slot::THIRD)],
                                              0,
                                              static_cast<size_t>(plan.graphBytes[2]),
                                              stream),
                               PACK_NAME,
                               "the output zero fill");
        }
        if(prepared.table)
        {
            pointers[static_cast<size_t>(Slot::TABLE)] = prepared.table->onDeviceOf(stream);
        }
        launchStep(prepared.conv, stream, plan.arguments, pointers);
        if(prepared.fold)
        {
            launchStep(*prepared.fold, stream, plan.foldArguments, pointers);
        }
    }

private:
    const compilation::KpackKernelLoader& _loader;
    std::vector<int64_t> _slabs;
    bool _folds;
};

std::string symbol(std::string_view kind)
{
    return std::string(SYMBOL_PREFIX) + std::string(kind) + ".dispatch";
}

} // namespace

void registerFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const compilation::KpackKernelLoader s_loader(gfx942ConvFwdAotKpackModuleCache());
    static const DispatchHandler s_handler(s_loader, {});
    static const DispatchHandler s_foldHandler(s_loader, {ANY_SLABS.begin(), ANY_SLABS.end()});
    scope.add(symbol("fwd"), &s_handler);
    scope.add(symbol("fwd_fold_any"), &s_foldHandler);
}

void registerDgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const compilation::KpackKernelLoader s_loader(gfx942ConvDgradAotKpackModuleCache());
    static const DispatchHandler s_handler(s_loader, {});
    static const DispatchHandler s_foldHandler(s_loader, {0});
    scope.add(symbol("dgrad"), &s_handler);
    scope.add(symbol("dgrad_fold"), &s_foldHandler);
}

void registerWgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const compilation::KpackKernelLoader s_loader(gfx942ConvWgradAotKpackModuleCache());
    static const DispatchHandler s_handler(s_loader, {FOLD_SLABS.begin(), FOLD_SLABS.end()});
    static const DispatchHandler s_anyHandler(s_loader, {ANY_SLABS.begin(), ANY_SLABS.end()});
    scope.add(symbol("wgrad_fold"), &s_handler);
    scope.add(symbol("wgrad_fold_any"), &s_anyHandler);
}

std::optional<bool> admission(const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto* label = conv_aot::KernelMetadata{kernel}.stringField("instance_id");
    if(label == nullptr || label->rfind(LABEL_PREFIX, 0) != 0)
    {
        return std::nullopt;
    }
    const auto match = servedMatch(bound);
    return match && kernelPlan(*match, kernel).has_value();
}

std::optional<double> fallbackScore(const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto* label = conv_aot::KernelMetadata{kernel}.stringField("instance_id");
    if(label == nullptr || label->rfind(LABEL_PREFIX, 0) != 0)
    {
        return std::nullopt;
    }
    const auto match = servedMatch(bound);
    const auto plan = match ? kernelPlan(*match, kernel) : std::nullopt;
    return plan ? 1.0 / (1.0 + plan->cost / 1.0e6) : -1.0;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wan

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
