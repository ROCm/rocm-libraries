// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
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
#include "engines/kernel_ingestor_engine/packs/Conv3dDenseGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dDenseNative.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_dense
{

namespace
{

using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::PreparedDispatch;

constexpr uintptr_t ALIGNMENT = 16;
/// The instance_id prefix of the pack's kernels, which no 2-D instance carries.
constexpr std::string_view INSTANCE_PREFIX = "conv3d-direct3d_rr_mfma-";

[[noreturn]] void refuse(std::string_view message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM, "gfx950 3-D dense conv dispatch " + std::string(message));
}

/// What a KDP of the pack launches besides the weight format and the convolution.
enum class Sequence
{
    PLAIN,
    FOLD,
    STACK,
};

Sequence sequenceOf(const Plan& plan)
{
    return plan.fold ? Sequence::FOLD : plan.stack ? Sequence::STACK : Sequence::PLAIN;
}

/// The 3-D problem @p bound holds when it is one of this pack's.
std::optional<conv_aot::Match3d> servedMatch(const BoundTokens& bound)
{
    auto match = conv_aot::match3dFromBound(bound);
    return match && conv_aot::servesDense3d(*match) ? match : std::nullopt;
}

/// The plan of @p kernel on @p match, whose launches are the ones the kernel packages;
/// nullopt also where another instance is always faster.
std::optional<Plan> kernelPlan(const conv_aot::Match3d& match, const KernelDefinition& kernel)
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
    auto plan = makePlan(*instance, match.problem);
    if(plan
       && (outclassed(*instance, match.problem, *plan)
           || kernel.sources.size() != (sequenceOf(*plan) == Sequence::PLAIN ? 2 : 3)))
    {
        return std::nullopt;
    }
    return plan;
}

/// @p pointers device pointers, then @p names as i32 values.
template <typename Names>
std::vector<KernelArgument> signatureOf(std::initializer_list<std::string_view> pointers,
                                        std::initializer_list<std::string_view> sizes,
                                        const Names& names)
{
    std::vector<conv_aot::ArgumentSpec> arguments;
    for(const auto name : pointers)
    {
        arguments.push_back({name, true});
    }
    for(const auto name : sizes)
    {
        arguments.push_back({name, false});
    }
    for(const auto name : names)
    {
        arguments.push_back({name, false});
    }
    return conv_aot::kernelSignature(arguments);
}

struct Prepared : PreparedDispatch
{
    std::array<int64_t, 3> uids; ///< the input, the filter and the output
    Plan plan;
    IngestorKernelCode fmt;
    IngestorKernelCode conv;
    /// The fold or the stacking.
    std::optional<IngestorKernelCode> extra;

    Prepared(std::array<int64_t, 3> uids_,
             Plan plan_,
             IngestorKernelCode fmt_,
             IngestorKernelCode conv_)
        : uids(uids_)
        , plan(std::move(plan_))
        , fmt(std::move(fmt_))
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

/// The handler of the pack's KDPs of one launch sequence.
class DispatchHandler : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    /// @p loader must outlive the handler.
    DispatchHandler(const compilation::KpackKernelLoader& loader, Sequence sequence)
        : _loader(loader)
        , _sequence(sequence)
    {
    }

    std::set<std::string> launchNames() const override
    {
        std::set<std::string> names{FMT_LAUNCH, CONV_LAUNCH};
        if(_sequence != Sequence::PLAIN)
        {
            names.insert(_sequence == Sequence::FOLD ? FOLD_LAUNCH : STACK_LAUNCH);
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
        auto plan = match ? kernelPlan(*match, kernel) : std::nullopt;
        if(!plan || sequenceOf(*plan) != _sequence)
        {
            refuse("got a graph or kernel outside its contract");
        }
        static const auto s_fmt = signatureOf({"A", "D"}, {}, FMT_KERNARG_NAMES);
        static const auto s_conv = signatureOf({"A", "B", "D"}, {}, CONV_KERNARG_NAMES);
        static const auto s_stack = signatureOf({"A", "D"}, {}, STACK_KERNARG_NAMES);
        static const auto s_fold = signatureOf(
            {"A", "B", "D"}, {"A_bytes", "B_bytes", "D_bytes"}, conv_aot::DIRECT_KERNARG_NAMES);
        const auto load
            = [&](const char* name, const Launch& launch, const std::vector<KernelArgument>& abi) {
                  return conv_aot::loadStepKernel(
                      _loader, context, launchKernelDefinition(kernel, name), launch, abi);
              };
        auto fmt = load(FMT_LAUNCH, plan->fmt, s_fmt);
        auto conv = load(CONV_LAUNCH, plan->conv, s_conv);
        // Match3d's roles are X, W, Y.
        const auto [x, w, y] = match->uids;
        const auto uids = match->direction == conv_aot::Direction::DGRAD
                              ? std::array<int64_t, 3>{y, w, x}
                              : std::array<int64_t, 3>{x, w, y};
        auto prepared
            = std::make_unique<Prepared>(uids, std::move(*plan), std::move(fmt), std::move(conv));
        if(_sequence == Sequence::FOLD)
        {
            prepared->extra = load(FOLD_LAUNCH, *prepared->plan.fold, s_fold);
        }
        else if(_sequence == Sequence::STACK)
        {
            prepared->extra = load(STACK_LAUNCH, *prepared->plan.stack, s_stack);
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
            refuse("requires nonoverlapping input, filter, and output storage");
        }
        const auto scratch = reinterpret_cast<uintptr_t>(workspace);
        if(scratch == 0 || scratch % ALIGNMENT != 0
           || !conv_aot::workspaceOverlapsNoTensor(
               addresses, plan.graphBytes, scratch, plan.workspaceBytes))
        {
            refuse("requires a workspace aligned to 16 bytes that overlaps no tensor");
        }
        const auto stream = handle.getStream();
        const auto [input, filter, output] = tensors;
        void* const second = static_cast<std::byte*>(workspace) + plan.secondOffset;
        if(plan.stack)
        {
            launchStep(*prepared.extra, stream, {input, second}, plan.stack->args);
        }
        launchStep(prepared.fmt, stream, {filter, workspace}, plan.fmt.args);
        launchStep(prepared.conv,
                   stream,
                   {plan.stack ? second : input, workspace, plan.fold ? second : output},
                   plan.conv.args);
        if(plan.fold)
        {
            launchStep(*prepared.extra, stream, {second, second, output}, plan.fold->args);
        }
    }

private:
    const compilation::KpackKernelLoader& _loader;
    Sequence _sequence;
};

} // namespace

void registerFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const compilation::KpackKernelLoader s_loader(gfx950ConvFwdAotKpackModuleCache());
    static const DispatchHandler s_plain(s_loader, Sequence::PLAIN);
    static const DispatchHandler s_fold(s_loader, Sequence::FOLD);
    scope.add("hipkernel.gfx950_conv3d_dense_fwd.dispatch", &s_plain);
    scope.add("hipkernel.gfx950_conv3d_dense_fwd.fold_dispatch", &s_fold);
}

void registerDgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const compilation::KpackKernelLoader s_loader(gfx950ConvDgradAotKpackModuleCache());
    static const DispatchHandler s_plain(s_loader, Sequence::PLAIN);
    static const DispatchHandler s_fold(s_loader, Sequence::FOLD);
    static const DispatchHandler s_stack(s_loader, Sequence::STACK);
    scope.add("hipkernel.gfx950_conv3d_dense_dgrad.dispatch", &s_plain);
    scope.add("hipkernel.gfx950_conv3d_dense_dgrad.fold_dispatch", &s_fold);
    scope.add("hipkernel.gfx950_conv3d_dense_dgrad.stack_dispatch", &s_stack);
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
    return plan ? 1.0 / (1.0 + plan->cost / 100.0) : -1.0;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_dense

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
