// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_wrw_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dFewChannelsNative.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dGroupedNative.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dWanNative.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvDw3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvIgw3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeWgradDispatch.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradNumericsRefusal.hpp"
#include "engines/kernel_ingestor_engine/packs/HelperRegistry.hpp"

/// @file Gfx942ConvWgradNative.cpp
/// hipkernel:Gfx942ConvWgradAot: shape-generic AOT instances of rocKE's backward-weight
/// (wgrad) convolution kernels. Each kernel is one rocKE wgrad KernelIdentity: an
/// implicit-GEMM tile (kernel_family 0), one of rocKE's seven direct wgrad pipelines
/// (kernel_family 1), or a helper (kernel_family 2, never matched): the partial-slot fold
/// the five folded pipelines run after their pass, or the Stage 2 fold a two-stage
/// implicit-GEMM instance runs after its own; a dispatch loads it beside its instance.
/// Matching is the launch plan of Gfx942ConvWgradGeometry.hpp: a kernel serves a graph
/// exactly when it has a plan there, and the dispatch runs that plan. Mirrors
/// rocke/library/builders/common/convolution_backward_filter_gfx942.py.
///
/// An implicit-GEMM binary stores dW in the activation dtype; every direct pipeline
/// accumulates an fp32 dW, which on a 16-bit graph dW is a workspace region the plan's
/// last step (the Stage 2 fold at one slab) casts into the graph's dW.
///
/// The bundle also ships the NCHW transposes, the merged prep launch and the fused tail of
/// ConvNchwTranspose.hpp: an operand the graph holds packed NCHW (dW as KCYX) runs through
/// an NHWC copy in the caller's workspace. Its native-NCHW packs (layout NCHW,
/// kernel_family 2: rocKE's direct_nchw_* wgrad kernels built for gfx942) read dY and X
/// and write a 16-bit KCYX dW as the graph holds them, through the dispatch both wgrad
/// engines share (ConvNchwNativeWgradDispatch.hpp).
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace wgrad = gfx942_conv_wgrad;
namespace native = conv_nchw_native;

namespace
{

constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.gfx942_conv_wgrad_aot.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.gfx942_conv_wgrad_aot.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.gfx942_conv_wgrad_aot.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.gfx942_conv_wgrad_aot.dispatch";
constexpr std::string_view X_TOKEN = "gfx942_conv_wgrad.x.uid";
constexpr std::string_view DY_TOKEN = "gfx942_conv_wgrad.dy.uid";
constexpr std::string_view DW_TOKEN = "gfx942_conv_wgrad.dw.uid";
/// The whole matched problem, so a kernel matcher reads it from what graph_match bound
/// instead of walking the graph again for every kernel: problemTokenValues() order.
/// Private (`_`): the graph features already describe the problem, so this is no feature.
constexpr std::string_view PROBLEM_TOKEN = "_gfx942_conv_wgrad.problem";
constexpr size_t PROBLEM_TOKEN_SIZE = 22;
constexpr std::string_view ENGINE_NAME = "hipkernel:Gfx942ConvWgradAot";
/// The arch of the native-NCHW labels this engine launches.
constexpr std::string_view ARCH = conv_aot::GFX942.arch;

struct Binding
{
    int64_t x;
    int64_t dy;
    int64_t dw;
};

struct MatchedProblem
{
    Binding binding;
    wgrad::Problem problem;
    wgrad::Geometry geometry;
    data_objects::DataType dtype;
    /// dW is fp32 (served by the direct pipelines alone) rather than the activation dtype;
    /// problem.dwFloat holds it too.
    bool dwFloat;
    /// How the graph stores dY, X and dW.
    std::array<conv_aot::Layout, 3> layouts;

    /// dY, X and dW storage sizes in bytes (the whole batch's, also when the geometry is a
    /// batch slice's).
    std::array<int64_t, 3> tensorBytes() const
    {
        return {problem.n * geometry.ho * geometry.wo * problem.k * 2,
                problem.n * problem.hi * problem.wi * problem.c * 2,
                geometry.dwElements * (dwFloat ? 4 : 2)};
    }
};

using conv_aot::distinctUids;
using conv_aot::findTensor;
using conv_aot::groupsFromFilter;
using conv_aot::hasPackedNhwcStrides;
using conv_aot::isAddressableTensor;
using conv_aot::isHalfType;
using conv_aot::isSymmetric2dCrossCorrelation;
using conv_aot::packedLayout;
using conv_aot::singleConvNode;

/// The geometry of @p problem: deriveGeometry's or, for a batch whose dY or X passes the
/// i32 kernel ABI as a whole while its batch slices fit, a slice's (the geometry does not
/// depend on the batch beyond the byte counts); only batch-split plans
/// (wgrad::batchSplitPlan) serve it.
std::optional<wgrad::Geometry> matchedGeometry(const wgrad::Problem& problem,
                                               const std::array<conv_aot::Layout, 3>& layouts)
{
    if(auto geometry = wgrad::deriveGeometry(problem))
    {
        return geometry;
    }
    for(const auto layout : layouts)
    {
        if(layout != conv_aot::Layout::NHWC)
        {
            return std::nullopt;
        }
    }
    const auto images = wgrad::batchSliceImages(problem);
    if(!images)
    {
        return std::nullopt;
    }
    auto slice = problem;
    slice.n = *images;
    return wgrad::deriveGeometry(slice);
}

/// The graph contract: one ConvolutionWrwAttributes node on gfx942 (wave64) with FLOAT
/// accumulation, cross-correlation, 2-D symmetric padding, three distinct device tensors
/// -- X and dY of one 16-bit dtype, packed NHWC or NCHW, dW of that dtype packed KYXC or
/// KCYX or fp32 packed KYXC; an NCHW one through an NHWC copy (conv_nchw) -- groups =
/// X.C / dW.dims[1] in [1, 65535] dividing K, and dY's dims equal to the forward output of
/// X (whose dims define the problem: several Hi give one Ho under a stride).
std::optional<MatchedProblem> matchProblem(const MatchContext& context)
{
    const auto* attributesPtr = singleConvNode<data_objects::ConvolutionWrwAttributes>(
        context, "gfx942", 64, data_objects::NodeAttributes::ConvolutionWrwAttributes);
    if(attributesPtr == nullptr || !isSymmetric2dCrossCorrelation(*attributesPtr))
    {
        return std::nullopt;
    }
    const auto& attributes = *attributesPtr;

    const Binding binding{
        attributes.x_tensor_uid(), attributes.dy_tensor_uid(), attributes.dw_tensor_uid()};
    const auto* x = findTensor(context, binding.x);
    const auto* dy = findTensor(context, binding.dy);
    const auto* dw = findTensor(context, binding.dw);
    if(!distinctUids(binding.x, binding.dy, binding.dw) || !isAddressableTensor(x)
       || !isAddressableTensor(dy) || !isAddressableTensor(dw) || !isHalfType(x->data_type())
       || dy->data_type() != x->data_type()
       || (dw->data_type() != x->data_type() && dw->data_type() != data_objects::DataType::FLOAT))
    {
        return std::nullopt;
    }
    // X and dY are 16-bit; dW is 16-bit or fp32.
    const int64_t dwElementBytes = dw->data_type() == data_objects::DataType::FLOAT ? 4 : 2;
    // X and dY packed NHWC or NCHW; a 16-bit dW packed KYXC or KCYX, an fp32 one KYXC.
    const auto xLayout = packedLayout(x);
    const auto dyLayout = packedLayout(dy);
    std::optional<conv_aot::Layout> dwLayout;
    if(dwElementBytes == 2)
    {
        dwLayout = packedLayout(dw);
    }
    else if(hasPackedNhwcStrides(dw, dwElementBytes))
    {
        dwLayout = conv_aot::Layout::NHWC;
    }
    if(!xLayout || !dyLayout || !dwLayout)
    {
        return std::nullopt;
    }
    const std::array<conv_aot::Layout, 3> layouts{*dyLayout, *xLayout, *dwLayout};
    const auto* xDims = x->dims();
    const auto* dwDims = dw->dims();
    const auto* dyDims = dy->dims();
    const auto groups = groupsFromFilter(xDims->Get(1), dwDims->Get(1));
    if(!groups)
    {
        return std::nullopt;
    }
    const wgrad::Problem problem{xDims->Get(0),
                                 xDims->Get(1),
                                 dwDims->Get(0),
                                 xDims->Get(2),
                                 xDims->Get(3),
                                 dwDims->Get(2),
                                 dwDims->Get(3),
                                 attributes.stride()->Get(0),
                                 attributes.stride()->Get(1),
                                 attributes.pre_padding()->Get(0),
                                 attributes.pre_padding()->Get(1),
                                 attributes.dilation()->Get(0),
                                 attributes.dilation()->Get(1),
                                 *groups,
                                 x->data_type() == data_objects::DataType::HALF
                                     ? wgrad::ElementType::FP16
                                     : wgrad::ElementType::BF16,
                                 dw->data_type() == data_objects::DataType::FLOAT};
    // groups in [1, 65535] dividing C and K, a positive dY, every byte count in i32 (of
    // the whole batch or of its batch slices).
    const auto geometry = matchedGeometry(problem, layouts);
    if(!geometry || dyDims->Get(0) != problem.n || dyDims->Get(1) != problem.k
       || dyDims->Get(2) != geometry->ho || dyDims->Get(3) != geometry->wo)
    {
        return std::nullopt;
    }
    return MatchedProblem{binding, problem, *geometry, x->data_type(), problem.dwFloat, layouts};
}

/// PROBLEM_TOKEN's value: the binding, the problem in wgrad::Problem's field order but its
/// dtype, then the activation dtype, the dW-is-fp32 flag and the layouts of dY, X and dW.
/// The geometry is derived from the problem again on reading.
std::vector<int64_t> problemTokenValues(const MatchedProblem& matched)
{
    const auto& p = matched.problem;
    return {matched.binding.x,
            matched.binding.dy,
            matched.binding.dw,
            p.n,
            p.c,
            p.k,
            p.hi,
            p.wi,
            p.y,
            p.x,
            p.strideH,
            p.strideW,
            p.padH,
            p.padW,
            p.dilationH,
            p.dilationW,
            p.groups,
            static_cast<int64_t>(matched.dtype),
            matched.dwFloat ? 1 : 0,
            static_cast<int64_t>(matched.layouts[0]),
            static_cast<int64_t>(matched.layouts[1]),
            static_cast<int64_t>(matched.layouts[2])};
}

/// The problem graphMatches resolved for @p context, read back from @p bound: the SDK
/// passes every kernel matcher what graph_match bound for that same context. Falls back
/// to matching the graph when the token is absent, as for a caller with no graph match.
std::optional<MatchedProblem> matchedFromBound(const MatchContext& context,
                                               const BoundTokens& bound)
{
    static const std::string s_problemToken(PROBLEM_TOKEN);
    const auto it = bound.find(s_problemToken);
    const auto* values
        = it == bound.end() ? nullptr : std::get_if<std::vector<int64_t>>(&it->second);
    if(values == nullptr || values->size() != PROBLEM_TOKEN_SIZE)
    {
        return matchProblem(context);
    }
    const auto& v = *values;
    const auto dtype = static_cast<data_objects::DataType>(v[17]);
    if(!isHalfType(dtype))
    {
        return std::nullopt;
    }
    const wgrad::Problem problem{v[3],
                                 v[4],
                                 v[5],
                                 v[6],
                                 v[7],
                                 v[8],
                                 v[9],
                                 v[10],
                                 v[11],
                                 v[12],
                                 v[13],
                                 v[14],
                                 v[15],
                                 v[16],
                                 dtype == data_objects::DataType::HALF ? wgrad::ElementType::FP16
                                                                       : wgrad::ElementType::BF16,
                                 v[18] != 0};
    const std::array<conv_aot::Layout, 3> layouts{
        conv_aot::layoutOf(v[19]), conv_aot::layoutOf(v[20]), conv_aot::layoutOf(v[21])};
    const auto geometry = matchedGeometry(problem, layouts);
    if(!geometry)
    {
        return std::nullopt;
    }
    return MatchedProblem{
        Binding{v[0], v[1], v[2]}, problem, *geometry, dtype, v[18] != 0, layouts};
}

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchProblem(context);
    if(!matched)
    {
        // A 3-D graph: bound for the 3-D packs only (every 2-D kernel refuses it).
        auto match3d
            = conv_aot::matchConv3d<data_objects::ConvolutionWrwAttributes,
                                    data_objects::NodeAttributes::ConvolutionWrwAttributes>(
                context, ARCH, wgrad::WAVE_SIZE);
        if(match3d && (conv_igw3d::serves(*match3d) || conv_aot::trueConv3dServed(*match3d)))
        {
            match3d->packsOnly = true;
            return conv_aot::bindConv3d(*match3d, {X_TOKEN, DW_TOKEN, DY_TOKEN});
        }
        return std::nullopt;
    }
    return BoundTokens{{std::string(X_TOKEN), matched->binding.x},
                       {std::string(DY_TOKEN), matched->binding.dy},
                       {std::string(DW_TOKEN), matched->binding.dw},
                       {std::string(PROBLEM_TOKEN), problemTokenValues(*matched)}};
}

using conv_aot::KernelMetadata;

/// The instance @p kernel describes, when it is a kpack kernel whose metadata is a
/// complete instance of one family (wgrad::parseAotInstance).
std::optional<wgrad::AotInstance> aotInstance(const KernelDefinition& kernel)
{
    if(kernel.source.kind != KernelSourceKind::KPACK)
    {
        return std::nullopt;
    }
    return wgrad::parseAotInstance(KernelMetadata{kernel});
}

/// Where a helper is looked up: the same dispatch (the engine's; helpers ship in packs of
/// their own beside the instances, see make_gfx942_conv_wgrad_aot_config.shard_name), the same
/// archive, the instance's dtype, the helper variant and what it bakes -- the fold's taps
/// (gfx942_conv_wgrad_aot_fold_fields) or the Stage 2 fold's ws_replicas
/// (gfx942_conv_wgrad_aot_ws_reduce_fields).
struct HelperKey
{
    std::string archive;
    DescriptorId dispatchId;
    wgrad::ElementType dtype;
    wgrad::DirectVariant variant;
    int64_t parameter;

    bool operator<(const HelperKey& other) const
    {
        return std::tie(archive, dispatchId, dtype, variant, parameter) < std::tie(
                   other.archive, other.dispatchId, other.dtype, other.variant, other.parameter);
    }
};

using conv_aot::archiveOf;

/// Every helper the engine has loaded (the folds, the Stage 2 folds), filed by HelperKey
/// (HelperRegistry.hpp): the folded and two-stage pipelines' matcher and dispatch
/// look theirs up here.
HelperRegistry<HelperKey>& helperRegistry()
{
    static HelperRegistry<HelperKey> s_registry;
    return s_registry;
}

/// The helper a plan step of @p instance launches on @p problem: a folded instance's fold,
/// whose taps follow the problem's filter and (per-channel folds) cpg, which the
/// capability match pins to the instance's own; a two-stage instance's Stage 2, keyed by
/// its ws_replicas; a direct instance's cast into a 16-bit dW, the one-slab Stage 2.
std::optional<KernelDefinition> findHelper(const KernelDefinition& kernel,
                                           const wgrad::AotInstance& instance,
                                           wgrad::PlanKernel helper,
                                           const wgrad::Problem& problem,
                                           const wgrad::Geometry& geometry)
{
    if(helper == wgrad::PlanKernel::FOLD && instance.direct)
    {
        return helperRegistry().find(HelperKey{
            archiveOf(kernel),
            kernel.dispatchId,
            instance.dtype,
            wgrad::DirectVariant::FOLD,
            wgrad::foldTaps(instance.direct->variant, problem.y, problem.x, geometry.cpg)});
    }
    if(helper == wgrad::PlanKernel::WS_REDUCE && (instance.implicit || instance.direct))
    {
        return helperRegistry().find(HelperKey{archiveOf(kernel),
                                               kernel.dispatchId,
                                               instance.dtype,
                                               wgrad::DirectVariant::WS_REDUCE,
                                               instance.implicit
                                                   ? wgrad::effectiveWsReplicas(*instance.implicit)
                                                   : wgrad::CAST_WS_REPLICAS});
    }
    return std::nullopt;
}

/// What hipkernel:Gfx942ConvWgradAot reads of one kernel on every graph, decoded from its
/// metadata once: its instance (nullopt for metadata no reviewed launch contract
/// describes).
struct AotPrepared
{
    std::optional<wgrad::AotInstance> instance;
    /// A native-NCHW instance (make_conv_nchw_native_kdp.py): layout NCHW and
    /// kernel_family 2, which no instance above takes.
    std::optional<native::WgradInstance> native = std::nullopt;
};

AotPrepared decodeAot(const KernelDefinition& kernel)
{
    if(native::isNativeWgradDescriptor(kernel))
    {
        return AotPrepared{std::nullopt,
                           native::decodeWgradInstance(kernel, ARCH, "Gfx942ConvWgradAot")};
    }
    return AotPrepared{aotInstance(kernel)};
}

/// The KernelPrepareFn registered under the kernel matcher's symbol: the SDK runs it once
/// per kernel when the engine loads, so matching a graph reads AotPrepared instead of
/// parsing some fifty metadata fields per kernel. It also files each helper for the
/// instances that launch it to find. Must not throw.
std::shared_ptr<const void> aotPrepare(const KernelDefinition& kernel)
{
    try
    {
        if(conv_dw3d::owns(kernel) || conv_igw3d::owns(kernel))
        {
            return std::make_shared<const AotPrepared>();
        }
        auto prepared = std::make_shared<const AotPrepared>(decodeAot(kernel));
        const auto& instance = prepared->instance;
        if(instance && instance->family == wgrad::KernelFamily::HELPER && instance->direct)
        {
            const auto variant = instance->direct->variant;
            helperRegistry().add(HelperKey{archiveOf(kernel),
                                           kernel.dispatchId,
                                           instance->dtype,
                                           variant,
                                           variant == wgrad::DirectVariant::WS_REDUCE
                                               ? instance->direct->wsReplicas
                                               : instance->direct->knobs.taps},
                                 kernel,
                                 prepared);
        }
        else if(!instance && !prepared->native)
        {
            conv_nchw::fileTranspose(ENGINE_NAME, wgrad::WAVE_SIZE, kernel);
        }
        return prepared;
    }
    catch(...)
    {
        return nullptr;
    }
}

/// @p kernel's AotPrepared: the one aotPrepare stored, or one decoded into @p scratch for
/// a definition that carries none (one built outside the engine's shared state).
const AotPrepared& preparedOf(const KernelDefinition& kernel, AotPrepared& scratch)
{
    if(kernel.preparedBy == &aotPrepare && kernel.prepared != nullptr)
    {
        return *static_cast<const AotPrepared*>(kernel.prepared.get());
    }
    scratch = decodeAot(kernel);
    return scratch;
}

/// The NHWC copies of @p matched's NCHW operands (dY, X, dW), after @p plan's workspace.
conv_nchw::Staging stagingOf(const MatchedProblem& matched, const wgrad::Plan& plan)
{
    const auto& p = matched.problem;
    const auto& g = matched.geometry;
    return conv_nchw::stageWgrad(plan.workspaceBytes(),
                                 matched.layouts,
                                 {p.n, p.c, p.k, g.cpg, g.ho * g.wo, p.hi * p.wi, p.y * p.x},
                                 matched.tensorBytes());
}

/// An instance's plan on NHWC operands and the NHWC copies it runs on.
struct StagedPlan
{
    wgrad::Plan plan;
    conv_nchw::Staging staging;
};

/// The plan of @p kernel on @p matched when it is packaged code of a reviewed launch
/// contract that computes it: the instance's plan (dtype, and the families the graph's dW
/// dtype admits, pinned there), every helper the plan launches present beside it, and a
/// transpose in the engine for every NCHW operand. The one path every native hook takes,
/// so the matcher, workspaceBytes() and prepare() can never disagree on what is served.
std::optional<StagedPlan> aotKernelPlan(const MatchedProblem& matched,
                                        const KernelDefinition& kernel)
{
    AotPrepared scratch;
    const auto& prepared = preparedOf(kernel, scratch);
    if(!prepared.instance)
    {
        return std::nullopt;
    }
    // A single-stage split-K instance (wgrad::usesPacked16BitAtomic) adds its partial sums
    // into the 16-bit dW with packed atomics, rounding dW once per split. At the split-K cap
    // (ATOMIC_16BIT_MAX_SPLIT_K) its dW misses the default 16-bit tolerance on long
    // reductions that a single rounding of the fp32 sum meets; the cap here is above
    // gfx950's, whose engine refuses these instances on NCHW graphs for the same reason
    // (IntegrationGpuGfx950ConvWgrad.PackedAtomicSplitKErrorStaysWithinTheDegreeCap). The
    // error is that of the arithmetic, not of the layout, but as on gfx950 the paths this
    // engine serves beyond plain NHWC graphs (NCHW operands through their NHWC copies here,
    // batch slices in wgrad::batchSplitPlan) take only the instances that round once. Plain
    // NHWC graphs keep the serving set they had before NCHW support; the numerics refusal
    // table (Gfx942ConvWgradNumericsRefusal.hpp) drops the measured (problem, kernel) pairs
    // there. A reduction-length gate for every layout is a follow-up.
    const bool nchw
        = std::any_of(matched.layouts.begin(), matched.layouts.end(), [](conv_aot::Layout layout) {
              return layout == conv_aot::Layout::NCHW;
          });
    if(nchw && prepared.instance->implicit
       && wgrad::usesPacked16BitAtomic(*prepared.instance->implicit))
    {
        return std::nullopt;
    }
    auto plan = wgrad::instancePlan(matched.problem, *prepared.instance);
    if(!plan && wgrad::batchSliceImages(matched.problem))
    {
        // A batch past the i32 kernel ABI: the instance's plan on its batch slices.
        plan = wgrad::batchSplitPlan(matched.problem, *prepared.instance);
    }
    if(!plan)
    {
        return std::nullopt;
    }
    for(const auto& step : plan->steps)
    {
        if(step.kernel != wgrad::PlanKernel::SELF
           && !findHelper(
               kernel, *prepared.instance, step.kernel, matched.problem, matched.geometry))
        {
            return std::nullopt;
        }
    }
    auto staging = stagingOf(matched, *plan);
    if(!conv_nchw::stagingVariants(ENGINE_NAME, archiveOf(kernel), staging))
    {
        return std::nullopt;
    }
    return StagedPlan{std::move(*plan), std::move(staging)};
}

/// The plan of native-NCHW @p kernel on @p matched (native::nativeKernelPlan); nullopt
/// for every other kernel. The matcher admits an fp32 dW for the direct pipelines; no
/// native kernel writes one, so it is refused here.
std::optional<native::WgradPlan> nativeKernelPlan(const MatchedProblem& matched,
                                                  const KernelDefinition& kernel)
{
    return native::nativeKernelPlan<&preparedOf,
                                    &wgrad::deriveGeometry,
                                    native::NativeFloatDw::REFUSE>(matched, kernel);
}

bool aotKernelMatches(const MatchContext& context,
                      const BoundTokens& bound,
                      const KernelDefinition& kernel)
{
    if(const auto admitted = std::max({conv3d_wan::admission(bound, kernel),
                                       conv_dw3d::admission(bound, kernel),
                                       conv_igw3d::admission(bound, kernel),
                                       conv3d_grouped::kernelMatches(bound, kernel)}))
    {
        return *admitted;
    }
    if(const auto admitted = conv3d_few_channels::admission(bound, kernel))
    {
        return *admitted;
    }
    const auto matched = matchedFromBound(context, bound);
    if(!matched)
    {
        return false;
    }
    if(const auto admission
       = native::nativeAdmission<&nativeKernelPlan, &preparedOf>(*matched, kernel))
    {
        return admission->admitted;
    }
    return aotKernelPlan(*matched, kernel).has_value();
}

double
    aotScore(const MatchContext& context, const BoundTokens& bound, const KernelDefinition& kernel)
{
    // Deterministic fallback only; a trained ranker or BenchmarkPlan replaces it. Only
    // kernels the matcher admitted are scored, so a refusal (and the fold) ranks last.
    if(const auto score = std::max({conv3d_wan::fallbackScore(bound, kernel),
                                    conv_dw3d::fallbackScore(bound, kernel),
                                    conv_igw3d::fallbackScore(bound, kernel),
                                    conv3d_grouped::fallbackScore(bound, kernel)}))
    {
        return *score;
    }
    if(const auto score = conv3d_few_channels::fallbackScore(bound, kernel))
    {
        return *score;
    }
    const auto matched = matchedFromBound(context, bound);
    if(!matched)
    {
        return -1.0;
    }
    if(const auto admission
       = native::nativeAdmission<&nativeKernelPlan, &preparedOf>(*matched, kernel))
    {
        return admission->score;
    }
    const auto plan = aotKernelPlan(*matched, kernel);
    if(!plan)
    {
        return -1.0;
    }
    AotPrepared scratch;
    return wgrad::planScore(*preparedOf(kernel, scratch).instance, plan->plan);
}

void requireBindings(const BoundTokens& bound, const Binding& binding)
{
    if(tryGetBoundInt(bound, X_TOKEN) != std::optional<int64_t>(binding.x)
       || tryGetBoundInt(bound, DY_TOKEN) != std::optional<int64_t>(binding.dy)
       || tryGetBoundInt(bound, DW_TOKEN) != std::optional<int64_t>(binding.dw))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "gfx942_conv_wgrad dispatch requires this graph matcher's tensor bindings");
    }
}

using conv_aot::ArgumentSpec;
using conv_aot::kernelSignature;

/// The @p pointers, then their byte sizes @p sizes and the @p names as i32.
template <size_t Pointers, size_t Count>
std::vector<ArgumentSpec> arguments(const std::array<std::string_view, Pointers>& pointers,
                                    const std::array<std::string_view, Pointers>& sizes,
                                    const std::array<std::string_view, Count>& names)
{
    std::vector<ArgumentSpec> out;
    out.reserve(2 * Pointers + Count);
    for(const auto name : pointers)
    {
        out.push_back({name, true});
    }
    for(const auto name : sizes)
    {
        out.push_back({name, false});
    }
    for(const auto name : names)
    {
        out.push_back({name, false});
    }
    return out;
}

/// The two-stage implicit-GEMM block: the one-stage one with (ws_ptr*, ws_bytes) before
/// ks / ks_count (conv_args_signature(direction="wgrad", two_stage=True)).
std::vector<ArgumentSpec> twoStageArguments()
{
    auto out = arguments<3>(
        {"dY", "X", "dW"}, {"dY_bytes", "X_bytes", "dW_bytes"}, wgrad::IMPLICIT_KERNARG_NAMES);
    const auto at = out.begin() + 6 + wgrad::TWO_STAGE_WS_POSITION;
    out.insert(at, {{"ws_ptr", true}, {"ws_bytes", false}});
    return out;
}

/// The Stage 2 fold's (ws_ptr*, dw_ptr*, wg_M, wg_N, ws_bytes, dw_bytes, groups)
/// (wgrad_reduce_signature).
std::vector<ArgumentSpec> wsReduceArguments()
{
    std::vector<ArgumentSpec> out{{"ws_ptr", true}, {"dw_ptr", true}};
    for(const auto name : wgrad::WS_REDUCE_KERNARG_NAMES)
    {
        out.push_back({name, false});
    }
    return out;
}

/// The signature of a step's ABI: the 48-argument one-stage implicit-GEMM wgrad block
/// (conv_args_signature(direction="wgrad")) and its 50-argument two-stage form, the
/// 20-argument direct wgrad block with its fp32 D, the fold's (A*, D*, A_bytes, D_bytes,
/// parts, channels) (dw_wgrad_fold_signature), and the Stage 2 fold's.
const std::vector<KernelArgument>& stepSignature(wgrad::Abi abi)
{
    static const auto s_implicit = kernelSignature(arguments<3>(
        {"dY", "X", "dW"}, {"dY_bytes", "X_bytes", "dW_bytes"}, wgrad::IMPLICIT_KERNARG_NAMES));
    static const auto s_twoStage = kernelSignature(twoStageArguments());
    static const auto s_wsReduce = kernelSignature(wsReduceArguments());
    static const auto s_direct = kernelSignature(arguments<3>(
        {"A", "B", "D"}, {"A_bytes", "B_bytes", "D_bytes"}, wgrad::DIRECT_WGRAD_KERNARG_NAMES));
    static const auto s_fold = kernelSignature(
        arguments<2>({"A", "D"}, {"A_bytes", "D_bytes"}, wgrad::FOLD_KERNARG_NAMES));
    switch(abi)
    {
    case wgrad::Abi::IMPLICIT:
        return s_implicit;
    case wgrad::Abi::DIRECT_WGRAD:
        return s_direct;
    case wgrad::Abi::IMPLICIT_TWO_STAGE:
        return s_twoStage;
    case wgrad::Abi::WS_REDUCE:
        return s_wsReduce;
    case wgrad::Abi::FOLD:
    default:
        return s_fold;
    }
}

IngestorKernelCode loadKernel(const compilation::KpackKernelLoader& loader,
                              const MatchContext& context,
                              const KernelDefinition& kernel,
                              const wgrad::Step& step)
{
    return conv_aot::loadStepKernel(loader, context, kernel, step, stepSignature(step.abi));
}

void checkHip(hipError_t status, const char* what)
{
    conv_aot::checkHip(status, "gfx942_conv_wgrad", what);
}

/// One step of a prepared plan: its loaded kernel and the step it runs.
struct PreparedStep
{
    IngestorKernelCode code;
    wgrad::Step step;
};

class PreparedConvWgrad : public PreparedDispatch
{
public:
    PreparedConvWgrad(Binding binding,
                      std::array<int64_t, 3> bytes,
                      std::vector<PreparedStep> steps,
                      std::vector<wgrad::Workspace> workspaces,
                      bool zeroDw,
                      bool zeroWs,
                      conv_nchw::Staging staging,
                      std::vector<conv_nchw::PreparedTranspose> transposes)
        : _binding(binding)
        , _bytes(bytes)
        , _steps(std::move(steps))
        , _workspaces(std::move(workspaces))
        , _zeroDw(zeroDw)
        , _zeroWs(zeroWs)
        , _staging(std::move(staging))
        , _transposes(std::move(transposes))
    {
    }

    const Binding& binding() const
    {
        return _binding;
    }
    /// dY, X, dW storage sizes in bytes.
    const std::array<int64_t, 3>& bytes() const
    {
        return _bytes;
    }
    const std::vector<PreparedStep>& steps() const
    {
        return _steps;
    }
    const std::vector<wgrad::Workspace>& workspaces() const
    {
        return _workspaces;
    }
    bool zeroDw() const
    {
        return _zeroDw;
    }
    bool zeroWs() const
    {
        return _zeroWs;
    }
    /// The NHWC copies of the graph's NCHW operands, after the plan's regions.
    const conv_nchw::Staging& staging() const
    {
        return _staging;
    }
    /// The loaded transpose of each staged operand.
    const std::vector<conv_nchw::PreparedTranspose>& transposes() const
    {
        return _transposes;
    }
    /// The merged launch of the input transposes and the zero fill, when the bundle ships it.
    const std::optional<conv_nchw::PreparedPrep>& prep() const
    {
        return _prep;
    }
    void setPrep(std::optional<conv_nchw::PreparedPrep> prep)
    {
        _prep = std::move(prep);
    }
    /// The fused fold, cast and transpose replacing the last step and dW's transpose.
    const std::optional<conv_nchw::PreparedTail>& tail() const
    {
        return _tail;
    }
    void setTail(std::optional<conv_nchw::PreparedTail> tail)
    {
        _tail = std::move(tail);
    }

private:
    Binding _binding;
    std::array<int64_t, 3> _bytes;
    // Holds every program/module and kernel view; owns no MatchContext data.
    std::vector<PreparedStep> _steps;
    std::vector<wgrad::Workspace> _workspaces;
    bool _zeroDw;
    bool _zeroWs;
    conv_nchw::Staging _staging;
    std::vector<conv_nchw::PreparedTranspose> _transposes;
    std::optional<conv_nchw::PreparedPrep> _prep;
    std::optional<conv_nchw::PreparedTail> _tail;
};

class ConvWgradDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    explicit ConvWgradDispatchHandler(const compilation::KpackKernelLoader& loader)
        : _loader(loader)
    {
    }

    /// The plan's workspace: the folded pipelines' partial slots, a two-stage instance's
    /// f32 scratch, and a direct pipeline's fp32 dW on a 16-bit graph dW, then the NHWC
    /// copies of the graph's NCHW operands; none for one-stage implicit GEMM or the atomic
    /// direct pipelines on an fp32 dW, all operands NHWC. A kernel the graph does not admit
    /// needs none: prepare() refuses it, through the same aotKernelPlan.
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(context);
        const auto plan = matched ? aotKernelPlan(*matched, kernel) : std::nullopt;
        return plan ? static_cast<size_t>(plan->staging.workspaceBytes) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(context);
        auto staged = matched ? aotKernelPlan(*matched, kernel) : std::nullopt;
        if(!staged)
        {
            AotPrepared scratch;
            const auto& instance = preparedOf(kernel, scratch).instance;
            const auto refusal = instance ? wgrad::staticRefusal(*instance) : std::nullopt;
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string("gfx942_conv_wgrad graph or packaged kernel does not satisfy the "
                            "convolution contract")
                    + (refusal ? ": " + std::string(*refusal) : std::string()));
        }
        requireBindings(bound, matched->binding);
        auto& plan = staged->plan;
        AotPrepared scratch;
        const auto& instance = *preparedOf(kernel, scratch).instance;
        // This pack ships prebuilt code objects only; aotKernelPlan already refused every
        // other source kind. Each step loads its own kernel under its ABI's signature.
        std::vector<PreparedStep> steps;
        for(auto& step : plan.steps)
        {
            if(step.kernel == wgrad::PlanKernel::SELF)
            {
                steps.push_back({loadKernel(_loader, context, kernel, step), std::move(step)});
                continue;
            }
            const auto helper
                = findHelper(kernel, instance, step.kernel, matched->problem, matched->geometry);
            if(!helper)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    "gfx942_conv_wgrad instance has no helper of its plan in its engine");
            }
            steps.push_back({loadKernel(_loader, context, *helper, step), std::move(step)});
        }
        const auto bytes = matched->tensorBytes();
        auto transposes = conv_nchw::prepareTransposes(
            _loader, context, ENGINE_NAME, archiveOf(kernel), staged->staging);
        // The input transposes and the zero fill (dW, or the workspace a two-stage or
        // atomic direct instance adds into) as one launch.
        const auto ws = plan.workspace(wgrad::Buffer::WS);
        const auto zeroBytes
            = conv_nchw::wgradZeroBytes(plan.zeroDw,
                                        bytes[2],
                                        plan.zeroWs,
                                        ws ? std::optional<int64_t>(ws->bytes) : std::nullopt);
        auto prep = conv_nchw::preparePrep(
            _loader, context, ENGINE_NAME, archiveOf(kernel), staged->staging, zeroBytes, {});
        auto tail = prepareFoldTail(*matched, instance, steps, staged->staging, kernel, context);
        auto wgradPrepared = std::make_unique<PreparedConvWgrad>(matched->binding,
                                                                 bytes,
                                                                 std::move(steps),
                                                                 plan.workspaces,
                                                                 plan.zeroDw,
                                                                 plan.zeroWs,
                                                                 std::move(staged->staging),
                                                                 std::move(transposes));
        wgradPrepared->setPrep(std::move(prep));
        wgradPrepared->setTail(std::move(tail));
        return wgradPrepared;
    }

    /// A plan that ends in the Stage 2 fold (or the cast of a direct pipeline's fp32 dW)
    /// on a staged dW: its fold of the workspace's replicas, the cast and dW's transpose as
    /// one ConvNchwTail launch. The workspace holds [groups][replicas][K / groups][Y*X*C/G]
    /// fp32 partial sums (conv_wgrad_workspace_reduce), the last step's (wg_M, wg_N, ...,
    /// groups) values.
    std::optional<conv_nchw::PreparedTail> prepareFoldTail(const MatchedProblem& matched,
                                                           const wgrad::AotInstance& instance,
                                                           const std::vector<PreparedStep>& steps,
                                                           const conv_nchw::Staging& staging,
                                                           const KernelDefinition& kernel,
                                                           const MatchContext& context) const
    {
        if(steps.empty() || matched.dwFloat)
        {
            return std::nullopt;
        }
        const auto& last = steps.back().step;
        if(last.kernel != wgrad::PlanKernel::WS_REDUCE || last.abi != wgrad::Abi::WS_REDUCE
           || last.values.size() != wgrad::WS_REDUCE_KERNARG_NAMES.size())
        {
            return std::nullopt;
        }
        const int64_t replicas = instance.implicit ? wgrad::effectiveWsReplicas(*instance.implicit)
                                                   : wgrad::CAST_WS_REPLICAS;
        const int64_t wgM = last.values[0];
        const int64_t wgN = last.values[1];
        const int64_t groups = last.values[4];
        const auto source = conv_nchw::wgradFoldTailSource(
            staging, replicas, wgM, wgN, groups, instance.dtype == wgrad::ElementType::BF16);
        if(!source)
        {
            return std::nullopt;
        }
        return conv_nchw::prepareTail(
            _loader, context, ENGINE_NAME, archiveOf(kernel), staging, *source);
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& wgradPrepared = dynamic_cast<const PreparedConvWgrad&>(prepared);
        if(deviceBuffers == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "gfx942_conv_wgrad requires device buffers");
        }
        const auto& binding = wgradPrepared.binding();
        void* dy
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dy, deviceBuffers, numDeviceBuffers).ptr;
        void* x
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.x, deviceBuffers, numDeviceBuffers).ptr;
        void* dw
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dw, deviceBuffers, numDeviceBuffers).ptr;
        const auto& bytes = wgradPrepared.bytes();
        const auto& workspaces = wgradPrepared.workspaces();
        const auto& staging = wgradPrepared.staging();
        if(const auto refusal
           = wgrad::launchBuffersRefusal({reinterpret_cast<uintptr_t>(dy),
                                          reinterpret_cast<uintptr_t>(x),
                                          reinterpret_cast<uintptr_t>(dw)},
                                         bytes,
                                         reinterpret_cast<uintptr_t>(workspace),
                                         !workspaces.empty() || !staging.operands.empty()))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                           std::string(*refusal));
        }
        // The graph tensors, or their NHWC copies, in the operand order dY, X, dW.
        const std::array<void*, 3> tensors{dy, x, dw};
        const auto operands = conv_nchw::kernelOperands(staging, tensors, workspace);
        const auto region = [&](wgrad::Buffer name) -> std::pair<char*, int64_t> {
            switch(name)
            {
            case wgrad::Buffer::DY:
                return {static_cast<char*>(operands[0]), bytes[0]};
            case wgrad::Buffer::X:
                return {static_cast<char*>(operands[1]), bytes[1]};
            case wgrad::Buffer::DW:
                return {static_cast<char*>(operands[2]), bytes[2]};
            default:
                break;
            }
            for(const auto& entry : workspaces)
            {
                if(entry.name == name)
                {
                    return {static_cast<char*>(workspace) + entry.offset, entry.bytes};
                }
            }
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "gfx942_conv_wgrad plan binds a buffer it does not lay out");
        };
        // Every step below goes on the launch stream, so the plan stays stream-ordered.
        const auto stream = handle.getStream();
        // The NCHW inputs into their NHWC copies, ahead of every step that reads them; with
        // the zero fill in the same launch where it merged.
        const auto& merged = wgradPrepared.prep();
        const bool zeroMerged = merged && merged->plan.zeroTask >= 0;
        if(merged)
        {
            void* zero = nullptr;
            if(zeroMerged)
            {
                zero = wgradPrepared.zeroDw() ? operands[2] : region(wgrad::Buffer::WS).first;
            }
            conv_nchw::launchPrep(*merged, stream, tensors, workspace, zero, nullptr);
        }
        else
        {
            conv_nchw::launchInputTransposes(
                wgradPrepared.transposes(), stream, tensors, workspace);
        }
        if(wgradPrepared.zeroDw() && !zeroMerged)
        {
            // Split-K slices and the atomic direct pipelines accumulate into dW.
            checkHip(hipMemsetAsync(operands[2], 0, static_cast<size_t>(bytes[2]), stream),
                     "dW zero-fill");
        }
        if(wgradPrepared.zeroWs() && !zeroMerged)
        {
            // Two-stage slices and the atomic direct pipelines on a 16-bit dW accumulate
            // into the f32 scratch.
            const auto [ws, wsBytes] = region(wgrad::Buffer::WS);
            checkHip(hipMemsetAsync(ws, 0, static_cast<size_t>(wsBytes), stream),
                     "workspace zero-fill");
        }
        const auto& tail = wgradPrepared.tail();
        const auto& allSteps = wgradPrepared.steps();
        const size_t launchedSteps = allSteps.size() - (tail ? 1 : 0);
        for(size_t stepIndex = 0; stepIndex < launchedSteps; ++stepIndex)
        {
            const auto& [code, step] = allSteps[stepIndex];
            std::array<void*, 3> pointers{};
            std::array<int32_t, 3> sizes{};
            for(size_t i = 0; i < step.buffers.size(); ++i)
            {
                if(step.buffers[i] == wgrad::Buffer::NONE)
                {
                    continue;
                }
                auto [base, size] = region(step.buffers[i]);
                if(step.window && i < 2)
                {
                    // A batch-slice launch: its windows of dY and X.
                    base += (*step.window)[2 * i];
                    size = (*step.window)[2 * i + 1];
                }
                pointers[i] = base;
                sizes[i] = static_cast<int32_t>(size);
            }
            std::vector<void*> params;
            params.reserve(step.values.size() + 7);
            void* wsPointer = nullptr;
            if(step.abi == wgrad::Abi::FOLD)
            {
                params = {static_cast<void*>(pointers.data()),
                          static_cast<void*>(pointers.data() + 2),
                          static_cast<void*>(sizes.data()),
                          static_cast<void*>(sizes.data() + 2)};
            }
            else if(step.abi == wgrad::Abi::WS_REDUCE)
            {
                params = {static_cast<void*>(pointers.data()),
                          static_cast<void*>(pointers.data() + 2)};
            }
            else
            {
                params = {static_cast<void*>(pointers.data()),
                          static_cast<void*>(pointers.data() + 1),
                          static_cast<void*>(pointers.data() + 2),
                          static_cast<void*>(sizes.data()),
                          static_cast<void*>(sizes.data() + 1),
                          static_cast<void*>(sizes.data() + 2)};
            }
            for(size_t i = 0; i < step.values.size(); ++i)
            {
                if(step.abi == wgrad::Abi::IMPLICIT_TWO_STAGE && i == wgrad::TWO_STAGE_WS_POSITION)
                {
                    wsPointer = region(wgrad::Buffer::WS).first;
                    params.push_back(static_cast<void*>(&wsPointer));
                }
                params.push_back(const_cast<int32_t*>(&step.values[i]));
            }
            code.kernelForStream(stream).launchWithParams(stream, params.data());
        }
        if(tail)
        {
            // The last step's fold and cast, stored straight into the NCHW dW.
            const auto source = allSteps.back().step.buffers[0];
            conv_nchw::launchTail(*tail, stream, region(source).first, tensors);
            return;
        }
        // An NCHW dW out of its NHWC copy, after the last step wrote it.
        conv_nchw::launchOutputTransposes(wgradPrepared.transposes(), stream, tensors, workspace);
    }

private:
    const compilation::KpackKernelLoader& _loader;
};

/// Drops from @p keep the candidates the long-reduction numerics rule refuses on
/// @p matched's problem: implicit-GEMM instances (wgrad::refusedOnLongReduction) and the
/// native NCHW dense ones (wgrad::nativeRefusedOnLongReduction). A correctness refusal, as
/// the numerics table: it drops the last candidate too, and another engine serves the
/// problem.
void dropRefusedOnLongReduction(const MatchedProblem& matched,
                                const std::vector<const KernelDefinition*>& candidates,
                                std::vector<bool>& keep)
{
    const auto reduction = matched.problem.n * matched.geometry.ho * matched.geometry.wo;
    for(size_t i = 0; i < candidates.size() && i < keep.size(); ++i)
    {
        if(!keep[i])
        {
            continue;
        }
        AotPrepared scratch;
        const auto& prepared = preparedOf(*candidates[i], scratch);
        if(prepared.instance && prepared.instance->implicit
           && wgrad::refusedOnLongReduction(*prepared.instance->implicit, reduction))
        {
            keep[i] = false;
        }
        else if(prepared.native && prepared.native->family == native::WgradFamily::DENSE
                && wgrad::nativeRefusedOnLongReduction(
                    prepared.native->twoStage, prepared.native->split, reduction))
        {
            keep[i] = false;
        }
    }
}

/// The candidate filter: the numerics refusals (gfx942_conv_wgrad_numerics_refusal and the
/// long-reduction rule) of the matched problem; every other serving instance is a candidate
/// and the ranker chooses.
std::vector<bool> aotCandidateFilter(const MatchContext& context,
                                     const BoundTokens& bound,
                                     const std::vector<const KernelDefinition*>& candidates)
{
    std::vector<bool> keep(candidates.size(), true);
    if(const auto matched = matchedFromBound(context, bound))
    {
        gfx942_conv_wgrad_numerics_refusal::apply(matched->problem, candidates, keep);
        dropRefusedOnLongReduction(*matched, candidates, keep);
    }
    return keep;
}

/// The native packs' dispatch symbols (the bundle's gfx942_conv_wgrad_aot_nchw_*.udd.json)
/// and their handlers.
void registerNativeWgradSymbols(SymbolScope<Handle>& scope)
{
    static const native::NativeWgradEngine s_engine{
        ENGINE_NAME,
        "gfx942_conv_wgrad",
        &native::matchWgrad<&matchProblem, &nativeKernelPlan, &preparedOf>,
        DY_TOKEN,
        X_TOKEN,
        DW_TOKEN};
    static const compilation::KpackKernelLoader s_loader(gfx942ConvWgradAotKpackModuleCache());
    static const native::WgradDispatchHandlers s_handlers(s_engine, s_loader);
    s_handlers.registerSymbols(scope, "hipkernel.gfx942_conv_wgrad_aot");
}

const ConvWgradDispatchHandler& dispatchHandler()
{
    // The registries retain non-owning pointers; both dependencies live for the process,
    // including across provider handle destruction and recreation.
    static const compilation::KpackKernelLoader s_loader(gfx942ConvWgradAotKpackModuleCache());
    static const ConvWgradDispatchHandler s_handler(s_loader);
    return s_handler;
}

} // namespace

compilation::KpackModuleCache& gfx942ConvWgradAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void registerGfx942ConvWgradAotSymbols(SymbolScope<Handle>& scope)
{
    conv3d_few_channels::registerWgradSymbols(scope);
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &aotKernelMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &aotCandidateFilter);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &aotPrepare);
    scope.add(std::string(SCORE_SYMBOL), &aotScore);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
    registerNativeWgradSymbols(scope);
    conv_dw3d::registerGfx942WgradSymbols(scope);
    conv3d_grouped::registerGfx942Symbols(scope, conv_aot::Direction::WGRAD);
    conv_igw3d::registerGfx942Symbols(scope);
    conv3d_wan::registerWgradSymbols(scope);
}

void resetGfx942ConvWgradAotModuleCache()
{
    gfx942ConvWgradAotKpackModuleCache().clear();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
