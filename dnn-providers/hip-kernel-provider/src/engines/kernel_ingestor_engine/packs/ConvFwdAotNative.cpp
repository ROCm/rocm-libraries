// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dDenseNative.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dFewChannelsNative.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dGroupedNative.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dIgNative.hpp"
#include "engines/kernel_ingestor_engine/packs/Conv3dWanNative.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAot3dFold.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvColdRefusal.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvDirectLabelGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvDw3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFlexGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFwdAotSelection.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvIg3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeFwdGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1250ConvFwdGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx950ConvFwdGeometry.hpp"

/**
 * @file ConvFwdAotNative.cpp
 * @brief hipkernel:Gfx950ConvFwdAot, hipkernel:Gfx942ConvFwdAot and hipkernel:Gfx1250ConvFwdAot:
 * rocKE's shape-generic forward-convolution AOT instances.
 *
 * One native pack for the three engines, as ConvDgradAotNative.cpp is for dgrad: the graph
 * match, the kernel matcher, the candidate filter, the score and the dispatch are written
 * once over an Engine (its arch, wave size, symbols and tokens). What differs is how a
 * kernel's metadata decodes into an instance and how that instance admits and launches a
 * problem: on gfx950 and gfx942 conv::AotInstance and conv::DirectInstance
 * (Gfx950ConvFwdGeometry.hpp; the gfx942 engine shares gfx950's decoding and launch rules
 * and refuses only the gfx950-only windowed depthwise kernel, Engine::windowedDepthwise),
 * on gfx1250 a gfx1250_conv_fwd::CatalogKernel (Gfx1250ConvFwdGeometry.hpp, the port of
 * rocKE's dispatcher for that arch's instance list). Both launch through rocKE's two
 * forward conv ABIs (conv_abi.py), so one dispatch handler runs both.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace conv = gfx950_conv_fwd;
namespace sel = conv_fwd_aot;
namespace gfx1250 = gfx1250_conv_fwd;
namespace native = conv_nchw_native;
namespace flex = conv_flex;
namespace direct_label = conv_direct_label;

namespace
{

using conv_aot::findTensor;

/// One forward AOT engine of this pack: the device it runs on and the names it registers.
struct Engine
{
    std::string_view arch;
    int64_t waveSize;
    std::string_view name;
    /// Whether the engine launches direct_depthwise_win: its Toeplitz MFMA form is
    /// gfx950-only, so the gfx942 engine refuses a win kernel its packs might carry.
    bool windowedDepthwise;
    /// Whether the engine plans a conv whose filter covers its whole unpadded NCHW input as
    /// a 1x1 conv on C * H * W channels (conv_aot::fullWindowView): off until the engine's
    /// own kernels have been checked on that view.
    bool fullWindowView;
    std::string_view graphMatcherSymbol;
    std::string_view kernelMatcherSymbol;
    std::string_view scoreSymbol;
    std::string_view dispatchSymbol;
    /// The packs of split-C kernels (make_conv_aot_config.SPLIT_C_DISPATCH): two launches.
    std::string_view splitCDispatchSymbol;
    std::string_view xToken;
    std::string_view wToken;
    std::string_view yToken;
    /// The whole matched problem, so a kernel matcher reads it from what graph_match bound
    /// instead of walking the graph again for every kernel: problemTokenValues() order.
    /// Private (`_`): the graph features already describe the problem, so it is no feature.
    std::string_view problemToken;
    compilation::KpackModuleCache& (*moduleCache)();
    /// The packs of two-launch label kernels (make_conv_direct_label_kdp.py, rr): launches
    /// "wfmt" and "conv". Empty: the engine ships none. `= {}` lets engines without them
    /// leave the field out (-Wmissing-field-initializers).
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::string_view labelRrDispatchSymbol = {};
    /// The packs of native-NCHW pw: kernels (make_conv_nchw_native_kdp.RECIPE_LAUNCHES):
    /// launches "subsample" and "conv". Empty: the engine ships none.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::string_view nativePwDispatchSymbol = {};
    /// How the engine takes 3-D graphs.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    conv_aot::Conv3dSupport conv3d = {};
};

/// The size of problemToken's value (problemTokenValues()).
constexpr size_t PROBLEM_TOKEN_SIZE = 21;

constexpr Engine GFX950_ENGINE{"gfx950",
                               64,
                               "hipkernel:Gfx950ConvFwdAot",
                               true,
                               true,
                               "hipkernel.gfx950_conv_fwd_aot.graph_match",
                               "hipkernel.gfx950_conv_fwd_aot.kernel_match",
                               "hipkernel.gfx950_conv_fwd_aot.score",
                               "hipkernel.gfx950_conv_fwd_aot.dispatch",
                               "hipkernel.gfx950_conv_fwd_aot.split_c_dispatch",
                               "gfx950_conv_fwd.x.uid",
                               "gfx950_conv_fwd.w.uid",
                               "gfx950_conv_fwd.y.uid",
                               "_gfx950_conv_fwd.problem",
                               &gfx950ConvFwdAotKpackModuleCache,
                               "hipkernel.gfx950_conv_fwd_aot.label_rr_dispatch",
                               "hipkernel.gfx950_conv_fwd_aot.nchw_pw_dispatch",
                               {true, conv_aot::Folds::ALL}};
constexpr Engine GFX942_ENGINE{"gfx942",
                               64,
                               "hipkernel:Gfx942ConvFwdAot",
                               false,
                               true,
                               "hipkernel.gfx942_conv_fwd_aot.graph_match",
                               "hipkernel.gfx942_conv_fwd_aot.kernel_match",
                               "hipkernel.gfx942_conv_fwd_aot.score",
                               "hipkernel.gfx942_conv_fwd_aot.dispatch",
                               "hipkernel.gfx942_conv_fwd_aot.split_c_dispatch",
                               "gfx942_conv_fwd.x.uid",
                               "gfx942_conv_fwd.w.uid",
                               "gfx942_conv_fwd.y.uid",
                               "_gfx942_conv_fwd.problem",
                               &gfx942ConvFwdAotKpackModuleCache,
                               "",
                               "",
                               {true, conv_aot::Folds::UNCOVERED}};
/// gfx1250 ships no split-C kernel, so it registers no split-C dispatch.
constexpr Engine GFX1250_ENGINE{"gfx1250",
                                32,
                                "hipkernel:Gfx1250ConvFwdAot",
                                false,
                                false,
                                "hipkernel.gfx1250_conv_fwd_aot.graph_match",
                                "hipkernel.gfx1250_conv_fwd_aot.kernel_match",
                                "hipkernel.gfx1250_conv_fwd_aot.score",
                                "hipkernel.gfx1250_conv_fwd_aot.dispatch",
                                "",
                                "gfx1250_conv_fwd_aot.x.uid",
                                "gfx1250_conv_fwd_aot.w.uid",
                                "gfx1250_conv_fwd_aot.y.uid",
                                "_gfx1250_conv_fwd_aot.problem",
                                &gfx1250ConvFwdAotKpackModuleCache};

/// Whether @p engine is the gfx1250 one, whose instances are gfx1250_conv_fwd kernels.
constexpr bool isGfx1250(const Engine& engine)
{
    return engine.waveSize == GFX1250_ENGINE.waveSize && engine.arch == GFX1250_ENGINE.arch;
}

struct Binding
{
    int64_t x;
    int64_t w;
    int64_t y;
};

struct MatchedProblem
{
    Binding binding;
    conv::Problem problem;
    /// The whole problem's geometry, or, when a tensor's byte count passes the i32
    /// launch ABI, the geometry of its largest batch chunk (wholeGeometry false).
    conv::Geometry geometry;
    data_objects::DataType dtype;
    /// conv::nongroupedBatchChunks of the problem: empty when one launch serves it.
    std::vector<int64_t> batchChunks;
    /// Whether geometry is the whole problem's, so a single-launch kernel can run it.
    bool wholeGeometry = true;
    /// How the graph stores X, W and Y.
    std::array<conv_aot::Layout, 3> layouts{
        conv_aot::Layout::NHWC, conv_aot::Layout::NHWC, conv_aot::Layout::NHWC};
    /// How the operands of a folded 3-D graph are stored (conv_aot::foldTo2d); the default
    /// for a 2-D graph.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    conv_aot::DepthFold depth = {};
    /// The graph's channel count when @c problem was lifted to a zero-padded one
    /// (liftedChannels), else 0: X and W then reach the kernels as padded NHWC copies.
    int64_t realC = 0;
};

/// The channel count an NCHW graph of @p p runs at: C rounded up to a multiple of 32 when
/// it is not a multiple of 8 (every vectorised implicit-GEMM load refuses such a C), from
/// 224 channels up. nullopt: the problem runs as it is. NHWC and grouped graphs never lift.
std::optional<int64_t> liftedChannels(const conv::Problem& p,
                                      const std::array<conv_aot::Layout, 3>& layouts)
{
    constexpr int64_t MIN_C = 224;
    constexpr int64_t MULTIPLE = 32;
    if(layouts[0] != conv_aot::Layout::NCHW || layouts[1] != conv_aot::Layout::NCHW || p.groups != 1
       || p.c < MIN_C || p.c % 8 == 0)
    {
        return std::nullopt;
    }
    return (p.c + MULTIPLE - 1) / MULTIPLE * MULTIPLE;
}

/// @p matched's problem as the graph states it (channels not padded).
conv::Problem realProblem(const MatchedProblem& matched)
{
    auto p = matched.problem;
    if(matched.realC > 0)
    {
        p.c = matched.realC;
    }
    return p;
}

/// The AOT problem block of one family's ABI, the arguments after the leading six.
using ConvKernargs = std::variant<conv::ImplicitGemmKernargs, conv::DirectKernargs>;

/// One launch of a batch-split kernel: the images it computes, after those of the
/// launches before it, as a problem of its own.
struct BatchChunkLaunch
{
    int64_t images;
    conv::LaunchGeometry geometry;
    ConvKernargs kernargs;
    std::array<int32_t, 3> tensorBytes;
};

/// The trailing Stage 1 arguments of a label-carried split-K forward kernel (ws_ptr is the
/// workspace) and Stage 2's (conv_fwd_split_k_reduce: ws_ptr, d_ptr, elems, ws_bytes,
/// d_bytes, ks_count). Mirrors ConvArgs._split_values and _extras_and_grid in rocKE.
struct SplitKLaunch
{
    int32_t ks;
    int32_t ksCount;
    int32_t elems;
    int32_t wsBytes;
};

/// Everything a kernel needs at launch beyond the bound device pointers. A split-C
/// direct kernel launches twice: its conv pass writes fp32 partial sums into a workspace
/// of workspaceBytes, and the fold (reduce, same kernargs) sums them into the output.
/// A batch-split kernel launches once per entry of batchChunks, each on a window of the
/// activation and output; geometry and kernargs are then the first chunk's.
struct ConvLaunch
{
    conv::LaunchGeometry geometry;
    ConvKernargs kernargs;
    std::optional<conv::LaunchGeometry> reduce = std::nullopt;
    int64_t workspaceBytes = 0;
    // `= {}` keeps the two-field aggregate inits clear of -Wmissing-field-initializers.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<BatchChunkLaunch> batchChunks = {};
    /// The NHWC copies of the graph's NCHW operands, after workspaceBytes of the split-C
    /// partial sums; its workspaceBytes is the launch's whole workspace.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    conv_nchw::Staging staging = {};
    /// A label-carried split-K implicit-GEMM kernel: Stage 1 into the fp32
    /// [ksCount][M][K] slabs at the start of the workspace (reduce = Stage 2's grid).
    std::optional<SplitKLaunch> splitK = std::nullopt;
    /// An rr label kernel's first launch (direct_fwd_rr_wfmt: W into the formatted weights
    /// at workspace offset 0), its i32 arguments (C and K per group) and the formatted
    /// weights' bytes, which the conv then reads as its filter.
    std::optional<conv::LaunchGeometry> wfmt = std::nullopt;
    std::array<int32_t, 2> wfmtArgs{};
    int32_t wfmtBytes = 0;
    /// A native-NCHW instance's plan (ConvNchwNativeFwdGeometry.hpp) and its filter
    /// staging; geometry/kernargs/reduce above restate the plan's conv and reduce launches.
    std::optional<native::FwdPlan> nativePlan = std::nullopt;
    native::WeightStaging nativeStaging = {};
    /// The split-C fp32 partial slabs of the output at the start of the workspace, one per
    /// split, that reduce folds; 0 without a split-C fold.
    int64_t splitSlabs = 0;
    /// A native pw: kernel's first launch (direct_nchw_subsample2: Xs at workspace offset
    /// 0, which the conv then reads as its input).
    std::optional<conv::LaunchGeometry> subsample = std::nullopt;
    /// The launch runs the lifted problem (liftedOf) instead of the graph's.
    bool lifted = false;
};

using conv_aot::hasSpatialRankTwo;
using conv_aot::isDeviceTensor;
using conv_aot::packedLayout;

/// Whether @p output is packed in @p matched's output layout (NHWK, or NKHW through an
/// NHWC copy) with @p matched's inferred convolution dimensions.
/// hipDNN's frontend infers a sole, non-virtual graph output's dims/strides during
/// Graph::build()'s validate() pass, strictly before engine matching, so this already
/// holds by match time -- matchProblem relies on it to decline a graph whose output
/// isn't packed instead of matching it and failing later in prepare().
bool outputMatches(const data_objects::TensorAttributes* output, const MatchedProblem& matched)
{
    if(output != nullptr && output->dims() != nullptr && output->dims()->size() == 5)
    {
        // A folded 3-D graph: [N, K, Do, Ho, Wo], checked against the graph by matchConv3d.
        const auto* dims = output->dims();
        return conv_aot::hasPackedStrides3d(output, matched.layouts[2])
               && dims->Get(0) * dims->Get(2) * dims->Get(3) * dims->Get(4)
                      == matched.problem.n * matched.geometry.ho * matched.geometry.wo
               && dims->Get(1) == matched.problem.k;
    }
    return conv_aot::hasPackedStrides(output, matched.layouts[2])
           && output->dims()->Get(0) == matched.problem.n
           && output->dims()->Get(1) == matched.problem.k
           && output->dims()->Get(2) == matched.geometry.ho
           && output->dims()->Get(3) == matched.geometry.wo;
}

/// The match of @p problem: its whole geometry, or, for a batch rocKE runs in pieces
/// (conv::nongroupedBatchChunks) whose tensors pass the i32 launch ABI, its largest
/// chunk's, which only a batch-split launch reads.
std::optional<MatchedProblem> matchedOf(const Binding& binding,
                                        const conv::Problem& problem,
                                        data_objects::DataType dtype,
                                        const std::array<conv_aot::Layout, 3>& layouts,
                                        const conv_aot::DepthFold& depth = {},
                                        int64_t realC = 0)
{
    auto chunks = conv::nongroupedBatchChunks(problem);
    if(const auto geometry = conv::deriveGeometry(problem))
    {
        return MatchedProblem{
            binding, problem, *geometry, dtype, std::move(chunks), true, layouts, depth, realC};
    }
    if(chunks.empty())
    {
        return std::nullopt;
    }
    auto largest = problem;
    largest.n = chunks.front();
    const auto geometry = conv::deriveGeometry(largest);
    if(!geometry)
    {
        return std::nullopt;
    }
    return MatchedProblem{
        binding, problem, *geometry, dtype, std::move(chunks), false, layouts, depth, realC};
}

/// @p matched with its channels lifted (liftedChannels); nullopt when there is nothing to lift.
/// A strided NCDHW X (DepthFold::samples) has no zero-padded copy.
std::optional<MatchedProblem> liftedOf(const MatchedProblem& matched)
{
    const auto channels = matched.realC > 0 || matched.depth.samples
                              ? std::nullopt
                              : liftedChannels(matched.problem, matched.layouts);
    if(!channels)
    {
        return std::nullopt;
    }
    auto problem = matched.problem;
    problem.c = *channels;
    return matchedOf(
        matched.binding, problem, matched.dtype, matched.layouts, matched.depth, matched.problem.c);
}

/// The match of a 3-D graph the engine plans as the 2-D problem that computes it
/// (conv_aot::foldTo2d, Conv3dSupport::folds); nullopt for every other graph.
template <const Engine& E>
std::optional<MatchedProblem> matchFolded(const MatchContext& context)
{
    const auto match3d
        = conv_aot::matchConv3d<data_objects::ConvolutionFwdAttributes,
                                data_objects::NodeAttributes::ConvolutionFwdAttributes>(
            context, E.arch, E.waveSize);
    // A graph left to the 3-D packs.
    const bool covered
        = match3d && E.conv3d.folds == conv_aot::Folds::UNCOVERED && conv_ig3d::serves(*match3d);
    const auto fold = match3d && !covered ? conv_aot::foldTo2d(*match3d) : std::nullopt;
    if(!fold)
    {
        return std::nullopt;
    }
    const conv::Problem problem{fold->n,
                                fold->c,
                                fold->k,
                                fold->hi,
                                fold->wi,
                                fold->y,
                                fold->x,
                                fold->strideH,
                                fold->strideW,
                                fold->padH,
                                fold->padW,
                                1,
                                1,
                                1};
    return matchedOf(Binding{match3d->uids[0], match3d->uids[1], match3d->uids[2]},
                     problem,
                     match3d->dtype,
                     fold->layouts,
                     fold->depth);
}

template <const Engine& E>
std::optional<MatchedProblem> matchProblem(const MatchContext& context)
{
    if constexpr(E.conv3d.folds != conv_aot::Folds::NONE)
    {
        if(auto folded = matchFolded<E>(context))
        {
            return folded;
        }
    }
    if(!context.graph.isValid() || context.graph.getGraph().is_override_shape_enabled()
       || !hipdnn_plugin_sdk::archMatches(
           context.deviceProperties.gcnArchName, E.arch, hipdnn_plugin_sdk::ArchMatchMode::PREFIX)
       || context.deviceProperties.warpSize != E.waveSize || context.graph.nodeCount() != 1)
    {
        return std::nullopt;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::ConvolutionFwdAttributes
       || node.attributes() == nullptr || node.computeDataType() != data_objects::DataType::FLOAT)
    {
        return std::nullopt;
    }
    const auto& attributes = node.attributesAs<data_objects::ConvolutionFwdAttributes>();
    if(attributes.conv_mode() != data_objects::ConvMode::CROSS_CORRELATION
       || !hasSpatialRankTwo(attributes.pre_padding())
       || !hasSpatialRankTwo(attributes.post_padding()) || !hasSpatialRankTwo(attributes.stride())
       || !hasSpatialRankTwo(attributes.dilation()))
    {
        return std::nullopt;
    }
    for(flatbuffers::uoffset_t axis = 0; axis < 2; ++axis)
    {
        if(attributes.pre_padding()->Get(axis) != attributes.post_padding()->Get(axis))
        {
            return std::nullopt;
        }
    }

    const Binding binding{
        attributes.x_tensor_uid(), attributes.w_tensor_uid(), attributes.y_tensor_uid()};
    const auto* x = findTensor(context, binding.x);
    const auto* w = findTensor(context, binding.w);
    const auto* y = findTensor(context, binding.y);
    if(binding.x == binding.w || binding.x == binding.y || binding.w == binding.y
       || !isDeviceTensor(x) || !isDeviceTensor(w) || !isDeviceTensor(y)
       || x->data_type() != w->data_type() || x->data_type() != y->data_type())
    {
        return std::nullopt;
    }
    // Each operand packed NHWC or NCHW (W as KYXC or KCYX), the latter through an NHWC
    // copy (conv_nchw).
    auto xLayout = packedLayout(x);
    auto wLayout = packedLayout(w);
    const auto yLayout = packedLayout(y);
    if(!xLayout || !wLayout || !yLayout)
    {
        return std::nullopt;
    }
    const auto* xDims = x->dims();
    const auto* wDims = w->dims();
    // hipDNN carries no groups attribute: a filter holding C / groups channels encodes it.
    // The layout checks above already made both channel counts positive.
    const auto channelsPerGroup = wDims->Get(1);
    if(channelsPerGroup <= 0 || xDims->Get(1) % channelsPerGroup != 0)
    {
        return std::nullopt;
    }
    const auto groups = xDims->Get(1) / channelsPerGroup;
    // Both engines cap groups at 65535 (gfx950's gridDim.z carries the group), and each
    // group owns K / groups output channels.
    if(groups < 1 || groups > 65535 || wDims->Get(0) % groups != 0)
    {
        return std::nullopt;
    }
    // A filter covering the whole unpadded X is a 1x1 conv on C * H * W channels (a view of
    // the same bytes, no copy).
    int64_t channels = xDims->Get(1);
    int64_t hi = xDims->Get(2);
    int64_t wi = xDims->Get(3);
    int64_t fy = wDims->Get(2);
    int64_t fx = wDims->Get(3);
    int64_t strideH = attributes.stride()->Get(0);
    int64_t strideW = attributes.stride()->Get(1);
    if(E.fullWindowView
       && conv_aot::fullWindowView(channels,
                                   hi,
                                   wi,
                                   channelsPerGroup,
                                   fy,
                                   fx,
                                   attributes.pre_padding()->Get(0),
                                   attributes.pre_padding()->Get(1),
                                   attributes.dilation()->Get(0),
                                   attributes.dilation()->Get(1),
                                   conv_aot::hasPackedStrides(x, conv_aot::Layout::NCHW),
                                   conv_aot::hasPackedStrides(w, conv_aot::Layout::NCHW),
                                   true))
    {
        channels *= hi * wi;
        hi = wi = fy = fx = 1;
        strideH = strideW = 1;
        xLayout = wLayout = conv_aot::Layout::NHWC;
    }
    const conv::Problem problem{xDims->Get(0),
                                channels,
                                wDims->Get(0),
                                hi,
                                wi,
                                fy,
                                fx,
                                strideH,
                                strideW,
                                attributes.pre_padding()->Get(0),
                                attributes.pre_padding()->Get(1),
                                attributes.dilation()->Get(0),
                                attributes.dilation()->Get(1),
                                groups};
    // Grouped pointwise graphs are matched too. rocKE's pointwise shortcut ignores groups,
    // but no packaged pointwise binary is grouped (the adapter refuses to build one) and
    // conv::implicitGemmServes gives a grouped graph only grouped binaries, which index
    // through their descriptors.
    auto matched = matchedOf(binding, problem, x->data_type(), {*xLayout, *wLayout, *yLayout});
    if(!matched || !outputMatches(y, *matched))
    {
        return std::nullopt;
    }
    return matched;
}

/// PROBLEM_TOKEN's value: the binding, the problem in conv::Problem's field order, the
/// dtype, the layouts of X, W and Y, then a folded 3-D graph's depth fold. The geometry
/// is derived from the problem again on reading.
std::vector<int64_t> problemTokenValues(const MatchedProblem& matched)
{
    const auto p = realProblem(matched);
    std::vector<int64_t> values{matched.binding.x,
                                matched.binding.w,
                                matched.binding.y,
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
                                static_cast<int64_t>(matched.layouts[0]),
                                static_cast<int64_t>(matched.layouts[1]),
                                static_cast<int64_t>(matched.layouts[2])};
    conv_aot::appendDepthFold(values, matched.depth);
    return values;
}

/// The problem graphMatches resolved for @p context, read back from @p bound: the SDK
/// passes every kernel matcher what graph_match bound for that same context. Falls back
/// to matching the graph when the token is absent, as for a caller with no graph match.
template <const Engine& E>
std::optional<MatchedProblem> matchedFromBound(const MatchContext& context,
                                               const BoundTokens& bound)
{
    static const std::string s_problemToken(E.problemToken);
    const auto it = bound.find(s_problemToken);
    const auto* values
        = it == bound.end() ? nullptr : std::get_if<std::vector<int64_t>>(&it->second);
    if(!conv_aot::isProblemToken(values, PROBLEM_TOKEN_SIZE))
    {
        return matchProblem<E>(context);
    }
    const auto& v = *values;
    const conv::Problem problem{
        v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15], v[16]};
    return matchedOf(
        Binding{v[0], v[1], v[2]},
        problem,
        static_cast<data_objects::DataType>(v[17]),
        {conv_aot::layoutOf(v[18]), conv_aot::layoutOf(v[19]), conv_aot::layoutOf(v[20])},
        conv_aot::depthFoldOf(v, PROBLEM_TOKEN_SIZE));
}

template <const Engine& E>
std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchProblem<E>(context);
    if(!matched)
    {
        if constexpr(E.conv3d.packs)
        {
            // A true 3-D graph, or one the engine leaves to the 3-D packs: bound for those only
            // (every 2-D kernel refuses it).
            auto match3d
                = conv_aot::matchConv3d<data_objects::ConvolutionFwdAttributes,
                                        data_objects::NodeAttributes::ConvolutionFwdAttributes>(
                    context, E.arch, E.waveSize);
            const bool unfolded
                = match3d && E.conv3d.folds != conv_aot::Folds::ALL && conv_ig3d::serves(*match3d);
            if(match3d && (unfolded || conv_aot::trueConv3dServed(*match3d)))
            {
                match3d->packsOnly = true;
                return conv_aot::bindConv3d(*match3d, {E.xToken, E.wToken, E.yToken});
            }
        }
        return std::nullopt;
    }
    BoundTokens tokens{{std::string(E.xToken), matched->binding.x},
                       {std::string(E.wToken), matched->binding.w},
                       {std::string(E.yToken), matched->binding.y},
                       {std::string(E.problemToken), problemTokenValues(*matched)}};
    if constexpr(E.conv3d.folds == conv_aot::Folds::ALL)
    {
        // A folded 3-D graph the native-NCDHW implicit-GEMM pack also serves: its kernels read
        // the 3-D problem, every other one the 2-D problem.
        const auto match3d
            = conv_aot::matchConv3d<data_objects::ConvolutionFwdAttributes,
                                    data_objects::NodeAttributes::ConvolutionFwdAttributes>(
                context, E.arch, E.waveSize);
        if(match3d && conv_ig3d::serves(*match3d))
        {
            tokens.emplace(conv_aot::PROBLEM3D_TOKEN, conv_aot::match3dTokenValues(*match3d));
        }
    }
    return tokens;
}

template <typename T>
bool metadataEquals(const KernelDefinition& kernel, const char* field, const T& expected)
{
    const auto it = kernel.metadata.find(field);
    if(it == kernel.metadata.end())
    {
        return false;
    }
    const auto* value = std::get_if<T>(&it->second);
    return value != nullptr && *value == expected;
}

std::optional<int64_t> intMetadata(const KernelDefinition& kernel, const char* field)
{
    const auto it = kernel.metadata.find(field);
    const auto* value = it == kernel.metadata.end() ? nullptr : std::get_if<int64_t>(&it->second);
    return value == nullptr ? std::nullopt : std::optional<int64_t>(*value);
}

const std::string* stringMetadata(const KernelDefinition& kernel, const char* field)
{
    const auto it = kernel.metadata.find(field);
    return it == kernel.metadata.end() ? nullptr : std::get_if<std::string>(&it->second);
}

/// Whether @p kernel's implicit-GEMM pipeline has the launch this pack computes. These
/// pipelines all launch warp_m * warp_n * 64 threads over an (N-tiles, M-tiles, groups)
/// grid with static LDS; "wavelet" appends load waves and is not accepted.
bool hasReviewedPipeline(const KernelDefinition& kernel)
{
    const auto* pipelineName = stringMetadata(kernel, "pipeline");
    return pipelineName != nullptr
           && (*pipelineName == "mem" || *pipelineName == "compv3" || *pipelineName == "compv4"
               || *pipelineName == "basic");
}

// ---- Shape-generic AOT instances ----
//
// Each kernel is one rocKE forward KernelIdentity, implicit GEMM or direct: its metadata
// holds tuning and capability fields only, and the problem reaches the kernel as AOT
// arguments computed from the graph. Matching is therefore a capability check
// (conv::aotInstanceLaunch, conv::directInstanceLaunch, gfx1250::servedPlan), not an
// equality on the geometry.

/// The launches of a split-C kernel's `sources` (make_conv_aot_config.SPLIT_C_LAUNCHES).
constexpr const char* SPLIT_C_CONV_LAUNCH = "conv";
constexpr const char* SPLIT_C_REDUCE_LAUNCH = "reduce";
/// The launches of an rr label kernel's `sources` (convolution_direct_label.RR_LAUNCHES).
constexpr const char* LABEL_RR_WFMT_LAUNCH = "wfmt";
constexpr const char* LABEL_RR_CONV_LAUNCH = "conv";
/// The launches of a native pw: kernel's `sources`
/// (make_conv_nchw_native_kdp.RECIPE_LAUNCHES).
constexpr const char* NATIVE_PW_SUBSAMPLE_LAUNCH = "subsample";
constexpr const char* NATIVE_PW_CONV_LAUNCH = "conv";

/// Integer instance fields; supports_gfx950_conv_fwd_aot validated every one at build.
constexpr std::array<const char*, 13> AOT_INT_FIELDS{"tile_m",
                                                     "tile_n",
                                                     "tile_k",
                                                     "warp_m",
                                                     "warp_n",
                                                     "warp_tile_m",
                                                     "warp_tile_n",
                                                     "warp_tile_k",
                                                     "vector_size_a",
                                                     "vector_size_b",
                                                     "vector_size_c",
                                                     "async_chunk_a",
                                                     "async_chunk_b"};
constexpr std::array<const char*, 3> AOT_FLAG_FIELDS{"unroll_k", "async_dma", "grouped"};
/// What a direct instance compiles in, in conv::DirectCapabilities order.
constexpr std::array<const char*, 8> AOT_DIRECT_FIELDS{
    "filter_h", "filter_w", "stride_h", "stride_w", "pad_h", "pad_w", "dilation_h", "dilation_w"};

/// The block knobs after block_w and block_waves, with the KMD default each holds where
/// its variant does not use it (_AOT_DIRECT_KNOB_DEFAULTS in convolution_forward.py, less
/// the string "atom"). iglp -1 and waves_per_eu 0 stand for rocKE's None.
constexpr std::array<std::pair<const char*, int64_t>, 20> AOT_DIRECT_KNOB_DEFAULTS{{
    {"block_h", 0},
    {"unroll_rows", 0},
    {"block_q", 0},
    {"block_groups", 0},
    {"double_buffer", 0},
    {"cpg", 0},
    {"kpg", 0},
    {"tile_h", 0},
    {"tile_w", 0},
    {"tile_k_out", 0},
    {"ck", 0},
    {"waves_m", 0},
    {"waves_n", 0},
    {"swizzle_wgm", 0},
    {"iglp", -1},
    {"waves_per_eu", 0},
    {"group_merge", 1},
    {"split_c", 1},
    {"prefetch_rows", 0},
    {"w_fold", 0},
}};

/// The fields of block_w, block_waves, AOT_DIRECT_KNOB_DEFAULTS and "atom" that
/// @p variant states (AOT_DIRECT_KNOBS and _AOT_DIRECT_EXTRA_FIELDS in
/// convolution_forward.py); every other one must hold its default.
bool aotDirectVariantUses(conv::DirectVariant variant, std::string_view field)
{
    const auto among = [&](std::initializer_list<std::string_view> fields) {
        return std::find(fields.begin(), fields.end(), field) != fields.end();
    };
    switch(variant)
    {
    case conv::DirectVariant::STD:
        return among({"block_w", "block_waves"});
    case conv::DirectVariant::SPATIAL:
        return among({"block_waves"});
    case conv::DirectVariant::TILED:
        return among({"block_w", "block_h", "block_waves", "unroll_rows"});
    case conv::DirectVariant::COL:
        return among({"block_w", "block_h", "block_waves"});
    case conv::DirectVariant::GROUPED:
        return among({"block_h", "block_q", "block_groups", "double_buffer", "cpg", "kpg"});
    case conv::DirectVariant::NONGROUPED:
        return among({"tile_h",
                      "tile_w",
                      "tile_k_out",
                      "ck",
                      "waves_m",
                      "waves_n",
                      "atom",
                      "swizzle_wgm",
                      "iglp",
                      "waves_per_eu",
                      "split_c"});
    case conv::DirectVariant::GROUPED_HALO:
        return among({"tile_h",
                      "tile_w",
                      "tile_k_out",
                      "ck",
                      "waves_m",
                      "waves_n",
                      "atom",
                      "swizzle_wgm",
                      "iglp",
                      "waves_per_eu",
                      "group_merge"});
    case conv::DirectVariant::WIN:
        return among({"block_waves", "block_h", "cpg", "kpg", "prefetch_rows", "w_fold"});
    case conv::DirectVariant::NONE:
    default:
        return false;
    }
}

/// One instance of either family: on gfx950 an implicit-GEMM identity, a direct one, a flex
/// kernel (ConvFlexGeometry.hpp) or a generic label kernel (ConvDirectLabelGeometry.hpp), on
/// gfx1250 a catalog kernel of either family.
using AotKernel = std::variant<conv::AotInstance,
                               conv::DirectInstance,
                               gfx1250::CatalogKernel,
                               native::FwdInstance,
                               flex::Instance,
                               direct_label::Instance>;

/// The implicit-GEMM instance @p kernel describes: a reviewed pipeline (unroll_k and
/// async_dma change only the K loop), a default or cshuffle epilogue, and positive
/// tuning. Unlike the exact-shape engine, the store width is the identity's
/// vector_size_c, not derived; a group-merged instance (@p groupMerge > 1) records its
/// builder-derived widths as 0, which conv::mergedInstanceLaunch requires.
std::optional<conv::AotInstance> aotImplicitGemmInstance(const KernelDefinition& kernel,
                                                         int64_t groupMerge)
{
    if(groupMerge < 1)
    {
        return std::nullopt;
    }
    if(!hasReviewedPipeline(kernel)
       || (!metadataEquals(kernel, "epilogue", std::string("default"))
           && !metadataEquals(kernel, "epilogue", std::string("cshuffle"))))
    {
        return std::nullopt;
    }
    std::array<int64_t, AOT_INT_FIELDS.size()> values{};
    for(size_t i = 0; i < AOT_INT_FIELDS.size(); ++i)
    {
        const auto value = intMetadata(kernel, AOT_INT_FIELDS[i]);
        // Every field but the async chunk widths is positive; those are 0 without async,
        // and a merged instance's vector widths (8 to 10) are 0.
        const bool mayBeZero = i >= 11 || (groupMerge > 1 && i >= 8);
        if(!value || *value < (mayBeZero ? 0 : 1))
        {
            return std::nullopt;
        }
        values[i] = *value;
    }
    std::array<bool, AOT_FLAG_FIELDS.size()> flags{};
    for(size_t i = 0; i < AOT_FLAG_FIELDS.size(); ++i)
    {
        const auto value = intMetadata(kernel, AOT_FLAG_FIELDS[i]);
        if(!value || (*value != 0 && *value != 1))
        {
            return std::nullopt;
        }
        flags[i] = *value == 1;
    }
    return conv::AotInstance{values[0],
                             values[1],
                             values[3],
                             values[4],
                             values[8],
                             values[9],
                             values[10],
                             flags[1],
                             values[11],
                             values[12],
                             flags[2],
                             groupMerge};
}

/// The direct instance @p kernel describes. Its implicit-GEMM fields hold the values
/// rocKE's direct sweep writes into a direct identity (0, and "direct" for the pipeline
/// and epilogue), so a forced tile_k of 64 or 128 never selects one. Each variant states
/// its own block knobs (aotDirectVariantUses) and leaves every other one at its KMD
/// default; the flags hold 0 or 1. The knobs' ranges are checked where they are used, by
/// conv::directInstanceLaunch.
std::optional<conv::DirectInstance> aotDirectInstance(const KernelDefinition& kernel,
                                                      conv::DirectVariant variant,
                                                      int64_t blockW,
                                                      int64_t blockWaves)
{
    if(variant == conv::DirectVariant::NONE
       || !metadataEquals(kernel, "pipeline", std::string("direct"))
       || !metadataEquals(kernel, "epilogue", std::string("direct")))
    {
        return std::nullopt;
    }
    const auto isZero
        = [&](const char* field) { return metadataEquals(kernel, field, int64_t{0}); };
    if(!std::all_of(AOT_INT_FIELDS.begin(), AOT_INT_FIELDS.end(), isZero)
       || !std::all_of(AOT_FLAG_FIELDS.begin(), AOT_FLAG_FIELDS.end(), isZero))
    {
        return std::nullopt;
    }
    std::array<int64_t, AOT_DIRECT_FIELDS.size()> compiled{};
    for(size_t i = 0; i < AOT_DIRECT_FIELDS.size(); ++i)
    {
        const auto value = intMetadata(kernel, AOT_DIRECT_FIELDS[i]);
        if(!value)
        {
            return std::nullopt;
        }
        compiled[i] = *value;
    }
    if((!aotDirectVariantUses(variant, "block_w") && blockW != 0)
       || (!aotDirectVariantUses(variant, "block_waves") && blockWaves != 0))
    {
        return std::nullopt;
    }
    std::array<int64_t, AOT_DIRECT_KNOB_DEFAULTS.size()> knobs{};
    for(size_t i = 0; i < AOT_DIRECT_KNOB_DEFAULTS.size(); ++i)
    {
        const auto& [field, unset] = AOT_DIRECT_KNOB_DEFAULTS[i];
        const auto value = intMetadata(kernel, field);
        if(!value || (!aotDirectVariantUses(variant, field) && *value != unset))
        {
            return std::nullopt;
        }
        knobs[i] = *value;
    }
    const auto knob = [&](std::string_view field) {
        for(size_t i = 0; i < AOT_DIRECT_KNOB_DEFAULTS.size(); ++i)
        {
            if(AOT_DIRECT_KNOB_DEFAULTS[i].first == field)
            {
                return knobs[i];
            }
        }
        return int64_t{-1};
    };
    // Compile-only knobs: they shape the code, not the launch, but must be well formed.
    for(const auto* flag : {"unroll_rows", "double_buffer"})
    {
        if(knob(flag) != 0 && knob(flag) != 1)
        {
            return std::nullopt;
        }
    }
    if(knob("iglp") < -1 || knob("waves_per_eu") < 0 || knob("swizzle_wgm") < 0)
    {
        return std::nullopt;
    }
    const auto* atom = stringMetadata(kernel, "atom");
    if(atom == nullptr)
    {
        return std::nullopt;
    }
    int64_t atomTile = 0;
    int64_t atomFragment = 0;
    if(aotDirectVariantUses(variant, "atom"))
    {
        const auto tile = conv::nongroupedAtomTile(*atom);
        const auto fragment = conv::nongroupedAtomFragment(*atom);
        if(!tile || !fragment || knob("swizzle_wgm") < 1)
        {
            return std::nullopt;
        }
        atomTile = *tile;
        atomFragment = *fragment;
    }
    else if(*atom != "none")
    {
        return std::nullopt;
    }
    conv::DirectInstance instance{{compiled[0],
                                   compiled[1],
                                   compiled[2],
                                   compiled[3],
                                   compiled[4],
                                   compiled[5],
                                   compiled[6],
                                   compiled[7]},
                                  variant,
                                  blockW,
                                  blockWaves};
    instance.blockH = knob("block_h");
    instance.blockQ = knob("block_q");
    instance.blockGroups = knob("block_groups");
    instance.cpg = knob("cpg");
    instance.kpg = knob("kpg");
    instance.tileH = knob("tile_h");
    instance.tileW = knob("tile_w");
    instance.tileKOut = knob("tile_k_out");
    instance.ck = knob("ck");
    instance.wavesM = knob("waves_m");
    instance.wavesN = knob("waves_n");
    instance.atomTile = atomTile;
    instance.atomFragment = atomFragment;
    instance.groupMerge = knob("group_merge");
    instance.splitC = knob("split_c");
    instance.prefetchRows = knob("prefetch_rows");
    instance.wFold = knob("w_fold");
    return instance;
}

/// Whether @p kernel ships prebuilt code objects for every launch; a multi-launch
/// (split-C) kernel ships its code in `sources`, one entry per launch.
bool isPrebuilt(const KernelDefinition& kernel)
{
    const auto isKpack
        = [](const auto& launch) { return launch.second.kind == KernelSourceKind::KPACK; };
    return kernel.sources.empty()
               ? kernel.source.kind == KernelSourceKind::KPACK
               : std::all_of(kernel.sources.begin(), kernel.sources.end(), isKpack);
}

/// The gfx950 instance @p kernel describes, when its metadata is a complete instance of
/// either family with a launch contract this pack reviewed. kernel_family is read first,
/// so neither family's checks run on the other's placeholders. Both value sets are closed
/// and a missing field (the loader completes them from the KMD defaults) is malformed
/// metadata.
std::optional<AotKernel> nativeInstance(const KernelDefinition& kernel, std::string_view arch);
std::optional<AotKernel> flexInstance(const KernelDefinition& kernel);
std::optional<AotKernel> directLabelInstance(const KernelDefinition& kernel);

std::optional<AotKernel> gfx950Instance(const KernelDefinition& kernel, std::string_view arch)
{
    // direct_variant "none" marks a native instance: the engine's NCHW transposes are also
    // layout NCHW, kernel_family 2 and name a variant of their own.
    if(metadataEquals(kernel, "layout", std::string("NCHW"))
       && metadataEquals(kernel, "kernel_family", int64_t{native::KERNEL_FAMILY})
       && metadataEquals(kernel, "direct_variant", std::string("none")))
    {
        return nativeInstance(kernel, arch);
    }
    // kernel_family 3, layout NCHW: a flex instance (an NHWC kernel the engine runs between
    // its NCHW transposes, or on an NHWC graph's own tensors; ConvFlexGeometry.hpp).
    if(metadataEquals(kernel, "layout", std::string("NCHW"))
       && metadataEquals(kernel, "kernel_family", int64_t{flex::KERNEL_FAMILY}))
    {
        return flexInstance(kernel);
    }
    // kernel_family 3, layout NHWC: a generic label instance (ConvDirectLabelGeometry.hpp).
    if(metadataEquals(kernel, "layout", std::string("NHWC"))
       && metadataEquals(kernel, "kernel_family", int64_t{direct_label::KERNEL_FAMILY}))
    {
        return directLabelInstance(kernel);
    }
    // A label-carried implicit-GEMM instance (conv_aot::isLabelCarried) launches exactly as
    // its base, which must be an implicit-GEMM instance, except a split-K label (two
    // launches, split_c holds its degree) and a patch label (the width-folded problem).
    if(conv_aot::isLabelCarried(kernel, conv_aot::FWD_LABEL_PREFIX))
    {
        // The label's own tags (a parsed label, not substrings of it), and its tile K is
        // the tile_k the descriptor states.
        const auto label = conv_aot::parseImplicitLabel(*stringMetadata(kernel, "instance_id"),
                                                        conv_aot::FWD_LABEL_PREFIX);
        // split_c holds a split-K label's launch degree (> 1); 1 otherwise.
        const auto degree = intMetadata(kernel, "split_c");
        const auto tileK = intMetadata(kernel, "tile_k");
        if(!label || !degree || !tileK || *tileK != label->tileK || (*degree > 1) != label->twoStage
           || *degree < 1 || *degree > 256)
        {
            return std::nullopt;
        }
        auto base = conv_aot::labelCarriedBase(kernel);
        if(!base)
        {
            return std::nullopt;
        }
        base->metadata["split_c"] = int64_t{1};
        auto decoded = gfx950Instance(*base, arch);
        if(!decoded || !std::holds_alternative<conv::AotInstance>(*decoded))
        {
            return std::nullopt;
        }
        if(label->patch)
        {
            auto* gemm = std::get_if<conv::AotInstance>(&*decoded);
            if(gemm == nullptr || gemm->groupMerge != 1 || gemm->grouped || *degree > 1)
            {
                return std::nullopt;
            }
            gemm->patch = true;
        }
        if(*degree > 1)
        {
            auto* gemm = std::get_if<conv::AotInstance>(&*decoded);
            if(gemm == nullptr || gemm->groupMerge != 1 || gemm->asyncDma)
            {
                return std::nullopt;
            }
            gemm->tileK = *tileK;
            gemm->splitK = *degree;
        }
        return decoded;
    }
    // An ordinal-tagged direct instance (convolution_direct_label.py): the engine's own
    // spec of a direct identity whose enrolled knob tuple another instance takes, told
    // apart by a catalog ordinal (>= 1) in block_q, which its variant does not read. It
    // is that spec with block_q 0.
    if(const auto ordinal = intMetadata(kernel, "block_q");
       ordinal && *ordinal >= 1
       && metadataEquals(
           kernel, "kernel_family", static_cast<int64_t>(conv::KernelFamily::DIRECT_DEPTHWISE)))
    {
        const auto* variantName = stringMetadata(kernel, "direct_variant");
        const auto variant
            = variantName == nullptr ? std::nullopt : conv::parseDirectVariant(*variantName);
        // A variant that reads block_q (grouped) states its own value there: decoded as is
        // below.
        if(variant && !aotDirectVariantUses(*variant, "block_q"))
        {
            auto base = kernel;
            base.metadata["block_q"] = int64_t{0};
            return gfx950Instance(base, arch);
        }
    }
    if(!isPrebuilt(kernel) || !metadataEquals(kernel, "layout", std::string("NHWC"))
       || !metadataEquals(kernel, "wave_size", int64_t{64}))
    {
        return std::nullopt;
    }
    const auto familyValue = intMetadata(kernel, "kernel_family");
    const auto family = familyValue ? conv::parseKernelFamily(*familyValue) : std::nullopt;
    const auto* variantName = stringMetadata(kernel, "direct_variant");
    const auto variant
        = variantName == nullptr ? std::nullopt : conv::parseDirectVariant(*variantName);
    const auto blockW = intMetadata(kernel, "block_w");
    const auto blockWaves = intMetadata(kernel, "block_waves");
    if(!family || !variant || !blockW || !blockWaves)
    {
        return std::nullopt;
    }
    if(*family == conv::KernelFamily::DIRECT_DEPTHWISE)
    {
        return aotDirectInstance(kernel, *variant, *blockW, *blockWaves);
    }
    // An implicit-GEMM instance leaves every direct field at its KMD default, so no
    // descriptor carries a direct arm that this branch would launch as implicit GEMM.
    if(*variant != conv::DirectVariant::NONE || *blockW != 0 || *blockWaves != 0)
    {
        return std::nullopt;
    }
    // group_merge is the one shared field an implicit-GEMM instance carries itself.
    const auto groupMerge = intMetadata(kernel, "group_merge");
    if(!groupMerge
       || !std::all_of(AOT_DIRECT_FIELDS.begin(),
                       AOT_DIRECT_FIELDS.end(),
                       [&](const char* field) { return metadataEquals(kernel, field, int64_t{0}); })
       || !std::all_of(AOT_DIRECT_KNOB_DEFAULTS.begin(),
                       AOT_DIRECT_KNOB_DEFAULTS.end(),
                       [&](const auto& knob) {
                           return std::string_view(knob.first) == "group_merge"
                                  || metadataEquals(kernel, knob.first, knob.second);
                       })
       || !metadataEquals(kernel, "atom", std::string("none")))
    {
        return std::nullopt;
    }
    return aotImplicitGemmInstance(kernel, *groupMerge);
}

/// The flex instance @p kernel describes (make_conv_flex_kdp.py): prebuilt code, wave
/// size 64, and an instance_id that is a forward flex label (ConvFlexGeometry.hpp) in the
/// kernel's dtype.
std::optional<AotKernel> flexInstance(const KernelDefinition& kernel)
{
    const auto* label = stringMetadata(kernel, "instance_id");
    const auto* dtype = stringMetadata(kernel, "dtype");
    if(!isPrebuilt(kernel) || !metadataEquals(kernel, "wave_size", flex::WAVE_SIZE)
       || label == nullptr || dtype == nullptr)
    {
        return std::nullopt;
    }
    auto instance = flex::parseInstance(*label);
    // ds, wt and onchw are dgrad forms (the dgrad engine launches them); onchw would store
    // Y NCHW into the engine's NHWC output.
    if(!instance || instance->ds || instance->wt || instance->onchw
       || instance->label.dtype != *dtype)
    {
        HIPDNN_PLUGIN_LOG_WARN("ConvFwdAot: skipping flex kernel " << *label);
        return std::nullopt;
    }
    return AotKernel(std::move(*instance));
}

/// The generic label instance @p kernel describes (make_conv_direct_label_kdp.py):
/// prebuilt code, wave size 64, and an instance_id that is the rocKE label of a forward
/// family ConvDirectLabelGeometry.hpp launches, in the kernel's dtype.
std::optional<AotKernel> directLabelInstance(const KernelDefinition& kernel)
{
    const auto* label = stringMetadata(kernel, "instance_id");
    const auto* dtype = stringMetadata(kernel, "dtype");
    if(!isPrebuilt(kernel) || !metadataEquals(kernel, "wave_size", direct_label::WAVE_SIZE)
       || label == nullptr || dtype == nullptr)
    {
        return std::nullopt;
    }
    auto instance = direct_label::parseInstance(*label);
    if(!instance || instance->family == direct_label::Family::PP_DGRAD
       || instance->family == direct_label::Family::WIN_DGRAD
       || instance->family == direct_label::Family::SMALLC_DGRAD || instance->label.dtype != *dtype)
    {
        HIPDNN_PLUGIN_LOG_WARN("ConvFwdAot: skipping label kernel " << *label);
        return std::nullopt;
    }
    return AotKernel(std::move(*instance));
}

/// The native-NCHW instance @p kernel describes on the engine of @p arch
/// (make_conv_nchw_native_kdp.py): gfx950 or gfx942, prebuilt code, wave size 64, and an
/// instance_id that is the rocKE label of a native forward family this pack launches, built
/// for that arch, in the kernel's dtype.
std::optional<AotKernel> nativeInstance(const KernelDefinition& kernel, std::string_view arch)
{
    const auto* label = stringMetadata(kernel, "instance_id");
    const auto* dtype = stringMetadata(kernel, "dtype");
    if(!native::servesArch(arch) || !isPrebuilt(kernel)
       || !metadataEquals(kernel, "wave_size", native::WAVE_SIZE) || label == nullptr
       || dtype == nullptr)
    {
        return std::nullopt;
    }
    auto instance = native::parseFwdInstance(*label);
    if(!instance || instance->label.dtype != *dtype || instance->label.arch != arch)
    {
        HIPDNN_PLUGIN_LOG_WARN(
            "ConvFwdAot: skipping native NCHW kernel "
            << *label << ": "
            << (!instance
                    ? std::string("its label does not parse (an unknown knob or a malformed field)")
                    : "its label names dtype " + instance->label.dtype + " / arch "
                          + instance->label.arch + ", the kernel " + *dtype + " / "
                          + std::string(arch)));
        return std::nullopt;
    }
    return AotKernel(std::move(*instance));
}

/// @p kernel's instance_id for a diagnostic ("<unknown>" when it states none).
std::string kernelLabel(const KernelDefinition& kernel)
{
    const auto* id = stringMetadata(kernel, "instance_id");
    return id == nullptr ? std::string("<unknown>") : *id;
}

/// The gfx1250 instance @p kernel describes: a single-launch prebuilt kernel whose KMD
/// fields (Gfx1250ConvFwdAotSpec) parse into a catalog kernel of a family this port runs
/// (gfx1250::CatalogKernel::parse refuses anything else).
std::optional<AotKernel> gfx1250Instance(const KernelDefinition& kernel)
{
    if(!kernel.sources.empty() || kernel.source.kind != KernelSourceKind::KPACK
       || !metadataEquals(kernel, "layout", std::string("NHWC"))
       || !metadataEquals(kernel, "wave_size", GFX1250_ENGINE.waveSize))
    {
        return std::nullopt;
    }
    gfx1250::InstanceGeometry::Ints ints;
    gfx1250::InstanceGeometry::Strings strings;
    for(const auto& [name, value] : kernel.metadata)
    {
        if(const auto* integer = std::get_if<int64_t>(&value))
        {
            ints.emplace(name, *integer);
        }
        else if(const auto* text = std::get_if<std::string>(&value))
        {
            strings.emplace(name, *text);
        }
    }
    try
    {
        return gfx1250::CatalogKernel::parse(
            gfx1250::InstanceGeometry(std::move(ints), std::move(strings)));
    }
    catch(const std::exception& e)
    {
        // The kernel is not served; say which one and why, so a malformed catalog entry is
        // visible at load time.
        HIPDNN_PLUGIN_LOG_WARN("ConvFwdAot: skipping gfx1250 kernel " << kernelLabel(kernel) << ": "
                                                                      << e.what());
        return std::nullopt;
    }
}

template <const Engine& E>
std::optional<AotKernel> aotInstance(const KernelDefinition& kernel)
{
    if constexpr(isGfx1250(E))
    {
        return gfx1250Instance(kernel);
    }
    else
    {
        return gfx950Instance(kernel, E.arch);
    }
}

/// What an engine reads of one kernel on every graph, decoded from its metadata once: its
/// dtype and epilogue, and its instance (nullopt for metadata no reviewed launch contract
/// describes).
struct AotPrepared
{
    std::string dtype;
    std::optional<std::string> epilogue;
    std::optional<AotKernel> instance;
    /// A label-carried implicit-GEMM instance's NCHW store width (conv_nchw::labelOutNchw):
    /// its kernel writes Y NCHW, so it runs on the graph's Y in place of an NHWC copy. -1
    /// for a malformed onchw token: the engine refuses the kernel.
    int64_t outNchw = 0;
};

template <const Engine& E>
AotPrepared decodeAot(const KernelDefinition& kernel)
{
    const auto* dtype = stringMetadata(kernel, "dtype");
    const auto* epilogue = stringMetadata(kernel, "epilogue");
    const auto* id = stringMetadata(kernel, "instance_id");
    return AotPrepared{dtype == nullptr ? std::string() : *dtype,
                       epilogue == nullptr ? std::nullopt : std::optional<std::string>(*epilogue),
                       aotInstance<E>(kernel),
                       id != nullptr && id->rfind("fwd-implicit_gemm-", 0) == 0
                           ? conv_nchw::labelOutNchw(*id)
                           : 0};
}

/// The KernelPrepareFn registered under the AOT kernel matcher's symbol: the SDK runs it
/// once per kernel when the engine loads, so matching a graph reads AotPrepared instead
/// of parsing about fifty metadata fields per kernel. It also files each transpose kernel
/// (conv_nchw::fileTranspose). Must not throw.
template <const Engine& E>
std::shared_ptr<const void> aotPrepare(const KernelDefinition& kernel)
{
    try
    {
        if(conv_dw3d::owns(kernel) || conv_ig3d::owns(kernel))
        {
            return std::make_shared<const AotPrepared>();
        }
        auto prepared = std::make_shared<const AotPrepared>(decodeAot<E>(kernel));
        if(!prepared->instance)
        {
            conv_nchw::fileTranspose(E.name, E.waveSize, kernel);
        }
        return prepared;
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_WARN("ConvFwdAot: could not decode kernel " << kernelLabel(kernel) << ": "
                                                                      << e.what());
        return nullptr;
    }
    catch(...)
    {
        HIPDNN_PLUGIN_LOG_WARN("ConvFwdAot: could not decode kernel " << kernelLabel(kernel)
                                                                      << ": unknown exception");
        return nullptr;
    }
}

/// @p kernel's AotPrepared: the one aotPrepare stored, or one decoded into @p scratch for
/// a definition that carries none (one built outside the engine's shared state).
template <const Engine& E>
const AotPrepared& preparedOf(const KernelDefinition& kernel, AotPrepared& scratch)
{
    if(kernel.preparedBy == &aotPrepare<E> && kernel.prepared != nullptr)
    {
        return *static_cast<const AotPrepared*>(kernel.prepared.get());
    }
    scratch = decodeAot<E>(kernel);
    return scratch;
}

std::optional<ConvLaunch> batchSplitLaunch(const MatchedProblem& matched,
                                           const conv::DirectInstance& direct);

/// @p matched as the gfx1250 port's problem.
gfx1250::Problem gfx1250Problem(const MatchedProblem& matched)
{
    const auto& p = matched.problem;
    gfx1250::Problem out;
    out.n = p.n;
    out.c = p.c;
    out.k = p.k;
    out.h = p.hi;
    out.w = p.wi;
    out.y = p.y;
    out.x = p.x;
    out.groups = p.groups;
    out.strideH = p.strideH;
    out.strideW = p.strideW;
    out.padH = p.padH;
    out.padW = p.padW;
    out.dilationH = p.dilationH;
    out.dilationW = p.dilationW;
    out.dtype = matched.dtype == data_objects::DataType::HALF ? gfx1250::DataType::FP16
                                                              : gfx1250::DataType::BF16;
    return out;
}

/// The values of @p args from the seventh on, when they are exactly the i32 arguments
/// @p names lists: a gfx1250 plan step's problem block in one of the forward ABIs.
template <size_t Count>
std::optional<std::array<int32_t, Count>>
    abiKernargs(const std::vector<gfx1250::Arg>& args,
                const std::array<std::string_view, Count>& names)
{
    constexpr size_t LEADING = 6; // A*, B*, D*, A_bytes, B_bytes, D_bytes
    if(args.size() != LEADING + Count)
    {
        return std::nullopt;
    }
    std::array<int32_t, Count> values{};
    for(size_t i = 0; i < Count; ++i)
    {
        const auto& arg = args[LEADING + i];
        if(arg.kind != gfx1250::Arg::Kind::I32 || arg.name != names[i]
           || arg.value < std::numeric_limits<int32_t>::min()
           || arg.value > std::numeric_limits<int32_t>::max())
        {
            return std::nullopt;
        }
        values[i] = static_cast<int32_t>(arg.value);
    }
    return values;
}

/// The launch of gfx1250 @p kernel on @p matched: its served plan (gfx1250::servedPlan), one
/// step over the whole operands x, w and y with no workspace, its problem block in the
/// implicit-GEMM or the direct forward ABI.
std::optional<ConvLaunch> gfx1250Launch(const MatchedProblem& matched,
                                        const gfx1250::CatalogKernel& kernel)
{
    if(!matched.wholeGeometry)
    {
        return std::nullopt;
    }
    const auto plan = gfx1250::servedPlan(kernel, gfx1250Problem(matched));
    if(!plan || plan->steps.size() != 1 || !plan->workspaces.empty())
    {
        return std::nullopt;
    }
    const auto& step = plan->steps.front();
    const std::array<std::pair<const char*, const char*>, 3> operands{
        {{"A", "x"}, {"B", "w"}, {"D", "y"}}};
    for(size_t i = 0; i < operands.size() && i + 3 < step.args.size(); ++i)
    {
        const auto& pointer = step.args[i];
        const auto& bytes = step.args[i + 3];
        if(pointer.kind != gfx1250::Arg::Kind::POINTER || pointer.name != operands[i].first
           || pointer.buffer != operands[i].second || pointer.value != 0
           || bytes.kind != gfx1250::Arg::Kind::BYTES || bytes.buffer != operands[i].second)
        {
            return std::nullopt;
        }
    }
    const auto dim = [](int64_t value) { return static_cast<unsigned int>(value); };
    const conv::LaunchGeometry geometry{
        dim(step.grid[0]), dim(step.grid[1]), dim(step.grid[2]), dim(step.block[0])};
    if(step.block[1] != 1 || step.block[2] != 1 || step.block[0] < 1
       || step.block[0] > gfx1250::GFX1250_MAX_THREADS_PER_BLOCK || step.grid[0] < 1
       || step.grid[1] < 1 || step.grid[2] < 1)
    {
        return std::nullopt;
    }
    if(const auto implicit = abiKernargs(step.args, conv::IMPLICIT_GEMM_KERNARG_NAMES))
    {
        return ConvLaunch{geometry, *implicit};
    }
    if(const auto direct = abiKernargs(step.args, conv::DIRECT_KERNARG_NAMES))
    {
        return ConvLaunch{geometry, *direct};
    }
    return std::nullopt;
}

/// The launch of flex @p instance on @p matched (flex::fwdPlan): an NHWC kernel, so the
/// engine's NCHW transposes stage its operands as for the NHWC direct kernels
/// (aotKernelFits); NHWC graphs run it on their own tensors. The whole problem in one
/// launch.
std::optional<ConvLaunch> flexLaunch(const MatchedProblem& matched, const flex::Instance& instance)
{
    const auto& p = matched.problem;
    if(!matched.wholeGeometry || !matched.batchChunks.empty())
    {
        return std::nullopt;
    }
    const auto problem = native::problemOf(p);
    const auto plan = flex::fwdPlan(instance, problem);
    if(!plan)
    {
        return std::nullopt;
    }
    const auto geometry = [](const std::array<int64_t, 3>& grid, int64_t block) {
        return conv::LaunchGeometry{static_cast<unsigned int>(grid[0]),
                                    static_cast<unsigned int>(grid[1]),
                                    static_cast<unsigned int>(grid[2]),
                                    static_cast<unsigned int>(block)};
    };
    conv::DirectKernargs kernargs{};
    std::copy(plan->kernargs.begin(), plan->kernargs.end(), kernargs.begin());
    ConvLaunch launch{geometry(plan->grid, plan->block), kernargs};
    if(plan->reduceGrid)
    {
        launch.reduce = geometry(*plan->reduceGrid, flex::SPLIT_REDUCE_THREADS);
        launch.workspaceBytes = plan->workspaceBytes;
        launch.splitSlabs = instance.splitC;
    }
    return launch;
}

/// The launch of generic label @p instance on @p matched (direct_label::fwdPlan): an NHWC
/// kernel of the direct-conv ABI, so the engine's NCHW transposes stage an NCHW graph's
/// operands as for its own NHWC direct kernels (aotKernelFits); the whole problem in one
/// launch.
std::optional<ConvLaunch> rrBatchSplitLaunch(const MatchedProblem& matched,
                                             const direct_label::Instance& instance);

std::optional<ConvLaunch> directLabelLaunch(const MatchedProblem& matched,
                                            const direct_label::Instance& instance)
{
    if(instance.family == direct_label::Family::RR && !matched.batchChunks.empty())
    {
        return rrBatchSplitLaunch(matched, instance);
    }
    if(!matched.wholeGeometry || !matched.batchChunks.empty())
    {
        return std::nullopt;
    }
    const auto& p = matched.problem;
    const auto problem = native::problemOf(p);
    const auto plan = direct_label::fwdPlan(instance, problem);
    if(!plan)
    {
        return std::nullopt;
    }
    conv::DirectKernargs kernargs{};
    std::copy(plan->kernargs.begin(), plan->kernargs.end(), kernargs.begin());
    ConvLaunch launch{conv::LaunchGeometry{static_cast<unsigned int>(plan->grid[0]),
                                           static_cast<unsigned int>(plan->grid[1]),
                                           static_cast<unsigned int>(plan->grid[2]),
                                           static_cast<unsigned int>(plan->block)},
                      kernargs};
    if(plan->wfmtGrid)
    {
        launch.wfmt = conv::LaunchGeometry{static_cast<unsigned int>((*plan->wfmtGrid)[0]),
                                           static_cast<unsigned int>((*plan->wfmtGrid)[1]),
                                           static_cast<unsigned int>((*plan->wfmtGrid)[2]),
                                           static_cast<unsigned int>(plan->wfmtBlock)};
        launch.wfmtArgs = plan->wfmtArgs;
        launch.wfmtBytes = static_cast<int32_t>(plan->workspaceBytes);
        // The formatted weights take the workspace's first bytes; the NCHW copies follow.
        launch.workspaceBytes = (plan->workspaceBytes + 255) / 256 * 256;
    }
    return launch;
}

/// An rr label kernel on a batch whose activation or output passes the i32 launch ABI
/// (matched.batchChunks): the weight format once, then one conv launch per batch chunk,
/// each over its images as a problem of its own (the images are independent, so the
/// chunks compute exactly what one launch would). An NCHW graph's operands are staged as
/// for any NHWC kernel (stagingOf): the transposes take each image as one i32 matrix and
/// address the batch in int64, and the chunks walk the whole NHWC copies, as
/// rrBatchSplitPlan does for dgrad.
std::optional<ConvLaunch> rrBatchSplitLaunch(const MatchedProblem& matched,
                                             const direct_label::Instance& instance)
{
    const auto& p = matched.problem;
    std::vector<BatchChunkLaunch> chunks;
    chunks.reserve(matched.batchChunks.size());
    std::optional<direct_label::Plan> first;
    for(const auto images : matched.batchChunks)
    {
        auto sub = p;
        sub.n = images;
        const auto geometry = conv::deriveGeometry(sub);
        if(!geometry)
        {
            return std::nullopt;
        }
        const auto problem = native::problemOf(sub);
        const auto plan = direct_label::fwdPlan(instance, problem);
        if(!plan || !plan->wfmtGrid
           || (first
               && (*first->wfmtGrid != *plan->wfmtGrid || first->wfmtArgs != plan->wfmtArgs
                   || first->workspaceBytes != plan->workspaceBytes)))
        {
            return std::nullopt;
        }
        if(!first)
        {
            first = plan;
        }
        conv::DirectKernargs kernargs{};
        std::copy(plan->kernargs.begin(), plan->kernargs.end(), kernargs.begin());
        auto bytes = geometry->tensorBytes;
        bytes[1] = static_cast<int32_t>(plan->workspaceBytes);
        chunks.push_back({images,
                          conv::LaunchGeometry{static_cast<unsigned int>(plan->grid[0]),
                                               static_cast<unsigned int>(plan->grid[1]),
                                               static_cast<unsigned int>(plan->grid[2]),
                                               static_cast<unsigned int>(plan->block)},
                          kernargs,
                          bytes});
    }
    if(!first)
    {
        return std::nullopt;
    }
    ConvLaunch launch{chunks.front().geometry, chunks.front().kernargs};
    launch.wfmt = conv::LaunchGeometry{static_cast<unsigned int>((*first->wfmtGrid)[0]),
                                       static_cast<unsigned int>((*first->wfmtGrid)[1]),
                                       static_cast<unsigned int>((*first->wfmtGrid)[2]),
                                       static_cast<unsigned int>(first->wfmtBlock)};
    launch.wfmtArgs = first->wfmtArgs;
    launch.wfmtBytes = static_cast<int32_t>(first->workspaceBytes);
    launch.workspaceBytes = (first->workspaceBytes + 255) / 256 * 256;
    launch.batchChunks = std::move(chunks);
    return launch;
}

/// The launch of native-NCHW @p instance on @p matched: X, W and Y all packed NCHW
/// (KCYX), the whole problem in one launch, and rocKE's plan for it
/// (native::fwdPlan). The filter is staged per call (native::weightStaging): the
/// engine's NCHW transpose turns KCYX into KRSC, and a c_mask binary's copy is
/// zero-padded along C, after the split-C partial sums in the workspace.
std::optional<ConvLaunch> nativeLaunch(const MatchedProblem& matched,
                                       const native::FwdInstance& instance)
{
    const auto p = realProblem(matched);
    const auto readsNchw = [&](size_t operand, int64_t channels, int64_t pixels) {
        return matched.layouts[operand] == conv_aot::Layout::NCHW
               || native::nhwcIsAlsoNchw(channels, pixels);
    };
    if(matched.depth.samples || !matched.wholeGeometry || !matched.batchChunks.empty()
       || !readsNchw(0, p.c, p.hi * p.wi) || !readsNchw(1, p.c / p.groups, p.y * p.x)
       || !readsNchw(2, p.k, matched.geometry.ho * matched.geometry.wo))
    {
        return std::nullopt;
    }
    // A volume kernel addresses the planes of the graph's own NCDHW X and Y; one with depth taps
    // gathers the planes of a stacked X itself, for the padding that keeps the depth.
    const auto& depth = matched.depth;
    const bool planesInPlace = instance.depthTaps == 1 ? depth.planesOnly()
                                                       : depth.taps == instance.depthTaps
                                                             && depth.lead == depth.taps / 2;
    if(instance.volume
       && (!planesInPlace || matched.layouts[0] != conv_aot::Layout::NCHW
           || matched.layouts[2] != conv_aot::Layout::NCHW))
    {
        return std::nullopt;
    }
    const auto problem = native::problemOf(p);
    auto plan = native::fwdPlan(instance, problem);
    if(!plan)
    {
        return std::nullopt;
    }
    if(instance.volume)
    {
        plan->convArgs = native::volumeKernargs(plan->convArgs, matched.depth.planes);
    }
    const auto geometry = [](const native::Launch& launch) {
        return conv::LaunchGeometry{static_cast<unsigned int>(launch.grid[0]),
                                    static_cast<unsigned int>(launch.grid[1]),
                                    static_cast<unsigned int>(launch.grid[2]),
                                    static_cast<unsigned int>(launch.block)};
    };
    ConvLaunch launch{geometry(plan->conv), plan->convArgs};
    if(plan->reduce)
    {
        launch.reduce = geometry(*plan->reduce);
    }
    if(plan->subsample)
    {
        launch.subsample = geometry(plan->subsample->launch);
    }
    launch.workspaceBytes = plan->splitWorkspaceBytes;
    launch.nativeStaging = native::weightStaging(*plan, problem);
    // The filter's transpose runs through the engine's staging machinery; its padded
    // copy (c_mask) and the split-C region are this pack's own.
    const auto& staged = launch.nativeStaging;
    if(staged.transpose)
    {
        launch.staging.operands.push_back(
            {1,
             true,
             conv_nchw::Transpose{staged.batch, staged.rows, staged.cols},
             staged.transposeOffset,
             staged.transposeBytes});
    }
    launch.staging.workspaceBytes = staged.workspaceBytes;
    // A folded 3-D graph's planes, as the packed images the kernel addresses.
    if(!instance.volume)
    {
        conv_aot::stageImageCopy(
            launch.staging, matched.depth, matched.layouts[0], 0, true, p.n, p.c, p.hi * p.wi);
        conv_aot::stagePlaneCopy(launch.staging,
                                 matched.depth,
                                 matched.layouts[2],
                                 2,
                                 false,
                                 p.n,
                                 p.k,
                                 matched.geometry.ho * matched.geometry.wo);
    }
    plan->graphBytes = conv_nchw::graphBytes(launch.staging, plan->graphBytes);
    launch.nativePlan = plan;
    return launch;
}

/// The launch of @p instance on @p matched, through the family's own capability check
/// and ABI (conv::aotInstanceLaunch, conv::directInstanceLaunch or gfx1250Launch). A
/// non-grouped or grouped-halo kernel runs a batch rocKE splits in pieces
/// (batchSplitLaunch); every other kernel needs the whole problem in one launch.
std::optional<ConvLaunch> aotInstanceLaunch(const MatchedProblem& matched,
                                            const AotKernel& instance)
{
    if(const auto* catalog = std::get_if<gfx1250::CatalogKernel>(&instance))
    {
        return gfx1250Launch(matched, *catalog);
    }
    if(const auto* flexInstance = std::get_if<flex::Instance>(&instance))
    {
        return flexLaunch(matched, *flexInstance);
    }
    if(const auto* label = std::get_if<direct_label::Instance>(&instance))
    {
        return directLabelLaunch(matched, *label);
    }
    if(const auto* nchw = std::get_if<native::FwdInstance>(&instance))
    {
        return nativeLaunch(matched, *nchw);
    }
    const auto* direct = std::get_if<conv::DirectInstance>(&instance);
    if(direct != nullptr && !matched.batchChunks.empty()
       && (direct->variant == conv::DirectVariant::NONGROUPED
           || direct->variant == conv::DirectVariant::GROUPED_HALO))
    {
        return batchSplitLaunch(matched, *direct);
    }
    if(!matched.wholeGeometry)
    {
        return std::nullopt;
    }
    if(direct != nullptr)
    {
        const auto launch = conv::directInstanceLaunch(matched.problem, matched.geometry, *direct);
        if(!launch)
        {
            return std::nullopt;
        }
        ConvLaunch convLaunch{*launch, conv::directKernargs(matched.problem, matched.geometry)};
        if(direct->splitC > 1)
        {
            convLaunch.reduce = conv::splitReduceLaunch(matched.problem, matched.geometry);
            convLaunch.workspaceBytes
                = conv::splitWorkspaceBytes(matched.problem, matched.geometry, *direct);
            convLaunch.splitSlabs = direct->splitC;
        }
        return convLaunch;
    }
    const auto& gemm = std::get<conv::AotInstance>(instance);
    if(gemm.patch)
    {
        // A patch kernel runs the width-folded problem; A runs along C, B along Y * C.
        const auto patchLaunch = conv::patchInstanceLaunch(matched.problem, matched.geometry, gemm);
        const auto patchArgs = patchLaunch ? conv::implicitGemmKernargs(patchLaunch->first,
                                                                        matched.geometry,
                                                                        patchLaunch->second)
                                           : std::nullopt;
        if(!patchArgs)
        {
            return std::nullopt;
        }
        return ConvLaunch{patchLaunch->second, *patchArgs};
    }
    const auto launch = conv::aotInstanceLaunch(matched.problem, matched.geometry, gemm);
    const auto kernargs
        = launch ? conv::implicitGemmKernargs(matched.problem, matched.geometry, *launch)
                 : std::nullopt;
    if(!kernargs)
    {
        return std::nullopt;
    }
    if(gemm.splitK <= 1)
    {
        return ConvLaunch{*launch, *kernargs};
    }
    // Split-K (two-stage): Stage 1 into the fp32 slabs, Stage 2 folds them into Y.
    const auto split
        = conv::splitKLaunch(matched.problem, matched.geometry, gemm.tileK, gemm.splitK, *launch);
    if(!split)
    {
        return std::nullopt;
    }
    ConvLaunch convLaunch{split->stage1, *kernargs};
    convLaunch.reduce = split->stage2;
    convLaunch.workspaceBytes = (split->wsBytes + 255) / 256 * 256;
    convLaunch.splitSlabs = split->ksCount;
    convLaunch.splitK = SplitKLaunch{static_cast<int32_t>(split->ks),
                                     static_cast<int32_t>(split->ksCount),
                                     static_cast<int32_t>(split->elems),
                                     static_cast<int32_t>(split->wsBytes)};
    return convLaunch;
}

/// One launch per batch chunk, each its images as a problem of its own, as rocKE's
/// direct_kernel_sweep._batch_split_plan runs it: every chunk must launch, and a split-C
/// kernel, whose workspace would span the whole batch, is refused.
std::optional<ConvLaunch> batchSplitLaunch(const MatchedProblem& matched,
                                           const conv::DirectInstance& direct)
{
    if(direct.splitC != 1)
    {
        return std::nullopt;
    }
    std::vector<BatchChunkLaunch> chunks;
    chunks.reserve(matched.batchChunks.size());
    for(const auto images : matched.batchChunks)
    {
        auto sub = matched.problem;
        sub.n = images;
        const auto geometry = conv::deriveGeometry(sub);
        const auto launch
            = geometry ? conv::directInstanceLaunch(sub, *geometry, direct) : std::nullopt;
        if(!launch)
        {
            return std::nullopt;
        }
        chunks.push_back(
            {images, *launch, conv::directKernargs(sub, *geometry), geometry->tensorBytes});
    }
    ConvLaunch launch{chunks.front().geometry, chunks.front().kernargs};
    launch.batchChunks = std::move(chunks);
    return launch;
}

/// The NHWC copies of @p matched's NCHW operands (X, W, Y), after @p base bytes of the
/// kernel's own workspace. Byte counts are the whole tensors', also for a batch-split
/// kernel, whose chunks walk the copies. A kernel that stores Y NCHW (@p yInPlace) writes
/// the graph's Y, so Y gets no copy.
conv_nchw::Staging stagingOf(const MatchedProblem& matched, int64_t base, bool yInPlace)
{
    const auto& p = matched.problem;
    const auto& g = matched.geometry;
    return conv_nchw::stage(
        base,
        {conv_nchw::Operand{matched.layouts[0],
                            true,
                            p.n / matched.depth.planes,
                            p.c,
                            p.hi * p.wi * matched.depth.planes,
                            2 * p.n * p.c * p.hi * p.wi,
                            false,
                            false,
                            matched.realC,
                            false,
                            matched.depth.samples},
         conv_nchw::Operand{matched.layouts[1],
                            true,
                            p.k,
                            p.c / p.groups,
                            p.y * p.x,
                            2 * p.k * (p.c / p.groups) * p.y * p.x,
                            false,
                            false,
                            matched.realC},
         conv_nchw::Operand{yInPlace ? conv_aot::Layout::NHWC : matched.layouts[2],
                            false,
                            p.n / matched.depth.planes,
                            p.k,
                            g.ho * g.wo * matched.depth.planes,
                            2 * p.n * p.k * g.ho * g.wo}});
}

/// The launch of @p kernel on @p matched as it is: its instance's (aotInstanceLaunch), with a
/// transpose in the engine for every NCHW operand.
template <const Engine& E>
std::optional<ConvLaunch> aotKernelFitsAs(const MatchedProblem& matched,
                                          const KernelDefinition& kernel)
{
    const char* dtype = matched.dtype == data_objects::DataType::HALF ? "fp16" : "bf16";
    AotPrepared scratch;
    const auto& prepared = preparedOf<E>(kernel, scratch);
    // outNchw < 0: an onchw token that does not parse (conv_nchw::labelOutNchw).
    if(prepared.dtype != dtype || !prepared.instance || prepared.outNchw < 0)
    {
        return std::nullopt;
    }
    if(const auto* direct = std::get_if<conv::DirectInstance>(&*prepared.instance);
       direct != nullptr && direct->variant == conv::DirectVariant::WIN && !E.windowedDepthwise)
    {
        return std::nullopt;
    }
    auto launch = aotInstanceLaunch(matched, *prepared.instance);
    if(!launch)
    {
        return std::nullopt;
    }
    // An NCHW-output instance serves an NCHW Y whose H*W its store width divides (a store
    // never crosses an image), as an implicit-GEMM launch only.
    const auto outNchw = prepared.outNchw;
    if(outNchw > 0
       && (launch->nativePlan || !std::holds_alternative<conv::AotInstance>(*prepared.instance)
           || matched.layouts[2] != conv_aot::Layout::NCHW || matched.depth.planes != 1
           || (matched.geometry.ho * matched.geometry.wo) % outNchw != 0))
    {
        return std::nullopt;
    }
    if(!launch->nativePlan)
    {
        if(matched.depth.taps != 1)
        {
            return std::nullopt; // X's stacked planes are packed NCHW images only
        }
        launch->staging = stagingOf(matched, launch->workspaceBytes, outNchw > 0);
    }
    // An all-NHWC graph stages nothing: skip resolving the archive (filesystem calls) per
    // candidate kernel.
    if(!launch->staging.operands.empty()
       && !conv_nchw::stagingVariants(E.name, conv_nchw::archiveOf(kernel), launch->staging))
    {
        return std::nullopt;
    }
    return launch;
}

/// The launch of @p kernel on the graph as it is, else on gfx950 on its lifted problem
/// (liftedOf): the other engines' kernels and rankers are not tuned for one.
template <const Engine& E>
std::optional<ConvLaunch> aotKernelFits(const MatchedProblem& matched,
                                        const KernelDefinition& kernel)
{
    auto launch = aotKernelFitsAs<E>(matched, kernel);
    if constexpr(&E == &GFX950_ENGINE)
    {
        const auto lifted = launch ? std::nullopt : liftedOf(matched);
        launch = lifted ? aotKernelFitsAs<E>(*lifted, kernel) : std::move(launch);
        if(lifted && launch)
        {
            launch->lifted = true;
        }
    }
    return launch;
}

template <const Engine& E>
bool aotKernelMatches(const MatchContext& context,
                      const BoundTokens& bound,
                      const KernelDefinition& kernel)
{
    // First: another 3-D pack answers for every kernel of a graph it serves.
    if(const auto admitted = conv3d_few_channels::admission(bound, kernel))
    {
        return *admitted;
    }
    if(const auto admitted = std::max({conv3d_dense::admission(bound, kernel),
                                       conv3d_ig::admission(bound, kernel),
                                       conv3d_wan::admission(bound, kernel),
                                       conv_dw3d::admission(bound, kernel),
                                       conv_ig3d::admission(bound, kernel),
                                       conv3d_grouped::kernelMatches(bound, kernel)}))
    {
        return *admitted;
    }
    const auto matched = matchedFromBound<E>(context, bound);
    return matched && aotKernelFits<E>(*matched, kernel).has_value();
}

/// The fallback score's bonus for an NCHW-output twin's widest store (aotScore): below
/// the smallest vector-width tie-break of conv::aotInstanceScore (1e-3 / 24).
constexpr double OUT_NCHW_BONUS = 2e-5;

template <const Engine& E>
double
    aotScore(const MatchContext& context, const BoundTokens& bound, const KernelDefinition& kernel)
{
    if(const auto score = conv3d_few_channels::fallbackScore(bound, kernel))
    {
        return *score;
    }
    if(const auto score = std::max({conv3d_dense::fallbackScore(bound, kernel),
                                    conv3d_ig::fallbackScore(bound, kernel),
                                    conv3d_wan::fallbackScore(bound, kernel),
                                    conv_dw3d::fallbackScore(bound, kernel),
                                    conv_ig3d::fallbackScore(bound, kernel),
                                    conv3d_grouped::fallbackScore(bound, kernel)}))
    {
        return *score;
    }
    // Deterministic fallback only. Only kernels the kernel matcher admitted are scored,
    // so a refusal here is a contract violation, ranked last (-1). A depthwise direct
    // instance (std, spatial, tiled, col) ranks above every
    // implicit-GEMM one (conv::aotInstanceScore stays in [0, 2)), the default direct arm
    // first: implicit GEMM leaves most lanes idle on one channel per group. An instance
    // carries no build group count, so the default arm is the one for the graph's.
    //
    // The grouped and non-grouped direct kernels compete with implicit GEMM on ordinary
    // graphs, and nothing yet measures which wins where. Until rocKE's dispatcher or a
    // tuned heuristic ranks them, they take a neutral placeholder below every
    // implicit-GEMM instance (and above a refusal): an unbenchmarked plan keeps serving
    // implicit GEMM wherever it can, and the direct kernels are chosen by benchmarking,
    // a recorded winner, the kernel_family knob, or where nothing else serves.
    //
    // gfx1250 ranks by the catalog's priority instead: its instance list is ordered by
    // measured timings (make_conv_aot_config.priorities sets the first entry highest), the
    // order rocKE's own dispatcher tries them in.
    auto matched = matchedFromBound<E>(context, bound);
    AotPrepared scratch;
    const auto& prepared = preparedOf<E>(kernel, scratch);
    const auto& instance = prepared.instance;
    const bool scored = matched && instance && prepared.outNchw >= 0;
    auto launch = scored ? aotInstanceLaunch(*matched, *instance) : std::nullopt;
    if constexpr(&E == &GFX950_ENGINE)
    {
        if(auto lifted = scored && !launch ? liftedOf(*matched) : std::nullopt)
        {
            launch = aotInstanceLaunch(*lifted, *instance);
            matched = std::move(lifted);
        }
    }
    if(!launch)
    {
        return -1.0;
    }
    if constexpr(isGfx1250(E))
    {
        return static_cast<double>(kernel.priority);
    }
    if(std::holds_alternative<direct_label::Instance>(*instance))
    {
        // A generic label kernel: unranked here, like the engine's own direct kernels.
        return -0.5;
    }
    if(std::holds_alternative<flex::Instance>(*instance))
    {
        // Flex: unranked here, like the grouped and non-grouped direct kernels; chosen by
        // benchmarking, a recorded winner or where nothing else serves.
        return -0.5;
    }
    if(std::holds_alternative<native::FwdInstance>(*instance))
    {
        // Native NCHW: unranked here (the trained ranker orders the catalog). It sits just
        // above the non-depthwise direct kernels (-0.5), which it would otherwise tie, but
        // below every implicit-GEMM and pure-depthwise direct plan: without the ranker
        // an all-NCHW graph that one of those also serves runs it (transposed); only a
        // graph that the non-depthwise direct kernels alone serve runs the native one.
        // The dgrad engine has no negative scores, so there the native kernels rank below
        // every transposed plan. The natives all tie here, so ranking them above every
        // transposed plan would pick an arbitrary one.
        return -0.25;
    }
    if(const auto* direct = std::get_if<conv::DirectInstance>(&*instance))
    {
        // The score is also called on its own (fallback ranking, tests): refuse here too
        // a windowed-depthwise kernel this engine does not launch.
        if(direct->variant == conv::DirectVariant::WIN && !E.windowedDepthwise)
        {
            return -1.0;
        }
        // win packages both a pure-depthwise arm (cpg == 1, which competes with
        // std/spatial/tiled/col) and a grouped one (cpg a multiple of 8): only the
        // former is pure depthwise.
        const bool pureDepthwise = direct->variant == conv::DirectVariant::WIN
                                       ? direct->cpg <= 1
                                       : conv::isDepthwiseDirectVariant(direct->variant);
        if(!pureDepthwise)
        {
            return -0.5;
        }
        return conv::isDefaultDirectArm(
                   matched->problem.groups, direct->variant, direct->blockW, direct->blockWaves)
                   ? 4.0
                   : 3.0;
    }
    // An NCHW-output twin (outNchw) launches exactly as its base, so the two would tie
    // and the catalog order would pick one. On an NCHW Y the twin skips the output
    // transpose: a bonus below any vector-width difference (1e-3 / 24 per element) breaks
    // the tie toward it, the wider store first.
    const double outNchwBonus
        = prepared.outNchw > 0 && matched->layouts[2] == conv_aot::Layout::NCHW
              ? OUT_NCHW_BONUS * static_cast<double>(prepared.outNchw) / 8.0
              : 0.0;
    return conv::aotInstanceScore(matched->problem,
                                  matched->geometry,
                                  std::get<conv::AotInstance>(*instance),
                                  launch->geometry)
           + outNchwBonus;
}

/// Which of the instances serving a graph run: the CandidateFilterFn registered under the
/// kernel matcher's symbol, so it sees every instance aotKernelMatches admitted at once.
/// Among implicit-GEMM instances it keeps the problem's widest vector widths, or every
/// serving instance when none bakes them (sel::widestVectorSelection); "serves" is the
/// capability, this is the policy. rocKE's direct benchmark runs every direct kernel that
/// serves, so direct instances all stay, and so do group-merged ones.
/// (conv_fwd_aot_runtime_candidates in convolution_forward.py is the same policy, for both
/// targets.)
template <const Engine& E>
std::vector<bool> widestVectorFilter(const MatchContext& context,
                                     const BoundTokens& bound,
                                     const std::vector<const KernelDefinition*>& candidates)
{
    std::vector<bool> keep(candidates.size(), true);
    std::vector<size_t> implicitGemm;
    std::vector<sel::AotSelectionKey> keys;
    AotPrepared scratch;
    for(size_t i = 0; i < candidates.size(); ++i)
    {
        const auto& prepared = preparedOf<E>(*candidates[i], scratch);
        if(!prepared.instance || !prepared.epilogue)
        {
            continue;
        }
        // prepared.instance is a std::variant holding one alternative per kernel, and
        // std::get_if on the other alternative yields nullptr. So the two implicit-GEMM
        // paths below are exclusive without an `if constexpr(isGfx1250(E))`: the
        // gfx950 engines hold conv::AotInstance (the first path) or conv::DirectInstance,
        // the gfx1250 one gfx1250::CatalogKernel (the second path, which wraps a gemm
        // only for its implicit-GEMM rows). A kernel never reaches both, so it is never
        // keyed twice.
        // A merged instance records derived widths (0), so no width comparison applies
        // to it: like a direct one, it stays.
        // A label-carried instance (instance_id = its rocKE label) stays a candidate and
        // takes no part in the width selection, so the engine's own candidate set is
        // exactly what it is without the label-carried catalog.
        const bool labelCarried
            = conv_aot::isLabelCarried(*candidates[i], conv_aot::FWD_LABEL_PREFIX);
        if(const auto* gemm = std::get_if<conv::AotInstance>(&*prepared.instance);
           gemm != nullptr && gemm->groupMerge == 1 && !labelCarried)
        {
            implicitGemm.push_back(i);
            keys.push_back({*prepared.epilogue, gemm->vectorA, gemm->vectorB, gemm->vectorC});
        }
        const auto* catalog = std::get_if<gfx1250::CatalogKernel>(&*prepared.instance);
        const auto* gemm = catalog != nullptr ? catalog->implicitGemm() : nullptr;
        if(gemm != nullptr && gemm->groupMerge == 1)
        {
            implicitGemm.push_back(i);
            keys.push_back({*prepared.epilogue, gemm->vectorA, gemm->vectorB, gemm->vectorC});
        }
    }
    if(keys.empty())
    {
        return keep;
    }
    // Every candidate was admitted by aotKernelMatches, so the graph matches.
    const auto matched = matchedFromBound<E>(context, bound);
    if(!matched)
    {
        return keep;
    }
    const auto& problem = matched->problem;
    // On gfx950 and gfx942 the implicit-GEMM instances run the width-folded problem, so its
    // channel run decides the widest load width (a 3-channel patch embedding folds to
    // X * 3 and loads wide); gfx1250's catalog kernels read the problem itself
    // (ConvFwdAotTarget.width_folded_selection in convolution_forward.py).
    const auto launched = isGfx1250(E) ? problem : conv::implicitGemmLaunchProblem(problem);
    const auto selected = sel::widestVectorSelection(
        keys, launched.c / launched.groups, problem.k / problem.groups);
    for(size_t j = 0; j < implicitGemm.size(); ++j)
    {
        keep[implicitGemm[j]] = selected[j];
    }
    return keep;
}

/// The candidate filter: the widest-vector policy above, then, on the gfx950 engine, the
/// cold-dominance refusal (conv_cold_refusal) for NHWC 3x3 stride-1 dilation-1 problems.
template <const Engine& E>
std::vector<bool> aotCandidateFilter(const MatchContext& context,
                                     const BoundTokens& bound,
                                     const std::vector<const KernelDefinition*>& candidates)
{
    auto keep = widestVectorFilter<E>(context, bound, candidates);
    if constexpr(&E == &GFX950_ENGINE)
    {
        if(const auto matched = matchedFromBound<E>(context, bound))
        {
            const auto& p = matched->problem;
            const bool nhwc = matched->layouts[0] == conv_aot::Layout::NHWC
                              && matched->layouts[1] == conv_aot::Layout::NHWC
                              && matched->layouts[2] == conv_aot::Layout::NHWC;
            conv_cold_refusal::apply(nhwc && p.y == 3 && p.x == 3 && p.strideH == 1
                                         && p.strideW == 1 && p.dilationH == 1 && p.dilationW == 1,
                                     candidates,
                                     keep);
        }
    }
    return keep;
}

/// How this pack admits a kernel for a matched graph and launches it (aotKernelFits).
using KernelFits = std::optional<ConvLaunch> (*)(const MatchedProblem&, const KernelDefinition&);

/// The message prefix of an engine's errors: "<arch>_conv_fwd".
template <const Engine& E>
std::string errorPrefix()
{
    return std::string(E.arch) + "_conv_fwd";
}

template <const Engine& E>
void requireBindings(const BoundTokens& bound, const Binding& binding)
{
    if(tryGetBoundInt(bound, E.xToken) != std::optional<int64_t>(binding.x)
       || tryGetBoundInt(bound, E.wToken) != std::optional<int64_t>(binding.w)
       || tryGetBoundInt(bound, E.yToken) != std::optional<int64_t>(binding.y))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            errorPrefix<E>() + " dispatch requires this graph matcher's tensor bindings");
    }
}

/// Defense-in-depth: matchProblem already declines a graph whose output isn't NHWK, so
/// this never throws for a kernel reached through this pack's own matchers. It stays as
/// prepare()'s own invariant check regardless.
template <const Engine& E>
void requireOutput(const MatchContext& context, const MatchedProblem& matched)
{
    const auto* output = findTensor(context, matched.binding.y);
    if(!outputMatches(output, matched))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            errorPrefix<E>()
                + " requires packed NHWK output with the inferred convolution dimensions");
    }
}

/// The kernel ABI buildIngestorKernelCode verifies the loaded symbol against: rocKE's AOT
/// conv kernels open with (A*, B*, D*, A_bytes:i32, B_bytes:i32, D_bytes:i32) and follow
/// with @p names as i32s (rocke/library/kernels/common/conv_abi.py).
///
/// NAMES ARE LOAD-BEARING. Every problem argument is a by_value i32, so kind and size alone
/// cannot tell p_Hi from p_Wi; a reordered list would launch with every argument past the
/// first divergence shifted. requireSignatureMatch compares names whenever both sides
/// carry one, and hkp_pack records the builder's parameter names.
template <size_t Count>
std::vector<KernelArgument> convFwdKernelSignature(const std::array<std::string_view, Count>& names)
{
    constexpr auto POINTER_BYTES = static_cast<uint32_t>(sizeof(void*));
    constexpr auto I32_BYTES = static_cast<uint32_t>(sizeof(int32_t));
    std::vector<KernelArgument> signature;
    uint32_t offset = 0;
    for(const auto* name : {"A", "B", "D"})
    {
        signature.push_back({"global_buffer", POINTER_BYTES, offset, name});
        offset += POINTER_BYTES;
    }
    for(const auto* name : {"A_bytes", "B_bytes", "D_bytes"})
    {
        signature.push_back({"by_value", I32_BYTES, offset, name});
        offset += I32_BYTES;
    }
    for(const auto name : names)
    {
        signature.push_back({"by_value", I32_BYTES, offset, std::string(name)});
        offset += I32_BYTES;
    }
    return signature;
}

const std::vector<KernelArgument>& kernelSignature(const ConvKernargs& kernargs)
{
    static const auto s_implicitGemm = convFwdKernelSignature(conv::IMPLICIT_GEMM_KERNARG_NAMES);
    static const auto s_direct = convFwdKernelSignature(conv::DIRECT_KERNARG_NAMES);
    return std::holds_alternative<conv::DirectKernargs>(kernargs) ? s_direct : s_implicitGemm;
}

/// The ABI of direct_fwd_rr_wfmt (conv_direct_transform_signature with runtime channels):
/// A (W), D (the formatted weights), their byte sizes, then p_cpg and p_kpg as i32s.
const std::vector<KernelArgument>& rrWfmtSignature()
{
    static const auto s_signature = [] {
        constexpr auto POINTER_BYTES = static_cast<uint32_t>(sizeof(void*));
        constexpr auto I32_BYTES = static_cast<uint32_t>(sizeof(int32_t));
        std::vector<KernelArgument> signature;
        uint32_t offset = 0;
        for(const auto* name : {"A", "D"})
        {
            signature.push_back({"global_buffer", POINTER_BYTES, offset, name});
            offset += POINTER_BYTES;
        }
        for(const auto* name : {"A_bytes", "D_bytes", "p_cpg", "p_kpg"})
        {
            signature.push_back({"by_value", I32_BYTES, offset, name});
            offset += I32_BYTES;
        }
        return signature;
    }();
    return s_signature;
}

/// The ABI of direct_nchw_subsample2 (subsample_signature in conv_direct_nchw_phase.py):
/// native::SUBSAMPLE_POINTER_NAMES, then native::SUBSAMPLE_KERNARG_NAMES as i32s.
const std::vector<KernelArgument>& subsampleSignature()
{
    static const auto s_signature = [] {
        std::vector<conv_aot::ArgumentSpec> arguments;
        arguments.reserve(native::SUBSAMPLE_POINTER_NAMES.size()
                          + native::SUBSAMPLE_KERNARG_NAMES.size());
        for(const auto name : native::SUBSAMPLE_POINTER_NAMES)
        {
            arguments.push_back({name, true});
        }
        for(const auto name : native::SUBSAMPLE_KERNARG_NAMES)
        {
            arguments.push_back({name, false});
        }
        return conv_aot::kernelSignature(arguments);
    }();
    return s_signature;
}

/// Stage 1 of a label-carried split-K forward kernel: the implicit-GEMM ABI, then ws_ptr,
/// ws_bytes, ks, ks_count (ConvArgs with split_k in rocKE's conv_args.py).
const std::vector<KernelArgument>& splitKStage1Signature()
{
    static const auto s_signature = [] {
        constexpr auto POINTER_BYTES = static_cast<uint32_t>(sizeof(void*));
        constexpr auto I32_BYTES = static_cast<uint32_t>(sizeof(int32_t));
        auto signature = convFwdKernelSignature(conv::IMPLICIT_GEMM_KERNARG_NAMES);
        auto offset = signature.back().offset + signature.back().size;
        offset = (offset + POINTER_BYTES - 1) / POINTER_BYTES * POINTER_BYTES;
        signature.push_back({"global_buffer", POINTER_BYTES, offset, "ws_ptr"});
        offset += POINTER_BYTES;
        for(const auto* name : {"ws_bytes", "ks", "ks_count"})
        {
            signature.push_back({"by_value", I32_BYTES, offset, name});
            offset += I32_BYTES;
        }
        return signature;
    }();
    return s_signature;
}

/// Stage 2 of a split-K forward kernel (fwd_split_k_reduce_signature in rocKE's
/// conv_fwd_split_k_reduce.py): ws_ptr, d_ptr, elems, ws_bytes, d_bytes, ks_count.
const std::vector<KernelArgument>& splitKStage2Signature()
{
    static const auto s_signature = [] {
        constexpr auto POINTER_BYTES = static_cast<uint32_t>(sizeof(void*));
        constexpr auto I32_BYTES = static_cast<uint32_t>(sizeof(int32_t));
        std::vector<KernelArgument> signature;
        uint32_t offset = 0;
        for(const auto* name : {"ws_ptr", "d_ptr"})
        {
            signature.push_back({"global_buffer", POINTER_BYTES, offset, name});
            offset += POINTER_BYTES;
        }
        for(const auto* name : {"elems", "ws_bytes", "d_bytes", "ks_count"})
        {
            signature.push_back({"by_value", I32_BYTES, offset, name});
            offset += I32_BYTES;
        }
        return signature;
    }();
    return s_signature;
}

/// One launch of a batch-split kernel, ready to run: its code with this chunk's grid,
/// and the byte offsets of its activation and output windows.
struct PreparedBatchChunk
{
    IngestorKernelCode code;
    int64_t activationOffset;
    int64_t outputOffset;
    std::array<int32_t, 3> bytes;
    ConvKernargs kernargs;
};

class PreparedConvFwd : public PreparedDispatch
{
public:
    PreparedConvFwd(IngestorKernelCode code,
                    std::optional<IngestorKernelCode> reduceCode,
                    Binding binding,
                    std::array<int32_t, 3> bytes,
                    ConvKernargs kernargs,
                    int64_t workspaceBytes)
        : _code(std::move(code))
        , _reduceCode(std::move(reduceCode))
        , _binding(binding)
        , _bytes(bytes)
        , _kernargs(kernargs)
        , _workspaceBytes(workspaceBytes)
    {
    }

    /// A hipModule_t belongs to the device it loaded on, so the kernel is resolved per
    /// launch stream rather than held as one pointer.
    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }
    /// The fold of a split-C kernel, launched after it; null for every other kernel.
    compilation::IRunnableKernel* reduceKernelForStream(hipStream_t stream) const
    {
        return _reduceCode ? &_reduceCode->kernelForStream(stream) : nullptr;
    }
    const Binding& binding() const
    {
        return _binding;
    }
    const std::array<int32_t, 3>& bytes() const
    {
        return _bytes;
    }
    const ConvKernargs& kernargs() const
    {
        return _kernargs;
    }
    int64_t workspaceBytes() const
    {
        return _workspaceBytes;
    }
    /// The launches of a batch-split kernel, in batch order; empty for every other kernel.
    const std::vector<PreparedBatchChunk>& batchChunks() const
    {
        return _batchChunks;
    }
    /// The whole tensors' byte counts a batch-split kernel's chunks cover.
    const std::array<int64_t, 3>& wholeBytes() const
    {
        return _wholeBytes;
    }
    void setBatchChunks(std::vector<PreparedBatchChunk> chunks, std::array<int64_t, 3> wholeBytes)
    {
        _batchChunks = std::move(chunks);
        _wholeBytes = wholeBytes;
    }
    /// The NHWC copies of the graph's NCHW operands, after the split-C partial sums.
    const conv_nchw::Staging& staging() const
    {
        return _staging;
    }
    /// The loaded transpose of each staged operand.
    const std::vector<conv_nchw::PreparedTranspose>& transposes() const
    {
        return _transposes;
    }
    void setStaging(conv_nchw::Staging staging,
                    std::vector<conv_nchw::PreparedTranspose> transposes)
    {
        _staging = std::move(staging);
        _transposes = std::move(transposes);
    }
    /// The inputs' transposes as one launch, when merged.
    const std::optional<conv_nchw::PreparedPrep>& prep() const
    {
        return _prep;
    }
    void setPrep(std::optional<conv_nchw::PreparedPrep> prep)
    {
        _prep = std::move(prep);
    }
    /// The split-C fold and the output transpose as one launch, when fused (the fold is
    /// then not launched).
    const std::optional<conv_nchw::PreparedTail>& tail() const
    {
        return _tail;
    }
    void setTail(std::optional<conv_nchw::PreparedTail> tail)
    {
        _tail = std::move(tail);
    }
    /// An rr label kernel's weight-format launch, run before the conv; null otherwise.
    compilation::IRunnableKernel* wfmtKernelForStream(hipStream_t stream) const
    {
        return _wfmtCode ? &_wfmtCode->kernelForStream(stream) : nullptr;
    }
    const std::array<int32_t, 2>& wfmtArgs() const
    {
        return _wfmtArgs;
    }
    int32_t wfmtBytes() const
    {
        return _wfmtBytes;
    }
    void setWfmt(IngestorKernelCode code, std::array<int32_t, 2> args, int32_t bytes)
    {
        _wfmtCode = std::move(code);
        _wfmtArgs = args;
        _wfmtBytes = bytes;
    }
    /// A label-carried split-K kernel's Stage 1 / Stage 2 values; null otherwise.
    const SplitKLaunch* splitK() const
    {
        return _splitK ? &*_splitK : nullptr;
    }
    void setSplitK(SplitKLaunch splitK)
    {
        _splitK = splitK;
    }
    /// A native-NCHW instance's plan and filter staging; null for every other kernel.
    const native::FwdPlan* nativePlan() const
    {
        return _nativePlan ? &*_nativePlan : nullptr;
    }
    const native::WeightStaging& nativeStaging() const
    {
        return _nativeStaging;
    }
    void setNative(native::FwdPlan plan, native::WeightStaging staging)
    {
        _nativePlan = plan;
        _nativeStaging = staging;
    }
    /// A native pw: kernel's subsample launch, run before the conv; null otherwise.
    compilation::IRunnableKernel* subsampleKernelForStream(hipStream_t stream) const
    {
        return _subsampleCode ? &_subsampleCode->kernelForStream(stream) : nullptr;
    }
    void setSubsample(IngestorKernelCode code)
    {
        _subsampleCode = std::move(code);
    }

private:
    // Holds both the program/module and its kernel view; owns no MatchContext data.
    IngestorKernelCode _code;
    std::optional<IngestorKernelCode> _reduceCode;
    Binding _binding;
    std::array<int32_t, 3> _bytes;
    ConvKernargs _kernargs;
    int64_t _workspaceBytes;
    std::vector<PreparedBatchChunk> _batchChunks;
    std::array<int64_t, 3> _wholeBytes{};
    conv_nchw::Staging _staging;
    std::vector<conv_nchw::PreparedTranspose> _transposes;
    std::optional<conv_nchw::PreparedPrep> _prep;
    std::optional<conv_nchw::PreparedTail> _tail;
    std::optional<SplitKLaunch> _splitK;
    std::optional<IngestorKernelCode> _wfmtCode;
    std::array<int32_t, 2> _wfmtArgs{};
    int32_t _wfmtBytes = 0;
    std::optional<native::FwdPlan> _nativePlan;
    native::WeightStaging _nativeStaging;
    std::optional<IngestorKernelCode> _subsampleCode;
};

/// One launch of @p kernel: A*, B*, D*, A_bytes:i32, B_bytes:i32, D_bytes:i32, then the
/// family's AOT problem block in kernelSignature's order. The byte counts are storage
/// sizes, not element counts.
void launchConvKernel(compilation::IRunnableKernel& kernel,
                      hipStream_t stream,
                      const std::array<void*, 3>& pointers,
                      const std::array<int32_t, 3>& bytes,
                      const ConvKernargs& kernargs)
{
    std::visit(
        [&](const auto& values) {
            std::apply(
                [&](const auto&... args) {
                    kernel.launch(stream,
                                  pointers[0],
                                  pointers[1],
                                  pointers[2],
                                  bytes[0],
                                  bytes[1],
                                  bytes[2],
                                  args...);
                },
                values);
        },
        kernargs);
}

/// The launch names of @p launch's `sources`, which the handler serving it declares: none
/// for a single launch, conv and reduce for split-C and split-K, wfmt and conv for an rr
/// label kernel, subsample and conv for a native pw: kernel.
std::set<std::string> launchNamesOf(const ConvLaunch& launch)
{
    if(launch.wfmt)
    {
        return {LABEL_RR_WFMT_LAUNCH, LABEL_RR_CONV_LAUNCH};
    }
    if(launch.subsample)
    {
        return {NATIVE_PW_SUBSAMPLE_LAUNCH, NATIVE_PW_CONV_LAUNCH};
    }
    if(launch.reduce)
    {
        return {SPLIT_C_CONV_LAUNCH, SPLIT_C_REDUCE_LAUNCH};
    }
    return {};
}

/// The dispatch handler of one engine's packs. A single-launch handler (no @p
/// launchNames) runs each kernel's `kernel_source`; the split-C handler declares the
/// launches "conv" and "reduce" of its kernels' `sources` and runs both, the conv pass
/// into the workspace and the fold from it into the output, in that order on one stream.
template <const Engine& E>
class ConvFwdDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    ConvFwdDispatchHandler(const compilation::KpackKernelLoader& loader,
                           KernelFits fits,
                           std::set<std::string> launchNames = {})
        : _loader(loader)
        , _fits(fits)
        , _launchNames(std::move(launchNames))
    {
    }

    std::set<std::string> launchNames() const override
    {
        return _launchNames;
    }

    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        // Implicit GEMM uses registers and statically allocated LDS only, the direct
        // kernels at most static LDS; only a split-C kernel's partial sums and the NHWC
        // copies of NCHW operands need scratch.
        const auto matched = matchProblem<E>(context);
        const auto launch = matched ? _fits(*matched, kernel) : std::nullopt;
        // Refused together with prepare: a split-C kernel runs through the split-C
        // handler only, and every kernel of that pack is split-C; likewise an rr label
        // kernel.
        if(!launch || launchNamesOf(*launch) != _launchNames)
        {
            return 0;
        }
        return static_cast<size_t>(launch->staging.workspaceBytes);
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        auto matched = matchProblem<E>(context);
        const auto launch = matched ? _fits(*matched, kernel) : std::nullopt;
        if(launch && launch->lifted)
        {
            matched = liftedOf(*matched);
        }
        // A split-C kernel launches through this pack's two-launch handler only, and
        // every kernel of that pack is split-C; likewise an rr label kernel.
        if(!launch || launchNamesOf(*launch) != _launchNames)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                errorPrefix<E>()
                    + " graph or packaged kernel does not satisfy the convolution contract");
        }
        requireBindings<E>(bound, matched->binding);
        requireOutput<E>(context, *matched);

        // This pack ships prebuilt code objects only; _fits already refused every
        // other source kind. Each family has its own ABI, so the signature follows it.
        // No kernel of this pack uses dynamic LDS.
        const auto& signature = kernelSignature(launch->kernargs);
        const auto load
            = [&](const KernelDefinition& definition, const conv::LaunchGeometry& geometry) {
                  auto code = buildIngestorKernelCode(_loader, context, definition, signature);
                  code.setBlockSize(geometry.blockX, 1, 1);
                  code.setGridSize(geometry.gridX, geometry.gridY, geometry.gridZ);
                  code.setSharedMemBytes(0);
                  return code;
              };
        std::unique_ptr<PreparedConvFwd> prepared;
        if(launch->splitK)
        {
            const auto loadAs = [&](const KernelDefinition& definition,
                                    const std::vector<KernelArgument>& abi,
                                    const conv::LaunchGeometry& geometry) {
                auto code = buildIngestorKernelCode(_loader, context, definition, abi);
                code.setBlockSize(geometry.blockX, 1, 1);
                code.setGridSize(geometry.gridX, geometry.gridY, geometry.gridZ);
                code.setSharedMemBytes(0);
                return code;
            };
            prepared = std::make_unique<PreparedConvFwd>(
                loadAs(launchKernelDefinition(kernel, SPLIT_C_CONV_LAUNCH),
                       splitKStage1Signature(),
                       launch->geometry),
                loadAs(launchKernelDefinition(kernel, SPLIT_C_REDUCE_LAUNCH),
                       splitKStage2Signature(),
                       *launch->reduce),
                matched->binding,
                matched->geometry.tensorBytes,
                launch->kernargs,
                launch->workspaceBytes);
            prepared->setSplitK(*launch->splitK);
        }
        else if(launch->wfmt)
        {
            // rr: the weight format (its own ABI) and the conv launch of `sources`.
            auto conv
                = load(launchKernelDefinition(kernel, LABEL_RR_CONV_LAUNCH), launch->geometry);
            prepared = std::make_unique<PreparedConvFwd>(std::move(conv),
                                                         std::nullopt,
                                                         matched->binding,
                                                         matched->geometry.tensorBytes,
                                                         launch->kernargs,
                                                         launch->workspaceBytes);
            auto wfmt
                = buildIngestorKernelCode(_loader,
                                          context,
                                          launchKernelDefinition(kernel, LABEL_RR_WFMT_LAUNCH),
                                          rrWfmtSignature());
            wfmt.setBlockSize(launch->wfmt->blockX, 1, 1);
            wfmt.setGridSize(launch->wfmt->gridX, launch->wfmt->gridY, launch->wfmt->gridZ);
            wfmt.setSharedMemBytes(0);
            prepared->setWfmt(std::move(wfmt), launch->wfmtArgs, launch->wfmtBytes);
            if(!launch->batchChunks.empty())
            {
                // A batch-split rr: one conv code object per chunk, over consecutive
                // windows of X and Y; all of them read the formatted weights.
                const auto& problem = matched->problem;
                const int64_t activationImage = 2 * problem.hi * problem.wi * problem.c;
                const int64_t outputImage
                    = 2 * matched->geometry.ho * matched->geometry.wo * problem.k;
                std::vector<PreparedBatchChunk> chunks;
                chunks.reserve(launch->batchChunks.size());
                int64_t done = 0;
                for(const auto& chunk : launch->batchChunks)
                {
                    chunks.push_back(
                        {load(launchKernelDefinition(kernel, LABEL_RR_CONV_LAUNCH), chunk.geometry),
                         done * activationImage,
                         done * outputImage,
                         chunk.tensorBytes,
                         chunk.kernargs});
                    done += chunk.images;
                }
                prepared->setBatchChunks(std::move(chunks),
                                         {done * activationImage,
                                          int64_t{matched->geometry.tensorBytes[1]},
                                          done * outputImage});
            }
        }
        else if(launch->subsample)
        {
            // pw: the subsample launch (its own ABI) and the conv launch of `sources`.
            auto conv
                = load(launchKernelDefinition(kernel, NATIVE_PW_CONV_LAUNCH), launch->geometry);
            prepared = std::make_unique<PreparedConvFwd>(std::move(conv),
                                                         std::nullopt,
                                                         matched->binding,
                                                         matched->geometry.tensorBytes,
                                                         launch->kernargs,
                                                         launch->workspaceBytes);
            auto subsample = buildIngestorKernelCode(
                _loader,
                context,
                launchKernelDefinition(kernel, NATIVE_PW_SUBSAMPLE_LAUNCH),
                subsampleSignature());
            subsample.setBlockSize(launch->subsample->blockX, 1, 1);
            subsample.setGridSize(
                launch->subsample->gridX, launch->subsample->gridY, launch->subsample->gridZ);
            subsample.setSharedMemBytes(0);
            prepared->setSubsample(std::move(subsample));
            prepared->setNative(*launch->nativePlan, launch->nativeStaging);
        }
        else
        {
            prepared = prepareConv(*matched, *launch, load, kernel);
            if(launch->nativePlan)
            {
                prepared->setNative(*launch->nativePlan, launch->nativeStaging);
            }
        }
        prepared->setStaging(
            launch->staging,
            conv_nchw::prepareTransposes(
                _loader, context, E.name, conv_nchw::archiveOf(kernel), launch->staging));
        if(!launch->nativePlan)
        {
            // NHWC kernels on NCHW operands: X and W transposed in one launch, when the
            // bundle ships the merged prep kernel; a split-C fold and the output transpose
            // in another, when it ships the fused tail.
            prepared->setPrep(conv_nchw::preparePrep(
                _loader, context, E.name, conv_nchw::archiveOf(kernel), launch->staging, 0, {}));
            prepared->setTail(prepareFoldTail(*matched, *launch, kernel, context));
        }
        return prepared;
    }

    /// The ConvNchwTail launch replacing a split-C fold and the transpose of an NCHW
    /// output, when @p launch has such a fold over fp32 slabs at the start of the
    /// workspace; nullopt otherwise.
    std::optional<conv_nchw::PreparedTail> prepareFoldTail(const MatchedProblem& matched,
                                                           const ConvLaunch& launch,
                                                           const KernelDefinition& kernel,
                                                           const MatchContext& context) const
    {
        if(!launch.reduce || !launch.batchChunks.empty() || launch.wfmt)
        {
            return std::nullopt;
        }
        const auto* output = launch.staging.find(2);
        if(output == nullptr || output->input)
        {
            return std::nullopt;
        }
        const auto& t = output->transpose;
        const int64_t elems = t.batch * t.rows * t.cols;
        // Split-K: [ksCount][M][K] fp32 slabs, the workspace rounded up past them.
        if(launch.splitK && launch.splitK->elems != elems)
        {
            return std::nullopt;
        }
        const int64_t slabs = launch.splitSlabs;
        if(elems < 1 || slabs < 1 || slabs * elems * 4 > launch.workspaceBytes)
        {
            return std::nullopt;
        }
        return conv_nchw::prepareTail(_loader,
                                      context,
                                      E.name,
                                      conv_nchw::archiveOf(kernel),
                                      launch.staging,
                                      {slabs,
                                       elems,
                                       std::numeric_limits<int32_t>::max(),
                                       0,
                                       t.rows * t.cols,
                                       matched.dtype != data_objects::DataType::HALF});
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& convPrepared = dynamic_cast<const PreparedConvFwd&>(prepared);
        if(deviceBuffers == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, errorPrefix<E>() + " requires device buffers");
        }
        const auto& binding = convPrepared.binding();
        const auto a
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.x, deviceBuffers, numDeviceBuffers);
        const auto b
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.w, deviceBuffers, numDeviceBuffers);
        const auto d
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.y, deviceBuffers, numDeviceBuffers);
        for(const auto* ptr : {a.ptr, b.ptr, d.ptr})
        {
            if(ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % 16 != 0)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    errorPrefix<E>() + " requires non-null device pointers aligned to 16 bytes");
            }
        }
        const auto stream = handle.getStream();
        const std::array<void*, 3> tensors{a.ptr, b.ptr, d.ptr};
        if(convPrepared.nativePlan() != nullptr)
        {
            launchNative(convPrepared, stream, tensors, workspace);
            return;
        }
        const auto& staging = convPrepared.staging();
        if(!staging.operands.empty()
           && (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                errorPrefix<E>() + " on NCHW operands requires a workspace aligned to 16 bytes");
        }
        const std::array<uintptr_t, 3> addresses{reinterpret_cast<uintptr_t>(a.ptr),
                                                 reinterpret_cast<uintptr_t>(b.ptr),
                                                 reinterpret_cast<uintptr_t>(d.ptr)};
        const auto tensorBytes = conv_nchw::graphBytes(staging,
                                                       convPrepared.batchChunks().empty()
                                                           ? wholeBytes(convPrepared.bytes())
                                                           : convPrepared.wholeBytes());
        if(!conv::bufferRangesDoNotOverlap(addresses, tensorBytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                errorPrefix<E>() + " requires nonoverlapping input, filter, and output storage");
        }
        // The whole workspace (split-C partial sums, then the NHWC copies) against the
        // graph's tensors: launchConv sees only the copies, so it cannot tell that an
        // input transpose would write over an NCHW input it has not read yet.
        if(!conv_aot::workspaceOverlapsNoTensor(addresses,
                                                tensorBytes,
                                                reinterpret_cast<uintptr_t>(workspace),
                                                staging.workspaceBytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                errorPrefix<E>()
                    + " requires a workspace that overlaps no input, filter, or output tensor");
        }
        // The kernels address the NHWC copies of NCHW operands: the inputs are transposed
        // into them first and the output out of its copy last, all on the launch stream.
        const auto operands = conv_nchw::kernelOperands(staging, tensors, workspace);
        if(const auto& merged = convPrepared.prep())
        {
            conv_nchw::launchPrep(*merged, stream, tensors, workspace, nullptr, nullptr);
        }
        else
        {
            conv_nchw::launchInputTransposes(convPrepared.transposes(), stream, tensors, workspace);
        }
        if(auto* wfmt = convPrepared.wfmtKernelForStream(stream))
        {
            // rr: W (or its NHWC copy) formatted into the workspace's first bytes, then the
            // conv reading the formatted weights as its filter.
            if(workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    errorPrefix<E>() + " rr requires a workspace aligned to 16 bytes");
            }
            const auto& bytes = convPrepared.bytes();
            const auto& args = convPrepared.wfmtArgs();
            wfmt->launch(stream,
                         operands[1],
                         workspace,
                         bytes[1],
                         convPrepared.wfmtBytes(),
                         args[0],
                         args[1]);
            if(!convPrepared.batchChunks().empty())
            {
                // A batch-split rr: each chunk on its windows of X and Y.
                for(const auto& chunk : convPrepared.batchChunks())
                {
                    launchConvKernel(chunk.code.kernelForStream(stream),
                                     stream,
                                     {static_cast<char*>(operands[0]) + chunk.activationOffset,
                                      workspace,
                                      static_cast<char*>(operands[2]) + chunk.outputOffset},
                                     chunk.bytes,
                                     chunk.kernargs);
                }
            }
            else
            {
                launchConvKernel(convPrepared.kernelForStream(stream),
                                 stream,
                                 {operands[0], workspace, operands[2]},
                                 {bytes[0], convPrepared.wfmtBytes(), bytes[2]},
                                 convPrepared.kernargs());
            }
        }
        else
        {
            const auto& tail = convPrepared.tail();
            launchConv(convPrepared, stream, operands, workspace, tail.has_value());
            if(tail)
            {
                // The fold and cast of the partial sums, stored straight into the NCHW Y.
                conv_nchw::launchTail(*tail, stream, workspace, tensors);
                return;
            }
        }
        conv_nchw::launchOutputTransposes(convPrepared.transposes(), stream, tensors, workspace);
    }

private:
    static std::array<int64_t, 3> wholeBytes(const std::array<int32_t, 3>& bytes)
    {
        return {bytes[0], bytes[1], bytes[2]};
    }

    static void requireHip(hipError_t status, const char* what)
    {
        conv_aot::checkHip(status, errorPrefix<E>() + " native NCHW", what);
    }

    /// A native-NCHW kernel on the graph's NCHW tensors (@p tensors: X, W, Y), all on
    /// @p stream: the filter staged into the workspace (the KRSC transpose, then for a
    /// c_mask binary a zero-filled copy padded along C), the conv pass (into the split-C
    /// partial sums when it has a fold) and the fold into Y.
    static void launchNative(const PreparedConvFwd& prepared,
                             hipStream_t stream,
                             const std::array<void*, 3>& tensors,
                             void* workspace)
    {
        const auto& plan = *prepared.nativePlan();
        const auto& staging = prepared.nativeStaging();
        const auto workspaceBytes = prepared.staging().workspaceBytes;
        const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
        if(!conv::bufferRangesDoNotOverlap({reinterpret_cast<uintptr_t>(tensors[0]),
                                            reinterpret_cast<uintptr_t>(tensors[1]),
                                            reinterpret_cast<uintptr_t>(tensors[2])},
                                           plan.graphBytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                errorPrefix<E>() + " requires nonoverlapping input, filter, and output storage");
        }
        if(workspaceBytes > 0
           && (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                errorPrefix<E>() + " native NCHW requires a workspace aligned to 16 bytes");
        }
        // The filter staging and the split-C partial sums write the workspace before the
        // conv reads X and W, so a workspace over any graph tensor is refused.
        if(!conv_aot::workspaceOverlapsNoTensor({reinterpret_cast<uintptr_t>(tensors[0]),
                                                 reinterpret_cast<uintptr_t>(tensors[1]),
                                                 reinterpret_cast<uintptr_t>(tensors[2])},
                                                plan.graphBytes,
                                                reinterpret_cast<uintptr_t>(workspace),
                                                workspaceBytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                errorPrefix<E>()
                    + " requires a workspace that overlaps no input, filter, or output tensor");
        }
        auto* bytes = static_cast<char*>(workspace);
        void* filter = staging.staged ? bytes + staging.kernelOffset : tensors[1];
        conv_nchw::launchInputTransposes(prepared.transposes(), stream, tensors, workspace);
        // X and Y, or their planes as packed images (a folded 3-D graph).
        const auto images = conv_nchw::planeOperands(prepared.staging(), tensors, workspace);
        void* convInput = images[0];
        if(auto* subsample = prepared.subsampleKernelForStream(stream))
        {
            // pw: Xs = X[:, :, ::2, ::2] at the start of the workspace. Z is the kernel's
            // zero-fill slot (noalias): with z8 == 0 it is never addressed, so it is
            // passed as Xs (a valid pointer) rather than null.
            convInput = workspace;
            const auto& a = plan.subsample->args;
            subsample->launch(stream,
                              images[0],
                              convInput,
                              convInput,
                              a[0],
                              a[1],
                              a[2],
                              a[3],
                              a[4],
                              a[5],
                              a[6],
                              a[7],
                              a[8],
                              a[9]);
        }
        if(staging.pad)
        {
            // [K * KH * KW] rows of C/G channels into rows of the padded width; the pad
            // stays zero.
            const void* source = staging.transpose ? bytes + staging.transposeOffset : tensors[1];
            const auto rowBytes = static_cast<size_t>(native::ELEMENT_BYTES * staging.rows);
            const auto paddedRowBytes = static_cast<size_t>(
                native::ELEMENT_BYTES
                * ((staging.rows + plan.weightCAlign - 1) / plan.weightCAlign * plan.weightCAlign));
            requireHip(hipMemsetAsync(filter, 0, static_cast<size_t>(plan.weightBytes), stream),
                       "filter zero fill");
            requireHip(hipMemcpy2DAsync(filter,
                                        paddedRowBytes,
                                        source,
                                        rowBytes,
                                        rowBytes,
                                        static_cast<size_t>(staging.batch * staging.cols),
                                        hipMemcpyDeviceToDevice,
                                        stream),
                       "padded filter copy");
        }
        const auto& convBytes = plan.convBytes;
        void* convOut = plan.reduce ? static_cast<void*>(bytes) : images[2];
        launchConvKernel(prepared.kernelForStream(stream),
                         stream,
                         {convInput, filter, convOut},
                         {i32(convBytes[0]), i32(convBytes[1]), i32(convBytes[2])},
                         plan.convArgs);
        if(auto* reduce = prepared.reduceKernelForStream(stream))
        {
            const auto& reduceBytes = plan.reduceBytes;
            launchConvKernel(*reduce,
                             stream,
                             {bytes, filter, images[2]},
                             {i32(reduceBytes[0]), i32(reduceBytes[1]), i32(reduceBytes[2])},
                             plan.reduceArgs);
        }
        conv_nchw::launchOutputTransposes(prepared.transposes(), stream, tensors, workspace);
    }

    /// The convolution's own launches on @p operands, the tensors in NHWC (the graph's or
    /// their copies): every chunk of a batch-split kernel, or the kernel, or a split-C
    /// kernel's conv pass and fold through the partial sums at the start of @p workspace.
    static void launchConv(const PreparedConvFwd& convPrepared,
                           hipStream_t stream,
                           const std::array<void*, 3>& operands,
                           void* workspace,
                           bool skipFold = false)
    {
        if(!convPrepared.batchChunks().empty())
        {
            launchBatchSplit(convPrepared, stream, operands);
            return;
        }
        const auto& bytes = convPrepared.bytes();
        auto* reduce = convPrepared.reduceKernelForStream(stream);
        if(const auto* split = convPrepared.splitK(); split != nullptr && reduce != nullptr)
        {
            launchSplitK(convPrepared, *split, *reduce, stream, operands, workspace, skipFold);
            return;
        }
        if(reduce == nullptr)
        {
            launchConvKernel(convPrepared.kernelForStream(stream),
                             stream,
                             operands,
                             bytes,
                             convPrepared.kernargs());
            return;
        }

        // Split-C: the conv pass writes the fp32 [split_c, N, Ho, Wo, K] partial sums
        // through D into the workspace, which nongroupedDirectLaunch kept below the
        // masked-access offset (so its byte count is an i32); the fold reads them through
        // A and writes the output through D. B is unused by the fold.
        const auto workspaceBytes = static_cast<int32_t>(convPrepared.workspaceBytes());
        const auto* a = operands[0];
        const auto* b = operands[1];
        auto* d = operands[2];
        if(workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0
           || !conv::bufferRangesDoNotOverlap(
               {reinterpret_cast<uintptr_t>(a),
                reinterpret_cast<uintptr_t>(b),
                reinterpret_cast<uintptr_t>(workspace)},
               std::array<int32_t, 3>{bytes[0], bytes[1], workspaceBytes})
           || !conv::bufferRangesDoNotOverlap(
               {reinterpret_cast<uintptr_t>(workspace),
                reinterpret_cast<uintptr_t>(b),
                reinterpret_cast<uintptr_t>(d)},
               std::array<int32_t, 3>{workspaceBytes, bytes[1], bytes[2]}))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                errorPrefix<E>()
                    + " split-C requires a 16-byte aligned workspace of the requested size "
                      "that overlaps no tensor");
        }
        launchConvKernel(convPrepared.kernelForStream(stream),
                         stream,
                         {operands[0], operands[1], workspace},
                         {bytes[0], bytes[1], workspaceBytes},
                         convPrepared.kernargs());
        if(skipFold)
        {
            return;
        }
        launchConvKernel(*reduce,
                         stream,
                         {workspace, operands[1], operands[2]},
                         {workspaceBytes, bytes[1], bytes[2]},
                         convPrepared.kernargs());
    }

    /// A label-carried split-K kernel on NHWC @p operands: Stage 1 writes the fp32 slabs
    /// at the start of @p workspace (D is passed but not written), Stage 2 folds them into
    /// the output, in that order on @p stream.
    static void launchSplitK(const PreparedConvFwd& convPrepared,
                             const SplitKLaunch& split,
                             compilation::IRunnableKernel& reduce,
                             hipStream_t stream,
                             const std::array<void*, 3>& operands,
                             void* workspace,
                             bool skipFold)
    {
        const auto& bytes = convPrepared.bytes();
        if(workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0
           || !conv::bufferRangesDoNotOverlap(
               {reinterpret_cast<uintptr_t>(operands[0]),
                reinterpret_cast<uintptr_t>(operands[1]),
                reinterpret_cast<uintptr_t>(workspace)},
               std::array<int32_t, 3>{bytes[0], bytes[1], split.wsBytes})
           || !conv::bufferRangesDoNotOverlap(
               {reinterpret_cast<uintptr_t>(workspace),
                reinterpret_cast<uintptr_t>(operands[1]),
                reinterpret_cast<uintptr_t>(operands[2])},
               std::array<int32_t, 3>{split.wsBytes, bytes[1], bytes[2]}))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                errorPrefix<E>()
                    + " split-K requires a 16-byte aligned workspace of the requested size "
                      "that overlaps no tensor");
        }
        const auto& values = std::get<conv::ImplicitGemmKernargs>(convPrepared.kernargs());
        auto& stage1 = convPrepared.kernelForStream(stream);
        std::apply(
            [&](const auto&... args) {
                stage1.launch(stream,
                              operands[0],
                              operands[1],
                              operands[2],
                              bytes[0],
                              bytes[1],
                              bytes[2],
                              args...,
                              workspace,
                              split.wsBytes,
                              split.ks,
                              split.ksCount);
            },
            values);
        if(skipFold)
        {
            return;
        }
        reduce.launch(
            stream, workspace, operands[2], split.elems, split.wsBytes, bytes[2], split.ksCount);
    }

    /// The prepared convolution of @p launch, on NHWC operands: a batch-split kernel's
    /// chunks, a single-launch kernel, or a split-C kernel's two launches.
    template <typename Load>
    static std::unique_ptr<PreparedConvFwd> prepareConv(const MatchedProblem& matched,
                                                        const ConvLaunch& launch,
                                                        const Load& load,
                                                        const KernelDefinition& kernel)
    {
        if(!launch.batchChunks.empty())
        {
            return prepareBatchSplit(matched, launch, load, kernel);
        }
        if(!launch.reduce)
        {
            return std::make_unique<PreparedConvFwd>(load(kernel, launch.geometry),
                                                     std::nullopt,
                                                     matched.binding,
                                                     matched.geometry.tensorBytes,
                                                     launch.kernargs,
                                                     0);
        }
        // The fold takes the forward direct-conv arguments of the conv pass (rocKE runs
        // both with one ConvArgs), so one kernarg block serves both launches.
        auto conv = load(launchKernelDefinition(kernel, SPLIT_C_CONV_LAUNCH), launch.geometry);
        auto reduce = load(launchKernelDefinition(kernel, SPLIT_C_REDUCE_LAUNCH), *launch.reduce);
        return std::make_unique<PreparedConvFwd>(std::move(conv),
                                                 std::move(reduce),
                                                 matched.binding,
                                                 matched.geometry.tensorBytes,
                                                 launch.kernargs,
                                                 launch.workspaceBytes);
    }

    /// A batch-split kernel: one code object per chunk, each with its own grid, over
    /// consecutive windows of the activation and output; the filter is whole in each.
    template <typename Load>
    static std::unique_ptr<PreparedConvFwd> prepareBatchSplit(const MatchedProblem& matched,
                                                              const ConvLaunch& launch,
                                                              const Load& load,
                                                              const KernelDefinition& kernel)
    {
        const auto& problem = matched.problem;
        const auto& geometry = matched.geometry;
        // Bytes of one image of the activation and of the output; matchedOf bounded both.
        const int64_t activationImage = 2 * problem.hi * problem.wi * problem.c;
        const int64_t outputImage = 2 * geometry.ho * geometry.wo * problem.k;
        std::vector<PreparedBatchChunk> chunks;
        chunks.reserve(launch.batchChunks.size());
        int64_t done = 0;
        for(const auto& chunk : launch.batchChunks)
        {
            chunks.push_back({load(kernel, chunk.geometry),
                              done * activationImage,
                              done * outputImage,
                              chunk.tensorBytes,
                              chunk.kernargs});
            done += chunk.images;
        }
        // The dispatch's own code is the first chunk's; only the chunks launch.
        auto prepared = std::make_unique<PreparedConvFwd>(load(kernel, launch.geometry),
                                                          std::nullopt,
                                                          matched.binding,
                                                          launch.batchChunks.front().tensorBytes,
                                                          launch.kernargs,
                                                          0);
        prepared->setBatchChunks(
            std::move(chunks),
            {done * activationImage, int64_t{geometry.tensorBytes[1]}, done * outputImage});
        return prepared;
    }

    /// Each chunk of a batch-split kernel in order on one stream (launch() checked the
    /// whole tensors do not overlap): each chunk sees only its own windows.
    static void launchBatchSplit(const PreparedConvFwd& prepared,
                                 hipStream_t stream,
                                 const std::array<void*, 3>& pointers)
    {
        for(const auto& chunk : prepared.batchChunks())
        {
            launchConvKernel(chunk.code.kernelForStream(stream),
                             stream,
                             {static_cast<char*>(pointers[0]) + chunk.activationOffset,
                              pointers[1],
                              static_cast<char*>(pointers[2]) + chunk.outputOffset},
                             chunk.bytes,
                             chunk.kernargs);
        }
    }

    const compilation::KpackKernelLoader& _loader;
    KernelFits _fits;
    std::set<std::string> _launchNames;
};

template <const Engine& E>
const compilation::KpackKernelLoader& aotKpackLoader()
{
    // The registries retain non-owning pointers; the loader and the handlers below live
    // for the process, including across provider handle destruction and recreation.
    static const compilation::KpackKernelLoader s_loader(E.moduleCache());
    return s_loader;
}

template <const Engine& E>
const ConvFwdDispatchHandler<E>& aotDispatchHandler()
{
    static const ConvFwdDispatchHandler<E> s_handler(aotKpackLoader<E>(), &aotKernelFits<E>);
    return s_handler;
}

/// The handler of the split-C packs: the same admission, two launches per kernel.
template <const Engine& E>
const ConvFwdDispatchHandler<E>& aotSplitCDispatchHandler()
{
    static const ConvFwdDispatchHandler<E> s_handler(
        aotKpackLoader<E>(), &aotKernelFits<E>, {SPLIT_C_CONV_LAUNCH, SPLIT_C_REDUCE_LAUNCH});
    return s_handler;
}

/// The handler of the native pw: packs: subsample, then the conv.
template <const Engine& E>
const ConvFwdDispatchHandler<E>& aotNativePwDispatchHandler()
{
    static const ConvFwdDispatchHandler<E> s_handler(
        aotKpackLoader<E>(),
        &aotKernelFits<E>,
        std::set<std::string>{NATIVE_PW_SUBSAMPLE_LAUNCH, NATIVE_PW_CONV_LAUNCH});
    return s_handler;
}

/// The handler of the rr label packs: the weight format, then the conv.
template <const Engine& E>
const ConvFwdDispatchHandler<E>& aotLabelRrDispatchHandler()
{
    static const ConvFwdDispatchHandler<E> s_handler(
        aotKpackLoader<E>(),
        &aotKernelFits<E>,
        std::set<std::string>{LABEL_RR_WFMT_LAUNCH, LABEL_RR_CONV_LAUNCH});
    return s_handler;
}

template <const Engine& E>
void registerSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(E.graphMatcherSymbol), &graphMatches<E>);
    scope.add(std::string(E.kernelMatcherSymbol), &aotKernelMatches<E>);
    scope.add(std::string(E.kernelMatcherSymbol), &aotCandidateFilter<E>);
    scope.add(std::string(E.kernelMatcherSymbol), &aotPrepare<E>);
    scope.add(std::string(E.scoreSymbol), &aotScore<E>);
    scope.add(std::string(E.dispatchSymbol), &aotDispatchHandler<E>());
    if(!E.splitCDispatchSymbol.empty())
    {
        scope.add(std::string(E.splitCDispatchSymbol), &aotSplitCDispatchHandler<E>());
    }
    if(!E.labelRrDispatchSymbol.empty())
    {
        scope.add(std::string(E.labelRrDispatchSymbol), &aotLabelRrDispatchHandler<E>());
    }
    if(!E.nativePwDispatchSymbol.empty())
    {
        scope.add(std::string(E.nativePwDispatchSymbol), &aotNativePwDispatchHandler<E>());
    }
}

} // namespace

compilation::KpackModuleCache& gfx950ConvFwdAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

compilation::KpackModuleCache& gfx942ConvFwdAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

compilation::KpackModuleCache& gfx1250ConvFwdAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void registerGfx950ConvFwdAotSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<GFX950_ENGINE>(scope);
    conv3d_dense::registerFwdSymbols(scope);
    conv3d_ig::registerFwdSymbols(scope);
    conv_dw3d::registerFwdSymbols(scope);
    conv_ig3d::registerFwdSymbols(scope);
    conv3d_grouped::registerSymbols(scope, conv_aot::Direction::FWD);
}

void resetGfx950ConvFwdAotModuleCache()
{
    gfx950ConvFwdAotKpackModuleCache().clear();
}

void registerGfx942ConvFwdAotSymbols(SymbolScope<Handle>& scope)
{
    conv3d_few_channels::registerFwdSymbols(scope);
    registerSymbols<GFX942_ENGINE>(scope);
    conv_ig3d::registerGfx942FwdSymbols(scope);
    conv_dw3d::registerGfx942FwdSymbols(scope);
    conv3d_grouped::registerGfx942Symbols(scope, conv_aot::Direction::FWD);
    conv3d_wan::registerFwdSymbols(scope);
}

void resetGfx942ConvFwdAotModuleCache()
{
    gfx942ConvFwdAotKpackModuleCache().clear();
}

void registerGfx1250ConvFwdAotSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<GFX1250_ENGINE>(scope);
}

void resetGfx1250ConvFwdAotModuleCache()
{
    gfx1250ConvFwdAotKpackModuleCache().clear();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
