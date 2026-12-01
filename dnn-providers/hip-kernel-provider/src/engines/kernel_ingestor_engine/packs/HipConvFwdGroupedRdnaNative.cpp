// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/hip_mlops_engine/HipMlopsKernelCompiler.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvRdnaCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/HipConvFwdGroupedRdnaLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"

/**
 * @file HipConvFwdGroupedRdnaNative.cpp
 * @brief The native half of `hipkernel:hip_conv_fwd_grouped_rdna`
 *        (descriptors/hip/conv_fwd_grouped_rdna/): matching, scoring, dispatch, and the function
 *        that registers them.
 *
 * The engine serves a graph of exactly one conv-forward node on the gfx11 and gfx12 RDNA targets
 * whose groups are narrow: 2 to 15 input channels per group and fewer than 16 output channels per
 * group, a multiple of the input count. These are the convolutions
 * `hip_conv_fwd_fma_igemm_rdna` declines (fewer than 16 output channels per group) other than
 * depthwise ones (one input channel per group), a single group included (2 to 15 input
 * channels, such as an RGB stem with few outputs). 1-D, 2-D and 3-D, packed NC[D][H]W or N[D][H]WC,
 * FLOAT / HALF / BFLOAT16, any stride, dilation and padding, fp32 compute.
 *
 * kernels/ConvFwdGrouped.cpp is a direct kernel: each thread computes one output position x one
 * chunk of (input channels per group) output channels, with several groups' weights staged in
 * LDS. One variant per dtype, layout and input channels per group; each graph has one candidate.
 * No workspace.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

namespace
{

using conv_rdna::ConvProblem;
using conv_rdna::Layout;

// The contract with hip_conv_fwd_grouped_rdna.*.json.
constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.hip_conv_fwd_grouped_rdna.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL
    = "hipkernel.hip_conv_fwd_grouped_rdna.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.hip_conv_fwd_grouped_rdna.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.hip_conv_fwd_grouped_rdna.dispatch";

// The names of the saved launch values (HipConvFwdGroupedRdnaLaunchValues.hpp).
constexpr std::string_view DISPATCH_SYMBOL_V1 = HIP_CONV_FWD_GROUPED_RDNA_DISPATCH_SYMBOL_V1;
constexpr std::string_view X_UID_VALUE = "x.uid";
constexpr std::string_view W_UID_VALUE = "w.uid";
constexpr std::string_view Y_UID_VALUE = "y.uid";
constexpr std::string_view N_VALUE = "n";
constexpr std::string_view C_VALUE = "c";
constexpr std::string_view K_VALUE = "k";
constexpr std::string_view GROUPS_VALUE = "groups";
// Per spatial axis (depth, height, width); a 2-D plan saves depth 1, a 1-D one height 1 too.
constexpr std::array<std::string_view, 3> IN_VALUES{"in_d", "in_h", "in_w"};
constexpr std::array<std::string_view, 3> FILTER_VALUES{"filter_d", "filter_h", "filter_w"};
constexpr std::array<std::string_view, 3> OUT_VALUES{"out_d", "out_h", "out_w"};
constexpr std::array<std::string_view, 3> PAD_VALUES{"pad_d", "pad_h", "pad_w"};
constexpr std::array<std::string_view, 3> STRIDE_VALUES{"stride_d", "stride_h", "stride_w"};
constexpr std::array<std::string_view, 3> DILATION_VALUES{"dilation_d", "dilation_h", "dilation_w"};
constexpr std::string_view GROUPS_PER_BLOCK_VALUE = "groups_per_block";

constexpr std::string_view FAMILY_FIELD = "kernel_family";
constexpr std::string_view DTYPE_FIELD = "dtype";
constexpr std::string_view LAYOUT_FIELD = "layout";
constexpr std::string_view CHANNELS_PER_GROUP_FIELD = "channels_per_group";
constexpr std::string_view GROUPED_DIRECT_FAMILY = "grouped_direct";

// bindConvFeatures binds the operands under this prefix.
constexpr std::string_view TOKEN_PREFIX = "conv_fwd_grouped";
constexpr std::string_view X_TOKEN = "conv_fwd_grouped.x.uid";
constexpr std::string_view W_TOKEN = "conv_fwd_grouped.w.uid";
constexpr std::string_view Y_TOKEN = "conv_fwd_grouped.y.uid";

// Must match kernels/ConvFwdGrouped.cpp.
constexpr unsigned int BLOCK_SIZE = 256;
constexpr int64_t LDS_FLOATS = 4096;
// One input channel per group is the depthwise shape; 16 output channels per group and more
// belong to hip_conv_fwd_fma_igemm_rdna.
constexpr int64_t MIN_CHANNELS_PER_GROUP = 2;
constexpr int64_t MAX_CHANNELS_PER_GROUP = 15;
constexpr int64_t MAX_OUT_CHANNELS_PER_GROUP = 15;
// The channels-last fast paths cover this many input channels across a workgroup's groups.
constexpr int64_t CHANNELS_LAST_CHANNELS_PER_BLOCK = 32;
constexpr int64_t MAX_GRID_X_BLOCKS = 0x7fffffff / BLOCK_SIZE;
constexpr int64_t MAX_GRID_Y = 0xffff;
constexpr int64_t INT_LIMIT = std::numeric_limits<int>::max();

using ConvBinding = HipConvFwdGroupedRdnaBinding;
using LaunchInputs = HipConvFwdGroupedRdnaLaunchInputs;

// ---------------------------------------------------------------------------
// Problems served and the launch geometry
// ---------------------------------------------------------------------------

/// The product of @p factors (each at least 1), or @p cap + 1 once it would pass @p cap, so
/// values near INT_MAX (reachable through a saved plan) cannot wrap it.
int64_t cappedProduct(std::initializer_list<int64_t> factors, int64_t cap)
{
    int64_t product = 1;
    for(const int64_t factor : factors)
    {
        if(factor > cap / product)
        {
            return cap + 1;
        }
        product *= factor;
    }
    return product;
}

/// Output chunks per group: the kernel computes (input channels per group) output channels at a
/// time.
int64_t chunksOf(const ConvProblem& problem)
{
    return problem.outChannelsPerGroup() / problem.channelsPerGroup();
}

/// Virtual groups: (group, output chunk) pairs, the kernel's unit of work.
int64_t virtualGroups(const ConvProblem& problem)
{
    return int64_t{problem.groups} * chunksOf(problem);
}

/// LDS floats one virtual group's weights take, capped past LDS_FLOATS.
int64_t weightFloats(const ConvProblem& problem)
{
    const int64_t cg = problem.channelsPerGroup();
    return cappedProduct({cg, cg, problem.filter[0], problem.filter[1], problem.filter[2]},
                         LDS_FLOATS);
}

/// The count the variant's fast paths are built for (its CONV_GT).
int64_t preferredGroupsPerBlock(const ConvProblem& problem)
{
    if(problem.layout != Layout::CHANNELS_LAST)
    {
        return 1;
    }
    const int64_t gt = CHANNELS_LAST_CHANNELS_PER_BLOCK / problem.channelsPerGroup();
    return gt < 1 ? 1 : gt;
}

int64_t groupsPerBlockOf(const ConvProblem& problem)
{
    int64_t gt = preferredGroupsPerBlock(problem);
    while(gt > 1 && gt * weightFloats(problem) > LDS_FLOATS)
    {
        --gt;
    }
    return gt;
}

int64_t gridXBlocks(const ConvProblem& problem, int64_t groupsPerBlock)
{
    const int64_t positions
        = cappedProduct({problem.n, problem.out[0], problem.out[1], problem.out[2]}, INT_LIMIT);
    const int64_t positionsPerBlock = BLOCK_SIZE / groupsPerBlock;
    return (positions + positionsPerBlock - 1) / positionsPerBlock;
}

int64_t gridY(const ConvProblem& problem, int64_t groupsPerBlock)
{
    return (virtualGroups(problem) + groupsPerBlock - 1) / groupsPerBlock;
}

/// The kernel splits output positions in int and indexes each problem's weights with ints; the
/// grid must fit the launch limits and a workgroup's weights LDS.
bool launchFits(const ConvProblem& problem, int64_t groupsPerBlock)
{
    if(groupsPerBlock < 1 || groupsPerBlock > BLOCK_SIZE)
    {
        return false;
    }
    const int64_t positions
        = cappedProduct({problem.n, problem.out[0], problem.out[1], problem.out[2]}, INT_LIMIT);
    return positions <= INT_LIMIT && groupsPerBlock * weightFloats(problem) <= LDS_FLOATS
           && gridXBlocks(problem, groupsPerBlock) <= MAX_GRID_X_BLOCKS
           && gridY(problem, groupsPerBlock) <= MAX_GRID_Y;
}

/// 2 to 15 input channels per group and fewer than 16 output channels per group, a multiple of
/// the input count, within the launch limits.
bool serves(const ConvProblem& problem)
{
    const int64_t cg = problem.channelsPerGroup();
    const int64_t kg = problem.outChannelsPerGroup();
    if(cg < MIN_CHANNELS_PER_GROUP || cg > MAX_CHANNELS_PER_GROUP || kg > MAX_OUT_CHANNELS_PER_GROUP
       || kg % cg != 0)
    {
        return false;
    }
    return launchFits(problem, groupsPerBlockOf(problem));
}

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// The single conv-forward node and the problem it poses, or nullopt for any other graph.
struct MatchedConv
{
    const data_objects::ConvolutionFwdAttributes* attributes = nullptr;
    const data_objects::TensorAttributes* x = nullptr;
    const data_objects::TensorAttributes* w = nullptr;
    const data_objects::TensorAttributes* y = nullptr;
    ConvProblem problem;
};

std::optional<MatchedConv> matchConv(const MatchContext& context)
{
    if(context.graph.nodeCount() != 1)
    {
        return std::nullopt;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    // The kernel accumulates in fp32, so a graph that asks for another compute type (half,
    // int32, double) is declined rather than computed at a different precision.
    if(node.attributesType() != data_objects::NodeAttributes::ConvolutionFwdAttributes
       || node.computeDataType() != data_objects::DataType::FLOAT)
    {
        return std::nullopt;
    }

    MatchedConv matched;
    matched.attributes = &node.attributesAs<data_objects::ConvolutionFwdAttributes>();
    matched.x = conv_rdna::findTensor(context, matched.attributes->x_tensor_uid());
    matched.w = conv_rdna::findTensor(context, matched.attributes->w_tensor_uid());
    matched.y = conv_rdna::findTensor(context, matched.attributes->y_tensor_uid());
    if(matched.x == nullptr || matched.w == nullptr || matched.y == nullptr)
    {
        return std::nullopt;
    }

    const conv_rdna::ConvAttributes attributes{matched.attributes->conv_mode(),
                                               matched.attributes->stride(),
                                               matched.attributes->dilation(),
                                               matched.attributes->pre_padding(),
                                               matched.attributes->post_padding()};
    const auto problem = conv_rdna::convProblem(*matched.x, *matched.w, *matched.y, attributes);
    if(!problem || !serves(*problem))
    {
        return std::nullopt;
    }
    matched.problem = *problem;
    return matched;
}

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchConv(context);
    if(!matched)
    {
        return std::nullopt;
    }
    BoundTokens bound;
    conv_rdna::bindConvFeatures(bound,
                                TOKEN_PREFIX,
                                matched->problem,
                                matched->attributes->x_tensor_uid(),
                                matched->attributes->w_tensor_uid(),
                                matched->attributes->y_tensor_uid(),
                                *matched->x,
                                *matched->w,
                                *matched->y);
    return bound;
}

/// The kernel of the graph's dtype and layout built for its input channels per group. Any other
/// would return wrong numbers: the kernel holds that many channels per group in registers.
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& kernel)
{
    const auto matched = matchConv(context);
    if(!matched)
    {
        return false;
    }
    const auto& problem = matched->problem;
    return kernel.getStringMetadata(std::string(FAMILY_FIELD)) == GROUPED_DIRECT_FAMILY
           && kernel.getStringMetadata(std::string(DTYPE_FIELD))
                  == data_objects::EnumNameDataType(problem.dtype)
           && kernel.getStringMetadata(std::string(LAYOUT_FIELD))
                  == conv_rdna::layoutName(problem.layout)
           && kernel.getIntMetadata(std::string(CHANNELS_PER_GROUP_FIELD))
                  == problem.channelsPerGroup();
}

/// The kernel matcher leaves a single candidate to rank.
double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& /*kernel*/)
{
    return 1.0;
}

ConvBinding convBinding(const BoundTokens& bound)
{
    const auto read = [&bound](std::string_view token) {
        const auto value = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "hip_conv_fwd_grouped_rdna dispatch is missing bound token '" + std::string(token)
                    + "', or it does not hold a tensor uid");
        }
        return *value;
    };
    return {read(X_TOKEN), read(W_TOKEN), read(Y_TOKEN)};
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

class PreparedHipConvFwdGroupedRdna : public IngestorPreparedDispatch
{
public:
    PreparedHipConvFwdGroupedRdna(IngestorKernelCode code, LaunchInputs launch)
        : _code(std::move(code))
        , _launch(launch)
    {
    }

    const IngestorKernelCode& kernelCode() const override
    {
        return _code;
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    const LaunchInputs& launch() const
    {
        return _launch;
    }

private:
    IngestorKernelCode _code;
    LaunchInputs _launch;
};

/// The kernel's CONV_DTYPE for a dtype.
int dtypeCode(data_objects::DataType dtype)
{
    if(dtype == data_objects::DataType::FLOAT)
    {
        return 0;
    }
    return dtype == data_objects::DataType::HALF ? 1 : 2;
}

/// Mirrors the argument list of ConvFwdGrouped and the launch() below one for one.
const std::vector<KernelArgument>& kernelSignature()
{
    static const KernelArgument s_buffer{
        "global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
    static const KernelArgument s_scalar{"by_value", static_cast<uint32_t>(sizeof(int)), 0, ""};
    static const std::vector<KernelArgument> s_signature = [] {
        std::vector<KernelArgument> signature{s_buffer, s_buffer, s_buffer};
        // N, C, Di, Hi, Wi, K, Z, Y, X, Do, Ho, Wo, sd, sh, sw, pd, ph, pw, dd, dh, dw,
        // virtual groups, chunks, groups per block.
        signature.insert(signature.end(), 24, s_scalar);
        return signature;
    }();
    return s_signature;
}

/// Applies the launch geometry to @p code and builds the prepared dispatch. A plan built from
/// a graph and a plan restored from a saved payload both come through here.
std::unique_ptr<PreparedDispatch> makePrepared(IngestorKernelCode code, const LaunchInputs& launch)
{
    // The grid was bounded by serves or by readLaunchInputs.
    code.setBlockSize(BLOCK_SIZE, 1, 1);
    code.setGridSize(static_cast<unsigned int>(gridXBlocks(launch.problem, launch.groupsPerBlock)),
                     static_cast<unsigned int>(gridY(launch.problem, launch.groupsPerBlock)),
                     1);
    return std::make_unique<PreparedHipConvFwdGroupedRdna>(std::move(code), launch);
}

/// @see hipConvFwdGroupedRdnaLaunchValues
MetadataValues
    launchValues(const ConvBinding& binding, const ConvProblem& problem, int groupsPerBlock)
{
    MetadataValues values{{std::string(X_UID_VALUE), binding.x},
                          {std::string(W_UID_VALUE), binding.w},
                          {std::string(Y_UID_VALUE), binding.y},
                          {std::string(N_VALUE), int64_t{problem.n}},
                          {std::string(C_VALUE), int64_t{problem.c}},
                          {std::string(K_VALUE), int64_t{problem.k}},
                          {std::string(GROUPS_VALUE), int64_t{problem.groups}},
                          {std::string(GROUPS_PER_BLOCK_VALUE), int64_t{groupsPerBlock}}};
    for(size_t axis = 0; axis < 3; ++axis)
    {
        values[std::string(IN_VALUES[axis])] = int64_t{problem.in[axis]};
        values[std::string(FILTER_VALUES[axis])] = int64_t{problem.filter[axis]};
        values[std::string(OUT_VALUES[axis])] = int64_t{problem.out[axis]};
        values[std::string(PAD_VALUES[axis])] = int64_t{problem.pad[axis]};
        values[std::string(STRIDE_VALUES[axis])] = int64_t{problem.stride[axis]};
        values[std::string(DILATION_VALUES[axis])] = int64_t{problem.dilation[axis]};
    }
    return values;
}

/// @see readHipConvFwdGroupedRdnaLaunchInputs
LaunchInputs readLaunchInputs(const SavedLaunchInputs& inputs)
{
    requireLaunchContract(inputs, DISPATCH_SYMBOL_V1);
    std::vector<std::string_view> names{X_UID_VALUE,
                                        W_UID_VALUE,
                                        Y_UID_VALUE,
                                        N_VALUE,
                                        C_VALUE,
                                        K_VALUE,
                                        GROUPS_VALUE,
                                        GROUPS_PER_BLOCK_VALUE};
    for(const auto* axisNames :
        {&IN_VALUES, &FILTER_VALUES, &OUT_VALUES, &PAD_VALUES, &STRIDE_VALUES, &DILATION_VALUES})
    {
        names.insert(names.end(), axisNames->begin(), axisNames->end());
    }
    requireOnlyLaunchValues(inputs, names);

    const auto positive = [&inputs](std::string_view name) {
        return static_cast<int>(requireLaunchInt(inputs, name, 1, INT_LIMIT));
    };

    LaunchInputs launch;
    launch.binding.x = requireLaunchInt(inputs, X_UID_VALUE);
    launch.binding.w = requireLaunchInt(inputs, W_UID_VALUE);
    launch.binding.y = requireLaunchInt(inputs, Y_UID_VALUE);
    auto& problem = launch.problem;
    problem.n = positive(N_VALUE);
    problem.c = positive(C_VALUE);
    problem.k = positive(K_VALUE);
    problem.groups = positive(GROUPS_VALUE);
    for(size_t axis = 0; axis < 3; ++axis)
    {
        problem.in[axis] = positive(IN_VALUES[axis]);
        problem.filter[axis] = positive(FILTER_VALUES[axis]);
        problem.out[axis] = positive(OUT_VALUES[axis]);
        problem.pad[axis]
            = static_cast<int>(requireLaunchInt(inputs, PAD_VALUES[axis], 0, INT_LIMIT));
        problem.stride[axis] = positive(STRIDE_VALUES[axis]);
        problem.dilation[axis] = positive(DILATION_VALUES[axis]);
    }
    problem.spatialRank = problem.in[0] == 1 && problem.filter[0] == 1 ? 2 : 3;
    launch.groupsPerBlock
        = static_cast<int>(requireLaunchInt(inputs, GROUPS_PER_BLOCK_VALUE, 1, BLOCK_SIZE));

    const int64_t cg = problem.c % problem.groups == 0 ? problem.channelsPerGroup() : 0;
    const int64_t kg = problem.k % problem.groups == 0 ? problem.outChannelsPerGroup() : 0;
    if(cg < MIN_CHANNELS_PER_GROUP || cg > MAX_CHANNELS_PER_GROUP || kg < 1
       || kg > MAX_OUT_CHANNELS_PER_GROUP || kg % cg != 0
       || !launchFits(problem, launch.groupsPerBlock))
    {
        serialization::refuseIngestorPlan(
            serialization::IngestorPlanRefusal::INCOMPATIBLE,
            "launch values of dispatch '" + inputs.dispatchSymbol
                + "' give channels per group the engine does not serve, or a grid or a "
                  "workgroup's weights beyond the launch limits");
    }
    return launch;
}

class HipConvFwdGroupedRdnaDispatchHandler
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    HipConvFwdGroupedRdnaDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                         const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
    }

    /// Inputs and weights are read in place in either layout.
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
        LaunchInputs launch;
        launch.binding = convBinding(bound);
        const auto matched = matchConv(context);
        if(!matched)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "hip_conv_fwd_grouped_rdna prepare() got a graph its matcher does not admit");
        }
        launch.problem = matched->problem;
        launch.groupsPerBlock = static_cast<int>(groupsPerBlockOf(launch.problem));
        const auto& problem = launch.problem;

        // Same defines as the UKD's build, for a kernel compiled at run time.
        compilation::KernelCompileOptions options(matched->x, context.deviceProperties.gcnArchName);
        options.add("CONV_DTYPE", dtypeCode(problem.dtype));
        options.add("CONV_CHANNELS_LAST", problem.layout == Layout::CHANNELS_LAST ? 1 : 0);
        options.add("CONV_CG", problem.channelsPerGroup());
        options.add("CONV_GT", static_cast<int>(preferredGroupsPerBlock(problem)));

        auto code = buildIngestorKernelCode(
            _kernelCompiler, _kpackLoader, context, kernel, options, kernelSignature());
        return makePrepared(std::move(code), launch);
    }

    std::unique_ptr<PreparedDispatch> restoreLaunch(const SavedLaunchInputs& inputs,
                                                    SavedKernelCode code,
                                                    int deviceOrdinal) const override
    {
        auto restored = restoreIngestorLaunch<LaunchInputs>(
            inputs, std::move(code), kernelSignature(), &readLaunchInputs, deviceOrdinal);
        return makePrepared(std::move(restored.code), restored.launch);
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& conv = dynamic_cast<const PreparedHipConvFwdGroupedRdna&>(prepared);
        const auto& launch = conv.launch();
        return SavedLaunchInputs{
            std::string(DISPATCH_SYMBOL_V1),
            launchValues(launch.binding, launch.problem, launch.groupsPerBlock)};
    }

    bool supportsSaving() const override
    {
        return true;
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& conv = dynamic_cast<const PreparedHipConvFwdGroupedRdna&>(prepared);
        const auto& binding = conv.launch().binding;
        const auto& p = conv.launch().problem;

        const auto x
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.x, deviceBuffers, numDeviceBuffers);
        const auto w
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.w, deviceBuffers, numDeviceBuffers);
        const auto y
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.y, deviceBuffers, numDeviceBuffers);

        // A 2-D problem carries depth 1, depth stride and dilation 1 and depth padding 0.
        conv.kernelForStream(handle.getStream())
            .launch(handle.getStream(),
                    x.ptr,
                    w.ptr,
                    y.ptr,
                    p.n,
                    p.c,
                    p.in[0],
                    p.in[1],
                    p.in[2],
                    p.k,
                    p.filter[0],
                    p.filter[1],
                    p.filter[2],
                    p.out[0],
                    p.out[1],
                    p.out[2],
                    p.stride[0],
                    p.stride[1],
                    p.stride[2],
                    p.pad[0],
                    p.pad[1],
                    p.pad[2],
                    p.dilation[0],
                    p.dilation[1],
                    p.dilation[2],
                    static_cast<int>(virtualGroups(p)),
                    static_cast<int>(chunksOf(p)),
                    conv.launch().groupsPerBlock);
    }

private:
    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

const HipConvFwdGroupedRdnaDispatchHandler& dispatchHandler()
{
    static const HipMlopsKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(
        hipConvFwdGroupedRdnaKpackModuleCache());
    static const HipConvFwdGroupedRdnaDispatchHandler s_dispatchHandler(s_kernelCompiler,
                                                                        s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

int hipConvFwdGroupedRdnaGroupsPerBlock(const conv_rdna::ConvProblem& problem)
{
    return static_cast<int>(groupsPerBlockOf(problem));
}

MetadataValues hipConvFwdGroupedRdnaLaunchValues(const HipConvFwdGroupedRdnaBinding& binding,
                                                 const conv_rdna::ConvProblem& problem,
                                                 int groupsPerBlock)
{
    return launchValues(binding, problem, groupsPerBlock);
}

HipConvFwdGroupedRdnaLaunchInputs
    readHipConvFwdGroupedRdnaLaunchInputs(const SavedLaunchInputs& inputs)
{
    return readLaunchInputs(inputs);
}

compilation::KpackModuleCache& hipConvFwdGroupedRdnaKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetHipConvFwdGroupedRdnaModuleCache()
{
    hipConvFwdGroupedRdnaKpackModuleCache().clear();
}

void registerHipConvFwdGroupedRdnaSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &score);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
    scope.add(std::string(DISPATCH_SYMBOL_V1), &dispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
