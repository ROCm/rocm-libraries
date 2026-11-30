// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_bwd_attributes_generated.h>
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
#include "engines/kernel_ingestor_engine/packs/ConvRdnaDgradFma1d.hpp"
#include "engines/kernel_ingestor_engine/packs/HipConvDgradFma1dRdnaLaunchValues.hpp"

/**
 * @file HipConvDgradFma1dRdnaNative.cpp
 * @brief The native half of `hipkernel:hip_conv_dgrad_fma_1d_rdna`
 *        (descriptors/hip/conv_dgrad_fma_1d_rdna/): matching, scoring, dispatch, and the
 *        function that registers them.
 *
 * The engine serves a graph of exactly one 1-D conv_dgrad node with groups == 1 or at least two
 * dx channels per group (not depthwise) on the gfx11 and gfx12 RDNA targets: rank 3, or rank 4
 * with a unit H axis,
 * packed channels-first or channels-last, FLOAT / HALF / BFLOAT16, any stride, dilation and
 * padding. That is the backward data of a 1-D convolution and the forward of a ConvTranspose1d.
 * The problem is read in the forward view: x is dx, y is dy. No variant needs a workspace.
 *
 * kernels/ConvDgradFma1d.cpp holds two kernels. The specialized one takes NCL with groups == 1
 * and dilation 1 and compiles the filter width, stride and tile in; the bundle carries it for
 * the specialized shapes at every channel tile. Everything else runs on the generic kernel. Each
 * graph has one candidate. Which problems they serve, the variant each takes, and how it is
 * compiled and launched are in ConvRdnaDgradFma1d.hpp.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

namespace
{

using conv_rdna::ConvProblem;
namespace dgrad_fma_1d = conv_rdna::dgrad_fma_1d;
using Geometry = HipConvDgradFma1dRdnaGeometry;
using Binding = HipConvDgradFma1dRdnaBinding;
using LaunchInputs = HipConvDgradFma1dRdnaLaunchInputs;

// The contract with hip_conv_dgrad_fma_1d_rdna.*.json.
constexpr std::string_view GRAPH_MATCHER_SYMBOL
    = "hipkernel.hip_conv_dgrad_fma_1d_rdna.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL
    = "hipkernel.hip_conv_dgrad_fma_1d_rdna.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.hip_conv_dgrad_fma_1d_rdna.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.hip_conv_dgrad_fma_1d_rdna.dispatch";

// The names of the saved launch values (HipConvDgradFma1dRdnaLaunchValues.hpp).
constexpr std::string_view DISPATCH_SYMBOL_V1 = HIP_CONV_DGRAD_FMA_1D_RDNA_DISPATCH_SYMBOL_V1;
constexpr std::string_view DY_UID_VALUE = "dy.uid";
constexpr std::string_view W_UID_VALUE = "w.uid";
constexpr std::string_view DX_UID_VALUE = "dx.uid";

// bindConvFeatures binds the forward view: x is dx, y is dy.
constexpr std::string_view TOKEN_PREFIX = "conv_dgrad_fma_1d";
constexpr std::string_view DX_TOKEN = "conv_dgrad_fma_1d.x.uid";
constexpr std::string_view W_TOKEN = "conv_dgrad_fma_1d.w.uid";
constexpr std::string_view DY_TOKEN = "conv_dgrad_fma_1d.y.uid";

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// The single conv_dgrad node and the problem it poses, or nullopt for any other graph.
struct MatchedConv
{
    const data_objects::ConvolutionBwdAttributes* attributes = nullptr;
    const data_objects::TensorAttributes* dy = nullptr;
    const data_objects::TensorAttributes* w = nullptr;
    const data_objects::TensorAttributes* dx = nullptr;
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
    if(node.attributesType() != data_objects::NodeAttributes::ConvolutionBwdAttributes
       || node.computeDataType() != data_objects::DataType::FLOAT)
    {
        return std::nullopt;
    }

    MatchedConv matched;
    matched.attributes = &node.attributesAs<data_objects::ConvolutionBwdAttributes>();
    matched.dy = conv_rdna::findTensor(context, matched.attributes->dy_tensor_uid());
    matched.w = conv_rdna::findTensor(context, matched.attributes->w_tensor_uid());
    matched.dx = conv_rdna::findTensor(context, matched.attributes->dx_tensor_uid());
    if(matched.dy == nullptr || matched.w == nullptr || matched.dx == nullptr)
    {
        return std::nullopt;
    }

    const conv_rdna::ConvAttributes attributes{matched.attributes->conv_mode(),
                                               matched.attributes->stride(),
                                               matched.attributes->dilation(),
                                               matched.attributes->pre_padding(),
                                               matched.attributes->post_padding()};
    // The forward view: dx is x, dy is y.
    const auto problem = conv_rdna::convProblem(*matched.dx, *matched.w, *matched.dy, attributes);
    if(!problem || !dgrad_fma_1d::serves(*problem))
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
                                matched->attributes->dx_tensor_uid(),
                                matched->attributes->w_tensor_uid(),
                                matched->attributes->dy_tensor_uid(),
                                *matched->dx,
                                *matched->w,
                                *matched->dy);
    return bound;
}

/// The variant of the graph's problem (dgrad_fma_1d::isVariantOf).
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& kernel)
{
    const auto matched = matchConv(context);
    return matched && dgrad_fma_1d::isVariantOf(kernel, matched->problem);
}

/// The kernel matcher leaves a single candidate to rank.
double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& /*kernel*/)
{
    return 1.0;
}

Binding bindingOf(const BoundTokens& bound)
{
    const auto read = [&bound](std::string_view token) {
        const auto value = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "hip_conv_dgrad_fma_1d_rdna dispatch is missing bound token '" + std::string(token)
                    + "', or it does not hold a tensor uid");
        }
        return *value;
    };
    return {read(DY_TOKEN), read(W_TOKEN), read(DX_TOKEN)};
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

class PreparedHipConvDgradFma1dRdna : public IngestorPreparedDispatch
{
public:
    PreparedHipConvDgradFma1dRdna(IngestorKernelCode code, LaunchInputs launch)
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

/// Applies the launch geometry to @p code and builds the prepared dispatch. A plan built from
/// a graph and a plan restored from a saved payload both come through here.
std::unique_ptr<PreparedDispatch> makePrepared(IngestorKernelCode code, const LaunchInputs& launch)
{
    // The grid was bounded by dgrad_fma_1d::geometryOf or by readLaunchInputs.
    const auto& problem = launch.problem;
    const auto& geometry = launch.geometry;
    code.setBlockSize(dgrad_fma_1d::BLOCK_SIZE, 1, 1);
    code.setGridSize(static_cast<unsigned int>(dgrad_fma_1d::gridXBlocks(problem, geometry)),
                     static_cast<unsigned int>(dgrad_fma_1d::gridYBlocks(problem, geometry)),
                     static_cast<unsigned int>(dgrad_fma_1d::gridZBlocks(problem, geometry)));
    return std::make_unique<PreparedHipConvDgradFma1dRdna>(std::move(code), launch);
}

/// @see hipConvDgradFma1dRdnaLaunchValues
MetadataValues
    launchValues(const Binding& binding, const ConvProblem& problem, const Geometry& geometry)
{
    MetadataValues values{{std::string(DY_UID_VALUE), binding.dy},
                          {std::string(W_UID_VALUE), binding.w},
                          {std::string(DX_UID_VALUE), binding.dx}};
    dgrad_fma_1d::addProblemLaunchValues(values, problem, geometry);
    return values;
}

/// @see readHipConvDgradFma1dRdnaLaunchInputs
LaunchInputs readLaunchInputs(const SavedLaunchInputs& inputs)
{
    requireLaunchContract(inputs, DISPATCH_SYMBOL_V1);
    std::vector<std::string_view> names{DY_UID_VALUE, W_UID_VALUE, DX_UID_VALUE};
    const auto problemNames = dgrad_fma_1d::problemLaunchValueNames();
    names.insert(names.end(), problemNames.begin(), problemNames.end());
    requireOnlyLaunchValues(inputs, names);

    LaunchInputs launch;
    launch.binding.dy = requireLaunchInt(inputs, DY_UID_VALUE);
    launch.binding.w = requireLaunchInt(inputs, W_UID_VALUE);
    launch.binding.dx = requireLaunchInt(inputs, DX_UID_VALUE);
    const auto saved = dgrad_fma_1d::readProblemLaunchValues(inputs);
    launch.problem = saved.problem;
    launch.geometry = saved.geometry;
    return launch;
}

class HipConvDgradFma1dRdnaDispatchHandler
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    HipConvDgradFma1dRdnaDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                         const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
    }

    /// The kernels read every operand in place, 16-bit weights included.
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
        launch.binding = bindingOf(bound);
        const auto matched = matchConv(context);
        if(!matched)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "hip_conv_dgrad_fma_1d_rdna prepare() got a graph its matcher does not admit");
        }
        launch.problem = matched->problem;
        launch.geometry = dgrad_fma_1d::geometryOf(launch.problem);

        // Same defines as the UKD's build, for a kernel compiled at run time.
        compilation::KernelCompileOptions options(matched->dx,
                                                  context.deviceProperties.gcnArchName);
        dgrad_fma_1d::addCompileOptions(
            options, launch.problem, launch.geometry, /*hasBias=*/false);

        auto code = buildIngestorKernelCode(_kernelCompiler,
                                            _kpackLoader,
                                            context,
                                            kernel,
                                            options,
                                            dgrad_fma_1d::kernelSignature(launch.geometry,
                                                                          /*hasBias=*/false));
        return makePrepared(std::move(code), launch);
    }

    std::unique_ptr<PreparedDispatch> restoreLaunch(const SavedLaunchInputs& inputs,
                                                    SavedKernelCode code,
                                                    int deviceOrdinal) const override
    {
        // The signature depends on the saved geometry, so read it before the restore checks
        // the saved code against it.
        const auto launch = readLaunchInputs(inputs);
        auto restored
            = restoreIngestorLaunch<LaunchInputs>(inputs,
                                                  std::move(code),
                                                  dgrad_fma_1d::kernelSignature(launch.geometry,
                                                                                /*hasBias=*/false),
                                                  &readLaunchInputs,
                                                  deviceOrdinal);
        return makePrepared(std::move(restored.code), restored.launch);
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& dgrad = dynamic_cast<const PreparedHipConvDgradFma1dRdna&>(prepared);
        const auto& launch = dgrad.launch();
        return SavedLaunchInputs{std::string(DISPATCH_SYMBOL_V1),
                                 launchValues(launch.binding, launch.problem, launch.geometry)};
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
        const auto& dgrad = dynamic_cast<const PreparedHipConvDgradFma1dRdna&>(prepared);
        const auto& binding = dgrad.launch().binding;

        const auto dy
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dy, deviceBuffers, numDeviceBuffers);
        const auto w
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.w, deviceBuffers, numDeviceBuffers);
        const auto dx
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dx, deviceBuffers, numDeviceBuffers);

        dgrad_fma_1d::launch(dgrad.kernelForStream(handle.getStream()),
                             handle.getStream(),
                             dy.ptr,
                             w.ptr,
                             dx.ptr,
                             /*bias=*/nullptr,
                             /*hasBias=*/false,
                             dgrad.launch().problem,
                             dgrad.launch().geometry);
    }

private:
    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

const HipConvDgradFma1dRdnaDispatchHandler& dispatchHandler()
{
    static const HipMlopsKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(
        hipConvDgradFma1dRdnaKpackModuleCache());
    static const HipConvDgradFma1dRdnaDispatchHandler s_dispatchHandler(s_kernelCompiler,
                                                                        s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

HipConvDgradFma1dRdnaGeometry hipConvDgradFma1dRdnaGeometry(const conv_rdna::ConvProblem& problem)
{
    return dgrad_fma_1d::geometryOf(problem);
}

MetadataValues hipConvDgradFma1dRdnaLaunchValues(const HipConvDgradFma1dRdnaBinding& binding,
                                                 const conv_rdna::ConvProblem& problem,
                                                 const HipConvDgradFma1dRdnaGeometry& geometry)
{
    return launchValues(binding, problem, geometry);
}

HipConvDgradFma1dRdnaLaunchInputs
    readHipConvDgradFma1dRdnaLaunchInputs(const SavedLaunchInputs& inputs)
{
    return readLaunchInputs(inputs);
}

compilation::KpackModuleCache& hipConvDgradFma1dRdnaKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetHipConvDgradFma1dRdnaModuleCache()
{
    hipConvDgradFma1dRdnaKpackModuleCache().clear();
}

void registerHipConvDgradFma1dRdnaSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &score);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
    scope.add(std::string(DISPATCH_SYMBOL_V1), &dispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
