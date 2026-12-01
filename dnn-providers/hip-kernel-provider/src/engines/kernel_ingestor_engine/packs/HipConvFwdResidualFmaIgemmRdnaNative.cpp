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
#include "engines/kernel_ingestor_engine/packs/ConvRdnaFmaIgemm.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvRdnaFusedEpilogue.hpp"
#include "engines/kernel_ingestor_engine/packs/HipConvFwdResidualFmaIgemmRdnaLaunchValues.hpp"

/**
 * @file HipConvFwdResidualFmaIgemmRdnaNative.cpp
 * @brief The native half of `hipkernel:hip_conv_fwd_residual_fma_igemm_rdna`
 *        (descriptors/hip/conv_residual_rdna/): matching, scoring, dispatch, and the function
 *        that registers them.
 *
 * The engine serves, on the gfx11 and gfx12 RDNA targets, the convolution graphs that end in a
 * residual ADD (a tensor of the output's dims, strides and dtype), the tail of a ResNet block:
 * conv -> [ADD(bias) ->] ADD(residual) [-> activation] and conv -> [ADD(bias) ->] activation ->
 * ADD(residual), every intermediate virtual. It runs the FMA implicit-GEMM kernel of
 * `hip_conv_fwd_fma_igemm_rdna` (ConvRdnaFmaIgemm.hpp) built with its bias, activation and
 * residual epilogues, so no intermediate is stored: the bias, the activation and the residual
 * are applied in fp32 and the result rounded once. The convolution itself is served under the
 * same rules as the unfused engine.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

using conv_rdna::ConvProblem;
namespace fma_igemm = conv_rdna::fma_igemm;
using conv_rdna::Activation;

// The contract with hip_conv_fwd_residual_fma_igemm_rdna.*.json.
constexpr std::string_view GRAPH_MATCHER_SYMBOL
    = "hipkernel.hip_conv_fwd_residual_fma_igemm_rdna.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL
    = "hipkernel.hip_conv_fwd_residual_fma_igemm_rdna.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.hip_conv_fwd_residual_fma_igemm_rdna.score";
constexpr std::string_view DISPATCH_SYMBOL
    = "hipkernel.hip_conv_fwd_residual_fma_igemm_rdna.dispatch";

// The names of the saved launch values (HipConvFwdResidualFmaIgemmRdnaLaunchValues.hpp).
constexpr std::string_view DISPATCH_SYMBOL_V1
    = HIP_CONV_FWD_RESIDUAL_FMA_IGEMM_RDNA_DISPATCH_SYMBOL_V1;
constexpr std::string_view X_UID_VALUE = "x.uid";
constexpr std::string_view W_UID_VALUE = "w.uid";
constexpr std::string_view Y_UID_VALUE = "y.uid";

constexpr std::string_view TOKEN_PREFIX = "conv_fwd_residual";
constexpr std::string_view X_TOKEN = "conv_fwd_residual.x.uid";
constexpr std::string_view W_TOKEN = "conv_fwd_residual.w.uid";
constexpr std::string_view B_TOKEN = "conv_fwd_residual.b.uid";
constexpr std::string_view R_TOKEN = "conv_fwd_residual.r.uid";
constexpr std::string_view Y_TOKEN = "conv_fwd_residual.y.uid";

using ResidualBinding = HipConvFwdResidualFmaIgemmRdnaBinding;
using LaunchInputs = HipConvFwdResidualFmaIgemmRdnaLaunchInputs;

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// conv -> [ADD(bias) ->] ADD(residual) [-> activation] or conv -> [ADD(bias) ->] activation ->
/// ADD(residual) (ConvRdnaFusedEpilogue.hpp); graphMatches and kernelMatches add the rules under
/// which the FMA implicit-GEMM kernel serves the convolution.
std::optional<conv_rdna::ConvResidualMatch> matchConvResidual(const MatchContext& context)
{
    return conv_rdna::matchConvResidual(context);
}

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchConvResidual(context);
    if(!matched || !fma_igemm::serves(matched->epilogue.problem))
    {
        return std::nullopt;
    }

    const auto& epilogue = matched->epilogue;
    BoundTokens bound;
    conv_rdna::bindConvFeatures(bound,
                                TOKEN_PREFIX,
                                epilogue.problem,
                                epilogue.conv->x_tensor_uid(),
                                epilogue.conv->w_tensor_uid(),
                                epilogue.yUid,
                                *epilogue.x,
                                *epilogue.w,
                                *epilogue.y);
    if(epilogue.bUid)
    {
        bound[std::string(B_TOKEN)] = *epilogue.bUid;
    }
    bound[std::string(R_TOKEN)] = matched->rUid;
    return bound;
}

/// The variant of the graph's problem (fma_igemm::isVariantOf); every kernel of this engine
/// carries the bias, activation and residual epilogues.
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& kernel)
{
    const auto matched = matchConvResidual(context);
    return matched && fma_igemm::isVariantOf(kernel, matched->epilogue.problem);
}

/// The kernel matcher leaves a single candidate to rank.
double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& /*kernel*/)
{
    return 1.0;
}

ResidualBinding residualBinding(const BoundTokens& bound)
{
    const auto read = [&bound](std::string_view token) {
        const auto value = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "hip_conv_fwd_residual_fma_igemm_rdna dispatch is missing bound token '"
                    + std::string(token) + "', or it does not hold a tensor uid");
        }
        return *value;
    };
    ResidualBinding binding;
    binding.x = read(X_TOKEN);
    binding.w = read(W_TOKEN);
    // No bias token for a graph without a bias.
    binding.b = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, B_TOKEN);
    binding.r = read(R_TOKEN);
    binding.y = read(Y_TOKEN);
    return binding;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

class PreparedHipConvFwdResidualFmaIgemmRdna : public IngestorPreparedDispatch
{
public:
    PreparedHipConvFwdResidualFmaIgemmRdna(IngestorKernelCode code, LaunchInputs launch)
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
    // Both grid dimensions were bounded by fma_igemm::serves or by readLaunchInputs.
    code.setBlockSize(fma_igemm::BLOCK_SIZE, 1, 1);
    code.setGridSize(static_cast<unsigned int>(fma_igemm::gridXBlocks(launch.problem)),
                     static_cast<unsigned int>(fma_igemm::gridY(launch.problem)),
                     1);
    return std::make_unique<PreparedHipConvFwdResidualFmaIgemmRdna>(std::move(code), launch);
}

/// @see hipConvFwdResidualFmaIgemmRdnaLaunchValues
MetadataValues launchValues(const ResidualBinding& binding,
                            const ConvProblem& problem,
                            const Activation& activation,
                            bool residualAfterActivation)
{
    MetadataValues values{{std::string(X_UID_VALUE), binding.x},
                          {std::string(W_UID_VALUE), binding.w},
                          {std::string(Y_UID_VALUE), binding.y}};
    conv_rdna::addEpilogueLaunchValues(values, binding.b, activation);
    conv_rdna::addResidualLaunchValues(values, binding.r, residualAfterActivation);
    fma_igemm::addProblemLaunchValues(values, problem);
    return values;
}

/// @see readHipConvFwdResidualFmaIgemmRdnaLaunchInputs
LaunchInputs readLaunchInputs(const SavedLaunchInputs& inputs)
{
    requireLaunchContract(inputs, DISPATCH_SYMBOL_V1);
    std::vector<std::string_view> names{X_UID_VALUE, W_UID_VALUE, Y_UID_VALUE};
    const auto epilogueNames = conv_rdna::epilogueLaunchValueNames();
    names.insert(names.end(), epilogueNames.begin(), epilogueNames.end());
    const auto residualNames = conv_rdna::residualLaunchValueNames();
    names.insert(names.end(), residualNames.begin(), residualNames.end());
    const auto problemNames = fma_igemm::problemLaunchValueNames();
    names.insert(names.end(), problemNames.begin(), problemNames.end());
    requireOnlyLaunchValues(inputs, names);

    LaunchInputs launch;
    launch.binding.x = requireLaunchInt(inputs, X_UID_VALUE);
    launch.binding.w = requireLaunchInt(inputs, W_UID_VALUE);
    launch.binding.y = requireLaunchInt(inputs, Y_UID_VALUE);
    launch.problem = fma_igemm::readProblemLaunchValues(inputs);
    const auto epilogue = conv_rdna::readEpilogueLaunchValues(inputs);
    launch.binding.b = epilogue.bUid;
    launch.activation = epilogue.activation;
    const auto residual = conv_rdna::readResidualLaunchValues(inputs);
    launch.binding.r = residual.rUid;
    launch.residualAfterActivation = residual.residualAfterActivation;
    return launch;
}

class HipConvFwdResidualFmaIgemmRdnaDispatchHandler
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    HipConvFwdResidualFmaIgemmRdnaDispatchHandler(
        const compilation::IKernelCompiler& kernelCompiler,
        const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
    }

    /// The weights and the residual are read in place and no intermediate is stored.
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
        launch.binding = residualBinding(bound);
        const auto matched = matchConvResidual(context);
        if(!matched || !fma_igemm::serves(matched->epilogue.problem))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "hip_conv_fwd_residual_fma_igemm_rdna prepare() got a graph its matcher does not "
                "admit");
        }
        launch.problem = matched->epilogue.problem;
        launch.activation = matched->epilogue.activation;
        launch.residualAfterActivation = matched->residualAfterActivation;

        // Same defines as the UKD's build, for a kernel compiled at run time.
        compilation::KernelCompileOptions options(matched->epilogue.x,
                                                  context.deviceProperties.gcnArchName);
        fma_igemm::addCompileOptions(options,
                                     launch.problem,
                                     /*hasBias=*/true,
                                     /*hasActivation=*/true,
                                     /*hasResidual=*/true);

        auto code = buildIngestorKernelCode(
            _kernelCompiler,
            _kpackLoader,
            context,
            kernel,
            options,
            fma_igemm::kernelSignature(
                /*hasBias=*/true, /*hasActivation=*/true, /*hasResidual=*/true));
        return makePrepared(std::move(code), launch);
    }

    std::unique_ptr<PreparedDispatch> restoreLaunch(const SavedLaunchInputs& inputs,
                                                    SavedKernelCode code,
                                                    int deviceOrdinal) const override
    {
        auto restored = restoreIngestorLaunch<LaunchInputs>(
            inputs,
            std::move(code),
            fma_igemm::kernelSignature(
                /*hasBias=*/true, /*hasActivation=*/true, /*hasResidual=*/true),
            &readLaunchInputs,
            deviceOrdinal);
        return makePrepared(std::move(restored.code), restored.launch);
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& conv = dynamic_cast<const PreparedHipConvFwdResidualFmaIgemmRdna&>(prepared);
        const auto& launch = conv.launch();
        return SavedLaunchInputs{
            std::string(DISPATCH_SYMBOL_V1),
            launchValues(
                launch.binding, launch.problem, launch.activation, launch.residualAfterActivation)};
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
        const auto& conv = dynamic_cast<const PreparedHipConvFwdResidualFmaIgemmRdna&>(prepared);
        const auto& launch = conv.launch();
        const auto& binding = launch.binding;

        const auto x
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.x, deviceBuffers, numDeviceBuffers);
        const auto w
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.w, deviceBuffers, numDeviceBuffers);
        const void* b = nullptr;
        if(binding.b)
        {
            b = hipdnn_plugin_sdk::findDeviceBuffer(*binding.b, deviceBuffers, numDeviceBuffers)
                    .ptr;
        }
        const auto r
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.r, deviceBuffers, numDeviceBuffers);
        const auto y
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.y, deviceBuffers, numDeviceBuffers);

        const fma_igemm::Residual residual{r.ptr, launch.residualAfterActivation};
        fma_igemm::launch(conv.kernelForStream(handle.getStream()),
                          handle.getStream(),
                          x.ptr,
                          w.ptr,
                          y.ptr,
                          b,
                          binding.b.has_value(),
                          launch.problem,
                          &launch.activation,
                          &residual);
    }

private:
    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

const HipConvFwdResidualFmaIgemmRdnaDispatchHandler& dispatchHandler()
{
    static const HipMlopsKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(
        hipConvFwdResidualFmaIgemmRdnaKpackModuleCache());
    static const HipConvFwdResidualFmaIgemmRdnaDispatchHandler s_dispatchHandler(s_kernelCompiler,
                                                                                 s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

MetadataValues
    hipConvFwdResidualFmaIgemmRdnaLaunchValues(const HipConvFwdResidualFmaIgemmRdnaBinding& binding,
                                               const conv_rdna::ConvProblem& problem,
                                               const conv_rdna::Activation& activation,
                                               bool residualAfterActivation)
{
    return launchValues(binding, problem, activation, residualAfterActivation);
}

HipConvFwdResidualFmaIgemmRdnaLaunchInputs
    readHipConvFwdResidualFmaIgemmRdnaLaunchInputs(const SavedLaunchInputs& inputs)
{
    return readLaunchInputs(inputs);
}

compilation::KpackModuleCache& hipConvFwdResidualFmaIgemmRdnaKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetHipConvFwdResidualFmaIgemmRdnaModuleCache()
{
    hipConvFwdResidualFmaIgemmRdnaKpackModuleCache().clear();
}

void registerHipConvFwdResidualFmaIgemmRdnaSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &score);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
    scope.add(std::string(DISPATCH_SYMBOL_V1), &dispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
