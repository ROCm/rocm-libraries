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

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvFmaIgemm.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvFusedEpilogue.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvFwdBiasActFmaIgemmLaunchValues.hpp"

/**
 * @file Gfx1151ConvFwdBiasActFmaIgemmNative.cpp
 * @brief The native half of `hipkernel:Gfx1151ConvFwdBiasActFmaIgemm`
 *        (descriptors/rocKE/gfx1151_conv_fwd_bias_act_fma_igemm/): matching, scoring,
 *        dispatch, and the function that registers them.
 *
 * The engine serves, on gfx1100, gfx1151 and gfx1201, a conv-forward node whose virtual
 * output feeds a pointwise ADD with a per-output-channel bias, whose virtual output feeds a
 * forward activation; or, without the bias, a conv-forward node whose virtual output feeds the
 * activation directly. It runs the FMA implicit-GEMM kernel of
 * `gfx1151_conv_fwd_fma_igemm` (Gfx1151ConvFmaIgemm.hpp) built with its bias and activation
 * epilogues, so neither intermediate is stored: the bias is added and the activation applied
 * in fp32, and the result rounded once. The convolution itself is served under the same rules
 * as the unfused engine.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

using gfx1151_conv::ConvProblem;
namespace fma_igemm = gfx1151_conv::fma_igemm;
using gfx1151_conv::Activation;

// The contract with gfx1151_conv_fwd_bias_act_fma_igemm.*.json.
constexpr std::string_view GRAPH_MATCHER_SYMBOL
    = "hipkernel.gfx1151_conv_fwd_bias_act_fma_igemm.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL
    = "hipkernel.gfx1151_conv_fwd_bias_act_fma_igemm.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.gfx1151_conv_fwd_bias_act_fma_igemm.score";
constexpr std::string_view DISPATCH_SYMBOL
    = "hipkernel.gfx1151_conv_fwd_bias_act_fma_igemm.dispatch";

// The names of the saved launch values (Gfx1151ConvFwdBiasActFmaIgemmLaunchValues.hpp).
constexpr std::string_view DISPATCH_SYMBOL_V1
    = GFX1151_CONV_FWD_BIAS_ACT_FMA_IGEMM_DISPATCH_SYMBOL_V1;
constexpr std::string_view X_UID_VALUE = "x.uid";
constexpr std::string_view W_UID_VALUE = "w.uid";
constexpr std::string_view Y_UID_VALUE = "y.uid";

constexpr std::string_view TOKEN_PREFIX = "conv_fwd_bias_act";
constexpr std::string_view X_TOKEN = "conv_fwd_bias_act.x.uid";
constexpr std::string_view W_TOKEN = "conv_fwd_bias_act.w.uid";
constexpr std::string_view B_TOKEN = "conv_fwd_bias_act.b.uid";
constexpr std::string_view Y_TOKEN = "conv_fwd_bias_act.y.uid";

using BiasActBinding = Gfx1151ConvFwdBiasActFmaIgemmBinding;
using LaunchInputs = Gfx1151ConvFwdBiasActFmaIgemmLaunchInputs;

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// conv -> [ADD(bias) ->] activation (Gfx1151ConvFusedEpilogue.hpp); graphMatches and kernelMatches
/// add the rules under which the FMA implicit-GEMM kernel serves the convolution.
std::optional<gfx1151_conv::ConvEpilogueMatch> matchConvBiasAct(const MatchContext& context)
{
    return gfx1151_conv::matchConvBiasActivation(context);
}

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchConvBiasAct(context);
    if(!matched
       || !fma_igemm::serves(matched->problem, context.deviceProperties.multiProcessorCount))
    {
        return std::nullopt;
    }

    BoundTokens bound;
    gfx1151_conv::bindConvFeatures(bound,
                                   TOKEN_PREFIX,
                                   matched->problem,
                                   matched->conv->x_tensor_uid(),
                                   matched->conv->w_tensor_uid(),
                                   matched->yUid,
                                   *matched->x,
                                   *matched->w,
                                   *matched->y);
    if(matched->bUid)
    {
        bound[std::string(B_TOKEN)] = *matched->bUid;
    }
    return bound;
}

/// The variant of the graph's problem (fma_igemm::isVariantOf); every kernel of this engine
/// carries the bias and activation epilogues.
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& kernel)
{
    const auto matched = matchConvBiasAct(context);
    return matched
           && fma_igemm::isVariantOf(
               kernel, matched->problem, context.deviceProperties.multiProcessorCount);
}

/// The kernel matcher leaves a single candidate to rank.
double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& /*kernel*/)
{
    return 1.0;
}

BiasActBinding biasActBinding(const BoundTokens& bound)
{
    const auto read = [&bound](std::string_view token) {
        const auto value = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "gfx1151_conv_fwd_bias_act_fma_igemm dispatch is missing bound token '"
                    + std::string(token) + "', or it does not hold a tensor uid");
        }
        return *value;
    };
    BiasActBinding binding;
    binding.x = read(X_TOKEN);
    binding.w = read(W_TOKEN);
    // No bias token for a graph without a bias.
    binding.b = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, B_TOKEN);
    binding.y = read(Y_TOKEN);
    return binding;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

class PreparedGfx1151ConvFwdBiasActFmaIgemm : public IngestorPreparedDispatch
{
public:
    PreparedGfx1151ConvFwdBiasActFmaIgemm(IngestorKernelCode code,
                                          BiasActBinding binding,
                                          ConvProblem problem,
                                          int64_t tileN,
                                          Activation activation)
        : _code(std::move(code))
        , _binding(binding)
        , _problem(problem)
        , _tileN(tileN)
        , _activation(activation)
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

    const BiasActBinding& binding() const
    {
        return _binding;
    }

    const ConvProblem& problem() const
    {
        return _problem;
    }

    /// The channel tile of the kernel, which the grid is sized for.
    int64_t tileN() const
    {
        return _tileN;
    }

    const Activation& activation() const
    {
        return _activation;
    }

private:
    IngestorKernelCode _code;
    BiasActBinding _binding;
    ConvProblem _problem;
    int64_t _tileN;
    Activation _activation;
};

/// Applies the launch geometry to @p code and builds the prepared dispatch. A plan built from
/// a graph and a plan restored from a saved payload both come through here.
std::unique_ptr<PreparedDispatch> makePrepared(IngestorKernelCode code,
                                               const BiasActBinding& binding,
                                               const ConvProblem& problem,
                                               int64_t tileN,
                                               const Activation& activation)
{
    // Both grid dimensions were bounded by fma_igemm::serves or by readLaunchInputs.
    code.setBlockSize(fma_igemm::BLOCK_SIZE, 1, 1);
    code.setGridSize(static_cast<unsigned int>(fma_igemm::gridXBlocks(problem)),
                     static_cast<unsigned int>(fma_igemm::gridY(problem, tileN)),
                     1);
    return std::make_unique<PreparedGfx1151ConvFwdBiasActFmaIgemm>(
        std::move(code), binding, problem, tileN, activation);
}

/// @see gfx1151ConvFwdBiasActFmaIgemmLaunchValues
MetadataValues launchValues(const BiasActBinding& binding,
                            const ConvProblem& problem,
                            int64_t tileN,
                            const Activation& activation)
{
    MetadataValues values{{std::string(X_UID_VALUE), binding.x},
                          {std::string(W_UID_VALUE), binding.w},
                          {std::string(Y_UID_VALUE), binding.y}};
    gfx1151_conv::addEpilogueLaunchValues(values, binding.b, activation);
    fma_igemm::addProblemLaunchValues(values, problem, tileN);
    return values;
}

/// @see readGfx1151ConvFwdBiasActFmaIgemmLaunchInputs
LaunchInputs readLaunchInputs(const SavedLaunchInputs& inputs)
{
    requireLaunchContract(inputs, DISPATCH_SYMBOL_V1);
    std::vector<std::string_view> names{X_UID_VALUE, W_UID_VALUE, Y_UID_VALUE};
    const auto epilogueNames = gfx1151_conv::epilogueLaunchValueNames();
    names.insert(names.end(), epilogueNames.begin(), epilogueNames.end());
    const auto problemNames = fma_igemm::problemLaunchValueNames();
    names.insert(names.end(), problemNames.begin(), problemNames.end());
    requireOnlyLaunchValues(inputs, names);

    LaunchInputs launch;
    launch.binding.x = requireLaunchInt(inputs, X_UID_VALUE);
    launch.binding.w = requireLaunchInt(inputs, W_UID_VALUE);
    launch.binding.y = requireLaunchInt(inputs, Y_UID_VALUE);
    const auto saved = fma_igemm::readProblemLaunchValues(inputs);
    launch.problem = saved.problem;
    launch.tileN = saved.tileN;
    const auto epilogue = gfx1151_conv::readEpilogueLaunchValues(inputs);
    launch.binding.b = epilogue.bUid;
    launch.activation = epilogue.activation;
    return launch;
}

class Gfx1151ConvFwdBiasActFmaIgemmDispatchHandler
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    explicit Gfx1151ConvFwdBiasActFmaIgemmDispatchHandler(
        const compilation::KpackKernelLoader& kpackLoader)
        : _kpackLoader(kpackLoader)
    {
    }

    /// The weights are read in place and no intermediate is stored.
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
        const auto binding = biasActBinding(bound);
        const auto matched = matchConvBiasAct(context);
        const int64_t multiprocessors = context.deviceProperties.multiProcessorCount;
        if(!matched || !fma_igemm::serves(matched->problem, multiprocessors))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "gfx1151_conv_fwd_bias_act_fma_igemm prepare() got a graph its matcher does not "
                "admit");
        }
        const auto& problem = matched->problem;

        auto code = buildIngestorKernelCode(
            _kpackLoader,
            context,
            kernel,
            fma_igemm::kernelSignature(/*hasBias=*/true, /*hasActivation=*/true));
        return makePrepared(std::move(code),
                            binding,
                            problem,
                            fma_igemm::tileN(problem, multiprocessors),
                            matched->activation);
    }

    std::unique_ptr<PreparedDispatch> restoreLaunch(const SavedLaunchInputs& inputs,
                                                    SavedKernelCode code,
                                                    int deviceOrdinal) const override
    {
        auto restored = restoreIngestorLaunch<LaunchInputs>(
            inputs,
            std::move(code),
            fma_igemm::kernelSignature(/*hasBias=*/true, /*hasActivation=*/true),
            &readLaunchInputs,
            deviceOrdinal);
        return makePrepared(std::move(restored.code),
                            restored.launch.binding,
                            restored.launch.problem,
                            restored.launch.tileN,
                            restored.launch.activation);
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& conv = dynamic_cast<const PreparedGfx1151ConvFwdBiasActFmaIgemm&>(prepared);
        return SavedLaunchInputs{
            std::string(DISPATCH_SYMBOL_V1),
            launchValues(conv.binding(), conv.problem(), conv.tileN(), conv.activation())};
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
        const auto& conv = dynamic_cast<const PreparedGfx1151ConvFwdBiasActFmaIgemm&>(prepared);
        const auto& binding = conv.binding();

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
        const auto y
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.y, deviceBuffers, numDeviceBuffers);

        fma_igemm::launch(conv.kernelForStream(handle.getStream()),
                          handle.getStream(),
                          x.ptr,
                          w.ptr,
                          y.ptr,
                          b,
                          binding.b.has_value(),
                          conv.problem(),
                          &conv.activation());
    }

private:
    const compilation::KpackKernelLoader& _kpackLoader;
};

const Gfx1151ConvFwdBiasActFmaIgemmDispatchHandler& dispatchHandler()
{
    static const compilation::KpackKernelLoader s_kpackLoader(
        gfx1151ConvFwdBiasActFmaIgemmKpackModuleCache());
    static const Gfx1151ConvFwdBiasActFmaIgemmDispatchHandler s_dispatchHandler(s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

MetadataValues
    gfx1151ConvFwdBiasActFmaIgemmLaunchValues(const Gfx1151ConvFwdBiasActFmaIgemmBinding& binding,
                                              const gfx1151_conv::ConvProblem& problem,
                                              int64_t tileN,
                                              const gfx1151_conv::Activation& activation)
{
    return launchValues(binding, problem, tileN, activation);
}

Gfx1151ConvFwdBiasActFmaIgemmLaunchInputs
    readGfx1151ConvFwdBiasActFmaIgemmLaunchInputs(const SavedLaunchInputs& inputs)
{
    return readLaunchInputs(inputs);
}

compilation::KpackModuleCache& gfx1151ConvFwdBiasActFmaIgemmKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetGfx1151ConvFwdBiasActFmaIgemmModuleCache()
{
    gfx1151ConvFwdBiasActFmaIgemmKpackModuleCache().clear();
}

void registerGfx1151ConvFwdBiasActFmaIgemmSymbols(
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
