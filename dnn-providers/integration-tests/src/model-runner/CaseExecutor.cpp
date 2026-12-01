// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/CaseExecutor.hpp"

#include <algorithm>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include <hip/hip_runtime.h>
#include <hipdnn_backend.h>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_test_sdk/utilities/RaggedLengthUids.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

#include "harness/BundleMetadata.hpp"
#include "harness/ReferenceCapabilityError.hpp"
#include "harness/ReferenceExecutorPool.hpp"
#include "harness/SharedHandle.hpp"
#include "harness/TestSettings.hpp"
#include "harness/TomlGuards.hpp"
#include "harness/ValidationSite.hpp"
#include "harness/bundle/FrontendGraphEngineRunner.hpp"
#include "harness/bundle/IntegrationTestBundle.hpp"
#include "harness/bundle/LiveRows.hpp"
#include "harness/bundle/LoadedEngineTable.hpp"
#include "harness/bundle/OutputComparison.hpp"
#include "harness/bundle/RaggedInputs.hpp"
#include "harness/bundle/RngDumpHandoff.hpp"
#include "harness/bundle/VariantPackBuilder.hpp"
#include "harness/input-init/FillInputs.hpp"
#include "harness/input-init/InputFillRecipes.hpp"
#include "harness/tolerance/ConvFwdDynamicTolerance.hpp"
#include "harness/tolerance/ToleranceResolver.hpp"
#include "model-runner/CaseScope.hpp"
#include "model-runner/SplitMix64.hpp"
#include "model-runner/Verdict.hpp"
#include "model-runner/detail/NonFinite.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

namespace itb = hipdnn_integration_tests::bundle;
namespace itd = hipdnn_integration_tests::bundle::detail;
using TensorAttributeMap
    = std::unordered_map<int64_t, const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>;

const std::string GPU_REF = "GPU_REF";

// Writes the unwritten marker to each floating-point output.
void markOutputsUnwritten(itb::OutputTensors& outputs, const TensorAttributeMap& tensors)
{
    for(auto& [uid, tensor] : outputs)
    {
        const auto type = tensors.at(uid)->data_type();
        if(detail::holdsNonFinite(type))
        {
            detail::fillUnwrittenMarker(*tensor, type);
        }
    }
}

std::uint64_t elementCount(const TensorAttributeMap& tensors)
{
    std::uint64_t total = 0;
    for(const auto& [uid, attrs] : tensors)
    {
        std::uint64_t n = 1;
        if(attrs->dims() != nullptr)
        {
            for(const auto d : *attrs->dims())
            {
                n *= static_cast<std::uint64_t>(d);
            }
        }
        total += n;
    }
    return total;
}

} // namespace

std::string currentGpuArch()
{
    hipDeviceProp_t props{};
    if(hipGetDeviceProperties(&props, 0) != hipSuccess)
    {
        return "unknown";
    }
    std::string arch = props.gcnArchName;
    return arch.substr(0, arch.find(':'));
}

struct CaseExecutor::State
{
    ExecutorOptions options;
    GraphTemplate graphTemplate;
    const OpHooks* hooks = nullptr;
    std::unique_ptr<TestSettings> settings;
    std::optional<itb::LoadedEngine> engine;
    bool gpuRefEngine = false;
    hipStream_t stream = nullptr;
    ReferenceExecutorPool pool;
    itb::FrontendGraphEngineRunner runner;
    std::string arch;

    explicit State(GraphTemplate tmpl)
        : graphTemplate(std::move(tmpl))
    {
    }
};

std::uint32_t caseDataSeed(std::uint64_t key, std::uint64_t dataSeed)
{
    return static_cast<std::uint32_t>(splitMix64(key ^ splitMix64(dataSeed)) >> 32U);
}

CaseExecutor::CaseExecutor(const Model& model,
                           const std::filesystem::path& modelDir,
                           ExecutorOptions options)
    : _model(model)
    , _state(std::make_unique<State>(GraphTemplate::load(modelDir / "graph.template.json")))
{
    State& s = *_state;
    s.options = std::move(options);
    s.hooks = findOpHooks(model.operation);
    s.gpuRefEngine = s.options.engine == GPU_REF;
    if(!s.options.testConfig.empty())
    {
        s.settings = std::make_unique<TestSettings>(s.options.testConfig);
    }
    if(!s.gpuRefEngine)
    {
        if(s.options.testArticle.empty())
        {
            throw std::runtime_error("--engine " + s.options.engine + " needs --test-article");
        }
        const std::string path = std::filesystem::canonical(s.options.testArticle).string();
        const char* pluginPath = path.c_str();
        if(hipdnnSetEnginePluginPaths_ext(1, &pluginPath, HIPDNN_PLUGIN_LOADING_ABSOLUTE)
           != HIPDNN_STATUS_SUCCESS)
        {
            throw std::runtime_error("cannot set the engine plugin path " + path);
        }
    }
    const hipdnnHandle_t handle = getSharedHandle();
    if(hipStreamCreate(&s.stream) != hipSuccess)
    {
        throw std::runtime_error("cannot create a HIP stream");
    }
    if(hipdnnSetStream(handle, s.stream) != HIPDNN_STATUS_SUCCESS)
    {
        throw std::runtime_error("cannot set the stream on the hipDNN handle");
    }
    if(!s.gpuRefEngine)
    {
        itb::LoadedEngineTable::get().build(handle);
        const itb::LoadedEngine* found = itb::LoadedEngineTable::get().find(s.options.engine);
        if(found == nullptr)
        {
            throw std::runtime_error("engine " + s.options.engine + " is not in plugin "
                                     + s.options.testArticle.string());
        }
        s.engine = *found;
    }
    s.arch = currentGpuArch();
}

CaseExecutor::~CaseExecutor()
{
    if(_state && _state->stream != nullptr)
    {
        static_cast<void>(hipStreamDestroy(_state->stream));
    }
}

const std::string& CaseExecutor::gpuArch() const
{
    return _state->arch;
}

CaseOutcome CaseExecutor::run(const Case& c, std::uint64_t key, const std::string& name)
{
    State& s = *_state;
    CaseOutcome out;

    // Graph.
    auto bundle = std::make_shared<itb::IntegrationTestBundle>();
    CaseExtras extras;
    try
    {
        const CaseScope scope(_model, c);
        if(s.hooks != nullptr)
        {
            extras = s.hooks->extras(_model, scope, key);
        }
        for(const Binding& fill : _model.fills)
        {
            const std::string recipe = scope.binding(fill);
            const TensorDef* tensor = findTensor(_model, fill.id);
            if(recipe != "null" && scope.tensor(*tensor).has_value())
            {
                extras.inputs.try_emplace(tensor->uid, nlohmann::json::parse(recipe));
            }
        }
        const nlohmann::json graph = s.graphTemplate.expand(_model, scope, extras.bindings);
        if(!itd::buildGraphBuffer(graph, bundle->graphBuffer))
        {
            out.graphError = "graph JSON does not convert to a flatbuffer graph";
            return out;
        }
        const auto tensors = bundle->graphWrapper().getTensorMap();
        for(const int64_t uid : itd::extractOutputUidsFromJson(graph))
        {
            const auto it = tensors.find(uid);
            if(it != tensors.end() && !it->second->virtual_())
            {
                bundle->outputTensorUids.push_back(uid);
            }
        }
    }
    catch(const std::exception& e)
    {
        out.graphError = e.what();
        return out;
    }
    bundle->metadata.seed = static_cast<int64_t>(caseDataSeed(key, s.options.dataSeed));
    std::unordered_map<int64_t, nlohmann::json> recipes(extras.inputs.begin(), extras.inputs.end());
    bundle->metadata.inputs = recipes;
    for(const LiveRowsSpec& rows : extras.liveRows)
    {
        OutputLiveRows entry;
        entry.uid = rows.uid;
        entry.axis = rows.axis;
        entry.lengthsUid = rows.lengthsUid;
        bundle->metadata.liveRows.push_back(entry);
    }

    const auto wrapper = bundle->graphWrapper();
    const auto& tensors = wrapper.getTensorMap();
    const void* buffer = bundle->graphBuffer.data();
    const std::size_t bufferSize = bundle->graphBuffer.size();

    // Frontend load and engine acceptance.
    itb::GraphSession session = s.runner.openGraph(*bundle, s.engine);
    if(session.buildFailed)
    {
        out.graphError = "from_binary: " + session.buildError;
        return out;
    }
    out.graphBuilt = true;
    if(s.options.validate)
    {
        const auto status = session.graph->validate();
        if(status.is_bad())
        {
            out.validateRefused = true;
            out.validateError = status.get_message();
        }
    }
    IReferenceGraphExecutor& gpuRef = s.pool.get(ReferenceExecutorType::GPU);
    if(s.gpuRefEngine)
    {
        out.accepted = gpuRef.isApplicable(const_cast<void*>(buffer), bufferSize);
        if(!out.accepted)
        {
            out.declineReason = "the GPU reference does not support this graph";
            out.declineStage = CaseOutcome::DeclineStage::Ranking;
            return out;
        }
        if(s.options.probe != ProbeStage::None)
        {
            out.probed = true;
            return out;
        }
    }
    else
    {
        if(!session.engines.accepted)
        {
            out.declineReason = "engine not in the ranked list ("
                                + std::to_string(session.engines.rankedIds.size())
                                + " ranked engine(s))";
            out.declineStage = CaseOutcome::DeclineStage::Ranking;
            return out;
        }
        if(s.options.probe == ProbeStage::Ranking)
        {
            out.accepted = true;
            out.probed = true;
            return out;
        }
        const itb::EngineOpResult plans = s.runner.buildPlans(session, s.engine);
        if(plans.declined)
        {
            out.declineReason = "plan build: " + plans.message;
            out.declineStage = CaseOutcome::DeclineStage::PlanBuild;
            return out;
        }
        if(!plans.ok)
        {
            recordEngineFailure(
                out, CaseOutcome::DeclineStage::PlanBuild, plans.code, plans.message);
            return out;
        }
        out.accepted = true;
        if(s.options.probe == ProbeStage::Plan)
        {
            out.probed = true;
            return out;
        }
    }

    // Oracle support.
    IReferenceGraphExecutor& oracle
        = s.options.oracle == OracleKind::Gpu ? gpuRef : s.pool.get(ReferenceExecutorType::CPU);
    if(!oracle.isApplicable(const_cast<void*>(buffer), bufferSize))
    {
        out.oracle = CaseOutcome::Oracle::Unsupported;
        out.oracleMessage = "isApplicable returned false";
        return out;
    }
    if(s.options.oracle == OracleKind::Cpu
       && elementCount(tensors) > s.options.cpuOracleMaxElements)
    {
        out.oracle = CaseOutcome::Oracle::OverSizeLimit;
        out.oracleMessage = std::to_string(elementCount(tensors)) + " elements";
        return out;
    }

    // Inputs.
    InputFillRecipes fills;
    fills.setGlobalSeed(static_cast<unsigned int>(*bundle->metadata.seed));
    std::unordered_map<int64_t, int64_t> lengthUids;
    InputTensorMap inputs;
    std::vector<int64_t> leafUids;
    try
    {
        fills.loadFromJson(recipes);
        lengthUids = hipdnn_test_sdk::utilities::raggedLengthUids(wrapper.getGraph());
        for(const int64_t uid : itd::raggedIndexUids(wrapper.getGraph(), tensors))
        {
            if(!fills.isSet(uid) || fills.fill(uid).kind != FillRecipe::Kind::VALUES)
            {
                throw std::runtime_error("index tensor " + std::to_string(uid)
                                         + " has no values recipe");
            }
        }
        const std::set<int64_t> outputs(bundle->outputTensorUids.begin(),
                                        bundle->outputTensorUids.end());
        for(const auto& [uid, attrs] : tensors)
        {
            if(attrs->virtual_() || outputs.count(uid) != 0)
            {
                continue;
            }
            leafUids.push_back(uid);
            inputs[uid] = hipdnn_test_sdk::detail::createTensorFromAttribute(*attrs);
        }
        const FillResult filled
            = fillInputs(wrapper.getGraph(), inputs, leafUids, fills, s.pool, nullptr, {});
        if(!filled.filled)
        {
            throw std::runtime_error("input fill: " + filled.reason);
        }
        if(s.options.dataMode == DataMode::NanInf)
        {
            std::vector<int64_t> sorted = leafUids;
            std::sort(sorted.begin(), sorted.end());
            SplitMix64 rng(splitMix64(key ^ splitMix64(s.options.dataSeed ^ 0x4e414e494e46ULL)));
            SplitMix64 oneElementRng(
                splitMix64(key ^ splitMix64(s.options.dataSeed ^ 0x4f4e45454c454dULL)));
            SplitMix64* oneElement = s.options.nanInfOneElement ? &oneElementRng : nullptr;
            for(const int64_t uid : sorted)
            {
                const auto type = tensors.at(uid)->data_type();
                if(detail::holdsNonFinite(type))
                {
                    detail::injectNonFinite(*inputs.at(uid), type, rng, oneElement);
                }
            }
        }
    }
    catch(const std::exception& e)
    {
        out.harnessError = true;
        out.harnessMessage = e.what();
        return out;
    }

    // Engine run.
    itb::OutputTensors engineOutputs;
    try
    {
        const bool device = s.gpuRefEngine ? gpuRef.requiresDeviceMemory() : true;
        engineOutputs = itd::allocateSentinelOutputs(
            tensors, bundle->outputTensorUids, inputs, lengthUids, device);
        if(s.options.dataMode == DataMode::NanInf)
        {
            markOutputsUnwritten(engineOutputs, tensors);
        }
        if(s.gpuRefEngine)
        {
            // The references do not draw a Philox keep mask; they read one. The GPU reference
            // as the engine gets a seeded mask with the dropout probability.
            if(const auto mask = itb::findSdpaRngDump(wrapper); mask.has_value())
            {
                auto& dumpTensor = *engineOutputs.at(mask->uid);
                std::vector<float> keep(dumpTensor.elementSpace());
                SplitMix64 rng(splitMix64(key ^ 0x524e47ULL));
                const auto threshold = static_cast<std::uint64_t>(
                    static_cast<double>(mask->dropoutProbability) * 1000000.0);
                for(float& value : keep)
                {
                    value = rng.below(1000000) >= threshold ? 1.0f : 0.0f;
                }
                dumpTensor.fillWithData(keep.data(), keep.size() * sizeof(float));
            }
        }
        VariantPack pack = itd::buildVariantPack(
            inputs, engineOutputs, tensors, bundle->outputTensorUids, device);
        if(s.gpuRefEngine)
        {
            gpuRef.execute(const_cast<void*>(buffer), bufferSize, pack);
        }
        else
        {
            const itb::EngineOpResult result = s.runner.execute(session, s.engine, pack);
            if(result.declined)
            {
                out.accepted = false;
                out.declineStage = CaseOutcome::DeclineStage::Execute;
                out.declineReason = "execute: " + result.message;
                return out;
            }
            if(!result.ok)
            {
                recordEngineFailure(
                    out, CaseOutcome::DeclineStage::Execute, result.code, result.message);
                return out;
            }
        }
        if(device)
        {
            if(const hipError_t status = hipDeviceSynchronize(); status != hipSuccess)
            {
                out.engineErrored = true;
                out.engineError = std::string("device synchronize: ") + hipGetErrorString(status);
                return out;
            }
        }
        itd::markOutputsModified(engineOutputs, device);
        out.engineRan = true;
    }
    catch(const ReferenceCapabilityError& e)
    {
        out.accepted = false;
        out.declineStage = CaseOutcome::DeclineStage::Execute;
        out.declineReason = std::string("GPU reference execute: ") + e.what();
        return out;
    }
    catch(const std::exception& e)
    {
        out.engineErrored = true;
        out.engineError = e.what();
        return out;
    }

    // Oracle run.
    itb::OutputTensors refOutputs;
    const auto dump = itb::findSdpaRngDump(wrapper);
    const bool refDevice = oracle.requiresDeviceMemory();
    try
    {
        refOutputs = itd::allocateSentinelOutputs(
            tensors, bundle->outputTensorUids, inputs, lengthUids, refDevice);
        if(s.options.dataMode == DataMode::NanInf)
        {
            markOutputsUnwritten(refOutputs, tensors);
        }
        if(dump.has_value())
        {
            itb::copyRngDump(*engineOutputs.at(dump->uid), *refOutputs.at(dump->uid));
        }
        VariantPack pack = itd::buildVariantPack(
            inputs, refOutputs, tensors, bundle->outputTensorUids, refDevice);
        oracle.execute(const_cast<void*>(buffer), bufferSize, pack);
        if(refDevice && hipDeviceSynchronize() != hipSuccess)
        {
            throw std::runtime_error("device synchronize after the reference failed");
        }
        itd::markOutputsModified(refOutputs, refDevice);
        out.oracle = CaseOutcome::Oracle::Ran;
    }
    catch(const ReferenceCapabilityError& e)
    {
        out.oracle = CaseOutcome::Oracle::Unsupported;
        out.oracleMessage = e.what();
        return out;
    }
    catch(const std::exception& e)
    {
        out.oracle = CaseOutcome::Oracle::Error;
        out.oracleMessage = e.what();
        return out;
    }

    // Comparison.
    try
    {
        if(dump.has_value())
        {
            const std::string problem
                = itb::checkRngDump(*engineOutputs.at(dump->uid), dump->dropoutProbability);
            if(!problem.empty())
            {
                out.mismatches.push_back(problem);
            }
        }
        const itb::LiveRowMap liveRows
            = itb::resolveLiveRows(bundle->metadata.liveRows, wrapper, [&](int64_t uid) {
                  const auto input = inputs.find(uid);
                  if(input != inputs.end())
                  {
                      return input->second.get();
                  }
                  const auto output = engineOutputs.find(uid);
                  return output != engineOutputs.end() ? output->second.get() : nullptr;
              });
        const TestSettings* settings = s.settings.get();
        // A half, bfloat16 or float output of a convolution-forward graph gets a tolerance computed
        // from the graph and the input fill recipes.
        const auto momentsFor = [&](int64_t uid) -> std::optional<tolerance::InputMoments> {
            return tolerance::recipeMoments(fills.fill(uid));
        };
        const auto outputUidOf = [&](const std::string& label) -> std::optional<int64_t> {
            std::optional<int64_t> found;
            for(const int64_t uid : bundle->outputTensorUids)
            {
                if(itb::tensorLabel(uid, *tensors.at(uid)) != label)
                {
                    continue;
                }
                if(found.has_value())
                {
                    return std::nullopt;
                }
                found = uid;
            }
            return found;
        };
        const auto toleranceFor = [&](const std::string& label,
                                      hipdnn_flatbuffers_sdk::data_objects::DataType dataType) {
            const auto outputUid = tolerance::hasDynamicToleranceFor(dataType)
                                       ? outputUidOf(label)
                                       : std::optional<int64_t>();
            if(outputUid.has_value())
            {
                const auto scale = tolerance::convFwdErrorScale(wrapper, momentsFor, *outputUid);
                if(scale.has_value())
                {
                    hipdnn_test_sdk::utilities::conv::ConvFpropCoefficients coefficients;
                    if(dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT
                       && settings != nullptr)
                    {
                        coefficients.summationOrder = settings->convFwdSummationOrder("float");
                    }
                    const auto dynamic
                        = tolerance::convFwdOutputTolerance(*scale, dataType, coefficients);
                    if(dynamic.has_value())
                    {
                        return gradingForTensor(name,
                                                label,
                                                settings,
                                                static_cast<float>(dynamic->atol),
                                                static_cast<float>(dynamic->rtol));
                    }
                }
            }
            const auto value = tolerance::defaultTolerance(wrapper, dataType);
            return gradingForTensor(name, label, settings, value.atol, value.rtol);
        };
        const auto expectedFor = [&](int64_t uid) -> hipdnn_data_sdk::utilities::ITensor& {
            return *refOutputs.at(uid);
        };
        const auto site = resolveValidationSite(
            ValidatorDevice::AUTO, refDevice ? ValidationSite::DEVICE : ValidationSite::HOST);
        const auto comparedUids = itb::comparedOutputUids(bundle->outputTensorUids, dump);
        if(comparedUids.empty())
        {
            return out;
        }
        std::string nonFiniteNotes;
        if(s.options.dataMode == DataMode::NanInf)
        {
            for(const int64_t uid : comparedUids)
            {
                const auto type = tensors.at(uid)->data_type();
                if(!detail::holdsNonFinite(type))
                {
                    continue;
                }
                const detail::NonFiniteMatch match = detail::zeroMatchingNonFinite(
                    *engineOutputs.at(uid), *refOutputs.at(uid), type);
                if(match.disagreements != 0)
                {
                    nonFiniteNotes += "Non-finite disagreements in "
                                      + itb::tensorLabel(uid, *tensors.at(uid)) + ": "
                                      + std::to_string(match.disagreements) + ", first at "
                                      + match.first + "\n";
                }
            }
        }
        const auto mismatches = itb::compareOutputs(
            wrapper,
            comparedUids,
            engineOutputs,
            expectedFor,
            toleranceFor,
            site,
            "case " + name,
            liveRows,
            resolveValidationSite(ValidatorDevice::AUTO, ValidationSite::HOST));
        for(const auto& mismatch : mismatches)
        {
            out.mismatches.push_back(mismatch.report);
        }
        if(!out.mismatches.empty() && !nonFiniteNotes.empty())
        {
            out.mismatches.front() = nonFiniteNotes + out.mismatches.front();
        }
        out.compared = true;
    }
    catch(const std::exception& e)
    {
        out.harnessError = true;
        out.harnessMessage = std::string("comparison: ") + e.what();
    }
    return out;
}

} // namespace hipdnn_integration_tests::model_runner
