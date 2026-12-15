// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/CaseExecutor.hpp"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>

#include <hip/hip_runtime.h>
#include <hipdnn-gpu-ref/detail/GpuRefLaunchPieces.hpp>
#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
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
#include "harness/tolerance/ConvDynamicTolerance.hpp"
#include "harness/tolerance/SdpaBwdDynamicTolerance.hpp"
#include "harness/tolerance/ToleranceResolver.hpp"
#include "model-runner/Capacity.hpp"
#include "model-runner/CaseKey.hpp"
#include "model-runner/CaseScope.hpp"
#include "model-runner/ConvTolerance.hpp"
#include "model-runner/DumpManifest.hpp"
#include "model-runner/EngineStages.hpp"
#include "model-runner/SplitMix64.hpp"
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

std::uint64_t logicalElements(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& attrs)
{
    std::uint64_t n = 1;
    if(attrs.dims() != nullptr)
    {
        for(const auto d : *attrs.dims())
        {
            n *= static_cast<std::uint64_t>(d);
        }
    }
    return n;
}

// Elements the allocation spans: 1 + sum((dim - 1) * stride), or the element count when the
// strides are absent.
std::uint64_t physicalSpan(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& attrs)
{
    const auto* dims = attrs.dims();
    const auto* strides = attrs.strides();
    if(dims == nullptr || strides == nullptr || dims->size() != strides->size())
    {
        return logicalElements(attrs);
    }
    std::uint64_t span = 1;
    for(flatbuffers::uoffset_t i = 0; i < dims->size(); ++i)
    {
        if(dims->Get(i) <= 0)
        {
            return 0;
        }
        span += static_cast<std::uint64_t>(dims->Get(i) - 1)
                * static_cast<std::uint64_t>(strides->Get(i));
    }
    return span;
}

std::uint32_t bytesPerElement(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using DataType = hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::DOUBLE:
    case DataType::INT64:
        return 8;
    case DataType::FLOAT:
    case DataType::INT32:
        return 4;
    case DataType::HALF:
    case DataType::BFLOAT16:
        return 2;
    default:
        return 1;
    }
}

std::optional<std::uint64_t> availableDeviceBytes()
{
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    if(hipMemGetInfo(&freeBytes, &totalBytes) != hipSuccess)
    {
        static_cast<void>(hipGetLastError());
        return std::nullopt;
    }
    return static_cast<std::uint64_t>(freeBytes);
}

// Reads the numbers of a VALUES recipe; empty when `uid` has no such recipe.
std::vector<int64_t> valuesOf(const InputFillRecipes& fills, int64_t uid, std::size_t count)
{
    std::vector<int64_t> values;
    const FillRecipe recipe = fills.fill(uid);
    if(recipe.kind != FillRecipe::Kind::VALUES || recipe.list == nullptr)
    {
        return values;
    }
    std::visit(
        [&](const auto& list) {
            for(std::size_t i = 0; i < count && !list.empty(); ++i)
            {
                values.push_back(static_cast<int64_t>(list[i % list.size()]));
            }
        },
        *recipe.list);
    return values;
}

// Elements a ragged output spans, from the offsets and lengths its recipes will generate; the
// dense span when they cannot be read.
std::uint64_t raggedOutputSpan(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& attrs,
    int64_t uid,
    const InputFillRecipes& fills,
    const std::unordered_map<int64_t, hipdnn_test_sdk::utilities::RaggedLengthUid>& lengthUids)
{
    try
    {
        const std::vector<int64_t> dims(attrs.dims()->begin(), attrs.dims()->end());
        const std::vector<int64_t> strides(attrs.strides()->begin(), attrs.strides()->end());
        const auto batches = static_cast<std::size_t>(dims.at(0));
        std::vector<int64_t> offsets
            = valuesOf(fills, attrs.ragged_offset_tensor_uid().value(), batches + 1);
        std::vector<int64_t> lengths;
        const auto lengthUid = lengthUids.find(uid);
        if(lengthUid != lengthUids.end())
        {
            lengths = valuesOf(fills, lengthUid->second.uid, batches);
        }
        if(offsets.size() != batches + 1
           || (lengthUid != lengthUids.end() && lengths.size() != batches))
        {
            return physicalSpan(attrs);
        }
        for(int64_t& offset : offsets)
        {
            offset *= attrs.ragged_offset_multiplier();
        }
        const int seqAxis = hipdnn_data_sdk::utilities::SDPA_SEQ_AXIS;
        const auto ragged = hipdnn_data_sdk::utilities::detail::raggedBatches(
            offsets,
            lengthUid != lengthUids.end() ? &lengths : nullptr,
            strides.at(static_cast<std::size_t>(seqAxis)),
            dims.at(static_cast<std::size_t>(seqAxis)));
        return hipdnn_data_sdk::utilities::detail::raggedFootprint(dims, strides, seqAxis, ragged)
            .elementSpace;
    }
    catch(const std::exception&)
    {
        return physicalSpan(attrs);
    }
}

// The uids of the inputs that the fill generates on the device, from the recipes the fill will
// use. Empty when the recipes cannot be resolved: the fill reports that itself.
std::set<int64_t> deviceFilledUids(const hipdnn_flatbuffers_sdk::data_objects::Graph& graph,
                                   const std::vector<int64_t>& inputUids,
                                   const TensorAttributeMap& tensors,
                                   const InputFillRecipes& fills)
{
    std::set<int64_t> uids;
    InputFillRecipes resolved = fills;
    try
    {
        if(!resolveFillRecipes(graph, inputUids, resolved).empty())
        {
            return uids;
        }
    }
    catch(const std::exception&)
    {
        return uids;
    }
    for(const int64_t uid : inputUids)
    {
        const auto& attrs = *tensors.at(uid);
        if(DeviceInputFiller::fillsOnDevice(
               resolved.fill(uid), attrs.data_type(), physicalSpan(attrs)))
        {
            uids.insert(uid);
        }
    }
    return uids;
}

// The bytes of the FLOAT keep mask [B, H_q, S_q, S_kv] that the references draw for each SDPA
// node with a nonzero dropout probability and a seed but no explicit mask; the largest of them.
std::uint64_t seededDropoutMaskBytes(const hipdnn_flatbuffers_sdk::data_objects::Graph& graph,
                                     const TensorAttributeMap& tensors)
{
    const auto maskBytes = [&tensors](const auto& attrs) -> std::uint64_t {
        if(attrs.dropout_mask_tensor_uid().has_value() || !attrs.seed_tensor_uid().has_value()
           || attrs.dropout_probability().value_or(0.f) == 0.f)
        {
            return 0;
        }
        const auto* q = tensors.at(attrs.q_tensor_uid());
        const auto* k = tensors.at(attrs.k_tensor_uid());
        std::uint64_t elements = 1;
        for(const std::int64_t extent :
            {q->dims()->Get(0), q->dims()->Get(1), q->dims()->Get(2), k->dims()->Get(2)})
        {
            elements *= static_cast<std::uint64_t>(extent);
        }
        return elements * sizeof(float);
    };
    std::uint64_t largest = 0;
    for(flatbuffers::uoffset_t i = 0; i < graph.nodes()->size(); ++i)
    {
        const auto* node = graph.nodes()->Get(i);
        if(const auto* backward = node->attributes_as_SdpaBackwardAttributes())
        {
            largest = std::max(largest, maskBytes(*backward));
        }
        else if(const auto* forward = node->attributes_as_SdpaAttributes())
        {
            largest = std::max(largest, maskBytes(*forward));
        }
    }
    return largest;
}

// An empty string when the case fits the free memory and, when the GPU reference runs, its
// launch limit.
std::string capacityProblemOf(
    const hipdnn_flatbuffers_sdk::data_objects::Graph& graph,
    const TensorAttributeMap& tensors,
    const std::vector<int64_t>& outputUids,
    const InputFillRecipes& fills,
    const std::unordered_map<int64_t, hipdnn_test_sdk::utilities::RaggedLengthUid>& lengthUids,
    bool deviceFill,
    bool gpuRefRuns,
    bool oracleOnDevice)
{
    const std::set<int64_t> outputs(outputUids.begin(), outputUids.end());
    std::vector<int64_t> inputUids;
    for(const auto& [uid, attrs] : tensors)
    {
        if(!attrs->virtual_() && outputs.count(uid) == 0)
        {
            inputUids.push_back(uid);
        }
    }
    const std::set<int64_t> deviceFilled
        = deviceFill ? deviceFilledUids(graph, inputUids, tensors, fills) : std::set<int64_t>{};

    std::vector<TensorBytes> bytes;
    std::uint64_t largestOutput = 0;
    int64_t largestOutputUid = 0;
    for(const auto& [uid, attrs] : tensors)
    {
        if(attrs->virtual_())
        {
            continue;
        }
        TensorBytes tensor;
        tensor.uid = uid;
        tensor.isInput = outputs.count(uid) == 0;
        tensor.elements = attrs->ragged_offset_tensor_uid().has_value() && !tensor.isInput
                              ? raggedOutputSpan(*attrs, uid, fills, lengthUids)
                              : physicalSpan(*attrs);
        tensor.elementBytes = bytesPerElement(attrs->data_type());
        tensor.deviceFilled = deviceFilled.count(uid) != 0;
        if(!tensor.isInput && logicalElements(*attrs) > largestOutput)
        {
            largestOutput = logicalElements(*attrs);
            largestOutputUid = uid;
        }
        bytes.push_back(tensor);
    }
    const std::uint64_t maxLaunchThreads
        = hipdnn_gpu_ref::detail::maxThreadsPerLaunch(UINT32_MAX, 256);
    // The mask is drawn on the device by the GPU reference (as engine or oracle) and by the fill's
    // forward when the fill runs on the device; on the host by the CPU oracle and by the fill's
    // forward when it does not.
    const std::uint64_t mask = seededDropoutMaskBytes(graph, tensors);
    const std::uint64_t deviceMask = gpuRefRuns || deviceFill ? mask : 0;
    const std::uint64_t hostMask = !oracleOnDevice || !deviceFill ? mask : 0;
    return capacityProblem(footprint(bytes, oracleOnDevice, hostMask, deviceMask),
                           availableHostBytes(),
                           availableDeviceBytes(),
                           maxLaunchThreads,
                           gpuRefRuns ? largestOutput : 0,
                           largestOutputUid);
}

const char* validatorKindName(itb::ValidatorKind kind)
{
    switch(kind)
    {
    case itb::ValidatorKind::ALLCLOSE:
        return "allclose";
    case itb::ValidatorKind::RMS:
        return "rms";
    case itb::ValidatorKind::ALLCLOSE_MATCHING_INFINITIES:
        return "allclose_matching_infinities";
    default:
        return "unknown";
    }
}

std::vector<int64_t> dimsOf(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& attrs)
{
    std::vector<int64_t> dims;
    if(attrs.dims() != nullptr)
    {
        dims.assign(attrs.dims()->begin(), attrs.dims()->end());
    }
    return dims;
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

std::string currentGpuName()
{
    hipDeviceProp_t props{};
    if(hipGetDeviceProperties(&props, 0) != hipSuccess)
    {
        return "unknown";
    }
    return props.name;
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
    // Fills large floating-point inputs with rocRAND on the device. Null fills every input on
    // the host.
    std::unique_ptr<DeviceInputFiller> deviceFiller;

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
                           const EngineConfig& config,
                           const std::filesystem::path& modelDir,
                           ExecutorOptions options)
    : _model(model)
    , _config(config)
    , _state(std::make_unique<State>(GraphTemplate::load(modelDir / "model.graph-template.json")))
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
    const std::string hostInputFill
        = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_HOST_INPUT_FILL");
    if(hostInputFill.empty() || hostInputFill == "0")
    {
        s.deviceFiller = std::make_unique<DeviceInputFiller>();
    }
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

CaseOutcome CaseExecutor::run(const Case& c,
                              std::uint64_t key,
                              const std::string& name,
                              const FillRecipes& pinFill)
{
    State& s = *_state;
    CaseOutcome out;
    if(s.options.probe == ProbeStage::None)
    {
        itb::dumpGuard("engine preparation", [&] {
            const std::filesystem::path dumpRoot = itb::outputDumpRoot();
            if(dumpRoot.empty())
            {
                return;
            }
            out.dump.root = dumpRoot / toHex16(key);
            out.dump.engineDir = itb::dumpEngineDir(s.options.engine);
            out.dump.published = prepareEnginePublication(out.dump.root, out.dump.engineDir);
        });
    }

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
        for(const auto& [uid, text] : fillRecipesOf(_model, c, pinFill))
        {
            extras.inputs.try_emplace(uid, nlohmann::json::parse(*text));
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
        if(!buildCasePlans(s.runner, session, s.engine, out))
        {
            return out;
        }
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
    std::unordered_map<int64_t, hipdnn_test_sdk::utilities::RaggedLengthUid> lengthUids;
    InputTensorMap inputs;
    std::vector<int64_t> leafUids;
    try
    {
        fills.loadFromJson(recipes);
        lengthUids = hipdnn_test_sdk::utilities::raggedLengthSpecs(wrapper.getGraph());
        for(const int64_t uid : itd::raggedIndexUids(wrapper.getGraph(), tensors))
        {
            if(!fills.isSet(uid) || fills.fill(uid).kind != FillRecipe::Kind::VALUES)
            {
                throw std::runtime_error("index tensor " + std::to_string(uid)
                                         + " has no values recipe");
            }
        }
        const bool gpuRefRuns = s.gpuRefEngine || s.options.oracle == OracleKind::Gpu;
        out.capacityProblem
            = capacityProblemOf(wrapper.getGraph(),
                                tensors,
                                bundle->outputTensorUids,
                                fills,
                                lengthUids,
                                s.deviceFiller != nullptr && DeviceInputFiller::isSupported(),
                                gpuRefRuns,
                                s.options.oracle == OracleKind::Gpu);
        if(!out.capacityProblem.empty())
        {
            return out;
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
        const FillResult filled = fillInputs(
            wrapper.getGraph(), inputs, leafUids, fills, s.pool, s.deviceFiller.get(), {});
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
        if(!out.dump.root.empty())
        {
            itb::dumpGuard("inputs", [&] {
                for(const TensorDef& def : _model.tensors)
                {
                    out.dump.ids.emplace(def.uid, def.id);
                }
                for(const int64_t uid : leafUids)
                {
                    const auto& attrs = *tensors.at(uid);
                    const std::string graphName = itb::tensorLabel(uid, attrs);
                    if(attrs.value_type()
                       != hipdnn_flatbuffers_sdk::data_objects::TensorValue::NONE)
                    {
                        itb::dumpScalarToSink(
                            out.dump,
                            uid,
                            graphName,
                            attrs.data_type(),
                            dimsOf(attrs),
                            hipdnn_flatbuffers_sdk::utilities::extractDoubleFromTensorValue(
                                &attrs, graphName.c_str()));
                    }
                    else
                    {
                        itb::dumpTensorToSink(out.dump,
                                              itb::DumpRole::In,
                                              uid,
                                              graphName,
                                              attrs.data_type(),
                                              *inputs.at(uid));
                    }
                }
            });
        }
    }
    catch(const itb::DumpError&)
    {
        throw;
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
        VariantPack pack = itd::buildVariantPack(
            inputs, engineOutputs, tensors, bundle->outputTensorUids, device);
        if(s.gpuRefEngine)
        {
            gpuRef.execute(const_cast<void*>(buffer), bufferSize, pack);
        }
        else
        {
            if(!executeCasePlans(s.runner, session, pack, out))
            {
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
        out.engineErrored = true;
        out.engineError = std::string("GPU reference execute: ") + e.what();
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
    const auto dumps = itb::findSdpaRngDumps(wrapper);
    const bool refDevice = oracle.requiresDeviceMemory();
    try
    {
        refOutputs = itd::allocateSentinelOutputs(
            tensors, bundle->outputTensorUids, inputs, lengthUids, refDevice);
        if(s.options.dataMode == DataMode::NanInf)
        {
            markOutputsUnwritten(refOutputs, tensors);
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
        const auto liveLengthsOf = [&](std::optional<int64_t> seqLenUid,
                                       std::optional<int64_t> cuSeqLenUid) -> std::vector<int64_t> {
            if(seqLenUid.has_value())
            {
                const auto lengths = inputs.find(*seqLenUid);
                return lengths != inputs.end() ? itd::readLengths(*lengths->second)
                                               : std::vector<int64_t>{};
            }
            if(cuSeqLenUid.has_value())
            {
                const auto cumulative = inputs.find(*cuSeqLenUid);
                if(cumulative == inputs.end())
                {
                    return {};
                }
                const auto offsets = itd::readLengths(*cumulative->second);
                std::vector<int64_t> lengths;
                for(size_t b = 1; b < offsets.size(); ++b)
                {
                    lengths.push_back(offsets[b] - offsets[b - 1]);
                }
                return lengths;
            }
            return {};
        };
        for(const auto& dump : dumps)
        {
            auto& engineDump = *engineOutputs.at(dump.uid);
            std::string problem = itb::checkRngDump(engineDump, dump.dropoutProbability);
            if(problem.empty())
            {
                problem = itb::compareRngDumps(
                    engineDump,
                    *refOutputs.at(dump.uid),
                    liveLengthsOf(dump.lengths.seqLenQUid, dump.lengths.cuSeqLenQUid),
                    liveLengthsOf(dump.lengths.seqLenKvUid, dump.lengths.cuSeqLenKvUid));
            }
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
        const auto toleranceOverrideFor = [&](const std::string& label) {
            std::optional<ToleranceOverride> result;
            if(const auto rule = _config.findTolerance(
                   name, label, c, s.arch, hipdnn_integration_tests::currentPlatform()))
            {
                result = ToleranceOverride{rule->atol, rule->rtol};
            }
            return result;
        };
        // A half, bfloat16 or float output of a convolution graph gets a tolerance computed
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
        const auto expectedFor = [&](int64_t uid) -> hipdnn_data_sdk::utilities::ITensor& {
            return *refOutputs.at(uid);
        };
        const auto site = resolveValidationSite(
            ValidatorDevice::AUTO, refDevice ? ValidationSite::DEVICE : ValidationSite::HOST);
        // A half, bfloat16 or float output of an SDPA backward graph gets a tolerance computed
        // from the largest magnitude of the reference output.
        const auto readMaxAbs = [&](int64_t uid) {
            return tolerance::referenceMaxAbs(expectedFor(uid), tensors.at(uid)->data_type(), site);
        };
        const auto toleranceFor = [&](const std::string& label,
                                      hipdnn_flatbuffers_sdk::data_objects::DataType dataType) {
            const auto outputUid = tolerance::hasDynamicToleranceFor(dataType)
                                       ? outputUidOf(label)
                                       : std::optional<int64_t>();
            if(outputUid.has_value())
            {
                const auto scale = tolerance::convErrorScale(wrapper, momentsFor, *outputUid);
                if(scale.has_value())
                {
                    const auto dynamic = convToleranceFor(*scale, dataType, settings, s.arch);
                    if(dynamic.has_value())
                    {
                        return gradingForTensor(name,
                                                label,
                                                findTomlValidatorOverride(settings, name, label),
                                                toleranceOverrideFor(label),
                                                static_cast<float>(dynamic->atol),
                                                static_cast<float>(dynamic->rtol));
                    }
                }
            }
            if(tolerance::hasSdpaBwdDynamicToleranceFor(dataType))
            {
                const auto sdpaOutputUid = outputUidOf(label);
                const bool hasLiveRows
                    = sdpaOutputUid.has_value() && liveRows.count(*sdpaOutputUid) != 0;
                const auto& constants = tolerance::librarySdpaBwdConstants();
                const auto band = tolerance::sdpaBwdDynamicBand(
                    wrapper,
                    sdpaOutputUid,
                    hasLiveRows,
                    readMaxAbs,
                    constants,
                    findTomlSdpaBwdOverride(settings, dataType, s.arch));
                if(band.has_value())
                {
                    return gradingForTensor(name,
                                            label,
                                            findTomlValidatorOverride(settings, name, label),
                                            toleranceOverrideFor(label),
                                            static_cast<float>(band->atol),
                                            static_cast<float>(band->rtol));
                }
            }
            const auto value = tolerance::defaultTolerance(wrapper, dataType);
            return gradingForTensor(name,
                                    label,
                                    findTomlValidatorOverride(settings, name, label),
                                    toleranceOverrideFor(label),
                                    value.atol,
                                    value.rtol);
        };
        const auto comparedUids = itb::comparedOutputUids(bundle->outputTensorUids, dumps);
        if(comparedUids.empty())
        {
            return out;
        }
        if(!out.dump.root.empty())
        {
            itb::dumpGuard("outputs", [&] {
                for(const int64_t uid : comparedUids)
                {
                    const auto& attrs = *tensors.at(uid);
                    const std::string graphName = itb::tensorLabel(uid, attrs);
                    itb::dumpTensorToSink(out.dump,
                                          itb::DumpRole::Ref,
                                          uid,
                                          graphName,
                                          attrs.data_type(),
                                          *refOutputs.at(uid));
                    itb::dumpTensorToSink(out.dump,
                                          itb::DumpRole::Eng,
                                          uid,
                                          graphName,
                                          attrs.data_type(),
                                          *engineOutputs.at(uid));
                    const auto tolerance = toleranceFor(graphName, attrs.data_type());
                    out.dump.tolerances.push_back(
                        itb::DumpedTolerance{out.dump.idOf(uid, graphName),
                                             tolerance.atol,
                                             tolerance.rtol,
                                             validatorKindName(tolerance.kind)});
                }
                out.dump.outputsCaptured = true;
            });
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
    catch(const itb::DumpError&)
    {
        throw;
    }
    catch(const std::exception& e)
    {
        out.harnessError = true;
        out.harnessMessage = std::string("comparison: ") + e.what();
    }
    return out;
}

} // namespace hipdnn_integration_tests::model_runner
