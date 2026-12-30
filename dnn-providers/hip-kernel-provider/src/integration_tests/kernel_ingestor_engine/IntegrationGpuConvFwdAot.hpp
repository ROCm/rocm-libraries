// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/CacheRoot.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PathSanitizer.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/ConvolutionFpropAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_frontend/knob/Knob.hpp>
#include <hipdnn_frontend/knob/KnobConstraint.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_plugin_sdk/ingestor/WinnerCacheFile.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScopedTestCacheDir.hpp>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>
#include <nlohmann/json.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"
#include "IntegrationGpuConvAotCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvColdRefusal.hpp"

/// @file IntegrationGpuConvFwdAot.hpp
/// The GPU suites of the forward AOT-instance engines (hipkernel:Gfx950ConvFwdAot and
/// its seed, hipkernel:Gfx942ConvFwdAot), shared: a forward graph, the CPU reference, the
/// winner-record helpers, the shipped catalog read from the product tree main() loads, and
/// the fixtures whose members are the suites' test bodies. Each engine's file supplies its
/// FwdAotTarget (engine, architecture, cache tag, descriptor prefix) and its graphs, each
/// with how many catalog instances of each family the engine selects for it: those tables
/// stay in the engine's file, where test_make_conv_aot_config.py reads them.
namespace hip_kernel_provider::kernel_ingestor_engine::integration::conv_fwd_aot_test
{

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_test_sdk::utilities;
namespace ingestor = hipdnn_plugin_sdk::ingestor;

constexpr const char* KERNEL_FAMILY_KNOB = "kernel_family";
constexpr int64_t IMPLICIT_GEMM_FAMILY = 0;
constexpr int64_t DIRECT_DEPTHWISE_FAMILY = 1;

/// One forward AOT engine under test.
struct FwdAotTarget
{
    const char* engineName;
    /// The architecture its device must be (wave64).
    const char* arch;
    /// Its descriptor files' prefix in the product tree, e.g. "gfx950_conv_fwd_aot".
    const char* descriptorPrefix;
    /// The per-test winner cache directory's tag and the graphs' name.
    const char* cacheTag;
    const char* graphName;
};

struct ConvProblem
{
    int64_t n = 2;
    int64_t c = 32;
    int64_t k = 32;
    int64_t hi = 14;
    int64_t wi = 14;
    int64_t y = 3;
    int64_t x = 3;
    int64_t strideH = 1;
    int64_t strideW = 1;
    int64_t padH = 1;
    int64_t padW = 1;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    // hipDNN carries no group attribute: groups = X channels / W dims[1].
    int64_t groups = 1;
};

struct Variant
{
    std::string name;
    DataType dtype;
    int64_t tileK;
    ConvProblem problem{};
    // Direct depthwise kernels that serve this graph; 0 when the graph is outside the
    // direct family's guard.
    size_t directArms = 0;
    // Implicit-GEMM kernels that serve this graph, both tile_k arms.
    size_t implicitArms = 0;
};

inline std::shared_ptr<Graph> buildConvGraph(DataType dtype,
                                             const ConvProblem& problem = {},
                                             const NchwOperands& nchw = {},
                                             const char* name = "conv_fwd_aot")
{
    auto graph = std::make_shared<Graph>();
    graph->set_name(name)
        .set_io_data_type(dtype)
        .set_intermediate_data_type(dtype)
        .set_compute_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(1)
        .set_name("X")
        .set_dim({problem.n, problem.c, problem.hi, problem.wi})
        .set_stride(packedStrides({problem.n, problem.c, problem.hi, problem.wi}, nchw[0]))
        .set_data_type(dtype);
    // Filter [K, C/groups, Y, X] stored KYXC (or KCYX) over the group's channels.
    const auto cpg = problem.c / problem.groups;
    const auto w = std::make_shared<TensorAttributes>();
    w->set_uid(2)
        .set_name("W")
        .set_dim({problem.k, cpg, problem.y, problem.x})
        .set_stride(packedStrides({problem.k, cpg, problem.y, problem.x}, nchw[1]))
        .set_data_type(dtype);

    ConvFpropAttributes attributes;
    attributes.set_name(name)
        .set_padding({problem.padH, problem.padW})
        .set_stride({problem.strideH, problem.strideW})
        .set_dilation({problem.dilationH, problem.dilationW})
        .set_convolution_mode(ConvolutionMode::CROSS_CORRELATION);
    const auto y = graph->conv_fprop(x, w, attributes);
    // Y's storage is always stated: left to the frontend, it would follow X's, so an X-only
    // NCHW graph would store Y NCHW too.
    const auto ho = (problem.hi + 2 * problem.padH - problem.dilationH * (problem.y - 1) - 1)
                        / problem.strideH
                    + 1;
    const auto wo = (problem.wi + 2 * problem.padW - problem.dilationW * (problem.x - 1) - 1)
                        / problem.strideW
                    + 1;
    y->set_uid(3)
        .set_name("Y")
        .set_output(true)
        .set_data_type(dtype)
        .set_dim({problem.n, problem.k, ho, wo})
        .set_stride(packedStrides({problem.n, problem.k, ho, wo}, nchw[2]));
    return graph;
}

inline KnobSetting enableBenchmarkingKnob()
{
    return KnobSetting(hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME, int64_t{1});
}

inline KnobSetting disableBenchmarkingKnob()
{
    return KnobSetting(hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME, int64_t{0});
}

inline KnobSetting kernelFamilyKnob(int64_t family)
{
    return {KERNEL_FAMILY_KNOB, family};
}

// The kernel the last non-benchmarked plan build selected, or empty.
inline std::string selectedKernel(const LogRecorderBase& recorder)
{
    const std::string marker = detail::SELECTED_KERNEL_LOG;
    std::string selected;
    for(const auto& log : recorder.getRecordedLogs())
    {
        const auto at = log.message.find(marker);
        if(at == std::string::npos)
        {
            continue;
        }
        const auto begin = at + marker.size();
        selected = log.message.substr(begin, log.message.find(' ', begin) - begin);
    }
    return selected;
}

/// The kernel the last plan build served from a benchmarked record, or empty.
inline std::string servedKernel(const LogRecorderBase& recorder)
{
    const std::string marker = "' served kernel ";
    std::string served;
    for(const auto& log : recorder.getRecordedLogs())
    {
        const auto at = log.message.find(marker);
        if(at == std::string::npos)
        {
            continue;
        }
        const auto begin = at + marker.size();
        served = log.message.substr(begin, log.message.find(' ', begin) - begin);
    }
    return served;
}

/// Every kernel of the shipped <descriptorPrefix>_<dtype>_*.kdp.json shards, as
/// winner-record entries, read from the product tree main() loads
/// (HIPDNN_DESCRIPTOR_RUNTIME_DIR). Empty when they are not there. Read once per prefix and
/// dtype: the shards together hold every instance of the dtype's catalog, each entry under
/// its own shard's pack. With @p withPacks, also every kernel of the dtype's label-carried
/// packs (<descriptorPrefix>_<pack>_<dtype>.kdp.json), which the engine serves beside the
/// catalog.
inline const std::vector<ingestor::RankedEntry>&
    shippedCatalog(const std::string& descriptorPrefix, DataType dtype, bool withPacks = false)
{
    static std::map<std::tuple<std::string, DataType, bool>, std::vector<ingestor::RankedEntry>>
        s_catalogs;
    auto& entries = s_catalogs[{descriptorPrefix, dtype, withPacks}];
    if(!entries.empty())
    {
        return entries;
    }
    const std::filesystem::path root
        = hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_RUNTIME_DIR");
    const std::string token = dtype == DataType::HALF ? "fp16" : "bf16";
    const std::string prefix = descriptorPrefix + "_" + token + "_";
    const std::string suffix = ".kdp.json";
    const std::string packSuffix = "_" + token + suffix;
    const auto endsWith = [](const std::string& name, const std::string& tail) {
        return name.size() > tail.size()
               && name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
    };
    std::error_code error;
    if(root.empty() || !std::filesystem::is_directory(root, error))
    {
        return entries;
    }
    std::set<std::string> read;
    for(const auto& file : std::filesystem::recursive_directory_iterator(root, error))
    {
        const auto name = file.path().filename().string();
        const bool shard = name.size() > prefix.size() + suffix.size() && name.rfind(prefix, 0) == 0
                           && endsWith(name, suffix);
        const bool pack = withPacks && !shard && name.rfind(descriptorPrefix + "_", 0) == 0
                          && endsWith(name, packSuffix);
        if(!(shard || pack) || !read.insert(name).second)
        {
            continue;
        }
        std::ifstream stream(file.path());
        const auto document = nlohmann::json::parse(stream);
        const auto packId
            = hipdnn_flatbuffers_sdk::utilities::parseUuid(document.at("id").get<std::string>());
        const auto dispatchId = hipdnn_flatbuffers_sdk::utilities::parseUuid(
            document.at("dispatch").get<std::string>());
        for(const auto& kernel : document.at("kernelDescriptors"))
        {
            entries.push_back(
                {hipdnn_flatbuffers_sdk::utilities::parseUuid(kernel.at("id").get<std::string>()),
                 packId,
                 dispatchId,
                 1.0});
        }
    }
    // Directory order is unspecified; the seeded shuffle below needs a fixed start.
    std::sort(entries.begin(), entries.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.kernelId < rhs.kernelId;
    });
    return entries;
}

/// The kernel_family of every kernel of the dtype's label-carried packs
/// (<descriptorPrefix>_<pack>_<dtype>.kdp.json, shippedCatalog's withPacks share), by
/// canonical kernel id: its metadata's value, else the KMD default. Read once per prefix and
/// dtype from HIPDNN_DESCRIPTOR_RUNTIME_DIR; empty when the tree is not there.
inline const std::map<std::string, int64_t>&
    shippedPackFamilies(const std::string& descriptorPrefix, DataType dtype)
{
    static std::map<std::pair<std::string, DataType>, std::map<std::string, int64_t>> s_families;
    const auto key = std::pair{descriptorPrefix, dtype};
    if(const auto found = s_families.find(key); found != s_families.end())
    {
        return found->second;
    }
    auto& families = s_families[key];
    const std::filesystem::path root
        = hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_RUNTIME_DIR");
    std::error_code error;
    if(root.empty() || !std::filesystem::is_directory(root, error))
    {
        return families;
    }
    const std::string token = dtype == DataType::HALF ? "fp16" : "bf16";
    const std::string shardPrefix = descriptorPrefix + "_" + token + "_";
    const std::string packSuffix = "_" + token + ".kdp.json";
    std::optional<int64_t> kmdDefault;
    std::vector<std::filesystem::path> packs;
    std::set<std::string> read;
    for(const auto& file : std::filesystem::recursive_directory_iterator(root, error))
    {
        const auto name = file.path().filename().string();
        if(name == descriptorPrefix + ".kmd.json")
        {
            std::ifstream stream(file.path());
            // Held by name: a range over a member of a temporary would dangle.
            const auto kmd = nlohmann::json::parse(stream);
            for(const auto& field : kmd.at("fields"))
            {
                if(field.at("name") == KERNEL_FAMILY_KNOB && field.contains("default_value"))
                {
                    kmdDefault = field.at("default_value").get<int64_t>();
                }
            }
        }
        else if(name.rfind(descriptorPrefix + "_", 0) == 0 && name.rfind(shardPrefix, 0) != 0
                && name.size() > packSuffix.size()
                && name.compare(name.size() - packSuffix.size(), packSuffix.size(), packSuffix) == 0
                && read.insert(name).second)
        {
            packs.push_back(file.path());
        }
    }
    for(const auto& path : packs)
    {
        std::ifstream stream(path);
        const auto document = nlohmann::json::parse(stream);
        for(const auto& kernel : document.at("kernelDescriptors"))
        {
            const auto& metadata = kernel.at("metadata");
            const auto family = metadata.contains(KERNEL_FAMILY_KNOB)
                                    ? std::optional{metadata.at(KERNEL_FAMILY_KNOB).get<int64_t>()}
                                    : kmdDefault;
            EXPECT_TRUE(family) << path.filename().string() << ": no kernel_family";
            families[ingestor::toString(
                hipdnn_flatbuffers_sdk::utilities::parseUuid(kernel.at("id").get<std::string>()))]
                = family.value_or(-1);
        }
    }
    return families;
}

/// The kernel ids (canonical, as the selection log prints them) of the shipped native NCHW
/// instances of @p dtype in the bundle named @p descriptorPrefix
/// (conv_aot_common::readShippedCatalog). Empty when there are none. Read once per prefix
/// and dtype.
inline const std::set<std::string>& shippedNativeNchwKernelIds(const std::string& descriptorPrefix,
                                                               DataType dtype)
{
    static std::map<std::pair<std::string, DataType>, std::set<std::string>> s_ids;
    const auto [slot, inserted] = s_ids.try_emplace({descriptorPrefix, dtype});
    auto& ids = slot->second;
    if(inserted)
    {
        // Held by name: the kernels point into it.
        const auto catalog = conv_aot_common::readShippedCatalog(descriptorPrefix);
        for(const auto* kernel : conv_aot_common::nativeNchwKernels(catalog, dtype))
        {
            ids.insert(kernel->id);
        }
    }
    return ids;
}

/// The kernel ids (canonical) of the shipped NCHW-output instances of @p dtype in the bundle
/// named @p descriptorPrefix (conv_aot_common::outNchwKernels), which store an NCHW Y
/// themselves. Read once per prefix and dtype.
inline const std::set<std::string>& shippedOutNchwKernelIds(const std::string& descriptorPrefix,
                                                            DataType dtype)
{
    static std::map<std::pair<std::string, DataType>, std::set<std::string>> s_ids;
    const auto [slot, inserted] = s_ids.try_emplace({descriptorPrefix, dtype});
    auto& ids = slot->second;
    if(inserted)
    {
        // Held by name: the kernels point into it.
        const auto catalog = conv_aot_common::readShippedCatalog(descriptorPrefix);
        for(const auto* kernel : conv_aot_common::outNchwKernels(catalog, dtype))
        {
            ids.insert(kernel->id);
        }
    }
    return ids;
}

/// The absolute tolerance of @p p's output: 0.001 up to a reduction of 144 terms
/// (C/G * KH * KW), growing with its square root beyond (0.002 at 576 terms). Outputs that
/// cancel to near zero over a long reduction keep the fp32 summation-order difference
/// between the device (MFMA) and the reference, which every native kernel shows alike
/// (about 0.002 at 4608 terms), so a fixed 0.001 fails on the data rather than on the
/// kernel.
inline float reductionAbsoluteTolerance(const ConvProblem& p)
{
    const int64_t channelsPerGroup = p.c / p.groups;
    const auto terms = static_cast<float>(channelsPerGroup * p.y * p.x);
    return 0.001F * std::max(1.0F, 2.0F * std::sqrt(terms / 576.0F));
}

/// FNV-1a, so each graph draws its own fixed sample on every platform.
inline uint32_t sampleSeed(const std::string& name)
{
    uint32_t hash = 2166136261U;
    for(const char character : name)
    {
        hash = (hash ^ static_cast<uint8_t>(character)) * 16777619U;
    }
    return hash;
}

class IntegrationGpuConvFwdAotBase
    : public test_utilities::IntegrationGraphVerificationHarness<float, Variant>
{
protected:
    using Base = test_utilities::IntegrationGraphVerificationHarness<float, Variant>;

    explicit IntegrationGpuConvFwdAotBase(const FwdAotTarget& target)
        : _target(target)
        , _cacheDir{target.cacheTag, ScopedTestCacheDir::Scope::TEST}
    {
    }

    void SetUp() override
    {
        Base::SetUp();
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, _deviceId), hipSuccess);
        _arch = properties.gcnArchName;
        if(!hipdnn_plugin_sdk::archMatches(
               _arch, _target.arch, hipdnn_plugin_sdk::ArchMatchMode::PREFIX)
           || properties.warpSize != 64)
        {
            GTEST_SKIP() << "The packaged convolution family requires a wave64 " << _target.arch;
        }
    }

    /// The engine under test: the target's, unless a suite names another (the seed).
    virtual const char* engineName() const
    {
        return _target.engineName;
    }

    int64_t engineId() const
    {
        return hipdnn_data_sdk::utilities::engineNameToId(engineName());
    }

    std::shared_ptr<Graph>
        buildGraph(DataType dtype, const ConvProblem& problem, const NchwOperands& nchw = {}) const
    {
        return buildConvGraph(dtype, problem, nchw, _target.graphName);
    }

    void buildAndCompile(Graph& graph, const std::vector<KnobSetting>& knobs)
    {
        auto result = graph.build_operation_graph(_handle);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        std::vector<int64_t> engineIds;
        result = graph.get_ranked_engine_ids(engineIds);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_NE(std::find(engineIds.begin(), engineIds.end(), engineId()), engineIds.end())
            << "The installed plugin did not offer " << engineName();

        // Hard selection: a preferred-engine hint can fall back silently to another
        // provider. This path must execute this engine even when other engines match.
        result = graph.create_execution_plan_ext(engineId(), knobs);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        result = graph.check_support();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        result = graph.build_plans();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        int64_t selected = 0;
        result = graph.get_execution_plan_engine_id(selected);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(selected, engineId());
        int64_t workspaceSize = -1;
        result = graph.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        // Only a split-C AOT instance (its fp32 partial sums) and NCHW operands (their NHWC
        // copies) need scratch.
        ASSERT_GE(workspaceSize, 0);
        _workspaceSize = workspaceSize;
    }

    /// Builds @p graph's plan for this engine with @p knobs; the error text of the first
    /// failing stage, empty on success (then _workspaceSize is the plan's).
    std::string tryBuild(Graph& graph, const std::vector<KnobSetting>& knobs)
    {
        auto result = graph.build_operation_graph(_handle);
        if(result.code != ErrorCode::OK)
        {
            return "build_operation_graph: " + result.err_msg;
        }
        std::vector<int64_t> engineIds;
        result = graph.get_ranked_engine_ids(engineIds);
        if(result.code != ErrorCode::OK)
        {
            return "get_ranked_engine_ids: " + result.err_msg;
        }
        if(std::find(engineIds.begin(), engineIds.end(), engineId()) == engineIds.end())
        {
            return std::string("the plugin did not offer ") + engineName();
        }
        // Hard selection: a preferred-engine hint can fall back silently to another
        // provider.
        result = graph.create_execution_plan_ext(engineId(), knobs);
        if(result.code != ErrorCode::OK)
        {
            return "create_execution_plan_ext: " + result.err_msg;
        }
        result = graph.check_support();
        if(result.code != ErrorCode::OK)
        {
            return "check_support: " + result.err_msg;
        }
        result = graph.build_plans();
        if(result.code != ErrorCode::OK)
        {
            return "build_plans: " + result.err_msg;
        }
        int64_t selected = 0;
        result = graph.get_execution_plan_engine_id(selected);
        if(result.code != ErrorCode::OK || selected != engineId())
        {
            return std::string("the plan's engine is not ") + engineName();
        }
        int64_t workspaceSize = -1;
        result = graph.get_workspace_size(workspaceSize);
        if(result.code != ErrorCode::OK || workspaceSize < 0)
        {
            return "get_workspace_size: " + result.err_msg;
        }
        _workspaceSize = workspaceSize;
        return {};
    }

    /// @p absoluteTolerance is the comparison's absolute slack (see below).
    void executeAndVerifyStorage(Graph& graph,
                                 DataType dtype,
                                 unsigned int seed,
                                 float absoluteTolerance = 0.001F)
    {
        auto [serialized, serializationError] = graph.to_binary();
        ASSERT_TRUE(serializationError.is_good()) << serializationError.get_message();
        const auto wrapper
            = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper::fromSerializedBlob(
                serialized.data(), serialized.size());
        GraphTensorBundle gpu(wrapper.getTensorMap());
        GraphTensorBundle cpu(wrapper.getTensorMap());
        for(const auto uid : {int64_t{1}, int64_t{2}})
        {
            const auto tensorSeed = seed + static_cast<unsigned int>(uid);
            gpu.randomizeTensor(uid, -1.0F, 1.0F, tensorSeed);
            cpu.randomizeTensor(uid, -1.0F, 1.0F, tensorSeed);
        }
        gpu.getTensor(3).fillWithSentinelValue();
        cpu.getTensor(3).fillWithSentinelValue();
        auto buffers = gpu.toDeviceVariantPack();
        void* workspace = nullptr;
        if(_workspaceSize > 0)
        {
            ASSERT_EQ(hipMalloc(&workspace, static_cast<size_t>(_workspaceSize)), hipSuccess);
        }
        const auto result = graph.execute(_handle, buffers, workspace);
        const auto synchronized = hipStreamSynchronize(_stream);
        if(workspace != nullptr)
        {
            EXPECT_EQ(hipFree(workspace), hipSuccess);
        }
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(synchronized, hipSuccess);
        CpuReferenceGraphExecutor().execute(
            serialized.data(), serialized.size(), cpu.toHostVariantPack());
        gpu.getTensor(3).markDeviceModified();

        // FP32 accumulation followed by a low-precision store. Absolute slack covers
        // cancellation/order differences in accumulation; relative slack covers
        // two output ulps. Inputs are bounded to [-1,1] and the reference uses FP32.
        const float relativeTolerance = dtype == DataType::HALF ? 0.002F : 0.016F;
        const auto validator = createAllCloseValidator(
            frontendToSdkDataType(dtype), absoluteTolerance, relativeTolerance);
        EXPECT_TRUE(validator->allClose(cpu.getTensor(3), gpu.getTensor(3)));
    }

    /// OperandsMatchCpuReference: NCHW operands (W as KCYX) run through NHWC copies in the
    /// workspace. On the parameter's graph, every operand NCHW and each alone
    /// (nchwOperandCases), served by the unbenchmarked plan's instance and checked against
    /// the reference. A plan that selects a native NCHW instance (which reads the operands
    /// as they are) is checked as it is, and the case is then rerun pinned to a copying
    /// family (copyFamilyKnob), whose plan must copy and so needs a workspace. An NCHW-output
    /// instance (selectedOutNchw) stores an NCHW Y itself, so only X and W are copied for it.
    void nchwOperandsMatchCpuReference()
    {
        const auto& variant = GetParam();
        unsigned int seed = 79;
        // A depthwise W (one channel per group) or a 1x1 one is the same bytes NCHW or NHWC,
        // so the plan copies nothing for it.
        const auto& p = variant.problem;
        const auto ho = (p.hi + 2 * p.padH - p.dilationH * (p.y - 1) - 1) / p.strideH + 1;
        const auto wo = (p.wi + 2 * p.padW - p.dilationW * (p.x - 1) - 1) / p.strideW + 1;
        // Whether the plan @p recorder captured copies one of the case's NCHW operands.
        const auto copies = [&](NchwOperands nchw, const LogRecorderBase& recorder) {
            nchw[2] = nchw[2] && !selectedOutNchw(recorder, variant.dtype);
            return nchwNeedsTranspose(
                {{{p.n, p.c, p.hi, p.wi}, {p.k, p.c / p.groups, p.y, p.x}, {p.n, p.k, ho, wo}}},
                nchw);
        };
        for(const auto& nchw : nchwOperandCases())
        {
            SCOPED_TRACE(nchwLabel(nchw));
            bool native = false;
            {
                const auto graph = buildGraph(variant.dtype, variant.problem, nchw);
                const ScopedPluginLogCapture capture(this);
                ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {disableBenchmarkingKnob()}));
                native = selectedNativeNchw(capture.recorder(), variant.dtype);
                if(!native && copies(nchw, capture.recorder()))
                {
                    EXPECT_GT(_workspaceSize, 0)
                        << nativeNchwHint(capture.recorder(), variant.dtype)
                        << capture.recorder().getRecordedLogsAsString();
                }
                // A native instance's slack is the reduction's (reductionAbsoluteTolerance), as
                // in the per-instance native suite.
                ASSERT_NO_FATAL_FAILURE(
                    executeAndVerifyStorage(*graph,
                                            variant.dtype,
                                            seed++,
                                            native ? reductionAbsoluteTolerance(p) : 0.001F));
            }
            if(native)
            {
                SCOPED_TRACE("pinned to a copying family");
                const auto graph = buildGraph(variant.dtype, variant.problem, nchw);
                const ScopedPluginLogCapture capture(this);
                ASSERT_NO_FATAL_FAILURE(
                    buildAndCompile(*graph, {copyFamilyKnob(variant), disableBenchmarkingKnob()}));
                ASSERT_FALSE(selectedNativeNchw(capture.recorder(), variant.dtype))
                    << capture.recorder().getRecordedLogsAsString();
                if(copies(nchw, capture.recorder()))
                {
                    EXPECT_GT(_workspaceSize, 0) << capture.recorder().getRecordedLogsAsString();
                }
                ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*graph, variant.dtype, seed++));
            }
        }
    }

    /// OperandsRefuseAMissingMisalignedOrOverlappingWorkspace: an NCHW operand's NHWC copy
    /// lives in the caller's workspace, so a plan that copies one refuses to launch without
    /// a workspace, with one off 16-byte alignment, or with one over a graph tensor (the
    /// input transpose would overwrite X before reading it), before any kernel runs.
    void nchwOperandsRefuseAMissingMisalignedOrOverlappingWorkspace()
    {
        const auto& variant = GetParam();
        std::vector<KnobSetting> knobs{disableBenchmarkingKnob()};
        {
            // A native NCHW instance reads the operands as they are and copies none: the
            // unbenchmarked plan, if it selects one, must serve the graph as it is. The
            // workspace checks below then pin a copying family.
            const auto graph = buildGraph(variant.dtype, variant.problem, {true, true, true});
            const ScopedPluginLogCapture capture(this);
            ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, knobs));
            if(selectedNativeNchw(capture.recorder(), variant.dtype))
            {
                SCOPED_TRACE("native NCHW instance " + selectedKernel(capture.recorder()));
                ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(
                    *graph, variant.dtype, 83, reductionAbsoluteTolerance(variant.problem)));
                knobs.push_back(copyFamilyKnob(variant));
            }
        }
        const auto graph = buildGraph(variant.dtype, variant.problem, {true, true, true});
        const ScopedPluginLogCapture capture(this);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, knobs));
        ASSERT_FALSE(selectedNativeNchw(capture.recorder(), variant.dtype))
            << capture.recorder().getRecordedLogsAsString();
        ASSERT_GT(_workspaceSize, 0) << nativeNchwHint(capture.recorder(), variant.dtype);
        auto [serialized, serializationError] = graph->to_binary();
        ASSERT_TRUE(serializationError.is_good()) << serializationError.get_message();
        const auto wrapper
            = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper::fromSerializedBlob(
                serialized.data(), serialized.size());
        GraphTensorBundle gpu(wrapper.getTensorMap());
        auto buffers = gpu.toDeviceVariantPack();

        const auto missing = graph->execute(_handle, buffers, nullptr);
        EXPECT_NE(missing.code, ErrorCode::OK) << "a null workspace";
        void* workspace = nullptr;
        ASSERT_EQ(hipMalloc(&workspace, static_cast<size_t>(_workspaceSize) + 16), hipSuccess);
        const std::unique_ptr<void, hipError_t (*)(void*)> workspaceOwner(workspace, hipFree);
        const auto misaligned = graph->execute(_handle, buffers, static_cast<char*>(workspace) + 8);
        EXPECT_NE(misaligned.code, ErrorCode::OK) << "a workspace 8 bytes off alignment";
        EXPECT_NE(
            misaligned.err_msg.find("on NCHW operands requires a workspace aligned to 16 bytes"),
            std::string::npos)
            << misaligned.err_msg;
        const auto overlapping = graph->execute(_handle, buffers, buffers.at(1));
        EXPECT_NE(overlapping.code, ErrorCode::OK) << "a workspace over X";
        EXPECT_NE(overlapping.err_msg.find(
                      "requires a workspace that overlaps no input, filter, or output tensor"),
                  std::string::npos)
            << overlapping.err_msg;
        // The refusals launched nothing; the aligned workspace still serves the graph.
        const auto served = graph->execute(_handle, buffers, workspace);
        EXPECT_EQ(served.code, ErrorCode::OK) << served.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
    }

    /// Whether the plan build @p recorder captured selected a native NCHW instance of @p dtype
    /// (shippedNativeNchwKernelIds), which reads NCHW operands as they are and copies none
    /// (everyNativeNchwInstanceMatchesCpuReference runs each of them).
    bool selectedNativeNchw(const LogRecorderBase& recorder, DataType dtype) const
    {
        return shippedNativeNchwKernelIds(_target.descriptorPrefix, dtype)
                   .count(selectedKernel(recorder))
               != 0;
    }

    /// Whether the plan build @p recorder captured selected an NCHW-output instance of
    /// @p dtype (shippedOutNchwKernelIds), which writes an NCHW Y in place: Y takes no copy.
    bool selectedOutNchw(const LogRecorderBase& recorder, DataType dtype) const
    {
        return shippedOutNchwKernelIds(_target.descriptorPrefix, dtype)
                   .count(selectedKernel(recorder))
               != 0;
    }

    /// A kernel_family pin that keeps @p variant's graph off the native NCHW instances (their
    /// own family): implicit GEMM, or direct where no implicit-GEMM instance serves it. Its
    /// plan reads NCHW operands through NHWC copies.
    static KnobSetting copyFamilyKnob(const Variant& variant)
    {
        return kernelFamilyKnob(variant.implicitArms > 0 ? IMPLICIT_GEMM_FAMILY
                                                         : DIRECT_DEPTHWISE_FAMILY);
    }

    /// Why selectedNativeNchw said no, for a workspace check that then fails: a selected
    /// native instance missing from an empty or short id set reads as "no workspace".
    std::string nativeNchwHint(const LogRecorderBase& recorder, DataType dtype) const
    {
        const auto& ids = shippedNativeNchwKernelIds(_target.descriptorPrefix, dtype);
        return "selected kernel '" + selectedKernel(recorder) + "' is not one of the "
               + std::to_string(ids.size()) + " native NCHW " + conv_aot_common::dtypeToken(dtype)
               + " ids of the " + _target.descriptorPrefix
               + " bundle under HIPDNN_DESCRIPTOR_RUNTIME_DIR='"
               + hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_RUNTIME_DIR") + "'\n";
    }

    /// A split-C instance on an NCHW Y: the fold of its fp32 partial sums, the cast and Y's
    /// transpose run as one ConvNchwTail launch, which must give the bytes the separate fold
    /// and transpose give. Each split_c the catalog ships for a 3x3 stride-1 non-grouped conv,
    /// in both dtypes: Y checked against the reference, then against the same instance on an
    /// NHWC Y (the plain fold, no tail), element for element and bit for bit.
    void splitCFoldIntoATransposedOutputMatchesTheSeparateFold()
    {
        // 512 channels in 32-channel chunks leave every split whole chunks; Y's 25088 elements
        // and up to 8 x 25088 partial sums are within the tail's limits (planTail).
        ConvProblem problem;
        problem.n = 1;
        problem.c = 512;
        problem.k = 512;
        problem.hi = 7;
        problem.wi = 7;
        const int64_t pixels = problem.hi * problem.wi;
        unsigned int seed = 91;
        for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
        {
            for(const int64_t splitC : {int64_t{2}, int64_t{4}, int64_t{8}})
            {
                SCOPED_TRACE(std::string(dtype == DataType::HALF ? "fp16" : "bf16") + " split_c "
                             + std::to_string(splitC));
                const std::vector<KnobSetting> knobs{disableBenchmarkingKnob(),
                                                     KnobSetting("split_c", splitC)};
                const ScopedPluginLogCapture capture(this);
                auto& recorder = capture.recorder();

                const auto nhwc = buildGraph(dtype, problem);
                ASSERT_NO_FATAL_FAILURE(buildAndCompile(*nhwc, knobs));
                const auto nhwcKernel = selectedKernel(recorder);
                const auto nhwcBytes = executedOutput(*nhwc, seed);

                recorder.clearLogs();
                const auto nchw = buildGraph(dtype, problem, {false, false, true});
                ASSERT_NO_FATAL_FAILURE(buildAndCompile(*nchw, knobs));
                ASSERT_EQ(selectedKernel(recorder), nhwcKernel)
                    << recorder.getRecordedLogsAsString();
                ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*nchw, dtype, seed));
                const auto nchwBytes = executedOutput(*nchw, seed);

                ASSERT_EQ(nchwBytes.size(), nhwcBytes.size());
                size_t mismatched = 0;
                for(int64_t k = 0; k < problem.k; ++k)
                {
                    for(int64_t pixel = 0; pixel < pixels; ++pixel)
                    {
                        // Y[0, k, pixel] in NCHW is Y[0, pixel, k] in NHWC; 2-byte elements.
                        const auto at = static_cast<size_t>(2 * (k * pixels + pixel));
                        const auto from = static_cast<size_t>(2 * (pixel * problem.k + k));
                        mismatched += nchwBytes[at] != nhwcBytes[from]
                                              || nchwBytes[at + 1] != nhwcBytes[from + 1]
                                          ? 1
                                          : 0;
                    }
                }
                EXPECT_EQ(mismatched, 0U)
                    << "elements of the fused tail differ from the separate fold";
                ++seed;
            }
        }
    }

    /// A filter covering its whole unpadded NCHW X (H = Y, W = X) is planned as a 1x1 conv on
    /// C * H * W channels over the same bytes (conv_aot::fullWindowView), which changes the
    /// problem the kernels compute. On NCHW X, W and Y, dense and grouped, at stride 1 and 2
    /// (the view sets the stride to 1), on C * H * W = 147 (only width-1 loads) and on
    /// C * H * W = 50176: Y checked against the reference, and the plan checked to be the view's.
    /// The unbenchmarked plan's kernel can differ from the explicit 1x1 graph's (the trained
    /// ranker reads the graph's own extents, not the view's), so with @p pinKernel the graph is
    /// also built pinned to the 1x1 graph's kernel (its knobs), which must serve it with that
    /// graph's workspace (no NHWC copies); without, the unpinned plan's workspace must be that
    /// graph's.
    void aFullWindowConvRunsAsAOneByOneConv(bool pinKernel = true)
    {
        struct Case
        {
            const char* name;
            ConvProblem problem;
        };
        const std::vector<Case> cases{
            {"dense 7x7", {2, 32, 64, 7, 7, 7, 7, 1, 1, 0, 0, 1, 1, 1}},
            {"dense 5x5 stride 2", {2, 16, 32, 5, 5, 5, 5, 2, 2, 0, 0, 1, 1, 1}},
            {"grouped G4 3x3", {2, 32, 64, 3, 3, 3, 3, 1, 1, 0, 0, 1, 1, 4}},
            {"C3 7x7", {2, 3, 16, 7, 7, 7, 7, 1, 1, 0, 0, 1, 1, 1}},
            {"C256 14x14", {2, 256, 32, 14, 14, 14, 14, 1, 1, 0, 0, 1, 1, 1}},
        };
        // Held by name: catalog.find returns pointers into it.
        const auto catalog = conv_aot_common::readShippedCatalog(_target.descriptorPrefix);
        unsigned int seed = 131;
        for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
        {
            for(const auto& testCase : cases)
            {
                SCOPED_TRACE(std::string(dtype == DataType::HALF ? "fp16 " : "bf16 ")
                             + testCase.name);
                const auto& p = testCase.problem;
                ConvProblem view = p;
                view.c = p.c * p.hi * p.wi;
                view.k = p.k;
                view.hi = view.wi = view.y = view.x = 1;
                view.strideH = view.strideW = 1;
                const ScopedPluginLogCapture capture(this);
                auto& recorder = capture.recorder();

                const auto pointwise = buildGraph(dtype, view);
                ASSERT_NO_FATAL_FAILURE(buildAndCompile(*pointwise, {disableBenchmarkingKnob()}));
                const auto pointwiseKernel = selectedKernel(recorder);
                const auto pointwiseWorkspace = _workspaceSize;

                recorder.clearLogs();
                const auto graph = buildGraph(dtype, p, {true, true, true});
                ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {disableBenchmarkingKnob()}));
                if(!pinKernel)
                {
                    EXPECT_EQ(_workspaceSize, pointwiseWorkspace);
                }
                ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*graph, dtype, seed++));
                if(!pinKernel)
                {
                    continue;
                }

                SCOPED_TRACE("pinned to the 1x1 graph's kernel " + pointwiseKernel);
                const auto* kernel = catalog.find(pointwiseKernel);
                ASSERT_NE(kernel, nullptr)
                    << "not in the shipped " << _target.descriptorPrefix << " bundle";
                auto knobs = kernel->knobs;
                knobs.push_back(disableBenchmarkingKnob());
                recorder.clearLogs();
                const auto pinned = buildGraph(dtype, p, {true, true, true});
                ASSERT_NO_FATAL_FAILURE(buildAndCompile(*pinned, knobs));
                EXPECT_EQ(selectedKernel(recorder), pointwiseKernel)
                    << recorder.getRecordedLogsAsString();
                EXPECT_EQ(_workspaceSize, pointwiseWorkspace);
                ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*pinned, dtype, seed++));
            }
        }
    }

    /// Y of @p graph after one execute on X and W drawn from @p seed, as host bytes in the
    /// graph's own layout, run on the plan's workspace size.
    std::vector<unsigned char> executedOutput(Graph& graph, unsigned int seed)
    {
        auto [serialized, serializationError] = graph.to_binary();
        EXPECT_TRUE(serializationError.is_good()) << serializationError.get_message();
        const auto wrapper
            = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper::fromSerializedBlob(
                serialized.data(), serialized.size());
        GraphTensorBundle gpu(wrapper.getTensorMap());
        for(const auto uid : {int64_t{1}, int64_t{2}})
        {
            gpu.randomizeTensor(uid, -1.0F, 1.0F, seed + static_cast<unsigned int>(uid));
        }
        gpu.getTensor(3).fillWithSentinelValue();
        auto buffers = gpu.toDeviceVariantPack();
        void* workspace = nullptr;
        if(_workspaceSize > 0)
        {
            EXPECT_EQ(hipMalloc(&workspace, static_cast<size_t>(_workspaceSize)), hipSuccess);
            // Poisoned: a fold that read a slab before every split wrote it would show.
            EXPECT_EQ(hipMemset(workspace, 0x7B, static_cast<size_t>(_workspaceSize)), hipSuccess);
        }
        const auto result = graph.execute(_handle, buffers, workspace);
        EXPECT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        if(workspace != nullptr)
        {
            EXPECT_EQ(hipFree(workspace), hipSuccess);
        }
        EXPECT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const auto& y = gpu.getTensor(3);
        std::vector<unsigned char> bytes(y.elementSpace() * y.elementSize());
        EXPECT_EQ(hipMemcpy(bytes.data(), buffers.at(3), bytes.size(), hipMemcpyDeviceToHost),
                  hipSuccess);
        return bytes;
    }

    std::filesystem::path winnerShardPath() const
    {
        return integration::winnerShardPath(engineName(), _arch);
    }

    std::optional<ingestor::WinnerRecord> persistedRanking() const
    {
        const auto path = winnerShardPath();
        std::ifstream stream(path);
        std::string line;
        std::optional<ingestor::WinnerRecord> ranking;
        while(std::getline(stream, line))
        {
            if(const auto entry = ingestor::decodeWinnerRecordLine(line))
            {
                // Every parameterized test owns a fresh cache and benchmarks one
                // graph only. A second record here indicates leaked test state.
                EXPECT_FALSE(ranking.has_value());
                ranking = entry->second;
            }
        }
        return ranking;
    }

    // The last record line in this test's shard, key included. Later lines
    // supersede earlier ones for the same key.
    std::optional<std::pair<ingestor::WinnerKey, ingestor::WinnerRecord>>
        lastPersistedRecord() const
    {
        std::ifstream stream(winnerShardPath());
        std::string line;
        std::optional<std::pair<ingestor::WinnerKey, ingestor::WinnerRecord>> last;
        while(std::getline(stream, line))
        {
            if(auto entry = ingestor::decodeWinnerRecordLine(line))
            {
                last = std::move(entry);
            }
        }
        return last;
    }

    // Appends @p record for @p key to this test's shard through the shard's own
    // lock, as the engine's write-back does. The engine's measured record created it.
    void appendPersistedRecord(const ingestor::WinnerKey& key,
                               const ingestor::WinnerRecord& record) const
    {
        const auto path = winnerShardPath();
        ASSERT_FALSE(path.empty()) << "The engine has not written its winner shard";
        auto [shard, opened]
            = hipdnn_data_sdk::utilities::openLineStore(path, ingestor::winnerCacheVersion());
        ASSERT_EQ(opened, hipdnn_data_sdk::utilities::LineStoreStatus::OK);
        ASSERT_TRUE(shard.has_value());
        ASSERT_EQ(hipdnn_data_sdk::utilities::lockLineStore(*shard),
                  hipdnn_data_sdk::utilities::LineStoreStatus::OK);
        const auto appended = hipdnn_data_sdk::utilities::appendLine(
            *shard, ingestor::encodeWinnerRecordLine(key, record));
        hipdnn_data_sdk::utilities::unlockLineStore(*shard);
        ASSERT_EQ(appended, hipdnn_data_sdk::utilities::LineStoreStatus::OK);
    }

    // Destroying the only handle releases the plugin's engines, so the next
    // handle's engine reads this test's shard afresh instead of the ranking the
    // previous engine holds in memory.
    void recreateHandle()
    {
        ASSERT_EQ(hipdnnDestroy(_handle), HIPDNN_STATUS_SUCCESS);
        _handle = nullptr;
        ASSERT_EQ(hipdnnCreate(&_handle), HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipdnnSetStream(_handle, _stream), HIPDNN_STATUS_SUCCESS);
    }

    FwdAotTarget _target;
    // The inherited harness opens the plugin relative to the running binary. No
    // descriptor override is set: installed tests must load installed kpack archives.
    ScopedTestCacheDir _cacheDir;
    ScopedEnvironmentVariableSetter _forceBenchmarking{"HIPDNN_FORCE_BENCHMARKING", ""};
    ScopedEnvironmentVariableSetter _cacheEnabled{"HIPDNN_DISABLE_CACHE", ""};
    std::string _arch;
    /// The workspace the last buildAndCompile's plan asked for.
    int64_t _workspaceSize = 0;
};

class IntegrationGpuConvFwdAotServing : public IntegrationGpuConvFwdAotBase
{
protected:
    using IntegrationGpuConvFwdAotBase::IntegrationGpuConvFwdAotBase;

    /// Benchmarks the parameter's graph over every kernel that serves it, then serves each
    /// measured kernel in turn from a record that ranks it first. Benchmarking executes
    /// only its winner, so this is what runs every serving kernel against the reference.
    void verifyEveryServingKernel(unsigned int seed, unsigned int armSeed)
    {
        const auto& variant = GetParam();
        const ScopedPluginLogCapture capture(this);
        auto& recorder = capture.recorder();
        const std::vector<KnobSetting> knobs{enableBenchmarkingKnob()};
        const auto candidates = variant.directArms + variant.implicitArms;

        auto graph = buildGraph(variant.dtype, variant.problem);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, knobs));
        EXPECT_TRUE(recorder.hasLogContaining("will benchmark " + candidateCount(candidates)))
            << recorder.getRecordedLogsAsString();
        ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*graph, variant.dtype, seed));
        graph.reset();

        const auto measured = lastPersistedRecord();
        ASSERT_TRUE(measured) << "Benchmarking did not persist its measured ranking";
        const auto& [key, ranking] = *measured;
        ASSERT_EQ(ranking.size(), candidates);

        for(size_t arm = 0; arm < ranking.size(); ++arm)
        {
            auto pinned = ranking;
            std::rotate(pinned.begin(),
                        pinned.begin() + static_cast<std::ptrdiff_t>(arm),
                        pinned.begin() + static_cast<std::ptrdiff_t>(arm) + 1);
            ASSERT_NO_FATAL_FAILURE(appendPersistedRecord(key, pinned));
            ASSERT_NO_FATAL_FAILURE(recreateHandle());
            recorder.clearLogs();

            const auto served = buildGraph(variant.dtype, variant.problem);
            ASSERT_NO_FATAL_FAILURE(buildAndCompile(*served, knobs));
            const auto kernel = ingestor::toString(pinned.front().kernelId);
            EXPECT_TRUE(recorder.hasLogContaining("served kernel " + kernel + " at rank 0"))
                << "kernel " << arm << ": " << recorder.getRecordedLogsAsString();
            EXPECT_FALSE(recorder.hasLogContaining("will benchmark"));
            ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(
                *served, variant.dtype, armSeed + static_cast<unsigned int>(arm)));
        }
    }
};

// ---- The shipped catalog ----
//
// At full size hundreds of instances are selected for each graph, so pinning each one per
// graph is out of reach. Each graph runs (a) an unbenchmarked plan, which also checks the
// selected count of each family, (b) a fixed sample of selected instances, each pinned: the
// best few by score, then more drawn by a seeded shuffle of the dtype's whole catalog, and
// (c) a benchmarked plan under HIPDNN_INGESTOR_SHORTLIST_LIMIT. everyInstanceMatchesCpuReference
// walks a whole dtype instead, pinning each instance on the first graph it is selected for.

constexpr size_t TOP_BY_SCORE = 4;
constexpr size_t SHUFFLED_SAMPLES = 8;
constexpr size_t BENCHMARK_LIMIT = 64;

class IntegrationGpuConvFwdAotCatalog : public IntegrationGpuConvFwdAotBase
{
protected:
    using IntegrationGpuConvFwdAotBase::IntegrationGpuConvFwdAotBase;

    const std::vector<ingestor::RankedEntry>& shipped(DataType dtype, bool withPacks = false) const
    {
        return shippedCatalog(_target.descriptorPrefix, dtype, withPacks);
    }

    /// The engine's candidates for @p problem in @p dtype under @p scope, split into the
    /// instances of the dtype's catalog shards (what the graph tables count) and those of
    /// the label-carried packs, which add to them. Every other id is a failure: an
    /// enumerated kernel is a shipped kernel of the graph's dtype. Under a kernel_family
    /// @p scope, each pack candidate carries that family in its metadata, and the pack
    /// share is exactly the unscoped pack candidates of that family (so an engine whose
    /// knob filter drops or over-matches pack kernels fails here, not only the catalog's).
    struct EnumeratedCandidates
    {
        size_t catalog = 0;
        size_t packs = 0;
    };
    EnumeratedCandidates enumerateCandidates(DataType dtype,
                                             const ConvProblem& problem,
                                             const std::vector<KnobSetting>& scope = {})
    {
        EnumeratedCandidates counts;
        const auto graph = buildGraph(dtype, problem);
        const auto result = graph->build_operation_graph(_handle);
        EXPECT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        if(result.code != ErrorCode::OK)
        {
            return counts;
        }
        std::set<std::string> catalog;
        for(const auto& entry : shipped(dtype))
        {
            catalog.insert(ingestor::toString(entry.kernelId));
        }
        const auto& packs = shippedPackFamilies(_target.descriptorPrefix, dtype);
        std::optional<int64_t> family;
        for(const auto& setting : scope)
        {
            if(setting.knobId() == KERNEL_FAMILY_KNOB)
            {
                family = std::get<int64_t>(setting.value());
            }
        }
        const auto canonicalOf = [](const std::string& id) {
            return ingestor::toString(hipdnn_flatbuffers_sdk::utilities::parseUuid(id));
        };
        for(const auto& id : enumeratedKernelIds(*graph, engineId(), scope))
        {
            const auto canonical = canonicalOf(id);
            if(catalog.count(canonical) != 0)
            {
                ++counts.catalog;
                continue;
            }
            const auto pack = packs.find(canonical);
            if(pack == packs.end())
            {
                ADD_FAILURE() << "enumerated kernel " << canonical
                              << " is in no shipped catalog shard or pack of the graph's dtype";
                continue;
            }
            EXPECT_TRUE(!family || pack->second == *family)
                << "pack kernel " << canonical << " of kernel_family " << pack->second
                << " enumerated under kernel_family " << *family;
            ++counts.packs;
        }
        if(family)
        {
            size_t expected = 0;
            for(const auto& id : enumeratedKernelIds(*graph, engineId()))
            {
                const auto pack = packs.find(canonicalOf(id));
                expected += pack != packs.end() && pack->second == *family ? 1 : 0;
            }
            EXPECT_EQ(counts.packs, expected) << "pack candidates of kernel_family " << *family;
        }
        return counts;
    }

    /// The parameter's candidates under @p scope, the packs' ones included.
    size_t candidates(const std::vector<KnobSetting>& scope = {})
    {
        const auto& variant = GetParam();
        const auto enumerated = enumerateCandidates(variant.dtype, variant.problem, scope);
        return enumerated.catalog + enumerated.packs;
    }

    /// How many of the dtype's catalog instances the cold-refusal table lists: the engine
    /// drops them on 3x3 stride-1 NHWC graphs, so a graph's catalog share can fall that far
    /// below its table count.
    size_t refusedCatalogInstances(DataType dtype) const
    {
        size_t refused = 0;
        for(const auto& entry : shipped(dtype))
        {
            refused += conv_cold_refusal::refusedIds().count(ingestor::toString(entry.kernelId));
        }
        return refused;
    }

    /// Builds @p problem in @p dtype with @p knobs on a fresh handle, checks that the last
    /// persisted record of @p recordSize entries served @p kernel (any kernel when empty)
    /// out of @p candidates, and checks that kernel against the reference. Returns it.
    std::string serveFromRecord(DataType dtype,
                                const ConvProblem& problem,
                                const std::vector<KnobSetting>& knobs,
                                const std::string& kernel,
                                size_t recordSize,
                                size_t candidates,
                                unsigned int seed)
    {
        recreateHandle();
        if(HasFatalFailure())
        {
            return {};
        }
        const ScopedPluginLogCapture capture(this);
        const auto& recorder = capture.recorder();
        const auto graph = buildGraph(dtype, problem);
        buildAndCompile(*graph, knobs);
        if(HasFatalFailure())
        {
            return {};
        }
        const auto served = servedKernel(recorder);
        if(!kernel.empty())
        {
            EXPECT_EQ(served, kernel) << recorder.getRecordedLogsAsString();
        }
        EXPECT_TRUE(recorder.hasLogContaining("at rank 0 from a benchmarked record of "
                                              + std::to_string(recordSize) + " entry(s) for "
                                              + candidateCount(candidates)))
            << recorder.getRecordedLogsAsString();
        EXPECT_FALSE(recorder.hasLogContaining("will benchmark"));
        executeAndVerifyStorage(*graph, dtype, seed);
        return served;
    }

    /// serveFromRecord on the parameter's graph.
    std::string serveFromRecord(const std::vector<KnobSetting>& knobs,
                                const std::string& kernel,
                                size_t recordSize,
                                size_t candidates,
                                unsigned int seed)
    {
        const auto& variant = GetParam();
        return serveFromRecord(
            variant.dtype, variant.problem, knobs, kernel, recordSize, candidates, seed);
    }

    // (a), and the selected count of each family at full size.
    void unbenchmarkedPlanServesFromTheWholeCatalog()
    {
        const auto& variant = GetParam();
        const ScopedPluginLogCapture capture(this);
        auto& recorder = capture.recorder();
        const auto enumerated = enumerateCandidates(variant.dtype, variant.problem);
        // The catalog shards' share is the table's, less what the cold-refusal table drops;
        // the label-carried packs add the rest.
        const auto table = variant.directArms + variant.implicitArms;
        EXPECT_LE(enumerated.catalog, table);
        EXPECT_GE(enumerated.catalog + refusedCatalogInstances(variant.dtype), table);
        const auto catalog = enumerated.catalog + enumerated.packs;

        auto graph = buildGraph(variant.dtype, variant.problem);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {disableBenchmarkingKnob()}));
        EXPECT_TRUE(recorder.hasLogContaining("at rank 0 from " + candidateCount(catalog) + " ("
                                              + std::to_string(catalog)
                                              + " before knob filtering)"))
            << recorder.getRecordedLogsAsString();
        EXPECT_FALSE(selectedKernel(recorder).empty()) << recorder.getRecordedLogsAsString();
        ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*graph, variant.dtype, 53));
        graph.reset();

        for(const auto& [family, arms] : {std::pair{IMPLICIT_GEMM_FAMILY, variant.implicitArms},
                                          std::pair{DIRECT_DEPTHWISE_FAMILY, variant.directArms}})
        {
            // The family's catalog share is its table's (less the cold refusals); its pack
            // share is checked against the packs' own kernel_family by enumerateCandidates.
            const auto forcedShare
                = enumerateCandidates(variant.dtype, variant.problem, {kernelFamilyKnob(family)});
            EXPECT_LE(forcedShare.catalog, arms) << "family " << family;
            EXPECT_GE(forcedShare.catalog + refusedCatalogInstances(variant.dtype), arms)
                << "family " << family;
            const auto count = forcedShare.catalog + forcedShare.packs;
            if(count == 0)
            {
                continue;
            }
            recorder.clearLogs();
            const auto forced = buildGraph(variant.dtype, variant.problem);
            ASSERT_NO_FATAL_FAILURE(
                buildAndCompile(*forced, {kernelFamilyKnob(family), disableBenchmarkingKnob()}));
            EXPECT_TRUE(recorder.hasLogContaining("at rank 0 from " + candidateCount(count) + " ("
                                                  + std::to_string(catalog)
                                                  + " before knob filtering)"))
                << "family " << family << ": " << recorder.getRecordedLogsAsString();
        }
    }

    // (b): the best TOP_BY_SCORE instances by score, then SHUFFLED_SAMPLES drawn from every
    // selected instance, each served alone from a record and checked against the reference.
    void sampledSelectedInstancesMatchCpuReference()
    {
        const auto& variant = GetParam();
        const auto catalog = candidates();
        const std::vector<KnobSetting> knobs{enableBenchmarkingKnob()};
        std::vector<std::string> pinned;
        // A graph with fewer selected instances than TOP_BY_SCORE measures all of them.
        const auto topCount = std::min(TOP_BY_SCORE, catalog);

        // Benchmarking under a limit of TOP_BY_SCORE measures exactly the best-ranked ones.
        _candidateLimit.setValue(std::to_string(TOP_BY_SCORE));
        {
            const ScopedPluginLogCapture capture(this);
            const auto& recorder = capture.recorder();
            const auto graph = buildGraph(variant.dtype, variant.problem);
            ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, knobs));
            EXPECT_TRUE(recorder.hasLogContaining("will benchmark " + candidateCount(topCount)
                                                  + " (" + std::to_string(catalog)
                                                  + " before knob filtering)"))
                << recorder.getRecordedLogsAsString();
            ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*graph, variant.dtype, 59));
        }
        const auto measured = lastPersistedRecord();
        ASSERT_TRUE(measured) << "Benchmarking did not persist its measured ranking";
        const auto& [key, top] = *measured;
        ASSERT_EQ(top.size(), topCount);
        for(size_t arm = 0; arm < top.size(); ++arm)
        {
            auto record = top;
            std::rotate(record.begin(),
                        record.begin() + static_cast<std::ptrdiff_t>(arm),
                        record.begin() + static_cast<std::ptrdiff_t>(arm) + 1);
            ASSERT_NO_FATAL_FAILURE(appendPersistedRecord(key, record));
            const auto kernel = ingestor::toString(record.front().kernelId);
            ASSERT_NO_FATAL_FAILURE(serveFromRecord(
                knobs, kernel, topCount, topCount, 61 + static_cast<unsigned int>(arm)));
            pinned.push_back(kernel);
        }

        // A record ordering every kernel of the dtype's shards covers every candidate, so it
        // serves the first instance in its order that is selected for the graph: in a seeded
        // shuffle, a random selected instance. Instances already served move to the back.
        _candidateLimit.setValue("");
        // With the packs: a record must cover every candidate, the packs' ones included.
        auto shard = shipped(variant.dtype, true);
        ASSERT_GE(shard.size(), catalog)
            << "the shipped " << _target.arch << " shards for this dtype were not found";
        for(const auto& entry : top)
        {
            // The measured record and the shards agree on each kernel's pack and dispatch.
            ASSERT_NE(std::find_if(shard.begin(),
                                   shard.end(),
                                   [&](const auto& listed) {
                                       return listed.kernelId == entry.kernelId
                                              && listed.packId == entry.packId
                                              && listed.dispatchId == entry.dispatchId;
                                   }),
                      shard.end())
                << ingestor::toString(entry.kernelId);
        }
        std::mt19937 rng(sampleSeed(variant.name));
        for(size_t i = shard.size() - 1; i > 0; --i)
        {
            std::swap(shard[i], shard[rng() % (i + 1)]);
        }
        const auto samples = std::min(SHUFFLED_SAMPLES, catalog - std::min(catalog, TOP_BY_SCORE));
        for(size_t sample = 0; sample < samples; ++sample)
        {
            std::stable_partition(shard.begin(), shard.end(), [&](const auto& entry) {
                return std::find(pinned.begin(), pinned.end(), ingestor::toString(entry.kernelId))
                       == pinned.end();
            });
            ASSERT_NO_FATAL_FAILURE(appendPersistedRecord(key, shard));
            std::string served;
            ASSERT_NO_FATAL_FAILURE(
                served = serveFromRecord(
                    knobs, "", shard.size(), catalog, 67 + static_cast<unsigned int>(sample)));
            ASSERT_FALSE(served.empty());
            EXPECT_EQ(std::find(pinned.begin(), pinned.end(), served), pinned.end()) << served;
            pinned.push_back(served);
        }
    }

    // (c): benchmarking under HIPDNN_INGESTOR_SHORTLIST_LIMIT measures only the best-ranked
    // candidates, and its record serves the next build of the graph.
    void cappedBenchmarkMatchesCpuReference()
    {
        const auto& variant = GetParam();
        const ScopedPluginLogCapture capture(this);
        auto& recorder = capture.recorder();
        const auto catalog = candidates();
        const auto capped = std::min(BENCHMARK_LIMIT, catalog);
        _candidateLimit.setValue(std::to_string(BENCHMARK_LIMIT));

        auto graph = buildGraph(variant.dtype, variant.problem);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {enableBenchmarkingKnob()}));
        EXPECT_TRUE(recorder.hasLogContaining("will benchmark " + candidateCount(capped) + " ("
                                              + std::to_string(catalog)
                                              + " before knob filtering)"))
            << recorder.getRecordedLogsAsString();
        ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*graph, variant.dtype, 71));
        graph.reset();

        const auto ranking = persistedRanking();
        ASSERT_TRUE(ranking) << "Benchmarking did not persist its measured candidate ranking";
        ASSERT_EQ(ranking->size(), capped);
        const std::string winner = ingestor::toString(ranking->front().kernelId);
        EXPECT_TRUE(recorder.hasLogContaining("benchmarking selected kernel " + winner))
            << recorder.getRecordedLogsAsString();

        recorder.clearLogs();
        const auto recreated = buildGraph(variant.dtype, variant.problem);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*recreated, {enableBenchmarkingKnob()}));
        const auto count = std::to_string(capped);
        EXPECT_TRUE(recorder.hasLogContaining("served kernel " + winner + " at rank 0"))
            << recorder.getRecordedLogsAsString();
        EXPECT_TRUE(recorder.hasLogContaining("from a benchmarked record of " + count
                                              + " entry(s) for " + count + " candidate(s)"))
            << recorder.getRecordedLogsAsString();
        EXPECT_FALSE(recorder.hasLogContaining("will benchmark"));
        ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*recreated, variant.dtype, 73));
    }

    /// Every instance of the parameter's dtype, run once: for each of @p graphs (the
    /// parameter's dtype, with how many instances the engine selects for each), a record
    /// ordering the dtype's whole shard, the instances not yet run first, serves the first
    /// of them selected for the graph; it is checked against the reference, and the next
    /// record serves the next, until the served kernel is one already run. A graph runs at
    /// most its selected count, and together the graphs must run every shipped instance.
    void everyInstanceMatchesCpuReference(const std::vector<Variant>& graphs)
    {
        const auto& variant = GetParam();
        auto shard = shipped(variant.dtype);
        ASSERT_FALSE(shard.empty())
            << "the shipped " << _target.arch << " shards for this dtype were not found";
        const std::vector<KnobSetting> knobs{enableBenchmarkingKnob()};
        std::set<std::string> pinned;
        unsigned int seed = 101;
        for(const auto& graph : graphs)
        {
            SCOPED_TRACE(graph.name);
            ASSERT_EQ(graph.dtype, variant.dtype);
            const auto selected = graph.directArms + graph.implicitArms;
            // Benchmarking one candidate writes the graph's record key.
            _candidateLimit.setValue("1");
            {
                const auto measuredGraph = buildGraph(graph.dtype, graph.problem);
                ASSERT_NO_FATAL_FAILURE(buildAndCompile(*measuredGraph, knobs));
                ASSERT_NO_FATAL_FAILURE(
                    executeAndVerifyStorage(*measuredGraph, graph.dtype, seed++));
            }
            _candidateLimit.setValue("");
            const auto measured = lastPersistedRecord();
            ASSERT_TRUE(measured) << "Benchmarking did not persist its measured ranking";
            const auto key = measured->first;
            size_t ran = 0;
            for(size_t step = 0; step <= selected; ++step)
            {
                std::stable_partition(shard.begin(), shard.end(), [&](const auto& entry) {
                    return pinned.count(ingestor::toString(entry.kernelId)) == 0;
                });
                ASSERT_NO_FATAL_FAILURE(appendPersistedRecord(key, shard));
                std::string served;
                ASSERT_NO_FATAL_FAILURE(
                    served = serveFromRecord(
                        graph.dtype, graph.problem, knobs, "", shard.size(), selected, seed++));
                ASSERT_FALSE(served.empty());
                if(!pinned.insert(served).second)
                {
                    break;
                }
                ++ran;
            }
            // A graph whose instances all ran before runs none here.
            EXPECT_LE(ran, selected);
        }
        EXPECT_EQ(pinned.size(), shard.size())
            << shard.size() - std::min(shard.size(), pinned.size())
            << " shipped instance(s) never ran";
        std::cout << "[ conv fwd ] " << variant.name << ": " << pinned.size() << " of "
                  << shard.size() << " instances ran against the CPU reference\n";
    }

    /// Every native NCHW instance of @p dtype (single-launch and split-C) is pinned by its
    /// knobs on NCHW graphs of its own geometry, X and Y NCHW with W stored KCYX and then
    /// KYXC, until one serves it: the engine must select exactly that instance and its Y
    /// must match the reference. Every native instance must serve at least once. A dtype
    /// without native instances skips.
    void everyNativeNchwInstanceMatchesCpuReference(DataType dtype)
    {
        const auto catalog = conv_aot_common::readShippedCatalog(_target.descriptorPrefix);
        ASSERT_FALSE(catalog.kernels.empty()) << "the shipped forward bundle was not found";
        const auto natives = conv_aot_common::nativeNchwKernels(catalog, dtype);
        if(natives.empty())
        {
            GTEST_SKIP() << "no native NCHW instance of " << conv_aot_common::dtypeToken(dtype);
        }

        // Channel classes (C, K, groups) the native kernels specialise for: dense, grouped and
        // depthwise, channel counts a multiple of the chunk, of 8 only or of neither, and deep
        // ones for split-C; input widths a multiple of 8 or not (the forward kernels' W tail).
        const std::vector<std::array<int64_t, 3>> channels{
            {64, 64, 1},   {64, 40, 1},   {48, 36, 1},   {32, 24, 1},   {3, 16, 1},  {256, 64, 1},
            {512, 64, 1},  {64, 256, 1},  {64, 64, 2},   {64, 64, 4},   {48, 48, 2}, {128, 128, 2},
            {256, 256, 2}, {512, 512, 2}, {128, 128, 1}, {256, 256, 1}, {36, 64, 1}, {20, 64, 1},
            {12, 32, 1},   {64, 64, 64},  {32, 32, 32}};
        // The input extent whose output extent is @p out.
        const auto extent
            = [](int64_t out, int64_t filter, int64_t stride, int64_t pad, int64_t dilation) {
                  return (out - 1) * stride + dilation * (filter - 1) + 1 - 2 * pad;
              };
        const ScopedPluginLogCapture capture(this);
        std::shared_ptr<Graph> built;
        const auto build
            = [&](const conv_aot_common::CatalogKernel& kernel,
                  const conv_aot_common::NativeNchwGraph& graph) -> std::optional<std::string> {
            const ConvProblem problem{
                2,
                graph.c,
                graph.k,
                extent(12, kernel.filterH, kernel.strideH, kernel.padH, kernel.dilationH),
                graph.width,
                kernel.filterH,
                kernel.filterW,
                kernel.strideH,
                kernel.strideW,
                kernel.padH,
                kernel.padW,
                kernel.dilationH,
                kernel.dilationW,
                graph.groups};
            if(problem.hi < 1
               || problem.wi + 2 * problem.padW < problem.dilationW * (problem.x - 1) + 1)
            {
                return std::nullopt;
            }
            built = buildGraph(dtype, problem, graph.storage);
            auto knobs = kernel.knobs;
            knobs.push_back(disableBenchmarkingKnob());
            return tryBuild(*built, knobs);
        };
        const auto run = [&](unsigned int seed) {
            ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*built, dtype, seed));
        };
        conv_aot_common::everyNativeNchwInstanceServes(
            natives,
            channels,
            capture.recorder(),
            "[ conv fwd ] " + conv_aot_common::dtypeToken(dtype) + ": ",
            build,
            run);
    }

    hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter _candidateLimit{
        hipdnn_plugin_sdk::INGESTOR_SHORTLIST_LIMIT_ENV_NAME, ""};
};

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration::conv_fwd_aot_test

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
