// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/SdpaGraphMutators.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "ConfigHelpers.hpp"
#include "GraphTest.hpp"
#include "asm_fmha_v3_fwd_configs.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "core/Settings.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaFwdPlan.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaFwdPlanBuilder.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaPlanUtils.hpp"
#include "hip_kernel_provider_common/HipDeviceUtils.hpp"
#include "hip_kernel_provider_common/SdpaConfigEnumerations.hpp"
#include "tests/engines/asm_sdpa_engine/DeprecatedCausalMaskCases.hpp"
#include "tests/engines/asm_sdpa_engine/SdpaAttnScaleCases.hpp"
#include "tests/engines/asm_sdpa_engine/SdpaFwdUnservedAttributeCases.hpp"
#include "tests/engines/asm_sdpa_engine/SdpaSinkTokenGraph.hpp"
#include "tests/engines/asm_sdpa_engine/SdpaTestArchive.hpp"

#include <hip/hip_runtime.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <optional>
#include <utility>

namespace asm_sdpa_engine
{
namespace
{
namespace sdpa = hipdnn_test_sdk::utilities::sdpa;

using hipdnn_flatbuffers_sdk::data_objects::GraphT;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;
using hipdnn_test_sdk::utilities::CuSeqLenSides;

TensorAttributesT& findTensorByUid(GraphT& graph, int64_t uid)
{
    for(const auto& tensor : graph.tensors)
    {
        if(tensor->uid == uid)
        {
            return *tensor;
        }
    }
    throw std::runtime_error("No tensor with uid " + std::to_string(uid));
}

int64_t maxTensorUid(const GraphT& graph)
{
    int64_t maxUid = 0;
    for(const auto& tensor : graph.tensors)
    {
        maxUid = std::max(maxUid, tensor->uid);
    }
    return maxUid;
}

void removeTensor(GraphT& graph, const std::string& name)
{
    auto& tensors = graph.tensors;
    tensors.erase(std::remove_if(tensors.begin(),
                                 tensors.end(),
                                 [&](const auto& tensor) { return tensor->name == name; }),
                  tensors.end());
}

class TestSdpaFwdPlanBuilder : public ::testing::Test
{
protected:
    SdpaFwdPlanBuilder _planBuilder;
    Handle _handle;
};

// Every vendored forward kernel accepts the block it is launched with, so the
// launch-limit decline is driven by reporting a smaller limit for each kernel.
class SdpaFwdPlanBuilderWithMaxThreads : public SdpaFwdPlanBuilder
{
public:
    explicit SdpaFwdPlanBuilderWithMaxThreads(unsigned int maxThreads)
        : _maxThreads(maxThreads)
    {
    }

protected:
    unsigned int maxThreadsPerBlock(const fmha_v3_fwdConfig& /*config*/) const override
    {
        return _maxThreads;
    }

private:
    unsigned int _maxThreads;
};

// What the builder last asked SdpaModuleCache::load for.
struct SdpaLoadRequest
{
    std::string tocKey;
    std::string arch;
    std::string funcName;
};

SdpaLoadRequest& lastSdpaLoadRequest()
{
    static SdpaLoadRequest s_request;
    return s_request;
}

// Records the request and refuses it, as a code object HIP cannot load would.
CachedModule refuseSdpaModule(const std::string& tocKey,
                              const std::string& arch,
                              int /*deviceOrdinal*/,
                              const char* funcName)
{
    lastSdpaLoadRequest() = {tocKey, arch, funcName};
    return nullptr;
}

// Records the request and returns a module that is never launched.
CachedModule stubSdpaModule(const std::string& tocKey,
                            const std::string& arch,
                            int /*deviceOrdinal*/,
                            const char* funcName)
{
    lastSdpaLoadRequest() = {tocKey, arch, funcName};
    return std::make_shared<HipModuleGuard>();
}

// Swaps the loader and empties the builder's module cache on entry and exit, so no
// module cached before answers the lookup and no stub outlives the test in the cache.
// Also forgets the last recorded request, so no earlier run's fields are read as this one's.
class ScopedSdpaModuleLoader
{
public:
    explicit ScopedSdpaModuleLoader(SdpaModuleLoader loader)
        : _previous(std::exchange(sdpaModuleLoaderForTesting(), loader))
    {
        SdpaFwdPlanBuilder::moduleCache().clear();
        lastSdpaLoadRequest() = {};
    }
    ~ScopedSdpaModuleLoader()
    {
        sdpaModuleLoaderForTesting() = _previous;
        SdpaFwdPlanBuilder::moduleCache().clear();
    }
    ScopedSdpaModuleLoader(const ScopedSdpaModuleLoader&) = delete;
    ScopedSdpaModuleLoader& operator=(const ScopedSdpaModuleLoader&) = delete;
    ScopedSdpaModuleLoader(ScopedSdpaModuleLoader&&) = delete;
    ScopedSdpaModuleLoader& operator=(ScopedSdpaModuleLoader&&) = delete;

private:
    SdpaModuleLoader _previous;
};

// Answers isApplicable's device query with a fixed architecture, so the applicability
// rules of each served architecture run on any host, with or without a GPU.
class SdpaFwdPlanBuilderForArch : public SdpaFwdPlanBuilder
{
public:
    explicit SdpaFwdPlanBuilderForArch(std::string arch)
        : _arch(std::move(arch))
    {
    }

protected:
    std::optional<std::string> deviceArch(const Handle& /*handle*/) const override
    {
        return _arch;
    }

private:
    std::string _arch;
};

// Applicability tests that need no device: the parameter is the architecture the builder
// answers for. They run in CPU-only CI, where the device tests skip.
class TestSdpaFwdPlanBuilderOnArch : public ::testing::TestWithParam<std::string>
{
protected:
    SdpaFwdPlanBuilderForArch _planBuilder{GetParam()};
    Handle _handle;
};

// No instance prefix, so the `TestSdpaFwd*` filters the validation steps use select them.
INSTANTIATE_TEST_SUITE_P(,
                         TestSdpaFwdPlanBuilderOnArch,
                         ::testing::Values("gfx942", "gfx950"),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             return info.param;
                         });

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableReturnsFalseForNonSdpaGraph)
{
    // Create a batchnorm inference graph - this does not use SDPA attributes
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graphWrapper));
}

auto createSdpaFwdGraph(const std::vector<int64_t>& qDims = {4, 8, 256, 128},
                        const std::vector<int64_t>& vDims = {4, 8, 256, 128},
                        hipdnn_flatbuffers_sdk::data_objects::DataType inputType
                        = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
                        hipdnn_flatbuffers_sdk::data_objects::DataType computeType
                        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                        bool withAttnMask = false,
                        bool withScale = false,
                        bool withStats = false,
                        bool alibiMask = false,
                        bool paddingMask = false,
                        bool causalMask = false,
                        bool overrideShapeEnabled = false,
                        hipdnn_flatbuffers_sdk::data_objects::DataType mmaCoreMode
                        = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET)
{
    if(qDims.size() != 4 || vDims.size() != 4)
    {
        throw std::runtime_error("Q, K and V tensors must have a dimension of 4");
    }
    const std::vector<int64_t> kDims = {qDims[0], vDims[1], vDims[2], qDims[3]};
    const std::vector<int64_t> oDims = {qDims[0], qDims[1], qDims[2], vDims[3]};

    return hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(
        qDims,
        hipdnn_data_sdk::utilities::generateStrides(qDims),
        kDims,
        hipdnn_data_sdk::utilities::generateStrides(kDims),
        vDims,
        hipdnn_data_sdk::utilities::generateStrides(vDims),
        oDims,
        hipdnn_data_sdk::utilities::generateStrides(oDims),
        inputType,
        computeType,
        withAttnMask,
        withScale,
        withStats,
        alibiMask,
        paddingMask,
        causalMask,
        overrideShapeEnabled,
        mmaCoreMode);
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableReturnsFalseForOverrideShapeEnabledGraph)
{
    const auto builder
        = createSdpaFwdGraph({4, 8, 256, 128},
                             {4, 8, 256, 128},
                             hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
                             hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                             false,
                             false,
                             false,
                             false,
                             false,
                             false,
                             /*overrideShapeEnabled=*/true);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graphWrapper));
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableAvailableKernels)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());

    for(const auto& test : getCompatibleGraphsForArch(deviceString, cfg_fmha_fwd))
    {
        EXPECT_TRUE(_planBuilder.isApplicable(_handle, test.graphWrapper())) << test.message;
    }
}

// Whether the registry has the row a batch-mode causal bf16 hd128 graph runs on for archId:
// the bottom-right causal batch row, at the RTNE (0) conversion getBf16ConvertMode asks
// for with bf16. Top-left causal graphs with S_q == S_kv run on it too.
bool hasBatchCausalBf16Hd128Row(const std::string& archId)
{
    return !fwdKernelNameKey(archId,
                             "bf16",
                             128,
                             128,
                             plan_utils::MaskType::BOTTOM_RIGHT_CAUSAL,
                             hip_kernel_provider_common::RoundingMode::RTNE,
                             hip_kernel_provider_common::BatchMode::BATCH)
                .empty();
}

// The gfx942 fp8 hd128 batch-mode row a graph with kernel mask `mask` runs on (fp8 rows
// ship with RTNA, bf16_cvt 1), or nullptr.
const fmha_v3_fwdConfig* findGfx942Fp8Hd128BatchRow(plan_utils::MaskType mask)
{
    const std::string key = fwdKernelNameKey("gfx942",
                                             "fp8bf16",
                                             128,
                                             128,
                                             mask,
                                             hip_kernel_provider_common::RoundingMode::RTNA,
                                             hip_kernel_provider_common::BatchMode::BATCH);
    return key.empty() ? nullptr : &cfg_fmha_fwd.at(key);
}

TEST_P(TestSdpaFwdPlanBuilderOnArch, IsApplicableSdpaVariations)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    const std::string& deviceString = GetParam();

    // causal_mask is top-left. At S_q == S_kv the engine serves it, stats included, with
    // the bottom-right causal batch row when the registry has one for this arch.
    const bool servesBatchCausal = hasBatchCausalBf16Hd128Row(deviceString);
    const std::vector<std::pair<GraphTest, bool>> applicabilityTests = {
        {GraphTest{createSdpaFwdGraph(), "Valid test with q head dim 128"}, true},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 192}), "Valid test with q head dim 192"}, true},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 100}), "Final dimension not 128"}, false},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 128}, {4, 8, 256, 128}, DataType::HALF),
                   "Half precision tensor data type"},
         false},
        {GraphTest{
             createSdpaFwdGraph(
                 {4, 8, 256, 128}, {4, 8, 256, 128}, DataType::BFLOAT16, DataType::FLOAT, true),
             "attn_mask = true"},
         false},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 128},
                                      {4, 8, 256, 128},
                                      DataType::BFLOAT16,
                                      DataType::FLOAT,
                                      false,
                                      true),
                   "scale = true"},
         true},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 128},
                                      {4, 8, 256, 128},
                                      DataType::BFLOAT16,
                                      DataType::FLOAT,
                                      false,
                                      false,
                                      true),
                   "withStats = true"},
         true},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 128},
                                      {4, 8, 256, 128},
                                      DataType::BFLOAT16,
                                      DataType::FLOAT,
                                      false,
                                      true,
                                      false,
                                      true),
                   "alibi_mask = true"},
         false},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 128},
                                      {4, 8, 256, 128},
                                      DataType::BFLOAT16,
                                      DataType::FLOAT,
                                      false,
                                      true,
                                      false,
                                      false,
                                      true),
                   "padding_mask = true"},
         false},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 128},
                                      {4, 8, 256, 128},
                                      DataType::BFLOAT16,
                                      DataType::FLOAT,
                                      false,
                                      true,
                                      false,
                                      false,
                                      false,
                                      true),
                   "causal_mask = true"},
         servesBatchCausal},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 128},
                                      {4, 8, 256, 128},
                                      DataType::BFLOAT16,
                                      DataType::FLOAT,
                                      false,
                                      true,
                                      true,
                                      false,
                                      false,
                                      true),
                   "causal_mask = true, withStats = true"},
         servesBatchCausal},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 128},
                                      {4, 8, 512, 128},
                                      DataType::BFLOAT16,
                                      DataType::FLOAT,
                                      false,
                                      true,
                                      false,
                                      false,
                                      false,
                                      true),
                   "causal_mask = true (top-left) with S_q != S_kv"},
         false},
        {GraphTest{createSdpaFwdGraph({4, 8, 256, 128},
                                      {4, 8, 256, 128},
                                      DataType::BFLOAT16,
                                      DataType::BFLOAT16,
                                      false,
                                      true),
                   "compute_data_type != FLOAT"},
         false}};

    for(const auto& [test, applicability] : applicabilityTests)
    {
        EXPECT_EQ(_planBuilder.isApplicable(_handle, test.graphWrapper()), applicability)
            << test.message;
    }
}

// A virtual or pass-by-value operand has no device buffer, and execute needs a pointer for every
// operand. The builder checks them in one data-driven loop, so cover every entry: dropping one
// must fail here.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsOperandThatIsNotADeviceTensor)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    const GraphTest control{createSdpaFwdGraph(), "unmodified graph"};
    ASSERT_TRUE(_planBuilder.isApplicable(_handle, control.graphWrapper()));

    const std::vector<std::pair<std::string, std::function<void(TensorAttributesT&)>>> mutations
        = {{"virtual", [](TensorAttributesT& tensor) { tensor.virtual_ = true; }},
           {"pass-by-value",
            [](TensorAttributesT& tensor) { tensor.is_runtime_pass_by_value = true; }}};
    for(const char* name : {"q", "k", "v", "o"})
    {
        for(const auto& entry : mutations)
        {
            const std::string& mutationName = entry.first;
            const auto& mutation = entry.second;
            SCOPED_TRACE(mutationName + " " + name);
            const GraphTest test{
                mutateGraph(createSdpaFwdGraph(),
                            [&](GraphT& graph) { mutation(findTensor(graph, name)); }),
                mutationName + " " + name};
            EXPECT_FALSE(_planBuilder.isApplicable(_handle, test.graphWrapper()));
        }
    }
}

// A node that references a tensor UID the graph does not define must decline, not throw
// std::out_of_range out of isApplicable.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableDeclinesOperandUidMissingFromGraph)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    const GraphTest control{createSdpaFwdGraph(), "unmodified graph"};
    ASSERT_TRUE(_planBuilder.isApplicable(_handle, control.graphWrapper()));

    for(const auto& entry : {std::pair{"q", &SdpaAttributesT::q_tensor_uid},
                             std::pair{"k", &SdpaAttributesT::k_tensor_uid},
                             std::pair{"v", &SdpaAttributesT::v_tensor_uid},
                             std::pair{"o", &SdpaAttributesT::o_tensor_uid}})
    {
        const std::string name = std::string("missing ") + entry.first;
        const auto uidField = entry.second;
        SCOPED_TRACE(name);
        const GraphTest test{
            mutateGraph(createSdpaFwdGraph(),
                        [uidField](GraphT& graph) {
                            graph.nodes.front()->attributes.AsSdpaAttributes()->*uidField
                                = maxTensorUid(graph) + 1;
                        }),
            name};
        EXPECT_FALSE(_planBuilder.isApplicable(_handle, test.graphWrapper()));
    }
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableBf16MmaCoreModePolicy)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // HALF is cuDNN's 16-bit MMA path; BFLOAT16 is accepted as its equivalent.
    const std::vector<std::pair<DataType, bool>> policy = {
        {DataType::UNSET, true},
        {DataType::HALF, true},
        {DataType::BFLOAT16, true},
        {DataType::FLOAT, false},
        {DataType::FP8_E4M3, false},
        {DataType::FP8_E5M2, false},
        {DataType::FP8_E8M0, false},
        {DataType::FP8_E4M3_FNUZ, false},
        {DataType::FP8_E5M2_FNUZ, false},
    };

    for(const auto& [mode, accepted] : policy)
    {
        const auto builder = createSdpaFwdGraph({4, 8, 256, 128},
                                                {4, 8, 256, 128},
                                                DataType::BFLOAT16,
                                                DataType::FLOAT,
                                                false,
                                                false,
                                                false,
                                                false,
                                                false,
                                                false,
                                                false,
                                                mode);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_EQ(_planBuilder.isApplicable(_handle, graph), accepted)
            << "bf16 inputs, mma_core_mode = " << EnumNameDataType(mode);
    }
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableAlignment)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    const GraphTest aligned{createSdpaFwdGraph(), "All tensors 16-byte aligned"};
    EXPECT_TRUE(_planBuilder.isApplicable(_handle, aligned.graphWrapper())) << aligned.message;
}

// The decline sits exactly at the block each kernel is launched with: 256 threads
// for hd192x128 kernels and the group-mode bf16 hd256/gfx950 kernel, 512 for the others.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableDeclinesKernelBelowLaunchBlock)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    for(const auto& config : getConfigsForArch(deviceString, cfg_fmha_fwd))
    {
        const GraphTest test{configToCompatibleGraph(config), config.co_name};
        const unsigned int blockDimX = fwdConfigBlockDimX(config);
        EXPECT_TRUE(
            SdpaFwdPlanBuilderWithMaxThreads(blockDimX).isApplicable(_handle, test.graphWrapper()))
            << test.message;
        EXPECT_FALSE(SdpaFwdPlanBuilderWithMaxThreads(blockDimX - 1U)
                         .isApplicable(_handle, test.graphWrapper()))
            << test.message;
    }
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableReturnsFalseForNon16ByteAlignment)
{
    const GraphTest misaligned{
        hipdnn_test_sdk::utilities::makeGraphWithTensorAlignment(createSdpaFwdGraph(), 8),
        "Q aligned to 8 bytes"};
    EXPECT_FALSE(_planBuilder.isApplicable(_handle, misaligned.graphWrapper()))
        << misaligned.message;
}

// =============================================================================
// Ragged tensors / group mode
// =============================================================================

auto createBshdSdpaFwdGraph(const std::vector<int64_t>& qDims = {4, 8, 256, 128},
                            const std::vector<int64_t>& vDims = {4, 8, 256, 128},
                            bool withStats = false,
                            bool paddingMask = false,
                            CuSeqLenSides cuSeqLenSides = CuSeqLenSides::NONE)
{
    const std::vector<int64_t> kDims = {qDims[0], vDims[1], vDims[2], qDims[3]};
    const std::vector<int64_t> oDims = {qDims[0], qDims[1], qDims[2], vDims[3]};
    const std::vector<int64_t> bshd = {3, 1, 2, 0};

    return hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(
        qDims,
        hipdnn_data_sdk::utilities::generateStrides(qDims, bshd),
        kDims,
        hipdnn_data_sdk::utilities::generateStrides(kDims, bshd),
        vDims,
        hipdnn_data_sdk::utilities::generateStrides(vDims, bshd),
        oDims,
        hipdnn_data_sdk::utilities::generateStrides(oDims, bshd),
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        /*withAttnMask=*/false,
        /*withScale=*/false,
        withStats,
        /*alibiMask=*/false,
        paddingMask,
        /*causalMask=*/false,
        /*overrideShapeEnabled=*/false,
        hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET,
        cuSeqLenSides);
}

auto createRaggedBshdSdpaFwdGraph(const std::vector<int64_t>& qDims = {4, 8, 256, 128},
                                  const std::vector<int64_t>& vDims = {4, 8, 256, 128},
                                  bool withStats = false,
                                  bool paddingMask = false,
                                  CuSeqLenSides cuSeqLenSides = CuSeqLenSides::NONE)
{
    return sdpa::withRaggedTensors(
        createBshdSdpaFwdGraph(qDims, vDims, withStats, paddingMask, cuSeqLenSides),
        {"q", "k", "v", "o"});
}

// A group-mode graph that gives the per-batch logical lengths as cu_seq_len_q/kv, with the
// padding_mask the frontend pairs them with.
auto createRaggedCuSeqLenSdpaFwdGraph()
{
    return createRaggedBshdSdpaFwdGraph({4, 8, 256, 128},
                                        {4, 8, 256, 128},
                                        /*withStats=*/false,
                                        /*paddingMask=*/true,
                                        CuSeqLenSides::BOTH);
}

// Requests the bottom-right causal band (left bound unbounded, right bound 0) that the
// causal registry rows serve.
flatbuffers::FlatBufferBuilder withBottomRightCausalMask(flatbuffers::FlatBufferBuilder&& builder)
{
    return mutateGraph(std::move(builder), [](GraphT& graph) {
        auto* attrs = graph.nodes.front()->attributes.AsSdpaAttributes();
        attrs->right_bound = 0;
        attrs->diagonal_alignment
            = hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    });
}

// Requests the top-left causal band (left bound unbounded, right bound 0).
flatbuffers::FlatBufferBuilder withTopLeftCausalMask(flatbuffers::FlatBufferBuilder&& builder)
{
    return mutateGraph(std::move(builder), [](GraphT& graph) {
        auto* attrs = graph.nodes.front()->attributes.AsSdpaAttributes();
        attrs->right_bound = 0;
        attrs->diagonal_alignment
            = hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::TOP_LEFT;
    });
}

// Points K and V at the Q/O ragged offset tensor, so both sides read their per-batch lengths
// from one table.
flatbuffers::FlatBufferBuilder withSharedRaggedOffset(flatbuffers::FlatBufferBuilder&& builder)
{
    return mutateGraph(std::move(builder), [](GraphT& graph) {
        const auto qoOffsetUid = findTensor(graph, "q").ragged_offset_tensor_uid;
        findTensor(graph, "k").ragged_offset_tensor_uid = qoOffsetUid;
        findTensor(graph, "v").ragged_offset_tensor_uid = qoOffsetUid;
        removeTensor(graph, "kv_ragged_offset");
    });
}

// Points cu_seq_len_kv at the cu_seq_len_q tensor, so both sides read their per-batch
// logical lengths from one table.
flatbuffers::FlatBufferBuilder withSharedCuSeqLen(flatbuffers::FlatBufferBuilder&& builder)
{
    return mutateGraph(std::move(builder), [](GraphT& graph) {
        auto* attrs = graph.nodes.front()->attributes.AsSdpaAttributes();
        attrs->cu_seq_len_kv_tensor_uid = attrs->cu_seq_len_q_tensor_uid;
        removeTensor(graph, "cu_seq_len_kv");
    });
}

// Lays out the stats tensor of a group-mode graph as AITER's head-major [H, total_q] LSE:
// ragged on the Q/O offset tensor in token units, so element (b, h, s) sits at
// offset[b] + h * total_q + s.
flatbuffers::FlatBufferBuilder withHeadMajorRaggedStats(flatbuffers::FlatBufferBuilder&& builder)
{
    return mutateGraph(std::move(builder), [](GraphT& graph) {
        const auto& q = findTensor(graph, "q");
        auto& stats = findTensor(graph, "stats");
        const int64_t seqLenQ = q.dims[2];
        stats.strides = {seqLenQ, q.dims[0] * seqLenQ, 1, 1};
        stats.ragged_offset_tensor_uid = q.ragged_offset_tensor_uid;
        stats.ragged_offset_multiplier = 1;
    });
}

TEST_P(TestSdpaFwdPlanBuilderOnArch, IsApplicableRaggedVariations)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    const std::vector<std::pair<GraphTest, bool>> applicabilityTests = {
        {GraphTest{createRaggedBshdSdpaFwdGraph(), "All of Q, K, V, O ragged -> group mode"}, true},
        {GraphTest{createRaggedBshdSdpaFwdGraph({4, 8, 256, 192}, {4, 8, 256, 128}),
                   "Group mode with q head dim 192 and v head dim 128"},
         true},
        {GraphTest{sdpa::withRaggedTensors(createSdpaFwdGraph(), {"q", "k", "v"}),
                   "Q, K, V ragged but not O"},
         false},
        {GraphTest{sdpa::withRaggedTensors(createSdpaFwdGraph(), {"q"}), "Only Q ragged"}, false},
        {GraphTest{sdpa::withRaggedTensors(createSdpaFwdGraph(), {"k", "v", "o"}),
                   "K, V, O ragged but not Q"},
         false},
        // Both archs have a group-mode bottom-right causal bf16 hd128 row. A top-left causal
        // mask runs on it only when the Q and K/V per-batch lengths come from one table,
        // where the two masks agree; equal maximum lengths are not enough. The cu_seq_len
        // tensors, when the graph has them, are the length tables instead of the offsets.
        {GraphTest{withBottomRightCausalMask(createRaggedBshdSdpaFwdGraph()),
                   "Group mode bottom-right causal (baseline for the top-left cases)"},
         true},
        {GraphTest{withTopLeftCausalMask(createRaggedBshdSdpaFwdGraph()),
                   "Group mode top-left causal with separate Q/O and K/V offset tensors"},
         false},
        {GraphTest{withTopLeftCausalMask(withSharedRaggedOffset(createRaggedBshdSdpaFwdGraph())),
                   "Group mode top-left causal with one offset tensor for Q, K, V and O"},
         true},
        {GraphTest{withTopLeftCausalMask(withSharedCuSeqLen(createRaggedCuSeqLenSdpaFwdGraph())),
                   "Group mode top-left causal with one cu_seq_len tensor for both sides"},
         true},
        {GraphTest{
             withTopLeftCausalMask(withSharedRaggedOffset(createRaggedCuSeqLenSdpaFwdGraph())),
             "Group mode top-left causal with one offset tensor but separate "
             "cu_seq_len_q/kv"},
         false}};

    for(const auto& [test, applicability] : applicabilityTests)
    {
        EXPECT_EQ(_planBuilder.isApplicable(_handle, test.graphWrapper()), applicability)
            << test.message;
    }
}

// The gfx950 bf16 hd256 kernels are group-mode only and index K/V by the query head, so
// GQA/MQA declines for head dim 256, with or without a causal mask, while it stays
// accepted for head dim 128.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableGfx950Hd256DeclinesGqa)
{
    SKIP_IF_NO_DEVICES();
    if(hip_kernel_provider_common::getDeviceString(_handle.getStream()) != "gfx950")
    {
        GTEST_SKIP() << "head dim 256 forward kernels are gfx950-only";
    }

    const std::vector<std::pair<GraphTest, bool>> applicabilityTests
        = {{GraphTest{createRaggedBshdSdpaFwdGraph({4, 8, 256, 256}, {4, 8, 256, 256}),
                      "Group mode hd256 with equal head counts"},
            true},
           {GraphTest{withBottomRightCausalMask(
                          createRaggedBshdSdpaFwdGraph({4, 8, 256, 256}, {4, 8, 256, 256})),
                      "Causal group mode hd256 with equal head counts"},
            true},
           {GraphTest{withBottomRightCausalMask(
                          createRaggedBshdSdpaFwdGraph({4, 8, 256, 256}, {4, 2, 256, 256})),
                      "Causal group mode hd256 with GQA"},
            false},
           {GraphTest{createRaggedBshdSdpaFwdGraph({4, 8, 256, 256}, {4, 2, 256, 256}),
                      "Group mode hd256 with GQA"},
            false},
           {GraphTest{createRaggedBshdSdpaFwdGraph({4, 8, 256, 256}, {4, 1, 256, 256}),
                      "Group mode hd256 with MQA"},
            false},
           {GraphTest{createRaggedBshdSdpaFwdGraph({4, 8, 256, 128}, {4, 2, 256, 128}),
                      "Group mode hd128 with GQA"},
            true},
           {GraphTest{createBshdSdpaFwdGraph({4, 8, 256, 256}, {4, 8, 256, 256}),
                      "Batch mode hd256 has no kernel"},
            false}};

    for(const auto& [test, applicability] : applicabilityTests)
    {
        EXPECT_EQ(_planBuilder.isApplicable(_handle, test.graphWrapper()), applicability)
            << test.message;
    }
}

TEST_P(TestSdpaFwdPlanBuilderOnArch, IsApplicableRaggedOffsetContract)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    const auto withMultiplier = [](const std::string& name, int64_t multiplier) {
        return mutateGraph(createRaggedBshdSdpaFwdGraph(), [&](GraphT& graph) {
            findTensor(graph, name).ragged_offset_multiplier = multiplier;
        });
    };
    const auto withOwnOffset = [](const std::string& name) {
        return mutateGraph(createRaggedBshdSdpaFwdGraph(), [&](GraphT& graph) {
            auto& tensor = findTensor(graph, name);
            auto offset = std::make_unique<TensorAttributesT>(
                findTensorByUid(graph, tensor.ragged_offset_tensor_uid.value()));
            offset->uid = maxTensorUid(graph) + 1;
            offset->name = name + "_own_ragged_offset";
            tensor.ragged_offset_tensor_uid = offset->uid;
            graph.tensors.push_back(std::move(offset));
        });
    };

    // Mutates one ragged offset tensor of an otherwise valid group-mode graph.
    const auto withOffset
        = [](const std::string& offsetName, const std::function<void(TensorAttributesT&)>& mutate) {
              return mutateGraph(createRaggedBshdSdpaFwdGraph(),
                                 [&](GraphT& graph) { mutate(findTensor(graph, offsetName)); });
          };

    std::vector<std::pair<GraphTest, bool>> applicabilityTests
        = {{GraphTest{createRaggedBshdSdpaFwdGraph(), "Baseline group mode"}, true},
           {GraphTest{withMultiplier("q", 1), "Q multiplier 1 (element-unit offsets)"}, false},
           {GraphTest{withMultiplier("q", 128), "Q multiplier != Q sequence stride"}, false},
           {GraphTest{withMultiplier("k", 128), "K multiplier != K sequence stride"}, false},
           {GraphTest{withMultiplier("v", 128), "V multiplier != V sequence stride"}, false},
           {GraphTest{withMultiplier("o", 128), "O multiplier != O sequence stride"}, false},
           {GraphTest{withOwnOffset("o"), "O does not share Q's ragged offset tensor"}, false},
           {GraphTest{withOwnOffset("v"), "V does not share K's ragged offset tensor"}, false}};

    // The Q/O offset and the K/V offset are validated separately, so every defect is
    // exercised on both. The graph has B = 4, so a valid offset tensor is [5, 1, 1, 1].
    // Each dims/strides case violates exactly one clause of isTokenSeqstartTensor.
    const std::vector<std::pair<std::string, std::vector<std::string>>> offsetTensors
        = {{"qo_ragged_offset", {"q", "o"}}, {"kv_ragged_offset", {"k", "v"}}};
    for(const auto& offsetTensor : offsetTensors)
    {
        const std::string& offsetName = offsetTensor.first;
        const std::vector<std::string>& users = offsetTensor.second;
        const auto addRejected
            = [&](const std::string& defect, flatbuffers::FlatBufferBuilder&& graph) {
                  std::string message = offsetName;
                  message += ": ";
                  message += defect;
                  applicabilityTests.emplace_back(GraphTest{std::move(graph), message}, false);
              };
        const auto addShape = [&](const std::string& defect,
                                  std::vector<int64_t> dims,
                                  std::vector<int64_t> strides) {
            addRejected(defect, withOffset(offsetName, [&](TensorAttributesT& t) {
                            t.dims = dims;
                            t.strides = strides;
                        }));
        };
        addRejected("INT64", withOffset(offsetName, [](TensorAttributesT& t) {
                        t.data_type = DataType::INT64;
                    }));
        addRejected("virtual",
                    withOffset(offsetName, [](TensorAttributesT& t) { t.virtual_ = true; }));
        addShape("B rather than B+1 entries", {4, 1, 1, 1}, {1, 1, 1, 1});
        addShape("dims[1] == 2", {5, 2, 1, 1}, {1, 1, 1, 1});
        addShape("dims[2] == 2", {5, 1, 2, 1}, {1, 1, 1, 1});
        addShape("dims[3] == 2", {5, 1, 1, 2}, {1, 1, 1, 1});
        addShape("stride[0] == 2", {5, 1, 1, 1}, {2, 1, 1, 1});
        addRejected("uid missing from the tensor map",
                    mutateGraph(createRaggedBshdSdpaFwdGraph(), [&](GraphT& graph) {
                        const int64_t missingUid = maxTensorUid(graph) + 1;
                        for(const auto& user : users)
                        {
                            findTensor(graph, user).ragged_offset_tensor_uid = missingUid;
                        }
                    }));
    }

    for(const auto& [test, applicability] : applicabilityTests)
    {
        EXPECT_EQ(_planBuilder.isApplicable(_handle, test.graphWrapper()), applicability)
            << test.message;
    }
}

// Group mode can take the per-batch logical lengths as cu_seq_len_q/kv, paired with
// padding_mask; the ragged offset tensors then hold the physical starts. Batch mode has no
// length input, and per-batch seq_len_q/kv would need a prefix sum the engine does not run.
TEST_P(TestSdpaFwdPlanBuilderOnArch, IsApplicableCuSeqLenContract)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    const std::vector<int64_t> dims = {4, 8, 256, 128};
    std::vector<std::pair<GraphTest, bool>> applicabilityTests = {
        {GraphTest{createRaggedCuSeqLenSdpaFwdGraph(),
                   "Group mode with cu_seq_len_q/kv and padding_mask"},
         true},
        {GraphTest{createBshdSdpaFwdGraph(
                       dims, dims, /*withStats=*/false, /*paddingMask=*/true, CuSeqLenSides::BOTH),
                   "Batch mode with cu_seq_len_q/kv and padding_mask"},
         false},
        {GraphTest{createRaggedBshdSdpaFwdGraph(
                       dims, dims, /*withStats=*/false, /*paddingMask=*/false, CuSeqLenSides::BOTH),
                   "cu_seq_len_q/kv without padding_mask"},
         false},
        {GraphTest{createRaggedBshdSdpaFwdGraph(
                       dims, dims, /*withStats=*/false, /*paddingMask=*/true, CuSeqLenSides::NONE),
                   "padding_mask without cu_seq_len_q/kv"},
         false},
        {GraphTest{createRaggedBshdSdpaFwdGraph(
                       dims, dims, /*withStats=*/false, /*paddingMask=*/true, CuSeqLenSides::Q),
                   "cu_seq_len_q without cu_seq_len_kv"},
         false},
        {GraphTest{createRaggedBshdSdpaFwdGraph(
                       dims, dims, /*withStats=*/false, /*paddingMask=*/true, CuSeqLenSides::KV),
                   "cu_seq_len_kv without cu_seq_len_q"},
         false},
        {GraphTest{sdpa::withSeqLenQ(createRaggedCuSeqLenSdpaFwdGraph()), "seq_len_q set"}, false},
        {GraphTest{sdpa::withSeqLenKv(createRaggedCuSeqLenSdpaFwdGraph()), "seq_len_kv set"},
         false},
        // seq_len_q/kv decline without cu_seq_len too, in batch and group mode alike.
        {GraphTest{sdpa::withSeqLenQ(createSdpaFwdGraph()), "Batch mode with seq_len_q"}, false},
        {GraphTest{sdpa::withSeqLenKv(createSdpaFwdGraph()), "Batch mode with seq_len_kv"}, false},
        {GraphTest{sdpa::withSeqLenQ(createRaggedBshdSdpaFwdGraph()),
                   "Group mode with seq_len_q and no cu_seq_len"},
         false},
        {GraphTest{sdpa::withSeqLenKv(createRaggedBshdSdpaFwdGraph()),
                   "Group mode with seq_len_kv and no cu_seq_len"},
         false}};

    // The cu_seq_len tensors are validated separately, so every defect is exercised on both.
    // The graph has B = 4, so a valid cu_seq_len tensor is INT32 [5, 1, 1, 1].
    for(const char* name : {"cu_seq_len_q", "cu_seq_len_kv"})
    {
        const auto addRejected = [&](const std::string& defect,
                                     const std::function<void(TensorAttributesT&)>& mutate) {
            applicabilityTests.emplace_back(
                GraphTest{mutateGraph(createRaggedCuSeqLenSdpaFwdGraph(),
                                      [&](GraphT& graph) { mutate(findTensor(graph, name)); }),
                          std::string(name) + ": " + defect},
                false);
        };
        addRejected("INT64", [](TensorAttributesT& t) { t.data_type = DataType::INT64; });
        addRejected("virtual", [](TensorAttributesT& t) { t.virtual_ = true; });
        addRejected("B rather than B+1 entries",
                    [](TensorAttributesT& t) { t.dims = {4, 1, 1, 1}; });
        addRejected("stride[0] == 2", [](TensorAttributesT& t) { t.strides = {2, 1, 1, 1}; });
    }

    for(const auto& [test, applicability] : applicabilityTests)
    {
        EXPECT_EQ(_planBuilder.isApplicable(_handle, test.graphWrapper()), applicability)
            << test.message;
    }
}

// Batch mode writes FP32 [B, H, Sq] stats with strides [H * s_h, s_h, 1], s_h >= Sq: the
// kernel takes only the head stride and steps batches by H * s_h, even when H == 1. Group
// mode writes AITER's head-major [H, total_q] LSE, so its stats tensor must be ragged on the
// Q/O offset tensor in token units with a sequence stride of 1 and, with H > 1, a head stride
// of at least B * Sq.
TEST_P(TestSdpaFwdPlanBuilderOnArch, IsApplicableStatsLayoutFollowsBatchMode)
{
    const std::vector<int64_t> dims = {4, 8, 256, 128};
    const int64_t heads = dims[1];
    const int64_t seqLenQ = dims[2];
    // Mutates the packed stats graph that batch mode accepts.
    const auto withBatchStats = [&](const std::function<void(GraphT&)>& mutate) {
        return mutateGraph(createBshdSdpaFwdGraph(dims, dims, /*withStats=*/true), mutate);
    };
    const std::vector<int64_t> singleHeadDims = {4, 1, 256, 128};
    // Mutates the packed stats graph of a single-head batch-mode graph.
    const auto withSingleHeadBatchStats = [&](const std::function<void(GraphT&)>& mutate) {
        return mutateGraph(
            createBshdSdpaFwdGraph(singleHeadDims, singleHeadDims, /*withStats=*/true), mutate);
    };
    // floor((UINT32_MAX / 4 - (Sq - 1)) / (B * H - 1)) for B = 4, H = 8, Sq = 256, written out
    // so the test does not restate the bound it checks.
    constexpr int64_t K_LAST_FITTING_HEAD_STRIDE = 34636824;
    // Mutates the head-major stats graph that group mode accepts.
    const auto withGroupStats = [&](const std::function<void(GraphT&)>& mutate) {
        return mutateGraph(
            withHeadMajorRaggedStats(createRaggedBshdSdpaFwdGraph(dims, dims, /*withStats=*/true)),
            mutate);
    };
    // A one-batch head-major stats graph, whose packed head stride is exactly Sq.
    const std::vector<int64_t> oneBatchDims = {1, 8, 256, 128};
    const auto withOneBatchGroupStats = [&](const std::function<void(GraphT&)>& mutate) {
        return mutateGraph(withHeadMajorRaggedStats(createRaggedBshdSdpaFwdGraph(
                               oneBatchDims, oneBatchDims, /*withStats=*/true)),
                           mutate);
    };
    // A single-head head-major stats graph, whose head stride is never stepped.
    const auto withSingleHeadGroupStats = [&](const std::function<void(GraphT&)>& mutate) {
        return mutateGraph(withHeadMajorRaggedStats(createRaggedBshdSdpaFwdGraph(
                               singleHeadDims, singleHeadDims, /*withStats=*/true)),
                           mutate);
    };

    const std::vector<std::pair<GraphTest, bool>> applicabilityTests = {
        {GraphTest{createBshdSdpaFwdGraph(dims, dims, /*withStats=*/true),
                   "Batch mode with dense stats"},
         true},
        {GraphTest{sdpa::withRaggedTensors(createBshdSdpaFwdGraph(dims, dims, /*withStats=*/true),
                                           {"stats"}),
                   "Batch mode with ragged stats"},
         false},
        {GraphTest{withBatchStats([](GraphT& graph) {
                       auto& stats = findTensor(graph, "stats");
                       stats.dims.pop_back();
                       stats.strides.pop_back();
                   }),
                   "Batch mode with rank-3 packed stats"},
         true},
        {GraphTest{withBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides
                           = {heads * (seqLenQ + 64), seqLenQ + 64, 1, 1};
                   }),
                   "Batch mode stats with a padded head stride"},
         true},
        {GraphTest{withBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides
                           = {heads * (seqLenQ - 1), seqLenQ - 1, 1, 1};
                   }),
                   "Batch mode stats with a head stride below Sq"},
         false},
        {GraphTest{withSingleHeadBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides = {seqLenQ, seqLenQ, 1, 1};
                   }),
                   "Batch mode single-head stats with packed strides"},
         true},
        {GraphTest{withSingleHeadBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides = {seqLenQ, 1, 1, 1};
                   }),
                   "Batch mode single-head stats with a head stride below Sq"},
         false},
        // B = 4, H = 1: the last LSE offset is 3 * s_h + Sq - 1 elements of 4 bytes, which must
        // fit in 32 bits.
        {GraphTest{withSingleHeadBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides
                           = {int64_t{1} << 28, int64_t{1} << 28, 1, 1};
                   }),
                   "Batch mode stats with a padded head stride whose LSE offsets fit in 32 bits"},
         true},
        {GraphTest{withSingleHeadBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides
                           = {int64_t{1} << 29, int64_t{1} << 29, 1, 1};
                   }),
                   "Batch mode stats with a padded head stride whose LSE offsets wrap 32 bits"},
         false},
        // Single head, batch stride equal to the head stride: only the head-stride clause
        // (s_h >= Sq) declines it.
        {GraphTest{withSingleHeadBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides = {seqLenQ - 1, seqLenQ - 1, 1, 1};
                   }),
                   "Batch mode single-head stats with matching strides and head stride Sq - 1"},
         false},
        // B = 4, H = 8, Sq = 256: the last LSE element sits at byte 4 * (31 * s_h + 255), which
        // fits in 32 bits up to s_h = 34636824.
        {GraphTest{withBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides
                           = {heads * K_LAST_FITTING_HEAD_STRIDE, K_LAST_FITTING_HEAD_STRIDE, 1, 1};
                   }),
                   "Batch mode stats at the largest head stride whose LSE offsets fit"},
         true},
        {GraphTest{withBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides
                           = {heads * (K_LAST_FITTING_HEAD_STRIDE + 1),
                              K_LAST_FITTING_HEAD_STRIDE + 1,
                              1,
                              1};
                   }),
                   "Batch mode stats one head stride past the 32-bit LSE bound"},
         false},
        {GraphTest{withBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides = {2 * heads * seqLenQ, seqLenQ, 1, 1};
                   }),
                   "Batch mode stats with a padded batch stride"},
         false},
        {GraphTest{withBatchStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides = {seqLenQ * heads, 1, heads, 1};
                   }),
                   "Batch mode stats in token-major [B, Sq, H] order"},
         false},
        {GraphTest{
             withHeadMajorRaggedStats(createRaggedBshdSdpaFwdGraph(dims, dims, /*withStats=*/true)),
             "Group mode with head-major stats ragged on the Q/O offset tensor"},
         true},
        {GraphTest{withGroupStats([](GraphT& graph) {
                       auto& stats = findTensor(graph, "stats");
                       stats.dims.pop_back();
                       stats.strides.pop_back();
                   }),
                   "Group mode with rank-3 head-major stats"},
         true},
        {GraphTest{createRaggedBshdSdpaFwdGraph(dims, dims, /*withStats=*/true),
                   "Group mode with dense stats"},
         false},
        {GraphTest{sdpa::withRaggedTensors(createBshdSdpaFwdGraph(dims, dims, /*withStats=*/true),
                                           {"q", "k", "v", "o", "stats"}),
                   "Group mode with stats ragged on its own offset tensor"},
         false},
        {GraphTest{withGroupStats([](GraphT& graph) {
                       findTensor(graph, "stats").ragged_offset_tensor_uid
                           = findTensor(graph, "k").ragged_offset_tensor_uid;
                   }),
                   "Group mode with stats ragged on the K/V offset tensor"},
         false},
        {GraphTest{withGroupStats([](GraphT& graph) { findTensor(graph, "stats").strides[2] = 2; }),
                   "Group mode stats with sequence stride 2"},
         false},
        {GraphTest{withGroupStats([](GraphT& graph) {
                       findTensor(graph, "stats").ragged_offset_multiplier = 8;
                   }),
                   "Group mode stats with ragged_offset_multiplier 8"},
         false},
        // With H > 1, heads write disjoint slots only when the head stride is at least the
        // physical Q token count, which only the device-resident offsets give. The engine takes
        // B * Sq, the Q token capacity of a packed table, as its bound: a head stride of Sq
        // (the frontend's default) lets a B > 1 graph's heads overwrite each other's LSE.
        {GraphTest{withOneBatchGroupStats([](GraphT& /*graph*/) {}),
                   "Group mode one-batch stats with the packed head stride Sq"},
         true},
        {GraphTest{withOneBatchGroupStats(
                       [&](GraphT& graph) { findTensor(graph, "stats").strides[1] = seqLenQ - 1; }),
                   "Group mode stats with a head stride below Sq"},
         false},
        {GraphTest{withGroupStats(
                       [&](GraphT& graph) { findTensor(graph, "stats").strides[1] = seqLenQ; }),
                   "Group mode B = 4 stats with the head stride Sq"},
         false},
        {GraphTest{withGroupStats([&](GraphT& graph) {
                       findTensor(graph, "stats").strides[1] = (dims[0] * seqLenQ) - 1;
                   }),
                   "Group mode B = 4 stats with a head stride of B * Sq - 1"},
         false},
        {GraphTest{withGroupStats([](GraphT& graph) { findTensor(graph, "stats").strides[1] = 0; }),
                   "Group mode stats with a zero head stride"},
         false},
        {GraphTest{withSingleHeadGroupStats(
                       [](GraphT& graph) { findTensor(graph, "stats").strides[1] = 0; }),
                   "Group mode single-head stats with a zero head stride"},
         true}};

    for(const auto& [test, applicability] : applicabilityTests)
    {
        EXPECT_EQ(_planBuilder.isApplicable(_handle, test.graphWrapper()), applicability)
            << test.message;
    }
}

// The kernels take only batch, head and sequence strides and move each row as head-dim
// contiguous elements, and each (batch, head) slice of O is written by its own workgroups.
// So every operand needs a head-dim stride of 1 and a sequence stride of at least its head
// dim, and O must not overlap itself. Q, K and V may broadcast a batch or head. Group mode
// ignores O's batch stride.
TEST_P(TestSdpaFwdPlanBuilderOnArch, IsApplicableDeclinesUnaddressableIoLayouts)
{
    constexpr int64_t B = 2;
    constexpr int64_t H = 4;
    constexpr int64_t S = 256;
    constexpr int64_t D = 128;
    const std::vector<int64_t> dims = {B, H, S, D};
    const auto withStrides = [&](const std::string& name, const std::vector<int64_t>& strides) {
        return mutateGraph(createSdpaFwdGraph(dims, dims),
                           [&](GraphT& graph) { findTensor(graph, name).strides = strides; });
    };
    const auto withRaggedOStrides = [&](const std::function<void(std::vector<int64_t>&)>& mutate) {
        return mutateGraph(createRaggedBshdSdpaFwdGraph(dims, dims),
                           [&](GraphT& graph) { mutate(findTensor(graph, "o").strides); });
    };
    const std::vector<int64_t> oneBatchDims = {1, H, S, D};

    std::vector<std::pair<GraphTest, bool>> applicabilityTests = {
        {GraphTest{createSdpaFwdGraph(dims, dims), "Packed [B, H, S, D]"}, true},
        {GraphTest{createBshdSdpaFwdGraph(dims, dims), "Packed [B, S, H, D]"}, true},
        {GraphTest{withStrides("o", {2 * H * S * D, 2 * S * D, 2 * D, 1}),
                   "O padded on every axis but the head dim"},
         true},
        {GraphTest{withStrides("q", {0, S * D, D, 1}), "Q broadcast over the batch"}, true},
        {GraphTest{withStrides("k", {H * S * D, 0, D, 1}), "K broadcast over the heads"}, true},
        {GraphTest{withStrides("o", {S * D, S * D, D, 1}),
                   "O batch stride equal to its head stride"},
         false},
        {GraphTest{withStrides("o", {H * S * D, D, D, 1}),
                   "O head stride equal to its sequence stride"},
         false},
        {GraphTest{withStrides("o", {0, S * D, D, 1}), "O batch stride 0"}, false},
        {GraphTest{withStrides("o", {H * S * D, 0, D, 1}), "O head stride 0"}, false},
        {GraphTest{
             mutateGraph(createSdpaFwdGraph(oneBatchDims, oneBatchDims),
                         [&](GraphT& graph) { findTensor(graph, "o").strides = {0, S * D, D, 1}; }),
             "O batch stride 0 with a single batch"},
         true},
        {GraphTest{withRaggedOStrides([](std::vector<int64_t>& strides) { strides[0] = 0; }),
                   "Group mode O batch stride 0 (unused)"},
         true},
        {GraphTest{withRaggedOStrides([](std::vector<int64_t>& strides) { strides[1] = 0; }),
                   "Group mode O head stride 0"},
         false},
        {GraphTest{withRaggedOStrides([&](std::vector<int64_t>& strides) { strides[1] = D / 2; }),
                   "Group mode O heads overlapping within a token row"},
         false}};

    for(const char* name : {"q", "k", "v", "o"})
    {
        const std::string label(name);
        applicabilityTests.emplace_back(
            GraphTest{withStrides(name, {2 * H * S * D, 2 * S * D, 2 * D, 2}),
                      label + " head-dim stride 2"},
            false);
        applicabilityTests.emplace_back(GraphTest{withStrides(name, {H * S * D, S * D, D - 1, 1}),
                                                  label + " sequence stride below the head dim"},
                                        false);
        applicabilityTests.emplace_back(
            GraphTest{withStrides(name, {H * D, D, 0, 1}), label + " sequence stride 0"}, false);
    }

    for(const auto& [test, applicability] : applicabilityTests)
    {
        EXPECT_EQ(_planBuilder.isApplicable(_handle, test.graphWrapper()), applicability)
            << test.message;
    }
}

// =============================================================================
// Runtime pass-by-value scale tensor (RFC 0016)
// =============================================================================

// Build a forward SDPA graph with a runtime pass-by-value scale tensor
// (is_runtime_pass_by_value=true, no baked value).
flatbuffers::FlatBufferBuilder createSdpaFwdGraphWithRuntimePbvScale()
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensorAttributes;

    const std::vector<int64_t> dims = {4, 8, 256, 128};
    const std::vector<int64_t> strides = hipdnn_data_sdk::utilities::generateStrides(dims);

    int64_t uid = 1;
    const auto qUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, qUid, "q", DataType::BFLOAT16, &strides, &dims));
    const auto kUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, kUid, "k", DataType::BFLOAT16, &strides, &dims));
    const auto vUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, vUid, "v", DataType::BFLOAT16, &strides, &dims));
    const auto oUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, oUid, "o", DataType::BFLOAT16, &strides, &dims));

    // Runtime pass-by-value scale tensor: is_runtime_pass_by_value=true, no value
    const std::vector<int64_t> scaleDims = {1};
    const auto scaleUid = uid++;
    tensorAttributes.push_back(CreateTensorAttributesDirect(builder,
                                                            scaleUid,
                                                            "scale",
                                                            DataType::FLOAT,
                                                            &scaleDims,
                                                            &scaleDims,
                                                            false, // virtual
                                                            TensorValue::NONE, // no baked value
                                                            0, // value offset
                                                            true)); // is_runtime_pass_by_value

    const auto sdpaAttributes = CreateSdpaAttributes(builder,
                                                     qUid,
                                                     kUid,
                                                     vUid,
                                                     oUid,
                                                     flatbuffers::nullopt, // attn_mask
                                                     scaleUid); // scale_tensor_uid

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "sdpa_fwd",
                                     DataType::FLOAT,
                                     NodeAttributes::SdpaAttributes,
                                     sdpaAttributes.Union()));

    const auto graphOffset = CreateGraphDirect(builder,
                                               "test",
                                               DataType::FLOAT,
                                               DataType::HALF,
                                               DataType::BFLOAT16,
                                               &tensorAttributes,
                                               &nodes);
    builder.Finish(graphOffset);
    return builder;
}

// Build a forward SDPA graph with a non-pass-by-value scale tensor (a regular
// device tensor, not a scalar). This should be rejected by isApplicable.
flatbuffers::FlatBufferBuilder createSdpaFwdGraphWithNonPbvScaleTensor()
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensorAttributes;

    const std::vector<int64_t> dims = {4, 8, 256, 128};
    const std::vector<int64_t> strides = hipdnn_data_sdk::utilities::generateStrides(dims);

    int64_t uid = 1;
    const auto qUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, qUid, "q", DataType::BFLOAT16, &strides, &dims));
    const auto kUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, kUid, "k", DataType::BFLOAT16, &strides, &dims));
    const auto vUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, vUid, "v", DataType::BFLOAT16, &strides, &dims));
    const auto oUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, oUid, "o", DataType::BFLOAT16, &strides, &dims));

    // Regular device tensor — NOT pass-by-value, NOT a scalar
    const std::vector<int64_t> scaleDims = {1};
    const auto scaleUid = uid++;
    tensorAttributes.push_back(CreateTensorAttributesDirect(
        builder, scaleUid, "scale", DataType::FLOAT, &scaleDims, &scaleDims));

    const auto sdpaAttributes = CreateSdpaAttributes(builder,
                                                     qUid,
                                                     kUid,
                                                     vUid,
                                                     oUid,
                                                     flatbuffers::nullopt, // attn_mask
                                                     scaleUid); // scale_tensor_uid

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "sdpa_fwd",
                                     DataType::FLOAT,
                                     NodeAttributes::SdpaAttributes,
                                     sdpaAttributes.Union()));

    const auto graphOffset = CreateGraphDirect(builder,
                                               "test",
                                               DataType::FLOAT,
                                               DataType::HALF,
                                               DataType::BFLOAT16,
                                               &tensorAttributes,
                                               &nodes);
    builder.Finish(graphOffset);
    return builder;
}

// Build an fp8-in / bf16-out forward SDPA graph, optionally with q/k/v descale
// tensors, to exercise the fp8 applicability policy. descaleDims defaults to a
// per-tensor scalar ([1,1,1,1]); pass a larger shape (e.g. [B,H_kv,1,1]) to build
// the non-scalar descales the engine must reject. qStrides and vStrides override
// the contiguous Q and V strides, which is what the fp8 Ts and byte-stride
// boundary cases need.
flatbuffers::FlatBufferBuilder
    createSdpaFwdFp8Graph(bool withDescale,
                          const std::vector<int64_t>& descaleDims = {1, 1, 1, 1},
                          const std::vector<int64_t>& qStrides = {},
                          const std::vector<int64_t>& vStrides = {},
                          hipdnn_flatbuffers_sdk::data_objects::DataType mmaCoreMode
                          = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensorAttributes;

    const std::vector<int64_t> dims = {4, 8, 256, 128};
    const std::vector<int64_t> strides = hipdnn_data_sdk::utilities::generateStrides(dims);
    const std::vector<int64_t>& qStridesUsed = qStrides.empty() ? strides : qStrides;
    const std::vector<int64_t>& vStridesUsed = vStrides.empty() ? strides : vStrides;
    const std::vector<int64_t>& scalarDims = descaleDims;
    const std::vector<int64_t> scalarStrides
        = hipdnn_data_sdk::utilities::generateStrides(scalarDims);

    int64_t uid = 1;
    const auto qUid = uid++;
    tensorAttributes.push_back(CreateTensorAttributesDirect(
        builder, qUid, "q", DataType::FP8_E4M3_FNUZ, &qStridesUsed, &dims));
    const auto kUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, kUid, "k", DataType::FP8_E4M3_FNUZ, &strides, &dims));
    const auto vUid = uid++;
    tensorAttributes.push_back(CreateTensorAttributesDirect(
        builder, vUid, "v", DataType::FP8_E4M3_FNUZ, &vStridesUsed, &dims));
    const auto oUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, oUid, "o", DataType::BFLOAT16, &strides, &dims));

    flatbuffers::Optional<int64_t> descaleQUid;
    flatbuffers::Optional<int64_t> descaleKUid;
    flatbuffers::Optional<int64_t> descaleVUid;
    if(withDescale)
    {
        descaleQUid = uid++;
        tensorAttributes.push_back(CreateTensorAttributesDirect(
            builder, *descaleQUid, "descale_q", DataType::FLOAT, &scalarStrides, &scalarDims));
        descaleKUid = uid++;
        tensorAttributes.push_back(CreateTensorAttributesDirect(
            builder, *descaleKUid, "descale_k", DataType::FLOAT, &scalarStrides, &scalarDims));
        descaleVUid = uid++;
        tensorAttributes.push_back(CreateTensorAttributesDirect(
            builder, *descaleVUid, "descale_v", DataType::FLOAT, &scalarStrides, &scalarDims));
    }

    const auto sdpaAttributes
        = CreateSdpaAttributes(builder,
                               qUid,
                               kUid,
                               vUid,
                               oUid,
                               flatbuffers::nullopt, // attn_mask_tensor_uid
                               flatbuffers::nullopt, // scale_tensor_uid
                               flatbuffers::nullopt, // seq_len_q_tensor_uid
                               flatbuffers::nullopt, // seq_len_kv_tensor_uid
                               flatbuffers::nullopt, // seed_tensor_uid
                               flatbuffers::nullopt, // offset_tensor_uid
                               flatbuffers::nullopt, // dropout_mask_tensor_uid
                               flatbuffers::nullopt, // dropout_scale_tensor_uid
                               flatbuffers::nullopt, // page_table_k_tensor_uid
                               flatbuffers::nullopt, // page_table_v_tensor_uid
                               flatbuffers::nullopt, // block_mask_tensor_uid
                               flatbuffers::nullopt, // sink_token_tensor_uid
                               descaleQUid,
                               descaleKUid,
                               descaleVUid,
                               flatbuffers::nullopt, // descale_s_tensor_uid
                               flatbuffers::nullopt, // scale_s_tensor_uid
                               flatbuffers::nullopt, // scale_o_tensor_uid
                               flatbuffers::nullopt, // stats_tensor_uid
                               flatbuffers::nullopt, // max_tensor_uid
                               flatbuffers::nullopt, // sum_exp_tensor_uid
                               flatbuffers::nullopt, // rng_dump_tensor_uid
                               flatbuffers::nullopt, // amax_s_tensor_uid
                               flatbuffers::nullopt, // amax_o_tensor_uid
                               flatbuffers::nullopt, // generate_stats
                               false, // alibi_mask
                               false, // padding_mask
                               false, // causal_mask
                               false, // causal_mask_bottom_right
                               flatbuffers::nullopt, // dropout_probability
                               flatbuffers::nullopt, // attn_scale_value
                               flatbuffers::nullopt, // left_bound
                               flatbuffers::nullopt, // right_bound
                               flatbuffers::nullopt, // max_seq_len_kv
                               DiagonalAlignment::TOP_LEFT,
                               mmaCoreMode,
                               AttentionImplementation::AUTO);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "sdpa_fwd",
                                     DataType::FLOAT, // node compute type (engine requires FLOAT)
                                     NodeAttributes::SdpaAttributes,
                                     sdpaAttributes.Union()));

    const auto graphOffset = CreateGraphDirect(builder,
                                               "test",
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               DataType::BFLOAT16,
                                               &tensorAttributes,
                                               &nodes);
    builder.Finish(graphOffset);
    return builder;
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableAcceptsRuntimePassByValueScale)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    const auto builder = createSdpaFwdGraphWithRuntimePbvScale();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(_planBuilder.isApplicable(_handle, graphWrapper));
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsNonPassByValueScaleTensor)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    const auto builder = createSdpaFwdGraphWithNonPbvScaleTensor();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graphWrapper));
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableAcceptsCompileTimeConstantScaleTensor)
{
    // Existing withScale=true path uses a compile-time constant scale tensor
    // (Float32Value baked in). Verify it still passes after the PBV changes.
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    const auto builder
        = createSdpaFwdGraph({4, 8, 256, 128},
                             {4, 8, 256, 128},
                             hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
                             hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                             /*withAttnMask=*/false,
                             /*withScale=*/true);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(_planBuilder.isApplicable(_handle, graphWrapper));
}

// =============================================================================
// Attention scale range
// =============================================================================

TEST(TestSdpaPlanUtils, IsSupportedAttnScaleRequiresFinitePositiveNormalFloat)
{
    for(const auto& [scale, name] : unsupportedAttnScales())
    {
        EXPECT_FALSE(plan_utils::isSupportedAttnScale(scale)) << name;
    }
    for(const auto& [scale, name] : supportedAttnScales())
    {
        EXPECT_TRUE(plan_utils::isSupportedAttnScale(scale)) << name;
    }
}

TEST(TestSdpaPlanUtils, AttnScaleTextDistinguishesNormalBoundary)
{
    const float smallestNormal = std::numeric_limits<float>::min();
    EXPECT_NE(plan_utils::attnScaleToString(smallestNormal),
              plan_utils::attnScaleToString(std::nextafter(smallestNormal, 0.0F)));
}

// Exercise the DOUBLE tensor read in both baked forms, plus the pure runtime
// read. The next double above FLT_MAX must decline even if a cast rounds it down.
TEST(TestSdpaPlanUtils, DoubleAttnScaleChecksRangeBeforeNarrowing)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const auto scaleOf = [](double scale, bool runtimeWithDefault) {
        const auto builder = withDoubleScaleTensor(createSdpaFwdGraph(), scale, runtimeWithDefault);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        return plan_utils::attnScaleBeforeExecute(
            graphWrapper.nodeWrappers().front()->attributesAs<SdpaAttributes>(),
            graphWrapper.getTensorMap());
    };

    for(const auto& [scale, name] : unsupportedDoubleAttnScales())
    {
        SCOPED_TRACE(name);
        for(const bool runtimeWithDefault : {false, true})
        {
            const auto narrowed = scaleOf(scale, runtimeWithDefault);
            ASSERT_TRUE(narrowed.has_value());
            EXPECT_FALSE(plan_utils::isSupportedAttnScale(*narrowed));
        }
    }

    // Ordinary values and both float endpoints remain usable as DOUBLE tensors.
    // A double just below FLT_MIN rounds to FLT_MIN: the lower bound applies to
    // the actual float kernarg, not the original double.
    std::vector<std::pair<double, float>> accepted;
    for(const auto& [scale, name] : supportedAttnScales())
    {
        accepted.emplace_back(static_cast<double>(scale), scale);
    }
    accepted.emplace_back(
        std::nextafter(static_cast<double>(std::numeric_limits<float>::min()), 0.0),
        std::numeric_limits<float>::min());
    for(const auto& [scale, expected] : accepted)
    {
        SCOPED_TRACE(scale);
        for(const bool runtimeWithDefault : {false, true})
        {
            EXPECT_EQ(scaleOf(scale, runtimeWithDefault), expected);
        }
        double hostScale = scale;
        const hipdnnPluginDeviceBuffer_t buffer{1, &hostScale};
        const hipdnn_plugin_sdk::ScalarOperand operand{1, DataType::DOUBLE, true, 0.0};
        EXPECT_EQ(plan_utils::resolveSupportedAttnScale(operand, &buffer, 1, "test"), expected);
    }
}

// The scale isApplicable checks is the one execute will pass to the kernel.
TEST(TestSdpaPlanUtils, AttnScaleBeforeExecute)
{
    const auto scaleOf = [](const flatbuffers::FlatBufferBuilder& builder) {
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        const auto& attrs
            = graphWrapper.nodeWrappers()
                  .front()
                  ->attributesAs<hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes>();
        return plan_utils::attnScaleBeforeExecute(attrs, graphWrapper.getTensorMap());
    };

    EXPECT_EQ(scaleOf(createSdpaFwdGraph()), 1.0F) << "unset attn_scale_value";
    EXPECT_EQ(scaleOf(withAttnScale(createSdpaFwdGraph(), AttnScaleSource::ATTRIBUTE, 0.5F)), 0.5F);
    EXPECT_EQ(scaleOf(withAttnScale(createSdpaFwdGraph(), AttnScaleSource::CONSTANT_TENSOR, 0.25F)),
              0.25F);
    EXPECT_EQ(scaleOf(withAttnScale(
                  createSdpaFwdGraph(), AttnScaleSource::RUNTIME_TENSOR_WITH_DEFAULT, 0.125F)),
              0.125F);
    EXPECT_FALSE(scaleOf(createSdpaFwdGraphWithRuntimePbvScale()).has_value())
        << "pure runtime scale tensor";
    EXPECT_THROW(scaleOf(withUnreadableScaleTensor(createSdpaFwdGraph())),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

// Scales the kernels mishandle, from attn_scale_value, a constant scale tensor or
// the default of a runtime scale tensor, and a scale tensor whose value cannot be
// read. On gfx942 a negative scale or -0.0 gave NaN O and Inf LSE even with no
// mask, and 0 or 1e-40 did with a bottom-right causal mask or S_kv = 200.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsUnsupportedAttnScale)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    std::vector<GraphTest> declineTests;
    for(const auto& [scale, scaleName] : unsupportedAttnScales())
    {
        for(const auto& [source, sourceName] : attnScaleSources())
        {
            declineTests.emplace_back(withAttnScale(createSdpaFwdGraph(), source, scale),
                                      attnScaleCaseName(scaleName, sourceName));
        }
    }
    for(const auto& [scale, name] : unsupportedDoubleAttnScales())
    {
        for(const bool runtimeWithDefault : {false, true})
        {
            declineTests.emplace_back(
                withDoubleScaleTensor(createSdpaFwdGraph(), scale, runtimeWithDefault),
                name + (runtimeWithDefault ? " as runtime default DOUBLE" : " as constant DOUBLE"));
        }
    }
    declineTests.emplace_back(withUnreadableScaleTensor(createSdpaFwdGraph()),
                              "FP8_E4M3 constant scale tensor");

    for(const auto& test : declineTests)
    {
        EXPECT_FALSE(_planBuilder.isApplicable(_handle, test.graphWrapper())) << test.message;
    }
}

// Finite, positive, normal scales from every source, the unset default (1.0), and
// a pure runtime scale tensor, which execute checks.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableAcceptsSupportedAttnScale)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    std::vector<GraphTest> acceptTests;
    acceptTests.emplace_back(createSdpaFwdGraph(), "unset attn_scale_value");
    for(const auto& [scale, scaleName] : supportedAttnScales())
    {
        for(const auto& [source, sourceName] : attnScaleSources())
        {
            acceptTests.emplace_back(withAttnScale(createSdpaFwdGraph(), source, scale),
                                     attnScaleCaseName(scaleName, sourceName));
        }
    }
    for(const auto& [scale, name] : supportedAttnScales())
    {
        for(const bool runtimeWithDefault : {false, true})
        {
            acceptTests.emplace_back(
                withDoubleScaleTensor(
                    createSdpaFwdGraph(), static_cast<double>(scale), runtimeWithDefault),
                name + (runtimeWithDefault ? " as runtime default DOUBLE" : " as constant DOUBLE"));
        }
    }
    acceptTests.emplace_back(createSdpaFwdGraphWithRuntimePbvScale(), "pure runtime scale tensor");

    for(const auto& test : acceptTests)
    {
        EXPECT_TRUE(_planBuilder.isApplicable(_handle, test.graphWrapper())) << test.message;
    }
}

// A forward plan for a [1, 1, 128, 128] bf16 problem, with no loaded kernel, whose
// scale is a pure runtime pass-by-value tensor. Launching it fails with
// INTERNAL_ERROR, so BAD_PARAM shows that execute threw before the launch.
constexpr int64_t K_FWD_RUNTIME_SCALE_UID = 5;
const std::vector<int64_t> K_FWD_TENSOR_UIDS = {1, 2, 3, 4};

SdpaFwdPlan createFwdPlanWithRuntimeScale(hipdnn_flatbuffers_sdk::data_objects::DataType scaleType
                                          = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    constexpr unsigned int K_ROW = 128;
    constexpr unsigned int K_HEAD = 128 * 128;

    SdpaFwdParams params{};
    params.qUid = 1;
    params.kUid = 2;
    params.vUid = 3;
    params.oUid = 4;
    params.batchSize = 1;
    params.numHeadsQ = 1;
    params.numHeadsKv = 1;
    params.seqLenQ = 128;
    params.seqLenKv = 128;
    params.headDimQk = 128;
    params.headDimV = 128;
    params.qStrideSeq = K_ROW;
    params.qStrideRow = K_ROW;
    params.qStrideHead = K_HEAD;
    params.qStrideBatch = K_HEAD;
    params.kStrideSeq = K_ROW;
    params.kStrideHead = K_HEAD;
    params.kStrideBatch = K_HEAD;
    params.vStrideSeq = K_ROW;
    params.vStrideHead = K_HEAD;
    params.vStrideBatch = K_HEAD;
    params.oStrideSeq = K_ROW;
    params.oStrideHead = K_HEAD;
    params.oStrideBatch = K_HEAD;
    params.tileSizeQo = 128;
    params.archString = "gfx942";
    params.maskType = plan_utils::MaskType::NO_MASK;
    params.attnScale
        = hipdnn_plugin_sdk::ScalarOperand{K_FWD_RUNTIME_SCALE_UID, scaleType, true, 0.0};
    return {std::make_shared<HipModuleGuard>(), 0, params};
}

// A pure runtime scale tensor's value arrives only at execute, so execute returns
// BAD_PARAM for an unsupported one, before the launch.
TEST(TestSdpaFwdPlanExecute, RejectsUnsupportedRuntimeAttnScale)
{
    const SdpaFwdPlan plan = createFwdPlanWithRuntimeScale();
    for(const auto& [scale, name] : unsupportedAttnScales())
    {
        EXPECT_EQ(
            executeWithRuntimeScale(plan, K_FWD_TENSOR_UIDS, K_FWD_RUNTIME_SCALE_UID, scale, 0),
            HIPDNN_PLUGIN_STATUS_BAD_PARAM)
            << name;
    }
    const SdpaFwdPlan doublePlan
        = createFwdPlanWithRuntimeScale(hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE);
    for(const auto& [scale, name] : unsupportedDoubleAttnScales())
    {
        EXPECT_EQ(executeWithRuntimeScale(
                      doublePlan, K_FWD_TENSOR_UIDS, K_FWD_RUNTIME_SCALE_UID, scale, 0),
                  HIPDNN_PLUGIN_STATUS_BAD_PARAM)
            << name;
    }
}

// A supported runtime scale passes the check and reaches the launch, which fails
// because the plan has no kernel.
TEST(TestSdpaFwdPlanExecute, PassesSupportedRuntimeAttnScaleToLaunch)
{
    SKIP_IF_NO_DEVICES();

    const SdpaFwdPlan plan = createFwdPlanWithRuntimeScale();
    for(const auto& [scale, name] : supportedAttnScales())
    {
        EXPECT_EQ(
            executeWithRuntimeScale(plan, K_FWD_TENSOR_UIDS, K_FWD_RUNTIME_SCALE_UID, scale, 0),
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR)
            << name;
    }

    // Clear the HIP error state left by the intentional failed launch, or the
    // HipErrorHandler listener fails this test for it.
    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());
}

// =============================================================================
// Stats (LSE) output tensor validation
// =============================================================================

// Build a forward SDPA graph with a custom stats tensor (arbitrary dtype/dims).
flatbuffers::FlatBufferBuilder
    createSdpaFwdGraphWithCustomStats(hipdnn_flatbuffers_sdk::data_objects::DataType statsDataType,
                                      const std::vector<int64_t>& statsDims)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensorAttributes;

    const std::vector<int64_t> dims = {4, 8, 256, 128};
    const std::vector<int64_t> strides = hipdnn_data_sdk::utilities::generateStrides(dims);

    int64_t uid = 1;
    const auto qUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, qUid, "q", DataType::BFLOAT16, &strides, &dims));
    const auto kUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, kUid, "k", DataType::BFLOAT16, &strides, &dims));
    const auto vUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, vUid, "v", DataType::BFLOAT16, &strides, &dims));
    const auto oUid = uid++;
    tensorAttributes.push_back(
        CreateTensorAttributesDirect(builder, oUid, "o", DataType::BFLOAT16, &strides, &dims));

    const auto statsStrides = hipdnn_data_sdk::utilities::generateStrides(statsDims);
    const auto statsUidVal = uid++;
    tensorAttributes.push_back(CreateTensorAttributesDirect(
        builder, statsUidVal, "stats", statsDataType, &statsStrides, &statsDims));

    const auto sdpaAttributes
        = CreateSdpaAttributes(builder,
                               qUid,
                               kUid,
                               vUid,
                               oUid,
                               flatbuffers::nullopt, // attn_mask_tensor_uid
                               flatbuffers::nullopt, // scale_tensor_uid
                               flatbuffers::nullopt, // seq_len_q_tensor_uid
                               flatbuffers::nullopt, // seq_len_kv_tensor_uid
                               flatbuffers::nullopt, // seed_tensor_uid
                               flatbuffers::nullopt, // offset_tensor_uid
                               flatbuffers::nullopt, // dropout_mask_tensor_uid
                               flatbuffers::nullopt, // dropout_scale_tensor_uid
                               flatbuffers::nullopt, // page_table_k_tensor_uid
                               flatbuffers::nullopt, // page_table_v_tensor_uid
                               flatbuffers::nullopt, // block_mask_tensor_uid
                               flatbuffers::nullopt, // sink_token_tensor_uid
                               flatbuffers::nullopt, // descale_q_tensor_uid
                               flatbuffers::nullopt, // descale_k_tensor_uid
                               flatbuffers::nullopt, // descale_v_tensor_uid
                               flatbuffers::nullopt, // descale_s_tensor_uid
                               flatbuffers::nullopt, // scale_s_tensor_uid
                               flatbuffers::nullopt, // scale_o_tensor_uid
                               flatbuffers::Optional<int64_t>(statsUidVal), // stats_tensor_uid
                               flatbuffers::nullopt, // max_tensor_uid
                               flatbuffers::nullopt, // sum_exp_tensor_uid
                               flatbuffers::nullopt, // rng_dump_tensor_uid
                               flatbuffers::nullopt, // amax_s_tensor_uid
                               flatbuffers::nullopt, // amax_o_tensor_uid
                               flatbuffers::Optional<bool>(true), // generate_stats
                               false, // alibi_mask
                               false, // padding_mask
                               false, // causal_mask
                               false); // causal_mask_bottom_right

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "sdpa_fwd",
                                     DataType::FLOAT,
                                     NodeAttributes::SdpaAttributes,
                                     sdpaAttributes.Union()));

    const auto graphOffset = CreateGraphDirect(builder,
                                               "test",
                                               DataType::FLOAT,
                                               DataType::HALF,
                                               DataType::BFLOAT16,
                                               &tensorAttributes,
                                               &nodes);
    builder.Finish(graphOffset);
    return builder;
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsStatsWithWrongDataType)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // Stats tensor with HALF instead of FLOAT -> rejected
    const auto builder = createSdpaFwdGraphWithCustomStats(
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF, {4, 8, 256, 1});

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graphWrapper));
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsStatsWithWrongShape)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // Stats tensor with wrong batch dimension (3 != 4) -> rejected
    const auto builder = createSdpaFwdGraphWithCustomStats(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, {3, 8, 256, 1});

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graphWrapper));
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsStatsWithWrongRank)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // Stats tensor with rank 2 -> rejected
    const auto builder = createSdpaFwdGraphWithCustomStats(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, {4, 8});

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graphWrapper));
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableAcceptsStatsRank3)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // Stats tensor with rank 3 [B, H, Sq] -> accepted
    const auto builder = createSdpaFwdGraphWithCustomStats(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, {4, 8, 256});

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(_planBuilder.isApplicable(_handle, graphWrapper));
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableAcceptsStatsRank4)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // Stats tensor with rank 4 [B, H, Sq, 1] -> accepted
    const auto builder = createSdpaFwdGraphWithCustomStats(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, {4, 8, 256, 1});

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(_planBuilder.isApplicable(_handle, graphWrapper));
}

// FP8 forward kernels are only shipped for gfx942, so these applicability tests
// are gated on that architecture.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsFp8WithoutDescale)
{
    SKIP_IF_NO_DEVICES();
    if(hip_kernel_provider_common::getDeviceString(_handle.getStream()) != "gfx942")
    {
        GTEST_SKIP() << "fp8 forward kernels are gfx942-only";
    }

    const auto builder = createSdpaFwdFp8Graph(/*withDescale=*/false);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graphWrapper))
        << "fp8 inputs without q/k/v descales must be rejected";
}

// Note: the positive "fp8 + scalar descales is accepted" case is intentionally not a
// standalone test — IsApplicableAvailableKernels already covers it. On gfx942 that loop
// iterates every cfg_fmha_fwd config, which includes the fp8bf16 rows; configToCompatibleGraph
// builds them with scalar q/k/v descales and asserts isApplicable. Only the negative cases
// below (missing / non-scalar descale) need explicit coverage.

// The kernel-arg builder only wires per-tensor (scalar) descales (all s_descale_*
// strides are zero), so a non-scalar descale (here per-[B, H_kv]) must be declined
// rather than silently mis-read as descale[0] for every batch/head.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsFp8WithNonScalarDescale)
{
    SKIP_IF_NO_DEVICES();
    if(hip_kernel_provider_common::getDeviceString(_handle.getStream()) != "gfx942")
    {
        GTEST_SKIP() << "fp8 forward kernels are gfx942-only";
    }

    // Q dims are {B=4, H_kv=8, ...}; a [B, H_kv, 1, 1] descale is a valid per-head
    // shape for the CPU reference but is not supported by the ASM engine.
    const auto builder = createSdpaFwdFp8Graph(/*withDescale=*/true, /*descaleDims=*/{4, 8, 1, 1});
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graphWrapper))
        << "fp8 inputs with non-scalar (per-[B, H_kv]) descales must be rejected";
}

// The kernel reads each fp8 descale through a device pointer. A virtual descale has no buffer,
// and a pass-by-value one reaches the kernel as a host pointer (or not at all).
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsFp8DescaleThatIsNotADeviceTensor)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    SKIP_IF_NO_DEVICES();
    if(hip_kernel_provider_common::getDeviceString(_handle.getStream()) != "gfx942")
    {
        GTEST_SKIP() << "fp8 forward kernels are gfx942-only";
    }

    const GraphTest control{createSdpaFwdFp8Graph(/*withDescale=*/true), "unmodified fp8 graph"};
    ASSERT_TRUE(_planBuilder.isApplicable(_handle, control.graphWrapper()));

    const std::vector<std::pair<std::string, std::function<void(TensorAttributesT&)>>> mutations
        = {{"virtual", [](TensorAttributesT& tensor) { tensor.virtual_ = true; }},
           {"pass-by-value",
            [](TensorAttributesT& tensor) { tensor.is_runtime_pass_by_value = true; }}};
    for(const char* name : {"descale_q", "descale_k", "descale_v"})
    {
        for(const auto& entry : mutations)
        {
            const std::string& mutationName = entry.first;
            const auto& mutation = entry.second;
            SCOPED_TRACE(mutationName + " " + name);
            const GraphTest test{
                mutateGraph(createSdpaFwdFp8Graph(/*withDescale=*/true),
                            [&](GraphT& graph) { mutation(findTensor(graph, name)); }),
                mutationName + " " + name};
            EXPECT_FALSE(_planBuilder.isApplicable(_handle, test.graphWrapper()));
        }
    }
}

// A node that references a descale UID the graph does not define must decline, not throw
// std::out_of_range out of isApplicable.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableDeclinesFp8DescaleUidMissingFromGraph)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    SKIP_IF_NO_DEVICES();
    if(hip_kernel_provider_common::getDeviceString(_handle.getStream()) != "gfx942")
    {
        GTEST_SKIP() << "fp8 forward kernels are gfx942-only";
    }

    const GraphTest control{createSdpaFwdFp8Graph(/*withDescale=*/true), "unmodified fp8 graph"};
    ASSERT_TRUE(_planBuilder.isApplicable(_handle, control.graphWrapper()));

    for(const auto& entry : {std::pair{"descale_q", &SdpaAttributesT::descale_q_tensor_uid},
                             std::pair{"descale_k", &SdpaAttributesT::descale_k_tensor_uid},
                             std::pair{"descale_v", &SdpaAttributesT::descale_v_tensor_uid}})
    {
        const std::string name = std::string("missing ") + entry.first;
        const auto uidField = entry.second;
        SCOPED_TRACE(name);
        const GraphTest test{
            mutateGraph(createSdpaFwdFp8Graph(/*withDescale=*/true),
                        [uidField](GraphT& graph) {
                            graph.nodes.front()->attributes.AsSdpaAttributes()->*uidField
                                = maxTensorUid(graph) + 1;
                        }),
            name};
        EXPECT_FALSE(_planBuilder.isApplicable(_handle, test.graphWrapper()));
    }
}

// The kernel reads each fp8 descale as an FP32 value, so any other dtype must decline rather
// than have its bytes reinterpreted as a float.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsFp8DescaleThatIsNotFloat)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    SKIP_IF_NO_DEVICES();
    if(hip_kernel_provider_common::getDeviceString(_handle.getStream()) != "gfx942")
    {
        GTEST_SKIP() << "fp8 forward kernels are gfx942-only";
    }

    const GraphTest control{createSdpaFwdFp8Graph(/*withDescale=*/true), "unmodified fp8 graph"};
    ASSERT_TRUE(_planBuilder.isApplicable(_handle, control.graphWrapper()));

    for(const std::string name : {"descale_q", "descale_k", "descale_v"})
    {
        for(const DataType dataType :
            {DataType::BFLOAT16, DataType::HALF, DataType::FP8_E4M3_FNUZ, DataType::INT32})
        {
            const std::string description = name + " " + EnumNameDataType(dataType);
            SCOPED_TRACE(description);
            const GraphTest test{
                mutateGraph(createSdpaFwdFp8Graph(/*withDescale=*/true),
                            [&](GraphT& graph) { findTensor(graph, name).data_type = dataType; }),
                description};
            EXPECT_FALSE(_planBuilder.isApplicable(_handle, test.graphWrapper()));
        }
    }
}

// The mode names the MMA path: cuDNN treats FP8_E4M3 (the sdpa_fp8() default) and FP8_E5M2
// as one FP8 path. The FP8_E4M3_FNUZ input encoding is a separate check.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableFp8MmaCoreModePolicy)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    SKIP_IF_NO_DEVICES();
    if(hip_kernel_provider_common::getDeviceString(_handle.getStream()) != "gfx942")
    {
        GTEST_SKIP() << "fp8 forward kernels are gfx942-only";
    }

    const std::vector<std::pair<DataType, bool>> policy = {
        {DataType::UNSET, true},
        {DataType::FP8_E4M3, true},
        {DataType::FP8_E5M2, true},
        {DataType::HALF, false},
        {DataType::BFLOAT16, false},
        {DataType::FLOAT, false},
        {DataType::FP8_E8M0, false},
        {DataType::FP8_E4M3_FNUZ, false},
        {DataType::FP8_E5M2_FNUZ, false},
    };

    for(const auto& [mode, accepted] : policy)
    {
        const auto builder = createSdpaFwdFp8Graph(
            /*withDescale=*/true, {1, 1, 1, 1}, /*qStrides=*/{}, /*vStrides=*/{}, mode);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_EQ(_planBuilder.isApplicable(_handle, graph), accepted)
            << "FP8_E4M3_FNUZ inputs, mma_core_mode = " << EnumNameDataType(mode);
    }
}

// The gfx942 fp8 causal kernel computes every Q tile after the first wrongly (AITER issue
// #7593, ALMIOPEN-3392), so the engine declines fp8 causal graphs with S_q past one Q tile,
// whether the graph is bottom-right causal or top-left causal at S_q == S_kv, with or
// without stats. One-tile causal, no-mask fp8 and bf16 causal stay served.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableDeclinesFp8CausalPastOneQTile)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    SKIP_IF_NO_DEVICES();
    if(hip_kernel_provider_common::getDeviceString(_handle.getStream()) != "gfx942")
    {
        GTEST_SKIP() << "fp8 forward kernels are gfx942-only";
    }

    const fmha_v3_fwdConfig* causal
        = findGfx942Fp8Hd128BatchRow(plan_utils::MaskType::BOTTOM_RIGHT_CAUSAL);
    const fmha_v3_fwdConfig* noMask = findGfx942Fp8Hd128BatchRow(plan_utils::MaskType::NO_MASK);
    ASSERT_NE(causal, nullptr);
    ASSERT_NE(noMask, nullptr);

    // configToCompatibleGraph emits the top-left causal flags for this copy; the engine
    // maps it back onto the bottom-right causal row at S_q == S_kv.
    fmha_v3_fwdConfig topLeft = *causal;
    topLeft.mask = static_cast<int>(plan_utils::MaskType::TOP_LEFT_CAUSAL);

    const int64_t ts = causal->ts_qo;

    struct Case
    {
        const fmha_v3_fwdConfig* row;
        int64_t seqQ;
        int64_t seqKv;
        bool expected;
        const char* label;
    };
    const std::vector<Case> cases = {
        {causal, ts + 1, ts + 1, false, "bottom-right, one row past a Q tile"},
        {causal, 2 * ts, 2 * ts, false, "bottom-right, two Q tiles"},
        {causal, 2 * ts, ts + 44, false, "bottom-right, S_q > S_kv past a Q tile"},
        {&topLeft, ts + 1, ts + 1, false, "top-left at S_q == S_kv, one row past a Q tile"},
        {&topLeft, 2 * ts, 2 * ts, false, "top-left at S_q == S_kv, two Q tiles"},
        {causal, ts, ts, true, "bottom-right, one Q tile"},
        {causal, ts, 4 * ts, true, "bottom-right, one Q tile against a long K/V"},
        {&topLeft, ts, ts, true, "top-left at S_q == S_kv, one Q tile"},
        {noMask, 4 * ts, 4 * ts, true, "no mask, four Q tiles"},
    };

    for(const bool withStats : {false, true})
    {
        for(const auto& testCase : cases)
        {
            SCOPED_TRACE(std::string(testCase.label) + (withStats ? ", stats" : ""));
            const auto builder
                = configToCompatibleGraph(*testCase.row, withStats, testCase.seqQ, testCase.seqKv);
            const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
                builder.GetBufferPointer(), builder.GetSize());
            EXPECT_EQ(_planBuilder.isApplicable(_handle, graphWrapper), testCase.expected);
        }

        // bf16 control: the top-left causal bf16 graph two Q tiles long stays served, so
        // the decline is fp8-only.
        SCOPED_TRACE(std::string("bf16 top-left causal, S_q == S_kv == 512")
                     + (withStats ? ", stats" : ""));
        const auto bf16Builder = createSdpaFwdGraph({4, 8, 512, 128},
                                                    {4, 8, 512, 128},
                                                    DataType::BFLOAT16,
                                                    DataType::FLOAT,
                                                    false,
                                                    true,
                                                    withStats,
                                                    false,
                                                    false,
                                                    true);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper bf16Graph(
            bf16Builder.GetBufferPointer(), bf16Builder.GetSize());
        EXPECT_EQ(_planBuilder.isApplicable(_handle, bf16Graph),
                  hasBatchCausalBf16Hd128Row("gfx942"));
    }
}

TEST_F(TestSdpaFwdPlanBuilder, GetMaxWorkspaceSizeCalculatesCorrectly)
{
    // Create an SDPA graph with known dimensions (withStats = false by default)
    const auto builder = hipdnn_test_sdk::utilities::createValidSdpaFwdGraph();

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the workspace size from the plan builder
    const Settings settings;
    const size_t workspaceSize = _planBuilder.getMaxWorkspaceSize(_handle, graphWrapper, settings);

    // Forward-only kernel uses LDS internally, no external workspace needed
    // LSE (when present) is an optional output tensor (stats_tensor_uid), not workspace
    // The default test graph has withStats = false, so workspace should be 0
    EXPECT_EQ(workspaceSize, 0u);
}

// =============================================================================
// Canonical mask-attribute policy (resolveDiagonalBand + getMaskType)
// =============================================================================
//
// These tests exercise the shared mask policy directly through
// plan_utils::resolveDiagonalBand and plan_utils::getMaskType rather than through isApplicable. A deprecated causal
// boolean is merged with the stored bounds and alignment (see
// plan_utils::resolveDiagonalBand); only setting both booleans throws. The policy is
// hardware-agnostic (it runs before any device dispatch and independent of the
// kernel registry), so testing the helper keeps the assertions meaningful on
// any device — including this gfx950 box. Driving the policy through
// isApplicable would not discriminate the policy result from the unrelated "no
// matching kernel" rejection that gfx950 produces for causal configurations
// (the gfx950 forward registry carries NO_MASK rows only).

// Extract the diagonal band from a graph buffer and classify the mask.
plan_utils::MaskType classifyMask(const flatbuffers::FlatBufferBuilder& builder)
{
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    const auto& attrs = graphWrapper.nodeWrappers()
                            .front()
                            ->attributesAs<hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes>();
    const auto band = plan_utils::resolveDiagonalBand(attrs);
    return plan_utils::getMaskType(band.leftBound, band.rightBound, band.alignment);
}

// cuDNN's default: no attn_scale_value and no scale tensor means no scaling.
TEST_F(TestSdpaFwdPlanBuilder, AbsentAttnScaleValueIsOne)
{
    const auto builder = createSdpaFwdGraphWithMask(
        /*causalMask=*/false,
        /*causalMaskBottomRight=*/false,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::TOP_LEFT);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    const auto& attrs = graphWrapper.nodeWrappers()
                            .front()
                            ->attributesAs<hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes>();
    ASSERT_FALSE(attrs.attn_scale_value().has_value());
    EXPECT_EQ(plan_utils::attnScaleOrDefault(attrs), 1.0f);
}

class TestSdpaFwdDeprecatedCausalMask : public ::testing::TestWithParam<DeprecatedCausalMaskCase>
{
};

TEST_P(TestSdpaFwdDeprecatedCausalMask, Classifies)
{
    const auto& param = GetParam();
    const auto builder = createSdpaFwdGraphWithMask(param.causalMask,
                                                    param.causalMaskBottomRight,
                                                    param.leftBound,
                                                    param.rightBound,
                                                    param.alignment);

    if(!param.expected.has_value())
    {
        EXPECT_THROW(classifyMask(builder), hipdnn_plugin_sdk::HipdnnPluginException);
        return;
    }
    plan_utils::MaskType maskType = plan_utils::MaskType::NO_MASK;
    EXPECT_NO_THROW(maskType = classifyMask(builder));
    EXPECT_EQ(maskType, param.expected.value());
}

INSTANTIATE_TEST_SUITE_P(,
                         TestSdpaFwdDeprecatedCausalMask,
                         ::testing::ValuesIn(deprecatedCausalMaskCases()),
                         deprecatedCausalMaskCaseName);

// The graph's left_bound follows cuDNN (L keys ending at the diagonal, diagonal
// included); the band the kernels take is FlashAttention's window_size_left, L - 1.
TEST(TestSdpaFwdResolveDiagonalBand, ConvertsCudnnLeftBoundToWindowLeft)
{
    // Literal expectations, so the test does not restate the conversion it checks.
    for(const auto& [leftBound, expectedWindowLeft] : {std::pair<int64_t, int64_t>{-1, -1},
                                                       std::pair<int64_t, int64_t>{1, 0},
                                                       std::pair<int64_t, int64_t>{2, 1},
                                                       std::pair<int64_t, int64_t>{64, 63}})
    {
        const auto builder = createSdpaFwdGraphWithMask(
            /*causalMask=*/false,
            /*causalMaskBottomRight=*/false,
            leftBound,
            /*rightBound=*/0,
            hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::TOP_LEFT);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        const auto& attrs
            = graphWrapper.nodeWrappers()
                  .front()
                  ->attributesAs<hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes>();

        const auto band = plan_utils::resolveDiagonalBand(attrs);
        EXPECT_EQ(band.leftBound, expectedWindowLeft) << "left_bound=" << leftBound;
        EXPECT_EQ(band.rightBound, 0);
    }
}

// =============================================================================
// plan_utils::makeCoveringBoundsUnbound
// =============================================================================
//
// A window that already covers the whole sequence span masks nothing on that
// side, so it classifies as the plain causal or unmasked kernel. Narrower windows
// stay sliding windows. Spans: top-left left=seqLenQ-1 right=seqLenKv-1;
// bottom-right left=seqLenKv-1 right=seqLenQ-1.

namespace
{
using hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment;

constexpr int64_t COVERING_SEQ_LEN_Q = 128;
constexpr int64_t COVERING_SEQ_LEN_KV = 512;

plan_utils::MaskType classifyAfterUnbounding(int64_t leftBound,
                                             int64_t rightBound,
                                             DiagonalAlignment alignment,
                                             int64_t seqLenQ = COVERING_SEQ_LEN_Q,
                                             int64_t seqLenKv = COVERING_SEQ_LEN_KV)
{
    const auto band = plan_utils::makeCoveringBoundsUnbound(
        {leftBound, rightBound, alignment}, seqLenQ, seqLenKv);
    return plan_utils::getMaskType(band.leftBound, band.rightBound, band.alignment);
}
} // namespace

TEST(TestSdpaFwdMakeCoveringBoundsUnbound, TopLeftCoveringLeftBoundIsCausal)
{
    EXPECT_EQ(classifyAfterUnbounding(127, 0, DiagonalAlignment::TOP_LEFT),
              plan_utils::MaskType::TOP_LEFT_CAUSAL);
    EXPECT_EQ(classifyAfterUnbounding(126, 0, DiagonalAlignment::TOP_LEFT),
              plan_utils::MaskType::SLIDING_WINDOW);
}

TEST(TestSdpaFwdMakeCoveringBoundsUnbound, TopLeftCoveringRightBoundIsNoMask)
{
    EXPECT_EQ(classifyAfterUnbounding(-1, 511, DiagonalAlignment::TOP_LEFT),
              plan_utils::MaskType::NO_MASK);
    EXPECT_EQ(classifyAfterUnbounding(-1, 510, DiagonalAlignment::TOP_LEFT),
              plan_utils::MaskType::SLIDING_WINDOW);
}

TEST(TestSdpaFwdMakeCoveringBoundsUnbound, BottomRightCoveringLeftBoundIsCausal)
{
    EXPECT_EQ(classifyAfterUnbounding(511, 0, DiagonalAlignment::BOTTOM_RIGHT),
              plan_utils::MaskType::BOTTOM_RIGHT_CAUSAL);
    EXPECT_EQ(classifyAfterUnbounding(510, 0, DiagonalAlignment::BOTTOM_RIGHT),
              plan_utils::MaskType::SLIDING_WINDOW);
}

TEST(TestSdpaFwdMakeCoveringBoundsUnbound, BottomRightCoveringRightBoundIsNoMask)
{
    EXPECT_EQ(classifyAfterUnbounding(-1, 127, DiagonalAlignment::BOTTOM_RIGHT),
              plan_utils::MaskType::NO_MASK);
    EXPECT_EQ(classifyAfterUnbounding(-1, 126, DiagonalAlignment::BOTTOM_RIGHT),
              plan_utils::MaskType::SLIDING_WINDOW);
}

TEST(TestSdpaFwdMakeCoveringBoundsUnbound, BothBoundsCoveringIsNoMask)
{
    EXPECT_EQ(classifyAfterUnbounding(127, 511, DiagonalAlignment::TOP_LEFT),
              plan_utils::MaskType::NO_MASK);
    EXPECT_EQ(classifyAfterUnbounding(-1, -1, DiagonalAlignment::TOP_LEFT),
              plan_utils::MaskType::NO_MASK);
}

TEST(TestSdpaFwdMakeCoveringBoundsUnbound, BoundsInsideSequencePassThroughUnchanged)
{
    for(const auto alignment : {DiagonalAlignment::TOP_LEFT, DiagonalAlignment::BOTTOM_RIGHT})
    {
        const auto band = plan_utils::makeCoveringBoundsUnbound(
            {10, 20, alignment}, COVERING_SEQ_LEN_Q, COVERING_SEQ_LEN_KV);
        EXPECT_EQ(band.leftBound, 10);
        EXPECT_EQ(band.rightBound, 20);
        EXPECT_EQ(band.alignment, alignment);
    }
}

// A raw int64 bound of 4294967298 would wrap to 2 in an int32 kernel field and
// shrink the window; once covering it is the unbounded request instead.
TEST(TestSdpaFwdMakeCoveringBoundsUnbound, HugeCoveringBoundBecomesUnboundedRequest)
{
    constexpr int64_t HUGE_BOUND = 4294967298;
    const auto band = plan_utils::makeCoveringBoundsUnbound(
        {HUGE_BOUND, 0, DiagonalAlignment::TOP_LEFT}, COVERING_SEQ_LEN_Q, COVERING_SEQ_LEN_KV);
    EXPECT_EQ(band.leftBound, -1);
    EXPECT_EQ(plan_utils::getMaskType(band.leftBound, band.rightBound, band.alignment),
              plan_utils::MaskType::TOP_LEFT_CAUSAL);

    constexpr auto SEQ_Q = static_cast<int32_t>(COVERING_SEQ_LEN_Q);
    constexpr auto SEQ_KV = static_cast<int32_t>(COVERING_SEQ_LEN_KV);
    EXPECT_EQ(plan_utils::computeMaskCoordinates(
                  static_cast<int32_t>(band.leftBound), 0, SEQ_Q, SEQ_KV, true),
              plan_utils::computeMaskCoordinates(SEQ_Q - 1, 0, SEQ_Q, SEQ_KV, true));
}

TEST(TestSdpaFwdMakeCoveringBoundsUnbound, HugeBoundBelowHugeSequenceStaysSlidingWindow)
{
    constexpr int64_t HUGE_BOUND = 4294967298;
    constexpr int64_t HUGE_SEQ_LEN = int64_t{1} << 40;
    const auto band = plan_utils::makeCoveringBoundsUnbound(
        {HUGE_BOUND, 0, DiagonalAlignment::TOP_LEFT}, HUGE_SEQ_LEN, HUGE_SEQ_LEN);
    EXPECT_EQ(band.leftBound, HUGE_BOUND);
    EXPECT_EQ(plan_utils::getMaskType(band.leftBound, band.rightBound, band.alignment),
              plan_utils::MaskType::SLIDING_WINDOW);
}

// A sequence length of 0 or 1 gives a span <= 0, so a causal right bound of 0
// covers it and the mask is dropped on that side.
TEST(TestSdpaFwdMakeCoveringBoundsUnbound, SingleTokenSequenceDropsCausalMaskOnItsAxis)
{
    EXPECT_EQ(classifyAfterUnbounding(-1, 0, DiagonalAlignment::TOP_LEFT, 128, 1),
              plan_utils::MaskType::NO_MASK);
    EXPECT_EQ(classifyAfterUnbounding(-1, 0, DiagonalAlignment::BOTTOM_RIGHT, 1, 128),
              plan_utils::MaskType::NO_MASK);
    EXPECT_EQ(classifyAfterUnbounding(-1, 0, DiagonalAlignment::TOP_LEFT, 1, 128),
              plan_utils::MaskType::TOP_LEFT_CAUSAL);
    EXPECT_EQ(classifyAfterUnbounding(-1, 0, DiagonalAlignment::BOTTOM_RIGHT, 128, 1),
              plan_utils::MaskType::BOTTOM_RIGHT_CAUSAL);
}

// Modern bounds-trio path (no deprecated boolean set). An unset bound is treated
// as unbounded (-1), so a partially specified trio still derives the mask it
// describes.

TEST_F(TestSdpaFwdPlanBuilder, MaskBoundsTrioRightZeroLeftUnsetDerivesTopLeftCausal)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    // The canonical causal request: left unbounded (unset) with right_bound=0.
    // An unset left bound must be read as unbounded, not as "no mask".
    const auto builder = createSdpaFwdGraphWithMask(
        /*causalMask=*/false,
        /*causalMaskBottomRight=*/false,
        flatbuffers::nullopt,
        flatbuffers::Optional<int64_t>(0),
        DiagonalAlignment::TOP_LEFT);

    plan_utils::MaskType maskType = plan_utils::MaskType::NO_MASK;
    EXPECT_NO_THROW(maskType = classifyMask(builder));
    EXPECT_EQ(maskType, plan_utils::MaskType::TOP_LEFT_CAUSAL);
}

TEST_F(TestSdpaFwdPlanBuilder, MaskBoundsTrioRightZeroBottomRightDerivesBottomRightCausal)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    // Same causal request with bottom-right diagonal alignment.
    const auto builder = createSdpaFwdGraphWithMask(
        /*causalMask=*/false,
        /*causalMaskBottomRight=*/false,
        flatbuffers::nullopt,
        flatbuffers::Optional<int64_t>(0),
        DiagonalAlignment::BOTTOM_RIGHT);

    plan_utils::MaskType maskType = plan_utils::MaskType::NO_MASK;
    EXPECT_NO_THROW(maskType = classifyMask(builder));
    EXPECT_EQ(maskType, plan_utils::MaskType::BOTTOM_RIGHT_CAUSAL);
}

TEST_F(TestSdpaFwdPlanBuilder, MaskBoundsTrioExplicitCausalBoundsDeriveTopLeftCausal)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    // Explicit unbounded-left (left=-1) with right_bound=0 matches the unset case.
    const auto builder = createSdpaFwdGraphWithMask(
        /*causalMask=*/false,
        /*causalMaskBottomRight=*/false,
        flatbuffers::Optional<int64_t>(-1),
        flatbuffers::Optional<int64_t>(0),
        DiagonalAlignment::TOP_LEFT);

    plan_utils::MaskType maskType = plan_utils::MaskType::NO_MASK;
    EXPECT_NO_THROW(maskType = classifyMask(builder));
    EXPECT_EQ(maskType, plan_utils::MaskType::TOP_LEFT_CAUSAL);
}

TEST_F(TestSdpaFwdPlanBuilder, MaskBoundsTrioBothUnsetDerivesNoMask)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    const auto builder = createSdpaFwdGraphWithMask(
        /*causalMask=*/false,
        /*causalMaskBottomRight=*/false,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        DiagonalAlignment::TOP_LEFT);

    plan_utils::MaskType maskType = plan_utils::MaskType::SLIDING_WINDOW;
    EXPECT_NO_THROW(maskType = classifyMask(builder));
    EXPECT_EQ(maskType, plan_utils::MaskType::NO_MASK);
}

TEST_F(TestSdpaFwdPlanBuilder, MaskBoundsTrioBothUnboundedDerivesNoMask)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    const auto builder = createSdpaFwdGraphWithMask(
        /*causalMask=*/false,
        /*causalMaskBottomRight=*/false,
        flatbuffers::Optional<int64_t>(-1),
        flatbuffers::Optional<int64_t>(-1),
        DiagonalAlignment::TOP_LEFT);

    plan_utils::MaskType maskType = plan_utils::MaskType::SLIDING_WINDOW;
    EXPECT_NO_THROW(maskType = classifyMask(builder));
    EXPECT_EQ(maskType, plan_utils::MaskType::NO_MASK);
}

TEST_F(TestSdpaFwdPlanBuilder, MaskBoundsTrioSymmetricWindowDerivesSlidingWindow)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    const auto builder = createSdpaFwdGraphWithMask(
        /*causalMask=*/false,
        /*causalMaskBottomRight=*/false,
        flatbuffers::Optional<int64_t>(64),
        flatbuffers::Optional<int64_t>(64),
        DiagonalAlignment::TOP_LEFT);

    plan_utils::MaskType maskType = plan_utils::MaskType::NO_MASK;
    EXPECT_NO_THROW(maskType = classifyMask(builder));
    EXPECT_EQ(maskType, plan_utils::MaskType::SLIDING_WINDOW);
}

TEST_F(TestSdpaFwdPlanBuilder, MaskBoundsTrioLeftOnlyDerivesSlidingWindow)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    // A bounded left with an unset (unbounded) right is a one-sided window.
    const auto builder = createSdpaFwdGraphWithMask(
        /*causalMask=*/false,
        /*causalMaskBottomRight=*/false,
        flatbuffers::Optional<int64_t>(64),
        flatbuffers::nullopt,
        DiagonalAlignment::TOP_LEFT);

    plan_utils::MaskType maskType = plan_utils::MaskType::NO_MASK;
    EXPECT_NO_THROW(maskType = classifyMask(builder));
    EXPECT_EQ(maskType, plan_utils::MaskType::SLIDING_WINDOW);
}

// =============================================================================
// Byte-stride overflow guard
// =============================================================================

// Helper: create a forward SDPA graph with explicit strides for all tensors.
auto createSdpaFwdGraphWithStrides(const std::vector<int64_t>& dims,
                                   const std::vector<int64_t>& qStrides,
                                   const std::vector<int64_t>& kStrides,
                                   const std::vector<int64_t>& vStrides,
                                   const std::vector<int64_t>& oStrides)
{
    const std::vector<int64_t> kDims = {dims[0], dims[1], dims[2], dims[3]};
    const std::vector<int64_t> oDims = {dims[0], dims[1], dims[2], dims[3]};

    return hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(
        dims,
        qStrides,
        kDims,
        kStrides,
        dims,
        vStrides,
        oDims,
        oStrides,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsOversizedByteStrides)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // A batch stride just above UINT32_MAX / 2 will overflow when scaled to
    // bytes (stride * sizeof(bf16)).  The engine must decline via isApplicable.
    constexpr int64_t K_OVERFLOW_STRIDE = static_cast<int64_t>(UINT32_MAX) / 2 + 1;
    const std::vector<int64_t> dims = {4, 8, 256, 128};
    const std::vector<int64_t> overflowStrides
        = {K_OVERFLOW_STRIDE, static_cast<int64_t>(256 * 128), 128, 1};
    const std::vector<int64_t> normalStrides = hipdnn_data_sdk::utilities::generateStrides(dims);

    // Q has overflow stride
    const auto builderQ = createSdpaFwdGraphWithStrides(
        dims, overflowStrides, normalStrides, normalStrides, normalStrides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gwQ(
        builderQ.GetBufferPointer(), builderQ.GetSize());
    EXPECT_FALSE(_planBuilder.isApplicable(_handle, gwQ));

    // K has overflow stride
    const auto builderK = createSdpaFwdGraphWithStrides(
        dims, normalStrides, overflowStrides, normalStrides, normalStrides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gwK(
        builderK.GetBufferPointer(), builderK.GetSize());
    EXPECT_FALSE(_planBuilder.isApplicable(_handle, gwK));

    // Normal strides pass
    const auto builderOk = createSdpaFwdGraphWithStrides(
        dims, normalStrides, normalStrides, normalStrides, normalStrides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gwOk(
        builderOk.GetBufferPointer(), builderOk.GetSize());
    EXPECT_TRUE(_planBuilder.isApplicable(_handle, gwOk));
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableRejectsSinkToken)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // The same graph is accepted without the sink and declined with it: the vendored kernels
    // cannot add the sink logit to the softmax denominator.
    const auto base = createSdpaFwdGraph();
    const auto withSinkBuilder = addSinkToken(base);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper withSink(
        withSinkBuilder.GetBufferPointer(), withSinkBuilder.GetSize());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper withoutSink(
        base.GetBufferPointer(), base.GetSize());

    EXPECT_TRUE(_planBuilder.isApplicable(_handle, withoutSink));
    EXPECT_FALSE(_planBuilder.isApplicable(_handle, withSink));
}

// =============================================================================
// Kernarg range guards
// =============================================================================

// The predicates every per-field guard is built from, at their exact
// boundaries. Pure functions, so these run without a device.

TEST(TestSdpaKernargRanges, DimFitsU32AcceptsItsLimit)
{
    EXPECT_TRUE(plan_utils::dimFitsU32("batch", static_cast<int64_t>(UINT32_MAX)));
}

TEST(TestSdpaKernargRanges, DimFitsU32RejectsOnePastItsLimit)
{
    EXPECT_FALSE(plan_utils::dimFitsU32("batch", static_cast<int64_t>(UINT32_MAX) + 1));
}

TEST(TestSdpaKernargRanges, DimFitsU32RejectsANegativeDimension)
{
    EXPECT_FALSE(plan_utils::dimFitsU32("batch", -1));
}

TEST(TestSdpaKernargRanges, DimFitsI32AcceptsItsLimit)
{
    EXPECT_TRUE(plan_utils::dimFitsI32("seqlen_q", static_cast<int64_t>(INT32_MAX)));
}

TEST(TestSdpaKernargRanges, DimFitsI32RejectsOnePastItsLimit)
{
    EXPECT_FALSE(plan_utils::dimFitsI32("seqlen_q", static_cast<int64_t>(INT32_MAX) + 1));
}

TEST(TestSdpaKernargRanges, DimFitsI32RejectsANegativeDimension)
{
    EXPECT_FALSE(plan_utils::dimFitsI32("seqlen_q", -1));
}

TEST(TestSdpaKernargRanges, ByteStrideFitsU32AcceptsItsLimit)
{
    EXPECT_TRUE(plan_utils::byteStrideFitsU32("stride_q", static_cast<int64_t>(UINT32_MAX) / 2, 2));
}

TEST(TestSdpaKernargRanges, ByteStrideFitsU32RejectsOnePastItsLimit)
{
    EXPECT_FALSE(
        plan_utils::byteStrideFitsU32("stride_q", static_cast<int64_t>(UINT32_MAX) / 2 + 1, 2));
}

// The predicate divides instead of multiplying, so an element count whose byte
// product does not even fit in int64 is declined rather than wrapped into
// range.
TEST(TestSdpaKernargRanges, ByteStrideFitsU32DeclinesAnElementCountThatOverflowsTheProduct)
{
    EXPECT_FALSE(plan_utils::byteStrideFitsU32("stride_q", (int64_t{1} << 62) + 1, 2));
}

// Both Ts kernargs fold a tile size into the element size, which shrinks the
// accepted element range by that factor.
TEST(TestSdpaKernargRanges, ByteStrideFitsU32FoldsInATileFactor)
{
    constexpr int64_t K_TILE_BYTES = int64_t{2} * 192;
    EXPECT_TRUE(plan_utils::byteStrideFitsU32(
        "Ts", static_cast<int64_t>(UINT32_MAX) / K_TILE_BYTES, K_TILE_BYTES));
    EXPECT_FALSE(plan_utils::byteStrideFitsU32(
        "Ts", static_cast<int64_t>(UINT32_MAX) / K_TILE_BYTES + 1, K_TILE_BYTES));
}

TEST(TestSdpaKernargRanges, ByteStrideFitsU32RejectsANonPositiveElementSize)
{
    EXPECT_FALSE(plan_utils::byteStrideFitsU32("Ts", 1, 0));
}

// Build a forward graph with per-tensor dims and one explicit stride set, so a
// dimension can be driven to the limit of its field without the contiguous
// stride for that shape tripping the byte-stride guard first. The strides
// describe a [1, 1, 256, 128] tile, so only the dimension at its limit may have
// an extent above that tile's: O must not overlap itself. Only descriptors are
// built, so the dims cost no memory.
auto createSdpaFwdGraphForDims(const std::vector<int64_t>& qDims,
                               const std::vector<int64_t>& kDims,
                               const std::vector<int64_t>& vDims)
{
    const std::vector<int64_t> oDims = {qDims[0], qDims[1], qDims[2], vDims[3]};
    const std::vector<int64_t> strides = {32768, 32768, 128, 1};
    return hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(
        qDims,
        strides,
        kDims,
        strides,
        vDims,
        strides,
        oDims,
        strides,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
}

struct FwdDimRangeCase
{
    const char* label;
    std::vector<int64_t> qDims;
    std::vector<int64_t> kDims;
    std::vector<int64_t> vDims;
};

constexpr int64_t K_U32_DIM_LIMIT = static_cast<int64_t>(UINT32_MAX);
constexpr int64_t K_I32_DIM_LIMIT = static_cast<int64_t>(INT32_MAX);

// Batch and the head counts reach the kernel through a uint32 field or an
// unsigned grid dimension; the sequence lengths take the signed limit because
// the launch grid's ceil-division is evaluated in unsigned int.
TEST_P(TestSdpaFwdPlanBuilderOnArch, IsApplicableAcceptsDimensionsAtTheir32BitLimits)
{
    const std::vector<FwdDimRangeCase> cases = {
        {"batch at UINT32_MAX",
         {K_U32_DIM_LIMIT, 1, 256, 128},
         {K_U32_DIM_LIMIT, 1, 256, 128},
         {K_U32_DIM_LIMIT, 1, 256, 128}},
        {"nhead_q at UINT32_MAX",
         {1, K_U32_DIM_LIMIT, 256, 128},
         {1, 1, 256, 128},
         {1, 1, 256, 128}},
        {"nhead_kv at UINT32_MAX",
         {1, K_U32_DIM_LIMIT, 256, 128},
         {1, K_U32_DIM_LIMIT, 256, 128},
         {1, K_U32_DIM_LIMIT, 256, 128}},
        {"seqlen_q at INT32_MAX", {1, 1, K_I32_DIM_LIMIT, 128}, {1, 1, 256, 128}, {1, 1, 256, 128}},
        {"seqlen_kv at INT32_MAX",
         {1, 1, 256, 128},
         {1, 1, K_I32_DIM_LIMIT, 128},
         {1, 1, K_I32_DIM_LIMIT, 128}},
    };

    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.label);
        const auto builder
            = createSdpaFwdGraphForDims(testCase.qDims, testCase.kDims, testCase.vDims);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gw(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(_planBuilder.isApplicable(_handle, gw));
    }
}

TEST_P(TestSdpaFwdPlanBuilderOnArch, IsApplicableDeclinesDimensionsPastTheir32BitLimits)
{
    const std::vector<FwdDimRangeCase> cases = {
        {"batch one past UINT32_MAX",
         {K_U32_DIM_LIMIT + 1, 1, 256, 128},
         {K_U32_DIM_LIMIT + 1, 1, 256, 128},
         {K_U32_DIM_LIMIT + 1, 1, 256, 128}},
        {"nhead_q one past UINT32_MAX",
         {1, K_U32_DIM_LIMIT + 1, 256, 128},
         {1, 1, 256, 128},
         {1, 1, 256, 128}},
        {"nhead_kv one past UINT32_MAX",
         {1, K_U32_DIM_LIMIT + 1, 256, 128},
         {1, K_U32_DIM_LIMIT + 1, 256, 128},
         {1, K_U32_DIM_LIMIT + 1, 256, 128}},
        {"seqlen_q one past INT32_MAX",
         {1, 1, K_I32_DIM_LIMIT + 1, 128},
         {1, 1, 256, 128},
         {1, 1, 256, 128}},
        {"seqlen_kv one past INT32_MAX",
         {1, 1, 256, 128},
         {1, 1, K_I32_DIM_LIMIT + 1, 128},
         {1, 1, K_I32_DIM_LIMIT + 1, 128}},
    };

    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.label);
        const auto builder
            = createSdpaFwdGraphForDims(testCase.qDims, testCase.kDims, testCase.vDims);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gw(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(_planBuilder.isApplicable(_handle, gw));
    }
}

// The head dims are narrowed to int for the kernel-registry lookup, so a head
// dim whose low 32 bits are a supported value used to resolve a kernel built
// for that supported value. The registry set {64, 128, 192} is what bounds the
// head dims in practice, which is why there is no case at INT32_MAX here. Each
// wrapped case is declined by two checks, either of which suffices: the 32-bit
// head-dim gate, and the rule that a sequence stride must be at least the
// tensor's head dim (createSdpaFwdGraphForDims's sequence stride is 128). No
// stride set isolates the gate, because a sequence stride at least the wrapped
// head dim fails the 32-bit byte-stride check. So the test pins that a wrapped
// head dim is declined, not which check declines it. One batch and one head
// keep O inside the tile, so the control case is accepted.
TEST_P(TestSdpaFwdPlanBuilderOnArch, IsApplicableDeclinesHeadDimsThatTruncateToASupportedValue)
{
    constexpr int64_t K_WRAPS_TO_128 = (int64_t{1} << 32) + 128;

    const std::vector<FwdDimRangeCase> cases = {
        {"supported head dims (control)", {1, 1, 256, 128}, {1, 1, 256, 128}, {1, 1, 256, 128}},
        {"hdim_qk wraps to 128",
         {1, 1, 256, K_WRAPS_TO_128},
         {1, 1, 256, K_WRAPS_TO_128},
         {1, 1, 256, 128}},
        {"hdim_v wraps to 128", {1, 1, 256, 128}, {1, 1, 256, 128}, {1, 1, 256, K_WRAPS_TO_128}},
    };

    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.label);
        const auto builder
            = createSdpaFwdGraphForDims(testCase.qDims, testCase.kDims, testCase.vDims);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gw(
            builder.GetBufferPointer(), builder.GetSize());
        const bool isControl = testCase.label == std::string("supported head dims (control)");
        EXPECT_EQ(_planBuilder.isApplicable(_handle, gw), isControl);
    }
}

// ts_qo of the row isApplicable resolves for an hd128 no-mask batch graph of
// `dtype`, at the conversion getBf16ConvertMode asks for: RTNA (1) for fp8 and
// RTNE (0) for bf16.
std::optional<int> resolveFwdTileSizeQo(const std::string& archId, const std::string& dtype)
{
    const auto bf16Cvt = (dtype == "fp8bf16") ? hip_kernel_provider_common::RoundingMode::RTNA
                                              : hip_kernel_provider_common::RoundingMode::RTNE;
    const auto key = fwdKernelNameKey(archId,
                                      dtype,
                                      128,
                                      128,
                                      plan_utils::MaskType::NO_MASK,
                                      bf16Cvt,
                                      hip_kernel_provider_common::BatchMode::BATCH);
    if(key.empty())
    {
        return std::nullopt;
    }
    return cfg_fmha_fwd.at(key).ts_qo;
}

// s_Ts is tileSizeQo * stride_q * bytes-per-element, computed in unsigned int.
// The per-field stride guard only bounds stride_q * bytes-per-element, so the
// tile factor is what this guard adds: the accepted stride shrinks by ts_qo.
// The element size is the resolved input size, two bytes for bf16 and one for
// fp8, so the fp8 boundary sits at twice the bf16 one for the same ts_qo.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableBoundsTheTsProductByTheResolvedTileSize)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    const auto tileSizeQo = resolveFwdTileSizeQo(deviceString, "bf16");
    ASSERT_TRUE(tileSizeQo.has_value()) << "no bf16 hd128 no-mask row for " << deviceString;

    constexpr int64_t K_BF16_BYTES = 2;
    const int64_t limit = static_cast<int64_t>(UINT32_MAX) / (K_BF16_BYTES * *tileSizeQo);
    // One past the Ts limit must still clear the per-field stride guard, or the
    // test would prove nothing about Ts.
    ASSERT_LE((limit + 1) * K_BF16_BYTES, static_cast<int64_t>(UINT32_MAX));

    const std::vector<int64_t> dims = {4, 8, 256, 128};
    const std::vector<int64_t> normalStrides = hipdnn_data_sdk::utilities::generateStrides(dims);

    const std::vector<int64_t> atLimit = {limit, limit, limit, 1};
    const auto builderAtLimit
        = createSdpaFwdGraphWithStrides(dims, atLimit, normalStrides, normalStrides, normalStrides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gwAtLimit(
        builderAtLimit.GetBufferPointer(), builderAtLimit.GetSize());
    EXPECT_TRUE(_planBuilder.isApplicable(_handle, gwAtLimit));

    const std::vector<int64_t> pastLimit = {limit + 1, limit + 1, limit + 1, 1};
    const auto builderPastLimit = createSdpaFwdGraphWithStrides(
        dims, pastLimit, normalStrides, normalStrides, normalStrides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gwPastLimit(
        builderPastLimit.GetBufferPointer(), builderPastLimit.GetSize());
    EXPECT_FALSE(_planBuilder.isApplicable(_handle, gwPastLimit));

    // fp8 forward kernels ship for gfx942 only. Their kernarg builder scales the
    // strides by one byte, so bounding the fp8 Ts at the bf16 size would decline
    // descriptors the kernel runs.
    if(deviceString != "gfx942")
    {
        return;
    }

    const auto fp8TileSizeQo = resolveFwdTileSizeQo(deviceString, "fp8bf16");
    ASSERT_TRUE(fp8TileSizeQo.has_value()) << "no fp8bf16 hd128 no-mask row for " << deviceString;

    constexpr int64_t K_FP8_BYTES = 1;
    const int64_t fp8Limit = static_cast<int64_t>(UINT32_MAX) / (K_FP8_BYTES * *fp8TileSizeQo);
    ASSERT_LE((fp8Limit + 1) * K_FP8_BYTES, static_cast<int64_t>(UINT32_MAX));
    // The bf16 element size would have cut this in half, which is the reach the
    // resolved element size restores.
    ASSERT_GT(fp8Limit, static_cast<int64_t>(UINT32_MAX) / (K_BF16_BYTES * *fp8TileSizeQo));

    const std::vector<int64_t> fp8AtLimit = {fp8Limit, fp8Limit, fp8Limit, 1};
    const auto fp8BuilderAtLimit
        = createSdpaFwdFp8Graph(/*withDescale=*/true, /*descaleDims=*/{1, 1, 1, 1}, fp8AtLimit);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gwFp8AtLimit(
        fp8BuilderAtLimit.GetBufferPointer(), fp8BuilderAtLimit.GetSize());
    EXPECT_TRUE(_planBuilder.isApplicable(_handle, gwFp8AtLimit));

    const std::vector<int64_t> fp8PastLimit = {fp8Limit + 1, fp8Limit + 1, fp8Limit + 1, 1};
    const auto fp8BuilderPastLimit
        = createSdpaFwdFp8Graph(/*withDescale=*/true, /*descaleDims=*/{1, 1, 1, 1}, fp8PastLimit);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gwFp8PastLimit(
        fp8BuilderPastLimit.GetBufferPointer(), fp8BuilderPastLimit.GetSize());
    EXPECT_FALSE(_planBuilder.isApplicable(_handle, gwFp8PastLimit));
}

// The forward byte-stride guard checks the batch, head and sequence stride of V
// one field at a time (batch_stride_v, nhead_stride_v, stride_v). Each case
// moves one V stride to its bound and leaves every other tensor contiguous, so
// the at-limit graph is accepted and the past-limit graph can only be declined
// by that one V field. Q, K and O stay normal, which keeps the Ts guard (a Q
// property) out of the picture.
struct VStrideFieldCase
{
    const char* label;
    size_t strideIndex;
};

const std::vector<VStrideFieldCase> K_V_STRIDE_FIELDS = {
    {"batch_stride_v", 0},
    {"nhead_stride_v", 1},
    {"stride_v", 2},
};

std::vector<int64_t>
    contiguousStridesWithField(const std::vector<int64_t>& dims, size_t strideIndex, int64_t value)
{
    std::vector<int64_t> strides = hipdnn_data_sdk::utilities::generateStrides(dims);
    strides[strideIndex] = value;
    return strides;
}

TEST_F(TestSdpaFwdPlanBuilder, IsApplicableBoundsEachBf16VByteStrideField)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // bf16 scales the element stride by two bytes, so the largest accepted
    // element stride is UINT32_MAX / 2.
    constexpr int64_t K_BF16_STRIDE_LIMIT = static_cast<int64_t>(UINT32_MAX) / 2;
    const std::vector<int64_t> dims = {4, 8, 256, 128};
    const std::vector<int64_t> normalStrides = hipdnn_data_sdk::utilities::generateStrides(dims);

    for(const auto& field : K_V_STRIDE_FIELDS)
    {
        SCOPED_TRACE(field.label);

        const auto atLimitBuilder = createSdpaFwdGraphWithStrides(
            dims,
            normalStrides,
            normalStrides,
            contiguousStridesWithField(dims, field.strideIndex, K_BF16_STRIDE_LIMIT),
            normalStrides);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gwAtLimit(
            atLimitBuilder.GetBufferPointer(), atLimitBuilder.GetSize());
        EXPECT_TRUE(_planBuilder.isApplicable(_handle, gwAtLimit));

        const auto pastLimitBuilder = createSdpaFwdGraphWithStrides(
            dims,
            normalStrides,
            normalStrides,
            contiguousStridesWithField(dims, field.strideIndex, K_BF16_STRIDE_LIMIT + 1),
            normalStrides);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gwPastLimit(
            pastLimitBuilder.GetBufferPointer(), pastLimitBuilder.GetSize());
        EXPECT_FALSE(_planBuilder.isApplicable(_handle, gwPastLimit));
    }
}

// fp8 forward kernels ship for gfx942 only. The kernarg builder scales the Q/K/V
// strides by one byte, so V's bound is UINT32_MAX elements, twice the bf16 one.
// The element stride that bf16 declines (UINT32_MAX / 2 + 1) is therefore a
// case fp8 must still accept, which is what the resolved element size restores.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableBoundsEachFp8VByteStrideField)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942")
    {
        GTEST_SKIP();
    }

    constexpr auto K_FP8_STRIDE_LIMIT = static_cast<int64_t>(UINT32_MAX);
    constexpr int64_t K_BF16_PAST_LIMIT = static_cast<int64_t>(UINT32_MAX) / 2 + 1;
    const std::vector<int64_t> dims = {4, 8, 256, 128};

    const auto isApplicableWithV = [&](size_t strideIndex, int64_t value) {
        const auto builder
            = createSdpaFwdFp8Graph(/*withDescale=*/true,
                                    /*descaleDims=*/{1, 1, 1, 1},
                                    /*qStrides=*/{},
                                    contiguousStridesWithField(dims, strideIndex, value));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gw(
            builder.GetBufferPointer(), builder.GetSize());
        return _planBuilder.isApplicable(_handle, gw);
    };

    for(const auto& field : K_V_STRIDE_FIELDS)
    {
        SCOPED_TRACE(field.label);
        EXPECT_TRUE(isApplicableWithV(field.strideIndex, K_BF16_PAST_LIMIT));
        EXPECT_TRUE(isApplicableWithV(field.strideIndex, K_FP8_STRIDE_LIMIT));
        EXPECT_FALSE(isApplicableWithV(field.strideIndex, K_FP8_STRIDE_LIMIT + 1));
    }
}

// =============================================================================
// hd192x128 K/V per-head row extent
// =============================================================================

// The hd192x128 kernels need S_kv * seq stride * element bytes below 2^32 for K
// and for V. With S_kv = 256 bf16 rows, the largest sequence stride that fits is
// UINT32_MAX / 512 = 2^23 - 1, and one more element makes the extent exactly
// 2^32. Both strides clear the per-field byte-stride guard, so only the extent
// rule separates them.
constexpr int64_t K_EXTENT_SEQ_LEN_KV = 256;
constexpr int64_t K_EXTENT_BF16_BYTES = 2;
constexpr int64_t K_EXTENT_STRIDE_LIMIT
    = static_cast<int64_t>(UINT32_MAX) / (K_EXTENT_BF16_BYTES * K_EXTENT_SEQ_LEN_KV);

// A bf16 graph with one batch, so no batch stride bounds a head's extent, whose
// K and V are BSHD with the given sequence strides. Q and O stay contiguous BSHD.
flatbuffers::FlatBufferBuilder
    createGraphWithKvSeqStrides(int64_t kSeqStride, int64_t vSeqStride, int64_t headDimQk = 192)
{
    const std::vector<int64_t> qDims = {1, 8, K_EXTENT_SEQ_LEN_KV, headDimQk};
    const std::vector<int64_t> kDims = {1, 8, K_EXTENT_SEQ_LEN_KV, headDimQk};
    const std::vector<int64_t> vDims = {1, 8, K_EXTENT_SEQ_LEN_KV, 128};
    const std::vector<int64_t> oDims = {1, 8, K_EXTENT_SEQ_LEN_KV, 128};
    const std::vector<int64_t> bshd = {3, 1, 2, 0};

    return hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(
        qDims,
        hipdnn_data_sdk::utilities::generateStrides(qDims, bshd),
        kDims,
        {kSeqStride, headDimQk, kSeqStride, 1},
        vDims,
        {vSeqStride, 128, vSeqStride, 1},
        oDims,
        hipdnn_data_sdk::utilities::generateStrides(oDims, bshd),
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
}

// Runs the predicate on the graph's K and V descriptors at the bf16 element size.
// Only descriptors are read, so these run without a device.
bool kvRowExtentsFit(flatbuffers::FlatBufferBuilder&& builder)
{
    const GraphTest test{std::move(builder), ""};
    const auto graph = test.graphWrapper();
    const auto& attrs = graph.nodeWrappers()
                            .front()
                            ->attributesAs<hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes>();
    const auto& tensorMap = graph.getTensorMap();
    return fwdKvRowExtentsFitU32(*tensorMap.at(attrs.k_tensor_uid()),
                                 *tensorMap.at(attrs.v_tensor_uid()),
                                 K_EXTENT_BF16_BYTES);
}

TEST(TestSdpaFwdKvRowExtent, AcceptsExtentsJustBelow2Pow32)
{
    EXPECT_TRUE(
        kvRowExtentsFit(createGraphWithKvSeqStrides(K_EXTENT_STRIDE_LIMIT, K_EXTENT_STRIDE_LIMIT)));
}

TEST(TestSdpaFwdKvRowExtent, DeclinesWhenEitherExtentReaches2Pow32)
{
    EXPECT_FALSE(kvRowExtentsFit(
        createGraphWithKvSeqStrides(K_EXTENT_STRIDE_LIMIT + 1, K_EXTENT_STRIDE_LIMIT)));
    EXPECT_FALSE(kvRowExtentsFit(
        createGraphWithKvSeqStrides(K_EXTENT_STRIDE_LIMIT, K_EXTENT_STRIDE_LIMIT + 1)));
}

// The rule belongs to the hd192x128 kernels on both architectures, in batch and
// group mode. An hd128 graph with the same strides has no such limit.
TEST_F(TestSdpaFwdPlanBuilder, IsApplicableBoundsTheHd192x128KvRowExtent)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    constexpr int64_t K_FITS = K_EXTENT_STRIDE_LIMIT;
    constexpr int64_t K_REACHES = K_EXTENT_STRIDE_LIMIT + 1;
    const auto ragged = [](flatbuffers::FlatBufferBuilder&& builder) {
        return sdpa::withRaggedTensors(std::move(builder), {"q", "k", "v", "o"});
    };

    const std::vector<std::pair<GraphTest, bool>> applicabilityTests
        = {{GraphTest{createGraphWithKvSeqStrides(K_FITS, K_FITS),
                      "Batch mode, K and V extents just below 2^32"},
            true},
           {GraphTest{createGraphWithKvSeqStrides(K_REACHES, K_FITS), "Batch mode, K extent 2^32"},
            false},
           {GraphTest{createGraphWithKvSeqStrides(K_FITS, K_REACHES), "Batch mode, V extent 2^32"},
            false},
           {GraphTest{ragged(createGraphWithKvSeqStrides(K_FITS, K_FITS)),
                      "Group mode, K and V extents just below 2^32"},
            true},
           {GraphTest{ragged(createGraphWithKvSeqStrides(K_REACHES, K_REACHES)),
                      "Group mode, K and V extents 2^32"},
            false},
           {GraphTest{createGraphWithKvSeqStrides(K_REACHES, K_REACHES, /*headDimQk=*/128),
                      "hd128 with the same strides"},
            true}};

    for(const auto& [test, applicability] : applicabilityTests)
    {
        EXPECT_EQ(_planBuilder.isApplicable(_handle, test.graphWrapper()), applicability)
            << test.message;
    }
}

// =============================================================================
// buildPlan exception contract (IPlanBuilder::buildPlan)
// =============================================================================

TEST_F(TestSdpaFwdPlanBuilder, BuildPlanThrowsForUnsupportedDtype)
{
    SKIP_IF_NO_DEVICES();

    // HALF is not a supported input dtype for the forward ASM SDPA kernels, so
    // the registry lookup will fail and buildPlan must throw
    // HipdnnPluginException rather than silently returning.
    const auto builder = createSdpaFwdGraph(
        {4, 8, 256, 128}, {4, 8, 256, 128}, hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    Context ctx;
    const hipdnn_test_sdk::utilities::MockEngineConfig mockEngineConfig;

    EXPECT_THROW(_planBuilder.buildPlan(_handle, graphWrapper, mockEngineConfig, ctx),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestSdpaFwdPlanBuilder, BuildPlanThrowsOnEmptyKernelKey)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // Use an unsupported head dimension so the kernel registry lookup returns
    // an empty key.  isApplicable would reject this, but buildPlan must also
    // throw rather than crashing via cfg_fmha_fwd.at("").
    const auto builder = createSdpaFwdGraph({4, 8, 256, 100});
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gw(builder.GetBufferPointer(),
                                                                        builder.GetSize());

    // Forward ignores engineConfig — a null-buffer wrapper suffices.
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper dummyCfg(nullptr, 0);
    Context context;
    EXPECT_THROW(_planBuilder.buildPlan(_handle, gw, dummyCfg, context),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

// buildPlan refuses a kernel that cannot take its launch block, before loading
// it, rather than leaving the failure to hipModuleLaunchKernel in execute.
TEST_F(TestSdpaFwdPlanBuilder, BuildPlanThrowsForKernelBelowLaunchBlock)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    // hd128 kernels are launched with 512 threads.
    const auto builder = createSdpaFwdGraph({4, 8, 256, 128});
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gw(builder.GetBufferPointer(),
                                                                        builder.GetSize());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper dummyCfg(nullptr, 0);
    Context context;

    // A kernel that cannot be loaded also throws HipdnnPluginException, so the
    // message tells the two apart.
    try
    {
        SdpaFwdPlanBuilderWithMaxThreads(511U).buildPlan(_handle, gw, dummyCfg, context);
        FAIL() << "buildPlan accepted a kernel limited to 511 threads per block";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_NE(std::string(e.what()).find("accepts at most 511 threads per block"),
                  std::string::npos)
            << e.what();
    }
}

// A kernel module that fails to load makes buildPlan throw, naming the tocKey and
// arch it asked for, and leaves no plan. The control run, with a module that loads,
// builds a plan from the same graph, so the throw comes from the null module alone.
TEST_F(TestSdpaFwdPlanBuilder, BuildPlanThrowsWhenTheKernelModuleFailsToLoad)
{
    SKIP_IF_NO_DEVICES();

    const std::string deviceString
        = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    const auto builder = createSdpaFwdGraph({4, 8, 256, 128});
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gw(builder.GetBufferPointer(),
                                                                        builder.GetSize());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper dummyCfg(nullptr, 0);

    {
        const ScopedSdpaModuleLoader refuse(&refuseSdpaModule);
        Context context;
        try
        {
            _planBuilder.buildPlan(_handle, gw, dummyCfg, context);
            FAIL() << "buildPlan returned although the kernel module failed to load";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
            const auto& request = lastSdpaLoadRequest();
            EXPECT_EQ(request.tocKey.rfind("fmha_v3_fwd/", 0), 0u) << request.tocKey;
            EXPECT_NE(request.tocKey.find("fwd_hd128_bf16"), std::string::npos) << request.tocKey;
            EXPECT_EQ(request.arch, deviceString);
            EXPECT_NE(std::string(e.what()).find("failed to load kernel tocKey='" + request.tocKey
                                                 + "' arch='" + deviceString + "'"),
                      std::string::npos)
                << e.what();
        }
        EXPECT_FALSE(context.hasValidPlan());
        EXPECT_EQ(SdpaFwdPlanBuilder::moduleCache().size(), 0u);
    }

    {
        const ScopedSdpaModuleLoader stub(&stubSdpaModule);
        Context control;
        EXPECT_NO_THROW(_planBuilder.buildPlan(_handle, gw, dummyCfg, control));
        EXPECT_TRUE(control.hasValidPlan());
        EXPECT_EQ(SdpaFwdPlanBuilder::moduleCache().size(), 1u);
    }
}

// =============================================================================
// initializeExecutionSettings
// =============================================================================

TEST_F(TestSdpaFwdPlanBuilder, InitializeExecutionSettingsIsNoOp)
{
    const auto builder = createSdpaFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper gw(builder.GetBufferPointer(),
                                                                        builder.GetSize());

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper dummyCfg(nullptr, 0);
    Settings settings;
    // Must not throw or log an error — forward has no knobs.
    EXPECT_NO_THROW(_planBuilder.initializeExecutionSettings(_handle, gw, dummyCfg, settings));
}

// =============================================================================
// Plans are bound to the device they were built on
// =============================================================================

// UIDs createValidSdpaFwdGraph assigns to q, k, v and o.
constexpr int64_t K_Q_UID = 1;
constexpr int64_t K_K_UID = 2;
constexpr int64_t K_V_UID = 3;
constexpr int64_t K_O_UID = 4;

std::string baseArchOf(int ordinal)
{
    hipDeviceProp_t properties{};
    if(hipGetDeviceProperties(&properties, ordinal) != hipSuccess)
    {
        return {};
    }
    return std::string(hipdnn_plugin_sdk::stripArchFeatures(properties.gcnArchName));
}

/// BF16 bit patterns of a deterministic spread of values in [-1, 1).
std::vector<uint16_t> bf16Pattern(size_t count, uint32_t salt)
{
    std::vector<uint16_t> values(count);
    for(size_t i = 0; i < count; ++i)
    {
        const auto step = static_cast<uint32_t>((i * 2654435761U + salt) % 2048U);
        const float value = (static_cast<float>(step) / 1024.0f) - 1.0f;
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        values[i] = static_cast<uint16_t>(bits >> 16);
    }
    return values;
}

/// A stream on one device and a provider handle that uses it.
class DeviceStream
{
public:
    explicit DeviceStream(int ordinal)
        : _ordinal(ordinal)
    {
        int caller = -1;
        EXPECT_EQ(hipSuccess, hipGetDevice(&caller));
        EXPECT_EQ(hipSuccess, hipSetDevice(ordinal));
        EXPECT_EQ(hipSuccess, hipStreamCreate(&_stream));
        EXPECT_EQ(hipSuccess, hipSetDevice(caller));
        _handle.setStream(_stream);
    }
    ~DeviceStream()
    {
        int caller = -1;
        static_cast<void>(hipGetDevice(&caller));
        static_cast<void>(hipSetDevice(_ordinal));
        static_cast<void>(hipStreamDestroy(_stream));
        static_cast<void>(hipSetDevice(caller));
    }
    DeviceStream(const DeviceStream&) = delete;
    DeviceStream& operator=(const DeviceStream&) = delete;
    DeviceStream(DeviceStream&&) = delete;
    DeviceStream& operator=(DeviceStream&&) = delete;

    const Handle& handle() const
    {
        return _handle;
    }
    hipStream_t stream() const
    {
        return _stream;
    }

private:
    int _ordinal;
    hipStream_t _stream = nullptr;
    Handle _handle;
};

/// What one execute produced: O, or the exception it threw.
struct ExecuteResult
{
    std::vector<uint16_t> output;
    std::exception_ptr error;
};

/// Executes @p plan under @p stream with Q, K, V and O allocated on @p bufferDevice and
/// @p currentDevice current during the call, so a plan that does not bind its own device
/// launches from the wrong one.
ExecuteResult executeWith(const hipdnn_plugin_sdk::IPlan<Handle>& plan,
                          const DeviceStream& stream,
                          int bufferDevice,
                          int currentDevice,
                          const std::vector<uint16_t>& q,
                          const std::vector<uint16_t>& k,
                          const std::vector<uint16_t>& v,
                          size_t outputCount)
{
    ExecuteResult result;
    result.output.assign(outputCount, 0);
    int caller = -1;
    EXPECT_EQ(hipSuccess, hipGetDevice(&caller));
    EXPECT_EQ(hipSuccess, hipSetDevice(bufferDevice));

    std::array<void*, 4> buffers{};
    const std::array<size_t, 4> bytes{q.size() * sizeof(uint16_t),
                                      k.size() * sizeof(uint16_t),
                                      v.size() * sizeof(uint16_t),
                                      outputCount * sizeof(uint16_t)};
    for(size_t i = 0; i < buffers.size(); ++i)
    {
        EXPECT_EQ(hipSuccess, hipMalloc(&buffers[i], bytes[i]));
    }
    EXPECT_EQ(hipSuccess, hipMemcpy(buffers[0], q.data(), bytes[0], hipMemcpyHostToDevice));
    EXPECT_EQ(hipSuccess, hipMemcpy(buffers[1], k.data(), bytes[1], hipMemcpyHostToDevice));
    EXPECT_EQ(hipSuccess, hipMemcpy(buffers[2], v.data(), bytes[2], hipMemcpyHostToDevice));
    EXPECT_EQ(hipSuccess, hipMemset(buffers[3], 0, bytes[3]));
    const std::array<hipdnnPluginDeviceBuffer_t, 4> deviceBuffers{
        hipdnnPluginDeviceBuffer_t{K_Q_UID, buffers[0]},
        hipdnnPluginDeviceBuffer_t{K_K_UID, buffers[1]},
        hipdnnPluginDeviceBuffer_t{K_V_UID, buffers[2]},
        hipdnnPluginDeviceBuffer_t{K_O_UID, buffers[3]}};

    EXPECT_EQ(hipSuccess, hipSetDevice(currentDevice));
    try
    {
        plan.execute(stream.handle(),
                     deviceBuffers.data(),
                     static_cast<uint32_t>(deviceBuffers.size()),
                     nullptr);
    }
    catch(...)
    {
        result.error = std::current_exception();
    }

    // The launch's device switch does not leak into the caller.
    int current = -1;
    EXPECT_EQ(hipSuccess, hipGetDevice(&current));
    EXPECT_EQ(current, currentDevice);

    EXPECT_EQ(hipSuccess, hipSetDevice(bufferDevice));
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(stream.stream()));
    EXPECT_EQ(hipSuccess,
              hipMemcpy(result.output.data(), buffers[3], bytes[3], hipMemcpyDeviceToHost));
    for(void* buffer : buffers)
    {
        EXPECT_EQ(hipSuccess, hipFree(buffer));
    }
    EXPECT_EQ(hipSuccess, hipSetDevice(caller));
    return result;
}

std::string describe(const std::exception_ptr& error)
{
    try
    {
        std::rethrow_exception(error);
    }
    catch(const std::exception& e)
    {
        return e.what();
    }
    catch(...)
    {
        return "a non-standard exception";
    }
}

struct FwdDeviceCase
{
    const char* name;
    std::vector<int64_t> qDims;
};

/// Two devices of one architecture the SDPA kernels cover, with their archive available.
class TestGpuSdpaFwdPlanDevice : public ::testing::TestWithParam<FwdDeviceCase>
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipSuccess, hipGetDevice(&_callerDevice));

        _arch = baseArchOf(0);
        if(_arch != "gfx942" && _arch != "gfx950")
        {
            GTEST_SKIP() << "device 0 (" << _arch
                         << ") is not an architecture the SDPA kernels cover";
        }
        if(!sdpaArchiveAvailable(_arch))
        {
            GTEST_SKIP() << "the " << _arch << " SDPA archive is not under " << sdpaKpackDir();
        }
        int devices = 0;
        ASSERT_EQ(hipSuccess, hipGetDeviceCount(&devices));
        for(int ordinal = 1; ordinal < devices && _peer < 0; ++ordinal)
        {
            if(baseArchOf(ordinal) == _arch)
            {
                _peer = ordinal;
            }
        }
        if(_peer < 0)
        {
            GTEST_SKIP() << "needs a second device of architecture " << _arch;
        }

        const auto& qDims = GetParam().qDims;
        _count = static_cast<size_t>(qDims[0] * qDims[1] * qDims[2] * qDims[3]);
        _q = bf16Pattern(_count, 1U);
        _k = bf16Pattern(_count, 2U);
        _v = bf16Pattern(_count, 3U);
    }

    void TearDown() override
    {
        if(_callerDevice >= 0)
        {
            EXPECT_EQ(hipSuccess, hipSetDevice(_callerDevice));
        }
    }

    /// Builds a plan under @p stream's handle with device 0 current, so the plan's device
    /// has to come from the handle.
    static void build(const DeviceStream& stream, Context& context)
    {
        const auto& qDims = GetParam().qDims;
        const auto builder = createSdpaFwdGraph(qDims, qDims);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper engineConfig(
            nullptr, 0);
        const SdpaFwdPlanBuilder planBuilder;

        ASSERT_EQ(hipSuccess, hipSetDevice(0));
        ASSERT_TRUE(planBuilder.isApplicable(stream.handle(), graph));
        ASSERT_NO_THROW(planBuilder.buildPlan(stream.handle(), graph, engineConfig, context));
    }

    int _callerDevice = -1;
    std::string _arch;
    int _peer = -1;
    size_t _count = 0;
    std::vector<uint16_t> _q;
    std::vector<uint16_t> _k;
    std::vector<uint16_t> _v;
    // Loads go through the archive under sdpaKpackDir(), which an installed test finds too.
    ScopedSdpaTestArchive _archive;
};

// Two handles on two devices of one architecture each build a plan, and each plan loads
// its own device's module: the process-wide module cache must not hand the second device
// the first one's. Each plan is executed with the other device current, so it also has to
// bind its own device for the launch.
TEST_P(TestGpuSdpaFwdPlanDevice, EachDeviceExecutesItsOwnPlan)
{
    const DeviceStream onFirst(0);
    const DeviceStream onPeer(_peer);
    Context firstContext;
    Context peerContext;
    ASSERT_NO_FATAL_FAILURE(build(onFirst, firstContext));
    ASSERT_NO_FATAL_FAILURE(build(onPeer, peerContext));

    const auto first = executeWith(firstContext.plan(), onFirst, 0, _peer, _q, _k, _v, _count);
    const auto peer = executeWith(peerContext.plan(), onPeer, _peer, 0, _q, _k, _v, _count);
    ASSERT_FALSE(first.error) << describe(first.error);
    ASSERT_FALSE(peer.error) << describe(peer.error);

    EXPECT_TRUE(std::any_of(first.output.begin(), first.output.end(), [](uint16_t bits) {
        return bits != 0;
    })) << "the first device's run wrote no output";
    // One kernel binary on two devices of one architecture computes the same bits.
    EXPECT_EQ(first.output, peer.output);
}

// A plan is bound to its build device: executed under a handle on another device, it
// refuses before launching rather than launching a module in another device's context.
TEST_P(TestGpuSdpaFwdPlanDevice, RefusesAHandleOnAnotherDevice)
{
    const DeviceStream onFirst(0);
    const DeviceStream onPeer(_peer);
    Context context;
    ASSERT_NO_FATAL_FAILURE(build(onFirst, context));

    const auto result = executeWith(context.plan(), onPeer, _peer, _peer, _q, _k, _v, _count);
    ASSERT_TRUE(result.error) << "the plan executed under a handle on another device";
    try
    {
        std::rethrow_exception(result.error);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        EXPECT_NE(std::string(e.what()).find("built on device 0"), std::string::npos) << e.what();
    }
    catch(...)
    {
        FAIL() << "unexpected exception: " << describe(result.error);
    }
    EXPECT_TRUE(std::all_of(result.output.begin(), result.output.end(), [](uint16_t bits) {
        return bits == 0;
    })) << "the refused execute still wrote output";
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuSdpaFwdPlanDevice,
                         ::testing::Values(FwdDeviceCase{"B1H2S128D128", {1, 2, 128, 128}}),
                         [](const ::testing::TestParamInfo<FwdDeviceCase>& info) {
                             return std::string(info.param.name);
                         });

// =============================================================================
// Attributes the forward kernels do not serve
// =============================================================================

class TestSdpaFwdUnservedAttributes : public ::testing::TestWithParam<SdpaFwdUnservedAttributeCase>
{
protected:
    SdpaFwdPlanBuilder _planBuilder;
    Handle _handle;

    bool servedArch()
    {
        const std::string deviceString
            = hip_kernel_provider_common::getDeviceString(_handle.getStream());
        return deviceString == "gfx942" || deviceString == "gfx950";
    }
};

TEST_F(TestSdpaFwdUnservedAttributes, UnmutatedGraphIsApplicable)
{
    SKIP_IF_NO_DEVICES();
    if(!servedArch())
    {
        GTEST_SKIP();
    }
    const auto builder = createSdpaFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
}

class TestSdpaFwdInertAttributes : public TestSdpaFwdUnservedAttributes
{
};

TEST_P(TestSdpaFwdInertAttributes, IsApplicable)
{
    SKIP_IF_NO_DEVICES();
    if(!servedArch())
    {
        GTEST_SKIP();
    }
    const auto builder = applyUnservedAttribute(createSdpaFwdGraph(), GetParam());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
}

TEST_P(TestSdpaFwdUnservedAttributes, IsNotApplicable)
{
    SKIP_IF_NO_DEVICES();
    if(!servedArch())
    {
        GTEST_SKIP();
    }
    const auto builder = applyUnservedAttribute(createSdpaFwdGraph(), GetParam());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
}

INSTANTIATE_TEST_SUITE_P(Attributes,
                         TestSdpaFwdUnservedAttributes,
                         ::testing::ValuesIn(asmUnservedFwdAttributeCases()),
                         [](const ::testing::TestParamInfo<SdpaFwdUnservedAttributeCase>& info) {
                             return info.param.name;
                         });

INSTANTIATE_TEST_SUITE_P(Attributes,
                         TestSdpaFwdInertAttributes,
                         ::testing::ValuesIn(asmInertFwdAttributeCases()),
                         [](const ::testing::TestParamInfo<SdpaFwdUnservedAttributeCase>& info) {
                             return info.param.name;
                         });

// =============================================================================
// Graphs whose operands disagree, or whose tensor metadata no kernel reads
// =============================================================================

// The shape predicate the contract test below reaches through isApplicable, run on the host:
// a GQA graph (8 query heads over 4 key/value heads) with each case changing one extent.
TEST(TestSdpaFwdShapeConsistency, DeclinesOperandsThatDisagreeOnShape)
{
    const auto hasConsistentShapes
        = [](const std::function<void(std::vector<int64_t> & q,
                                      std::vector<int64_t> & k,
                                      std::vector<int64_t> & v,
                                      std::vector<int64_t> & o)>& mutateDims) {
              const auto builder = hipdnn_test_sdk::utilities::mutateGraph(
                  createSdpaFwdGraph({4, 8, 256, 128}, {4, 4, 256, 128}),
                  [&mutateDims](GraphT& graph) {
                      const auto& attrs = sdpa::detail::getSdpaAttributes(graph);
                      mutateDims(findTensorByUid(graph, attrs.q_tensor_uid).dims,
                                 findTensorByUid(graph, attrs.k_tensor_uid).dims,
                                 findTensorByUid(graph, attrs.v_tensor_uid).dims,
                                 findTensorByUid(graph, attrs.o_tensor_uid).dims);
                  });
              const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
                  builder.GetBufferPointer(), builder.GetSize());
              const auto& attrs
                  = graph.nodeWrappers()
                        .front()
                        ->attributesAs<hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes>();
              const auto& tensors = graph.getTensorMap();
              return plan_utils::hasConsistentFwdShapes(*tensors.at(attrs.q_tensor_uid()),
                                                        *tensors.at(attrs.k_tensor_uid()),
                                                        *tensors.at(attrs.v_tensor_uid()),
                                                        *tensors.at(attrs.o_tensor_uid()));
          };

    // Accepted: the legal GQA graph, equal head sizes at another width, a GQA ratio of 1, and a
    // K/V sequence length different from Q's.
    EXPECT_TRUE(hasConsistentShapes([](auto&, auto&, auto&, auto&) {}));
    EXPECT_TRUE(hasConsistentShapes([](auto& q, auto& k, auto&, auto&) { q[3] = k[3] = 64; }));
    EXPECT_TRUE(hasConsistentShapes([](auto&, auto& k, auto& v, auto&) { k[1] = v[1] = 8; }));
    EXPECT_TRUE(hasConsistentShapes([](auto&, auto& k, auto& v, auto&) { k[2] = v[2] = 512; }));

    using DimsMutation = std::function<void(std::vector<int64_t> & q,
                                            std::vector<int64_t> & k,
                                            std::vector<int64_t> & v,
                                            std::vector<int64_t> & o)>;
    const std::vector<std::pair<std::string, DimsMutation>> declined = {
        {"KHeadSizeDiffersFromQ", [](auto&, auto& k, auto&, auto&) { k[3] = 64; }},
        {"KHeadSizeExceedsQ", [](auto&, auto& k, auto&, auto&) { k[3] = 256; }},
        {"QueryHeadsNotAMultipleOfKvHeads",
         [](auto&, auto& k, auto& v, auto&) { k[1] = v[1] = 3; }},
        {"VHeadsDifferFromKHeads", [](auto&, auto&, auto& v, auto&) { v[1] = 2; }},
        {"KBatchDiffersFromQBatch", [](auto&, auto& k, auto&, auto&) { k[0] = 2; }},
        {"OHeadSizeDiffersFromVHeadSize", [](auto&, auto&, auto&, auto& o) { o[3] = 64; }},
        {"KvHeadsExceedQueryHeads", [](auto&, auto& k, auto& v, auto&) { k[1] = v[1] = 16; }},
        {"ZeroKvHeads", [](auto&, auto& k, auto& v, auto&) { k[1] = v[1] = 0; }},
        {"VSequenceDiffersFromKSequence", [](auto&, auto&, auto& v, auto&) { v[2] = 128; }},
        {"VBatchDiffersFromQBatch", [](auto&, auto&, auto& v, auto&) { v[0] = 2; }},
        {"OBatchDiffersFromQBatch", [](auto&, auto&, auto&, auto& o) { o[0] = 2; }},
        {"OHeadsDifferFromQHeads", [](auto&, auto&, auto&, auto& o) { o[1] = 4; }},
        {"OSequenceDiffersFromQSequence", [](auto&, auto&, auto&, auto& o) { o[2] = 128; }},
        // Every operand agrees on the zero, so only the positive-extent rule declines them.
        {"ZeroBatch", [](auto& q, auto& k, auto& v, auto& o) { q[0] = k[0] = v[0] = o[0] = 0; }},
        {"ZeroQueryLength", [](auto& q, auto&, auto&, auto& o) { q[2] = o[2] = 0; }},
        {"ZeroKeyValueLength", [](auto&, auto& k, auto& v, auto&) { k[2] = v[2] = 0; }},
        {"ZeroQkHeadSize", [](auto& q, auto& k, auto&, auto&) { q[3] = k[3] = 0; }},
        {"ZeroVHeadSize", [](auto&, auto&, auto& v, auto& o) { v[3] = o[3] = 0; }},
    };
    for(const auto& [name, mutateDims] : declined)
    {
        SCOPED_TRACE(name);
        EXPECT_FALSE(hasConsistentShapes(mutateDims));
    }
}

class TestSdpaFwdGraphContract : public ::testing::Test
{
protected:
    SdpaFwdPlanBuilder _planBuilder;
    Handle _handle;

    bool servedArch()
    {
        const std::string deviceString
            = hip_kernel_provider_common::getDeviceString(_handle.getStream());
        return deviceString == "gfx942" || deviceString == "gfx950";
    }

    bool isApplicable(const flatbuffers::FlatBufferBuilder& builder)
    {
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        return _planBuilder.isApplicable(_handle, graph);
    }
};

// A GQA graph the engine serves (8 query heads over 4 key/value heads), with each case
// changing one extent or one tensor property the kernel's addressing relies on. The frontend
// rejects these graphs; the raw backend does not.
TEST_F(TestSdpaFwdGraphContract, DeclinesOperandsThatDisagreeOnShape)
{
    SKIP_IF_NO_DEVICES();
    if(!servedArch())
    {
        GTEST_SKIP();
    }

    const auto base = [] { return createSdpaFwdGraph({4, 8, 256, 128}, {4, 4, 256, 128}); };
    ASSERT_TRUE(isApplicable(base()));

    using DimsMutation = std::function<void(std::vector<int64_t> & q,
                                            std::vector<int64_t> & k,
                                            std::vector<int64_t> & v,
                                            std::vector<int64_t> & o)>;
    const std::vector<std::pair<std::string, DimsMutation>> cases = {
        {"QueryHeadsNotAMultipleOfKvHeads",
         [](auto&, auto& k, auto& v, auto&) { k[1] = v[1] = 3; }},
        {"KvHeadsExceedQueryHeads", [](auto&, auto& k, auto& v, auto&) { k[1] = v[1] = 16; }},
        {"ZeroKvHeads", [](auto&, auto& k, auto& v, auto&) { k[1] = v[1] = 0; }},
        {"VHeadsDifferFromKHeads", [](auto&, auto&, auto& v, auto&) { v[1] = 2; }},
        {"VSequenceDiffersFromKSequence", [](auto&, auto&, auto& v, auto&) { v[2] = 128; }},
        {"VBatchDiffersFromQBatch", [](auto&, auto&, auto& v, auto&) { v[0] = 2; }},
        {"KBatchDiffersFromQBatch", [](auto&, auto& k, auto&, auto&) { k[0] = 2; }},
        {"KHeadSizeDiffersFromQ", [](auto&, auto& k, auto&, auto&) { k[3] = 64; }},
        {"OBatchDiffersFromQBatch", [](auto&, auto&, auto&, auto& o) { o[0] = 2; }},
        {"OHeadsDifferFromQHeads", [](auto&, auto&, auto&, auto& o) { o[1] = 4; }},
        {"OSequenceDiffersFromQSequence", [](auto&, auto&, auto&, auto& o) { o[2] = 128; }},
        {"OHeadSizeDiffersFromVHeadSize", [](auto&, auto&, auto&, auto& o) { o[3] = 64; }},
        {"ZeroQuerySequence", [](auto& q, auto&, auto&, auto& o) { q[2] = o[2] = 0; }},
    };

    for(const auto& testCase : cases)
    {
        const auto& mutateDims = testCase.second;
        SCOPED_TRACE(testCase.first);
        const auto builder = hipdnn_test_sdk::utilities::mutateGraph(
            base(), [&mutateDims](hipdnn_flatbuffers_sdk::data_objects::GraphT& graph) {
                const auto& attrs = sdpa::detail::getSdpaAttributes(graph);
                auto& q = findTensorByUid(graph, attrs.q_tensor_uid).dims;
                auto& k = findTensorByUid(graph, attrs.k_tensor_uid).dims;
                auto& v = findTensorByUid(graph, attrs.v_tensor_uid).dims;
                auto& o = findTensorByUid(graph, attrs.o_tensor_uid).dims;
                mutateDims(q, k, v, o);
            });
        EXPECT_FALSE(isApplicable(builder));
    }
}

TEST_F(TestSdpaFwdGraphContract, DeclinesARaggedOffsetMultiplierOnATensorWithoutRaggedOffset)
{
    SKIP_IF_NO_DEVICES();
    if(!servedArch())
    {
        GTEST_SKIP();
    }
    ASSERT_TRUE(isApplicable(createSdpaFwdGraph()));

    for(const char* name : {"q", "k", "v", "o"})
    {
        SCOPED_TRACE(name);
        const auto builder = hipdnn_test_sdk::utilities::mutateGraph(
            createSdpaFwdGraph(), [name](hipdnn_flatbuffers_sdk::data_objects::GraphT& graph) {
                findTensor(graph, name).ragged_offset_multiplier = 2;
            });
        EXPECT_FALSE(isApplicable(builder));
    }
}

} // namespace
} // namespace asm_sdpa_engine
