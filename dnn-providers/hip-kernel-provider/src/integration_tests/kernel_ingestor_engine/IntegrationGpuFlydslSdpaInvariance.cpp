// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA) \
    && (defined(HKP_INVARIANCE_FLYDSL_SDPA_RDNA)                          \
        || defined(HKP_INVARIANCE_FLYDSL_SDPA_CDNA_DUALWAVE)              \
        || defined(HKP_INVARIANCE_FLYDSL_SDPA_AIW) || defined(HKP_INVARIANCE_FLYDSL_BWD_SPLIT))

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hip_kernel_provider_common/HipDeviceUtils.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/SdpaAttributes.hpp>
#include <hipdnn_frontend/attributes/SdpaBackwardAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_test_sdk/utilities/DeviceQuery.hpp>
#include <hipdnn_test_sdk/utilities/ScopedTestCacheDir.hpp>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>

#include "engines/kernel_ingestor_engine/packs/SdpaLayoutTestSupport.hpp"

/**
 * @file IntegrationGpuFlydslSdpaInvariance.cpp
 * @brief Minimal, fast bitwise-invariance integration tests for the FlyDSL SDPA engines.
 *
 * Tolerance-based golden/reference suites cannot detect two subtle numerical hazards:
 *   1. Causal wave-row coupling: a wave-wide lazy-rescale ballot in forward attention lets a
 *      later key `k_idx` alter earlier causal rows `0..k_idx-1` by 1..few ULPs.
 *   2. Cross-shard reduction skew: non-canonical LDS summation across QK contraction shards
 *      produces 1-ULP differences between 32-column head-dim slices of `O` or `dQ` when `V`
 *      or `K` has equal columns.
 *
 * Both suites run in the `standard` tier (excluded from `quick` via `IntegrationGpuFlydsl*`
 * and `Standard*` in `HIP_KERNEL_PROVIDER_test_categories.yaml`), pin each target FlyDSL
 * engine explicitly via `create_execution_plan_ext`, and perform no CPU reference pass.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace
{

namespace fe = hipdnn_frontend;
using fe::DataType;
using hip_kernel_provider::kernel_ingestor_engine::testing::SdpaLayout;
using hip_kernel_provider::kernel_ingestor_engine::testing::sdpaStrides;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;

constexpr uint8_t POISON_BYTE = 0xFF;

#ifndef HIPKERNELPROVIDER_FLYDSL_GFX11_GENERIC_ARCHS
#define HIPKERNELPROVIDER_FLYDSL_GFX11_GENERIC_ARCHS ""
#endif

#ifndef HIPKERNELPROVIDER_FLYDSL_GFX12_GENERIC_ARCHS
#define HIPKERNELPROVIDER_FLYDSL_GFX12_GENERIC_ARCHS ""
#endif

namespace uid
{
inline constexpr int64_t Q = 1;
inline constexpr int64_t K = 2;
inline constexpr int64_t V = 3;
inline constexpr int64_t O = 4;
[[maybe_unused]] inline constexpr int64_t DO = 5;
[[maybe_unused]] inline constexpr int64_t STATS = 6;
[[maybe_unused]] inline constexpr int64_t DQ = 7;
[[maybe_unused]] inline constexpr int64_t DK = 8;
[[maybe_unused]] inline constexpr int64_t DV = 9;
[[maybe_unused]] inline constexpr int64_t BIAS = 10;
[[maybe_unused]] inline constexpr int64_t DBIAS = 11;
} // namespace uid

struct ScopedHipdnnSession
{
    hipdnnHandle_t handle = nullptr;
    hipStream_t stream = nullptr;
    std::string arch;

    void open()
    {
        ASSERT_EQ(hipInit(0), hipSuccess);
        const auto pluginPath = std::filesystem::weakly_canonical(
            hipdnn_data_sdk::utilities::getCurrentExecutableDirectory() / PLUGIN_PATH);
        const std::string pluginPathText = pluginPath.string();
        const std::array<const char*, 1> paths = {pluginPathText.c_str()};
        ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(
                      paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
        ASSERT_EQ(hipdnnSetStream(handle, stream), HIPDNN_STATUS_SUCCESS);
        arch = hip_kernel_provider_common::getDeviceString(stream);
    }

    ~ScopedHipdnnSession()
    {
        if(handle != nullptr)
        {
            static_cast<void>(hipdnnDestroy(handle));
        }
        if(stream != nullptr)
        {
            static_cast<void>(hipStreamDestroy(stream));
        }
    }

    ScopedHipdnnSession() = default;
    ScopedHipdnnSession(const ScopedHipdnnSession&) = delete;
    ScopedHipdnnSession& operator=(const ScopedHipdnnSession&) = delete;
};

bool archInList(const std::string& arch, const std::vector<std::string>& allowed)
{
    return std::find(allowed.begin(), allowed.end(), arch) != allowed.end();
}

std::shared_ptr<fe::graph::TensorAttributes> makeTensorAttr(int64_t tensorUid,
                                                            const char* name,
                                                            DataType type,
                                                            const std::vector<int64_t>& dims,
                                                            const std::vector<int64_t>& strides)
{
    auto attr = std::make_shared<fe::graph::TensorAttributes>();
    attr->set_uid(tensorUid).set_name(name).set_dim(dims).set_stride(strides).set_data_type(type);
    return attr;
}

void writeFp16OrBf16(void* raw, size_t index, DataType type, float value)
{
    if(type == DataType::HALF)
    {
        const auto encoded = static_cast<half>(value);
        std::memcpy(static_cast<uint16_t*>(raw) + index, &encoded, sizeof(uint16_t));
    }
    else
    {
        const auto encoded = static_cast<bfloat16>(value);
        std::memcpy(static_cast<uint16_t*>(raw) + index, &encoded, sizeof(uint16_t));
    }
}

float readFp16OrBf16(const void* raw, size_t index, DataType type)
{
    if(type == DataType::HALF)
    {
        half encoded{};
        std::memcpy(&encoded, static_cast<const uint16_t*>(raw) + index, sizeof(uint16_t));
        return static_cast<float>(encoded);
    }
    bfloat16 encoded{};
    std::memcpy(&encoded, static_cast<const uint16_t*>(raw) + index, sizeof(uint16_t));
    return static_cast<float>(encoded);
}

void fillNormal(hipdnn_data_sdk::utilities::ITensor& tensor,
                DataType type,
                uint32_t seed,
                float stddev = 1.0F)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, stddev);
    void* raw = tensor.rawHostData();
    const size_t count = tensor.elementSpace();
    for(size_t i = 0; i < count; ++i)
    {
        writeFp16OrBf16(raw, i, type, dist(rng));
    }
    tensor.markHostModified();
}

[[maybe_unused]] void fillEqualColumnsBshd(hipdnn_data_sdk::utilities::ITensor& tensor,
                                           DataType type,
                                           int64_t batch,
                                           int64_t heads,
                                           int64_t seq,
                                           int64_t headSize,
                                           uint32_t seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    const auto strides = sdpaStrides(SdpaLayout::BSHD, heads, seq, headSize);
    void* raw = tensor.rawHostData();
    for(int64_t b = 0; b < batch; ++b)
    {
        for(int64_t h = 0; h < heads; ++h)
        {
            for(int64_t s = 0; s < seq; ++s)
            {
                const float value = dist(rng);
                const auto rowBase
                    = static_cast<size_t>(b * strides[0] + h * strides[1] + s * strides[2]);
                for(int64_t d = 0; d < headSize; ++d)
                {
                    writeFp16OrBf16(raw, rowBase + static_cast<size_t>(d), type, value);
                }
            }
        }
    }
    tensor.markHostModified();
}

void assertAllFinite16(hipdnn_data_sdk::utilities::ITensor& tensor,
                       DataType type,
                       const char* label)
{
    const void* raw = tensor.rawHostData();
    const size_t count = tensor.elementSpace();
    for(size_t i = 0; i < count; ++i)
    {
        const float val = readFp16OrBf16(raw, i, type);
        ASSERT_TRUE(std::isfinite(val))
            << label << " has non-finite value at element " << i << ": " << val;
    }
}

[[maybe_unused]] void assertAllFiniteF32(hipdnn_data_sdk::utilities::ITensor& tensor,
                                         const char* label)
{
    const auto* raw = static_cast<const float*>(tensor.rawHostData());
    const size_t count = tensor.elementSpace();
    for(size_t i = 0; i < count; ++i)
    {
        ASSERT_TRUE(std::isfinite(raw[i]))
            << label << " has non-finite float value at element " << i << ": " << raw[i];
    }
}

void pinAndBuildPlan(fe::graph::Graph& graph,
                     hipdnnHandle_t handle,
                     const std::string& engineName,
                     const std::string& arch)
{
    auto res = graph.validate();
    ASSERT_EQ(res.code, fe::ErrorCode::OK) << res.err_msg;
    res = graph.build_operation_graph(handle);
    ASSERT_EQ(res.code, fe::ErrorCode::OK) << res.err_msg;

    const int64_t pinnedId = hipdnn_data_sdk::utilities::engineNameToId(engineName);
    std::vector<int64_t> ranked;
    res = graph.get_ranked_engine_ids(ranked);
    ASSERT_EQ(res.code, fe::ErrorCode::OK) << res.err_msg;
    ASSERT_NE(std::find(ranked.begin(), ranked.end(), pinnedId), ranked.end())
        << engineName << " (" << pinnedId << ") is not ranked on " << arch;

    res = graph.create_execution_plan_ext(pinnedId, {});
    ASSERT_EQ(res.code, fe::ErrorCode::OK) << res.err_msg;
    res = graph.check_support();
    ASSERT_EQ(res.code, fe::ErrorCode::OK) << res.err_msg;
    res = graph.build_plans();
    ASSERT_EQ(res.code, fe::ErrorCode::OK) << res.err_msg;

    int64_t servedId = 0;
    res = graph.get_execution_plan_engine_id(servedId);
    ASSERT_EQ(res.code, fe::ErrorCode::OK) << res.err_msg;
    ASSERT_EQ(servedId, pinnedId) << "expected engine " << engineName << ", served " << servedId;
}

struct ExecutionResources
{
    hipdnn_test_sdk::utilities::GraphTensorBundle bundle;
    hipdnn_data_sdk::utilities::Workspace<> workspace{0};
    size_t workspaceBytes = 0;
};

void prepareExecutionResources(
    fe::graph::Graph& graph,
    std::initializer_list<std::shared_ptr<fe::graph::TensorAttributes>> attrs,
    std::initializer_list<int64_t> outputIds,
    ExecutionResources& resources)
{
    int64_t workspaceSize = 0;
    const auto wsRes = graph.get_workspace_size(workspaceSize);
    ASSERT_EQ(wsRes.code, fe::ErrorCode::OK) << wsRes.err_msg;
    ASSERT_GE(workspaceSize, 0);
    resources.workspaceBytes = static_cast<size_t>(workspaceSize);
    resources.workspace = hipdnn_data_sdk::utilities::Workspace(resources.workspaceBytes);

    for(const auto& attr : attrs)
    {
        resources.bundle.addTensor(*attr,
                                   hipdnn_test_sdk::utilities::createTensorFromAttribute(*attr));
    }
    resources.bundle.outputTensorIds = outputIds;
}

void executePoisoned(fe::graph::Graph& graph,
                     hipdnnHandle_t handle,
                     hipStream_t stream,
                     ExecutionResources& resources)
{
    for(const auto outUid : resources.bundle.outputTensorIds)
    {
        auto& tensor = resources.bundle.getTensor(outUid);
        std::memset(
            tensor.rawHostData(), POISON_BYTE, tensor.elementSpace() * tensor.elementSize());
        tensor.markHostModified();
    }
    if(resources.workspaceBytes > 0)
    {
        ASSERT_EQ(hipMemsetAsync(
                      resources.workspace.get(), POISON_BYTE, resources.workspaceBytes, stream),
                  hipSuccess);
    }
    auto variantPack = resources.bundle.toDeviceVariantPack();
    const auto res = graph.execute(handle, variantPack, resources.workspace.get());
    ASSERT_EQ(res.code, fe::ErrorCode::OK) << res.err_msg;
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    for(const auto outUid : resources.bundle.outputTensorIds)
    {
        resources.bundle.getTensor(outUid).markDeviceModified();
    }
}

[[maybe_unused]] size_t countRaggedRows32Bshd(hipdnn_data_sdk::utilities::ITensor& tensor,
                                              int64_t batch,
                                              int64_t heads,
                                              int64_t seq,
                                              int64_t headSize)
{
    const auto* bits = static_cast<const uint16_t*>(tensor.rawHostData());
    const auto strides = sdpaStrides(SdpaLayout::BSHD, heads, seq, headSize);
    const int64_t numSlices = headSize / 32;
    size_t raggedRows = 0;
    for(int64_t b = 0; b < batch; ++b)
    {
        for(int64_t h = 0; h < heads; ++h)
        {
            for(int64_t s = 0; s < seq; ++s)
            {
                const auto rowBase
                    = static_cast<size_t>(b * strides[0] + h * strides[1] + s * strides[2]);
                bool rowRagged = false;
                for(int64_t sl = 1; sl < numSlices && !rowRagged; ++sl)
                {
                    if(std::memcmp(bits + rowBase,
                                   bits + rowBase + static_cast<size_t>(sl * 32),
                                   32 * sizeof(uint16_t))
                       != 0)
                    {
                        rowRagged = true;
                    }
                }
                if(rowRagged)
                {
                    ++raggedRows;
                }
            }
        }
    }
    return raggedRows;
}

[[maybe_unused]] bool hasAnyNonZero16(hipdnn_data_sdk::utilities::ITensor& tensor)
{
    const auto* bits = static_cast<const uint16_t*>(tensor.rawHostData());
    const size_t count = tensor.elementSpace();
    for(size_t i = 0; i < count; ++i)
    {
        if((bits[i] & 0x7FFFU) != 0)
        {
            return true;
        }
    }
    return false;
}

[[maybe_unused]] std::vector<std::string> parseArchList(const char* raw)
{
    // Through a pointer: if a macro expands to "", initializing a string directly from ""
    // triggers clang-tidy's redundant-string-init check.
    const std::string list = raw;
    std::vector<std::string> archs;
    size_t begin = 0;
    while(begin < list.size())
    {
        auto end = list.find(',', begin);
        if(end == std::string::npos)
        {
            end = list.size();
        }
        if(end > begin)
        {
            archs.push_back(list.substr(begin, end - begin));
        }
        begin = end + 1;
    }
    return archs;
}

[[maybe_unused]] const std::vector<std::string>& gfx11Archs()
{
    static const std::vector<std::string> s_archs
        = parseArchList(HIPKERNELPROVIDER_FLYDSL_GFX11_GENERIC_ARCHS);
    return s_archs;
}

[[maybe_unused]] const std::vector<std::string>& gfx12Archs()
{
    static const std::vector<std::string> s_archs
        = parseArchList(HIPKERNELPROVIDER_FLYDSL_GFX12_GENERIC_ARCHS);
    return s_archs;
}

[[maybe_unused]] std::vector<std::string> rdnaArchs()
{
    auto archs = gfx11Archs();
    const auto& g12 = gfx12Archs();
    archs.insert(archs.end(), g12.begin(), g12.end());
    return archs;
}

template <typename CaseT>
class FlydslSdpaInvarianceFixture : public ::testing::TestWithParam<CaseT>
{
protected:
    explicit FlydslSdpaInvarianceFixture(const char* cacheTag)
        : _cacheDir(cacheTag, hipdnn_test_sdk::utilities::ScopedTestCacheDir::Scope::TEST)
    {
    }

    hipdnn_test_sdk::utilities::ScopedTestCacheDir _cacheDir;
    ScopedHipdnnSession _session;

    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        const auto& param = this->GetParam();
        const std::string arch(
            hipdnn_plugin_sdk::stripArchFeatures(hipdnn_test_sdk::utilities::currentDeviceArch()));
        if(!arch.empty() && !archInList(arch, param.archs))
        {
            GTEST_SKIP() << param.name << " targets another architecture (device is " << arch
                         << ")";
        }
        ASSERT_NO_FATAL_FAILURE(_session.open());
        if(!archInList(_session.arch, param.archs))
        {
            GTEST_SKIP() << param.name << " targets another architecture (device is "
                         << _session.arch << ")";
        }
    }
};

// ---------------------------------------------------------------------------
// Suite 1: Causal forward wave-row bitwise independence
// ---------------------------------------------------------------------------

#if defined(HKP_INVARIANCE_FLYDSL_SDPA_RDNA) || defined(HKP_INVARIANCE_FLYDSL_SDPA_CDNA_DUALWAVE)

struct CausalIndependenceCase
{
    std::string name;
    std::string engine;
    std::vector<std::string> archs;
    DataType dataType;
    int64_t headSize;
};

class IntegrationGpuFlydslSdpaCausalRowIndependence
    : public FlydslSdpaInvarianceFixture<CausalIndependenceCase>
{
protected:
    IntegrationGpuFlydslSdpaCausalRowIndependence()
        : FlydslSdpaInvarianceFixture("flydsl_sdpa_causal_invariance")
    {
    }
};

TEST_P(IntegrationGpuFlydslSdpaCausalRowIndependence, PrefixRowsBitwiseUnchanged)
{
    const auto& param = GetParam();
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS = 2;
    constexpr int64_t SEQ = 512;
    const int64_t d = param.headSize;

    const std::vector<int64_t> dims = {BATCH, HEADS, SEQ, d};
    const auto strides = sdpaStrides(SdpaLayout::BSHD, HEADS, SEQ, d);
    const std::vector<int64_t> statsDims = {BATCH, HEADS, SEQ, 1};
    const std::vector<int64_t> statsStrides = {HEADS * SEQ, SEQ, 1, 1};

    const auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_name("flydsl_causal_row_independence_" + param.name)
        .set_io_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT);

    const auto qAttr = makeTensorAttr(uid::Q, "Q", param.dataType, dims, strides);
    const auto kAttr = makeTensorAttr(uid::K, "K", param.dataType, dims, strides);
    const auto vAttr = makeTensorAttr(uid::V, "V", param.dataType, dims, strides);

    fe::graph::SdpaAttributes attrs;
    attrs.set_name(param.name);
    attrs.set_attn_scale(1.0F / std::sqrt(static_cast<float>(d)));
    attrs.set_diagonal_alignment(fe::DiagonalAlignment::TOP_LEFT);
    attrs.set_diagonal_band_right_bound(0);
    attrs.set_generate_stats(true);

    auto outputs = graph->sdpa(qAttr, kAttr, vAttr, std::move(attrs));
    const auto& oAttr = outputs[0];
    const auto& statsAttr = outputs[1];
    oAttr->set_uid(uid::O)
        .set_name("O")
        .set_output(true)
        .set_data_type(param.dataType)
        .set_dim(dims)
        .set_stride(strides);
    statsAttr->set_uid(uid::STATS)
        .set_name("Stats")
        .set_output(true)
        .set_data_type(DataType::FLOAT)
        .set_dim(statsDims)
        .set_stride(statsStrides);

    ASSERT_NO_FATAL_FAILURE(pinAndBuildPlan(*graph, _session.handle, param.engine, _session.arch));

    ExecutionResources resources;
    ASSERT_NO_FATAL_FAILURE(prepareExecutionResources(
        *graph, {qAttr, kAttr, vAttr, oAttr, statsAttr}, {uid::O, uid::STATS}, resources));
    auto& bundle = resources.bundle;

    const auto seedBase = static_cast<uint32_t>(484 + d);
    fillNormal(bundle.getTensor(uid::Q), param.dataType, seedBase);
    fillNormal(bundle.getTensor(uid::K), param.dataType, seedBase + 1U);
    fillNormal(bundle.getTensor(uid::V), param.dataType, seedBase + 2U);

    // Save baseline K so each probe key perturbs only one key position.
    auto& kBaseTensor = bundle.getTensor(uid::K);
    const size_t kBytes = kBaseTensor.elementSpace() * kBaseTensor.elementSize();
    std::vector<uint8_t> kBaseline(kBytes);
    std::memcpy(kBaseline.data(), kBaseTensor.rawHostData(), kBytes);

    ASSERT_NO_FATAL_FAILURE(executePoisoned(*graph, _session.handle, _session.stream, resources));
    ASSERT_NO_FATAL_FAILURE(assertAllFinite16(bundle.getTensor(uid::O), param.dataType, "O0"));
    ASSERT_NO_FATAL_FAILURE(assertAllFiniteF32(bundle.getTensor(uid::STATS), "Stats0"));

    auto& oTensor = bundle.getTensor(uid::O);
    auto& statsTensor = bundle.getTensor(uid::STATS);
    std::vector<uint16_t> o0(oTensor.elementSpace());
    std::vector<uint32_t> stats0(statsTensor.elementSpace());
    std::memcpy(o0.data(), oTensor.rawHostData(), o0.size() * sizeof(uint16_t));
    std::memcpy(stats0.data(), statsTensor.rawHostData(), stats0.size() * sizeof(uint32_t));

    // Probe both an interior diagonal key (287, inside dual-wave SWP main loop) and the final
    // key (511, inside epilogue / RDNA final tile).
    for(const int64_t kIdx : {int64_t{287}, SEQ - 1})
    {
        auto& kTensor = bundle.getTensor(uid::K);
        std::memcpy(kTensor.rawHostData(), kBaseline.data(), kBytes);
        const void* qRaw = bundle.getTensor(uid::Q).rawHostData();
        void* kRaw = kTensor.rawHostData();
        for(int64_t b = 0; b < BATCH; ++b)
        {
            for(int64_t h = 0; h < HEADS; ++h)
            {
                const auto rowBase
                    = static_cast<size_t>(b * strides[0] + h * strides[1] + kIdx * strides[2]);
                for(int64_t c = 0; c < d; ++c)
                {
                    const float qVal
                        = readFp16OrBf16(qRaw, rowBase + static_cast<size_t>(c), param.dataType);
                    writeFp16OrBf16(kRaw,
                                    rowBase + static_cast<size_t>(c),
                                    param.dataType,
                                    qVal >= 0.0F ? 16.0F : -16.0F);
                }
            }
        }
        kTensor.markHostModified();

        ASSERT_NO_FATAL_FAILURE(
            executePoisoned(*graph, _session.handle, _session.stream, resources));
        ASSERT_NO_FATAL_FAILURE(assertAllFinite16(bundle.getTensor(uid::O), param.dataType, "O2"));
        ASSERT_NO_FATAL_FAILURE(assertAllFiniteF32(bundle.getTensor(uid::STATS), "Stats2"));

        const auto* o2 = static_cast<const uint16_t*>(bundle.getTensor(uid::O).rawHostData());
        const auto* stats2
            = static_cast<const uint32_t*>(bundle.getTensor(uid::STATS).rawHostData());

        size_t prefixODiffs = 0;
        size_t prefixStatsDiffs = 0;
        size_t suffixODiffs = 0;
        for(int64_t b = 0; b < BATCH; ++b)
        {
            for(int64_t h = 0; h < HEADS; ++h)
            {
                for(int64_t row = 0; row < SEQ; ++row)
                {
                    const auto rowBase
                        = static_cast<size_t>(b * strides[0] + h * strides[1] + row * strides[2]);
                    const bool oDiff = std::memcmp(o0.data() + rowBase,
                                                   o2 + rowBase,
                                                   static_cast<size_t>(d) * sizeof(uint16_t))
                                       != 0;
                    const auto statIdx = static_cast<size_t>(
                        b * statsStrides[0] + h * statsStrides[1] + row * statsStrides[2]);
                    const bool sDiff = stats0[statIdx] != stats2[statIdx];
                    if(row < kIdx)
                    {
                        prefixODiffs += oDiff ? 1U : 0U;
                        prefixStatsDiffs += sDiff ? 1U : 0U;
                    }
                    else
                    {
                        suffixODiffs += oDiff ? 1U : 0U;
                    }
                }
            }
        }
        EXPECT_EQ(prefixODiffs, 0U)
            << "causal O rows 0.." << (kIdx - 1) << " changed when only key " << kIdx
            << " was perturbed (" << param.name << ")";
        EXPECT_EQ(prefixStatsDiffs, 0U)
            << "causal Stats rows 0.." << (kIdx - 1) << " changed when only key " << kIdx
            << " was perturbed (" << param.name << ")";
        EXPECT_GT(suffixODiffs, 0U)
            << "perturbing key " << kIdx << " had no effect on rows >= " << kIdx << " ("
            << param.name << ")";
    }
}

std::vector<CausalIndependenceCase> causalIndependenceCases()
{
    std::vector<CausalIndependenceCase> cases;
    const auto addPair = [&](const std::string& prefix,
                             const std::string& engine,
                             const std::vector<std::string>& archs,
                             int64_t headSize) {
        cases.push_back(
            {prefix + "Fp16D" + std::to_string(headSize), engine, archs, DataType::HALF, headSize});
        cases.push_back({prefix + "Bf16D" + std::to_string(headSize),
                         engine,
                         archs,
                         DataType::BFLOAT16,
                         headSize});
    };

#ifdef HKP_INVARIANCE_FLYDSL_SDPA_RDNA
    const auto rdna = rdnaArchs();
    for(const int64_t d : {int64_t{64}, int64_t{128}})
    {
        addPair("FlydslSdpaRdna", "hipkernel:flydsl_sdpa_rdna", rdna, d);
    }
#endif

#ifdef HKP_INVARIANCE_FLYDSL_SDPA_CDNA_DUALWAVE
    const std::vector<std::string> g950 = {"gfx950"};
    for(const int64_t d : {int64_t{64}, int64_t{128}, int64_t{192}, int64_t{256}})
    {
        addPair("FlydslSdpaCdnaDualwave", "hipkernel:flydsl_sdpa_cdna_dualwave", g950, d);
    }
#endif

    return cases;
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuFlydslSdpaCausalRowIndependence,
                         ::testing::ValuesIn(causalIndependenceCases()),
                         [](const ::testing::TestParamInfo<CausalIndependenceCase>& info) {
                             return info.param.name;
                         });

#endif // causal independence

// ---------------------------------------------------------------------------
// Suite 2: 32-column head-dim slice bitwise invariance across QK shards
// ---------------------------------------------------------------------------

#if defined(HKP_INVARIANCE_FLYDSL_BWD_SPLIT) || defined(HKP_INVARIANCE_FLYDSL_SDPA_AIW)

struct HeadDimSliceCase
{
    std::string name;
    std::string engine;
    std::vector<std::string> archs;
    DataType dataType;
    int64_t headSize;
    bool isBackward;
};

class IntegrationGpuFlydslSdpaHeadDimSliceInvariance
    : public FlydslSdpaInvarianceFixture<HeadDimSliceCase>
{
protected:
    IntegrationGpuFlydslSdpaHeadDimSliceInvariance()
        : FlydslSdpaInvarianceFixture("flydsl_sdpa_slice_invariance")
    {
    }
};

/// Exact double-precision logsumexp(scale * Q @ K^T + bias) when every column of K[b, h, j, :]
/// holds the same scalar kCol[b, h, j]: dot(Q[b,h,i,:], K[b,h,j,:]) = rowSum(Q[b,h,i,:]) * kCol[b,h,j].
void fillHostLogsumexpEqualColK(hipdnn_data_sdk::utilities::ITensor& qTensor,
                                hipdnn_data_sdk::utilities::ITensor& kTensor,
                                hipdnn_data_sdk::utilities::ITensor& biasTensor,
                                hipdnn_data_sdk::utilities::ITensor& statsTensor,
                                DataType type,
                                int64_t batch,
                                int64_t heads,
                                int64_t seqQ,
                                int64_t seqKv,
                                int64_t headSize)
{
    const auto qStrides = sdpaStrides(SdpaLayout::BSHD, heads, seqQ, headSize);
    const auto kStrides = sdpaStrides(SdpaLayout::BSHD, heads, seqKv, headSize);
    const void* qRaw = qTensor.rawHostData();
    const void* kRaw = kTensor.rawHostData();
    const void* biasRaw = biasTensor.rawHostData();
    auto* lseOut = static_cast<float*>(statsTensor.rawHostData());
    const double scale = 1.0 / std::sqrt(static_cast<double>(headSize));

    std::vector<double> kCol(static_cast<size_t>(seqKv));
    std::vector<double> scores(static_cast<size_t>(seqKv));
    for(int64_t b = 0; b < batch; ++b)
    {
        for(int64_t h = 0; h < heads; ++h)
        {
            for(int64_t j = 0; j < seqKv; ++j)
            {
                const auto kIdx
                    = static_cast<size_t>(b * kStrides[0] + h * kStrides[1] + j * kStrides[2]);
                kCol[static_cast<size_t>(j)]
                    = static_cast<double>(readFp16OrBf16(kRaw, kIdx, type));
            }
            for(int64_t i = 0; i < seqQ; ++i)
            {
                const auto qBase
                    = static_cast<size_t>(b * qStrides[0] + h * qStrides[1] + i * qStrides[2]);
                double qRowSum = 0.0;
                for(int64_t c = 0; c < headSize; ++c)
                {
                    qRowSum += static_cast<double>(
                        readFp16OrBf16(qRaw, qBase + static_cast<size_t>(c), type));
                }
                const auto biasRowBase = static_cast<size_t>(((b * heads + h) * seqQ + i) * seqKv);
                double maxScore = -std::numeric_limits<double>::infinity();
                for(int64_t j = 0; j < seqKv; ++j)
                {
                    const auto bVal = static_cast<double>(
                        readFp16OrBf16(biasRaw, biasRowBase + static_cast<size_t>(j), type));
                    const double sc = qRowSum * kCol[static_cast<size_t>(j)] * scale + bVal;
                    scores[static_cast<size_t>(j)] = sc;
                    maxScore = std::max(maxScore, sc);
                }
                double sumExp = 0.0;
                for(const double sc : scores)
                {
                    sumExp += std::exp(sc - maxScore);
                }
                const auto statIdx = static_cast<size_t>((b * heads + h) * seqQ + i);
                lseOut[statIdx] = static_cast<float>(maxScore + std::log(sumExp));
            }
        }
    }
    statsTensor.markHostModified();
}

TEST_P(IntegrationGpuFlydslSdpaHeadDimSliceInvariance, Slices32BitwiseEqual)
{
    const auto& param = GetParam();
    // 8,000 query rows (B=2, H=4, Sq=1000) reliably trigger even ~1-in-4000 bf16 2-shard
    // fastmath FMA contraction skews while completing in well under a second. SEQ_KV = 520
    // (65 * 8) keeps vector bias/dBias 16-byte aligned while exercising KV tails.
    constexpr int64_t BATCH = 2;
    constexpr int64_t HEADS = 4;
    constexpr int64_t SEQ_Q = 1000;
    constexpr int64_t SEQ_KV = 520;
    const int64_t d = param.headSize;

    const std::vector<int64_t> qDims = {BATCH, HEADS, SEQ_Q, d};
    const std::vector<int64_t> kDims = {BATCH, HEADS, SEQ_KV, d};
    const auto qStrides = sdpaStrides(SdpaLayout::BSHD, HEADS, SEQ_Q, d);
    const auto kStrides = sdpaStrides(SdpaLayout::BSHD, HEADS, SEQ_KV, d);
    const std::vector<int64_t> biasDims = {BATCH, HEADS, SEQ_Q, SEQ_KV};
    const std::vector<int64_t> biasStrides = {HEADS * SEQ_Q * SEQ_KV, SEQ_Q * SEQ_KV, SEQ_KV, 1};
    const std::vector<int64_t> statsDims = {BATCH, HEADS, SEQ_Q, 1};
    const std::vector<int64_t> statsStrides = {HEADS * SEQ_Q, SEQ_Q, 1, 1};
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));

    const auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_name("flydsl_head_dim_slice_invariance_" + param.name)
        .set_io_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT);

    const auto seedBase = static_cast<uint32_t>(1484 + d);
    ExecutionResources resources;
    auto& bundle = resources.bundle;

    if(!param.isBackward)
    {
        const auto qAttr = makeTensorAttr(uid::Q, "Q", param.dataType, qDims, qStrides);
        const auto kAttr = makeTensorAttr(uid::K, "K", param.dataType, kDims, kStrides);
        const auto vAttr = makeTensorAttr(uid::V, "V", param.dataType, kDims, kStrides);
        const auto biasAttr
            = makeTensorAttr(uid::BIAS, "Bias", param.dataType, biasDims, biasStrides);

        fe::graph::SdpaAttributes attrs;
        attrs.set_name(param.name);
        attrs.set_attn_scale(scale);
        attrs.set_bias(biasAttr);
        attrs.set_generate_stats(false);

        auto outputs = graph->sdpa(qAttr, kAttr, vAttr, std::move(attrs));
        const auto& oAttr = outputs[0];
        oAttr->set_uid(uid::O)
            .set_name("O")
            .set_output(true)
            .set_data_type(param.dataType)
            .set_dim(qDims)
            .set_stride(qStrides);

        ASSERT_NO_FATAL_FAILURE(
            pinAndBuildPlan(*graph, _session.handle, param.engine, _session.arch));
        ASSERT_NO_FATAL_FAILURE(prepareExecutionResources(
            *graph, {qAttr, kAttr, vAttr, biasAttr, oAttr}, {uid::O}, resources));

        fillNormal(bundle.getTensor(uid::Q), param.dataType, seedBase);
        fillNormal(bundle.getTensor(uid::K), param.dataType, seedBase + 1U);
        fillEqualColumnsBshd(
            bundle.getTensor(uid::V), param.dataType, BATCH, HEADS, SEQ_KV, d, seedBase + 2U);
        fillNormal(bundle.getTensor(uid::BIAS), param.dataType, seedBase + 3U);

        ASSERT_NO_FATAL_FAILURE(
            executePoisoned(*graph, _session.handle, _session.stream, resources));
        auto& oTensor = bundle.getTensor(uid::O);
        ASSERT_NO_FATAL_FAILURE(assertAllFinite16(oTensor, param.dataType, "O"));
        ASSERT_TRUE(hasAnyNonZero16(oTensor)) << "O is identically zero (" << param.name << ")";
        EXPECT_EQ(countRaggedRows32Bshd(oTensor, BATCH, HEADS, SEQ_Q, d), 0U)
            << "O rows differ across 32-column slices although V's columns are equal ("
            << param.name << ")";
        return;
    }

    const auto qAttr = makeTensorAttr(uid::Q, "Q", param.dataType, qDims, qStrides);
    const auto kAttr = makeTensorAttr(uid::K, "K", param.dataType, kDims, kStrides);
    const auto vAttr = makeTensorAttr(uid::V, "V", param.dataType, kDims, kStrides);
    const auto oAttr = makeTensorAttr(uid::O, "O", param.dataType, qDims, qStrides);
    const auto doAttr = makeTensorAttr(uid::DO, "dO", param.dataType, qDims, qStrides);
    const auto statsAttr
        = makeTensorAttr(uid::STATS, "Stats", DataType::FLOAT, statsDims, statsStrides);
    const auto biasAttr = makeTensorAttr(uid::BIAS, "Bias", param.dataType, biasDims, biasStrides);
    const auto dBiasAttr
        = makeTensorAttr(uid::DBIAS, "dBias", param.dataType, biasDims, biasStrides);
    dBiasAttr->set_output(true);

    fe::graph::SdpaBackwardAttributes attrs;
    attrs.set_name(param.name);
    attrs.set_attn_scale(scale);
    attrs.set_bias(biasAttr);
    attrs.set_dbias(dBiasAttr);

    auto [dqAttr, dkAttr, dvAttr]
        = graph->sdpa_backward(qAttr, kAttr, vAttr, oAttr, doAttr, statsAttr, std::move(attrs));
    dqAttr->set_uid(uid::DQ)
        .set_name("dQ")
        .set_output(true)
        .set_data_type(param.dataType)
        .set_dim(qDims)
        .set_stride(qStrides);
    dkAttr->set_uid(uid::DK)
        .set_name("dK")
        .set_output(true)
        .set_data_type(param.dataType)
        .set_dim(kDims)
        .set_stride(kStrides);
    dvAttr->set_uid(uid::DV)
        .set_name("dV")
        .set_output(true)
        .set_data_type(param.dataType)
        .set_dim(kDims)
        .set_stride(kStrides);

    ASSERT_NO_FATAL_FAILURE(pinAndBuildPlan(*graph, _session.handle, param.engine, _session.arch));
    ASSERT_NO_FATAL_FAILURE(prepareExecutionResources(*graph,
                                                      {qAttr,
                                                       kAttr,
                                                       vAttr,
                                                       oAttr,
                                                       doAttr,
                                                       statsAttr,
                                                       biasAttr,
                                                       dBiasAttr,
                                                       dqAttr,
                                                       dkAttr,
                                                       dvAttr},
                                                      {uid::DQ, uid::DK, uid::DV, uid::DBIAS},
                                                      resources));

    fillNormal(bundle.getTensor(uid::Q), param.dataType, seedBase);
    fillEqualColumnsBshd(
        bundle.getTensor(uid::K), param.dataType, BATCH, HEADS, SEQ_KV, d, seedBase + 1U);
    fillEqualColumnsBshd(
        bundle.getTensor(uid::V), param.dataType, BATCH, HEADS, SEQ_KV, d, seedBase + 2U);
    fillNormal(bundle.getTensor(uid::O), param.dataType, seedBase + 3U, 0.25F);
    fillNormal(bundle.getTensor(uid::DO), param.dataType, seedBase + 4U);
    fillNormal(bundle.getTensor(uid::BIAS), param.dataType, seedBase + 5U);
    fillHostLogsumexpEqualColK(bundle.getTensor(uid::Q),
                               bundle.getTensor(uid::K),
                               bundle.getTensor(uid::BIAS),
                               bundle.getTensor(uid::STATS),
                               param.dataType,
                               BATCH,
                               HEADS,
                               SEQ_Q,
                               SEQ_KV,
                               d);

    ASSERT_NO_FATAL_FAILURE(executePoisoned(*graph, _session.handle, _session.stream, resources));
    ASSERT_NO_FATAL_FAILURE(assertAllFinite16(bundle.getTensor(uid::DQ), param.dataType, "dQ"));
    ASSERT_NO_FATAL_FAILURE(assertAllFinite16(bundle.getTensor(uid::DK), param.dataType, "dK"));
    ASSERT_NO_FATAL_FAILURE(assertAllFinite16(bundle.getTensor(uid::DV), param.dataType, "dV"));
    ASSERT_NO_FATAL_FAILURE(
        assertAllFinite16(bundle.getTensor(uid::DBIAS), param.dataType, "dBias"));

    auto& dqTensor = bundle.getTensor(uid::DQ);
    ASSERT_TRUE(hasAnyNonZero16(dqTensor)) << "dQ is identically zero (" << param.name << ")";
    EXPECT_EQ(countRaggedRows32Bshd(dqTensor, BATCH, HEADS, SEQ_Q, d), 0U)
        << "dQ rows differ across 32-column slices although K's columns are equal (" << param.name
        << ")";

    // Snapshot run 0 and verify a second launch repeats bitwise (including dBias).
    const auto copyBytes = [](hipdnn_data_sdk::utilities::ITensor& t) {
        std::vector<uint8_t> out(t.elementSpace() * t.elementSize());
        std::memcpy(out.data(), t.rawHostData(), out.size());
        return out;
    };
    const auto dq0 = copyBytes(bundle.getTensor(uid::DQ));
    const auto dk0 = copyBytes(bundle.getTensor(uid::DK));
    const auto dv0 = copyBytes(bundle.getTensor(uid::DV));
    const auto db0 = copyBytes(bundle.getTensor(uid::DBIAS));

    ASSERT_NO_FATAL_FAILURE(executePoisoned(*graph, _session.handle, _session.stream, resources));
    EXPECT_EQ(dq0, copyBytes(bundle.getTensor(uid::DQ)))
        << "dQ is not bitwise repeatable (" << param.name << ")";
    EXPECT_EQ(dk0, copyBytes(bundle.getTensor(uid::DK)))
        << "dK is not bitwise repeatable (" << param.name << ")";
    EXPECT_EQ(dv0, copyBytes(bundle.getTensor(uid::DV)))
        << "dV is not bitwise repeatable (" << param.name << ")";
    EXPECT_EQ(db0, copyBytes(bundle.getTensor(uid::DBIAS)))
        << "dBias is not bitwise repeatable (" << param.name << ")";
}

std::vector<HeadDimSliceCase> headDimSliceCases()
{
    std::vector<HeadDimSliceCase> cases;
    const auto addPair = [&](const std::string& prefix,
                             const std::string& engine,
                             const std::vector<std::string>& archs,
                             int64_t headSize,
                             bool isBackward) {
        cases.push_back({prefix + "Fp16D" + std::to_string(headSize),
                         engine,
                         archs,
                         DataType::HALF,
                         headSize,
                         isBackward});
        cases.push_back({prefix + "Bf16D" + std::to_string(headSize),
                         engine,
                         archs,
                         DataType::BFLOAT16,
                         headSize,
                         isBackward});
    };

#ifdef HKP_INVARIANCE_FLYDSL_BWD_SPLIT
    constexpr const char* BWD_SPLIT = "hipkernel:flydsl_sdpa_bwd_split";
    const auto& g11 = gfx11Archs();
    for(const int64_t d : {int64_t{128}, int64_t{256}})
    {
        addPair("FlydslBwdSplitGfx11", BWD_SPLIT, g11, d, true);
    }
    const auto& g12 = gfx12Archs();
    for(const int64_t d : {int64_t{128}, int64_t{256}, int64_t{384}, int64_t{512}})
    {
        addPair("FlydslBwdSplitGfx12", BWD_SPLIT, g12, d, true);
    }
    const std::vector<std::string> cdna9 = {"gfx90a", "gfx942"};
    for(const int64_t d : {int64_t{384}, int64_t{512}})
    {
        addPair("FlydslBwdSplitCdna", BWD_SPLIT, cdna9, d, true);
    }
#endif

#ifdef HKP_INVARIANCE_FLYDSL_SDPA_AIW
    const auto& g12Aiw = gfx12Archs();
    for(const int64_t d : {int64_t{384}, int64_t{512}})
    {
        addPair("FlydslSdpaAiwGfx12", "hipkernel:flydsl_sdpa_aiw", g12Aiw, d, false);
    }
#endif

    return cases;
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuFlydslSdpaHeadDimSliceInvariance,
                         ::testing::ValuesIn(headDimSliceCases()),
                         [](const ::testing::TestParamInfo<HeadDimSliceCase>& info) {
                             return info.param.name;
                         });

#endif // head-dim slice invariance

} // namespace

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENABLE_SDPA && any invariance define
