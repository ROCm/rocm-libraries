// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_plugin_sdk/EnginePluginApi.h>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hip_kernel_provider::test_utilities;

/**
 * @file IntegrationGpuUnifiedAttentionNonBlockingLaunch.cpp
 * @brief The unified attention engines (gfx950 2D and 3D, gfx942 2D and 3D) enqueue a launch
 *        without waiting on the host: Graph::execute returns while the stream is still held
 *        by a gate only the host can release.
 *
 * The stream is gated with hipStreamWaitValue32 on a host flag before execute. An execute
 * that makes any host-blocking HIP call on the way -- a copy from pageable memory, a
 * synchronize, a blocking memset -- cannot return until the stream reaches it, which is
 * never while the gate holds: that is the deadlock a caller with a stream gate or event
 * dependency the host must release would hit. Execute runs on a worker thread; the test
 * waits for it to return with the gate still held, releases the gate either way (so a
 * failure is a failure, not a hang), and requires the gated work to complete. The same plan
 * is then checked against the CPU reference.
 *
 * Each case runs only on its engine's architecture, and only when the loaded provider
 * serves its engine: a build that packs no rocKE unified-attention descriptors reports the
 * cases as skipped.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace
{

/// How long a non-blocking execute is given to return with the gate held. Execute only
/// enqueues (the plan is built already), so it returns in microseconds to milliseconds.
constexpr auto EXECUTE_RETURN_LIMIT = std::chrono::seconds(20);

struct NonBlockingCase
{
    const char* name;
    ServedEngine engine;
    IngestorSdpaGraphSpec shape;
};

// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
void PrintTo(const NonBlockingCase& testCase, std::ostream* os)
{
    *os << testCase.name;
}

std::vector<NonBlockingCase> nonBlockingCases()
{
    constexpr auto BF16 = DataType::BFLOAT16;
    return {
        // The decode graph the OOTB evaluation deadlocked on: a stream-gated timer released
        // by a thread that needed the GIL Graph.execute held.
        {"Gfx950Unified3DDecode",
         {"hipkernel:Gfx950AttentionUnified3D", "gfx950"},
         {BF16, 128, 32, 8, SdpaMask::NO_MASK, 1, 1, 1024}},
        {"Gfx950Unified2DPrefill",
         {"hipkernel:Gfx950AttentionUnified2D", "gfx950"},
         {BF16, 128, 8, 2, SdpaMask::BOUNDS_TOP_LEFT, 3, 512, 512}},
        {"Gfx942Unified3dDecode",
         {"hipkernel:Gfx942AttentionUnified3d", "gfx942"},
         {BF16, 128, 32, 8, SdpaMask::BOUNDS_BOTTOM_RIGHT, 2, 1, 1024}},
        {"Gfx942Unified2DPrefill",
         {"hipkernel:Gfx942AttentionUnified2D", "gfx942"},
         {BF16, 128, 64, 8, SdpaMask::BOUNDS_BOTTOM_RIGHT, 2, 96, 256}},
    };
}

/// A device allocation freed on scope exit.
class DeviceBuffer
{
public:
    explicit DeviceBuffer(size_t bytes)
    {
        if(hipMalloc(&_ptr, bytes == 0 ? 1 : bytes) != hipSuccess)
        {
            _ptr = nullptr;
        }
    }
    ~DeviceBuffer()
    {
        if(_ptr != nullptr)
        {
            static_cast<void>(hipFree(_ptr));
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&&) = delete;
    DeviceBuffer& operator=(DeviceBuffer&&) = delete;

    void* get() const
    {
        return _ptr;
    }

private:
    void* _ptr = nullptr;
};

/// A host flag the stream waits on, released from the host. Releasing is idempotent.
class StreamGate
{
public:
    StreamGate()
    {
        if(hipHostMalloc(&_flag, sizeof(uint32_t), hipHostMallocCoherent) != hipSuccess)
        {
            _flag = nullptr;
            return;
        }
        __atomic_store_n(_flag, 0U, __ATOMIC_SEQ_CST);
    }
    ~StreamGate()
    {
        release();
        if(_flag != nullptr)
        {
            static_cast<void>(hipHostFree(_flag));
        }
    }
    StreamGate(const StreamGate&) = delete;
    StreamGate& operator=(const StreamGate&) = delete;
    StreamGate(StreamGate&&) = delete;
    StreamGate& operator=(StreamGate&&) = delete;

    bool valid() const
    {
        return _flag != nullptr;
    }

    /// Everything enqueued on @p stream after this waits until release().
    hipError_t hold(hipStream_t stream) const
    {
        return hipStreamWaitValue32(stream, _flag, 1U, hipStreamWaitValueEq, 0xFFFFFFFFU);
    }

    void release() const
    {
        if(_flag != nullptr)
        {
            __atomic_store_n(_flag, 1U, __ATOMIC_SEQ_CST);
        }
    }

private:
    uint32_t* _flag = nullptr;
};

size_t elementBytes(DataType dataType)
{
    return dataType == DataType::FLOAT ? 4 : 2;
}

/// Empty when the provider the harness loaded serves @p engineName, else why not.
std::string loadedProviderMissingEngine(const std::string& engineName)
{
    const auto pluginPath = detail::loadedProviderPluginPath();
    auto* library = hipdnn_data_sdk::utilities::openLoadedLibrary(pluginPath);
    if(library == nullptr)
    {
        return "the provider at " + pluginPath.string() + " is not loaded";
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    auto* getAllEngineIds = reinterpret_cast<decltype(&hipdnnEnginePluginGetAllEngineIds)>(
        hipdnn_data_sdk::utilities::getSymbol(library, "hipdnnEnginePluginGetAllEngineIds"));
    std::vector<int64_t> engines;
    uint32_t count = 0;
    if(getAllEngineIds != nullptr
       && getAllEngineIds(nullptr, 0, &count) == HIPDNN_PLUGIN_STATUS_SUCCESS)
    {
        engines.resize(count);
        if(getAllEngineIds(engines.data(), count, &count) != HIPDNN_PLUGIN_STATUS_SUCCESS)
        {
            engines.clear();
        }
        engines.resize(std::min<size_t>(count, engines.size()));
    }
    // Releases only the reference this function took. The harness keeps the provider loaded.
    hipdnn_data_sdk::utilities::closeLibrary(library);
    if(getAllEngineIds == nullptr)
    {
        return "the provider at " + pluginPath.string()
               + " exports no hipdnnEnginePluginGetAllEngineIds";
    }
    const auto id = hipdnn_data_sdk::utilities::engineNameToId(engineName);
    if(std::find(engines.begin(), engines.end(), id) == engines.end())
    {
        return "the loaded provider does not serve " + engineName
               + "; this build packed no descriptors for it";
    }
    return {};
}

} // namespace

class IntegrationGpuUnifiedAttentionNonBlockingLaunch : public ServedEngineHarness<NonBlockingCase>
{
protected:
    IntegrationGpuUnifiedAttentionNonBlockingLaunch()
        : ServedEngineHarness<NonBlockingCase>(GetParam().engine, "unified-nonblocking-case")
    {
    }

    void SetUp() override
    {
        ServedEngineHarness<NonBlockingCase>::SetUp();
        if(IsSkipped() || HasFatalFailure())
        {
            return;
        }
        const std::string missing = loadedProviderMissingEngine(GetParam().engine.name);
        if(!missing.empty())
        {
            GTEST_SKIP() << missing;
        }
    }
};

TEST_P(IntegrationGpuUnifiedAttentionNonBlockingLaunch, ExecuteReturnsWhileTheStreamIsGated)
{
    const auto& testCase = GetParam();
    const auto& s = testCase.shape;

    int canWait = 0;
    ASSERT_EQ(hipDeviceGetAttribute(&canWait, hipDeviceAttributeCanUseStreamWaitValue, _deviceId),
              hipSuccess);
    if(canWait == 0)
    {
        GTEST_SKIP() << "this device does not support hipStreamWaitValue32";
    }

    const auto sdpa = detail::buildSdpaGraph(testCase.name, s);
    ASSERT_NO_FATAL_FAILURE(buildOperationGraphTheEngineOffersToServe(*sdpa.graph));
    ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*sdpa.graph, engineId(), {}));

    // Contents do not matter here: the CPU-reference run below checks the answer.
    const size_t element = elementBytes(s.dataType);
    const DeviceBuffer q(static_cast<size_t>(s.batch * s.queryHeads * s.seqQ * s.headSize)
                         * element);
    const DeviceBuffer k(static_cast<size_t>(s.batch * s.kvHeads * s.seqKv * s.headSize) * element);
    const DeviceBuffer v(static_cast<size_t>(s.batch * s.kvHeads * s.seqKv * s.headSize) * element);
    const DeviceBuffer o(static_cast<size_t>(s.batch * s.queryHeads * s.seqQ * s.headSize)
                         * element);
    int64_t workspaceBytes = 0;
    const auto result = sdpa.graph->get_workspace_size(workspaceBytes);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    const DeviceBuffer workspace(static_cast<size_t>(workspaceBytes));
    ASSERT_TRUE(q.get() != nullptr && k.get() != nullptr && v.get() != nullptr && o.get() != nullptr
                && workspace.get() != nullptr);

    std::unordered_map<int64_t, void*> variantPack{
        {1, q.get()}, {2, k.get()}, {3, v.get()}, {4, o.get()}};

    const StreamGate gate;
    ASSERT_TRUE(gate.valid());
    ASSERT_EQ(gate.hold(_stream), hipSuccess);

    auto executed = std::async(std::launch::async, [&] {
        static_cast<void>(hipSetDevice(_deviceId));
        return sdpa.graph->execute(_handle, variantPack, workspace.get());
    });
    const bool returnedWhileGated
        = executed.wait_for(EXECUTE_RETURN_LIMIT) == std::future_status::ready;

    // Released either way: a blocking execute then returns and the test reports it.
    gate.release();
    const auto status = executed.get();

    EXPECT_TRUE(returnedWhileGated)
        << testCase.engine.name << ": Graph::execute did not return within "
        << EXECUTE_RETURN_LIMIT.count()
        << " s while the stream was gated; its launch path waits on the host for the stream "
           "(a pageable host-to-device copy, a synchronize or a blocking memset)";
    ASSERT_EQ(status.code, ErrorCode::OK) << status.err_msg;
    ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
    ASSERT_EQ(hipGetLastError(), hipSuccess);

    // The same plan, ungated, against the CPU reference: the device-written metadata is
    // what the kernels read.
    GraphVerificationContext context(*sdpa.graph);
    const float tolerance = detail::sdpaForwardTolerance(s.dataType);
    registerValidator(context, sdpa.output, tolerance, tolerance);
    verifyBuiltGraph(context, /*seed=*/0);
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         IntegrationGpuUnifiedAttentionNonBlockingLaunch,
                         ::testing::ValuesIn(nonBlockingCases()),
                         [](const ::testing::TestParamInfo<NonBlockingCase>& info) {
                             return std::string(info.param.name);
                         });

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)
