// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/LayernormAttributes.hpp>
#include <hipdnn_frontend/attributes/RMSNormAttributes.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;

namespace hip_kernel_provider::code_cache_capture::test
{
namespace
{
constexpr const char* RMSNORM_SERVING_ENGINE_NAME = "hipkernel:RmsNormFwd";
constexpr const char* LAYERNORM_SERVING_ENGINE_NAME = "hipkernel:LayernormFwd";

struct StreamDeleter
{
    void operator()(hipStream_t stream) const noexcept
    {
        (void)hipStreamDestroy(stream);
    }
};
using ScopedStream = std::unique_ptr<std::remove_pointer_t<hipStream_t>, StreamDeleter>;

struct HandleDeleter
{
    void operator()(hipdnnHandle_t handle) const noexcept
    {
        (void)hipdnnDestroy(handle);
    }
};
using ScopedHandle = std::unique_ptr<std::remove_pointer_t<hipdnnHandle_t>, HandleDeleter>;

struct GraphDeleter
{
    void operator()(hipGraph_t graph) const noexcept
    {
        (void)hipGraphDestroy(graph);
    }
};
using ScopedGraph = std::unique_ptr<std::remove_pointer_t<hipGraph_t>, GraphDeleter>;

struct GraphExecDeleter
{
    void operator()(hipGraphExec_t exec) const noexcept
    {
        (void)hipGraphExecDestroy(exec);
    }
};
using ScopedGraphExec = std::unique_ptr<std::remove_pointer_t<hipGraphExec_t>, GraphExecDeleter>;

class ActiveCaptureGuard
{
public:
    explicit ActiveCaptureGuard(hipStream_t stream) noexcept
        : _stream(stream)
    {
    }

    ~ActiveCaptureGuard()
    {
        if(_stream != nullptr)
        {
            hipGraph_t abortedGraph = nullptr;
            (void)hipStreamEndCapture(_stream, &abortedGraph);
            if(abortedGraph != nullptr)
            {
                (void)hipGraphDestroy(abortedGraph);
            }
        }
    }

    hipError_t end(hipGraph_t* outGraph) noexcept
    {
        hipStream_t stream = _stream;
        _stream = nullptr;
        return hipStreamEndCapture(stream, outGraph);
    }

    ActiveCaptureGuard(const ActiveCaptureGuard&) = delete;
    ActiveCaptureGuard& operator=(const ActiveCaptureGuard&) = delete;
    ActiveCaptureGuard(ActiveCaptureGuard&&) = delete;
    ActiveCaptureGuard& operator=(ActiveCaptureGuard&&) = delete;

private:
    hipStream_t _stream = nullptr;
};

/// Removes @p varName from the process environment for the scope's lifetime and restores its
/// previous state (including absence vs. an empty value) on exit. Never sets an empty value
/// (GTest parses GTEST_TOTAL_SHARDS="" as 0 and aborts).
///
/// Only the OS environment (getEnv/setEnv/unsetEnv) is touched: on Windows, std::system() spawns
/// children with lpEnvironment=nullptr so they inherit the Win32 PEB and build a fresh CRT
/// environment from it, while leaving the parent's CRT _environ undisturbed.
class ScopedEnvUnsetter
{
public:
    explicit ScopedEnvUnsetter(std::string varName)
        : _varName(std::move(varName))
        , _originalValue(getEnv(_varName.c_str(), ABSENT))
    {
        unsetEnv(_varName.c_str());
    }

    ~ScopedEnvUnsetter()
    {
        if(_originalValue == ABSENT)
        {
            unsetEnv(_varName.c_str());
        }
        else
        {
            setEnv(_varName.c_str(), _originalValue.c_str());
        }
    }

    ScopedEnvUnsetter(const ScopedEnvUnsetter&) = delete;
    ScopedEnvUnsetter& operator=(const ScopedEnvUnsetter&) = delete;
    ScopedEnvUnsetter(ScopedEnvUnsetter&&) = delete;
    ScopedEnvUnsetter& operator=(ScopedEnvUnsetter&&) = delete;

private:
    static constexpr const char* ABSENT = "\x01unset";

    std::string _varName;
    std::string _originalValue;
};

struct BuiltRmsnormPlan
{
    Graph graph;
    std::shared_ptr<TensorAttributes> yAttr;
    GraphTensorBundle bundle;
    std::unique_ptr<Workspace<>> workspace;
};

bool buildRmsnormPlan(hipdnnHandle_t handle,
                      unsigned int seed,
                      float scaleBias,
                      BuiltRmsnormPlan& out,
                      std::string& errOut)
{
    const std::vector<int64_t> dims = {2, 8, 4, 4};
    const std::vector<int64_t> affineDims = {1, 1, 1, 4};

    out.graph.set_name("HipMlopsRmsnormCacheAndCapture");
    out.graph.set_intermediate_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_io_data_type(hipdnn_frontend::DataType::FLOAT);
    out.graph.set_preferred_engine_id_ext(RMSNORM_SERVING_ENGINE_NAME);

    const auto xAttr = std::make_shared<TensorAttributes>(
        makeTensorAttributes("X", dims, generateStrides(dims, TensorLayout::NCHW.strideOrder)));
    const auto scaleAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
        "scale", affineDims, generateStrides(affineDims, TensorLayout::NCHW.strideOrder)));
    auto epsAttr = std::make_shared<TensorAttributes>();
    epsAttr->set_name("epsilon")
        .set_dim({1})
        .set_stride({1})
        .set_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_compile_time_constant(1e-5f);

    RMSNormAttributes attrs;
    attrs.set_epsilon(epsAttr);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);

    auto [yAttr, invRmsAttr] = out.graph.rmsnorm(xAttr, scaleAttr, attrs);
    yAttr->set_output(true).set_data_type(hipdnn_frontend::DataType::FLOAT);
    invRmsAttr->set_output(true).set_data_type(hipdnn_frontend::DataType::FLOAT);
    out.yAttr = yAttr;

    const auto built = out.graph.build(handle);
    if(built.code != ErrorCode::OK)
    {
        errOut = built.err_msg;
        return false;
    }
    int64_t selectedEngineId = 0;
    if(const auto queried = out.graph.get_execution_plan_engine_id(selectedEngineId);
       queried.code != ErrorCode::OK)
    {
        errOut = queried.err_msg;
        return false;
    }
    if(selectedEngineId != engineNameToId(RMSNORM_SERVING_ENGINE_NAME))
    {
        errOut = "Expected engine hipkernel:RmsNormFwd, got engineId="
                 + std::to_string(selectedEngineId);
        return false;
    }

    out.graph.visit([&](const INode& node) {
        const auto addTensor = [&](const std::shared_ptr<TensorAttributes>& tensorAttr) {
            if(tensorAttr->get_is_virtual() || tensorAttr->get_uid() == epsAttr->get_uid()
               || out.bundle.tensors.find(tensorAttr->get_uid()) != out.bundle.tensors.end())
            {
                return;
            }
            out.bundle.addTensor(*tensorAttr, createTensorFromAttribute(*tensorAttr));
        };
        for(const auto& t : node.getNodeOutputTensorAttributes())
        {
            addTensor(t);
        }
        for(const auto& t : node.getNodeInputTensorAttributes())
        {
            addTensor(t);
        }
    });

    for(auto& [uid, tensor] : out.bundle.tensors)
    {
        (void)tensor;
        out.bundle.randomizeTensor(uid, -1.0f + scaleBias, 1.0f + scaleBias, seed);
    }

    int64_t wsBytes = 0;
    const auto sized = out.graph.get_workspace_size(wsBytes);
    if(sized.code != ErrorCode::OK)
    {
        errOut = sized.err_msg;
        return false;
    }
    out.workspace = std::make_unique<Workspace<>>(static_cast<size_t>(wsBytes));
    return true;
}

std::vector<float> readOutput(BuiltRmsnormPlan& plan)
{
    const auto& tensor = plan.bundle.tensors.at(plan.yAttr->get_uid());
    tensor->markDeviceModified();
    const auto* hostData = static_cast<const float*>(tensor->rawHostData());
    return {hostData, hostData + tensor->elementCount()};
}

size_t countRegularFiles(const std::filesystem::path& dir)
{
    std::error_code ec;
    if(!std::filesystem::is_directory(dir, ec) || ec)
    {
        return 0;
    }
    size_t count = 0;
    for(std::filesystem::recursive_directory_iterator it(dir, ec), end; !ec && it != end;
        it.increment(ec))
    {
        std::error_code entryEc;
        if(it->is_regular_file(entryEc) && !entryEc)
        {
            ++count;
        }
    }
    return count;
}

class IntegrationGpuHipMlopsCodeCacheAndCapture : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipInit(0), hipSuccess);
        ASSERT_EQ(hipGetDevice(&_deviceId), hipSuccess);

        const auto pluginPath = std::filesystem::weakly_canonical(
            hipdnn_data_sdk::utilities::getCurrentExecutableDirectory() / PLUGIN_PATH);
        _pluginPathStr = pluginPath.string();
        const std::array<const char*, 1> paths = {_pluginPathStr.c_str()};
        ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(
                      paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);

        std::random_device rd;
        _cacheDir = std::filesystem::temp_directory_path()
                    / ("hipdnn_mlops_l1_" + std::to_string(rd()) + "_" + std::to_string(rd()));
        std::filesystem::create_directories(_cacheDir);
    }

    void TearDown() override
    {
        (void)hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_LAZY);
        if(!_cacheDir.empty())
        {
            std::error_code ec;
            std::filesystem::remove_all(_cacheDir, ec);
        }
    }

    void runColdAndWarmBackendL1Test(const char* testCaseName, bool verifyWarm) const
    {
        const std::string childPhase = getEnv("HIPDNN_TEST_MLOPS_CHILD_PHASE");
        const std::string childCacheDir = getEnv("HIPDNN_TEST_MLOPS_CHILD_DIR");
        const std::string childOutPath = getEnv("HIPDNN_TEST_MLOPS_CHILD_OUT");
        if(!childPhase.empty() && !childCacheDir.empty() && !childOutPath.empty())
        {
            const bool isWarm = (childPhase == "warm");
            const bool disabled = (childPhase == "disabled");
            const ScopedEnvironmentVariableSetter setCacheDir("HIPDNN_CACHE_DIR", childCacheDir);
            const ScopedEnvironmentVariableSetter setSharedL1("HIPDNN_CACHE_SHARED_L1", "1");
            const ScopedEnvironmentVariableSetter setDisable("HIPDNN_DISABLE_CACHE",
                                                             disabled ? "1" : "0");
            const ScopedEnvironmentVariableSetter clearUrl("HIPDNN_CACHE_STORE_URL", "");
            const ScopedEnvironmentVariableSetter clearNamespaces("HIPDNN_CACHE_NAMESPACES", "");
            const ScopedEnvironmentVariableSetter setTrace("HIPDNN_CACHE_TRACE", "1");
            const ScopedEnvironmentVariableSetter setVerify("HIPDNN_CACHE_VERIFY",
                                                            (isWarm && verifyWarm) ? "1" : "0");

            int token = 0;
            hipdnnSeverity_t origLevel = HIPDNN_SEV_OFF;
            ASSERT_EQ(hipdnnBackendGetGlobalLogLevel_ext(&origLevel), HIPDNN_STATUS_SUCCESS);
            const auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
            const auto cb = IsolatedLogRecorder::getIsolatedUserRecordingCallback();
            ASSERT_EQ(
                hipdnnSetUserLogCallback_ext(cb, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &token),
                HIPDNN_STATUS_SUCCESS);
            ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);
            const struct RestoreLog
            {
                hipdnnUserLogCallback_t callback;
                void* userToken;
                hipdnnSeverity_t saved;
                ~RestoreLog()
                {
                    (void)hipdnnSetUserLogCallback_ext(
                        callback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_SYNC, userToken);
                    (void)hipdnnBackendSetGlobalLogLevel_ext(saved);
                }
            } restore{cb, &token, origLevel};

            hipStream_t rawStream = nullptr;
            ASSERT_EQ(hipStreamCreate(&rawStream), hipSuccess);
            ScopedStream stream(rawStream);

            hipdnnHandle_t rawHandle = nullptr;
            ASSERT_EQ(hipdnnCreate(&rawHandle), HIPDNN_STATUS_SUCCESS);
            ScopedHandle handle(rawHandle);
            ASSERT_EQ(hipdnnSetStream(handle.get(), stream.get()), HIPDNN_STATUS_SUCCESS);

            std::vector<float> outVec;
            {
                BuiltRmsnormPlan plan;
                std::string err;
                ASSERT_TRUE(buildRmsnormPlan(handle.get(), 101U, 0.0f, plan, err)) << err;
                auto pack = plan.bundle.toDeviceVariantPack();
                const auto exec = plan.graph.execute(handle.get(), pack, plan.workspace->get());
                ASSERT_EQ(exec.code, ErrorCode::OK) << exec.err_msg;
                ASSERT_EQ(hipStreamSynchronize(stream.get()), hipSuccess);
                outVec = readOutput(plan);
            }
            handle.reset();
            stream.reset();

            if(isWarm)
            {
                EXPECT_TRUE(
                    recorder.hasLogContaining(HIPDNN_SEV_INFO, "unified cache: hit L1 plugins/"))
                    << recorder.getRecordedLogsAsString();
                if(verifyWarm)
                {
                    EXPECT_TRUE(recorder.hasLogContaining(
                        HIPDNN_SEV_INFO, "Code object cache miss for kernels/RMSNormFwd.cpp"))
                        << recorder.getRecordedLogsAsString();
                    EXPECT_FALSE(recorder.hasLogContaining("differs from a recomputed one"))
                        << recorder.getRecordedLogsAsString();
                }
                else
                {
                    EXPECT_TRUE(recorder.hasLogContaining(
                        HIPDNN_SEV_INFO, "Code object cache hit for kernels/RMSNormFwd.cpp"))
                        << recorder.getRecordedLogsAsString();
                    EXPECT_FALSE(recorder.hasLogContaining("Code object cache miss for "))
                        << recorder.getRecordedLogsAsString();
                    EXPECT_FALSE(recorder.hasLogContaining("failed to load, compiling"))
                        << recorder.getRecordedLogsAsString();
                }
            }
            else
            {
                EXPECT_TRUE(
                    recorder.hasLogContaining(HIPDNN_SEV_INFO, "unified cache: miss plugins/"))
                    << recorder.getRecordedLogsAsString();
                if(disabled)
                {
                    EXPECT_FALSE(recorder.hasLogContaining("unified cache: hit L1 plugins/"));
                    EXPECT_TRUE(recorder.hasLogContaining(
                        HIPDNN_SEV_INFO, "Code object cache miss for kernels/RMSNormFwd.cpp"))
                        << recorder.getRecordedLogsAsString();
                }
            }

            std::ofstream out(std::filesystem::path(childOutPath), std::ios::binary);
            ASSERT_TRUE(out.good());
            out.write(reinterpret_cast<const char*>(outVec.data()),
                      static_cast<std::streamsize>(outVec.size() * sizeof(float)));
            ASSERT_TRUE(out.good());
            return;
        }

#if defined(_WIN32)
        const auto exe
            = getCurrentExecutableDirectory() / "hip_kernel_provider_integration_tests.exe";
#else
        const auto exe = getCurrentExecutableDirectory() / "hip_kernel_provider_integration_tests";
#endif
        std::string cmd = "\"";
        cmd += exe.u8string();
        cmd += "\" --gtest_filter=IntegrationGpuHipMlopsCodeCacheAndCapture.";
        cmd += testCaseName;

        const auto coldFile = _cacheDir / "cold_out.bin";
        const auto warmFile = _cacheDir / "warm_out.bin";
        const ScopedEnvUnsetter unsetShardIndex("GTEST_SHARD_INDEX");
        const ScopedEnvUnsetter unsetTotalShards("GTEST_TOTAL_SHARDS");
        const ScopedEnvironmentVariableSetter setChildDir("HIPDNN_TEST_MLOPS_CHILD_DIR",
                                                          _cacheDir.u8string());

        const auto runChild = [&](const char* phase, const std::filesystem::path& output) {
            const ScopedEnvironmentVariableSetter setPhase("HIPDNN_TEST_MLOPS_CHILD_PHASE", phase);
            const ScopedEnvironmentVariableSetter setOut("HIPDNN_TEST_MLOPS_CHILD_OUT",
                                                         output.u8string());
            return std::system(cmd.c_str());
        };
        ASSERT_EQ(runChild("cold", coldFile), 0);

        // Cold process must persist at least one framed code object under
        // <cacheDir>/rotating/plugins/.
        ASSERT_GE(countRegularFiles(_cacheDir / "rotating" / "plugins"), 1U);

        ASSERT_EQ(runChild("warm", warmFile), 0);

        const auto readFloats = [](const std::filesystem::path& p) {
            std::ifstream in(p, std::ios::binary | std::ios::ate);
            const auto bytes = static_cast<size_t>(in.tellg());
            in.seekg(0);
            std::vector<float> vals(bytes / sizeof(float), 0.0f);
            in.read(reinterpret_cast<char*>(vals.data()), static_cast<std::streamsize>(bytes));
            return vals;
        };
        const auto coldOut = readFloats(coldFile);
        const auto warmOut = readFloats(warmFile);
        ASSERT_FALSE(coldOut.empty());
        EXPECT_EQ(warmOut, coldOut);
        if(!verifyWarm)
        {
            // Same populated root, fresh process: disabling persistence must force a real
            // compilation and produce the same values as loading the stored object.
            const auto disabledFile = _cacheDir / "disabled_out.bin";
            ASSERT_EQ(runChild("disabled", disabledFile), 0);
            EXPECT_EQ(readFloats(disabledFile), coldOut);
        }
    }

    int _deviceId = 0;
    std::string _pluginPathStr;
    std::filesystem::path _cacheDir;
    ScopedEnvironmentVariableSetter _sharedL1{"HIPDNN_CACHE_SHARED_L1", "1"};
};

} // namespace

TEST_F(IntegrationGpuHipMlopsCodeCacheAndCapture, ColdAndWarmProcessesPersistAndLoadFromBackendL1)
{
    runColdAndWarmBackendL1Test("ColdAndWarmProcessesPersistAndLoadFromBackendL1",
                                /*verifyWarm=*/false);
}

TEST_F(IntegrationGpuHipMlopsCodeCacheAndCapture,
       ColdAndWarmProcessesPersistAndHitBackendL1WithVerifyMode)
{
    runColdAndWarmBackendL1Test("ColdAndWarmProcessesPersistAndHitBackendL1WithVerifyMode",
                                /*verifyWarm=*/true);
}

TEST_F(IntegrationGpuHipMlopsCodeCacheAndCapture,
       SecondThreadPlanBuildAndDestroyKeepGlobalStreamCaptureValid)
{
    const ScopedEnvironmentVariableSetter setCacheDir("HIPDNN_CACHE_DIR", _cacheDir.u8string());

    hipStream_t rawCapturedStream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&rawCapturedStream, hipStreamNonBlocking), hipSuccess);
    ScopedStream capturedStream(rawCapturedStream);

    hipdnnHandle_t rawWorkerHandle = nullptr;
    ASSERT_EQ(hipdnnCreate(&rawWorkerHandle), HIPDNN_STATUS_SUCCESS);
    ScopedHandle workerHandle(rawWorkerHandle);

    ASSERT_EQ(hipStreamBeginCapture(capturedStream.get(), hipStreamCaptureModeGlobal), hipSuccess);
    ActiveCaptureGuard captureGuard(capturedStream.get());

    std::string workerError;
    std::thread builder([&] {
        if(hipSetDevice(_deviceId) != hipSuccess)
        {
            workerError = "hipSetDevice failed on worker thread";
            return;
        }
        // Build and destroy two distinct LayernormFwd plans (cold compile + warm hit) during
        // capture.
        for(const int64_t channels : {int64_t{4}, int64_t{8}})
        {
            const std::vector<int64_t> dims = {2, 4, 2, channels};
            const std::vector<int64_t> affineDims = {1, 1, 1, channels};
            Graph g;
            g.set_name("CrossThreadCaptureLn")
                .set_intermediate_data_type(hipdnn_frontend::DataType::FLOAT)
                .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
                .set_io_data_type(hipdnn_frontend::DataType::FLOAT);
            g.set_preferred_engine_id_ext(LAYERNORM_SERVING_ENGINE_NAME);
            const auto x = std::make_shared<TensorAttributes>(makeTensorAttributes(
                "X", dims, generateStrides(dims, TensorLayout::NCHW.strideOrder)));
            const auto scale = std::make_shared<TensorAttributes>(makeTensorAttributes(
                "scale", affineDims, generateStrides(affineDims, TensorLayout::NCHW.strideOrder)));
            const auto bias = std::make_shared<TensorAttributes>(makeTensorAttributes(
                "bias", affineDims, generateStrides(affineDims, TensorLayout::NCHW.strideOrder)));
            const auto eps = std::make_shared<TensorAttributes>();
            eps->set_name("eps")
                .set_dim({1})
                .set_stride({1})
                .set_data_type(hipdnn_frontend::DataType::FLOAT)
                .set_compile_time_constant(1e-5f);
            LayernormAttributes attrs;
            attrs.set_epsilon(eps);
            attrs.set_forward_phase(NormFwdPhase::TRAINING);
            auto outs = g.layernorm(x, scale, bias, attrs);
            outs[0]->set_output(true).set_data_type(hipdnn_frontend::DataType::FLOAT);
            outs[1]->set_output(true).set_data_type(hipdnn_frontend::DataType::FLOAT);
            outs[2]->set_output(true).set_data_type(hipdnn_frontend::DataType::FLOAT);
            const auto built = g.build(workerHandle.get());
            if(built.code != ErrorCode::OK)
            {
                workerError = built.err_msg;
                return;
            }
            int64_t selectedEngineId = 0;
            if(const auto queried = g.get_execution_plan_engine_id(selectedEngineId);
               queried.code != ErrorCode::OK
               || selectedEngineId != engineNameToId(LAYERNORM_SERVING_ENGINE_NAME))
            {
                workerError = "Expected engine hipkernel:LayernormFwd, got engineId="
                              + std::to_string(selectedEngineId);
                return;
            }
        }
    });
    builder.join();

    hipGraph_t rawCapturedGraph = nullptr;
    const auto endStatus = captureGuard.end(&rawCapturedGraph);
    ScopedGraph capturedGraph(rawCapturedGraph);

    capturedGraph.reset();
    workerHandle.reset();
    capturedStream.reset();

    EXPECT_TRUE(workerError.empty()) << workerError;
    EXPECT_EQ(endStatus, hipSuccess) << hipGetErrorString(endStatus);
}

TEST_F(IntegrationGpuHipMlopsCodeCacheAndCapture,
       ConcurrentCapturedGraphReplayAcrossIndependentHandlesAndStreams)
{
    const ScopedEnvironmentVariableSetter setCacheDir("HIPDNN_CACHE_DIR", _cacheDir.u8string());

    // Member declaration order ensures reverse destruction order:
    // exec -> graph -> plan -> handle -> stream.
    struct Lane
    {
        ScopedStream stream;
        ScopedHandle handle;
        BuiltRmsnormPlan plan;
        std::unordered_map<int64_t, void*> pack;
        std::vector<float> expected;
        ScopedGraph graph;
        ScopedGraphExec exec;
    };

    std::array<Lane, 2> lanes;
    for(size_t i = 0; i < lanes.size(); ++i)
    {
        auto& lane = lanes[i];
        hipStream_t rawStream = nullptr;
        ASSERT_EQ(hipStreamCreateWithFlags(&rawStream, hipStreamNonBlocking), hipSuccess);
        lane.stream.reset(rawStream);

        hipdnnHandle_t rawHandle = nullptr;
        ASSERT_EQ(hipdnnCreate(&rawHandle), HIPDNN_STATUS_SUCCESS);
        lane.handle.reset(rawHandle);
        ASSERT_EQ(hipdnnSetStream(lane.handle.get(), lane.stream.get()), HIPDNN_STATUS_SUCCESS);

        std::string err;
        ASSERT_TRUE(buildRmsnormPlan(lane.handle.get(),
                                     static_cast<unsigned int>(200 + i * 37),
                                     static_cast<float>(i) * 0.5f,
                                     lane.plan,
                                     err))
            << err;
        lane.pack = lane.plan.bundle.toDeviceVariantPack();

        // Compute eager reference output first.
        ASSERT_EQ(
            lane.plan.graph.execute(lane.handle.get(), lane.pack, lane.plan.workspace->get()).code,
            ErrorCode::OK);
        ASSERT_EQ(hipStreamSynchronize(lane.stream.get()), hipSuccess);
        lane.expected = readOutput(lane.plan);

        // Capture into an independent hipGraphExec_t.
        ASSERT_EQ(hipStreamBeginCapture(lane.stream.get(), hipStreamCaptureModeThreadLocal),
                  hipSuccess);
        ActiveCaptureGuard captureGuard(lane.stream.get());
        ASSERT_EQ(
            lane.plan.graph.execute(lane.handle.get(), lane.pack, lane.plan.workspace->get()).code,
            ErrorCode::OK);
        hipGraph_t rawGraph = nullptr;
        ASSERT_EQ(captureGuard.end(&rawGraph), hipSuccess);
        lane.graph.reset(rawGraph);

        hipGraphExec_t rawExec = nullptr;
        ASSERT_EQ(hipGraphInstantiate(&rawExec, lane.graph.get(), nullptr, nullptr, 0), hipSuccess);
        lane.exec.reset(rawExec);
    }

    ASSERT_NE(lanes[0].expected, lanes[1].expected);

    // Poison both output device buffers before concurrent replay.
    for(auto& lane : lanes)
    {
        const auto& outTensor = lane.plan.bundle.tensors.at(lane.plan.yAttr->get_uid());
        ASSERT_EQ(hipMemsetAsync(lane.pack.at(lane.plan.yAttr->get_uid()),
                                 0,
                                 outTensor->elementCount() * sizeof(float),
                                 lane.stream.get()),
                  hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(lane.stream.get()), hipSuccess);
    }

    std::array<hipError_t, 2> replayErrors{hipSuccess, hipSuccess};
    std::vector<std::thread> workers;
    workers.reserve(lanes.size());
    for(size_t i = 0; i < lanes.size(); ++i)
    {
        workers.emplace_back([&, i] {
            if(const auto setErr = hipSetDevice(_deviceId); setErr != hipSuccess)
            {
                replayErrors[i] = setErr;
                return;
            }
            for(int iter = 0; iter < 8; ++iter)
            {
                if(const auto launchErr
                   = hipGraphLaunch(lanes[i].exec.get(), lanes[i].stream.get());
                   launchErr != hipSuccess)
                {
                    replayErrors[i] = launchErr;
                    return;
                }
            }
            replayErrors[i] = hipStreamSynchronize(lanes[i].stream.get());
        });
    }
    for(auto& w : workers)
    {
        w.join();
    }

    for(size_t i = 0; i < lanes.size(); ++i)
    {
        EXPECT_EQ(replayErrors[i], hipSuccess) << hipGetErrorString(replayErrors[i]);
        const auto actual = readOutput(lanes[i].plan);
        ASSERT_EQ(actual.size(), lanes[i].expected.size());
        for(size_t idx = 0; idx < actual.size(); ++idx)
        {
            EXPECT_NEAR(actual[idx], lanes[i].expected[idx], 1e-5f)
                << "lane=" << i << " idx=" << idx;
        }
    }
}

} // namespace hip_kernel_provider::code_cache_capture::test
