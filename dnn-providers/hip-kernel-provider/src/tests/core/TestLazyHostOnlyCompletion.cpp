// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <gtest/gtest.h>

/**
 * @file TestLazyHostOnlyCompletion.cpp
 * @brief RFC 0028 § 3.3 "Host-only contract" and § 7.1 "Host-only completion": building the
 *        lazy runtime (the UED stage of a library load) and completing an engine perform no
 *        device or pinned-host allocation or release, no device memory fill or copy, no
 *        runtime compilation, no code-object load or unload and no synchronization, so the
 *        support-query contract (PluginDevelopment.md) and a hipGraph capture in progress on
 *        another stream stay intact. The ASM SDPA engine's L1 models, bound at its first
 *        estimate, are held to the same contract.
 *
 * The binary defines the HIP and HIPRTC entry points of those classes itself (the interposers
 * below; the counters they bump are in LazyEngineTestSupport.hpp), and the HIP device queries,
 * which it counts apart and asserts only where every device fact is scripted. Each interposer
 * counts its calls while a test has armed the counters and forwards every call to the next
 * definition of its symbol (dlsym(RTLD_NEXT)): libamdhip64's for a HIP entry point,
 * libhiprtc's for a HIPRTC one. The rest of the binary sees HIP unchanged. The provider is
 * linked into this binary as objects (hip_kernel_provider_private), so its calls bind to the
 * interposers at link time, whatever symbol version the runtime libraries define. A call made
 * from inside a shared library reaches them only because the binary exports them
 * (core/HipCallInterposers.list), which EveryInterposerIsExportedForwardsAndCountsWhileArmed
 * checks; such a call names the version node its library was linked against (hipMalloc@hip_4.2,
 * say), and the dynamic linker binds a versioned reference to an unversioned definition earlier
 * in the global scope, which the exported interposers are.
 *
 * Linux only: on Windows each DLL binds its HIP imports to amdhip64 directly, so an executable
 * cannot interpose them, and the cases skip.
 */

#if defined(__linux__)

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <thread>

#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/ingestor/LazyDescriptorCatalog.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "LazyEngineTestSupport.hpp"
#include "core/Container.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/PointwiseTestGraphs.hpp"

#ifdef HIPDNN_ENGINE_ASM_SDPA
#include "engines/asm_sdpa_engine/AsmSdpaEngine.hpp"
#include "mocks/MockPlanBuilder.hpp"
#endif

namespace
{

using hip_kernel_provider::testing::HIP_CALL_NAMES;
using hip_kernel_provider::testing::HIP_DEVICE_QUERY_NAMES;
using hip_kernel_provider::testing::HipCall;
using hip_kernel_provider::testing::hipCallCountingArmed;
using hip_kernel_provider::testing::hipCallsWhileArmed;
using hip_kernel_provider::testing::hipDeviceQueriesWhileArmed;
using hip_kernel_provider::testing::HipDeviceQuery;

std::atomic<std::size_t>& armedCounter(HipCall call)
{
    return hipCallsWhileArmed[static_cast<std::size_t>(call)];
}

std::atomic<std::size_t>& armedCounter(HipDeviceQuery query)
{
    return hipDeviceQueriesWhileArmed[static_cast<std::size_t>(query)];
}

constexpr const char* exportedName(HipCall call)
{
    return HIP_CALL_NAMES[static_cast<std::size_t>(call)];
}

constexpr const char* exportedName(HipDeviceQuery query)
{
    return HIP_DEVICE_QUERY_NAMES[static_cast<std::size_t>(query)];
}

/// Counts a call of @p CALL when armed, then forwards @p args to the next definition of the
/// symbol after this binary's, the runtime library's. @p notFound when no later object
/// defines it.
template <auto CALL, typename Result, typename... Args>
Result countAndForwardTo(Result notFound, Args... args)
{
    if(hipCallCountingArmed.load(std::memory_order_acquire))
    {
        armedCounter(CALL).fetch_add(1, std::memory_order_relaxed);
    }
    using Real = Result (*)(Args...);
    static const auto s_real = reinterpret_cast<Real>(dlsym(RTLD_NEXT, exportedName(CALL)));
    if(s_real == nullptr)
    {
        return notFound;
    }
    return s_real(args...);
}

/// countAndForwardTo for a HIP entry point.
template <auto CALL, typename... Args>
hipError_t countAndForward(Args... args)
{
    return countAndForwardTo<CALL, hipError_t>(hipErrorSharedObjectSymbolNotFound, args...);
}

/// countAndForwardTo for a HIPRTC entry point.
template <HipCall CALL, typename... Args>
hiprtcResult countAndForwardRtc(Args... args)
{
    return countAndForwardTo<CALL, hiprtcResult>(HIPRTC_ERROR_INTERNAL_ERROR, args...);
}

} // namespace

// The interposers. Each definition keeps the parameter names of its declaration in
// <hip/hip_runtime_api.h> or <hip/hiprtc.h>, which
// readability-inconsistent-declaration-parameter-name compares against and which do not all
// follow the parameter naming style.
// NOLINTBEGIN(readability-identifier-naming)
extern "C" hipError_t hipMalloc(void** ptr, size_t size)
{
    return countAndForward<HipCall::MALLOC>(ptr, size);
}

extern "C" hipError_t hipMallocAsync(void** dev_ptr, size_t size, hipStream_t stream)
{
    return countAndForward<HipCall::MALLOC_ASYNC>(dev_ptr, size, stream);
}

extern "C" hipError_t
    hipMallocFromPoolAsync(void** dev_ptr, size_t size, hipMemPool_t mem_pool, hipStream_t stream)
{
    return countAndForward<HipCall::MALLOC_FROM_POOL_ASYNC>(dev_ptr, size, mem_pool, stream);
}

extern "C" hipError_t hipExtMallocWithFlags(void** ptr, size_t sizeBytes, unsigned int flags)
{
    return countAndForward<HipCall::EXT_MALLOC_WITH_FLAGS>(ptr, sizeBytes, flags);
}

extern "C" hipError_t hipMallocManaged(void** dev_ptr, size_t size, unsigned int flags)
{
    return countAndForward<HipCall::MALLOC_MANAGED>(dev_ptr, size, flags);
}

extern "C" hipError_t hipMallocPitch(void** ptr, size_t* pitch, size_t width, size_t height)
{
    return countAndForward<HipCall::MALLOC_PITCH>(ptr, pitch, width, height);
}

extern "C" hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags)
{
    return countAndForward<HipCall::HOST_MALLOC>(ptr, size, flags);
}

extern "C" hipError_t hipHostAlloc(void** ptr, size_t size, unsigned int flags)
{
    return countAndForward<HipCall::HOST_ALLOC>(ptr, size, flags);
}

extern "C" hipError_t hipHostRegister(void* hostPtr, size_t sizeBytes, unsigned int flags)
{
    return countAndForward<HipCall::HOST_REGISTER>(hostPtr, sizeBytes, flags);
}

extern "C" hipError_t hipModuleLoad(hipModule_t* module, const char* fname)
{
    return countAndForward<HipCall::MODULE_LOAD>(module, fname);
}

extern "C" hipError_t hipModuleLoadData(hipModule_t* module, const void* image)
{
    return countAndForward<HipCall::MODULE_LOAD_DATA>(module, image);
}

extern "C" hipError_t hipModuleLoadDataEx(hipModule_t* module,
                                          const void* image,
                                          unsigned int numOptions,
                                          hipJitOption* options,
                                          void** optionValues)
{
    return countAndForward<HipCall::MODULE_LOAD_DATA_EX>(
        module, image, numOptions, options, optionValues);
}

extern "C" hipError_t hipModuleUnload(hipModule_t module)
{
    return countAndForward<HipCall::MODULE_UNLOAD>(module);
}

extern "C" hiprtcResult hiprtcCreateProgram(hiprtcProgram* prog,
                                            const char* src,
                                            const char* name,
                                            int numHeaders,
                                            const char* const* headers,
                                            const char* const* includeNames)
{
    return countAndForwardRtc<HipCall::HIPRTC_CREATE_PROGRAM>(
        prog, src, name, numHeaders, headers, includeNames);
}

extern "C" hiprtcResult
    hiprtcCompileProgram(hiprtcProgram prog, int numOptions, const char* const* options)
{
    return countAndForwardRtc<HipCall::HIPRTC_COMPILE_PROGRAM>(prog, numOptions, options);
}

extern "C" hiprtcResult hiprtcGetProgramLogSize(hiprtcProgram prog, size_t* logSizeRet)
{
    return countAndForwardRtc<HipCall::HIPRTC_GET_PROGRAM_LOG_SIZE>(prog, logSizeRet);
}

extern "C" hiprtcResult hiprtcGetProgramLog(hiprtcProgram prog, char* log)
{
    return countAndForwardRtc<HipCall::HIPRTC_GET_PROGRAM_LOG>(prog, log);
}

extern "C" hiprtcResult hiprtcGetCodeSize(hiprtcProgram prog, size_t* codeSizeRet)
{
    return countAndForwardRtc<HipCall::HIPRTC_GET_CODE_SIZE>(prog, codeSizeRet);
}

extern "C" hiprtcResult hiprtcGetCode(hiprtcProgram prog, char* code)
{
    return countAndForwardRtc<HipCall::HIPRTC_GET_CODE>(prog, code);
}

extern "C" hiprtcResult hiprtcDestroyProgram(hiprtcProgram* prog)
{
    return countAndForwardRtc<HipCall::HIPRTC_DESTROY_PROGRAM>(prog);
}

extern "C" hipError_t hipDeviceSynchronize()
{
    return countAndForward<HipCall::DEVICE_SYNCHRONIZE>();
}

extern "C" hipError_t hipStreamSynchronize(hipStream_t stream)
{
    return countAndForward<HipCall::STREAM_SYNCHRONIZE>(stream);
}

extern "C" hipError_t hipEventSynchronize(hipEvent_t event)
{
    return countAndForward<HipCall::EVENT_SYNCHRONIZE>(event);
}

extern "C" hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind)
{
    return countAndForward<HipCall::MEMCPY>(dst, src, sizeBytes, kind);
}

extern "C" hipError_t hipFree(void* ptr)
{
    return countAndForward<HipCall::FREE>(ptr);
}

extern "C" hipError_t hipFreeHost(void* ptr)
{
    return countAndForward<HipCall::FREE_HOST>(ptr);
}

extern "C" hipError_t hipMemset(void* dst, int value, size_t sizeBytes)
{
    return countAndForward<HipCall::MEMSET>(dst, value, sizeBytes);
}

extern "C" hipError_t hipMemsetAsync(void* dst, int value, size_t sizeBytes, hipStream_t stream)
{
    return countAndForward<HipCall::MEMSET_ASYNC>(dst, value, sizeBytes, stream);
}

extern "C" hipError_t hipMemcpyHtoD(hipDeviceptr_t dst, const void* src, size_t sizeBytes)
{
    return countAndForward<HipCall::MEMCPY_HTOD>(dst, src, sizeBytes);
}

extern "C" hipError_t hipMemcpyDtoH(void* dst, hipDeviceptr_t src, size_t sizeBytes)
{
    return countAndForward<HipCall::MEMCPY_DTOH>(dst, src, sizeBytes);
}

extern "C" hipError_t hipMemcpyDtoD(hipDeviceptr_t dst, hipDeviceptr_t src, size_t sizeBytes)
{
    return countAndForward<HipCall::MEMCPY_DTOD>(dst, src, sizeBytes);
}

extern "C" hipError_t hipGetDevice(int* deviceId)
{
    return countAndForward<HipDeviceQuery::GET_DEVICE>(deviceId);
}

extern "C" hipError_t hipGetDeviceCount(int* count)
{
    return countAndForward<HipDeviceQuery::GET_DEVICE_COUNT>(count);
}

// <hip/hip_runtime_api.h> routes hipGetDeviceProperties to hipGetDevicePropertiesR0600 (by a
// macro or an inline forwarder, depending on the HIP version), so the R0600 entry point is the
// symbol a caller compiled against it binds.
extern "C" hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* prop, int deviceId)
{
    return countAndForward<HipDeviceQuery::GET_DEVICE_PROPERTIES>(prop, deviceId);
}
// NOLINTEND(readability-identifier-naming)

namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using hip_kernel_provider::core::Container;
using hipdnn_plugin_sdk::ingestor::CompletionState;
using hipdnn_plugin_sdk::ingestor::UedRecord;
using hipdnn_test_sdk::utilities::SharedLogRecorder;

using namespace hip_kernel_provider::testing;

namespace test_graphs = hipdnn_test_sdk::utilities;
namespace packs = hip_kernel_provider::kernel_ingestor_engine::testing;

constexpr const char* POINTWISE_ENGINE = "hipkernel:Pointwise";

/// Any function of this binary, to tell its module from the HIP runtime's in dladdr().
void moduleAnchor() {}

/// The load base of the module defining @p address, or null when dladdr() finds none.
const void* moduleBaseOf(const void* address)
{
    Dl_info info{};
    if(address == nullptr || dladdr(address, &info) == 0)
    {
        return nullptr;
    }
    return info.dli_fbase;
}

/// The UED record the current lazy runtime holds for @p name, or null.
std::optional<UedRecord> findRecord(const std::string& name)
{
    const auto runtime = lazyRuntime();
    for(const auto& record : runtime->catalog().records())
    {
        if(record.name == name)
        {
            return record;
        }
    }
    return std::nullopt;
}

class TestLazyHostOnlyCompletion : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // A fresh runtime: no engine completed, no index, no decline.
        rediscoverSharedStatesForTesting();
    }

    Handle _handle;
};

// The counters this file's other cases read do count: every interposer is the definition a
// shared library's call resolves to (the binary exports it), each forwards to a runtime library
// that defines the symbol (libamdhip64, or libhiprtc for a HIPRTC entry point), and an armed
// call counts, from this thread and from another one, called directly and through the address
// a shared library would bind.
TEST_F(TestLazyHostOnlyCompletion, EveryInterposerIsExportedForwardsAndCountsWhileArmed)
{
    const auto* const binary = moduleBaseOf(reinterpret_cast<const void*>(&moduleAnchor));
    ASSERT_NE(binary, nullptr);
    const auto expectInterposed = [binary](const char* name) {
        SCOPED_TRACE(name);
        const auto* const bound = dlsym(RTLD_DEFAULT, name);
        const auto* const next = dlsym(RTLD_NEXT, name);
        EXPECT_EQ(moduleBaseOf(bound), binary)
            << "the binary does not export its interposer, so a call from a shared library "
               "bypasses the counter (core/HipCallInterposers.list)";
        EXPECT_NE(next, nullptr) << "no object after the binary defines the symbol, so the "
                                    "interposer has nothing to forward to and nothing calls it";
        EXPECT_NE(moduleBaseOf(next), binary);
    };
    for(const auto* name : HIP_CALL_NAMES)
    {
        expectInterposed(name);
    }
    for(const auto* name : HIP_DEVICE_QUERY_NAMES)
    {
        expectInterposed(name);
    }

    using Malloc = hipError_t (*)(void**, size_t);
    const auto exported = reinterpret_cast<Malloc>(dlsym(RTLD_DEFAULT, "hipMalloc"));
    ASSERT_NE(exported, nullptr);

    HipCallCounts counted{};
    HipDeviceQueryCounts queried{};
    {
        const HipCallCounting counting;
        // A zero-byte request allocates nothing, with or without a device, and freeing what it
        // answered is a no-op; only the counts are asserted, not what the runtime answered.
        void* direct = nullptr;
        static_cast<void>(hipMalloc(&direct, 0));
        void* elsewhere = nullptr;
        std::thread([exported, &elsewhere] { static_cast<void>(exported(&elsewhere, 0)); }).join();
        static_cast<void>(hipFree(direct));
        static_cast<void>(hipFree(elsewhere));
        // Creating a program compiles nothing and needs no device; destroying what it answered
        // (null on a refusal, which the runtime then refuses too) releases it.
        hiprtcProgram program = nullptr;
        static_cast<void>(
            hiprtcCreateProgram(&program, "", "interposer_probe.hip", 0, nullptr, nullptr));
        static_cast<void>(hiprtcDestroyProgram(&program));
        int devices = 0;
        static_cast<void>(hipGetDeviceCount(&devices));
        counted = HipCallCounting::counts();
        queried = HipCallCounting::deviceQueries();
    }
    HipCallCounts expected{};
    expected[static_cast<std::size_t>(HipCall::MALLOC)] = 2;
    expected[static_cast<std::size_t>(HipCall::FREE)] = 2;
    expected[static_cast<std::size_t>(HipCall::HIPRTC_CREATE_PROGRAM)] = 1;
    expected[static_cast<std::size_t>(HipCall::HIPRTC_DESTROY_PROGRAM)] = 1;
    EXPECT_EQ(counted, expected) << nonZeroCounts(counted);
    // The runtime libraries may query the device themselves, so only this call is asserted.
    EXPECT_GE(queried[static_cast<std::size_t>(HipDeviceQuery::GET_DEVICE_COUNT)], 1u)
        << nonZeroDeviceQueries(queried);

    void* unarmed = nullptr;
    static_cast<void>(hipMalloc(&unarmed, 0));
    static_cast<void>(hipFree(unarmed));
    int unarmedDevices = 0;
    static_cast<void>(hipGetDeviceCount(&unarmedDevices));
    EXPECT_EQ(HipCallCounting::counts(), counted)
        << "a call counted while the counters were not armed";
    EXPECT_EQ(HipCallCounting::deviceQueries(), queried)
        << "a device query counted while the counters were not armed";
}

// RFC 0028 § 3.3 and § 7.1: building the lazy runtime (the UED stage of a library load) and
// completing engines, on a by-id call and on a first applicability query of a Container, make
// no HIP device, managed or pinned-host allocation or release, no device memory fill or copy,
// no runtime compilation, no code-object load or unload and no synchronization. The by-id call
// comes first, because the unit root's engines carry no operation tag and the graph query
// completes every one it has not; the UED stage and both completion triggers are checked to
// have run inside the counted windows, so the case cannot pass on a window that did nothing.
// Device queries are counted and not asserted: the applicability query also reaches the
// hand-written engines, which read the handle's device to decide whether they apply.
TEST_F(TestLazyHostOnlyCompletion, CompletionMakesNoHipAllocationModuleLoadOrSynchronization)
{
    const ArchDeviceResolver resolver("gfx942:sramecc+:xnack-");
    const ScopedDeviceResolver substituted(resolver);

    const auto discovered = lazyRuntime();
    HipCallCounts uedStage{};
    HipDeviceQueryCounts uedStageQueries{};
    {
        const HipCallCounting counting;
        resetLazyRuntimeForTesting();
        uedStage = HipCallCounting::counts();
        uedStageQueries = HipCallCounting::deviceQueries();
    }
    const auto runtime = lazyRuntime();
    ASSERT_NE(runtime, discovered) << "the UED stage did not run inside the counted window";
    EXPECT_EQ(uedStage, HipCallCounts{}) << "the UED stage made these HIP calls:\n"
                                         << nonZeroCounts(uedStage) << "and these device queries:\n"
                                         << nonZeroDeviceQueries(uedStageQueries);

    const auto pointwise = findRecord(POINTWISE_ENGINE);
    ASSERT_TRUE(pointwise.has_value()) << "no UED record for '" << POINTWISE_ENGINE << "'";
    const auto& records = runtime->catalog().records();
    for(const auto& record : records)
    {
        ASSERT_EQ(runtime->catalog().completionState(record.engineId), CompletionState::NOT_STARTED)
            << "'" << record.name << "' completed before the counted window";
    }

    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto matmulGraph = test_graphs::createValidMatmulGraph();
    const auto pointwiseGraph = packs::buildPointwiseGraph();
    Container container;
    auto& manager = container.getEngineManager();

    HipCallCounts counted{};
    HipDeviceQueryCounts queried{};
    std::string byIdAnswer;
    {
        const HipCallCounting counting;
        // What the completed engine answers for a matmul graph is not asserted here; a
        // decline is reported below, so a failure of this case shows it.
        byIdAnswer = exceptionMessageOf([&] {
            hipdnnPluginConstData_t details{};
            manager.getEngineDetails(_handle, wrap(matmulGraph), pointwise->engineId, details);
        });
        static_cast<void>(manager.getApplicableEngineIds(_handle, wrap(pointwiseGraph)));
        counted = HipCallCounting::counts();
        queried = HipCallCounting::deviceQueries();
    }
    SCOPED_TRACE("getEngineDetails('" + pointwise->name + "', matmul graph) "
                 + (byIdAnswer.empty() ? std::string("answered details") : "threw: " + byIdAnswer));

    EXPECT_EQ(runtime->catalog().completionState(pointwise->engineId), CompletionState::COMPLETED);
    EXPECT_EQ(countLogsContaining(HIPDNN_SEV_INFO,
                                  "ingestor: engine '" + pointwise->name + "' completed (by-id): "),
              1u)
        << recorder.getRecordedLogsAsString();
    std::size_t completedByGraph = 0;
    for(const auto& record : records)
    {
        if(record.engineId != pointwise->engineId
           && runtime->catalog().completionState(record.engineId) == CompletionState::COMPLETED
           && countLogsContaining(HIPDNN_SEV_INFO,
                                  "ingestor: engine '" + record.name + "' completed (graph): ")
                  == 1)
        {
            ++completedByGraph;
        }
    }
    EXPECT_GT(completedByGraph, 0u) << "the applicability query completed no engine\n"
                                    << recorder.getRecordedLogsAsString();

    EXPECT_EQ(counted, HipCallCounts{}) << "completion made these HIP calls:\n"
                                        << nonZeroCounts(counted) << "and these device queries:\n"
                                        << nonZeroDeviceQueries(queried);
}

#ifdef HIPDNN_ENGINE_ASM_SDPA
// RFC 0019 § 11.2: the ASM SDPA engine binds its L1 models at its first estimate for a graph a
// builder serves, reading the UHDs under the roots the lazy runtime resolved, as the Container
// builds it. That binding runs inside a support query too, so it is host-only: no HIP call this
// file counts, and no device query, since the device the estimate is for is scripted. The roots
// query is the binding's only way to a descriptor file, so one read inside the counted window
// shows the binding ran there.
TEST_F(TestLazyHostOnlyCompletion, AsmSdpaL1ModelBindingMakesNoHipCallOrDeviceQuery)
{
    std::atomic<int> reads{0};
    asm_sdpa_engine::AsmSdpaEngine engine([&reads, roots = lazyRuntime()->catalog().roots()] {
        ++reads;
        return roots;
    });
    auto serving = std::make_unique<::testing::NiceMock<MockPlanBuilder>>();
    ON_CALL(*serving, isApplicable).WillByDefault(::testing::Return(true));
    engine.addPlanBuilder(std::move(serving));

    hipdnn_plugin_sdk::PredictionDevice device{};
    std::snprintf(device.properties.gcnArchName,
                  sizeof(device.properties.gcnArchName),
                  "%s",
                  "gfx942:sramecc+:xnack-");
    device.properties.warpSize = 64;
    device.properties.multiProcessorCount = 304;
    device.properties.totalGlobalMem = std::size_t{192} << 30;
    device.properties.memoryBusWidth = 8192;
    device.properties.memoryClockRate = 1300000;
    device.properties.sharedMemPerBlock = 65536;
    const asm_sdpa_engine::AsmSdpaEngine::DeviceQuery deviceOf
        = [&device]() -> const hipdnn_plugin_sdk::PredictionDevice& { return device; };
    const auto graph = packs::buildPointwiseGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);
    ASSERT_EQ(reads.load(), 0) << "construction read the L1 models";

    HipCallCounts counted{};
    HipDeviceQueryCounts queried{};
    hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT estimate;
    {
        const HipCallCounting counting;
        estimate = engine.getPredictionOn(
            _handle, wrap(graph), config, HIPDNN_ENGINE_PREDICTION_ENGINE, true, deviceOf);
        counted = HipCallCounting::counts();
        queried = HipCallCounting::deviceQueries();
    }
    // What the bound models estimate for a pointwise graph is not asserted here.
    SCOPED_TRACE("the estimate answered: " + estimate.reason);

    EXPECT_EQ(reads.load(), 1) << "the L1 models were not bound inside the counted window";
    EXPECT_EQ(counted, HipCallCounts{}) << "binding the L1 models made these HIP calls:\n"
                                        << nonZeroCounts(counted);
    EXPECT_EQ(queried, HipDeviceQueryCounts{})
        << "binding the L1 models queried the device instead of the scripted one:\n"
        << nonZeroDeviceQueries(queried);
}
#endif // HIPDNN_ENGINE_ASM_SDPA

} // namespace

#else // !defined(__linux__)

// Windows binds each DLL's HIP imports to amdhip64 directly, so this binary cannot interpose
// the calls the cases count.
TEST(TestLazyHostOnlyCompletion, EveryInterposerIsExportedForwardsAndCountsWhileArmed)
{
    GTEST_SKIP() << "HIP call interposition needs ELF symbol resolution (Linux only)";
}

TEST(TestLazyHostOnlyCompletion, CompletionMakesNoHipAllocationModuleLoadOrSynchronization)
{
    GTEST_SKIP() << "HIP call interposition needs ELF symbol resolution (Linux only)";
}

#ifdef HIPDNN_ENGINE_ASM_SDPA
TEST(TestLazyHostOnlyCompletion, AsmSdpaL1ModelBindingMakesNoHipCallOrDeviceQuery)
{
    GTEST_SKIP() << "HIP call interposition needs ELF symbol resolution (Linux only)";
}
#endif // HIPDNN_ENGINE_ASM_SDPA

#endif // defined(__linux__)

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
