// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <gtest/gtest.h>

/**
 * @file TestLazyHostOnlyCompletion.cpp
 * @brief RFC 0028 § 3.3 "Host-only contract" and § 7.1 "Host-only completion": completing an
 *        engine performs no device or pinned-host allocation or release, no device memory fill
 *        or copy, no code-object load and no synchronization, so the support-query contract
 *        (PluginDevelopment.md) and a hipGraph capture in progress on another stream stay
 *        intact.
 *
 * The binary defines the HIP entry points of those classes itself (the interposers below; the
 * counters they bump are in LazyEngineTestSupport.hpp). Each counts its calls while a test has
 * armed the counters and forwards every call to the HIP runtime's definition
 * (dlsym(RTLD_NEXT)), so the rest of the binary sees HIP unchanged. The provider is linked into
 * this binary as objects (hip_kernel_provider_private), so its calls bind to the interposers at
 * link time; a call made from inside a shared library reaches them only because the binary
 * exports them (core/HipCallInterposers.list), which
 * EveryInterposerIsExportedForwardsAndCountsWhileArmed checks.
 *
 * Linux only: on Windows each DLL binds its HIP imports to amdhip64 directly, so an executable
 * cannot interpose them, and the cases skip.
 */

#if defined(__linux__)

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <optional>
#include <string>
#include <thread>

#include <hip/hip_runtime_api.h>

#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/ingestor/LazyDescriptorCatalog.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "LazyEngineTestSupport.hpp"
#include "core/Container.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/PointwiseTestGraphs.hpp"

namespace
{

using hip_kernel_provider::testing::HIP_CALL_NAMES;
using hip_kernel_provider::testing::HipCall;
using hip_kernel_provider::testing::hipCallCountingArmed;
using hip_kernel_provider::testing::hipCallsWhileArmed;

/// Counts a call of @p CALL when armed, then forwards @p args to the next definition of the
/// symbol after this binary's, the HIP runtime's. hipErrorSharedObjectSymbolNotFound when no
/// later object defines it.
template <HipCall CALL, typename... Args>
hipError_t countAndForward(Args... args)
{
    constexpr auto INDEX = static_cast<std::size_t>(CALL);
    if(hipCallCountingArmed.load(std::memory_order_acquire))
    {
        hipCallsWhileArmed[INDEX].fetch_add(1, std::memory_order_relaxed);
    }
    using Real = hipError_t (*)(Args...);
    static const auto s_real = reinterpret_cast<Real>(dlsym(RTLD_NEXT, HIP_CALL_NAMES[INDEX]));
    if(s_real == nullptr)
    {
        return hipErrorSharedObjectSymbolNotFound;
    }
    return s_real(args...);
}

} // namespace

// The interposers. Each definition keeps the parameter names of its declaration in
// <hip/hip_runtime_api.h>, which readability-inconsistent-declaration-parameter-name compares
// against and which do not all follow the parameter naming style.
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

// The counters this file's other case reads as zero do count: every interposer is the
// definition a shared library's call resolves to (the binary exports it), each forwards to a
// HIP runtime that defines the symbol, and an armed call counts, from this thread and from
// another one, called directly and through the address a shared library would bind.
TEST_F(TestLazyHostOnlyCompletion, EveryInterposerIsExportedForwardsAndCountsWhileArmed)
{
    const auto* const binary = moduleBaseOf(reinterpret_cast<const void*>(&moduleAnchor));
    ASSERT_NE(binary, nullptr);
    for(const auto* name : HIP_CALL_NAMES)
    {
        SCOPED_TRACE(name);
        const auto* const bound = dlsym(RTLD_DEFAULT, name);
        const auto* const next = dlsym(RTLD_NEXT, name);
        EXPECT_EQ(moduleBaseOf(bound), binary)
            << "the binary does not export its interposer, so a call from a shared library "
               "bypasses the counter (core/HipCallInterposers.list)";
        EXPECT_NE(next, nullptr) << "no object after the binary defines the symbol, so the "
                                    "interposer has nothing to forward to and nothing calls it";
        EXPECT_NE(moduleBaseOf(next), binary);
    }

    using Malloc = hipError_t (*)(void**, size_t);
    const auto exported = reinterpret_cast<Malloc>(dlsym(RTLD_DEFAULT, "hipMalloc"));
    ASSERT_NE(exported, nullptr);

    HipCallCounts counted{};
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
        counted = HipCallCounting::counts();
    }
    HipCallCounts expected{};
    expected[static_cast<std::size_t>(HipCall::MALLOC)] = 2;
    expected[static_cast<std::size_t>(HipCall::FREE)] = 2;
    EXPECT_EQ(counted, expected) << nonZeroCounts(counted);

    void* unarmed = nullptr;
    static_cast<void>(hipMalloc(&unarmed, 0));
    static_cast<void>(hipFree(unarmed));
    EXPECT_EQ(HipCallCounting::counts(), counted)
        << "a call counted while the counters were not armed";
}

// RFC 0028 § 3.3 and § 7.1: completing engines, on a by-id call and on a first applicability
// query of a Container, makes no HIP device, managed or pinned-host allocation or release, no
// device memory fill or copy, no code-object load and no synchronization. The by-id call comes
// first, because the unit root's engines carry no operation tag and the graph query completes
// every one it has not; both completion triggers are checked to have fired inside the counted
// window, so the case cannot pass on a window that completed nothing.
TEST_F(TestLazyHostOnlyCompletion, CompletionMakesNoHipAllocationModuleLoadOrSynchronization)
{
    const ArchDeviceResolver resolver("gfx942:sramecc+:xnack-");
    const ScopedDeviceResolver substituted(resolver);
    const auto runtime = lazyRuntime();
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
    {
        const HipCallCounting counting;
        // What the completed engine answers for a matmul graph is not asserted here.
        static_cast<void>(exceptionMessageOf([&] {
            hipdnnPluginConstData_t details{};
            manager.getEngineDetails(_handle, wrap(matmulGraph), pointwise->engineId, details);
        }));
        static_cast<void>(manager.getApplicableEngineIds(_handle, wrap(pointwiseGraph)));
        counted = HipCallCounting::counts();
    }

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
                                        << nonZeroCounts(counted);
}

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

#endif // defined(__linux__)

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
