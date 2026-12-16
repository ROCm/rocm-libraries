// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#define HIPDNN_PLUGIN_STATIC_DEFINE

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

#include <flatbuffers/flatbuffers.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_plugin_sdk/EngineManager.hpp>
#include <hipdnn_plugin_sdk/ExecutionContextBase.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginBaseTypes.hpp>

namespace
{

struct FixtureSettings
{
};

struct FixtureHandle;

struct FixtureContext : HipdnnEnginePluginExecutionContext,
                        hipdnn_plugin_sdk::ExecutionContextBase<FixtureHandle, FixtureSettings>
{
};

using FixtureEngineManager
    = hipdnn_plugin_sdk::EngineManager<FixtureHandle, FixtureSettings, FixtureContext>;

class FixtureContainer
{
public:
    FixtureContainer()
    {
        ++constructCount;
        if(throwOnConstruct)
        {
            throw std::runtime_error("forced container acquisition failure");
        }
        ++liveCount;
    }

    ~FixtureContainer() noexcept
    {
        --liveCount;
    }

    FixtureContainer(const FixtureContainer&) = delete;
    FixtureContainer& operator=(const FixtureContainer&) = delete;
    FixtureContainer(FixtureContainer&&) = delete;
    FixtureContainer& operator=(FixtureContainer&&) = delete;

    static void reset()
    {
        liveCount = 0;
        constructCount = 0;
        throwOnConstruct = false;
    }

    static uint32_t
        copyEngineIds(int64_t* /*engineIds*/, uint32_t /*maxEngines*/, uint32_t& numEngines)
    {
        numEngines = 0;
        return 0;
    }

    FixtureEngineManager& getEngineManager()
    {
        return _engineManager;
    }

    static int liveCount;
    static int constructCount;
    static bool throwOnConstruct;

private:
    FixtureEngineManager _engineManager;
};

int FixtureContainer::liveCount = 0;
int FixtureContainer::constructCount = 0;
bool FixtureContainer::throwOnConstruct = false;

struct FixtureHandle : HipdnnEnginePluginHandle
{
    FixtureHandle()
    {
        ++constructCount;
        if(throwOnConstruct)
        {
            throw std::runtime_error("forced handle construction failure");
        }
        ++liveCount;
    }

    ~FixtureHandle() noexcept override
    {
        --liveCount;
    }

    FixtureHandle(const FixtureHandle&) = delete;
    FixtureHandle& operator=(const FixtureHandle&) = delete;
    FixtureHandle(FixtureHandle&&) = delete;
    FixtureHandle& operator=(FixtureHandle&&) = delete;

    static void reset()
    {
        liveCount = 0;
        constructCount = 0;
        throwOnConstruct = false;
    }

    void setStream(hipStream_t stream)
    {
        _stream = stream;
    }

    hipStream_t getStream() const
    {
        return _stream;
    }

    FixtureEngineManager& getEngineManager() const
    {
        return container->getEngineManager();
    }

    void storeEngineDetailsDetachedBuffer(const void* ptr,
                                          std::unique_ptr<flatbuffers::DetachedBuffer> buffer)
    {
        _engineDetailsBuffers[ptr] = std::move(buffer);
    }

    void removeEngineDetailsDetachedBuffer(const void* ptr)
    {
        _engineDetailsBuffers.erase(ptr);
    }

    std::shared_ptr<FixtureContainer> container;
    static int liveCount;
    static int constructCount;
    static bool throwOnConstruct;

private:
    hipStream_t _stream = nullptr;
    std::unordered_map<const void*, std::unique_ptr<flatbuffers::DetachedBuffer>>
        _engineDetailsBuffers;
};

int FixtureHandle::liveCount = 0;
int FixtureHandle::constructCount = 0;
bool FixtureHandle::throwOnConstruct = false;

} // namespace

#define HIPDNN_PLUGIN_NAME "test_engine_plugin_impl"
#define HIPDNN_PLUGIN_VERSION "1.0.0"
#define HIPDNN_PLUGIN_CONTAINER_TYPE FixtureContainer
#define HIPDNN_PLUGIN_HANDLE_TYPE FixtureHandle
#define HIPDNN_PLUGIN_CONTEXT_TYPE FixtureContext

#include <hipdnn_plugin_sdk/EnginePluginImpl.inl>

class TestEnginePluginImpl : public ::testing::Test
{
protected:
    void SetUp() override
    {
        FixtureContainer::reset();
        FixtureHandle::reset();
    }

    void TearDown() override
    {
        FixtureContainer::reset();
        FixtureHandle::reset();
    }
};

TEST_F(TestEnginePluginImpl, CreateDoesNotLeakHandleWhenContainerAcquisitionThrows)
{
    FixtureContainer::throwOnConstruct = true;

    HipdnnEnginePluginHandle sentinel;
    hipdnnEnginePluginHandle_t handle = &sentinel;

    EXPECT_EQ(hipdnnEnginePluginCreate(&handle), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
    EXPECT_EQ(handle, nullptr);
    EXPECT_EQ(FixtureContainer::constructCount, 1);
    EXPECT_EQ(FixtureContainer::liveCount, 0);
    EXPECT_EQ(FixtureHandle::constructCount, 0);
    EXPECT_EQ(FixtureHandle::liveCount, 0);

    const char* errorStr = nullptr;
    hipdnnPluginGetLastErrorString(&errorStr);
    ASSERT_NE(errorStr, nullptr);
    EXPECT_NE(std::string_view(errorStr).find("forced container acquisition failure"),
              std::string_view::npos);
}

TEST_F(TestEnginePluginImpl, CreateReleasesContainerWhenHandleConstructorThrows)
{
    FixtureHandle::throwOnConstruct = true;

    HipdnnEnginePluginHandle sentinel;
    hipdnnEnginePluginHandle_t handle = &sentinel;

    EXPECT_EQ(hipdnnEnginePluginCreate(&handle), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
    EXPECT_EQ(handle, nullptr);
    EXPECT_EQ(FixtureHandle::constructCount, 1);
    EXPECT_EQ(FixtureHandle::liveCount, 0);
    EXPECT_EQ(FixtureContainer::constructCount, 1);
    EXPECT_EQ(FixtureContainer::liveCount, 0);

    const char* errorStr = nullptr;
    hipdnnPluginGetLastErrorString(&errorStr);
    ASSERT_NE(errorStr, nullptr);
    EXPECT_NE(std::string_view(errorStr).find("forced handle construction failure"),
              std::string_view::npos);
}

TEST_F(TestEnginePluginImpl, CreateReturnsBadParamWhenHandlePointerIsNull)
{
    EXPECT_EQ(hipdnnEnginePluginCreate(nullptr), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(FixtureContainer::constructCount, 0);
    EXPECT_EQ(FixtureHandle::constructCount, 0);
}

TEST_F(TestEnginePluginImpl, CreateAndDestroyManageHandleAndContainerLifecycle)
{
    hipdnnEnginePluginHandle_t h1 = nullptr;
    hipdnnEnginePluginHandle_t h2 = nullptr;

    EXPECT_EQ(hipdnnEnginePluginCreate(&h1), HIPDNN_PLUGIN_STATUS_SUCCESS);
    ASSERT_NE(h1, nullptr);
    EXPECT_EQ(FixtureHandle::liveCount, 1);
    EXPECT_EQ(FixtureContainer::liveCount, 1);

    EXPECT_EQ(hipdnnEnginePluginCreate(&h2), HIPDNN_PLUGIN_STATUS_SUCCESS);
    ASSERT_NE(h2, nullptr);
    EXPECT_EQ(FixtureHandle::liveCount, 2);
    EXPECT_EQ(FixtureContainer::liveCount, 1);

    EXPECT_EQ(hipdnnEnginePluginDestroy(h1), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_EQ(FixtureHandle::liveCount, 1);
    EXPECT_EQ(FixtureContainer::liveCount, 1);

    EXPECT_EQ(hipdnnEnginePluginDestroy(h2), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_EQ(FixtureHandle::liveCount, 0);
    EXPECT_EQ(FixtureContainer::liveCount, 0);

    EXPECT_EQ(hipdnnEnginePluginDestroy(nullptr), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}
