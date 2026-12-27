// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstddef>
#include <deque>
#include <memory>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "core/Container.hpp"
#include "core/Handle.hpp"

TEST(TestHandle, ConstructsAndDestructsSuccessfully)
{
    const Handle handle;
}

TEST(TestHandle, SetAndGetStream)
{
    Handle handle;

    EXPECT_EQ(handle.getStream(), nullptr);

    // Use nullptr as a stand-in for a real stream (no GPU required)
    hipStream_t stream = nullptr;
    handle.setStream(stream);

    EXPECT_EQ(handle.getStream(), stream);
}

TEST(TestHandle, GetEngineManagerWithContainer)
{
    Handle handle;
    handle.container = std::make_shared<hip_kernel_provider::core::Container>();

    const auto& engineManager = handle.getEngineManager();
    (void)engineManager;
}

TEST(TestHandle, StoreAndRemoveEngineDetailsBuffer)
{
    Handle handle;

    auto buffer = std::make_unique<flatbuffers::DetachedBuffer>();
    const void* ptr = buffer->data();

    handle.storeEngineDetailsDetachedBuffer(ptr, std::move(buffer));
    handle.removeEngineDetailsDetachedBuffer(ptr);
}

TEST(TestHandle, RemoveNonExistentBufferDoesNotThrow)
{
    Handle handle;

    const void* ptr = reinterpret_cast<const void*>(0x1234);
    EXPECT_NO_THROW(handle.removeEngineDetailsDetachedBuffer(ptr));
}

// Engine-details buffers are stored and removed from every thread that queries engine details
// through one handle. Fails (the map is corrupted and the test crashes under this load) if that
// access is not synchronized.
TEST(TestHandle, ConcurrentStoreAndRemoveOfDistinctBuffers)
{
    constexpr int NUM_THREADS = 8;
    constexpr int NUM_PAIRS = 2000;
    // Removal trails the store by a window so the map holds entries (and rehashes) while the
    // other threads insert and erase.
    constexpr size_t WINDOW = 16;

    Handle handle;

    std::vector<std::thread> threads;
    threads.reserve(NUM_THREADS);
    for(int t = 0; t < NUM_THREADS; ++t)
    {
        threads.emplace_back([&handle]() {
            // Keyed by the buffer's own address, as the engine does.
            std::deque<const void*> pending;
            for(int i = 0; i < NUM_PAIRS; ++i)
            {
                flatbuffers::FlatBufferBuilder builder;
                builder.Finish(builder.CreateString("test"));
                auto buffer = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
                const void* key = buffer->data();
                handle.storeEngineDetailsDetachedBuffer(key, std::move(buffer));
                pending.push_back(key);

                if(pending.size() > WINDOW)
                {
                    handle.removeEngineDetailsDetachedBuffer(pending.front());
                    pending.pop_front();
                }
            }
            for(const void* key : pending)
            {
                handle.removeEngineDetailsDetachedBuffer(key);
            }
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }

    // After the concurrent load the map still round-trips a buffer, and removing the same key a
    // second time is a no-op.
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(builder.CreateString("after"));
    auto buffer = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
    const void* key = buffer->data();
    EXPECT_NO_THROW(handle.storeEngineDetailsDetachedBuffer(key, std::move(buffer)));
    EXPECT_NO_THROW(handle.removeEngineDetailsDetachedBuffer(key));
    EXPECT_NO_THROW(handle.removeEngineDetailsDetachedBuffer(key));
}
