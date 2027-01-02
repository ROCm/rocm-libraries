// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <chrono>
#include <exception>
#include <future>
#include <memory>
#include <thread>
#include <utility>

namespace hipdnn_backend::test_utilities
{

/// Runs a query on its own thread and reports whether it returned within the limit. An exception
/// from the query is rethrown here, so it fails the test instead of ending the test binary; MSVC's
/// std::mutex throws on a second lock by the same thread where other libraries block. On timeout
/// the thread stays blocked; it is detached with the state it shares, so the suite goes on.
template <class Query>
bool finishesWithin(std::chrono::seconds limit, Query query)
{
    const auto done = std::make_shared<std::promise<void>>();
    auto finished = done->get_future();
    std::thread worker([done, query = std::move(query)]() mutable {
        try
        {
            query();
            done->set_value();
        }
        catch(...)
        {
            done->set_exception(std::current_exception());
        }
    });
    if(finished.wait_for(limit) != std::future_status::ready)
    {
        worker.detach();
        return false;
    }
    worker.join();
    finished.get();
    return true;
}

} // namespace hipdnn_backend::test_utilities
