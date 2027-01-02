// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Handle creation with the frontend's own RAII type, plus a frontend Error -> gtest bridge.

#include <hipdnn_frontend.hpp>

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace harness
{

// Throws std::runtime_error when handle creation fails (typically: no device, or no backend).
inline hipdnn_frontend::HipdnnHandlePtr makeHandle(hipStream_t stream = nullptr)
{
    auto [handle, err] = hipdnn_frontend::createHipdnnHandle(stream);
    if(err.is_bad())
    {
        throw std::runtime_error("createHipdnnHandle failed: " + err.get_message());
    }
    return std::move(handle);
}

// ASSERT_TRUE(harness::good(graph.validate())) prints the frontend message on failure.
inline ::testing::AssertionResult good(const hipdnn_frontend::Error& err)
{
    return err.is_good() ? ::testing::AssertionSuccess()
                         : ::testing::AssertionFailure() << err.get_message();
}

} // namespace harness
