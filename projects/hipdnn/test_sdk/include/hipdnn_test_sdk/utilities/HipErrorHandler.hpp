// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

namespace hipdnn_test_sdk::utilities
{

/// @brief Test event listener that ensures HIP errors are cleaned up after every test
///
/// This listener is registered with Google Test and automatically checks for HIP errors
/// after each test completes. If a test generates HIP errors but doesn't clean them up,
/// those errors will be flagged as test failures, preventing them from affecting subsequent
/// tests. This eliminates flaky test behavior caused by error propagation between tests.
///
/// hipErrorNoDevice is not treated as an error: on a host without a GPU the HIP runtime
/// reports it from device queries, and the listener accepts it from either getter.
class HipErrorHandler : public testing::EmptyTestEventListener
{
public:
    /// @brief Called after each test completes
    /// @param testInfo Information about the test that just completed
    void OnTestEnd(const testing::TestInfo& testInfo) override
    {
        // Each getter clears only its own thread-local value, so both are read before
        // either is judged. On a host with no device the runtime leaves hipErrorNoDevice
        // in one or both of them, and which one depends on the ROCm version: older runtimes
        // return it from hipGetLastError on every call, newer ones return it once and
        // hipExtGetLastError keeps its own copy until it is read. hipErrorNoDevice is
        // therefore accepted from each getter; any other error fails the test.
        const auto hipError = hipGetLastError();
        const auto hipExtError = hipExtGetLastError();

        EXPECT_TRUE(hipError == hipSuccess || hipError == hipErrorNoDevice)
            << " hipGetLastError returned error code " << hipError << " after test "
            << testInfo.test_suite_name() << "." << testInfo.name()
            << ". Error string: " << hipGetErrorString(hipError);

        EXPECT_TRUE(hipExtError == hipSuccess || hipExtError == hipErrorNoDevice)
            << " hipExtGetLastError returned error code " << hipExtError << " after test "
            << testInfo.test_suite_name() << "." << testInfo.name()
            << ". Error string: " << hipGetErrorString(hipExtError);
    }
};

} // namespace hipdnn_data_sdk::test_utilities
