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
/// The listener probes the device count once when the test program starts. On a host
/// without a device, hipErrorNoDevice left by the HIP runtime is accepted after each
/// test; on a host with a device it is an error like any other.
class HipErrorHandler : public testing::EmptyTestEventListener
{
public:
    /// @brief Called when the test program starts, before any test runs
    ///
    /// Decides once whether the host has a device, using the same rule as
    /// SKIP_IF_NO_DEVICES, then clears the error state the probe leaves behind so it is
    /// not attributed to the first test. gtest does not call this for --gtest_list_tests.
    void OnTestProgramStart(const testing::UnitTest& /*unitTest*/) override
    {
        int count = 0;
        _hasDevice = hipGetDeviceCount(&count) == hipSuccess && count > 0;

        (void)hipGetLastError();
        (void)hipExtGetLastError();
    }

    /// @brief Called after each test completes
    /// @param testInfo Information about the test that just completed
    void OnTestEnd(const testing::TestInfo& testInfo) override
    {
        // Each getter clears only its own thread-local value, so both are read before
        // either is judged. On a host without a device the runtime leaves hipErrorNoDevice
        // in one or both of them, and which one depends on the ROCm version: older runtimes
        // return it from hipGetLastError on every call, newer ones return it once and
        // hipExtGetLastError keeps its own copy until it is read. It is therefore accepted
        // from each getter when no device was found at program start. On a host with a
        // device it is an error like any other.
        const auto hipError = hipGetLastError();
        const auto hipExtError = hipExtGetLastError();

        EXPECT_TRUE(isAccepted(hipError))
            << " hipGetLastError returned error code " << hipError << " after test "
            << testInfo.test_suite_name() << "." << testInfo.name()
            << ". Error string: " << hipGetErrorString(hipError);

        EXPECT_TRUE(isAccepted(hipExtError))
            << " hipExtGetLastError returned error code " << hipExtError << " after test "
            << testInfo.test_suite_name() << "." << testInfo.name()
            << ". Error string: " << hipGetErrorString(hipExtError);
    }

private:
    bool isAccepted(hipError_t error) const
    {
        return error == hipSuccess || (error == hipErrorNoDevice && !_hasDevice);
    }

    // A listener whose OnTestProgramStart was never called is strict.
    bool _hasDevice{true};
};

} // namespace hipdnn_data_sdk::test_utilities
