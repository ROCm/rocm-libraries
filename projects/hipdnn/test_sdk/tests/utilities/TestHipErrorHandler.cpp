// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <hipdnn_test_sdk/utilities/HipErrorHandler.hpp>

// On a host with no device a failed device query leaves hipErrorNoDevice in the HIP
// runtime's error state, which is the state a GPU-less machine produces. The listener
// under test is driven from inside the test body so that its EXPECTs are attributed to
// this test: OnTestProgramStart decides that the host has no device and clears the state
// its own probe left, the second failed query puts hipErrorNoDevice back so that
// OnTestEnd sees it, and OnTestEnd is called here because the listener main.cpp
// registers only runs after this test body. The test passes only when the listener
// accepts the state, and that listener then sees clean state when this test ends.
// SKIP_IF_NO_DEVICES is not used because it skips in exactly the case this test needs.
TEST(TestHipErrorHandler, AcceptsHipErrorNoDeviceLeftByADeviceProbe)
{
    int count = 0;
    if(hipGetDeviceCount(&count) == hipSuccess && count > 0)
    {
        GTEST_SKIP() << "Needs a host with no device; hipGetDeviceCount found " << count;
    }

    hipdnn_test_sdk::utilities::HipErrorHandler handler;
    handler.OnTestProgramStart(*testing::UnitTest::GetInstance());

    (void)hipGetDeviceCount(&count);

    handler.OnTestEnd(*testing::UnitTest::GetInstance()->current_test_info());
}
