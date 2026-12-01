// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <hipdnn_test_sdk/utilities/HipErrorHandler.hpp>

// A failed device query on a host with no device leaves hipErrorNoDevice in the HIP
// runtime's error state, which is the state a GPU-less machine produces. The listener
// under test is invoked from inside the test body so that its EXPECTs are attributed to
// this test: the test passes only when the listener accepts that state, and the listener
// registered by main.cpp then sees clean state when this test ends.
// SKIP_IF_NO_DEVICES is not used because it skips in exactly the case this test needs.
TEST(TestHipErrorHandler, AcceptsHipErrorNoDeviceLeftByADeviceProbe)
{
    int count = 0;
    if(hipGetDeviceCount(&count) == hipSuccess && count > 0)
    {
        GTEST_SKIP() << "Needs a host with no device; hipGetDeviceCount found " << count;
    }

    hipdnn_test_sdk::utilities::HipErrorHandler handler;
    handler.OnTestEnd(*testing::UnitTest::GetInstance()->current_test_info());
}
