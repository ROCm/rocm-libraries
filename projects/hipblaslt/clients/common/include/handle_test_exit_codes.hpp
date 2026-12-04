// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Exit codes of the processes the HandleCreateErrors cases start. None of them
// is 1, which is what the library's old exit(EXIT_FAILURE) produced, so a child
// the library ended can't pass for one that returned. Each value has one meaning.
namespace hipblaslt_handle_test_exit
{
    // Copies of hipblaslt-test started by the HandleCreateErrors cases.
    constexpr int kChildReturnedStatus = 0;
    constexpr int kChildFailed         = 2;
    constexpr int kChildDeviceVisible  = 3;
    constexpr int kChildCaptureAllowed = 4;

    // hipblaslt-test-handle-faults, which otherwise exits with gtest's 0 or 1.
    constexpr int kHelperNoDevice = 5;
} // namespace hipblaslt_handle_test_exit
