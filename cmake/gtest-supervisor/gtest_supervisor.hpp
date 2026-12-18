// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

namespace rocm::gtest_supervisor {
// Call before any other argument handling.
void initialize_child(int& argc, char** argv);

// Call after dispatching helper roles, before initializing HIP or Google Test.
// The supervisor parent exits here. Test processes return to their caller.
void supervise(int& argc, char** argv, const char* timeout_env, unsigned default_seconds);

// Append before project listeners so their work is inside the test deadline.
void add_listener();
}  // namespace rocm::gtest_supervisor
