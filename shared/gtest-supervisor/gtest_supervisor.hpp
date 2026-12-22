// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

namespace rocm::gtest_supervisor {
// Call before any other argument handling.
void initialize_child(int& argc, char** argv);

// Call after dispatching helper roles, before initializing HIP or Google Test.
// The supervisor parent exits here. Test processes return to their caller.
// The caller supplies the timeout override variable name and the default per-phase limit
// in seconds. ROCM_TEST_TIMEOUT_MULTIPLIER scales the default.
// Set the limit to 0 for one process under gdb, rr, or Valgrind.
// --hang_retries=N resumes remaining tests and retries hung tests without recorded failures, up to
// N times (default 0).
void supervise(int& argc, char** argv, const char* timeout_env, unsigned default_seconds);

// Append before project listeners so their work is inside the test deadline.
void add_listener();
}  // namespace rocm::gtest_supervisor
