// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only unit test for the epilogue predicates that solution selection uses. An epilogue
// is_act_enabled misses selects a solution without activation support, which solve() rejects.
// See README.md in this directory for the HostUnit/smoke_ naming.

// The library's utility.hpp shares its name with the clients' one, so it is included by path.
#include "../../../library/src/amd_detail/rocblaslt/src/include/utility.hpp"

#include <gtest/gtest.h>

TEST(HostUnitEpilogueActivation, smoke_SigmoidSelectsASolutionWithActivation)
{
    EXPECT_TRUE(is_act_enabled(ROCBLASLT_EPILOGUE_SIGMOID));
}
