// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "../../../library/src/amd_detail/rocblaslt/src/include/candidate_preparation.hpp"

#include <Tensile/KernelArguments/Rocroller/RocRollerSolution.hpp>
#include <gtest/gtest.h>

// The launch catch maps RocRoller::StreamKDataParallelError through
// statusForRocRollerStreamKDataParallel. rocblaslt_status_invalid_value is the
// code RocBlasLtStatusToHIPStatus turns into HIPBLAS_STATUS_INVALID_VALUE.
// That converter is not exported from libhipblaslt, so this host binary checks
// the rocblaslt status the catch assigns.
TEST(HostUnitRocRollerStreamKRefusal, smoke_StatusIsInvalidValue)
{
    TensileLite::RocRoller::StreamKDataParallelError const refusal(
        "rocRoller Stream-K kernel probe cannot run data-parallel tiles");
    EXPECT_EQ(rocblaslt::statusForRocRollerStreamKDataParallel(refusal),
              rocblaslt_status_invalid_value);
}

TEST(HostUnitRocRollerStreamKRefusal, smoke_BatchStatusIsInvalidValue)
{
    TensileLite::RocRoller::StreamKBatchError const refusal(
        "rocRoller Stream-K kernels launch a single batch");
    EXPECT_EQ(rocblaslt::statusForRocRollerStreamKBatch(refusal), rocblaslt_status_invalid_value);
}
