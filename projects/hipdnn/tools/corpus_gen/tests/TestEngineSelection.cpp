// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipdnn_corpus_gen/EngineSelection.hpp>

#include <gtest/gtest.h>

#include <string>
#include <vector>

/// @file TestEngineSelection.cpp
/// @brief The `HIPDNN_DISABLE_ENGINES` value a run sets so its plugins evaluate only the
///        engines it asks.

using namespace hipdnn_corpus_gen;

namespace
{

const std::vector<std::string> LOADED{"hipkernel:flydsl_sdpa_rdna",
                                      "hipkernel:flydsl_sdpa_rdna_decode",
                                      "ASM_SDPA_ENGINE",
                                      "HIP_MLOPS"};

} // namespace

TEST(TestEngineSelection, EveryEngineButTheAskedOnesIsDisabled)
{
    EXPECT_EQ(disabledEngines(LOADED, {"hipkernel:flydsl_sdpa_rdna", "ASM_SDPA_ENGINE"}, ""),
              "hipkernel:flydsl_sdpa_rdna_decode,HIP_MLOPS");
}

TEST(TestEngineSelection, TheCallersOwnEntriesAreKeptAndNotRepeated)
{
    // The caller's entries stay first and as written, whitespace included; one it already
    // lists is not added again.
    EXPECT_EQ(disabledEngines(LOADED, {"hipkernel:flydsl_sdpa_rdna"}, " HIP_MLOPS ,other:engine"),
              " HIP_MLOPS ,other:engine,hipkernel:flydsl_sdpa_rdna_decode,ASM_SDPA_ENGINE");
}

TEST(TestEngineSelection, NothingToAddLeavesTheValueUnchangedSoNoReloadIsNeeded)
{
    const std::string callers = "hipkernel:flydsl_sdpa_rdna_decode,ASM_SDPA_ENGINE,HIP_MLOPS";
    EXPECT_EQ(disabledEngines(LOADED, {"hipkernel:flydsl_sdpa_rdna"}, callers), callers);
    EXPECT_EQ(disabledEngines({"HIP_MLOPS"}, {"HIP_MLOPS"}, ""), "");
}
