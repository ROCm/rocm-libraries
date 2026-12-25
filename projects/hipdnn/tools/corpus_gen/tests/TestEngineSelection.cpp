// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipdnn_corpus_gen/EngineSelection.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

/// @file TestEngineSelection.cpp
/// @brief The `HIPDNN_DISABLE_ENGINES` value a run sets so its plugins evaluate only the
///        engines it asks, and how a point is put to those engines.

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

TEST(TestEngineSelection, AnEngineTheCallerListsByIdIsNotAddedByName)
{
    // As the descriptor loader reads the list: the engine name's 64-bit id in hex (any case)
    // or in decimal names the engine, so the list already disables it and nothing is added.
    const std::vector<std::string> loaded{"hipkernel:flydsl_sdpa_rdna", "ASM_SDPA_ENGINE"};
    const std::vector<std::string> asked{"hipkernel:flydsl_sdpa_rdna"};
    for(const std::string callers : {"0x416BD1881C4A0CA4",
                                     " 0x416bd1881c4a0ca4 ",
                                     "4714091817493728420",
                                     "other:engine,0x416BD1881C4A0CA4"})
    {
        EXPECT_EQ(disabledEngines(loaded, asked, callers), callers) << callers;
    }
    // Ids are matched to the engine they hash from, not to any engine: HIP_MLOPS's own id
    // leaves ASM_SDPA_ENGINE to be added, and a hex prefix is not the id.
    EXPECT_EQ(disabledEngines(loaded, asked, "0x3242D4EFFD14DC02"),
              "0x3242D4EFFD14DC02,ASM_SDPA_ENGINE");
    EXPECT_EQ(disabledEngines(loaded, asked, "0x416BD1881C4A0CA"),
              "0x416BD1881C4A0CA,ASM_SDPA_ENGINE");
}

namespace
{

/// What everyEngineServes did: how often it prepared the graph, and which engines it asked.
struct Asked
{
    int prepared = 0;
    std::vector<size_t> engines;
};

/// Puts a point to engines whose answers are @p serves, preparing it with @p prepares.
bool askEngines(const std::vector<bool>& serves, Asked& asked, bool prepares = true)
{
    return everyEngineServes(
        serves.size(),
        [&]() {
            ++asked.prepared;
            return prepares;
        },
        [&](size_t index) {
            asked.engines.push_back(index);
            return serves[index];
        });
}

} // namespace

TEST(TestEngineSelection, APointIsServedOnlyIfEveryEngineServesIt)
{
    Asked all;
    EXPECT_TRUE(askEngines({true, true, true}, all));
    EXPECT_EQ(all.prepared, 1) << "the graph is made once for every engine";
    EXPECT_EQ(all.engines, (std::vector<size_t>{0, 1, 2}));

    // A refusal past the first engine refuses the point.
    Asked last;
    EXPECT_FALSE(askEngines({true, true, false}, last));
    EXPECT_EQ(last.engines, (std::vector<size_t>{0, 1, 2}));
}

TEST(TestEngineSelection, TheFirstRefusalEndsTheQuestion)
{
    Asked asked;
    EXPECT_FALSE(askEngines({true, false, true}, asked));
    EXPECT_EQ(asked.prepared, 1);
    EXPECT_EQ(asked.engines, (std::vector<size_t>{0, 1}));
}

TEST(TestEngineSelection, AGraphThatCannotBeMadeIsPutToNoEngine)
{
    Asked asked;
    EXPECT_FALSE(askEngines({true, true}, asked, /*prepares=*/false));
    EXPECT_EQ(asked.prepared, 1);
    EXPECT_TRUE(asked.engines.empty());
}
