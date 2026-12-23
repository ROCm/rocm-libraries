// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only unit tests for solution_uid_text.hpp: the SolutionUID text the
// library writes in tuning files and logs, and how a logged hipblaslt-bench
// command names the solution it ran. See README.md in this directory for the
// dual-target build and the HostUnit/smoke_ naming.

#include <sstream>

#include "../../../library/src/amd_detail/rocblaslt/src/include/solution_uid_text.hpp"
#include "../../../library/src/amd_detail/rocblaslt/src/include/tuple_helper.hpp"

#include <gtest/gtest.h>

#include <Tensile/LocalKernelIndex.hpp>

#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <tuple>

namespace
{
    // Expected strings match tensilelite.SolutionIdGen.encode_solution_uid and
    // hipblaslt-bench's format_solution_uid.
    TEST(HostUnitSolutionUidText, smoke_FormatsCanonicalBase62)
    {
        EXPECT_EQ(rocblaslt::formatSolutionUid(0), "0u0");
        EXPECT_EQ(rocblaslt::formatSolutionUid(1), "0u1");
        EXPECT_EQ(rocblaslt::formatSolutionUid(61), "0uz");
        EXPECT_EQ(rocblaslt::formatSolutionUid(62), "0u10");
        EXPECT_EQ(rocblaslt::formatSolutionUid(200), "0u3E");
        EXPECT_EQ(rocblaslt::formatSolutionUid(std::numeric_limits<uint64_t>::max()),
                  "0uLygHa16AHYF");
    }

    TEST(HostUnitSolutionUidText, smoke_ParseRoundTripsFormat)
    {
        for(uint64_t uid : {uint64_t{0},
                            uint64_t{1},
                            uint64_t{61},
                            uint64_t{62},
                            uint64_t{200},
                            uint64_t{366086900597401295},
                            std::numeric_limits<uint64_t>::max()})
        {
            SCOPED_TRACE(uid);
            EXPECT_EQ(rocblaslt::parseSolutionUid(rocblaslt::formatSolutionUid(uid)), uid);
        }
    }

    TEST(HostUnitSolutionUidText, smoke_ParsesZeroAndAnUppercasePrefix)
    {
        EXPECT_EQ(rocblaslt::parseSolutionUid("0"), uint64_t{0});
        EXPECT_EQ(rocblaslt::parseSolutionUid("0u0"), uint64_t{0});
        EXPECT_EQ(rocblaslt::parseSolutionUid("0U3E"), uint64_t{200});
    }

    TEST(HostUnitSolutionUidText, smoke_RejectsMalformedText)
    {
        for(const char* text :
            {"", "3E", "0u", "1u3E", "0x3E", "0u03E", "0u00", "0u3-", "0u 3", "00", " 0u3E"})
        {
            SCOPED_TRACE(text);
            EXPECT_FALSE(rocblaslt::parseSolutionUid(text).has_value());
        }
    }

    TEST(HostUnitSolutionUidText, smoke_RejectsAValueAboveUint64)
    {
        EXPECT_FALSE(rocblaslt::parseSolutionUid("0uLygHa16AHYG").has_value());
        EXPECT_FALSE(rocblaslt::parseSolutionUid("0uzzzzzzzzzzzzz").has_value());
    }

    TEST(HostUnitSolutionUidText, smoke_ShippedIndexIsBelowTheJitRange)
    {
        EXPECT_TRUE(rocblaslt::isShippedSolutionIndex(0));
        EXPECT_TRUE(rocblaslt::isShippedSolutionIndex(TensileLite::JitKernelIndexBase - 1));
        EXPECT_FALSE(rocblaslt::isShippedSolutionIndex(-1));
        EXPECT_FALSE(rocblaslt::isShippedSolutionIndex(TensileLite::JitKernelIndexBase));
        EXPECT_FALSE(rocblaslt::isShippedSolutionIndex(TensileLite::LocalKernelIndexBase));
    }

    // A JIT or local kernel can carry the UID of the shipped solution it came
    // from; a tuning row must not record it.
    TEST(HostUnitSolutionUidText, smoke_RecordedUidIsZeroOutsideTheShippedLibrary)
    {
        EXPECT_EQ(rocblaslt::recordedSolutionUid(7, 200), uint64_t{200});
        EXPECT_EQ(rocblaslt::recordedSolutionUid(7, 0), uint64_t{0});
        EXPECT_EQ(rocblaslt::recordedSolutionUid(-1, 200), uint64_t{0});
        EXPECT_EQ(rocblaslt::recordedSolutionUid(TensileLite::JitKernelIndexBase, 200),
                  uint64_t{0});
        EXPECT_EQ(rocblaslt::recordedSolutionUid(TensileLite::LocalKernelIndexBase, 200),
                  uint64_t{0});
    }

    // Replayable only when the map sends the UID back to the same index.
    TEST(HostUnitSolutionUidText, smoke_ReplayableUidMustMapBackToItsIndex)
    {
        const std::map<uint64_t, int> uidToIndex{{200, 7}, {300, 8}};

        EXPECT_EQ(rocblaslt::replayableSolutionUid(7, 200, 200, uidToIndex), uint64_t{200});
        EXPECT_EQ(rocblaslt::replayableSolutionUid(8, 200, 200, uidToIndex), uint64_t{0})
            << "the map sends this UID to another index";
        EXPECT_EQ(rocblaslt::replayableSolutionUid(7, 400, 400, uidToIndex), uint64_t{0})
            << "the map does not have this UID";
        EXPECT_EQ(rocblaslt::replayableSolutionUid(7, 0, 0, uidToIndex), uint64_t{0});
        EXPECT_EQ(rocblaslt::replayableSolutionUid(7, 200, 200, {}), uint64_t{0})
            << "a library without a UID map cannot replay a UID";

        const std::map<uint64_t, int> jitToIndex{{200, TensileLite::JitKernelIndexBase}};
        EXPECT_EQ(
            rocblaslt::replayableSolutionUid(TensileLite::JitKernelIndexBase, 200, 200, jitToIndex),
            uint64_t{0});
        EXPECT_EQ(rocblaslt::replayableSolutionUid(-1, 200, 200, {{200, -1}}), uint64_t{0});
    }

    // A map from another build can send a UID back to the index that ran while
    // the solution there stores another UID. getSolutionByUid rejects that
    // entry, so the log names the index.
    TEST(HostUnitSolutionUidText, smoke_ReplayableUidMustBeTheOneTheSolutionStores)
    {
        const std::map<uint64_t, int> staleMap{{200, 7}};

        EXPECT_EQ(rocblaslt::replayableSolutionUid(7, 200, 300, staleMap), uint64_t{0})
            << "the solution at index 7 stores 300, so a replay by 200 would be rejected";
        EXPECT_EQ(rocblaslt::replayableSolutionUid(7, 200, 0, staleMap), uint64_t{0})
            << "the solution at index 7 stores no UID";
    }

    TEST(HostUnitSolutionUidText, smoke_BenchSelectorUsesTheUid)
    {
        const auto selector = rocblaslt::benchSolutionSelector(42, 200);
        EXPECT_STREQ(selector.algoMethod, "uid");
        EXPECT_EQ(selector.profileAlgoMethod, 3);
        EXPECT_STREQ(selector.option, "--solution_uid");
        EXPECT_EQ(selector.value, "0u3E");
        EXPECT_EQ(selector.uidText, std::optional<std::string>("0u3E"));
    }

    // --solution_uid 0u0 would make hipblaslt-bench try every solution.
    TEST(HostUnitSolutionUidText, smoke_BenchSelectorFallsBackToTheIndex)
    {
        for(int index : {0, 42, TensileLite::JitKernelIndexBase, TensileLite::LocalKernelIndexBase})
        {
            SCOPED_TRACE(index);
            const auto selector = rocblaslt::benchSolutionSelector(index, 0);
            EXPECT_STREQ(selector.algoMethod, "index");
            EXPECT_EQ(selector.profileAlgoMethod, 2);
            EXPECT_STREQ(selector.option, "--solution_index");
            EXPECT_EQ(selector.value, std::to_string(index));
            EXPECT_FALSE(selector.uidText.has_value());
        }
    }

    // hipblaslt-bench --yaml rejects solution_uid: 0u0, so a profile line
    // leaves the field out for a solution without a UID.
    TEST(HostUnitSolutionUidText, smoke_ProfileLineLeavesOutAMissingUid)
    {
        const auto line = [](uint64_t uid) {
            std::ostringstream os;
            tuple_helper::print_tuple_pairs(os,
                                            std::make_tuple("solution_index",
                                                            42,
                                                            "solution_uid",
                                                            rocblaslt::profileSolutionUid(uid),
                                                            "flush",
                                                            "false"));
            return os.str();
        };
        EXPECT_EQ(line(200), "{ solution_index: 42, solution_uid: 0u3E, flush: false }\n");
        EXPECT_EQ(line(0), "{ solution_index: 42, flush: false }\n");
    }

    // hipblaslt_gentest.py rejects a nonzero solution_uid without algo_method 3,
    // so an extended profile line with a UID names the method; one without keeps
    // the default.
    TEST(HostUnitSolutionUidText, smoke_ExtendedProfileLineSelectsByTheUidItHas)
    {
        const auto line = [](uint64_t uid) {
            std::ostringstream os;
            tuple_helper::print_tuple_pairs(
                os,
                std::make_tuple("algo_method",
                                rocblaslt::extendedProfileAlgoMethod(uid),
                                "solution_index",
                                42,
                                "solution_uid",
                                rocblaslt::profileSolutionUid(uid)));
            return os.str();
        };
        EXPECT_EQ(line(200), "{ algo_method: 3, solution_index: 42, solution_uid: 0u3E }\n");
        EXPECT_EQ(line(0), "{ solution_index: 42 }\n");
    }
} // namespace
