// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only unit tests for the SolutionUID text that hipblaslt-bench reads from
// --solution_uid: parse_solution_uid and format_solution_uid in solution_uid.hpp.
// See README.md in this directory for the dual-target build and the HostUnit/smoke_ naming.

#include "solution_uid.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace
{
    // Expected values match tensilelite.SolutionIdGen.decode_solution_uid.
    TEST(HostUnitSolutionUidParse, smoke_ParsesCanonicalBase62)
    {
        EXPECT_EQ(hipblaslt_client::parse_solution_uid("0u1"), 1u);
        EXPECT_EQ(hipblaslt_client::parse_solution_uid("0uz"), 61u);
        EXPECT_EQ(hipblaslt_client::parse_solution_uid("0u10"), 62u);
        EXPECT_EQ(hipblaslt_client::parse_solution_uid("0u3E"), 200u);
        EXPECT_EQ(hipblaslt_client::parse_solution_uid("0uLygHa16AHYF"),
                  std::numeric_limits<uint64_t>::max());
    }

    TEST(HostUnitSolutionUidParse, smoke_ZeroSentinelAndUppercasePrefix)
    {
        EXPECT_EQ(hipblaslt_client::parse_solution_uid("0"), 0u);
        EXPECT_EQ(hipblaslt_client::parse_solution_uid("0U3E"), 200u);
    }

    TEST(HostUnitSolutionUidParse, smoke_RoundTripsThroughFormat)
    {
        for(uint64_t uid : {uint64_t{1},
                            uint64_t{61},
                            uint64_t{62},
                            uint64_t{200},
                            uint64_t{366086900597401295},
                            std::numeric_limits<uint64_t>::max()})
        {
            EXPECT_EQ(
                hipblaslt_client::parse_solution_uid(hipblaslt_client::format_solution_uid(uid)),
                uid);
        }
        EXPECT_EQ(hipblaslt_client::format_solution_uid(0), "0u0");
        EXPECT_EQ(hipblaslt_client::format_solution_uid(200), "0u3E");
    }

    TEST(HostUnitSolutionUidParse, smoke_RejectsMalformedText)
    {
        for(const char* text : {"", "3E", "0u", "1u3E", "0x3E", "0u03E", "0u3-", "0u 3", "00"})
        {
            SCOPED_TRACE(text);
            EXPECT_THROW(hipblaslt_client::parse_solution_uid(text), std::invalid_argument);
        }
    }

    // format_solution_uid writes 0u0 for a solution without a UID. Reading it
    // back as 0 would turn a pinned command into a search.
    TEST(HostUnitSolutionUidParse, smoke_RejectsTheTextOfZero)
    {
        for(const char* text : {"0u0", "0U0"})
        {
            SCOPED_TRACE(text);
            EXPECT_THROW(hipblaslt_client::parse_solution_uid(text), std::invalid_argument);
        }
    }

    TEST(HostUnitSolutionUidParse, smoke_RejectsAValueAboveUint64)
    {
        EXPECT_THROW(hipblaslt_client::parse_solution_uid("0uLygHa16AHYG"), std::out_of_range);
        EXPECT_THROW(hipblaslt_client::parse_solution_uid("0uzzzzzzzzzzzzz"), std::out_of_range);
    }

    // A --yaml or --data run takes its arguments from the file, so a solution
    // selected on the command line would be ignored; the bench refuses it.
    TEST(HostUnitSolutionUidParse, smoke_DatafileRejectsACommandLineSelector)
    {
        using hipblaslt_client::datafile_selector_conflict;
        EXPECT_NE(datafile_selector_conflict(true, "heuristic", false, true).find("--solution_uid"),
                  std::string::npos);
        EXPECT_NE(datafile_selector_conflict(true, "heuristic", true, false).find("--solution_index"),
                  std::string::npos);
        EXPECT_NE(datafile_selector_conflict(true, "uid", false, false).find("--algo_method uid"),
                  std::string::npos);
        EXPECT_NE(datafile_selector_conflict(true, "index", false, false).find("--algo_method index"),
                  std::string::npos);
        EXPECT_NE(datafile_selector_conflict(true, "uid", false, true).find("solution_uid"),
                  std::string::npos);
    }

    TEST(HostUnitSolutionUidParse, smoke_DatafileAcceptsACommandWithNoSelector)
    {
        using hipblaslt_client::datafile_selector_conflict;
        EXPECT_EQ(datafile_selector_conflict(true, "heuristic", false, false), "");
        EXPECT_EQ(datafile_selector_conflict(true, "all", false, false), "");
        EXPECT_EQ(datafile_selector_conflict(false, "uid", true, true), "");
    }
} // namespace
