// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// The library's text form of a SolutionUID, and how a logged hipblaslt-bench
// command names the solution it ran. Nothing here touches a device, the
// solution library or the logger, so the host-only tuning-store tests build it.

#include <Tensile/LocalKernelIndex.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <string>

namespace rocblaslt
{
    // Frozen: tensilelite.SolutionIdGen and hipblaslt-bench use the same digits,
    // so a UID one of them writes is read by the others.
    inline constexpr char kSolutionUidAlphabet[]
        = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

    /** "0u" and unpadded base62 digits. Zero, which no solution has, is "0u0". */
    inline std::string formatSolutionUid(uint64_t uid)
    {
        if(uid == 0)
            return "0u0";

        std::string digits;
        while(uid != 0)
        {
            digits.push_back(kSolutionUidAlphabet[uid % 62]);
            uid /= 62;
        }
        std::reverse(digits.begin(), digits.end());
        return "0u" + digits;
    }

    /**
     * The UID a 0u or 0U text names, with "0" also read as zero.
     *
     * Empty when the text is not a UID: a missing prefix, a digit outside
     * base62, a leading zero digit, or a value past uint64.
     */
    inline std::optional<uint64_t> parseSolutionUid(const std::string& text)
    {
        if(text == "0")
            return uint64_t{0};
        if(text.size() < 3 || text[0] != '0' || (text[1] != 'u' && text[1] != 'U'))
            return std::nullopt;
        if(text.size() > 3 && text[2] == '0')
            return std::nullopt;

        constexpr auto digitsEnd = std::end(kSolutionUidAlphabet) - 1;
        uint64_t       value     = 0;
        for(size_t i = 2; i < text.size(); i++)
        {
            const auto found = std::find(std::begin(kSolutionUidAlphabet), digitsEnd, text[i]);
            if(found == digitsEnd)
                return std::nullopt;

            const uint64_t digit = static_cast<uint64_t>(found - std::begin(kSolutionUidAlphabet));
            if(value > (std::numeric_limits<uint64_t>::max() - digit) / 62)
                return std::nullopt;
            value = value * 62 + digit;
        }
        return value;
    }

    /** Whether an index names a solution of the shipped library, not a JIT or local kernel. */
    inline bool isShippedSolutionIndex(int index)
    {
        return index >= 0 && index < TensileLite::JitKernelIndexBase;
    }

    /**
     * The UID a tuning row records for the solution at `index`, or 0.
     *
     * A JIT or local kernel can carry the UID of the shipped solution it was
     * built from, and replaying that UID would run the shipped one. A shipped
     * UID is recorded even when this build cannot look it up: replay falls
     * back to the index for a UID the running library does not know.
     */
    inline uint64_t recordedSolutionUid(int index, uint64_t uid)
    {
        return isShippedSolutionIndex(index) ? uid : 0;
    }

    /**
     * The UID a replay may select the solution at `index` by, or 0.
     *
     * Zero unless the solution is a shipped one with a UID, the solution at
     * `index` stores that UID (`indexUid`), and the running library's UID map
     * sends it back to the same index. A JIT or local kernel can carry a
     * shipped UID, and a build without a UID map cannot look any UID up, so for
     * those a replay by UID would run another solution or none. A map left from
     * another build can send a UID to an index whose solution stores another;
     * getSolutionByUid rejects that entry, so a replay by that UID would fail.
     */
    inline uint64_t replayableSolutionUid(int                            index,
                                          uint64_t                       uid,
                                          uint64_t                       indexUid,
                                          const std::map<uint64_t, int>& uidToIndex)
    {
        if(uid == 0 || uid != indexUid || !isShippedSolutionIndex(index))
            return 0;
        const auto found = uidToIndex.find(uid);
        return found != uidToIndex.end() && found->second == index ? uid : 0;
    }

    /**
     * The solution_uid of a profile line, or none for UID 0, so that the line
     * leaves the field out: hipblaslt-bench --yaml rejects 0u0.
     */
    inline std::optional<std::string> profileSolutionUid(uint64_t uid)
    {
        if(uid == 0)
            return std::nullopt;
        return formatSolutionUid(uid);
    }

    /**
     * The algo_method of an extended profile line, 3 when the line has a
     * solution_uid and none otherwise. hipblaslt_gentest.py rejects a nonzero
     * solution_uid without algo_method 3, which alone reads it; a line without
     * a UID keeps the default method, as before UIDs were logged.
     */
    inline std::optional<int> extendedProfileAlgoMethod(uint64_t uid)
    {
        if(uid == 0)
            return std::nullopt;
        return 3;
    }

    /** How a hipblaslt-bench command, and the profile line beside it, name a solution. */
    struct BenchSolutionSelector
    {
        const char*                algoMethod; // --algo_method
        int                        profileAlgoMethod; // hipblaslt-bench's number for algoMethod
        const char*                option; // --solution_uid or --solution_index
        std::string                value; // the option's value
        std::optional<std::string> uidText; // the UID, none when there is none
    };

    /**
     * Select by UID when the solution has one, otherwise by index.
     *
     * hipblaslt-bench rejects --solution_uid 0u0, and 0 tries every solution,
     * so a solution without a UID is always named by its index.
     */
    inline BenchSolutionSelector benchSolutionSelector(int solutionIndex, uint64_t solutionUid)
    {
        if(solutionUid != 0)
            return {"uid",
                    3,
                    "--solution_uid",
                    formatSolutionUid(solutionUid),
                    formatSolutionUid(solutionUid)};
        return {"index", 2, "--solution_index", std::to_string(solutionIndex), std::nullopt};
    }
} // namespace rocblaslt
