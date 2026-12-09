// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

// The client's text form of a SolutionUID: "0u" followed by unpadded base62 digits,
// for example "0u3E" for 200. The alphabet is frozen and matches
// tensilelite.SolutionIdGen, so a UID printed by one tool is read by the others.
namespace hipblaslt_client
{
    static constexpr char solution_uid_base62_alphabet[]
        = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

    /**
     * Format a SolutionUID in canonical, unpadded 0u base62 form.
     *
     * @param solutionUid Unsigned 64-bit SolutionUID.
     * @return Canonical textual representation; zero is "0u0".
     * @throws Nothing.
     */
    inline std::string format_solution_uid(uint64_t solutionUid)
    {
        if(solutionUid == 0)
            return "0u0";

        std::string payload;
        while(solutionUid != 0)
        {
            payload.push_back(solution_uid_base62_alphabet[solutionUid % 62]);
            solutionUid /= 62;
        }
        std::reverse(payload.begin(), payload.end());
        return "0u" + payload;
    }

    /**
     * Parse a canonical 0u/0U base62 SolutionUID, or the text "0" for zero.
     *
     * Zero asks for a search, so only the bare "0" means it. "0u0" is what
     * format_solution_uid writes for a solution without a UID, and a command
     * built from it must not run some other solution.
     *
     * @param encodedUid Text supplied at a representation boundary.
     * @return Decoded unsigned 64-bit SolutionUID.
     * @throws std::invalid_argument If the text is malformed, non-canonical, or "0u0".
     * @throws std::out_of_range If the decoded value exceeds uint64.
     */
    inline uint64_t parse_solution_uid(const std::string& encodedUid)
    {
        if(encodedUid == "0")
            return 0;
        if(encodedUid.size() < 3
           || (encodedUid.compare(0, 2, "0u") != 0 && encodedUid.compare(0, 2, "0U") != 0))
            throw std::invalid_argument("SolutionUID must be 0 or start with 0u/0U");

        const std::string payload = encodedUid.substr(2);
        if(payload == "0")
            throw std::invalid_argument(
                "0u0 names no solution; use 0 to search the solutions that have a UID");
        if(payload.size() > 1 && payload.front() == '0')
            throw std::invalid_argument("SolutionUID base62 payload must not have leading zeros");

        uint64_t value = 0;
        for(char character : payload)
        {
            const char* digitPosition = std::find(std::begin(solution_uid_base62_alphabet),
                                                  std::end(solution_uid_base62_alphabet) - 1,
                                                  character);
            if(digitPosition == std::end(solution_uid_base62_alphabet) - 1)
                throw std::invalid_argument("SolutionUID contains a non-base62 character");

            const uint64_t digit = digitPosition - std::begin(solution_uid_base62_alphabet);
            if(value > (std::numeric_limits<uint64_t>::max() - digit) / 62)
                throw std::out_of_range("SolutionUID is out of range for uint64");
            value = value * 62 + digit;
        }
        return value;
    }

    /**
     * Why a hipblaslt-bench command that runs a --yaml or --data file cannot
     * also select a solution on the command line. The file runner takes every
     * argument from the file, so a --solution_uid, --solution_index or
     * --algo_method uid|index given with it would be ignored and the file's
     * choice would run instead.
     *
     * @param datafile Whether the command runs a --yaml or --data file.
     * @param algoMethod The --algo_method text.
     * @param indexGiven Whether --solution_index was given.
     * @param uidGiven Whether --solution_uid was given.
     * @return The error to report, or "" when the command can run.
     * @throws Nothing.
     */
    inline std::string datafile_selector_conflict(bool               datafile,
                                                  const std::string& algoMethod,
                                                  bool               indexGiven,
                                                  bool               uidGiven)
    {
        if(!datafile)
            return "";
        std::string option;
        if(uidGiven)
            option = "--solution_uid";
        else if(indexGiven)
            option = "--solution_index";
        else if(algoMethod == "uid" || algoMethod == "index")
            option = "--algo_method " + algoMethod;
        else
            return "";
        return option
               + " cannot be used with --yaml or --data, which take every argument from the "
                 "file. Select the solution in the file: algo_method: 3 with solution_uid, or "
                 "algo_method: 2 with solution_index.";
    }
}
