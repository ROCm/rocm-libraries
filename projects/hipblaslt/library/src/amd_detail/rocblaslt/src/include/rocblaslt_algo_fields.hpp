// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Accessors for the fields of rocblaslt_matmul_algo. hipblasLtMatmulAlgo_t has
// the same layout, and the library converts between the two with
// reinterpret_cast. Library code reads and writes these fields only through the
// functions below, never by casting algo.data.
//
//   Bytes 0-3    int32 build index: the solution's index in this build of the
//                library. This is what the library runs.
//   Byte 4       flags: bit 0 = adaptive-SM tagged (rocblaslt_adaptive_sm_count.hpp)
//                       bit 1 = SolutionUID present (c_uidPresent)
//                       bits 2-7 reserved
//   Byte 5       adaptive-SM tag version
//   Bytes 6-7    adaptive-SM query hint
//   Bytes 8-15   uint64 SolutionUID, valid only when byte 4 bit 1 is set
//   Bytes 16-23  max_workspace_bytes
//
// rocblaslt-types.h checks the offsets with static_assert.

#include "rocblaslt-types.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rocblaslt::algo
{
    // Byte of data[] that holds the flag bits.
    constexpr size_t c_flagsByte = 4;

    // Set and tested by tagAlgo / algoTag in rocblaslt_adaptive_sm_count.hpp.
    // Named here only so the bit assignments are listed in one place.
    constexpr uint8_t c_adaptiveSmTagged = 1u << 0;

    // Bytes 8-15 hold a valid SolutionUID.
    constexpr uint8_t c_uidPresent = 1u << 1;

    static_assert((c_adaptiveSmTagged & c_uidPresent) == 0, "flag bits overlap");

    namespace detail
    {
        // Bytes 0-3 of either struct's data array.
        inline int32_t readBuildIndex(const uint8_t* data)
        {
            int32_t index;
            std::memcpy(&index, data, sizeof(index));
            return index;
        }
    } // namespace detail

    /**
     * The solution's index in this build of the library, from bytes 0-3.
     * The sign does not tell if the index is valid: a rocRoller index sets
     * bit 31, so a valid rocRoller index is negative.
     */
    inline int32_t buildIndex(const rocblaslt_matmul_algo& algo)
    {
        return detail::readBuildIndex(algo.data);
    }

    /**
     * The same bytes, read from the public struct through its own data array,
     * so a caller that holds a hipblasLtMatmulAlgo_t does not cast it to
     * rocblaslt_matmul_algo.
     */
    inline int32_t buildIndex(const hipblasLtMatmulAlgo_t& algo)
    {
        return detail::readBuildIndex(algo.data);
    }

    /**
     * Write bytes 0-3 only. Most callers want setSolution, which also keeps the
     * UID in step with the index.
     */
    inline void setBuildIndex(rocblaslt_matmul_algo& algo, int32_t index)
    {
        std::memcpy(algo.data, &index, sizeof(index));
    }

    /**
     * The SolutionUID stored in the algo, or 0 when the UID-present bit is
     * clear. The bit, not a non-zero value, decides validity: an algo built by
     * writing only bytes 0-3 can have anything in bytes 8-15. The bit is only
     * trustworthy in an algo that came from the library or was zero-initialized.
     */
    inline uint64_t uid(const rocblaslt_matmul_algo& algo)
    {
        return (algo.data[c_flagsByte] & c_uidPresent) ? algo.uid : 0;
    }

    /**
     * Store a SolutionUID and set the UID-present bit. 0 means "no UID": it
     * clears the bit and zeroes bytes 8-15. Leaves the other flag bits alone.
     */
    inline void setUid(rocblaslt_matmul_algo& algo, uint64_t value)
    {
        algo.uid = value;
        if(value != 0)
            algo.data[c_flagsByte] |= c_uidPresent;
        else
            algo.data[c_flagsByte] &= uint8_t(~c_uidPresent);
    }

    /**
     * Point an algo at a solution: write the build index and the UID together,
     * so an algo never carries the UID of a solution other than the one it
     * runs. With uid == 0, the default, the algo records no UID.
     */
    inline void setSolution(rocblaslt_matmul_algo& algo, int32_t index, uint64_t solutionUid = 0)
    {
        setBuildIndex(algo, index);
        setUid(algo, solutionUid);
    }

    /**
     * The workspace limit, in bytes, that the algo was selected under, from
     * bytes 16-23.
     */
    inline size_t maxWorkspaceBytes(const rocblaslt_matmul_algo& algo)
    {
        return algo.max_workspace_bytes;
    }

    /**
     * Write bytes 16-23 only.
     */
    inline void setMaxWorkspaceBytes(rocblaslt_matmul_algo& algo, size_t bytes)
    {
        algo.max_workspace_bytes = bytes;
    }
} // namespace rocblaslt::algo
