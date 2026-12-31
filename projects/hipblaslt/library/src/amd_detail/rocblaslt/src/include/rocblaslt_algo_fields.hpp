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
//   Byte 4       flags (rocblaslt_algo_flags.hpp):
//                       bit 0 = adaptive-SM tagged (c_adaptiveSmTagged)
//                       bit 1 = SolutionUID present (c_uidPresent)
//                       bits 2-7 reserved
//   Byte 5       adaptive-SM tag version
//   Bytes 6-7    adaptive-SM query hint
//   Bytes 8-15   uint64 SolutionUID, valid only when byte 4 bit 1 is set
//   Bytes 16-23  max_workspace_bytes
//
// rocblaslt-types.h checks the offsets with static_assert.

#include "rocblaslt-types.h"
#include "rocblaslt_algo_flags.hpp"

#include <Tensile/LocalKernelIndex.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rocblaslt::algo
{
    namespace detail
    {
        // Bytes 0-3 of either struct's data array.
        inline int32_t readBuildIndex(const uint8_t* data)
        {
            int32_t index;
            std::memcpy(&index, data, sizeof(index));
            return index;
        }

        // Bytes 8-15. The heuristic APIs cast the caller's public results to
        // rocblaslt types, so the UID is copied as bytes, never accessed as the
        // uint64_t member of an object that is really a hipblasLtMatmulAlgo_t.
        inline unsigned char* uidBytes(rocblaslt_matmul_algo& algo)
        {
            return reinterpret_cast<unsigned char*>(&algo) + offsetof(rocblaslt_matmul_algo, uid);
        }

        inline const unsigned char* uidBytes(const rocblaslt_matmul_algo& algo)
        {
            return reinterpret_cast<const unsigned char*>(&algo)
                   + offsetof(rocblaslt_matmul_algo, uid);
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
        if(!(algo.data[c_flagsByte] & c_uidPresent))
            return 0;
        uint64_t value;
        std::memcpy(&value, detail::uidBytes(algo), sizeof(value));
        return value;
    }

    /**
     * Store a SolutionUID and set the UID-present bit. 0 means "no UID": it
     * clears the bit and zeroes bytes 8-15. Leaves the other flag bits alone.
     */
    inline void setUid(rocblaslt_matmul_algo& algo, uint64_t value)
    {
        std::memcpy(detail::uidBytes(algo), &value, sizeof(value));
        if(value != 0)
            algo.data[c_flagsByte] |= c_uidPresent;
        else
            algo.data[c_flagsByte] &= static_cast<uint8_t>(~c_uidPresent);
    }

    /**
     * Point an algo at a solution: write the build index and the UID together,
     * so an algo never carries the UID of a solution other than the one it
     * runs. With solutionUid == 0 the algo records no UID. There is no
     * default, so each caller says whether it stores the solution's UID.
     */
    inline void setSolution(rocblaslt_matmul_algo& algo, int32_t index, uint64_t solutionUid)
    {
        setBuildIndex(algo, index);
        setUid(algo, solutionUid);
    }

    /**
     * The UID to store for the Tensile solution at `index`: `solutionUid` for
     * a solution of the shipped library or a registered local kernel, 0 for a
     * negative index or a JIT kernel. A JIT kernel's solution can carry a UID,
     * but getAlgosFromUid could not find it by that UID. A local kernel keeps
     * its payload's UID only when registration found no other solution with
     * it; otherwise registration set its `solutionUid` to 0.
     */
    constexpr uint64_t storableUid(int32_t index, uint64_t solutionUid)
    {
        const bool jit = index >= TensileLite::JitKernelIndexBase
                         && index < TensileLite::LocalKernelIndexBase;
        return (index < 0 || jit) ? 0 : solutionUid;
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
