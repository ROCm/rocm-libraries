// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only tests for the rocblaslt_matmul_algo field accessors in
// rocblaslt_algo_fields.hpp, reached by relative #include: the build index in
// bytes 0-3, the SolutionUID in bytes 8-15 and its present bit (data[4] bit 1),
// the workspace limit in bytes 16-23, and how they coexist with the adaptive-SM
// tag (data[4] bit 0).

#include "../../../library/src/amd_detail/rocblaslt/src/include/rocblaslt_adaptive_sm_count.hpp"
#include "../../../library/src/amd_detail/rocblaslt/src/include/rocblaslt_algo_fields.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

namespace
{
    using namespace rocblaslt::algo;

    constexpr uint64_t kUid      = 0x0123456789abcdefull;
    constexpr uint64_t kOtherUid = 0x0fedcba987654321ull;

    // An algo whose every byte is set, as a C caller's uninitialized storage can be.
    rocblaslt_matmul_algo garbageAlgo()
    {
        rocblaslt_matmul_algo algo;
        std::memset(&algo, 0xA5, sizeof(algo));
        return algo;
    }

    TEST(HostUnitAlgoFields, smoke_BuildIndexIsBytes0To3)
    {
        for(int32_t index : {0, 1, 482365, (1 << 30) + 7, -1, INT32_MIN, INT32_MAX})
        {
            rocblaslt_matmul_algo algo{};
            setBuildIndex(algo, index);
            EXPECT_EQ(buildIndex(algo), index);

            // Same bytes the public struct exposes, which getIndexFromAlgo and
            // external code that reads data[0..3] see.
            hipblasLtMatmulAlgo_t pub;
            std::memcpy(&pub, &algo, sizeof(pub));
            int32_t fromPublic;
            std::memcpy(&fromPublic, pub.data, sizeof(fromPublic));
            EXPECT_EQ(fromPublic, index);
        }
    }

    TEST(HostUnitAlgoFields, smoke_UidIsBytes8To15OfPublicData)
    {
        rocblaslt_matmul_algo algo{};
        setUid(algo, kUid);

        hipblasLtMatmulAlgo_t pub;
        std::memcpy(&pub, &algo, sizeof(pub));
        uint64_t fromPublic;
        std::memcpy(&fromPublic, pub.data + 8, sizeof(fromPublic));
        EXPECT_EQ(fromPublic, kUid);
        // Literal values, not the library's constants, so a change to the
        // layout fails here: the UID-present flag is byte 4, value 0x02.
        EXPECT_EQ(pub.data[4], 0x02);
    }

    TEST(HostUnitAlgoFields, smoke_BuildIndexOfPublicStruct)
    {
        for(int32_t index : {0, 482365, -1, INT32_MIN, int32_t(0x80000123u)})
        {
            hipblasLtMatmulAlgo_t pub{};
            std::memcpy(pub.data, &index, sizeof(index));
            pub.data[4] = 0xFF;
            EXPECT_EQ(buildIndex(pub), index);

            rocblaslt_matmul_algo algo;
            std::memcpy(&algo, &pub, sizeof(algo));
            EXPECT_EQ(buildIndex(algo), index);
        }
    }

    TEST(HostUnitAlgoFields, smoke_ZeroInitializedAlgoHasNoUid)
    {
        rocblaslt_matmul_algo algo{};
        EXPECT_EQ(uid(algo), 0u);
        EXPECT_EQ(algo.data[c_flagsByte] & c_uidPresent, 0);
    }

    TEST(HostUnitAlgoFields, smoke_BytesWithoutPresentBitAreIgnored)
    {
        // Bit clear, bytes 8-15 non-zero: an algo from an older build, or one a
        // caller built by writing only bytes 0-3 over uninitialized storage.
        rocblaslt_matmul_algo algo = garbageAlgo();
        algo.data[c_flagsByte] &= uint8_t(~c_uidPresent);
        EXPECT_NE(algo.uid, 0u);
        EXPECT_EQ(uid(algo), 0u);
    }

    TEST(HostUnitAlgoFields, smoke_SetUidZeroClearsBitAndBytes)
    {
        rocblaslt_matmul_algo algo{};
        setUid(algo, kUid);
        ASSERT_EQ(uid(algo), kUid);

        setUid(algo, 0);
        EXPECT_EQ(uid(algo), 0u);
        EXPECT_EQ(algo.uid, 0u);
        EXPECT_EQ(algo.data[c_flagsByte] & c_uidPresent, 0);
    }

    TEST(HostUnitAlgoFields, smoke_SetSolutionReplacesStaleUid)
    {
        // A copy of an algo re-pointed at another solution must not keep the
        // first solution's UID (adaptive-SM re-selection, the tuner's logged algo).
        rocblaslt_matmul_algo algo{};
        setSolution(algo, 10, kUid);
        ASSERT_EQ(buildIndex(algo), 10);
        ASSERT_EQ(uid(algo), kUid);

        rocblaslt_matmul_algo copy = algo;
        setSolution(copy, 20, 0);
        EXPECT_EQ(buildIndex(copy), 20);
        EXPECT_EQ(uid(copy), 0u);

        setSolution(copy, 30, kOtherUid);
        EXPECT_EQ(buildIndex(copy), 30);
        EXPECT_EQ(uid(copy), kOtherUid);
    }

    TEST(HostUnitAlgoFields, smoke_JitAndRocRollerAlgosStoreNoUid)
    {
        using TensileLite::JitKernelIndexBase;
        using TensileLite::LocalKernelIndexBase;

        // The shipped library's range keeps its UID up to the last index.
        EXPECT_EQ(storableUid(0, kUid), kUid);
        EXPECT_EQ(storableUid(JitKernelIndexBase - 1, kUid), kUid);

        // JIT and negative indices store none, whatever the solution holds.
        for(int32_t index : {JitKernelIndexBase, LocalKernelIndexBase - 1, -1})
        {
            SCOPED_TRACE(index);
            EXPECT_EQ(storableUid(index, kUid), 0u);

            rocblaslt_matmul_algo algo = garbageAlgo();
            setSolution(algo, index, storableUid(index, kUid));
            EXPECT_EQ(buildIndex(algo), index);
            EXPECT_EQ(algo.data[c_flagsByte] & c_uidPresent, 0);
            EXPECT_EQ(uid(algo), 0u);
        }

        // rocRoller writes its algos with setSolution(algo, index, 0), without a UID.
        rocblaslt_matmul_algo rocRoller = garbageAlgo();
        setSolution(rocRoller, 3, 0);
        EXPECT_EQ(rocRoller.data[c_flagsByte] & c_uidPresent, 0);
        EXPECT_EQ(uid(rocRoller), 0u);
    }

    // A local kernel's algo stores the UID its solution kept at registration,
    // which is 0 when registration found the UID in use elsewhere.
    TEST(HostUnitAlgoFields, smoke_LocalAlgosStoreTheirSolutionsUid)
    {
        using TensileLite::LocalKernelIndexBase;

        for(int32_t index : {LocalKernelIndexBase, LocalKernelIndexBase + 7, INT32_MAX})
        {
            SCOPED_TRACE(index);
            EXPECT_EQ(storableUid(index, kUid), kUid);
            EXPECT_EQ(storableUid(index, 0), 0u);

            rocblaslt_matmul_algo algo = garbageAlgo();
            setSolution(algo, index, storableUid(index, kUid));
            EXPECT_EQ(buildIndex(algo), index);
            EXPECT_EQ(algo.data[c_flagsByte] & c_uidPresent, c_uidPresent);
            EXPECT_EQ(uid(algo), kUid);
        }
    }

    TEST(HostUnitAlgoFields, smoke_SetSolutionKeepsOtherBytes)
    {
        rocblaslt_matmul_algo algo{};
        setMaxWorkspaceBytes(algo, 12345);
        algo.data[5] = 0x11;
        algo.data[6] = 0x22;
        algo.data[7] = 0x33;

        setSolution(algo, 7, kUid);
        EXPECT_EQ(maxWorkspaceBytes(algo), 12345u);
        EXPECT_EQ(algo.data[5], 0x11);
        EXPECT_EQ(algo.data[6], 0x22);
        EXPECT_EQ(algo.data[7], 0x33);
    }

    TEST(HostUnitAlgoFields, smoke_MaxWorkspaceBytesIsBytes16To23)
    {
        constexpr size_t kBytes = 0x0000000123456789ull;

        rocblaslt_matmul_algo algo{};
        setSolution(algo, 9, kUid);
        algo.data[5] = 0x11;
        algo.data[6] = 0x22;
        algo.data[7] = 0x33;
        const uint8_t flags = algo.data[c_flagsByte];

        setMaxWorkspaceBytes(algo, kBytes);
        EXPECT_EQ(maxWorkspaceBytes(algo), kBytes);

        // Same field the public struct exposes.
        hipblasLtMatmulAlgo_t pub;
        std::memcpy(&pub, &algo, sizeof(pub));
        EXPECT_EQ(pub.max_workspace_bytes, kBytes);

        // The other fields do not change.
        EXPECT_EQ(buildIndex(algo), 9);
        EXPECT_EQ(uid(algo), kUid);
        EXPECT_EQ(algo.data[c_flagsByte], flags);
        EXPECT_EQ(algo.data[5], 0x11);
        EXPECT_EQ(algo.data[6], 0x22);
        EXPECT_EQ(algo.data[7], 0x33);
    }

    TEST(HostUnitAlgoFields, smoke_StructCopyKeepsUid)
    {
        // heuristicResult_copy now assigns the whole algo. A copy of only
        // data[] (bytes 0-7) would drop the UID.
        rocblaslt_matmul_algo src{};
        setSolution(src, 42, kUid);

        rocblaslt_matmul_algo dst = garbageAlgo();
        dst                       = src;
        EXPECT_EQ(buildIndex(dst), 42);
        EXPECT_EQ(uid(dst), kUid);
    }

    TEST(HostUnitAlgoFields, smoke_UidBitAndAdaptiveTagCoexist)
    {
        using rocblaslt::adaptive_sm::algoTag;
        using rocblaslt::adaptive_sm::tagAlgo;

        // The byte 4 values are literals, not the named constants, so the test
        // fails if either flag moves to a different bit.

        // Tag first, then store a UID.
        rocblaslt_matmul_algo algo{};
        setBuildIndex(algo, 5);
        tagAlgo(algo.data, 96);
        EXPECT_EQ(algo.data[4], 0x01);
        setUid(algo, kUid);
        EXPECT_EQ(algo.data[4], 0x03);
        uint32_t hint = 0;
        EXPECT_TRUE(algoTag(algo.data, &hint));
        EXPECT_EQ(hint, 96u);
        EXPECT_EQ(uid(algo), kUid);
        EXPECT_EQ(buildIndex(algo), 5);

        // Clearing the UID leaves the tag.
        setUid(algo, 0);
        EXPECT_EQ(algo.data[4], 0x01);
        EXPECT_TRUE(algoTag(algo.data, &hint));
        EXPECT_EQ(hint, 96u);

        // Store a UID first, then tag.
        rocblaslt_matmul_algo other{};
        setSolution(other, 6, kOtherUid);
        EXPECT_EQ(other.data[4], 0x02);
        tagAlgo(other.data, 128);
        EXPECT_EQ(other.data[4], 0x03);
        EXPECT_EQ(uid(other), kOtherUid);
        EXPECT_TRUE(algoTag(other.data, &hint));
        EXPECT_EQ(hint, 128u);

        // An algo tagged before this byte was shared (bit 0 only) still reads
        // as tagged.
        rocblaslt_matmul_algo old{};
        old.data[4] = 0x01;
        old.data[5] = rocblaslt::adaptive_sm::c_algoTagVersion;
        EXPECT_TRUE(algoTag(old.data, &hint));
        EXPECT_EQ(uid(old), 0u);
    }
} // namespace
