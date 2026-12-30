// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// CONTRACT TESTS for experimental feature PARTITIONED_GEMM.
//
// These tests define the promised behavior of the feature, as documented in
// hipblaslt-experimental-partitioned-gemm.h. Adding a test is free. Changing or deleting one is a
// breaking change: tools/scripts/check_experimental_api.py fails the PR unless it also bumps
// HIPBLASLT_EXPERIMENTAL_PARTITIONED_GEMM, the feature's revision. The same goes for the helpers
// in contract_partitioned_gemm_helpers.hpp.
//
// The feature is supported on gfx1250 only, so every CI lane checks part of the contract: on
// gfx1250 the tests of its behavior run, and on any other architecture
// NotSupportedOnOtherArchitectures checks that setProblem refuses. gfx950 runs both: the behavior
// tests turn on an internal switch that lets PartitionedGemm accept gfx950 devices (see
// SKIP_UNLESS_TESTED_ARCH), because CI has two gfx950 HIP devices and no two gfx1250 partitions.

#define ROCM_ENABLE_EXPERIMENTAL_APIS 1
#include "contract_partitioned_gemm_helpers.hpp"

using namespace partitioned_gemm_test;

TEST(pre_checkin_partitioned_gemm_contract, PartitionCountAndSliceRule)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto parts = onDeviceZero(3);
    auto gemm  = makeGemm(parts);
    EXPECT_EQ(gemm.getPartitionCount(), 3u);

    // The first N-1 partitions take size/N, the last takes the rest.
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    ASSERT_EQ(setReplicated(gemm, SplitDim::M, buffers.inputs(), /*m=*/10, kN),
              HIPBLAS_STATUS_SUCCESS);
    const int64_t wantOffset[3] = {0, 3, 6}, wantSize[3] = {3, 3, 4};
    for(size_t i = 0; i < 3; i++)
    {
        int64_t offset = -1, size = -1;
        ASSERT_EQ(gemm.getSlice(i, offset, size), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(offset, wantOffset[i]);
        EXPECT_EQ(size, wantSize[i]);
    }
    int64_t offset, size;
    EXPECT_EQ(gemm.getSlice(3, offset, size), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(pre_checkin_partitioned_gemm_contract, MSlicesRoundTo256BytesWithinOnePercent)
{
    SKIP_UNLESS_TESTED_ARCH();
    // fp16, lda = 128 (op T), ldc = ldd = 256: the M offset moves 2 bytes per row in C and D, so
    // the slice is rounded up to 128 rows. It is used only when the last slice is at most 1%
    // smaller than the others; otherwise the plain size/N split is kept. M is at most ldc and ldd.
    struct Case
    {
        size_t  parts;
        int64_t m;
        int64_t wantOffset[3], wantSize[3];
    };
    const Case cases[] = {{2, 250, {0, 125, 0}, {125, 125, 0}}, // 128/122 is 4.7% off: plain
                          {3, 250, {0, 83, 166}, {83, 83, 84}}, // 2 * 128 leaves no last slice
                          {2, 255, {0, 128, 0}, {128, 127, 0}}}; // 0.78% off: rounded
    for(auto const& c : cases)
    {
        auto              parts = onDeviceZero(c.parts);
        auto              gemm  = makeGemm(parts);
        Operands          op;
        ReplicatedBuffers buffers(parts, op);
        ASSERT_EQ(setReplicated(gemm, SplitDim::M, buffers.inputs(), c.m, kN),
                  HIPBLAS_STATUS_SUCCESS);
        for(size_t i = 0; i < c.parts; i++)
        {
            int64_t offset = -1, size = -1;
            ASSERT_EQ(gemm.getSlice(i, offset, size), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(offset, c.wantOffset[i]) << c.parts << " partitions, slice " << i;
            EXPECT_EQ(size, c.wantSize[i]) << c.parts << " partitions, slice " << i;
        }
    }
}

// Each M slice has 150 rows and fits ldc = ldd = 256, but the whole C and D have 300 and overlap.
TEST(pre_checkin_partitioned_gemm_contract, LeadingDimensionsMustFitTheWholeMatrix)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    EXPECT_EQ(setReplicated(gemm, SplitDim::M, buffers.inputs(), kLdd), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(setReplicated(gemm, SplitDim::M, buffers.inputs(), /*m=*/300),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(pre_checkin_partitioned_gemm_contract, GetSliceNeedsAProblem)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto    parts = onDeviceZero(2);
    auto    gemm  = makeGemm(parts);
    int64_t offset, size;
    EXPECT_EQ(gemm.getSlice(0, offset, size), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(pre_checkin_partitioned_gemm_contract, StorePeerDNeedsTwoDifferentDs)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);

    // Two partitions with their own D: accepted. Whether a kernel exists is up to the heuristic.
    auto in       = buffers.inputs();
    in.storePeerD = true;
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_SUCCESS);

    // The D list in the other order: the peer of each partition is found by device.
    std::swap(in.d[0], in.d[1]);
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_SUCCESS);

    // Overlapping Ds: one partition would overwrite the other's slice.
    in            = buffers.inputs();
    in.storePeerD = true;
    in.d[1]       = static_cast<char*>(in.d[0]) + 64;
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_INVALID_VALUE);

    in            = buffers.inputs();
    in.storePeerD = true;
    // The same D twice: there is no peer to write to.
    in.d[1] = in.d[0];
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_INVALID_VALUE);
}

// With storePeerD each partition must also store its slice into the other partition's D. A kernel
// without that second store would leave the peer D unwritten and still report success, so it is
// never used for such a problem: the heuristic leaves it out, and isAlgoSupported and initialize
// refuse it. The heuristic never gives a plain problem a kernel with the second store, so a plain
// problem's algorithm is one without it. gfx950 has no kernels with the second store, so there the
// storePeerD heuristic returns nothing and only the isAlgoSupported and initialize checks apply;
// the heuristic check needs a device library that has such kernels.
TEST(pre_checkin_partitioned_gemm_contract, StorePeerDRefusesKernelsWithoutThePeerStore)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);

    ASSERT_EQ(setReplicated(gemm, SplitDim::N, buffers.inputs()), HIPBLAS_STATUS_SUCCESS);
    GemmPreference pref;
    pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
    gemm.setMaxWorkspaceBytes(Partitions::kWorkspace);
    std::vector<hipblasLtMatmulHeuristicResult_t> plain;
    ASSERT_EQ(gemm.algoGetHeuristic(1, pref, plain), HIPBLAS_STATUS_SUCCESS);
    if(plain.empty())
        GTEST_SKIP() << "no algorithm for the test problem on this device";

    auto in       = buffers.inputs();
    in.storePeerD = true;
    ASSERT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_SUCCESS);
    std::vector<size_t> workspaceBytes;
    EXPECT_NE(gemm.isAlgoSupported(plain[0].algo, workspaceBytes), HIPBLAS_STATUS_SUCCESS);
    EXPECT_NE(gemm.initialize(plain[0].algo, parts.workspaces(), true, parts.streams),
              HIPBLAS_STATUS_SUCCESS);

    std::vector<hipblasLtMatmulHeuristicResult_t> peer;
    ASSERT_EQ(gemm.algoGetHeuristic(8, pref, peer), HIPBLAS_STATUS_SUCCESS);
    for(auto const& result : peer)
        EXPECT_NE(std::memcmp(&result.algo, &plain[0].algo, sizeof(result.algo)), 0)
            << "the heuristic returned the plain problem's algorithm for storePeerD";
}

TEST(pre_checkin_partitioned_gemm_contract, RejectsWrongPointerCounts)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);

    // A Replicated matrix needs N pointers.
    auto in = buffers.inputs();
    in.a.pop_back();
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_INVALID_VALUE);

    // A single pointer is too few: every matrix needs one per partition.
    in = buffers.inputs();
    in.a.resize(1);
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_INVALID_VALUE);

    // A null pointer is rejected.
    in      = buffers.inputs();
    in.d[1] = nullptr;
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(pre_checkin_partitioned_gemm_contract, RejectsBadSizesAndScalars)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);

    EXPECT_EQ(setReplicated(gemm, SplitDim::N, buffers.inputs(), kM, 0),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(setReplicated(gemm, SplitDim::M, buffers.inputs(), -1, kN),
              HIPBLAS_STATUS_INVALID_VALUE);
    // The split dimension must hold at least one index per partition.
    EXPECT_EQ(setReplicated(gemm, SplitDim::M, buffers.inputs(), 1, kN),
              HIPBLAS_STATUS_INVALID_VALUE);

    auto in  = buffers.inputs();
    in.alpha = nullptr;
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_INVALID_VALUE);
    in      = buffers.inputs();
    in.beta = nullptr;
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(pre_checkin_partitioned_gemm_contract, UserArgsAreNotSupportedYet)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto parts = onDeviceZero(2);
    auto gemm  = makeGemm(parts);

    // Any non-null device user-args pointer is refused. Null pointers fall through to a
    // standard run, which then fails because no problem is set.
    int                dummy = 0;
    std::vector<void*> userArgs{&dummy, &dummy};
    EXPECT_EQ(gemm.run(userArgs, parts.streams), HIPBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(gemm.getDefaultValueForDeviceUserArguments(userArgs), HIPBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(gemm.run(std::vector<void*>(2, nullptr), parts.streams),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(pre_checkin_partitioned_gemm_contract, TwoPartitionsOnOneDeviceMatchGemm)
{
    SKIP_UNLESS_TESTED_ARCH();
    // SPX mode: both partitions are on the same device, so their streams share it. Speed does
    // not matter there, the result must still be right.
    for(SplitDim dim : {SplitDim::N, SplitDim::M})
    {
        auto              parts = onDeviceZero(2);
        auto              gemm  = makeGemm(parts);
        Operands          op;
        ReplicatedBuffers buffers(parts, op);
        ASSERT_EQ(setReplicated(gemm, dim, buffers.inputs()), HIPBLAS_STATUS_SUCCESS);

        GemmPreference pref;
        pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
        gemm.setMaxWorkspaceBytes(Partitions::kWorkspace);
        std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
        ASSERT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_SUCCESS);
        if(heuristic.empty())
            GTEST_SKIP() << "no algorithm for the test problem on this device";

        ASSERT_EQ(gemm.initialize(heuristic[0].algo, parts.workspaces(), true, parts.streams),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(gemm.run(parts.streams), HIPBLAS_STATUS_SUCCESS);
        parts.sync();

        auto ref = referenceGemm(op, parts.rawHandles()[0], 0);
        ASSERT_FALSE(ref.empty());
        expectSlicesMatch(gemm, parts, buffers, ref, dim);
    }
}

TEST(pre_checkin_partitioned_gemm_contract, RejectsWrongStreamAndWorkspaceCounts)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    ASSERT_EQ(setReplicated(gemm, SplitDim::N, buffers.inputs()), HIPBLAS_STATUS_SUCCESS);

    GemmPreference pref;
    pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
    gemm.setMaxWorkspaceBytes(Partitions::kWorkspace);
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
    ASSERT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_SUCCESS);
    if(heuristic.empty())
        GTEST_SKIP() << "no algorithm for the test problem on this device";

    EXPECT_EQ(gemm.run({parts.streams[0]}), HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(gemm.initialize(heuristic[0].algo, {parts.workspaces()[0]}, true, parts.streams),
              HIPBLAS_STATUS_INVALID_VALUE);
}

// One partition is a plain GEMM: it must match Gemm exactly.
TEST(pre_checkin_partitioned_gemm_contract, OnePartitionMatchesGemm)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(1);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    ASSERT_EQ(setReplicated(gemm, SplitDim::N, buffers.inputs()), HIPBLAS_STATUS_SUCCESS);

    GemmPreference pref;
    pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
    gemm.setMaxWorkspaceBytes(Partitions::kWorkspace);
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
    ASSERT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_SUCCESS);
    if(heuristic.empty())
        GTEST_SKIP() << "no algorithm for the test problem on this device";

    ASSERT_EQ(gemm.initialize(heuristic[0].algo, parts.workspaces(), true, parts.streams),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(gemm.run(parts.streams), HIPBLAS_STATUS_SUCCESS);
    parts.sync();

    auto ref = referenceGemm(op, parts.rawHandles()[0], 0);
    ASSERT_FALSE(ref.empty());
    expectSlicesMatch(gemm, parts, buffers, ref, SplitDim::N);
}

// PartitionedGemm is supported on gfx1250 only. On any other architecture setProblem must return
// NOT_SUPPORTED, with and without storePeerD, and leave the object without a problem. This runs on
// one device of any other architecture, with the internal switch off, so that the CI lanes of the
// others cover it.
TEST(pre_checkin_partitioned_gemm_contract, NotSupportedOnOtherArchitectures)
{
    if(isGfx1250())
        GTEST_SKIP() << "PartitionedGemm is supported on this architecture";
    ScopedEnv         switchOff(kUnsupportedGfx950Switch, nullptr);
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    EXPECT_EQ(gemm.getPartitionCount(), 2u);

    for(SplitDim dim : {SplitDim::N, SplitDim::M})
        EXPECT_EQ(setReplicated(gemm, dim, buffers.inputs()), HIPBLAS_STATUS_NOT_SUPPORTED);
    auto in       = buffers.inputs();
    in.storePeerD = true;
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_NOT_SUPPORTED);

    // No problem was set: nothing can be queried, initialized or launched.
    int64_t offset = 0, size = 0;
    EXPECT_EQ(gemm.getSlice(0, offset, size), HIPBLAS_STATUS_INVALID_VALUE);
    GemmPreference pref;
    pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
    EXPECT_NE(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(heuristic.empty());
    EXPECT_EQ(gemm.run(parts.streams), HIPBLAS_STATUS_INVALID_VALUE);
}

// Batch split: whole matrices, the first partitions take batch_count / N batches, the last the rest.
TEST(pre_checkin_partitioned_gemm_contract, BatchSplitSlices)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    auto              in = buffers.inputs();

    const int64_t sa = kLda * kM, sb = kLdb * kN, sc = kLdc * kN, sd = kLdd * kN;
    ASSERT_EQ(gemm.setProblem(kM,
                              kN,
                              kK,
                              5,
                              kLda,
                              kLdb,
                              kLdc,
                              kLdd,
                              sa,
                              sb,
                              sc,
                              sd,
                              SplitDim::Batch,
                              toGemmInputs(in),
                              in.storePeerD),
              HIPBLAS_STATUS_SUCCESS);
    int64_t offset = -1, size = -1;
    ASSERT_EQ(gemm.getSlice(0, offset, size), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(offset, 0);
    EXPECT_EQ(size, 2);
    ASSERT_EQ(gemm.getSlice(1, offset, size), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(offset, 2);
    EXPECT_EQ(size, 3);

    // One batch cannot be split between two partitions.
    EXPECT_EQ(gemm.setProblem(kM,
                              kN,
                              kK,
                              1,
                              kLda,
                              kLdb,
                              kLdc,
                              kLdd,
                              sa,
                              sb,
                              sc,
                              sd,
                              SplitDim::Batch,
                              toGemmInputs(in),
                              in.storePeerD),
              HIPBLAS_STATUS_INVALID_VALUE);
}
