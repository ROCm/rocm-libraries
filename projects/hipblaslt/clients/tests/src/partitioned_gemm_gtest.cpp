// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Tests for hipblaslt_experimental::PartitionedGemm. The tests of its documented promises are
// contract tests, in experimental/contract_partitioned_gemm_gtest.cpp.
//
//  pre_checkin_partitioned_gemm_ext  run on any single GPU. The "partitions" are extra handles
//                                    on device 0, which is enough for the argument checks and
//                                    for a one-partition run.
//  partitioned_gemm_ext_*_multi_gpu  run on two devices that can reach each other's memory: the
//                                    two partitions of a GPU in DPX mode when there is one (two
//                                    HIP devices with the same PCI domain, bus and device), else
//                                    the first two devices with peer access between them. The
//                                    first test prints which. Without such a pair, the ones that
//                                    can run on one device put both partitions on it (SPX) and
//                                    the others skip.

#define ROCM_ENABLE_EXPERIMENTAL_APIS 1
#include "experimental/contract_partitioned_gemm_helpers.hpp"

#include <algorithm>

using namespace partitioned_gemm_test;

namespace
{
    constexpr const char* kNeedsTwoDevices
        = "needs two devices that can reach each other's memory (the partitions of a DPX GPU, or "
          "two devices with peer access)";

    // The pair of devices the multi-device tests use, or nothing. The first call prints it, so
    // that a CI log shows whether they are the partitions of one GPU or two GPUs.
    std::optional<std::pair<int, int>> testPair()
    {
        static const auto pair = [] {
            const auto found = hipblaslt_partitions::devicePair();
            if(!found)
                return found;
            bool oneGpu = false;
            for(auto const& group : hipblaslt_partitions::partitionGroups())
                oneGpu = oneGpu
                         || (std::count(group.begin(), group.end(), found->first)
                             && std::count(group.begin(), group.end(), found->second));
            char busA[64] = {}, busB[64] = {};
            static_cast<void>(hipDeviceGetPCIBusId(busA, sizeof(busA), found->first));
            static_cast<void>(hipDeviceGetPCIBusId(busB, sizeof(busB), found->second));
            hipblaslt_cout << "partitioned_gemm_ext multi-device tests: HIP devices "
                           << found->first << " (PCI " << busA << ") and " << found->second
                           << " (PCI " << busB << "), "
                           << (oneGpu ? "two partitions of one GPU" : "two separate GPUs")
                           << std::endl;
            return found;
        }();
        return pair;
    }

    // Two devices that can reach each other's memory, or both partitions on device 0 (SPX).
    std::vector<int> twoPartitionDevices()
    {
        if(auto pair = testPair())
            return {pair->first, pair->second};
        return {0, 0};
    }
} // namespace

// ---------------------------------------------------------------------------------------------
// Two or more devices
// ---------------------------------------------------------------------------------------------

TEST(partitioned_gemm_ext_streams_multi_gpu, RejectsAStreamOnAnotherDeviceThanItsHandle)
{
    SKIP_UNLESS_TESTED_ARCH();
    const auto pair = testPair();
    if(!pair)
        GTEST_SKIP() << kNeedsTwoDevices;

    Partitions        parts({pair->first, pair->second});
    auto              gemm = makeGemm(parts);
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

    // Stream i belongs to handle i's device; swapped, a kernel of one device would be launched
    // on the other device's stream.
    std::vector<hipStream_t> swapped = {parts.streams[1], parts.streams[0]};
    EXPECT_EQ(gemm.initialize(heuristic[0].algo, parts.workspaces(), true, swapped),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(gemm.run(swapped), HIPBLAS_STATUS_INVALID_VALUE);
}

namespace
{
    // How a test lays out one matrix: one copy on device 0 that every partition reads (the pointer
    // list repeats it), or a copy per partition.
    enum class Placement
    {
        Shared,
        Replicated,
    };

    struct Combo
    {
        const char* name;
        SplitDim    dim;
        Placement   a, b, d;
    };

    class partitioned_gemm_ext_multi_gpu : public ::testing::TestWithParam<Combo>
    {
    };
} // namespace

TEST_P(partitioned_gemm_ext_multi_gpu, MatchesGemmOnOneDevice)
{
    SKIP_UNLESS_TESTED_ARCH();
    const auto  devs = twoPartitionDevices();
    const Combo cs   = GetParam();

    Partitions parts(devs);
    auto       gemm = makeGemm(parts);
    Operands   op;

    // Matrix `shared` lives on the first partition's device and partition 1 reads it from there.
    std::vector<std::unique_ptr<DeviceBuf>> bufs;
    auto                                    sharedCopy = [&](std::vector<half_t> const& host) {
        bufs.push_back(std::make_unique<DeviceBuf>(devs[0], host.size() * 2, host.data()));
        return bufs.back()->get();
    };
    if(devs[1] != devs[0])
    {
        ASSERT_EQ(hipSetDevice(devs[1]), hipSuccess);
        hipError_t e = hipDeviceEnablePeerAccess(devs[0], 0);
        if(e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled)
            GTEST_SKIP() << "no peer access from device " << devs[1] << " to device " << devs[0];
        static_cast<void>(hipGetLastError());
    }

    ReplicatedBuffers     buffers(parts, op);
    Pointers              in = buffers.inputs();
    // A and B Shared: one pointer, on device 0.
    if(cs.a == Placement::Shared)
    {
        const void* a = sharedCopy(op.a);
        in.a          = {a, a};
    }
    if(cs.b == Placement::Shared)
    {
        const void* b = sharedCopy(op.b);
        in.b          = {b, b};
    }
    if(cs.d == Placement::Shared)
    {
        bufs.push_back(std::make_unique<DeviceBuf>(devs[0], size_t(kLdd) * kN * 2));
        void* d = bufs.back()->get();
        in.d    = {d, d};
    }
    const SplitDim dim = cs.dim;
    int64_t        lddUse = kLdd;

    ASSERT_EQ(gemm.setProblem(kM,
                              kN,
                              kK,
                              1,
                              kLda,
                              kLdb,
                              kLdc,
                              lddUse,
                              0,
                              0,
                              0,
                              0,
                              dim,
                              toGemmInputs(in),
                              in.storePeerD),
              HIPBLAS_STATUS_SUCCESS);

    GemmPreference pref;
    pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
    gemm.setMaxWorkspaceBytes(Partitions::kWorkspace);
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
    ASSERT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_SUCCESS);
    if(heuristic.empty())
        GTEST_SKIP() << "no algorithm accepted by every partition";
    ASSERT_EQ(gemm.initialize(heuristic[0].algo, parts.workspaces(), true, parts.streams),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(gemm.run(parts.streams), HIPBLAS_STATUS_SUCCESS);
    parts.sync();

    auto ref = referenceGemm(op, parts.rawHandles()[0], devs[0]);
    ASSERT_FALSE(ref.empty());

    for(int i = 0; i < 2; i++)
    {
        int64_t offset = 0, size = 0;
        ASSERT_EQ(gemm.getSlice(i, offset, size), HIPBLAS_STATUS_SUCCESS);
        const int64_t       rows = kLdd;
        std::vector<half_t> got(size_t(rows) * kN);
        ASSERT_EQ(hipSetDevice(devs[i]), hipSuccess);
        ASSERT_EQ(hipMemcpy(got.data(), in.d[i], got.size() * 2, hipMemcpyDeviceToHost),
                  hipSuccess);
        size_t bad = 0;
        for(int64_t col = 0; col < (dim == SplitDim::N ? size : kN); col++)
            for(int64_t row = 0; row < (dim == SplitDim::M ? size : kM); row++)
            {
                const int64_t r    = dim == SplitDim::M ? offset + row : row;
                const int64_t c    = dim == SplitDim::N ? offset + col : col;
                const float   want = float(ref[r + c * kLdd]);
                const float   have = float(got[r + c * rows]);
                if(std::fabs(want - have) > 2e-3f * std::max(1.f, std::fabs(want)))
                    bad++;
            }
        EXPECT_EQ(bad, 0u) << "partition " << i << " slice [" << offset << ", " << offset + size
                           << ")";
    }
}

INSTANTIATE_TEST_SUITE_P(
    partitioned_gemm_ext_multi_gpu,
    partitioned_gemm_ext_multi_gpu,
    ::testing::Values(
        Combo{"M_Replicated",
              SplitDim::M,
              Placement::Replicated,
              Placement::Replicated,
              Placement::Replicated},
        Combo{"N_Replicated",
              SplitDim::N,
              Placement::Replicated,
              Placement::Replicated,
              Placement::Replicated},
        Combo{
            "M_SharedAB", SplitDim::M, Placement::Shared, Placement::Shared, Placement::Replicated},
        Combo{
            "N_SharedAB", SplitDim::N, Placement::Shared, Placement::Shared, Placement::Replicated},
        Combo{"M_SharedABD", SplitDim::M, Placement::Shared, Placement::Shared, Placement::Shared},
        Combo{"N_SharedABD", SplitDim::N, Placement::Shared, Placement::Shared, Placement::Shared}),
    [](::testing::TestParamInfo<Combo> const& info) { return std::string(info.param.name); });

namespace
{
    // One VMM range whose two halves are on two devices (half h on owners[h]), readable and
    // writable from both. Skips the test when VMM is not available or the halves are not a
    // multiple of the allocation granularity.
    struct SplitVmm
    {
        void*                           va         = nullptr;
        size_t                          half       = 0;
        hipMemGenericAllocationHandle_t handles[2] = {};
        int                             mapped     = 0;

        // Returns false (and a reason) when VMM cannot be used here.
        bool create(size_t halfBytes, int const owners[2], std::string& why)
        {
            half                      = halfBytes;
            hipMemAllocationProp prop = {};
            prop.type                 = hipMemAllocationTypePinned;
            prop.location.type        = hipMemLocationTypeDevice;
            for(int h = 0; h < 2; h++)
            {
                int vmm = 0;
                if(hipDeviceGetAttribute(
                       &vmm, hipDeviceAttributeVirtualMemoryManagementSupported, owners[h])
                       != hipSuccess
                   || !vmm)
                {
                    why = "no virtual memory management on device " + std::to_string(owners[h]);
                    return false;
                }
                prop.location.id   = owners[h];
                size_t granularity = 0;
                if(hipMemGetAllocationGranularity(
                       &granularity, &prop, hipMemAllocationGranularityRecommended)
                       != hipSuccess
                   || granularity == 0 || half % granularity != 0)
                {
                    why = "half size is not a multiple of the allocation granularity";
                    return false;
                }
            }
            EXPECT_EQ(hipMemAddressReserve(&va, 2 * half, 0, nullptr, 0), hipSuccess);
            for(int h = 0; h < 2; h++)
            {
                // The owner must be the current device, or the pages land on the current one.
                EXPECT_EQ(hipSetDevice(owners[h]), hipSuccess);
                prop.location.id = owners[h];
                EXPECT_EQ(hipMemCreate(&handles[h], half, &prop, 0), hipSuccess);
                EXPECT_EQ(hipMemMap(static_cast<char*>(va) + h * half, half, 0, handles[h], 0),
                          hipSuccess);
                mapped++;
            }
            hipMemAccessDesc access[2] = {};
            for(int d = 0; d < 2; d++)
            {
                access[d].location.type = hipMemLocationTypeDevice;
                access[d].location.id   = owners[d];
                access[d].flags         = hipMemAccessFlagsProtReadWrite;
            }
            EXPECT_EQ(hipMemSetAccess(va, 2 * half, access, 2), hipSuccess);
            return true;
        }

        ~SplitVmm()
        {
            for(int h = 0; h < mapped; h++)
            {
                static_cast<void>(hipMemUnmap(static_cast<char*>(va) + h * half, half));
                static_cast<void>(hipMemRelease(handles[h]));
            }
            if(va != nullptr)
                static_cast<void>(hipMemAddressFree(va, 2 * half));
        }
    };

    // GetParam(): the halves of the shared B are on the devices in reverse order.
    class partitioned_gemm_ext_placement_multi_gpu : public ::testing::TestWithParam<bool>
    {
    };
}

// B is shared and split along N, and each half of it is on one partition's device. Whichever
// order the halves are in, each partition must compute the slice on its own device.
TEST_P(partitioned_gemm_ext_placement_multi_gpu, SlicesFollowThePages)
{
    SKIP_UNLESS_TESTED_ARCH();
    const auto pair = testPair();
    if(!pair)
        GTEST_SKIP() << kNeedsTwoDevices;
    const std::vector<int> devices = {pair->first, pair->second};
    const bool             swapped = GetParam();

    // op(A)=T: A is K x M; op(B)=N: B is K x N, so a half of B (N/2 columns) is 2 MiB.
    constexpr int64_t m = 256, n = 2048, k = 1024;
    const int         owners[2] = {devices[swapped ? 1 : 0], devices[swapped ? 0 : 1]};
    SplitVmm          b;
    std::string       why;
    if(!b.create(size_t(k) * (n / 2) * sizeof(half_t), owners, why))
        GTEST_SKIP() << why;

    // B column j holds (j % 8) / 8 and A holds ones, so D(i, j) = k * (j % 8) / 8 exactly.
    std::vector<half_t> hb(size_t(k) * n);
    for(int64_t j = 0; j < n; j++)
        for(int64_t r = 0; r < k; r++)
            hb[j * k + r] = half_t(float(j % 8) / 8.f);
    ASSERT_EQ(hipMemcpy(b.va, hb.data(), hb.size() * sizeof(half_t), hipMemcpyHostToDevice),
              hipSuccess);
    const std::vector<half_t> ha(size_t(k) * m, half_t(1));

    Partitions parts(devices);
    auto       gemm = makeGemm(parts);
    // A and D: one copy per partition, on its device.
    std::vector<std::unique_ptr<DeviceBuf>> a, d;
    for(int dev : devices)
    {
        a.push_back(std::make_unique<DeviceBuf>(dev, ha.size() * sizeof(half_t), ha.data()));
        d.push_back(std::make_unique<DeviceBuf>(dev, size_t(m) * n * sizeof(half_t)));
    }
    const float           alpha = 1.f, beta = 0.f;
    Pointers              in;
    in.a     = {a[0]->get(), a[1]->get()};
    in.b     = {b.va, b.va};
    in.c     = {d[0]->get(), d[1]->get()};
    in.d     = {d[0]->get(), d[1]->get()};
    in.alpha = &alpha;
    in.beta  = &beta;
    ASSERT_EQ(gemm.setProblem(
                  m, n, k, 1, k, k, m, m, 0, 0, 0, 0, SplitDim::N, toGemmInputs(in), in.storePeerD),
              HIPBLAS_STATUS_SUCCESS);

    // Partition i computes the half of B that is on device i.
    for(size_t i = 0; i < 2; i++)
    {
        int64_t offset = -1, size = 0;
        ASSERT_EQ(gemm.getSlice(i, offset, size), HIPBLAS_STATUS_SUCCESS);
        const int64_t expected = (owners[0] == devices[i] ? 0 : 1) * (n / 2);
        EXPECT_EQ(offset, expected) << "partition " << i;
        EXPECT_EQ(size, n / 2);
    }

    GemmPreference pref;
    pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
    gemm.setMaxWorkspaceBytes(Partitions::kWorkspace);
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
    ASSERT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_SUCCESS);
    if(heuristic.empty())
        GTEST_SKIP() << "no algorithm accepted by every partition";
    ASSERT_EQ(gemm.initialize(heuristic[0].algo, parts.workspaces(), false, parts.streams),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(gemm.run(parts.streams), HIPBLAS_STATUS_SUCCESS);
    parts.sync();

    // Each partition's D holds its slice, at the slice's columns.
    for(size_t i = 0; i < 2; i++)
    {
        int64_t offset = 0, size = 0;
        ASSERT_EQ(gemm.getSlice(i, offset, size), HIPBLAS_STATUS_SUCCESS);
        std::vector<half_t> got(size_t(m) * n);
        ASSERT_EQ(hipSetDevice(devices[i]), hipSuccess);
        ASSERT_EQ(
            hipMemcpy(got.data(), d[i]->get(), got.size() * sizeof(half_t), hipMemcpyDeviceToHost),
            hipSuccess);
        size_t bad = 0;
        for(int64_t col = offset; col < offset + size; col++)
            for(int64_t row = 0; row < m; row++)
                bad += float(got[col * m + row]) != float(k * (col % 8)) / 8.f;
        EXPECT_EQ(bad, 0u) << "partition " << i << " columns [" << offset << ", " << offset + size
                           << ")";
    }
}

INSTANTIATE_TEST_SUITE_P(partitioned_gemm_ext_placement_multi_gpu,
                         partitioned_gemm_ext_placement_multi_gpu,
                         ::testing::Values(false, true),
                         [](::testing::TestParamInfo<bool> const& info) {
                             return std::string(info.param ? "HalvesSwapped" : "HalvesInOrder");
                         });

// Copies are matched to the partitions by device. A list in the other order for every matrix is
// swapped back; lists that disagree are an error.
TEST(partitioned_gemm_ext_copies_multi_gpu, SwappedCopiesAreMatchedByDevice)
{
    SKIP_UNLESS_TESTED_ARCH();
    const auto pair = testPair();
    if(!pair)
        GTEST_SKIP() << kNeedsTwoDevices;
    Partitions        parts({pair->first, pair->second});
    auto              gemm = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);

    // Every list in reverse order: partition i must still use the copy on device i.
    auto in = buffers.inputs();
    std::swap(in.a[0], in.a[1]);
    std::swap(in.b[0], in.b[1]);
    std::swap(in.c[0], in.c[1]);
    std::swap(in.d[0], in.d[1]);
    ASSERT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_SUCCESS);

    GemmPreference pref;
    pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
    gemm.setMaxWorkspaceBytes(Partitions::kWorkspace);
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
    ASSERT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_SUCCESS);
    if(heuristic.empty())
        GTEST_SKIP() << "no algorithm accepted by every partition";
    ASSERT_EQ(gemm.initialize(heuristic[0].algo, parts.workspaces(), false, parts.streams),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(gemm.run(parts.streams), HIPBLAS_STATUS_SUCCESS);
    parts.sync();

    // The D on device i (buffers.d[i]) holds the slice of partition i.
    auto ref = referenceGemm(op, parts.rawHandles()[0], parts.devices[0]);
    ASSERT_FALSE(ref.empty());
    expectSlicesMatch(gemm, parts, buffers, ref, SplitDim::N);
}

TEST(partitioned_gemm_ext_copies_multi_gpu, CopiesInDifferentOrdersAreRejected)
{
    SKIP_UNLESS_TESTED_ARCH();
    const auto pair = testPair();
    if(!pair)
        GTEST_SKIP() << kNeedsTwoDevices;
    Partitions        parts({pair->first, pair->second});
    auto              gemm = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);

    // A in reverse order, B in order: no assignment keeps both local.
    auto in = buffers.inputs();
    std::swap(in.a[0], in.a[1]);
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_INVALID_VALUE);

    // Both copies of B on device 0: partition 1 has no copy of its own.
    in      = buffers.inputs();
    in.b[1] = in.b[0];
    in.b[0] = buffers.c[0]; // another buffer on device 0, so the list is not "shared"
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_INVALID_VALUE);

    // The plain order still works.
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, buffers.inputs()), HIPBLAS_STATUS_SUCCESS);
}

// Two partitions, 5 batches split 2 + 3: each partition computes its batches into its own D.
TEST(partitioned_gemm_ext_batch_multi_gpu, EachPartitionComputesItsBatches)
{
    SKIP_UNLESS_TESTED_ARCH();
    const auto devs = twoPartitionDevices();

    // op(A)=T: A is K x M; op(B)=N: B is K x N. A holds ones and column j of batch b of B holds
    // ((j + 3b) % 8) / 8, so D(i, j) of batch b is k * ((j + 3b) % 8) / 8 exactly.
    constexpr int64_t         m = 64, n = 48, k = 32, batch = 5;
    constexpr int64_t         sa = k * m, sb = k * n, sd = m * n;
    const std::vector<half_t> ha(size_t(sa) * batch, half_t(1));
    std::vector<half_t>       hb(size_t(sb) * batch);
    for(int64_t b = 0; b < batch; b++)
        for(int64_t j = 0; j < n; j++)
            for(int64_t r = 0; r < k; r++)
                hb[b * sb + j * k + r] = half_t(float((j + 3 * b) % 8) / 8.f);

    Partitions                              parts(devs);
    auto                                    gemm = makeGemm(parts);
    std::vector<std::unique_ptr<DeviceBuf>> a, b, d;
    for(int dev : devs)
    {
        a.push_back(std::make_unique<DeviceBuf>(dev, ha.size() * 2, ha.data()));
        b.push_back(std::make_unique<DeviceBuf>(dev, hb.size() * 2, hb.data()));
        d.push_back(std::make_unique<DeviceBuf>(dev, size_t(sd) * batch * 2));
    }
    const float           alpha = 1.f, beta = 0.f;
    Pointers              in;
    in.a     = {a[0]->get(), a[1]->get()};
    in.b     = {b[0]->get(), b[1]->get()};
    in.c     = {d[0]->get(), d[1]->get()};
    in.d     = {d[0]->get(), d[1]->get()};
    in.alpha = &alpha;
    in.beta  = &beta;
    ASSERT_EQ(gemm.setProblem(m,
                              n,
                              k,
                              batch,
                              k,
                              k,
                              m,
                              m,
                              sa,
                              sb,
                              sd,
                              sd,
                              SplitDim::Batch,
                              toGemmInputs(in),
                              in.storePeerD),
              HIPBLAS_STATUS_SUCCESS);

    GemmPreference pref;
    pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
    gemm.setMaxWorkspaceBytes(Partitions::kWorkspace);
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
    ASSERT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_SUCCESS);
    if(heuristic.empty())
        GTEST_SKIP() << "no algorithm accepted by every partition";
    ASSERT_EQ(gemm.initialize(heuristic[0].algo, parts.workspaces(), false, parts.streams),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(gemm.run(parts.streams), HIPBLAS_STATUS_SUCCESS);
    parts.sync();

    int64_t covered = 0;
    for(size_t i = 0; i < 2; i++)
    {
        int64_t offset = 0, size = 0;
        ASSERT_EQ(gemm.getSlice(i, offset, size), HIPBLAS_STATUS_SUCCESS);
        covered += size;
        std::vector<half_t> got(size_t(sd) * batch);
        ASSERT_EQ(hipSetDevice(devs[i]), hipSuccess);
        ASSERT_EQ(hipMemcpy(got.data(), d[i]->get(), got.size() * 2, hipMemcpyDeviceToHost),
                  hipSuccess);
        size_t bad = 0;
        for(int64_t bb = offset; bb < offset + size; bb++)
            for(int64_t j = 0; j < n; j++)
                for(int64_t r = 0; r < m; r++)
                    bad += float(got[bb * sd + j * m + r]) != float(k * ((j + 3 * bb) % 8)) / 8.f;
        EXPECT_EQ(bad, 0u) << "partition " << i << " batches [" << offset << ", " << offset + size
                           << ")";
    }
    EXPECT_EQ(covered, batch);
}

// A batch split gives different batches of D to different partitions, so D needs a batch stride.
TEST(pre_checkin_partitioned_gemm_ext, BatchSplitNeedsABatchStrideOfD)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    auto              in = buffers.inputs();

    EXPECT_EQ(gemm.setProblem(kM,
                              kN,
                              kK,
                              4,
                              kLda,
                              kLdb,
                              kLdc,
                              kLdd,
                              kLda * kM,
                              kLdb * kN,
                              kLdc * kN,
                              0,
                              SplitDim::Batch,
                              toGemmInputs(in),
                              in.storePeerD),
              HIPBLAS_STATUS_INVALID_VALUE);
    // The same sizes with a stride of D are fine, and a stride of 0 is fine for one batch.
    EXPECT_EQ(gemm.setProblem(kM,
                              kN,
                              kK,
                              4,
                              kLda,
                              kLdb,
                              kLdc,
                              kLdd,
                              kLda * kM,
                              kLdb * kN,
                              kLdc * kN,
                              kLdd * kN,
                              SplitDim::Batch,
                              toGemmInputs(in),
                              in.storePeerD),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(gemm.setProblem(kM,
                              kN,
                              kK,
                              1,
                              kLda,
                              kLdb,
                              kLdc,
                              kLdd,
                              0,
                              0,
                              0,
                              0,
                              SplitDim::N,
                              toGemmInputs(in),
                              in.storePeerD),
              HIPBLAS_STATUS_SUCCESS);
}

// A setProblem that fails must not leave the previous problem usable.
TEST(pre_checkin_partitioned_gemm_ext, FailedSetProblemClearsTheProblem)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    auto              in = buffers.inputs();

    ASSERT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_SUCCESS);
    int64_t offset = 0, size = 0;
    ASSERT_EQ(gemm.getSlice(0, offset, size), HIPBLAS_STATUS_SUCCESS);

    in.a.pop_back(); // one pointer too few
    ASSERT_EQ(setReplicated(gemm, SplitDim::N, in), HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(gemm.getSlice(0, offset, size), HIPBLAS_STATUS_INVALID_VALUE);
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
    GemmPreference                                pref;
    EXPECT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_INVALID_VALUE);
}

// A moved-from PartitionedGemm and one built with a null handle are unusable, not crashes.
TEST(pre_checkin_partitioned_gemm_ext, MovedFromAndNullHandlesAreRejected)
{
    SKIP_UNLESS_TESTED_ARCH();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);

    PartitionedGemm moved(std::move(gemm));
    EXPECT_EQ(gemm.getPartitionCount(), 0u);
    EXPECT_EQ(setReplicated(gemm, SplitDim::N, buffers.inputs()), HIPBLAS_STATUS_INVALID_VALUE);
    int64_t offset = 0, size = 0;
    EXPECT_EQ(gemm.getSlice(0, offset, size), HIPBLAS_STATUS_INVALID_VALUE);
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
    GemmPreference                                pref;
    EXPECT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_INVALID_VALUE);
    gemm.setMaxWorkspaceBytes(1);
    EXPECT_EQ(setReplicated(moved, SplitDim::N, buffers.inputs()), HIPBLAS_STATUS_SUCCESS);

    auto handles = parts.rawHandles();
    handles[1]   = nullptr;
    PartitionedGemm withNull(handles,
                             HIPBLAS_OP_T,
                             HIPBLAS_OP_N,
                             HIP_R_16F,
                             HIP_R_16F,
                             HIP_R_16F,
                             HIP_R_16F,
                             HIPBLAS_COMPUTE_32F);
    EXPECT_EQ(withNull.getPartitionCount(), 0u);
    EXPECT_EQ(setReplicated(withNull, SplitDim::N, buffers.inputs()), HIPBLAS_STATUS_INVALID_VALUE);
}

// ---------------------------------------------------------------------------------------------
// Epilogue, scale, aux, amaxD and MX inputs (the setProblem overload with a GemmEpilogue)
// ---------------------------------------------------------------------------------------------

// gfx1250 only, without the gfx950 switch: the MX scale offsets and the scale tensors these tests
// build use gfx1250's layout (no free-dimension padding, K blocks padded to 128 / block).
#define SKIP_UNLESS_GFX1250()                                            \
    do                                                                   \
    {                                                                    \
        if(!isGfx1250())                                                 \
            GTEST_SKIP() << "PartitionedGemm is tested on gfx1250 only"; \
    } while(0)

namespace
{
    constexpr int kNoScale = -1; // no scaling type set

    // One case: a full problem with some extra inputs, split along `dim`.
    struct ExtCase
    {
        const char*         name;
        SplitDim            dim;
        hipblasLtEpilogue_t mode     = HIPBLASLT_EPILOGUE_DEFAULT;
        bool                alphaVec = false;
        int                 scaleAB  = kNoScale; // hipblasLtMatmulMatrixScale_t of A and B
        bool                scaleCD  = false;
        bool                amaxD    = false;
        int64_t             batch    = 1;
        bool                shared   = false; // input extras: one copy on device 0
        hipDataType         typeAB   = HIP_R_16F;
        hipDataType         typeD    = HIP_R_16F; // also C, bias and aux
        hipblasComputeType_t compute  = HIPBLAS_COMPUTE_32F;
    };

    bool hasBias(hipblasLtEpilogue_t mode)
    {
        switch(mode)
        {
        case HIPBLASLT_EPILOGUE_BIAS:
        case HIPBLASLT_EPILOGUE_GELU_BIAS:
        case HIPBLASLT_EPILOGUE_GELU_AUX_BIAS:
        case HIPBLASLT_EPILOGUE_DGELU_BGRAD:
        case HIPBLASLT_EPILOGUE_BGRADB:
            return true;
        default:
            return false;
        }
    }
    bool biasIsOutput(hipblasLtEpilogue_t mode)
    {
        return mode == HIPBLASLT_EPILOGUE_DGELU_BGRAD || mode == HIPBLASLT_EPILOGUE_BGRADB;
    }
    bool hasAux(hipblasLtEpilogue_t mode)
    {
        return mode == HIPBLASLT_EPILOGUE_GELU_AUX_BIAS || mode == HIPBLASLT_EPILOGUE_RELU_AUX
               || mode == HIPBLASLT_EPILOGUE_DGELU || mode == HIPBLASLT_EPILOGUE_DGELU_BGRAD;
    }
    bool auxIsOutput(hipblasLtEpilogue_t mode)
    {
        return mode == HIPBLASLT_EPILOGUE_GELU_AUX_BIAS || mode == HIPBLASLT_EPILOGUE_RELU_AUX;
    }
    bool isMX(int s)
    {
        return s == HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    }

    int64_t typeBits(hipDataType t)
    {
        switch(t)
        {
        case HIP_R_32F:
            return 32;
        case HIP_R_16F:
        case HIP_R_16BF:
            return 16;
        case HIP_R_4F_E2M1:
            return 4;
        default:
            return 8;
        }
    }

    float toFloat(hipDataType t, std::vector<uint8_t> const& buf, size_t i)
    {
        if(t == HIP_R_8F_E4M3) // OCP e4m3: bias 7, no infinity, S.1111.111 is NaN
        {
            const uint8_t v = buf[i];
            const int     e = (v >> 3) & 0xF, m = v & 7;
            if((v & 0x7F) == 0x7F)
                return std::nanf("");
            const float mag
                = e == 0 ? std::ldexp(float(m) / 8.f, -6) : std::ldexp(1.f + float(m) / 8.f, e - 7);
            return v & 0x80 ? -mag : mag;
        }
        if(t == HIP_R_32F)
        {
            float f;
            std::memcpy(&f, buf.data() + 4 * i, 4);
            return f;
        }
        uint16_t h;
        std::memcpy(&h, buf.data() + 2 * i, 2);
        if(t == HIP_R_16BF)
        {
            uint32_t u = uint32_t(h) << 16;
            float    f;
            std::memcpy(&f, &u, 4);
            return f;
        }
        half_t x;
        std::memcpy(&x, &h, 2);
        return float(x);
    }

    // Relative tolerance of a comparison in type `t`: about one unit in the last place, as the
    // partitions may run other kernels than the unsplit Gemm.
    float tolerance(hipDataType t)
    {
        return t == HIP_R_8F_E4M3 ? 0.13f : t == HIP_R_16BF ? 8e-3f : 4e-3f;
    }

    // `count` values of type `t` in [lo, hi), from a seed.
    std::vector<uint8_t> randomOf(hipDataType t, size_t count, unsigned seed, float lo, float hi)
    {
        uint32_t state = seed * 2654435761u + 1;
        auto     next  = [&]() {
            state = state * 1664525u + 1013904223u;
            return state >> 8;
        };
        std::vector<uint8_t> out((count * typeBits(t) + 7) / 8);
        if(t == HIP_R_8F_E4M3) // exponent field under 8: no NaN, magnitude under 2
        {
            for(auto& v : out)
                v = uint8_t((next() & 0x3F) | (next() & 0x80));
            return out;
        }
        if(t == HIP_R_4F_E2M1) // every nibble is a finite e2m1 value
        {
            for(auto& v : out)
                v = uint8_t(next());
            return out;
        }
        for(size_t i = 0; i < count; i++)
        {
            const float f = lo + (hi - lo) * float(next() & 0xFFFF) / 65536.f;
            if(t == HIP_R_32F)
                std::memcpy(out.data() + 4 * i, &f, 4);
            else if(t == HIP_R_16BF)
            {
                uint32_t u;
                std::memcpy(&u, &f, 4);
                const uint16_t h = uint16_t(u >> 16);
                std::memcpy(out.data() + 2 * i, &h, 2);
            }
            else
            {
                const half_t h = half_t(f);
                std::memcpy(out.data() + 2 * i, &h, 2);
            }
        }
        return out;
    }

    // The full problem of a case: TN, column-major, m x n x k, `batch` batches.
    struct ExtProblem
    {
        explicit ExtProblem(ExtCase const& c)
            : c(c)
            , batch(c.batch)
        {
            const bool batched = batch > 1;
            sa = batched ? k * m : 0, sb = batched ? k * n : 0, sd = batched ? m * n : 0;
            se      = m * n; // aux batch stride (Gemm needs at least m * n)
            biasLen = c.mode == HIPBLASLT_EPILOGUE_BGRADB ? n : m;
            a       = randomOf(c.typeAB, size_t(k * m * batch), 1, -0.5f, 0.5f);
            b       = randomOf(c.typeAB, size_t(k * n * batch), 2, -0.5f, 0.5f);
            cmat    = randomOf(c.typeD, size_t(m * n * batch), 3, -0.5f, 0.5f);
            bias    = randomOf(c.typeD, size_t(biasLen), 4, -1.f, 1.f);
            aux     = randomOf(c.typeD, size_t(se * batch), 5, -1.f, 1.f);
            alphaV  = randomOf(HIP_R_32F, size_t(m), 6, 0.5f, 1.5f);
            if(isMX(c.scaleAB))
            {
                // One E8M0 scale per 32 elements of K, K blocks padded to 4 (gfx1250), rows
                // outermost: scale A is m x kb per batch, scale B n x kb.
                const int64_t kb = (k / 32 + 3) / 4 * 4;
                scaleA.resize(size_t(m * kb * batch));
                scaleB.resize(size_t(n * kb * batch));
                for(size_t i = 0; i < scaleA.size(); i++)
                    scaleA[i] = uint8_t(125 + i % 5);
                for(size_t i = 0; i < scaleB.size(); i++)
                    scaleB[i] = uint8_t(126 + (i * 7) % 3);
            }
            else if(c.scaleAB == HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F)
            {
                scaleA = randomOf(HIP_R_32F, size_t(m), 7, 0.5f, 1.5f);
                scaleB = randomOf(HIP_R_32F, size_t(n), 8, 0.5f, 1.5f);
            }
            else if(c.scaleAB == HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
            {
                scaleA = randomOf(HIP_R_32F, 1, 9, 0.5f, 1.f);
                scaleB = randomOf(HIP_R_32F, 1, 10, 1.f, 2.f);
            }
            beta = isMX(c.scaleAB) ? 0.f : 0.5f;
        }

        GemmEpilogue epilogue() const
        {
            GemmEpilogue e;
            e.setMode(c.mode);
            if(hasAux(c.mode))
            {
                e.setAuxLeadingDimension(int(m));
                e.setAuxBatchStride(int(se));
            }
            if(c.scaleAB != kNoScale)
            {
                e.setScalingAType(static_cast<hipblasLtMatmulMatrixScale_t>(c.scaleAB));
                e.setScalingBType(static_cast<hipblasLtMatmulMatrixScale_t>(c.scaleAB));
            }
            return e;
        }

        size_t dBytes() const
        {
            return size_t(m * n * batch) * typeBits(c.typeD) / 8;
        }

        ExtCase              c;
        int64_t              m = 256, n = 192, k = 128, batch, sa, sb, sd, se, biasLen;
        std::vector<uint8_t> a, b, cmat, bias, aux, alphaV, scaleA, scaleB;
        float                alpha = 1.f, beta = 0.5f, scaleC = 0.75f, scaleD = 1.25f;
        half_t               alphaH = half_t(1.f), betaH = half_t(0.5f); // f16 compute
    };

    // One copy of every tensor of a problem on one device.
    struct ExtCopy
    {
        ExtCopy(int device, ExtProblem const& p)
        {
            auto put = [&](std::vector<uint8_t> const& host) -> void* {
                if(host.empty())
                    return nullptr;
                bufs.push_back(std::make_unique<DeviceBuf>(device, host.size(), host.data()));
                return bufs.back()->get();
            };
            a      = put(p.a);
            b      = put(p.b);
            c      = put(p.cmat);
            bias   = put(p.bias);
            aux    = put(p.aux);
            alphaV = put(p.alphaV);
            scaleA = put(p.scaleA);
            scaleB = put(p.scaleB);
            bufs.push_back(std::make_unique<DeviceBuf>(device, p.dBytes()));
            d = bufs.back()->get();
            std::vector<uint8_t> scalars(8);
            std::memcpy(scalars.data(), &p.scaleC, 4);
            std::memcpy(scalars.data() + 4, &p.scaleD, 4);
            scaleCD = put(scalars);
            bufs.push_back(std::make_unique<DeviceBuf>(device, 4));
            amax = bufs.back()->get();
        }

        // The GemmInputs of this copy; the input extras come from `extras` (shared or own).
        GemmInputs inputs(ExtProblem const& p, ExtCopy const& extras) const
        {
            GemmInputs in;
            in.setA(a);
            in.setB(b);
            in.setC(c);
            in.setD(d);
            // Host alpha and beta have the width of the compute type.
            const bool f16 = p.c.compute == HIPBLAS_COMPUTE_16F;
            in.setAlpha(f16 ? static_cast<const void*>(&p.alphaH) : &p.alpha);
            in.setBeta(f16 ? static_cast<const void*>(&p.betaH) : &p.beta);
            if(hasBias(p.c.mode))
                in.setBias(biasIsOutput(p.c.mode) ? bias : extras.bias);
            if(hasAux(p.c.mode))
                in.setAux(aux);
            if(p.c.alphaVec)
                in.setScaleAlphaVec(extras.alphaV);
            if(p.c.scaleAB != kNoScale)
            {
                in.setScaleA(extras.scaleA);
                in.setScaleB(extras.scaleB);
            }
            if(p.c.scaleCD)
            {
                in.setScaleC(extras.scaleCD);
                in.setScaleD(static_cast<char*>(extras.scaleCD) + 4);
            }
            if(p.c.amaxD)
                in.setAmaxD(amax);
            return in;
        }

        std::vector<std::unique_ptr<DeviceBuf>> bufs;
        void *a, *b, *c, *d, *bias, *aux, *alphaV, *scaleA, *scaleB, *scaleCD, *amax;
    };

    std::vector<uint8_t> download(int device, const void* p, size_t bytes)
    {
        std::vector<uint8_t> out(bytes);
        EXPECT_EQ(hipSetDevice(device), hipSuccess);
        EXPECT_EQ(hipMemcpy(out.data(), p, bytes, hipMemcpyDeviceToHost), hipSuccess);
        return out;
    }

    // The unsplit problem with Gemm on `copy`. False when there is no algorithm for it.
    bool runReference(ExtProblem const& p, hipblasLtHandle_t handle, int device, ExtCopy& copy)
    {
        const auto& c = p.c;
        EXPECT_EQ(hipSetDevice(device), hipSuccess);
        DeviceBuf       ws(device, Partitions::kWorkspace);
        Gemm            gemm(
            handle, HIPBLAS_OP_T, HIPBLAS_OP_N, c.typeAB, c.typeAB, c.typeD, c.typeD, c.compute);
        GemmEpilogue    epilogue = p.epilogue();
        GemmInputs      inputs   = copy.inputs(p, copy);
        GemmProblemType type(
            HIPBLAS_OP_T, HIPBLAS_OP_N, c.typeAB, c.typeAB, c.typeD, c.typeD, c.compute);
        EXPECT_EQ(gemm.setProblem(p.m,
                                  p.n,
                                  p.k,
                                  p.batch,
                                  p.k,
                                  p.k,
                                  p.m,
                                  p.m,
                                  p.sa,
                                  p.sb,
                                  p.sd,
                                  p.sd,
                                  epilogue,
                                  inputs,
                                  type),
                  HIPBLAS_STATUS_SUCCESS);
        GemmPreference pref;
        pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
        gemm.setMaxWorkspaceBytes(Partitions::kWorkspace);
        std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
        EXPECT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_SUCCESS);
        if(heuristic.empty())
            return false;
        hipStream_t stream = nullptr;
        EXPECT_EQ(hipStreamCreate(&stream), hipSuccess);
        EXPECT_EQ(gemm.initialize(heuristic[0].algo, ws.get(), false, stream),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(gemm.run(stream), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);
        EXPECT_EQ(hipStreamDestroy(stream), hipSuccess);
        return true;
    }

    // Counts the elements of `got` in partition slice [offset, offset + size) that differ from
    // `want`. A matrix is m x n per batch with leading dimension `ld` and batch stride `stride`.
    size_t badInSlice(hipDataType                 t,
                      std::vector<uint8_t> const& want,
                      std::vector<uint8_t> const& got,
                      ExtProblem const&           p,
                      int64_t                     ld,
                      int64_t                     stride,
                      int64_t                     offset,
                      int64_t                     size)
    {
        const SplitDim dim = p.c.dim;
        size_t         bad = 0;
        for(int64_t bb = 0; bb < p.batch; bb++)
            for(int64_t col = 0; col < p.n; col++)
                for(int64_t row = 0; row < p.m; row++)
                {
                    const int64_t at = dim == SplitDim::M ? row : dim == SplitDim::N ? col : bb;
                    if(at < offset || at >= offset + size)
                        continue;
                    const size_t i = size_t(row + col * ld + bb * stride);
                    const float  w = toFloat(t, want, i), h = toFloat(t, got, i);
                    bad += !(std::fabs(w - h) <= tolerance(t) * std::max(1.f, std::fabs(w)));
                }
        return bad;
    }

    class partitioned_gemm_ext_epilogue_multi_gpu : public ::testing::TestWithParam<ExtCase>
    {
    };
} // namespace

// Every partition computes its slice with the extra inputs and outputs of the case, and the
// result matches the unsplit Gemm: D, aux and a bias gradient in the slice, amaxD as the
// largest of the partitions' values.
TEST_P(partitioned_gemm_ext_epilogue_multi_gpu, MatchesGemm)
{
    SKIP_UNLESS_GFX1250();
    const auto    devs = hipblaslt_partitions::partitionDevices(2);
    const ExtCase c    = GetParam();
    if(devs[1] != devs[0])
    {
        ASSERT_EQ(hipSetDevice(devs[1]), hipSuccess);
        hipError_t e = hipDeviceEnablePeerAccess(devs[0], 0);
        if(e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled)
            GTEST_SKIP() << "no peer access from device " << devs[1] << " to device " << devs[0];
        static_cast<void>(hipGetLastError());
    }
    Partitions parts(devs);
    ExtProblem p(c);

    ExtCopy ref(devs[0], p);
    if(!runReference(p, parts.rawHandles()[0], devs[0], ref))
        GTEST_SKIP() << "no algorithm for the unsplit problem on this device";

    // One copy per partition; with `shared` the input extras are copy 0's.
    std::vector<std::unique_ptr<ExtCopy>> copies;
    for(int dev : devs)
        copies.push_back(std::make_unique<ExtCopy>(dev, p));
    std::vector<GemmInputs> inputs;
    for(auto const& copy : copies)
        inputs.push_back(copy->inputs(p, c.shared ? *copies[0] : *copy));

    PartitionedGemm gemm(parts.rawHandles(),
                         HIPBLAS_OP_T,
                         HIPBLAS_OP_N,
                         c.typeAB,
                         c.typeAB,
                         c.typeD,
                         c.typeD,
                         c.compute);
    ASSERT_EQ(gemm.setProblem(p.m,
                              p.n,
                              p.k,
                              p.batch,
                              p.k,
                              p.k,
                              p.m,
                              p.m,
                              p.sa,
                              p.sb,
                              p.sd,
                              p.sd,
                              c.dim,
                              p.epilogue(),
                              inputs),
              HIPBLAS_STATUS_SUCCESS);
    GemmPreference pref;
    pref.setMaxWorkspaceBytes(Partitions::kWorkspace);
    gemm.setMaxWorkspaceBytes(Partitions::kWorkspace);
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristic;
    ASSERT_EQ(gemm.algoGetHeuristic(1, pref, heuristic), HIPBLAS_STATUS_SUCCESS);
    if(heuristic.empty())
        GTEST_SKIP() << "no algorithm accepted by every partition";
    ASSERT_EQ(gemm.initialize(heuristic[0].algo, parts.workspaces(), false, parts.streams),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(gemm.run(parts.streams), HIPBLAS_STATUS_SUCCESS);
    parts.sync();

    const size_t auxBytes = p.aux.size();
    const auto   wantD    = download(devs[0], ref.d, p.dBytes());
    const auto   wantAux  = download(devs[0], ref.aux, auxBytes);
    const auto   wantBias = download(devs[0], ref.bias, p.bias.size());
    const auto   wantAmax = download(devs[0], ref.amax, 4);
    float        amax     = 0.f;
    for(size_t i = 0; i < 2; i++)
    {
        int64_t offset = 0, size = 0;
        ASSERT_EQ(gemm.getSlice(i, offset, size), HIPBLAS_STATUS_SUCCESS);
        // Partition i used the copy on its device (all copies are on one device in SPX mode,
        // where partition i uses copy i).
        ExtCopy const& own = *copies[i];
        EXPECT_EQ(
            badInSlice(
                c.typeD, wantD, download(devs[i], own.d, p.dBytes()), p, p.m, p.sd, offset, size),
            0u)
            << "D of partition " << i << ", slice [" << offset << ", " << offset + size << ")";
        if(auxIsOutput(c.mode))
            EXPECT_EQ(badInSlice(c.typeD,
                                 wantAux,
                                 download(devs[i], own.aux, auxBytes),
                                 p,
                                 p.m,
                                 p.se,
                                 offset,
                                 size),
                      0u)
                << "aux of partition " << i;
        if(biasIsOutput(c.mode))
        {
            const auto got = download(devs[i], own.bias, p.bias.size());
            size_t     bad = 0;
            for(int64_t j = offset; j < offset + size; j++)
            {
                const float w = toFloat(c.typeD, wantBias, j), h = toFloat(c.typeD, got, j);
                bad += !(std::fabs(w - h) <= 1e-2f * std::max(1.f, std::fabs(w)));
            }
            EXPECT_EQ(bad, 0u) << "bias gradient of partition " << i;
        }
        if(c.amaxD)
            amax = std::max(amax, toFloat(HIP_R_32F, download(devs[i], own.amax, 4), 0));
    }
    if(c.amaxD)
    {
        const float want = toFloat(HIP_R_32F, wantAmax, 0);
        EXPECT_NEAR(amax, want, 4e-3f * std::max(1.f, want)) << "largest amaxD of the partitions";
    }
}

// Every case uses a problem type the gfx1250 library has a kernel for (op T / op N). Not here,
// for want of one: vector scales with an f16 compute type, and scalar scales or amaxD with
// fp16 inputs.
INSTANTIATE_TEST_SUITE_P(
    partitioned_gemm_ext_epilogue_multi_gpu,
    partitioned_gemm_ext_epilogue_multi_gpu,
    ::testing::Values(
        ExtCase{"M_Bias", SplitDim::M, HIPBLASLT_EPILOGUE_BIAS},
        ExtCase{"N_Bias", SplitDim::N, HIPBLASLT_EPILOGUE_BIAS},
        ExtCase{"Batch_Bias",
                SplitDim::Batch,
                HIPBLASLT_EPILOGUE_BIAS,
                false,
                kNoScale,
                false,
                false,
                4},
        ExtCase{"M_BiasShared",
                SplitDim::M,
                HIPBLASLT_EPILOGUE_BIAS,
                false,
                kNoScale,
                false,
                false,
                1,
                true},
        ExtCase{"N_Relu", SplitDim::N, HIPBLASLT_EPILOGUE_RELU},
        ExtCase{"M_GeluAuxBias", SplitDim::M, HIPBLASLT_EPILOGUE_GELU_AUX_BIAS},
        ExtCase{"N_GeluAuxBias", SplitDim::N, HIPBLASLT_EPILOGUE_GELU_AUX_BIAS},
        ExtCase{"Batch_GeluAuxBias",
                SplitDim::Batch,
                HIPBLASLT_EPILOGUE_GELU_AUX_BIAS,
                false,
                kNoScale,
                false,
                false,
                4},
        ExtCase{"M_DGeluBGrad", SplitDim::M, HIPBLASLT_EPILOGUE_DGELU_BGRAD},
        ExtCase{"N_DGelu", SplitDim::N, HIPBLASLT_EPILOGUE_DGELU},
        ExtCase{"N_BGradB", SplitDim::N, HIPBLASLT_EPILOGUE_BGRADB},
        ExtCase{"M_AlphaVec", SplitDim::M, HIPBLASLT_EPILOGUE_DEFAULT, true},
        ExtCase{"N_AlphaVec", SplitDim::N, HIPBLASLT_EPILOGUE_DEFAULT, true},
        ExtCase{"Batch_AlphaVec",
                SplitDim::Batch,
                HIPBLASLT_EPILOGUE_DEFAULT,
                true,
                kNoScale,
                false,
                false,
                4},
        // Scalar scales with scaleC/scaleD: fp8 in and out (gfx1250 has them for fp8 only).
        ExtCase{"M_ScalarScales",
                SplitDim::M,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F,
                true,
                false,
                1,
                false,
                HIP_R_8F_E4M3,
                HIP_R_8F_E4M3},
        ExtCase{"N_ScalarScales",
                SplitDim::N,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F,
                true,
                false,
                1,
                false,
                HIP_R_8F_E4M3,
                HIP_R_8F_E4M3},
        // Vector scales: fp8 in, bf16 out, the only gfx1250 layout with them.
        ExtCase{"M_VectorScales",
                SplitDim::M,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F,
                false,
                false,
                1,
                false,
                HIP_R_8F_E4M3,
                HIP_R_16BF},
        ExtCase{"N_VectorScales",
                SplitDim::N,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F,
                false,
                false,
                1,
                false,
                HIP_R_8F_E4M3,
                HIP_R_16BF},
        ExtCase{"N_VectorScalesShared",
                SplitDim::N,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F,
                false,
                false,
                1,
                true,
                HIP_R_8F_E4M3,
                HIP_R_16BF},
        ExtCase{"Batch_VectorScales",
                SplitDim::Batch,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F,
                false,
                false,
                4,
                false,
                HIP_R_8F_E4M3,
                HIP_R_16BF},
        // amaxD: fp8 in and out (gfx1250 has it for fp8 outputs only).
        ExtCase{"M_AmaxD",
                SplitDim::M,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                kNoScale,
                false,
                true,
                1,
                false,
                HIP_R_8F_E4M3,
                HIP_R_8F_E4M3},
        ExtCase{"N_AmaxD",
                SplitDim::N,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                kNoScale,
                false,
                true,
                1,
                false,
                HIP_R_8F_E4M3,
                HIP_R_8F_E4M3},
        ExtCase{"Batch_AmaxD",
                SplitDim::Batch,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                kNoScale,
                false,
                true,
                4,
                false,
                HIP_R_8F_E4M3,
                HIP_R_8F_E4M3},
        // MX: shared scale tensors first, then a full copy per partition.
        ExtCase{"M_MXFP8_SharedScales",
                SplitDim::M,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
                false,
                false,
                1,
                true,
                HIP_R_8F_E4M3,
                HIP_R_16BF},
        ExtCase{"N_MXFP8_SharedScales",
                SplitDim::N,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
                false,
                false,
                1,
                true,
                HIP_R_8F_E4M3,
                HIP_R_16BF},
        ExtCase{"Batch_MXFP8_SharedScales",
                SplitDim::Batch,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
                false,
                false,
                2,
                true,
                HIP_R_8F_E4M3,
                HIP_R_16BF},
        ExtCase{"M_MXFP8",
                SplitDim::M,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
                false,
                false,
                1,
                false,
                HIP_R_8F_E4M3,
                HIP_R_16BF},
        ExtCase{"N_MXFP8",
                SplitDim::N,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
                false,
                false,
                1,
                false,
                HIP_R_8F_E4M3,
                HIP_R_16BF},
        ExtCase{"Batch_MXFP8",
                SplitDim::Batch,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
                false,
                false,
                2,
                false,
                HIP_R_8F_E4M3,
                HIP_R_16BF},
        ExtCase{"M_MXFP4_SharedScales",
                SplitDim::M,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
                false,
                false,
                1,
                true,
                HIP_R_4F_E2M1,
                HIP_R_16BF},
        ExtCase{"N_MXFP4",
                SplitDim::N,
                HIPBLASLT_EPILOGUE_DEFAULT,
                false,
                HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
                false,
                false,
                1,
                false,
                HIP_R_4F_E2M1,
                HIP_R_16BF},
        // An f16 compute type: scaleAlphaVec is widened to f32.
        ExtCase{"M_AlphaVec_Compute16F",
                SplitDim::M,
                HIPBLASLT_EPILOGUE_DEFAULT,
                true,
                kNoScale,
                false,
                false,
                1,
                false,
                HIP_R_16F,
                HIP_R_16F,
                HIPBLAS_COMPUTE_16F}),
    [](::testing::TestParamInfo<ExtCase> const& info) { return std::string(info.param.name); });

namespace
{
    // setProblem with the epilogue overload on two partitions on device 0, fp16 TN, kM x kN x kK.
    hipblasStatus_t setWithEpilogue(PartitionedGemm&               gemm,
                                    SplitDim                       dim,
                                    GemmEpilogue const&            epilogue,
                                    std::vector<GemmInputs> const& in,
                                    int64_t                        batch = 1)
    {
        const int64_t sa = batch > 1 ? kLda * kM : 0, sb = batch > 1 ? kLdb * kN : 0,
                      sd = batch > 1 ? kLdd * kN : 0;
        return gemm.setProblem(
            kM, kN, kK, batch, kLda, kLdb, kLdc, kLdd, sa, sb, sd, sd, dim, epilogue, in);
    }
} // namespace

// An extra pointer is set for every partition or for none; amaxD needs one pointer per
// partition, since each writes the amax of its own slice; scaleAux is refused, as by Gemm.
TEST(pre_checkin_partitioned_gemm_ext, ExtraPointersPerPartition)
{
    SKIP_UNLESS_GFX1250();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    DeviceBuf         amax(0, 64), bias(0, kM * 2);
    GemmEpilogue      epilogue;

    auto in = toGemmInputs(buffers.inputs());
    in[0].setAmaxD(amax.get());
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::N, epilogue, in), HIPBLAS_STATUS_INVALID_VALUE);
    in[1].setAmaxD(amax.get());
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::N, epilogue, in), HIPBLAS_STATUS_INVALID_VALUE);
    in[1].setAmaxD(static_cast<char*>(amax.get()) + 32);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::N, epilogue, in), HIPBLAS_STATUS_SUCCESS);

    epilogue.setMode(HIPBLASLT_EPILOGUE_BIAS);
    in = toGemmInputs(buffers.inputs());
    in[1].setBias(bias.get());
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::M, epilogue, in), HIPBLAS_STATUS_INVALID_VALUE);
    in[0].setBias(bias.get());
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::M, epilogue, in), HIPBLAS_STATUS_SUCCESS);

    in = toGemmInputs(buffers.inputs());
    for(auto& g : in)
        g.setScaleAux(amax.get());
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::N, GemmEpilogue(), in), HIPBLAS_STATUS_NOT_SUPPORTED);
}

// The combinations that a slice offset cannot express are refused before any partition sees
// them.
TEST(pre_checkin_partitioned_gemm_ext, RefusesWhatCannotBeSliced)
{
    SKIP_UNLESS_GFX1250();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    DeviceBuf         vec(0, 4096);
    auto              in = toGemmInputs(buffers.inputs());
    for(auto& g : in)
        g.setBias(vec.get());

    // A bias gradient is a sum over the dimension it does not run along.
    GemmEpilogue bgradb;
    bgradb.setMode(HIPBLASLT_EPILOGUE_BGRADB);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::M, bgradb, in), HIPBLAS_STATUS_NOT_SUPPORTED);
    GemmEpilogue dgeluBgrad;
    dgeluBgrad.setMode(HIPBLASLT_EPILOGUE_DGELU_BGRAD);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::N, dgeluBgrad, in), HIPBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::Batch, dgeluBgrad, in, 4),
              HIPBLAS_STATUS_NOT_SUPPORTED);

    in = toGemmInputs(buffers.inputs());
    for(auto& g : in)
    {
        g.setScaleA(vec.get());
        g.setScaleB(vec.get());
    }
    // An MX scale tensor cut along its rows with more than one batch.
    GemmEpilogue mx;
    mx.setScalingAType(HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    mx.setScalingBType(HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::M, mx, in, 2), HIPBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::N, mx, in, 2), HIPBLAS_STATUS_NOT_SUPPORTED);
    // ... or with K outermost (A not transposed).
    PartitionedGemm opN(parts.rawHandles(),
                        HIPBLAS_OP_N,
                        HIPBLAS_OP_N,
                        HIP_R_16F,
                        HIP_R_16F,
                        HIP_R_16F,
                        HIP_R_16F,
                        HIPBLAS_COMPUTE_32F);
    EXPECT_EQ(opN.setProblem(kM, kN, kK, 1, kM, kK, kLdc, kLdd, 0, 0, 0, 0, SplitDim::M, mx, in),
              HIPBLAS_STATUS_NOT_SUPPORTED);
    // 128x4 needs an order a PartitionedGemm cannot set, for every split; the 32x8 layout is
    // gfx950's.
    GemmEpilogue tiled;
    tiled.setScalingAType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT);
    tiled.setScalingBType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::M, tiled, in), HIPBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::N, tiled, in), HIPBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::Batch, tiled, in, 4), HIPBLAS_STATUS_NOT_SUPPORTED);
    GemmEpilogue gfx950;
    gfx950.setScalingAType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT);
    gfx950.setScalingBType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::Batch, gfx950, in, 4), HIPBLAS_STATUS_NOT_SUPPORTED);
    // The 32x32 A scale mode (with its 32x8 B) is refused for every split too.
    GemmEpilogue tile32x32;
    tile32x32.setScalingAType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT);
    tile32x32.setScalingBType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::M, tile32x32, in), HIPBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::N, tile32x32, in), HIPBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::Batch, tile32x32, in, 4),
              HIPBLAS_STATUS_NOT_SUPPORTED);
}

// A slice of an fp4 matrix starts on a whole byte: with A not transposed, an M split moves A by
// one element (4 bits) per row, so the first slice holds an even number of rows.
TEST(pre_checkin_partitioned_gemm_ext, SubByteSlicesStartOnAByte)
{
    SKIP_UNLESS_GFX1250();
    auto                    parts = onDeviceZero(2);
    PartitionedGemm         gemm(parts.rawHandles(),
                         HIPBLAS_OP_N,
                         HIPBLAS_OP_N,
                         HIP_R_4F_E2M1,
                         HIP_R_4F_E2M1,
                         HIP_R_16F,
                         HIP_R_16F,
                         HIPBLAS_COMPUTE_32F);
    constexpr int64_t       m = 250, n = 64, k = 128;
    DeviceBuf               a(0, m * k / 2), b(0, k * n / 2), d(0, m * n * 2);
    const float             alpha = 1.f, beta = 0.f;
    std::vector<GemmInputs> in(2);
    for(auto& g : in)
    {
        g.setA(a.get());
        g.setB(b.get());
        g.setC(d.get());
        g.setD(d.get());
        g.setAlpha(&alpha);
        g.setBeta(&beta);
    }
    const auto st = gemm.setProblem(m, n, k, 1, m, k, m, m, 0, 0, 0, 0, SplitDim::M, in);
    if(st == HIPBLAS_STATUS_NOT_SUPPORTED)
        GTEST_SKIP() << "Gemm refuses this fp4 problem on this device";
    ASSERT_EQ(st, HIPBLAS_STATUS_SUCCESS);
    int64_t offset = -1, size = -1;
    ASSERT_EQ(gemm.getSlice(0, offset, size), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(offset, 0);
    EXPECT_EQ(size % 2, 0);
    ASSERT_EQ(gemm.getSlice(1, offset, size), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(offset % 2, 0);
    EXPECT_EQ(offset + size, m);
}

// The aux leading dimension and batch stride default to m and m * n when left 0; smaller ones
// are rejected.
TEST(pre_checkin_partitioned_gemm_ext, AuxDimensionsDefaultToTheFullProblem)
{
    SKIP_UNLESS_GFX1250();
    auto              parts = onDeviceZero(2);
    auto              gemm  = makeGemm(parts);
    Operands          op;
    ReplicatedBuffers buffers(parts, op);
    DeviceBuf         aux(0, size_t(kM) * kN * 2 * 4), bias(0, kM * 2);
    auto              in = toGemmInputs(buffers.inputs());
    for(auto& g : in)
    {
        g.setAux(aux.get());
        g.setBias(bias.get());
    }
    GemmEpilogue epilogue;
    epilogue.setMode(HIPBLASLT_EPILOGUE_GELU_AUX_BIAS);
    for(SplitDim dim : {SplitDim::M, SplitDim::N})
        EXPECT_EQ(setWithEpilogue(gemm, dim, epilogue, in), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::Batch, epilogue, in, 4), HIPBLAS_STATUS_SUCCESS);

    epilogue.setAuxLeadingDimension(int(kM - 1));
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::N, epilogue, in), HIPBLAS_STATUS_INVALID_VALUE);
    epilogue.setAuxLeadingDimension(int(kM));
    epilogue.setAuxBatchStride(int(kM * kN - 1));
    EXPECT_EQ(setWithEpilogue(gemm, SplitDim::N, epilogue, in), HIPBLAS_STATUS_INVALID_VALUE);
}
