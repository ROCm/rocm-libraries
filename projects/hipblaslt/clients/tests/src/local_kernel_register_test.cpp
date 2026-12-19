// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// End-to-end tests of the local kernel registration C API, using shipped bf16 TN
// shards as payloads. A build with the option ON always produces such shards,
// so a missing payload is a failure, not a skip.

#include <gtest/gtest.h>

#include "local_kernel_test_common.hpp"

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#ifdef TENSILE_MSGPACK
#include <Tensile/msgpack/Loading.hpp>
#include <Tensile/msgpack/MessagePack.hpp>
#endif

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <tuple>
#include <unordered_map>

namespace
{
    using namespace local_kernel_test;

    struct ShardKernel
    {
        int         shippedIndex;
        std::string name;
        uint64_t    uid = 0;
    };

    // The shard's solutions in the order registration assigns their indices.
    std::vector<ShardKernel> shardKernels(std::string const& dat)
    {
        using Problem  = TensileLite::ContractionProblemGemm;
        using Solution = TensileLite::ContractionSolution;
        auto shard     = std::dynamic_pointer_cast<TensileLite::MasterSolutionLibrary<Problem>>(
            TensileLite::LoadLibraryFile<Problem, Solution>(dat));
        if(!shard)
            return {};
        shard->materializeAllSolutions();
        std::vector<ShardKernel> kernels;
        for(auto const& entry : shard->solutions)
            if(entry.second)
                kernels.push_back(
                    {entry.first, entry.second->KernelName(), entry.second->solutionUid});
        return kernels;
    }

    std::vector<std::string> kernelNames(std::vector<ShardKernel> const& kernels)
    {
        std::vector<std::string> names;
        for(auto const& kernel : kernels)
            if(std::find(names.begin(), names.end(), kernel.name) == names.end())
                names.push_back(kernel.name);
        return names;
    }

#ifdef TENSILE_MSGPACK
    enum class IndexedPayloadRecord
    {
        None,
        Malformed,
        IndexMismatch
    };

    // Use one real solution so a malformed second record cannot pass merely
    // because the entire payload was empty or incompatible with this device.
    bool writeIndexedPayload(std::string const&   source,
                             std::string const&   output,
                             IndexedPayloadRecord badRecord)
    {
        msgpack::object_handle document;
        if(!TensileLite::fileToMsgObject(source, document))
            return false;

        std::unordered_map<std::string, msgpack::object> top;
        TensileLite::Serialization::objectToMap(document.get(), top);
        msgpack::sbuffer solution;
        int64_t          index;
        if(top.count("solutions_blob"))
        {
            auto const table = top.at("solutions_index").as<std::vector<int64_t>>();
            if(table.empty())
                return false;
            index            = table[0];
            auto const& blob = top.at("solutions_blob").via.bin;
            solution.write(blob.ptr + table[1], table[2]);
        }
        else
        {
            auto const solutions = top.at("solutions").as<std::vector<msgpack::object>>();
            if(solutions.empty())
                return false;
            std::unordered_map<std::string, msgpack::object> fields;
            TensileLite::Serialization::objectToMap(solutions[0], fields);
            index = fields.at("index").as<int64_t>();
            msgpack::pack(solution, solutions[0]);
        }

        msgpack::sbuffer blob;
        blob.write(solution.data(), solution.size());
        std::vector<int64_t> table{index, 0, static_cast<int64_t>(solution.size())};
        if(badRecord != IndexedPayloadRecord::None)
        {
            auto const offset = blob.size();
            if(badRecord == IndexedPayloadRecord::Malformed)
                msgpack::pack(blob, 1); // A solution must be a map.
            else
                blob.write(solution.data(), solution.size()); // Retains the original index.
            table.insert(table.end(),
                         {index + 1,
                          static_cast<int64_t>(offset),
                          static_cast<int64_t>(blob.size() - offset)});
        }

        msgpack::sbuffer                  buffer;
        msgpack::packer<msgpack::sbuffer> packer(buffer);
        packer.pack_map(4);
        packer.pack(std::string("format_version"));
        packer.pack(2);
        packer.pack(std::string("solutions_index"));
        packer.pack(table);
        packer.pack(std::string("solutions_blob"));
        packer.pack_bin(static_cast<uint32_t>(blob.size()));
        packer.pack_bin_body(blob.data(), static_cast<uint32_t>(blob.size()));
        packer.pack(std::string("library"));
        packer.pack_map(2);
        packer.pack(std::string("type"));
        packer.pack(std::string("Single"));
        packer.pack(std::string("index"));
        packer.pack(index);
        std::ofstream file(output, std::ios::binary);
        file.write(buffer.data(), buffer.size());
        return static_cast<bool>(file);
    }
#endif

    std::vector<int>
        registerPayload(hipblasLtHandle_t handle, std::string const& dat, std::string const& co)
    {
        std::vector<int> indices(4096);
        int              numIndices = 0;
        if(hipblasLtLocalKernelRegister(handle,
                                        dat.c_str(),
                                        co.c_str(),
                                        indices.data(),
                                        static_cast<int>(indices.size()),
                                        &numIndices)
           != HIPBLAS_STATUS_SUCCESS)
            return {};
        indices.resize(std::min<size_t>(numIndices, indices.size()));
        return indices;
    }

    bool resolve(hipblasLtHandle_t                 handle,
                 Problem const&                    p,
                 int                               index,
                 hipblasLtMatmulHeuristicResult_t& out,
                 size_t&                           workspace)
    {
        return findUsableKernel(handle, p, {index}, out, workspace) == index;
    }

    // Two devices of one architecture, so a payload for one serves both.
    void expectNothingRegistered(hipblasLtHandle_t handle)
    {
        size_t registered = 123, selectable = 123;
        ASSERT_EQ(hipblasLtLocalKernelGetCounts(handle, &registered, &selectable),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(registered, 0u) << "nothing registered at start";
        ASSERT_EQ(selectable, 0u) << "nothing selectable at start";
    }
} // namespace

// Checks that:
//
//   1. A registered kernel can be run by index immediately.
//   2. Registering does not change heuristic selection.
//   3. Mapping an exact shape puts the kernel first, ahead of the shipped
//      library's choices in their original order, even though that shape was
//      already queried.
//   4. Other shapes are unaffected.
TEST(LocalKernelRegister, DISABLED_Worker)
{
    const std::vector<std::string> candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";

    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(handle);

    Problem p;
    ASSERT_EQ(buildProblem(p), HIPBLAS_STATUS_SUCCESS);

    const std::vector<int> shipped = topIndices(handle, p, 8);
    ASSERT_FALSE(shipped.empty());
    for(int idx : shipped)
        ASSERT_LT(idx, LOCAL_INDEX_BASE) << "only shipped kernels before registration";

    int  isLocal      = -1;
    auto shippedFirst = topResults(handle, p, 1);
    ASSERT_EQ(shippedFirst.size(), 1u);
    ASSERT_EQ(hipblasLtMatmulAlgoIsLocalKernel(&shippedFirst[0].algo, &isLocal),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(isLocal, 0) << "a shipped kernel is not reported as a local kernel";

    Registered r = registerUsable(handle, p, candidates);
    ASSERT_GE(r.index, 0) << "a registered kernel resolves by index and supports the problem";
    std::printf("using a kernel from %s\n",
                std::filesystem::path(r.stem).filename().string().c_str());

    size_t registered = 0, selectable = 0;
    ASSERT_EQ(hipblasLtLocalKernelGetCounts(handle, &registered, &selectable),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_GT(registered, 0u);
    EXPECT_EQ(selectable, 0u) << "registering alone makes nothing selectable";
    EXPECT_GE(r.index, LOCAL_INDEX_BASE);

    EXPECT_EQ(topIndices(handle, p, 8), shipped) << "registration should not change selection";

    ASSERT_EQ(hipblasLtMatmulAlgoIsLocalKernel(&r.result.algo, &isLocal), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(isLocal, 1) << "the registered kernel is reported as a local kernel";
    EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(handle, r.result.algo), 0u)
        << "a copy of a shipped payload keeps no UID: its UIDs are the shipped solutions'";
    EXPECT_EQ(r.result.algo.data[4] & 0x2, 0) << "so its algo stores none";
    EXPECT_EQ(algoIndex(r.result.algo), r.index) << "the algo round-trips its assigned index";
    runAndCheck(handle, p, r.result.algo, r.workspace);

    ASSERT_EQ(hipblasLtLocalKernelSetExactMatch(handle, r.index, M, N, 1, K),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipblasLtLocalKernelGetCounts(handle, &registered, &selectable),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(selectable, 1u);

    const std::vector<int> mapped = topIndices(handle, p, 8);
    ASSERT_GE(mapped.size(), std::min<size_t>(2, shipped.size() + 1));
    EXPECT_EQ(mapped[0], r.index) << "the mapped kernel should come first";
    EXPECT_EQ(std::count(mapped.begin(), mapped.end(), r.index), 1)
        << "the mapped kernel should appear once";
    EXPECT_TRUE(std::equal(mapped.begin() + 1, mapped.end(), shipped.begin()))
        << "the shipped choices should follow in their original order";

    auto best = topResults(handle, p, 1);
    ASSERT_EQ(best.size(), 1u);
    EXPECT_EQ(algoIndex(best[0].algo), r.index);
    runAndCheck(handle, p, best[0].algo, best[0].workspaceSize);

    Problem neighbour;
    ASSERT_EQ(buildProblem(neighbour, 32), HIPBLAS_STATUS_SUCCESS);
    const int other = topIndex(handle, neighbour);
    EXPECT_GE(other, 0) << "a neighbouring shape still resolves";
    EXPECT_LT(other, LOCAL_INDEX_BASE) << "an unmapped shape (M=32) should get a shipped kernel";

    EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(LocalKernelRegister, EndToEnd)
{
    EXPECT_EQ(runWorker("LocalKernelRegister.DISABLED_Worker"), 0)
        << "the registration worker failed; its output is above";
}

// matmulIsTuned() opens its match scope in libhipblaslt, while the master
// library that records an exact match runs in libtensilelite-host. A shape
// mapped to a local kernel is an exact match on any device, so it reads as
// tuned, also after an ordinary heuristic query of it.
TEST(LocalKernelRegister, DISABLED_MatmulIsTunedWorker)
{
    const std::vector<std::string> candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";

    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(handle);

    Problem p, neighbour;
    ASSERT_EQ(buildProblem(p), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(buildProblem(neighbour, 32), HIPBLAS_STATUS_SUCCESS);
    auto isTuned = [&](Problem const& q) {
        return hipblaslt_ext::matmulIsTuned(handle, q.desc, q.la, q.lb, q.lc, q.ld);
    };
    const int neighbourBefore = isTuned(neighbour);
    ASSERT_GE(neighbourBefore, 0);

    Registered r = registerUsable(handle, p, candidates);
    ASSERT_GE(r.index, 0) << "a registered kernel resolves by index and supports the problem";
    ASSERT_EQ(hipblasLtLocalKernelSetExactMatch(handle, r.index, M, N, 1, K),
              HIPBLAS_STATUS_SUCCESS);

    ASSERT_EQ(topIndex(handle, p), r.index) << "the heuristic query selects the mapped kernel";
    EXPECT_EQ(isTuned(p), 1) << "a shape mapped to a local kernel is an exact match";
    EXPECT_EQ(isTuned(neighbour), neighbourBefore) << "an unmapped shape is unaffected";

    EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(LocalKernelRegister, MatmulIsTuned)
{
    EXPECT_EQ(runWorker("LocalKernelRegister.DISABLED_MatmulIsTunedWorker"), 0)
        << "the matmulIsTuned worker failed; its output is above";
}

// Kernels from two payloads, mapped to two shapes, each selected for its own.
TEST(LocalKernelRegister, DISABLED_TwoShapesWorker)
{
    const std::vector<std::string> candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";

    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(handle);

    Problem small, large;
    ASSERT_EQ(buildProblem(small, 16), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(buildProblem(large, 64), HIPBLAS_STATUS_SUCCESS);
    ASSERT_GE(topIndex(handle, small), 0);
    ASSERT_GE(topIndex(handle, large), 0);

    Registered first = registerUsable(handle, small, candidates);
    ASSERT_GE(first.index, 0);
    Registered second = registerUsable(handle, large, candidates, first.stem);
    ASSERT_GE(second.index, 0);
    std::printf("payloads: %s and %s\n",
                std::filesystem::path(first.stem).filename().string().c_str(),
                std::filesystem::path(second.stem).filename().string().c_str());

    ASSERT_EQ(hipblasLtLocalKernelSetExactMatch(handle, first.index, small.m, N, 1, K),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipblasLtLocalKernelSetExactMatch(handle, second.index, large.m, N, 1, K),
              HIPBLAS_STATUS_SUCCESS);

    size_t registered = 0, selectable = 0;
    ASSERT_EQ(hipblasLtLocalKernelGetCounts(handle, &registered, &selectable),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(selectable, 2u);

    for(auto const* entry : {&small, &large})
    {
        const int expected = entry == &small ? first.index : second.index;
        auto      best     = topResults(handle, *entry, 1);
        ASSERT_EQ(best.size(), 1u);
        EXPECT_EQ(algoIndex(best[0].algo), expected) << "M=" << entry->m;
        runAndCheck(handle, *entry, best[0].algo, best[0].workspaceSize);
    }

    EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(LocalKernelRegister, TwoShapes)
{
    EXPECT_EQ(runWorker("LocalKernelRegister.DISABLED_TwoShapesWorker"), 0)
        << "the worker failed; its output is above";
}

// Registered and mapped through a handle on device 0, then selected and run
// through a handle on device 1, which has never loaded the code object.
TEST(LocalKernelRegister, DISABLED_TwoDevicesWorker)
{
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    const std::vector<std::string> candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";

    hipblasLtHandle_t first;
    ASSERT_EQ(hipblasLtCreate(&first), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(first);

    Problem p;
    ASSERT_EQ(buildProblem(p), HIPBLAS_STATUS_SUCCESS);
    Registered r = registerUsable(first, p, candidates);
    ASSERT_GE(r.index, 0);
    ASSERT_EQ(hipblasLtLocalKernelSetExactMatch(first, r.index, M, N, 1, K),
              HIPBLAS_STATUS_SUCCESS);

    ASSERT_EQ(hipSetDevice(1), hipSuccess);
    hipblasLtHandle_t second;
    ASSERT_EQ(hipblasLtCreate(&second), HIPBLAS_STATUS_SUCCESS);

    auto best = topResults(second, p, 1);
    ASSERT_EQ(best.size(), 1u);
    EXPECT_EQ(algoIndex(best[0].algo), r.index) << "selection is shared by every device";
    runAndCheck(second, p, best[0].algo, best[0].workspaceSize);

    EXPECT_EQ(hipblasLtDestroy(second), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    EXPECT_EQ(hipblasLtDestroy(first), HIPBLAS_STATUS_SUCCESS);
}

TEST(LocalKernelRegister, TwoDevices)
{
    if(!haveTwoMatchingDevices())
        GTEST_SKIP() << "needs two devices of the same architecture";

    EXPECT_EQ(runWorker("LocalKernelRegister.DISABLED_TwoDevicesWorker"), 0)
        << "the worker failed; its output is above";
}

// Registered through a handle on device 0 while device 1 is current. The code
// object is loaded for the handle's device, so the kernel runs there, and the
// caller's device is left current.
TEST(LocalKernelRegister, DISABLED_OtherDeviceCurrentWorker)
{
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    const std::vector<std::string> candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";

    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(handle);

    Problem p;
    ASSERT_EQ(buildProblem(p), HIPBLAS_STATUS_SUCCESS);

    Registered r;
    for(auto const& stem : candidates)
    {
        ASSERT_EQ(hipSetDevice(1), hipSuccess);
        const auto indices = registerPayload(handle, stem + ".dat", stem + ".co");
        int        current = -1;
        ASSERT_EQ(hipGetDevice(&current), hipSuccess);
        EXPECT_EQ(current, 1) << "registration leaves the caller's device current";
        ASSERT_EQ(hipSetDevice(0), hipSuccess);
        ASSERT_FALSE(indices.empty()) << stem;

        r.index = findUsableKernel(handle, p, indices, r.result, r.workspace);
        if(r.index >= 0)
            break;
    }
    ASSERT_GE(r.index, 0) << "no payload holds a kernel for this problem";
    runAndCheck(handle, p, r.result.algo, r.workspace);

    EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(LocalKernelRegister, RegistersOnTheHandlesDevice)
{
    if(!haveTwoMatchingDevices())
        GTEST_SKIP() << "needs two devices of the same architecture";

    EXPECT_EQ(runWorker("LocalKernelRegister.DISABLED_OtherDeviceCurrentWorker"), 0)
        << "the worker failed; its output is above";
}

TEST(LocalKernelRegister, DISABLED_ForeignProcessorMetadataWorker)
{
    using namespace TensileLite;

    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(handle);

    int             device = 0;
    hipDeviceProp_t prop;
    ASSERT_EQ(hipGetDevice(&device), hipSuccess);
    ASSERT_EQ(hipGetDeviceProperties(&prop, device), hipSuccess);
    auto foreign = std::string(prop.gcnArchName).rfind("gfx950", 0) == 0
                       ? AMDGPU::Processor::gfx942
                       : AMDGPU::Processor::gfx950;

    // Name lookup needs only metadata, so this registers a solution for a
    // different processor without requiring another device or code object.
    auto solution               = std::make_shared<ContractionSolution>();
    solution->index             = -1;
    solution->kernelName        = "ForeignKernel";
    solution->solutionName      = "ForeignSolution";
    solution->hardwarePredicate = std::make_shared<Predicates::True<Hardware>>();
    ASSERT_TRUE(pinToProcessor(*solution, foreign));
    auto indices = globalLocalKernelLibrary<ContractionProblemGemm>()->addSolutions({solution});
    ASSERT_EQ(indices.size(), 1u);

    hipblasLtMatmulAlgo_t algo{};
    std::memcpy(algo.data, &indices[0], sizeof(indices[0]));
    EXPECT_TRUE(hipblaslt_ext::getKernelNameFromAlgo(handle, algo).empty());
    EXPECT_TRUE(hipblaslt_ext::getSolutionNameFromAlgo(handle, algo).empty());
    EXPECT_EQ(hipblasLtLocalKernelSetExactMatch(handle, indices[0], 16, 16, 1, 16),
              HIPBLAS_STATUS_INVALID_VALUE);
    size_t selectable = 123;
    EXPECT_EQ(hipblasLtLocalKernelGetCounts(handle, nullptr, &selectable), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(selectable, 0u) << "a rejected index must not publish a mapping";
    EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(LocalKernelRegister, ForeignProcessorMetadata)
{
    EXPECT_EQ(runWorker("LocalKernelRegister.DISABLED_ForeignProcessorMetadataWorker"), 0)
        << "the worker failed; its output is above";
}

// Payloads with a bad shard or code object are refused cleanly: nothing is
// registered and the shipped kernel already in use still runs.
TEST(LocalKernelRegister, DISABLED_BadPayloadsWorker)
{
    const std::vector<std::string> candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";

    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(handle);

    Problem p;
    ASSERT_EQ(buildProblem(p), HIPBLAS_STATUS_SUCCESS);
    auto shipped = topResults(handle, p, 1);
    ASSERT_EQ(shipped.size(), 1u);
    runAndCheck(handle, p, shipped[0].algo, shipped[0].workspaceSize);

    const std::string dat   = candidates[0] + ".dat";
    const auto        names = kernelNames(shardKernels(dat));
    ASSERT_FALSE(names.empty());

    ScratchDir        scratch;
    const std::string truncated = scratch.file("truncated.co");
    ASSERT_TRUE(writeTruncatedCopy(candidates[0] + ".co", truncated));
    const std::string wrongArch = scratch.file("wrong_arch.co");
    const std::string unrelated = scratch.file("unrelated.co");
    ASSERT_TRUE(compileCodeObject(standInKernels(names), otherArch(), wrongArch));
    ASSERT_TRUE(
        compileCodeObject(standInKernels({"NotAKernelOfThisShard"}), deviceArch(), unrelated));

    // {"solutions": 1}: valid msgpack, but msgpack throws converting the 1.
    const std::string mistyped   = scratch.file("mistyped.dat");
    const std::string notMsgpack = scratch.file("not_msgpack.dat");
    {
        const unsigned char bytes[]
            = {0x81, 0xa9, 's', 'o', 'l', 'u', 't', 'i', 'o', 'n', 's', 0x01};
        std::ofstream(mistyped, std::ios::binary)
            .write(reinterpret_cast<char const*>(bytes), sizeof(bytes));
        std::ofstream(notMsgpack, std::ios::binary) << "not a shard";
    }

    const std::string co = candidates[0] + ".co";

    std::vector<std::tuple<char const*, std::string, std::string>> cases = {
        {"a truncated code object", dat, truncated},
        {"a code object for another architecture", dat, wrongArch},
        {"a code object without the shard's kernels", dat, unrelated},
        {"a shard with a field of the wrong type", mistyped, co},
        {"a shard that is not msgpack", notMsgpack, co},
    };

    for(auto const& [what, shard, code] : cases)
    {
        int numIndices = -1;
        EXPECT_EQ(hipblasLtLocalKernelRegister(
                      handle, shard.c_str(), code.c_str(), nullptr, 0, &numIndices),
                  HIPBLAS_STATUS_INVALID_VALUE)
            << what;
        EXPECT_EQ(numIndices, 0) << what;

        size_t registered = 123;
        ASSERT_EQ(hipblasLtLocalKernelGetCounts(handle, &registered, nullptr),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(registered, 0u) << what;

        SCOPED_TRACE(std::string("the shipped kernel after ") + what);
        runAndCheck(handle, p, shipped[0].algo, shipped[0].workspaceSize);
    }

    EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(LocalKernelRegister, RejectsBadPayloads)
{
    EXPECT_EQ(runWorker("LocalKernelRegister.DISABLED_BadPayloadsWorker"), 0)
        << "the worker failed; its output is above";
}

#ifdef TENSILE_MSGPACK
TEST(LocalKernelRegister, DISABLED_IndexedPayloadWorker)
{
    auto const candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";
    auto const dat = candidates[0] + ".dat";
    auto const co  = candidates[0] + ".co";
    ScratchDir scratch;

    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(handle);
    for(auto record : {IndexedPayloadRecord::Malformed, IndexedPayloadRecord::IndexMismatch})
    {
        SCOPED_TRACE(static_cast<int>(record));
        auto const path = scratch.file("bad_indexed.dat");
        ASSERT_TRUE(writeIndexedPayload(dat, path, record));
        int numIndices = -1;
        EXPECT_EQ(
            hipblasLtLocalKernelRegister(handle, path.c_str(), co.c_str(), nullptr, 0, &numIndices),
            HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(numIndices, 0);
        expectNothingRegistered(handle);
    }

    auto const valid = scratch.file("valid_indexed.dat");
    ASSERT_TRUE(writeIndexedPayload(dat, valid, IndexedPayloadRecord::None));
    int numIndices = 0;
    int index      = -1;
    EXPECT_EQ(
        hipblasLtLocalKernelRegister(handle, valid.c_str(), co.c_str(), &index, 1, &numIndices),
        HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(numIndices, 1);
    size_t registered = 0;
    ASSERT_EQ(hipblasLtLocalKernelGetCounts(handle, &registered, nullptr), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(registered, 1u);
    EXPECT_EQ(hipblasLtLocalKernelSetExactMatch(handle, index, 16, 16, 1, 16),
              HIPBLAS_STATUS_SUCCESS);
    size_t selectable = 0;
    EXPECT_EQ(hipblasLtLocalKernelGetCounts(handle, nullptr, &selectable), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(selectable, 1u);
    EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(LocalKernelRegister, RejectsIncompleteIndexedPayloads)
{
    EXPECT_EQ(runWorker("LocalKernelRegister.DISABLED_IndexedPayloadWorker"), 0)
        << "the worker failed; its output is above";
}

// A payload whose library file gives its solutions UIDs of their own keeps
// them: the algo stores the UID, getUidFromAlgo reports it with or without
// that copy, and getAlgosFromUid finds the local kernel by it and runs it. A
// copy of the shipped payload registered beside it keeps no UID, so the
// shipped UID still names the shipped solution.
TEST(LocalKernelRegister, DISABLED_PayloadUidWorker)
{
    auto const candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";

    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(handle);
    exitIfNoUidMap(handle);

    std::vector<hipblasLtMatmulHeuristicResult_t> found;
    Problem                                       p;
    ASSERT_EQ(buildProblem(p), HIPBLAS_STATUS_SUCCESS);
    ScratchDir scratch;
    for(auto const& stem : candidates)
    {
        auto const dat  = scratch.file(std::filesystem::path(stem).filename().string() + ".dat");
        auto const uids = writePayloadWithFreshUids(stem + ".dat", dat);
        ASSERT_FALSE(uids.empty()) << "cannot rewrite " << stem;
        auto const indices = registerPayload(handle, dat, stem + ".co");
        ASSERT_EQ(indices.size(), uids.size());

        hipblasLtMatmulHeuristicResult_t result{};
        size_t                           workspace = 0;
        const int index = findUsableKernel(handle, p, indices, result, workspace);
        if(index < 0)
            continue;
        const size_t   at  = std::find(indices.begin(), indices.end(), index) - indices.begin();
        const uint64_t uid = uids[at];

        EXPECT_EQ(result.algo.data[4] & 0x2, 0x2) << "the algo stores the payload's UID";
        EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(handle, result.algo), uid);
        hipblasLtMatmulAlgo_t indexOnly{};
        std::memcpy(indexOnly.data, result.algo.data, sizeof(int));
        EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(handle, indexOnly), uid)
            << "an algo that stores no UID looks it up from its index";

        ASSERT_EQ(hipblaslt_ext::getAlgosFromUid(handle, {uid}, found), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(found.size(), 1u);
        EXPECT_EQ(algoIndex(found[0].algo), index) << "the UID names the local kernel";
        float  alpha = 1.0f, beta = 0.0f;
        size_t needed = 0;
        ASSERT_EQ(hipblaslt_ext::matmulIsAlgoSupported(
                      handle, p.desc, &alpha, p.la, p.lb, &beta, p.lc, p.ld, found[0].algo, needed),
                  HIPBLAS_STATUS_SUCCESS);
        runAndCheck(handle, p, found[0].algo, needed);

        auto const shipped = shardKernels(stem + ".dat");
        auto const copy    = registerPayload(handle, stem + ".dat", stem + ".co");
        ASSERT_EQ(copy.size(), indices.size());
        ASSERT_EQ(shipped.size(), indices.size());
        hipblasLtMatmulHeuristicResult_t copied{};
        ASSERT_TRUE(resolve(handle, p, copy[at], copied, needed));
        EXPECT_EQ(copied.algo.data[4] & 0x2, 0) << "a copy of a shipped payload keeps no UID";
        EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(handle, copied.algo), 0u);

        ASSERT_NE(shipped[at].uid, 0u) << "a shipped solution has a UID";
        ASSERT_EQ(hipblaslt_ext::getAlgosFromUid(handle, {shipped[at].uid}, found),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(found.size(), 1u);
        EXPECT_EQ(algoIndex(found[0].algo), shipped[at].shippedIndex)
            << "the shipped UID still names the shipped solution";

        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        return;
    }
    FAIL() << "no payload holds a kernel that serves the problem";
}

TEST(LocalKernelRegister, PayloadKeepsItsOwnUid)
{
    const int status = runWorker("LocalKernelRegister.DISABLED_PayloadUidWorker");
    LOCAL_KERNEL_SKIP_WITHOUT_UID_MAP(status);
    EXPECT_EQ(status, 0) << "the worker failed; its output is above";
}
#endif

// A kernel runs from the code object it was registered with, even when a
// shipped kernel and an earlier registered kernel have the same name. The
// replacement here is an empty kernel, so D does not get the product, even
// where a shipped helper kernel reduces the (zeroed) workspace into D.
TEST(LocalKernelRegister, DISABLED_OwnCodeObjectWorker)
{
    const std::vector<std::string> candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";

    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(handle);

    Problem p;
    ASSERT_EQ(buildProblem(p), HIPBLAS_STATUS_SUCCESS);

    std::string                      stem;
    std::vector<int>                 original;
    size_t                           position = 0;
    hipblasLtMatmulHeuristicResult_t originalResult{};
    size_t                           originalWs = 0;
    for(auto const& candidate : candidates)
    {
        original = registerPayload(handle, candidate + ".dat", candidate + ".co");
        ASSERT_FALSE(original.empty()) << candidate;
        int idx = findUsableKernel(handle, p, original, originalResult, originalWs);
        if(idx >= 0)
        {
            stem     = candidate;
            position = std::find(original.begin(), original.end(), idx) - original.begin();
            break;
        }
    }
    ASSERT_FALSE(stem.empty()) << "no payload holds a kernel for this problem";

    const auto kernels = shardKernels(stem + ".dat");
    ASSERT_EQ(kernels.size(), original.size());
    const std::string name = kernels[position].name;
    EXPECT_EQ(hipblaslt_ext::getKernelNameFromAlgo(handle, originalResult.algo), name);

    hipblasLtMatmulHeuristicResult_t shippedResult{};
    size_t                           shippedWs = 0;
    ASSERT_TRUE(resolve(handle, p, kernels[position].shippedIndex, shippedResult, shippedWs))
        << "the shipped kernel of the same name";
    runAndCheck(handle, p, shippedResult.algo, shippedWs);
    runAndCheck(handle, p, originalResult.algo, originalWs);

    ScratchDir        scratch;
    const std::string standIn = scratch.file("stand_in.co");
    ASSERT_TRUE(compileCodeObject(standInKernels(kernelNames(kernels)), deviceArch(), standIn));
    const auto replaced = registerPayload(handle, stem + ".dat", standIn);
    ASSERT_EQ(replaced.size(), original.size());

    hipblasLtMatmulHeuristicResult_t replacedResult{};
    size_t                           replacedWs = 0;
    ASSERT_TRUE(resolve(handle, p, replaced[position], replacedResult, replacedWs));
    EXPECT_EQ(hipblaslt_ext::getKernelNameFromAlgo(handle, replacedResult.algo), name);

    std::vector<uint16_t> d;
    runMatmul(handle, p, replacedResult.algo, replacedWs, d);
    ASSERT_FALSE(d.empty());
    EXPECT_FALSE(allEqualK(d)) << "the replacement ran another module's kernel of the same name";

    runAndCheck(handle, p, originalResult.algo, originalWs);
    runAndCheck(handle, p, shippedResult.algo, shippedWs);

    EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(LocalKernelRegister, KernelsRunFromTheirOwnCodeObject)
{
    EXPECT_EQ(runWorker("LocalKernelRegister.DISABLED_OwnCodeObjectWorker"), 0)
        << "the worker failed; its output is above";
}

// One thread keeps running a shipped kernel while another registers bad and
// good payloads.
TEST(LocalKernelRegister, DISABLED_RegisterWhileLaunchingWorker)
{
    const std::vector<std::string> candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";

    int device = 0;
    ASSERT_EQ(hipGetDevice(&device), hipSuccess);
    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    expectNothingRegistered(handle);

    Problem p;
    ASSERT_EQ(buildProblem(p), HIPBLAS_STATUS_SUCCESS);
    auto shipped = topResults(handle, p, 1);
    ASSERT_EQ(shipped.size(), 1u);

    const std::string dat = candidates[0] + ".dat";
    ScratchDir        scratch;
    const std::string truncated = scratch.file("truncated.co");
    ASSERT_TRUE(writeTruncatedCopy(candidates[0] + ".co", truncated));
    const std::string wrongArch = scratch.file("wrong_arch.co");
    ASSERT_TRUE(
        compileCodeObject(standInKernels(kernelNames(shardKernels(dat))), otherArch(), wrongArch));
    std::vector<std::string> bad = {truncated, wrongArch};

    std::atomic<bool> done{false};
    std::atomic<int>  launches{0};
    std::thread       launcher([&]() {
        ASSERT_EQ(hipSetDevice(device), hipSuccess);
        hipblasLtHandle_t own;
        ASSERT_EQ(hipblasLtCreate(&own), HIPBLAS_STATUS_SUCCESS);
        while(!done.load() || launches.load() < 10)
        {
            runAndCheck(own, p, shipped[0].algo, shipped[0].workspaceSize);
            if(::testing::Test::HasFailure())
                break;
            ++launches;
        }
        EXPECT_EQ(hipblasLtDestroy(own), HIPBLAS_STATUS_SUCCESS);
    });
    struct StopLauncher
    {
        std::atomic<bool>& done;
        std::thread&       launcher;

        ~StopLauncher()
        {
            done.store(true);
            if(launcher.joinable())
                launcher.join();
        }
    } stopLauncher{done, launcher};

    for(int i = 0; i < 20; i++)
    {
        for(auto const& co : bad)
        {
            int numIndices = -1;
            EXPECT_EQ(hipblasLtLocalKernelRegister(
                          handle, dat.c_str(), co.c_str(), nullptr, 0, &numIndices),
                      HIPBLAS_STATUS_INVALID_VALUE)
                << co;
        }
    }
    Registered r = registerUsable(handle, p, candidates);
    ASSERT_GE(r.index, 0);
    runAndCheck(handle, p, r.result.algo, r.workspace);

    done.store(true);
    launcher.join();
    EXPECT_GE(launches.load(), 10);

    EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(LocalKernelRegister, RegisterWhileLaunching)
{
    EXPECT_EQ(runWorker("LocalKernelRegister.DISABLED_RegisterWhileLaunchingWorker"), 0)
        << "the worker failed; its output is above";
}

// None of these register anything, so they run in this process.
TEST(LocalKernelRegister, RejectsInvalidArguments)
{
    hipblasLtHandle_t handle;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

    const std::string missing    = "/nonexistent/local_kernel_payload";
    int               numIndices = -1;
    EXPECT_EQ(
        hipblasLtLocalKernelRegister(
            handle, (missing + ".dat").c_str(), (missing + ".co").c_str(), nullptr, 0, &numIndices),
        HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(numIndices, 0);

    const std::vector<std::string> candidates = candidatePayloads();
    ASSERT_FALSE(candidates.empty()) << "no payload shard in this build's library";
    EXPECT_EQ(hipblasLtLocalKernelRegister(handle,
                                           (candidates[0] + ".dat").c_str(),
                                           (missing + ".co").c_str(),
                                           nullptr,
                                           0,
                                           &numIndices),
              HIPBLAS_STATUS_INVALID_VALUE)
        << "a missing code object is refused before anything is registered";

    EXPECT_EQ(hipblasLtLocalKernelSetExactMatch(handle, 0, M, N, 1, K),
              HIPBLAS_STATUS_INVALID_VALUE)
        << "a shipped index cannot be mapped";
    EXPECT_EQ(hipblasLtLocalKernelSetExactMatch(handle, INT32_MAX, M, N, 1, K),
              HIPBLAS_STATUS_INVALID_VALUE)
        << "an unregistered local kernel index cannot be mapped";

    int isLocal = 0;
    EXPECT_EQ(hipblasLtMatmulAlgoIsLocalKernel(nullptr, &isLocal), HIPBLAS_STATUS_INVALID_VALUE);

    size_t registered = 123;
    ASSERT_EQ(hipblasLtLocalKernelGetCounts(handle, &registered, nullptr), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(registered, 0u) << "a refused registration leaves nothing behind";

    EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}
