// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Tests for the `externals` key: a library entry that names a solution held by
// another logic file. The stub's leaf runs the target through the master the
// caller queries, and skips the target's hardware predicate because the stub's
// own file already chose the hardware.

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <unistd.h>

#include <msgpack.hpp>
#include <zlib.h>

#include <Tensile/CachingLibrary.hpp>
#include <Tensile/ContractionLibrary.hpp>
#include <Tensile/ContractionProblemProperties.hpp>
#include <Tensile/MapLibrary.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/PlaceholderLibrary.hpp>
#include <Tensile/Predicates.hpp>
#include <Tensile/SingleSolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/msgpack/MessagePack.hpp>
#include <Tensile/msgpack/Writing.hpp>

#include "FallbackTestUtils.hpp"
#include "TestData.hpp"

namespace fs = std::filesystem;

using namespace TensileLite;

namespace
{
    using Gemm    = ContractionProblemGemm;
    using Master  = MasterSolutionLibrary<Gemm, ContractionSolution>;
    using Caching = CachingLibrary<Gemm, ContractionSolution>;
    using Holder  = PlaceholderLibrary<Gemm, ContractionSolution>;
    using Single  = SingleSolutionLibrary<Gemm, ContractionSolution>;
    using Object  = std::unordered_map<std::string, msgpack::object>;

    constexpr int         kStubIndex   = 1 << 20;
    constexpr const char* kArch        = "gfx9999";
    constexpr const char* kTargetShard = "TensileLibrary_target_gfx9999";
    constexpr const char* kStubShard   = "TensileLibrary_stub_gfx9999";

    fs::path legacyFixture()
    {
        return TestData::Instance().file("KernelsLite.dat");
    }

    std::vector<uint8_t> readFile(fs::path const& path)
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if(!in.good())
            return {};
        std::vector<uint8_t> bytes(static_cast<size_t>(in.tellg()));
        in.seekg(0);
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        return bytes;
    }

    void writeFile(fs::path const& path, std::vector<uint8_t> const& bytes)
    {
        std::ofstream out(path, std::ios::binary);
        ASSERT_TRUE(out.good()) << "cannot open " << path;
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        ASSERT_TRUE(out.good()) << "write failed for " << path;
    }

    std::vector<uint8_t> deflateBytes(std::vector<uint8_t> const& raw)
    {
        uLongf               bound = compressBound(static_cast<uLong>(raw.size()));
        std::vector<uint8_t> out(bound);
        uLongf               outSize = bound;
        EXPECT_EQ(compress2(out.data(),
                            &outSize,
                            raw.data(),
                            static_cast<uLong>(raw.size()),
                            Z_BEST_COMPRESSION),
                  Z_OK);
        out.resize(outSize);
        return out;
    }

    void packSingle(msgpack::packer<msgpack::sbuffer>& packer, int index)
    {
        packer.pack_map(2);
        packer.pack(std::string("type"));
        packer.pack(std::string("Single"));
        packer.pack(std::string("index"));
        packer.pack(index);
    }

    /// A library document with the given solutions and externals whose tree is
    /// one Single leaf naming `leafIndex`.
    std::vector<uint8_t> libraryWithExternals(msgpack::object const*      solutions,
                                              std::vector<int64_t> const& externals,
                                              int                         leafIndex)
    {
        msgpack::sbuffer                  buffer;
        msgpack::packer<msgpack::sbuffer> packer(buffer);
        packer.pack_map(3);
        packer.pack(std::string("solutions"));
        if(solutions)
            packer.pack(*solutions);
        else
            packer.pack_array(0);
        packer.pack(std::string("externals"));
        packer.pack(externals);
        packer.pack(std::string("library"));
        packSingle(packer, leafIndex);
        return std::vector<uint8_t>(buffer.data(), buffer.data() + buffer.size());
    }

    Single* leafOf(SolutionLibrary<Gemm, ContractionSolution>* tree)
    {
        if(auto* caching = dynamic_cast<Caching*>(tree))
            tree = caching->library().get();
        return dynamic_cast<Single*>(tree);
    }

    /// Give `solution` the GEMM type of `problem` and a hardware predicate that
    /// rejects every device, so only a stub can make it run.
    void typeForOtherHardware(ContractionSolution& solution, Gemm const& problem)
    {
        auto& type                 = solution.problemType;
        type.transA                = problem.transA();
        type.transB                = problem.transB();
        type.aType                 = problem.a().dataType();
        type.bType                 = problem.b().dataType();
        type.cType                 = problem.c().dataType();
        type.dType                 = problem.d().dataType();
        type.computeType           = problem.computeType();
        type.groupedGemm           = problem.groupedGemm();
        type.mxBlockA              = problem.mxBlockA();
        type.mxBlockB              = problem.mxBlockB();
        type.mxBlockFreeA          = problem.mxBlockFreeA();
        type.mxBlockFreeB          = problem.mxBlockFreeB();
        type.fusedA2A              = problem.fusedA2A();
        solution.hardwarePredicate = std::make_shared<Predicates::False<Hardware>>();
    }

    /// A gfx950 device with chip ID 75a0 and all its compute units.
    AMDGPU testDevice()
    {
        return TensileLite::testing::makeDevice(
            0x75a0, TensileLite::testing::_SPX_CU, "gfx950-75a0");
    }

    struct ExternalSolutionTest : public ::testing::Test
    {
        fs::path               tmpDir;
        std::vector<uint8_t>   fixtureBytes;
        msgpack::object_handle fixture;
        Object                 fixtureTop;
        int                    targetIndex = -1;

        void SetUp() override
        {
            tmpDir = fs::temp_directory_path()
                     / fs::path("hipblaslt-external-"
                                + std::to_string(static_cast<long long>(getpid())) + "-"
                                + ::testing::UnitTest::GetInstance()->current_test_info()->name());
            fs::create_directories(tmpDir);

            fixtureBytes = readFile(legacyFixture());
            if(fixtureBytes.empty())
                GTEST_SKIP() << "no legacy library fixture at " << legacyFixture();
            auto  legacy = LoadLibraryData<Gemm, ContractionSolution>(fixtureBytes);
            auto* master = dynamic_cast<Master*>(legacy.get());
            if(!master || master->solutions.empty())
                GTEST_SKIP() << legacyFixture() << " does not load";
            targetIndex = master->solutions.begin()->first;

            fixture = msgpack::unpack(reinterpret_cast<const char*>(fixtureBytes.data()),
                                      fixtureBytes.size());
            Serialization::objectToMap(fixture.get(), fixtureTop);
        }

        void TearDown() override
        {
            std::error_code ec;
            fs::remove_all(tmpDir, ec);
        }

        /// The fixture's solutions plus one stub for `targetIndex`, under a
        /// tree that is the stub's leaf.
        std::vector<uint8_t> selfContained(std::vector<int64_t> const& externals) const
        {
            return libraryWithExternals(&fixtureTop.at("solutions"), externals, kStubIndex);
        }

        std::shared_ptr<Master> load(std::vector<uint8_t> const& bytes) const
        {
            return std::dynamic_pointer_cast<Master>(
                LoadLibraryData<Gemm, ContractionSolution>(bytes));
        }

        /// The shipped lazy layout: a master whose tree is a placeholder, the
        /// stub in one shard, and the target in another that only the mapping
        /// file reaches. `externalTargets` is the master's list of stub
        /// targets, omitted when empty. Returns the master's path.
        fs::path writeLazyLayout(std::vector<int64_t> const& externalTargets = {}) const
        {
            writeFile(tmpDir / (std::string(kTargetShard) + ".dat.zlib"),
                      deflateBytes(fixtureBytes));
            writeStubShard();

            msgpack::sbuffer                  buffer;
            msgpack::packer<msgpack::sbuffer> packer(buffer);
            packer.pack_map(externalTargets.empty() ? 2 : 3);
            packer.pack(std::string("solutions"));
            packer.pack_array(0);
            if(!externalTargets.empty())
            {
                packer.pack(std::string("externalTargets"));
                packer.pack(externalTargets);
            }
            packer.pack(std::string("library"));
            packer.pack_map(2);
            packer.pack(std::string("type"));
            packer.pack(std::string("Placeholder"));
            packer.pack(std::string("value"));
            packer.pack(std::string(kStubShard));
            auto masterPath = tmpDir / ("TensileLibrary_lazy_" + std::string(kArch) + ".dat");
            writeFile(masterPath,
                      std::vector<uint8_t>(buffer.data(), buffer.data() + buffer.size()));

            msgpack::sbuffer mapping;
            msgpack::pack(mapping,
                          std::map<std::string, std::string>{
                              {"0", kTargetShard}, {std::to_string(kStubIndex), kStubShard}});
            writeFile(tmpDir / ("TensileLiteLibrary_lazy_" + std::string(kArch) + "_Mapping.dat"),
                      std::vector<uint8_t>(mapping.data(), mapping.data() + mapping.size()));
            return masterPath;
        }

        /// The lazy layout's shard holding the stub for `targetIndex`.
        fs::path writeStubShard() const
        {
            auto path = tmpDir / (std::string(kStubShard) + ".dat.zlib");
            writeFile(
                path,
                deflateBytes(libraryWithExternals(nullptr, {kStubIndex, targetIndex}, kStubIndex)));
            return path;
        }
    };
} // namespace

TEST_F(ExternalSolutionTest, StubLeafRunsTheTargetHeldBySameMaster)
{
    auto master = load(selfContained({kStubIndex, targetIndex}));
    ASSERT_NE(master, nullptr);
    ASSERT_NE(master->externals, nullptr);
    EXPECT_EQ(master->externals->targets, (std::map<int, int>{{kStubIndex, targetIndex}}));
    EXPECT_EQ(master->solutions.count(kStubIndex), 0u) << "a stub is not a solution";

    auto* leaf = leafOf(master->library.get());
    ASSERT_NE(leaf, nullptr);
    EXPECT_EQ(leaf->solutionIndex(), kStubIndex);
    EXPECT_NE(leaf->description().find(std::to_string(targetIndex)), std::string::npos);

    const AMDGPU device  = testDevice();
    const auto   problem = TensileLite::testing::dummyProblem();

    auto target = master->solutions.at(targetIndex);
    EXPECT_EQ(leaf->getSolutionByIndex(problem, device, targetIndex), target);
    EXPECT_EQ(leaf->getSolutionByIndex(problem, device, kStubIndex), nullptr)
        << "a stub index never names a solution";
}

// The stub's file already matched the hardware, so the target's predicate is
// not consulted: a 75a3 row can run a solution built for 75a0.
TEST_F(ExternalSolutionTest, StubLeafSkipsTheTargetHardwarePredicate)
{
    auto master = load(selfContained({kStubIndex, targetIndex}));
    ASSERT_NE(master, nullptr);
    auto target               = master->solutions.at(targetIndex);
    target->hardwarePredicate = std::make_shared<Predicates::False<Hardware>>();
    auto* leaf                = leafOf(master->library.get());
    ASSERT_NE(leaf, nullptr);

    const AMDGPU device  = testDevice();
    const auto   problem = TensileLite::testing::dummyProblem();
    ASSERT_FALSE((*target->hardwarePredicate)(device));

    auto found = leaf->findAllSolutions(problem, device, SolutionLibrarySearchType::HARDWARE_ONLY);
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(*found.begin(), target);

    // Control: the same solution under a plain leaf is rejected.
    Single plain(target);
    EXPECT_TRUE(
        plain.findAllSolutions(problem, device, SolutionLibrarySearchType::HARDWARE_ONLY).empty());
}

TEST_F(ExternalSolutionTest, WritersKeepTheExternals)
{
    auto master = load(selfContained({kStubIndex, targetIndex}));
    ASSERT_NE(master, nullptr);
    master->externalTargets.insert(kStubIndex + 1);

    for(auto const& bytes :
        {MessagePackWriteLibraryData(*master), MessagePackWriteIndexedLibraryData(*master)})
    {
        auto reread = load(bytes);
        ASSERT_NE(reread, nullptr);
        ASSERT_NE(reread->externals, nullptr);
        EXPECT_EQ(reread->externals->targets, (std::map<int, int>{{kStubIndex, targetIndex}}));
        EXPECT_EQ(reread->externalTargets, (std::set<int>{targetIndex, kStubIndex + 1}));
        auto* leaf = leafOf(reread->library.get());
        ASSERT_NE(leaf, nullptr);
        EXPECT_EQ(leaf->solutionIndex(), kStubIndex);
        EXPECT_EQ(reread->resolveSolutionByIndex(targetIndex)->index, targetIndex);
    }
}

TEST_F(ExternalSolutionTest, RejectsMalformedExternals)
{
    ASSERT_NE(load(selfContained({kStubIndex, targetIndex})), nullptr) << "positive control";

    EXPECT_EQ(load(selfContained({kStubIndex})), nullptr) << "odd length";
    EXPECT_EQ(load(selfContained({kStubIndex, -1})), nullptr) << "negative target";
    EXPECT_EQ(load(selfContained({-1, targetIndex})), nullptr) << "negative stub";
    EXPECT_EQ(load(selfContained({int64_t(1) << 40, targetIndex})), nullptr) << "beyond int";
    EXPECT_EQ(load(selfContained({kStubIndex, targetIndex, kStubIndex, targetIndex})), nullptr)
        << "stub listed twice";
    EXPECT_EQ(load(libraryWithExternals(
                  &fixtureTop.at("solutions"), {targetIndex, targetIndex}, targetIndex)),
              nullptr)
        << "a stub index that is also a solution index";
}

TEST_F(ExternalSolutionTest, StubInOneShardRunsTargetFromAnother)
{
    auto masterPath = writeLazyLayout();
    auto lib        = LoadLibraryFile<Gemm, ContractionSolution>(masterPath.string());
    ASSERT_NE(lib, nullptr);
    auto* master = dynamic_cast<Master*>(lib.get());
    ASSERT_NE(master, nullptr);
    ASSERT_TRUE(master->initLibraryMapping(masterPath.string()));

    auto caching = std::dynamic_pointer_cast<Caching>(master->library);
    ASSERT_NE(caching, nullptr);
    auto* holder = dynamic_cast<Holder*>(caching->library().get());
    ASSERT_NE(holder, nullptr);
    auto shard = holder->loadPlaceholderLibrary();
    ASSERT_NE(shard, nullptr);
    auto* leaf = leafOf(shard.get());
    ASSERT_NE(leaf, nullptr);

    const AMDGPU device  = testDevice();
    const auto   problem = TensileLite::testing::dummyProblem();

    auto solution = leaf->getSolutionByIndex(problem, device, targetIndex);
    ASSERT_NE(solution, nullptr) << "the target shard was not reached through the master";
    EXPECT_EQ(solution->index, targetIndex);
    EXPECT_EQ(solution->codeObjectFilename.load(), std::string(kTargetShard) + ".co")
        << "the target runs from its own shard's code object";
    EXPECT_EQ(master->resolveSolutionByIndex(targetIndex), solution);

    // The placeholder names the code objects of the solutions it returns; a
    // borrowed one keeps the name of the shard that holds its kernel.
    EXPECT_EQ(holder->getSolutionByIndex(problem, device, targetIndex), solution);
    auto found
        = holder->findAllSolutions(problem, device, SolutionLibrarySearchType::HARDWARE_ONLY);
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(*found.begin(), solution);
    EXPECT_EQ(solution->codeObjectFilename.load(), std::string(kTargetShard) + ".co");
}

// An index lookup loads the stub's shard before its placeholder does, so the
// master drops that shard's own master and the placeholder later adopts the
// tree it loaded. The stub must still reach the target shard through the
// master the caller queries.
TEST_F(ExternalSolutionTest, StubInAShardLoadedByIndexRunsTargetFromAnother)
{
    auto masterPath = writeLazyLayout();
    auto lib        = LoadLibraryFile<Gemm, ContractionSolution>(masterPath.string());
    ASSERT_NE(lib, nullptr);
    auto* master = dynamic_cast<Master*>(lib.get());
    ASSERT_NE(master, nullptr);
    ASSERT_TRUE(master->initLibraryMapping(masterPath.string()));

    EXPECT_EQ(master->resolveSolutionByIndex(kStubIndex), nullptr)
        << "a stub index never names a solution";
    ASSERT_EQ(master->loadedFiles.count(kStubShard), 1u) << "the index lookup loads the shard";
    ASSERT_EQ(master->loadedFiles.count(kTargetShard), 0u);
    auto indexLoaded = master->indexLoadedLibraries.at(kStubShard);

    auto caching = std::dynamic_pointer_cast<Caching>(master->library);
    ASSERT_NE(caching, nullptr);
    auto* holder = dynamic_cast<Holder*>(caching->library().get());
    ASSERT_NE(holder, nullptr);
    auto shard = holder->loadPlaceholderLibrary();
    ASSERT_EQ(shard, indexLoaded) << "the placeholder adopts the tree the index lookup loaded";
    auto* leaf = leafOf(shard.get());
    ASSERT_NE(leaf, nullptr);

    const AMDGPU device  = testDevice();
    const auto   problem = TensileLite::testing::dummyProblem();

    auto solution = leaf->getSolutionByIndex(problem, device, targetIndex);
    ASSERT_NE(solution, nullptr) << "the stub did not resolve through the master";
    EXPECT_EQ(solution->index, targetIndex);
    EXPECT_EQ(solution->codeObjectFilename.load(), std::string(kTargetShard) + ".co");
    EXPECT_EQ(master->resolveSolutionByIndex(targetIndex), solution);
}

// The standalone client opens the lazy master the way hipBLASLt does, mapping
// included, so a stub finds its target before the target's shard has loaded.
// Without the mapping, the master cannot find which shard holds the target.
TEST_F(ExternalSolutionTest, LoadMasterLibraryFileLetsAStubReachAnUnloadedShard)
{
    auto         masterPath = writeLazyLayout();
    const AMDGPU device     = testDevice();
    const auto   problem    = TensileLite::testing::dummyProblem();

    auto unmapped = std::dynamic_pointer_cast<Master>(
        LoadLibraryFile<Gemm, ContractionSolution>(masterPath.string()));
    ASSERT_NE(unmapped, nullptr);
    EXPECT_EQ(unmapped->resolveSolutionByIndex(targetIndex), nullptr) << "control: no mapping";

    auto master = LoadMasterLibraryFile<Gemm, ContractionSolution>(masterPath.string());
    ASSERT_NE(master, nullptr);
    ASSERT_EQ(master->loadedFiles.count(kTargetShard), 0u);
    auto solution = master->library->getSolutionByIndex(problem, device, targetIndex);
    ASSERT_NE(solution, nullptr) << "the stub's query did not reach the target's shard";
    EXPECT_EQ(solution->index, targetIndex);
    EXPECT_EQ(master->loadedFiles.count(kTargetShard), 1u);

    // The loader also opens the master by its compressed name, and the mapping
    // is still found from the logical one.
    {
        std::ifstream        in(masterPath, std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
        writeFile(fs::path(masterPath.string() + ".zlib"), deflateBytes(bytes));
    }
    fs::remove(masterPath);
    auto compressed
        = LoadMasterLibraryFile<Gemm, ContractionSolution>(masterPath.string() + ".zlib");
    ASSERT_NE(compressed, nullptr);
    EXPECT_NE(compressed->library->getSolutionByIndex(problem, device, targetIndex), nullptr)
        << "the compressed name lost the mapping";

    fs::remove(tmpDir / ("TensileLiteLibrary_lazy_" + std::string(kArch) + "_Mapping.dat"));
    EXPECT_THROW((LoadMasterLibraryFile<Gemm, ContractionSolution>(masterPath.string() + ".zlib")),
                 std::runtime_error);
}

// A caller can keep a library tree after its master is gone, as
// loadPlaceholderLibrary hands one out. Its stubs then find no target rather
// than calling into the destroyed master.
TEST_F(ExternalSolutionTest, StubOfATreeThatOutlivesItsMasterMatchesNothing)
{
    const AMDGPU device  = testDevice();
    const auto   problem = TensileLite::testing::dummyProblem();

    auto eager = load(selfContained({kStubIndex, targetIndex}));
    ASSERT_NE(eager, nullptr);
    auto tree = eager->library;
    ASSERT_NE(leafOf(tree.get())->getSolutionByIndex(problem, device, targetIndex), nullptr);
    eager.reset();
    EXPECT_EQ(leafOf(tree.get())->getSolutionByIndex(problem, device, targetIndex), nullptr);

    // A lookup already holding the callback when the master goes still finds
    // nothing rather than calling into it.
    auto owned = load(selfContained({kStubIndex, targetIndex}));
    ASSERT_NE(owned, nullptr);
    auto lookup = owned->externalMaster;
    ASSERT_NE(lookup->resolve(targetIndex), nullptr);
    owned.reset();
    EXPECT_EQ(lookup->resolve(targetIndex), nullptr);

    auto masterPath = writeLazyLayout();
    auto lazy       = LoadMasterLibraryFile<Gemm, ContractionSolution>(masterPath.string());
    ASSERT_NE(lazy, nullptr);
    auto caching = std::dynamic_pointer_cast<Caching>(lazy->library);
    ASSERT_NE(caching, nullptr);
    auto* holder = dynamic_cast<Holder*>(caching->library().get());
    ASSERT_NE(holder, nullptr);
    auto shard = holder->loadPlaceholderLibrary();
    ASSERT_NE(leafOf(shard.get())->getSolutionByIndex(problem, device, targetIndex), nullptr);
    caching.reset();
    lazy.reset();
    EXPECT_EQ(leafOf(shard.get())->getSolutionByIndex(problem, device, targetIndex), nullptr);
}

// A stub's file chose the hardware, so the target may run there although its
// own hardware predicate is for other hardware. The master remembers that for
// matmulIsAlgoSupported, for that hardware only.
TEST_F(ExternalSolutionTest, MasterRecordsTheHardwareAStubWasReachedOn)
{
    auto master = load(selfContained({kStubIndex, targetIndex}));
    ASSERT_NE(master, nullptr);
    master->solutions.at(targetIndex)->hardwarePredicate
        = std::make_shared<Predicates::False<Hardware>>();
    auto* leaf = leafOf(master->library.get());
    ASSERT_NE(leaf, nullptr);

    const AMDGPU device = testDevice();
    const AMDGPU other  = TensileLite::testing::makeDevice(
        0x75a0, TensileLite::testing::_CPX_CU, "gfx950-75a0-cpx");
    const auto problem = TensileLite::testing::dummyProblem();

    EXPECT_FALSE(master->externalTargetReached(targetIndex, device));
    ASSERT_EQ(
        leaf->findAllSolutions(problem, device, SolutionLibrarySearchType::HARDWARE_ONLY).size(),
        1u);
    EXPECT_TRUE(master->externalTargetReached(targetIndex, device));
    EXPECT_FALSE(master->externalTargetReached(targetIndex, other));
    EXPECT_FALSE(master->externalTargetReached(kStubIndex, device));
}

// A saved algorithm is replayed in a new process before any query. Whether the
// target runs there comes from the stubs that apply to the problem's GEMM type
// on the device, not from which queries the process made.
TEST_F(ExternalSolutionTest, TargetSupportDoesNotNeedAnEarlierQuery)
{
    const AMDGPU device  = testDevice();
    const auto   problem = TensileLite::testing::dummyProblem();

    auto typed = [&](std::shared_ptr<Master> const& master) {
        typeForOtherHardware(*master->solutions.at(targetIndex), problem);
    };

    auto fresh = load(selfContained({kStubIndex, targetIndex}));
    ASSERT_NE(fresh, nullptr);
    typed(fresh);
    auto& target              = *fresh->solutions.at(targetIndex);
    target.problemType.transA = !problem.transA();
    EXPECT_FALSE(fresh->externalTargetApplies(problem, device, targetIndex))
        << "a problem of another GEMM type";
    target.problemType.transA = problem.transA();
    EXPECT_TRUE(fresh->externalTargetApplies(problem, device, targetIndex));
    EXPECT_TRUE(fresh->externalTargetApplies(problem, device, targetIndex));

    // The file lists the stub, but its tree reaches the target directly, whose
    // own predicate rejects the device.
    auto unreached = load(
        libraryWithExternals(&fixtureTop.at("solutions"), {kStubIndex, targetIndex}, targetIndex));
    ASSERT_NE(unreached, nullptr);
    typed(unreached);
    EXPECT_FALSE(unreached->externalTargetApplies(problem, device, targetIndex));
    EXPECT_FALSE(unreached->externalTargetApplies(problem, device, targetIndex));

    // The file's own stubs count as targets without the master's list, and an
    // index that no stub names is not walked for.
    auto unlisted = load(selfContained({kStubIndex, targetIndex}));
    ASSERT_NE(unlisted, nullptr);
    typed(unlisted);
    EXPECT_EQ(unlisted->externalTargets, (std::set<int>{targetIndex}));
    unlisted->externalTargets.clear();
    EXPECT_FALSE(unlisted->externalTargetApplies(problem, device, targetIndex));
}

// TENSILE_SOLUTION_INDEX forces the target on a device that only a stub selects
// it for, as a stub row would run it, and still not on one no stub selects it for.
TEST_F(ExternalSolutionTest, ForcedSolutionIndexRunsATargetThatAStubSelects)
{
    const std::string index                 = std::to_string(targetIndex);
    const std::string oldStyle              = ::testing::FLAGS_gtest_death_test_style;
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    ::setenv("TENSILE_SOLUTION_INDEX", index.c_str(), 1);
    EXPECT_EXIT(
        {
            const AMDGPU device  = testDevice();
            const auto   problem = TensileLite::testing::dummyProblem();
            auto         forced  = [&](std::vector<uint8_t> const& bytes) {
                auto master = load(bytes);
                if(!master)
                    std::exit(2);
                auto& target = *master->solutions.at(targetIndex);
                typeForOtherHardware(target, problem);
                target.problemPredicate = std::make_shared<Predicates::True<Gemm>>();
                target.taskPredicate    = std::make_shared<Predicates::True<Task>>();
                return master->findBestSolution(problem, device) != nullptr;
            };
            const bool viaStub   = forced(selfContained({kStubIndex, targetIndex}));
            const bool unreached = forced(libraryWithExternals(
                &fixtureTop.at("solutions"), {kStubIndex, targetIndex}, targetIndex));
            std::exit(Debug::Instance().getSolutionIndex() == targetIndex && viaStub && !unreached
                          ? 0
                          : 1);
        },
        ::testing::ExitedWithCode(0),
        "");
    ::unsetenv("TENSILE_SOLUTION_INDEX");
    ::testing::FLAGS_gtest_death_test_style = oldStyle;
}

// A lazy master lists the targets of the stubs in its shards. For any other
// index, a support check loads no shard; for a listed one it walks the stubs.
TEST_F(ExternalSolutionTest, TargetSupportLoadsShardsOnlyForAListedTarget)
{
    const AMDGPU device  = testDevice();
    const auto   problem = TensileLite::testing::dummyProblem();

    auto unlisted = LoadMasterLibraryFile<Gemm, ContractionSolution>(writeLazyLayout().string());
    ASSERT_NE(unlisted, nullptr);
    EXPECT_TRUE(unlisted->externalTargets.empty());
    EXPECT_FALSE(unlisted->externalTargetApplies(problem, device, targetIndex));
    EXPECT_TRUE(unlisted->loadedFiles.empty()) << "a support check loaded a shard";

    auto listed
        = LoadMasterLibraryFile<Gemm, ContractionSolution>(writeLazyLayout({targetIndex}).string());
    ASSERT_NE(listed, nullptr);
    EXPECT_EQ(listed->externalTargets, (std::set<int>{targetIndex}));
    auto target = listed->resolveSolutionByIndex(targetIndex);
    ASSERT_NE(target, nullptr);
    typeForOtherHardware(*target, problem);
    EXPECT_TRUE(listed->externalTargetApplies(problem, device, targetIndex));
    EXPECT_EQ(listed->loadedFiles.count(kStubShard), 1u);
}

// A GEMM type covers a transpose and its conjugate, but the walk visits only
// the tables of the problem's operation. A support check for the conjugated
// operation, whose tables hold no stub, does not settle the target for the
// plain operation, whichever check comes first.
TEST_F(ExternalSolutionTest, ColdReplayIsNotSettledByAnotherOperationsWalk)
{
    // A conjugate is dropped from a real type, so both problems are complex.
    auto transposedA = [](TensorOps const& aOps) {
        constexpr auto   type = rocisa::DataType::ComplexFloat;
        constexpr size_t n = 64, stride = n * n;
        auto const       shape = Gemm::GEMM_Strides(
            true, false, type, type, type, type, n, n, n, 1, n, stride, n, stride, n, stride, n, stride, 0.0);
        auto problem = Gemm::GEMM(
            true, false, shape.a(), aOps, shape.b(), {}, shape.c(), {}, shape.d(), {}, 0.0);
        problem.setComputeInputTypeA(type);
        problem.setComputeInputTypeB(type);
        problem.setParams().setUniformSummationOrder(0);
        return problem;
    };
    const AMDGPU device     = testDevice();
    const auto   plain      = transposedA({});
    const auto   conjugated = transposedA({TensorOp::ComplexConjugate()});
    ASSERT_EQ(gemmTypeKey(conjugated), gemmTypeKey(plain));
    ASSERT_NE(conjugated.operationIdentifier(), plain.operationIdentifier());

    // The stub is in the plain operation's table only.
    auto byOperation = [&] {
        auto master = load(selfContained({kStubIndex, targetIndex}));
        if(!master)
            return master;
        typeForOtherHardware(*master->solutions.at(targetIndex), plain);
        auto map      = std::make_shared<ProblemMapLibrary<Gemm, ContractionSolution>>();
        map->property = std::make_shared<Contraction::OperationIdentifier>();
        map->map[plain.operationIdentifier()] = master->library;
        master->library                       = map;
        return master;
    };

    auto conjugatedFirst = byOperation();
    ASSERT_NE(conjugatedFirst, nullptr);
    EXPECT_FALSE(conjugatedFirst->externalTargetApplies(conjugated, device, targetIndex));
    EXPECT_TRUE(conjugatedFirst->externalTargetApplies(plain, device, targetIndex))
        << "the conjugated operation's walk settled the plain operation's target";

    auto plainFirst = byOperation();
    ASSERT_NE(plainFirst, nullptr);
    EXPECT_TRUE(plainFirst->externalTargetApplies(plain, device, targetIndex));
    static_cast<void>(plainFirst->externalTargetApplies(conjugated, device, targetIndex));
    EXPECT_TRUE(plainFirst->externalTargetApplies(plain, device, targetIndex));
}

// A walk that fails to load a shard is not recorded, so once the shard loads
// the next support check walks again and finds the stub.
TEST_F(ExternalSolutionTest, TargetSupportRetriesAWalkWhoseShardFailedToLoad)
{
    const AMDGPU device  = testDevice();
    const auto   problem = TensileLite::testing::dummyProblem();

    auto master
        = LoadMasterLibraryFile<Gemm, ContractionSolution>(writeLazyLayout({targetIndex}).string());
    ASSERT_NE(master, nullptr);
    auto target = master->resolveSolutionByIndex(targetIndex);
    ASSERT_NE(target, nullptr);
    typeForOtherHardware(*target, problem);

    auto stubShard = tmpDir / (std::string(kStubShard) + ".dat.zlib");
    fs::remove(stubShard);
    EXPECT_THROW(static_cast<void>(master->externalTargetApplies(problem, device, targetIndex)),
                 std::runtime_error);

    writeStubShard();
    EXPECT_TRUE(master->externalTargetApplies(problem, device, targetIndex));
}

// One completed walk settles every target of its hardware and GEMM type; a
// walk that throws is not recorded.
TEST(ExternalSolutionMasterTest, WalksOncePerHardwareAndTypeAndRetriesAFailedWalk)
{
    ExternalSolutionMaster<ContractionSolution> master(
        [](int) { return std::shared_ptr<ContractionSolution>(); });
    const AMDGPU device = testDevice();
    const AMDGPU other  = TensileLite::testing::makeDevice(
        0x75a0, TensileLite::testing::_CPX_CU, "gfx950-75a0-cpx");

    int  walks   = 0;
    auto failing = [&] {
        ++walks;
        throw std::runtime_error("shard did not load");
    };
    auto reaching = [&] {
        ++walks;
        master.noteReached(7, device);
        master.noteReached(8, device);
    };

    EXPECT_THROW(master.reachedAfterWalk(7, device, "type", failing), std::runtime_error);
    EXPECT_TRUE(master.reachedAfterWalk(7, device, "type", reaching));
    EXPECT_EQ(walks, 2) << "the failed walk was recorded as done";

    EXPECT_TRUE(master.reachedAfterWalk(8, device, "type", reaching));
    EXPECT_FALSE(master.reachedAfterWalk(9, device, "type", reaching));
    EXPECT_EQ(walks, 2) << "a completed walk was repeated for its type";

    EXPECT_FALSE(master.reachedAfterWalk(9, device, "other type", reaching));
    EXPECT_FALSE(master.reachedAfterWalk(9, other, "type", reaching));
    EXPECT_EQ(walks, 4);
}
