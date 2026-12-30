// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "ClientProblemFactory.hpp"
#include "DeviceContext.hpp"
#include "ReferenceValidator.hpp"

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/FusedA2A.hpp>
#include <Tensile/FusedA2AKernArg.hpp>
#include <Tensile/KernelArguments.hpp>
#include <Tensile/SolutionLibrary.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace TensileLite;

namespace
{
    ContractionProblemGemm fusedProblem(size_t           M,
                                        size_t           N,
                                        size_t           ldd,
                                        uint32_t         world,
                                        int64_t          extent,
                                        size_t           batch = 1,
                                        rocisa::DataType dType = rocisa::DataType::BFloat16)
    {
        constexpr size_t K = 2048;
        auto             p = ContractionProblemGemm::GEMM_Strides(true,
                                                      false,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      dType,
                                                      M,
                                                      N,
                                                      K,
                                                      batch,
                                                      K,
                                                      K * M,
                                                      K,
                                                      K * N,
                                                      ldd,
                                                      ldd * N,
                                                      ldd,
                                                      ldd * N,
                                                      0.0);
        p.setFusedA2A(FusedA2A::GemmA2A);
        p.setWorld(world);
        p.setFusedA2AExtent(extent);
        return p;
    }
}

TEST(FusedA2AProblem, ShapePredicate)
{
    Predicates::Contraction::GemmA2AShape mt256({256, 19, 14});
    EXPECT_TRUE(mt256(fusedProblem(3072, 512, 3072, 4, 2048)));
    EXPECT_TRUE(mt256(fusedProblem(3072, 512, 3072, 8, 2048)));
    // D is not 2 bytes
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 4, 2048, 1, rocisa::DataType::Float)));
    // AM % (MT0 * W) != 0
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 8, 3072)));
    // AM > M
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 2, 4096)));
    // M % MT0 != 0
    EXPECT_FALSE(mt256(fusedProblem(3000, 512, 3000, 2, 2048)));
    // ldd % 8 != 0
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3076, 2, 2048)));
    // (ldd >> 3) == 2^19
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, size_t(1) << 22, 2, 2048)));
    // (nShard >> 3) == 16352 and 16384
    EXPECT_TRUE(mt256(fusedProblem(261632, 16, 261632, 2, 261632)));
    EXPECT_FALSE(mt256(fusedProblem(262144, 16, 262144, 2, 262144)));
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 2, 0)));
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 2, -2048)));
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 2, 2048, 2)));

    auto plain
        = ContractionProblemGemm::GEMM(false, true, 3000, 500, 100, 3000, 500, 3000, 0.0, false, 1);
    EXPECT_TRUE(mt256(plain));
}

TEST(FusedA2AProblem, ShapePredicateGfx12FieldWidths)
{
    Predicates::Contraction::GemmA2AShape gfx9({256, 19, 14});
    Predicates::Contraction::GemmA2AShape gfx12({256, 16, 16});
    // (ldd >> 3) == 2^16 - 1 and 2^16
    EXPECT_TRUE(gfx12(fusedProblem(3072, 512, 524280, 2, 2048)));
    EXPECT_FALSE(gfx12(fusedProblem(3072, 512, size_t(1) << 19, 2, 2048)));
    EXPECT_TRUE(gfx9(fusedProblem(3072, 512, size_t(1) << 19, 2, 2048)));
    // (nShard >> 3) == 16384
    EXPECT_TRUE(gfx12(fusedProblem(262144, 16, 262144, 2, 262144)));
}

TEST(FusedA2AProblem, SegmentNeedsCuCount)
{
    KernelArguments args(false);
    EXPECT_THROW(appendFusedSegment(args, FusedA2APeerTable{}, nullptr, 0, 4, 0, 2048, 0),
                 std::runtime_error);
}

TEST(FusedA2AProblem, GemmTypeOnlyMatchesTheFusedMode)
{
    auto fused = fusedProblem(3072, 512, 3072, 2, 2048);
    auto plain = fused;
    plain.setFusedA2A(FusedA2A::Disabled);

    ContractionSolution solution;
    solution.problemType.transA      = fused.transA();
    solution.problemType.transB      = fused.transB();
    solution.problemType.aType       = fused.a().dataType();
    solution.problemType.bType       = fused.b().dataType();
    solution.problemType.cType       = fused.c().dataType();
    solution.problemType.dType       = fused.d().dataType();
    solution.problemType.computeType = fused.computeType();

    solution.problemType.fusedA2A = FusedA2A::GemmA2A;
    EXPECT_TRUE(isGemmTypeSame(solution, fused));
    EXPECT_FALSE(isGemmTypeSame(solution, plain));

    solution.problemType.fusedA2A = FusedA2A::Disabled;
    EXPECT_FALSE(isGemmTypeSame(solution, fused));
    EXPECT_TRUE(isGemmTypeSame(solution, plain));
}

TEST(FusedA2AProblem, SolveRejectsAMismatchedFusedMode)
{
    auto fused = fusedProblem(3072, 512, 3072, 2, 2048);
    auto plain = fused;
    plain.setFusedA2A(FusedA2A::Disabled);
    ContractionSolution solution;
    ContractionInputs   inputs;
    AMDGPU              gpu;

    solution.problemType.fusedA2A = FusedA2A::GemmA2A;
    EXPECT_THROW(solution.solve(plain, inputs, gpu), std::runtime_error);
    solution.problemType.fusedA2A = FusedA2A::Disabled;
    EXPECT_THROW(solution.solve(fused, inputs, gpu), std::runtime_error);
}

namespace
{
    template <typename T>
    void setOption(Client::po::variables_map& args, std::string const& name, T value)
    {
        args[name].value() = std::move(value);
    }

    Client::po::variables_map factoryArgs(bool fused, size_t problemCount)
    {
        Client::po::variables_map args;
        setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
        setOption(args,
                  "problem-size",
                  std::vector<std::vector<size_t>>(problemCount, {3072, 512, 1, 2048}));
        setOption(args, "strided-batched", true);
        setOption(args, "batch-mode", 0);
        setOption(args, "grouped-gemm", false);
        setOption(args, "sparse", 0);
        setOption(args, "high-precision-accumulate", false);
        setOption(args, "kernel-language", KernelLanguage::Any);
        setOption(args, "performance-metric", PerformanceMetric::DeviceEfficiency);
        setOption(args, "deterministic-mode", false);
        setOption(args, "c-equal-d", false);
        setOption(args, "type", rocisa::DataType::BFloat16);
        setOption(args, "mx-a-block", 0);
        setOption(args, "mx-b-block", 0);
        setOption(args, "mx-a-type", rocisa::DataType::E8);
        setOption(args, "mx-b-type", rocisa::DataType::E8);
        setOption(args, "fused-a2a", fused ? FusedA2A::GemmA2A : FusedA2A::Disabled);
        setOption(args, "metadata-layout", 0);
        setOption(args, "a-ops", TensorOps{});
        setOption(args, "b-ops", TensorOps{});
        setOption(args, "c-ops", TensorOps{});
        setOption(args, "d-ops", TensorOps{});
        setOption(args, "use-bias", 0);
        setOption(args, "bias-source", static_cast<int>(ContractionProblemGemm::TENSOR::D));
        setOption(args, "use-scaleAlphaVec", 0);
        return args;
    }

    ContractionProblemGemm const& gemmAt(Client::ClientProblemFactory const& factory, size_t i)
    {
        return *std::dynamic_pointer_cast<ContractionProblemGemm>(factory.problems().at(i));
    }
}

TEST(FusedA2AClientProblemFactory, PerProblemWorldAndExtent)
{
    auto args = factoryArgs(true, 2);
    setOption(args, "world", std::vector<int>{2, 4});
    setOption(args, "fused-a2a-extent", std::vector<int>{2048, 2048});
    Client::ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 2u);
    uint32_t const worlds[] = {2, 4};
    for(size_t i = 0; i < 2; i++)
    {
        auto const& p = gemmAt(factory, i);
        EXPECT_EQ(p.fusedA2A(), FusedA2A::GemmA2A);
        EXPECT_EQ(p.world(), worlds[i]);
        EXPECT_EQ(p.fusedA2AExtent(), 2048);
        size_t const nShard = 2048 / worlds[i];
        auto const&  recv   = p.tensors()[ContractionProblemGemm::TENSOR::A2A_BUF];
        EXPECT_EQ(recv.sizes(), (std::vector<size_t>{nShard, 512, worlds[i]}));
        EXPECT_EQ(recv.strides(), (std::vector<size_t>{1, nShard, nShard * 512}));
    }
}

TEST(FusedA2AClientProblemFactory, InvalidWorldOrExtentThrows)
{
    struct Case
    {
        bool             fused;
        std::vector<int> worlds;
        std::vector<int> extents;
    };
    for(auto const& c : std::vector<Case>{{true, {2, 4}, {2048}},
                                          {true, {0}, {2048}},
                                          {true, {FUSED_A2A_MAX_RANKS + 1}, {2048}},
                                          {true, {2}, {0}},
                                          {true, {2}, {3073}},
                                          {true, {2}, {4096}},
                                          {false, {2}, {}}})
    {
        auto args = factoryArgs(c.fused, c.worlds.size());
        setOption(args, "world", c.worlds);
        setOption(args, "fused-a2a-extent", c.extents);
        EXPECT_THROW(Client::ClientProblemFactory{args}, std::invalid_argument)
            << c.fused << " " << c.worlds.at(0) << " " << c.extents.size();
    }
}

TEST(FusedA2AClientProblemFactory, NonFusedKeepsDefaultWorld)
{
    Client::ClientProblemFactory factory(factoryArgs(false, 1));
    ASSERT_EQ(factory.problems().size(), 1u);
    EXPECT_EQ(gemmAt(factory, 0).world(), 1u);
}

namespace
{
    ContractionProblemGemm
        a2aGemmProblem(size_t K, uint32_t world, size_t ldb = 0, size_t batch = 1, size_t N = 2048)
    {
        constexpr size_t M = 3072;
        if(ldb == 0)
            ldb = K;
        auto p = ContractionProblemGemm::GEMM_Strides(true,
                                                      false,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      M,
                                                      N,
                                                      K,
                                                      batch,
                                                      K,
                                                      K * M,
                                                      ldb,
                                                      ldb * N,
                                                      M,
                                                      M * N,
                                                      M,
                                                      M * N,
                                                      0.0);
        p.setFusedA2A(FusedA2A::A2AGemm);
        p.setWorld(world);
        p.setFusedA2AExtent(K);
        return p;
    }
}

TEST(FusedA2AProblem, A2AGemmShapePredicate)
{
    Predicates::Contraction::A2AGemmShape du64(64);
    EXPECT_TRUE(du64(a2aGemmProblem(4096, 4)));
    // K / W % DU != 0
    EXPECT_FALSE(du64(a2aGemmProblem(4352, 8)));
    // K / W % (DU * SubRounds) != 0
    EXPECT_TRUE(du64(a2aGemmProblem(4352, 4)));
    EXPECT_FALSE(Predicates::Contraction::A2AGemmShape(128)(a2aGemmProblem(4352, 4)));
    // (K / W) * bpeB / 16 > 2^14
    EXPECT_TRUE(du64(a2aGemmProblem(524288, 4)));
    EXPECT_FALSE(du64(a2aGemmProblem(524544, 4)));
    // (K / W) * bpeB % 128 != 0
    Predicates::Contraction::A2AGemmShape du8(8);
    EXPECT_TRUE(du8(a2aGemmProblem(128, 2)));
    EXPECT_FALSE(du8(a2aGemmProblem(16, 2, 0, 1, 8)));
    // ldb != K
    EXPECT_FALSE(du64(a2aGemmProblem(4096, 4, 4096 + 64)));
    EXPECT_FALSE(du64(a2aGemmProblem(4096, 4, 0, 2)));
    EXPECT_FALSE(du64(a2aGemmProblem(4096, 0)));
    EXPECT_FALSE(du64(a2aGemmProblem(0, 4)));

    auto gsuc = a2aGemmProblem(4096, 4);
    gsuc.setParams().setGSUC(true);
    EXPECT_FALSE(du64(gsuc));

    auto pointerArray = a2aGemmProblem(4096, 4);
    pointerArray.setBatchMode(ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
    EXPECT_FALSE(du64(pointerArray));

    auto partialK = a2aGemmProblem(4096, 4);
    partialK.setFusedA2AExtent(2048);
    EXPECT_FALSE(du64(partialK));
}

TEST(FusedA2AProblem, DeviceUserArgsRejectA2AGemm)
{
    ContractionInputs inputs;
    inputs.alpha          = 1.0f;
    inputs.beta           = 0.0f;
    inputs.activationArgs = {0.0f, 0.0f};
    ContractionGroupedInputs grouped;
    grouped.grouped = {inputs};
    DeviceUserArguments<float> args{};
    auto                       p = a2aGemmProblem(4096, 2);
    p.setAlphaType(rocisa::DataType::Float);
    p.setBetaType(rocisa::DataType::Float);
    EXPECT_THROW(setDeviceUserArgs<float>({p}, grouped, &args), std::runtime_error);
}

// factoryArgs uses problem-size {3072, 512, 1, 2048}, so K is 2048.
TEST(FusedA2AClientProblemFactory, A2AGemmRejectsPartialExtentAndIndivisibleK)
{
    for(auto const& c : std::vector<std::pair<int, int>>{{2, 1024}, {2, 0}, {3, 2048}})
    {
        auto args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", FusedA2A::A2AGemm);
        setOption(args, "world", std::vector<int>{c.first});
        setOption(args, "fused-a2a-extent", std::vector<int>{c.second});
        EXPECT_THROW(Client::ClientProblemFactory{args}, std::invalid_argument)
            << c.first << " " << c.second;
    }
}

TEST(FusedA2AClientProblemFactory, A2AGemmExtentDefaultsToK)
{
    auto args = factoryArgs(true, 1);
    setOption(args, "fused-a2a", FusedA2A::A2AGemm);
    setOption(args, "world", std::vector<int>{2});
    Client::ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 1u);
    auto const& p = gemmAt(factory, 0);
    EXPECT_EQ(p.fusedA2AExtent(), 2048);
    auto const& gathered = p.tensors()[ContractionProblemGemm::TENSOR::A2A_BUF];
    EXPECT_EQ(gathered.sizes(), (std::vector<size_t>{2048, 512}));
    EXPECT_EQ(gathered.strides(), (std::vector<size_t>{1, 2048}));
}

TEST(FusedA2AClientProblemFactory, A2AGemmAcceptsKBeyondM)
{
    auto args = factoryArgs(true, 1);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{1024, 512, 1, 2048}});
    setOption(args, "fused-a2a", FusedA2A::A2AGemm);
    setOption(args, "world", std::vector<int>{2});
    Client::ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 1u);
    EXPECT_EQ(gemmAt(factory, 0).fusedA2AExtent(), 2048);
}

namespace
{
    void setCommWaitSolution(ContractionSolution& solution)
    {
        solution.problemType.fusedA2A  = FusedA2A::GemmA2A;
        solution.sizeMapping.macroTile = TensileLite::dim3(256, 128, 1);
    }

    ContractionInputs commWaitInputs(uint32_t rank, void* flag)
    {
        ContractionInputs inputs;
        inputs.fusedA2AMyRank = rank;
        for(size_t j = 0; j < FUSED_A2A_MAX_RANKS; j++)
            inputs.fusedA2APeers[j][FUSED_A2A_SLOT_FLAG_PTR] = reinterpret_cast<void*>(0x1000 * (j + 1));
        inputs.fusedA2APeers[rank][FUSED_A2A_SLOT_FLAG_PTR] = flag;
        return inputs;
    }

    template <typename T>
    T commWaitArg(KernelInvocation const& kernel, size_t offset)
    {
        T value;
        std::memcpy(&value, static_cast<uint8_t const*>(kernel.args.data()) + offset, sizeof(T));
        return value;
    }
}

TEST(FusedA2AProblem, CommWaitCallIsOneHelperWorkGroupWithTheLocalFlagBlockWorldAndSkip)
{
    void* flag     = reinterpret_cast<void*>(0xABC000);
    ContractionSolution solution;
    setCommWaitSolution(solution);
    auto inputs = commWaitInputs(1, flag);

    auto kernel = solution.generateCommWaitCall(fusedProblem(3072, 512, 3072, 4, 2048), inputs);
    ASSERT_EQ(kernel.args.size(), 16u);
    EXPECT_EQ(commWaitArg<void*>(kernel, 0), flag);
    EXPECT_EQ(commWaitArg<uint32_t>(kernel, 8), 4u);
    EXPECT_EQ(commWaitArg<uint32_t>(kernel, 12), 0u);
    EXPECT_TRUE(kernel.isHelperKernel);
    EXPECT_EQ(kernel.kernelName, FUSED_A2A_COMM_WAIT_KERNEL);
    EXPECT_EQ(kernel.workGroupSize, TensileLite::dim3(FUSED_A2A_MAX_RANKS, 1, 1));
    EXPECT_EQ(kernel.numWorkGroups, TensileLite::dim3(1, 1, 1));
    EXPECT_EQ(kernel.numWorkItems, TensileLite::dim3(FUSED_A2A_MAX_RANKS, 1, 1));
    EXPECT_EQ(kernel.clusterDim, TensileLite::dim3(1, 1, 1));
}

// factoryArgs uses problem-size {3072, 512, 1, 2048}, so M is 3072 and N is 512.
TEST(FusedA2AClientProblemFactory, GemmRSExtentIsMAndNDividesByWorld)
{
    for(auto const& c : std::vector<std::pair<int, int>>{{2, 2048}, {2, 4096}, {3, 3072}})
    {
        auto args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", FusedA2A::GemmRS);
        setOption(args, "world", std::vector<int>{c.first});
        setOption(args, "fused-a2a-extent", std::vector<int>{c.second});
        EXPECT_THROW(Client::ClientProblemFactory{args}, std::invalid_argument)
            << c.first << " " << c.second;
    }
    auto args = factoryArgs(true, 1);
    setOption(args, "fused-a2a", FusedA2A::GemmRS);
    setOption(args, "world", std::vector<int>{2});
    Client::ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 1u);
    EXPECT_EQ(gemmAt(factory, 0).fusedA2AExtent(), 3072);
}

namespace
{
    using Predicates::Contraction::GemmRSShape;

    ContractionProblemGemm rsProblem(size_t           M,
                                     size_t           N,
                                     uint32_t         world,
                                     size_t           ldd   = 0,
                                     size_t           batch = 1,
                                     rocisa::DataType dType = rocisa::DataType::BFloat16)
    {
        auto p = fusedProblem(M, N, ldd ? ldd : M, world, M, batch, dType);
        p.setFusedA2A(FusedA2A::GemmRS);
        return p;
    }
}

TEST(GemmRSShape, Conditions)
{
    // {MT0, MT1, Cs, Ck, pitch bits, rect_x bits}; W * MT1 * Ck = 2048 and MT0 * Cs = 512 at W = 4.
    std::array<int64_t, 6> const rs256{256, 256, 2, 2, 16, 16};
    struct Case
    {
        std::array<int64_t, 6> shape;
        ContractionProblemGemm problem;
        bool                   admitted;
        char const*            what;
    };
    std::vector<Case> const cases{
        {rs256, rsProblem(8192, 16384, 4), true, "TP4 O"},
        {rs256, rsProblem(8192, 2048, 0), false, "world 0"},
        {rs256, rsProblem(8192, 16384, 4, 0, 2), false, "batch 2"},
        {rs256, rsProblem(8192, 16384, 4, 0, 1, rocisa::DataType::Float), false, "4-byte D"},
        {rs256, rsProblem(8192, 3 * 2048 + 1024, 4), false, "N not in world bands"},
        {rs256, rsProblem(8192 + 256, 16384, 4), false, "M not in cluster tiles"},
        {rs256, rsProblem(8192, 16384, 4, 8192 + 8), false, "ldd != M"},
        {{1, 256, 1, 2, 16, 16}, rsProblem(8196, 16384, 4), false, "M % 8"},
        {{8, 256, 1, 2, 10, 16}, rsProblem(8192, 16384, 4), false, "pitch field"},
        {{8, 256, 1, 2, 16, 10}, rsProblem(8192, 16384, 4), false, "rect_x field"},
        {rs256, rsProblem(524288, 2048, 4), false, "gfx1250 field width"},
        {rs256, rsProblem(8192, 0, 4), false, "no band"},
        {rs256, rsProblem(8192, 32 * 2048, 4), true, "32 bands"},
        {rs256, rsProblem(8192, 33 * 2048, 4), false, "33 bands"},
    };
    for(auto const& c : cases)
        EXPECT_EQ(GemmRSShape(c.shape)(c.problem), c.admitted) << c.what;

    auto gemmA2A = rsProblem(8192, 3 * 2048 + 1024, 4);
    gemmA2A.setFusedA2A(FusedA2A::GemmA2A);
    EXPECT_TRUE(GemmRSShape(rs256)(gemmA2A));
}

TEST(GemmRSShape, RuntimeWgmOverrideThrows)
{
    ContractionSolution solution;
    solution.internalArgsSupport.version  = 3;
    solution.internalArgsSupport.wgm      = false;
    solution.internalArgsSupport.staggerU = false;
    auto problem = ContractionProblemGemm::GEMM(false, false, 4, 4, 4, 4, 4, 4, 1.0, false, 1);
    auto pack    = [&](int32_t autoWGM, size_t autoWGMXCC) {
        uint32_t arg0 = 0, arg1 = 0;
        solution.calculateInternalArgs<false>(
            arg0, arg1, nullptr, problem.getParams(), autoWGM, autoWGMXCC, 0, 0, 0, 0, 0, 1, {});
    };
    solution.problemType.fusedA2A = FusedA2A::GemmRS;
    EXPECT_NO_THROW(pack(1, 1));
    EXPECT_THROW(pack(6, 1), std::runtime_error);
    EXPECT_THROW(pack(1, 8), std::runtime_error);
    problem.setParams().setWgm(4);
    EXPECT_THROW(pack(1, 1), std::runtime_error);
    solution.problemType.fusedA2A = FusedA2A::GemmA2A;
    EXPECT_NO_THROW(pack(1, 1));
}

TEST(GemmRSReference, OwnSegmentIsRoundedOnce)
{
    // M = 8, N = 4, world 2: rank 0 owns tokens 0-1, rank 1 tokens 2-3.
    auto const p = rsProblem(8, 4, 2);
    std::vector<std::vector<BFloat16>> golden(2, std::vector<BFloat16>(32, BFloat16(3.0f)));
    std::vector<std::vector<float>>    partials(2, std::vector<float>(32, 3.0f));
    partials[0][1] = 256.5f; // bf16 256; with rank 1's 1.0 the unrounded sum 257.5 rounds to 258.
    golden[0][1]   = BFloat16(256.5f);
    golden[1][1]   = BFloat16(1.0f);
    std::vector<std::vector<uint8_t>> reduced;
    Client::gemmRSReducedReferences(p, {golden[0].data(), golden[1].data()}, partials, reduced);
    ASSERT_EQ(reduced.size(), 2u);
    auto at = [&](size_t rank, size_t i) {
        return static_cast<float>(reinterpret_cast<BFloat16 const*>(reduced[rank].data())[i]);
    };
    EXPECT_EQ(at(0, 1), 258.0f);
    EXPECT_EQ(at(0, 0), 6.0f);
    EXPECT_EQ(at(0, 16), 3.0f) << "rank 1's tokens in rank 0's D";
    EXPECT_EQ(at(1, 16), 6.0f);
    EXPECT_EQ(at(1, 1), 1.0f) << "rank 0's tokens in rank 1's D";

    std::vector<BFloat16> d(reinterpret_cast<BFloat16 const*>(reduced[0].data()),
                            reinterpret_cast<BFloat16 const*>(reduced[0].data()) + 32);
    EXPECT_EQ(Client::gemmRSOwnSegmentMismatches(p, 0, 2, reduced[0], d.data(), false), 0u);
    d[1]  = BFloat16(256.0f);
    d[20] = BFloat16(0.0f);
    EXPECT_EQ(Client::gemmRSOwnSegmentMismatches(p, 0, 2, reduced[0], d.data(), false), 1u);
}

TEST(GemmRSRotatingSlots, BackToBackLaunchesNeedTwoSlots)
{
    auto const rs  = rsProblem(8192, 16384, 4);
    auto const rs1 = rsProblem(8192, 16384, 1);
    // {warmups, profiler runs, syncs, enqueues}: only launches with no host sync between them need 2.
    for(auto const& c : std::vector<std::array<size_t, 4>>{{1, 0, 0, 3}, {0, 0, 3, 1}})
    {
        EXPECT_EQ(Client::fusedRotatingSlots(rs, c[0], c[1], c[2], c[3]), std::max(c[0], c[2] * c[3]));
        EXPECT_NO_THROW(Client::checkFusedRotatingSlots(rs, 1, c[0], c[1], c[2], c[3]));
    }
    for(auto const& c : std::vector<std::array<size_t, 4>>{{2, 0, 0, 1}, {0, 0, 1, 2}, {1, 1, 0, 0}})
    {
        EXPECT_EQ(Client::fusedRotatingSlots(rs, c[0], c[1], c[2], c[3]), std::max<size_t>(c[0], 2));
        EXPECT_THROW(Client::checkFusedRotatingSlots(rs, 1, c[0], c[1], c[2], c[3]), std::runtime_error);
        EXPECT_NO_THROW(Client::checkFusedRotatingSlots(rs1, 1, c[0], c[1], c[2], c[3]));
    }
}

TEST(GemmRSCommBuffers, Poison)
{
    auto problemOf = [](FusedA2A mode, int world) {
        auto args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", mode);
        setOption(args, "world", std::vector<int>{world});
        setOption(args, "fused-a2a-extent", std::vector<int>{3072});
        return Client::ClientProblemFactory(args).problems().at(0);
    };
    auto const rs4 = problemOf(FusedA2A::GemmRS, 4);
    // 2 slots, next validation after launch 4: launches 0 to 2 have their slot reused.
    EXPECT_TRUE(Client::gemmRSSlotReusedBefore(2, 2, 5));
    EXPECT_FALSE(Client::gemmRSSlotReusedBefore(3, 2, 5));
    EXPECT_FALSE(Client::gemmRSSlotReusedBefore(0, 1, 4));

    std::vector<std::shared_ptr<Client::DeviceContext>> none;
    EXPECT_TRUE(Client::GemmRSRecvPoison(*rs4, none, true).enabled());
    EXPECT_FALSE(Client::GemmRSRecvPoison(*rs4, none, false).enabled());
    EXPECT_FALSE(Client::GemmRSRecvPoison(*problemOf(FusedA2A::GemmRS, 1), none, true).enabled());
    EXPECT_FALSE(Client::GemmRSRecvPoison(*problemOf(FusedA2A::GemmA2A, 2), none, true).enabled());
}
