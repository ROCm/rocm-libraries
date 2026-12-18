/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Tensile/ContractionSolution.hpp>
#include <Tensile/FusedA2AKernArg.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerSolution.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerStreamKGrid.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <origami/hardware.hpp>
#ifndef TENSILE_YAML
#include <Tensile/msgpack/MessagePack.hpp>
#endif

#include "FallbackTestUtils.hpp"
#include "GSUSettingsTestUtils.hpp"

using namespace TensileLite;
using TensileLite::testing::dummyProblem;
using TensileLite::testing::makeDevice;

// generateKernelCall rejects a solution whose metadata was never populated by
// testing threads.x / macrotile.x against zero. Every field is deserialized with
// mapOptional and vector3 leaves its components uninitialized by default, so that
// guard only means anything if an unpopulated CustomKernel really does hold zeros.
TEST(CustomKernelTest, DefaultsTripTheUninitializedMetadataGuard)
{
    CustomKernel kernel;

    EXPECT_EQ(kernel.threads.x, 0u);
    EXPECT_EQ(kernel.macrotile.x, 0u);
}

#ifndef TENSILE_YAML
// A kernel's uniformSummationOrder declaration reaches hipBLASLt only through
// this mapping; lost, every declaring kernel would quietly be refused again
// under uniform summation order.
TEST(CustomKernelTest, UniformSummationOrderDeserializes)
{
    for(const bool declared : {false, true})
    {
        msgpack::zone                          zone;
        std::map<std::string, msgpack::object> fields{
            {"name", msgpack::object(std::string("probe"), zone)}};
        if(declared)
            fields["uniformSummationOrder"] = msgpack::object(true, zone);

        msgpack::sbuffer packed;
        msgpack::pack(packed, fields);
        auto unpacked = msgpack::unpack(packed.data(), packed.size());

        CustomKernel                    kernel;
        Serialization::MessagePackInput reader(unpacked.get());
        reader.input(kernel);
        ASSERT_TRUE(reader.error.empty()) << reader.error.front();
        EXPECT_EQ(kernel.name, "probe");
        EXPECT_EQ(kernel.uniformSummationOrder, declared);
    }
}

// hipBLASLt's rocRoller-off selector matches a rocRoller kernel on its declared
// unroll. A kernel that declares none reads back as 0, which it never picks.
TEST(CustomKernelTest, UnrollDeserializes)
{
    for(const int declared : {0, 2, 4})
    {
        msgpack::zone                          zone;
        std::map<std::string, msgpack::object> fields{
            {"name", msgpack::object(std::string("probe"), zone)}};
        if(declared != 0)
            fields["unroll"] = msgpack::object(declared, zone);

        msgpack::sbuffer packed;
        msgpack::pack(packed, fields);
        auto unpacked = msgpack::unpack(packed.data(), packed.size());

        CustomKernel                    kernel;
        Serialization::MessagePackInput reader(unpacked.get());
        reader.input(kernel);
        ASSERT_TRUE(reader.error.empty()) << reader.error.front();
        EXPECT_EQ(kernel.unroll, declared);
    }
}

namespace
{
    // Reads one {type: uint32, semantic: <name>} argument the way a logic file carries it.
    std::vector<std::string> readArgSemantic(std::string const& name, CustomArgSemantic& semantic)
    {
        msgpack::zone                          zone;
        std::map<std::string, msgpack::object> fields{
            {"type", msgpack::object(std::string("uint32"), zone)},
            {"semantic", msgpack::object(name, zone)}};

        msgpack::sbuffer packed;
        msgpack::pack(packed, fields);
        auto unpacked = msgpack::unpack(packed.data(), packed.size());

        CustomArgDefinition             arg;
        Serialization::MessagePackInput reader(unpacked.get());
        reader.input(arg);
        semantic = arg.semantic;
        return reader.error;
    }
}

// rocRoller names its N tile count numTiles1 (dimension 1). The semantics are
// named by N, and the dimension-index spelling is not a semantic.
TEST(CustomKernelTest, StreamKTileCountSemanticsDeserialize)
{
    for(auto const& [name, expected] :
        {std::pair{"RR_SKNumTilesN", CustomArgSemantic::RR_SKNumTilesN},
         std::pair{"RR_SKMagicMultipleNumTilesN", CustomArgSemantic::RR_SKMagicMultipleNumTilesN},
         std::pair{"RR_SKMagicShiftsNumTilesN", CustomArgSemantic::RR_SKMagicShiftsNumTilesN}})
    {
        CustomArgSemantic semantic{};
        auto const        errors = readArgSemantic(name, semantic);
        EXPECT_TRUE(errors.empty()) << name;
        EXPECT_EQ(semantic, expected) << name;
    }

    for(auto const* name :
        {"RR_SKNumTiles1", "RR_SKMagicMultipleNumTiles1", "RR_SKMagicShiftsNumTiles1"})
    {
        CustomArgSemantic semantic{};
        EXPECT_FALSE(readArgSemantic(name, semantic).empty()) << name;
    }
}
#endif

namespace
{
    void configureProbeSizeMapping(ContractionSolution& solution)
    {
        solution.sizeMapping.macroTile = TensileLite::dim3(128, 128, 1);
        solution.sizeMapping.depthU    = 64;
        // Pin the work-group mapping: the auto path reads it off a HipAMDGPU, which a
        // plain AMDGPU test device is not.
        solution.sizeMapping.workGroupMapping    = 1;
        solution.sizeMapping.workGroupMappingXCC = 1;
    }

    // Just enough metadata to launch a kernel carrying a single argument.
    CustomKernel probeDescriptor(CustomArgDefinition arg)
    {
        CustomKernel descriptor;
        descriptor.name      = "probe";
        descriptor.macrotile = TensileLite::dim3(128, 128, 64);
        descriptor.threads   = TensileLite::dim3(256, 1, 1);
        descriptor.grid = {CustomGridSize::TilesX, CustomGridSize::TilesY, CustomGridSize::One};
        descriptor.args = {arg};
        return descriptor;
    }

    std::shared_ptr<ContractionSolution> makeProbeSolution(CustomKernel descriptor)
    {
        auto solution = ContractionSolution::Create(std::move(descriptor));
        configureProbeSizeMapping(*solution);
        return solution;
    }

    AMDGPU probeDevice()
    {
        return makeDevice(TensileLite::testing::_MI350_CHIP_ID,
                          TensileLite::testing::_SPX_CU,
                          "mi350spx");
    }

    KernelInvocation splitKProbeCall(int16_t        compiledGsu,
                                     int16_t        runtimeGsu,
                                     CustomGridSize gridY = CustomGridSize::TilesYGSU)
    {
        auto descriptor   = probeDescriptor({CustomArgType::uint32, CustomArgSemantic::SplitK});
        descriptor.grid.y = gridY;
        auto solution = makeProbeSolution(std::move(descriptor));
        solution->sizeMapping.globalSplitU = compiledGsu;

        auto problem = dummyProblem();
        problem.setParams().setGSU(runtimeGsu);

        auto              device = probeDevice();
        ContractionInputs inputs;
        StreamKSettings   sk;

        return solution->generateCustomCall(
            problem, inputs, device, sk, resolvedGSU(*solution, problem, device), false);
    }

    uint32_t emittedSplitK(int16_t compiledGsu, int16_t runtimeGsu)
    {
        auto invocation = splitKProbeCall(compiledGsu, runtimeGsu);

        EXPECT_EQ(invocation.args.size(), sizeof(uint32_t));
        uint32_t splitK = 0;
        std::memcpy(&splitK, invocation.args.data(), sizeof(splitK));
        return splitK;
    }

    std::vector<uint8_t> emittedScalar(CustomArgSemantic semantic,
                                       rocisa::DataType  computeType,
                                       ConstantVariant   value)
    {
        auto solution = makeProbeSolution(probeDescriptor({CustomArgType::float32, semantic}));
        solution->sizeMapping.globalSplitU = 1;

        auto problem = dummyProblem();
        problem.setAlphaType(computeType);
        problem.setBetaType(computeType);

        auto              device = probeDevice();
        ContractionInputs inputs;
        inputs.alpha = value;
        inputs.beta  = value;
        StreamKSettings sk;

        auto invocation = solution->generateCustomCall(
            problem, inputs, device, sk, resolvedGSU(*solution, problem, device), false);

        auto const* bytes = static_cast<uint8_t const*>(invocation.args.data());
        return std::vector<uint8_t>(bytes, bytes + invocation.args.size());
    }
}

// The kernel wants log2(GSU). Taking it from the solution's compiled-in
// globalSplitU disagrees with the grid and workspace sizing, which are built from
// the runtime-effective GSU, so a user-supplied GSU has to win here too.
TEST(CustomKernelTest, SplitKFollowsTheRuntimeGsu)
{
    EXPECT_EQ(emittedSplitK(/*compiled*/ 1, /*runtime*/ 8), 3u);
    EXPECT_EQ(emittedSplitK(/*compiled*/ 1, /*runtime*/ 4), 2u);
    EXPECT_EQ(emittedSplitK(/*compiled*/ 8, /*runtime*/ 1), 0u);
}

// With no runtime override the effective GSU falls back to the compiled value, so
// the emitted argument is unchanged for kernels that never set one.
TEST(CustomKernelTest, SplitKFallsBackToTheCompiledGsu)
{
    EXPECT_EQ(emittedSplitK(/*compiled*/ 1, /*runtime*/ 0), 0u);
    EXPECT_EQ(emittedSplitK(/*compiled*/ 16, /*runtime*/ 0), 4u);
}

TEST(CustomKernelTest, InternalArgPackingRunsOnlyWhenRequested)
{
    using S = CustomArgSemantic;
    auto problem = dummyProblem();
    problem.setParams().setGSU(4096);
    auto device = probeDevice();
    auto pack = [&](S semantic) {
        auto descriptor   = probeDescriptor({CustomArgType::uint32, semantic});
        descriptor.grid.y = CustomGridSize::TilesYGSU;
        auto solution = makeProbeSolution(std::move(descriptor));
        solution->internalArgsSupport.version = 3;
        solution->sizeMapping.globalSplitU    = 1;
        return solution->generateCustomCall(
            problem, ContractionInputs{}, device, StreamKSettings{},
            resolvedGSU(*solution, problem, device), false);
    };

    // This GSU fits the external kernel's log2 field but not Tensile's internal word.
    auto invocation = pack(S::SplitK);
    ASSERT_EQ(invocation.args.size(), sizeof(uint32_t));
    uint32_t splitK = 0;
    std::memcpy(&splitK, invocation.args.data(), sizeof(splitK));
    EXPECT_EQ(splitK, 12u);

    for(auto semantic : {S::InternalArgs, S::InternalArgs1, S::TensileInternalArg0,
                         S::TensileInternalArg1})
    {
        SCOPED_TRACE(toString(semantic));
        EXPECT_THROW(pack(semantic), std::runtime_error);
    }
}

TEST(CustomKernelTest, ResolvedSplitIsPackedAndFlattensGrid)
{
    using S = CustomArgSemantic;
    auto descriptor = probeDescriptor({CustomArgType::uint32, S::InternalArgs});
    descriptor.args.push_back({CustomArgType::uint32, S::NumWorkGroups});
    descriptor.grid.y = CustomGridSize::TilesYGSU;
    auto solution = makeProbeSolution(std::move(descriptor));
    solution->internalArgsSupport.version = 1;
    solution->internalArgsSupport.gsu     = true;
    solution->sizeMapping.globalSplitU    = 1;
    auto problem = dummyProblem();
    auto device = probeDevice();

    // A caller-supplied split must win over the solution's default of one.
    GSUSettings resolved{0, GSUSettings::Split{.autoGsu = 4, .gsu = 4}};
    auto packed = solution->generateCustomCall(
        problem, ContractionInputs{}, device, StreamKSettings{}, resolved, false);
    ASSERT_EQ(packed.args.size(), 2 * sizeof(uint32_t));
    uint32_t words[2] = {};
    std::memcpy(words, packed.args.data(), sizeof(words));
    
    constexpr uint32_t gsuMask = 0x3fffu;
    EXPECT_EQ(words[0] & gsuMask, 4u);
    EXPECT_EQ(packed.numWorkGroups.y, 1u);
    EXPECT_EQ(words[1], packed.numWorkGroups.x);

    auto direct = solution->generateCustomCall(
        problem, ContractionInputs{}, device, StreamKSettings{},
        resolvedGSU(*solution, problem, device), false);
    EXPECT_EQ(packed.numWorkGroups.x, 4 * direct.numWorkGroups.x);
}

// A layout version out of range is reported as that, not as a version-1 descriptor.
TEST(CustomKernelTest, OutOfRangeLayoutVersionIsNotCheckedAsVersionOne)
{
    for(int version : {-1, 3})
    {
        SCOPED_TRACE(version);
        try
        {
            auto solution = ContractionSolution::Create(
                probeDescriptor({CustomArgType::address, CustomArgSemantic::AddressWorkspace}),
                version);
            solution->validateKernelArgumentDescriptor();
            ADD_FAILURE() << "an out-of-range layout version was accepted";
        }
        catch(std::runtime_error const& e)
        {
            EXPECT_STREQ(e.what(), "Invalid persistent loop argument layout for execution policy");
        }
    }
}

// A split-K kernel reduces into D only once every GSU slice of a tile has arrived,
// so TilesYGSU has to launch one row of work groups per slice, following the
// runtime-effective GSU like the SplitK argument does.
TEST(CustomKernelTest, TilesYGsuLaunchesEveryGsuSlice)
{
    auto const unsplit = splitKProbeCall(/*compiled*/ 1, /*runtime*/ 0).numWorkGroups;

    auto const compiled = splitKProbeCall(/*compiled*/ 16, /*runtime*/ 0).numWorkGroups;
    EXPECT_EQ(compiled.x, unsplit.x);
    EXPECT_EQ(compiled.y, 16 * unsplit.y);
    EXPECT_EQ(compiled.z, unsplit.z);

    EXPECT_EQ(splitKProbeCall(/*compiled*/ 1, /*runtime*/ 4).numWorkGroups.y, 4 * unsplit.y);
    EXPECT_EQ(splitKProbeCall(/*compiled*/ 0, /*runtime*/ 0).numWorkGroups.y, unsplit.y);
    EXPECT_EQ(
        splitKProbeCall(/*compiled*/ 1, /*runtime*/ 0, CustomGridSize::TilesY).numWorkGroups.y,
        unsplit.y);
}

// A grid with no GSU term would launch one slice per tile and report success with
// D unwritten, so a split-K launch on one has to fail instead.
TEST(CustomKernelTest, GridWithoutGsuTermRejectsSplitK)
{
    EXPECT_THROW(splitKProbeCall(/*compiled*/ 16, /*runtime*/ 0, CustomGridSize::TilesY),
                 std::runtime_error);
    EXPECT_THROW(splitKProbeCall(/*compiled*/ 1, /*runtime*/ 4, CustomGridSize::TilesY),
                 std::runtime_error);
    EXPECT_NO_THROW(splitKProbeCall(/*compiled*/ 1, /*runtime*/ 0, CustomGridSize::TilesY));
}

namespace
{
    ContractionProblemGemm tilesKProblem(size_t m, size_t n, size_t k, size_t batch = 1)
    {
        return ContractionProblemGemm::GEMM(false, false, m, n, k, m, k, m, 1.0, false, batch);
    }

    // A kernel that splits K over workgroups and reduces the splits itself, like
    // vLLM's wvSplitKrc: m tiles across x, one workgroup per K block down y.
    CustomKernel tilesKDescriptor()
    {
        auto descriptor = probeDescriptor(
            {CustomArgType::address, CustomArgSemantic::AddressWorkspace});
        descriptor.macrotile = TensileLite::dim3(16, 32, 256);
        descriptor.grid
            = {CustomGridSize::TilesX, CustomGridSize::TilesK, CustomGridSize::One};
        descriptor.workspaceType         = CustomWorkspaceType::TilesKPartials;
        descriptor.workspaceSizePerElemC = 4;
        return descriptor;
    }

    std::shared_ptr<ContractionSolution> makeTilesKSolution(CustomKernel descriptor)
    {
        auto solution                      = makeProbeSolution(std::move(descriptor));
        solution->sizeMapping.globalSplitU = 1;
        return solution;
    }
}

// TilesK launches one workgroup per macrotile depth of K, a partial last block
// included.
TEST(CustomKernelTest, TilesKLaunchesOneWorkgroupPerKBlock)
{
    auto              solution = makeTilesKSolution(tilesKDescriptor());
    auto              device   = probeDevice();
    ContractionInputs inputs;
    StreamKSettings   sk;

    for(auto const& [k, blocks] :
        std::array<std::pair<size_t, uint32_t>, 4>{{{256, 1}, {257, 2}, {1000, 4}, {4096, 16}}})
    {
        auto const problem = tilesKProblem(100, 20, k);
        auto const call    = solution->generateCustomCall(
            problem, inputs, device, sk, resolvedGSU(*solution, problem, device), false);
        EXPECT_EQ(call.numWorkGroups.x, 7u) << "K " << k; // ceil(100 / 16)
        EXPECT_EQ(call.numWorkGroups.y, blocks) << "K " << k;
        EXPECT_EQ(call.numWorkGroups.z, 1u) << "K " << k;
    }

    auto noDepth    = tilesKDescriptor();
    noDepth.macrotile.z = 0;
    auto noDepthSolution = makeTilesKSolution(std::move(noDepth));
    auto const noDepthProblem = tilesKProblem(100, 20, 1000);
    EXPECT_THROW(noDepthSolution->generateCustomCall(
                     noDepthProblem, inputs, device, sk,
                     resolvedGSU(*noDepthSolution, noDepthProblem, device), false),
                 std::invalid_argument);
}

// The partials take one macrotile per workgroup and batch, so a kernel whose rows
// and tokens stop short of the tile edges still fits.
TEST(CustomKernelTest, TilesKPartialsReserveATilePerWorkgroup)
{
    auto solution = makeTilesKSolution(tilesKDescriptor());
    auto device   = probeDevice();

    // 7 x 1 tiles of 16 x 32, 4 K blocks, 4 bytes per element.
    EXPECT_EQ(solution->requiredWorkspaceSize(tilesKProblem(100, 20, 1000), device),
              7u * 16 * 32 * 4 * 4);
    EXPECT_EQ(solution->requiredWorkspaceSize(tilesKProblem(100, 20, 1000, 3), device),
              3u * 7 * 16 * 32 * 4 * 4);

    // WorkspaceCheck drops a solution that throws std::invalid_argument.
    auto noDepth        = tilesKDescriptor();
    noDepth.macrotile.z = 0;
    auto noDepthSolution = makeTilesKSolution(std::move(noDepth));
    EXPECT_THROW(noDepthSolution->requiredWorkspaceSize(tilesKProblem(100, 20, 1000), device),
                 std::invalid_argument);

    auto noWorkspace                     = tilesKDescriptor();
    noWorkspace.workspaceType            = CustomWorkspaceType::None;
    noWorkspace.workspaceSizePerElemC    = 0;
    auto noWorkspaceSolution = makeTilesKSolution(std::move(noWorkspace));
    EXPECT_EQ(noWorkspaceSolution->requiredWorkspaceSize(tilesKProblem(100, 20, 1000), device),
              0u);
}

// A custom kernel declares alpha and beta as 32-bit slots, so a narrower compute
// type has to be widened before it is written or every argument after it shifts.
// KernelArguments only widens an argument spelled exactly "alpha" or "beta".
TEST(CustomKernelTest, ScalarsFillTheDeclaredThirtyTwoBitSlot)
{
    for(auto semantic : {CustomArgSemantic::Alpha, CustomArgSemantic::Beta})
    {
        EXPECT_EQ(emittedScalar(semantic, rocisa::DataType::Float, 1.5f).size(),
                  sizeof(float));

        auto const fromHalf
            = emittedScalar(semantic, rocisa::DataType::Half, static_cast<Half>(1.5f));
        ASSERT_EQ(fromHalf.size(), sizeof(float));

        float widened = 0.0f;
        std::memcpy(&widened, fromHalf.data(), sizeof(widened));
        EXPECT_EQ(widened, 1.5f);

        EXPECT_EQ(
            emittedScalar(semantic, rocisa::DataType::BFloat16, static_cast<BFloat16>(1.5f))
                .size(),
            sizeof(float));
    }
}

namespace
{
    // hipBLASLt passes compact scales; the TensileLite client uses the padded
    // descriptor. Keep both caller layouts available to the argument probes.
    ContractionProblemGemm mxScaleProblem(size_t M,
                                          size_t N,
                                          size_t K,
                                          bool   transA,
                                          bool   transB,
                                          int    mxBlock      = 32,
                                          bool   packedScales = true)
    {
        auto problem = ContractionProblemGemm::GEMM_Strides(transA,
                                                            transB,
                                                            rocisa::DataType::Float4,
                                                            rocisa::DataType::Float4,
                                                            rocisa::DataType::BFloat16,
                                                            rocisa::DataType::BFloat16,
                                                            M,
                                                            N,
                                                            K,
                                                            1,
                                                            transA ? K : M,
                                                            transA ? K * M : M * K,
                                                            transB ? N : K,
                                                            transB ? N * K : K * N,
                                                            M,
                                                            M * N,
                                                            M,
                                                            M * N,
                                                            0.0);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setMXScaleA(rocisa::DataType::E8, mxBlock);
        problem.setMXScaleB(rocisa::DataType::E8, mxBlock);
        problem.setCustomKernelMXScalesArePacked(packedScales);
        return problem;
    }

    // The int64 this problem emits into a probe kernel's scale-stride slot.
    int64_t emittedScaleStride(CustomArgSemantic             semantic,
                               ContractionProblemGemm const& problem,
                               int                           argsVersion       = 0,
                               bool                          useInitialStrides = false)
    {
        auto   descriptor   = probeDescriptor({CustomArgType::int64, semantic});
        size_t strideOffset = 0;
        if(argsVersion == 1)
        {
            // Create() accepts version 1 only with its two scheduling words.
            descriptor.args.insert(
                descriptor.args.begin(),
                {CustomArgDefinition{CustomArgType::uint32, CustomArgSemantic::ItersPerTile},
                 CustomArgDefinition{CustomArgType::uint32, CustomArgSemantic::PersistentGrid}});
            descriptor.generated = true;
            strideOffset         = 2 * sizeof(uint32_t);
        }

        auto solution = ContractionSolution::Create(std::move(descriptor), argsVersion);
        configureProbeSizeMapping(*solution);
        solution->sizeMapping.globalSplitU        = 1;
        solution->problemType.useInitialStridesAB = useInitialStrides;
        if(argsVersion == 1)
        {
            // Version 1 is valid only for a persistent data-parallel solution
            // with KernArgsVersion 3.
            solution->internalArgsSupport.version        = 3;
            solution->sizeMapping.tileProcessingStrategy = TileProcessingStrategy::DataParallel;
        }

        auto              device = probeDevice();
        ContractionInputs inputs;
        StreamKSettings   sk;

        auto invocation = solution->generateCustomCall(
            problem, inputs, device, sk, resolvedGSU(*solution, problem, device), false);

        EXPECT_EQ(invocation.args.size(), strideOffset + sizeof(int64_t));
        int64_t stride = 0;
        if(invocation.args.size() == strideOffset + sizeof(int64_t))
            std::memcpy(&stride,
                        static_cast<char const*>(invocation.args.data()) + strideOffset,
                        sizeof(stride));
        return stride;
    }
}

// A compact buffer needs the unpadded pitch when ceil(K/mxBlock) is not a
// multiple of 8; using the descriptor pitch would misaddress later rows.
TEST(CustomKernelTest, ScaleStrideIsCompactNotPadded)
{
    // TN: K is the fast (bound) dim of both A and B, so the padded K-block count
    // would leak straight into the stride.
    struct
    {
        size_t  K;
        int64_t compact;
        int64_t padded;
    } const tnCases[] = {
        {128, 4, 8}, // ceil(K/32) = 4  -> padded to 8
        {384, 12, 16}, // ceil(K/32) = 12 -> padded to 16
        {256, 8, 8}, // ceil(K/32) = 8  -> already aligned, the two agree
    };

    for(auto const& c : tnCases)
    {
        auto problem = mxScaleProblem(64, 64, c.K, /*transA*/ true, /*transB*/ false);

        // The descriptor really does carry the padding; we are diverging from it.
        EXPECT_EQ(problem.mxsa().strides()[1], static_cast<size_t>(c.padded)) << "K=" << c.K;
        EXPECT_EQ(problem.mxsb().strides()[1], static_cast<size_t>(c.padded)) << "K=" << c.K;

        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA0, problem), c.compact)
            << "K=" << c.K;
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB0, problem), c.compact)
            << "K=" << c.K;
    }
}

// Both argument versions must preserve the caller's batch layout, including
// padding in the free dimension as well as the K-block dimension.
TEST(CustomKernelTest, ScaleBatchStrideFollowsTheCallerBuffer)
{
    auto packedProblem = mxScaleProblem(60, 60, 128, true, false);
    EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA1, packedProblem), 4 * 60);
    EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB1, packedProblem), 4 * 60);
    for(bool packed : {false, true})
    {
        SCOPED_TRACE(::testing::Message() << "packed=" << packed);
        auto          problem  = mxScaleProblem(60, 60, 128, true, false, 32, packed);
        const int64_t expected = packed ? 4 * 60 : 8 * 64;
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA1, problem, 1), expected);
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB1, problem, 1), expected);
    }
}

TEST(CustomKernelTest, ScaleStridesIncludeTheInitialStrideForDataParallelArgs)
{
    for(bool packed : {false, true})
    {
        SCOPED_TRACE(::testing::Message() << "packed=" << packed);
        auto problem = mxScaleProblem(60, 60, 128, true, false, 32, packed);
        // With initial strides enabled, slots 0 and 1 describe tensor dimensions 0 and 1.
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA0, problem, 1, true), 1);
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB0, problem, 1, true), 1);
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA1, problem, 1, true),
                  packed ? 4 : 8);
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB1, problem, 1, true),
                  packed ? 4 : 8);
    }
}

TEST(CustomKernelTest, ScaleStrideRoundsUpPartialBlocks)
{
    for(int block : {16, 32})
    {
        SCOPED_TRACE(::testing::Message() << "block=" << block);
        auto          problem  = mxScaleProblem(60, 60, 129, true, false, block);
        const int64_t expected = block == 16 ? 9 : 5;
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA0, problem), expected);
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB0, problem), expected);
    }
}

// The TensileLite client allocates and fills the descriptor's padded layout.
// Compact strides would make some rows read padding instead of their scales.
TEST(CustomKernelTest, ScaleStrideFollowsDescriptorWhenCallerDoesNotPack)
{
    struct
    {
        size_t  K;
        int64_t padded; // what the descriptor says, and what must be emitted
    } const tnCases[] = {
        {128, 8}, // ceil(K/32) = 4  -> padded to 8;  packed would have said 4
        {384, 16}, // ceil(K/32) = 12 -> padded to 16; packed would have said 12
        {256, 8}, // ceil(K/32) = 8  -> already aligned, the two agree
    };

    for(auto const& c : tnCases)
    {
        auto problem = mxScaleProblem(
            64, 64, c.K, /*transA*/ true, /*transB*/ false, /*mxBlock*/ 32, /*packedScales*/ false);

        EXPECT_EQ(problem.mxsa().strides()[1], static_cast<size_t>(c.padded)) << "K=" << c.K;
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA0, problem), c.padded)
            << "K=" << c.K;
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB0, problem), c.padded)
            << "K=" << c.K;
    }

    // Same for the K-slow orientation the packed path handles specially.
    auto nn = mxScaleProblem(
        60, 60, 128, /*transA*/ false, /*transB*/ false, /*mxBlock*/ 32, /*packedScales*/ false);
    EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA0, nn), 64);
    EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB0, nn), 8);
}

// hipBLASLt takes the A and B scale formats independently, so a pre-swizzled
// operand keeps the padded strides while the other operand gets compact ones.
TEST(CustomKernelTest, ScaleStrideFollowsEachOperandsBuffer)
{
    for(bool packedA : {false, true})
    {
        SCOPED_TRACE(::testing::Message() << "packedA=" << packedA);
        auto problem = mxScaleProblem(60, 60, 128, /*transA*/ true, /*transB*/ false);
        problem.setCustomKernelMXScaleAIsPacked(packedA);
        problem.setCustomKernelMXScaleBIsPacked(!packedA);

        // ceil(128/32) = 4 K-blocks pad to 8, and M = N = 60 pad to 64.
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA0, problem), packedA ? 4 : 8);
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB0, problem), packedA ? 8 : 4);
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA1, problem, 1),
                  packedA ? 4 * 60 : 8 * 64);
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB1, problem, 1),
                  packedA ? 8 * 64 : 4 * 60);
    }
}

// NN places K on different stored axes in A and B. Unaligned M and K make
// compact and padded pitches differ for both operands.
TEST(CustomKernelTest, ScaleStrideIsCompactForEitherBoundDimension)
{
    auto problem = mxScaleProblem(60, 60, 128, /*transA*/ false, /*transB*/ false);

    // A: bound dim is index 1, so the stride is A's free dim, padded to 32.
    EXPECT_EQ(problem.mxsa().strides()[1], 64u);
    EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleA0, problem), 60);

    // B: bound dim is index 0, so the stride is the K-block count, padded to 8.
    EXPECT_EQ(problem.mxsb().strides()[1], 8u);
    EXPECT_EQ(emittedScaleStride(CustomArgSemantic::StrideScaleB0, problem), 4);
}

// rocRoller's non-TN MX kernels read the K extent of A's scale tensor, which
// does not depend on the layout.
TEST(CustomKernelTest, SizeSumScaleAIsTheScaleBlockCountAlongK)
{
    for(bool transA : {true, false})
    {
        SCOPED_TRACE(::testing::Message() << "transA=" << transA);
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::SizeSumScaleA,
                                     mxScaleProblem(64, 64, 128, transA, false)),
                  4);
        EXPECT_EQ(emittedScaleStride(CustomArgSemantic::SizeSumScaleA,
                                     mxScaleProblem(64, 64, 96, transA, true)),
                  3);
    }
}

namespace
{
    // Grid x and ComputeUnits kernarg of a persistent probe kernel.
    std::pair<size_t, int32_t> computeUnitsLaunch(int smCountTarget, int persistentMaxCUs)
    {
        auto descriptor = probeDescriptor({CustomArgType::int32, CustomArgSemantic::ComputeUnits});
        descriptor.grid
            = {CustomGridSize::ComputeUnits, CustomGridSize::One, CustomGridSize::One};
        auto solution = makeProbeSolution(std::move(descriptor));

        auto problem = dummyProblem();
        problem.setParams().setSmCountTarget(smCountTarget);
        auto device             = probeDevice();
        device.persistentMaxCUs = persistentMaxCUs;
        ContractionInputs inputs;
        StreamKSettings   sk;

        auto invocation = solution->generateCustomCall(
            problem, inputs, device, sk, resolvedGSU(*solution, problem, device), false);

        EXPECT_EQ(invocation.numWorkGroups.y, 1u);
        EXPECT_EQ(invocation.numWorkGroups.z, 1u);
        EXPECT_EQ(invocation.args.size(), sizeof(int32_t));
        int32_t cuCount = 0;
        std::memcpy(&cuCount, invocation.args.data(), sizeof(cuCount));
        return {invocation.numWorkGroups.x, cuCount};
    }
}

// Persistent skinny-GEMM kernels stride by CU count; the launch grid and the
// ComputeUnits kernarg have to be the same value.
TEST(CustomKernelTest, ComputeUnitsGridAndArgFollowHardware)
{
    constexpr int cus = TensileLite::testing::_SPX_CU;
    EXPECT_EQ(computeUnitsLaunch(0, 0), std::make_pair(size_t{cus}, int32_t{cus}));
}

// The SM-count target and persistentMaxCUs cap that value as they cap Tensile's
// persistent grids, and the tighter cap wins.
TEST(CustomKernelTest, ComputeUnitsHonorTheCuBudget)
{
    constexpr int cus = TensileLite::testing::_SPX_CU;
    EXPECT_EQ(computeUnitsLaunch(64, 0), std::make_pair(size_t{64}, int32_t{64}));
    EXPECT_EQ(computeUnitsLaunch(64, 48), std::make_pair(size_t{48}, int32_t{48}));
    EXPECT_EQ(computeUnitsLaunch(0, 96), std::make_pair(size_t{96}, int32_t{96}));
    EXPECT_EQ(computeUnitsLaunch(4 * cus, 0), std::make_pair(size_t{cus}, int32_t{cus}));
}

namespace
{
    ContractionProblemGemm rocRollerStreamKProblem(size_t m, size_t n, size_t batch = 1)
    {
        auto problem = ContractionProblemGemm::GEMM(false,
                                                    false,
                                                    m,
                                                    n,
                                                    1024,
                                                    std::max<size_t>(m, 1),
                                                    1024,
                                                    std::max<size_t>(m, 1),
                                                    1.0,
                                                    false,
                                                    batch);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        return problem;
    }

    // A rocRoller Stream-K probe kernel with square macrotiles. With no
    // occupancy recorded its grid is the CU count, capped by smCountTarget.
    // With readsKernargs it also reads its grid and data-parallel tile count;
    // without, it only launches on the grid and binds its partials.
    struct RocRollerStreamKProbe
    {
        std::shared_ptr<ContractionSolution> solution;
        ContractionProblemGemm               problem;

        RocRollerStreamKProbe(uint32_t tile,
                              int      smCountTarget,
                              bool     readsKernargs = true,
                              size_t   m             = 1024,
                              size_t   n             = 1024)
            : problem(rocRollerStreamKProblem(m, n))
        {
            auto descriptor
                = readsKernargs
                      ? probeDescriptor({CustomArgType::uint32, CustomArgSemantic::RR_SKNumWGs})
                      : probeDescriptor(
                            {CustomArgType::address, CustomArgSemantic::AddressWorkspace});
            if(readsKernargs)
                descriptor.args.push_back(
                    {CustomArgType::uint32, CustomArgSemantic::RR_SKNumDPTiles});
            descriptor.macrotile = TensileLite::dim3(tile, tile, 128);
            descriptor.grid
                = {CustomGridSize::RocRollerStreamKGrid, CustomGridSize::One, CustomGridSize::One};
            solution = makeProbeSolution(std::move(descriptor));
            problem.setParams().setSmCountTarget(smCountTarget);
        }

        // The descriptor is fixed once a solution exists, so rebuild it and
        // carry over the sizeMapping edits made so far.
        void setOccupancy(int occupancy)
        {
            auto descriptor        = solution->getCustomKernel();
            descriptor.occupancy   = occupancy;
            auto const sizeMapping = solution->sizeMapping;
            solution               = makeProbeSolution(std::move(descriptor));
            solution->sizeMapping  = sizeMapping;
        }

        KernelInvocation launch() const
        {
            ContractionInputs inputs;
            StreamKSettings   sk;
            return solution->generateCustomCall(
                problem, inputs, probeDevice(), sk, resolvedGSU(*solution, problem, probeDevice()), false);
        }

        bool refused() const
        {
            return !solution->isSolutionSupported(problem, probeDevice());
        }
    };
}

TEST(CustomKernelTest, RocRollerPacksWgmAndStreamKInOneDescriptor)
{
    RocRollerStreamKProbe probe(128, 48);
    auto descriptor = probe.solution->getCustomKernel();
    descriptor.args.insert(descriptor.args.begin(),
                           {CustomArgType::int64, CustomArgSemantic::RR_NumTilesM});
    probe.solution = makeProbeSolution(std::move(descriptor));

    auto const invocation = probe.launch();
    int64_t    numTilesM  = 0;
    uint32_t   streamK[2] = {};
    ASSERT_EQ(invocation.args.size(), sizeof(numTilesM) + sizeof(streamK));
    auto const* packed = static_cast<unsigned char const*>(invocation.args.data());
    std::memcpy(&numTilesM, packed, sizeof(numTilesM));
    std::memcpy(streamK, packed + sizeof(numTilesM), sizeof(streamK));
    EXPECT_EQ(numTilesM, 8);
    EXPECT_EQ(streamK[0], invocation.numWorkGroups.x);
    EXPECT_EQ(streamK[1], 0u);
}

TEST(CustomKernelTest, RocRollerWriterPreservesMixedArgumentOrderAndRawGrid)
{
    using Arg  = CustomArgSemantic;
    using Grid = CustomGridSize;

    RocRollerStreamKProbe probe(128, 48, true, 1024, 768);
    auto                  descriptor = probe.solution->getCustomKernel();
    descriptor.grid = {Grid::TilesX, Grid::RocRollerStreamKGrid, Grid::TilesY};
    descriptor.args = {{CustomArgType::int32, Arg::RR_WorkgroupMapping, 4},
                       {CustomArgType::uint32, Arg::SizeFree0},
                       {CustomArgType::uint32, Arg::RR_SKNumWGs},
                       {CustomArgType::uint32, Arg::SizeFree1},
                       {CustomArgType::uint32, Arg::RR_SKNumDPTiles}};
    probe.solution = makeProbeSolution(std::move(descriptor));

    auto const device = probeDevice();
    for(bool debug : {false, true})
    {
        SCOPED_TRACE(debug);
        auto const gsu = resolvedGSU(*probe.solution, probe.problem, device);
        auto const invocation = debug ? probe.solution->generateCustomCall(
                                           probe.problem, {}, device, {}, gsu, true)
                                      : probe.launch();
        EXPECT_EQ(invocation.numWorkGroups.x, 8u);
        EXPECT_EQ(invocation.numWorkGroups.y, 48u);
        EXPECT_EQ(invocation.numWorkGroups.z, 6u);
        std::array<uint32_t, 6> const expected{2, 0, 1024, 48, 768, 0};
        ASSERT_EQ(invocation.args.size(), expected.size() * sizeof(uint32_t));
        EXPECT_EQ(std::memcmp(invocation.args.data(), expected.data(), invocation.args.size()), 0);
    }
}

TEST(CustomKernelTest, RocRollerStreamKGridMixesWithOrdinaryGridAxes)
{
    using Grid = CustomGridSize;
    for(auto zMode : {Grid::TilesY, Grid::RocRollerStreamKGrid})
    {
        SCOPED_TRACE(toString(zMode));
        RocRollerStreamKProbe probe(128, 48, true, 1024, 768);
        auto descriptor = probe.solution->getCustomKernel();
        descriptor.grid = {Grid::TilesX, Grid::RocRollerStreamKGrid, zMode};
        probe.solution  = makeProbeSolution(std::move(descriptor));

        auto const invocation = probe.launch();
        EXPECT_EQ(invocation.numWorkGroups.x, 8u);
        EXPECT_EQ(invocation.numWorkGroups.y, 48u);
        EXPECT_EQ(invocation.numWorkGroups.z, zMode == Grid::TilesY ? 6u : 48u);
        ASSERT_EQ(invocation.args.size(), 2 * sizeof(uint32_t));
        uint32_t words[2] = {};
        std::memcpy(words, invocation.args.data(), sizeof(words));
        EXPECT_EQ(words[0], invocation.numWorkGroups.y);
    }
}

TEST(CustomKernelTest, RocRollerStreamKLaunchRejectsNonAmdGpuHardware)
{
    struct NonAmdGpu final : Hardware
    {
        size_t id() const override { return 0; }
        std::string description() const override { return "test hardware"; }
        std::string archName() const override { return "test"; }
    };

    RocRollerStreamKProbe probe(128, 48);
    EXPECT_THROW(probe.solution->generateCustomCall(
                     probe.problem,
                     ContractionInputs{},
                     NonAmdGpu{},
                     StreamKSettings{},
                     GSUSettings{0, GSUSettings::Split{.autoGsu = 1, .gsu = 1}}, false),
                 std::runtime_error);
}

// The launch grid and the numWGs kernarg are one value, and a rocRoller Stream-K
// kernel launches exactly where its grid leaves no data-parallel tiles: up to
// but not including two tiles per workgroup. Selection refuses the same points.
TEST(CustomKernelTest, RocRollerStreamKLaunchRefusesDataParallelTiles)
{
    constexpr uint32_t cus = TensileLite::testing::_SPX_CU;

    // 1024x1024 in 128x128 tiles is 64 tiles.
    struct Case
    {
        int  grid;
        bool launches;
    };
    for(Case c : {Case{0, true}, // 64 tiles < 256 workgroups
                  Case{64, true}, // tiles == grid
                  Case{48, true}, // grid < tiles < 2 * grid
                  Case{33, true}, // just below 2 * grid
                  Case{32, false}, // tiles == 2 * grid
                  Case{8, false}})
    {
        uint32_t const        grid = c.grid == 0 ? cus : static_cast<uint32_t>(c.grid);
        RocRollerStreamKProbe probe(128, c.grid);
        EXPECT_EQ(probe.refused(), !c.launches) << "grid " << grid;
        if(!c.launches)
        {
            EXPECT_THROW(probe.launch(), RocRoller::StreamKDataParallelError) << "grid " << grid;
            continue;
        }
        auto const fits = probe.launch();
        EXPECT_EQ(fits.numWorkGroups.x, grid);
        ASSERT_EQ(fits.args.size(), 2 * sizeof(uint32_t));
        uint32_t args[2] = {};
        std::memcpy(args, fits.args.data(), sizeof(args));
        EXPECT_EQ(args[0], grid);
        EXPECT_EQ(args[1], 0u) << "grid " << grid;
    }

    // 4096 tiles of 16x16 on the full grid: 16 per workgroup.
    EXPECT_THROW(RocRollerStreamKProbe(16, 0).launch(), RocRoller::StreamKDataParallelError);
}

// The refusal hangs off the grid, not off the kernargs: a kernel that only
// launches on rocRoller's grid is refused at the same point.
TEST(CustomKernelTest, RocRollerStreamKGridAloneIsEnoughToRefuse)
{
    EXPECT_EQ(RocRollerStreamKProbe(128, 33, false).launch().numWorkGroups.x, 33u);
    RocRollerStreamKProbe const tooSmall(128, 32, false);
    EXPECT_TRUE(tooSmall.refused());
    EXPECT_THROW(tooSmall.launch(), RocRoller::StreamKDataParallelError);
}

TEST(CustomKernelTest, RocRollerStreamKKernargsUseTheGridEvenWithOrdinaryLaunchGeometry)
{
    RocRollerStreamKProbe probe(128, 33);
    auto                  descriptor = probe.solution->getCustomKernel();
    descriptor.grid = {CustomGridSize::One, CustomGridSize::One, CustomGridSize::One};
    probe.solution  = makeProbeSolution(std::move(descriptor));

    auto invocation = probe.launch();
    EXPECT_EQ(invocation.numWorkGroups.x, 1u);
    ASSERT_EQ(invocation.args.size(), 2 * sizeof(uint32_t));
    uint32_t numWGs = 0;
    std::memcpy(&numWGs, invocation.args.data(), sizeof(numWGs));
    EXPECT_EQ(numWGs, 33u);
}

// An empty problem has no tiles, on which origami divides by zero: the grid
// falls back to the CU budget without reaching it, and nothing is refused.
TEST(CustomKernelTest, RocRollerStreamKEmptyProblemLaunches)
{
    hip::HipAMDGPU device;
    device.processor          = AMDGPU::Processor::gfx950;
    device.computeUnitCount   = TensileLite::testing::_SPX_CU;
    device.analyticalHardware = std::make_shared<origami::hardware_t>(
        origami::hardware_t::get_hardware_for_arch(origami::hardware_t::architecture_t::gfx950,
                                                   TensileLite::testing::_SPX_CU,
                                                   163840,
                                                   262144,
                                                   4 * 1024 * 1024,
                                                   2100000));

    for(auto [m, n] : {std::pair<size_t, size_t>{0, 1024}, {1024, 0}, {0, 0}})
    {
        RocRollerStreamKProbe probe(128, 16, true, m, n);
        probe.setOccupancy(2);
        EXPECT_TRUE(probe.solution->isSolutionSupported(probe.problem, device)) << m << "x" << n;
        ContractionInputs inputs;
        StreamKSettings   sk;
        auto const        launch = probe.solution->generateCustomCall(
            probe.problem, inputs, device, sk, resolvedGSU(*probe.solution, probe.problem, device), false);
        EXPECT_EQ(launch.numWorkGroups.x, 16u) << m << "x" << n;
    }
}

// Occupancy 19 on a 16x16 tile of a 2048x2048 problem is a data-parallel
// origami answer: one workgroup per tile, 16384 of them, wider than the
// flag slot. The launch must keep that grid. Clamping it to the slot would
// leave eight tiles per workgroup and the data-parallel check would refuse
// a problem rocRoller runs. The numWGs kernarg is the same value.
TEST(CustomKernelTest, RocRollerStreamKOrigamiGridIsNotClamped)
{
    hip::HipAMDGPU device;
    device.processor          = AMDGPU::Processor::gfx950;
    device.computeUnitCount   = TensileLite::testing::_SPX_CU;
    device.analyticalHardware = std::make_shared<origami::hardware_t>(
        origami::hardware_t::get_hardware_for_arch(origami::hardware_t::architecture_t::gfx950,
                                                   TensileLite::testing::_SPX_CU,
                                                   163840,
                                                   262144,
                                                   4 * 1024 * 1024,
                                                   2100000));

    RocRollerStreamKProbe probe(16, 0, true, 2048, 2048);
    probe.setOccupancy(19);
    probe.solution->sizeMapping.workspaceSizePerElemC = 4;
    probe.problem.setWorkspaceSize(size_t{1} << 28);

    // launch() uses the plain AMDGPU probe device, which has no origami
    // hardware, so the grid would be the CU fallback. This device is the one
    // the assertion is about.
    ContractionInputs inputs;
    StreamKSettings   sk;
    auto const        launch = probe.solution->generateCustomCall(
        probe.problem, inputs, device, sk, resolvedGSU(*probe.solution, probe.problem, device), false);
    EXPECT_EQ(launch.numWorkGroups.x, 16384u);
    ASSERT_GE(launch.args.size(), sizeof(uint32_t));
    uint32_t numWGs = 0;
    std::memcpy(&numWGs, launch.args.data(), sizeof(numWGs));
    EXPECT_EQ(numWGs, 16384u);
}

// A generated kernel says Stream-K in sizeMapping, a handwritten one in its workspace type.
TEST(CustomKernelTest, IsStreamKReadsSizeMappingOrWorkspaceType)
{
    ContractionSolution generated;
    EXPECT_FALSE(generated.isStreamK());
    generated.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::StreamK;
    EXPECT_TRUE(generated.isStreamK());

    for(auto workspace : {CustomWorkspaceType::StreamK, CustomWorkspaceType::StreamKWithReduction})
    {
        auto descriptor = probeDescriptor({CustomArgType::uint32, CustomArgSemantic::SKGrid});
        descriptor.workspaceType = workspace;
        auto handwritten         = makeProbeSolution(std::move(descriptor));
        EXPECT_FALSE(handwritten->sizeMapping.isStreamK());
        EXPECT_TRUE(handwritten->isStreamK());
    }

    // A TilesKPartials kernel borrows the Stream-K flag block without being Stream-K.
    EXPECT_FALSE(makeTilesKSolution(tilesKDescriptor())->isStreamK());
}

// Only rocRoller Stream-K kernels are refused, and only they resolve its grid.
TEST(CustomKernelTest, OnlyRocRollerStreamKKernelsUseItsGrid)
{
    // 4096 tiles of 16x16 would be refused on any Stream-K grid.
    auto plainDescriptor = probeDescriptor({CustomArgType::uint32, CustomArgSemantic::SplitK});
    plainDescriptor.macrotile = TensileLite::dim3(16, 16, 128);
    auto plain = makeProbeSolution(std::move(plainDescriptor));
    EXPECT_FALSE(plain->isStreamK());
    EXPECT_TRUE(plain->isSolutionSupported(dummyProblem(), probeDevice()));

    auto wgmOnly = makeProbeSolution(
        probeDescriptor({CustomArgType::int64, CustomArgSemantic::RR_NumTilesM}));
    auto const* rocRollerWgm = dynamic_cast<RocRoller::Solution const*>(wgmOnly.get());
    ASSERT_NE(rocRollerWgm, nullptr);
    EXPECT_FALSE(wgmOnly->isStreamK());

    // The class, not a declared unroll, tells a rocRoller solution apart.
    EXPECT_FALSE(RocRoller::areRocRollerSemanticsUsed(*plain));
    EXPECT_TRUE(RocRoller::areRocRollerSemanticsUsed(*wgmOnly));
    EXPECT_EQ(wgmOnly->getCustomKernel().unroll, 0);

    auto kernargOnly = makeProbeSolution(
        probeDescriptor({CustomArgType::uint32, CustomArgSemantic::RR_SKNumWGs}));
    EXPECT_FALSE(kernargOnly->sizeMapping.isStreamK());
    EXPECT_TRUE(kernargOnly->isStreamK());
    EXPECT_TRUE(RocRoller::areRocRollerSemanticsUsed(*kernargOnly));

    auto descriptor          = probeDescriptor({CustomArgType::uint32, CustomArgSemantic::SplitK});
    descriptor.workspaceType = CustomWorkspaceType::RocRollerStreamK;
    descriptor.macrotile.z   = 128;
    auto workspaceOnly       = makeProbeSolution(descriptor);
    EXPECT_TRUE(workspaceOnly->isStreamK());
    auto problem = rocRollerStreamKProblem(1024, 1024);
    problem.setParams().setSmCountTarget(32);
    workspaceOnly->sizeMapping.workspaceSizePerElemC = 4;
    EXPECT_EQ(workspaceOnly->requiredWorkspaceSize(problem, probeDevice()), 128u * 128u * 4u * 32u);
    EXPECT_THROW(workspaceOnly->generateCustomCall(
                     problem, ContractionInputs{}, probeDevice(), StreamKSettings{},
                     resolvedGSU(*workspaceOnly, problem, probeDevice()), false),
                 RocRoller::StreamKDataParallelError);

    // A Tensile-generated kernel is never launched on rocRoller's grid.
    descriptor.generated = true;
    auto generated = makeProbeSolution(std::move(descriptor));
    EXPECT_FALSE(generated->isStreamK());
}

// A handwritten kernel that declares no workspace needs none, whichever class it is.
TEST(CustomKernelTest, HandwrittenKernelWithoutWorkspaceRequiresNone)
{
    auto const problem = dummyProblem();

    auto plain = makeProbeSolution(
        probeDescriptor({CustomArgType::uint32, CustomArgSemantic::SplitK}));
    ASSERT_FALSE(RocRoller::areRocRollerSemanticsUsed(*plain));
    ASSERT_EQ(plain->getCustomKernel().workspaceType, CustomWorkspaceType::None);
    EXPECT_EQ(plain->requiredWorkspaceSize(problem, probeDevice()), 0u);

    auto rocRoller = makeProbeSolution(
        probeDescriptor({CustomArgType::int64, CustomArgSemantic::RR_NumTilesM}));
    ASSERT_TRUE(RocRoller::areRocRollerSemanticsUsed(*rocRoller));
    ASSERT_EQ(rocRoller->getCustomKernel().workspaceType, CustomWorkspaceType::None);
    EXPECT_EQ(rocRoller->requiredWorkspaceSize(problem, probeDevice()), 0u);
}

TEST(CustomKernelTest, RocRollerFactoryCollectsFeaturesAfterFirstOwnedArgument)
{
    using Arg = CustomArgSemantic;
    for(bool wgmFirst : {false, true})
    {
        SCOPED_TRACE(wgmFirst);
        auto descriptor = probeDescriptor({CustomArgType::uint32, Arg::SizeFree0});
        CustomArgDefinition const wgm{CustomArgType::int64, Arg::RR_NumTilesM};
        CustomArgDefinition const streamK{CustomArgType::uint32, Arg::RR_SKNumWGs};
        descriptor.args.push_back(wgmFirst ? wgm : streamK);
        descriptor.args.push_back(wgmFirst ? streamK : wgm);

        auto solution = makeProbeSolution(std::move(descriptor));
        ASSERT_TRUE(RocRoller::areRocRollerSemanticsUsed(*solution));
        EXPECT_TRUE(solution->isStreamK());
    }
}

TEST(CustomKernelTest, GeneratedDescriptorStaysOnTheGeneratedPath)
{
    RocRollerStreamKProbe probe(/*tile*/ 128, /*smCountTarget*/ 48);
    auto                  descriptor = probe.solution->getCustomKernel();
    descriptor.generated             = true;
    descriptor.grid = {CustomGridSize::TilesX, CustomGridSize::TilesY, CustomGridSize::One};

    // The factory leaves generated descriptors on the normal generated path: no
    // rocRoller class, so they can't be packed as custom kernels.
    probe.solution = makeProbeSolution(std::move(descriptor));
    EXPECT_FALSE(RocRoller::areRocRollerSemanticsUsed(*probe.solution));
    EXPECT_FALSE(probe.solution->isStreamK());
    EXPECT_THROW(probe.launch(), std::runtime_error);
}

// A batch other than 1 is a refusal, not an exception that escapes selection.
TEST(CustomKernelTest, UniformSummationOrderRefusesAStreamKBatch)
{
    RocRollerStreamKProbe probe(128, 0);
    auto problem = rocRollerStreamKProblem(128, 256, 2);
    problem.setParams().setUniformSummationOrder(1);
    EXPECT_FALSE(probe.solution->uniformSummationOrderSupported(problem, probeDevice()));
}

// The flag is what admits a handwritten kernel. The RR_GEMM_ prefix does not.
TEST(CustomKernelTest, UniformSummationOrderFollowsTheDeclaredFlag)
{
    auto descriptor = probeDescriptor({CustomArgType::uint32, CustomArgSemantic::SplitK});
    descriptor.name = "RR_GEMM_probe";
    auto problem    = rocRollerStreamKProblem(128, 256);
    problem.setParams().setUniformSummationOrder(1);
    auto undeclared = makeProbeSolution(descriptor);
    EXPECT_FALSE(undeclared->uniformSummationOrderSupported(problem, probeDevice()));

    descriptor.uniformSummationOrder = true;
    auto declared = makeProbeSolution(std::move(descriptor));
    EXPECT_TRUE(declared->uniformSummationOrderSupported(problem, probeDevice()));
}

// RR_NumTilesM and RR_NumTilesN are int64. A 32-bit declaration is refused
// rather than written truncated.
TEST(CustomKernelTest, RocRollerNumTilesKernargIsEightBytes)
{
    auto descriptor = probeDescriptor({CustomArgType::int64, CustomArgSemantic::RR_NumTilesM});
    descriptor.args.push_back({CustomArgType::int64, CustomArgSemantic::RR_NumTilesN});
    auto solution = makeProbeSolution(std::move(descriptor));

    auto              problem = dummyProblem();
    ContractionInputs inputs;
    StreamKSettings   sk;
    auto const        invocation
        = solution->generateCustomCall(
            problem, inputs, probeDevice(), sk, resolvedGSU(*solution, problem, probeDevice()), false);
    EXPECT_EQ(invocation.args.size(), 2 * sizeof(int64_t));

    auto narrow = makeProbeSolution(
        probeDescriptor({CustomArgType::int32, CustomArgSemantic::RR_NumTilesM}));
    EXPECT_THROW(
        narrow->generateCustomCall(
            problem, inputs, probeDevice(), sk, resolvedGSU(*narrow, problem, probeDevice()), false),
        std::runtime_error);
}

// assembleStreamKGrid is the input assembly StreamKArgs::streamKGrid uses.
TEST(CustomKernelTest, RocRollerStreamKGridInputs)
{
    using RocRoller::assembleStreamKGrid;
    RocRoller::StreamKGridRequest req;
    req.freeA                 = {16, 32, 2};
    req.freeB                 = {64};
    req.bound                 = {8, 4};
    req.batch                 = {3};
    req.smCountTarget         = 48;
    req.computeUnitCount      = 256;
    req.persistentMaxCUs      = 0;
    req.tileM                 = 128;
    req.tileN                 = 128;
    req.tileK                 = 64;
    req.occupancy             = 2;
    req.workspaceSize         = 4096;
    req.workspaceSizePerElemC = 8;
    req.hasAnalyticalHardware = true;

    auto const plan = assembleStreamKGrid(req, StreamKFlagElements);
    EXPECT_TRUE(plan.useOrigami);
    EXPECT_EQ(plan.inputs.m, 16u * 32u * 2u);
    EXPECT_EQ(plan.inputs.n, 64u);
    EXPECT_EQ(plan.inputs.k, 32u);
    EXPECT_EQ(plan.inputs.batch, 3u);
    EXPECT_EQ(plan.inputs.numCUs, 48u);
    EXPECT_EQ(plan.inputs.workspaceSizePerElemC, 8u);

    req.smCountTarget = -4;
    EXPECT_EQ(assembleStreamKGrid(req, StreamKFlagElements).inputs.numCUs, 0u);

    // occupancy 0 never reaches origami. The grid is the CU count.
    req.smCountTarget = 0;
    req.occupancy     = 0;
    auto const noOccupancy = assembleStreamKGrid(req, StreamKFlagElements);
    EXPECT_FALSE(noOccupancy.useOrigami);
    EXPECT_EQ(noOccupancy.fallbackGrid, 256u);

    // A positive smCountTarget caps that fallback, and so does the flag region.
    req.smCountTarget = 32;
    EXPECT_EQ(assembleStreamKGrid(req, StreamKFlagElements).fallbackGrid, 32u);
    req.smCountTarget    = 0;
    req.computeUnitCount = static_cast<int>(StreamKFlagElements) + 100;
    EXPECT_EQ(assembleStreamKGrid(req, StreamKFlagElements).fallbackGrid, StreamKFlagElements);

    // Missing analytical hardware is the same fallback, even with occupancy.
    req.computeUnitCount       = 256;
    req.smCountTarget          = 40;
    req.occupancy              = 4;
    req.hasAnalyticalHardware  = false;
    auto const noHardware = assembleStreamKGrid(req, StreamKFlagElements);
    EXPECT_FALSE(noHardware.useOrigami);
    EXPECT_EQ(noHardware.fallbackGrid, 40u);
    EXPECT_EQ(noHardware.inputs.workspaceSizePerElemC, 8u);
}

// The member uses that assembly: no analytical hardware, occupancy recorded,
// grid is the smCountTarget cap. A CU count above the flag region clamps.
TEST(CustomKernelTest, RocRollerStreamKGridMemberUsesTheAssembly)
{
    RocRollerStreamKProbe probe(128, 40);
    probe.setOccupancy(4);
    EXPECT_EQ(probe.launch().numWorkGroups.x, 40u);

    hip::HipAMDGPU device;
    device.processor        = AMDGPU::Processor::gfx950;
    device.computeUnitCount = static_cast<int>(StreamKFlagElements) + 50;
    RocRollerStreamKProbe wide(128, 0);
    wide.setOccupancy(0);
    ContractionInputs inputs;
    StreamKSettings   sk;
    auto const        launch
        = wide.solution->generateCustomCall(
            wide.problem, inputs, device, sk, resolvedGSU(*wide.solution, wide.problem, device), false);
    EXPECT_EQ(launch.numWorkGroups.x, static_cast<size_t>(StreamKFlagElements));
}

namespace
{
    char const fusedPeerFlag = 0;
    char const fusedCounter  = 0;

    constexpr size_t peerGroupBytes     = FUSED_A2A_SLOT_COUNT * sizeof(void*);
    constexpr size_t peer0FlagOffset    = 0;
    constexpr size_t peer1FlagOffset    = peer0FlagOffset + peerGroupBytes;
    constexpr size_t counterOffset      = peer0FlagOffset + FUSED_A2A_MAX_RANKS * peerGroupBytes;
    constexpr size_t fusedMyRankOffset  = counterOffset + sizeof(void*);
    constexpr size_t fusedWOffset       = fusedMyRankOffset + sizeof(uint32_t);
    constexpr size_t fusedDrainOffset   = fusedWOffset + sizeof(uint32_t);
    constexpr size_t fusedAMOffset      = fusedDrainOffset + sizeof(uint32_t);
    constexpr size_t fusedNumCuOffset   = fusedAMOffset + sizeof(uint32_t);

    template <typename T>
    T packedAt(KernelArguments const& args, size_t offset)
    {
        T result{};
        std::memcpy(&result, static_cast<uint8_t const*>(args.data()) + offset, sizeof(T));
        return result;
    }

    KernelInvocation fusedCustomCall(FusedA2A mode        = FusedA2A::GemmA2A,
                                     int      fixedWGM    = std::numeric_limits<int>::max(),
                                     void*    myBuf       = nullptr,
                                     int16_t  compiledGsu = 1,
                                     int16_t  runtimeGsu  = 0,
                                     bool     singleCall  = false)
    {
        auto descriptor
            = probeDescriptor({CustomArgType::uint32, CustomArgSemantic::FusedA2ASegment});
        descriptor.generated = singleCall;
        auto owner     = makeProbeSolution(std::move(descriptor));
        auto& solution = *owner;
        solution.problemType.fusedA2A     = mode;
        solution.sizeMapping.globalSplitU = compiledGsu;
        if(singleCall)
        {
            solution.sizeMapping.workGroupSize     = TensileLite::dim3(256, 1, 1);
            solution.sizeMapping.waveNum           = 4;
            solution.sizeMapping.matrixInstruction = {16, 16, 4, 1};
            solution.sizeMapping.CUOccupancy       = 1;
        }

        auto problem = dummyProblem();
        problem.setFusedA2A(mode);
        problem.setParams().setGSU(runtimeGsu);
        problem.setWorld(2);
        problem.setFusedA2AExtent(256);

        FusedA2APeerFields peer0{};
        peer0[FUSED_A2A_SLOT_FLAG_PTR] = const_cast<char*>(&fusedPeerFlag);

        FusedA2APeerFields peer1{};
        peer1[FUSED_A2A_SLOT_BUF_PTR] = myBuf;

        ContractionInputs inputs;
        inputs.fusedA2APeers   = {peer0, peer1};
        inputs.fusedA2ACounter = const_cast<char*>(&fusedCounter);
        inputs.fusedA2AMyRank  = 1;
        inputs.fusedA2ADrain   = FUSED_A2A_DRAIN_RECV;

        auto device     = probeDevice();
        device.fixedWGM = fixedWGM;
        if(singleCall)
            return solution.generateSingleCall<false>(
                problem, inputs, device, StreamKSettings{}, resolvedGSU(solution, problem, device));
        return solution.generateCustomCall(
            problem, inputs, device, StreamKSettings{}, resolvedGSU(solution, problem, device), false);
    }
}

TEST(CustomKernelTest, FusedSegmentPacksEveryField)
{
    auto fused = fusedCustomCall();
    ASSERT_EQ(fused.args.size(), FUSED_A2A_SEGMENT_BYTES);

    EXPECT_EQ(packedAt<void*>(fused.args, peer0FlagOffset), const_cast<char*>(&fusedPeerFlag));
    EXPECT_EQ(packedAt<void*>(fused.args, peer1FlagOffset), nullptr);
    EXPECT_EQ(packedAt<void*>(fused.args, counterOffset), const_cast<char*>(&fusedCounter));
    EXPECT_EQ(packedAt<uint32_t>(fused.args, fusedMyRankOffset), 1u);
    EXPECT_EQ(packedAt<uint32_t>(fused.args, fusedWOffset), 2u);
    EXPECT_EQ(packedAt<uint32_t>(fused.args, fusedDrainOffset), FUSED_A2A_DRAIN_RECV);
    EXPECT_EQ(packedAt<uint32_t>(fused.args, fusedAMOffset), 256u);
    EXPECT_EQ(packedAt<uint32_t>(fused.args, fusedNumCuOffset),
              static_cast<uint32_t>(TensileLite::testing::_SPX_CU));
}

TEST(CustomKernelTest, A2AGemmRejectsANegativeRuntimeWgm)
{
    EXPECT_NO_THROW(fusedCustomCall(FusedA2A::A2AGemm));
    EXPECT_THROW(fusedCustomCall(FusedA2A::A2AGemm, -8), std::runtime_error);
    EXPECT_NO_THROW(fusedCustomCall(FusedA2A::GemmA2A, -8));
}

TEST(CustomKernelTest, A2AGemmRejectsAMisalignedA2ABuf)
{
    alignas(128) static char buf[256];
    constexpr int            defaultWGM = std::numeric_limits<int>::max();
    EXPECT_NO_THROW(fusedCustomCall(FusedA2A::A2AGemm, defaultWGM, buf));
    EXPECT_THROW(fusedCustomCall(FusedA2A::A2AGemm, defaultWGM, buf + 64), std::runtime_error);
    EXPECT_NO_THROW(fusedCustomCall(FusedA2A::GemmA2A, defaultWGM, buf + 64));
}

TEST(CustomKernelTest, GemmA2ARejectsAnEffectiveGsuOtherThanOne)
{
    constexpr int defaultWGM = std::numeric_limits<int>::max();
    for(bool singleCall : {false, true})
    {
        auto call = [&](FusedA2A mode, int16_t compiledGsu, int16_t runtimeGsu) {
            return fusedCustomCall(mode, defaultWGM, nullptr, compiledGsu, runtimeGsu, singleCall);
        };
        SCOPED_TRACE(singleCall ? "generateSingleCall" : "generateCustomCall");
        EXPECT_NO_THROW(call(FusedA2A::GemmA2A, 1, 0));
        EXPECT_NO_THROW(call(FusedA2A::GemmA2A, 4, 1));
        EXPECT_THROW(call(FusedA2A::GemmA2A, 1, 2), std::runtime_error);
        EXPECT_THROW(call(FusedA2A::GemmA2A, 2, 0), std::runtime_error);
        EXPECT_THROW(call(FusedA2A::GemmA2A, 0, 0), std::runtime_error);
    }
}

// The random seed takes exactly one 32-bit slot. Follow it with another argument
// to verify proper width is used.
TEST(CustomKernelTest, RndSeedDescriptorPacksThroughCustomCall)
{
    auto descriptor = probeDescriptor({CustomArgType::uint32, CustomArgSemantic::RNDSeed});
    descriptor.args.push_back({CustomArgType::uint32, CustomArgSemantic::Padding});
    auto solution = makeProbeSolution(std::move(descriptor));

    auto              problem = dummyProblem();
    auto              device  = probeDevice();
    ContractionInputs inputs;
    StreamKSettings   sk;

    auto invocation = solution->generateCustomCall(
        problem, inputs, device, sk, resolvedGSU(*solution, problem, device), false);

    ASSERT_EQ(invocation.args.size(), 2 * sizeof(uint32_t));

    uint32_t padding = 1;
    std::memcpy(&padding,
                static_cast<uint8_t const*>(invocation.args.data()) + sizeof(uint32_t),
                sizeof(padding));
    EXPECT_EQ(padding, 0u);
}

static size_t integerArgBytes(CustomArgType type)
{
    switch(type)
    {
    case CustomArgType::int8:
    case CustomArgType::uint8:
        return 1;
    case CustomArgType::int16:
    case CustomArgType::uint16:
        return 2;
    case CustomArgType::int32:
    case CustomArgType::uint32:
        return 4;
    case CustomArgType::int64:
    case CustomArgType::uint64:
        return 8;
    default:
        throw std::logic_error("not an integer kernel argument type");
    }
}

// Same-typed kernargs are packed without padding, so slot index sits at index * width.
// Values are zero-extended, which assumes a little-endian host.
static uint64_t emittedInteger(KernelInvocation const& invocation, size_t index, size_t width)
{
    uint64_t value = 0;
    std::memcpy(&value, static_cast<uint8_t const*>(invocation.args.data()) + index * width, width);
    return value;
}

// The byte strides must be computed in integers: a float product rounds to 24 bits.
static std::array<uint64_t, 4> emittedByteStrides(rocisa::DataType abType,
                                                  rocisa::DataType cdType,
                                                  CustomArgType    type,
                                                  size_t           lda,
                                                  size_t           ldb,
                                                  size_t           ldc,
                                                  size_t           ldd)
{
    ContractionProblemGemm problem = ContractionProblemGemm::GEMM_Strides(true,
                                                                          false,
                                                                          abType,
                                                                          abType,
                                                                          cdType,
                                                                          cdType,
                                                                          4,
                                                                          2,
                                                                          64,
                                                                          1,
                                                                          lda,
                                                                          -1,
                                                                          ldb,
                                                                          -1,
                                                                          ldc,
                                                                          -1,
                                                                          ldd,
                                                                          -1,
                                                                          0.0);
    problem.setComputeInputTypeA(abType);
    problem.setComputeInputTypeB(abType);

    auto descriptor = probeDescriptor({type, CustomArgSemantic::StrideA0Bytes});
    descriptor.args = {{type, CustomArgSemantic::StrideA0Bytes},
                       {type, CustomArgSemantic::StrideB0Bytes},
                       {type, CustomArgSemantic::StrideC0Bytes},
                       {type, CustomArgSemantic::StrideD0Bytes}};
    auto solution = makeProbeSolution(std::move(descriptor));

    AMDGPU            device = probeDevice();
    ContractionInputs inputs;
    StreamKSettings   sk;
    KernelInvocation  invocation = solution->generateCustomCall(
        problem, inputs, device, sk, resolvedGSU(*solution, problem, device), false);
    size_t width = integerArgBytes(type);
    EXPECT_EQ(invocation.args.size(), 4 * width);
    return {emittedInteger(invocation, 0, width),
            emittedInteger(invocation, 1, width),
            emittedInteger(invocation, 2, width),
            emittedInteger(invocation, 3, width)};
}

TEST(CustomKernelTest, ByteStridesAreExactBeyondTheFloatMantissa)
{
    // 2-byte C/D: 2 * 16777219 = 33554438, which a float cannot represent.
    std::array<uint64_t, 4> bf16 = emittedByteStrides(
        rocisa::DataType::Float8, rocisa::DataType::BFloat16, CustomArgType::int32, 64, 64, 16777219, 16777219);
    EXPECT_EQ(bf16[0], 64u);
    EXPECT_EQ(bf16[1], 64u);
    EXPECT_EQ(bf16[2], 33554438u);
    EXPECT_EQ(bf16[3], 33554438u);

    // 1-byte A/B: 2^26 + 4 needs 27 significant bits.
    constexpr size_t big = (size_t(1) << 26) + 4;
    std::array<uint64_t, 4> fp8
        = emittedByteStrides(rocisa::DataType::Float8,
                             rocisa::DataType::BFloat16,
                             CustomArgType::int32,
                             big,
                             big,
                             4,
                             4);
    EXPECT_EQ(fp8[0], 67108868u);
    EXPECT_EQ(fp8[1], 67108868u);
    EXPECT_EQ(fp8[2], 8u);
    EXPECT_EQ(fp8[3], 8u);
}

// Byte strides of A, B, C and D when only the given tensor gets a non-trivial leading dimension.
static std::array<uint64_t, 4> emittedByteStridesWithLd(CustomArgType type, size_t tensor, size_t ld)
{
    std::array<size_t, 4> lds = {64, 64, 4, 4};
    lds[tensor]               = ld;
    return emittedByteStrides(rocisa::DataType::Float8,
                              rocisa::DataType::BFloat16,
                              type,
                              lds[0],
                              lds[1],
                              lds[2],
                              lds[3]);
}

// A byte stride must fit the integer type its kernel declares: the largest value is accepted and
// read back exactly, and one more is rejected.
TEST(CustomKernelTest, ByteStridesMustFitTheirKernelArgumentType)
{
    struct Limit
    {
        CustomArgType type;
        uint64_t      max;
    };
    std::array<Limit, 8> const limits = {{{CustomArgType::int8, std::numeric_limits<int8_t>::max()},
                                          {CustomArgType::uint8, std::numeric_limits<uint8_t>::max()},
                                          {CustomArgType::int16, std::numeric_limits<int16_t>::max()},
                                          {CustomArgType::uint16, std::numeric_limits<uint16_t>::max()},
                                          {CustomArgType::int32, std::numeric_limits<int32_t>::max()},
                                          {CustomArgType::uint32, std::numeric_limits<uint32_t>::max()},
                                          {CustomArgType::int64, std::numeric_limits<int64_t>::max()},
                                          {CustomArgType::uint64, std::numeric_limits<uint64_t>::max()}}};

    for(Limit const& limit : limits)
    {
        SCOPED_TRACE("argument type " + std::to_string(static_cast<int>(limit.type)));
        // A and B have 1-byte elements, C and D have 2-byte elements, and the limits are odd.
        for(size_t tensor = 0; tensor < 4; tensor++)
        {
            SCOPED_TRACE("tensor " + std::to_string(tensor));
            size_t bytesPerElement = tensor < 2 ? 1 : 2;
            // size_t(-1) asks GEMM_Strides for the default leading dimension, so it is not usable.
            size_t largestLd = std::min<uint64_t>(limit.max / bytesPerElement,
                                                  std::numeric_limits<size_t>::max() - 1);
            std::array<uint64_t, 4> strides = emittedByteStridesWithLd(limit.type, tensor, largestLd);
            EXPECT_EQ(strides[tensor], largestLd * bytesPerElement);

            // No larger value fits in size_t for uint64.
            if(limit.max == std::numeric_limits<uint64_t>::max())
                continue;
            size_t overLd = largestLd + 1;
            EXPECT_GT(overLd * bytesPerElement, limit.max);
            EXPECT_THROW(emittedByteStridesWithLd(limit.type, tensor, overLd), std::runtime_error);
        }
    }
}

// A byte stride bound to a floating point or boolean kernarg cannot be checked and must be rejected.
TEST(CustomKernelTest, ByteStridesNeedAnIntegerKernelArgument)
{
    for(CustomArgType type : {CustomArgType::float16,
                              CustomArgType::float32,
                              CustomArgType::float64,
                              CustomArgType::boolean})
    {
        SCOPED_TRACE("argument type " + std::to_string(static_cast<int>(type)));
        try
        {
            emittedByteStridesWithLd(type, 0, 64);
            ADD_FAILURE() << "expected std::runtime_error";
        }
        catch(std::runtime_error const& e)
        {
            EXPECT_NE(std::string(e.what()).find("needs an integer kernel argument"),
                      std::string::npos)
                << e.what();
        }
    }
}

// ---------------------------------------------------------------------------
// StreamK scheduling arguments of a handwritten custom kernel.
//
// A descriptor's StreamK words are packed from StreamK::Static / StreamK::Dynamic
// ::calculateKernelArgs() and must all belong to the family its work assignment
// selects.
// ---------------------------------------------------------------------------
namespace
{
    enum class StreamKMode
    {
        Static,
        Dynamic,
        Hybrid,
    };

    char const* toString(StreamKMode mode)
    {
        switch(mode)
        {
        case StreamKMode::Static:
            return "Static";
        case StreamKMode::Dynamic:
            return "Dynamic";
        case StreamKMode::Hybrid:
            return "Hybrid";
        }
        return "?";
    }

    StreamK::WorkAssignment assignmentOf(StreamKMode mode)
    {
        switch(mode)
        {
        case StreamKMode::Static:
            return StreamK::WorkAssignment::StaticGrid;
        case StreamKMode::Dynamic:
            return StreamK::WorkAssignment::DynamicWorkQueue;
        case StreamKMode::Hybrid:
            return StreamK::WorkAssignment::Hybrid;
        }
        return StreamK::WorkAssignment::StaticGrid;
    }

    // The scheduling words of one mode, in kernel-argument order.
    std::vector<CustomArgSemantic> semanticsOf(StreamKMode mode)
    {
        using S = CustomArgSemantic;
        switch(mode)
        {
        case StreamKMode::Static:
            return {S::ItersPerTile,
                    S::MagicNumberItersPerTile,
                    S::MagicShiftItersPerTile,
                    S::SKItersPerWG,
                    S::SKGrid,
                    S::SKTilesAndSplit};
        case StreamKMode::Dynamic:
            return {S::ItersPerTile,
                    S::TotalItems,
                    S::SKTiles,
                    S::SKSplit,
                    S::SKItersPerWI,
                    S::SKGrid};
        case StreamKMode::Hybrid:
            return {S::ItersPerTile,
                    S::HybridMagicNumberItersPerTileOrTotalItems,
                    S::HybridMagicShiftItersPerTileOrSKTiles,
                    S::HybridSKItersPerWGOrSKSplit,
                    S::HybridSKGridOrSKItersPerWI,
                    S::HybridSKTilesAndSplitOrSKGrid};
        }
        return {};
    }

    void configureStreamK(ContractionSolution& solution, StreamK::WorkAssignment assignment)
    {
        solution.kernelName                                 = "streamk_probe";
        solution.sizeMapping.tileProcessingStrategy         = TileProcessingStrategy::StreamK;
        solution.sizeMapping.workAssignment                 = assignment;
        solution.sizeMapping.macroTile                      = TensileLite::dim3(128, 128, 1);
        solution.sizeMapping.depthU                         = 64;
        solution.sizeMapping.workGroupSize                  = TensileLite::dim3(256, 1, 1);
        solution.sizeMapping.waveNum                        = 4;
        solution.sizeMapping.matrixInstruction              = {16, 16, 4, 1};
        solution.sizeMapping.workGroupMapping               = 1;
        solution.sizeMapping.workGroupMappingXCC            = 1;
        solution.sizeMapping.CUOccupancy                    = 1;
        solution.internalArgsSupport.version                = 3;
        solution.internalArgsSupport.useUniversalArgs       = true;
    }

    // A handwritten twin of a generated StreamK solution: same sizeMapping, a
    // descriptor that asks for `words` and no others.
    CustomKernel handwrittenDescriptor(std::vector<CustomArgSemantic> const& words)
    {
        CustomKernel descriptor;
        descriptor.name      = "streamk_probe";
        descriptor.macrotile = TensileLite::dim3(128, 128, 64);
        descriptor.threads   = TensileLite::dim3(256, 1, 1);
        descriptor.grid
            = {CustomGridSize::StreamKNoBatch, CustomGridSize::One, CustomGridSize::One};
        for(auto semantic : words)
            descriptor.args.push_back({CustomArgType::uint32, semantic});
        return descriptor;
    }

    ContractionProblemGemm streamKProblem()
    {
        auto problem = ContractionProblemGemm::GEMM(
            false, false, 257, 385, 129, 257, 129, 257, 1.0, false, 3);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setAlphaType(rocisa::DataType::Float);
        problem.setBetaType(rocisa::DataType::Float);
        problem.setParams().setUniformSummationOrder(0);
        return problem;
    }
}

// (a) A descriptor's StreamK words must all belong to one family, fixed by the first
// StreamK semantic packed. Anything else would be handed words packed for another
// mode and run the wrong schedule silently.
namespace
{
    std::shared_ptr<ContractionSolution>
        makeHandwritten(StreamK::WorkAssignment               assignment,
                        std::vector<CustomArgSemantic> const& words)
    {
        auto solution = ContractionSolution::Create(handwrittenDescriptor(words));
        configureStreamK(*solution, assignment);
        solution->validateKernelArgumentDescriptor();
        return solution;
    }

    using S = CustomArgSemantic;

    // The family check runs while generateCustomCall() packs the descriptor, so this
    // is how a descriptor is accepted or refused.
    KernelInvocation packCustomCall(ContractionSolution const& solution)
    {
        StreamKSettings launch;
        launch.grid = 36;
        auto device  = probeDevice();
        auto problem = streamKProblem();
        return solution.generateCustomCall(
            problem, ContractionInputs{}, device, launch, resolvedGSU(solution, problem, device), false);
    }
}

TEST(CustomKernelTest, StreamKFamilyMatchingDescriptorsAreAccepted)
{
    for(auto mode : {StreamKMode::Static, StreamKMode::Dynamic, StreamKMode::Hybrid})
    {
        SCOPED_TRACE(toString(mode));
        auto solution = makeHandwritten(assignmentOf(mode), semanticsOf(mode));
        EXPECT_NO_THROW(packCustomCall(*solution));
    }
    // Words every family shares, and no StreamK words at all, fit any assignment.
    for(auto assignment :
        {StreamK::WorkAssignment::StaticGrid, StreamK::WorkAssignment::DynamicWorkQueue, StreamK::WorkAssignment::Hybrid})
    {
        auto solution = makeHandwritten(assignment, {S::ItersPerTile, S::SKGrid, S::AddressA});
        EXPECT_NO_THROW(packCustomCall(*solution));
    }
}

TEST(CustomKernelTest, StreamKFamilyRejectsDescriptorsThatMixFamilies)
{
    const std::vector<std::vector<CustomArgSemantic>> mixed{
        {S::SKItersPerWG, S::SKTiles},
        {S::MagicNumberItersPerTile, S::SKSplit},
        {S::TotalItems, S::HybridSKGridOrSKItersPerWI},
        {S::SKTilesAndSplit, S::HybridMagicShiftItersPerTileOrSKTiles},
        {S::SKTiles, S::SKItersPerWG},
        // TotalIters is a static word.
        {S::TotalIters, S::SKTiles},
        {S::TotalItems, S::TotalIters},
        {S::TotalIters, S::HybridSKGridOrSKItersPerWI},
    };
    for(auto assignment :
        {StreamK::WorkAssignment::StaticGrid, StreamK::WorkAssignment::DynamicWorkQueue, StreamK::WorkAssignment::Hybrid})
    for(auto const& words : mixed)
    {
        auto solution = makeHandwritten(assignment, words);
        try
        {
            packCustomCall(*solution);
            ADD_FAILURE() << "a descriptor that mixes StreamK families was accepted";
        }
        catch(std::runtime_error const& e)
        {
            EXPECT_NE(std::string(e.what()).find("mixes StreamK argument families"),
                      std::string::npos)
                << e.what();
        }
    }
}

// ItersPerTile divides K by the DepthU the launch was sized from.
TEST(CustomKernelTest, StreamKCustomRejectsADescriptorWithoutDepthU)
{
    auto solution
        = makeHandwritten(StreamK::WorkAssignment::StaticGrid, semanticsOf(StreamKMode::Static));
    solution->sizeMapping.depthU = 0;
    EXPECT_THROW(packCustomCall(*solution), std::runtime_error);
}

// A handwritten kernel sizes its workspace from its own metadata, which holds no
// split partials, so its dynamic words keep every tile whole under the
// TENSILE_STREAMK_TILES / _SPLIT overrides.
TEST(CustomKernelTest, StreamKDynamicHandwrittenKeepsTilesWholeUnderSplitOverrides)
{
    auto solution = makeHandwritten(StreamK::WorkAssignment::DynamicWorkQueue,
                                    semanticsOf(StreamKMode::Dynamic));
    StreamKSettings launch;
    launch.grid    = 36;
    auto device    = probeDevice();
    device.skTiles = 1;
    device.skSplit = 4;
    auto problem   = streamKProblem();
    const auto invocation
        = solution->generateCustomCall(
            problem, ContractionInputs{}, device, launch, resolvedGSU(*solution, problem, device), false);

    // ItersPerTile, TotalItems, SKTiles, SKSplit, SKItersPerWI, SKGrid.
    ASSERT_EQ(invocation.args.size(), 6 * sizeof(uint32_t));
    uint32_t words[6];
    std::memcpy(words, invocation.args.data(), sizeof(words));
    // 3 x 4 tiles of 128x128 over a batch of 3.
    EXPECT_EQ(words[1], 36u) << "TotalItems";
    EXPECT_EQ(words[2], 0u) << "SKTiles";
}
