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
#include <functional>
#include <iostream>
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
#include <Tensile/RocRollerStreamKGrid.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <origami/hardware.hpp>
#ifndef TENSILE_YAML
#include <Tensile/msgpack/MessagePack.hpp>
#endif

#include "FallbackTestUtils.hpp"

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

// Descriptors written before post kernels existed carry neither key and must
// keep loading as tree-only kernels without post kernels.
TEST(CustomKernelTest, PostKernelsDefaultWhenAbsent)
{
    msgpack::zone                          zone;
    std::map<std::string, msgpack::object> fields{
        {"name", msgpack::object(std::string("probe"), zone)}};
    msgpack::sbuffer packed;
    msgpack::pack(packed, fields);
    auto unpacked = msgpack::unpack(packed.data(), packed.size());

    CustomKernel                    kernel;
    Serialization::MessagePackInput reader(unpacked.get());
    reader.input(kernel);
    ASSERT_TRUE(reader.error.empty()) << reader.error.front();
    EXPECT_EQ(kernel.streamKReductions,
              std::vector<CustomReductionMode>{CustomReductionMode::Tree});
    EXPECT_TRUE(kernel.postKernels.empty());
}

// An explicit empty list must stay empty so the at-least-one-mode check fires.
TEST(CustomKernelTest, EmptyReductionsAreNotDefaulted)
{
    msgpack::zone                          zone;
    std::map<std::string, msgpack::object> fields{
        {"name", msgpack::object(std::string("probe"), zone)},
        {"streamKReductions", msgpack::object(std::vector<std::string>{}, zone)}};
    msgpack::sbuffer packed;
    msgpack::pack(packed, fields);
    auto unpacked = msgpack::unpack(packed.data(), packed.size());

    CustomKernel                    kernel;
    Serialization::MessagePackInput reader(unpacked.get());
    reader.input(kernel);
    ASSERT_TRUE(reader.error.empty()) << reader.error.front();
    EXPECT_TRUE(kernel.streamKReductions.empty());

    ContractionSolution solution;
    solution.customKernel = kernel;
    EXPECT_THROW(solution.validateCustomPostKernels(), std::runtime_error);
}

TEST(CustomKernelTest, PostKernelsRoundTrip)
{
    CustomKernel kernel;
    kernel.name       = "probe";
    kernel.streamKReductions = {CustomReductionMode::Tree, CustomReductionMode::Parallel};

    CustomPostKernel post;
    post.version = 1;
    post.name    = "probe_streamKReduce";
    post.args    = {{CustomArgType::address, CustomArgSemantic::AddressWorkspace},
                    {CustomArgType::uint32, CustomArgSemantic::SKSplitFactor},
                    {CustomArgType::uint32, CustomArgSemantic::NumTiles},
                    {CustomArgType::uint32, CustomArgSemantic::WorkspaceOffsetPartials}};
    post.threads = TensileLite::dim3(256, 1, 1);
    post.grid    = {CustomGridSize::TilesBands, CustomGridSize::One, CustomGridSize::One};
    post.bands   = 4;

    kernel.postKernels = {post};

    Serialization::MessagePackOutput writer;
    writer.output(kernel);
    ASSERT_TRUE(writer.error.empty()) << writer.error.front();
    auto unpacked = msgpack::unpack(writer.buffer.data(), writer.buffer.size());

    CustomKernel                    loaded;
    Serialization::MessagePackInput reader(unpacked.get());
    reader.input(loaded);
    ASSERT_TRUE(reader.error.empty()) << reader.error.front();
    EXPECT_EQ(loaded.streamKReductions, kernel.streamKReductions);
    ASSERT_EQ(loaded.postKernels.size(), 1u);
    auto const& got = loaded.postKernels[0];
    EXPECT_EQ(got.kind, CustomPostKernelKind::StreamKReduce);
    EXPECT_EQ(got.version, 1);
    EXPECT_EQ(got.name, post.name);
    ASSERT_EQ(got.args.size(), post.args.size());
    for(size_t i = 0; i < post.args.size(); ++i)
    {
        EXPECT_EQ(got.args[i].type, post.args[i].type);
        EXPECT_EQ(got.args[i].semantic, post.args[i].semantic);
    }
    EXPECT_EQ(got.threads.x, 256u);
    EXPECT_EQ(got.grid.x, CustomGridSize::TilesBands);
    EXPECT_EQ(got.bands, 4u);
}
#endif

namespace
{
    // Just enough metadata to get past the guards in generateCustomCall, carrying a
    // single argument so the emitted buffer holds exactly that value.
    void configureProbeKernel(ContractionSolution& solution, CustomArgDefinition arg)
    {
        solution.sizeMapping.macroTile = TensileLite::dim3(128, 128, 1);
        solution.sizeMapping.depthU    = 64;
        // Pin the work-group mapping: the auto path reads it off a HipAMDGPU, which a
        // plain AMDGPU test device is not.
        solution.sizeMapping.workGroupMapping    = 1;
        solution.sizeMapping.workGroupMappingXCC = 1;

        solution.customKernel.name      = "probe";
        solution.customKernel.macrotile = TensileLite::dim3(128, 128, 64);
        solution.customKernel.threads   = TensileLite::dim3(256, 1, 1);
        solution.customKernel.grid
            = {CustomGridSize::TilesX, CustomGridSize::TilesY, CustomGridSize::One};
        solution.customKernel.args = {arg};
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
        ContractionSolution solution;
        configureProbeKernel(solution, {CustomArgType::uint32, CustomArgSemantic::SplitK});
        solution.customKernel.grid.y      = gridY;
        solution.sizeMapping.globalSplitU = compiledGsu;

        auto problem = dummyProblem();
        problem.setParams().setGSU(runtimeGsu);

        auto              device = probeDevice();
        ContractionInputs inputs;
        StreamKSettings   sk;

        return solution.generateCustomCall<false>(problem, inputs, device, sk, GSUSettings{});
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
        ContractionSolution solution;
        configureProbeKernel(solution, {CustomArgType::float32, semantic});
        solution.sizeMapping.globalSplitU = 1;

        auto problem = dummyProblem();
        problem.setAlphaType(computeType);
        problem.setBetaType(computeType);

        auto              device = probeDevice();
        ContractionInputs inputs;
        inputs.alpha = value;
        inputs.beta  = value;
        StreamKSettings sk;

        auto invocation = solution.generateCustomCall<false>(problem, inputs, device, sk, GSUSettings{});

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
    void configureTilesKKernel(ContractionSolution& solution)
    {
        configureProbeKernel(solution,
                             {CustomArgType::address, CustomArgSemantic::AddressWorkspace});
        solution.sizeMapping.globalSplitU = 1;
        solution.customKernel.macrotile   = TensileLite::dim3(16, 32, 256);
        solution.customKernel.grid
            = {CustomGridSize::TilesX, CustomGridSize::TilesK, CustomGridSize::One};
        solution.customKernel.workspaceType         = CustomWorkspaceType::TilesKPartials;
        solution.customKernel.workspaceSizePerElemC = 4;
    }
}

// TilesK launches one workgroup per macrotile depth of K, a partial last block
// included.
TEST(CustomKernelTest, TilesKLaunchesOneWorkgroupPerKBlock)
{
    ContractionSolution solution;
    configureTilesKKernel(solution);
    auto              device = probeDevice();
    ContractionInputs inputs;
    StreamKSettings   sk;

    for(auto const& [k, blocks] :
        std::array<std::pair<size_t, uint32_t>, 4>{{{256, 1}, {257, 2}, {1000, 4}, {4096, 16}}})
    {
        auto const call = solution.generateCustomCall<false>(
            tilesKProblem(100, 20, k), inputs, device, sk, GSUSettings{});
        EXPECT_EQ(call.numWorkGroups.x, 7u) << "K " << k; // ceil(100 / 16)
        EXPECT_EQ(call.numWorkGroups.y, blocks) << "K " << k;
        EXPECT_EQ(call.numWorkGroups.z, 1u) << "K " << k;
    }

    solution.customKernel.macrotile.z = 0;
    EXPECT_THROW(solution.generateCustomCall<false>(
                     tilesKProblem(100, 20, 1000), inputs, device, sk, GSUSettings{}),
                 std::invalid_argument);
}

// The partials take one macrotile per workgroup and batch, so a kernel whose rows
// and tokens stop short of the tile edges still fits.
TEST(CustomKernelTest, TilesKPartialsReserveATilePerWorkgroup)
{
    ContractionSolution solution;
    configureTilesKKernel(solution);
    auto device = probeDevice();

    // 7 x 1 tiles of 16 x 32, 4 K blocks, 4 bytes per element.
    EXPECT_EQ(solution.requiredWorkspaceSize(tilesKProblem(100, 20, 1000), device),
              7u * 16 * 32 * 4 * 4);
    EXPECT_EQ(solution.requiredWorkspaceSize(tilesKProblem(100, 20, 1000, 3), device),
              3u * 7 * 16 * 32 * 4 * 4);

    // WorkspaceCheck drops a solution that throws std::invalid_argument.
    solution.customKernel.macrotile.z = 0;
    EXPECT_THROW(solution.requiredWorkspaceSize(tilesKProblem(100, 20, 1000), device),
                 std::invalid_argument);
    solution.customKernel.macrotile.z = 256;

    solution.customKernel.workspaceType         = CustomWorkspaceType::None;
    solution.customKernel.workspaceSizePerElemC = 0;
    EXPECT_EQ(solution.requiredWorkspaceSize(tilesKProblem(100, 20, 1000), device), 0u);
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

    // The int64 this problem emits into a probe kernel's single scale-stride slot.
    int64_t emittedScaleStride(CustomArgSemantic             semantic,
                               ContractionProblemGemm const& problem,
                               int                           argsVersion       = 0,
                               bool                          useInitialStrides = false)
    {
        ContractionSolution solution;
        configureProbeKernel(solution, {CustomArgType::int64, semantic});
        solution.sizeMapping.globalSplitU                      = 1;
        solution.internalArgsSupport.persistentLoopArgsVersion = argsVersion;
        solution.problemType.useInitialStridesAB               = useInitialStrides;
        if(argsVersion == 1)
        {
            // Version 1 is valid only for a persistent data-parallel solution
            // with KernArgsVersion 3.
            solution.internalArgsSupport.version        = 3;
            solution.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::DataParallel;
            solution.customKernel.generated             = true;
        }

        auto              device = probeDevice();
        ContractionInputs inputs;
        StreamKSettings   sk;

        auto invocation = solution.generateCustomCall<false>(problem, inputs, device, sk, GSUSettings{});

        EXPECT_EQ(invocation.args.size(), sizeof(int64_t));
        int64_t stride = 0;
        std::memcpy(&stride, invocation.args.data(), sizeof(stride));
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
        ContractionSolution solution;
        configureProbeKernel(solution, {CustomArgType::int32, CustomArgSemantic::ComputeUnits});
        solution.customKernel.grid
            = {CustomGridSize::ComputeUnits, CustomGridSize::One, CustomGridSize::One};

        auto problem = dummyProblem();
        problem.setParams().setSmCountTarget(smCountTarget);
        auto device             = probeDevice();
        device.persistentMaxCUs = persistentMaxCUs;
        ContractionInputs inputs;
        StreamKSettings   sk;

        auto invocation = solution.generateCustomCall<false>(problem, inputs, device, sk, GSUSettings{});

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
        ContractionSolution    solution;
        ContractionProblemGemm problem;

        RocRollerStreamKProbe(uint32_t tile,
                              int      smCountTarget,
                              bool     readsKernargs = true,
                              size_t   m             = 1024,
                              size_t   n             = 1024)
            : problem(rocRollerStreamKProblem(m, n))
        {
            if(readsKernargs)
            {
                configureProbeKernel(solution,
                                     {CustomArgType::uint32, CustomArgSemantic::RR_SKNumWGs});
                solution.customKernel.args.push_back(
                    {CustomArgType::uint32, CustomArgSemantic::RR_SKNumDPTiles});
            }
            else
                configureProbeKernel(
                    solution, {CustomArgType::address, CustomArgSemantic::AddressWorkspace});
            solution.customKernel.macrotile = TensileLite::dim3(tile, tile, 128);
            solution.customKernel.grid
                = {CustomGridSize::RocRollerStreamKGrid, CustomGridSize::One, CustomGridSize::One};
            problem.setParams().setSmCountTarget(smCountTarget);
        }

        KernelInvocation launch() const
        {
            ContractionInputs inputs;
            StreamKSettings   sk;
            return solution.generateCustomCall<false>(problem, inputs, probeDevice(), sk, GSUSettings{});
        }

        bool refused() const
        {
            return solution.rocRollerStreamKHasDataParallelTiles(problem, probeDevice());
        }
    };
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
            EXPECT_THROW(probe.launch(), RocRollerStreamKDataParallelError) << "grid " << grid;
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
    EXPECT_THROW(RocRollerStreamKProbe(16, 0).launch(), RocRollerStreamKDataParallelError);
}

// The refusal hangs off the grid, not off the kernargs: a kernel that only
// launches on rocRoller's grid is refused at the same point.
TEST(CustomKernelTest, RocRollerStreamKGridAloneIsEnoughToRefuse)
{
    EXPECT_NO_THROW(RocRollerStreamKProbe(128, 33, false).launch());
    RocRollerStreamKProbe const tooSmall(128, 32, false);
    EXPECT_TRUE(tooSmall.refused());
    EXPECT_THROW(tooSmall.launch(), RocRollerStreamKDataParallelError);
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
        probe.solution.customKernel.occupancy = 2;
        EXPECT_FALSE(probe.solution.rocRollerStreamKHasDataParallelTiles(probe.problem, device))
            << m << "x" << n;
        ContractionInputs inputs;
        StreamKSettings   sk;
        auto const        launch
            = probe.solution.generateCustomCall<false>(probe.problem, inputs, device, sk, GSUSettings{});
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
    probe.solution.customKernel.occupancy        = 19;
    probe.solution.sizeMapping.workspaceSizePerElemC = 4;
    probe.problem.setWorkspaceSize(size_t{1} << 28);

    // launch() uses the plain AMDGPU probe device, which has no origami
    // hardware, so the grid would be the CU fallback. This device is the one
    // the assertion is about.
    ContractionInputs inputs;
    StreamKSettings   sk;
    auto const        launch
        = probe.solution.generateCustomCall<false>(probe.problem, inputs, device, sk, GSUSettings{});
    EXPECT_EQ(launch.numWorkGroups.x, 16384u);
    ASSERT_GE(launch.args.size(), sizeof(uint32_t));
    uint32_t numWGs = 0;
    std::memcpy(&numWGs, launch.args.data(), sizeof(numWGs));
    EXPECT_EQ(numWGs, 16384u);
}

// Only rocRoller Stream-K kernels are refused, and only they resolve its grid.
TEST(CustomKernelTest, OnlyRocRollerStreamKKernelsUseItsGrid)
{
    ContractionSolution plain;
    configureProbeKernel(plain, {CustomArgType::uint32, CustomArgSemantic::SplitK});
    EXPECT_FALSE(plain.usesRocRollerStreamK());

    // 4096 tiles of 16x16 would be refused on any Stream-K grid.
    plain.customKernel.macrotile = TensileLite::dim3(16, 16, 128);
    EXPECT_FALSE(plain.rocRollerStreamKHasDataParallelTiles(dummyProblem(), probeDevice()));

    ContractionSolution kernargOnly;
    configureProbeKernel(kernargOnly, {CustomArgType::uint32, CustomArgSemantic::RR_SKNumWGs});
    EXPECT_TRUE(kernargOnly.usesRocRollerStreamK());

    ContractionSolution workspaceOnly;
    configureProbeKernel(workspaceOnly, {CustomArgType::uint32, CustomArgSemantic::SplitK});
    workspaceOnly.customKernel.workspaceType = CustomWorkspaceType::RocRollerStreamK;
    EXPECT_TRUE(workspaceOnly.usesRocRollerStreamK());

    // A Tensile-generated kernel is never launched on rocRoller's grid.
    workspaceOnly.customKernel.generated = true;
    EXPECT_FALSE(workspaceOnly.usesRocRollerStreamK());
}

// A batch other than 1 is a refusal, not an exception that escapes selection.
TEST(CustomKernelTest, UniformSummationOrderRefusesAStreamKBatch)
{
    ContractionSolution solution;
    configureProbeKernel(solution, {CustomArgType::uint32, CustomArgSemantic::RR_SKNumWGs});
    solution.customKernel.grid = {CustomGridSize::RocRollerStreamKGrid,
                                  CustomGridSize::One,
                                  CustomGridSize::One};
    auto problem = rocRollerStreamKProblem(128, 256, 2);
    problem.setParams().setUniformSummationOrder(1);
    EXPECT_FALSE(solution.uniformSummationOrderSupported(problem, probeDevice()));
}

// The flag is what admits a handwritten kernel. The RR_GEMM_ prefix does not.
TEST(CustomKernelTest, UniformSummationOrderFollowsTheDeclaredFlag)
{
    ContractionSolution solution;
    configureProbeKernel(solution, {CustomArgType::uint32, CustomArgSemantic::SplitK});
    solution.customKernel.name = "RR_GEMM_probe";
    auto problem = rocRollerStreamKProblem(128, 256);
    problem.setParams().setUniformSummationOrder(1);
    EXPECT_FALSE(solution.uniformSummationOrderSupported(problem, probeDevice()));

    solution.customKernel.uniformSummationOrder = true;
    EXPECT_TRUE(solution.uniformSummationOrderSupported(problem, probeDevice()));
}

// RR_NumTilesM and RR_NumTilesN are int64. A 32-bit declaration is refused
// rather than written truncated.
TEST(CustomKernelTest, RocRollerNumTilesKernargIsEightBytes)
{
    ContractionSolution solution;
    configureProbeKernel(solution, {CustomArgType::int64, CustomArgSemantic::RR_NumTilesM});
    solution.customKernel.args.push_back(
        {CustomArgType::int64, CustomArgSemantic::RR_NumTilesN});

    auto              problem = dummyProblem();
    ContractionInputs inputs;
    StreamKSettings   sk;
    auto const        invocation
        = solution.generateCustomCall<false>(problem, inputs, probeDevice(), sk, GSUSettings{});
    EXPECT_EQ(invocation.args.size(), 2 * sizeof(int64_t));

    ContractionSolution narrow;
    configureProbeKernel(narrow, {CustomArgType::int32, CustomArgSemantic::RR_NumTilesM});
    EXPECT_THROW(narrow.generateCustomCall<false>(problem, inputs, probeDevice(), sk, GSUSettings{}),
                 std::runtime_error);
}

// assembleRocRollerStreamKGrid is the input assembly rocRollerStreamKGrid uses.
TEST(CustomKernelTest, RocRollerStreamKGridInputs)
{
    RocRollerStreamKGridRequest req;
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

    auto const plan = assembleRocRollerStreamKGrid(req, StreamKFlagElements);
    EXPECT_TRUE(plan.useOrigami);
    EXPECT_EQ(plan.inputs.m, 16u * 32u * 2u);
    EXPECT_EQ(plan.inputs.n, 64u);
    EXPECT_EQ(plan.inputs.k, 32u);
    EXPECT_EQ(plan.inputs.batch, 3u);
    EXPECT_EQ(plan.inputs.numCUs, 48u);
    EXPECT_EQ(plan.inputs.workspaceSizePerElemC, 8u);

    req.smCountTarget = -4;
    EXPECT_EQ(assembleRocRollerStreamKGrid(req, StreamKFlagElements).inputs.numCUs, 0u);

    // occupancy 0 never reaches origami. The grid is the CU count.
    req.smCountTarget = 0;
    req.occupancy     = 0;
    auto const noOccupancy = assembleRocRollerStreamKGrid(req, StreamKFlagElements);
    EXPECT_FALSE(noOccupancy.useOrigami);
    EXPECT_EQ(noOccupancy.fallbackGrid, 256u);

    // A positive smCountTarget caps that fallback, and so does the flag region.
    req.smCountTarget = 32;
    EXPECT_EQ(assembleRocRollerStreamKGrid(req, StreamKFlagElements).fallbackGrid, 32u);
    req.smCountTarget    = 0;
    req.computeUnitCount = static_cast<int>(StreamKFlagElements) + 100;
    EXPECT_EQ(assembleRocRollerStreamKGrid(req, StreamKFlagElements).fallbackGrid,
              StreamKFlagElements);

    // Missing analytical hardware is the same fallback, even with occupancy.
    req.computeUnitCount       = 256;
    req.smCountTarget          = 40;
    req.occupancy              = 4;
    req.hasAnalyticalHardware  = false;
    auto const noHardware = assembleRocRollerStreamKGrid(req, StreamKFlagElements);
    EXPECT_FALSE(noHardware.useOrigami);
    EXPECT_EQ(noHardware.fallbackGrid, 40u);
    EXPECT_EQ(noHardware.inputs.workspaceSizePerElemC, 8u);
}

// The member uses that assembly: no analytical hardware, occupancy recorded,
// grid is the smCountTarget cap. A CU count above the flag region clamps.
TEST(CustomKernelTest, RocRollerStreamKGridMemberUsesTheAssembly)
{
    RocRollerStreamKProbe probe(128, 40);
    probe.solution.customKernel.occupancy = 4;
    EXPECT_EQ(probe.launch().numWorkGroups.x, 40u);

    hip::HipAMDGPU device;
    device.processor        = AMDGPU::Processor::gfx950;
    device.computeUnitCount = static_cast<int>(StreamKFlagElements) + 50;
    RocRollerStreamKProbe wide(128, 0);
    wide.solution.customKernel.occupancy = 0;
    ContractionInputs inputs;
    StreamKSettings   sk;
    auto const        launch
        = wide.solution.generateCustomCall<false>(wide.problem, inputs, device, sk, GSUSettings{});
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
        ContractionSolution solution;
        configureProbeKernel(solution, {CustomArgType::uint32, CustomArgSemantic::FusedA2ASegment});
        solution.problemType.fusedA2A     = mode;
        solution.sizeMapping.globalSplitU = compiledGsu;
        solution.customKernel.generated   = singleCall;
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
                problem, inputs, device, StreamKSettings{}, GSUSettings{});
        return solution.generateCustomCall<false>(problem, inputs, device, StreamKSettings{}, GSUSettings{});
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
    ContractionSolution solution;
    configureProbeKernel(solution, {CustomArgType::uint32, CustomArgSemantic::RNDSeed});
    solution.customKernel.args.push_back({CustomArgType::uint32, CustomArgSemantic::Padding});

    auto              problem = dummyProblem();
    auto              device  = probeDevice();
    ContractionInputs inputs;
    StreamKSettings   sk;

    auto invocation = solution.generateCustomCall<false>(problem, inputs, device, sk, GSUSettings{});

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

    ContractionSolution solution;
    configureProbeKernel(solution, {type, CustomArgSemantic::StrideA0Bytes});
    solution.customKernel.args = {{type, CustomArgSemantic::StrideA0Bytes},
                                  {type, CustomArgSemantic::StrideB0Bytes},
                                  {type, CustomArgSemantic::StrideC0Bytes},
                                  {type, CustomArgSemantic::StrideD0Bytes}};

    AMDGPU            device = probeDevice();
    ContractionInputs inputs;
    StreamKSettings   sk;
    KernelInvocation  invocation = solution.generateCustomCall<false>(problem, inputs, device, sk, GSUSettings{});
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
        solution.internalArgsSupport.persistentLoopArgsVersion = 0;
    }

    // A handwritten twin of a generated StreamK solution: same sizeMapping, a
    // descriptor that asks for `words` and no others.
    void makeHandwritten(ContractionSolution& solution, std::vector<CustomArgSemantic> const& words)
    {
        solution.customKernel.name      = "streamk_probe";
        solution.customKernel.macrotile = TensileLite::dim3(128, 128, 64);
        solution.customKernel.threads   = TensileLite::dim3(256, 1, 1);
        solution.customKernel.grid
            = {CustomGridSize::StreamKNoBatch, CustomGridSize::One, CustomGridSize::One};
        solution.customKernel.args.clear();
        for(auto semantic : words)
            solution.customKernel.args.push_back({CustomArgType::uint32, semantic});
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
    void setUpHandwritten(ContractionSolution&                  solution,
                          StreamK::WorkAssignment                        assignment,
                          std::vector<CustomArgSemantic> const& words)
    {
        configureStreamK(solution, assignment);
        makeHandwritten(solution, words);
    }

    using S = CustomArgSemantic;

    // The family check runs while generateCustomCall() packs the descriptor, so this
    // is how a descriptor is accepted or refused.
    KernelInvocation packCustomCall(ContractionSolution& solution)
    {
        StreamKSettings launch;
        launch.grid = 36;
        auto device = probeDevice();
        return solution.generateCustomCall<false>(
            streamKProblem(), ContractionInputs{}, device, launch, GSUSettings{});
    }
}

TEST(CustomKernelTest, StreamKFamilyMatchingDescriptorsAreAccepted)
{
    for(auto mode : {StreamKMode::Static, StreamKMode::Dynamic, StreamKMode::Hybrid})
    {
        SCOPED_TRACE(toString(mode));
        ContractionSolution solution;
        setUpHandwritten(solution, assignmentOf(mode), semanticsOf(mode));
        EXPECT_NO_THROW(solution.validatePersistentLoopArgs());
        EXPECT_NO_THROW(packCustomCall(solution));
    }
    // Words every family shares, and no StreamK words at all, fit any assignment.
    for(auto assignment :
        {StreamK::WorkAssignment::StaticGrid, StreamK::WorkAssignment::DynamicWorkQueue, StreamK::WorkAssignment::Hybrid})
    {
        ContractionSolution solution;
        setUpHandwritten(
            solution, assignment, {S::ItersPerTile, S::SKGrid, S::AddressA});
        EXPECT_NO_THROW(packCustomCall(solution));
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
        ContractionSolution solution;
        setUpHandwritten(solution, assignment, words);
        try
        {
            packCustomCall(solution);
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
    ContractionSolution solution;
    setUpHandwritten(
        solution, StreamK::WorkAssignment::StaticGrid, semanticsOf(StreamKMode::Static));
    solution.sizeMapping.depthU = 0;
    EXPECT_THROW(packCustomCall(solution), std::runtime_error);
}

// A handwritten kernel sizes its workspace from its own metadata, which holds no
// split partials, so its dynamic words keep every tile whole under the
// TENSILE_STREAMK_TILES / _SPLIT overrides.
TEST(CustomKernelTest, StreamKDynamicHandwrittenKeepsTilesWholeUnderSplitOverrides)
{
    ContractionSolution solution;
    setUpHandwritten(
        solution, StreamK::WorkAssignment::DynamicWorkQueue, semanticsOf(StreamKMode::Dynamic));
    StreamKSettings launch;
    launch.grid    = 36;
    auto device    = probeDevice();
    device.skTiles = 1;
    device.skSplit = 4;
    const auto invocation
        = solution.generateCustomCall<false>(streamKProblem(), ContractionInputs{}, device, launch, GSUSettings{});

    // ItersPerTile, TotalItems, SKTiles, SKSplit, SKItersPerWI, SKGrid.
    ASSERT_EQ(invocation.args.size(), 6 * sizeof(uint32_t));
    uint32_t words[6];
    std::memcpy(words, invocation.args.data(), sizeof(words));
    // 3 x 4 tiles of 128x128 over a batch of 3.
    EXPECT_EQ(words[1], 36u) << "TotalItems";
    EXPECT_EQ(words[2], 0u) << "SKTiles";
}

namespace
{
    std::vector<CustomArgDefinition> splitArgs()
    {
        return {{CustomArgType::address, CustomArgSemantic::AddressWorkspace},
                {CustomArgType::uint32, CustomArgSemantic::SKSplitFactor}};
    }

    void configurePostKernels(ContractionSolution& solution)
    {
        solution.sizeMapping.tileProcessingStrategy            = TileProcessingStrategy::StreamK;
        solution.internalArgsSupport.version                   = 3;
        solution.internalArgsSupport.persistentLoopArgsVersion = 3;
        solution.customKernel.name                             = "probe";
        solution.customKernel.threads                          = TensileLite::dim3(256, 1, 1);
        solution.customKernel.grid
            = {CustomGridSize::StreamKNoBatch, CustomGridSize::One, CustomGridSize::One};
        solution.customKernel.streamKReductions
            = {CustomReductionMode::Tree, CustomReductionMode::Parallel};
        solution.customKernel.workspaceType         = CustomWorkspaceType::StreamKWithReduction;
        solution.customKernel.workspaceSizePerElemC = 4;

        CustomPostKernel post;
        post.name    = "probe_streamKReduce";
        post.args    = splitArgs();
        post.threads = TensileLite::dim3(256, 1, 1);

        solution.customKernel.postKernels = {post};
    }
}

// Layout 3 is what keeps a runtime without post-kernel support from running
// the main kernel alone, so the two must always come together.
TEST(CustomKernelTest, PostKernelsValidate)
{
    {
        ContractionSolution solution;
        configurePostKernels(solution);
        solution.customKernel.args = splitArgs();
        EXPECT_NO_THROW(solution.validatePersistentLoopArgs());
    }

    using Solution = ContractionSolution;
    const std::vector<std::pair<std::function<void(Solution&)>, std::string>> invalid{
        {[](Solution& s) { s.internalArgsSupport.persistentLoopArgsVersion = 0; },
         "Post kernels require argument layout version 3"},
        {[](Solution& s) { s.internalArgsSupport.version = 2; },
         "version 3 requires KernArgsVersion=3 and post kernels"},
        {[](Solution& s) {
             s.customKernel.postKernels.clear();
             s.customKernel.streamKReductions = {CustomReductionMode::Tree};
         },
         "version 3 requires KernArgsVersion=3 and post kernels"},
        {[](Solution& s) { s.customKernel.streamKReductions = {CustomReductionMode::Tree}; },
         "Parallel reduction requires a streamKReduce post kernel"},
        {[](Solution& s) {
             s.customKernel.postKernels.clear();
             s.customKernel.streamKReductions                = {CustomReductionMode::Parallel};
             s.internalArgsSupport.persistentLoopArgsVersion = 0;
         },
         "Parallel reduction requires a streamKReduce post kernel"},
        {[](Solution& s) { s.customKernel.streamKReductions.push_back(CustomReductionMode::Tree); },
         "distinct known modes"},
        {[](Solution& s) { s.customKernel.streamKReductions.clear(); },
         "at least one reduction mode"},
        {[](Solution& s) { s.customKernel.postKernels[0].name = "other_streamKReduce"; },
         "Post kernel must be named probe_streamKReduce"},
        {[](Solution& s) { s.customKernel.postKernels.push_back(s.customKernel.postKernels[0]); },
         "distinct known kinds"},
        {[](Solution& s) { s.customKernel.postKernels[0].bands = 0; }, "needs threads and bands"},
        {[](Solution& s) { s.customKernel.postKernels[0].threads.y = 0; },
         "needs threads and bands"},
        {[](Solution& s) { s.customKernel.postKernels[0].threads.z = 0; },
         "needs threads and bands"},
        {[](Solution& s) { s.customKernel.postKernels[0].version = 2; }, "unsupported version"},
        {[](Solution& s) { s.customKernel.generated = true; },
         "require a handwritten custom kernel"},
        {[](Solution& s) { s.problemType.outputAmaxD = true; },
         "do not support amax output or bias-gradient"},
        {[](Solution& s) {
             s.problemType.useGradient = true;
             s.problemType.useBias     = true;
         },
         "do not support amax output or bias-gradient"},
        {[](Solution& s) { s.customKernel.workspaceSizePerElemC = 0; },
         "requires a Stream-K workspace"},
        {[](Solution& s) { s.customKernel.workspaceType = CustomWorkspaceType::None; },
         "requires a Stream-K workspace"},
        {[](Solution& s) { s.customKernel.grid.x = CustomGridSize::StreamKWithBatch; },
         "main kernel grid [StreamKNoBatch, One, One]"},
        {[](Solution& s) { s.customKernel.grid.z = CustomGridSize::Batch; },
         "main kernel grid [StreamKNoBatch, One, One]"},
        {[](Solution& s) { s.sizeMapping.workAssignment = StreamK::WorkAssignment::DynamicWorkQueue; },
         "require StaticGrid work assignment"},
        {[](Solution& s) { s.sizeMapping.workAssignment = StreamK::WorkAssignment::Hybrid; },
         "require StaticGrid work assignment"},
        {[](Solution& s) { s.customKernel.grid.x = CustomGridSize::TilesBands; },
         "main kernel grid must not use TilesBands"},
        {[](Solution& s) { s.problemType.groupedGemm = true; },
         "Post kernels do not support grouped GEMM"},
        {[](Solution& s) {
             s.customKernel.postKernels[0].args.push_back(
                 {CustomArgType::uint32, CustomArgSemantic::PersistentGrid});
         },
         "PersistentGrid requires persistent loop argument layout 1"},
        {[](Solution& s) {
             s.customKernel.postKernels[0].args.push_back(
                 {CustomArgType::uint32, CustomArgSemantic::SKTiles});
         },
         "SKTiles is not a StaticGrid argument"},
        {[](Solution& s) {
             s.customKernel.postKernels[0].args.push_back(
                 {CustomArgType::uint32, CustomArgSemantic::HybridSKGridOrSKItersPerWI});
         },
         "is not a StaticGrid argument"},
        {[](Solution& s) {
             s.customKernel.postKernels[0].args.push_back(
                 {CustomArgType::uint32, CustomArgSemantic::RR_SKNumWGs});
         },
         "must not use rocRoller Stream-K arguments or grid"},
        {[](Solution& s) {
             s.customKernel.postKernels[0].grid.x = CustomGridSize::RocRollerStreamKGrid;
         },
         "must not use rocRoller Stream-K arguments or grid"},
        {[](Solution& s) { s.customKernel.args.pop_back(); },
         "requires main kernel args SKSplitFactor and AddressWorkspace"},
        {[](Solution& s) { s.customKernel.args.erase(s.customKernel.args.begin()); },
         "requires main kernel args SKSplitFactor and AddressWorkspace"},
        {[](Solution& s) { s.customKernel.postKernels[0].args.pop_back(); },
         "requires streamKReduce args SKSplitFactor and AddressWorkspace"},
        {[](Solution& s) {
             auto& args = s.customKernel.postKernels[0].args;
             args.erase(args.begin());
         },
         "requires streamKReduce args SKSplitFactor and AddressWorkspace"},
        {[](Solution& s) { s.sizeMapping.clusterDim = TensileLite::dim3(2, 1, 1); },
         "Handwritten custom Stream-K kernels require ClusterDim [1, 1]"},
        {[](Solution& s) { s.sizeMapping.clusterDim = TensileLite::dim3(1, 2, 1); },
         "Handwritten custom Stream-K kernels require ClusterDim [1, 1]"},
        {[](Solution& s) {
             s.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::DataParallel;
         },
         "version 3 requires a StreamK solution"},
        {[](Solution& s) { s.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::None; },
         "version 3 requires a StreamK solution"},
    };
    for(size_t i = 0; i < invalid.size(); ++i)
    {
        ContractionSolution solution;
        configurePostKernels(solution);
        solution.customKernel.args = splitArgs();
        invalid[i].first(solution);
        try
        {
            solution.validatePersistentLoopArgs();
            ADD_FAILURE() << "case " << i << " did not throw";
        }
        catch(std::runtime_error const& e)
        {
            EXPECT_NE(std::string(e.what()).find(invalid[i].second), std::string::npos)
                << "case " << i << ": " << e.what();
        }
    }
}

// TilesBands needs the band count only a post kernel supplies, so the main
// kernel grid may not use it, with or without post kernels.
TEST(CustomKernelTest, MainGridRefusesTilesBands)
{
    ContractionSolution solution;
    solution.customKernel.name = "probe";
    solution.customKernel.grid
        = {CustomGridSize::One, CustomGridSize::TilesBands, CustomGridSize::One};
    EXPECT_THROW(solution.validatePersistentLoopArgs(), std::runtime_error);
}

// Parallel reduction needs a Stream-K solution even without post kernels.
TEST(CustomKernelTest, ParallelReductionRequiresStreamK)
{
    ContractionSolution solution;
    solution.customKernel.name       = "probe";
    solution.customKernel.streamKReductions = {CustomReductionMode::Parallel};
    EXPECT_THROW(solution.validateCustomPostKernels(), std::runtime_error);
}

// The layout-0 grid is not rounded to the cluster size either.
TEST(CustomKernelTest, HandwrittenStreamKRefusesCluster)
{
    ContractionSolution solution;
    solution.customKernel.name                  = "probe";
    solution.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::StreamK;
    solution.sizeMapping.clusterDim             = TensileLite::dim3(2, 1, 1);
    EXPECT_THROW(solution.validatePersistentLoopArgs(), std::runtime_error);
    solution.customKernel.generated = true;
    EXPECT_NO_THROW(solution.validatePersistentLoopArgs());
}

TEST(CustomKernelTest, PostKernelsRefuseGroupedGemm)
{
    ContractionSolution solution;
    configurePostKernels(solution);
    auto expectRefused = [](auto&& launch) {
        try
        {
            launch();
            ADD_FAILURE() << "launch did not throw";
        }
        catch(std::runtime_error const& e)
        {
            EXPECT_STREQ(e.what(), "Post kernels are not supported for grouped GEMM");
        }
    };
    expectRefused([&] {
        solution.solveGroupedGemm({dummyProblem()},
                                  ContractionSolution::GroupedInputs(),
                                  probeDevice(),
                                  nullptr,
                                  0,
                                  nullptr);
    });
    expectRefused([&] {
        solution.solveGroupedGemmGPU({dummyProblem()},
                                     ContractionSolution::GroupedInputs(),
                                     probeDevice(),
                                     nullptr,
                                     nullptr,
                                     nullptr);
    });
}

namespace
{
    // FNV-1a over the packed arguments and the launch geometry.
    struct CallDigest
    {
        uint64_t hash = 0xcbf29ce484222325ull;

        void add(void const* data, size_t size)
        {
            auto const* bytes = static_cast<uint8_t const*>(data);
            for(size_t i = 0; i < size; ++i)
                hash = (hash ^ bytes[i]) * 0x100000001b3ull;
        }

        void add(TensileLite::dim3 const& d)
        {
            for(size_t v : {size_t(d.x), size_t(d.y), size_t(d.z)})
                add(&v, sizeof(v));
        }
    };

    uint64_t digest(KernelInvocation const& call)
    {
        CallDigest d;
        d.add(call.args.data(), call.args.size());
        d.add(call.workGroupSize);
        d.add(call.numWorkGroups);
        d.add(call.numWorkItems);
        d.add(call.clusterDim);
        d.add(call.kernelName.data(), call.kernelName.size());
        return d.hash;
    }

    // Every semantic the probe problem can pack deterministically.
    std::vector<CustomArgDefinition> representativeArgs()
    {
        using S = CustomArgSemantic;
        using T = CustomArgType;
        return {
            {T::uint32, S::GemmInfo},
            {T::uint32, S::NumWorkGroups},
            {T::uint32, S::TensileInternalArg0},
            {T::uint32, S::TensileInternalArg1},
            {T::uint32, S::InternalArgs1},
            {T::uint32, S::SizeFree0},
            {T::uint32, S::SizeFree1},
            {T::uint32, S::SizeFree2},
            {T::uint32, S::SizeSum},
            {T::uint32, S::SizeSumDiv2},
            {T::uint32, S::SizeSum1},
            {T::uint32, S::SizeSum2},
            {T::address, S::AddressA},
            {T::address, S::AddressB},
            {T::address, S::AddressC},
            {T::address, S::AddressD},
            {T::uint32, S::StrideA0},
            {T::uint32, S::StrideA1},
            {T::uint32, S::StrideB0},
            {T::uint32, S::StrideB1},
            {T::uint32, S::StrideC0},
            {T::uint32, S::StrideC1},
            {T::uint32, S::StrideD0},
            {T::uint64, S::StrideD1},
            {T::uint32, S::StrideCK},
            {T::uint64, S::StrideA0Bytes},
            {T::uint64, S::StrideD0Bytes},
            {T::float32, S::Alpha},
            {T::float32, S::Beta},
            {T::int32, S::ComputeUnits},
            {T::uint32, S::SplitK},
            {T::uint32, S::OutputBF16},
            {T::uint32, S::Padding},
            {T::uint32, S::ConstantZero, 4},
            {T::uint32, S::ConstantOne},
            {T::uint32, S::DebugPattern},
            {T::uint32, S::DebugPattern},
            {T::address, S::AddressWorkspace},
            {T::address, S::AddressFlags},
            {T::address, S::AddressSynchronizer},
            {T::address, S::Synchronizer},
            {T::address, S::DebugBuffer},
            {T::uint32, S::GemmCount},
            {T::uint32, S::ItersPerTile},
            {T::uint32, S::MagicNumberItersPerTile},
            {T::uint32, S::MagicShiftItersPerTile},
            {T::uint32, S::TotalIters},
            {T::uint32, S::SKItersPerWG},
            {T::uint32, S::SKGrid},
            {T::uint32, S::SKTilesAndSplit},
            {T::uint32, S::MagicNumberSizeAlg1, 0, 1},
            {T::uint32, S::MagicShiftSizeAlg1, 0, 1},
            {T::uint32, S::FactorDim},
            {T::uint32, S::ActivationTypeArg},
            {T::float32, S::ActivationArg, 0, 0},
            {T::uint32, S::ActivationArg, 0, 1},
            {T::uint32, S::GSUSync},
            {T::int32, S::ESMRuntimeSupported},
            {T::int64, S::BatchOffsetD},
            {T::int64, S::BatchOffsetA},
            {T::int32, S::RR_WorkgroupMapping},
            {T::uint32, S::RR_MagicMultipleWgm},
            {T::int32, S::RR_QuotientTilesMByWgm},
            {T::uint32, S::RR_MagicShiftAndSignWgmMainBlock},
        };
    }

    ContractionInputs representativeInputs()
    {
        auto              fake = [](uintptr_t address) { return reinterpret_cast<void*>(address); };
        ContractionInputs inputs;
        inputs.a              = fake(0xa000);
        inputs.b              = fake(0xb000);
        inputs.c              = fake(0xc000);
        inputs.d              = fake(0xd000);
        inputs.ws             = fake(0xe000);
        inputs.Synchronizer   = fake(0xf000);
        inputs.alpha          = 2.5f;
        inputs.beta           = -1.25f;
        inputs.activationArgs = {0.5f};
        inputs.batchOffsetA   = 0x300000005LL;
        inputs.batchOffsetD   = 0x100000001LL;
        return inputs;
    }

    template <typename T>
    T namedArg(KernelInvocation const& call, std::string const& name)
    {
        auto it = KernelArguments::const_iterator(call.args, name);
        if(it == call.args.end())
            throw std::runtime_error("Missing packed argument " + name);
        auto field = *it;
        EXPECT_EQ(field.second, sizeof(T)) << name;
        T result{};
        std::memcpy(&result, field.first, std::min(sizeof(T), field.second));
        return result;
    }

    using Configure = std::function<void(
        ContractionSolution&, ContractionProblemGemm&, PersistentLaunchSettings&)>;

    struct RepresentativeCall
    {
        char const*                                  name;
        Configure                                    configure;
        std::function<void(KernelInvocation const&)> expect;
        size_t                                       argBytes;
        uint64_t                                     digest;
    };

    void configureStreamK(ContractionSolution& solution, PersistentLaunchSettings& launch)
    {
        solution.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::StreamK;
        solution.customKernel.workspaceType         = CustomWorkspaceType::StreamK;
        solution.customKernel.grid
            = {CustomGridSize::StreamKWithBatch, CustomGridSize::One, CustomGridSize::One};
        launch.tileProcessingStrategy = TileProcessingStrategy::StreamK;
    }

    void* address(KernelInvocation const& call, char const* name)
    {
        return namedArg<void*>(call, name);
    }

    void* const inputWs   = reinterpret_cast<void*>(0xe000);
    void* const inputSync = reinterpret_cast<void*>(0xf000);

    // Golden digests pinning the byte layout of generateCustomCall's arguments
    // and launch.
    std::vector<RepresentativeCall> const& representativeCalls()
    {
        static const std::vector<RepresentativeCall> calls{
            {"tiles",
             [](auto& solution, auto&, auto&) {
                 solution.customKernel.grid
                     = {CustomGridSize::TilesX, CustomGridSize::TilesY, CustomGridSize::Batch};
             },
             [](auto const& call) {
                 EXPECT_EQ(call.numWorkGroups.x, 8u);
                 EXPECT_EQ(call.numWorkGroups.y, 8u);
                 EXPECT_EQ(address(call, "AddressD"), reinterpret_cast<void*>(0xd000));
             },
             316,
             0x77e20b50bcd2df0aull},
            {"tilesFlattened",
             [](auto& solution, auto&, auto&) {
                 solution.internalArgsSupport.version = 1;
                 solution.customKernel.grid
                     = {CustomGridSize::TilesX, CustomGridSize::TilesY, CustomGridSize::Batch};
             },
             [](auto const& call) {
                 EXPECT_EQ(call.numWorkGroups.x, 64u);
                 EXPECT_EQ(call.numWorkGroups.y, 1u);
             },
             316,
             0xf5ea9f5546ac715full},
            {"splitKMultipleBuffer",
             [](auto& solution, auto& problem, auto&) {
                 solution.sizeMapping.globalAccumulation = 2;
                 solution.customKernel.grid
                     = {CustomGridSize::TilesXYBatchGSU, CustomGridSize::One, CustomGridSize::One};
                 problem.setParams().setGSU(4);
             },
             [](auto const& call) {
                 EXPECT_EQ(call.numWorkGroups.x, 256u);
                 EXPECT_EQ(namedArg<uint32_t>(call, "SplitK"), 2u);
                 EXPECT_EQ(address(call, "AddressC"), inputWs);
                 EXPECT_EQ(address(call, "AddressD"), inputWs);
             },
             316,
             0x7d33ab2fe5036458ull},
            {"computeUnits",
             [](auto& solution, auto& problem, auto&) {
                 solution.customKernel.grid
                     = {CustomGridSize::ComputeUnits, CustomGridSize::One, CustomGridSize::One};
                 problem.setParams().setSmCountTarget(96);
             },
             [](auto const& call) {
                 EXPECT_EQ(call.numWorkGroups.x, 96u);
                 EXPECT_EQ(namedArg<int32_t>(call, "ComputeUnits"), 96);
             },
             316,
             0x1841435f58750687ull},
            {"streamKTree",
             [](auto& solution, auto&, auto& launch) {
                 configureStreamK(solution, launch);
                 launch.grid      = 37;
                 launch.reduction = origami::reduction_t::tree;
             },
             [](auto const& call) {
                 EXPECT_EQ(call.numWorkGroups.x, 37u);
                 EXPECT_EQ(namedArg<uint32_t>(call, "SKGrid"), 37u);
                 EXPECT_EQ(address(call, "AddressFlags"), inputSync);
                 EXPECT_EQ(address(call, "AddressD"), reinterpret_cast<void*>(0xd000));
             },
             316,
             0x4f9b2824978a5ef9ull},
            {"streamKParallel",
             [](auto& solution, auto&, auto& launch) {
                 configureStreamK(solution, launch);
                 launch.grid      = 128;
                 launch.reduction = origami::reduction_t::parallel;
             },
             // Parallel digests encode the post-kernel contract: the main
             // kernel keeps the real C and D; partials go through
             // AddressWorkspace.
             [](auto const& call) {
                 EXPECT_EQ(namedArg<uint32_t>(call, "SKTilesAndSplit"), 2u);
                 EXPECT_EQ(address(call, "AddressFlags"), nullptr);
                 EXPECT_EQ(address(call, "AddressC"), reinterpret_cast<void*>(0xc000));
                 EXPECT_EQ(address(call, "AddressD"), reinterpret_cast<void*>(0xd000));
             },
             316,
             0x3f5df171b01d18a8ull},
            {"streamKParallelPostKernels",
             [](auto& solution, auto&, auto& launch) {
                 configureStreamK(solution, launch);
                 configurePostKernels(solution);
                 launch.grid      = 192;
                 launch.reduction = origami::reduction_t::parallel;
             },
             [](auto const& call) {
                 EXPECT_EQ(namedArg<uint32_t>(call, "SKTilesAndSplit"), 3u);
                 EXPECT_NE(namedArg<uint32_t>(call, "TotalIters"), 0u);
                 EXPECT_EQ(call.numWorkGroups.x, 192u);
                 EXPECT_EQ(address(call, "AddressD"), reinterpret_cast<void*>(0xd000));
             },
             316,
             0xcb1e99bb5fad2dadull},
            {"dataParallelV1Cluster",
             [](auto& solution, auto&, auto& launch) {
                 solution.internalArgsSupport.version                   = 3;
                 solution.internalArgsSupport.persistentLoopArgsVersion = 1;
                 solution.sizeMapping.clusterDim             = TensileLite::dim3(2, 2, 1);
                 solution.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::DataParallel;
                 solution.customKernel.grid
                     = {CustomGridSize::PersistentGrid, CustomGridSize::One, CustomGridSize::One};
                 launch.tileProcessingStrategy = TileProcessingStrategy::DataParallel;
                 launch.grid                   = 64;
             },
             [](auto const& call) {
                 EXPECT_EQ(call.numWorkGroups.x, 32u);
                 EXPECT_EQ(call.numWorkGroups.y, 2u);
                 EXPECT_EQ(call.clusterDim.x, 2u);
             },
             316,
             0xa988cb23ffa46eebull},
        };
        return calls;
    }

    template <bool T_Debug>
    KernelInvocation representativeCall(RepresentativeCall const& call)
    {
        ContractionSolution solution;
        configureProbeKernel(solution, {});
        solution.kernelName               = "probe";
        solution.sizeMapping.globalSplitU = 1;
        solution.customKernel.args        = representativeArgs();
        auto                     problem  = dummyProblem();
        PersistentLaunchSettings launch;
        call.configure(solution, problem, launch);
        auto device = probeDevice();
        // Resolved as solve() does.
        const size_t gsu = std::max<size_t>(1, problem.getParams().gsu());
        return solution.generateCustomCall<T_Debug>(
            problem,
            representativeInputs(),
            device,
            launch,
            GSUSettings{problem.getAccumulation(device, solution.sizeMapping, gsu)});
    }
}

// Pins the packed arguments and launch geometry of custom kernels covering the
// tile, split-K, persistent, DataParallel cluster and Stream-K tree/parallel paths.
TEST(CustomKernelTest, CustomCallMatchesGoldenDigest)
{
    for(auto const& call : representativeCalls())
    {
        SCOPED_TRACE(call.name);
        auto invocation = representativeCall<false>(call);
        EXPECT_EQ(invocation.args.size(), call.argBytes);
        EXPECT_EQ(digest(invocation), call.digest) << std::hex << digest(invocation);

        ::testing::internal::CaptureStdout();
        auto logged = representativeCall<true>(call);
        ::testing::internal::GetCapturedStdout();
        EXPECT_EQ(digest(logged), call.digest);
        call.expect(logged);
    }
}

// A post kernel's TilesBands grid launches one workgroup per (tile, band); the
// main kernel has no bands and keeps rejecting it.
TEST(CustomKernelTest, TilesBandsLaunchesBandsPerTile)
{
    ContractionSolution solution;
    configureProbeKernel(solution, {});
    auto problem = ContractionProblemGemm::GEMM(
        false, false, 1024, 768, 1024, 1024, 1024, 1024, 1.0, false, 3);
    auto                     device = probeDevice();
    PersistentLaunchSettings launch;
    auto const               schedule = solution.customCallSchedule(problem, device, GSUSettings{});
    vector3<CustomGridSize>  grid{
        CustomGridSize::TilesBands, CustomGridSize::One, CustomGridSize::One};

    KernelInvocation post;
    solution.customCallGrid(post, TensileLite::dim3(64, 1, 1), grid, 4, {}, problem, schedule, launch);
    EXPECT_EQ(post.workGroupSize.x, 64u);
    EXPECT_EQ(post.numWorkGroups.x, 8u * 6u * 3u * 4u);
    EXPECT_EQ(post.numWorkGroups.y, 1u);
    EXPECT_EQ(post.numWorkItems.x, 64u * 8u * 6u * 3u * 4u);

    EXPECT_THROW(
        solution.customCallGrid(
            post, TensileLite::dim3(64, 1, 1), grid, 0, {}, problem, schedule, launch),
        std::runtime_error);
    solution.customKernel.grid = grid;
    EXPECT_THROW(solution.generateCustomCall<false>(
                     problem, ContractionInputs(), device, launch, GSUSettings{}),
                 std::runtime_error);
}

// A non-persistent clustered custom kernel launches its tile grid rounded up to
// ClusterDim per dimension.
TEST(CustomKernelTest, ClusterGridRoundsUpToClusterDim)
{
    struct Case
    {
        TensileLite::dim3 clusterDim;
        size_t            groupsX;
        size_t            groupsY;
    };
    // 640x384 over 128x128 macro tiles is a 5x3 tile grid.
    auto problem
        = ContractionProblemGemm::GEMM(false, false, 640, 384, 256, 640, 256, 640, 1.0, false, 1);
    auto device = probeDevice();
    for(auto const& c :
        {Case{TensileLite::dim3(1, 1, 1), 5, 3}, Case{TensileLite::dim3(2, 2, 1), 6, 4}})
    {
        SCOPED_TRACE(::testing::Message() << c.clusterDim.x << "x" << c.clusterDim.y);
        ContractionSolution solution;
        configureProbeKernel(solution, {});
        solution.sizeMapping.clusterDim = c.clusterDim;
        PersistentLaunchSettings launch;
        auto                     call
            = solution.generateCustomCall<false>(
                problem, ContractionInputs(), device, launch, GSUSettings{});
        EXPECT_EQ(call.clusterDim.x, c.clusterDim.x);
        EXPECT_EQ(call.clusterDim.y, c.clusterDim.y);
        EXPECT_EQ(call.numWorkGroups.x, c.groupsX);
        EXPECT_EQ(call.numWorkGroups.y, c.groupsY);
        EXPECT_EQ(call.numWorkGroups.z, 1u);
        EXPECT_EQ(call.numWorkItems.x, 256u * c.groupsX);
        EXPECT_EQ(call.numWorkItems.y, c.groupsY);
        EXPECT_EQ(call.numWorkItems.z, 1u);
    }

    // A persistent grid comes from its schedule and is not rounded.
    ContractionSolution      persistent;
    PersistentLaunchSettings launch;
    configureProbeKernel(persistent, {});
    configureStreamK(persistent, launch);
    persistent.sizeMapping.clusterDim = TensileLite::dim3(2, 1, 1);
    launch.grid                       = 63;
    auto call = persistent.generateCustomCall<false>(
        problem, ContractionInputs(), device, launch, GSUSettings{});
    EXPECT_EQ(call.numWorkGroups.x, 63u);
    EXPECT_EQ(call.numWorkItems.x, 256u * 63);
}

// In Stream-K parallel reduction AddressC/D and their strides name the real C
// and D for every kernel; partials are reached only through AddressWorkspace.
TEST(CustomKernelTest, ParallelReductionKeepsRealCAndD)
{
    using S = CustomArgSemantic;
    using T = CustomArgType;

    ContractionSolution      solution;
    PersistentLaunchSettings launch;
    configureProbeKernel(solution, {});
    configureStreamK(solution, launch);
    launch.grid      = 128;
    launch.reduction = origami::reduction_t::parallel;
    // ldc > M, so the problem strides differ from packed workspace strides.
    auto problem = ContractionProblemGemm::GEMM(
        false, false, 1024, 768, 512, 1024, 512, 1536, 1.0, false, 2);
    auto device = probeDevice();
    auto inputs = representativeInputs();

    std::vector<CustomArgDefinition> const args{
        {T::address, S::AddressC},
        {T::address, S::AddressD},
        {T::uint32, S::StrideC0},
        {T::uint32, S::StrideC1},
        {T::uint32, S::StrideD0},
        {T::uint32, S::StrideD1},
        {T::address, S::AddressWorkspace},
    };
    auto const       schedule = solution.customCallSchedule(problem, device, GSUSettings{});
    KernelInvocation call;
    solution.customCallGrid(
        call,
        solution.customKernel.threads,
        solution.customKernel.grid,
        0,
        args,
        problem,
        schedule,
        launch);
    solution.packCustomArgs<false>(call, args, problem, inputs, device, launch, schedule);

    EXPECT_EQ(namedArg<void*>(call, "AddressC"), inputs.c);
    EXPECT_EQ(namedArg<void*>(call, "AddressD"), inputs.d);
    EXPECT_EQ(namedArg<uint32_t>(call, "StrideC0"), problem.c().strides()[1]);
    EXPECT_EQ(namedArg<uint32_t>(call, "StrideC1"), problem.c().strides()[2]);
    EXPECT_EQ(namedArg<uint32_t>(call, "StrideD0"), problem.d().strides()[1]);
    EXPECT_EQ(namedArg<uint32_t>(call, "StrideD1"), problem.d().strides()[2]);
    EXPECT_NE(namedArg<uint32_t>(call, "StrideC0"), 1024u);
    EXPECT_EQ(namedArg<void*>(call, "AddressWorkspace"), inputWs);
}
