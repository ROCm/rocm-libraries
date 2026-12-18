// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <jitkc/jitkc.h>

#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"

/**
 * @file TestJitkcKernargTemplate.cpp
 * @brief The kernel-argument block packed once at plan build (JitkcKernargTemplate) and the
 *        per-launch copy that writes its pointer, f32 and i32 slots (JitkcKernargBlock): slots are
 *        found by the bytes jitkc packs, the fixed values stay as packed, a written block is
 *        byte-identical to a full pack of the same values, and a slot that cannot be verified
 *        refuses at plan build. Host only: the artifacts are launch metadata over a placeholder
 *        code object, and nothing is launched.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using hipdnn_plugin_sdk::HipdnnPluginException;

struct ArtifactDeleter
{
    void operator()(jitkcArtifact_t* a) const
    {
        jitkcArtifactDestroy(a);
    }
};
using Artifact = std::unique_ptr<jitkcArtifact_t, ArtifactDeleter>;

/// An artifact with these kernarg params (jitkc.artifact/v0 launch metadata).
Artifact artifactWith(const std::string& params, int kernargSize)
{
    const std::string metadata = R"({"schema":"jitkc.artifact/v0","symbol":"k","target":"gfx942",)"
                                 R"("kernarg_size":)"
                                 + std::to_string(kernargSize) + R"(,"params":[)" + params + "]}";
    constexpr std::array<uint8_t, 1> CODE{0};
    jitkcArtifact_t* artifact = nullptr;
    jitkcDiag_t* diag = nullptr;
    const auto status
        = jitkcArtifactLoad(CODE.data(), CODE.size(), metadata.c_str(), &artifact, &diag);
    const std::string message = diag != nullptr ? jitkcDiagMessage(diag) : "";
    jitkcDiagDestroy(diag);
    EXPECT_EQ(status, JITKC_STATUS_SUCCESS) << message;
    return Artifact(artifact);
}

/// A conv-like layout: pointers, sizes, a stride, values; the order is not the slot order.
constexpr const char* CONV_PARAMS
    = R"({"name":"N","type":"i32","offset":0,"size":4},)"
      R"({"name":"s0","type":"f32","offset":4,"size":4},)"
      R"({"name":"x","type":"ptr<f32,global>","offset":8,"size":8},)"
      R"({"name":"w","type":"ptr<f32,global>","offset":16,"size":8},)"
      R"({"name":"t0_sk","type":"i64","offset":24,"size":8},)"
      R"({"name":"y","type":"ptr<f32,global>","offset":32,"size":8},)"
      R"({"name":"t0","type":"ptr<f32,global>","offset":40,"size":8},)"
      R"({"name":"s1","type":"f32","offset":48,"size":4},)"
      R"({"name":"C","type":"i32","offset":52,"size":4})";
constexpr int CONV_KERNARG = 56;

JitkcArgs fixedConvArgs()
{
    auto args = makeJitkcArgs();
    jitkcArgsSetInt(args.get(), "N", 3);
    jitkcArgsSetInt(args.get(), "C", 17);
    jitkcArgsSetInt(args.get(), "t0_sk", 123456789012);
    jitkcArgsSetFloat(args.get(), "s0", 0.5);
    return args;
}

std::vector<uint8_t> fullPack(const jitkcArtifact_t& artifact, const jitkcArgs_t& args)
{
    size_t size = 0;
    jitkcArtifactPackKernargs(&artifact, &args, nullptr, 0, &size, nullptr);
    std::vector<uint8_t> bytes(size);
    EXPECT_EQ(
        jitkcArtifactPackKernargs(&artifact, &args, bytes.data(), bytes.size(), &size, nullptr),
        JITKC_STATUS_SUCCESS);
    return bytes;
}

void* address(uintptr_t value)
{
    void* pointer = nullptr;
    std::memcpy(static_cast<void*>(&pointer), &value, sizeof(pointer));
    return pointer;
}

TEST(TestJitkcKernargTemplate, SlotsAreFoundWhereJitkcPacksThem)
{
    const auto artifact = artifactWith(CONV_PARAMS, CONV_KERNARG);
    ASSERT_NE(artifact, nullptr);
    auto args = fixedConvArgs();
    const JitkcKernargTemplate kernargs(*artifact, *args, {"y", "x", "w", "t0"}, {"s1"});
    EXPECT_EQ(kernargs.bytes().size(), static_cast<size_t>(CONV_KERNARG));
    EXPECT_EQ(kernargs.argumentOffsets(), (std::vector<uint32_t>{0, 4, 8, 16, 24, 32, 40, 48, 52}));
    EXPECT_EQ(kernargs.pointerSlots(), (std::vector<uint32_t>{32, 8, 16, 40}));
    EXPECT_EQ(kernargs.f32Slots(), (std::vector<uint32_t>{48}));
}

TEST(TestJitkcKernargTemplate, AWrittenBlockIsAFullPackOfTheSameValues)
{
    const auto artifact = artifactWith(CONV_PARAMS, CONV_KERNARG);
    ASSERT_NE(artifact, nullptr);
    auto templateArgs = fixedConvArgs();
    const JitkcKernargTemplate kernargs(*artifact, *templateArgs, {"y", "x", "w", "t0"}, {"s1"});

    // Two launches with different pointers and values, each against a full pack.
    for(const uintptr_t base : {uintptr_t{0x7f0000001000}, uintptr_t{0x7f00deadbe00}})
    {
        JitkcKernargBlock block(kernargs);
        block.setPointer(0, address(base + 0x300));
        block.setPointer(1, address(base + 0x100));
        block.setPointer(2, address(base + 0x200));
        block.setPointer(3, address(base + 0x400));
        const float value = base == 0x7f0000001000 ? -2.25F : 7.0F;
        block.setF32(0, value);

        const auto args = fixedConvArgs();
        jitkcArgsSetPtr(args.get(), "x", address(base + 0x100));
        jitkcArgsSetPtr(args.get(), "w", address(base + 0x200));
        jitkcArgsSetPtr(args.get(), "y", address(base + 0x300));
        jitkcArgsSetPtr(args.get(), "t0", address(base + 0x400));
        jitkcArgsSetFloat(args.get(), "s1", static_cast<double>(value));
        const auto expected = fullPack(*artifact, *args);
        ASSERT_EQ(expected.size(), kernargs.bytes().size());
        EXPECT_EQ(std::memcmp(block.data(), expected.data(), expected.size()), 0);
    }
}

TEST(TestJitkcKernargTemplate, I32SlotsAreWrittenAtExecute)
{
    const auto artifact = artifactWith(CONV_PARAMS, CONV_KERNARG);
    ASSERT_NE(artifact, nullptr);
    auto templateArgs = makeJitkcArgs();
    jitkcArgsSetInt(templateArgs.get(), "t0_sk", 123456789012);
    jitkcArgsSetFloat(templateArgs.get(), "s0", 0.5);
    const JitkcKernargTemplate kernargs(
        *artifact, *templateArgs, {"y", "x", "w", "t0"}, {"s1"}, {"C", "N"});
    EXPECT_EQ(kernargs.i32Slots(), (std::vector<uint32_t>{52, 0}));
    for(size_t b : {0U, 1U, 2U, 3U, 52U, 53U, 54U, 55U})
    {
        EXPECT_EQ(kernargs.bytes()[b], 0u) << "byte " << b;
    }

    // Two launches with different values (one negative), each against a full pack.
    for(const int32_t base : {int32_t{5}, int32_t{-70000}})
    {
        JitkcKernargBlock block(kernargs);
        block.setPointer(0, address(0x7f0000003000));
        block.setPointer(1, address(0x7f0000001000));
        block.setPointer(2, address(0x7f0000002000));
        block.setPointer(3, address(0x7f0000004000));
        block.setF32(0, 1.5F);
        block.setI32(0, base + 1);
        block.setI32(1, base);

        auto args = makeJitkcArgs();
        jitkcArgsSetInt(args.get(), "t0_sk", 123456789012);
        jitkcArgsSetFloat(args.get(), "s0", 0.5);
        jitkcArgsSetInt(args.get(), "N", base);
        jitkcArgsSetInt(args.get(), "C", base + 1);
        jitkcArgsSetPtr(args.get(), "x", address(0x7f0000001000));
        jitkcArgsSetPtr(args.get(), "w", address(0x7f0000002000));
        jitkcArgsSetPtr(args.get(), "y", address(0x7f0000003000));
        jitkcArgsSetPtr(args.get(), "t0", address(0x7f0000004000));
        jitkcArgsSetFloat(args.get(), "s1", 1.5);
        const auto expected = fullPack(*artifact, *args);
        ASSERT_EQ(expected.size(), kernargs.bytes().size());
        EXPECT_EQ(std::memcmp(block.data(), expected.data(), expected.size()), 0);
    }
}

TEST(TestJitkcKernargTemplate, AnI32SlotOnAWiderParamIsRefused)
{
    // t0_sk is i64: an i32 sentinel fills only its low half, the slot is not one argument.
    const auto artifact = artifactWith(CONV_PARAMS, CONV_KERNARG);
    ASSERT_NE(artifact, nullptr);
    auto args = fixedConvArgs();
    for(const char* name : {"x", "w", "y", "t0"})
    {
        jitkcArgsSetPtr(args.get(), name, address(0x1000));
    }
    jitkcArgsSetFloat(args.get(), "s1", 1.0);
    EXPECT_THROW(JitkcKernargTemplate(*artifact, *args, {}, {}, {"t0_sk"}), HipdnnPluginException);
}

TEST(TestJitkcKernargTemplate, TheTemplateHoldsZerosInItsSlots)
{
    const auto artifact = artifactWith(CONV_PARAMS, CONV_KERNARG);
    ASSERT_NE(artifact, nullptr);
    auto args = fixedConvArgs();
    for(const char* name : {"w", "y", "t0"})
    {
        jitkcArgsSetPtr(args.get(), name, address(0x1000));
    }
    jitkcArgsSetFloat(args.get(), "s1", 1.0);
    const JitkcKernargTemplate kernargs(*artifact, *args, {"x"}, {});
    const auto& bytes = kernargs.bytes();
    for(size_t b = 8; b < 16; ++b)
    {
        EXPECT_EQ(bytes[b], 0u) << "byte " << b;
    }
}

TEST(TestJitkcKernargTemplate, NoSlotsIsTheFullPack)
{
    const auto artifact = artifactWith(CONV_PARAMS, CONV_KERNARG);
    ASSERT_NE(artifact, nullptr);
    auto args = fixedConvArgs();
    for(const char* name : {"x", "w", "y", "t0"})
    {
        jitkcArgsSetPtr(args.get(), name, address(0x1000));
    }
    jitkcArgsSetFloat(args.get(), "s1", 1.0);
    const auto expected = fullPack(*artifact, *args);
    const JitkcKernargTemplate kernargs(*artifact, *args, {}, {});
    EXPECT_EQ(kernargs.bytes(), expected);
    EXPECT_TRUE(kernargs.pointerSlots().empty());
    EXPECT_TRUE(kernargs.f32Slots().empty());
}

TEST(TestJitkcKernargTemplate, AStructParamKeepsItsPackedFields)
{
    const auto artifact = artifactWith(
        R"({"name":"p","type":"ptr<f16,global>","offset":0,"size":8},)"
        R"({"name":"dims","offset":8,"size":8,"fields":[)"
        R"({"name":"h","type":"i32","offset":0},{"name":"w","type":"i32","offset":4}]})",
        16);
    ASSERT_NE(artifact, nullptr);
    auto args = makeJitkcArgs();
    jitkcArgsSetInt(args.get(), "h", 5);
    jitkcArgsSetInt(args.get(), "w", 9);
    const JitkcKernargTemplate kernargs(*artifact, *args, {"p"}, {});
    EXPECT_EQ(kernargs.pointerSlots(), (std::vector<uint32_t>{0}));
    int32_t h = 0;
    int32_t w = 0;
    std::memcpy(&h, kernargs.bytes().data() + 8, sizeof(h));
    std::memcpy(&w, kernargs.bytes().data() + 12, sizeof(w));
    EXPECT_EQ(h, 5);
    EXPECT_EQ(w, 9);
}

TEST(TestJitkcKernargTemplate, ASlotTheKernelDoesNotHaveIsRefused)
{
    const auto artifact = artifactWith(CONV_PARAMS, CONV_KERNARG);
    ASSERT_NE(artifact, nullptr);
    auto args = fixedConvArgs();
    for(const char* name : {"x", "w", "y", "t0"})
    {
        jitkcArgsSetPtr(args.get(), name, address(0x1000));
    }
    jitkcArgsSetFloat(args.get(), "s1", 1.0);
    EXPECT_THROW(JitkcKernargTemplate(*artifact, *args, {"x", "t9"}, {}), HipdnnPluginException);
    EXPECT_THROW(JitkcKernargTemplate(*artifact, *args, {}, {"s7"}), HipdnnPluginException);
}

TEST(TestJitkcKernargTemplate, AMissingValueIsRefused)
{
    const auto artifact = artifactWith(CONV_PARAMS, CONV_KERNARG);
    ASSERT_NE(artifact, nullptr);
    auto args = fixedConvArgs();
    // y and s1 are neither set nor slots: the pack itself fails.
    EXPECT_THROW(JitkcKernargTemplate(*artifact, *args, {"x", "w", "t0"}, {}),
                 HipdnnPluginException);
}

TEST(TestJitkcKernargTemplate, APointerSlotOnAnIntegerParamIsRefused)
{
    const auto artifact = artifactWith(CONV_PARAMS, CONV_KERNARG);
    ASSERT_NE(artifact, nullptr);
    auto args = fixedConvArgs();
    for(const char* name : {"x", "w", "y", "t0"})
    {
        jitkcArgsSetPtr(args.get(), name, address(0x1000));
    }
    jitkcArgsSetFloat(args.get(), "s1", 1.0);
    // t0_sk is an i64: jitkc refuses a pointer value for it.
    EXPECT_THROW(JitkcKernargTemplate(*artifact, *args, {"t0_sk"}, {}), HipdnnPluginException);
}

TEST(TestJitkcKernargTemplate, AnF32SlotOnAnIntegerParamIsRefused)
{
    const auto artifact = artifactWith(CONV_PARAMS, CONV_KERNARG);
    ASSERT_NE(artifact, nullptr);
    auto args = fixedConvArgs();
    for(const char* name : {"x", "w", "y", "t0"})
    {
        jitkcArgsSetPtr(args.get(), name, address(0x1000));
    }
    jitkcArgsSetFloat(args.get(), "s1", 1.0);
    // C is an i32: whatever jitkc packs for a float value there is not the f32 sentinel.
    EXPECT_THROW(JitkcKernargTemplate(*artifact, *args, {}, {"C"}), HipdnnPluginException);
}

TEST(TestJitkcKernargTemplate, ABlockOverTheLimitIsRefused)
{
    const auto artifact = artifactWith(R"({"name":"p","type":"ptr<f32,global>","offset":4096,)"
                                       R"("size":8})",
                                       4104);
    ASSERT_NE(artifact, nullptr);
    auto args = makeJitkcArgs();
    EXPECT_THROW(JitkcKernargTemplate(*artifact, *args, {"p"}, {}), HipdnnPluginException);
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif
