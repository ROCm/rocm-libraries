// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified3dArguments.hpp"

/**
 * @file TestGfx942AttentionUnified3dArguments.cpp
 * @brief The segment launch's arguments equal, value by value and in order, what rocKE
 *        passes for the same strided decode request.
 *
 * The table (Gfx942AttentionUnified3dArgumentsTable.inc) is produced by
 * gen_gfx942_attention_unified_3d_arguments.py from rocKE's `_tiled_3d_signatures("gfx942",
 * ..., strided_kv=True)` (runtime num_query_heads, num_kv_heads, sliding_window included),
 * `_runtime_kernarg_values(...)` and `StridedKvCacheLayout(...).arguments()`. The build
 * generates it from the rocKE source tree (kernel_ingestor_engine/CMakeLists.txt), so a
 * change to the signature order or the stride packing fails here.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

struct ExpectedArgument
{
    const char* name;
    const char* type; // "ptr", "f32", "i32", "i64"
    const char* buffer; // for "ptr": the seg_vals buffer, "null" when absent
    int64_t integer;
    float real;
};

struct ArgumentsRow
{
    const char* label;
    int32_t batch;
    int32_t numQueryHeads;
    int32_t numKvHeads;
    float scale;
    std::array<int64_t, 4> kDims;
    std::array<int64_t, 4> kStrides;
    std::array<int64_t, 4> vDims;
    std::array<int64_t, 4> vStrides;
    std::array<ExpectedArgument, GFX942_UNIFIED_3D_SEGMENT_ARGUMENT_COUNT> arguments;
};

const std::vector<ArgumentsRow> ARGUMENTS_TABLE = {
#include "Gfx942AttentionUnified3dArgumentsTable.inc"
};

const char* typeName(Gfx942Unified3dArgumentKind kind)
{
    switch(kind)
    {
    case Gfx942Unified3dArgumentKind::POINTER:
        return "ptr";
    case Gfx942Unified3dArgumentKind::F32:
        return "f32";
    case Gfx942Unified3dArgumentKind::I32:
        return "i32";
    case Gfx942Unified3dArgumentKind::I64:
        return "i64";
    default:
        return "?";
    }
}

const char* bufferName(Gfx942Unified3dBuffer buffer)
{
    switch(buffer)
    {
    case Gfx942Unified3dBuffer::NONE:
        return "null";
    case Gfx942Unified3dBuffer::SEGM_OUTPUT:
        return "segm_output";
    case Gfx942Unified3dBuffer::SEGM_MAX:
        return "segm_max";
    case Gfx942Unified3dBuffer::SEGM_EXPSUM:
        return "segm_expsum";
    case Gfx942Unified3dBuffer::QUERY:
        return "query";
    case Gfx942Unified3dBuffer::KEY:
        return "key";
    case Gfx942Unified3dBuffer::VALUE:
        return "value";
    case Gfx942Unified3dBuffer::SEQUSED_K:
        return "seqused_k";
    case Gfx942Unified3dBuffer::CU_SEQLENS_Q:
        return "cu_seqlens_q";
    default:
        return "?";
    }
}

uint32_t floatBits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

Gfx942Unified3dSegmentArguments argumentsFor(const ArgumentsRow& row)
{
    return gfx942Unified3dSegmentArguments(row.batch,
                                           row.numQueryHeads,
                                           row.numKvHeads,
                                           row.scale,
                                           gfx942StridedKvArguments(row.kDims, row.kStrides),
                                           gfx942StridedKvArguments(row.vDims, row.vStrides));
}

} // namespace

TEST(TestGfx942AttentionUnified3dArguments, MatchesRockeOnEveryGeneratedRow)
{
    // BHSD x3, BSHD x3, padded row x2, padded capacity x1, mixed K-vs-V x3.
    ASSERT_EQ(std::size(ARGUMENTS_TABLE), 12u);
    for(const auto& row : ARGUMENTS_TABLE)
    {
        SCOPED_TRACE(row.label);
        const auto actual = argumentsFor(row);
        for(size_t i = 0; i < actual.size(); ++i)
        {
            const auto& want = row.arguments[i];
            const auto& got = actual[i];
            SCOPED_TRACE("argument " + std::to_string(i) + " (" + want.name + ")");
            EXPECT_STREQ(got.name, want.name);
            EXPECT_STREQ(typeName(got.kind), want.type);
            const std::string type(want.type);
            if(type == "ptr")
            {
                EXPECT_STREQ(bufferName(got.buffer), want.buffer);
                EXPECT_EQ(got.bits, 0u);
            }
            else if(type == "f32")
            {
                EXPECT_EQ(floatBits(got.f32()), floatBits(want.real));
                EXPECT_EQ(got.bits >> 32, 0u);
            }
            else
            {
                EXPECT_EQ(got.integer(), want.integer);
            }
        }
    }
}

// Hand-checked anchor: BSHD D128, Hkv 8, Skv 4096 (the second BSHD row's shape).
TEST(TestGfx942AttentionUnified3dArguments, BshdAnchor)
{
    const auto args
        = gfx942StridedKvArguments({4, 8, 4096, 128}, {4096LL * 8 * 128, 128, 8LL * 128, 1});
    EXPECT_EQ(args.strideBatchBytes, 2 * 4096 * 8 * 128);
    EXPECT_EQ(args.strideHeadBytes, 256);
    EXPECT_EQ(args.strideTokenBytes, 2048);
    EXPECT_EQ(args.spanBytes, 2 * (4095 * 1024 + 128));
}

TEST(TestGfx942AttentionUnified3dArguments, RefusesSpanOutsideInt32)
{
    EXPECT_THROW(gfx942StridedKvArguments({1, 1, 1 << 20, 1024}, {1LL << 30, 1LL << 30, 1024, 1}),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

// The token stride and span are in range, so only a batch or head stride's byte value can
// overflow: INT64_MAX / 2 elements still fit in bytes (x2), one more does not.
TEST(TestGfx942AttentionUnified3dArguments, RefusesBatchOrHeadStrideOverflowingInt64)
{
    constexpr int64_t FITS = std::numeric_limits<int64_t>::max() / 2;
    const auto args = gfx942StridedKvArguments({1, 1, 16, 64}, {FITS, FITS, 64, 1});
    EXPECT_EQ(args.strideBatchBytes, 2 * FITS);
    EXPECT_EQ(args.strideHeadBytes, 2 * FITS);
    EXPECT_THROW(gfx942StridedKvArguments({1, 1, 16, 64}, {FITS + 1, 1024, 64, 1}),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_THROW(gfx942StridedKvArguments({1, 1, 16, 64}, {1024, FITS + 1, 64, 1}),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestGfx942AttentionUnified3dArguments, WordsResolvePointersAndKeepScalars)
{
    const auto arguments = argumentsFor(ARGUMENTS_TABLE[1]);
    std::array<std::byte, 8> storage{};
    Gfx942Unified3dBufferAddresses addresses;
    addresses.segmOutput = storage.data();
    addresses.segmMax = &storage[1];
    addresses.segmExpsum = &storage[2];
    addresses.query = &storage[3];
    addresses.key = &storage[4];
    addresses.value = &storage[5];
    addresses.sequsedK = &storage[6];
    addresses.cuSeqlensQ = &storage[7];
    const auto words = gfx942Unified3dArgumentWords(arguments, addresses);
    const auto at = [&](size_t i) { return reinterpret_cast<uintptr_t>(&storage[i]); };
    const std::array<uint64_t, 12> pointers
        = {at(0), at(1), at(2), at(3), at(4), at(5), 0, 0, at(6), 0, 0, at(7)};
    for(size_t i = 0; i < pointers.size(); ++i)
    {
        EXPECT_EQ(words[i], pointers[i]) << arguments[i].name;
    }
    for(size_t i = pointers.size(); i < words.size(); ++i)
    {
        EXPECT_EQ(words[i], arguments[i].bits) << arguments[i].name;
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
