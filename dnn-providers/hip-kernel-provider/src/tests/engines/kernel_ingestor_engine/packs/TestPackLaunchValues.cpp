// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>

#include "engines/kernel_ingestor_engine/packs/AttentionDenseTestArch.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFwdLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionDenseLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx950AttentionDenseLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/packs/PointwiseLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanTestUtilities.hpp"

#ifdef HIPDNN_ENGINE_FLYDSL
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdDeviceHarness.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdLaunchValues.hpp"
#endif

/**
 * @file TestPackLaunchValues.cpp
 * @brief The saved launch values of each pack: every member of the launch state maps to
 *        the value of its own name and type, and to no other value. Each pack reads its
 *        values back into the same launch state, and refuses values outside its contract.
 *
 * Each member gets a distinct value, so a swapped or dropped mapping shows. The expected
 * names are written out again here: they are the stored contract, and a test that shared
 * the constants would not see a rename.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using hipdnn_plugin_sdk::ingestor::MetadataType;
using hipdnn_plugin_sdk::ingestor::MetadataValue;
using hipdnn_plugin_sdk::ingestor::MetadataValues;
using hipdnn_plugin_sdk::ingestor::SavedLaunchInputs;
using hipdnn_plugin_sdk::ingestor::toString;
using testing::launchValuesUnder;

TEST(TestPackLaunchValues, PointwiseValuesMatchTheV1Contract)
{
    const PointwiseBinding binding{11, 12, 13};

    const MetadataValues values = pointwiseLaunchValues(binding, 256);

    const MetadataValues expected{{"input_a.uid", int64_t{11}},
                                  {"input_b.uid", int64_t{12}},
                                  {"output.uid", int64_t{13}},
                                  {"block_size", int64_t{256}}};
    EXPECT_EQ(values, expected);
    EXPECT_EQ(POINTWISE_DISPATCH_SYMBOL_V1, "hipkernel.pointwise.dispatch.v1");
}

TEST(TestPackLaunchValues, ConvFwdValuesMatchTheV1Contract)
{
    const ConvFwdBinding binding{21, 22, 23};
    const ConvFwdExtents extents{31, 32, 33, 34, 35, 36, 37};

    const MetadataValues values = convFwdLaunchValues(binding, extents, 64);

    const MetadataValues expected{{"x.uid", int64_t{21}},
                                  {"w.uid", int64_t{22}},
                                  {"y.uid", int64_t{23}},
                                  {"n", int64_t{31}},
                                  {"c", int64_t{32}},
                                  {"h", int64_t{33}},
                                  {"width", int64_t{34}},
                                  {"k", int64_t{35}},
                                  {"r", int64_t{36}},
                                  {"s", int64_t{37}},
                                  {"block_size", int64_t{64}}};
    EXPECT_EQ(values, expected);
    EXPECT_EQ(CONV_FWD_DISPATCH_SYMBOL_V1, "hipkernel.conv_fwd.dispatch.v1");
}

TEST(TestPackLaunchValues, Gfx950AttentionDenseValuesMatchTheV1Contract)
{
    AttentionDenseBinding binding;
    binding.q = 41;
    binding.k = 42;
    binding.v = 43;
    binding.o = 44;
    binding.causal = 1;
    binding.slidingWindow = 45;
    binding.scale = 0.1F;

    AttentionDenseProblem problem;
    problem.batch = 51;
    problem.seqLenQ = 52;
    problem.seqLenKv = 53;
    problem.numQueryHeads = 54;
    problem.numKvHeads = 55;
    problem.headSize = 56;
    problem.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16;

    const MetadataValues values = launchValuesUnder(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V2,
                                                    gfx950AttentionDenseArch(),
                                                    binding,
                                                    problem,
                                                    128);

    const MetadataValues expected{{"q.uid", int64_t{41}},
                                  {"k.uid", int64_t{42}},
                                  {"v.uid", int64_t{43}},
                                  {"o.uid", int64_t{44}},
                                  {"causal", int64_t{1}},
                                  {"sliding_window", int64_t{45}},
                                  {"batch", int64_t{51}},
                                  {"seqlen_q", int64_t{52}},
                                  {"seqlen_kv", int64_t{53}},
                                  {"num_query_heads", int64_t{54}},
                                  {"num_kv_heads", int64_t{55}},
                                  {"head_size", int64_t{56}},
                                  {"block_m", int64_t{128}},
                                  {"scale", static_cast<double>(0.1F)},
                                  {"data_type", std::string("BFLOAT16")},
                                  {"stride_layout", std::string("bshd")}};
    EXPECT_EQ(values, expected);
    EXPECT_EQ(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V1,
              "hipkernel.gfx950_attention_dense.dispatch.v1");
    EXPECT_EQ(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V2,
              "hipkernel.gfx950_attention_dense.dispatch.v2");

    // The stored double converts back to the float the kernel takes, bit for bit.
    const auto stored = values.find("scale");
    ASSERT_NE(stored, values.end());
    const auto* storedScale = std::get_if<double>(&stored->second);
    ASSERT_NE(storedScale, nullptr);
    const auto restored = static_cast<float>(*storedScale);
    uint32_t restoredBits = 0;
    uint32_t originalBits = 0;
    std::memcpy(&restoredBits, &restored, sizeof(restoredBits));
    std::memcpy(&originalBits, &binding.scale, sizeof(originalBits));
    EXPECT_EQ(restoredBits, originalBits);
}

TEST(TestPackLaunchValues, Gfx950AttentionDenseBiasValuesMatchTheV3Contract)
{
    AttentionDenseBinding binding;
    binding.q = 41;
    binding.k = 42;
    binding.v = 43;
    binding.o = 44;
    binding.causal = 1;
    binding.slidingWindow = 45;
    binding.scale = 0.1F;
    binding.bias = AttentionDenseBias{46, {61, 62, 63}};

    AttentionDenseProblem problem;
    problem.batch = 51;
    problem.seqLenQ = 52;
    problem.seqLenKv = 53;
    problem.numQueryHeads = 54;
    problem.numKvHeads = 55;
    problem.headSize = 56;
    problem.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16;

    const MetadataValues values = launchValuesUnder(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V3,
                                                    gfx950AttentionDenseArch(),
                                                    binding,
                                                    problem,
                                                    128);

    const MetadataValues expected{{"q.uid", int64_t{41}},
                                  {"k.uid", int64_t{42}},
                                  {"v.uid", int64_t{43}},
                                  {"o.uid", int64_t{44}},
                                  {"causal", int64_t{1}},
                                  {"sliding_window", int64_t{45}},
                                  {"batch", int64_t{51}},
                                  {"seqlen_q", int64_t{52}},
                                  {"seqlen_kv", int64_t{53}},
                                  {"num_query_heads", int64_t{54}},
                                  {"num_kv_heads", int64_t{55}},
                                  {"head_size", int64_t{56}},
                                  {"block_m", int64_t{128}},
                                  {"scale", static_cast<double>(0.1F)},
                                  {"data_type", std::string("BFLOAT16")},
                                  {"stride_layout", std::string("bshd")},
                                  {"bias.uid", int64_t{46}},
                                  {"bias.stride_batch", int64_t{61}},
                                  {"bias.stride_head", int64_t{62}},
                                  {"bias.stride_query", int64_t{63}}};
    EXPECT_EQ(values, expected);
    EXPECT_EQ(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V3,
              "hipkernel.gfx950_attention_dense.dispatch.v3");
}

// ---------------------------------------------------------------------------
// Reading saved values back
// ---------------------------------------------------------------------------

PointwiseLaunchInputs pointwiseInputs()
{
    return PointwiseLaunchInputs{PointwiseBinding{11, 12, 13}, 256};
}

ConvFwdLaunchInputs convFwdInputs()
{
    // Distinct extents with r <= h and s <= width.
    return ConvFwdLaunchInputs{
        ConvFwdBinding{21, 22, 23}, ConvFwdExtents{31, 32, 33, 34, 35, 3, 4}, 64};
}

// A shape the gfx950 match serves, with distinct values, and a saved window the reader admits
// (see attention_dense::readLaunchInputs).
Gfx950AttentionDenseLaunchInputs gfx950AttentionDenseInputs()
{
    Gfx950AttentionDenseLaunchInputs launch;
    launch.binding.q = 41;
    launch.binding.k = 42;
    launch.binding.v = 43;
    launch.binding.o = 44;
    launch.binding.causal = 1;
    launch.binding.slidingWindow = 45;
    launch.binding.scale = 0.1F;
    launch.problem.batch = 51;
    launch.problem.seqLenQ = 1536;
    launch.problem.seqLenKv = 1600;
    launch.problem.numQueryHeads = 8;
    launch.problem.numKvHeads = 4;
    launch.problem.headSize = 128;
    launch.problem.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16;
    launch.blockM = 256;
    // Saved only by the strided contract: the kernel's tile, and that its (grid) body reads the
    // strides.
    launch.binding.blockN = 64;
    launch.binding.readsStrides = true;
    return launch;
}

// The inputs above with a full [B, Hq, Sq, Skv] bias, packed with the key axis innermost.
Gfx950AttentionDenseLaunchInputs gfx950AttentionDenseBiasInputs()
{
    auto launch = gfx950AttentionDenseInputs();
    const auto& problem = launch.problem;
    const int64_t queryStride = problem.seqLenKv;
    const int64_t headStride = problem.seqLenQ * queryStride;
    const int64_t batchStride = problem.numQueryHeads * headStride;
    launch.binding.bias = AttentionDenseBias{46,
                                             {static_cast<int32_t>(batchStride),
                                              static_cast<int32_t>(headStride),
                                              static_cast<int32_t>(queryStride)}};
    return launch;
}

SavedLaunchInputs savedPointwise()
{
    const auto launch = pointwiseInputs();
    return {std::string(POINTWISE_DISPATCH_SYMBOL_V1),
            pointwiseLaunchValues(launch.binding, launch.blockSize)};
}

SavedLaunchInputs savedConvFwd()
{
    const auto launch = convFwdInputs();
    return {std::string(CONV_FWD_DISPATCH_SYMBOL_V1),
            convFwdLaunchValues(launch.binding, launch.extents, launch.blockSize)};
}

// Saved under v2, the contract new plans carry.
SavedLaunchInputs savedGfx950AttentionDense()
{
    const auto launch = gfx950AttentionDenseInputs();
    return {std::string(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V2),
            launchValuesUnder(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V2,
                              gfx950AttentionDenseArch(),
                              launch.binding,
                              launch.problem,
                              launch.blockM)};
}

// Saved under v3, the contract of a plan with a bias.
SavedLaunchInputs savedGfx950AttentionDenseBias()
{
    const auto launch = gfx950AttentionDenseBiasInputs();
    return {std::string(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V3),
            launchValuesUnder(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V3,
                              gfx950AttentionDenseArch(),
                              launch.binding,
                              launch.problem,
                              launch.blockM)};
}

// Expects `read` to refuse `inputs` as a valid plan that cannot be restored, with `phrase`
// in the message.
template <typename TReader>
void expectReadRefusal(TReader read, const SavedLaunchInputs& inputs, const std::string& phrase)
{
    serialization::expectIngestorPlanRefusal(
        [&]() { static_cast<void>(read(inputs)); }, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, phrase);
}

// The refusals every reader shares: a missing value, an extra value, an integer stored as a
// string or as an integer list, and the unversioned dispatch name, which is registered but
// names no contract.
template <typename TReader>
void expectCommonReadRefusals(TReader read,
                              const SavedLaunchInputs& valid,
                              const std::string& unversionedAlias,
                              const std::string& integerName)
{
    SavedLaunchInputs missing = valid;
    missing.values.erase(integerName);
    expectReadRefusal(read, missing, "needs launch value '" + integerName + "'");

    SavedLaunchInputs extra = valid;
    extra.values["unexpected"] = int64_t{1};
    expectReadRefusal(read, extra, "launch value 'unexpected' is not part of the contract");

    SavedLaunchInputs wrongType = valid;
    wrongType.values[integerName] = std::string("1");
    expectReadRefusal(read, wrongType, "launch value '" + integerName + "'");
    expectReadRefusal(read, wrongType, "must be int in [");
    expectReadRefusal(read, wrongType, "and the plan holds string");

    SavedLaunchInputs wrongList = valid;
    wrongList.values[integerName] = std::vector<int64_t>{1};
    expectReadRefusal(read, wrongList, "and the plan holds int_list");

    SavedLaunchInputs unversioned = valid;
    unversioned.dispatchSymbol = unversionedAlias;
    expectReadRefusal(read, unversioned, "names no launch-value contract");
}

// The scales a dense reader restores: the [2^-64, 2^4] its graph match serves, bounds
// included, and nothing else. A float scale outside it is refused with the match's reason;
// NaN and the infinities are refused before that, as no float launch argument holds them.
template <typename TReader>
void expectDenseScaleRangeRestores(TReader read, const SavedLaunchInputs& valid)
{
    for(const float scale : {0x1p-64F, 0x1p4F})
    {
        SCOPED_TRACE(scale);
        SavedLaunchInputs bound = valid;
        bound.values["scale"] = static_cast<double>(scale);
        EXPECT_EQ(read(bound).binding.scale, scale);
    }

    // The float just past each bound first, then zero, a negative and far-off scales.
    for(const float scale :
        {0x1.fffffep-65F, 0x1.000002p4F, 0.0F, -1.0F, 0x1p-65F, 0x1p5F, 0x1p-100F, 1e30F})
    {
        SCOPED_TRACE(scale);
        SavedLaunchInputs outside = valid;
        outside.values["scale"] = static_cast<double>(scale);
        expectReadRefusal(read, outside, "launch value 'scale'");
        expectReadRefusal(read, outside, "is outside the supported [2^-64, 2^4]");
    }

    for(const double scale : {std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity(),
                              -std::numeric_limits<double>::infinity()})
    {
        SCOPED_TRACE(scale);
        SavedLaunchInputs notFinite = valid;
        notFinite.values["scale"] = scale;
        expectReadRefusal(read, notFinite, "launch value 'scale'");
        expectReadRefusal(read, notFinite, "must be a finite double");
    }
}

TEST(TestPackLaunchValues, PointwiseInputsRoundTripThroughTheirValues)
{
    const auto expected = pointwiseInputs();

    const auto read = readPointwiseLaunchInputs(savedPointwise());

    EXPECT_EQ(read.binding.inputA, expected.binding.inputA);
    EXPECT_EQ(read.binding.inputB, expected.binding.inputB);
    EXPECT_EQ(read.binding.output, expected.binding.output);
    EXPECT_EQ(read.blockSize, expected.blockSize);
}

TEST(TestPackLaunchValues, ConvFwdInputsRoundTripThroughTheirValues)
{
    const auto expected = convFwdInputs();

    const auto read = readConvFwdLaunchInputs(savedConvFwd());

    EXPECT_EQ(read.binding.x, expected.binding.x);
    EXPECT_EQ(read.binding.w, expected.binding.w);
    EXPECT_EQ(read.binding.y, expected.binding.y);
    EXPECT_EQ(read.extents.n, expected.extents.n);
    EXPECT_EQ(read.extents.c, expected.extents.c);
    EXPECT_EQ(read.extents.h, expected.extents.h);
    EXPECT_EQ(read.extents.width, expected.extents.width);
    EXPECT_EQ(read.extents.k, expected.extents.k);
    EXPECT_EQ(read.extents.r, expected.extents.r);
    EXPECT_EQ(read.extents.s, expected.extents.s);
    EXPECT_EQ(read.blockSize, expected.blockSize);
}

TEST(TestPackLaunchValues, Gfx950AttentionDenseInputsRoundTripThroughTheirValues)
{
    const auto expected = gfx950AttentionDenseInputs();

    const auto read = readGfx950AttentionDenseLaunchInputs(savedGfx950AttentionDense());

    EXPECT_EQ(read.binding.q, expected.binding.q);
    EXPECT_EQ(read.binding.k, expected.binding.k);
    EXPECT_EQ(read.binding.v, expected.binding.v);
    EXPECT_EQ(read.binding.o, expected.binding.o);
    EXPECT_EQ(read.binding.causal, expected.binding.causal);
    EXPECT_EQ(read.binding.slidingWindow, expected.binding.slidingWindow);
    uint32_t readScaleBits = 0;
    uint32_t expectedScaleBits = 0;
    std::memcpy(&readScaleBits, &read.binding.scale, sizeof(readScaleBits));
    std::memcpy(&expectedScaleBits, &expected.binding.scale, sizeof(expectedScaleBits));
    EXPECT_EQ(readScaleBits, expectedScaleBits);
    EXPECT_EQ(read.problem.batch, expected.problem.batch);
    EXPECT_EQ(read.problem.seqLenQ, expected.problem.seqLenQ);
    EXPECT_EQ(read.problem.seqLenKv, expected.problem.seqLenKv);
    EXPECT_EQ(read.problem.numQueryHeads, expected.problem.numQueryHeads);
    EXPECT_EQ(read.problem.numKvHeads, expected.problem.numKvHeads);
    EXPECT_EQ(read.problem.headSize, expected.problem.headSize);
    EXPECT_EQ(read.problem.dataType, expected.problem.dataType);
    EXPECT_EQ(read.blockM, expected.blockM);
    EXPECT_FALSE(read.binding.bias.has_value());
}

TEST(TestPackLaunchValues, Gfx950AttentionDenseBiasInputsRoundTripThroughTheirValues)
{
    const auto expected = gfx950AttentionDenseBiasInputs();

    const auto read = readGfx950AttentionDenseLaunchInputs(savedGfx950AttentionDenseBias());

    EXPECT_EQ(read.binding.q, expected.binding.q);
    EXPECT_EQ(read.binding.o, expected.binding.o);
    EXPECT_EQ(read.problem.batch, expected.problem.batch);
    EXPECT_EQ(read.blockM, expected.blockM);
    ASSERT_TRUE(read.binding.bias.has_value());
    EXPECT_EQ(read.binding.bias->uid, expected.binding.bias->uid);
    EXPECT_EQ(read.binding.bias->strides, expected.binding.bias->strides);
}

// v1 and v2 differ only in the kernel arguments the launch passes, so one value set reads
// the same under either name, and a version the pack never defined is refused. (v3, the
// legacy bias contract, and v4, the strided contract, have value sets of their own: see the
// bias and strided contracts.)
TEST(TestPackLaunchValues, Gfx950AttentionDenseReadsTheSameValuesUnderV1AndV2)
{
    auto v1 = savedGfx950AttentionDense();
    v1.dispatchSymbol = std::string(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V1);
    const auto fromV1 = readGfx950AttentionDenseLaunchInputs(v1);
    const auto fromV2 = readGfx950AttentionDenseLaunchInputs(savedGfx950AttentionDense());

    EXPECT_EQ(fromV1.binding.q, fromV2.binding.q);
    EXPECT_EQ(fromV1.binding.o, fromV2.binding.o);
    EXPECT_EQ(fromV1.problem.batch, fromV2.problem.batch);
    EXPECT_EQ(fromV1.problem.seqLenKv, fromV2.problem.seqLenKv);
    EXPECT_EQ(fromV1.problem.numQueryHeads, fromV2.problem.numQueryHeads);
    EXPECT_EQ(fromV1.problem.numKvHeads, fromV2.problem.numKvHeads);
    EXPECT_EQ(fromV1.blockM, fromV2.blockM);

    auto v6 = savedGfx950AttentionDense();
    v6.dispatchSymbol = "hipkernel.gfx950_attention_dense.dispatch.v6";
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs, v6, "names no launch-value contract");
}

TEST(TestPackLaunchValues, PointwiseRefusesMalformedValues)
{
    const auto valid = savedPointwise();
    expectCommonReadRefusals(
        &readPointwiseLaunchInputs, valid, "hipkernel.pointwise.dispatch", "block_size");

    SavedLaunchInputs zeroBlock = valid;
    zeroBlock.values["block_size"] = int64_t{0};
    expectReadRefusal(&readPointwiseLaunchInputs, zeroBlock, "launch value 'block_size'");
}

TEST(TestPackLaunchValues, ConvFwdRefusesMalformedValues)
{
    const auto valid = savedConvFwd();
    expectCommonReadRefusals(&readConvFwdLaunchInputs, valid, "hipkernel.conv_fwd.dispatch", "h");

    SavedLaunchInputs filterTooTall = valid;
    filterTooTall.values["r"] = int64_t{34};
    expectReadRefusal(&readConvFwdLaunchInputs, filterTooTall, "must not exceed 'h' and 'width'");
}

TEST(TestPackLaunchValues, ConvFwdEnforcesTheLaunchAxisWorkItemLimit)
{
    // block_size = 256: 16,777,215 blocks = 4,294,967,040 work-items <= UINT32_MAX (fits).
    SavedLaunchInputs atLimit = savedConvFwd();
    atLimit.values["n"] = int64_t{16777215};
    atLimit.values["c"] = int64_t{1};
    atLimit.values["h"] = int64_t{256};
    atLimit.values["width"] = int64_t{1};
    atLimit.values["k"] = int64_t{1};
    atLimit.values["r"] = int64_t{1};
    atLimit.values["s"] = int64_t{1};
    atLimit.values["block_size"] = int64_t{256};
    const auto restored = readConvFwdLaunchInputs(atLimit);
    EXPECT_EQ(restored.extents.n, 16777215);
    EXPECT_EQ(restored.blockSize, 256);

    // 16,777,216 blocks fits uint32_t, but blocks * block_size = 2^32 exceeds UINT32_MAX.
    SavedLaunchInputs pastLimit = atLimit;
    pastLimit.values["n"] = int64_t{16777216};
    expectReadRefusal(&readConvFwdLaunchInputs, pastLimit, "work-item launch axis limit");

    // total = 65537 * 65535 = 4,294,967,295 (UINT32_MAX) rounds up to 16,777,216 blocks,
    // so blocks * 256 = 2^32 still exceeds the launch axis limit.
    SavedLaunchInputs roundedPastLimit = atLimit;
    roundedPastLimit.values["n"] = int64_t{65537};
    roundedPastLimit.values["h"] = int64_t{1};
    roundedPastLimit.values["k"] = int64_t{65535};
    expectReadRefusal(&readConvFwdLaunchInputs, roundedPastLimit, "work-item launch axis limit");
}

TEST(TestPackLaunchValues, Gfx950AttentionDenseRefusesMalformedValues)
{
    const auto valid = savedGfx950AttentionDense();
    expectCommonReadRefusals(&readGfx950AttentionDenseLaunchInputs,
                             valid,
                             "hipkernel.gfx950_attention_dense.dispatch",
                             "batch");

    SavedLaunchInputs wideBatch = valid;
    wideBatch.values["batch"] = int64_t{2147483648};
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs, wideBatch, "launch value 'batch'");

    // 0.1 as a double is not a float value, so no float scale was saved as it.
    SavedLaunchInputs doubleScale = valid;
    doubleScale.values["scale"] = 0.1;
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs, doubleScale, "launch value 'scale'");

    SavedLaunchInputs floatType = valid;
    floatType.values["data_type"] = std::string("FLOAT");
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs, floatType, "launch value 'data_type'");

    SavedLaunchInputs otherLayout = valid;
    otherLayout.values["stride_layout"] = std::string("bhsd");
    expectReadRefusal(
        &readGfx950AttentionDenseLaunchInputs, otherLayout, "launch value 'stride_layout'");

    SavedLaunchInputs unbuiltTile = valid;
    unbuiltTile.values["block_m"] = int64_t{64};
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs, unbuiltTile, "launch value 'block_m'");
}

TEST(TestPackLaunchValues, Gfx950AttentionDenseRefusesMalformedBiasValues)
{
    const auto valid = savedGfx950AttentionDenseBias();
    expectCommonReadRefusals(&readGfx950AttentionDenseLaunchInputs,
                             valid,
                             "hipkernel.gfx950_attention_dense.dispatch",
                             "bias.stride_head");

    // v1 and v2 carry no bias, and v3 needs every bias value. The values are a std::map,
    // so the first name v1 and v2 lack, and the one refused, is 'bias.stride_batch'.
    for(const char* plainContract : {"hipkernel.gfx950_attention_dense.dispatch.v1",
                                     "hipkernel.gfx950_attention_dense.dispatch.v2"})
    {
        SCOPED_TRACE(plainContract);
        SavedLaunchInputs biasUnderPlain = valid;
        biasUnderPlain.dispatchSymbol = plainContract;
        expectReadRefusal(&readGfx950AttentionDenseLaunchInputs,
                          biasUnderPlain,
                          "launch value 'bias.stride_batch' is not part of the contract");
    }

    SavedLaunchInputs noBiasUid = valid;
    noBiasUid.values.erase("bias.uid");
    expectReadRefusal(
        &readGfx950AttentionDenseLaunchInputs, noBiasUid, "needs launch value 'bias.uid'");

    // The kernel takes each stride as an int32_t.
    for(const int64_t stride : {int64_t{-1}, int64_t{2147483648}})
    {
        SCOPED_TRACE(stride);
        SavedLaunchInputs outside = valid;
        outside.values["bias.stride_query"] = stride;
        expectReadRefusal(
            &readGfx950AttentionDenseLaunchInputs, outside, "launch value 'bias.stride_query'");
    }

    // Each stride fits an int32_t, but the batch axis then reaches past element 2^31.
    SavedLaunchInputs farReach = valid;
    farReach.values["bias.stride_batch"] = int64_t{2147483647};
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs, farReach, "reach element 2^31");

    // A plain plan relabelled v3 holds none of the bias values v3 needs.
    SavedLaunchInputs plainUnderV3 = savedGfx950AttentionDense();
    plainUnderV3.dispatchSymbol = "hipkernel.gfx950_attention_dense.dispatch.v3";
    expectReadRefusal(
        &readGfx950AttentionDenseLaunchInputs, plainUnderV3, "needs launch value 'bias.uid'");
}

// The kernel indexes the bias in 32-bit elements, so element 2^31 - 1 is the last one a
// plan may reach, as additiveBiasFor() decides for a graph. With a batch of 2 and the head
// and query axes broadcast, the reach is stride_batch + (seqlen_kv - 1).
TEST(TestPackLaunchValues, Gfx950AttentionDenseReadsABiasReachingTheLastInt32Element)
{
    constexpr int64_t LAST_ELEMENT = 2147483647; // 2^31 - 1

    SavedLaunchInputs edge = savedGfx950AttentionDenseBias();
    const int64_t keyReach = std::get<int64_t>(edge.values.at("seqlen_kv")) - 1;
    edge.values["batch"] = int64_t{2};
    edge.values["bias.stride_head"] = int64_t{0};
    edge.values["bias.stride_query"] = int64_t{0};
    edge.values["bias.stride_batch"] = LAST_ELEMENT - keyReach;

    const auto read = readGfx950AttentionDenseLaunchInputs(edge);
    ASSERT_TRUE(read.binding.bias.has_value());
    EXPECT_EQ(read.binding.bias->strides[0], LAST_ELEMENT - keyReach);

    SavedLaunchInputs past = edge;
    past.values["bias.stride_batch"] = LAST_ELEMENT - keyReach + 1;
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs, past, "reach element 2^31");

    // With a single key, the batch stride is the whole reach, so the largest stride the
    // kernel takes is read too. No window: one key would leave a windowed plan's last query
    // rows without any, which the reader refuses for its own reason.
    SavedLaunchInputs widest = edge;
    widest.values["seqlen_kv"] = int64_t{1};
    widest.values["sliding_window"] = int64_t{0};
    widest.values["bias.stride_batch"] = LAST_ELEMENT;
    const auto readWidest = readGfx950AttentionDenseLaunchInputs(widest);
    ASSERT_TRUE(readWidest.binding.bias.has_value());
    EXPECT_EQ(readWidest.binding.bias->strides[0], LAST_ELEMENT);
}

TEST(TestPackLaunchValues, Gfx950AttentionDenseRefusesAScaleOfAnotherType)
{
    const auto valid = savedGfx950AttentionDense();
    const std::string mustBeFloat
        = "must be " + toString(MetadataType::FLOAT) + ", and the plan holds ";

    SavedLaunchInputs intScale = valid;
    intScale.values["scale"] = int64_t{1};
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs, intScale, "launch value 'scale'");
    expectReadRefusal(
        &readGfx950AttentionDenseLaunchInputs, intScale, mustBeFloat + toString(MetadataType::INT));

    SavedLaunchInputs stringScale = valid;
    stringScale.values["scale"] = std::string("0.1");
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs,
                      stringScale,
                      mustBeFloat + toString(MetadataType::STRING));
}

TEST(TestPackLaunchValues, Gfx950AttentionDenseRefusesAScaleOutsideTheSupportedRange)
{
    expectDenseScaleRangeRestores(&readGfx950AttentionDenseLaunchInputs,
                                  savedGfx950AttentionDense());
}

TEST(TestPackLaunchValues, Gfx950AttentionDenseRefusesAStringValueOfAnotherType)
{
    const auto valid = savedGfx950AttentionDense();
    const std::string mustBeString
        = "must be " + toString(MetadataType::STRING) + ", and the plan holds ";

    SavedLaunchInputs intDataType = valid;
    intDataType.values["data_type"] = int64_t{1};
    expectReadRefusal(
        &readGfx950AttentionDenseLaunchInputs, intDataType, "launch value 'data_type'");
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs,
                      intDataType,
                      mustBeString + toString(MetadataType::INT));

    SavedLaunchInputs floatLayout = valid;
    floatLayout.values["stride_layout"] = 1.0;
    expectReadRefusal(
        &readGfx950AttentionDenseLaunchInputs, floatLayout, "launch value 'stride_layout'");
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs,
                      floatLayout,
                      mustBeString + toString(MetadataType::FLOAT));
}

// ---------------------------------------------------------------------------
// gfx942 dense attention
//
// Two contracts: v1, with gfx950's value set plus stats.uid and the grid values, and v2, the
// contract of a plan with an additive bias: v1's values plus the four bias values. Its reader
// holds the restore to what the gfx942 graph and kernel match bind: besides the scale range
// and the mask and shape rules both dense readers share (below), a block_m gfx942 builds and
// a stats uid that is -1 (none) or non-negative.
// ---------------------------------------------------------------------------

// A shape the gfx942 match serves, with distinct values. seqlen_q 1536 is a multiple of
// every block_m from 32 to 512 as well as of 96.
Gfx942AttentionDenseLaunchInputs gfx942AttentionDenseInputs()
{
    Gfx942AttentionDenseLaunchInputs launch;
    launch.binding.q = 61;
    launch.binding.k = 62;
    launch.binding.v = 63;
    launch.binding.o = 64;
    launch.binding.causal = 1;
    launch.binding.slidingWindow = 160;
    launch.binding.scale = 0.1F;
    launch.problem.batch = 71;
    launch.problem.seqLenQ = 1536;
    launch.problem.seqLenKv = 1600;
    launch.problem.numQueryHeads = 8;
    launch.problem.numKvHeads = 4;
    launch.problem.headSize = 128;
    launch.problem.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
    launch.blockM = 96;
    // Saved only by the strided contract: the kernel's tile (block_n 96 divides block_m 96 and
    // is a tile gfx942 builds, though it does not divide seqlen_kv), and that it reads the
    // strides.
    launch.binding.blockN = 96;
    launch.binding.readsStrides = true;
    return launch;
}

SavedLaunchInputs savedGfx942AttentionDense()
{
    const auto launch = gfx942AttentionDenseInputs();
    return {std::string(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1),
            launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1,
                              gfx942AttentionDenseArch(),
                              launch.binding,
                              launch.problem,
                              launch.blockM)};
}

// The inputs above with a full [B, Hq, Sq, Skv] bias, packed with the key axis innermost.
Gfx942AttentionDenseLaunchInputs gfx942AttentionDenseBiasInputs()
{
    auto launch = gfx942AttentionDenseInputs();
    const auto& problem = launch.problem;
    const int64_t queryStride = problem.seqLenKv;
    const int64_t headStride = problem.seqLenQ * queryStride;
    const int64_t batchStride = problem.numQueryHeads * headStride;
    launch.binding.bias = AttentionDenseBias{66,
                                             {static_cast<int32_t>(batchStride),
                                              static_cast<int32_t>(headStride),
                                              static_cast<int32_t>(queryStride)}};
    return launch;
}

// Saved under v2, the contract of a plan with a bias.
SavedLaunchInputs savedGfx942AttentionDenseBias()
{
    const auto launch = gfx942AttentionDenseBiasInputs();
    return {std::string(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V2),
            launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V2,
                              gfx942AttentionDenseArch(),
                              launch.binding,
                              launch.problem,
                              launch.blockM)};
}

TEST(TestPackLaunchValues, Gfx942AttentionDenseValuesMatchTheV1Contract)
{
    const auto launch = gfx942AttentionDenseInputs();

    const MetadataValues values = launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1,
                                                    gfx942AttentionDenseArch(),
                                                    launch.binding,
                                                    launch.problem,
                                                    launch.blockM);

    const MetadataValues expected{{"q.uid", int64_t{61}},
                                  {"k.uid", int64_t{62}},
                                  {"v.uid", int64_t{63}},
                                  {"o.uid", int64_t{64}},
                                  {"causal", int64_t{1}},
                                  {"sliding_window", int64_t{160}},
                                  {"batch", int64_t{71}},
                                  {"seqlen_q", int64_t{1536}},
                                  {"seqlen_kv", int64_t{1600}},
                                  {"num_query_heads", int64_t{8}},
                                  {"num_kv_heads", int64_t{4}},
                                  {"head_size", int64_t{128}},
                                  {"block_m", int64_t{96}},
                                  {"scale", static_cast<double>(0.1F)},
                                  {"data_type", std::string("HALF")},
                                  {"stride_layout", std::string("bshd")},
                                  {"stats.uid", int64_t{-1}},
                                  {"grid_order", std::string("qb_minor")},
                                  {"persist_decode", std::string()},
                                  {"num_persistent", int64_t{0}}};
    EXPECT_EQ(values, expected);
    EXPECT_EQ(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1,
              "hipkernel.gfx942_attention_dense.dispatch.v1");

    // A plan whose graph binds a stats output saves that output's uid.
    auto withStats = launch;
    withStats.binding.stats = 65;
    const MetadataValues statsValues = launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1,
                                                         gfx942AttentionDenseArch(),
                                                         withStats.binding,
                                                         withStats.problem,
                                                         withStats.blockM);
    EXPECT_EQ(statsValues.at("stats.uid"), MetadataValue{int64_t{65}});
    EXPECT_EQ(statsValues.size(), expected.size());
}

TEST(TestPackLaunchValues, Gfx942AttentionDenseInputsRoundTripThroughTheirValues)
{
    const auto expected = gfx942AttentionDenseInputs();

    const auto read = readGfx942AttentionDenseLaunchInputs(savedGfx942AttentionDense());

    EXPECT_EQ(read.binding.q, expected.binding.q);
    EXPECT_EQ(read.binding.k, expected.binding.k);
    EXPECT_EQ(read.binding.v, expected.binding.v);
    EXPECT_EQ(read.binding.o, expected.binding.o);
    EXPECT_EQ(read.binding.causal, expected.binding.causal);
    EXPECT_EQ(read.binding.slidingWindow, expected.binding.slidingWindow);
    uint32_t readScaleBits = 0;
    uint32_t expectedScaleBits = 0;
    std::memcpy(&readScaleBits, &read.binding.scale, sizeof(readScaleBits));
    std::memcpy(&expectedScaleBits, &expected.binding.scale, sizeof(expectedScaleBits));
    EXPECT_EQ(readScaleBits, expectedScaleBits);
    EXPECT_EQ(read.problem.batch, expected.problem.batch);
    EXPECT_EQ(read.problem.seqLenQ, expected.problem.seqLenQ);
    EXPECT_EQ(read.problem.seqLenKv, expected.problem.seqLenKv);
    EXPECT_EQ(read.problem.numQueryHeads, expected.problem.numQueryHeads);
    EXPECT_EQ(read.problem.numKvHeads, expected.problem.numKvHeads);
    EXPECT_EQ(read.problem.headSize, expected.problem.headSize);
    EXPECT_EQ(read.problem.dataType, expected.problem.dataType);
    EXPECT_EQ(read.blockM, expected.blockM);
    EXPECT_EQ(read.binding.stats, ATTENTION_DENSE_NO_STATS);

    // The stats uid of a plan that writes the LSE reads back as itself.
    auto withStats = expected;
    withStats.binding.stats = 65;
    const SavedLaunchInputs saved{std::string(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1),
                                  launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1,
                                                    gfx942AttentionDenseArch(),
                                                    withStats.binding,
                                                    withStats.problem,
                                                    withStats.blockM)};
    EXPECT_EQ(readGfx942AttentionDenseLaunchInputs(saved).binding.stats, 65);
}

TEST(TestPackLaunchValues, Gfx942AttentionDenseBiasValuesMatchTheV2Contract)
{
    auto launch = gfx942AttentionDenseBiasInputs();
    launch.binding.bias = AttentionDenseBias{66, {61, 62, 63}};

    const MetadataValues values = launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V2,
                                                    gfx942AttentionDenseArch(),
                                                    launch.binding,
                                                    launch.problem,
                                                    launch.blockM);

    // v1's twenty values (stats.uid and the three grid values included) plus the four bias
    // values, and no more.
    MetadataValues expected = launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1,
                                                gfx942AttentionDenseArch(),
                                                gfx942AttentionDenseInputs().binding,
                                                launch.problem,
                                                launch.blockM);
    expected.insert({{"bias.uid", int64_t{66}},
                     {"bias.stride_batch", int64_t{61}},
                     {"bias.stride_head", int64_t{62}},
                     {"bias.stride_query", int64_t{63}}});
    EXPECT_EQ(values, expected);
    EXPECT_EQ(values.size(), 24U);
    EXPECT_EQ(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V2,
              "hipkernel.gfx942_attention_dense.dispatch.v2");
}

TEST(TestPackLaunchValues, Gfx942AttentionDenseBiasInputsRoundTripThroughTheirValues)
{
    const auto expected = gfx942AttentionDenseBiasInputs();

    const auto read = readGfx942AttentionDenseLaunchInputs(savedGfx942AttentionDenseBias());

    EXPECT_EQ(read.binding.q, expected.binding.q);
    EXPECT_EQ(read.binding.o, expected.binding.o);
    EXPECT_EQ(read.problem.batch, expected.problem.batch);
    EXPECT_EQ(read.blockM, expected.blockM);
    ASSERT_TRUE(read.binding.bias.has_value());
    EXPECT_EQ(read.binding.bias->uid, expected.binding.bias->uid);
    EXPECT_EQ(read.binding.bias->strides, expected.binding.bias->strides);
    EXPECT_FALSE(
        readGfx942AttentionDenseLaunchInputs(savedGfx942AttentionDense()).binding.bias.has_value());
}

TEST(TestPackLaunchValues, Gfx942AttentionDenseRefusesMalformedBiasValues)
{
    const auto valid = savedGfx942AttentionDenseBias();
    expectCommonReadRefusals(&readGfx942AttentionDenseLaunchInputs,
                             valid,
                             "hipkernel.gfx942_attention_dense.dispatch",
                             "bias.stride_head");

    // v1 carries no bias, and v2 needs every bias value. The values are a std::map, so the
    // first name v1 lacks, and the one refused, is 'bias.stride_batch'.
    SavedLaunchInputs biasUnderPlain = valid;
    biasUnderPlain.dispatchSymbol = GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1;
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                      biasUnderPlain,
                      "launch value 'bias.stride_batch' is not part of the contract");

    SavedLaunchInputs noBiasUid = valid;
    noBiasUid.values.erase("bias.uid");
    expectReadRefusal(
        &readGfx942AttentionDenseLaunchInputs, noBiasUid, "needs launch value 'bias.uid'");

    // The kernel takes each stride as an int32_t.
    for(const int64_t stride : {int64_t{-1}, int64_t{2147483648}})
    {
        SCOPED_TRACE(stride);
        SavedLaunchInputs outside = valid;
        outside.values["bias.stride_query"] = stride;
        expectReadRefusal(
            &readGfx942AttentionDenseLaunchInputs, outside, "launch value 'bias.stride_query'");
    }

    // Each stride fits an int32_t, but the batch axis then reaches past element 2^31.
    SavedLaunchInputs farReach = valid;
    farReach.values["bias.stride_batch"] = int64_t{2147483647};
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs, farReach, "reach element 2^31");

    // A plain plan relabelled v2 holds none of the bias values v2 needs.
    SavedLaunchInputs plainUnderV2 = savedGfx942AttentionDense();
    plainUnderV2.dispatchSymbol = GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V2;
    expectReadRefusal(
        &readGfx942AttentionDenseLaunchInputs, plainUnderV2, "needs launch value 'bias.uid'");
}

// The kernel indexes the bias in 32-bit elements, so element 2^31 - 1 is the last one a
// plan may reach, as additiveBiasFor() decides for a graph. With a batch of 2 and the head
// and query axes broadcast, the reach is stride_batch + (seqlen_kv - 1).
TEST(TestPackLaunchValues, Gfx942AttentionDenseReadsABiasReachingTheLastInt32Element)
{
    constexpr int64_t LAST_ELEMENT = 2147483647; // 2^31 - 1

    SavedLaunchInputs edge = savedGfx942AttentionDenseBias();
    const int64_t keyReach = std::get<int64_t>(edge.values.at("seqlen_kv")) - 1;
    edge.values["batch"] = int64_t{2};
    edge.values["bias.stride_head"] = int64_t{0};
    edge.values["bias.stride_query"] = int64_t{0};
    edge.values["bias.stride_batch"] = LAST_ELEMENT - keyReach;

    const auto read = readGfx942AttentionDenseLaunchInputs(edge);
    ASSERT_TRUE(read.binding.bias.has_value());
    EXPECT_EQ(read.binding.bias->strides[0], LAST_ELEMENT - keyReach);

    SavedLaunchInputs past = edge;
    past.values["bias.stride_batch"] = LAST_ELEMENT - keyReach + 1;
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs, past, "reach element 2^31");

    // With a single key, the batch stride is the whole reach, so the largest stride the
    // kernel takes is read too. No window: one key would leave a windowed plan's last query
    // rows without any, which the reader refuses for its own reason.
    SavedLaunchInputs widest = edge;
    widest.values["seqlen_kv"] = int64_t{1};
    widest.values["sliding_window"] = int64_t{0};
    widest.values["bias.stride_batch"] = LAST_ELEMENT;
    const auto readWidest = readGfx942AttentionDenseLaunchInputs(widest);
    ASSERT_TRUE(readWidest.binding.bias.has_value());
    EXPECT_EQ(readWidest.binding.bias->strides[0], LAST_ELEMENT);
}

// The launch grid round-trips: a persistent plan reads back its decode and workgroup count, a grid
// plan its block order. Off the persistent grid persist_decode is empty and num_persistent 0.
TEST(TestPackLaunchValues, Gfx942AttentionDenseGridRoundTripsThroughItsValues)
{
    using attention_dense::AttentionDenseGrid;
    using attention_dense::AttentionDenseGridOrder;
    using attention_dense::AttentionDensePersistDecode;
    const auto launch = gfx942AttentionDenseInputs();
    std::vector<AttentionDenseGrid> grids;
    for(const auto order : {AttentionDenseGridOrder::QB_MINOR,
                            AttentionDenseGridOrder::BT_HKV_MINOR,
                            AttentionDenseGridOrder::HQ_MINOR_SWZ})
    {
        AttentionDenseGrid grid;
        grid.order = order;
        grids.push_back(grid);
    }
    for(const auto decode : {AttentionDensePersistDecode::QB_MAJOR,
                             AttentionDensePersistDecode::HKV_MAJOR,
                             AttentionDensePersistDecode::BT_HKV_MINOR,
                             AttentionDensePersistDecode::HQ_MINOR_SWZ,
                             AttentionDensePersistDecode::XCD_LOCAL})
    {
        AttentionDenseGrid grid;
        grid.order = AttentionDenseGridOrder::PERSISTENT;
        grid.decode = decode;
        grid.numPersistent = 304;
        grids.push_back(grid);
    }
    for(const auto& grid : grids)
    {
        const auto values = launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1,
                                              gfx942AttentionDenseArch(),
                                              launch.binding,
                                              launch.problem,
                                              launch.blockM,
                                              grid);
        EXPECT_EQ(values.at("grid_order"),
                  MetadataValue{std::string(attention_dense::gridOrderName(grid.order))});
        EXPECT_EQ(values.at("persist_decode"),
                  MetadataValue{grid.persistent()
                                    ? std::string(attention_dense::persistDecodeName(grid.decode))
                                    : std::string()});
        EXPECT_EQ(values.at("num_persistent"),
                  MetadataValue{grid.persistent() ? int64_t{304} : int64_t{0}});
        const auto read = readGfx942AttentionDenseLaunchInputs(
            {std::string(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1), values});
        EXPECT_EQ(read.grid.order, grid.order);
        EXPECT_EQ(read.grid.persistent(), grid.persistent());
        if(grid.persistent())
        {
            EXPECT_EQ(read.grid.decode, grid.decode);
            EXPECT_EQ(read.grid.numPersistent, 304);
        }
    }
}

// A saved grid the kernel match never admits is refused: an unknown order, a persistent
// decode without runtime kernargs, a persistent grid without workgroups, persistent values off
// the persistent grid, hq_minor_swz at Hq % 8 != 0, xcd_local at Hq or num_persistent % 8 != 0,
// and a decode past its 2^30 bound.
TEST(TestPackLaunchValues, Gfx942AttentionDenseRefusesAGridTheKernelMatchNeverAdmits)
{
    const auto valid = savedGfx942AttentionDense();
    const auto with = [&valid](std::initializer_list<std::pair<const char*, MetadataValue>> moved) {
        auto saved = valid;
        for(const auto& [name, value] : moved)
        {
            saved.values[name] = value;
        }
        return saved;
    };
    const MetadataValue persistent{std::string("persistent")};
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                      with({{"grid_order", std::string("auto")}}),
                      "launch value 'grid_order'");
    for(const char* decode : {"auto", "gqa_pair", "gqa_pair_2phase", ""})
    {
        expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                          with({{"grid_order", persistent},
                                {"persist_decode", std::string(decode)},
                                {"num_persistent", int64_t{304}}}),
                          "launch value 'persist_decode'");
    }
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                      with({{"grid_order", persistent},
                            {"persist_decode", std::string("qb_major")},
                            {"num_persistent", int64_t{0}}}),
                      "launch value 'num_persistent'");
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                      with({{"persist_decode", std::string("qb_major")}}),
                      "launch value 'persist_decode'");
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                      with({{"num_persistent", int64_t{304}}}),
                      "launch value 'num_persistent'");
    expectReadRefusal(
        &readGfx942AttentionDenseLaunchInputs,
        with({{"grid_order", std::string("hq_minor_swz")}, {"num_query_heads", int64_t{12}}}),
        "needs num_query_heads (12) divisible by chiplet_num_xcds");
    for(const auto& [heads, ctas] :
        {std::pair{int64_t{12}, int64_t{304}}, std::pair{int64_t{8}, int64_t{300}}})
    {
        expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                          with({{"grid_order", persistent},
                                {"persist_decode", std::string("xcd_local")},
                                {"num_persistent", ctas},
                                {"num_query_heads", heads}}),
                          "xcd_local needs num_query_heads and num_persistent divisible by "
                          "chiplet_num_xcds 8, got num_query_heads "
                              + std::to_string(heads) + ", num_persistent " + std::to_string(ctas));
    }
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                      with({{"grid_order", persistent},
                            {"persist_decode", std::string("bt_hkv_minor")},
                            {"num_persistent", int64_t{304}},
                            {"batch", int64_t{1}},
                            {"seqlen_q", int64_t{256}},
                            {"seqlen_kv", int64_t{256}},
                            {"num_query_heads", int64_t{32768}},
                            {"num_kv_heads", int64_t{1}},
                            {"block_m", int64_t{256}},
                            {"sliding_window", int64_t{0}}}),
                      "must be below 2^30");
}

// stats.uid is -1 for a plan without a stats output, or the output's uid. graph_match binds
// no negative uid, so anything below -1 is not a saved plan. Whether the restored kernel
// writes the LSE is checked against it by the restore's signature comparison
// (TestIngestorPlanRestoreChecks), which this reader does not see.
TEST(TestPackLaunchValues, Gfx942AttentionDenseReadsAStatsUidOfNoneOrAUid)
{
    const auto valid = savedGfx942AttentionDense();

    for(const int64_t uid : {int64_t{-1}, int64_t{0}, int64_t{65}, int64_t{1} << 40})
    {
        SCOPED_TRACE(uid);
        SavedLaunchInputs saved = valid;
        saved.values["stats.uid"] = uid;
        EXPECT_EQ(readGfx942AttentionDenseLaunchInputs(saved).binding.stats, uid);
    }

    for(const int64_t uid : {int64_t{-2}, std::numeric_limits<int64_t>::min()})
    {
        SCOPED_TRACE(uid);
        SavedLaunchInputs belowNone = valid;
        belowNone.values["stats.uid"] = uid;
        expectReadRefusal(
            &readGfx942AttentionDenseLaunchInputs, belowNone, "launch value 'stats.uid'");
        expectReadRefusal(&readGfx942AttentionDenseLaunchInputs, belowNone, "must be int in [-1, ");
    }

    expectCommonReadRefusals(&readGfx942AttentionDenseLaunchInputs,
                             valid,
                             "hipkernel.gfx942_attention_dense.dispatch",
                             "stats.uid");
}

// gfx950 has no LSE kernel: neither of its contracts saves or reads a stats uid.
TEST(TestPackLaunchValues, Gfx950AttentionDenseSavesAndReadsNoStatsUid)
{
    const auto launch = gfx950AttentionDenseInputs();
    EXPECT_EQ(launchValuesUnder(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V2,
                                gfx950AttentionDenseArch(),
                                launch.binding,
                                launch.problem,
                                launch.blockM)
                  .count("stats.uid"),
              0U);

    for(const char* contract : {"hipkernel.gfx950_attention_dense.dispatch.v1",
                                "hipkernel.gfx950_attention_dense.dispatch.v2"})
    {
        SCOPED_TRACE(contract);
        SavedLaunchInputs withStats = savedGfx950AttentionDense();
        withStats.dispatchSymbol = contract;
        withStats.values["stats.uid"] = int64_t{-1};
        expectReadRefusal(&readGfx950AttentionDenseLaunchInputs,
                          withStats,
                          "launch value 'stats.uid' is not part of the contract");
    }
}

// gfx942 has four contracts: v1 and v2 (with a bias), which predate the strides, the strided
// v3 and the strided bias v4. gfx950's version names, a version gfx942 never defined, and
// its values under them, are none of them; each is refused against the current, strided one.
TEST(TestPackLaunchValues, Gfx942AttentionDenseReadsOnlyItsOwnContracts)
{
    for(const char* other : {"hipkernel.gfx942_attention_dense.dispatch.v5",
                             "hipkernel.gfx950_attention_dense.dispatch.v1",
                             "hipkernel.gfx950_attention_dense.dispatch.v2",
                             "hipkernel.gfx950_attention_dense.dispatch.v3",
                             "hipkernel.gfx950_attention_dense.dispatch.v4",
                             "hipkernel.gfx950_attention_dense.dispatch.v5"})
    {
        SCOPED_TRACE(other);
        auto saved = savedGfx942AttentionDense();
        saved.dispatchSymbol = other;
        expectReadRefusal(
            &readGfx942AttentionDenseLaunchInputs, saved, "names no launch-value contract");
        expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                          saved,
                          "the handler reads the contract "
                          "'hipkernel.gfx942_attention_dense.dispatch.v3'");
    }
}

TEST(TestPackLaunchValues, Gfx942AttentionDenseRefusesMalformedValues)
{
    const auto valid = savedGfx942AttentionDense();
    expectCommonReadRefusals(&readGfx942AttentionDenseLaunchInputs,
                             valid,
                             "hipkernel.gfx942_attention_dense.dispatch",
                             "batch");

    SavedLaunchInputs wideBatch = valid;
    wideBatch.values["batch"] = int64_t{2147483648};
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs, wideBatch, "launch value 'batch'");

    // 0.1 as a double is not a float value, so no float scale was saved as it.
    SavedLaunchInputs doubleScale = valid;
    doubleScale.values["scale"] = 0.1;
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs, doubleScale, "launch value 'scale'");

    SavedLaunchInputs floatType = valid;
    floatType.values["data_type"] = std::string("FLOAT");
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs, floatType, "launch value 'data_type'");

    SavedLaunchInputs otherLayout = valid;
    otherLayout.values["stride_layout"] = std::string("bhsd");
    expectReadRefusal(
        &readGfx942AttentionDenseLaunchInputs, otherLayout, "launch value 'stride_layout'");
}

// gfx942 serves the shared dense scale range, so a saved scale outside it is refused alike.
TEST(TestPackLaunchValues, Gfx942AttentionDenseRefusesAScaleOutsideTheSupportedRange)
{
    expectDenseScaleRangeRestores(&readGfx942AttentionDenseLaunchInputs,
                                  savedGfx942AttentionDense());
}

// block_m is a positive multiple of 32 within a 1024-thread workgroup. block_n is not saved, so
// the rest of the tile rule is not re-run.
TEST(TestPackLaunchValues, Gfx942AttentionDenseRefusesABlockMGfx942DoesNotBuild)
{
    const auto valid = savedGfx942AttentionDense();

    for(const int64_t blockM : {int64_t{48}, int64_t{0}, int64_t{-64}, int64_t{544}, int64_t{1024}})
    {
        SCOPED_TRACE(blockM);
        SavedLaunchInputs unbuilt = valid;
        unbuilt.values["block_m"] = blockM;
        expectReadRefusal(&readGfx942AttentionDenseLaunchInputs, unbuilt, "launch value 'block_m'");
        expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                          unbuilt,
                          "is not a tile the kernel is built with");
    }

    for(const int64_t blockM : {int64_t{32}, int64_t{64}, int64_t{128}, int64_t{256}, int64_t{512}})
    {
        SCOPED_TRACE(blockM);
        SavedLaunchInputs built = valid;
        built.values["block_m"] = blockM;
        EXPECT_EQ(readGfx942AttentionDenseLaunchInputs(built).blockM, blockM);
    }
}

// ---------------------------------------------------------------------------
// Both dense readers: the mask and shape rules
//
// Both arches' graph and kernel match apply one set of mask and shape rules, so each reader
// refuses the same saved values. Both plans hold a causal window, seqlen_q 1536 against
// seqlen_kv 1600, and 8 query heads over 4 kv heads of 128 two-byte elements; only block_m
// differs.
// ---------------------------------------------------------------------------

/// The values a save stores for @p launch on @p arch: under the dropout contract of its form,
/// or the current contract without dropout.
MetadataValues denseValues(const attention_dense::AttentionDenseArch& arch,
                           const AttentionDenseLaunchInputs& launch)
{
    using attention_dropout::DropoutForm;
    const auto form = launch.binding.dropout.form;
    const auto* contract = &arch.currentContract;
    if(form == DropoutForm::PHILOX)
    {
        contract = &arch.dropoutContract;
    }
    else if(form == DropoutForm::MASK)
    {
        contract = &arch.dropoutMaskContract;
    }
    return launchValuesUnder(contract->symbol,
                             arch,
                             launch.binding,
                             launch.problem,
                             launch.blockM,
                             launch.grid,
                             launch.dropout);
}

MetadataValues gfx942DenseValues(const AttentionDenseLaunchInputs& launch)
{
    return denseValues(gfx942AttentionDenseArch(), launch);
}

MetadataValues gfx950DenseValues(const AttentionDenseLaunchInputs& launch)
{
    return denseValues(gfx950AttentionDenseArch(), launch);
}

// The strided plans the dropout cases start from, since the dropout contracts take the strides.
SavedLaunchInputs savedGfx942AttentionDenseStrided();
SavedLaunchInputs savedGfx950AttentionDenseStrided();

struct AttentionDenseReader
{
    std::string_view label;
    AttentionDenseLaunchInputs (*read)(const SavedLaunchInputs&);
    SavedLaunchInputs (*saved)();
    /// The arch's values for a launch, its dropout values included.
    MetadataValues (*values)(const AttentionDenseLaunchInputs&);
    std::string_view dropoutSymbol;
    std::string_view dropoutMaskSymbol;
    /// A plan under the current (strided) contract, the base of the dropout cases.
    SavedLaunchInputs (*stridedSaved)();
};

const AttentionDenseReader GFX942_ATTENTION_DENSE_READER{
    "Gfx942",
    &readGfx942AttentionDenseLaunchInputs,
    &savedGfx942AttentionDense,
    &gfx942DenseValues,
    "hipkernel.gfx942_attention_dense.dispatch.dropout.v1",
    "hipkernel.gfx942_attention_dense.dispatch.dropout_mask.v1",
    &savedGfx942AttentionDenseStrided};
const AttentionDenseReader GFX950_ATTENTION_DENSE_READER{
    "Gfx950",
    &readGfx950AttentionDenseLaunchInputs,
    &savedGfx950AttentionDense,
    &gfx950DenseValues,
    "hipkernel.gfx950_attention_dense.dispatch.dropout.v1",
    "hipkernel.gfx950_attention_dense.dispatch.dropout_mask.v1",
    &savedGfx950AttentionDenseStrided};

class TestAttentionDenseSavedValues : public ::testing::TestWithParam<const AttentionDenseReader*>
{
};

// causal and sliding_window are baked into the code object, so the launch never reads them;
// a plan holding a causal flag or window outside attention_dense::readLaunchInputs' mask
// rules (gfx950's window exception included) is refused rather than launched.
TEST_P(TestAttentionDenseSavedValues, RefusesAMaskOutsideTheMaskRules)
{
    const auto read = GetParam()->read;
    const auto valid = GetParam()->saved();

    for(const int64_t causal : {int64_t{2}, int64_t{-1}})
    {
        SCOPED_TRACE(causal);
        SavedLaunchInputs badCausal = valid;
        badCausal.values["causal"] = causal;
        expectReadRefusal(read, badCausal, "launch value 'causal'");
    }

    SavedLaunchInputs negativeWindow = valid;
    negativeWindow.values["sliding_window"] = int64_t{-1};
    expectReadRefusal(read, negativeWindow, "launch value 'sliding_window'");

    SavedLaunchInputs windowWithoutCausal = valid;
    windowWithoutCausal.values["causal"] = int64_t{0};
    expectReadRefusal(read, windowWithoutCausal, "launch value 'sliding_window'");

    // A 512-key window over seqlen_q 1536 and seqlen_kv 1024: row 1535 sees (1023, 1535], no
    // key. gfx950 serves no window, so its reader refuses the plan. gfx942 restores it when
    // the plan binds no stats output and refuses it with one.
    SavedLaunchInputs keylessRows = valid;
    keylessRows.values["seqlen_q"] = int64_t{1536};
    keylessRows.values["seqlen_kv"] = int64_t{1024};
    keylessRows.values["sliding_window"] = int64_t{512};
    if(GetParam()->label == "Gfx942")
    {
        EXPECT_EQ(read(keylessRows).binding.slidingWindow, 512);

        SavedLaunchInputs keylessRowsWithStats = keylessRows;
        keylessRowsWithStats.values["stats.uid"] = int64_t{7};
        expectReadRefusal(read, keylessRowsWithStats, "launch value 'sliding_window'");
        expectReadRefusal(read, keylessRowsWithStats, "not yet supported with a stats output");

        // One key wider, the plan with stats restores.
        keylessRowsWithStats.values["sliding_window"] = int64_t{513};
        EXPECT_EQ(read(keylessRowsWithStats).binding.slidingWindow, 513);
    }
    else
    {
        expectReadRefusal(read, keylessRows, "launch value 'sliding_window'");
        expectReadRefusal(read, keylessRows, "this arch serves no sliding window");
    }

    // One key wider and the last row sees the last key.
    SavedLaunchInputs lastRowReaches = keylessRows;
    lastRowReaches.values["sliding_window"] = int64_t{513};
    EXPECT_EQ(read(lastRowReaches).binding.slidingWindow, 513);

    // No window, causal or not, always restores.
    for(const int64_t causal : {int64_t{0}, int64_t{1}})
    {
        SCOPED_TRACE(causal);
        SavedLaunchInputs noWindow = keylessRows;
        noWindow.values["causal"] = causal;
        noWindow.values["sliding_window"] = int64_t{0};
        EXPECT_EQ(read(noWindow).binding.causal, causal);
    }
}

// Each of the next five refuses a shape the graph and kernel match never bind. All but
// head_size would launch out of bounds; the launch does not read head_size, but the size
// limits are computed from it.

// The kernel's kv head is the query head over num_query_heads / num_kv_heads: a group of 0
// for 2 over 4, and a kv head past the last for 6 over 4.
TEST_P(TestAttentionDenseSavedValues, RefusesQueryHeadsNotAMultipleOfKvHeads)
{
    const auto read = GetParam()->read;
    const auto valid = GetParam()->saved();

    for(const int64_t numQueryHeads : {int64_t{2}, int64_t{6}})
    {
        SCOPED_TRACE(numQueryHeads);
        SavedLaunchInputs ungrouped = valid;
        ungrouped.values["num_query_heads"] = numQueryHeads;
        expectReadRefusal(read, ungrouped, "launch value 'num_query_heads'");
        expectReadRefusal(read, ungrouped, "must be a multiple of 'num_kv_heads' 4");
    }
}

TEST_P(TestAttentionDenseSavedValues, RefusesAHeadSizeTheKernelIsNotBuiltFor)
{
    const auto read = GetParam()->read;
    const auto valid = GetParam()->saved();

    for(const int64_t headSize : {int64_t{32}, int64_t{96}, int64_t{256}})
    {
        SCOPED_TRACE(headSize);
        SavedLaunchInputs unbuilt = valid;
        unbuilt.values["head_size"] = headSize;
        expectReadRefusal(read, unbuilt, "launch value 'head_size'");
        expectReadRefusal(read, unbuilt, "must be 64 or 128");
    }

    SavedLaunchInputs built = valid;
    built.values["head_size"] = int64_t{64};
    EXPECT_EQ(read(built).problem.headSize, 64);
}

// One batch of 4 kv heads of 128 two-byte elements is 1024 bytes per key, so 2^21 keys is
// 2^31 bytes.
TEST_P(TestAttentionDenseSavedValues, RefusesKvOf2To31BytesOrMore)
{
    const auto read = GetParam()->read;
    auto valid = GetParam()->saved();
    valid.values["batch"] = int64_t{1};

    SavedLaunchInputs tooLong = valid;
    tooLong.values["seqlen_kv"] = int64_t{2097152};
    expectReadRefusal(
        read, tooLong, "launch values 'batch', 'seqlen_kv', 'num_kv_heads' and 'head_size'");
    expectReadRefusal(read, tooLong, "2^31 bytes or more");

    SavedLaunchInputs fits = valid;
    fits.values["seqlen_kv"] = int64_t{2097151};
    EXPECT_EQ(read(fits).problem.seqLenKv, 2097151);
}

// One batch of 8 query heads of 128 elements is 1024 elements per query row, so 2^31
// elements is 2^21 rows. The first multiple of block_m at or past that is refused, and the
// one before it restores: 2097216 and 2097120 at gfx942's 96, 2097152 and 2096896 at
// gfx950's 256.
TEST_P(TestAttentionDenseSavedValues, RefusesQoOf2To31ElementsOrMore)
{
    constexpr int64_t ROWS_AT_LIMIT = 2097152; // 2^21
    const auto read = GetParam()->read;
    auto valid = GetParam()->saved();
    valid.values["batch"] = int64_t{1};
    valid.values["sliding_window"] = int64_t{0};
    const int64_t blockM = read(valid).blockM;
    const int64_t firstPast = (ROWS_AT_LIMIT + blockM - 1) / blockM * blockM;

    SavedLaunchInputs tooLong = valid;
    tooLong.values["seqlen_q"] = firstPast;
    expectReadRefusal(
        read, tooLong, "launch values 'batch', 'seqlen_q', 'num_query_heads' and 'head_size'");
    expectReadRefusal(read, tooLong, "2^31 elements or more");

    SavedLaunchInputs fits = valid;
    fits.values["seqlen_q"] = firstPast - blockM;
    EXPECT_EQ(read(fits).problem.seqLenQ, firstPast - blockM);
}

// The grid is ceil(seqlen_q / block_m), and the last query tile is read and written whole.
TEST_P(TestAttentionDenseSavedValues, RefusesASeqLenQNotAMultipleOfBlockM)
{
    const auto read = GetParam()->read;
    const auto valid = GetParam()->saved();
    const int64_t blockM = read(valid).blockM;

    for(const int64_t seqLenQ : {int64_t{32}, int64_t{300}, int64_t{1568}})
    {
        SCOPED_TRACE(seqLenQ);
        SavedLaunchInputs ragged = valid;
        ragged.values["seqlen_q"] = seqLenQ;
        expectReadRefusal(read, ragged, "launch value 'seqlen_q'");
        expectReadRefusal(
            read, ragged, "must be a multiple of 'block_m' " + std::to_string(blockM));
    }

    SavedLaunchInputs oneTile = valid;
    oneTile.values["seqlen_q"] = blockM;
    EXPECT_EQ(read(oneTile).problem.seqLenQ, blockM);
}

// ---------------------------------------------------------------------------
// Both dense readers: the dropout contracts
// ---------------------------------------------------------------------------

using attention_dropout::DropoutForm;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_plugin_sdk::ScalarOperand;
using hipdnn_plugin_sdk::ScalarValue;

/// The reader's plain plan with Philox dropout: a device INT64 seed and an INT32 offset
/// baked by value.
AttentionDenseLaunchInputs philoxLaunch(const AttentionDenseReader& reader)
{
    auto launch = reader.read(reader.stridedSaved());
    launch.binding.dropout.form = DropoutForm::PHILOX;
    launch.binding.dropout.probability = 0.25F;
    launch.binding.dropout.seed = 81;
    launch.binding.dropout.offset = 82;
    launch.dropout.seed = {ScalarOperand{81, DataType::INT64, false, 0.0}, true};
    launch.dropout.offset
        = {ScalarOperand{82, DataType::INT32, false, ScalarValue{int32_t{-7}}}, false};
    return launch;
}

/// The reader's plain plan with an explicit mask broadcast over batch, and a scale the
/// variant pack supplies at execute.
AttentionDenseLaunchInputs maskLaunch(const AttentionDenseReader& reader)
{
    auto launch = reader.read(reader.stridedSaved());
    launch.binding.dropout.form = DropoutForm::MASK;
    launch.binding.dropout.mask = 83;
    launch.binding.dropout.scale = 84;
    launch.dropout.maskStrides = {0, int64_t{1536} * 1600, 1600};
    launch.dropout.scale = {ScalarOperand{84, DataType::FLOAT, true, 0.0}, false};
    return launch;
}

SavedLaunchInputs savedWith(const AttentionDenseReader& reader,
                            std::string_view symbol,
                            const AttentionDenseLaunchInputs& launch)
{
    return {std::string(symbol), reader.values(launch)};
}

TEST_P(TestAttentionDenseSavedValues, PlainPlansReadNoDropout)
{
    EXPECT_EQ(GetParam()->read(GetParam()->saved()).binding.dropout.form, DropoutForm::NONE);
}

TEST_P(TestAttentionDenseSavedValues, PhiloxDropoutRoundTripsUnderItsContract)
{
    const auto& reader = *GetParam();
    const auto launch = philoxLaunch(reader);
    const auto saved = savedWith(reader, reader.dropoutSymbol, launch);

    const MetadataValues plain = reader.values(reader.read(reader.stridedSaved()));
    EXPECT_EQ(saved.values.size(), plain.size() + 10);
    EXPECT_EQ(saved.values.at("dropout.form"), MetadataValue{int64_t{1}});
    EXPECT_EQ(saved.values.at("dropout.probability"), MetadataValue{0.25});
    EXPECT_EQ(saved.values.at("dropout.seed.uid"), MetadataValue{int64_t{81}});
    EXPECT_EQ(saved.values.at("dropout.seed.source"), MetadataValue{std::string("device")});
    EXPECT_EQ(saved.values.at("dropout.seed.data_type"), MetadataValue{std::string("INT64")});
    EXPECT_EQ(saved.values.at("dropout.seed.value"), MetadataValue{int64_t{0}});
    EXPECT_EQ(saved.values.at("dropout.offset.uid"), MetadataValue{int64_t{82}});
    EXPECT_EQ(saved.values.at("dropout.offset.source"), MetadataValue{std::string("value")});
    EXPECT_EQ(saved.values.at("dropout.offset.data_type"), MetadataValue{std::string("INT32")});
    EXPECT_EQ(saved.values.at("dropout.offset.value"), MetadataValue{int64_t{-7}});

    const auto read = reader.read(saved);
    EXPECT_EQ(read.binding.dropout.form, DropoutForm::PHILOX);
    EXPECT_EQ(read.binding.dropout.probability, 0.25F);
    EXPECT_EQ(read.binding.dropout.seed, 81);
    EXPECT_EQ(read.binding.dropout.offset, 82);
    EXPECT_TRUE(read.dropout.seed.onDevice);
    EXPECT_EQ(read.dropout.seed.operand.uid, 81);
    EXPECT_EQ(read.dropout.seed.operand.dataType, DataType::INT64);
    EXPECT_FALSE(read.dropout.offset.onDevice);
    EXPECT_FALSE(read.dropout.offset.operand.isRuntimeUserSupplied);
    const auto* offset = std::get_if<int32_t>(&read.dropout.offset.operand.bakedDefault);
    ASSERT_NE(offset, nullptr);
    EXPECT_EQ(*offset, -7);
    EXPECT_EQ(reader.values(read), saved.values);
}

TEST_P(TestAttentionDenseSavedValues, MaskDropoutRoundTripsUnderItsContract)
{
    const auto& reader = *GetParam();
    const auto saved = savedWith(reader, reader.dropoutMaskSymbol, maskLaunch(reader));

    EXPECT_EQ(saved.values.at("dropout.form"), MetadataValue{int64_t{2}});
    EXPECT_EQ(saved.values.at("dropout.mask.uid"), MetadataValue{int64_t{83}});
    EXPECT_EQ(saved.values.at("dropout.mask.stride_b"), MetadataValue{int64_t{0}});
    EXPECT_EQ(saved.values.at("dropout.mask.stride_h"), MetadataValue{int64_t{1536} * 1600});
    EXPECT_EQ(saved.values.at("dropout.mask.stride_q"), MetadataValue{int64_t{1600}});
    EXPECT_EQ(saved.values.at("dropout.scale.uid"), MetadataValue{int64_t{84}});
    EXPECT_EQ(saved.values.at("dropout.scale.source"), MetadataValue{std::string("runtime_value")});
    EXPECT_EQ(saved.values.at("dropout.scale.value"), MetadataValue{0.0});

    const auto read = reader.read(saved);
    EXPECT_EQ(read.binding.dropout.form, DropoutForm::MASK);
    EXPECT_EQ(read.binding.dropout.mask, 83);
    EXPECT_EQ(read.binding.dropout.scale, 84);
    EXPECT_EQ(read.dropout.maskStrides, (std::array<int64_t, 3>{0, int64_t{1536} * 1600, 1600}));
    EXPECT_FALSE(read.dropout.scale.onDevice);
    EXPECT_TRUE(read.dropout.scale.operand.isRuntimeUserSupplied);
    EXPECT_EQ(read.dropout.scale.operand.uid, 84);
    EXPECT_EQ(reader.values(read), saved.values);
}

// Dropout values belong to the dropout contracts alone: a plain contract refuses them as
// extra, and a dropout contract refuses a plan missing any one of them.
TEST_P(TestAttentionDenseSavedValues, RefusesDropoutValuesUnderTheWrongContract)
{
    const auto& reader = *GetParam();
    for(const auto& [symbol, launch] : {std::pair{reader.dropoutSymbol, philoxLaunch(reader)},
                                        std::pair{reader.dropoutMaskSymbol, maskLaunch(reader)}})
    {
        SCOPED_TRACE(std::string(symbol));
        const auto valid = savedWith(reader, symbol, launch);
        static_cast<void>(reader.read(valid));

        auto plain = valid;
        plain.dispatchSymbol = reader.stridedSaved().dispatchSymbol;
        expectReadRefusal(reader.read, plain, "is not part of the contract");

        for(const auto& [name, value] : valid.values)
        {
            if(name.rfind("dropout.", 0) != 0)
            {
                continue;
            }
            SCOPED_TRACE(name);
            auto missing = valid;
            missing.values.erase(name);
            expectReadRefusal(reader.read, missing, "needs launch value '" + name + "'");
        }
    }

    auto plainUnderDropout = reader.stridedSaved();
    plainUnderDropout.dispatchSymbol = std::string(reader.dropoutSymbol);
    expectReadRefusal(reader.read, plainUnderDropout, "needs launch value 'dropout.form'");
}

TEST_P(TestAttentionDenseSavedValues, RefusesDropoutValuesTheMatchNeverBinds)
{
    const auto& reader = *GetParam();
    const auto philox = savedWith(reader, reader.dropoutSymbol, philoxLaunch(reader));
    const auto mask = savedWith(reader, reader.dropoutMaskSymbol, maskLaunch(reader));
    const std::vector<std::tuple<const SavedLaunchInputs*, const char*, MetadataValue>> cases{
        {&philox, "dropout.form", int64_t{2}},
        {&philox, "dropout.probability", 0.0},
        {&philox, "dropout.probability", 1.0},
        {&philox, "dropout.probability", 0.1},
        {&philox, "dropout.seed.data_type", std::string("INT32")},
        {&philox, "dropout.seed.data_type", std::string("FLOAT")},
        {&philox, "dropout.seed.value", int64_t{1}},
        {&philox, "dropout.seed.source", std::string("host")},
        {&philox, "dropout.offset.value", int64_t{1} << 40},
        {&mask, "dropout.form", int64_t{1}},
        {&mask, "dropout.mask.stride_q", int64_t{-1}},
        {&mask, "dropout.scale.value", 0.5},
        {&mask, "dropout.scale.source", std::string("host")},
    };
    for(const auto& [valid, name, value] : cases)
    {
        SCOPED_TRACE(std::string(name));
        auto broken = *valid;
        broken.values[name] = value;
        expectReadRefusal(reader.read, broken, "launch value '" + std::string(name) + "'");
    }

    // The scale baked by value must be a finite float.
    auto baked = mask;
    baked.values["dropout.scale.source"] = std::string("value");
    baked.values["dropout.scale.value"] = 1.25;
    const auto restored = reader.read(baked);
    const auto* bakedScale = std::get_if<float>(&restored.dropout.scale.operand.bakedDefault);
    ASSERT_NE(bakedScale, nullptr);
    EXPECT_EQ(*bakedScale, 1.25F);
    baked.values["dropout.scale.value"] = 0.1;
    expectReadRefusal(reader.read, baked, "launch value 'dropout.scale.value'");
}

// A restored mask's strides must keep its byte reach below 2^63, as a graph's mask must.
TEST_P(TestAttentionDenseSavedValues, RefusesMaskStridesThatOverflowTheMaskReach)
{
    const auto& reader = *GetParam();
    const auto mask = savedWith(reader, reader.dropoutMaskSymbol, maskLaunch(reader));
    for(const char* name :
        {"dropout.mask.stride_b", "dropout.mask.stride_h", "dropout.mask.stride_q"})
    {
        SCOPED_TRACE(std::string(name));
        auto broken = mask;
        broken.values[name] = int64_t{1} << 62;
        expectReadRefusal(reader.read, broken, "mask's reach");
    }
}

INSTANTIATE_TEST_SUITE_P(,
                         TestAttentionDenseSavedValues,
                         ::testing::Values(&GFX942_ATTENTION_DENSE_READER,
                                           &GFX950_ATTENTION_DENSE_READER),
                         [](const ::testing::TestParamInfo<const AttentionDenseReader*>& info) {
                             return std::string(info.param->label);
                         });

// ---------------------------------------------------------------------------
// The strided contracts: gfx950 v4 and gfx942 v3
//
// New plans are saved under them. Their value set is the legacy one with `stride_layout`
// replaced by the twelve element strides, named as the kernel arguments, and the kernel's
// block_n and reads_strides; the reader takes each stride as an i32 in [0, INT32_MAX] and
// re-runs the stride predicate on them, requiring the packed stride of the saved dims where
// reads_strides is 0.
// ---------------------------------------------------------------------------

// The strides spelled out, for the dims both dense fixtures share: seqlen_q 1536 and
// seqlen_kv 1600, 8 query heads over 4 kv heads of 128 elements. Q and O: batch 1536*8*128,
// head 128, token 8*128; K and V: batch 1600*4*128, head 128, token 4*128.
MetadataValues packedStrideValues()
{
    return {{"stride_q_batch", int64_t{1572864}},
            {"stride_q_head", int64_t{128}},
            {"stride_q_token", int64_t{1024}},
            {"stride_k_batch", int64_t{819200}},
            {"stride_k_head", int64_t{128}},
            {"stride_k_token", int64_t{512}},
            {"stride_v_batch", int64_t{819200}},
            {"stride_v_head", int64_t{128}},
            {"stride_v_token", int64_t{512}},
            {"stride_o_batch", int64_t{1572864}},
            {"stride_o_head", int64_t{128}},
            {"stride_o_token", int64_t{1024}}};
}

// @p launch with the binding's strides set the way prepare() sets them.
AttentionDenseLaunchInputs withPackedStrides(AttentionDenseLaunchInputs launch)
{
    const auto strides = attention_dense::packedI32LaunchStrides(launch.problem);
    EXPECT_TRUE(strides.has_value());
    launch.binding.strides = strides.value_or(AttentionDenseStrides{});
    return launch;
}

SavedLaunchInputs savedGfx950AttentionDenseStrided()
{
    const auto launch = withPackedStrides(gfx950AttentionDenseInputs());
    return {std::string(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED),
            launchValuesUnder(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED,
                              gfx950AttentionDenseArch(),
                              launch.binding,
                              launch.problem,
                              launch.blockM)};
}

SavedLaunchInputs savedGfx942AttentionDenseStrided()
{
    const auto launch = withPackedStrides(gfx942AttentionDenseInputs());
    return {std::string(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED),
            launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED,
                              gfx942AttentionDenseArch(),
                              launch.binding,
                              launch.problem,
                              launch.blockM)};
}

TEST(TestPackLaunchValues, AttentionDensePackedStridesAreThoseOfTokenMajorHeadFastestTensors)
{
    const auto strides
        = attention_dense::packedI32LaunchStrides(gfx950AttentionDenseInputs().problem);
    ASSERT_TRUE(strides.has_value());
    const auto expected = packedStrideValues();
    ASSERT_EQ(attention_dense::DENSE_STRIDE_NAMES.size(), expected.size());
    for(std::size_t index = 0; index < attention_dense::DENSE_STRIDE_NAMES.size(); ++index)
    {
        const std::string name(attention_dense::DENSE_STRIDE_NAMES.at(index));
        SCOPED_TRACE(name);
        ASSERT_EQ(expected.count(name), 1U);
        EXPECT_EQ(MetadataValue{strides->at(index)}, expected.at(name));
    }

    // A stride past INT32_MAX is no i32 kernel argument: Q's batch stride at 2^31 elements.
    auto wide = gfx950AttentionDenseInputs().problem;
    wide.seqLenQ = int64_t{1} << 21;
    wide.numQueryHeads = 8;
    wide.headSize = 128;
    EXPECT_FALSE(attention_dense::packedI32LaunchStrides(wide).has_value());
    wide.seqLenQ = (int64_t{1} << 21) - 1;
    EXPECT_TRUE(attention_dense::packedI32LaunchStrides(wide).has_value());
}

TEST(TestPackLaunchValues, Gfx950AttentionDenseStridedValuesMatchTheStridedContract)
{
    EXPECT_EQ(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED,
              "hipkernel.gfx950_attention_dense.dispatch.v4");
    EXPECT_EQ(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED_BIAS,
              "hipkernel.gfx950_attention_dense.dispatch.v5");
    const auto launch = withPackedStrides(gfx950AttentionDenseInputs());

    const MetadataValues values = launchValuesUnder(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED,
                                                    gfx950AttentionDenseArch(),
                                                    launch.binding,
                                                    launch.problem,
                                                    launch.blockM);

    MetadataValues expected{{"q.uid", int64_t{41}},
                            {"k.uid", int64_t{42}},
                            {"v.uid", int64_t{43}},
                            {"o.uid", int64_t{44}},
                            {"causal", int64_t{1}},
                            {"sliding_window", int64_t{45}},
                            {"batch", int64_t{51}},
                            {"seqlen_q", int64_t{1536}},
                            {"seqlen_kv", int64_t{1600}},
                            {"num_query_heads", int64_t{8}},
                            {"num_kv_heads", int64_t{4}},
                            {"head_size", int64_t{128}},
                            {"block_m", int64_t{256}},
                            {"scale", static_cast<double>(0.1F)},
                            {"data_type", std::string("BFLOAT16")},
                            {"block_n", int64_t{64}},
                            {"reads_strides", int64_t{1}}};
    const auto strides = packedStrideValues();
    expected.insert(strides.begin(), strides.end());
    EXPECT_EQ(values, expected);
}

TEST(TestPackLaunchValues, Gfx942AttentionDenseStridedValuesMatchTheStridedContract)
{
    EXPECT_EQ(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED,
              "hipkernel.gfx942_attention_dense.dispatch.v3");
    EXPECT_EQ(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED_BIAS,
              "hipkernel.gfx942_attention_dense.dispatch.v4");
    const auto launch = withPackedStrides(gfx942AttentionDenseInputs());

    const MetadataValues values = launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED,
                                                    gfx942AttentionDenseArch(),
                                                    launch.binding,
                                                    launch.problem,
                                                    launch.blockM);

    MetadataValues expected{{"q.uid", int64_t{61}},
                            {"k.uid", int64_t{62}},
                            {"v.uid", int64_t{63}},
                            {"o.uid", int64_t{64}},
                            {"causal", int64_t{1}},
                            {"sliding_window", int64_t{160}},
                            {"batch", int64_t{71}},
                            {"seqlen_q", int64_t{1536}},
                            {"seqlen_kv", int64_t{1600}},
                            {"num_query_heads", int64_t{8}},
                            {"num_kv_heads", int64_t{4}},
                            {"head_size", int64_t{128}},
                            {"block_m", int64_t{96}},
                            {"scale", static_cast<double>(0.1F)},
                            {"data_type", std::string("HALF")},
                            {"stats.uid", int64_t{-1}},
                            {"grid_order", std::string("qb_minor")},
                            {"persist_decode", std::string()},
                            {"num_persistent", int64_t{0}},
                            {"block_n", int64_t{96}},
                            {"reads_strides", int64_t{1}}};
    const auto strides = packedStrideValues();
    expected.insert(strides.begin(), strides.end());
    EXPECT_EQ(values, expected);
}

// Each strided plan reads back the launch it was saved from, the strides included; the
// legacy readers restore the same packed strides into the binding, which their launch
// does not pass.
TEST(TestPackLaunchValues, AttentionDenseStridedInputsRoundTripThroughTheirValues)
{
    for(const auto& [label, saved, read, expected] :
        {std::tuple{"gfx950",
                    savedGfx950AttentionDenseStrided(),
                    &readGfx950AttentionDenseLaunchInputs,
                    withPackedStrides(gfx950AttentionDenseInputs())},
         std::tuple{"gfx942",
                    savedGfx942AttentionDenseStrided(),
                    &readGfx942AttentionDenseLaunchInputs,
                    withPackedStrides(gfx942AttentionDenseInputs())}})
    {
        SCOPED_TRACE(label);
        const auto launch = read(saved);
        EXPECT_EQ(launch.binding.q, expected.binding.q);
        EXPECT_EQ(launch.binding.o, expected.binding.o);
        EXPECT_EQ(launch.binding.causal, expected.binding.causal);
        EXPECT_EQ(launch.binding.slidingWindow, expected.binding.slidingWindow);
        EXPECT_EQ(launch.binding.scale, expected.binding.scale);
        EXPECT_EQ(launch.binding.stats, expected.binding.stats);
        EXPECT_EQ(launch.binding.strides, expected.binding.strides);
        EXPECT_EQ(launch.binding.blockN, expected.binding.blockN);
        EXPECT_EQ(launch.binding.readsStrides, expected.binding.readsStrides);
        EXPECT_EQ(launch.problem.batch, expected.problem.batch);
        EXPECT_EQ(launch.problem.seqLenQ, expected.problem.seqLenQ);
        EXPECT_EQ(launch.problem.seqLenKv, expected.problem.seqLenKv);
        EXPECT_EQ(launch.problem.numQueryHeads, expected.problem.numQueryHeads);
        EXPECT_EQ(launch.problem.numKvHeads, expected.problem.numKvHeads);
        EXPECT_EQ(launch.problem.headSize, expected.problem.headSize);
        EXPECT_EQ(launch.problem.dataType, expected.problem.dataType);
        EXPECT_EQ(launch.blockM, expected.blockM);
    }

    EXPECT_EQ(readGfx950AttentionDenseLaunchInputs(savedGfx950AttentionDense()).binding.strides,
              withPackedStrides(gfx950AttentionDenseInputs()).binding.strides);
    EXPECT_EQ(readGfx942AttentionDenseLaunchInputs(savedGfx942AttentionDense()).binding.strides,
              withPackedStrides(gfx942AttentionDenseInputs()).binding.strides);
}

// The two value sets do not mix: a strided plan names its strides and no stride layout, a
// legacy one the reverse, and each is refused under the other's name.
TEST(TestPackLaunchValues, AttentionDenseStridedAndLegacyValueSetsDoNotMix)
{
    auto stridedAsV2 = savedGfx950AttentionDenseStrided();
    stridedAsV2.dispatchSymbol = std::string(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V2);
    // The first value the legacy contract does not name, in name order: the strided
    // contract's `block_n`, then its strides and `reads_strides`.
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs,
                      stridedAsV2,
                      "launch value 'block_n' is not part of the contract");

    auto v2AsStrided = savedGfx950AttentionDense();
    v2AsStrided.dispatchSymbol = std::string(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED);
    expectReadRefusal(&readGfx950AttentionDenseLaunchInputs,
                      v2AsStrided,
                      "launch value 'stride_layout' is not part of the contract");

    auto stridedAsV1 = savedGfx942AttentionDenseStrided();
    stridedAsV1.dispatchSymbol = std::string(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1);
    expectReadRefusal(
        &readGfx942AttentionDenseLaunchInputs, stridedAsV1, "is not part of the contract");

    auto v1AsStrided = savedGfx942AttentionDense();
    v1AsStrided.dispatchSymbol = std::string(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED);
    expectReadRefusal(&readGfx942AttentionDenseLaunchInputs,
                      v1AsStrided,
                      "launch value 'stride_layout' is not part of the contract");
}

TEST(TestPackLaunchValues, AttentionDenseStridedRefusesMalformedValues)
{
    expectCommonReadRefusals(&readGfx950AttentionDenseLaunchInputs,
                             savedGfx950AttentionDenseStrided(),
                             "hipkernel.gfx950_attention_dense.dispatch",
                             "stride_k_token");
    expectCommonReadRefusals(&readGfx942AttentionDenseLaunchInputs,
                             savedGfx942AttentionDenseStrided(),
                             "hipkernel.gfx942_attention_dense.dispatch",
                             "stride_o_batch");
}

// A plan whose kernel does not read the strides (reads_strides 0) addresses packed storage, so
// every saved stride must be the packed stride of the saved dims, or the plan would launch a
// layout the kernel ignores. Each of the twelve is refused on its own, by name; one outside the
// i32 the kernel takes is refused by its range first.
TEST(TestPackLaunchValues, Gfx950AttentionDenseStridedRefusesAStrideThatIsNotPacked)
{
    auto valid = savedGfx950AttentionDenseStrided();
    valid.values["reads_strides"] = int64_t{0};
    for(const auto name : attention_dense::DENSE_STRIDE_NAMES)
    {
        SCOPED_TRACE(std::string(name));
        const auto packed = std::get<int64_t>(valid.values.at(std::string(name)));
        for(const int64_t other : {packed + 8, packed * 2, int64_t{0}})
        {
            SavedLaunchInputs moved = valid;
            moved.values[std::string(name)] = other;
            expectReadRefusal(&readGfx950AttentionDenseLaunchInputs,
                              moved,
                              "launch value '" + std::string(name) + "'");
            expectReadRefusal(&readGfx950AttentionDenseLaunchInputs,
                              moved,
                              "the packed BSHD stride of the saved dims");
        }
        for(const int64_t outside : {int64_t{-1}, int64_t{2147483648}})
        {
            SavedLaunchInputs moved = valid;
            moved.values[std::string(name)] = outside;
            expectReadRefusal(&readGfx950AttentionDenseLaunchInputs,
                              moved,
                              "launch value '" + std::string(name) + "'");
            expectReadRefusal(
                &readGfx950AttentionDenseLaunchInputs, moved, "must be int in [0, 2147483647]");
        }
    }

    // Strides that are packed for other dims are refused too: the dims decide.
    auto otherDims = valid;
    otherDims.values["seqlen_q"] = int64_t{1280};
    expectReadRefusal(
        &readGfx950AttentionDenseLaunchInputs, otherDims, "launch value 'stride_q_batch'");
}

// The strided contracts of both arches, each rule run through one body: the grid body of either
// arch reads the strides, so the saved-plan rules are the same; the fixtures differ in their tile.
struct StridedPlanArch
{
    const char* label;
    Gfx950AttentionDenseLaunchInputs (*read)(const SavedLaunchInputs&);
    SavedLaunchInputs (*saved)();
    Gfx950AttentionDenseLaunchInputs (*inputs)();
    /// A block_n bigger than the fixture's own that is still a tile the arch builds with the
    /// fixture's block_m 256, and a key token stride whose reach fits at that fixture's own
    /// block_n 64 and not at the bigger one (the reach is block_n rows plus twice block_n).
    int64_t largeBlockN;
    int64_t largeBlockNStride;
};

const std::array<StridedPlanArch, 2> STRIDED_PLAN_ARCHES{
    StridedPlanArch{"gfx950",
                    &readGfx950AttentionDenseLaunchInputs,
                    &savedGfx950AttentionDenseStrided,
                    &gfx950AttentionDenseInputs,
                    128,
                    600000},
    StridedPlanArch{"gfx942",
                    &readGfx942AttentionDenseLaunchInputs,
                    &savedGfx942AttentionDenseStrided,
                    &gfx942AttentionDenseInputs,
                    256,
                    500000}};

// gfx942's kernels read the strides, so its restore re-runs the stride predicate instead: the
// saved dims with the saved strides must be a layout it admits, and the values the canonical
// ones the launch passes. The fixture is B71, 8 query heads over 4 KV heads, 1536 query and
// 1600 key tokens of 128, block_m 96, saved packed.
void expectStridedRestoresEveryAdmittedLayoutAndRefusesTheRest(const StridedPlanArch& arch)
{
    const auto valid = arch.saved();
    const auto packed = arch.read(valid).binding.strides;
    const auto indexOf = [](std::string_view name) {
        const auto& names = attention_dense::DENSE_STRIDE_NAMES;
        return static_cast<std::size_t>(std::find(names.begin(), names.end(), name)
                                        - names.begin());
    };

    // Moving one stride of one operand: a batch stride past the packed one clears the rows of
    // the batch, so the layout is admitted and the binding holds the saved value. A head or
    // token stride past the packed one runs into the next head or batch: overlap.
    for(const auto name : attention_dense::DENSE_STRIDE_NAMES)
    {
        SCOPED_TRACE(std::string(name));
        const bool isBatch = name.find("_batch") != std::string_view::npos;
        for(const int64_t other : {packed.at(indexOf(name)) + 8, packed.at(indexOf(name)) * 2})
        {
            SCOPED_TRACE(other);
            SavedLaunchInputs moved = valid;
            moved.values[std::string(name)] = other;
            if(isBatch)
            {
                const auto launch = arch.read(moved);
                auto expected = packed;
                expected.at(indexOf(name)) = other;
                EXPECT_EQ(launch.binding.strides, expected);
            }
            else
            {
                expectReadRefusal(arch.read, moved, "(overlap)");
            }
        }
        SavedLaunchInputs zero = valid;
        zero.values[std::string(name)] = int64_t{0};
        expectReadRefusal(arch.read, zero, "(stride_alignment)");
    }

    // Padded rows: every row of Q and O 1032 elements apart, of K and V 520, with the batch
    // strides that hold the rows. Admitted, and the binding holds all eight values.
    SavedLaunchInputs paddedRows = valid;
    const std::vector<std::pair<std::string_view, int64_t>> rows{{"stride_q_token", 1032},
                                                                 {"stride_q_batch", 1536 * 1032},
                                                                 {"stride_o_token", 1032},
                                                                 {"stride_o_batch", 1536 * 1032},
                                                                 {"stride_k_token", 520},
                                                                 {"stride_k_batch", 1600 * 520},
                                                                 {"stride_v_token", 520},
                                                                 {"stride_v_batch", 1600 * 520}};
    auto expected = packed;
    for(const auto& [name, value] : rows)
    {
        paddedRows.values[std::string(name)] = value;
        expected.at(indexOf(name)) = value;
    }
    EXPECT_EQ(arch.read(paddedRows).binding.strides, expected);

    // A stride off the 8-element grid, and a head-dim axis that is not the fastest, cannot be
    // a saved plan: the first is declined by the predicate, the second has no stride value.
    SavedLaunchInputs offGrid = valid;
    offGrid.values["stride_q_token"] = int64_t{1030};
    expectReadRefusal(arch.read, offGrid, "(stride_alignment)");
}

TEST(TestPackLaunchValues, AttentionDenseStridedRestoresEveryAdmittedLayoutAndRefusesTheRest)
{
    for(const auto& arch : STRIDED_PLAN_ARCHES)
    {
        SCOPED_TRACE(arch.label);
        expectStridedRestoresEveryAdmittedLayoutAndRefusesTheRest(arch);
    }
}

// An axis of extent 1 saves its canonical stride: 0 for a batch or head axis. A plan whose such
// stride is anything else was not written by this engine.
void expectStridedRequiresTheCanonicalFormOfUnitAxes(const StridedPlanArch& arch)
{
    auto oneBatch = arch.saved();
    oneBatch.values["batch"] = int64_t{1};
    // The saved batch strides are the packed ones of 71 batches: not canonical for one.
    expectReadRefusal(arch.read, oneBatch, "launch value 'stride_q_batch'");
    expectReadRefusal(arch.read, oneBatch, "must be 0, the canonical");

    for(const char* name : {"stride_q_batch", "stride_k_batch", "stride_v_batch", "stride_o_batch"})
    {
        oneBatch.values[name] = int64_t{0};
    }
    const auto launch = arch.read(oneBatch);
    EXPECT_EQ(launch.binding.strides.at(0), 0);
    EXPECT_EQ(launch.binding.strides.at(3), 0);
    EXPECT_EQ(launch.binding.strides.at(6), 0);
    EXPECT_EQ(launch.binding.strides.at(9), 0);
}

TEST(TestPackLaunchValues, AttentionDenseStridedRequiresTheCanonicalFormOfUnitAxes)
{
    for(const auto& arch : STRIDED_PLAN_ARCHES)
    {
        SCOPED_TRACE(arch.label);
        expectStridedRequiresTheCanonicalFormOfUnitAxes(arch);
    }
}

// The kernel's own block_n is saved, so the K/V reach is bounded with it and not with block_m: a
// key token stride whose reach passes 2^31 bytes at the saved block_n is refused, while the same
// plan at a smaller block_n restores. The fixture: one batch of 1600 key tokens, block_m 256.
// At block_n 64 the reach is 1600 + 2 * 64 = 1728 rows, at block_n 256 it is 1792 + 2 * 256 =
// 2304; at token stride 500000 the last element starts at byte 2 * (1727 * 500000 + 128) - 2 =
// 1727000254 (fits) or 2 * (2303 * 500000 + 128) - 2 = 2303000254 (past 2^31) (gfx942; gfx950's
// 128-row tile and stride 600000 do the same). A bound by block_m refused the first plan, which
// prepare() itself produced.
void expectStridedBoundsTheKeyValueReachByTheSavedBlockN(const StridedPlanArch& arch)
{
    auto oneBatch = arch.saved();
    oneBatch.values["batch"] = int64_t{1};
    oneBatch.values["block_m"] = int64_t{256};
    for(const char* name : {"stride_q_batch", "stride_k_batch", "stride_v_batch", "stride_o_batch"})
    {
        oneBatch.values[name] = int64_t{0};
    }
    oneBatch.values["stride_k_token"] = arch.largeBlockNStride;
    oneBatch.values["stride_v_token"] = arch.largeBlockNStride;

    oneBatch.values["block_n"] = int64_t{64};
    const auto restored = arch.read(oneBatch);
    EXPECT_EQ(restored.blockM, 256);
    EXPECT_EQ(restored.binding.blockN, 64);
    EXPECT_EQ(restored.binding.strides.at(5), arch.largeBlockNStride);

    oneBatch.values["block_n"] = arch.largeBlockN;
    expectReadRefusal(arch.read, oneBatch, "(size_limit)");

    // Just under the bound at block_n 64: 1727 * s + 128 < 2^30 (the last element's byte is
    // below 2^31) holds up to s = 621,7xx; the tile, not the stride, is what moved the answer.
    oneBatch.values["block_n"] = int64_t{64};
    oneBatch.values["stride_k_token"] = int64_t{621800};
    expectReadRefusal(arch.read, oneBatch, "(size_limit)");
    oneBatch.values["stride_k_token"] = int64_t{621000};
    ASSERT_NO_THROW(static_cast<void>(arch.read(oneBatch)));
}

TEST(TestPackLaunchValues, AttentionDenseStridedBoundsTheKeyValueReachByTheSavedBlockN)
{
    for(const auto& arch : STRIDED_PLAN_ARCHES)
    {
        SCOPED_TRACE(arch.label);
        expectStridedBoundsTheKeyValueReachByTheSavedBlockN(arch);
    }
}

// block_n is a tile the arch builds with the saved block_m, or the plan is refused by name.
TEST(TestPackLaunchValues, AttentionDenseStridedRefusesABlockNTheArchDoesNotBuild)
{
    for(const auto& [read, valid] :
        {std::pair{&readGfx950AttentionDenseLaunchInputs, savedGfx950AttentionDenseStrided()},
         std::pair{&readGfx942AttentionDenseLaunchInputs, savedGfx942AttentionDenseStrided()}})
    {
        SCOPED_TRACE(valid.dispatchSymbol);
        // Zero, a negative, off the 32-row quantum, past block_m, and one that does not divide it.
        for(const int64_t blockN :
            {int64_t{0}, int64_t{-64}, int64_t{48}, int64_t{512}, int64_t{200}})
        {
            SCOPED_TRACE(blockN);
            SavedLaunchInputs moved = valid;
            moved.values["block_n"] = blockN;
            expectReadRefusal(read, moved, "launch value 'block_n'");
        }
        SavedLaunchInputs wrongType = valid;
        wrongType.values["block_n"] = std::string("64");
        expectReadRefusal(read, wrongType, "launch value 'block_n'");
        SavedLaunchInputs missing = valid;
        missing.values.erase("block_n");
        expectReadRefusal(read, missing, "needs launch value 'block_n'");
    }
}

// The reads-strides flag is 0 or 1. A plan whose kernel does not read the strides holds packed
// strides only, each refused by name with the flag as the reason; a plan whose kernel does may
// hold any layout the predicate admits.
void expectStridedRefusesAStridedPlanWhoseKernelDoesNotReadStrides(const StridedPlanArch& arch)
{
    const auto valid = arch.saved();
    ASSERT_EQ(std::get<int64_t>(valid.values.at("reads_strides")), 1);

    // A padded batch: a layout the predicate admits, which a kernel that reads strides restores.
    auto padded = valid;
    padded.values["stride_q_batch"] = std::get<int64_t>(valid.values.at("stride_q_batch")) + 8;
    const auto restored = arch.read(padded);
    EXPECT_TRUE(restored.binding.readsStrides);
    EXPECT_EQ(restored.binding.strides.at(0),
              std::get<int64_t>(valid.values.at("stride_q_batch")) + 8);

    // The same layout under a kernel that does not read the strides is refused, by the name of
    // the first stride that is not packed, with the flag as the reason.
    padded.values["reads_strides"] = int64_t{0};
    expectReadRefusal(arch.read, padded, "launch value 'stride_q_batch'");
    expectReadRefusal(arch.read, padded, "reads_strides is 0");
    expectReadRefusal(arch.read, padded, "the packed BSHD stride of the saved dims");

    // Every one of the twelve, on its own.
    for(const auto name : attention_dense::DENSE_STRIDE_NAMES)
    {
        SCOPED_TRACE(std::string(name));
        auto moved = valid;
        moved.values["reads_strides"] = int64_t{0};
        moved.values[std::string(name)] = std::get<int64_t>(valid.values.at(std::string(name))) * 2;
        expectReadRefusal(arch.read, moved, "launch value '" + std::string(name) + "'");
        expectReadRefusal(arch.read, moved, "reads_strides is 0");
    }

    // Packed strides under a flag of 0 restore (the KDB and VPF pipelines), and the flag is kept.
    auto packedOnly = valid;
    packedOnly.values["reads_strides"] = int64_t{0};
    const auto launch = arch.read(packedOnly);
    EXPECT_FALSE(launch.binding.readsStrides);
    EXPECT_EQ(launch.binding.strides, withPackedStrides(arch.inputs()).binding.strides);

    // The flag is a 0 or a 1.
    for(const int64_t flag : {int64_t{2}, int64_t{-1}, int64_t{256}})
    {
        SCOPED_TRACE(flag);
        auto moved = valid;
        moved.values["reads_strides"] = flag;
        expectReadRefusal(arch.read, moved, "launch value 'reads_strides'");
        expectReadRefusal(arch.read, moved, "must be int in [0, 1]");
    }
    auto wrongType = valid;
    wrongType.values["reads_strides"] = std::string("1");
    expectReadRefusal(arch.read, wrongType, "launch value 'reads_strides'");
}

TEST(TestPackLaunchValues, AttentionDenseStridedRefusesAStridedPlanWhoseKernelDoesNotReadStrides)
{
    for(const auto& arch : STRIDED_PLAN_ARCHES)
    {
        SCOPED_TRACE(arch.label);
        expectStridedRefusesAStridedPlanWhoseKernelDoesNotReadStrides(arch);
    }
}

// Both values survive a save and a restore: what the reader returns, saved again under the
// same contract, gives the values it read.
TEST(TestPackLaunchValues, AttentionDenseStridedBlockNAndReadsStridesRoundTrip)
{
    for(const bool reads : {false, true})
    {
        SCOPED_TRACE(reads);
        auto saved = savedGfx942AttentionDenseStrided();
        saved.values["reads_strides"] = int64_t{reads ? 1 : 0};
        saved.values["block_m"] = int64_t{256};
        saved.values["block_n"] = int64_t{64};
        const auto launch = readGfx942AttentionDenseLaunchInputs(saved);
        EXPECT_EQ(launch.binding.blockN, 64);
        EXPECT_EQ(launch.binding.readsStrides, reads);
        EXPECT_EQ(launchValuesUnder(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED,
                                    gfx942AttentionDenseArch(),
                                    launch.binding,
                                    launch.problem,
                                    launch.blockM,
                                    launch.grid),
                  saved.values);

        auto saved950 = savedGfx950AttentionDenseStrided();
        saved950.values["reads_strides"] = int64_t{reads ? 1 : 0};
        saved950.values["block_n"] = int64_t{128};
        const auto launch950 = readGfx950AttentionDenseLaunchInputs(saved950);
        EXPECT_EQ(launch950.binding.blockN, 128);
        EXPECT_EQ(launch950.binding.readsStrides, reads);
        EXPECT_EQ(launchValuesUnder(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED,
                                    gfx950AttentionDenseArch(),
                                    launch950.binding,
                                    launch950.problem,
                                    launch950.blockM),
                  saved950.values);
    }
}

// One arch's strided bias contract, and the reader and fixture its plans are read with.
struct BiasPlanArch
{
    const char* label;
    Gfx950AttentionDenseLaunchInputs (*read)(const SavedLaunchInputs&);
    Gfx950AttentionDenseLaunchInputs (*inputs)();
    std::string_view symbol;
    const attention_dense::AttentionDenseArch& (*arch)();
};

// The one flag value a contract rules out: a plan under the strided bias contract is saved from a
// bias kernel, whose body does not read the strides (attention_dense::BIAS_BODIES_READ_STRIDES),
// so it holds reads_strides 0. One that holds 1 is refused by the flag's name, under the
// contract's name; the same plan with 0 restores.
TEST(TestPackLaunchValues, AttentionDenseStridedBiasRefusesAPlanSavedAsReadingTheStrides)
{
    for(const auto& arch : {BiasPlanArch{"gfx950",
                                         &readGfx950AttentionDenseLaunchInputs,
                                         &gfx950AttentionDenseInputs,
                                         GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED_BIAS,
                                         &gfx950AttentionDenseArch},
                            BiasPlanArch{"gfx942",
                                         &readGfx942AttentionDenseLaunchInputs,
                                         &gfx942AttentionDenseInputs,
                                         GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED_BIAS,
                                         &gfx942AttentionDenseArch}})
    {
        SCOPED_TRACE(arch.label);
        auto launch = withPackedStrides(arch.inputs());
        launch.binding.readsStrides = false;
        // A [1, 1, Sq, Skv] bias: one row per query, broadcast over the batch and the heads.
        launch.binding.bias
            = AttentionDenseBias{46, {0, 0, static_cast<int32_t>(launch.problem.seqLenKv)}};
        SavedLaunchInputs saved{
            std::string(arch.symbol),
            launchValuesUnder(
                arch.symbol, arch.arch(), launch.binding, launch.problem, launch.blockM)};
        const auto restored = arch.read(saved);
        EXPECT_FALSE(restored.binding.readsStrides);
        EXPECT_TRUE(restored.binding.bias.has_value());

        saved.values["reads_strides"] = int64_t{1};
        expectReadRefusal(arch.read,
                          saved,
                          "launch value 'reads_strides' of dispatch '" + std::string(arch.symbol)
                              + "' must be 0 under the bias contract");
    }
}

// The legacy contracts that predate the strides save neither the flag nor the tile: a plan under
// any of them that holds reads_strides or block_n is refused as holding a value outside its
// contract. A legacy contract that takes the strides (a row a later contract change turns legacy)
// saves both, as the current contracts do: its plan restores them and holds no stride_layout.
// Driven by each arch's contract table, so such a row is covered with no edit here.
TEST(TestPackLaunchValues, AttentionDenseLegacyContractsHoldNoStrideFlagOrTile)
{
    // The legacy contracts that predate the strides, which no later change adds to: gfx950 v1,
    // v2 and v3, gfx942 v1 and v2.
    for(const auto& [arch, preStride] :
        {std::pair{BiasPlanArch{"gfx950",
                                &readGfx950AttentionDenseLaunchInputs,
                                &gfx950AttentionDenseInputs,
                                {},
                                &gfx950AttentionDenseArch},
                   std::size_t{3}},
         std::pair{BiasPlanArch{"gfx942",
                                &readGfx942AttentionDenseLaunchInputs,
                                &gfx942AttentionDenseInputs,
                                {},
                                &gfx942AttentionDenseArch},
                   std::size_t{2}}})
    {
        SCOPED_TRACE(arch.label);
        std::size_t preStrideRows = 0;
        for(const auto& contract : arch.arch().legacyContracts)
        {
            if(contract.symbol.empty())
            {
                continue;
            }
            SCOPED_TRACE(std::string(contract.symbol));
            const bool strided = attention_dense::takesStrides(contract.abi);
            auto launch = withPackedStrides(arch.inputs());
            if(attention_dense::addsBias(contract.abi))
            {
                launch.binding.bias
                    = AttentionDenseBias{46, {0, 0, static_cast<int32_t>(launch.problem.seqLenKv)}};
                // As prepare() saves a bias plan: the bias bodies read packed operands only.
                launch.binding.readsStrides = false;
            }
            const SavedLaunchInputs saved{
                std::string(contract.symbol),
                launchValuesUnder(
                    contract.symbol, arch.arch(), launch.binding, launch.problem, launch.blockM)};
            AttentionDenseLaunchInputs restored;
            ASSERT_NO_THROW(restored = arch.read(saved));
            if(strided)
            {
                EXPECT_EQ(restored.binding.blockN, launch.binding.blockN);
                EXPECT_EQ(restored.binding.readsStrides, launch.binding.readsStrides);
                auto holding = saved;
                holding.values["stride_layout"] = std::string("bshd");
                expectReadRefusal(
                    arch.read, holding, "launch value 'stride_layout' is not part of the contract");
                continue;
            }
            ++preStrideRows;
            for(const char* name : {"reads_strides", "block_n"})
            {
                auto holding = saved;
                holding.values[name] = int64_t{0};
                expectReadRefusal(arch.read,
                                  holding,
                                  "launch value '" + std::string(name)
                                      + "' is not part of the contract");
            }
        }
        EXPECT_EQ(preStrideRows, preStride);
    }
}

// The slab rule runs on restore: a token stride that puts the last row of a Q slab past 2^31
// elements is refused, though every value is an i32.
void expectStridedRefusesASlabPastTheKernelsOffsets(const StridedPlanArch& arch)
{
    auto oneBatch = arch.saved();
    oneBatch.values["batch"] = int64_t{1};
    for(const char* name : {"stride_q_batch", "stride_k_batch", "stride_v_batch", "stride_o_batch"})
    {
        oneBatch.values[name] = int64_t{0};
    }
    ASSERT_NO_THROW(static_cast<void>(arch.read(oneBatch)));
    // (1536 - 1) * 1400000 + 128 elements is past 2^31.
    oneBatch.values["stride_q_token"] = int64_t{1400000};
    expectReadRefusal(arch.read, oneBatch, "(size_limit)");
}

TEST(TestPackLaunchValues, AttentionDenseStridedRefusesASlabPastTheKernelsOffsets)
{
    for(const auto& arch : STRIDED_PLAN_ARCHES)
    {
        SCOPED_TRACE(arch.label);
        expectStridedRefusesASlabPastTheKernelsOffsets(arch);
    }
}

#ifdef HIPDNN_ENGINE_FLYDSL

// The nine FlyDSL SDPA backward contracts. The sample problem, its common values and each
// contract's row values are spelled out in FlydslSdpaBwdDeviceHarness.hpp (launch_sample); a
// contract writes the common values and its own row fields, and reads them back into the
// sample.
namespace sample = hip_kernel_provider::kernel_ingestor_engine::testing::bwd_device::launch_sample;

// The sink twin's row: the prep row and the uids of the sink and dSink tensors it reads.
constexpr int64_t SAMPLE_SINK_UID = 401;
constexpr int64_t SAMPLE_DSINK_UID = 402;

MetadataValues prepSinkRowValues()
{
    auto row = sample::prepRowValues();
    row["sink.uid"] = SAMPLE_SINK_UID;
    row["dsink.uid"] = SAMPLE_DSINK_UID;
    return row;
}

TEST(TestPackLaunchValues, SplitPrepValuesMatchTheV1Contract)
{
    const auto launch = sample::prepInputs();

    const MetadataValues values = flydslSdpaBwdPrepLaunchValues(launch);

    EXPECT_EQ(values, sample::withRow(sample::prepRowValues()));
    EXPECT_EQ(FLYDSL_SDPA_BWD_SPLIT_PREP_DISPATCH_SYMBOL_V1,
              "hipkernel.flydsl_sdpa_bwd_split.prep.dispatch.v1");

    const auto read = readFlydslSdpaBwdPrepLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_DISPATCH_SYMBOL_V1), values});
    sample::expectSampleProblem(read.problem);
    sample::expectSampleUidsAndScalars(read.uids, read.scalars);
    EXPECT_EQ(read.headDim, 128);
    EXPECT_EQ(read.grid, "qblocks_by_heads_by_seqs");
}

TEST(TestPackLaunchValues, SplitPrepSinkValuesMatchTheV1Contract)
{
    auto launch = sample::prepInputs();
    launch.problem.sinkUid = SAMPLE_SINK_UID;
    launch.problem.dsinkUid = SAMPLE_DSINK_UID;

    const MetadataValues values = flydslSdpaBwdPrepSinkLaunchValues(launch);

    EXPECT_EQ(values, sample::withRow(prepSinkRowValues()));
    EXPECT_EQ(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V1,
              "hipkernel.flydsl_sdpa_bwd_split.prep_sink.dispatch.v1");

    const auto read = readFlydslSdpaBwdPrepSinkLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V1), values});
    sample::expectSampleProblem(read.problem);
    sample::expectSampleUidsAndScalars(read.uids, read.scalars);
    EXPECT_EQ(read.problem.sinkUid, SAMPLE_SINK_UID);
    EXPECT_EQ(read.problem.dsinkUid, SAMPLE_DSINK_UID);
    EXPECT_EQ(read.headDim, 128);
    EXPECT_EQ(read.grid, "qblocks_by_heads_by_seqs");
}

TEST(TestPackLaunchValues, SplitDkdvValuesMatchTheV1Contract)
{
    const auto launch = sample::dkdvInputs();

    const MetadataValues values = flydslSdpaBwdDkdvLaunchValues(launch);

    EXPECT_EQ(values, sample::withRow(sample::dkdvRowValues()));
    EXPECT_EQ(FLYDSL_SDPA_BWD_SPLIT_DKDV_DISPATCH_SYMBOL_V1,
              "hipkernel.flydsl_sdpa_bwd_split.dkdv.dispatch.v1");

    const auto read = readFlydslSdpaBwdDkdvLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_DISPATCH_SYMBOL_V1), values});
    sample::expectSampleProblem(read.problem);
    sample::expectSampleUidsAndScalars(read.uids, read.scalars);
    EXPECT_EQ(read.problem.dsinkUid, flydsl_sdpa_bwd::NO_UID);
    EXPECT_EQ(read.headDim, 128);
    EXPECT_EQ(read.blockThreads, 256);
    EXPECT_EQ(read.blockKv, 32);
    EXPECT_EQ(read.grid, "kheads_by_kvblocks_by_seqs");
}

TEST(TestPackLaunchValues, SplitDqValuesMatchTheV1Contract)
{
    const auto launch = sample::dqInputs();

    const MetadataValues values = flydslSdpaBwdDqLaunchValues(launch);

    EXPECT_EQ(values, sample::withRow(sample::dqRowValues()));
    EXPECT_EQ(FLYDSL_SDPA_BWD_SPLIT_DQ_DISPATCH_SYMBOL_V1,
              "hipkernel.flydsl_sdpa_bwd_split.dq.dispatch.v1");

    const auto read = readFlydslSdpaBwdDqLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_DISPATCH_SYMBOL_V1), values});
    sample::expectSampleProblem(read.problem);
    sample::expectSampleUidsAndScalars(read.uids, read.scalars);
    EXPECT_EQ(read.problem.dsinkUid, flydsl_sdpa_bwd::NO_UID);
    EXPECT_EQ(read.headDim, 128);
    EXPECT_EQ(read.blockThreads, 256);
    EXPECT_EQ(read.blockM, 64);
    EXPECT_EQ(read.grid, "qheads_by_qblocks_by_seqs");
}

TEST(TestPackLaunchValues, SplitDqReduceValuesMatchTheV1Contract)
{
    const auto launch = sample::dqInputs();

    const MetadataValues values = flydslSdpaBwdDqLaunchValues(launch);

    EXPECT_EQ(values, sample::withRow(sample::dqRowValues()));
    EXPECT_EQ(FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1,
              "hipkernel.flydsl_sdpa_bwd_split.dq_reduce.dispatch.v1");

    const auto read = readFlydslSdpaBwdDqReduceLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1), values});
    sample::expectSampleProblem(read.problem);
    sample::expectSampleUidsAndScalars(read.uids, read.scalars);
    EXPECT_EQ(read.problem.dsinkUid, flydsl_sdpa_bwd::NO_UID);
    EXPECT_EQ(read.headDim, 128);
    EXPECT_EQ(read.blockThreads, 256);
    EXPECT_EQ(read.blockM, 64);
    EXPECT_EQ(read.grid, "qheads_by_qblocks_by_seqs");
}

TEST(TestPackLaunchValues, MergedValuesMatchTheV1Contract)
{
    const auto launch = sample::mergedInputs();

    const MetadataValues values = flydslSdpaBwdMergedLaunchValues(launch);

    EXPECT_EQ(values, sample::withRow(sample::mergedRowValues()));
    EXPECT_EQ(FLYDSL_SDPA_BWD_MERGED_DISPATCH_SYMBOL_V1,
              "hipkernel.flydsl_sdpa_bwd_merged.dispatch.v1");

    const auto read = readFlydslSdpaBwdMergedLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_MERGED_DISPATCH_SYMBOL_V1), values});
    sample::expectSampleProblem(read.problem, sample::mergedProblem());
    sample::expectSampleUidsAndScalars(read.uids, read.scalars);
    EXPECT_EQ(read.headDim, 128);
    EXPECT_EQ(read.blockThreads, 256);
    EXPECT_EQ(read.blockKv, 32);
    EXPECT_EQ(read.blockM, 64);
}

TEST(TestPackLaunchValues, MergedReduceValuesMatchTheV1Contract)
{
    const auto launch = sample::mergedInputs();

    const MetadataValues values = flydslSdpaBwdMergedLaunchValues(launch);

    EXPECT_EQ(values, sample::withRow(sample::mergedRowValues()));
    EXPECT_EQ(FLYDSL_SDPA_BWD_MERGED_REDUCE_DISPATCH_SYMBOL_V1,
              "hipkernel.flydsl_sdpa_bwd_merged_reduce.dispatch.v1");

    const auto read = readFlydslSdpaBwdMergedReduceLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_MERGED_REDUCE_DISPATCH_SYMBOL_V1), values});
    sample::expectSampleProblem(read.problem, sample::mergedProblem());
    sample::expectSampleUidsAndScalars(read.uids, read.scalars);
    EXPECT_EQ(read.headDim, 128);
    EXPECT_EQ(read.blockThreads, 256);
    EXPECT_EQ(read.blockKv, 32);
    EXPECT_EQ(read.blockM, 64);
}

TEST(TestPackLaunchValues, SplitDkdvU2ValuesMatchTheV1Contract)
{
    const auto launch = sample::dkdvU2Inputs();

    const MetadataValues values = flydslSdpaBwdDkdvLaunchValues(launch);

    EXPECT_EQ(values, sample::u2WithRow(sample::dkdvRowValues()));
    EXPECT_EQ(FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_DISPATCH_SYMBOL_V1,
              "hipkernel.flydsl_sdpa_bwd_split.dkdv_u2.dispatch.v1");

    const auto read = readFlydslSdpaBwdDkdvU2LaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_DISPATCH_SYMBOL_V1), values});
    sample::expectSampleProblem(read.problem, sample::u2Problem());
    sample::expectSampleUids(read.uids);
    sample::expectSampleScaleOnly(read.scalars);
    EXPECT_EQ(read.problem.dsinkUid, flydsl_sdpa_bwd::NO_UID);
    EXPECT_EQ(read.headDim, 128);
    EXPECT_EQ(read.blockThreads, 256);
    EXPECT_EQ(read.blockKv, 32);
    EXPECT_EQ(read.grid, "kheads_by_kvblocks_by_seqs");
}

TEST(TestPackLaunchValues, SplitDqU2ValuesMatchTheV1Contract)
{
    const auto launch = sample::dqU2Inputs();

    const MetadataValues values = flydslSdpaBwdDqLaunchValues(launch);

    EXPECT_EQ(values, sample::u2WithRow(sample::dqRowValues()));
    EXPECT_EQ(FLYDSL_SDPA_BWD_SPLIT_DQ_U2_DISPATCH_SYMBOL_V1,
              "hipkernel.flydsl_sdpa_bwd_split.dq_u2.dispatch.v1");

    const auto read = readFlydslSdpaBwdDqU2LaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_U2_DISPATCH_SYMBOL_V1), values});
    sample::expectSampleProblem(read.problem, sample::u2Problem());
    sample::expectSampleUids(read.uids);
    sample::expectSampleScaleOnly(read.scalars);
    EXPECT_EQ(read.problem.dsinkUid, flydsl_sdpa_bwd::NO_UID);
    EXPECT_EQ(read.headDim, 128);
    EXPECT_EQ(read.blockThreads, 256);
    EXPECT_EQ(read.blockM, 64);
    EXPECT_EQ(read.grid, "qheads_by_qblocks_by_seqs");
}

// A contract serves the value heads of its own handler: a plan saved under another handler's
// contract is refused, so a `dkdv` plan never restores into the `dkdv_u2` launches.
TEST(TestPackLaunchValues, EachContractRefusesTheValueHeadsOfAnotherHandler)
{
    const std::string standardRule = "must be equal to num_kv_heads (4) for this contract, and the "
                                     "plan holds 2";
    const std::string u2Rule = "must be different from num_kv_heads for this contract, and the "
                               "plan holds 4";

    const auto u2Dkdv = sample::u2WithRow(sample::dkdvRowValues());
    expectReadRefusal(&readFlydslSdpaBwdDkdvLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_DISPATCH_SYMBOL_V1), u2Dkdv},
                      standardRule);
    const auto standardDkdv = sample::withRow(sample::dkdvRowValues());
    expectReadRefusal(&readFlydslSdpaBwdDkdvU2LaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_DISPATCH_SYMBOL_V1), standardDkdv},
                      u2Rule);

    const auto u2Dq = sample::u2WithRow(sample::dqRowValues());
    expectReadRefusal(&readFlydslSdpaBwdDqLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_DISPATCH_SYMBOL_V1), u2Dq},
                      standardRule);
    expectReadRefusal(&readFlydslSdpaBwdDqReduceLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1), u2Dq},
                      standardRule);
    const auto standardDq = sample::withRow(sample::dqRowValues());
    expectReadRefusal(&readFlydslSdpaBwdDqU2LaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_U2_DISPATCH_SYMBOL_V1), standardDq},
                      u2Rule);

    auto u2Merged = sample::withRow(sample::mergedRowValues());
    u2Merged["num_v_heads"] = int64_t{2};
    expectReadRefusal(&readFlydslSdpaBwdMergedLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_MERGED_DISPATCH_SYMBOL_V1), u2Merged},
                      standardRule);
    expectReadRefusal(&readFlydslSdpaBwdMergedReduceLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_MERGED_REDUCE_DISPATCH_SYMBOL_V1), u2Merged},
                      standardRule);

    // The prep launch reads the values of either.
    EXPECT_NO_THROW(static_cast<void>(readFlydslSdpaBwdPrepLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_DISPATCH_SYMBOL_V1),
         sample::u2WithRow(sample::prepRowValues())})));
}

// V heads that differ from K's are served only without 4-byte data, a bias and a ragged tensor
// (the matcher declines them).
TEST(TestPackLaunchValues, SplitDqU2RefusesWhatTheMatcherDeclinesBesideValueHeads)
{
    const std::string why = "must be equal to num_kv_heads with 4-byte data, a bias or a ragged "
                            "tensor, and the plan holds 2";
    const auto valid = sample::u2WithRow(sample::dqRowValues());

    const std::vector<std::pair<std::string, std::function<void(MetadataValues&)>>> rows{
        {"a bias",
         [](MetadataValues& v) {
             v["bias.uid"] = int64_t{71};
             v["bias_element_bytes"] = int64_t{2};
         }},
        {"4-byte data",
         [](MetadataValues& v) {
             v["element_bytes"] = int64_t{4};
             v["bias_element_bytes"] = int64_t{4};
         }},
        {"a ragged Q",
         [](MetadataValues& v) {
             for(const char* tensor : {"q", "stats"})
             {
                 v[std::string(tensor) + ".ragged_offset_uid"] = int64_t{301};
                 v[std::string(tensor) + ".ragged_offset_multiplier"] = int64_t{3};
                 v[std::string(tensor) + ".stride_batch"] = int64_t{0};
             }
         }},
        {"a ragged K and no ragged Q", [](MetadataValues& v) {
             v["k.ragged_offset_uid"] = int64_t{302};
             v["k.ragged_offset_multiplier"] = int64_t{5};
             v["k.stride_batch"] = int64_t{0};
         }}};
    for(const auto& [label, edit] : rows)
    {
        SCOPED_TRACE(label);
        MetadataValues edited = valid;
        edit(edited);
        expectReadRefusal(&readFlydslSdpaBwdDqU2LaunchInputs,
                          {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_U2_DISPATCH_SYMBOL_V1), edited},
                          why);
    }
}

// An f32 bias is a launch of the split engine only, and a pass-by-value 32-bit seed is not a
// device one: the split reader keeps both.
TEST(TestPackLaunchValues, ASplitPlanKeepsAnF32BiasAndAPassByValueInt32Seed)
{
    auto values = sample::withRow(sample::dqRowValues());
    values["seed_width"] = std::string("int32");
    values["seed.data_type"] = std::string("INT32");
    values["offset.data_type"] = std::string("INT32");
    const auto read = readFlydslSdpaBwdDqReduceLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1), values});
    EXPECT_EQ(read.problem.biasElementBytes, 4U);
    EXPECT_EQ(read.problem.seedWidth, flydsl_sdpa_bwd::SeedWidth::INT32);
    EXPECT_EQ(read.problem.seedForm, flydsl_sdpa_bwd::SeedForm::PASS_BY_VALUE);
}

// The merged engine declines an f32 bias, and serves a masked or biased head dim 192 problem
// like any other head dim.
TEST(TestPackLaunchValues, MergedRefusesWhatTheMergedMatcherDeclinesAndServesHeadDim192)
{
    const auto valid = sample::withRow(sample::mergedRowValues());
    const auto d192 = [](MetadataValues& v) {
        v["head_dim_qk"] = int64_t{192};
        v["head_dim_v"] = int64_t{192};
    };

    struct MergedReader
    {
        std::string contract;
        std::function<void(const SavedLaunchInputs&)> read;
    };
    const std::array<MergedReader, 2> readers{
        {{std::string(FLYDSL_SDPA_BWD_MERGED_DISPATCH_SYMBOL_V1),
          [](const SavedLaunchInputs& in) {
              static_cast<void>(readFlydslSdpaBwdMergedLaunchInputs(in));
          }},
         {std::string(FLYDSL_SDPA_BWD_MERGED_REDUCE_DISPATCH_SYMBOL_V1),
          [](const SavedLaunchInputs& in) {
              static_cast<void>(readFlydslSdpaBwdMergedReduceLaunchInputs(in));
          }}}};
    for(const auto& reader : readers)
    {
        SCOPED_TRACE(reader.contract);
        MetadataValues f32Bias = valid;
        f32Bias["bias_element_bytes"] = int64_t{4};
        expectReadRefusal(
            reader.read, {reader.contract, f32Bias}, "launch value 'bias_element_bytes'");
        expectReadRefusal(reader.read,
                          {reader.contract, f32Bias},
                          "must be 2 (the merged engine serves a 16-bit bias only), and the "
                          "plan holds 4");

        // A head dim 192 problem is served with a mask or a bias, with both and with neither.
        for(const bool masked : {false, true})
        {
            for(const bool biased : {false, true})
            {
                SCOPED_TRACE(std::string(masked ? "masked" : "unmasked")
                             + (biased ? " biased" : " unbiased"));
                MetadataValues served = valid;
                d192(served);
                served["masked"] = masked;
                if(!biased)
                {
                    served["bias.uid"] = flydsl_sdpa_bwd::NO_UID;
                    served["dbias.uid"] = flydsl_sdpa_bwd::NO_UID;
                }
                EXPECT_NO_THROW(reader.read({reader.contract, served}));
            }
        }
    }
    const auto read = readFlydslSdpaBwdMergedLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_MERGED_DISPATCH_SYMBOL_V1), [&] {
             MetadataValues plain = valid;
             d192(plain);
             plain["bias.uid"] = flydsl_sdpa_bwd::NO_UID;
             plain["dbias.uid"] = flydsl_sdpa_bwd::NO_UID;
             plain["masked"] = false;
             return plain;
         }()});
    EXPECT_EQ(read.problem.headDimQk, 192);
    EXPECT_EQ(read.problem.headDimV, 192);
}

// Each of the nine tensors saves its ragged offset under its own name and reads it back into
// its own member: no two tensors' entries are exchanged.
struct BwdTensorCase
{
    const char* name;
    flydsl_sdpa_bwd::RaggedOffset flydsl_sdpa_bwd::RaggedOffsets::*ragged;
    flydsl_sdpa_bwd::Strides flydsl_sdpa_bwd::SdpaBwdProblem::*strides;
};

const std::vector<BwdTensorCase>& bwdTensorCases()
{
    using flydsl_sdpa_bwd::RaggedOffsets;
    using flydsl_sdpa_bwd::SdpaBwdProblem;
    static const std::vector<BwdTensorCase> s_cases{
        {"q", &RaggedOffsets::q, &SdpaBwdProblem::q},
        {"k", &RaggedOffsets::k, &SdpaBwdProblem::k},
        {"v", &RaggedOffsets::v, &SdpaBwdProblem::v},
        {"o", &RaggedOffsets::o, &SdpaBwdProblem::o},
        {"do", &RaggedOffsets::dO, &SdpaBwdProblem::dO},
        {"dq", &RaggedOffsets::dQ, &SdpaBwdProblem::dQ},
        {"dk", &RaggedOffsets::dK, &SdpaBwdProblem::dK},
        {"dv", &RaggedOffsets::dV, &SdpaBwdProblem::dV},
        {"stats", &RaggedOffsets::stats, &SdpaBwdProblem::stats}};
    return s_cases;
}

TEST(TestPackLaunchValues, EveryTensorSavesAndRestoresItsOwnRaggedOffset)
{
    // The stats are ragged exactly when Q is, so Q and the stats are ragged together; every
    // other tensor is ragged alone. Each ragged offset has an uid and a multiplier of its own.
    const auto& cases = bwdTensorCases();
    for(size_t index = 0; index < cases.size(); ++index)
    {
        const std::string tensor = cases[index].name;
        if(tensor == "stats")
        {
            continue;
        }
        SCOPED_TRACE(tensor);
        const int64_t uid = 500 + static_cast<int64_t>(index);
        const int64_t multiplier = 20 + static_cast<int64_t>(index);
        const bool withStats = tensor == "q";

        auto launch = sample::dqInputs();
        launch.problem.ragged = {};
        for(const auto& each : cases)
        {
            (launch.problem.*each.strides).batch = 700;
        }
        launch.problem.ragged.*cases[index].ragged = {uid, multiplier};
        (launch.problem.*cases[index].strides).batch = 0;
        if(withStats)
        {
            launch.problem.ragged.stats = {600, 30};
            launch.problem.stats.batch = 0;
        }
        const auto wantUid = [&](const std::string& name) -> int64_t {
            if(name == tensor)
            {
                return uid;
            }
            return withStats && name == "stats" ? 600 : -1;
        };
        const auto wantMultiplier = [&](const std::string& name) -> int64_t {
            if(name == tensor)
            {
                return multiplier;
            }
            return withStats && name == "stats" ? 30 : 0;
        };

        // The writer puts the offset of the member under the tensor's name.
        const MetadataValues values = flydslSdpaBwdDqLaunchValues(launch);
        for(const auto& other : cases)
        {
            const std::string name = other.name;
            EXPECT_EQ(std::get<int64_t>(values.at(name + ".ragged_offset_uid")), wantUid(name))
                << name;
            EXPECT_EQ(std::get<int64_t>(values.at(name + ".ragged_offset_multiplier")),
                      wantMultiplier(name))
                << name;
        }

        // The reader puts the offset under the tensor's name into its member.
        const auto read = readFlydslSdpaBwdDqReduceLaunchInputs(
            {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1), values});
        for(const auto& other : cases)
        {
            const std::string name = other.name;
            const auto& got = read.problem.ragged.*other.ragged;
            EXPECT_EQ(got.uid, wantUid(name)) << name;
            EXPECT_EQ(got.multiplier, wantMultiplier(name)) << name;
        }
    }
}

// The graph's window bounds are int64 and the launch clamps them itself, so a plan that saved a
// bound above INT32_MAX loads and holds the same bound.
TEST(TestPackLaunchValues,
     WindowBoundsBeyondTheLaunchRangeRoundTripThroughEveryContractThatReadsThem)
{
    constexpr int64_t BEYOND_INT32 = int64_t{1} << 40;
    constexpr int64_t LARGEST = std::numeric_limits<int64_t>::max();

    for(const auto& [left, right] : {std::pair<int64_t, int64_t>{BEYOND_INT32, LARGEST},
                                     std::pair<int64_t, int64_t>{LARGEST, BEYOND_INT32}})
    {
        SCOPED_TRACE(left);

        auto dq = sample::dqInputs();
        dq.problem.windowLeft = left;
        dq.problem.windowRight = right;
        const auto readDq = readFlydslSdpaBwdDqLaunchInputs(
            {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_DISPATCH_SYMBOL_V1),
             flydslSdpaBwdDqLaunchValues(dq)});
        EXPECT_EQ(readDq.problem.windowLeft, left);
        EXPECT_EQ(readDq.problem.windowRight, right);

        auto merged = sample::mergedInputs();
        merged.problem.windowLeft = left;
        merged.problem.windowRight = right;
        const auto readMerged = readFlydslSdpaBwdMergedLaunchInputs(
            {std::string(FLYDSL_SDPA_BWD_MERGED_DISPATCH_SYMBOL_V1),
             flydslSdpaBwdMergedLaunchValues(merged)});
        EXPECT_EQ(readMerged.problem.windowLeft, left);
        EXPECT_EQ(readMerged.problem.windowRight, right);
    }
}

// One row edits one value of a sample so that exactly one check of the shared reader refuses
// it. `name` and `expectation` are the two parts of the refusal message.
struct BwdReadRefusalRow
{
    std::string label;
    std::function<void(MetadataValues&)> edit;
    std::string name;
    std::string expectation;
};

// The edit that makes the sample's seed a device seed: the pass-by-value bindings go, the two
// tensor uids stay.
void makeSeedADeviceSeed(MetadataValues& values)
{
    values["seed_form"] = std::string("device");
    for(const char* name : {"seed.data_type",
                            "seed.user_supplied",
                            "offset.data_type",
                            "offset.user_supplied",
                            "offset.baked"})
    {
        values.erase(name);
    }
}

// The edit that gives the sample no seed: dropout stays on, the seed form and width go.
void dropTheSeed(MetadataValues& values)
{
    values["seed_form"] = std::string("none");
    values["seed_width"] = std::string("none");
    for(const char* name : {"seed.uid",
                            "seed.data_type",
                            "seed.user_supplied",
                            "offset.uid",
                            "offset.data_type",
                            "offset.user_supplied",
                            "offset.baked"})
    {
        values.erase(name);
    }
}

// One reader of a SDPA backward contract, with a sample of the values it reads.
struct BwdReader
{
    std::string label;
    std::string contract;
    MetadataValues valid;
    std::function<void(const SavedLaunchInputs&)> read;
    /// The values the contract has beyond the shared ones.
    std::vector<std::string> rowValues;
    /// The `grid` spellings the contract accepts; empty for a contract without a grid.
    std::vector<std::string> grids;
    /// The relation the contract requires between the value heads and the key heads.
    enum class ValueHeads
    {
        ANY,
        EQUAL,
        DIFFERENT
    } valueHeads
        = ValueHeads::EQUAL;
};

template <typename TReader>
BwdReader bwdReader(std::string label,
                    std::string_view contract,
                    MetadataValues valid,
                    TReader read,
                    std::vector<std::string> rowValues,
                    std::vector<std::string> grids,
                    BwdReader::ValueHeads valueHeads = BwdReader::ValueHeads::EQUAL)
{
    return BwdReader{std::move(label),
                     std::string(contract),
                     std::move(valid),
                     [read](const SavedLaunchInputs& inputs) { static_cast<void>(read(inputs)); },
                     std::move(rowValues),
                     std::move(grids),
                     valueHeads};
}

// Every reader of the nine contracts, each with a valid sample of its own.
const std::vector<BwdReader>& bwdReaders()
{
    using Heads = BwdReader::ValueHeads;
    const std::vector<std::string> dqRow{
        "head_dim", "block_threads", "block_m", "grid", "dsink.uid"};
    const std::vector<std::string> dkdvRow{
        "head_dim", "block_threads", "block_kv", "grid", "dsink.uid"};
    const std::vector<std::string> mergedRow{"head_dim", "block_threads", "block_kv", "block_m"};
    const std::vector<std::string> dqGrids{"qheads_by_qblocks_by_seqs"};
    const std::vector<std::string> dkdvGrids{"kheads_by_kvblocks_by_seqs",
                                             "kvblocks_by_kheads_by_seqs"};
    static const std::vector<BwdReader> s_readers{
        bwdReader("prep",
                  FLYDSL_SDPA_BWD_SPLIT_PREP_DISPATCH_SYMBOL_V1,
                  sample::withRow(sample::prepRowValues()),
                  &readFlydslSdpaBwdPrepLaunchInputs,
                  {"head_dim", "grid"},
                  {"qblocks_by_heads_by_seqs"},
                  Heads::ANY),
        bwdReader("prep_sink",
                  FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V1,
                  sample::withRow(prepSinkRowValues()),
                  &readFlydslSdpaBwdPrepSinkLaunchInputs,
                  {"head_dim", "grid", "sink.uid", "dsink.uid"},
                  {"qblocks_by_heads_by_seqs"},
                  Heads::ANY),
        bwdReader("dkdv",
                  FLYDSL_SDPA_BWD_SPLIT_DKDV_DISPATCH_SYMBOL_V1,
                  sample::withRow(sample::dkdvRowValues()),
                  &readFlydslSdpaBwdDkdvLaunchInputs,
                  dkdvRow,
                  dkdvGrids),
        bwdReader("dkdv_u2",
                  FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_DISPATCH_SYMBOL_V1,
                  sample::u2WithRow(sample::dkdvRowValues()),
                  &readFlydslSdpaBwdDkdvU2LaunchInputs,
                  dkdvRow,
                  dkdvGrids,
                  Heads::DIFFERENT),
        bwdReader("dq",
                  FLYDSL_SDPA_BWD_SPLIT_DQ_DISPATCH_SYMBOL_V1,
                  sample::withRow(sample::dqRowValues()),
                  &readFlydslSdpaBwdDqLaunchInputs,
                  dqRow,
                  dqGrids),
        bwdReader("dq_reduce",
                  FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1,
                  sample::withRow(sample::dqRowValues()),
                  &readFlydslSdpaBwdDqReduceLaunchInputs,
                  dqRow,
                  dqGrids),
        bwdReader("dq_u2",
                  FLYDSL_SDPA_BWD_SPLIT_DQ_U2_DISPATCH_SYMBOL_V1,
                  sample::u2WithRow(sample::dqRowValues()),
                  &readFlydslSdpaBwdDqU2LaunchInputs,
                  dqRow,
                  dqGrids,
                  Heads::DIFFERENT),
        bwdReader("merged",
                  FLYDSL_SDPA_BWD_MERGED_DISPATCH_SYMBOL_V1,
                  sample::withRow(sample::mergedRowValues()),
                  &readFlydslSdpaBwdMergedLaunchInputs,
                  mergedRow,
                  {}),
        bwdReader("merged_reduce",
                  FLYDSL_SDPA_BWD_MERGED_REDUCE_DISPATCH_SYMBOL_V1,
                  sample::withRow(sample::mergedRowValues()),
                  &readFlydslSdpaBwdMergedReduceLaunchInputs,
                  mergedRow,
                  {})};
    return s_readers;
}

const BwdReader& bwdReader(std::string_view label)
{
    const auto& readers = bwdReaders();
    return *std::find_if(readers.begin(), readers.end(), [&](const BwdReader& reader) {
        return reader.label == label;
    });
}

// Expects @p reader to refuse @p edit of its sample, naming @p name and saying @p expectation.
void expectBwdReaderRefuses(const BwdReader& reader,
                            const std::function<void(MetadataValues&)>& edit,
                            const std::string& name,
                            const std::string& expectation)
{
    MetadataValues edited = reader.valid;
    edit(edited);
    const SavedLaunchInputs inputs{reader.contract, edited};
    expectReadRefusal(reader.read, inputs, name);
    expectReadRefusal(reader.read, inputs, expectation);
}

// Expects @p reader to accept @p edit of its sample.
void expectBwdReaderAccepts(const BwdReader& reader,
                            const std::function<void(MetadataValues&)>& edit)
{
    MetadataValues edited = reader.valid;
    edit(edited);
    const SavedLaunchInputs inputs{reader.contract, edited};
    EXPECT_NO_THROW(reader.read(inputs));
}

// The shared checks, run against the five readers whose sample is the shared problem. The
// values of one reader's own row are refused by EachReaderRefusesEachRowValueOutsideItsContract.
TEST(TestPackLaunchValues, EachReaderRefusesEachValueOutsideTheSharedContract)
{
    const std::string seedRule
        = "must be set exactly when dropout_p is above 0, with a seed width, and the plan holds ";
    const std::string lengthRule = "must be both length uids set with padding_mask and neither "
                                   "without it, and the plan holds ";

    const std::vector<BwdReadRefusalRow> rows{
        {"an element width of 3",
         [](MetadataValues& v) { v["element_bytes"] = int64_t{3}; },
         "launch value 'element_bytes'",
         "must be 2 or 4, and the plan holds 3"},
        {"kv heads that do not divide the heads",
         [](MetadataValues& v) { v["num_kv_heads"] = int64_t{3}; },
         "launch value 'num_kv_heads'",
         "must be a divisor of num_heads (8), and the plan holds 3"},
        {"a padding mask without a length uid",
         [](MetadataValues& v) { v["seq_len_q.uid"] = flydsl_sdpa_bwd::NO_UID; },
         "launch value 'seq_len_q.uid'",
         lengthRule + "-1 and 62"},
        {"length uids without a padding mask",
         [](MetadataValues& v) { v["padding_mask"] = false; },
         "launch value 'seq_len_q.uid'",
         lengthRule + "61 and 62"},
        {"a dbias uid without a bias",
         [](MetadataValues& v) { v["bias.uid"] = flydsl_sdpa_bwd::NO_UID; },
         "launch value 'dbias.uid'",
         "must be unset when there is no bias, and the plan holds 72"},
        {"a dropout probability of 1",
         [](MetadataValues& v) { v["dropout_p"] = 1.0; },
         "launch value 'dropout_p'",
         "must be in [0, 1), and the plan holds 1.000000"},
        {"a seed form without dropout",
         [](MetadataValues& v) { v["dropout_p"] = 0.0; },
         "launch value 'seed_form'",
         seedRule + "pass_by_value with width int64"},
        {"a seed form without a seed width",
         [](MetadataValues& v) { v["seed_width"] = std::string("none"); },
         "launch value 'seed_form'",
         seedRule + "pass_by_value with width none"},
        {"dropout without a seed form",
         dropTheSeed,
         "launch value 'seed_form'",
         seedRule + "none with width none"},
        {"a seed that is not the seed width",
         [](MetadataValues& v) { v["seed.data_type"] = std::string("INT32"); },
         "launch value 'seed.data_type'",
         "must be INT64, and the plan holds INT32"},
        {"an offset that is not the seed width",
         [](MetadataValues& v) { v["offset.data_type"] = std::string("INT32"); },
         "launch value 'offset.data_type'",
         "must be INT64, and the plan holds INT32"},
        {"a 32-bit seed width over a 64-bit seed",
         [](MetadataValues& v) { v["seed_width"] = std::string("int32"); },
         "launch value 'seed.data_type'",
         "must be INT32, and the plan holds INT64"},
        {"a device seed without a seed uid",
         [](MetadataValues& v) {
             makeSeedADeviceSeed(v);
             v["seed.uid"] = flydsl_sdpa_bwd::NO_UID;
         },
         "launch value 'seed.uid'",
         "must be a tensor uid, and the plan holds unset"},
        {"a device seed without an offset uid",
         [](MetadataValues& v) {
             makeSeedADeviceSeed(v);
             v["offset.uid"] = flydsl_sdpa_bwd::NO_UID;
         },
         "launch value 'seed.uid'",
         "must be a tensor uid, and the plan holds unset"},
        {"an unknown scale source",
         [](MetadataValues& v) { v["scale_source"] = std::string("bogus"); },
         "launch value 'scale_source'",
         "must be one of 'value' 'tensor', and the plan holds 'bogus'"},
        {"an unknown seed form",
         [](MetadataValues& v) { v["seed_form"] = std::string("bogus"); },
         "launch value 'seed_form'",
         "must be one of 'none' 'device' 'pass_by_value', and the plan holds 'bogus'"},
        {"an unknown seed width",
         [](MetadataValues& v) { v["seed_width"] = std::string("bogus"); },
         "launch value 'seed_width'",
         "must be one of 'none' 'int32' 'int64', and the plan holds 'bogus'"},
        {"a ragged offset uid below the unset sentinel",
         [](MetadataValues& v) { v["q.ragged_offset_uid"] = int64_t{-2}; },
         "launch value 'q.ragged_offset_uid'",
         "must be int in [-1, 9223372036854775807], and the plan holds -2"},
        {"a negative ragged offset multiplier",
         [](MetadataValues& v) { v["q.ragged_offset_multiplier"] = int64_t{-1}; },
         "launch value 'q.ragged_offset_multiplier'",
         "must be int in [0, 9223372036854775807], and the plan holds -1"},
        {"a ragged offset uid with a zero multiplier",
         [](MetadataValues& v) { v["k.ragged_offset_multiplier"] = int64_t{0}; },
         "launch value 'k.ragged_offset_multiplier'",
         "must be at least 1 beside a ragged offset uid, and the plan holds 0"},
        {"a ragged offset multiplier without a uid",
         [](MetadataValues& v) { v["v.ragged_offset_multiplier"] = int64_t{2}; },
         "launch value 'v.ragged_offset_multiplier'",
         "must be 0 without a ragged offset uid, and the plan holds 2"},
        {"a ragged offset without a padding mask",
         [](MetadataValues& v) {
             v["padding_mask"] = false;
             v["seq_len_q.uid"] = flydsl_sdpa_bwd::NO_UID;
             v["seq_len_kv.uid"] = flydsl_sdpa_bwd::NO_UID;
         },
         "launch value 'q.ragged_offset_uid'",
         "must be unset without padding_mask, and the plan holds 301"},
        {"a ragged tensor with a batch stride",
         [](MetadataValues& v) { v["o.stride_batch"] = int64_t{5}; },
         "launch value 'o.stride_batch'",
         "must be 0 on a ragged tensor, and the plan holds 5"},
        {"ragged stats with a batch stride",
         [](MetadataValues& v) { v["stats.stride_batch"] = int64_t{4}; },
         "launch value 'stats.stride_batch'",
         "must be 0 on a ragged tensor, and the plan holds 4"},
        {"a negative stats stride",
         [](MetadataValues& v) { v["stats.stride_head"] = int64_t{-1}; },
         "launch value 'stats.stride_head'",
         "must be int in [0, 9223372036854775807], and the plan holds -1"},
        {"ragged stats beside a dense Q",
         [](MetadataValues& v) {
             v["q.ragged_offset_uid"] = flydsl_sdpa_bwd::NO_UID;
             v["q.ragged_offset_multiplier"] = int64_t{0};
         },
         "launch value 'stats.ragged_offset_uid'",
         "must be set exactly when q.ragged_offset_uid is, and the plan holds 309"},
        {"dense stats beside a ragged Q",
         [](MetadataValues& v) {
             v["stats.ragged_offset_uid"] = flydsl_sdpa_bwd::NO_UID;
             v["stats.ragged_offset_multiplier"] = int64_t{0};
         },
         "launch value 'stats.ragged_offset_uid'",
         "must be set exactly when q.ragged_offset_uid is, and the plan holds -1"},
        {"a left window bound below the unbounded sentinel",
         [](MetadataValues& v) { v["window_left"] = int64_t{-2}; },
         "launch value 'window_left'",
         "must be int in [-1, 9223372036854775807], and the plan holds -2"},
        {"a right window bound below the unbounded sentinel",
         [](MetadataValues& v) { v["window_right"] = int64_t{-2}; },
         "launch value 'window_right'",
         "must be int in [-1, 9223372036854775807], and the plan holds -2"},
        {"a left window bound of 0, which the matcher declines",
         [](MetadataValues& v) { v["window_left"] = int64_t{0}; },
         "launch value 'window_left'",
         "must be -1 or at least 1, and the plan holds 0"},
        {"a device seed of 32 bits, which the matcher declines",
         [](MetadataValues& v) {
             makeSeedADeviceSeed(v);
             v["seed_width"] = std::string("int32");
         },
         "launch value 'seed_width'",
         "must be int64 beside a device seed (the kernels read 8 bytes there), and the plan "
         "holds int32"},
        {"a bias width of 3",
         [](MetadataValues& v) { v["bias_element_bytes"] = int64_t{3}; },
         "launch value 'bias_element_bytes'",
         "must be 2 or 4, and the plan holds 3"},
        {"a bias width above 4",
         [](MetadataValues& v) { v["bias_element_bytes"] = int64_t{5}; },
         "launch value 'bias_element_bytes'",
         "must be int in [2, 4], and the plan holds 5"},
        {"a bias width of 4 without a bias",
         [](MetadataValues& v) {
             v["bias.uid"] = flydsl_sdpa_bwd::NO_UID;
             v["dbias.uid"] = flydsl_sdpa_bwd::NO_UID;
         },
         "launch value 'bias_element_bytes'",
         "must be equal to element_bytes (2) when there is no bias, and the plan holds 4"},
        {"a 16-bit bias beside 4-byte data",
         [](MetadataValues& v) {
             v["element_bytes"] = int64_t{4};
             v["bias_element_bytes"] = int64_t{2};
         },
         "launch value 'bias_element_bytes'",
         "must be 4 beside 4-byte data, and the plan holds 2"},
        {"no value heads",
         [](MetadataValues& v) { v["num_v_heads"] = int64_t{0}; },
         "launch value 'num_v_heads'",
         "must be int in [1, 2147483647], and the plan holds 0"},
        {"value heads that do not divide the heads",
         [](MetadataValues& v) { v["num_v_heads"] = int64_t{3}; },
         "launch value 'num_v_heads'",
         "must be a divisor of num_heads (8), and the plan holds 3"},
        {"an extent beyond INT32_MAX",
         [](MetadataValues& v) { v["batch"] = int64_t{2147483648}; },
         "launch value 'batch'",
         "must be int in [1, 2147483647], and the plan holds 2147483648"},
        {"a Q/K head dim of 0",
         [](MetadataValues& v) { v["head_dim_qk"] = int64_t{0}; },
         "launch value 'head_dim_qk'",
         "must be int in [1, 512], and the plan holds 0"},
        {"a Q/K head dim above 512",
         [](MetadataValues& v) { v["head_dim_qk"] = int64_t{513}; },
         "launch value 'head_dim_qk'",
         "must be int in [1, 512], and the plan holds 513"},
        {"a V head dim of 0",
         [](MetadataValues& v) { v["head_dim_v"] = int64_t{0}; },
         "launch value 'head_dim_v'",
         "must be int in [1, 512], and the plan holds 0"},
        {"a V head dim above 512",
         [](MetadataValues& v) { v["head_dim_v"] = int64_t{513}; },
         "launch value 'head_dim_v'",
         "must be int in [1, 512], and the plan holds 513"},
        {"a scale above 2^20",
         [](MetadataValues& v) { v["scale_value"] = 1048577.0; },
         "launch value 'scale_value'",
         "must be a double that a float holds exactly, in [-1048576.000000, 1048576.000000], and "
         "the plan holds 1048577.000000"},
        {"a scale no float holds",
         [](MetadataValues& v) { v["scale_value"] = 0.1; },
         "launch value 'scale_value'",
         "must be a double that a float holds exactly, in [-1048576.000000, 1048576.000000], and "
         "the plan holds 0.100000"},
        {"a diagonal offset above INT32_MAX",
         [](MetadataValues& v) { v["diagonal_offset"] = int64_t{2147483648}; },
         "launch value 'diagonal_offset'",
         "must be int in [-2147483647, 2147483647], and the plan holds 2147483648"},
        {"a diagonal offset below -INT32_MAX",
         [](MetadataValues& v) { v["diagonal_offset"] = int64_t{-2147483648}; },
         "launch value 'diagonal_offset'",
         "must be int in [-2147483647, 2147483647], and the plan holds -2147483648"},
        {"a dropout probability below 0",
         [](MetadataValues& v) { v["dropout_p"] = -0.5; },
         "launch value 'dropout_p'",
         "must be a double that a float holds exactly, in [0.000000, 1.000000], and the plan "
         "holds -0.500000"},
        {"a dropout probability no float holds",
         [](MetadataValues& v) { v["dropout_p"] = 0.1; },
         "launch value 'dropout_p'",
         "must be a double that a float holds exactly, in [0.000000, 1.000000], and the plan "
         "holds 0.100000"},
        {"a negative stride on the first strided tensor",
         [](MetadataValues& v) { v["q.stride_head"] = int64_t{-1}; },
         "launch value 'q.stride_head'",
         "must be int in [0, 9223372036854775807], and the plan holds -1"},
        {"a negative stride on the last strided tensor",
         [](MetadataValues& v) { v["dv.stride_seq"] = int64_t{-1}; },
         "launch value 'dv.stride_seq'",
         "must be int in [0, 9223372036854775807], and the plan holds -1"}};

    // The sample of every one of these readers is the shared problem, so every row applies to
    // each of them: the shared checks are one function, and a reader that stopped calling it
    // would show here.
    for(const char* label : {"prep", "prep_sink", "dkdv", "dq", "dq_reduce"})
    {
        const auto& reader = bwdReader(label);
        for(const auto& row : rows)
        {
            SCOPED_TRACE(std::string(label) + ": " + row.label);
            expectBwdReaderRefuses(reader, row.edit, row.name, row.expectation);
        }
    }
}

// The values a contract has beyond the shared ones, refused one reader at a time: a head dim of
// 0 or above 512, a block of 0 threads or more than a block holds, a tile of 0 rows or beyond
// INT32_MAX, a grid spelling of another launch, a grid on a contract that has none, and the
// value heads of another handler.
TEST(TestPackLaunchValues, EachReaderRefusesEachRowValueOutsideItsContract)
{
    const auto has = [](const BwdReader& reader, const char* value) {
        return std::find(reader.rowValues.begin(), reader.rowValues.end(), value)
               != reader.rowValues.end();
    };
    const auto set = [](const char* name, int64_t value) {
        return [=](MetadataValues& v) { v[name] = value; };
    };
    const std::string threads = "must be int in [1, 1024], and the plan holds ";
    const std::string rows = "must be int in [1, 2147483647], and the plan holds ";

    for(const auto& reader : bwdReaders())
    {
        SCOPED_TRACE(reader.label);
        EXPECT_TRUE(has(reader, "head_dim"));
        expectBwdReaderRefuses(reader,
                               set("head_dim", 0),
                               "launch value 'head_dim'",
                               "must be int in [1, 512], and the plan holds 0");
        expectBwdReaderRefuses(reader,
                               set("head_dim", 513),
                               "launch value 'head_dim'",
                               "must be int in [1, 512], and the plan holds 513");
        if(has(reader, "block_threads"))
        {
            expectBwdReaderRefuses(
                reader, set("block_threads", 0), "launch value 'block_threads'", threads + "0");
            expectBwdReaderRefuses(reader,
                                   set("block_threads", 1025),
                                   "launch value 'block_threads'",
                                   threads + "1025");
        }
        for(const char* tile : {"block_kv", "block_m"})
        {
            if(has(reader, tile))
            {
                const std::string name = std::string("launch value '") + tile + "'";
                expectBwdReaderRefuses(reader, set(tile, 0), name, rows + "0");
                expectBwdReaderRefuses(reader, set(tile, 2147483648), name, rows + "2147483648");
            }
        }
        if(reader.grids.empty())
        {
            expectBwdReaderRefuses(
                reader,
                [](MetadataValues& v) { v["grid"] = std::string("qheads_by_qblocks_by_seqs"); },
                "launch value 'grid'",
                "is not part of the contract");
        }
        else
        {
            // The spelling of a launch this contract is not: the prep grid for the others, a dq
            // grid for the two prep contracts.
            const bool prep = reader.label == "prep" || reader.label == "prep_sink";
            const std::string other
                = prep ? "qheads_by_qblocks_by_seqs" : "qblocks_by_heads_by_seqs";
            std::string accepted;
            for(const auto& grid : reader.grids)
            {
                accepted += (accepted.empty() ? "'" : " '") + grid + "'";
            }
            std::string message = "must be one of ";
            message.append(accepted).append(", and the plan holds '").append(other).append("'");
            expectBwdReaderRefuses(
                reader,
                [&](MetadataValues& v) { v["grid"] = other; },
                "launch value 'grid'",
                message);
        }
    }

    // The value heads: a contract of `Hk == Hv` refuses other value heads, a `u2` contract
    // refuses equal ones, and the two prep contracts serve either.
    for(const auto& reader : bwdReaders())
    {
        SCOPED_TRACE(reader.label);
        switch(reader.valueHeads)
        {
        case BwdReader::ValueHeads::EQUAL:
            expectBwdReaderRefuses(reader,
                                   set("num_v_heads", 2),
                                   "launch value 'num_v_heads'",
                                   "must be equal to num_kv_heads (4) for this contract, and the "
                                   "plan holds 2");
            break;
        case BwdReader::ValueHeads::DIFFERENT:
            expectBwdReaderRefuses(reader,
                                   set("num_v_heads", 4),
                                   "launch value 'num_v_heads'",
                                   "must be different from num_kv_heads for this contract, and "
                                   "the plan holds 4");
            break;
        case BwdReader::ValueHeads::ANY:
        default:
        {
            // The contract's own row over the u2 problem.
            MetadataValues row;
            for(const auto& name : reader.rowValues)
            {
                row[name] = reader.valid.at(name);
            }
            EXPECT_NO_THROW(reader.read({reader.contract, sample::u2WithRow(row)}));
            EXPECT_NO_THROW(reader.read({reader.contract, reader.valid}));
            break;
        }
        }
    }
}

// The sink twin reads its sink and dSink uids, each a tensor uid; the plain prep contract holds
// neither, so a twin's values never restore as a plain prep that drops the dSink.
TEST(TestPackLaunchValues, PrepSinkRequiresTheSinkAndDsinkUidsAndPrepRefusesThem)
{
    const auto& prepSink = bwdReader("prep_sink");
    const auto& prep = bwdReader("prep");
    for(const char* name : {"sink.uid", "dsink.uid"})
    {
        SCOPED_TRACE(name);
        const std::string value = std::string("launch value '") + name + "'";
        expectBwdReaderRefuses(
            prepSink,
            [=](MetadataValues& v) { v[name] = flydsl_sdpa_bwd::NO_UID; },
            value,
            "must be a tensor uid, and the plan holds unset");
        expectBwdReaderRefuses(
            prepSink,
            [=](MetadataValues& v) { v.erase(name); },
            "needs " + value,
            "(int in [-9223372036854775808, 9223372036854775807]), and the plan has none");
        expectBwdReaderRefuses(
            prep,
            [=](MetadataValues& v) { v[name] = int64_t{401}; },
            value,
            "is not part of the contract of dispatch "
            "'hipkernel.flydsl_sdpa_bwd_split.prep.dispatch.v1'");
    }
}

// The split dkdv and dq stages share the prep stage's workspace, whose layout holds the dSink
// term when the graph has a dSink, so each of their contracts saves the dSink uid (-1 without
// one) and its reader requires it. The plain prep contract and the merged contracts hold none.
TEST(TestPackLaunchValues, SplitDkdvAndDqContractsRequireTheDsinkUidAndPrepAndMergedRefuseIt)
{
    const std::string value = "launch value 'dsink.uid'";
    const std::vector<std::pair<std::string, std::function<int64_t(const SavedLaunchInputs&)>>>
        splitReaders{{"dkdv",
                      [](const SavedLaunchInputs& in) {
                          return readFlydslSdpaBwdDkdvLaunchInputs(in).problem.dsinkUid;
                      }},
                     {"dkdv_u2",
                      [](const SavedLaunchInputs& in) {
                          return readFlydslSdpaBwdDkdvU2LaunchInputs(in).problem.dsinkUid;
                      }},
                     {"dq",
                      [](const SavedLaunchInputs& in) {
                          return readFlydslSdpaBwdDqLaunchInputs(in).problem.dsinkUid;
                      }},
                     {"dq_reduce",
                      [](const SavedLaunchInputs& in) {
                          return readFlydslSdpaBwdDqReduceLaunchInputs(in).problem.dsinkUid;
                      }},
                     {"dq_u2", [](const SavedLaunchInputs& in) {
                          return readFlydslSdpaBwdDqU2LaunchInputs(in).problem.dsinkUid;
                      }}};
    for(const auto& [label, readDsink] : splitReaders)
    {
        SCOPED_TRACE(label);
        const auto& reader = bwdReader(label);
        expectBwdReaderRefuses(
            reader,
            [](MetadataValues& v) { v.erase("dsink.uid"); },
            "needs " + value,
            "(int in [-9223372036854775808, 9223372036854775807]), and the plan has none");
        expectBwdReaderRefuses(
            reader,
            [](MetadataValues& v) { v["dsink.uid"] = std::string("402"); },
            value,
            "must be int in [-9223372036854775808, 9223372036854775807], and the plan holds "
            "string");
        for(const int64_t uid : {flydsl_sdpa_bwd::NO_UID, SAMPLE_DSINK_UID})
        {
            SCOPED_TRACE(uid);
            MetadataValues values = reader.valid;
            values["dsink.uid"] = uid;
            EXPECT_EQ(readDsink({reader.contract, values}), uid);
        }
    }

    for(const char* label : {"prep", "merged", "merged_reduce"})
    {
        SCOPED_TRACE(label);
        const auto& reader = bwdReader(label);
        for(const int64_t uid : {flydsl_sdpa_bwd::NO_UID, SAMPLE_DSINK_UID})
        {
            SCOPED_TRACE(uid);
            expectBwdReaderRefuses(
                reader,
                [=](MetadataValues& v) { v["dsink.uid"] = uid; },
                value,
                "is not part of the contract of dispatch '" + reader.contract + "'");
        }
    }

    // Every split dkdv and dq writer saves the problem's dSink; the merged writer saves none.
    auto dkdv = sample::dkdvInputs();
    dkdv.problem.dsinkUid = SAMPLE_DSINK_UID;
    auto dkdvU2 = sample::dkdvU2Inputs();
    dkdvU2.problem.dsinkUid = SAMPLE_DSINK_UID;
    auto dq = sample::dqInputs();
    dq.problem.dsinkUid = SAMPLE_DSINK_UID;
    auto dqU2 = sample::dqU2Inputs();
    dqU2.problem.dsinkUid = SAMPLE_DSINK_UID;
    for(const auto& values : {flydslSdpaBwdDkdvLaunchValues(dkdv),
                              flydslSdpaBwdDkdvLaunchValues(dkdvU2),
                              flydslSdpaBwdDqLaunchValues(dq),
                              flydslSdpaBwdDqLaunchValues(dqU2)})
    {
        const auto saved = values.find("dsink.uid");
        ASSERT_NE(saved, values.end());
        ASSERT_TRUE(std::holds_alternative<int64_t>(saved->second));
        EXPECT_EQ(std::get<int64_t>(saved->second), SAMPLE_DSINK_UID);
    }
    auto merged = sample::mergedInputs();
    merged.problem.dsinkUid = SAMPLE_DSINK_UID;
    EXPECT_EQ(flydslSdpaBwdMergedLaunchValues(merged).count("dsink.uid"), 0U);
}

// A value exactly at a limit of its range reads back, beside the rows that refuse the value one
// step beyond it.
TEST(TestPackLaunchValues, EachReaderAcceptsEachRowValueAtItsLimit)
{
    const auto set = [](const char* name, int64_t value) {
        return [=](MetadataValues& v) { v[name] = value; };
    };
    for(const auto& reader : bwdReaders())
    {
        SCOPED_TRACE(reader.label);
        for(const int64_t headDim : {int64_t{1}, int64_t{512}})
        {
            expectBwdReaderAccepts(reader, set("head_dim", headDim));
        }
        for(const char* name : {"block_threads", "block_kv", "block_m"})
        {
            if(std::find(reader.rowValues.begin(), reader.rowValues.end(), name)
               == reader.rowValues.end())
            {
                continue;
            }
            const int64_t largest = std::string(name) == "block_threads" ? 1024 : 2147483647;
            for(const int64_t value : {int64_t{1}, largest})
            {
                SCOPED_TRACE(std::string(name) + " " + std::to_string(value));
                expectBwdReaderAccepts(reader, set(name, value));
            }
        }
        for(const auto& grid : reader.grids)
        {
            SCOPED_TRACE(grid);
            expectBwdReaderAccepts(reader, [&](MetadataValues& v) { v["grid"] = grid; });
        }
    }
}

// A shared value exactly at a limit of its range reads back into its own member of the problem.
TEST(TestPackLaunchValues, TheSharedReaderAcceptsEachValueAtItsLimit)
{
    constexpr int64_t INT32_MAX_VALUE = 2147483647;
    constexpr int64_t INT64_MAX_VALUE = std::numeric_limits<int64_t>::max();
    const auto& reader = bwdReader("dq_reduce");

    struct Row
    {
        std::string label;
        std::function<void(MetadataValues&)> edit;
        std::function<void(const flydsl_sdpa_bwd::SdpaBwdProblem&)> check;
    };
    const std::vector<Row> rows{
        {"a batch of INT32_MAX",
         [&](MetadataValues& v) { v["batch"] = INT32_MAX_VALUE; },
         [&](const auto& p) { EXPECT_EQ(p.batch, INT32_MAX_VALUE); }},
        {"a Q length of INT32_MAX",
         [&](MetadataValues& v) { v["seqlen_q"] = INT32_MAX_VALUE; },
         [&](const auto& p) { EXPECT_EQ(p.seqLenQ, INT32_MAX_VALUE); }},
        {"a K length of INT32_MAX",
         [&](MetadataValues& v) { v["seqlen_kv"] = INT32_MAX_VALUE; },
         [&](const auto& p) { EXPECT_EQ(p.seqLenKv, INT32_MAX_VALUE); }},
        {"head dims of 512",
         [](MetadataValues& v) {
             v["head_dim_qk"] = int64_t{512};
             v["head_dim_v"] = int64_t{512};
         },
         [](const auto& p) {
             EXPECT_EQ(p.headDimQk, 512);
             EXPECT_EQ(p.headDimV, 512);
         }},
        {"head dims of 1",
         [](MetadataValues& v) {
             v["head_dim_qk"] = int64_t{1};
             v["head_dim_v"] = int64_t{1};
         },
         [](const auto& p) {
             EXPECT_EQ(p.headDimQk, 1);
             EXPECT_EQ(p.headDimV, 1);
         }},
        {"4-byte data and bias",
         [](MetadataValues& v) {
             v["element_bytes"] = int64_t{4};
             v["bias_element_bytes"] = int64_t{4};
             v["num_v_heads"] = int64_t{4};
         },
         [](const auto& p) {
             EXPECT_EQ(p.elementBytes, 4U);
             EXPECT_EQ(p.biasElementBytes, 4U);
         }},
        {"a scale of 2^20",
         [](MetadataValues& v) { v["scale_value"] = 1048576.0; },
         [](const auto& p) { EXPECT_EQ(p.scaleValue, 1048576.0F); }},
        {"a scale of -2^20",
         [](MetadataValues& v) { v["scale_value"] = -1048576.0; },
         [](const auto& p) { EXPECT_EQ(p.scaleValue, -1048576.0F); }},
        {"a diagonal offset of INT32_MAX",
         [&](MetadataValues& v) { v["diagonal_offset"] = INT32_MAX_VALUE; },
         [&](const auto& p) { EXPECT_EQ(p.diagonalOffset, INT32_MAX_VALUE); }},
        {"a diagonal offset of -INT32_MAX",
         [&](MetadataValues& v) { v["diagonal_offset"] = -INT32_MAX_VALUE; },
         [&](const auto& p) { EXPECT_EQ(p.diagonalOffset, -INT32_MAX_VALUE); }},
        {"the largest dropout probability below 1",
         [](MetadataValues& v) { v["dropout_p"] = 1.0 - 1.0 / 16777216.0; },
         [](const auto& p) { EXPECT_LT(p.dropoutP, 1.0F); }},
        {"strides of 0",
         [](MetadataValues& v) {
             v["q.stride_head"] = int64_t{0};
             v["dv.stride_seq"] = int64_t{0};
         },
         [](const auto& p) {
             EXPECT_EQ(p.q.head, 0);
             EXPECT_EQ(p.dV.seq, 0);
         }},
        {"strides of INT64_MAX",
         [&](MetadataValues& v) {
             v["q.stride_head"] = INT64_MAX_VALUE;
             v["dv.stride_seq"] = INT64_MAX_VALUE;
         },
         [&](const auto& p) {
             EXPECT_EQ(p.q.head, INT64_MAX_VALUE);
             EXPECT_EQ(p.dV.seq, INT64_MAX_VALUE);
         }}};
    for(const auto& row : rows)
    {
        SCOPED_TRACE(row.label);
        MetadataValues edited = reader.valid;
        row.edit(edited);
        const auto read = readFlydslSdpaBwdDqReduceLaunchInputs({reader.contract, edited});
        row.check(read.problem);
    }
}

// A launch that holds no scalar for a pass-by-value operand cannot be saved: the handler has a
// defect, so the refusal is an internal error and not a load refusal.
TEST(TestPackLaunchValues, SplitDqRefusesToWriteAPassByValueOperandTheLaunchHoldsNoScalarFor)
{
    const std::string scaleWhy = "cannot save the SDPA backward launch: the scale is a tensor and "
                                 "the launch holds no scalar for it";
    const std::string seedWhy = "cannot save the SDPA backward launch: the seed is pass-by-value "
                                "and the launch holds no scalar for it";

    auto noScale = sample::dqInputs();
    noScale.scalars.scale.reset();
    serialization::expectPluginInternalError(
        [&]() { static_cast<void>(flydslSdpaBwdDqLaunchValues(noScale)); }, scaleWhy);

    auto noSeed = sample::dqInputs();
    noSeed.scalars.seed.reset();
    serialization::expectPluginInternalError(
        [&]() { static_cast<void>(flydslSdpaBwdDqLaunchValues(noSeed)); }, seedWhy);

    auto noOffset = sample::dqInputs();
    noOffset.scalars.offset.reset();
    serialization::expectPluginInternalError(
        [&]() { static_cast<void>(flydslSdpaBwdDqLaunchValues(noOffset)); }, seedWhy);
}

TEST(TestPackLaunchValues, SplitPrepSinkV2ValuesMatchTheV2Contract)
{
    auto launch = sample::prepInputs();
    launch.problem.sinkUid = SAMPLE_SINK_UID;
    launch.problem.dsinkUid = SAMPLE_DSINK_UID;
    launch.problem.sinkDtype = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;

    const MetadataValues values = flydslSdpaBwdPrepSinkV2LaunchValues(launch);
    auto expectedRow = prepSinkRowValues();
    expectedRow["sink_element_bytes"] = int64_t{4};
    EXPECT_EQ(values, sample::withRow(expectedRow));
    EXPECT_EQ(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2,
              "hipkernel.flydsl_sdpa_bwd_split.prep_sink.dispatch.v2");

    const auto readF32 = readFlydslSdpaBwdPrepSinkV2LaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2), values});
    EXPECT_EQ(readF32.problem.sinkDtype, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
    EXPECT_EQ(readF32.problem.sinkUid, SAMPLE_SINK_UID);
    EXPECT_EQ(readF32.problem.dsinkUid, SAMPLE_DSINK_UID);

    launch.problem.sinkDtype = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
    const auto values16 = flydslSdpaBwdPrepSinkV2LaunchValues(launch);
    const auto read16 = readFlydslSdpaBwdPrepSinkV2LaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2), values16});
    EXPECT_EQ(read16.problem.sinkDtype, hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET);
}

TEST(TestPackLaunchValues, SplitPrepSinkV2RefusesInvalidSinkElementBytesAndKeys)
{
    auto base = sample::withRow(prepSinkRowValues());
    base["sink_element_bytes"] = int64_t{2};

    for(const int64_t badBytes : {int64_t{1}, int64_t{3}, int64_t{8}})
    {
        auto edited = base;
        edited["sink_element_bytes"] = badBytes;
        expectReadRefusal(&readFlydslSdpaBwdPrepSinkV2LaunchInputs,
                          {std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2), edited},
                          "2 or 4");
    }

    auto f32DataHalfSink = base;
    f32DataHalfSink["element_bytes"] = int64_t{4};
    f32DataHalfSink["sink_element_bytes"] = int64_t{2};
    expectReadRefusal(
        &readFlydslSdpaBwdPrepSinkV2LaunchInputs,
        {std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2), f32DataHalfSink},
        "4 (for FLOAT data)");

    auto missingKey = base;
    missingKey.erase("sink_element_bytes");
    expectReadRefusal(&readFlydslSdpaBwdPrepSinkV2LaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2), missingKey},
                      "sink_element_bytes");

    auto extraKey = base;
    extraKey["unexpected_key"] = int64_t{1};
    expectReadRefusal(&readFlydslSdpaBwdPrepSinkV2LaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2), extraKey},
                      "unexpected_key");
}

TEST(TestPackLaunchValues, SplitDkdvSplitQValuesAndPreconditions)
{
    auto launch = sample::dkdvInputs();
    launch.problem.paddingMask = false;
    launch.problem.seqLenQUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.seqLenKvUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.ragged = {};
    launch.problem.dbiasUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.dropoutP = 0.0F;
    launch.problem.seedWidth = flydsl_sdpa_bwd::SeedWidth::NONE;
    launch.problem.seedForm = flydsl_sdpa_bwd::SeedForm::NONE;
    launch.problem.seedUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.offsetUid = flydsl_sdpa_bwd::NO_UID;
    launch.numSplits = 4;

    const MetadataValues values = flydslSdpaBwdDkdvSplitQLaunchValues(launch);
    const auto read = readFlydslSdpaBwdDkdvSplitQLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1), values});
    EXPECT_EQ(read.numSplits, 4);
    EXPECT_EQ(read.headDim, 128);

    auto badSplitsWrite = sample::dkdvInputs();
    badSplitsWrite.numSplits = 1;
    serialization::expectPluginInternalError(
        [&]() { static_cast<void>(flydslSdpaBwdDkdvSplitQLaunchValues(badSplitsWrite)); },
        "num_splits >= 2");

    for(const int64_t badSplits : {int64_t{1}, int64_t{0}})
    {
        auto edited = values;
        edited["num_splits"] = badSplits;
        expectReadRefusal(
            &readFlydslSdpaBwdDkdvSplitQLaunchInputs,
            {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1), edited},
            "num_splits");
    }

    auto f32 = values;
    f32["element_bytes"] = int64_t{4};
    f32["bias_element_bytes"] = int64_t{4};
    expectReadRefusal(&readFlydslSdpaBwdDkdvSplitQLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1), f32},
                      "16-bit data for split_q");

    auto padding = values;
    padding["padding_mask"] = true;
    padding["seq_len_q.uid"] = int64_t{501};
    padding["seq_len_kv.uid"] = int64_t{502};
    expectReadRefusal(&readFlydslSdpaBwdDkdvSplitQLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1), padding},
                      "false (for split_q)");

    auto ragged = values;
    ragged["padding_mask"] = true;
    ragged["seq_len_q.uid"] = int64_t{501};
    ragged["seq_len_kv.uid"] = int64_t{502};
    ragged["q.ragged_offset_uid"] = int64_t{503};
    ragged["q.ragged_offset_multiplier"] = int64_t{1};
    ragged["q.stride_batch"] = int64_t{0};
    ragged["stats.ragged_offset_uid"] = int64_t{504};
    ragged["stats.ragged_offset_multiplier"] = int64_t{1};
    ragged["stats.stride_batch"] = int64_t{0};
    expectReadRefusal(&readFlydslSdpaBwdDkdvSplitQLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1), ragged},
                      "false (for split_q)");

    auto dropout = values;
    dropout["dropout_p"] = 0.25;
    dropout["seed_form"] = std::string("device");
    dropout["seed_width"] = std::string("int64");
    dropout["seed.uid"] = int64_t{506};
    dropout["offset.uid"] = int64_t{507};
    expectReadRefusal(&readFlydslSdpaBwdDkdvSplitQLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1), dropout},
                      "no dropout for split_q");

    auto dbias = values;
    dbias["dbias.uid"] = int64_t{504};
    expectReadRefusal(&readFlydslSdpaBwdDkdvSplitQLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1), dbias},
                      "no dBias for split_q");
}

TEST(TestPackLaunchValues, SplitDqSplitKvValuesAndPreconditions)
{
    auto launch = sample::dqInputs();
    launch.problem.headDimQk = 16;
    launch.problem.headDimV = 16;
    launch.headDim = 16;
    launch.problem.paddingMask = false;
    launch.problem.seqLenQUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.seqLenKvUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.ragged = {};
    launch.problem.masked = false;
    launch.problem.biasUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.seedWidth = flydsl_sdpa_bwd::SeedWidth::NONE;
    launch.problem.seedForm = flydsl_sdpa_bwd::SeedForm::NONE;
    launch.problem.seedUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.offsetUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.biasElementBytes = 2;
    launch.problem.dbiasUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.dropoutP = 0.0F;
    launch.numSplits = 8;

    const MetadataValues values = flydslSdpaBwdDqSplitKvLaunchValues(launch);
    const auto read = readFlydslSdpaBwdDqSplitKvLaunchInputs(
        {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1), values});
    EXPECT_EQ(read.numSplits, 8);
    EXPECT_EQ(read.headDim, 16);

    auto badSplitsWrite = launch;
    badSplitsWrite.numSplits = 1;
    serialization::expectPluginInternalError(
        [&]() { static_cast<void>(flydslSdpaBwdDqSplitKvLaunchValues(badSplitsWrite)); },
        "num_splits >= 2");

    for(const int64_t badSplits : {int64_t{1}, int64_t{0}})
    {
        auto edited = values;
        edited["num_splits"] = badSplits;
        expectReadRefusal(
            &readFlydslSdpaBwdDqSplitKvLaunchInputs,
            {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1), edited},
            "num_splits");
    }

    auto f32 = values;
    f32["element_bytes"] = int64_t{4};
    f32["bias_element_bytes"] = int64_t{4};
    expectReadRefusal(&readFlydslSdpaBwdDqSplitKvLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1), f32},
                      "16-bit data for split_kv");

    auto masked = values;
    masked["masked"] = true;
    expectReadRefusal(&readFlydslSdpaBwdDqSplitKvLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1), masked},
                      "false (for split_kv)");

    auto bias = values;
    bias["bias.uid"] = int64_t{505};
    expectReadRefusal(&readFlydslSdpaBwdDqSplitKvLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1), bias},
                      "no bias for split_kv");

    auto dropout = values;
    dropout["dropout_p"] = 0.25;
    dropout["seed_form"] = std::string("device");
    dropout["seed_width"] = std::string("int64");
    dropout["seed.uid"] = int64_t{506};
    dropout["offset.uid"] = int64_t{507};
    expectReadRefusal(&readFlydslSdpaBwdDqSplitKvLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1), dropout},
                      "no dropout for split_kv");

    auto padding = values;
    padding["padding_mask"] = true;
    padding["seq_len_q.uid"] = int64_t{501};
    padding["seq_len_kv.uid"] = int64_t{502};
    expectReadRefusal(&readFlydslSdpaBwdDqSplitKvLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1), padding},
                      "false (for split_kv)");

    auto ragged = values;
    ragged["padding_mask"] = true;
    ragged["seq_len_q.uid"] = int64_t{501};
    ragged["seq_len_kv.uid"] = int64_t{502};
    ragged["q.ragged_offset_uid"] = int64_t{503};
    ragged["q.ragged_offset_multiplier"] = int64_t{1};
    ragged["q.stride_batch"] = int64_t{0};
    ragged["stats.ragged_offset_uid"] = int64_t{504};
    ragged["stats.ragged_offset_multiplier"] = int64_t{1};
    ragged["stats.stride_batch"] = int64_t{0};
    expectReadRefusal(&readFlydslSdpaBwdDqSplitKvLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1), ragged},
                      "false (for split_kv)");

    auto bigD = values;
    bigD["head_dim_qk"] = int64_t{32};
    expectReadRefusal(&readFlydslSdpaBwdDqSplitKvLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1), bigD},
                      "<= 16 (for split_kv)");

    auto bigDv = values;
    bigDv["head_dim_v"] = int64_t{32};
    expectReadRefusal(&readFlydslSdpaBwdDqSplitKvLaunchInputs,
                      {std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1), bigDv},
                      "<= 16 (for split_kv)");
}

#endif // HIPDNN_ENGINE_FLYDSL

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
