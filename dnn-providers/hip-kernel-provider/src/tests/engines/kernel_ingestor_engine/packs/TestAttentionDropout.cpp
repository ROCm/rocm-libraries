// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/packs/AttentionDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/AttentionDropoutDump.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDenseTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDropoutDumpTestSupport.hpp"

/**
 * @file TestAttentionDropout.cpp
 * @brief The dropout admission rocKE's dense and unified attention packs share: the keep
 *        threshold and scale the kernels take, which dropout fields a graph may carry, which
 *        candidates serve a graph's dropout, and the device buffers a launch may resolve.
 *
 * The threshold and scale constants are `rocke.numeric.philox_dropout.dropout_threshold` and
 * `dropout_scale` at the f32 probabilities a graph carries (the threshold in f32, as FlyDSL's),
 * which rocKE's own oracle test ties to hipDNN's `_philox.py` mask. Regenerate from `rocke/`
 * (p rounded to f32 first):
 * `PYTHONPATH=platform/python python3 -c "import numpy as n; from rocke.numeric.philox_dropout
 * import dropout_threshold as t, dropout_scale as s; p = float(n.float32(0.1)); print(t(p),
 * hex(n.float32(s(p)).view(n.uint32)))"`.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using attention_dropout::admitDropout;
using attention_dropout::candidateServesDropout;
using attention_dropout::DropoutAdmission;
using attention_dropout::DropoutForm;
using attention_dropout::dropoutScale;
using attention_dropout::dropoutThreshold;
using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using testing::withDropoutForm;
using testing::attention_dense_graphs::DROPOUT_DUMP_UID;
using testing::attention_dense_graphs::DROPOUT_MASK_UID;
using testing::attention_dense_graphs::DROPOUT_OFFSET_UID;
using testing::attention_dense_graphs::DROPOUT_SCALE_UID;
using testing::attention_dense_graphs::DROPOUT_SEED_UID;
using testing::attention_dense_graphs::GraphSpec;
namespace graphs = testing::attention_dense_graphs;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

uint32_t floatBits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

TEST(TestAttentionDropout, ThresholdMatchesRockesF32Form)
{
    EXPECT_EQ(dropoutThreshold(0.0F), std::numeric_limits<int32_t>::min());
    EXPECT_EQ(dropoutThreshold(0.1F), -1717986944);
    EXPECT_EQ(dropoutThreshold(0.2F), -1288490240);
    EXPECT_EQ(dropoutThreshold(0.25F), -1073741824);
    EXPECT_EQ(dropoutThreshold(0.5F), 0);
    EXPECT_EQ(dropoutThreshold(0.9F), 1717986816);
    EXPECT_EQ(dropoutThreshold(0.999F), 2143188736);
}

TEST(TestAttentionDropout, ScaleMatchesRockesF32Form)
{
    EXPECT_EQ(floatBits(dropoutScale(0.0F)), 0x3f800000U);
    EXPECT_EQ(floatBits(dropoutScale(0.1F)), 0x3f8e38e4U);
    EXPECT_EQ(floatBits(dropoutScale(0.2F)), 0x3fa00000U);
    EXPECT_EQ(floatBits(dropoutScale(0.25F)), 0x3faaaaabU);
    EXPECT_EQ(floatBits(dropoutScale(0.5F)), 0x40000000U);
    EXPECT_EQ(floatBits(dropoutScale(0.9F)), 0x411ffffeU);
    EXPECT_EQ(floatBits(dropoutScale(0.999F)), 0x447a00d3U);
}

/// The default graph with Philox dropout at @p p: unnamedTensors holds the seed, then the
/// offset.
GraphSpec philox(float p, bool byValue = false)
{
    return graphs::withPhiloxDropout(GraphSpec{}, byValue, p);
}

/// The default graph with an explicit mask: unnamedTensors holds the mask, then the scale.
GraphSpec explicitMask()
{
    return graphs::withMaskDropout(GraphSpec{});
}

DropoutAdmission admit(const GraphSpec& spec)
{
    const graphs::Graph graph(testing::GFX950_ATTENTION_DENSE, spec);
    const auto context = graph.context();
    const auto* node = sdpa_graph::sdpaNode(context);
    EXPECT_NE(node, nullptr);
    sdpa_graph::SdpaShape problem;
    problem.batch = spec.batch;
    problem.numQueryHeads = spec.numQueryHeads;
    problem.numKvHeads = spec.numKvHeads;
    problem.seqLenQ = spec.seqLenQ;
    problem.seqLenKv = spec.seqLenKv;
    problem.headSize = spec.headSize;
    return admitDropout(context, *node, problem);
}

void expectDeclined(const GraphSpec& spec, const std::string& reasonPart)
{
    const auto admission = admit(spec);
    EXPECT_FALSE(admission.served());
    EXPECT_NE(admission.declineReason.find(reasonPart), std::string::npos)
        << admission.declineReason;
}

TEST(TestAttentionDropout, NoDropoutFieldsIsNoDropout)
{
    const auto admission = admit(GraphSpec{});
    ASSERT_TRUE(admission.served());
    EXPECT_EQ(admission.dropout.form, DropoutForm::NONE);
}

TEST(TestAttentionDropout, ServesPhiloxOnTheDeviceAndByValue)
{
    for(const bool byValue : {false, true})
    {
        const auto admission = admit(philox(0.2F, byValue));
        ASSERT_TRUE(admission.served()) << admission.declineReason;
        EXPECT_EQ(admission.dropout.form, DropoutForm::PHILOX);
        EXPECT_EQ(admission.dropout.probability, 0.2F);
        EXPECT_EQ(admission.dropout.seed, DROPOUT_SEED_UID);
        EXPECT_EQ(admission.dropout.offset, DROPOUT_OFFSET_UID);
    }
}

TEST(TestAttentionDropout, WidensAByValueInt32SeedAndDeclinesADeviceOne)
{
    auto spec = philox(0.2F, true);
    auto& seed = spec.unnamedTensors.at(0);
    seed.dataType = data_objects::DataType::INT32;
    EXPECT_TRUE(admit(spec).served());
    seed.passByValue = false;
    expectDeclined(spec, "device INT32");
}

TEST(TestAttentionDropout, DeclinesAnUnalignedDeviceOffset)
{
    auto spec = philox(0.2F);
    spec.unnamedTensors.at(1).alignmentBytes = 4;
    expectDeclined(spec, "8-byte aligned");
}

TEST(TestAttentionDropout, ProbabilityZeroWithoutDumpIsNoDropoutWhateverTheSeed)
{
    auto spec = philox(0.0F);
    spec.unnamedTensors.at(0).dataType = data_objects::DataType::FLOAT;
    const auto admission = admit(spec);
    ASSERT_TRUE(admission.served()) << admission.declineReason;
    EXPECT_EQ(admission.dropout.form, DropoutForm::NONE);
}

TEST(TestAttentionDropout, DeclinesProbabilitiesOutsideTheUnitInterval)
{
    for(const float p : {-0.1F, 1.0F, std::nanf("")})
    {
        expectDeclined(philox(p), "[0, 1)");
    }
}

TEST(TestAttentionDropout, DeclinesASeedWithoutAProbability)
{
    auto spec = philox(0.2F);
    spec.dropoutProbability.reset();
    expectDeclined(spec, "without a dropout probability");
}

/// The kernels form batch * Hq + head in signed i32, and a row's counter base in signed i64.
TEST(TestAttentionDropout, DeclinesAShapeWhoseCountersOverflowTheKernelArithmetic)
{
    GraphSpec manyRows;
    manyRows.batch = int64_t{1} << 30;
    manyRows.numQueryHeads = 2;
    manyRows.numKvHeads = 2;
    expectDeclined(graphs::withPhiloxDropout(manyRows, false, 0.2F), "counters of this shape");

    GraphSpec manyCounters;
    manyCounters.batch = int64_t{1} << 10;
    manyCounters.numQueryHeads = int64_t{1} << 10;
    manyCounters.numKvHeads = int64_t{1} << 10;
    manyCounters.seqLenQ = int64_t{1} << 30;
    manyCounters.seqLenKv = int64_t{1} << 30;
    expectDeclined(graphs::withPhiloxDropout(manyCounters, false, 0.2F), "counters of this shape");
}

TEST(TestAttentionDropout, DeclinesAProbabilityMissingTheOffset)
{
    auto spec = philox(0.2F);
    spec.offsetUid.reset();
    expectDeclined(spec, "both a seed and an offset");
}

TEST(TestAttentionDropout, ServesAnExplicitMaskBroadcastOverHeads)
{
    const auto admission = admit(explicitMask());
    ASSERT_TRUE(admission.served()) << admission.declineReason;
    EXPECT_EQ(admission.dropout.form, DropoutForm::MASK);
    EXPECT_EQ(admission.dropout.mask, DROPOUT_MASK_UID);
    EXPECT_EQ(admission.dropout.scale, DROPOUT_SCALE_UID);
}

TEST(TestAttentionDropout, DeclinesAMaskOfAnotherShapeOrType)
{
    auto spec = explicitMask();
    spec.unnamedTensors.at(0).dims = {graphs::BATCH, 2, graphs::SEQ, graphs::SEQ};
    expectDeclined(spec, "[B|1, H_q|1");
    spec = explicitMask();
    spec.unnamedTensors.at(0).dataType = data_objects::DataType::HALF;
    expectDeclined(spec, "FLOAT dropout mask");
}

/// An axis of extent 1 is never indexed, so its stride may be anything.
TEST(TestAttentionDropout, ServesAMaskWithANegativeStrideOnABroadcastAxis)
{
    auto spec = explicitMask();
    auto& mask = spec.unnamedTensors.at(0);
    mask.strides = {graphs::SEQ * graphs::SEQ, -1, graphs::SEQ, 1};
    const auto admission = admit(spec);
    EXPECT_TRUE(admission.served()) << admission.declineReason;

    mask.strides = {-graphs::SEQ * graphs::SEQ, 0, graphs::SEQ, 1};
    expectDeclined(spec, "strides must be non-negative");
}

TEST(TestAttentionDropout, DeclinesAMaskWhoseStridesReachBeyondTheAddressableBytes)
{
    auto spec = explicitMask();
    spec.unnamedTensors.at(0).strides
        = {int64_t{1} << 62, graphs::SEQ * graphs::SEQ, graphs::SEQ, 1};
    expectDeclined(spec, "extent below 2^63 bytes");
}

/// The kernels load the mask in 4-byte elements and read a device scale as one f32.
TEST(TestAttentionDropout, DeclinesAMaskOrADeviceScaleBelowFourByteAlignment)
{
    auto mask = explicitMask();
    mask.unnamedTensors.at(0).alignmentBytes = 2;
    expectDeclined(mask, "mask must be 4-byte aligned");

    auto scale = explicitMask();
    scale.unnamedTensors.at(1).passByValue = false;
    const auto admission = admit(scale);
    EXPECT_TRUE(admission.served()) << admission.declineReason;
    scale.unnamedTensors.at(1).alignmentBytes = 2;
    expectDeclined(scale, "device dropout scale must be 4-byte aligned");
}

/// A saved plan restores only a finite baked scale.
TEST(TestAttentionDropout, DeclinesANonFiniteBakedScale)
{
    auto spec = explicitMask();
    spec.unnamedTensors.at(1).bakedFloat = 1.25F;
    const auto admission = admit(spec);
    EXPECT_TRUE(admission.served()) << admission.declineReason;

    spec.unnamedTensors.at(1).bakedFloat = std::numeric_limits<float>::infinity();
    expectDeclined(spec, "dropout scale must be finite");
    spec.unnamedTensors.at(1).bakedFloat = std::numeric_limits<float>::quiet_NaN();
    expectDeclined(spec, "dropout scale must be finite");
}

TEST(TestAttentionDropout, DeclinesAMaskWithAProbabilityOrWithoutAScale)
{
    auto spec = explicitMask();
    spec.dropoutProbability = 0.2F;
    expectDeclined(spec, "two dropout forms");
    spec = explicitMask();
    spec.dropoutScaleUid.reset();
    expectDeclined(spec, "needs its one-element FLOAT dropout scale");
    spec = explicitMask();
    spec.dropoutMaskUid.reset();
    expectDeclined(spec, "only with a dropout mask");
}

TEST(TestAttentionDropout, DeclinesAMaskWithAnRngDump)
{
    auto spec = explicitMask();
    spec.rngDumpUid = DROPOUT_DUMP_UID;
    expectDeclined(spec, "no rng_dump");
}

/// The kernels index the mask as one dense plane per batch and head from its device base.
TEST(TestAttentionDropout, DeclinesAMaskThatIsNotAPlainDeviceTensor)
{
    auto ragged = explicitMask();
    ragged.unnamedTensors.at(0).raggedOffsetUid = graphs::EXTRA_UID;
    auto isVirtual = explicitMask();
    isVirtual.unnamedTensors.at(0).isVirtual = true;
    auto byValue = explicitMask();
    byValue.unnamedTensors.at(0).passByValue = true;
    for(const auto& spec : {ragged, isVirtual, byValue})
    {
        expectDeclined(spec, "rank-4 device tensor");
    }
}

/// A lane loads its consecutive keys as one vector, and the launch passes no key stride.
TEST(TestAttentionDropout, DeclinesAMaskWithAKeyStrideOtherThanOne)
{
    auto spec = explicitMask();
    constexpr int64_t KEY_STRIDE = 2;
    spec.unnamedTensors.at(0).strides = {graphs::SEQ * graphs::SEQ * KEY_STRIDE,
                                         graphs::SEQ * graphs::SEQ * KEY_STRIDE,
                                         graphs::SEQ * KEY_STRIDE,
                                         KEY_STRIDE};
    expectDeclined(spec, "key stride 1");

    // One key is never stepped over.
    GraphSpec oneKey;
    oneKey.seqLenKv = 1;
    oneKey = graphs::withMaskDropout(oneKey);
    oneKey.unnamedTensors.at(0).strides
        = {graphs::SEQ * KEY_STRIDE, graphs::SEQ * KEY_STRIDE, KEY_STRIDE, KEY_STRIDE};
    const auto admission = admit(oneKey);
    EXPECT_TRUE(admission.served()) << admission.declineReason;
}

/// The kernels read the scale as f32 bits, by value or through its device pointer.
TEST(TestAttentionDropout, DeclinesAScaleThatIsNotOneFloatElement)
{
    for(const bool byValue : {false, true})
    {
        auto spec = explicitMask();
        auto& scale = spec.unnamedTensors.at(1);
        scale.passByValue = byValue;
        const auto admission = admit(spec);
        EXPECT_TRUE(admission.served()) << admission.declineReason;

        scale.dataType = data_objects::DataType::INT32;
        expectDeclined(spec, "dropout scale must be one FLOAT element");
        scale.dataType = data_objects::DataType::HALF;
        expectDeclined(spec, "dropout scale must be one FLOAT element");
        scale.dataType = data_objects::DataType::FLOAT;
        scale.dims = {1, 1, 1, 2};
        expectDeclined(spec, "dropout scale must be one FLOAT element");
    }
}

/// The kernels read a seed or offset as one i64; a by-value one is widened on the host only
/// from an integer.
TEST(TestAttentionDropout, DeclinesASeedOrOffsetThatIsNotOneIntegerElement)
{
    for(const std::size_t slot : {std::size_t{0}, std::size_t{1}})
    {
        for(const bool byValue : {false, true})
        {
            auto floating = philox(0.2F, byValue);
            floating.unnamedTensors.at(slot).dataType = data_objects::DataType::FLOAT;
            expectDeclined(floating, "must be one INT64 or INT32 element");

            auto twoElements = philox(0.2F, byValue);
            twoElements.unnamedTensors.at(slot).dims = {1, 1, 1, 2};
            expectDeclined(twoElements, "must be one INT64 or INT32 element");
        }
    }
}

TEST(TestAttentionDropout, DeclinesASeedOrOffsetUidNamingNoTensor)
{
    auto noSeed = philox(0.2F);
    noSeed.unnamedTensors.erase(noSeed.unnamedTensors.begin());
    expectDeclined(noSeed, "the seed tensor is not in the graph");

    auto noOffset = philox(0.2F);
    noOffset.unnamedTensors.erase(noOffset.unnamedTensors.begin() + 1);
    expectDeclined(noOffset, "the offset tensor is not in the graph");
}

/// The kernel-argument error resolveDropoutArguments throws over @p spec's admitted dropout
/// when the device buffer of @p nullUid has a null pointer, or empty when it throws none.
std::string nullBufferError(const GraphSpec& spec, int64_t nullUid)
{
    const graphs::Graph graph(testing::GFX950_ATTENTION_DENSE, spec);
    const auto admission = admit(spec);
    EXPECT_TRUE(admission.served()) << admission.declineReason;
    const auto launch
        = attention_dropout::dropoutLaunchFor(graph.context(), admission.dropout, "test: ");
    // The host never dereferences a device buffer, so any non-null address stands in.
    std::array<int64_t, 1> storage{};
    std::vector<hipdnnPluginDeviceBuffer_t> buffers;
    for(const int64_t uid :
        {DROPOUT_SEED_UID, DROPOUT_OFFSET_UID, DROPOUT_MASK_UID, DROPOUT_SCALE_UID})
    {
        buffers.push_back({uid, uid == nullUid ? nullptr : storage.data()});
    }
    try
    {
        static_cast<void>(
            attention_dropout::resolveDropoutArguments(admission.dropout,
                                                       launch,
                                                       buffers.data(),
                                                       static_cast<uint32_t>(buffers.size()),
                                                       "test: "));
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM) << error.what();
        return error.what();
    }
    return {};
}

/// The kernels read a null seed, offset or scale pointer as "take the value argument", so a
/// missing buffer would draw another mask rather than fail.
TEST(TestAttentionDropout, RefusesANullDeviceSeedOrOffset)
{
    const auto spec = philox(0.2F);
    EXPECT_EQ(nullBufferError(spec, attention_dropout::NO_DROPOUT_TENSOR), "");
    EXPECT_NE(nullBufferError(spec, DROPOUT_SEED_UID).find("dropout seed"), std::string::npos);
    EXPECT_NE(nullBufferError(spec, DROPOUT_OFFSET_UID).find("dropout offset"), std::string::npos);
}

TEST(TestAttentionDropout, RefusesANullDeviceMaskOrScale)
{
    auto spec = explicitMask();
    spec.unnamedTensors.at(1).passByValue = false;
    EXPECT_EQ(nullBufferError(spec, attention_dropout::NO_DROPOUT_TENSOR), "");
    EXPECT_NE(nullBufferError(spec, DROPOUT_MASK_UID).find("dropout mask"), std::string::npos);
    EXPECT_NE(nullBufferError(spec, DROPOUT_SCALE_UID).find("dropout scale"), std::string::npos);
}

constexpr std::array<DropoutForm, 3> ALL_FORMS{
    DropoutForm::NONE, DropoutForm::PHILOX, DropoutForm::MASK};

attention_dropout::DropoutTokenNames tokenNames()
{
    attention_dropout::DropoutTokenNames names;
    names.form = "test.dropout.form";
    names.dump = "test.dropout.dump.uid";
    return names;
}

/// What an engine's graph match binds for a graph of @p form writing the dump @p dump.
BoundTokens boundDropout(DropoutForm form, int64_t dump = attention_dropout::NO_DROPOUT_DUMP)
{
    BoundTokens bound;
    bound[std::string(tokenNames().form)] = static_cast<int64_t>(form);
    bound[std::string(tokenNames().dump)] = dump;
    return bound;
}

/// A candidate serves only graphs of its own form: the arguments and results differ.
TEST(TestAttentionDropout, ACandidateServesOnlyAGraphOfItsForm)
{
    for(const auto graphForm : ALL_FORMS)
    {
        for(const auto candidateForm : ALL_FORMS)
        {
            EXPECT_EQ(candidateServesDropout(boundDropout(graphForm),
                                             tokenNames(),
                                             withDropoutForm(KernelDefinition{}, candidateForm)),
                      graphForm == candidateForm)
                << "graph form " << static_cast<int>(graphForm) << ", candidate form "
                << static_cast<int>(candidateForm);
        }
    }
}

/// A record with both fields set, or with a field that is not an integer 0 or 1, is no kernel
/// rocKE builds; a graph match that bound no form or no dump is served by no candidate.
TEST(TestAttentionDropout, NoCandidateServesAMalformedRecordOrAnUnboundGraph)
{
    const auto both = withDropoutForm(withDropoutForm(KernelDefinition{}, DropoutForm::PHILOX),
                                      DropoutForm::MASK);
    KernelDefinition outOfRange;
    outOfRange.metadata[std::string(attention_dropout::DROPOUT_FIELD)] = int64_t{2};
    KernelDefinition notAnInteger;
    notAnInteger.metadata[std::string(attention_dropout::DROPOUT_MASK_FIELD)] = std::string("1");
    const std::array<KernelDefinition, 3> malformed{both, outOfRange, notAnInteger};
    for(const auto graphForm : ALL_FORMS)
    {
        for(const auto& kernel : malformed)
        {
            EXPECT_FALSE(candidateServesDropout(boundDropout(graphForm), tokenNames(), kernel))
                << static_cast<int>(graphForm);
        }
    }

    EXPECT_FALSE(candidateServesDropout(BoundTokens{}, tokenNames(), KernelDefinition{}));
    auto noDump = boundDropout(DropoutForm::NONE);
    noDump.erase(std::string(tokenNames().dump));
    EXPECT_FALSE(candidateServesDropout(noDump, tokenNames(), KernelDefinition{}));
}

/// The dump op writes a graph's rng_dump after the attention launch, so a candidate serves a
/// dumping graph only from a shard that ships the dump op.
TEST(TestAttentionDropout, ACandidateServesADumpOnlyFromAShardWithTheDumpOp)
{
    const auto kernel = withDropoutForm(KernelDefinition{}, DropoutForm::PHILOX);
    const auto dumping = boundDropout(DropoutForm::PHILOX, DROPOUT_DUMP_UID);
    EXPECT_TRUE(candidateServesDropout(boundDropout(DropoutForm::PHILOX), tokenNames(), kernel));
    EXPECT_FALSE(candidateServesDropout(dumping, tokenNames(), kernel));
    EXPECT_TRUE(
        candidateServesDropout(dumping, tokenNames(), testing::withDropoutDumpPack(kernel)));
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
