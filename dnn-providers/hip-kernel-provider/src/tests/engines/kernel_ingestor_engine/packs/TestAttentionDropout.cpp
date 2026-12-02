// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/AttentionDropout.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDenseTestGraphs.hpp"

/**
 * @file TestAttentionDropout.cpp
 * @brief The dropout admission rocKE's dense and unified attention packs share: the keep
 *        threshold and scale the kernels take, and which dropout fields a graph may carry.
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
using attention_dropout::DropoutAdmission;
using attention_dropout::DropoutForm;
using attention_dropout::dropoutScale;
using attention_dropout::dropoutThreshold;
using testing::attention_dense_graphs::GraphSpec;
using testing::attention_dense_graphs::TensorSpec;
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

constexpr int64_t SEED_UID = 20;
constexpr int64_t OFFSET_UID = 21;
constexpr int64_t MASK_UID = 22;
constexpr int64_t SCALE_UID = 23;
constexpr int64_t DUMP_UID = 24;

TensorSpec scalar(int64_t uid, data_objects::DataType type, bool byValue, int64_t alignment = 16)
{
    TensorSpec tensor;
    tensor.uid = uid;
    tensor.dims = {1, 1, 1, 1};
    tensor.dataType = type;
    tensor.passByValue = byValue;
    tensor.alignmentBytes = alignment;
    return tensor;
}

GraphSpec philox(float p, bool byValue = false)
{
    GraphSpec spec;
    spec.dropoutProbability = p;
    spec.seedUid = SEED_UID;
    spec.offsetUid = OFFSET_UID;
    spec.unnamedTensors = {scalar(SEED_UID, data_objects::DataType::INT64, byValue),
                           scalar(OFFSET_UID, data_objects::DataType::INT64, byValue)};
    return spec;
}

GraphSpec explicitMask(std::vector<int64_t> dims = {graphs::BATCH, 1, graphs::SEQ, graphs::SEQ})
{
    GraphSpec spec;
    spec.dropoutMaskUid = MASK_UID;
    spec.dropoutScaleUid = SCALE_UID;
    TensorSpec mask;
    mask.uid = MASK_UID;
    mask.dims = std::move(dims);
    spec.unnamedTensors = {mask, scalar(SCALE_UID, data_objects::DataType::FLOAT, true)};
    return spec;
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
        EXPECT_EQ(admission.dropout.seed, SEED_UID);
        EXPECT_EQ(admission.dropout.offset, OFFSET_UID);
    }
}

TEST(TestAttentionDropout, WidensAByValueInt32SeedAndDeclinesADeviceOne)
{
    auto spec = philox(0.2F, true);
    spec.unnamedTensors.at(0) = scalar(SEED_UID, data_objects::DataType::INT32, true);
    EXPECT_TRUE(admit(spec).served());
    spec.unnamedTensors.at(0) = scalar(SEED_UID, data_objects::DataType::INT32, false);
    expectDeclined(spec, "device INT32");
}

TEST(TestAttentionDropout, DeclinesAnUnalignedDeviceOffset)
{
    auto spec = philox(0.2F);
    spec.unnamedTensors.at(1) = scalar(OFFSET_UID, data_objects::DataType::INT64, false, 4);
    expectDeclined(spec, "8-byte aligned");
}

TEST(TestAttentionDropout, ProbabilityZeroWithoutDumpIsNoDropoutWhateverTheSeed)
{
    auto spec = philox(0.0F);
    spec.unnamedTensors.at(0) = scalar(SEED_UID, data_objects::DataType::FLOAT, false);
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
    EXPECT_EQ(admission.dropout.mask, MASK_UID);
    EXPECT_EQ(admission.dropout.scale, SCALE_UID);
}

TEST(TestAttentionDropout, DeclinesAMaskOfAnotherShapeOrType)
{
    expectDeclined(explicitMask({graphs::BATCH, 2, graphs::SEQ, graphs::SEQ}), "[B|1, H_q|1");
    auto spec = explicitMask();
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
    spec.rngDumpUid = DUMP_UID;
    expectDeclined(spec, "no rng_dump");
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
