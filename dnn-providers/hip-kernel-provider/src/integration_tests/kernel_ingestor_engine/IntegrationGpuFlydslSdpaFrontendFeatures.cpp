// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_frontend/Types.hpp>
#include <hipdnn_test_sdk/utilities/SdpaVllmFormTestGraphs.hpp>

#include "FlydslSdpaFrontendGraphs.hpp"

/**
 * @file IntegrationGpuFlydslSdpaFrontendFeatures.cpp
 * @brief One frontend-built case per feature the FlyDSL SDPA engines serve (the frontend-built
 *        lane, FlydslSdpaFrontendGraphs.hpp): each graph goes through Graph::validate, the
 *        backend and the first-ranked FlyDSL engine, and is compared with hipDNN's CPU reference
 *        graph executor on the same graph.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace
{

struct FrontendFeatureCase
{
    const char* name;
    FrontendSdpaSpec spec;
    /// The architecture prefix of the only family that serves the graph (e.g. "gfx9" for a
    /// CDNA-only feature); every FlyDSL family when null.
    const char* onlyOn = nullptr;
    /// The architecture prefix on which the standard tier runs the case; on other GPUs its
    /// Comprehensive* copy (comprehensiveCopy, comprehensiveCopies) runs it. Every GPU when
    /// null.
    const char* standardOn = nullptr;
    bool comprehensiveCopy = false;
    /// Runs only in the Comprehensive* instantiation of its group (standardTierCases,
    /// comprehensiveTierCases).
    bool comprehensiveOnly = false;
};

/// The Comprehensive* copies of the @p cases that name standardOn.
std::vector<FrontendFeatureCase> comprehensiveCopies(const std::vector<FrontendFeatureCase>& cases)
{
    std::vector<FrontendFeatureCase> copies;
    for(auto testCase : cases)
    {
        if(testCase.standardOn != nullptr)
        {
            testCase.comprehensiveCopy = true;
            copies.push_back(testCase);
        }
    }
    return copies;
}

using IntegrationGpuFlydslSdpaFrontendFeatures
    = IntegrationGpuFlydslFrontendLane<FrontendFeatureCase>;

std::string caseName(const ::testing::TestParamInfo<FrontendFeatureCase>& info)
{
    return info.param.name;
}

/// Dropout probability 0 with no RNG dump: every family runs its plain objects (the undropped
/// result), and the references treat it as no dropout (SEM-015). The seed and offset are on the
/// device or passed by value.
std::vector<FrontendFeatureCase> zeroProbabilityDropoutCases()
{
    std::vector<FrontendFeatureCase> cases;
    FrontendSdpaSpec spec;
    spec.seqQ = 80;
    spec.seqKv = 112;
    spec.dropout = FrontendDropout{};
    spec.dropout->probability = 0.0F;
    spec.dropout->withRngDump = false;
    spec.name = "dropout_probability_zero";
    cases.push_back({"DropoutProbabilityZero", spec});
    spec.dropout->onDevice = false;
    spec.dataType = hipdnn_frontend::DataType::HALF;
    spec.seqLensQ = {80, 33};
    spec.seqLensKv = {112, 47};
    spec.name = "dropout_probability_zero_by_value_padded";
    cases.push_back({"DropoutProbabilityZeroByValuePadded", spec});
    return cases;
}

/// cuDNN's per-batch origins and lengths (hipDNN's ragged tensors, RFC 0014): packed tables that
/// list each sequence's first token out of order, with gaps between the regions, and end in 0,
/// which bounds no sequence; each sequence is its length's tokens from its entry. Both lengths
/// (every family's packed prefill engine but aiw's), and seq_len_kv alone (PyTorch's seqused_k,
/// SEM-028) with K's origins out of order. The reference writes no token outside a sequence, and
/// the engine must not either: the lane compares every element of O and the LSE.
std::vector<FrontendFeatureCase> raggedOriginCases()
{
    std::vector<FrontendFeatureCase> cases;
    FrontendSdpaSpec both;
    both.batch = 4;
    both.seqQ = 160;
    both.seqKv = 160;
    both.packedLensQ = {150, 64, 8, 90};
    both.packedLensKv = {160, 100, 40, 33};
    both.seqLensQ = {150, 50, 0, 77};
    both.seqLensKv = {100, 3, 40, 33};
    // Q regions [400, 550), [10, 74), [600, 608), [100, 190); K [300, 460), [0, 100),
    // [520, 560), [120, 153); each tensor holds B * S = 640 tokens.
    both.packedOriginsQ = {400, 10, 600, 100};
    both.packedOriginsKv = {300, 0, 520, 120};
    both.name = "packed_origins_in_any_order";
    cases.push_back({"PackedOriginsInAnyOrder", both});
    auto topLeft = both;
    topLeft.alignment = hipdnn_frontend::DiagonalAlignment::TOP_LEFT;
    topLeft.dataType = hipdnn_frontend::DataType::HALF;
    topLeft.paddingMask = false;
    topLeft.name = "packed_origins_in_any_order_top_left";
    cases.push_back({"PackedOriginsInAnyOrderTopLeft", topLeft});
    FrontendSdpaSpec seqUsedK;
    seqUsedK.batch = 4;
    seqUsedK.seqQ = 64;
    seqUsedK.seqKv = 128;
    seqUsedK.packedLensQ = {48, 1, 64, 17};
    seqUsedK.packedLensKv = {128, 96, 64, 80};
    seqUsedK.seqLensKv = {100, 33, 20, 0};
    // K regions [200, 328), [0, 96), [400, 464), [100, 180) of 512 tokens.
    seqUsedK.packedOriginsKv = {200, 0, 400, 100};
    seqUsedK.name = "seqused_k_at_key_origins_in_any_order";
    cases.push_back({"SeqUsedKAtKeyOriginsInAnyOrder", seqUsedK});
    return cases;
}

/// vLLM's windows through their mapping to hipDNN's bounds (SEM-027): a decoder sliding window
/// W stored as (W - 1, 0) is left_bound W, right_bound 0; an encoder's (W - 1, W - 1) is left W,
/// right W - 1; FA's non-causal (w, w) is left w + 1, right w; all bottom-right. Padded and
/// packed (vLLM's query_start_loc), the way vLLM batches requests.
std::vector<FrontendFeatureCase> faWindowCases()
{
    std::vector<FrontendFeatureCase> cases;
    FrontendSdpaSpec decoder;
    decoder.seqQ = 96;
    decoder.seqKv = 160;
    decoder.leftBound = 64;
    decoder.rightBound = 0;
    decoder.seqLensQ = {96, 40};
    decoder.seqLensKv = {160, 75};
    decoder.name = "decoder_sliding_window_padded";
    cases.push_back({"DecoderSlidingWindowPadded", decoder});
    auto packedDecoder = decoder;
    packedDecoder.seqLensQ.clear();
    packedDecoder.seqLensKv.clear();
    packedDecoder.packedLensQ = {96, 40};
    packedDecoder.packedLensKv = {160, 75};
    packedDecoder.dataType = hipdnn_frontend::DataType::HALF;
    packedDecoder.name = "decoder_sliding_window_packed";
    cases.push_back({"DecoderSlidingWindowPacked", packedDecoder});

    FrontendSdpaSpec encoder;
    encoder.seqQ = 96;
    encoder.seqKv = 96;
    encoder.leftBound = 24;
    encoder.rightBound = 23;
    encoder.packedLensQ = {96, 50};
    encoder.packedLensKv = {96, 50};
    encoder.name = "encoder_window_packed";
    cases.push_back({"EncoderWindowPacked", encoder});

    FrontendSdpaSpec nonCausal;
    nonCausal.seqQ = 64;
    nonCausal.seqKv = 96;
    nonCausal.leftBound = 17;
    nonCausal.rightBound = 16;
    nonCausal.dataType = hipdnn_frontend::DataType::HALF;
    nonCausal.name = "non_causal_fa_window";
    cases.push_back({"NonCausalFaWindow", nonCausal});
    return cases;
}

/// Keys no live row sees hold NaN or infinity, in the engine's and the reference's inputs: past
/// each batch's key length (padded, and in each packed slot past its live length), and in K
/// before a decoder window; finite garbage in K and V before the window. None may reach a result.
/// NaN or infinity in V inside the key range but outside a row's window is not here: a kernel
/// multiplies a tile's zero probabilities by its V, so such a V element reaches the rows of its
/// tile (COVERAGE §5.7, "NaN propagation is the hardware's"); the references never read it.
std::vector<FrontendFeatureCase> unseenKeyCases()
{
    std::vector<FrontendFeatureCase> cases;
    FrontendSdpaSpec padded;
    padded.seqQ = 64;
    padded.seqKv = 160;
    padded.seqLensQ = {64, 21};
    padded.seqLensKv = {100, 37};
    padded.unseenKeyValue = std::numeric_limits<float>::quiet_NaN();
    padded.name = "nan_past_the_key_length_padded";
    cases.push_back({"NanPastTheKeyLengthPadded", padded});
    FrontendSdpaSpec slots;
    slots.seqQ = 64;
    slots.seqKv = 128;
    slots.packedLensQ = {64, 30};
    slots.packedLensKv = {128, 90};
    slots.seqLensQ = {50, 30};
    slots.seqLensKv = {101, 33};
    slots.unseenKeyValue = std::numeric_limits<float>::infinity();
    slots.dataType = hipdnn_frontend::DataType::HALF;
    slots.name = "infinity_past_the_key_length_in_packed_slots";
    cases.push_back({"InfinityPastTheKeyLengthInPackedSlots", slots});
    FrontendSdpaSpec window;
    window.seqQ = 16;
    window.seqKv = 256;
    window.leftBound = 32;
    window.rightBound = 0;
    window.unseenKeyValue = std::numeric_limits<float>::quiet_NaN();
    window.unseenInV = false;
    window.name = "nan_in_k_before_a_decoder_window";
    cases.push_back({"NanInKBeforeADecoderWindow", window});
    auto garbage = window;
    garbage.unseenKeyValue = 30000.0F;
    garbage.unseenInV = true;
    garbage.name = "garbage_before_a_decoder_window";
    cases.push_back({"GarbageBeforeADecoderWindow", garbage});
    // SEM-027: NaN in V where the window removes every row's keys (vLLM's nulled blocks) reaches
    // no row on any family: the kernels read no V row no row of a workgroup sees.
    auto nanInV = window;
    nanInV.unseenInK = false;
    nanInV.unseenInV = true;
    nanInV.name = "nan_in_v_before_a_decoder_window";
    cases.push_back({"NanInVBeforeADecoderWindow", nanInV});
    return cases;
}

/// One case per served feature the other suites do not build through the frontend.
std::vector<FrontendFeatureCase> backfillCases()
{
    using hipdnn_frontend::DataType;
    std::vector<FrontendFeatureCase> cases;
    FrontendSdpaSpec base;
    base.seqQ = 64;
    base.seqKv = 96;

    auto floatSink = base;
    floatSink.sinkDataType = DataType::FLOAT;
    floatSink.name = "float_sink";
    cases.push_back({"FloatSink", floatSink});

    auto packedSink = base;
    packedSink.packedLensQ = {64, 23};
    packedSink.packedLensKv = {96, 40};
    packedSink.sinkDataType = DataType::FLOAT;
    packedSink.name = "packed_with_a_sink";
    cases.push_back({"PackedWithASink", packedSink});

    auto p3 = base;
    p3.packedLensQ = {64, 23};
    p3.packedLensKv = {96, 40};
    p3.seqLensQ = {50, 23};
    p3.seqLensKv = {81, 12};
    p3.dataType = DataType::HALF;
    p3.name = "packed_with_lengths";
    cases.push_back({"PackedWithLengths", p3});

    // PyTorch's varlen seqused_k without seq_len_q (SEM-028): the query rows are the packed
    // sequences' own, the keys each slot's first seq_len_kv.
    auto sequsedK = p3;
    sequsedK.seqLensQ.clear();
    sequsedK.dataType = DataType::BFLOAT16;
    sequsedK.name = "packed_with_seq_len_kv_alone";
    cases.push_back({"PackedWithSeqLenKvAlone", sequsedK});

    auto zeroScale = base;
    zeroScale.scale = 0.0F;
    zeroScale.name = "zero_scale";
    cases.push_back({"ZeroScale", zeroScale});

    auto f32Bias = base;
    f32Bias.biasDataType = DataType::FLOAT;
    f32Bias.name = "f32_bias_with_a_16_bit_query";
    cases.push_back({"F32BiasWithA16BitQuery", f32Bias});

    auto biasAndSink = base;
    biasAndSink.biasDataType = DataType::BFLOAT16;
    biasAndSink.sinkDataType = DataType::FLOAT;
    biasAndSink.name = "bias_and_a_sink";
    cases.push_back({"BiasAndASink", biasAndSink});

    auto topLeft = base;
    topLeft.seqQ = 96;
    topLeft.seqKv = 64;
    topLeft.alignment = hipdnn_frontend::DiagonalAlignment::TOP_LEFT;
    topLeft.name = "top_left_causal_more_queries_than_keys";
    cases.push_back({"TopLeftCausalMoreQueriesThanKeys", topLeft});

    auto mla = base;
    mla.headSize = 192;
    mla.valueHeadSize = 128;
    mla.packedLensQ = {64, 29};
    mla.packedLensKv = {96, 51};
    mla.name = "mla_192_128_packed_with_the_lse";
    cases.push_back({"Mla192By128PackedWithTheLse", mla});

    // Exact f32: the CDNA generic objects (vendored-kernel modification 35) and the RDNA
    // prefill objects (prefill kernel modification 34).
    auto f32 = base;
    f32.dataType = DataType::FLOAT;
    f32.name = "f32_io";
    cases.push_back({"F32Io", f32});
    auto f32Masked = f32;
    f32Masked.biasDataType = DataType::FLOAT;
    f32Masked.name = "f32_with_a_bias";
    cases.push_back({"F32WithABias", f32Masked});
    auto f32Padded = f32;
    f32Padded.seqLensQ = {50, 23};
    f32Padded.seqLensKv = {81, 12};
    f32Padded.name = "f32_with_lengths";
    cases.push_back({"F32WithLengths", f32Padded});
    cases.back().comprehensiveOnly = true;
    return cases;
}

/// Two of AOTriton's forward cases a fused softmax exponent failed (vendored CDNA kernel
/// modification 44, RDNA kernel modification 35): test_large_bf16_nan_values (every Q, K and V
/// element 133,120, raw scores near 3e11: O was NaN) and test_sm_scale_magnitude at head_dim 512
/// and scale 1.2 with normal inputs (O a whole bf16 step off, past AOTriton's absolute bound of
/// 0.03). The decode shape on the decode engines, where gfx950's and gfx942's CDNA decode
/// objects failed the second; the first-ranked engine elsewhere. The non-causal head_dim 512
/// case runs in the standard tier on CDNA, where those objects are, and in the comprehensive tier
/// on RDNA (~4 s on a gfx11 CI runner), as RDNA's head_dim 512 dispatch check does
/// (TestGpuFlydslSdpaRdnaComprehensiveTier.DecodesWithinAotritonsBoundAtScale1Point2); the
/// standard tier's RDNA check is HoldsAotritonsBoundAtScale1Point2 at head_dim 64 and 256. The
/// top-left causal variant adds only the mask and runs in the comprehensive tier on every GPU.
std::vector<FrontendFeatureCase> aotritonCases()
{
    std::vector<FrontendFeatureCase> cases;
    FrontendSdpaSpec large;
    large.batch = 1;
    large.queryHeads = 1;
    large.kvHeads = 1;
    large.seqQ = 1;
    large.seqKv = 1;
    large.headSize = 16;
    large.rightBound.reset();
    large.scale = 0.125F;
    large.withStats = false;
    large.inputValue = 133120.0F;
    large.name = "aotriton_large_bf16_values";
    cases.push_back({"AotritonLargeBf16Values", large});
    auto largeKeys = large;
    largeKeys.seqQ = 64;
    largeKeys.seqKv = 96;
    largeKeys.rightBound = 0;
    largeKeys.name = "aotriton_large_bf16_values_causal";
    cases.push_back({"AotritonLargeBf16ValuesCausal", largeKeys});

    FrontendSdpaSpec sharp;
    sharp.batch = 1;
    sharp.queryHeads = 4;
    sharp.kvHeads = 4;
    sharp.seqQ = 289;
    sharp.seqKv = 289;
    sharp.headSize = 512;
    sharp.rightBound.reset();
    sharp.scale = 1.2F;
    sharp.normalInputs = true;
    sharp.outputAbsoluteTolerance = 0.03F;
    sharp.engine = "hipkernel:flydsl_sdpa_cdna_decode";
    sharp.engineArch = "gfx950";
    sharp.name = "aotriton_scale_1_2_head_dim_512";
    cases.push_back({"AotritonScale1Point2HeadDim512", sharp, nullptr, "gfx9"});
    auto sharpCausal = sharp;
    sharpCausal.seqKv = 400;
    sharpCausal.rightBound = 0;
    sharpCausal.alignment = hipdnn_frontend::DiagonalAlignment::TOP_LEFT;
    sharpCausal.engineArch = "gfx942";
    sharpCausal.name = "aotriton_scale_1_2_head_dim_512_causal";
    cases.push_back({"AotritonScale1Point2HeadDim512Causal", sharpCausal});
    cases.back().comprehensiveOnly = true;
    return cases;
}

using IntegrationGpuFlydslSdpaFrontendDeclines
    = IntegrationGpuFlydslFrontendLane<FrontendFeatureCase>;

/// Permanent GPU parity oracles for PyTorch SDPA device fixes (fp32 pair head dims, >2 GiB
/// bias rebase, 5-table varlen, arbitrary multipliers, LSE pass-through, cu_seq_len, and aiw).
std::vector<FrontendFeatureCase> pyTorchGapCases()
{
    using hipdnn_frontend::DataType;
    std::vector<FrontendFeatureCase> cases;

    // Native fp32 unequal Q/K and V head dims (dense and packed, CDNA).
    for(const auto& [name, dqk, dv, isPacked] : {
            std::tuple{"FloatPair64By32Dense", int64_t{64}, int64_t{32}, false},
            std::tuple{"FloatPair64By96Dense", int64_t{64}, int64_t{96}, false},
            std::tuple{"FloatPair32By24Dense", int64_t{32}, int64_t{24}, false},
            std::tuple{"FloatPair64By32Packed", int64_t{64}, int64_t{32}, true},
            std::tuple{"FloatPair64By96Packed", int64_t{64}, int64_t{96}, true},
            std::tuple{"FloatPair32By24Packed", int64_t{32}, int64_t{24}, true},
        })
    {
        FrontendSdpaSpec spec;
        spec.dataType = DataType::FLOAT;
        spec.batch = 2;
        spec.queryHeads = 4;
        spec.kvHeads = 2;
        spec.seqQ = 48;
        spec.seqKv = 56;
        spec.headSize = dqk;
        spec.valueHeadSize = dv;
        spec.rightBound = 0;
        if(isPacked)
        {
            spec.packedLensQ = {31, 48};
            spec.packedLensKv = {56, 29};
        }
        spec.name = name;
        cases.push_back({name, spec, "gfx9"});
    }

    // Forward per-query-tile 64-bit bias rebase on >2 GiB CDNA bias slabs.
    // Standard tier keeps one fast vectorized CDNA case; Comprehensive adds dual-wave (gfx950)
    // and both 16-bit and fp32 kstrided readers without increasing PR CI time.
    {
        FrontendSdpaSpec spec;
        spec.dataType = DataType::BFLOAT16;
        spec.batch = 1;
        spec.queryHeads = 1;
        spec.kvHeads = 1;
        spec.seqQ = 16640;
        spec.seqKv = 64;
        spec.headSize = 64;
        spec.rightBound = std::nullopt;
        spec.biasDataType = DataType::BFLOAT16;
        spec.biasStrideQ = 65536;
        spec.engine = "hipkernel:flydsl_sdpa_cdna";
        spec.engineArch = "gfx950";
        spec.name = "LargeBiasOverTwoGiB";
        cases.push_back({"LargeBiasOverTwoGiB", spec, "gfx9"});

        auto dualwave = spec;
        dualwave.engine = "hipkernel:flydsl_sdpa_cdna_dualwave";
        dualwave.engineArch = "gfx950";
        dualwave.pinnedArchRun = PinnedArchRun::ENGINE_ARCH_ONLY;
        dualwave.name = "LargeBiasOverTwoGiBDualwave";
        cases.push_back({"LargeBiasOverTwoGiBDualwave", dualwave, "gfx950"});
        cases.back().comprehensiveOnly = true;

        auto kstrided = spec;
        kstrided.seqKv = 65; // Sk % 4 != 0 selects the 16-bit kstrided bias reader.
        kstrided.name = "LargeBiasOverTwoGiBKStrided";
        cases.push_back({"LargeBiasOverTwoGiBKStrided", kstrided, "gfx9"});
        cases.back().comprehensiveOnly = true;

        auto floatKstrided = spec;
        floatKstrided.dataType = DataType::FLOAT;
        floatKstrided.seqKv = 65;
        floatKstrided.biasDataType = DataType::FLOAT;
        floatKstrided.biasStrideQ = 33280; // ((16640 - 1) * 33280 + 65) * 4 B = 2.215 GB > 2^31
        floatKstrided.name = "LargeBiasOverTwoGiBFloatKStrided";
        cases.push_back({"LargeBiasOverTwoGiBFloatKStrided", floatKstrided, "gfx9"});
        cases.back().comprehensiveOnly = true;
    }

    // Five independent ragged tables (Q, K, V, O, LSE), unequal strides, with and without stats,
    // and through head-pad (D % 8 != 0).
    {
        FrontendSdpaSpec spec;
        spec.batch = 3;
        spec.queryHeads = 4;
        spec.kvHeads = 2;
        spec.seqQ = 40;
        spec.seqKv = 48;
        spec.headSize = 64;
        spec.valueHeadSize = 48;
        spec.packedLensQ = {40, 17, 25};
        spec.packedLensKv = {48, 33, 19};
        spec.separateFiveRaggedTables = true;
        spec.withStats = true;
        spec.name = "FiveTablesWithStats";
        cases.push_back({"FiveTablesWithStats", spec});

        auto noStats = spec;
        noStats.withStats = false;
        noStats.name = "FiveTablesNoStats";
        cases.push_back({"FiveTablesNoStats", noStats});

        auto headPad = spec;
        headPad.headSize = 29;
        headPad.valueHeadSize = 21;
        headPad.name = "FiveTablesHeadPad";
        cases.push_back({"FiveTablesHeadPad", headPad});
    }

    // Element-unit multipliers (mul=1), arbitrary mul != stride, seqused_k with Sq == Skv,
    // head-pad compact==0 regression, and TABLE_CONVERT with distinct O / unequal dims.
    {
        FrontendSdpaSpec elem;
        elem.batch = 3;
        elem.queryHeads = 4;
        elem.kvHeads = 2;
        elem.seqQ = 48;
        elem.seqKv = 48;
        elem.headSize = 64;
        elem.packedLensQ = {48, 19, 32};
        elem.packedLensKv = {48, 40, 21};
        elem.seqLensQ = {37, 19, 25};
        elem.seqLensKv = {41, 30, 17};
        elem.separateFiveRaggedTables = true;
        elem.raggedMultiplierQ = 1;
        elem.raggedMultiplierK = 1;
        elem.raggedMultiplierV = 1;
        elem.raggedMultiplierO = 1;
        elem.raggedMultiplierStats = 1;
        elem.name = "ElementUnitRaggedWithSeqLens";
        cases.push_back({"ElementUnitRaggedWithSeqLens", elem});

        FrontendSdpaSpec seqUsed = elem;
        seqUsed.seqLensQ.clear();
        seqUsed.seqLensKv = {41, 30, 17};
        seqUsed.name = "ElementUnitSequsedKEqualSeqLen";
        cases.push_back({"ElementUnitSequsedKEqualSeqLen", seqUsed});

        FrontendSdpaSpec arbMul;
        arbMul.batch = 2;
        arbMul.queryHeads = 4;
        arbMul.kvHeads = 2;
        arbMul.seqQ = 32;
        arbMul.seqKv = 40;
        arbMul.headSize = 64;
        arbMul.packedLensQ = {32, 19};
        arbMul.packedLensKv = {40, 23};
        arbMul.separateFiveRaggedTables = true;
        arbMul.raggedMultiplierQ = 4;
        arbMul.raggedMultiplierK = 4;
        arbMul.raggedMultiplierV = 4;
        arbMul.raggedMultiplierO = 4;
        arbMul.raggedMultiplierStats = 2;
        arbMul.name = "ArbitraryMultiplierNotStride";
        cases.push_back({"ArbitraryMultiplierNotStride", arbMul});

        FrontendSdpaSpec hpCompact0;
        hpCompact0.batch = 2;
        hpCompact0.queryHeads = 4;
        hpCompact0.kvHeads = 2;
        hpCompact0.seqQ = 32;
        hpCompact0.seqKv = 40;
        hpCompact0.headSize = 29;
        hpCompact0.packedLensQ = {32, 15};
        hpCompact0.packedLensKv = {40, 22};
        hpCompact0.name = "HeadPadCompactZeroTokenUnit";
        cases.push_back({"HeadPadCompactZeroTokenUnit", hpCompact0});

        FrontendSdpaSpec hpConvert = hpCompact0;
        hpConvert.valueHeadSize = 21;
        hpConvert.separateFiveRaggedTables = true;
        hpConvert.raggedMultiplierQ = 1;
        hpConvert.raggedMultiplierK = 1;
        hpConvert.raggedMultiplierV = 1;
        hpConvert.raggedMultiplierO = 3;
        hpConvert.raggedMultiplierStats = 1;
        hpConvert.name = "HeadPadTableConvertDistinctOUnequalDims";
        cases.push_back({"HeadPadTableConvertDistinctOUnequalDims", hpConvert});

        FrontendSdpaSpec hpSeqUsed = seqUsed;
        hpSeqUsed.headSize = 29;
        hpSeqUsed.name = "HeadPadSequsedKEqualSeqLen";
        cases.push_back({"HeadPadSequsedKEqualSeqLen", hpSeqUsed});
    }

    // Head-major (H, T) separate LSE table and straight pass-through via head-pad.
    {
        FrontendSdpaSpec lseHm;
        lseHm.batch = 3;
        lseHm.queryHeads = 4;
        lseHm.kvHeads = 2;
        lseHm.seqQ = 36;
        lseHm.seqKv = 44;
        lseHm.headSize = 64;
        lseHm.packedLensQ = {36, 17, 29};
        lseHm.packedLensKv = {44, 31, 13};
        lseHm.separateFiveRaggedTables = true;
        lseHm.statsHeadMajor = true;
        lseHm.raggedMultiplierStats = 1;
        lseHm.name = "SeparateLseHeadMajor";
        cases.push_back({"SeparateLseHeadMajor", lseHm});

        auto lseHp = lseHm;
        lseHp.headSize = 29;
        lseHp.name = "HeadPadLsePassThroughHeadMajor";
        cases.push_back({"HeadPadLsePassThroughHeadMajor", lseHp});
    }

    // Cumulative sequence lengths (dense, ragged, both mixed forms, head-pad).
    {
        FrontendSdpaSpec denseCu;
        denseCu.batch = 3;
        denseCu.queryHeads = 4;
        denseCu.kvHeads = 2;
        denseCu.seqQ = 48;
        denseCu.seqKv = 56;
        denseCu.headSize = 64;
        denseCu.seqLensQ = {48, 17, 33};
        denseCu.seqLensKv = {56, 29, 41};
        denseCu.useCuSeqLenQ = true;
        denseCu.useCuSeqLenKv = true;
        denseCu.name = "DenseCuSeqLenBoth";
        cases.push_back({"DenseCuSeqLenBoth", denseCu});

        auto raggedCu = denseCu;
        raggedCu.packedLensQ = {48, 24, 40};
        raggedCu.packedLensKv = {56, 36, 48};
        raggedCu.separateFiveRaggedTables = true;
        raggedCu.raggedMultiplierQ = 1;
        raggedCu.raggedMultiplierK = 1;
        raggedCu.raggedMultiplierV = 1;
        raggedCu.raggedMultiplierO = 1;
        raggedCu.raggedMultiplierStats = 1;
        raggedCu.name = "RaggedCuSeqLenBoth";
        cases.push_back({"RaggedCuSeqLenBoth", raggedCu});

        auto mixedQ = raggedCu;
        mixedQ.useCuSeqLenKv = false;
        mixedQ.name = "MixedCuSeqLenQWithSeqLenKv";
        cases.push_back({"MixedCuSeqLenQWithSeqLenKv", mixedQ});

        auto mixedKv = raggedCu;
        mixedKv.useCuSeqLenQ = false;
        mixedKv.name = "MixedSeqLenQWithCuSeqLenKv";
        cases.push_back({"MixedSeqLenQWithCuSeqLenKv", mixedKv});

        auto hpCu = raggedCu;
        hpCu.headSize = 29;
        hpCu.name = "HeadPadCuSeqLenBoth";
        cases.push_back({"HeadPadCuSeqLenBoth", hpCu});
    }

    // sdpa_aiw (gfx12): per-sequence varlen (0x1515), D in [264, 512], dense cu_seq_len padfill,
    // head-pad -> aiw, and dense S == 1 (stride_s == 0) regression.
    {
        FrontendSdpaSpec aiwPerSeq;
        aiwPerSeq.batch = 3;
        aiwPerSeq.queryHeads = 4;
        aiwPerSeq.kvHeads = 2;
        aiwPerSeq.seqQ = 48;
        aiwPerSeq.seqKv = 56;
        aiwPerSeq.headSize = 128;
        aiwPerSeq.packedLensQ = {48, 19, 32};
        aiwPerSeq.packedLensKv = {56, 40, 21};
        aiwPerSeq.seqLensQ = {37, 19, 25};
        aiwPerSeq.seqLensKv = {41, 30, 17};
        aiwPerSeq.separateFiveRaggedTables = true;
        aiwPerSeq.raggedMultiplierQ = 1;
        aiwPerSeq.raggedMultiplierK = 1;
        aiwPerSeq.raggedMultiplierV = 1;
        aiwPerSeq.raggedMultiplierO = 1;
        aiwPerSeq.raggedMultiplierStats = 1;
        aiwPerSeq.engine = "hipkernel:flydsl_sdpa_aiw";
        aiwPerSeq.engineArch = "gfx1201";
        aiwPerSeq.name = "AiwPerSequenceVarlen";
        cases.push_back({"AiwPerSequenceVarlen", aiwPerSeq, "gfx12"});

        auto aiwWide = aiwPerSeq;
        aiwWide.headSize = 320;
        aiwWide.name = "AiwPerSequenceVarlenWide320";
        cases.push_back({"AiwPerSequenceVarlenWide320", aiwWide, "gfx12"});

        auto aiwHp = aiwPerSeq;
        aiwHp.headSize = 29;
        aiwHp.name = "AiwPerSequenceVarlenHeadPad";
        cases.push_back({"AiwPerSequenceVarlenHeadPad", aiwHp, "gfx12"});

        FrontendSdpaSpec aiwCuPadfill;
        aiwCuPadfill.batch = 3;
        aiwCuPadfill.queryHeads = 4;
        aiwCuPadfill.kvHeads = 2;
        aiwCuPadfill.seqQ = 48;
        aiwCuPadfill.seqKv = 56;
        aiwCuPadfill.headSize = 128;
        aiwCuPadfill.seqLensQ = {48, 17, 33};
        aiwCuPadfill.seqLensKv = {56, 29, 41};
        aiwCuPadfill.useCuSeqLenQ = true;
        aiwCuPadfill.useCuSeqLenKv = true;
        aiwCuPadfill.engine = "hipkernel:flydsl_sdpa_aiw";
        aiwCuPadfill.engineArch = "gfx1201";
        aiwCuPadfill.name = "AiwDenseCuSeqLenPadfill";
        cases.push_back({"AiwDenseCuSeqLenPadfill", aiwCuPadfill, "gfx12"});

        auto aiwPackedCu = aiwPerSeq;
        aiwPackedCu.useCuSeqLenQ = true;
        aiwPackedCu.useCuSeqLenKv = true;
        aiwPackedCu.name = "AiwPackedCuSeqLen";
        cases.push_back({"AiwPackedCuSeqLen", aiwPackedCu, "gfx12"});

        FrontendSdpaSpec aiwSeqOne;
        aiwSeqOne.batch = 2;
        aiwSeqOne.queryHeads = 4;
        aiwSeqOne.kvHeads = 2;
        aiwSeqOne.seqQ = 1;
        aiwSeqOne.seqKv = 1;
        aiwSeqOne.headSize = 128;
        aiwSeqOne.rightBound = std::nullopt;
        aiwSeqOne.zeroSeqStride = true;
        aiwSeqOne.engine = "hipkernel:flydsl_sdpa_aiw";
        aiwSeqOne.engineArch = "gfx1201";
        aiwSeqOne.name = "AiwDenseSeqLenOneZeroStride";
        cases.push_back({"AiwDenseSeqLenOneZeroStride", aiwSeqOne, "gfx12"});
    }

    return cases;
}
} // namespace

/// vLLM's paged call in cuDNN 1.24's form (ragged Q through query_start_loc, paged K/V, both
/// seq_len_q and seq_len_kv) passes the frontend, and every FlyDSL engine declines it: paging is
/// not served yet. The same problem dense and padded is served, so the decline is the paging's.
TEST_F(IntegrationGpuFlydslSdpaFrontendDeclines, DeclinesPagedKvUnderARaggedQuery)
{
    using namespace hipdnn_test_sdk::utilities::sdpa_vllm_test;
    VllmProblem problem;
    problem.dataType = hipdnn_frontend::DataType::BFLOAT16;
    problem.qHeads = 8;
    problem.kvHeads = 2;
    problem.headDim = 64;
    problem.window.right = 0;
    problem.withStats = false;

    // The first FlyDSL SDPA engine the backend ranks for the problem's graph, built through the
    // frontend and validated; 0 if none.
    std::string ranking;
    const auto firstFlydslEngineFor = [this](const VllmProblem& p, std::string& ranked) {
        const auto graph = makeVllmGraph(p);
        const auto result = graph->build_operation_graph(this->_handle);
        EXPECT_EQ(result.code, hipdnn_frontend::ErrorCode::OK) << result.err_msg;
        return firstRankedFlydslEngine(*graph, ranked);
    };

    auto dense = problem;
    dense.raggedQuery = false;
    dense.paged = false;
    EXPECT_NE(firstFlydslEngineFor(dense, ranking), 0)
        << "the dense padded control is served (" << ranking << ")";

    ASSERT_TRUE(carriesSeqLenQ(problem));
    EXPECT_EQ(firstFlydslEngineFor(problem, ranking), 0) << ranking;
    auto paddedQuery = problem;
    paddedQuery.raggedQuery = false;
    EXPECT_EQ(firstFlydslEngineFor(paddedQuery, ranking), 0) << ranking;
}

TEST_P(IntegrationGpuFlydslSdpaFrontendFeatures, ServesTheFeatureAsTheCpuReferenceDoes)
{
    const auto& testCase = GetParam();
    if(testCase.onlyOn != nullptr && _arch.rfind(testCase.onlyOn, 0) != 0)
    {
        GTEST_SKIP() << "only " << testCase.onlyOn << " serves " << testCase.name;
    }
    if(testCase.standardOn != nullptr)
    {
        const bool standardHere = _arch.rfind(testCase.standardOn, 0) == 0;
        if(!testCase.comprehensiveCopy && !standardHere)
        {
            GTEST_SKIP() << "its Comprehensive* copy runs it on " << _arch;
        }
        if(testCase.comprehensiveCopy && standardHere)
        {
            GTEST_SKIP() << "the standard-tier copy runs it on " << _arch;
        }
    }
    auto sdpa = buildFrontendSdpaGraph(testCase.spec);
    validateServeAndVerify(sdpa, testCase.spec.dataType);
}

INSTANTIATE_TEST_SUITE_P(StandardFaWindows,
                         IntegrationGpuFlydslSdpaFrontendFeatures,
                         ::testing::ValuesIn(faWindowCases()),
                         caseName);

INSTANTIATE_TEST_SUITE_P(StandardUnseenKeys,
                         IntegrationGpuFlydslSdpaFrontendFeatures,
                         ::testing::ValuesIn(unseenKeyCases()),
                         caseName);

INSTANTIATE_TEST_SUITE_P(StandardBackfill,
                         IntegrationGpuFlydslSdpaFrontendFeatures,
                         ::testing::ValuesIn(standardTierCases(backfillCases())),
                         caseName);

INSTANTIATE_TEST_SUITE_P(ComprehensiveBackfill,
                         IntegrationGpuFlydslSdpaFrontendFeatures,
                         ::testing::ValuesIn(comprehensiveTierCases(backfillCases())),
                         caseName);

INSTANTIATE_TEST_SUITE_P(StandardAotriton,
                         IntegrationGpuFlydslSdpaFrontendFeatures,
                         ::testing::ValuesIn(standardTierCases(aotritonCases())),
                         caseName);

INSTANTIATE_TEST_SUITE_P(
    ComprehensiveAotriton,
    IntegrationGpuFlydslSdpaFrontendFeatures,
    ::testing::ValuesIn(comprehensiveCopies(standardTierCases(aotritonCases()))),
    caseName);

INSTANTIATE_TEST_SUITE_P(ComprehensiveAotritonCausal,
                         IntegrationGpuFlydslSdpaFrontendFeatures,
                         ::testing::ValuesIn(comprehensiveTierCases(aotritonCases())),
                         caseName);

INSTANTIATE_TEST_SUITE_P(StandardRaggedOrigins,
                         IntegrationGpuFlydslSdpaFrontendFeatures,
                         ::testing::ValuesIn(raggedOriginCases()),
                         caseName);

INSTANTIATE_TEST_SUITE_P(StandardZeroProbabilityDropout,
                         IntegrationGpuFlydslSdpaFrontendFeatures,
                         ::testing::ValuesIn(zeroProbabilityDropoutCases()),
                         caseName);

INSTANTIATE_TEST_SUITE_P(StandardPyTorchGaps,
                         IntegrationGpuFlydslSdpaFrontendFeatures,
                         ::testing::ValuesIn(standardTierCases(pyTorchGapCases())),
                         caseName);

INSTANTIATE_TEST_SUITE_P(ComprehensivePyTorchGaps,
                         IntegrationGpuFlydslSdpaFrontendFeatures,
                         ::testing::ValuesIn(comprehensiveTierCases(pyTorchGapCases())),
                         caseName);

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENABLE_SDPA
