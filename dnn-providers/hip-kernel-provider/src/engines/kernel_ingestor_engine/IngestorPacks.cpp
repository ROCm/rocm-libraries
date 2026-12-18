// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include "compilation/KpackModuleCache.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{

const std::vector<IngestorPack>& ingestorPacks()
{
    // Function-local static: entries are plain function pointers, so this cannot fail
    // in a way that matters before main().
    static const std::vector<IngestorPack> s_packs = {
        {"hipkernel:Pointwise", &registerPointwiseSymbols, &resetPointwiseModuleCache},
        {"hipkernel:StandalonePointwise",
         &registerStandalonePointwiseSymbols,
         &resetStandalonePointwiseModuleCache},
        {GFX1250_SDPA_SPLIT_KV_ENGINE_NAME,
         &registerGfx1250SdpaSplitKvSymbols,
         &resetGfx1250SdpaSplitKvModuleCache},
        {GFX1250_SDPA_GROUPED_BWD_ENGINE_NAME,
         &registerGfx1250SdpaGroupedBwdSymbols,
         &resetGfx1250SdpaGroupedBwdModuleCache},
        {"hipkernel:gfx1250_bwd_pitch_copy",
         &registerGfx1250BwdPitchCopySymbols,
         &resetGfx1250BwdPitchCopyModuleCache},
        {"hipkernel:BatchnormInferencePointwise",
         &registerBatchnormInferencePointwiseSymbols,
         nullptr},
        {"hipkernel:ConvFwd", &registerConvFwdSymbols, &resetConvFwdModuleCache},
        // The HIP MLOps operations (packs/hip_mlops/), one engine per primary operation.
        {"hipkernel:PRelu", &registerHipMlopsPreluSymbols, nullptr},
        {"hipkernel:ResampleFwd", &registerHipMlopsResampleFwdSymbols, nullptr},
        {"hipkernel:ResampleBwd", &registerHipMlopsResampleBwdSymbols, nullptr},
        {"hipkernel:LayernormFwd", &registerHipMlopsLayernormFwdSymbols, nullptr},
        {"hipkernel:LayernormBwd", &registerHipMlopsLayernormBwdSymbols, nullptr},
        {RMS_NORM_FWD_ENGINE_NAME, &registerHipMlopsRmsNormFwdSymbols, nullptr},
        {RMS_NORM_BWD_ENGINE_NAME, &registerHipMlopsRmsNormBwdSymbols, nullptr},
        {"hipkernel:BatchnormInference", &registerHipMlopsBatchnormInferenceSymbols, nullptr},
        {"hipkernel:BatchnormTraining", &registerHipMlopsBatchnormTrainingSymbols, nullptr},
        {"hipkernel:BatchnormBackward", &registerHipMlopsBatchnormBackwardSymbols, nullptr},
#ifdef HIPDNN_ENGINE_CONV
#ifdef HIPDNN_ENGINE_CONV_NAIVE
        // Compiled only with HIPKERNELPROVIDER_ENABLE_CONV; see this directory's CMakeLists.txt.
        // Each conv family registers only when its catalogs ship in this build
        // (HIPDNN_ENGINE_CONV_<FAMILY>, conv/ConvContent.cmake).
        {"hipkernel:CONV_NAIVE", &registerConvNaiveSymbols, &resetConvNaiveModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_DEPTHWISE_VALU
        {"hipkernel:CONV_DEPTHWISE_VALU",
         &registerConvDepthwiseValuSymbols,
         &resetConvDepthwiseValuModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_DEPTHWISE_VALU_WRW
        {"hipkernel:CONV_DEPTHWISE_VALU_WRW",
         &registerConvDepthwiseValuWrwSymbols,
         &resetConvDepthwiseValuWrwModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_DEPTHWISE_ROWS
        {"hipkernel:CONV_DEPTHWISE_ROWS",
         &registerConvDepthwiseRowsSymbols,
         &resetConvDepthwiseRowsModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_DEPTHWISE_MFMA
        {"hipkernel:CONV_DEPTHWISE_MFMA",
         &registerConvDepthwiseMfmaSymbols,
         &resetConvDepthwiseMfmaModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_IGEMM
        {"hipkernel:CONV_IGEMM", &registerConvIgemmSymbols, &resetConvIgemmModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_IGEMM_NCHW
        {"hipkernel:CONV_IGEMM_NCHW",
         &registerConvIgemmNchwSymbols,
         &resetConvIgemmNchwModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_WRW
        {"hipkernel:CONV_WRW", &registerConvWrwSymbols, &resetConvWrwModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_STEM_BWD
        {"hipkernel:CONV_STEM_BWD", &registerConvStemBwdSymbols, &resetConvStemBwdModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_WINOGRAD
        {"hipkernel:CONV_WINOGRAD", &registerConvWinogradSymbols, &resetConvWinogradModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_WINOGRAD_ND
        {"hipkernel:CONV_WINOGRAD_ND",
         &registerConvWinogradNdSymbols,
         &resetConvWinogradNdModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_DIRECT
        {"hipkernel:CONV_DIRECT", &registerConvDirectSymbols, &resetConvDirectModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_SMALLC
        {"hipkernel:CONV_SMALLC", &registerConvSmallcSymbols, &resetConvSmallcModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_GROUP
        {"hipkernel:CONV_GROUP", &registerConvGroupSymbols, &resetConvGroupModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_FFT
        {"hipkernel:CONV_FFT", &registerConvFftSymbols, &resetConvFftModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_GROUP_VALU
        {"hipkernel:CONV_GROUP_VALU",
         &registerConvGroupValuSymbols,
         &resetConvGroupValuModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_NARROW
        {"hipkernel:CONV_NARROW", &registerConvNarrowSymbols, &resetConvNarrowModuleCache},
        {"hipkernel:CONV_NARROW_WRW",
         &registerConvNarrowWrwSymbols,
         &resetConvNarrowWrwModuleCache},
#endif
#ifdef HIPDNN_ENGINE_CONV_GROUP_VALU_WRW
        {"hipkernel:CONV_GROUP_VALU_WRW",
         &registerConvGroupValuWrwSymbols,
         &resetConvGroupValuWrwModuleCache},
#endif
#endif
#ifdef HIPDNN_ENGINE_FLYDSL
        // Compiled only when FlyDSL staged a shard; see the gate in this directory's
        // CMakeLists.txt.
        {"hipkernel:FlydslRmsNorm", &registerFlydslRmsNormSymbols, &resetFlydslRmsNormModuleCache},
        {FLYDSL_RMSNORM_BWD_ENGINE_NAME,
         &registerFlydslRmsNormBwdSymbols,
         &resetFlydslRmsNormBwdModuleCache},
        {"hipkernel:FlydslSdpaRdna",
         &registerFlydslSdpaRdnaSymbols,
         &resetFlydslSdpaRdnaModuleCache},
        {"hipkernel:FlydslSdpaRdnaDecode",
         &registerFlydslSdpaRdnaDecodeSymbols,
         &resetFlydslSdpaRdnaDecodeModuleCache},
        {"hipkernel:FlydslSdpaAiw", &registerFlydslSdpaAiwSymbols, &resetFlydslSdpaAiwModuleCache},
        {"hipkernel:flydsl_sdpa_gfx1250",
         &registerFlydslSdpaGfx1250Symbols,
         &resetFlydslSdpaGfx1250ModuleCache},
        {"hipkernel:flydsl_sdpa_gfx1250_prefill",
         &registerFlydslSdpaGfx1250PrefillSymbols,
         &resetFlydslSdpaGfx1250PrefillModuleCache},
        {"hipkernel:FlydslSdpaCdna",
         &registerFlydslSdpaCdnaSymbols,
         &resetFlydslSdpaCdnaModuleCache},
        {"hipkernel:FlydslSdpaCdnaDualwave",
         &registerFlydslSdpaCdnaDualwaveSymbols,
         &resetFlydslSdpaCdnaDualwaveModuleCache},
        {"hipkernel:FlydslSdpaCdnaDecode",
         &registerFlydslSdpaCdnaDecodeSymbols,
         &resetFlydslSdpaCdnaDecodeModuleCache},
        {"hipkernel:FlydslSdpaDropoutMask",
         &registerFlydslSdpaDropoutMaskSymbols,
         &resetFlydslSdpaDropoutMaskModuleCache},
        {"hipkernel:FlydslSdpaHeadPad",
         &registerFlydslSdpaHeadPadSymbols,
         &resetFlydslSdpaHeadPadModuleCache},
        {"hipkernel:FlydslSdpaBwdMerged",
         &registerFlydslSdpaBwdMergedSymbols,
         &resetFlydslSdpaBwdMergedModuleCache},
        {"hipkernel:FlydslSdpaBwdSplit",
         &registerFlydslSdpaBwdSplitSymbols,
         &resetFlydslSdpaBwdSplitModuleCache},
#endif
        {GFX950_ATTENTION_DENSE_ENGINE_NAME,
         &registerGfx950AttentionDenseSymbols,
         &resetGfx950AttentionDenseModuleCache},
        {GFX942_ATTENTION_UNIFIED_3D_ENGINE_NAME,
         &registerGfx942AttentionUnified3dSymbols,
         &resetGfx942AttentionUnified3dModuleCache},
        {GFX1250_CONV_FWD_AOT_ENGINE_NAME,
         &registerGfx1250ConvFwdAotSymbols,
         &resetGfx1250ConvFwdAotModuleCache},
        {GFX950_ATTENTION_UNIFIED_2D_ENGINE_NAME,
         &registerGfx950AttentionUnified2DSymbols,
         &resetGfx950AttentionUnified2DModuleCache},
        {GFX950_ATTENTION_UNIFIED_3D_ENGINE_NAME,
         &registerGfx950AttentionUnified3DSymbols,
         &resetGfx950AttentionUnified3DModuleCache},
        {GFX942_ATTENTION_UNIFIED_2D_ENGINE_NAME,
         &registerGfx942AttentionUnified2DSymbols,
         &resetGfx942AttentionUnified2DModuleCache},
        {"hipkernel:Gfx950ConvFwdAot",
         &registerGfx950ConvFwdAotSymbols,
         &resetGfx950ConvFwdAotModuleCache},
        {"hipkernel:Gfx942ConvFwdAot",
         &registerGfx942ConvFwdAotSymbols,
         &resetGfx942ConvFwdAotModuleCache},
        {GFX942_ATTENTION_DENSE_ENGINE_NAME,
         &registerGfx942AttentionDenseSymbols,
         &resetGfx942AttentionDenseModuleCache},
        {ATTENTION_GENERAL_BWD_ENGINE_NAME,
         &registerAttentionGeneralBwdSymbols,
         &resetAttentionGeneralBwdModuleCache},
        {"hipkernel:Gfx1151WmmaAttention",
         &registerGfx1151WmmaAttentionSymbols,
         &resetGfx1151WmmaAttentionModuleCache},
        {"hipkernel:Gfx1151WmmaAttentionDecode",
         &registerGfx1151WmmaAttentionDecodeSymbols,
         &resetGfx1151WmmaAttentionDecodeModuleCache},
        {"hipkernel:Gfx950ConvDgradAot",
         &registerGfx950ConvDgradAotSymbols,
         &resetGfx950ConvDgradAotModuleCache},
        {"hipkernel:Gfx942ConvDgradAot",
         &registerGfx942ConvDgradAotSymbols,
         &resetGfx942ConvDgradAotModuleCache},
        {"hipkernel:Gfx1250ConvDgradAot",
         &registerGfx1250ConvDgradAotSymbols,
         &resetGfx1250ConvDgradAotModuleCache},
    };
    return s_packs;
}

void resetIngestorModuleCachesForTesting()
{
    // Driven off the same table as registration, so a pack that gains a kpack cache
    // cannot be left out of the reset by someone who only edited its own file.
    for(const auto& pack : ingestorPacks())
    {
        if(pack.resetModuleCache != nullptr)
        {
            pack.resetModuleCache();
        }
    }
    compilation::SharedKpackArchives::resetForTesting();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
