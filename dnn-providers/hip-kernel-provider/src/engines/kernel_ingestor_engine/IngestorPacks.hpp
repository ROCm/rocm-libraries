// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"

/// @file IngestorPacks.hpp
/// The provider's pack inventory: the one file adding an engine edits. A pack contributes
/// native symbols only; its descriptors are installed JSON read by discoverDescriptorSets().
/// Registration is a table entry rather than a self-registering static, because a linker
/// drops an unreferenced archive member (as in the unit-test static-archive build) even
/// though the same TU survives in the plugin .so -- this table is that reference.
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// One pack's contribution to the provider.
struct IngestorPack
{
    std::string_view label;
    /// May throw; caller rolls back this pack alone.
    void (*registerSymbols)(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
    /// Drops this pack's cached kpack modules, or null for a pack that loads no kpack
    /// archive. Tests only -- see resetIngestorModuleCachesForTesting().
    void (*resetModuleCache)();
};

/// Every pack this provider ships. **Adding an engine edits this table.**
const std::vector<IngestorPack>& ingestorPacks();

/// Each pack registers its matchers, scorer and dispatch handler from its native file,
/// so they need no per-pack header.

/// @see packs/PointwiseNative.cpp
void registerPointwiseSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetPointwiseModuleCache();

void registerStandalonePointwiseSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerHipMlopsPreluSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetStandalonePointwiseModuleCache();
void registerStandalonePointwiseV2Symbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetStandalonePointwiseV2ModuleCache();

/// @see packs/HipGfx1250SdpaNative.cpp, which serves both engines
void registerGfx1250SdpaSplitKvSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx1250SdpaSplitKvModuleCache();
void registerGfx1250SdpaGroupedBwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx1250SdpaGroupedBwdModuleCache();
void registerGfx1250BwdPitchCopySymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx1250BwdPitchCopyModuleCache();

/// @see packs/hip_mlops/HipMlopsNative.cpp, which serves the nine HIP MLOps engines, one per
/// primary operation
void registerHipMlopsResampleFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerHipMlopsResampleBwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerHipMlopsLayernormFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerHipMlopsLayernormBwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerHipMlopsRmsNormFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerHipMlopsRmsNormBwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerHipMlopsBatchnormInferenceSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerHipMlopsBatchnormTrainingSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerHipMlopsBatchnormBackwardSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// The engine names rms_norm_fwd.ued.json and rms_norm_bwd.ued.json declare, shared by the pack
/// table and ENGINE_ORDER_RULES.
inline constexpr std::string_view RMS_NORM_FWD_ENGINE_NAME = "hipkernel:RmsNormFwd";
inline constexpr std::string_view RMS_NORM_BWD_ENGINE_NAME = "hipkernel:RmsNormBwd";

/// @see packs/BatchnormInferencePointwiseNative.cpp
void registerBatchnormInferencePointwiseSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// @see packs/ConvNative.cpp
void registerConvFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvFwdModuleCache();

/// @see packs/ConvNaiveNative.cpp. The conv engine group's naive convolution: one pack
/// serving three engines, CONV_NAIVE_FWD, CONV_NAIVE_BWD and CONV_NAIVE_WRW.
void registerConvNaiveSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvNaiveModuleCache();
void registerConvDepthwiseValuSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvDepthwiseValuModuleCache();
void registerConvDepthwiseValuWrwSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvDepthwiseValuWrwModuleCache();
void registerConvDepthwiseRowsSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvDepthwiseRowsModuleCache();
void registerConvDepthwiseMfmaSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvDepthwiseMfmaModuleCache();
void registerConvSmallcSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvSmallcModuleCache();
void registerConvFftSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvFftModuleCache();
void registerConvGroupValuSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvGroupValuModuleCache();
void registerConvNarrowSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvNarrowModuleCache();
void registerConvNarrowWrwSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvNarrowWrwModuleCache();
void registerConvGroupValuWrwSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvGroupValuWrwModuleCache();
void registerConvIgemmSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvIgemmModuleCache();
void registerConvIgemmNchwSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvIgemmNchwModuleCache();
void registerConvWrwSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvWrwModuleCache();
/// @see packs/ConvStemBwdNative.cpp
void registerConvStemBwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvStemBwdModuleCache();
void registerConvWinogradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvWinogradModuleCache();
void registerConvWinogradNdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvWinogradNdModuleCache();
void registerConvDirectSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvDirectModuleCache();
void registerConvGroupSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetConvGroupModuleCache();

/// The engine name gfx950_attention_dense.ued.json declares. The pack table, the pack's
/// own log lines and the descriptor census (which looks the loaded set up by this name)
/// all read it here, so a rename that misses the descriptor fails the census.
inline constexpr std::string_view GFX950_ATTENTION_DENSE_ENGINE_NAME
    = "hipkernel:Gfx950AttentionDense";

/// The engine names flydsl_rmsnorm.ued.json and flydsl_rmsnorm_bwd.ued.json declare, shared the
/// same way. They are named here whether or not FlyDSL is built: a rule naming an engine that
/// is not registered never applies.
inline constexpr std::string_view FLYDSL_RMSNORM_ENGINE_NAME = "hipkernel:flydsl_rmsnorm";
inline constexpr std::string_view FLYDSL_RMSNORM_BWD_ENGINE_NAME = "hipkernel:flydsl_rmsnorm_bwd";

/// @see packs/FlydslRmsNormNative.cpp
void registerFlydslRmsNormSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslRmsNormModuleCache();

/// @see packs/FlydslRmsNormBwdNative.cpp
void registerFlydslRmsNormBwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslRmsNormBwdModuleCache();

/// @see packs/FlydslSdpaRdnaNative.cpp
void registerFlydslSdpaRdnaSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaRdnaModuleCache();

/// @see packs/FlydslSdpaRdnaDecodeNative.cpp
void registerFlydslSdpaRdnaDecodeSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaRdnaDecodeModuleCache();

/// @see packs/FlydslSdpaAiwNative.cpp
void registerFlydslSdpaAiwSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaAiwModuleCache();

/// @see packs/FlydslSdpaGfx1250Native.cpp
void registerFlydslSdpaGfx1250Symbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaGfx1250ModuleCache();

/// @see packs/FlydslSdpaGfx1250PrefillNative.cpp
void registerFlydslSdpaGfx1250PrefillSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaGfx1250PrefillModuleCache();

/// @see packs/FlydslSdpaCdnaNative.cpp
void registerFlydslSdpaCdnaSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaCdnaModuleCache();

/// @see packs/FlydslSdpaCdnaDualwaveNative.cpp
void registerFlydslSdpaCdnaDualwaveSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaCdnaDualwaveModuleCache();

/// @see packs/FlydslSdpaCdnaDecodeNative.cpp
void registerFlydslSdpaCdnaDecodeSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaCdnaDecodeModuleCache();

/// @see packs/FlydslSdpaDropoutMaskNative.cpp
void registerFlydslSdpaDropoutMaskSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaDropoutMaskModuleCache();

/// @see packs/FlydslSdpaHeadPadNative.cpp
void registerFlydslSdpaHeadPadSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaHeadPadModuleCache();

/// @see packs/FlydslSdpaBwdMergedNative.cpp
void registerFlydslSdpaBwdMergedSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaBwdMergedModuleCache();

/// What one launch of the merged SDPA backward engine hands the device, resolved without
/// touching it. FOR TESTS ONLY: the product launches through the dispatch handler, and this
/// is the same argument computation, so a test can read the kernarg images, grids and
/// workspace offsets a launch would use.
struct FlydslSdpaBwdMergedLaunchDump
{
    /// The merged kernel's arguments, each at its natural offset, and its launch.
    std::vector<unsigned char> kernarg;
    std::array<unsigned int, 3> grid{};
    unsigned int block = 0;
    /// Set when the graph's dBias is broadcast: the reduce kernel's symbol, arguments and launch.
    bool reduces = false;
    std::string reduceSymbol;
    std::vector<unsigned char> reduceKernarg;
    std::array<unsigned int, 3> reduceGrid{};
    unsigned int reduceBlock = 0;
    /// Set when the graph needs the padded-row tail-zero launch after the kernel (and the
    /// reduce): its arguments and launch.
    bool tailzero = false;
    std::vector<unsigned char> tailzeroKernarg;
    std::array<unsigned int, 3> tailzeroGrid{};
    unsigned int tailzeroBlock = 0;
    size_t workspaceBytes = 0;
    /// Set when a pass-by-value seed and offset are written into the workspace ahead of the
    /// launch, as the four words in seedWords (seed low, seed high, offset low, offset high).
    bool seedUploaded = false;
    std::vector<uint32_t> seedWords;
};

/// The launch of @p kernel on the graph of @p context, over @p buffers (by tensor uid) and a
/// workspace that starts at @p workspace; the address is only offset into, never dereferenced.
/// @throws HipdnnPluginException with the status prepare() or launch() would throw.
FlydslSdpaBwdMergedLaunchDump describeFlydslSdpaBwdMergedLaunchForTesting(
    const hipdnn_plugin_sdk::ingestor::MatchContext& context,
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
    const std::vector<hipdnnPluginDeviceBuffer_t>& buffers,
    void* workspace);

/// @see packs/FlydslSdpaBwdSplitNative.cpp
void registerFlydslSdpaBwdSplitSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetFlydslSdpaBwdSplitModuleCache();

/// The slots of the split SDPA backward engine, in launch order.
enum class FlydslSdpaBwdSplitSlot
{
    PREP,
    DKDV,
    DQ
};

/// What one launch of a split slot hands the device, resolved without touching it. FOR TESTS
/// ONLY, as FlydslSdpaBwdMergedLaunchDump is for the merged engine: the product launches
/// through the slot's dispatch handler, and this is the same argument computation.
struct FlydslSdpaBwdSplitLaunchDump
{
    /// The slot kernel's arguments, each at its natural offset, and its launch.
    std::vector<unsigned char> kernarg;
    std::array<unsigned int, 3> grid{};
    unsigned int block = 0;
    /// Set on the dkdv slot when the row serves V heads that differ from K's: the launch above is
    /// the dK-only object over the K heads and is followed by the dV-only object, with the same
    /// arguments, over the V heads: its launch.
    bool dvonly = false;
    std::array<unsigned int, 3> dvonlyGrid{};
    unsigned int dvonlyBlock = 0;
    /// Set when the launch is followed by the dBias reduce kernel: its symbol, arguments and
    /// launch.
    bool reduces = false;
    std::string reduceSymbol;
    std::vector<unsigned char> reduceKernarg;
    std::array<unsigned int, 3> reduceGrid{};
    unsigned int reduceBlock = 0;
    /// Set on the dq slot when the graph needs the padded-row tail-zero launch after the
    /// kernel (and the reduce): its arguments and launch.
    bool tailzero = false;
    std::vector<unsigned char> tailzeroKernarg;
    std::array<unsigned int, 3> tailzeroGrid{};
    unsigned int tailzeroBlock = 0;
    /// The slot handler's workspaceBytes(): the scratch this slot needs, shared region excluded.
    size_t scratchBytes = 0;
    /// Set when the launch writes the seed and offset into the shared region ahead of the
    /// kernel (the prep slot only); see FlydslSdpaBwdMergedLaunchDump.
    bool seedUploaded = false;
    std::vector<uint32_t> seedWords;
    /// Set on the prep slot of a graph with dSink (a sink twin row): the dsink_reduce launch
    /// that follows the twin, and the memset of the workspace's dSink term ahead of it.
    bool dsink = false;
    std::vector<unsigned char> dsinkKernarg;
    std::array<unsigned int, 3> dsinkGrid{};
    unsigned int dsinkBlock = 0;
    bool sinktermZeroed = false;
};

/// The launch of @p slot's @p kernel on the graph of @p context, with the tokens @p bound that
/// graph_match published, over @p buffers (by tensor uid) and a workspace that starts at
/// @p workspace; the address is only offset into, never dereferenced.
/// @throws HipdnnPluginException with the status prepare() or launch() would throw.
FlydslSdpaBwdSplitLaunchDump describeFlydslSdpaBwdSplitLaunchForTesting(
    FlydslSdpaBwdSplitSlot slot,
    const hipdnn_plugin_sdk::ingestor::MatchContext& context,
    const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
    const std::vector<hipdnnPluginDeviceBuffer_t>& buffers,
    void* workspace);
/// The engine name gfx1250_conv_fwd_aot.ued.json declares.
inline constexpr std::string_view GFX1250_CONV_FWD_AOT_ENGINE_NAME = "hipkernel:Gfx1250ConvFwdAot";

/// @see packs/ConvFwdAotNative.cpp
void registerGfx1250ConvFwdAotSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx1250ConvFwdAotModuleCache();

/// @see packs/Gfx950AttentionDenseNative.cpp
void registerGfx950AttentionDenseSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx950AttentionDenseModuleCache();

/// The engine name gfx942_attention_unified3d.ued.json declares. Read here by the pack
/// table, the pack's own log lines and the census, like GFX950_ATTENTION_DENSE_ENGINE_NAME.
inline constexpr std::string_view GFX942_ATTENTION_UNIFIED_3D_ENGINE_NAME
    = "hipkernel:Gfx942AttentionUnified3d";

/// @see packs/Gfx942AttentionUnified3dNative.cpp
void registerGfx942AttentionUnified3dSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx942AttentionUnified3dModuleCache();
/// The engine name gfx950_attention_unified_2d.ued.json declares, shared the same way.
inline constexpr std::string_view GFX950_ATTENTION_UNIFIED_2D_ENGINE_NAME
    = "hipkernel:Gfx950AttentionUnified2D";

/// @see packs/Gfx950AttentionUnified2DNative.cpp
void registerGfx950AttentionUnified2DSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx950AttentionUnified2DModuleCache();

/// The engine name gfx950_attention_unified_3d.ued.json declares, shared the same way.
inline constexpr std::string_view GFX950_ATTENTION_UNIFIED_3D_ENGINE_NAME
    = "hipkernel:Gfx950AttentionUnified3D";

/// @see packs/Gfx950AttentionUnified3DNative.cpp
void registerGfx950AttentionUnified3DSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx950AttentionUnified3DModuleCache();
/// The engine name gfx942_attention_dense.ued.json declares; see
/// GFX950_ATTENTION_DENSE_ENGINE_NAME.
inline constexpr std::string_view GFX942_ATTENTION_DENSE_ENGINE_NAME
    = "hipkernel:Gfx942AttentionDense";

/// @see packs/Gfx942AttentionDenseNative.cpp
void registerGfx942AttentionDenseSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx942AttentionDenseModuleCache();

/// The engine name gfx942_attention_unified_2d.ued.json declares, shared the same way.
inline constexpr std::string_view GFX942_ATTENTION_UNIFIED_2D_ENGINE_NAME
    = "hipkernel:Gfx942AttentionUnified2D";

/// @see packs/Gfx942AttentionUnified2DNative.cpp
void registerGfx942AttentionUnified2DSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx942AttentionUnified2DModuleCache();

/// @see packs/ConvFwdAotNative.cpp, which serves all three forward AOT engines (gfx950,
/// gfx942 and gfx1250)
void registerGfx950ConvFwdAotSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx950ConvFwdAotModuleCache();
void registerGfx942ConvFwdAotSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx942ConvFwdAotModuleCache();

/// A preference between two engines that accept the same graph: when both are in a call's
/// applicable list, @p preferred is listed ahead of @p other.
struct EngineOrderRule
{
    std::string_view preferred;
    std::string_view other;
};

/// The preferences the provider states, applied by the ApplicabilityManager to every list it
/// returns. hipDNN ranks an engine that has no rule of its own (sortEngineIds) in the order a
/// provider lists it, which for this provider is its engine map's hash order, so the order of
/// two engines serving the same graph would otherwise depend on the hash.
///
/// Each pair is two engines that accept some of the same graphs; the preferred engine comes
/// first. A pair is listed only once its order is measured.
///
/// The first is a dense-attention engine and the paged unified-attention 2D engine of the same
/// arch. On gfx942 both accept a dense BSHD SDPA graph of head size 64 or 128 whenever
/// seqlen_q equals seqlen_kv (a top-left and a bottom-right causal mask coincide there), and
/// the dense engine was measured faster on every shared shape of the ground truth.
///
/// The other two are the FlyDSL RMSNorm engines, preferred over the hand-written HIP ones
/// (forward, then backward). Both of a pair accept one unfused RMSNorm node (forward:
/// inference, or training saving inv_rms; no bias) or RMSNorm backward node (no dbias) over
/// packed row-major rank-4 or rank-5 operands: x and y (dy, dx) in f32, f16 or bf16, gamma
/// (dgamma) in x's type or f32 beside a 16-bit x, and one f32 inv_rms per row (FlyDSL's
/// backward takes a normalized width up to 16384). Measured on an exclusive gfx942 MI300A, and
/// indicatively on a shared gfx90a MI210, with hipdnn_bench: each engine pinned at its own
/// default knobs, 5 warmup and up to 50 timed runs, device-timed, on the 150 forward and 121
/// backward graphs of a set drawn from the integration bundles and a grid of rows (up to
/// 32768) by widths (up to 16384) that both engines listed as applicable. Ratios are the
/// hand-written engine's time over FlyDSL's:
///   - backward: geomean 2.42x on gfx942 (0.80x to 14x; FlyDSL faster on 103 of 121) and
///     2.46x on gfx90a (0.83x to 8.0x; 119 of 121). It is slower only on graphs of at most
///     1024 rows, worst a 32 x 196 bf16 graph at 0.80x (FlyDSL 9.3 us, hand-written 7.5 us).
///   - forward: geomean 1.25x on gfx942 (0.75x to 3.3x; FlyDSL faster on 93 of 150) and 1.30x
///     on gfx90a (0.91x to 3.5x; 94 of 150). FlyDSL is much faster at its baked widths (4096 to
///     16384 for 16-bit types) and on wide rows, but a few percent slower on many graphs at
///     other widths (768 to 2048, 11008) and in f32, worst a 4096 x 128 f32 graph at 0.75x
///     (FlyDSL 10.4 us, hand-written 7.8 us).
/// A repeat run on gfx942 gave geomeans of 1.27x forward and 2.44x backward. An engine-level
/// heuristic choosing per graph would recover the graphs the hand-written engines win.
inline constexpr std::string_view FLYDSL_SDPA_GFX1250_ENGINE_NAME = "hipkernel:flydsl_sdpa_gfx1250";
inline constexpr std::string_view FLYDSL_SDPA_GFX1250_PREFILL_ENGINE_NAME
    = "hipkernel:flydsl_sdpa_gfx1250_prefill";
inline constexpr std::string_view FLYDSL_SDPA_RDNA_DECODE_ENGINE_NAME
    = "hipkernel:flydsl_sdpa_rdna_decode";
inline constexpr std::string_view FLYDSL_SDPA_BWD_DECODE_ENGINE_NAME
    = "hipkernel:flydsl_sdpa_bwd_decode";
inline constexpr std::string_view FLYDSL_SDPA_BWD_DIRECT_ENGINE_NAME
    = "hipkernel:flydsl_sdpa_bwd_direct";
inline constexpr std::string_view FLYDSL_SDPA_BWD_SELECTIVE_ENGINE_NAME
    = "hipkernel:flydsl_sdpa_bwd_selective";
inline constexpr std::string_view FLYDSL_SDPA_BWD_SPLIT_ENGINE_NAME
    = "hipkernel:flydsl_sdpa_bwd_split";
inline constexpr std::string_view GFX1250_SDPA_SPLIT_KV_ENGINE_NAME
    = "hipkernel:gfx1250_sdpa_split_kv";
inline constexpr std::string_view GFX1250_SDPA_GROUPED_BWD_ENGINE_NAME
    = "hipkernel:gfx1250_sdpa_grouped_bwd";

inline constexpr std::array<EngineOrderRule, 16> ENGINE_ORDER_RULES{{
    {GFX942_ATTENTION_DENSE_ENGINE_NAME, GFX942_ATTENTION_UNIFIED_2D_ENGINE_NAME},
    {FLYDSL_RMSNORM_ENGINE_NAME, RMS_NORM_FWD_ENGINE_NAME},
    {FLYDSL_RMSNORM_BWD_ENGINE_NAME, RMS_NORM_BWD_ENGINE_NAME},
    {FLYDSL_SDPA_RDNA_DECODE_ENGINE_NAME, FLYDSL_SDPA_GFX1250_ENGINE_NAME},
    {FLYDSL_SDPA_GFX1250_PREFILL_ENGINE_NAME, FLYDSL_SDPA_GFX1250_ENGINE_NAME},
    {FLYDSL_SDPA_RDNA_DECODE_ENGINE_NAME, GFX1250_SDPA_SPLIT_KV_ENGINE_NAME},
    {FLYDSL_SDPA_GFX1250_PREFILL_ENGINE_NAME, GFX1250_SDPA_SPLIT_KV_ENGINE_NAME},
    {FLYDSL_SDPA_GFX1250_ENGINE_NAME, GFX1250_SDPA_SPLIT_KV_ENGINE_NAME},
    {FLYDSL_SDPA_BWD_DECODE_ENGINE_NAME, FLYDSL_SDPA_BWD_SPLIT_ENGINE_NAME},
    {FLYDSL_SDPA_BWD_DIRECT_ENGINE_NAME, FLYDSL_SDPA_BWD_SPLIT_ENGINE_NAME},
    {FLYDSL_SDPA_BWD_SELECTIVE_ENGINE_NAME, FLYDSL_SDPA_BWD_SPLIT_ENGINE_NAME},
    {FLYDSL_SDPA_BWD_DIRECT_ENGINE_NAME, FLYDSL_SDPA_BWD_SELECTIVE_ENGINE_NAME},
    {FLYDSL_SDPA_BWD_DECODE_ENGINE_NAME, GFX1250_SDPA_GROUPED_BWD_ENGINE_NAME},
    {FLYDSL_SDPA_BWD_DIRECT_ENGINE_NAME, GFX1250_SDPA_GROUPED_BWD_ENGINE_NAME},
    {FLYDSL_SDPA_BWD_SELECTIVE_ENGINE_NAME, GFX1250_SDPA_GROUPED_BWD_ENGINE_NAME},
    {FLYDSL_SDPA_BWD_SPLIT_ENGINE_NAME, GFX1250_SDPA_GROUPED_BWD_ENGINE_NAME},
}};

/// @see packs/Gfx1151WmmaAttentionNative.cpp, which serves both engines
void registerGfx1151WmmaAttentionSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx1151WmmaAttentionModuleCache();
void registerGfx1151WmmaAttentionDecodeSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx1151WmmaAttentionDecodeModuleCache();

/// @see packs/ConvDgradAotNative.cpp, which serves every dgrad AOT engine
/// (hipkernel:Gfx950ConvDgradAot, hipkernel:Gfx942ConvDgradAot,
/// hipkernel:Gfx1250ConvDgradAot)
void registerGfx950ConvDgradAotSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx950ConvDgradAotModuleCache();
void registerGfx942ConvDgradAotSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx942ConvDgradAotModuleCache();
void registerGfx1250ConvDgradAotSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetGfx1250ConvDgradAotModuleCache();

/// Sets the per-image byte limit conv_dgrad_aot::batchChunks() slices a batch at (every
/// dgrad engine shares it), in the provider's own loaded copy of that test seam -- see
/// ConvDgradAotGeometry.hpp::batchChunkByteLimitForTesting(). A test in another TU
/// (an integration test that loads this engine as a separate plugin .so) mutating its
/// own copy of that inline function's local static never reaches the one the plugin's
/// plan build actually reads; this function runs inside the plugin. FOR TESTS ONLY.
void setConvDgradAotBatchChunkByteLimitForTesting(int64_t limit);

/// The implicit-GEMM kernel launches hipkernel:Gfx950ConvDgradAot and
/// hipkernel:Gfx1250ConvDgradAot have made in this
/// process, one per batch slice: how a test sees that a plan ran sliced. FOR TESTS ONLY.
int64_t convDgradAotImplicitLaunchCountForTesting();

/// The engine name attention_general_bwd.ued.json declares; read by the pack table, the
/// pack's decline log lines and its descriptor census.
inline constexpr std::string_view ATTENTION_GENERAL_BWD_ENGINE_NAME
    = "hipkernel:AttentionGeneralBwd";

/// @see packs/AttentionGeneralBwdNative.cpp
void registerAttentionGeneralBwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void resetAttentionGeneralBwdModuleCache();

/// Drops every pack's cached kpack modules and closes every kpack archive
/// SharedKpackArchives retains, so the next dispatch re-reads its archive from disk. Leases
/// stay held: the archive that next dispatch opens is retained again.
///
/// FOR TESTS ONLY. Nothing in the product calls this: module residency is a deliberate
/// process-lifetime guarantee -- one hipModule_t per (archive, toc_key, arch) -- not a
/// cache to be invalidated. It exists because a test that deliberately corrupts a
/// staged archive cannot otherwise observe the failure it asserts on: a resident module
/// serves the plan and nothing reads the damaged bytes.
///
/// Clearing releases each cache's own reference only. A module still held by a live
/// plan stays loaded until that plan drops it, so this cannot unload a module out from
/// under a running dispatch.
void resetIngestorModuleCachesForTesting();

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
