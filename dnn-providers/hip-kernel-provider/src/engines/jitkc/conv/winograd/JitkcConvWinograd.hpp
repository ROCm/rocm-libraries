// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvWinograd.hpp
 * @brief jitkc:conv_winograd_{fwd,bwd}{,_bf16,_f43}, the Winograd 3x3 engines ported from the hip kernel
 *        provider's CONV_WINOGRAD (K5; src/engines/jitkc/conv/winograd/kernels/conv_winograd): what they add to the shared jitkc
 *        convolution engine.
 *
 * Every launch is a forward-form problem (WinogradForm): backward data runs on dy with the filter pass rotating the
 * filter, stride 2 runs F(3,2) on the four phase sub-filters over 4x the channels. A UKD is one variant (`variant`
 * metadata) and its plan runs every launch of it from the UKD's own descriptor through the `stage` knob overlay:
 *   - multipass: filter -> U; per batch slice: input -> V, main (batched GEMM) -> M, output -> dst. The batch is
 *     sliced so that V and M stay under the engine's workspace limit (2 GiB; the env override is the original's),
 *     or, for an llc config, under three quarters of the RDNA last-level cache.
 *   - fused (VALU): filter -> U (dwords); per batch slice one persistent kernel (grid: the device's units x 2, at
 *     most its items). The slice keeps the input span under 2^30 - 2^20 bytes (32-bit buffer offsets).
 *   - coop (MFMA / WMMA): filter -> U (fragment-major); per batch slice one persistent kernel whose grid counts the
 *     blocks a unit holds (registers and LDS on CDNA, 1024 threads on RDNA). Its 12-byte row loads need
 *     W-contiguous input: any other layout is staged to packed NCHW (conv_transpose / conv_copy_strided).
 * Each slice is its own launches (pointer offsets, ni / n0), so a fused epilogue, which the plan applies to one
 * launch, is declined when more than one launch writes y.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// The engine's own workspace limit (2 GiB), and its override (MiB), the original's variable.
inline constexpr int64_t WINOGRAD_DEFAULT_WORKSPACE_MB = 2048;
inline constexpr const char* WINOGRAD_WORKSPACE_ENV
    = "HIP_KERNEL_PROVIDER_CONV_WINOGRAD_WORKSPACE_MB";
/// The LLC-fit plan's cache size override in bytes (tests), the original's variable.
inline constexpr const char* WINOGRAD_LLC_ENV = "HIP_KERNEL_PROVIDER_CONV_WINOGRAD_LLC_BYTES";

/// How an activation pair (x and y) or a filter is laid out: packed channels-first, channels-last, or neither.
enum class WinogradLayout
{
    NCHW,
    NHWC,
    OTHER,
};

/// A convolution in the kernels' forward form (ConvWinogradArgs.h K5Args).
struct WinogradForm
{
    bool forward = true;
    int64_t n = 0;
    int64_t groups = 1;
    int64_t ci = 0;
    int64_t co = 0;
    int64_t hi = 0;
    int64_t wi = 0;
    int64_t ho = 0;
    int64_t wo = 0;
    int64_t ph = 0;
    int64_t pw = 0;
    /// 0 stride 1; 1 forward phase gather; 2 backward-data phase scatter.
    int mode = 0;
    int64_t xh = 0;
    int64_t xw = 0;
    int64_t xph = 0;
    int64_t xpw = 0;
    int64_t flip = 0;
    int64_t elementBytes = 0;
    /// x and y together (OTHER unless both are packed the same way).
    WinogradLayout activations = WinogradLayout::OTHER;
};

/// Empty when @p problem is a Winograd problem (2-D, 3x3, dilation 1, stride 1 or 2 on both axes, every value of
/// its forward form within 32 bits), else why not.
std::string winogradGate(const ConvProblem& problem);

/// The forward form of @p problem on the device @p gcnArchName (gfx1250 classifies x and y jointly).
WinogradForm winogradForm(const ConvProblem& problem, std::string_view gcnArchName);

/// The engine's workspace limit in bytes (WINOGRAD_DEFAULT_WORKSPACE_MB, or the env override).
int64_t winogradWorkspaceLimit();

/// The RDNA last-level (MALL) cache of @p gcnArchName (the original's table), or 0; the env override wins.
int64_t winogradLlcBytes(std::string_view gcnArchName);

/// The UKD's config, read from its metadata.
struct WinogradConfig
{
    std::string variant;
    int m = 2;
    std::string layout;
    bool llc = false;
    int gemmBm = 0;
    int gemmBn = 0;
    int gemmBk = 0;
    /// fused: out channels and tiles an item, dword-channels a chunk, the micro-tile, prefetch.
    int bk = 0;
    int bt = 0;
    int ccv = 0;
    int tm = 0;
    int tn = 0;
    int pf = 0;
    /// coop: the atom ("mfma", "wmma"), K tiles a wave, tile groups, K wave groups, packed f16 math, one buffer.
    std::string catom;
    int mt = 0;
    int nt = 0;
    int kw = 0;
    int f16math = 0;
    int sb = 0;
    /// wmma / wreg / 16-bin coop: waves a workgroup; wreg: bins of a transform row a wave (4 or 2); coop: 16, the
    /// 16-bin layout (kw K waves by waves / kw tile waves).
    int waves = 0;
    int bins = 0;
};

/// Bytes the fused kernels' input span and U may take: below their out-of-range offset 2^30 by a 1 MiB margin.
inline constexpr int64_t WINOGRAD_FUSED_OOB = int64_t{1} << 30;
inline constexpr int64_t WINOGRAD_FUSED_MARGIN = int64_t{1} << 20;
inline constexpr int64_t WINOGRAD_FUSED_LIMIT = WINOGRAD_FUSED_OOB - WINOGRAD_FUSED_MARGIN;
/// Persistent workgroups per dispatch unit for the fused kernels.
inline constexpr int64_t WINOGRAD_PERSISTENT_PER_UNIT = 2;

std::optional<WinogradConfig>
    winogradConfigOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The plan of @p config on @p problem: empty launches (logged with @p why) when it does not serve it.
ConvPlan winogradPlan(const ConvProblem& problem,
                      const WinogradConfig& config,
                      const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                      std::string* why = nullptr);

/// A backward-weights UKD's config (conv_winograd_wrw), read from its metadata.
struct WinogradWrwConfig
{
    int r = 2;
    std::string optype;
    std::string atom;
    int gemmBm = 0;
    int gemmBn = 0;
    int gemmBk = 0;
    int tm = 0;
    int tn = 0;
};

std::optional<WinogradWrwConfig>
    winogradWrwConfigOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The backward-weights plan (the original's planWrw): per batch slice the x and dy transforms and the GEMM into
/// partials (slices after the first add onto them), then the dW pass; the batch sliced so U, V and the partials
/// stay under the engine's workspace limit. Empty launches (the reason in @p why) when it does not serve.
ConvPlan winogradWrwPlan(const ConvProblem& problem,
                         const WinogradWrwConfig& config,
                         const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                         std::string* why = nullptr);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
