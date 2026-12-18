// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvFft.hpp
 * @brief The planner of jitkc:conv_fft_{fwd,bwd,wrw} (JitkcConvFft.cpp), declared for its host
 *        test: which problems a config serves, its tiles, chunks, workspace and grids, and the
 *        launches it runs. Mirrors the hip kernel provider's ConvFftProblem.cpp (configOf,
 *        fftAdvantage, planFor) and ConvFftNative.cpp (the launch sequences).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::fft
{

/// A catalog UKD's config (its metadata): transform th x tw (th 1: a 1-D transform), tiles a
/// transform block (pb) and its threads (tb), the product tile's output channels (gn) and tiles a
/// product thread (tm).
struct FftConfig
{
    int64_t th = 0;
    int64_t tw = 0;
    int64_t pb = 0;
    int64_t tb = 0;
    int64_t gn = 0;
    int64_t tm = 4;

    int64_t bins() const
    {
        return th * (tw / 2 + 1);
    }
};

/// The config @p kernel describes, or nullopt for one the kernels cannot run: th 1 or a power of
/// two 8..64, tw a power of two 8..64, pb >= 1 (even for th 1) with pb x bins x 8 bytes within
/// 64 KiB, tb a multiple of 64 up to 256 and at least one thread a row pair, gn 16, 32 or 64,
/// tm 4 (or 8 with gn 64).
std::optional<FftConfig> configOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// Upper bound of the workspace a plan asks for; tiles run in chunks below it.
inline constexpr int64_t WORKSPACE_CAP_BYTES = int64_t{1} << 30;

/// The largest cap the kernels address: they index each workspace region with 32-bit byte offsets (idx * 8) through
/// a 0x7fffffff-byte buffer resource, so every region must end at or below 0x7ffffff8 (its last 8-byte slot inside
/// the resource; a straddling slot would be dropped whole where the range check covers the vector, gfx1250).
inline constexpr int64_t WORKSPACE_CAP_LIMIT = (int64_t{1} << 31) - 4096;

/// WORKSPACE_CAP_BYTES, or HIP_KERNEL_PROVIDER_CONV_FFT_WORKSPACE_CAP (bytes, at least 4096, clamped to
/// WORKSPACE_CAP_LIMIT): the hip kernel provider's switch, shared so tests and A/B runs chunk both engines alike.
int64_t workspaceCapBytes();

/// The admission floor (the original's, calibrated on gfx950): a config serves a problem only
/// when the direct convolution's multiply-accumulates over the frequency-domain product's reach
/// ADMIT_RATIO (fp32), ADMIT_RATIO_16BIT (fp16 / bf16) or ADMIT_RATIO_DEPTHWISE (one input and
/// one output channel a group; transforms counted), and the problem has at least ADMIT_MIN_MACS.
inline constexpr double ADMIT_RATIO = 4.0;
inline constexpr double ADMIT_RATIO_16BIT = 16.0;
inline constexpr double ADMIT_RATIO_DEPTHWISE = 1.0;
inline constexpr int64_t ADMIT_MIN_MACS = int64_t{1} << 26;

/// False when HIP_KERNEL_PROVIDER_CONV_FFT_FLOOR=0 (the original's switch): every config whose
/// transform fits the filter is admitted (tests, and matched A/B runs against the original).
bool admissionFloorEnabled();

/// True when HIP_KERNEL_PROVIDER_JITKC_CONV_FFT_NANFIX=1: plans take the non-finite fallback (PyTorch's semantics for non-finite inputs; off by default, for A/B runs).
bool nonFiniteFallbackEnabled();

/// True for the depthwise path: one input and one output channel a group.
bool isDepthwise(const ConvProblem& problem);

/// Direct multiply-accumulates over the product's (real) ones for @p config (0 when the filter's
/// span does not fit the transform); depthwise counts the forward and inverse transforms.
double fftAdvantage(const ConvProblem& problem, const FftConfig& config);

/// How a config runs a problem (the original's Plan, with the per-launch values the kernels take).
struct FftPlan
{
    FftConfig config;
    bool depthwise = false;
    int64_t bins = 0;
    int64_t oh = 0; ///< output rows a tile
    int64_t ow = 0;
    int64_t tilesH = 0;
    int64_t tilesW = 0;
    int64_t tiles = 0; ///< P
    int64_t chunk = 0; ///< tiles a chunk
    int64_t chunks = 0;
    int64_t ca = 0; ///< contracted channels a group (wrw: x channels)
    int64_t cb = 0; ///< output channels a group (wrw: dy channels)
    int64_t dstH = 0; ///< extent the tiles cover
    int64_t dstW = 0;
    int64_t parts = 0; ///< depthwise wrw partitions
    int64_t tilesPerPart = 0;
    int64_t fixedBytes = 0; ///< filter spectra (fwd / bwd) or weight-gradient spectra (wrw)
    int64_t aBytes = 0; ///< data spectra of a chunk (depthwise wrw: the partition sums)
    int64_t bBytes = 0; ///< product spectra (fwd / bwd) or dy spectra (wrw) of a chunk
    int64_t filterGrid = 0; ///< fwd / bwd filter transform; wrw inverse
    int64_t productGridPerChunk = 0;
    /// The non-finite fallback (HIP_KERNEL_PROVIDER_JITKC_CONV_FFT_NANFIX=1): tiles whose window
    /// held a non-finite value are recomputed by direct correlation (backward weights: left out of
    /// the products and their direct sums added).
    bool nanfix = false;
    int64_t flagsBytes = 0; ///< the tile marks of a chunk (G x chunk i32, and one chunk word)
    int64_t dwfixBytes = 0; ///< backward weights: the marked tiles' direct sums (G kg cg R S f32)
    int64_t taps = 0; ///< R x S

    /// Grid of a data transform (or an output inverse) of a full chunk over @p channels a group.
    int64_t dataGrid(int64_t channels, int64_t groups) const;
};

/// The plan @p config runs @p problem with on a device of @p dispatchUnits units (0: unknown;
/// sizes the depthwise wrw partitions), or nullopt with the reason in @p why: rank, stride, the
/// transform fit (span > th or tw, or a 1-D transform for a filter taller than one row), the
/// admission floor, the workspace cap and the 32-bit grids.
std::optional<FftPlan> planFft(const ConvProblem& problem,
                               const FftConfig& config,
                               int64_t dispatchUnits,
                               std::string& why);

/// The launches of @p plan for @p problem in order, and its workspace regions (`fixed`, `spec_a`,
/// `spec_b`). The fused epilogue (forward) goes to the output launch of a one-chunk plan.
ConvPlan launchesOf(const ConvProblem& problem, const FftPlan& plan);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::fft

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
