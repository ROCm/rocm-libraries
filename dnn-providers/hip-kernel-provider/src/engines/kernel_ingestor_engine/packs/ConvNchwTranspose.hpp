// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/descriptors/rocKE/gfx950_conv_dgrad_aot/ConvNchwPrepContract.hpp"
#include "engines/kernel_ingestor_engine/descriptors/rocKE/gfx950_conv_dgrad_aot/ConvNchwTransposeContract.hpp"
#include "engines/kernel_ingestor_engine/descriptors/rocKE/gfx950_conv_fwd_aot/ConvNcdhwResampleContract.hpp"
#include "engines/kernel_ingestor_engine/descriptors/rocKE/gfx950_conv_fwd_aot/ConvNchwTailContract.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/HelperRegistry.hpp"

/// @file ConvNchwTranspose.hpp
/// NCHW support for the conv AOT engines (hipkernel:Gfx950ConvFwdAot,
/// hipkernel:Gfx942ConvFwdAot, hipkernel:Gfx1250ConvFwdAot, hipkernel:Gfx950ConvDgradAot,
/// hipkernel:Gfx942ConvDgradAot, hipkernel:Gfx1250ConvDgradAot,
/// hipkernel:Gfx950ConvWgradAot, hipkernel:Gfx942ConvWgradAot). Their kernels address
/// packed NHWC only, so an operand the graph holds packed NCHW (a filter KCYX) runs through
/// an NHWC copy in the caller's workspace: an input is transposed into its copy before the
/// convolution, an output out of its copy after it.
///
/// Each engine's bundle ships the HIP kernels ConvNchwTranspose16* (ConvNchwTranspose.cpp,
/// <bundle>_nchw_transpose.kdp.json; direct_variant "nchw_transpose", the shape as
/// pipeline, the vector width as vector_size_a, never matched), compiled AOT at pack time:
/// a square-tile shape and two narrow shapes for a matrix with a small extent, each in four
/// vector widths. At run time each transpose launches the variant selectVariant picks among
/// those its engine ships.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw
{

using conv_aot::Layout;
namespace contract = hkp_conv_nchw_transpose;
namespace resample = hkp_conv_ncdhw_resample;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
using hipdnn_plugin_sdk::ingestor::MatchContext;

/// The direct_variant every transpose kernel's metadata names.
constexpr std::string_view TRANSPOSE_VARIANT = "nchw_transpose";
/// Where each NHWC copy starts in the workspace, past the convolution's own regions.
using conv_aot::alignStaging;
using conv_aot::STAGING_ALIGNMENT;

/// One launch of a transpose kernel: @c batch row-major [rows][cols] matrices of 16-bit
/// elements into [cols][rows].
struct Transpose
{
    int64_t batch;
    int64_t rows;
    int64_t cols;

    bool operator==(const Transpose& other) const
    {
        return batch == other.batch && rows == other.rows && cols == other.cols;
    }
};

/// One operand of a convolution as the engine sees it: hipDNN [outer, channels, H, W]
/// dims (an activation [N, C, H, W], a filter [K, C/G, Y, X]) as @c layout stores them,
/// read by the kernels when @c input and written by them otherwise.
struct Operand
{
    Layout layout;
    bool input;
    int64_t outer;
    int64_t channels;
    int64_t spatial;
    int64_t bytes;
    /// A dgrad filter whose NHWC copy is the filter of the forward problem over dY (taps
    /// reversed, channels swapped: prep::Kind::FLIP_SWAP) instead of the plain transpose.
    bool flipFilter = false;
    /// With flipFilter: the graph's filter is NHWC (KYXC), so the NHWC copy is made from it
    /// (an NCHW operand's copy is made from KCYX); the one operand of an NHWC graph staged.
    bool flipFromNhwc = false;
    /// An input whose graph tensor holds this many channels, fewer than @c channels: the
    /// operand is zero-padded to @c channels before its NHWC copy is made (padStaged), so
    /// the kernels see a channel count they serve. 0: not padded.
    int64_t realChannels = 0;
    /// With realChannels: the padded axis is @c outer (a filter's K rows) instead of the
    /// channels: the copy is the graph's bytes followed by zeros.
    bool padOuter = false;
    /// The input side of a strided 1x1x1 convolution (NCDHW): its NHWC copy holds the dense
    /// samples only, moved by ConvNcdhwGather16 (an input) or ConvNcdhwScatter16 (an output).
    std::optional<resample::Args> samples = std::nullopt;
    /// An output of which only the first keptChannels channels exist in the graph's tensor: the
    /// copy back (ConvNcdhwPlanes16) drops the others. 0: all of them.
    int64_t keptChannels = 0;

    /// The transpose between the graph's NCHW tensor and its NHWC copy: NCHW to NHWC for
    /// an input, NHWC to NCHW for an output.
    Transpose transpose() const
    {
        if(input)
        {
            return Transpose{outer, channels, spatial};
        }
        // An output's realChannels is its real outer extent (a dW padded to more K rows).
        return Transpose{realChannels > 0 ? realChannels : outer, spatial, channels};
    }
};

/// An operand held NCHW: index @c operand of the engine's operand triple, whose NHWC copy
/// is @c bytes at @c offset bytes into the workspace.
struct StagedOperand
{
    size_t operand;
    bool input;
    Transpose transpose;
    int64_t offset;
    int64_t bytes;
    /// The copy is the flipped, channel-swapped filter (Operand::flipFilter); only the
    /// merged ConvNchwPrep launch makes it.
    bool flip = false;
    /// With flip: the source filter is NHWC (KYXC).
    bool flipFromNhwc = false;
    /// A padded input: where its zero-padded NCHW copy starts in the workspace (-1: none;
    /// the transpose then reads the graph's tensor) and the graph's channel count.
    int64_t padOffset = -1;
    int64_t realChannels = 0;
    bool padOuter = false;
    /// The copy holds a strided NCDHW tensor's dense samples (Operand::samples).
    std::optional<resample::Args> samples = std::nullopt;
    /// The copy is an NCDHW tensor's planes as packed NCHW images (planeCopy).
    std::optional<resample::PlaneArgs> planes = std::nullopt;
};

/// The NHWC copies of a convolution's NCHW operands. The convolution's own workspace keeps
/// the first base bytes; the copies follow it, each aligned to STAGING_ALIGNMENT.
struct Staging
{
    std::vector<StagedOperand> operands;
    int64_t workspaceBytes = 0;

    const StagedOperand* find(size_t operand) const
    {
        for(const auto& staged : operands)
        {
            if(staged.operand == operand)
            {
                return &staged;
            }
        }
        return nullptr;
    }
};

/// The staging of @p operands after @p base bytes of the convolution's own workspace;
/// workspaceBytes is @p base when every operand is NHWC.
inline Staging stage(int64_t base, const std::array<Operand, 3>& operands)
{
    Staging staging;
    int64_t end = base;
    for(size_t i = 0; i < operands.size(); ++i)
    {
        const auto& operand = operands[i];
        if(operand.layout != Layout::NCHW && !operand.flipFromNhwc)
        {
            continue;
        }
        int64_t padOffset = -1;
        if(operand.input && operand.realChannels > 0
           && operand.realChannels < (operand.padOuter ? operand.outer : operand.channels))
        {
            padOffset = alignStaging(end);
            end = padOffset + operand.bytes;
        }
        const auto offset = alignStaging(end);
        std::optional<resample::PlaneArgs> planes;
        if(!operand.input && operand.keptChannels > 0)
        {
            const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
            planes = resample::PlaneArgs{i32(operand.outer),
                                         i32(operand.spatial),
                                         i32(operand.keptChannels),
                                         1,
                                         i32(operand.spatial),
                                         i32(operand.channels)};
        }
        staging.operands.push_back({i,
                                    operand.input,
                                    operand.transpose(),
                                    offset,
                                    operand.bytes,
                                    operand.flipFilter,
                                    operand.flipFromNhwc,
                                    padOffset,
                                    operand.input && padOffset < 0 ? 0 : operand.realChannels,
                                    padOffset >= 0 && operand.padOuter,
                                    operand.samples,
                                    planes});
        end = offset + operand.bytes;
    }
    staging.workspaceBytes = end;
    return staging;
}

/// @p bytes (the three operands' sizes as the lifted problem states them) with each padded
/// operand at the size of the graph's own tensor: what an overlap check against the caller's
/// buffers must use, since the padding lives in the workspace only. A tensor staged as its
/// dense samples (Operand::samples) spans its whole strided volume, a plane copy (planeCopy,
/// windowCopy) the graph's side of it.
inline std::array<int64_t, 3> graphBytes(const Staging& staging, std::array<int64_t, 3> bytes)
{
    constexpr int64_t ELEMENT_BYTES = 2;
    for(const auto& operand : staging.operands)
    {
        if(operand.samples)
        {
            const auto& args = *operand.samples;
            bytes[operand.operand]
                = ELEMENT_BYTES * args.batch * args.channels * args.di * args.hi * args.wi;
            continue;
        }
        if(operand.planes)
        {
            const auto& args = *operand.planes;
            bytes[operand.operand]
                = ELEMENT_BYTES * args.batch * args.run
                  * (operand.input ? int64_t{args.rows} / args.taps * args.srcCols
                                   : int64_t{args.cols} * args.dstRows);
            continue;
        }
        if(operand.realChannels <= 0)
        {
            continue;
        }
        const auto& t = operand.transpose;
        if(!operand.input)
        {
            bytes[operand.operand] = t.batch * t.rows * t.cols * ELEMENT_BYTES;
        }
        else if(operand.padOuter)
        {
            bytes[operand.operand] = operand.realChannels * t.rows * t.cols * ELEMENT_BYTES;
        }
        else
        {
            bytes[operand.operand] = t.batch * operand.realChannels * t.cols * ELEMENT_BYTES;
        }
    }
    return bytes;
}

/// A wgrad problem's extents as its staging reads them: dY [N, K, Ho*Wo], X [N, C, Hi*Wi]
/// and dW [K, C/G, Y*X] in hipDNN order.
struct WgradExtents
{
    int64_t n;
    int64_t c;
    int64_t k;
    int64_t cpg;
    int64_t outPixels;
    int64_t inPixels;
    int64_t taps;
    /// The graph's K when @c k is a padded one (dY zero-padded, the dW copy's extra rows
    /// never copied back), else 0.
    int64_t realK = 0;
};

/// The NHWC copies of a wgrad convolution's NCHW operands (dY, X, dW in @p layouts, of
/// @p bytes each, dW at its graph tensor's width) after @p base bytes of its own workspace;
/// @p samples: X is a strided NCDHW tensor staged as its dense samples (Operand::samples).
/// One rule for every wgrad engine (ConvWgradAotNative, Gfx942ConvWgradNative).
inline Staging stageWgrad(int64_t base,
                          const std::array<Layout, 3>& layouts,
                          const WgradExtents& e,
                          const std::array<int64_t, 3>& bytes,
                          const std::optional<resample::Args>& samples = std::nullopt)
{
    return stage(
        base,
        {Operand{layouts[0], true, e.n, e.k, e.outPixels, bytes[0], false, false, e.realK},
         Operand{layouts[1], true, e.n, e.c, e.inPixels, bytes[1], false, false, 0, false, samples},
         Operand{layouts[2], false, e.k, e.cpg, e.taps, bytes[2], false, false, e.realK}});
}

/// The bytes a wgrad plan's merged prep launch zeroes: the workspace it adds into
/// (@p workspaceBytes, when the plan zeroes it and has one), else dW (@p dwBytes) when the
/// plan zeroes dW, else none.
inline int64_t
    wgradZeroBytes(bool zeroDw, int64_t dwBytes, bool zeroWs, std::optional<int64_t> workspaceBytes)
{
    if(zeroWs && workspaceBytes)
    {
        return *workspaceBytes;
    }
    return zeroDw ? dwBytes : 0;
}

/// The NCHW store width of a label-carried implicit-GEMM instance whose @p instanceId is a
/// rocKE label with the "onchw<v>" token (convolution_implicit_label.py OUTPUT_NCHW): its
/// kernel stores the convolution's output NCHW, @c v consecutive H*W elements of one
/// channel per store, with the base instance's kernel arguments. 0 for an id without the
/// token; -1 for one whose token does not parse (no digits, a width outside 1, 2, 4, 8, no
/// closing dash): such a kernel stores NCHW at a width the engine cannot tell, so it fails
/// closed (the engines refuse it) rather than run as an NHWC-output kernel.
inline int64_t labelOutNchw(std::string_view instanceId)
{
    constexpr std::string_view TOKEN = "-onchw";
    constexpr int64_t MALFORMED = -1;
    const auto at = instanceId.find(TOKEN);
    if(at == std::string_view::npos)
    {
        return 0;
    }
    int64_t width = 0;
    auto pos = at + TOKEN.size();
    for(; pos < instanceId.size() && instanceId[pos] >= '0' && instanceId[pos] <= '9'; ++pos)
    {
        width = width * 10 + (instanceId[pos] - '0');
        if(width > 8)
        {
            return MALFORMED;
        }
    }
    if(pos == at + TOKEN.size() || pos >= instanceId.size() || instanceId[pos] != '-')
    {
        return MALFORMED;
    }
    return width == 1 || width == 2 || width == 4 || width == 8 ? width : MALFORMED;
}

using contract::Shape;
namespace prep = hkp_conv_nchw_prep;

/// The 16-byte tile shapes of ConvNchwPrep.cpp (ConvNchwTranspose16U8, ...U8Tall): values of
/// Shape past the contract's own.
constexpr Shape SHAPE_TILE_U = static_cast<Shape>(prep::SHAPE_TILE_U);
constexpr Shape SHAPE_TILE_U_TALL = static_cast<Shape>(prep::SHAPE_TILE_U_TALL);

/// One transpose kernel an engine ships: its shape and vector width.
struct Variant
{
    Shape shape;
    int64_t width;

    bool operator==(const Variant& other) const
    {
        return shape == other.shape && width == other.width;
    }
    bool operator<(const Variant& other) const
    {
        return std::tie(shape, width) < std::tie(other.shape, other.width);
    }
};

/// The blocks along x a launch of @p shape over @p transpose runs (the contract's grid).
inline int64_t gridBlocks(Shape shape, const Transpose& transpose)
{
    const auto ceilDiv = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
    switch(shape)
    {
    case Shape::NARROW_COLS:
        return ceilDiv(transpose.rows, contract::narrowSpan(static_cast<int32_t>(transpose.cols)));
    case Shape::NARROW_ROWS:
        return ceilDiv(transpose.cols, contract::narrowSpan(static_cast<int32_t>(transpose.rows)));
    case SHAPE_TILE_U_TALL:
        return ceilDiv(transpose.rows, prep::TALL_ROWS) * ceilDiv(transpose.cols, contract::TILE);
    case SHAPE_TILE_U:
    case Shape::TILE:
    default:
        return ceilDiv(transpose.rows, contract::TILE) * ceilDiv(transpose.cols, contract::TILE);
    }
}

/// Whether @p variant serves @p transpose: its shape admits the extents (a narrow shape
/// needs its small extent at most NARROW_MAX), its width divides the extents the shape
/// vectorizes along (both for a tile, the long one for a narrow shape), so every vector is
/// aligned and wholly inside a matrix or outside it, and the launch fits the kernel's i32
/// arguments and the grid.
inline bool variantServes(const Variant& variant, const Transpose& transpose)
{
    constexpr int64_t I32_MAX = std::numeric_limits<int32_t>::max();
    const auto& [batch, rows, cols] = transpose;
    if(variant.width < 1 || batch < 1 || rows < 1 || cols < 1 || batch > I32_MAX || rows > I32_MAX
       || cols > I32_MAX)
    {
        return false;
    }
    bool divides = false;
    switch(variant.shape)
    {
    case Shape::TILE:
        divides = rows % variant.width == 0 && cols % variant.width == 0;
        break;
    case Shape::NARROW_COLS:
        divides = cols <= contract::NARROW_MAX && rows % variant.width == 0;
        break;
    case Shape::NARROW_ROWS:
        divides = rows <= contract::NARROW_MAX && cols % variant.width == 0;
        break;
    case SHAPE_TILE_U:
    case SHAPE_TILE_U_TALL:
        // Any extents: partial slots run element by element.
        divides = true;
        break;
    default:
        return false;
    }
    return divides && gridBlocks(variant.shape, transpose) <= I32_MAX;
}

/// The widest width of @p shape among @p available that serves @p transpose, or 0.
inline int64_t
    widestServing(Shape shape, const Transpose& transpose, const std::vector<Variant>& available)
{
    int64_t widest = 0;
    for(const auto& variant : available)
    {
        if(variant.shape == shape && variantServes(variant, transpose))
        {
            widest = std::max(widest, variant.width);
        }
    }
    return widest;
}

/// The largest small extent at which a narrow shape replaces a scalar (width 1) tile.
constexpr int64_t NARROW_OVER_SCALAR_TILE_MAX = 48;
/// The widest tile width a 16-byte tile replaces.
constexpr int64_t TILE_U_REPLACES_MAX = 2;
/// The least workgroups (tiles times batch walkers) at which the tall 16-byte tile replaces
/// the square one on unaligned output lines (below it the square tile's grid is wider).
constexpr int64_t TILE_U_TALL_MIN_BLOCKS = 2048;

/// The run-time choice among the kernels an engine ships (@p available) for @p transpose.
/// Within a shape the widest serving width wins: wider vectors move the same bytes in
/// fewer, larger accesses and the block's work is the same for every width (on gfx950 the
/// widest runs markedly faster than the scalar one). Between shapes the tile is the default; a narrow
/// shape, which vectorizes along the long extent only, replaces it when the small extent
/// holds the tile back: when the narrow shape gets a wider vector (a 3x3 filter's 9
/// columns force a tile to width 1), when the small extent is at most 3 lines (a tile then
/// runs at most 3 of its 64), or when the tile is scalar anyway and the small extent is at
/// most NARROW_OVER_SCALAR_TILE_MAX. Where both narrow shapes apply, the one along the
/// smaller extent.
inline std::optional<Variant> selectVariant(const Transpose& transpose,
                                            const std::vector<Variant>& available)
{
    const auto tile = widestServing(Shape::TILE, transpose, available);
    std::optional<Variant> narrow;
    int64_t narrowSmall = 0;
    for(const auto& [shape, small] : {std::pair{Shape::NARROW_COLS, transpose.cols},
                                      std::pair{Shape::NARROW_ROWS, transpose.rows}})
    {
        const auto width = widestServing(shape, transpose, available);
        const bool replacesTile = tile == 0 || width > tile || small <= 3
                                  || (tile == 1 && small <= NARROW_OVER_SCALAR_TILE_MAX);
        if(width > 0 && replacesTile && (!narrow || small < narrowSmall))
        {
            narrow = Variant{shape, width};
            narrowSmall = small;
        }
    }
    if(narrow)
    {
        return narrow;
    }
    // A scalar (or 2-wide) tile moves 16-byte vectors instead when the engine ships the
    // 16-byte tiles: the tall one where the output lines (rows long) are unaligned and the
    // grid stays wide, the square one otherwise.
    if(tile > 0 && tile <= TILE_U_REPLACES_MAX)
    {
        const Variant tall{SHAPE_TILE_U_TALL, 8};
        const Variant square{SHAPE_TILE_U, 8};
        const auto ships = [&](const Variant& v) {
            return std::find(available.begin(), available.end(), v) != available.end()
                   && variantServes(v, transpose);
        };
        if(transpose.rows % 8 != 0 && ships(tall)
           && gridBlocks(SHAPE_TILE_U_TALL, transpose)
                      * std::min<int64_t>(transpose.batch, contract::MAX_GRID_Z)
                  >= TILE_U_TALL_MIN_BLOCKS)
        {
            return tall;
        }
        if(ships(square))
        {
            return square;
        }
    }
    return tile > 0 ? std::optional<Variant>(Variant{Shape::TILE, tile}) : std::nullopt;
}

using conv_aot::archiveOf;

/// The shape a transpose kernel's metadata names as its pipeline.
inline std::optional<Shape> parseShape(const std::string& pipeline)
{
    if(pipeline == "tile")
    {
        return Shape::TILE;
    }
    if(pipeline == "narrow_cols")
    {
        return Shape::NARROW_COLS;
    }
    if(pipeline == "narrow_rows")
    {
        return Shape::NARROW_ROWS;
    }
    if(pipeline == "tile_u")
    {
        return SHAPE_TILE_U;
    }
    if(pipeline == "tile_u_tall")
    {
        return SHAPE_TILE_U_TALL;
    }
    return std::nullopt;
}

/// The variant of @p kernel when it is a transpose kernel of an engine of wave size
/// @p waveSize: packaged code whose metadata names TRANSPOSE_VARIANT, a shape as its
/// pipeline and one of the contract's widths as vector_size_a. No engine decodes such
/// metadata as an instance, so it is never matched.
inline std::optional<Variant> transposeVariantOf(const KernelDefinition& kernel, int64_t waveSize)
{
    const auto field = [&](const char* name) -> const auto* {
        const auto it = kernel.metadata.find(name);
        return it == kernel.metadata.end() ? nullptr : &it->second;
    };
    const auto* variant = field("direct_variant");
    const auto* pipeline = field("pipeline");
    const auto* width = field("vector_size_a");
    const auto* wave = field("wave_size");
    const auto* variantName = variant == nullptr ? nullptr : std::get_if<std::string>(variant);
    const auto* pipelineName = pipeline == nullptr ? nullptr : std::get_if<std::string>(pipeline);
    const auto* widthValue = width == nullptr ? nullptr : std::get_if<int64_t>(width);
    const auto* waveValue = wave == nullptr ? nullptr : std::get_if<int64_t>(wave);
    if(kernel.source.kind != KernelSourceKind::KPACK || variantName == nullptr
       || *variantName != TRANSPOSE_VARIANT || pipelineName == nullptr || widthValue == nullptr
       || waveValue == nullptr || *waveValue != waveSize)
    {
        return std::nullopt;
    }
    const auto shape = parseShape(*pipelineName);
    const auto& widths = contract::VECTOR_WIDTHS;
    if(!shape || std::find(widths.begin(), widths.end(), *widthValue) == widths.end())
    {
        return std::nullopt;
    }
    return Variant{*shape, *widthValue};
}

/// Where a transpose kernel is filed: the engine that loaded it, the archive its code
/// object is read from and its variant.
struct TransposeKey
{
    std::string engine;
    std::string archive;
    Variant variant;

    bool operator<(const TransposeKey& other) const
    {
        return std::tie(engine, archive, variant)
               < std::tie(other.engine, other.archive, other.variant);
    }
};

/// Every transpose kernel the conv AOT engines have loaded (HelperRegistry.hpp). Each
/// engine's KernelPrepareFn files its own.
inline HelperRegistry<TransposeKey>& transposeRegistry()
{
    static HelperRegistry<TransposeKey> s_registry;
    return s_registry;
}

/// The variants @p engine serves in @p archive, each by exactly one kernel.
inline std::vector<Variant> transposeVariants(std::string_view engine, const std::string& archive)
{
    std::vector<Variant> found;
    for(const auto& key : transposeRegistry().keys([&](const TransposeKey& candidate) {
            return candidate.engine == engine && candidate.archive == archive;
        }))
    {
        found.push_back(key.variant);
    }
    return found;
}

/// Where a ConvNchwPrep or ConvNchwTail kernel is filed: the engine that loaded it and its
/// archive.
struct BundleKey
{
    std::string engine;
    std::string archive;

    bool operator<(const BundleKey& other) const
    {
        return std::tie(engine, archive) < std::tie(other.engine, other.archive);
    }
};

/// Every ConvNchwPrep kernel the conv AOT engines have loaded.
inline HelperRegistry<BundleKey>& prepRegistry()
{
    static HelperRegistry<BundleKey> s_registry;
    return s_registry;
}

/// Every ConvNchwTail kernel the conv AOT engines have loaded.
inline HelperRegistry<BundleKey>& tailRegistry()
{
    static HelperRegistry<BundleKey> s_registry;
    return s_registry;
}

/// Whether @p kernel is packaged code of an engine of wave size @p waveSize whose metadata
/// names TRANSPOSE_VARIANT and the pipeline @p pipeline.
inline bool
    isPipelineKernel(const KernelDefinition& kernel, int64_t waveSize, std::string_view pipeline)
{
    const auto field = [&](const char* name) -> const auto* {
        const auto it = kernel.metadata.find(name);
        return it == kernel.metadata.end() ? nullptr : &it->second;
    };
    const auto* variant = field("direct_variant");
    const auto* pipelineField = field("pipeline");
    const auto* wave = field("wave_size");
    const auto* variantName = variant == nullptr ? nullptr : std::get_if<std::string>(variant);
    const auto* pipelineName
        = pipelineField == nullptr ? nullptr : std::get_if<std::string>(pipelineField);
    const auto* waveValue = wave == nullptr ? nullptr : std::get_if<int64_t>(wave);
    return kernel.source.kind == KernelSourceKind::KPACK && variantName != nullptr
           && *variantName == TRANSPOSE_VARIANT && pipelineName != nullptr
           && *pipelineName == pipeline && waveValue != nullptr && *waveValue == waveSize;
}

/// Whether @p kernel is a ConvNchwPrep kernel of an engine of wave size @p waveSize.
inline bool isPrepKernel(const KernelDefinition& kernel, int64_t waveSize)
{
    return isPipelineKernel(kernel, waveSize, "prep");
}

/// Whether @p kernel is a ConvNchwTail kernel of an engine of wave size @p waveSize.
inline bool isTailKernel(const KernelDefinition& kernel, int64_t waveSize)
{
    return isPipelineKernel(kernel, waveSize, "tail");
}

/// Every ConvNcdhwGather16 and ConvNcdhwScatter16 kernel the conv AOT engines have loaded:
/// an engine bundle ships the one of its direction.
inline HelperRegistry<BundleKey>& resampleRegistry()
{
    static HelperRegistry<BundleKey> s_registry;
    return s_registry;
}

/// Every ConvNcdhwPlanes16 kernel the conv AOT engines have loaded.
inline HelperRegistry<BundleKey>& planeRegistry()
{
    static HelperRegistry<BundleKey> s_registry;
    return s_registry;
}

/// Stages operand @p operand as the copy @p args describes (ConvNcdhwPlanes16) at the end of
/// @p staging; its size is the kernel's side, of an output the one it writes.
inline void
    stagePlanes(Staging& staging, size_t operand, bool input, const resample::PlaneArgs& args)
{
    StagedOperand staged{
        operand,
        input,
        {},
        alignStaging(staging.workspaceBytes),
        int64_t{args.sum != 0 ? 4 : 2} * args.batch * args.run
            * (input ? int64_t{args.cols} * args.dstRows : int64_t{args.rows} * args.srcCols)};
    staged.planes = args;
    staging.workspaceBytes = staged.offset + staged.bytes;
    staging.operands.push_back(staged);
}

/// Stages operand @p operand of a native-NCHW kernel, an NCDHW activation of @p images images
/// (@p planes per volume) of @p channels channels and @p pixels pixels, as packed NCHW images
/// at the end of @p staging: ConvNcdhwPlanes16 copies an input's before the convolution and an
/// output's after it. An input of @p realChannels > 0 channels in the graph's tensor is
/// zero-padded to @p channels.
inline void planeCopy(Staging& staging,
                      size_t operand,
                      bool input,
                      int64_t planes,
                      int64_t images,
                      int64_t channels,
                      int64_t pixels,
                      int64_t realChannels = 0)
{
    const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
    const auto rows = realChannels > 0 ? realChannels : channels;
    stagePlanes(staging,
                operand,
                input,
                input ? resample::PlaneArgs{i32(images / planes),
                                            i32(rows),
                                            i32(planes),
                                            i32(pixels),
                                            i32(channels),
                                            i32(planes)}
                      : resample::PlaneArgs{i32(images / planes),
                                            i32(planes),
                                            i32(channels),
                                            i32(pixels),
                                            i32(planes),
                                            i32(channels)});
}

/// Stages the NCDHW image tensor @p operand of a native-NCHW kernel that runs a filter of
/// @p taps depth taps and depth padding @p lead over it (stride 1) as @p images images of
/// @p channels = C * taps channels, one per output plane (@p planes per volume): an input's
/// planes are gathered before the convolution, an output's fp32 images summed into the tensor after.
inline void windowCopy(Staging& staging,
                       size_t operand,
                       bool input,
                       int64_t planes,
                       int64_t images,
                       int64_t channels,
                       int64_t pixels,
                       int64_t taps,
                       int64_t lead)
{
    const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
    const auto depth = planes + taps - 1 - 2 * lead;
    stagePlanes(staging,
                operand,
                input,
                input ? resample::PlaneArgs{i32(images / planes),
                                            i32(channels),
                                            i32(planes),
                                            i32(pixels),
                                            i32(channels),
                                            i32(depth),
                                            i32(taps),
                                            i32(lead),
                                            0}
                      : resample::PlaneArgs{i32(images / planes),
                                            i32(planes),
                                            i32(channels / taps),
                                            i32(pixels),
                                            i32(depth),
                                            i32(channels),
                                            i32(taps),
                                            i32(lead),
                                            1});
}

/// The grid of the resample or plane-copy launch of @p operand; 0 when it cannot run.
inline int64_t resampleGrid(const StagedOperand& operand)
{
    return operand.samples ? resample::gridBlocks(*operand.samples)
                           : resample::planeGridBlocks(*operand.planes);
}

/// The kernel @p engine ships in @p archive that makes the copy of a sampled or plane-copied
/// @p operand.
inline std::optional<KernelDefinition> resampleKernel(std::string_view engine,
                                                      const std::string& archive,
                                                      const StagedOperand& operand)
{
    return (operand.samples ? resampleRegistry() : planeRegistry())
        .find(BundleKey{std::string(engine), archive});
}

/// The arguments of a resample launch as the kernels take them, in resample::Args' order.
inline std::array<int32_t, resample::ARG_COUNT> resampleValues(const resample::Args& args)
{
    return {args.batch,
            args.channels,
            args.di,
            args.hi,
            args.wi,
            args.strideD,
            args.strideH,
            args.strideW,
            args.dout,
            args.ho,
            args.wo};
}

/// Files @p kernel when it is a transpose kernel of @p engine (wave size @p waveSize), or
/// its ConvNchwPrep, ConvNchwTail or NCDHW resample kernel; returns whether it was one.
inline bool fileTranspose(std::string_view engine, int64_t waveSize, const KernelDefinition& kernel)
{
    if(isPrepKernel(kernel, waveSize))
    {
        prepRegistry().add(BundleKey{std::string(engine), archiveOf(kernel)}, kernel);
        return true;
    }
    if(isTailKernel(kernel, waveSize))
    {
        tailRegistry().add(BundleKey{std::string(engine), archiveOf(kernel)}, kernel);
        return true;
    }
    if(isPipelineKernel(kernel, waveSize, "gather3d")
       || isPipelineKernel(kernel, waveSize, "scatter3d"))
    {
        resampleRegistry().add(BundleKey{std::string(engine), archiveOf(kernel)}, kernel);
        return true;
    }
    if(isPipelineKernel(kernel, waveSize, "planes3d"))
    {
        planeRegistry().add(BundleKey{std::string(engine), archiveOf(kernel)}, kernel);
        return true;
    }
    const auto variant = transposeVariantOf(kernel, waveSize);
    if(variant)
    {
        transposeRegistry().add(TransposeKey{std::string(engine), archiveOf(kernel), *variant},
                                kernel);
    }
    return variant.has_value();
}

/// The variant each staged operand of @p staging launches, among the transposes @p engine
/// ships in @p archive (the convolution kernel's own); nullopt when one has none, so the
/// engine does not serve the graph with that kernel.
inline std::optional<std::vector<Variant>>
    stagingVariants(std::string_view engine, const std::string& archive, const Staging& staging)
{
    if(staging.operands.empty())
    {
        return std::vector<Variant>{};
    }
    const auto available = transposeVariants(engine, archive);
    std::vector<Variant> chosen;
    for(const auto& operand : staging.operands)
    {
        if(operand.flip)
        {
            // No transpose kernel: ConvNchwPrep makes the copy (placeholder, never launched).
            chosen.push_back(Variant{Shape::TILE, 1});
            continue;
        }
        if(operand.samples || operand.planes)
        {
            // No transpose kernel: the resample kernels make the copy (placeholder).
            if(!resampleKernel(engine, archive, operand) || resampleGrid(operand) < 1)
            {
                return std::nullopt;
            }
            chosen.push_back(Variant{Shape::TILE, 1});
            continue;
        }
        const auto variant = selectVariant(operand.transpose, available);
        if(!variant)
        {
            return std::nullopt;
        }
        chosen.push_back(*variant);
    }
    return chosen;
}

/// The ABI every ConvNchwTranspose16* kernel shares (ConvNchwTransposeContract.hpp).
inline const std::vector<KernelArgument>& transposeSignature()
{
    static const std::vector<KernelArgument> s_signature{
        {"global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, "src"},
        {"global_buffer", static_cast<uint32_t>(sizeof(void*)), 8, "dst"},
        {"by_value", static_cast<uint32_t>(sizeof(int32_t)), 16, "batch"},
        {"by_value", static_cast<uint32_t>(sizeof(int32_t)), 20, "rows"},
        {"by_value", static_cast<uint32_t>(sizeof(int32_t)), 24, "cols"}};
    return s_signature;
}

/// The ABI of ConvNcdhwGather16 and ConvNcdhwScatter16 (ConvNcdhwResampleContract.hpp).
inline const std::vector<KernelArgument>& resampleSignature()
{
    static const std::vector<KernelArgument> s_signature
        = conv_aot::kernelSignature({{"src", true},
                                     {"dst", true},
                                     {"batch", false},
                                     {"channels", false},
                                     {"di", false},
                                     {"hi", false},
                                     {"wi", false},
                                     {"strideD", false},
                                     {"strideH", false},
                                     {"strideW", false},
                                     {"dout", false},
                                     {"ho", false},
                                     {"wo", false}});
    return s_signature;
}

/// The ABI of ConvNcdhwPlanes16 (ConvNcdhwResampleContract.hpp): PlaneLaunch by value.
inline const std::vector<KernelArgument>& planeSignature()
{
    static const std::vector<KernelArgument> s_signature{
        {"by_value", static_cast<uint32_t>(sizeof(resample::PlaneLaunch)), 0, "launch"}};
    return s_signature;
}

/// One staged operand ready to launch: its loaded transpose and its i32 arguments, or, for a
/// sampled or plane-copied operand, that copy's kernel, whose arguments are the operand's own.
struct PreparedTranspose
{
    IngestorKernelCode code;
    StagedOperand operand;
    std::array<int32_t, 3> values;
};

/// Loads the transpose of every operand of @p staging, the variant stagingVariants chose
/// in @p archive. Throws when one is missing: the matcher refused such a kernel.
inline std::vector<PreparedTranspose>
    prepareTransposes(const compilation::KpackKernelLoader& loader,
                      const MatchContext& context,
                      std::string_view engine,
                      const std::string& archive,
                      const Staging& staging)
{
    const auto variants = stagingVariants(engine, archive, staging);
    if(!variants)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string(engine) + " has no NCHW transpose kernel for an operand of the graph");
    }
    std::vector<PreparedTranspose> prepared;
    for(size_t i = 0; i < staging.operands.size(); ++i)
    {
        const auto& operand = staging.operands[i];
        if(operand.flip)
        {
            continue;
        }
        if(operand.samples || operand.planes)
        {
            const auto kernel = resampleKernel(engine, archive, operand);
            if(!kernel)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    std::string(engine) + " lost an NCDHW resample kernel it matched with");
            }
            auto code = buildIngestorKernelCode(
                loader, context, *kernel, operand.samples ? resampleSignature() : planeSignature());
            code.setBlockSize(static_cast<unsigned int>(resample::BLOCK_THREADS), 1, 1);
            code.setGridSize(static_cast<unsigned int>(resampleGrid(operand)), 1, 1);
            code.setSharedMemBytes(0);
            prepared.push_back({std::move(code), operand, {}});
            continue;
        }
        const auto& variant = (*variants)[i];
        const auto kernel
            = transposeRegistry().find(TransposeKey{std::string(engine), archive, variant});
        if(!kernel)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string(engine) + " lost an NCHW transpose kernel it matched with");
        }
        auto code = buildIngestorKernelCode(loader, context, *kernel, transposeSignature());
        const auto& t = operand.transpose;
        code.setBlockSize(static_cast<unsigned int>(contract::BLOCK_THREADS), 1, 1);
        code.setGridSize(
            static_cast<unsigned int>(gridBlocks(variant.shape, t)),
            1,
            static_cast<unsigned int>(std::min<int64_t>(t.batch, contract::MAX_GRID_Z)));
        // Every shape stages through statically allocated LDS.
        code.setSharedMemBytes(0);
        prepared.push_back({std::move(code),
                            operand,
                            {static_cast<int32_t>(t.batch),
                             static_cast<int32_t>(t.rows),
                             static_cast<int32_t>(t.cols)}});
    }
    return prepared;
}

/// The ABI of ConvNchwPrep (ConvNchwPrepContract.hpp): Args by value.
inline const std::vector<KernelArgument>& prepSignature()
{
    static const std::vector<KernelArgument> s_signature{
        {"by_value", static_cast<uint32_t>(sizeof(prep::Args)), 0, "args"}};
    return s_signature;
}

/// The preparation of a convolution as one ConvNchwPrep launch: its tasks, with every
/// pointer filled in at launch (launchPrep).
struct PrepPlan
{
    prep::Args args{};
    int64_t blocks = 0;
    /// The staged input of each transpose task, in task order.
    std::vector<StagedOperand> transposes;
    int32_t zeroTask = -1;
    int32_t tableTask = -1;
};

/// The ConvNchwPrep plan of @p staging's input transposes (the variants @p variants chose,
/// one per staged operand), a zero fill of @p zeroBytes (0: none) and @p table (empty: none):
/// one task each, each on its own range of workgroups. nullopt when it has fewer than two
/// tasks (nothing to merge), more than prep::MAX_TASKS, a table longer than
/// prep::TABLE_WORDS or a grid past the i32 range: the caller keeps its separate launches.
inline std::optional<PrepPlan> planPrep(const Staging& staging,
                                        const std::vector<Variant>& variants,
                                        int64_t zeroBytes,
                                        const std::vector<int32_t>& table)
{
    constexpr int64_t I32_MAX = std::numeric_limits<int32_t>::max();
    PrepPlan plan;
    int32_t count = 0;
    int64_t end = 0;
    const auto add = [&](prep::Kind kind, int64_t blocks) -> prep::Task* {
        if(count >= prep::MAX_TASKS || blocks < 1 || end + blocks > I32_MAX)
        {
            return nullptr;
        }
        auto& task = plan.args.tasks[count++];
        task.kind = static_cast<int32_t>(kind);
        end += blocks;
        task.blockEnd = static_cast<int32_t>(end);
        return &task;
    };
    for(size_t i = 0; i < staging.operands.size() && i < variants.size(); ++i)
    {
        const auto& operand = staging.operands[i];
        if(!operand.input || operand.samples)
        {
            // A sampled input keeps its own launch (PreparedPrep::separate).
            continue;
        }
        if(operand.flip)
        {
            const auto& f = operand.transpose;
            constexpr int64_t PER_BLOCK = int64_t{prep::BLOCK_THREADS} * 8;
            const auto total = f.batch * f.rows * f.cols;
            if(total < 1 || total > I32_MAX || f.batch > I32_MAX || f.rows > I32_MAX
               || f.cols > I32_MAX)
            {
                return std::nullopt;
            }
            auto* task = add(prep::Kind::FLIP_SWAP,
                             std::clamp<int64_t>((total + PER_BLOCK - 1) / PER_BLOCK, 1, 4096));
            if(task == nullptr)
            {
                return std::nullopt;
            }
            task->batch = static_cast<int32_t>(f.batch);
            task->rows = static_cast<int32_t>(f.rows);
            task->cols = static_cast<int32_t>(f.cols);
            task->variant = operand.flipFromNhwc ? 1 : 0;
            // A filter padded along K: the task zeroes the rows from the graph's K up.
            task->blocksX = operand.padOffset >= 0 && operand.padOuter
                                ? static_cast<int32_t>(operand.realChannels)
                                : 0;
            plan.transposes.push_back(operand);
            continue;
        }
        if(operand.padOffset >= 0 && !operand.padOuter)
        {
            // Zero-padded along the channels as it is transposed: one gather task.
            constexpr int64_t PER_BLOCK = int64_t{prep::BLOCK_THREADS} * 8;
            const auto& t = operand.transpose;
            const auto total = t.batch * t.rows * t.cols;
            if(total < 1 || total > I32_MAX || t.rows > I32_MAX || t.cols > I32_MAX)
            {
                return std::nullopt;
            }
            auto* task = add(prep::Kind::PAD_TRANSPOSE,
                             std::clamp<int64_t>((total + PER_BLOCK - 1) / PER_BLOCK, 1, 4096));
            if(task == nullptr)
            {
                return std::nullopt;
            }
            task->batch = static_cast<int32_t>(t.batch);
            task->rows = static_cast<int32_t>(operand.realChannels);
            task->cols = static_cast<int32_t>(t.cols);
            task->variant = static_cast<int32_t>(t.rows);
            plan.transposes.push_back(operand);
            continue;
        }
        // The tall 16-byte tile is no task shape of ConvNchwPrep: the square one instead.
        const auto variant
            = variants[i].shape == SHAPE_TILE_U_TALL ? Variant{SHAPE_TILE_U, 8} : variants[i];
        const auto& t = operand.transpose;
        const auto blocksX = gridBlocks(variant.shape, t);
        const auto zcount = std::min<int64_t>(t.batch, contract::MAX_GRID_Z);
        auto* task = add(prep::Kind::TRANSPOSE, blocksX * zcount);
        if(task == nullptr)
        {
            return std::nullopt;
        }
        task->variant = prep::taskVariant(variant.shape, static_cast<int32_t>(variant.width));
        task->batch = static_cast<int32_t>(t.batch);
        task->rows = static_cast<int32_t>(t.rows);
        task->cols = static_cast<int32_t>(t.cols);
        task->blocksX = static_cast<int32_t>(blocksX);
        task->zcount = static_cast<int32_t>(zcount);
        plan.transposes.push_back(operand);
    }
    if(zeroBytes > 0)
    {
        const int64_t units = zeroBytes / prep::ZERO_UNIT_BYTES;
        if(units > I32_MAX)
        {
            return std::nullopt;
        }
        const int64_t perBlock = int64_t{prep::BLOCK_THREADS} * 4;
        const auto blocks = std::clamp<int64_t>((units + perBlock - 1) / perBlock, 1, 8192);
        auto* task = add(prep::Kind::ZERO, blocks);
        if(task == nullptr)
        {
            return std::nullopt;
        }
        task->rows = static_cast<int32_t>(units);
        task->cols = static_cast<int32_t>(zeroBytes % prep::ZERO_UNIT_BYTES);
        plan.zeroTask = count - 1;
    }
    if(!table.empty())
    {
        if(table.size() > static_cast<size_t>(prep::TABLE_WORDS))
        {
            return std::nullopt;
        }
        const auto words = static_cast<int64_t>(table.size());
        auto* task
            = add(prep::Kind::TABLE, (words + prep::BLOCK_THREADS - 1) / prep::BLOCK_THREADS);
        if(task == nullptr)
        {
            return std::nullopt;
        }
        task->rows = static_cast<int32_t>(words);
        std::copy(table.begin(), table.end(), plan.args.words);
        plan.tableTask = count - 1;
    }
    // An NHWC graph's only task is its filter's flipped copy: nothing to merge, one launch.
    const bool nhwcFlipOnly
        = count == 1 && !plan.transposes.empty() && plan.transposes[0].flipFromNhwc;
    if(count < 2 && !nhwcFlipOnly)
    {
        return std::nullopt;
    }
    plan.blocks = end;
    return plan;
}

/// A ConvNchwPrep plan ready to launch: its loaded kernel and plan.
struct PreparedPrep
{
    IngestorKernelCode code;
    PrepPlan plan;
    /// The sampled inputs, which no prep task moves: launched on their own, before it.
    std::vector<PreparedTranspose> separate;
};

namespace detail
{

/// Launches the resample or plane-copy kernel of @p prepared on @p stream from @p src to @p dst.
inline void
    launchResample(const PreparedTranspose& prepared, hipStream_t stream, void* src, void* dst)
{
    if(prepared.operand.planes)
    {
        const auto end = static_cast<int32_t>(resampleGrid(prepared.operand));
        resample::PlaneLaunch launch{};
        launch.tasks[0] = {src, dst, *prepared.operand.planes, end};
        launch.tasks[1].blockEnd = end;
        std::array<void*, 1> params{static_cast<void*>(&launch)};
        prepared.code.kernelForStream(stream).launchWithParams(stream, params.data());
        return;
    }
    auto values = resampleValues(*prepared.operand.samples);
    std::vector<void*> params{static_cast<void*>(&src), static_cast<void*>(&dst)};
    for(auto& value : values)
    {
        params.push_back(&value);
    }
    prepared.code.kernelForStream(stream).launchWithParams(stream, params.data());
}

} // namespace detail

/// Whether @p engine can make a flipped filter copy in @p archive: it ships ConvNchwPrep
/// there (the copy has no separate launch).
inline bool flipFilterServed(std::string_view engine, const std::string& archive)
{
    return prepRegistry().find(BundleKey{std::string(engine), archive}).has_value();
}

/// The prepared ConvNchwPrep launch of @p staging's inputs, a zero fill of @p zeroBytes
/// and @p table, when @p engine ships ConvNchwPrep in @p archive and planPrep merges them;
/// nullopt otherwise (the caller keeps its separate launches).
inline std::optional<PreparedPrep> preparePrep(const compilation::KpackKernelLoader& loader,
                                               const MatchContext& context,
                                               std::string_view engine,
                                               const std::string& archive,
                                               const Staging& staging,
                                               int64_t zeroBytes,
                                               const std::vector<int32_t>& table)
{
    const auto kernel = prepRegistry().find(BundleKey{std::string(engine), archive});
    const auto variants = stagingVariants(engine, archive, staging);
    if(!kernel || !variants)
    {
        return std::nullopt;
    }
    auto plan = planPrep(staging, *variants, zeroBytes, table);
    if(!plan)
    {
        return std::nullopt;
    }
    auto code = buildIngestorKernelCode(loader, context, *kernel, prepSignature());
    code.setBlockSize(static_cast<unsigned int>(prep::BLOCK_THREADS), 1, 1);
    code.setGridSize(static_cast<unsigned int>(plan->blocks), 1, 1);
    // Every task stages through statically allocated LDS.
    code.setSharedMemBytes(0);
    Staging sampled;
    for(const auto& operand : staging.operands)
    {
        if(operand.input && operand.samples)
        {
            sampled.operands.push_back(operand);
        }
    }
    return PreparedPrep{std::move(code),
                        std::move(*plan),
                        prepareTransposes(loader, context, engine, archive, sampled)};
}

namespace detail
{

/// Where the transpose of staged input @p operand reads: its zero-padded NCHW copy when
/// it has one, else the graph's tensor @p tensor.
inline void* inputSource(const StagedOperand& operand, void* tensor, void* workspace)
{
    return operand.padOffset >= 0 ? static_cast<char*>(workspace) + operand.padOffset : tensor;
}

/// Makes @p operand's zero-padded NCHW copy (nothing for an unpadded one): per image the
/// graph's realChannels * pixels 16-bit elements, then zeros up to the padded channels.
inline void
    padInput(const StagedOperand& operand, hipStream_t stream, void* tensor, void* workspace)
{
    if(operand.padOffset < 0 || !operand.input)
    {
        return;
    }
    const auto& t = operand.transpose;
    constexpr int64_t ELEMENT_BYTES = 2;
    if(operand.padOuter)
    {
        const auto whole = static_cast<size_t>(t.batch * t.rows * t.cols * ELEMENT_BYTES);
        const auto real
            = static_cast<size_t>(operand.realChannels * t.rows * t.cols * ELEMENT_BYTES);
        auto* copy = static_cast<char*>(workspace) + operand.padOffset;
        if(hipMemcpyAsync(copy, tensor, real, hipMemcpyDeviceToDevice, stream) != hipSuccess
           || hipMemsetAsync(copy + real, 0, whole - real, stream) != hipSuccess)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                           "NCHW filter padding launch failed");
        }
        return;
    }
    const auto srcPitch = static_cast<size_t>(operand.realChannels * t.cols * ELEMENT_BYTES);
    const auto dstPitch = static_cast<size_t>(t.rows * t.cols * ELEMENT_BYTES);
    auto* dst = static_cast<char*>(workspace) + operand.padOffset;
    const auto images = static_cast<size_t>(t.batch);
    const auto copied = hipMemcpy2DAsync(
        dst, dstPitch, tensor, srcPitch, srcPitch, images, hipMemcpyDeviceToDevice, stream);
    const auto zeroed
        = hipMemset2DAsync(dst + srcPitch, dstPitch, 0, dstPitch - srcPitch, images, stream);
    if(copied != hipSuccess || zeroed != hipSuccess)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       "NCHW channel padding launch failed");
    }
}

} // namespace detail

/// Launches @p prepared on @p stream: the staged inputs from @p tensors into their copies
/// in @p workspace, the zero fill at @p zero and the table at @p table.
inline void launchPrep(const PreparedPrep& prepared,
                       hipStream_t stream,
                       const std::array<void*, 3>& tensors,
                       void* workspace,
                       void* zero,
                       void* table)
{
    for(const auto& sampled : prepared.separate)
    {
        detail::launchResample(sampled,
                               stream,
                               tensors[sampled.operand.operand],
                               static_cast<char*>(workspace) + sampled.operand.offset);
    }
    auto args = prepared.plan.args;
    for(size_t i = 0; i < prepared.plan.transposes.size(); ++i)
    {
        const auto& operand = prepared.plan.transposes[i];
        // A padded operand's task reads the graph's tensor: it pads as it copies.
        args.tasks[i].src = tensors[operand.operand];
        args.tasks[i].dst = static_cast<char*>(workspace) + operand.offset;
    }
    if(prepared.plan.zeroTask >= 0)
    {
        args.tasks[prepared.plan.zeroTask].dst = zero;
    }
    if(prepared.plan.tableTask >= 0)
    {
        args.tasks[prepared.plan.tableTask].dst = table;
    }
    std::array<void*, 1> params{static_cast<void*>(&args)};
    prepared.code.kernelForStream(stream).launchWithParams(stream, params.data());
}

namespace tail = hkp_conv_nchw_tail;

/// The most output elements a ConvNchwTail launch takes: above it the fold/cast and the
/// transpose stay, each at its full memory rate.
constexpr int64_t TAIL_MAX_ELEMENTS = int64_t{1} << 21;

/// The most fp32 partial sums (slabs times output elements) a ConvNchwTail launch reads:
/// above it the vector fold reads them faster than the tile does.
constexpr int64_t TAIL_MAX_PARTIALS = int64_t{1} << 23;

/// Where the fp32 partial sums of a staged NHWC output lie in the workspace, as
/// ConvNchwTailContract.hpp addresses them, and the output's 16-bit type.
struct TailSource
{
    int64_t slabs;
    int64_t slabStride;
    int64_t perGroup;
    int64_t groupStride;
    int64_t batchStride;
    bool bf16;
};

/// The fp32 partial sums a wgrad plan's last step folds (a two-stage reduce, or the cast of
/// a direct pipeline's fp32 dW), as ConvNchwTail reads them: @p replicas slabs of the
/// [groups][replicas][wgM][wgN] workspace (conv_wgrad_workspace_reduce). Served only when
/// @p staging holds dW as an output whose copy is that [wgM * groups][wgN] matrix; nullopt
/// otherwise (the plan keeps its fold and dW's transpose). One rule for every wgrad engine.
inline std::optional<TailSource> wgradFoldTailSource(
    const Staging& staging, int64_t replicas, int64_t wgM, int64_t wgN, int64_t groups, bool bf16)
{
    const auto* dw = staging.find(2);
    if(dw == nullptr || dw->input || replicas < 1 || wgM < 1 || groups < 1
       || dw->transpose.batch != wgM * groups || dw->transpose.rows * dw->transpose.cols != wgN)
    {
        return std::nullopt;
    }
    return TailSource{replicas, wgM * wgN, wgM, replicas * wgM * wgN, wgN, bf16};
}

/// The fp32 partial sums of a split-C fold into a staged NHWC output, as ConvNchwTail reads
/// them: @p splitBytes of whole [slabs][output elements] fp32 slabs. Served only when
/// @p staging holds the output (operand 2) as an output copy and the bytes are a whole,
/// nonzero number of its slabs; nullopt otherwise (the plan keeps its fold and the output's
/// transpose). The dgrad engine's split-C flex kernels fold through it.
inline std::optional<TailSource>
    splitFoldTailSource(const Staging& staging, int64_t splitBytes, bool bf16)
{
    const auto* output = staging.find(2);
    if(output == nullptr || output->input)
    {
        return std::nullopt;
    }
    const auto& t = output->transpose;
    const int64_t elems = t.batch * t.rows * t.cols;
    if(elems < 1 || splitBytes < elems * 4 || splitBytes % (elems * 4) != 0)
    {
        return std::nullopt;
    }
    return TailSource{splitBytes / (elems * 4),
                      elems,
                      std::numeric_limits<int32_t>::max(),
                      0,
                      t.rows * t.cols,
                      bf16};
}

/// A ConvNchwTail launch's arguments but the pointers, its grid and the operand it writes.
struct TailPlan
{
    tail::Args args{};
    int64_t blocks = 0;
    size_t operand = 0;
};

/// The ConvNchwTail launch that folds @p source into @p staging's staged output and stores
/// it NCHW, when the graph's output is staged, at most TAIL_MAX_ELEMENTS elements and its
/// partials at most TAIL_MAX_PARTIALS; nullopt otherwise (the caller keeps its fold and the
/// output transpose).
inline std::optional<TailPlan> planTail(const Staging& staging, const TailSource& source)
{
    constexpr int64_t I32_MAX = std::numeric_limits<int32_t>::max();
    const StagedOperand* output = nullptr;
    for(const auto& operand : staging.operands)
    {
        if(!operand.input)
        {
            output = &operand;
        }
    }
    if(output == nullptr || output->samples || output->planes)
    {
        return std::nullopt;
    }
    const auto& t = output->transpose;
    if(t.batch < 1 || t.rows < 1 || t.cols < 1 || t.batch > I32_MAX || t.rows > I32_MAX
       || t.cols > I32_MAX || t.batch * t.rows * t.cols > TAIL_MAX_ELEMENTS || source.slabs < 1
       || source.slabs * t.batch * t.rows * t.cols > TAIL_MAX_PARTIALS || source.slabs > I32_MAX
       || source.perGroup < 1 || source.perGroup > I32_MAX)
    {
        return std::nullopt;
    }
    const auto ceilDiv = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
    // A tile of at most 32 rows keeps at least 16 columns.
    static_assert(tail::TILE_ELEMENTS / 32 >= 16, "conv NCHW tail tile shape");
    const int64_t tileRows = std::min<int64_t>(t.rows, 32);
    const int64_t tileCols = std::min<int64_t>(t.cols, tail::TILE_ELEMENTS / tileRows);
    const auto tilesRows = ceilDiv(t.rows, tileRows);
    const auto tilesCols = ceilDiv(t.cols, tileCols);
    const auto blocks = t.batch * tilesRows * tilesCols;
    if(blocks > I32_MAX)
    {
        return std::nullopt;
    }
    TailPlan plan;
    auto& args = plan.args;
    args.slabStride = source.slabStride;
    args.groupStride = source.groupStride;
    args.batchStride = source.batchStride;
    args.slabs = static_cast<int32_t>(source.slabs);
    args.batch = static_cast<int32_t>(t.batch);
    args.rows = static_cast<int32_t>(t.rows);
    args.cols = static_cast<int32_t>(t.cols);
    args.perGroup = static_cast<int32_t>(source.perGroup);
    args.tileRows = static_cast<int32_t>(tileRows);
    args.tileCols = static_cast<int32_t>(tileCols);
    args.tilesRows = static_cast<int32_t>(tilesRows);
    args.tilesCols = static_cast<int32_t>(tilesCols);
    args.bf16 = source.bf16 ? 1 : 0;
    plan.blocks = blocks;
    plan.operand = output->operand;
    return plan;
}

/// A ConvNchwTail launch ready to run: its loaded kernel and plan.
struct PreparedTail
{
    IngestorKernelCode code;
    TailPlan plan;
};

/// The ABI of ConvNchwTail (ConvNchwTailContract.hpp): Args by value.
inline const std::vector<KernelArgument>& tailSignature()
{
    static const std::vector<KernelArgument> s_signature{
        {"by_value", static_cast<uint32_t>(sizeof(tail::Args)), 0, "args"}};
    return s_signature;
}

/// The ConvNchwTail kernel @p engine ships in @p archive and its launch planTail(@p staging,
/// @p source), when both exist; nullopt otherwise. The one check prepareTail runs, for a
/// caller that must know before preparing whether the tail will run (a plan that drops a
/// zero fill because the tail folds only the slabs it wrote).
inline std::optional<std::pair<KernelDefinition, TailPlan>> findTail(std::string_view engine,
                                                                     const std::string& archive,
                                                                     const Staging& staging,
                                                                     const TailSource& source)
{
    auto kernel = tailRegistry().find(BundleKey{std::string(engine), archive});
    auto plan = kernel ? planTail(staging, source) : std::nullopt;
    if(!plan)
    {
        return std::nullopt;
    }
    return std::make_pair(std::move(*kernel), *plan);
}

/// The prepared ConvNchwTail launch of findTail(@p engine, @p archive, @p staging,
/// @p source); nullopt when findTail finds none.
inline std::optional<PreparedTail> prepareTail(const compilation::KpackKernelLoader& loader,
                                               const MatchContext& context,
                                               std::string_view engine,
                                               const std::string& archive,
                                               const Staging& staging,
                                               const TailSource& source)
{
    const auto found = findTail(engine, archive, staging, source);
    if(!found)
    {
        return std::nullopt;
    }
    const auto& [kernel, plan] = *found;
    auto code = buildIngestorKernelCode(loader, context, kernel, tailSignature());
    code.setBlockSize(static_cast<unsigned int>(tail::BLOCK_THREADS), 1, 1);
    code.setGridSize(static_cast<unsigned int>(plan.blocks), 1, 1);
    // The tile stages through statically allocated LDS.
    code.setSharedMemBytes(0);
    return PreparedTail{std::move(code), plan};
}

/// Launches @p prepared on @p stream: the partial sums at @p partials folded into the
/// graph's output tensor among @p tensors.
inline void launchTail(const PreparedTail& prepared,
                       hipStream_t stream,
                       const void* partials,
                       const std::array<void*, 3>& tensors)
{
    auto args = prepared.plan.args;
    args.src = static_cast<const float*>(partials);
    args.dst = tensors[prepared.plan.operand];
    std::array<void*, 1> params{static_cast<void*>(&args)};
    prepared.code.kernelForStream(stream).launchWithParams(stream, params.data());
}

namespace detail
{

/// Launches on @p stream the transposes of @p prepared on the inputs (@p inputs) or on
/// the output: launchInputTransposes, launchOutputTransposes.
inline void launchTransposes(const std::vector<PreparedTranspose>& prepared,
                             hipStream_t stream,
                             bool inputs,
                             const std::array<void*, 3>& tensors,
                             void* workspace)
{
    for(const auto& transpose : prepared)
    {
        const auto& [code, operand, values] = transpose;
        if(operand.input != inputs)
        {
            continue;
        }
        void* copy = static_cast<char*>(workspace) + operand.offset;
        if(inputs)
        {
            padInput(operand, stream, tensors[operand.operand], workspace);
        }
        void* src = inputs ? inputSource(operand, tensors[operand.operand], workspace) : copy;
        void* dst = inputs ? copy : tensors[operand.operand];
        if(operand.samples || operand.planes)
        {
            launchResample(transpose, stream, src, dst);
            continue;
        }
        std::array<void*, 5> params{static_cast<void*>(&src),
                                    static_cast<void*>(&dst),
                                    const_cast<int32_t*>(values.data()),
                                    const_cast<int32_t*>(&values[1]),
                                    const_cast<int32_t*>(&values[2])};
        code.kernelForStream(stream).launchWithParams(stream, params.data());
    }
}

} // namespace detail

/// Launches on @p stream the transposes of @p prepared that run before the convolution:
/// each staged input from the graph's tensor into its NHWC copy. @p tensors are the
/// graph's operand pointers, in the engine's operand order.
inline void launchInputTransposes(const std::vector<PreparedTranspose>& prepared,
                                  hipStream_t stream,
                                  const std::array<void*, 3>& tensors,
                                  void* workspace)
{
    detail::launchTransposes(prepared, stream, true, tensors, workspace);
}

/// The zero fill of @p bytes as units of a plane-copy launch; 0 when they are no whole units.
inline int64_t planeZeroUnits(int64_t bytes)
{
    return bytes % resample::PLANE_ZERO_UNIT_BYTES == 0 ? bytes / resample::PLANE_ZERO_UNIT_BYTES
                                                        : 0;
}

/// Makes the two input plane copies of @p prepared, and the zero fill of @p zeroBytes, one
/// launch of the first copy's kernel (launchPlaneInputs); false, and nothing changed, for any
/// other staging or a grid past the i32 range.
inline bool mergePlaneInputs(std::vector<PreparedTranspose>& prepared, int64_t zeroBytes)
{
    if(prepared.size() != 2 || !prepared[0].operand.planes || !prepared[1].operand.planes
       || !prepared[0].operand.input || !prepared[1].operand.input
       || (zeroBytes > 0 && planeZeroUnits(zeroBytes) == 0))
    {
        return false;
    }
    const auto blocks = resampleGrid(prepared[0].operand) + resampleGrid(prepared[1].operand)
                        + resample::planeZeroBlocks(planeZeroUnits(zeroBytes));
    if(blocks > std::numeric_limits<int32_t>::max())
    {
        return false;
    }
    prepared[0].code.setGridSize(static_cast<unsigned int>(blocks), 1, 1);
    return true;
}

/// The one launch mergePlaneInputs prepared; @p zero: what it zeroes.
inline void launchPlaneInputs(const std::vector<PreparedTranspose>& prepared,
                              hipStream_t stream,
                              const std::array<void*, 3>& tensors,
                              void* workspace,
                              void* zero,
                              int64_t zeroBytes)
{
    resample::PlaneLaunch launch{};
    int64_t end = 0;
    for(size_t i = 0; i < prepared.size(); ++i)
    {
        const auto& operand = prepared[i].operand;
        end += resampleGrid(operand);
        launch.tasks[i] = {tensors[operand.operand],
                           static_cast<char*>(workspace) + operand.offset,
                           *operand.planes,
                           static_cast<int32_t>(end)};
    }
    launch.zero = zero;
    launch.zeroUnits = planeZeroUnits(zeroBytes);
    std::array<void*, 1> params{static_cast<void*>(&launch)};
    prepared[0].code.kernelForStream(stream).launchWithParams(stream, params.data());
}

/// Launches on @p stream the transposes of @p prepared that run after the convolution:
/// the staged output from its NHWC copy into the graph's tensor.
inline void launchOutputTransposes(const std::vector<PreparedTranspose>& prepared,
                                   hipStream_t stream,
                                   const std::array<void*, 3>& tensors,
                                   void* workspace)
{
    detail::launchTransposes(prepared, stream, false, tensors, workspace);
}

/// @p tensors with each plane-copied operand of @p staging replaced by its packed NCHW copy in
/// @p workspace: the activations a native-NCHW kernel addresses.
inline std::array<void*, 3>
    planeOperands(const Staging& staging, const std::array<void*, 3>& tensors, void* workspace)
{
    auto pointers = tensors;
    for(const auto& operand : staging.operands)
    {
        if(operand.planes)
        {
            pointers[operand.operand] = static_cast<char*>(workspace) + operand.offset;
        }
    }
    return pointers;
}

/// @p tensors with each staged operand replaced by its NHWC copy in @p workspace: the
/// pointers the convolution's kernels address.
inline std::array<void*, 3>
    kernelOperands(const Staging& staging, const std::array<void*, 3>& tensors, void* workspace)
{
    auto pointers = tensors;
    for(const auto& operand : staging.operands)
    {
        pointers[operand.operand] = static_cast<char*>(workspace) + operand.offset;
    }
    return pointers;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw
