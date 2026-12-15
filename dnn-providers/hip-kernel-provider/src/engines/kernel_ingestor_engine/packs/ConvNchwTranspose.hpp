// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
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
#include "engines/kernel_ingestor_engine/descriptors/rocKE/gfx950_conv_dgrad_aot/ConvNchwTransposeContract.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/HelperRegistry.hpp"

/// @file ConvNchwTranspose.hpp
/// NCHW support for the conv AOT engines (hipkernel:Gfx950ConvFwdAot,
/// hipkernel:Gfx942ConvFwdAot, hipkernel:Gfx1250ConvFwdAot, hipkernel:Gfx950ConvDgradAot,
/// hipkernel:Gfx942ConvDgradAot, hipkernel:Gfx1250ConvDgradAot). Their kernels address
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
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
using hipdnn_plugin_sdk::ingestor::MatchContext;

/// The direct_variant every transpose kernel's metadata names.
constexpr std::string_view TRANSPOSE_VARIANT = "nchw_transpose";
/// Where each NHWC copy starts in the workspace, past the convolution's own regions.
constexpr int64_t STAGING_ALIGNMENT = 256;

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

    /// The transpose between the graph's NCHW tensor and its NHWC copy: NCHW to NHWC for
    /// an input, NHWC to NCHW for an output.
    Transpose transpose() const
    {
        return input ? Transpose{outer, channels, spatial} : Transpose{outer, spatial, channels};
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

inline int64_t alignStaging(int64_t bytes)
{
    return (bytes + STAGING_ALIGNMENT - 1) / STAGING_ALIGNMENT * STAGING_ALIGNMENT;
}

/// The staging of @p operands after @p base bytes of the convolution's own workspace;
/// workspaceBytes is @p base when every operand is NHWC.
inline Staging stage(int64_t base, const std::array<Operand, 3>& operands)
{
    Staging staging;
    int64_t end = base;
    for(size_t i = 0; i < operands.size(); ++i)
    {
        const auto& operand = operands[i];
        if(operand.layout != Layout::NCHW)
        {
            continue;
        }
        const auto offset = alignStaging(end);
        staging.operands.push_back({i, operand.input, operand.transpose(), offset, operand.bytes});
        end = offset + operand.bytes;
    }
    staging.workspaceBytes = end;
    return staging;
}

using contract::Shape;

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
    return tile > 0 ? std::optional<Variant>(Variant{Shape::TILE, tile}) : std::nullopt;
}

/// The archive @p kernel's code object is read from, as buildIngestorKernelCode resolves
/// it (for a multi-launch kernel, its first launch's); empty for a definition built
/// outside a descriptor tree.
inline std::string archiveOf(const KernelDefinition& kernel)
{
    const auto& library = kernel.source.library.empty() && !kernel.sources.empty()
                              ? kernel.sources.begin()->second.library
                              : kernel.source.library;
    if(library.empty())
    {
        return {};
    }
    std::error_code ignored;
    const auto origin = std::filesystem::weakly_canonical(kernel.originDirectory, ignored);
    return std::filesystem::weakly_canonical(origin / library, ignored).generic_string();
}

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

/// Files @p kernel when it is a transpose kernel of @p engine (wave size @p waveSize);
/// returns whether it was one.
inline bool fileTranspose(std::string_view engine, int64_t waveSize, const KernelDefinition& kernel)
{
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

/// One staged operand ready to launch: its loaded transpose and its i32 arguments.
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
    for(const auto& [code, operand, values] : prepared)
    {
        if(operand.input != inputs)
        {
            continue;
        }
        void* copy = static_cast<char*>(workspace) + operand.offset;
        void* src = inputs ? tensors[operand.operand] : copy;
        void* dst = inputs ? copy : tensors[operand.operand];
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

/// Launches on @p stream the transposes of @p prepared that run after the convolution:
/// the staged output from its NHWC copy into the graph's tensor.
inline void launchOutputTransposes(const std::vector<PreparedTranspose>& prepared,
                                   hipStream_t stream,
                                   const std::array<void*, 3>& tensors,
                                   void* workspace)
{
    detail::launchTransposes(prepared, stream, false, tensors, workspace);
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
