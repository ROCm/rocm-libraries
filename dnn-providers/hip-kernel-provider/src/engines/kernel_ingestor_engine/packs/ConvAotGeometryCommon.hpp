// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string_view>
#include <vector>

/// @file ConvAotGeometryCommon.hpp
/// What the conv AOT engines (forward on gfx950, gfx942 and gfx1250, dgrad on gfx950, gfx942
/// and gfx1250, wgrad on gfx950 and gfx942) share: the architecture targets, launch geometry,
/// ceiling and magic-number division, the width fold, the tensor-size and buffer-overlap checks, the
/// windowed depthwise kernel's limits and the forward direct kernels' argument block.
/// Pure helpers with no dependency on one engine's problem shape; each engine's geometry
/// header (ConvDgradAotGeometry.hpp, ConvWgradAotGeometry.hpp, Gfx942ConvWgradGeometry.hpp,
/// Gfx950ConvFwdGeometry.hpp, Gfx1250ConvFwdTypes.hpp) brings them into its own namespace.
/// The Python adapters' copy of the launch bounds and the plan digest is
/// rocke/library/builders/common/_conv_aot_common.py.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
{

/// HIP's cap on gridDim.y and gridDim.z (rocKE's HIP_GRID_YZ_MAX in
/// rocke/library/kernels/common/launch_limits.py and its C twin rocke/launch_limits.h).
constexpr int64_t HIP_GRID_YZ_MAX = 65535;
/// The most threads one HIP workgroup takes.
constexpr int64_t HIP_MAX_BLOCK_THREADS = 1024;

constexpr int64_t I32_MAX = std::numeric_limits<int32_t>::max();
constexpr int64_t I32_MIN = std::numeric_limits<int32_t>::min();
/// kernels.common.conv_split_k.ATOMIC_16BIT_MAX_SPLIT_K: the packed 16-bit atomic's
/// accuracy cap (the error grows with the reduction degree).  gfx942 and gfx1250 share
/// this cap; per-arch policies narrow it further (e.g. gfx950's WGRAD_ATOMIC_16BIT_MAX_SPLIT_K
/// is 64).  Declared here so both wgrad geometry headers share one definition.
constexpr int64_t ATOMIC_16BIT_MAX_SPLIT_K = 128;
/// The hardware cap of grid y and z, and of every axis of the direct compute grids.
constexpr int64_t MAX_GRID_DIM = HIP_GRID_YZ_MAX;
/// A dispatch's x extent in work-items is 32-bit.
constexpr int64_t MAX_DISPATCH_ITEMS = (int64_t{1} << 32) - 1;
constexpr int64_t MAX_BLOCK_THREADS = HIP_MAX_BLOCK_THREADS;

/// One kernel launch: its grid and its workgroup's x extent.
struct LaunchGeometry
{
    unsigned int gridX;
    unsigned int gridY;
    unsigned int gridZ;
    unsigned int blockX;
};

/// ceil(a / b) for a >= 0, b > 0, without the overflow of a + b - 1.
inline int64_t ceilDiv(int64_t a, int64_t b)
{
    return a == 0 ? 0 : 1 + (a - 1) / b;
}

/// floor(a / b) for b != 0, Python's // (rounds toward negative infinity).
inline int64_t floorDiv(int64_t a, int64_t b)
{
    const auto q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

/// Where each per-call workspace copy of the conv AOT engines starts, past the regions
/// before it: the NHWC copies of NCHW operands (ConvNchwTranspose.hpp) and the native
/// NCHW kernels' filter staging (ConvNchwNativeFwdGeometry.hpp,
/// ConvNchwNativeDgradGeometry.hpp).
constexpr int64_t STAGING_ALIGNMENT = 256;

inline int64_t alignStaging(int64_t bytes)
{
    return ceilDiv(bytes, STAGING_ALIGNMENT) * STAGING_ALIGNMENT;
}

/// One (multiplier, shift) pair of rocKE's calculate_magic_numbers in
/// rocke/platform/python/rocke/helpers/transforms.py, a port of CK Tile's
/// magic_division32_bit_range. The kernel reads the multiplier with an unsigned mul-hi,
/// so it is passed as the i32 with the same bit pattern (conv_args._magic_as_i32).
struct MagicDivision
{
    int32_t multiplier;
    int32_t shift;
};

inline std::optional<MagicDivision> magicDivision(int64_t divisor)
{
    if(divisor < 1 || divisor > std::numeric_limits<int32_t>::max())
    {
        return std::nullopt;
    }
    int32_t shift = 0;
    while((int64_t{1} << shift) < divisor)
    {
        ++shift;
    }
    // 2^shift - divisor < divisor <= 2^31, so the shifted value fits in 63 bits and the
    // quotient plus one stays below 2^32.
    const auto d = static_cast<uint64_t>(divisor);
    const uint64_t multiplier = ((((uint64_t{1} << shift) - d) << 32) / d) + 1;
    return MagicDivision{static_cast<int32_t>(static_cast<uint32_t>(multiplier)), shift};
}

/// One architecture's packaged conv engine: its wave size, LDS per workgroup
/// (ArchTarget.lds_capacity_bytes, arch_specs.json), and whether it has the instructions
/// the dgrad engines' fold_k32 (the 16x16x32 MFMA) and dgrad_weights_lds
/// (ds_read_b64_tr_b16) emit (_instruction_error in convolution_backward_data.py).
struct Target
{
    std::string_view arch;
    int64_t waveSize;
    int64_t ldsCapacityBytes;
    bool hasMfma16x16x32;
    bool hasDsReadTr;
};

inline constexpr Target GFX950{"gfx950", 64, 163840, true, true};
inline constexpr Target GFX942{"gfx942", 64, 65536, false, false};
inline constexpr Target GFX1250{"gfx1250", 32, 327680, false, false};

/// The forward implicit-GEMM ABI's leading pointer/size block, then IMPLICIT_GEMM_KERNARG_NAMES.
inline constexpr std::array<std::string_view, 6> FWD_LEADING_KERNARG_NAMES{
    "A", "B", "D", "A_bytes", "B_bytes", "D_bytes"};

/// The AOT problem block that follows (A*, B*, D*, A_bytes, B_bytes, D_bytes) in the 2D
/// forward implicit-GEMM ABI, in order: _fwd_arg_names in
/// rocke/library/kernels/common/conv_abi.py. The kernel packs these positionally, so the
/// names exist to be compared against the packaged symbol's recorded arguments.
constexpr std::array<std::string_view, 39> IMPLICIT_GEMM_KERNARG_NAMES{"p_N",
                                                                       "p_Hi",
                                                                       "p_Wi",
                                                                       "p_C",
                                                                       "p_K",
                                                                       "p_Y",
                                                                       "p_X",
                                                                       "p_sH",
                                                                       "p_sW",
                                                                       "p_pH",
                                                                       "p_pW",
                                                                       "p_dH",
                                                                       "p_dW",
                                                                       "p_groups",
                                                                       "p_Ho",
                                                                       "p_Wo",
                                                                       "p_cpg",
                                                                       "p_kpg",
                                                                       "p_K_gemm",
                                                                       "p_M",
                                                                       "p_A_stride_n",
                                                                       "p_A_stride_hi",
                                                                       "p_A_stride_wi",
                                                                       "p_B_stride_k",
                                                                       "p_B_stride_y",
                                                                       "p_B_stride_x",
                                                                       "p_D_stride_n",
                                                                       "p_D_stride_ho",
                                                                       "p_D_stride_wo",
                                                                       "p_magic_m_Ho_mult",
                                                                       "p_magic_m_Ho_shift",
                                                                       "p_magic_m_Wo_mult",
                                                                       "p_magic_m_Wo_shift",
                                                                       "p_magic_k_X_mult",
                                                                       "p_magic_k_X_shift",
                                                                       "p_magic_k_cpg_mult",
                                                                       "p_magic_k_cpg_shift",
                                                                       "p_num_pid_m",
                                                                       "p_num_pid_n"};

inline bool fitsI32(int64_t value)
{
    return value >= I32_MIN && value <= I32_MAX;
}

/// ceil(a / b) for any a and b > 0, as Python's -(-a // b).
inline int64_t ceilDivSigned(int64_t a, int64_t b)
{
    return a >= 0 ? ceilDiv(a, b) : -((-a) / b);
}

/// The product of @p factors when it is in [0, I32_MAX], else std::nullopt; every factor
/// must be nonnegative. Checked per step, so no intermediate product overflows.
inline std::optional<int64_t> boundedProduct(std::initializer_list<int64_t> factors)
{
    int64_t product = 1;
    for(const auto factor : factors)
    {
        if(factor < 0 || (factor != 0 && product > I32_MAX / factor))
        {
            return std::nullopt;
        }
        product *= factor;
    }
    return product;
}

/// _conv_aot_common.grid_reason (rocKE's grid_reason, kernels/common/launch_limits.py): a
/// grid of @p block-thread workgroups launches when block is in [1, 1024], every axis is
/// positive, x is at most @p xCap and grid x * block at most @p maxItems (by default a
/// 32-bit dispatch in work-items), and y and z at most HIP_GRID_YZ_MAX. An adapter that
/// bounds x by xCap alone (the gfx942 wgrad one) passes INT64_MAX as @p maxItems.
inline bool gridFits(const std::array<int64_t, 3>& grid,
                     int64_t block,
                     int64_t xCap,
                     int64_t maxItems = MAX_DISPATCH_ITEMS)
{
    return block >= 1 && block <= MAX_BLOCK_THREADS && grid[0] >= 1 && grid[1] >= 1 && grid[2] >= 1
           && grid[0] <= xCap && grid[0] <= maxItems / block && grid[1] <= MAX_GRID_DIM
           && grid[2] <= MAX_GRID_DIM;
}

/// _conv_aot_common.fnv1a64: FNV-1a 64 over @p values, each as 8 little-endian bytes -- a
/// plan's digest (planDigest over serializePlan), bit for bit the Python adapters' scheme.
inline uint64_t fnv1a64(const std::vector<int64_t>& values)
{
    uint64_t hash = 0xCBF29CE484222325ULL;
    for(const auto value : values)
    {
        const auto bits = static_cast<uint64_t>(value);
        for(int byte = 0; byte < 8; ++byte)
        {
            hash ^= (bits >> (8 * byte)) & 0xFFU;
            hash *= 0x100000001B3ULL;
        }
    }
    return hash;
}

/// conv_direct_grouped: the windowed depthwise kernel's sentinel addressing range and the
/// channels one MFMA wave of it owns.
constexpr int64_t DW_DGRAD_WIN_MAX_TENSOR_BYTES = (int64_t{1} << 30) - 1;
constexpr int64_t DW_DGRAD_MFMA_CH = 8;

/// The product of @p factors when it is below 2^62, else std::nullopt (nonnegative
/// factors): the byte counts and offsets of a whole tensor.
inline std::optional<int64_t> wideProduct(std::initializer_list<int64_t> factors)
{
    constexpr int64_t LIMIT = int64_t{1} << 62;
    int64_t product = 1;
    for(const auto factor : factors)
    {
        if(factor < 0 || (factor != 0 && product >= LIMIT / factor))
        {
            return std::nullopt;
        }
        product *= factor;
    }
    return product;
}

/// width_fold (kernels/common/conv_implicit_gemm_dgrad.py): the largest f fold_width can
/// fold @p p's width by (1: none) -- f divides the filter width, the W stride, the input
/// width and the W padding, on an ungrouped problem without W dilation. @p P is an engine's
/// 2-D problem (x, strideW, wi, padW, c, groups, dilationW).
template <typename P>
int64_t widthFold(const P& p)
{
    if(p.groups != 1 || p.dilationW != 1)
    {
        return 1;
    }
    return std::gcd(std::gcd(p.x, p.strideW), std::gcd(p.wi, p.padW));
}

/// fold_width: @p p with its width folded into the channels by widthFold(p), the problem the
/// implicit-GEMM kernels of every direction run -- f adjacent W positions become f * C
/// channels, X / f taps, stride sW / f, padding pW / f and width Wi / f (the same bytes in
/// all three tensors; Ho, Wo and the GEMM are unchanged). @p p itself when it does not fold.
template <typename P>
P widthFoldedProblem(const P& p)
{
    const auto f = conv_aot::widthFold(p); // Qualified: no ADL detour through an engine wrapper.
    if(f <= 1)
    {
        return p;
    }
    P folded = p;
    folded.wi = p.wi / f;
    folded.c = p.c * f;
    folded.x = p.x / f;
    folded.strideW = p.strideW / f;
    folded.padW = p.padW / f;
    return folded;
}

/// A plan's workspace regions after the first start at a multiple of this
/// (convolution_backward_data's MFMA ws_coa, convolution_backward_filter_gfx942's
/// _WORKSPACE_ALIGN).
constexpr int64_t WORKSPACE_ALIGNMENT = 256;

/// What a direct or helper binary compiles in. 0 cpg / kpg: runtime channel counts.
struct DirectCapabilities
{
    int64_t filterH;
    int64_t filterW;
    int64_t strideH;
    int64_t strideW;
    int64_t padH;
    int64_t padW;
    int64_t dilationH;
    int64_t dilationW;
    int64_t cpg;
    int64_t kpg;
};

/// The compiled pointer arguments are noalias. Check complete storage ranges, including
/// partially overlapping views, before passing them to the kernel.
inline bool bufferRangesDoNotOverlap(const std::array<uintptr_t, 3>& addresses,
                                     const std::array<int64_t, 3>& bytes)
{
    for(size_t i = 0; i < addresses.size(); ++i)
    {
        if(bytes[i] <= 0
           || addresses[i]
                  > std::numeric_limits<uintptr_t>::max() - static_cast<uintptr_t>(bytes[i]))
        {
            return false;
        }
        for(size_t j = 0; j < i; ++j)
        {
            // Subtract ordered addresses so even untrusted pointers cannot overflow.
            if(addresses[i] >= addresses[j]
                   ? addresses[i] - addresses[j] < static_cast<uintptr_t>(bytes[j])
                   : addresses[j] - addresses[i] < static_cast<uintptr_t>(bytes[i]))
            {
                return false;
            }
        }
    }
    return true;
}

/// Whether the caller's workspace [@p workspace, @p workspace + @p workspaceBytes) shares
/// no byte with any graph tensor [@p tensors[i], @p tensors[i] + @p bytes[i]). The engine
/// checks the graph's own pointers, not the NHWC copies its kernels address: an NCHW input
/// is transposed into the workspace before the convolution runs, so a workspace over that
/// input would overwrite data not yet read. An empty or null workspace overlaps nothing
/// (the engine refuses a null one it needs on its own); one that ends past the address
/// space overlaps everything.
inline bool workspaceOverlapsNoTensor(const std::array<uintptr_t, 3>& tensors,
                                      const std::array<int64_t, 3>& bytes,
                                      uintptr_t workspace,
                                      int64_t workspaceBytes)
{
    if(workspaceBytes <= 0 || workspace == 0)
    {
        return true;
    }
    if(workspace > std::numeric_limits<uintptr_t>::max() - static_cast<uintptr_t>(workspaceBytes))
    {
        return false;
    }
    for(size_t i = 0; i < tensors.size(); ++i)
    {
        if(bytes[i] <= 0)
        {
            continue;
        }
        // Subtract ordered addresses so even untrusted pointers cannot overflow.
        if(workspace >= tensors[i]
               ? workspace - tensors[i] < static_cast<uintptr_t>(bytes[i])
               : tensors[i] - workspace < static_cast<uintptr_t>(workspaceBytes))
        {
            return false;
        }
    }
    return true;
}

/// The forward direct ABI (A, D strides) the fused, 4c and MFMA compute passes take on the
/// transposed problem: conv_direct_arg_names(direction="fwd") in conv_abi.py. Filter
/// extents, stride and padding are compiled into the direct kernels, so they are not
/// arguments.
constexpr std::array<std::string_view, 14> DIRECT_KERNARG_NAMES{"p_N",
                                                                "p_Hi",
                                                                "p_Wi",
                                                                "p_Ho",
                                                                "p_Wo",
                                                                "p_groups",
                                                                "p_total_c",
                                                                "p_total_k",
                                                                "p_A_stride_n",
                                                                "p_A_stride_hi",
                                                                "p_A_stride_wi",
                                                                "p_D_stride_n",
                                                                "p_D_stride_ho",
                                                                "p_D_stride_wo"};

/// The builder's A_bytes/B_bytes/D_bytes arguments and indexing use signed i32.
inline std::optional<int32_t> tensorByteSize(const std::array<int64_t, 4>& dims)
{
    int64_t bytes = 2; // Both supported storage types, fp16 and bf16, occupy two bytes.
    for(const auto extent : dims)
    {
        if(extent <= 0 || extent > std::numeric_limits<int32_t>::max() / bytes)
        {
            return std::nullopt;
        }
        bytes *= extent;
    }
    return static_cast<int32_t>(bytes);
}

inline std::optional<int64_t>
    outputExtent(int64_t input, int64_t filter, int64_t stride, int64_t pad, int64_t dilation)
{
    constexpr auto MAX_INDEX = std::numeric_limits<int32_t>::max();
    if(input <= 0 || input > MAX_INDEX || filter <= 0 || filter > MAX_INDEX || stride <= 0
       || stride > MAX_INDEX || pad < 0 || pad > MAX_INDEX || dilation <= 0 || dilation > MAX_INDEX)
    {
        return std::nullopt;
    }

    // Check before multiplying: both the host arithmetic and the builder's i32
    // coordinate transforms must represent the padded and dilated extents.
    if(pad > (MAX_INDEX - input) / 2 || filter - 1 > (MAX_INDEX - 1) / dilation)
    {
        return std::nullopt;
    }
    const auto padded = input + 2 * pad;
    const auto effectiveFilter = (filter - 1) * dilation + 1;
    if(padded < effectiveFilter)
    {
        return std::nullopt;
    }
    return (padded - effectiveFilter) / stride + 1;
}

/// What the engines read from an implicit-GEMM rocKE label (kernels/conv/kernel_label.py):
/// the block tile of its head and the tags that change how it launches.
struct ImplicitLabel
{
    int64_t tileM = 0;
    int64_t tileN = 0;
    int64_t tileK = 0;
    /// "2stage" (two_stage): the split-K Stage 1 into fp32 slabs, then the fold.
    bool twoStage = false;
    /// "patch": the forward patch-embedding GEMM on the width-folded problem.
    bool patch = false;
};

/// @p text as an implicit-GEMM label starting with @p prefix
/// (<direction>-implicit_gemm-<dtype>-<2d|3d>-t<M>x<N>x<K>-w..-a..-v..-<pipeline>-
/// <epilogue>-<tags...>-wave<N>-<arch>-<flavor>), or nullopt for any other form (too few
/// tokens, a malformed tile, a repeated tag, as kernel_label.decode refuses them). Tags
/// are whole tokens: a tag is never read out of another token.
inline std::optional<ImplicitLabel> parseImplicitLabel(std::string_view text,
                                                       std::string_view prefix)
{
    if(text.rfind(prefix, 0) != 0)
    {
        return std::nullopt;
    }
    std::vector<std::string_view> tokens;
    size_t start = 0;
    while(true)
    {
        const auto dash = text.find('-', start);
        tokens.push_back(text.substr(
            start, dash == std::string_view::npos ? text.size() - start : dash - start));
        if(dash == std::string_view::npos)
        {
            break;
        }
        start = dash + 1;
    }
    // direction, algorithm, dtype, dims; the six head tokens; wave, arch, flavor.
    constexpr size_t HEAD = 4;
    constexpr size_t HEAD_TOKENS = 6;
    constexpr size_t TAIL = 3;
    if(tokens.size() < HEAD + HEAD_TOKENS + TAIL || (tokens[3] != "2d" && tokens[3] != "3d")
       || tokens[tokens.size() - TAIL].rfind("wave", 0) != 0)
    {
        return std::nullopt;
    }
    ImplicitLabel label;
    // t<M>x<N>x<K>
    auto tile = tokens[HEAD];
    if(tile.size() < 6 || tile.front() != 't')
    {
        return std::nullopt;
    }
    tile.remove_prefix(1);
    std::array<int64_t*, 3> fields{&label.tileM, &label.tileN, &label.tileK};
    for(size_t i = 0; i < fields.size(); ++i)
    {
        const auto x = i + 1 < fields.size() ? tile.find('x') : tile.size();
        if(x == std::string_view::npos || x == 0)
        {
            return std::nullopt;
        }
        const auto* const begin = tile.data();
        const auto result = std::from_chars(begin, begin + x, *fields[i]);
        if(result.ec != std::errc() || result.ptr != begin + x || *fields[i] < 1)
        {
            return std::nullopt;
        }
        tile.remove_prefix(i + 1 < fields.size() ? x + 1 : x);
    }
    std::set<std::string_view> seen;
    for(size_t i = HEAD + HEAD_TOKENS; i + TAIL < tokens.size(); ++i)
    {
        if(!seen.insert(tokens[i]).second)
        {
            return std::nullopt;
        }
        label.twoStage = label.twoStage || tokens[i] == "2stage";
        label.patch = label.patch || tokens[i] == "patch";
    }
    return label;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
