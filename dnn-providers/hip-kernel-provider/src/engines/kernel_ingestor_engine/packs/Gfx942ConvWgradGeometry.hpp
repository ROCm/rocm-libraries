// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvDgradAotGeometry.hpp"

/// @file Gfx942ConvWgradGeometry.hpp
/// The launch contract of hipkernel:Gfx942ConvWgradAot, the shape-generic backward-weight
/// (wgrad) AOT-instance engine: the instances its catalog describes, the problem it
/// matches, and the launch plan of one instance on one problem -- the served predicate, the
/// split-K degree, the kernels it launches with their grids and arguments, the workspace
/// and the dW zero-fill. It ports gfx942_conv_wgrad_aot_plan of the rocKE adapter
/// rocke/library/builders/common/convolution_backward_filter_gfx942.py, which is rocKE's own offer
/// (identity_supports_problem, direct_spec_for_problem, resolve_conv_split_k) plus the
/// launch bounds; serializePlan / planDigest are that adapter's Plan.serialize / digest.
///
/// Unlike dgrad there is no tilde sub-GEMM table and no width fold: a wgrad implicit-GEMM
/// binary bakes no geometry and runs the graph's problem as stated. Its split-K degree is
/// a runtime kernarg (ks_count), resolved per problem and carried on the plan. gfx942 has
/// no fitted split-K cost model (rocke/library/kernels/conv/split_k_planner.py), so the
/// degree follows the CK-formula fallback of resolve_conv_split_k
/// (rocke/library/kernels/common/conv_split_k.py); see "The split-K degree" below.
namespace hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad
{

using conv_aot::boundedProduct;
using conv_aot::bufferRangesDoNotOverlap;
using conv_aot::ceilDiv;
using conv_aot::fitsI32;
using conv_aot::I32_MAX;
using conv_aot::magicDivision;
using conv_aot::MAX_BLOCK_THREADS;
using conv_aot::MAX_GRID_DIM;
using conv_aot::wideProduct;
using conv_dgrad_aot::dgradOutputExtent;

/// The packaged engine's architecture (ArchTarget("gfx942")): wave64 only, and the LDS one
/// workgroup can allocate (lds_capacity_bytes in rocke/core/arch/data/arch_specs.json); the
/// target every conv AOT engine shares.
using conv_aot::GFX942;
constexpr int64_t WAVE_SIZE = GFX942.waveSize;

/// The 160 KiB LDS budget every direct wgrad validator states, arch-independently.
constexpr int64_t DIRECT_LDS_VALIDATOR_BUDGET_BYTES = int64_t{160} * 1024;
/// What a direct wgrad instance may use on gfx942: the validators' budget, bounded by the
/// device's LDS, so an instance past gfx942's LDS is never admitted.
constexpr int64_t DIRECT_LDS_BUDGET_BYTES
    = std::min(DIRECT_LDS_VALIDATOR_BUDGET_BYTES, GFX942.ldsCapacityBytes);

/// a * b for nonnegative operands, saturating at INT64_MAX: knob products only ever meet
/// small upper bounds, which a saturated value still exceeds.
inline int64_t satMul(int64_t a, int64_t b)
{
    constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
    if(a == 0 || b == 0)
    {
        return 0;
    }
    return a > MAX / b ? MAX : a * b;
}

inline int64_t satMul(std::initializer_list<int64_t> factors)
{
    int64_t product = 1;
    for(const auto factor : factors)
    {
        product = satMul(product, factor);
    }
    return product;
}

inline int64_t satAdd(int64_t a, int64_t b)
{
    constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
    return a > MAX - b ? MAX : a + b;
}

/// Python's a % b for b > 0 (never negative).
inline int64_t floorMod(int64_t a, int64_t b)
{
    const auto r = a % b;
    return r < 0 ? r + b : r;
}

// ---------------------------------------------------------------------------------------
// The problem
// ---------------------------------------------------------------------------------------

/// The activation dtype of the problem and of an instance (dY, X and an implicit-GEMM dW).
enum class ElementType : int64_t
{
    FP16 = 0,
    BF16 = 1,
};

inline std::optional<ElementType> parseElementType(std::string_view value)
{
    if(value == "fp16")
    {
        return ElementType::FP16;
    }
    if(value == "bf16")
    {
        return ElementType::BF16;
    }
    return std::nullopt;
}

/// One backward-weight problem as the engine matches it (Gfx942ConvWgradProblem). C and K
/// are totals across all groups. dY is [N, Ho, Wo, K] NHWK, X is [N, Hi, Wi, C] NHWC and
/// dW is [K, Y, X, C / groups] KYXC.
struct Problem
{
    int64_t n;
    int64_t c;
    int64_t k;
    int64_t hi;
    int64_t wi;
    int64_t y;
    int64_t x;
    int64_t strideH;
    int64_t strideW;
    int64_t padH;
    int64_t padW;
    int64_t dilationH;
    int64_t dilationW;
    int64_t groups = 1;
    ElementType dtype = ElementType::FP16;
    /// The graph's dW is fp32 rather than dtype (dw_fp32): implicit GEMM writes a dtype dW
    /// only; the direct pipelines accumulate an fp32 one, written straight into an fp32 dW
    /// or cast into a dtype one.
    bool dwFloat = false;
};

/// What the problem implies: the dY extents, the per-group channel counts and the three
/// tensors' sizes. tensorBytes is (dY, X, dW) with a 16-bit dW, as an implicit-GEMM
/// instance writes it; dwElements sizes the fp32 dW of a direct instance.
struct Geometry
{
    int64_t ho;
    int64_t wo;
    int64_t cpg;
    int64_t kpg;
    std::array<int64_t, 3> tensorBytes;
    int64_t dwElements;
};

/// _problem_error: positive extents, nonnegative padding, groups in [1, 65535] dividing C
/// and K, a positive dY, and dY, X and an fp32 dW each within the signed 32-bit kernel
/// ABI. wgrad's reduction spans the whole batch, so there is no per-image escape valve.
inline std::optional<Geometry> deriveGeometry(const Problem& problem)
{
    if(problem.n <= 0 || problem.n > I32_MAX || problem.c <= 0 || problem.c > I32_MAX
       || problem.k <= 0 || problem.k > I32_MAX || problem.groups < 1
       || problem.groups > MAX_GRID_DIM || problem.c % problem.groups != 0
       || problem.k % problem.groups != 0)
    {
        return std::nullopt;
    }
    const auto ho = dgradOutputExtent(
        problem.hi, problem.y, problem.strideH, problem.padH, problem.dilationH);
    const auto wo = dgradOutputExtent(
        problem.wi, problem.x, problem.strideW, problem.padW, problem.dilationW);
    if(!ho || !wo)
    {
        return std::nullopt;
    }
    const auto cpg = problem.c / problem.groups;
    const auto kpg = problem.k / problem.groups;
    const auto dyBytes = boundedProduct({problem.n, *ho, *wo, problem.k, 2});
    const auto xBytes = boundedProduct({problem.n, problem.hi, problem.wi, problem.c, 2});
    const auto dwF32Bytes = boundedProduct({problem.k, problem.y, problem.x, cpg, 4});
    if(!dyBytes || !xBytes || !dwF32Bytes)
    {
        return std::nullopt;
    }
    return Geometry{*ho, *wo, cpg, kpg, {*dyBytes, *xBytes, *dwF32Bytes / 2}, *dwF32Bytes / 4};
}

// ---------------------------------------------------------------------------------------
// The split-K degree (rocke/library/kernels/common/conv_split_k.py)
// ---------------------------------------------------------------------------------------
//
// gfx942 has no fitted split-K cost model (split_k_cost_model returns None) and no
// WgradSplitPolicy, so resolve_conv_split_k takes its CK-formula fallback,
// select_split_k_wgrad, and then _rule.

constexpr int64_t MAX_GRID_DIM_Z = conv_aot::HIP_GRID_YZ_MAX;
/// conv_split_k.ATOMIC_16BIT_MAX_SPLIT_K: the packed 16-bit atomic's accuracy cap.
constexpr int64_t ATOMIC_16BIT_MAX_SPLIT_K = 128;
/// conv_split_k.MAX_WGRAD_WS_BYTES: the two-stage scratch is addressed through an i32
/// ws_bytes.
constexpr int64_t MAX_WGRAD_WS_BYTES = (int64_t{1} << 31) - 4;
/// rocke.helpers.split_k.num_cus("gfx942").
constexpr int64_t NUM_CUS = 304;
/// conv_split_k._ARCH_NUM_XCDS["gfx942"].
constexpr int64_t NUM_XCDS = 8;
/// conv_split_k.WGRAD_ASSUMED_WAVES_PER_CU: the ungrouped CK formula's occupancy.
constexpr int64_t WGRAD_ASSUMED_WAVES_PER_CU = 2;
/// conv_split_k.WGRAD_TARGET_WAVES_PER_CU: the grouped formula's target, in waves.
constexpr int64_t WGRAD_TARGET_WAVES_PER_CU = 16;

inline bool isPowerOfTwo(int64_t value)
{
    return value > 0 && (value & (value - 1)) == 0;
}

/// select_split_k_wgrad's CK formula for the wg_M x wg_N x wg_K GEMM (merged over
/// group_merge groups) launched over @p groups grid groups. Ungrouped: floor(2 * CUs /
/// tiles), clamped to wg_K. Grouped: blocks per CU from the target waves, the real
/// no-split CTA count, clamped to wg_K and the z limit, then snapped down to a multiple
/// of the XCD step (up only below one step, and never past the cap).
inline int64_t ckFormulaSplitK(int64_t wgM,
                               int64_t wgN,
                               int64_t wgK,
                               int64_t tileM,
                               int64_t tileN,
                               int64_t groups,
                               int64_t blockSize)
{
    const auto baseGrid = ceilDiv(wgM, tileM) * ceilDiv(wgN, tileN);
    if(baseGrid <= 0)
    {
        return 1;
    }
    if(groups <= 1)
    {
        const auto maxCapacity = WGRAD_ASSUMED_WAVES_PER_CU * NUM_CUS;
        return std::min(std::max<int64_t>(1, maxCapacity / baseGrid), wgK);
    }
    const auto wavesPerBlock = std::max<int64_t>(1, blockSize / WAVE_SIZE);
    const auto blocksPerCu = std::max<int64_t>(1, WGRAD_TARGET_WAVES_PER_CU / wavesPerBlock);
    const auto capacity = blocksPerCu * NUM_CUS;
    auto splitK = std::max<int64_t>(1, capacity / (baseGrid * groups));
    const auto cap = std::max<int64_t>(1, std::min(wgK, MAX_GRID_DIM_Z / groups));
    splitK = std::min(splitK, cap);
    const auto step = NUM_XCDS / std::gcd(baseGrid, NUM_XCDS);
    if(step > 1)
    {
        auto snapped = (splitK / step) * step;
        if(snapped == 0)
        {
            snapped = step;
        }
        if(snapped <= cap)
        {
            splitK = snapped;
        }
    }
    return std::max<int64_t>(1, std::min(splitK, cap));
}

// ---------------------------------------------------------------------------------------
// Instances
// ---------------------------------------------------------------------------------------

/// The kernel_family metadata value (KERNEL_FAMILY_* in convolution_backward_filter_gfx942.py).
enum class KernelFamily : int64_t
{
    IMPLICIT_GEMM = 0,
    DIRECT = 1,
    /// direct_wgrad_fold and direct_wgrad_ws_reduce: packaged so the folded pipelines
    /// and the two-stage implicit GEMM can load them, never admitted by the kernel matcher.
    HELPER = 2,
};

inline std::optional<KernelFamily> parseKernelFamily(int64_t value)
{
    switch(value)
    {
    case static_cast<int64_t>(KernelFamily::IMPLICIT_GEMM):
        return KernelFamily::IMPLICIT_GEMM;
    case static_cast<int64_t>(KernelFamily::DIRECT):
        return KernelFamily::DIRECT;
    case static_cast<int64_t>(KernelFamily::HELPER):
        return KernelFamily::HELPER;
    default:
        return std::nullopt;
    }
}

/// The direct_variant metadata value; a wgrad direct identity's algorithm is its name.
enum class DirectVariant
{
    NONE, ///< "none": implicit GEMM.
    WGRAD, ///< "direct_wgrad": DirectConvWgradSpec (runtime channel counts).
    TILED, ///< "direct_wgrad_tiled": DirectWgradTiledSpec.
    DW, ///< "direct_wgrad_dw": DwWgradLdsSpec (folded).
    DW_COLS, ///< "direct_wgrad_dw_cols": DwWgradColsSpec (folded).
    DW_MFMA, ///< "direct_wgrad_dw_mfma": DwWgradMfmaSpec (folded).
    GATHER, ///< "direct_wgrad_gather": WgradGatherSpec (folded, per-channel fold).
    GROUPED_MFMA, ///< "direct_wgrad_grouped_mfma": GroupedWgradMfmaSpec (folded, per-channel).
    FOLD, ///< "direct_wgrad_fold": DwWgradFoldSpec (helper).
    WS_REDUCE, ///< "direct_wgrad_ws_reduce": WgradReduceSpec, the two-stage Stage 2 (helper).
};

inline std::optional<DirectVariant> parseDirectVariant(std::string_view value)
{
    static constexpr std::array<std::pair<std::string_view, DirectVariant>, 10> NAMES{{
        {"none", DirectVariant::NONE},
        {"direct_wgrad", DirectVariant::WGRAD},
        {"direct_wgrad_tiled", DirectVariant::TILED},
        {"direct_wgrad_dw", DirectVariant::DW},
        {"direct_wgrad_dw_cols", DirectVariant::DW_COLS},
        {"direct_wgrad_dw_mfma", DirectVariant::DW_MFMA},
        {"direct_wgrad_gather", DirectVariant::GATHER},
        {"direct_wgrad_grouped_mfma", DirectVariant::GROUPED_MFMA},
        {"direct_wgrad_fold", DirectVariant::FOLD},
        {"direct_wgrad_ws_reduce", DirectVariant::WS_REDUCE},
    }};
    for(const auto& [name, variant] : NAMES)
    {
        if(name == value)
        {
            return variant;
        }
    }
    return std::nullopt;
}

/// _HELPER_VARIANTS: the kernels kernel_family 2 packages.
inline bool isHelperVariant(DirectVariant variant)
{
    return variant == DirectVariant::FOLD || variant == DirectVariant::WS_REDUCE;
}

/// _FOLDED_VARIANTS: the compute pass stores partial slots the fold helper sums into dW.
inline bool isFoldedVariant(DirectVariant variant)
{
    return variant == DirectVariant::DW || variant == DirectVariant::DW_COLS
           || variant == DirectVariant::DW_MFMA || variant == DirectVariant::GATHER
           || variant == DirectVariant::GROUPED_MFMA;
}

/// _PER_CHANNEL_FOLD_VARIANTS: the fold runs over KH * KW * cpg taps per output channel.
inline bool isPerChannelFoldVariant(DirectVariant variant)
{
    return variant == DirectVariant::GATHER || variant == DirectVariant::GROUPED_MFMA;
}

/// The epilogue an implicit-GEMM instance stores dW with; only cshuffle emits the packed
/// 16-bit split-K atomic.
enum class Epilogue
{
    DEFAULT,
    CSHUFFLE,
};

/// One implicit-GEMM instance: the build-time fields of a rocKE wgrad KernelIdentity that
/// bound which problems its binary computes and how it launches (Gfx942ConvWgradAotSpec).
/// A wgrad implicit-GEMM binary bakes no filter, stride, padding or channel count.
struct ImplicitInstance
{
    int64_t tileM;
    int64_t tileN;
    int64_t tileK;
    int64_t warpM;
    int64_t warpN;
    int64_t vectorA = 0; ///< dY load width along kpg; 0 is the builder's choice.
    int64_t vectorB = 0; ///< X load width along cpg.
    int64_t vectorC = 0; ///< dW store width along cpg.
    Epilogue epilogue = Epilogue::CSHUFFLE;
    int64_t groupMerge = 1;
    /// The catalog's split_k placeholder (-1, 1 or > 1). Never the launched degree, but a
    /// one-stage binary built with one > 1 carries the packed-atomic epilogue, whose
    /// problem rule identity_supports_problem applies.
    int64_t splitK = 1;
    bool twoStage = false;
    bool grouped = true;
    bool asyncDma = false;
    /// Scratch slabs per group of a two-stage binary; 0 is the builder default.
    int64_t wsReplicas = 0;
    /// The transpose-pack LDS store (WgradConvSpec.kgroup): 0 (the scatter store), 2 or 4.
    /// Carried for identity only: no launch value and no refusal depends on it.
    int64_t kgroup = 0;
    /// f64 accumulators in the K loop (WgradConvSpec.acc_f64): each slice's sum is rounded
    /// to f32 once. Two-stage only (parseAotInstance). It lifts the two-stage numerics floor
    /// and decides which kernels the long-reduction rule offers.
    bool accF64 = false;
};

/// WgradConvSpec's default ws_replicas (_DEFAULT_WS_REPLICAS).
constexpr int64_t DEFAULT_WS_REPLICAS = 8;

inline int64_t effectiveWsReplicas(const ImplicitInstance& instance)
{
    return instance.wsReplicas > 0 ? instance.wsReplicas : DEFAULT_WS_REPLICAS;
}

/// What a direct binary compiles in. 0 cpg / kpg: a runtime channel count.
using conv_aot::DirectCapabilities;

/// The knobs of a direct or helper instance as the descriptor states them: 0 where the
/// identity omitted one, which rocKE then gives its spec default (knobOr below).
struct DirectKnobs
{
    int64_t hoPerBlock = 0;
    int64_t mfmaK = 0;
    int64_t wavesC = 0;
    int64_t wavesK = 0;
    int64_t wavesQ = 0;
    int64_t prefetch = 0;
    int64_t rowUnroll = 0;
    int64_t rowsPerSeg = 0;
    int64_t targetBlocks = 0;
    int64_t unfoldN = 0;
    int64_t waveC16 = 0;
    int64_t waveK16 = 0;
    int64_t lanesC = 0;
    int64_t lanesW = 0;
    int64_t channels = 0;
    int64_t strip = 0;
    int64_t threads = 0;
    int64_t qTiles = 0;
    int64_t rowsPerChunk = 0;
    int64_t waveQ4 = 0;
    int64_t taps = 0;
    int64_t pingpong = 0;
    int64_t qGroups = 0;
};

/// The knob fields in KMD order (_KNOB_DEFAULTS in convolution_backward_filter_gfx942.py).
constexpr std::array<std::pair<std::string_view, int64_t DirectKnobs::*>, 23> DIRECT_KNOB_FIELDS{{
    {"ho_per_block", &DirectKnobs::hoPerBlock},
    {"mfma_k", &DirectKnobs::mfmaK},
    {"waves_c", &DirectKnobs::wavesC},
    {"waves_k", &DirectKnobs::wavesK},
    {"waves_q", &DirectKnobs::wavesQ},
    {"pingpong", &DirectKnobs::pingpong},
    {"prefetch", &DirectKnobs::prefetch},
    {"q_groups", &DirectKnobs::qGroups},
    {"row_unroll", &DirectKnobs::rowUnroll},
    {"rows_per_seg", &DirectKnobs::rowsPerSeg},
    {"target_blocks", &DirectKnobs::targetBlocks},
    {"unfold_n", &DirectKnobs::unfoldN},
    {"wave_c16", &DirectKnobs::waveC16},
    {"wave_k16", &DirectKnobs::waveK16},
    {"lanes_c", &DirectKnobs::lanesC},
    {"lanes_w", &DirectKnobs::lanesW},
    {"channels", &DirectKnobs::channels},
    {"strip", &DirectKnobs::strip},
    {"threads", &DirectKnobs::threads},
    {"q_tiles", &DirectKnobs::qTiles},
    {"rows_per_chunk", &DirectKnobs::rowsPerChunk},
    {"wave_q4", &DirectKnobs::waveQ4},
    {"taps", &DirectKnobs::taps},
}};

/// Whether @p variant states @p knob (AOT_WGRAD_DIRECT_KNOBS); every other knob holds 0.
inline bool directVariantUses(DirectVariant variant, std::string_view knob)
{
    const auto among = [&](std::initializer_list<std::string_view> knobs) {
        return std::find(knobs.begin(), knobs.end(), knob) != knobs.end();
    };
    switch(variant)
    {
    case DirectVariant::WGRAD:
        return among({"ho_per_block", "mfma_k", "waves_c", "waves_k", "waves_q"});
    case DirectVariant::TILED:
        return among({"pingpong",
                      "prefetch",
                      "q_groups",
                      "row_unroll",
                      "rows_per_seg",
                      "target_blocks",
                      "unfold_n",
                      "wave_c16",
                      "wave_k16",
                      "waves_c",
                      "waves_k"});
    case DirectVariant::DW:
        return among({"lanes_c", "lanes_w", "prefetch", "rows_per_seg", "target_blocks"});
    case DirectVariant::DW_COLS:
        return among({"channels", "strip", "target_blocks", "threads"});
    case DirectVariant::DW_MFMA:
        return among({"prefetch", "q_tiles", "rows_per_chunk", "target_blocks", "unfold_n"});
    case DirectVariant::GATHER:
        return among({"prefetch", "rows_per_seg", "target_blocks", "wave_k16", "waves_k"});
    case DirectVariant::GROUPED_MFMA:
        return among({"prefetch", "rows_per_chunk", "target_blocks", "wave_q4", "waves_q"});
    case DirectVariant::FOLD:
        return knob == "taps";
    case DirectVariant::WS_REDUCE:
    case DirectVariant::NONE:
    default:
        return false;
    }
}

/// One direct or helper instance (the direct fields of Gfx942ConvWgradAotSpec).
/// wsReplicas is the Stage 2 fold's slab count, which it records in the implicit-GEMM
/// ws_replicas field; 0 for every other variant.
struct DirectInstance
{
    DirectVariant variant;
    DirectCapabilities compiled{};
    DirectKnobs knobs{};
    int64_t wsReplicas = 0;
};

/// A knob's value, or rocKE's spec default where the instance left it at 0 (every wgrad
/// direct knob's 0 is "not stated", so direct_knobs() omits it and the spec default rules).
inline int64_t knobOr(int64_t value, int64_t fallback)
{
    return value != 0 ? value : fallback;
}

/// One instance of either family, with the dtype it was built for.
struct AotInstance
{
    KernelFamily family;
    ElementType dtype;
    std::optional<ImplicitInstance> implicit;
    std::optional<DirectInstance> direct;
};

// ---------------------------------------------------------------------------------------
// Reading an instance from its metadata (supports_gfx942_conv_wgrad_aot's field rules)
// ---------------------------------------------------------------------------------------

/// The implicit-GEMM tuning fields; a direct or helper instance holds 0 in each.
constexpr std::array<std::string_view, 8> GEMM_TUNING_FIELDS{
    "tile_m", "tile_n", "tile_k", "warp_m", "warp_n", "warp_tile_m", "warp_tile_n", "warp_tile_k"};
/// The implicit-GEMM 0/1 flags (lds_k_outer .. two_stage, then prefetch_global_regs, which
/// changes no launch value but is held to 0/1 as the adapter holds it; a direct or helper
/// instance holds 0 in each).
constexpr std::array<std::string_view, 7> GEMM_FLAG_FIELDS{"lds_k_outer",
                                                           "grouped",
                                                           "prefetch_addr",
                                                           "async_dma",
                                                           "unroll_k",
                                                           "two_stage",
                                                           "prefetch_global_regs"};
/// The capability fields a direct instance states and an implicit-GEMM one leaves at 0.
constexpr std::array<std::string_view, 10> DIRECT_CAPABILITY_FIELDS{"filter_h",
                                                                    "filter_w",
                                                                    "stride_h",
                                                                    "stride_w",
                                                                    "pad_h",
                                                                    "pad_w",
                                                                    "dilation_h",
                                                                    "dilation_w",
                                                                    "cpg",
                                                                    "kpg"};

/// gfx942_conv_wgrad_aot_plan's refusal of a helper, verbatim.
constexpr std::string_view HELPER_REFUSAL = "a helper is launched only by its pipeline";

/// The instance a kernel's metadata describes (supports_gfx942_conv_wgrad_aot's field
/// rules), when it is a complete instance of one family. @p metadata answers
/// intField(name) -> std::optional<int64_t> and stringField(name) -> const std::string*.
/// kernel_family is read first, so no family's checks run on another's placeholders; a
/// missing or malformed field refuses the kernel. rocKE's own spec validators are not
/// re-run here: the plan runs them on the real problem.
template <typename Metadata>
std::optional<AotInstance> parseAotInstance(const Metadata& metadata)
{
    const auto equalsString = [&](std::string_view field, std::string_view expected) {
        const auto* value = metadata.stringField(field);
        return value != nullptr && *value == expected;
    };
    const auto equalsInt = [&](std::string_view field, int64_t expected) {
        return metadata.intField(field) == std::optional<int64_t>(expected);
    };
    const auto isZero = [&](std::string_view field) { return equalsInt(field, 0); };
    const auto intIn = [&](std::string_view field, int64_t low, int64_t high) {
        const auto value = metadata.intField(field);
        return value && *value >= low && *value <= high ? value : std::nullopt;
    };
    const auto* dtypeName = metadata.stringField("dtype");
    const auto dtype = dtypeName == nullptr ? std::nullopt : parseElementType(*dtypeName);
    if(!dtype || !equalsString("layout", "NHWC") || !equalsInt("wave_size", WAVE_SIZE))
    {
        return std::nullopt;
    }
    const auto familyValue = metadata.intField("kernel_family");
    const auto family = familyValue ? parseKernelFamily(*familyValue) : std::nullopt;
    const auto* variantName = metadata.stringField("direct_variant");
    const auto variant = variantName == nullptr ? std::nullopt : parseDirectVariant(*variantName);
    if(!family || !variant)
    {
        return std::nullopt;
    }

    if(*family == KernelFamily::IMPLICIT_GEMM)
    {
        const auto* pipeline = metadata.stringField("pipeline");
        const auto* epilogue = metadata.stringField("epilogue");
        if(*variant != DirectVariant::NONE || pipeline == nullptr || epilogue == nullptr
           || metadata.stringField("lds_layout") == nullptr
           || (*pipeline != "mem" && *pipeline != "compv3" && *pipeline != "compv4")
           || (*epilogue != "default" && *epilogue != "cshuffle")
           || !std::all_of(DIRECT_CAPABILITY_FIELDS.begin(), DIRECT_CAPABILITY_FIELDS.end(), isZero)
           || !std::all_of(DIRECT_KNOB_FIELDS.begin(),
                           DIRECT_KNOB_FIELDS.end(),
                           [&](const auto& f) { return isZero(f.first); }))
        {
            return std::nullopt;
        }
        std::array<int64_t, GEMM_TUNING_FIELDS.size()> tuning{};
        for(size_t i = 0; i < GEMM_TUNING_FIELDS.size(); ++i)
        {
            const auto value = intIn(GEMM_TUNING_FIELDS[i], 1, I32_MAX);
            if(!value)
            {
                return std::nullopt;
            }
            tuning[i] = *value;
        }
        std::array<int64_t, 3> vectors{};
        constexpr std::array<std::string_view, 3> VECTOR_FIELDS{
            "vector_size_a", "vector_size_b", "vector_size_c"};
        for(size_t i = 0; i < vectors.size(); ++i)
        {
            const auto value = metadata.intField(VECTOR_FIELDS[i]);
            // 0: the builder picks the width (the identity records None as 0).
            if(!value || (*value != 0 && *value != 1 && *value != 2 && *value != 4 && *value != 8))
            {
                return std::nullopt;
            }
            vectors[i] = *value;
        }
        std::array<bool, GEMM_FLAG_FIELDS.size()> flags{};
        for(size_t i = 0; i < GEMM_FLAG_FIELDS.size(); ++i)
        {
            const auto value = intIn(GEMM_FLAG_FIELDS[i], 0, 1);
            if(!value)
            {
                return std::nullopt;
            }
            flags[i] = *value == 1;
        }
        const auto splitK = intIn("split_k", -1, I32_MAX);
        const auto groupMerge = intIn("group_merge", 1, I32_MAX);
        const auto wsReplicas = intIn("ws_replicas", 0, I32_MAX);
        const auto ldsKPad = intIn("lds_k_pad", 0, I32_MAX);
        const bool twoStage = flags[5];
        if(!splitK || *splitK == 0 || !groupMerge || !wsReplicas || !ldsKPad
           || (twoStage && *splitK == 1))
        {
            return std::nullopt;
        }
        // kgroup: absent in a descriptor that predates the knob (0).
        int64_t kgroup = 0;
        if(const auto value = metadata.intField("kgroup"))
        {
            if(*value != 0 && *value != 2 && *value != 4)
            {
                return std::nullopt;
            }
            kgroup = *value;
        }
        // acc_f64: absent in a descriptor that predates the knob (0).
        bool accF64 = false;
        if(const auto value = metadata.intField("acc_f64"))
        {
            if(*value != 0 && *value != 1)
            {
                return std::nullopt;
            }
            accF64 = *value == 1;
        }
        // A single-stage binary accumulates its slices in the 16-bit dW, whose rounding f64
        // sums cannot undo (rocKE's _acc_f64_conflict refuses the same).
        if(accF64 && !twoStage)
        {
            return std::nullopt;
        }
        ImplicitInstance instance{tuning[0], tuning[1], tuning[2], tuning[3], tuning[4]};
        instance.kgroup = kgroup;
        instance.accF64 = accF64;
        instance.vectorA = vectors[0];
        instance.vectorB = vectors[1];
        instance.vectorC = vectors[2];
        instance.epilogue = *epilogue == "cshuffle" ? Epilogue::CSHUFFLE : Epilogue::DEFAULT;
        instance.groupMerge = *groupMerge;
        instance.splitK = *splitK;
        instance.twoStage = twoStage;
        instance.wsReplicas = *wsReplicas;
        instance.grouped = flags[1];
        instance.asyncDma = flags[3];
        if(instance.warpM > MAX_BLOCK_THREADS / WAVE_SIZE
           || instance.warpN > MAX_BLOCK_THREADS / (WAVE_SIZE * instance.warpM))
        {
            return std::nullopt;
        }
        return AotInstance{*family, *dtype, instance, std::nullopt};
    }

    const bool helper = *family == KernelFamily::HELPER;
    // The Stage 2 fold records its slab count in ws_replicas; every other direct or
    // helper instance holds the placeholder 0 there.
    std::optional<int64_t> wsReplicas;
    if(*variant == DirectVariant::WS_REDUCE)
    {
        wsReplicas = intIn("ws_replicas", 1, I32_MAX);
    }
    else if(isZero("ws_replicas"))
    {
        wsReplicas = 0;
    }
    if(*variant == DirectVariant::NONE || helper != isHelperVariant(*variant)
       || !equalsString("pipeline", "direct") || !equalsString("epilogue", "direct")
       || !equalsString("lds_layout", "default")
       || !std::all_of(GEMM_TUNING_FIELDS.begin(), GEMM_TUNING_FIELDS.end(), isZero)
       || !std::all_of(GEMM_FLAG_FIELDS.begin(), GEMM_FLAG_FIELDS.end(), isZero)
       || !isZero("vector_size_a") || !isZero("vector_size_b") || !isZero("vector_size_c")
       || !equalsInt("group_merge", 1) || !wsReplicas || !isZero("lds_k_pad")
       || !equalsInt("split_k", 1))
    {
        return std::nullopt;
    }
    std::array<int64_t, DIRECT_CAPABILITY_FIELDS.size()> compiled{};
    for(size_t i = 0; i < DIRECT_CAPABILITY_FIELDS.size(); ++i)
    {
        const auto value = intIn(DIRECT_CAPABILITY_FIELDS[i], 0, I32_MAX);
        if(!value)
        {
            return std::nullopt;
        }
        compiled[i] = *value;
    }
    const DirectCapabilities caps{compiled[0],
                                  compiled[1],
                                  compiled[2],
                                  compiled[3],
                                  compiled[4],
                                  compiled[5],
                                  compiled[6],
                                  compiled[7],
                                  compiled[8],
                                  compiled[9]};
    if(helper)
    {
        if(!std::all_of(compiled.begin(), compiled.end(), [](int64_t v) { return v == 0; }))
        {
            return std::nullopt;
        }
    }
    else
    {
        if(caps.filterH < 1 || caps.filterH != caps.filterW || caps.dilationH != 1
           || caps.dilationW != 1 || caps.strideH < 1 || caps.strideH != caps.strideW
           || caps.padH != caps.padW)
        {
            return std::nullopt;
        }
        // cpg == 0 (kpg == 0) is a runtime channel count: direct_wgrad and _tiled take
        // both as kernargs, _gather bakes cpg only, every other family bakes both.
        switch(*variant)
        {
        case DirectVariant::WGRAD:
        case DirectVariant::TILED:
            if(caps.cpg != 0 || caps.kpg != 0)
            {
                return std::nullopt;
            }
            break;
        case DirectVariant::GATHER:
            if(caps.cpg == 0 || caps.kpg != 0)
            {
                return std::nullopt;
            }
            break;
        default:
            if(caps.cpg == 0 || caps.kpg == 0)
            {
                return std::nullopt;
            }
            break;
        }
    }
    DirectKnobs knobs{};
    for(const auto& [field, member] : DIRECT_KNOB_FIELDS)
    {
        const auto value = metadata.intField(field);
        if(!value
           || (directVariantUses(*variant, field) ? (*value < 0 || *value > I32_MAX) : *value != 0))
        {
            return std::nullopt;
        }
        knobs.*member = *value;
    }
    return AotInstance{
        *family, *dtype, std::nullopt, DirectInstance{*variant, caps, knobs, *wsReplicas}};
}

// ---------------------------------------------------------------------------------------
// The launch plan (gfx942_conv_wgrad_aot_plan)
// ---------------------------------------------------------------------------------------

/// The kernel a step launches (PLAN_KERNEL_CODES).
enum class PlanKernel : int64_t
{
    SELF = 0,
    FOLD = 1,
    WS_REDUCE = 2,
};

/// The ABI a step launches with (PLAN_ABI_CODES).
enum class Abi : int64_t
{
    /// (dY*, X*, dW*, dY_bytes, X_bytes, dW_bytes) then 42 i32 (IMPLICIT_KERNARG_NAMES).
    IMPLICIT = 0,
    /// (A*, B*, D*, A_bytes, B_bytes, D_bytes) then 14 i32: dY, X and an fp32 D.
    DIRECT_WGRAD = 1,
    /// (A*, D*, A_bytes, D_bytes, parts, channels): the fp32 partial slots, then dW.
    FOLD = 2,
    /// IMPLICIT with the scratch pair before ks / ks_count: the values are the 43 i32
    /// (IMPLICIT_TWO_STAGE_KERNARG_NAMES), the pointer ws_ptr the WS workspace.
    IMPLICIT_TWO_STAGE = 3,
    /// (ws_ptr*, dw_ptr*, wg_M, wg_N, ws_bytes, dw_bytes, groups): the Stage 2 fold.
    WS_REDUCE = 4,
};

/// The buffers a step binds (PLAN_BUFFER_CODES).
enum class Buffer : int64_t
{
    NONE = -1,
    DY = 0,
    X = 1,
    DW = 2,
    WS = 3,
    /// The fp32 dW a folded direct pipeline folds into before its cast to a 16-bit dW.
    WS_DW = 4,
};

/// One launch of a plan (Gfx942ConvWgradStep): values are the by-value i32 arguments after
/// the operands and their byte sizes, in ABI order; the workgroup is (block, 1, 1).
struct Step
{
    PlanKernel kernel;
    Abi abi;
    std::array<int64_t, 3> grid;
    int64_t block;
    std::array<Buffer, 3> buffers;
    std::vector<int32_t> values;
    /// A batch-slice launch's windows of dY and X (byte offset and bytes of each: dY
    /// offset, dY bytes, X offset, X bytes); std::nullopt binds them whole. Not part of the
    /// adapter's plan (serializePlan): only batchSplitPlan sets it.
    std::optional<std::array<int64_t, 4>> window = std::nullopt;
};

struct Workspace
{
    Buffer name;
    int64_t offset;
    int64_t bytes;
};

/// Everything the engine does to run one instance on one problem (Gfx942ConvWgradPlan):
/// zero dW when zeroDw and the WS workspace when zeroWs, then launch the steps. splitK is
/// the resolved split-K degree, a launch value of the implicit-GEMM step (ks_count) and
/// never part of a binary's identity; 1 wherever a launch does not split.
struct Plan
{
    Problem launched;
    Geometry geometry;
    std::vector<Step> steps;
    std::vector<Workspace> workspaces;
    bool zeroDw = false;
    int64_t splitK = 1;
    bool zeroWs = false;

    int64_t workspaceBytes() const
    {
        int64_t end = 0;
        for(const auto& region : workspaces)
        {
            end = std::max(end, region.offset + region.bytes);
        }
        return end;
    }

    std::optional<Workspace> workspace(Buffer name) const
    {
        for(const auto& region : workspaces)
        {
            if(region.name == name)
            {
                return region;
            }
        }
        return std::nullopt;
    }
};

/// Gfx942ConvWgradPlan.serialize: [zero_dw, zero_ws, split_k, workspace_bytes, #workspaces,
/// (name, offset, bytes)..., #steps, then per step kernel, abi, grid x/y/z, block, the
/// three buffer codes, #values, values...].
inline std::vector<int64_t> serializePlan(const Plan& plan)
{
    std::vector<int64_t> out{plan.zeroDw ? 1 : 0,
                             plan.zeroWs ? 1 : 0,
                             plan.splitK,
                             plan.workspaceBytes(),
                             static_cast<int64_t>(plan.workspaces.size())};
    for(const auto& region : plan.workspaces)
    {
        out.insert(out.end(), {static_cast<int64_t>(region.name), region.offset, region.bytes});
    }
    out.push_back(static_cast<int64_t>(plan.steps.size()));
    for(const auto& step : plan.steps)
    {
        out.insert(out.end(),
                   {static_cast<int64_t>(step.kernel),
                    static_cast<int64_t>(step.abi),
                    step.grid[0],
                    step.grid[1],
                    step.grid[2],
                    step.block});
        for(const auto buffer : step.buffers)
        {
            out.push_back(static_cast<int64_t>(buffer));
        }
        out.push_back(static_cast<int64_t>(step.values.size()));
        out.insert(out.end(), step.values.begin(), step.values.end());
    }
    return out;
}

/// Gfx942ConvWgradPlan.digest: FNV-1a 64 over serializePlan, each value as 8
/// little-endian bytes.
inline uint64_t planDigest(const Plan& plan)
{
    return conv_aot::fnv1a64(serializePlan(plan));
}

/// _grid_reason: a grid of @p block-thread workgroups launches when every axis is
/// positive, x is at most I32_MAX and y and z at most 65535. (The wgrad adapter bounds x
/// by I32_MAX alone, without dgrad's 2^32 work-item cap; it is followed exactly.)
inline bool gridFits(const std::array<int64_t, 3>& grid, int64_t block)
{
    return conv_aot::gridFits(grid, block, I32_MAX, std::numeric_limits<int64_t>::max());
}

/// The 42 by-value i32 of the wgrad implicit-GEMM ABI after (dY*, X*, dW*, dY_bytes,
/// X_bytes, dW_bytes): _wgrad_arg_names in rocke/library/kernels/common/conv_abi.py
/// (one-stage, 2-D). The kernel reads them positionally; the names are compared against
/// the packaged symbol's recorded arguments.
constexpr std::array<std::string_view, 42> IMPLICIT_KERNARG_NAMES{"p_N",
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
                                                                  "p_wg_M",
                                                                  "p_wg_N",
                                                                  "p_wg_K",
                                                                  "p_dY_stride_n",
                                                                  "p_dY_stride_ho",
                                                                  "p_dY_stride_wo",
                                                                  "p_X_stride_n",
                                                                  "p_X_stride_hi",
                                                                  "p_X_stride_wi",
                                                                  "p_dW_stride_k",
                                                                  "p_dW_stride_y",
                                                                  "p_dW_stride_x",
                                                                  "p_magic_k_Ho_mult",
                                                                  "p_magic_k_Ho_shift",
                                                                  "p_magic_k_Wo_mult",
                                                                  "p_magic_k_Wo_shift",
                                                                  "p_magic_n_X_mult",
                                                                  "p_magic_n_X_shift",
                                                                  "p_magic_n_cpg_mult",
                                                                  "p_magic_n_cpg_shift",
                                                                  "p_num_pid_m",
                                                                  "p_num_pid_n",
                                                                  "ks",
                                                                  "ks_count"};

/// The 14 values after (A*, B*, D*, A_bytes, B_bytes, D_bytes) of the direct wgrad ABI
/// (conv_direct_arg_names(direction="wgrad")).
constexpr std::array<std::string_view, 14> DIRECT_WGRAD_KERNARG_NAMES{"p_N",
                                                                      "p_Hi",
                                                                      "p_Wi",
                                                                      "p_Ho",
                                                                      "p_Wo",
                                                                      "p_groups",
                                                                      "p_total_c",
                                                                      "p_total_k",
                                                                      "p_dY_stride_n",
                                                                      "p_dY_stride_ho",
                                                                      "p_dY_stride_wo",
                                                                      "p_X_stride_n",
                                                                      "p_X_stride_hi",
                                                                      "p_X_stride_wi"};

/// The fold helper's scalars after (A*, D*, A_bytes, D_bytes) (DW_WGRAD_FOLD_ARGS).
constexpr std::array<std::string_view, 2> FOLD_KERNARG_NAMES{"parts", "channels"};

/// Where the two-stage ABI puts its scratch pair: after the first 40 implicit-GEMM values
/// (through p_num_pid_n), before ks / ks_count (conv_abi._wgrad_arg_names).
constexpr size_t TWO_STAGE_WS_POSITION = 40;

/// The Stage 2 fold's scalars after (ws_ptr*, dw_ptr*) (wgrad_reduce_signature).
constexpr std::array<std::string_view, 5> WS_REDUCE_KERNARG_NAMES{
    "wg_M", "wg_N", "ws_bytes", "dw_bytes", "groups"};

/// WgradReduceSpec's default tile: one thread per element of a 4 x 64 dW patch.
constexpr int64_t WS_REDUCE_TILE_M = 4;
constexpr int64_t WS_REDUCE_TILE_N = 64;

/// CAST_WS_REPLICAS: the Stage 2 fold a direct instance launches as the cast of its fp32
/// dW into a 16-bit graph dW has one slab.
constexpr int64_t CAST_WS_REPLICAS = 1;

/// _WORKSPACE_ALIGN: workspace regions after the first start at a multiple of this.
constexpr int64_t WORKSPACE_ALIGN = conv_aot::WORKSPACE_ALIGNMENT;

/// The values for IMPLICIT_KERNARG_NAMES: ConvArgs.to_launch_values for a wgrad
/// ConvProblem at @p splitK. GEMM M = kpg, N = Y * X * cpg, K = N * Ho * Wo; strides are
/// packed NHWK dY, NHWC X and KYXC dW in elements; the magic pairs divide by Ho, Wo
/// (k -> n, ho, wo) and X, cpg (n -> y, x, c); num_pid_m / num_pid_n are the unmerged tile
/// counts; ks is wg_K split splitK ways rounded up to whole tile_k tiles. std::nullopt when
/// a value leaves i32.
inline std::optional<std::vector<int32_t>> implicitKernargs(const Problem& p,
                                                            const Geometry& g,
                                                            const ImplicitInstance& instance,
                                                            int64_t splitK)
{
    const auto wgN = p.y * p.x * g.cpg;
    const auto wgK = p.n * g.ho * g.wo;
    const auto magicHo = magicDivision(g.ho);
    const auto magicWo = magicDivision(g.wo);
    const auto magicX = magicDivision(p.x);
    const auto magicCpg = magicDivision(g.cpg);
    if(!magicHo || !magicWo || !magicX || !magicCpg)
    {
        return std::nullopt;
    }
    const std::array<int64_t, 42> values{p.n,
                                         p.hi,
                                         p.wi,
                                         p.c,
                                         p.k,
                                         p.y,
                                         p.x,
                                         p.strideH,
                                         p.strideW,
                                         p.padH,
                                         p.padW,
                                         p.dilationH,
                                         p.dilationW,
                                         p.groups,
                                         g.ho,
                                         g.wo,
                                         g.cpg,
                                         g.kpg,
                                         g.kpg,
                                         wgN,
                                         wgK,
                                         g.ho * g.wo * p.k,
                                         g.wo * p.k,
                                         p.k,
                                         p.hi * p.wi * p.c,
                                         p.wi * p.c,
                                         p.c,
                                         wgN,
                                         p.x * g.cpg,
                                         g.cpg,
                                         magicHo->multiplier,
                                         magicHo->shift,
                                         magicWo->multiplier,
                                         magicWo->shift,
                                         magicX->multiplier,
                                         magicX->shift,
                                         magicCpg->multiplier,
                                         magicCpg->shift,
                                         ceilDiv(g.kpg, instance.tileM),
                                         ceilDiv(wgN, instance.tileN),
                                         ceilDiv(wgK, instance.tileK * splitK) * instance.tileK,
                                         splitK};
    std::vector<int32_t> out;
    out.reserve(values.size());
    for(const auto value : values)
    {
        if(!fitsI32(value))
        {
            return std::nullopt;
        }
        out.push_back(static_cast<int32_t>(value));
    }
    return out;
}

/// The 14 values of the direct wgrad block (DIRECT_WGRAD_KERNARG_NAMES): the extents, then
/// dY's NHWK and X's NHWC strides. Bounded by the tensors' element counts, which
/// deriveGeometry keeps within i32.
inline std::vector<int32_t> directWgradValues(const Problem& p, const Geometry& g)
{
    const std::array<int64_t, 14> values{p.n,
                                         p.hi,
                                         p.wi,
                                         g.ho,
                                         g.wo,
                                         p.groups,
                                         p.c,
                                         p.k,
                                         g.ho * g.wo * p.k,
                                         g.wo * p.k,
                                         p.k,
                                         p.hi * p.wi * p.c,
                                         p.wi * p.c,
                                         p.c};
    return {values.begin(), values.end()};
}

// ---- implicit GEMM -------------------------------------------------------------------

/// _vec: the widest of 8, 4, 2, 1 dividing @p n (WgradConvSpec.default_vector_sizes).
inline int64_t defaultVectorWidth(int64_t n)
{
    for(const auto width : {8, 4, 2})
    {
        if(n % width == 0)
        {
            return width;
        }
    }
    return 1;
}

/// wgrad_atomic_epilogue_available on a wave64 target with a 16-bit dW: the packed
/// <2 x dtype> atomic needs an even dW row (Y * X * cpg) and an even store width --
/// @p vectorC, or the builder's widest one dividing cpg when 0.
inline bool packedAtomicEpilogueAvailable(const Problem& p, const Geometry& g, int64_t vectorC)
{
    const auto wgN = p.y * p.x * g.cpg;
    const auto storeVec = vectorC != 0 ? vectorC : defaultVectorWidth(g.cpg);
    return wgN % 2 == 0 && storeVec % 2 == 0;
}

/// identity_supports_problem for a wgrad implicit-GEMM binary (llvm flavor aside: the
/// pack ships one): group_merge's depthwise rules, the operands' vector alignment, the
/// grouped code path, a one-stage split-K binary's packed atomic, async DMA's recorded
/// chunk width (never recorded by a wgrad identity, so an async binary serves nothing) and
/// the per-axis grid cap of _grid_fits.
inline bool
    implicitSupportsProblem(const Problem& p, const Geometry& g, const ImplicitInstance& instance)
{
    const auto gm = std::max<int64_t>(1, instance.groupMerge);
    std::array<int64_t, 3> extents{g.kpg, g.cpg, g.cpg};
    if(gm > 1)
    {
        // _group_merge_fits: depthwise only, gm divides groups, the merged GEMM in one tile.
        if(g.cpg != 1 || g.kpg != 1 || p.groups % gm != 0 || g.kpg * gm > instance.tileM
           || p.y * p.x * g.cpg * gm > instance.tileN)
        {
            return false;
        }
        extents = {g.kpg * gm, g.cpg * gm, g.cpg};
    }
    const std::array<int64_t, 3> widths{instance.vectorA, instance.vectorB, instance.vectorC};
    for(size_t i = 0; i < extents.size(); ++i)
    {
        if(widths[i] != 0 && extents[i] != 0 && extents[i] % widths[i] != 0)
        {
            return false;
        }
    }
    if(p.groups > 1 && !instance.grouped)
    {
        return false;
    }
    if(instance.splitK > 1 && !instance.twoStage
       && !packedAtomicEpilogueAvailable(p, g, instance.vectorC))
    {
        return false;
    }
    if(instance.asyncDma)
    {
        return false;
    }
    const auto gy = ceilDiv(g.kpg * gm, instance.tileM);
    const auto gx = ceilDiv(p.y * p.x * g.cpg * gm, instance.tileN);
    return gy <= MAX_GRID_DIM && gx <= MAX_GRID_DIM && p.groups / gm <= MAX_GRID_DIM;
}

/// wgrad_workspace_nbytes: groups * ws_replicas * wg_M * wg_N f32 -- the unmerged dW,
/// replicated; std::nullopt past MAX_WGRAD_WS_BYTES.
inline std::optional<int64_t>
    twoStageWorkspaceBytes(const Problem& p, const Geometry& g, const ImplicitInstance& instance)
{
    const auto bytes
        = boundedProduct({p.groups, effectiveWsReplicas(instance), g.kpg, p.y * p.x * g.cpg, 4});
    if(!bytes || *bytes > MAX_WGRAD_WS_BYTES)
    {
        return std::nullopt;
    }
    return bytes;
}

/// GFX942_TWO_STAGE_NUMERICS_CHAIN / _MAX_SPLIT_K (dispatch.grouped_convolution): each
/// Stage 1 slice sums its share of the reduction (N * Ho * Wo) in fp32 before adding it
/// into the workspace. On a long reduction a dW element near zero is the difference of
/// running sums far larger than itself, and a long slice rounds them past the 16-bit
/// tolerance of a float64 reference. Measured on gfx942: slices of at most 2048 reduction
/// rows leave a passing candidate on every validated problem, up to 1024 slices (more
/// slices add their own rounding in the workspace); the floor does not make every kernel
/// pass, and the kernels that still miss the tolerance are refused per problem
/// (Gfx942ConvWgradNumericsRefusal.hpp).
///
/// The cap bounds how far the floor raises one launch's degree; it is not a bound on the
/// partial sums the workspace takes. The CK formula alone may request more slices (up to
/// the z budget), and a batch past the i32 ABI (batchSplitPlan) resolves each batch slice
/// as a problem of its own, so its launches together add up to slices x their degree
/// partial sums into the one workspace. Each batch slice's chains are held to the floor
/// as one launch over that many images would be; capping the slices' total instead would
/// lengthen those chains, the error the floor exists to bound. The two constants restate
/// Python's; the floor's boundary tests in TestGfx942ConvWgradGeometry.cpp and
/// test_convolution_backward_filter_gfx942_aot_packaging.py pin the same values.
constexpr int64_t TWO_STAGE_NUMERICS_CHAIN = 2048;
constexpr int64_t TWO_STAGE_NUMERICS_MAX_SPLIT_K = 1024;

/// gfx942_two_stage_numerics_floor: the smallest two-stage degree whose slices sum at most
/// TWO_STAGE_NUMERICS_CHAIN rows of a @p reduction (N * Ho * Wo) long reduction, capped at
/// TWO_STAGE_NUMERICS_MAX_SPLIT_K. Python multiplies the depth Do into the reduction; this
/// engine serves 2-D problems only (matchProblem), so the reduction has no depth here.
inline int64_t twoStageNumericsFloor(int64_t reduction)
{
    return std::min(TWO_STAGE_NUMERICS_MAX_SPLIT_K,
                    std::max<int64_t>(1, ceilDiv(reduction, TWO_STAGE_NUMERICS_CHAIN)));
}

/// The long-reduction numerics rule. A dW element near zero on a long reduction can land
/// outside the strict 16-bit tolerance of a float64 reference, and which (problem, kernel)
/// pairs do is not stable across input data, so a table measured on one input cannot close
/// it. Beyond these lengths of the reduction (N * Ho * Wo) the engine does not offer the
/// kernels that sum it in one f32 chain (single-stage instances: every measured failure of
/// one starts at 73728) nor, from ACC_F64_REDUCTION on, any two-stage instance whose slices
/// sum in f32: there the slice sums miss the tolerance whatever the split (the measured
/// failures cover every such kernel of the 4718592-term reductions, and kernels within a
/// few percent of it on 4194304 and 7372800). From that length on only the f64-accumulator
/// instances (ImplicitInstance::accF64) serve, and, slower, they are offered nowhere else.
constexpr int64_t SINGLE_STAGE_NUMERICS_REDUCTION = 49152;
constexpr int64_t ACC_F64_REDUCTION = 2097152;

/// Whether the long-reduction rule refuses @p instance on a @p reduction (N * Ho * Wo) long
/// problem. Direct and helper instances are not implicit GEMM and are never refused here.
inline bool refusedOnLongReduction(const ImplicitInstance& instance, int64_t reduction)
{
    if(instance.accF64)
    {
        return reduction < ACC_F64_REDUCTION;
    }
    if(!instance.twoStage)
    {
        return reduction >= SINGLE_STAGE_NUMERICS_REDUCTION;
    }
    return reduction >= ACC_F64_REDUCTION;
}

/// The same rule for the native NCHW dense wgrad kernels (direct_nchw_wgrad), whose
/// launch-time split divides the reduction among the workgroups: each one sums
/// ceil(reduction / split) terms in fp32. A kernel that stores its sums once (split 1)
/// takes the single-stage limit on that chain; a two-stage one, whose f32 atomics add
/// every split's sums into the workspace, misses the tolerance on shorter chains (the
/// measured failures start at 16384 terms per split), so its limit is lower. A
/// single-stage kernel with split > 1 adds every split's sums into the 16-bit dW: it has
/// no measured limit and is refused on every reduction (the gfx942 native catalog, built
/// with --wgrad-two-stage, has none). Python has no counterpart of this half of the rule:
/// rocKE's dispatcher offers no native NCHW wgrad kernel.
constexpr int64_t NATIVE_TWO_STAGE_NUMERICS_CHAIN = 8192;

/// Whether the long-reduction rule refuses a native dense wgrad kernel with launch-time
/// @p split (0 or 1: unsplit) and @p twoStage on a @p reduction long problem.
inline bool nativeRefusedOnLongReduction(bool twoStage, int64_t split, int64_t reduction)
{
    if(!twoStage && split > 1)
    {
        return true;
    }
    const auto chain = ceilDiv(reduction, std::max<int64_t>(1, split));
    return twoStage ? chain > NATIVE_TWO_STAGE_NUMERICS_CHAIN
                    : chain >= SINGLE_STAGE_NUMERICS_REDUCTION;
}

/// gfx942_conv_wgrad_aot_split_k for a two-stage binary: resolve_conv_split_k("wgrad",
/// reduction="workspace", allow_unsplit=False). A scratch that leaves i32 has no degree
/// (std::nullopt; Python raises). Otherwise _rule over the CK formula (fed the fp32 dW the
/// workspace accumulates, so no 16-bit atomic cap): the degree clamped to the z budget,
/// which on gfx942 may be 1 -- the CK formula does not refuse a single K tile the way
/// gfx950's cost model does; the extra slices add zeros. On a long reduction the degree is
/// raised to the numerics floor (twoStageNumericsFloor); a floor past the z budget has no
/// degree (std::nullopt; Python raises), since a clamped floor would leave longer slices.
inline std::optional<int64_t>
    resolveTwoStageSplitK(const Problem& p, const Geometry& g, const ImplicitInstance& instance)
{
    const auto gm = std::max<int64_t>(1, instance.groupMerge);
    const auto gridGroups = std::max<int64_t>(1, p.groups / gm);
    const auto zCap = MAX_GRID_DIM_Z / gridGroups;
    if(!twoStageWorkspaceBytes(p, g, instance))
    {
        return std::nullopt;
    }
    const auto requested = ckFormulaSplitK(g.kpg * gm,
                                           p.y * p.x * g.cpg * gm,
                                           p.n * g.ho * g.wo,
                                           instance.tileM,
                                           instance.tileN,
                                           gridGroups,
                                           instance.warpM * instance.warpN * WAVE_SIZE);
    // An f64-accumulator instance rounds each slice's sum to f32 once, so the length of a
    // slice does not bound its error: no numerics floor.
    const auto floor = instance.accF64 ? int64_t{1} : twoStageNumericsFloor(p.n * g.ho * g.wo);
    if(floor > zCap)
    {
        // Clamping the floor to the z budget would run slices longer than the chain the
        // floor exists to bound: the instance is refused instead (Python raises).
        return std::nullopt;
    }
    return std::max<int64_t>(1, std::min(std::max(requested, floor), zCap));
}

/// gfx942_conv_wgrad_aot_split_k: resolve_conv_split_k("wgrad", reduction="atomic",
/// epilogue=the instance's, allow_unsplit=True). The packed 16-bit atomic is the only
/// reduction a one-stage binary has; without it (a merged tile, the default epilogue, or
/// an odd dW row / store width) the launch runs unsplit. Otherwise _rule over the CK
/// formula: the degree clamped to the z budget, then held to the 16-bit atomic's cap.
inline int64_t resolveSplitK(const Problem& p, const Geometry& g, const ImplicitInstance& instance)
{
    if(instance.splitK == 1)
    {
        // A one-stage binary built at split_k == 1 carries no packed-atomic epilogue at
        // all (see the ImplicitInstance::splitK comment) -- epilogue alone (cshuffle vs
        // default) does not distinguish it from an atomic-capable sk2 binary, so a
        // dynamically resolved degree > 1 here would have every grid-z block overwrite
        // dW instead of accumulating into it. Matches the Python-side rule in
        // dispatch.grouped_convolution._wgrad_split_k /
        // convolution_backward_filter_gfx942.gfx942_conv_wgrad_aot_split_k.
        return 1;
    }
    const auto gm = std::max<int64_t>(1, instance.groupMerge);
    const auto gridGroups = std::max<int64_t>(1, p.groups / gm);
    const auto zCap = MAX_GRID_DIM_Z / gridGroups;
    const bool atomicOk = packedAtomicEpilogueAvailable(p, g, 0) && gm == 1
                          && instance.epilogue != Epilogue::DEFAULT;
    if(!atomicOk)
    {
        return 1;
    }
    const auto requested = ckFormulaSplitK(g.kpg * gm,
                                           p.y * p.x * g.cpg * gm,
                                           p.n * g.ho * g.wo,
                                           instance.tileM,
                                           instance.tileN,
                                           gridGroups,
                                           instance.warpM * instance.warpN * WAVE_SIZE);
    const auto degree = std::max<int64_t>(1, std::min(requested, zCap));
    return std::min(degree, ATOMIC_16BIT_MAX_SPLIT_K);
}

/// _implicit_plan: rocKE's offer, the split-K degree, the grid (N tiles, M tiles,
/// groups / group_merge * split_k) of warp_m * warp_n * 64 threads and the kernargs.
/// One-stage: dW zeroed whenever the slices atomic-add into it. Two-stage: the WS scratch
/// (offset 0) zeroed, Stage 1 atomic-adding its slices into it, then the Stage 2 fold
/// writing dW whole over (ceil(wg_N / 64), ceil(kpg / 4), groups) of 256 threads.
inline std::optional<Plan> implicitPlan(const Problem& problem, const ImplicitInstance& instance)
{
    const auto geometry = deriveGeometry(problem);
    // An implicit-GEMM instance stores dW in the activation dtype.
    if(!geometry || problem.dwFloat || !implicitSupportsProblem(problem, *geometry, instance))
    {
        return std::nullopt;
    }
    const auto& g = *geometry;
    const auto threads = instance.warpM * instance.warpN * WAVE_SIZE;
    std::optional<int64_t> resolved
        = instance.twoStage ? resolveTwoStageSplitK(problem, g, instance)
                            : std::optional<int64_t>(resolveSplitK(problem, g, instance));
    if(!resolved)
    {
        return std::nullopt;
    }
    const auto splitK = *resolved;
    const auto gridGroups
        = std::max<int64_t>(1, problem.groups) / std::max<int64_t>(1, instance.groupMerge);
    const std::array<int64_t, 3> grid{ceilDiv(problem.y * problem.x * g.cpg, instance.tileN),
                                      ceilDiv(g.kpg, instance.tileM),
                                      gridGroups * splitK};
    if(!gridFits(grid, threads))
    {
        return std::nullopt;
    }
    auto values = implicitKernargs(problem, g, instance, splitK);
    if(!values)
    {
        return std::nullopt;
    }
    if(!instance.twoStage)
    {
        // A binary built split (instance.splitK > 1) carries the packed-atomic epilogue,
        // which adds into dW at every launch degree, 1 included: dW is cleared whenever
        // the binary is atomic (_implicit_plan's zero_dw=spec.split_k > 1).
        Plan plan{problem, g, {}, {}, instance.splitK > 1, splitK};
        plan.steps.push_back(Step{PlanKernel::SELF,
                                  Abi::IMPLICIT,
                                  grid,
                                  threads,
                                  {Buffer::DY, Buffer::X, Buffer::DW},
                                  std::move(*values)});
        return plan;
    }
    const auto wsBytes = *twoStageWorkspaceBytes(problem, g, instance);
    values->insert(values->begin() + TWO_STAGE_WS_POSITION, static_cast<int32_t>(wsBytes));
    const auto wgN = problem.y * problem.x * g.cpg;
    const std::array<int64_t, 3> reduceGrid{
        ceilDiv(wgN, WS_REDUCE_TILE_N), ceilDiv(g.kpg, WS_REDUCE_TILE_M), problem.groups};
    constexpr int64_t REDUCE_THREADS = WS_REDUCE_TILE_M * WS_REDUCE_TILE_N;
    if(!gridFits(reduceGrid, REDUCE_THREADS))
    {
        return std::nullopt;
    }
    Plan plan{problem, g, {}, {{Buffer::WS, 0, wsBytes}}, false, splitK, true};
    plan.steps.push_back(Step{PlanKernel::SELF,
                              Abi::IMPLICIT_TWO_STAGE,
                              grid,
                              threads,
                              {Buffer::DY, Buffer::X, Buffer::DW},
                              std::move(*values)});
    plan.steps.push_back(Step{PlanKernel::WS_REDUCE,
                              Abi::WS_REDUCE,
                              reduceGrid,
                              REDUCE_THREADS,
                              {Buffer::WS, Buffer::NONE, Buffer::DW},
                              {static_cast<int32_t>(g.kpg),
                               static_cast<int32_t>(wgN),
                               static_cast<int32_t>(wsBytes),
                               static_cast<int32_t>(g.tensorBytes[2]),
                               static_cast<int32_t>(problem.groups)}});
    return plan;
}

// ---- direct pipelines ----------------------------------------------------------------

/// The direct kernels' view of the problem (DirectConvProblem): one stride and one padding.
struct DirectProblem
{
    int64_t n;
    int64_t h;
    int64_t w;
    int64_t groups;
    int64_t cpg;
    int64_t kpg;
    int64_t kh;
    int64_t kw;
    int64_t pad;
    int64_t stride;
    int64_t ho;
    int64_t wo;

    int64_t totalC() const
    {
        return groups * cpg;
    }
    int64_t totalK() const
    {
        return groups * kpg;
    }
};

/// One direct compute pass on the real problem (direct_spec_for_problem's spec): its grid
/// and block, and for a folded pipeline the partial-slot workspace, the partition count
/// and the fold's channel count.
struct DirectLaunch
{
    std::array<int64_t, 3> grid;
    int64_t block;
    int64_t workspaceBytes = 0;
    int64_t partitions = 0;
    int64_t foldChannels = 0;
};

/// DirectConvWgradSpec (runtime channels): validate() and is_valid_wgrad_spec (gfx950
/// has every MFMA atom and ds_read_tr they ask for), direct_spec_for_problem's "no C tile
/// wider than cpg" rule, its LDS (lds_bytes) within DIRECT_LDS_BUDGET_BYTES, then
/// direct_launch_geometry.
inline std::optional<DirectLaunch> directWgradLaunch(const DirectProblem& p, const DirectKnobs& k)
{
    const auto wavesK = knobOr(k.wavesK, 1);
    const auto wavesC = knobOr(k.wavesC, 1);
    const auto wavesQ = knobOr(k.wavesQ, 1);
    const auto hoPerBlock = knobOr(k.hoPerBlock, 4);
    const auto mfmaK = knobOr(k.mfmaK, 32);
    const auto threads = satMul({wavesK, wavesC, wavesQ, WAVE_SIZE});
    if(p.kpg < 16 || p.cpg < 16 || p.kh < 1 || p.kh > 8 || p.kw < 1 || p.kw > 8
       || satMul(wavesK, wavesC) > 16 || threads > MAX_BLOCK_THREADS || (mfmaK != 16 && mfmaK != 32)
       || p.stride != 1 || wavesC > ceilDiv(p.cpg, 16))
    {
        return std::nullopt;
    }
    // DirectConvWgradSpec.lds_bytes: the row-strip build's dY partitions (waves_k *
    // waves_q of mfma_k rows) and its X strip partitions (waves_c * waves_q of the
    // mfma_k + kw - 1 strip padded to whole mfma_k-row load passes), 16 16-bit channels
    // a row.
    const auto stripPasses = ceilDiv(mfmaK + p.kw - 1, mfmaK);
    const auto stripGroups = std::min(wavesK, stripPasses);
    const auto stripRows = ceilDiv(stripPasses, stripGroups) * stripGroups * mfmaK;
    const auto lds = satMul({wavesQ, 16, 2, wavesK * mfmaK + wavesC * stripRows});
    if(lds > DIRECT_LDS_BUDGET_BYTES)
    {
        return std::nullopt;
    }
    const auto blockK = wavesK * 16;
    const auto blockC = wavesC * 16;
    const auto woTiles = ceilDiv((p.w + 2 * p.pad - p.kw) / p.stride + 1, mfmaK);
    return DirectLaunch{{p.groups * ceilDiv(p.kpg, blockK) * ceilDiv(p.cpg, blockC),
                         ceilDiv(p.h, hoPerBlock),
                         p.n * ceilDiv(woTiles, wavesQ)},
                        threads};
}

/// DirectWgradTiledSpec: is_valid_wgrad_tiled_spec, then launch_geometry -- the channel
/// tiles times min(ceil(segments / q_groups), ceil(target_blocks / tiles)) segment splits,
/// each block q_groups wave groups of waves_k * waves_c waves.
inline std::optional<DirectLaunch> tiledLaunch(const DirectProblem& p, const DirectKnobs& k)
{
    const auto waveK16 = knobOr(k.waveK16, 2);
    const auto waveC16 = knobOr(k.waveC16, 2);
    const auto wavesK = knobOr(k.wavesK, 4);
    const auto wavesC = knobOr(k.wavesC, 2);
    const auto rowsPerSeg = knobOr(k.rowsPerSeg, 30);
    const auto prefetch = knobOr(k.prefetch, 2);
    const auto targetBlocks = knobOr(k.targetBlocks, 256);
    const auto rowUnroll = k.rowUnroll;
    const auto unfoldN = knobOr(k.unfoldN, 1);
    const auto qGroups = knobOr(k.qGroups, 1);
    const auto oneTwoFour = [](int64_t v) { return v == 1 || v == 2 || v == 4; };
    const auto nWaves = satMul(wavesK, wavesC);
    const auto threads = satMul({nWaves, qGroups, WAVE_SIZE});
    if(p.stride != 1 || !oneTwoFour(waveK16) || !oneTwoFour(waveC16) || !isPowerOfTwo(wavesK)
       || !isPowerOfTwo(wavesC) || !oneTwoFour(unfoldN) || (qGroups != 1 && qGroups != 2)
       || (k.pingpong != 0 && qGroups != 2) || k.pingpong < 0 || k.pingpong > 1
       || threads > MAX_BLOCK_THREADS || p.cpg % 8 != 0 || p.kpg % 8 != 0 || p.kpg < 16 * waveK16
       || p.cpg < 16 * waveC16 || satMul({p.kh, p.kw, waveK16, waveC16, 4}) > 192
       || targetBlocks < 1)
    {
        return std::nullopt;
    }
    const auto buffers = prefetch + 1;
    if(rowUnroll % buffers != 0)
    {
        return std::nullopt;
    }
    const auto unroll = rowUnroll != 0 ? rowUnroll : std::lcm(buffers, p.kh);
    if(rowsPerSeg % unroll != 0 || p.kh > 8 || p.kw > 8)
    {
        return std::nullopt;
    }
    const auto blockK = 16 * waveK16 * wavesK;
    const auto blockC = 16 * waveC16 * wavesC;
    const auto stripW = 32 / unfoldN;
    const auto seg = stripW + p.kw - 1;
    const auto ik = ceilDiv(ceilDiv(32 * blockK / 8, WAVE_SIZE), nWaves);
    const auto ic = ceilDiv(ceilDiv(unfoldN * seg * blockC / 8, WAVE_SIZE), nWaves);
    const auto slot = qGroups * nWaves * (ik + ic) * WAVE_SIZE * 8 * 2;
    // The q-group reduction buffers: the second group's partial gradients, in fp32.
    const auto reduction = qGroups > 1 ? 2 * nWaves * waveK16 * waveC16 * WAVE_SIZE * 4 * 4 : 0;
    if(buffers * slot + reduction > DIRECT_LDS_BUDGET_BYTES)
    {
        return std::nullopt;
    }
    const auto channelTiles = p.groups * ceilDiv(p.kpg, blockK) * ceilDiv(p.cpg, blockC);
    const auto segments = ceilDiv(p.n, unfoldN) * ceilDiv(p.wo, stripW) * ceilDiv(p.h, rowsPerSeg);
    const auto splits = std::min(ceilDiv(segments, qGroups), ceilDiv(targetBlocks, channelTiles));
    return DirectLaunch{{channelTiles * splits, 1, 1}, threads};
}

/// DwWgradLdsSpec (cols_per_lane 1): is_valid_dw_wgrad_lds_spec, then (channel tiles,
/// partitions) of lanes_c * lanes_w threads storing ceil-many partial slots.
inline std::optional<DirectLaunch> dwLaunch(const DirectProblem& p, const DirectKnobs& k)
{
    const auto lanesC = knobOr(k.lanesC, 8);
    const auto lanesW = knobOr(k.lanesW, 32);
    const auto prefetch = knobOr(k.prefetch, 2);
    const auto rowsPerSeg = knobOr(k.rowsPerSeg, 32);
    const auto targetBlocks = knobOr(k.targetBlocks, 1024);
    const auto threads = satMul(lanesC, lanesW);
    if(p.cpg != 1 || p.kpg != 1 || p.groups % 8 != 0 || threads < WAVE_SIZE
       || threads % WAVE_SIZE != 0 || threads > MAX_BLOCK_THREADS || p.kh * p.kw * 8 > 128)
    {
        return std::nullopt;
    }
    const auto blockC = 8 * lanesC;
    const auto blockWo = lanesW;
    const auto unroll = prefetch + ceilDiv(p.kh, p.stride);
    const auto nWaves = threads / WAVE_SIZE;
    const auto dmaInstrs
        = [&](int64_t cols) { return ceilDiv(ceilDiv(cols * (blockC / 8), WAVE_SIZE), nWaves); };
    const auto xCols = (blockWo - 1) * p.stride + p.kw;
    const auto xRow = satMul({threads, dmaInstrs(xCols), 8});
    const auto dyRow = threads * dmaInstrs(blockWo) * 8;
    const auto lds = satAdd(satAdd(satMul({p.stride, unroll, xRow, 2}), satMul({unroll, dyRow, 2})),
                            lanesW * blockC * 4);
    if(lds > DIRECT_LDS_BUDGET_BYTES)
    {
        return std::nullopt;
    }
    const auto channelTiles = ceilDiv(p.groups, blockC);
    const auto rps = ceilDiv(rowsPerSeg, unroll) * unroll;
    const auto units = p.n * ceilDiv(p.wo, blockWo) * ceilDiv(p.ho, rps);
    const auto partitions = std::min(units, ceilDiv(targetBlocks, channelTiles));
    return DirectLaunch{{channelTiles, partitions, 1},
                        threads,
                        partitions * p.kh * p.kw * p.groups * 4,
                        partitions,
                        p.groups};
}

/// DwWgradColsSpec: direct_spec_for_problem's baked channel count (the "channels" knob,
/// which a 0 leaves unstated -- rocKE then raises KeyError, a refusal), is_valid_dw_wgrad_
/// cols_spec, then (KH, partitions) of `threads` threads.
inline std::optional<DirectLaunch> dwColsLaunch(const DirectProblem& p, const DirectKnobs& k)
{
    const auto strip = knobOr(k.strip, 8);
    const auto threads = knobOr(k.threads, 64);
    const auto targetBlocks = knobOr(k.targetBlocks, 2048);
    const auto c = p.groups;
    if(k.channels == 0 || k.channels != c || p.cpg != 1 || p.kpg != 1 || c > 8 || p.kw * c > 96
       || threads < WAVE_SIZE || threads % WAVE_SIZE != 0 || threads > MAX_BLOCK_THREADS
       || (strip % 8) * c % 8 != 0 || (strip % 8) * (p.stride % 8) * c % 8 != 0
       || (p.w * c) % 8 != 0 || (p.wo * c) % 8 != 0 || p.wo % strip != 0
       || threads * p.kw * c * 4 > DIRECT_LDS_BUDGET_BYTES)
    {
        return std::nullopt;
    }
    const auto units = ceilDiv(p.n * p.ho * (p.wo / strip), threads);
    const auto partitions = std::min(units, ceilDiv(targetBlocks, p.kh));
    return DirectLaunch{{p.kh, partitions, 1},
                        threads,
                        partitions * p.kh * p.kw * p.groups * 4,
                        partitions,
                        p.groups};
}

/// DwWgradMfmaSpec: is_valid_dw_wgrad_mfma_spec (4 waves, 64 channels per block), then
/// (channel tiles, column tiles, row-chunk walkers).
inline std::optional<DirectLaunch> dwMfmaLaunch(const DirectProblem& p, const DirectKnobs& k)
{
    constexpr int64_t WAVES = 4;
    constexpr int64_t BLOCK_C = 64;
    constexpr int64_t CHUNKS = BLOCK_C / 8;
    const auto qTiles = knobOr(k.qTiles, 8);
    const auto rowsPerChunk = knobOr(k.rowsPerChunk, 16);
    const auto prefetch = knobOr(k.prefetch, 2);
    const auto targetBlocks = knobOr(k.targetBlocks, 2048);
    const auto unfoldN = knobOr(k.unfoldN, 1);
    if(p.cpg != 1 || p.kpg != 1 || p.stride != 1 || p.pad > p.kh - 1 || p.pad > p.kw - 1
       || p.groups % 8 != 0 || qTiles < 1 || qTiles > 8 || prefetch < 1 || prefetch > 4
       || unfoldN < 1 || unfoldN > 4)
    {
        return std::nullopt;
    }
    const auto blockQ = 4 * qTiles;
    const auto imagePitch = std::max({p.wo, p.wo + p.kw - 1 - p.pad, p.pad + p.w});
    if(unfoldN > 1 && unfoldN * imagePitch > blockQ)
    {
        return std::nullopt;
    }
    const auto sg = ceilDiv(p.kw, 4);
    const int64_t preshift = std::min<int64_t>(4, p.kw) - 1 > 2 ? 1 : 0;
    const auto winWords = 2 * (qTiles - 1) + 2 * (sg - 1) + 3;
    const auto inPitch = 8 * ceilDiv(winWords + preshift, 4);
    const auto inGroups = ceilDiv(2 * (winWords + preshift), 4);
    const auto ix = ceilDiv(ceilDiv(4 * inGroups * CHUNKS, WAVE_SIZE), WAVES);
    const auto iy = ceilDiv(ceilDiv(blockQ * CHUNKS, WAVE_SIZE), WAVES);
    const auto stage = prefetch * WAVES * (ix + iy) * WAVE_SIZE * 16;
    const auto lds = stage + (BLOCK_C * inPitch + BLOCK_C * (blockQ + 4)) * 2;
    if(lds > DIRECT_LDS_BUDGET_BYTES)
    {
        return std::nullopt;
    }
    const auto channelTiles = ceilDiv(p.groups, BLOCK_C);
    const auto nQ = ceilDiv(p.wo, blockQ);
    const auto units = ceilDiv(p.n, unfoldN) * ceilDiv(p.h, rowsPerChunk);
    const auto nZ = std::min(units, std::max<int64_t>(1, ceilDiv(targetBlocks, channelTiles * nQ)));
    const auto partitions = nQ * nZ;
    return DirectLaunch{{channelTiles, nQ, nZ},
                        WAVES * WAVE_SIZE,
                        partitions * p.kh * p.kw * p.groups * 4,
                        partitions,
                        p.groups};
}

/// WgradGatherSpec: is_valid_wgrad_gather_spec (dense, cpg baked), then (K tiles,
/// partitions); its fold runs per output channel over KH * KW * cpg taps.
inline std::optional<DirectLaunch> gatherLaunch(const DirectProblem& p, const DirectKnobs& k)
{
    const auto waveK16 = knobOr(k.waveK16, 2);
    const auto wavesK = knobOr(k.wavesK, 1);
    const auto prefetch = knobOr(k.prefetch, 2);
    const auto rowsPerSeg = knobOr(k.rowsPerSeg, 16);
    const auto targetBlocks = knobOr(k.targetBlocks, 1024);
    const auto threads = satMul(wavesK, WAVE_SIZE);
    const auto atoms = ceilDiv(p.kw * p.cpg, 16);
    if(p.groups != 1 || p.kpg % 8 != 0 || p.kw * p.cpg > 96 || (p.w * p.cpg) % 8 != 0
       || (32 * p.stride * p.cpg) % 8 != 0 || satMul({p.kh, waveK16, atoms, 4}) > 192
       || threads > MAX_BLOCK_THREADS)
    {
        return std::nullopt;
    }
    const auto blockK = 16 * waveK16 * wavesK;
    const auto unroll = prefetch + ceilDiv(p.kh, p.stride);
    const auto xElems = floorMod(-p.pad * p.cpg, 8) + ((32 - 1) * p.stride + p.kw) * p.cpg;
    const auto ix = ceilDiv(ceilDiv(ceilDiv(xElems, 8), WAVE_SIZE), wavesK);
    const auto iy = ceilDiv(ceilDiv(32 * blockK / 8, WAVE_SIZE), wavesK);
    const auto xSlot = threads * ix * 8 + 16;
    const auto dySlot = threads * iy * 8;
    if(satMul(satAdd(satMul({p.stride, unroll, xSlot}), satMul(unroll, dySlot)), 2)
       > DIRECT_LDS_BUDGET_BYTES)
    {
        return std::nullopt;
    }
    const auto kTiles = ceilDiv(p.kpg, blockK);
    const auto rps = ceilDiv(rowsPerSeg, unroll) * unroll;
    const auto units = p.n * ceilDiv(p.wo, 32) * ceilDiv(p.ho, rps);
    const auto partitions = std::min(units, ceilDiv(targetBlocks, kTiles));
    const auto taps = p.kh * p.kw * p.cpg;
    return DirectLaunch{
        {kTiles, partitions, 1}, threads, partitions * taps * p.kpg * 4, partitions, p.kpg};
}

/// GroupedWgradMfmaSpec: is_valid_grouped_wgrad_mfma_spec (cpg = kpg in {4, 8}), then
/// (channel tiles, column tiles, row-chunk walkers) of waves_q waves; its fold runs per
/// output channel (all groups' K) over KH * KW * cpg taps.
inline std::optional<DirectLaunch> groupedMfmaLaunch(const DirectProblem& p, const DirectKnobs& k)
{
    constexpr int64_t BLOCK_C = 64;
    constexpr int64_t CHUNKS = BLOCK_C / 8;
    const auto wavesQ = knobOr(k.wavesQ, 4);
    const auto waveQ4 = knobOr(k.waveQ4, 1);
    const auto rowsPerChunk = knobOr(k.rowsPerChunk, 56);
    const auto prefetch = knobOr(k.prefetch, 2);
    const auto targetBlocks = knobOr(k.targetBlocks, 1024);
    if(p.cpg != p.kpg || (p.cpg != 4 && p.cpg != 8) || p.stride != 1 || p.pad > p.kh - 1
       || p.pad > p.kw - 1 || p.totalC() % 8 != 0
       || (wavesQ != 1 && wavesQ != 2 && wavesQ != 4 && wavesQ != 8)
       || (waveQ4 != 1 && waveQ4 != 2 && waveQ4 != 4) || prefetch < 2 || prefetch > 4
       || p.kh * p.kw * (p.cpg / 4) * 4 > 128)
    {
        return std::nullopt;
    }
    const auto blockQ = 4 * waveQ4 * wavesQ;
    const auto ix = ceilDiv(ceilDiv((blockQ + p.kw - 1) * CHUNKS, WAVE_SIZE), wavesQ);
    const auto iy = ceilDiv(ceilDiv(blockQ * CHUNKS, WAVE_SIZE), wavesQ);
    const auto lds = prefetch * wavesQ * (ix + iy) * WAVE_SIZE * 16 + wavesQ * WAVE_SIZE * 4 * 4;
    if(lds > DIRECT_LDS_BUDGET_BYTES)
    {
        return std::nullopt;
    }
    const auto channelTiles = ceilDiv(p.totalC(), BLOCK_C);
    const auto nQ = ceilDiv(p.wo, blockQ);
    const auto units = p.n * ceilDiv(p.h, rowsPerChunk);
    const auto nZ = std::min(units, std::max<int64_t>(1, ceilDiv(targetBlocks, channelTiles * nQ)));
    const auto partitions = nQ * nZ;
    const auto taps = p.kh * p.kw * p.cpg;
    return DirectLaunch{{channelTiles, nQ, nZ},
                        wavesQ * WAVE_SIZE,
                        partitions * taps * p.totalK() * 4,
                        partitions,
                        p.totalK()};
}

/// identity_supports_problem for a direct binary: its filter, stride, padding and
/// dilation are the problem's, and so are its channel counts where it bakes them.
inline bool directCapabilitiesMatch(const DirectCapabilities& compiled,
                                    const Problem& problem,
                                    const Geometry& geometry)
{
    return compiled.filterH == problem.y && compiled.filterW == problem.x
           && compiled.strideH == problem.strideH && compiled.strideW == problem.strideH
           && compiled.dilationH == problem.dilationH && compiled.dilationW == problem.dilationW
           && compiled.padH == problem.padH && compiled.padW == problem.padH
           && (compiled.cpg == 0 || compiled.cpg == geometry.cpg)
           && (compiled.kpg == 0 || compiled.kpg == geometry.kpg);
}

/// direct_wgrad_fold_knobs: the fold's taps per output channel -- KH * KW, times cpg for
/// the per-channel (gather, grouped MFMA) folds.
inline int64_t foldTaps(DirectVariant variant, int64_t kh, int64_t kw, int64_t cpg)
{
    return kh * kw * (isPerChannelFoldVariant(variant) ? cpg : 1);
}

/// DwWgradFoldSpec.launch_geometry: ceil(channels * taps / 64) blocks of 16 waves.
constexpr int64_t FOLD_COLUMNS = 64;
constexpr int64_t FOLD_THREADS = int64_t{16} * 64;

/// _direct_plan: one stride and one padding, rocKE's capability match, the variant's
/// validator and launch geometry on the real problem, then
///   * direct_wgrad / _tiled: one launch atomically adding into a zeroed fp32 dW;
///   * the five folded pipelines: the compute pass storing its partial slots into the
///     workspace (WS at offset 0), then the fold summing them into dW, written whole;
/// that fp32 dW being, on a 16-bit graph dW, a workspace region (WS, zeroed, for the
/// atomic pipelines; WS_DW after the slots for the folded ones) a last cast step writes
/// the graph's dW from.
inline std::optional<Plan> directPlan(const Problem& problem, const DirectInstance& instance)
{
    if(instance.variant == DirectVariant::NONE || isHelperVariant(instance.variant)
       || problem.strideH != problem.strideW || problem.padH != problem.padW)
    {
        return std::nullopt;
    }
    const auto geometry = deriveGeometry(problem);
    if(!geometry || !directCapabilitiesMatch(instance.compiled, problem, *geometry)
       || problem.dilationH != 1 || problem.dilationW != 1)
    {
        return std::nullopt;
    }
    const auto& g = *geometry;
    const DirectProblem direct{problem.n,
                               problem.hi,
                               problem.wi,
                               problem.groups,
                               g.cpg,
                               g.kpg,
                               problem.y,
                               problem.x,
                               problem.padH,
                               problem.strideH,
                               g.ho,
                               g.wo};
    std::optional<DirectLaunch> launch;
    switch(instance.variant)
    {
    case DirectVariant::WGRAD:
        launch = directWgradLaunch(direct, instance.knobs);
        break;
    case DirectVariant::TILED:
        launch = tiledLaunch(direct, instance.knobs);
        break;
    case DirectVariant::DW:
        launch = dwLaunch(direct, instance.knobs);
        break;
    case DirectVariant::DW_COLS:
        launch = dwColsLaunch(direct, instance.knobs);
        break;
    case DirectVariant::DW_MFMA:
        launch = dwMfmaLaunch(direct, instance.knobs);
        break;
    case DirectVariant::GATHER:
        launch = gatherLaunch(direct, instance.knobs);
        break;
    case DirectVariant::GROUPED_MFMA:
        launch = groupedMfmaLaunch(direct, instance.knobs);
        break;
    default:
        break;
    }
    if(!launch || !gridFits(launch->grid, launch->block))
    {
        return std::nullopt;
    }
    // _cast_step: on a 16-bit graph dW, the Stage 2 fold at CAST_WS_REPLICAS casts the
    // fp32 dW (a workspace region) into it, over dW as one [K, Y * X * cpg] slab.
    const auto dwF32Bytes = g.dwElements * 4;
    const auto wgN = problem.y * problem.x * g.cpg;
    const std::array<int64_t, 3> castGrid{
        ceilDiv(wgN, WS_REDUCE_TILE_N), ceilDiv(problem.k, WS_REDUCE_TILE_M), 1};
    constexpr int64_t CAST_THREADS = WS_REDUCE_TILE_M * WS_REDUCE_TILE_N;
    if(!problem.dwFloat && !gridFits(castGrid, CAST_THREADS))
    {
        return std::nullopt;
    }
    const auto castStep = [&](Buffer from) {
        return Step{PlanKernel::WS_REDUCE,
                    Abi::WS_REDUCE,
                    castGrid,
                    CAST_THREADS,
                    {from, Buffer::NONE, Buffer::DW},
                    {static_cast<int32_t>(problem.k),
                     static_cast<int32_t>(wgN),
                     static_cast<int32_t>(dwF32Bytes),
                     static_cast<int32_t>(g.tensorBytes[2]),
                     1}};
    };
    Plan plan{problem, g, {}, {}, false, 1};
    if(!isFoldedVariant(instance.variant))
    {
        // The pass atomic-adds into a zeroed fp32 dW: the graph's own, or the WS region
        // the cast then writes the 16-bit dW from.
        plan.steps.push_back(
            Step{PlanKernel::SELF,
                 Abi::DIRECT_WGRAD,
                 launch->grid,
                 launch->block,
                 {Buffer::DY, Buffer::X, problem.dwFloat ? Buffer::DW : Buffer::WS},
                 directWgradValues(problem, g)});
        if(problem.dwFloat)
        {
            plan.zeroDw = true;
            return plan;
        }
        plan.zeroWs = true;
        plan.workspaces.push_back({Buffer::WS, 0, dwF32Bytes});
        plan.steps.push_back(castStep(Buffer::WS));
        return plan;
    }
    const auto taps = foldTaps(instance.variant, direct.kh, direct.kw, direct.cpg);
    const std::array<int64_t, 3> foldGrid{ceilDiv(launch->foldChannels * taps, FOLD_COLUMNS), 1, 1};
    if(!gridFits(foldGrid, FOLD_THREADS))
    {
        return std::nullopt;
    }
    plan.steps.push_back(Step{PlanKernel::SELF,
                              Abi::DIRECT_WGRAD,
                              launch->grid,
                              launch->block,
                              {Buffer::DY, Buffer::X, Buffer::WS},
                              directWgradValues(problem, g)});
    plan.steps.push_back(Step{
        PlanKernel::FOLD,
        Abi::FOLD,
        foldGrid,
        FOLD_THREADS,
        {Buffer::WS, Buffer::NONE, problem.dwFloat ? Buffer::DW : Buffer::WS_DW},
        {static_cast<int32_t>(launch->partitions), static_cast<int32_t>(launch->foldChannels)}});
    // The partial slots are addressed through the pass's i32 byte count (directWgradValues
    // hands the fold their extent), whatever dW's width.
    if(launch->workspaceBytes > I32_MAX)
    {
        return std::nullopt;
    }
    plan.workspaces.push_back({Buffer::WS, 0, launch->workspaceBytes});
    if(problem.dwFloat)
    {
        return plan;
    }
    // The fold writes the fp32 dW whole into the WS_DW region after the partial slots.
    const auto offset = ceilDiv(launch->workspaceBytes, WORKSPACE_ALIGN) * WORKSPACE_ALIGN;
    if(offset + dwF32Bytes > I32_MAX)
    {
        return std::nullopt;
    }
    plan.workspaces.push_back({Buffer::WS_DW, offset, dwF32Bytes});
    plan.steps.push_back(castStep(Buffer::WS_DW));
    return plan;
}

/// Why the execute-time buffers cannot run a plan, or std::nullopt: dY, X and dW
/// (@p tensors, with their @p bytes) non-null, 16-byte aligned and nonoverlapping, and the
/// workspace, when the plan has one (@p needsWorkspace), non-null and 16-byte aligned.
inline std::optional<std::string_view> launchBuffersRefusal(const std::array<uintptr_t, 3>& tensors,
                                                            const std::array<int64_t, 3>& bytes,
                                                            uintptr_t workspace,
                                                            bool needsWorkspace)
{
    for(const auto address : tensors)
    {
        if(address == 0 || address % 16 != 0)
        {
            return "gfx942_conv_wgrad requires non-null device pointers aligned to 16 bytes";
        }
    }
    if(!bufferRangesDoNotOverlap(tensors, bytes))
    {
        return "gfx942_conv_wgrad requires nonoverlapping gradient, input, and "
               "filter-gradient storage";
    }
    if(needsWorkspace && (workspace == 0 || workspace % 16 != 0))
    {
        return "gfx942_conv_wgrad requires a workspace aligned to 16 bytes";
    }
    return std::nullopt;
}

/// Why gfx942_conv_wgrad_aot_plan refuses @p instance on every problem, verbatim, or
/// std::nullopt when only the problem can decide: a helper (launched only by its
/// pipeline).
inline std::optional<std::string_view> staticRefusal(const AotInstance& instance)
{
    if(instance.family == KernelFamily::HELPER)
    {
        return HELPER_REFUSAL;
    }
    return std::nullopt;
}

/// gfx942_conv_wgrad_aot_plan: the launch of @p instance on @p problem, or std::nullopt
/// when it does not compute it (a dtype other than the instance's, a helper, or the
/// family's own rules).
inline std::optional<Plan> instancePlan(const Problem& problem, const AotInstance& instance)
{
    if(problem.dtype != instance.dtype || staticRefusal(instance))
    {
        return std::nullopt;
    }
    if(instance.implicit)
    {
        return implicitPlan(problem, *instance.implicit);
    }
    if(instance.direct)
    {
        return directPlan(problem, *instance.direct);
    }
    return std::nullopt;
}

// ---- batch slices ----------------------------------------------------------------------

/// Whether @p instance is a single-stage split-K binary: its packed 16-bit atomic epilogue
/// adds each split's partial sums into the 16-bit dW, rounding once per split.
inline bool usesPacked16BitAtomic(const ImplicitInstance& instance)
{
    return !instance.twoStage && instance.splitK != 1;
}

/// The images per batch slice of a problem whose dY or X passes the i32 kernel ABI as a
/// whole (deriveGeometry refuses it) while one image fits: the slices are balanced, each
/// within the ABI. std::nullopt when the whole problem fits or one image does not.
inline std::optional<int64_t> batchSliceImages(const Problem& p)
{
    if(p.n < 2 || deriveGeometry(p))
    {
        return std::nullopt;
    }
    auto one = p;
    one.n = 1;
    const auto g = deriveGeometry(one);
    if(!g)
    {
        return std::nullopt;
    }
    // One image's dY and X bytes, as deriveGeometry measures them (Geometry::tensorBytes).
    const auto perImage = std::max(g->tensorBytes[0], g->tensorBytes[1]);
    const auto slices = ceilDiv(p.n, I32_MAX / perImage);
    const auto images = ceilDiv(p.n, slices);
    // The slice size must pass deriveGeometry's own limits, as on gfx950.
    // TestGfx942ConvWgradGeometry's EverySliceSizeDerives checks that every problem whose
    // one image fits is sliced.
    auto slice = p;
    slice.n = images;
    if(!deriveGeometry(slice))
    {
        return std::nullopt;
    }
    return images;
}

/// An instance's plan on a batch that passes the i32 kernel ABI (batchSliceImages): its
/// plan on each slice of images, as a problem of its own, with the compute steps run once
/// per slice over windows of dY and X and the helper steps once at the end. Images are
/// independent, so the slices compute what one launch would. Served only where the slices
/// add into one accumulator: a single-launch plan that atomically adds into a zeroed dW,
/// or a plan whose compute steps add into a zeroed workspace that its helper then folds or
/// casts into dW. Every slice must lay out the same workspace and helper steps, and no
/// helper step may bind dY or X (helpers launch once, unwindowed). A two-stage
/// instance resolves each slice's degree on that slice (resolveTwoStageSplitK), so the
/// numerics floor and its cap apply per launch, not to the slices' total (see
/// TWO_STAGE_NUMERICS_MAX_SPLIT_K).
inline std::optional<Plan> batchSplitPlan(const Problem& p, const AotInstance& instance)
{
    const auto images = batchSliceImages(p);
    // A packed 16-bit atomic instance rounds dW once per split, and the slices would add
    // their own roundings: only the instances that round dW once run sliced.
    if(!images || (instance.implicit && usesPacked16BitAtomic(*instance.implicit)))
    {
        return std::nullopt;
    }
    std::optional<Plan> out;
    size_t helpers = 0;
    for(int64_t n0 = 0; n0 < p.n; n0 += *images)
    {
        auto sub = p;
        sub.n = std::min(*images, p.n - n0);
        auto plan = instancePlan(sub, instance);
        if(!plan || plan->steps.empty())
        {
            return std::nullopt;
        }
        size_t compute = 0;
        while(compute < plan->steps.size() && plan->steps[compute].kernel == PlanKernel::SELF)
        {
            ++compute;
        }
        const bool atomicDw = plan->zeroDw && !plan->zeroWs && plan->steps.size() == 1
                              && compute == 1 && plan->workspaces.empty();
        const bool accumulatingWs
            = plan->zeroWs && !plan->zeroDw && compute >= 1 && compute < plan->steps.size();
        if(!atomicDw && !accumulatingWs)
        {
            return std::nullopt;
        }
        // Helper steps launch once, unwindowed: a whole dY or X past the i32 ABI cannot be
        // bound, so no helper may bind them.
        for(size_t i = compute; i < plan->steps.size(); ++i)
        {
            const auto& buffers = plan->steps[i].buffers;
            if(std::find(buffers.begin(), buffers.end(), Buffer::DY) != buffers.end()
               || std::find(buffers.begin(), buffers.end(), Buffer::X) != buffers.end())
            {
                return std::nullopt;
            }
        }
        const auto& g = plan->geometry;
        const auto dyImage = g.tensorBytes[0] / sub.n;
        const auto xImage = g.tensorBytes[1] / sub.n;
        for(size_t i = 0; i < compute; ++i)
        {
            auto& step = plan->steps[i];
            if(step.buffers[0] != Buffer::DY || step.buffers[1] != Buffer::X)
            {
                return std::nullopt;
            }
            step.window = std::array<int64_t, 4>{
                n0 * dyImage, sub.n * dyImage, n0 * xImage, sub.n * xImage};
        }
        if(!out)
        {
            out = Plan{p, g, {}, plan->workspaces, plan->zeroDw, plan->splitK, plan->zeroWs};
            out->steps = plan->steps;
            helpers = plan->steps.size() - compute;
            continue;
        }
        // The same workspace and helper steps as the first slice's.
        if(plan->steps.size() - compute != helpers
           || plan->workspaces.size() != out->workspaces.size())
        {
            return std::nullopt;
        }
        for(size_t i = 0; i < plan->workspaces.size(); ++i)
        {
            const auto& a = plan->workspaces[i];
            const auto& b = out->workspaces[i];
            if(a.name != b.name || a.offset != b.offset || a.bytes != b.bytes)
            {
                return std::nullopt;
            }
        }
        const auto tail = out->steps.end() - static_cast<std::ptrdiff_t>(helpers);
        for(size_t i = 0; i < helpers; ++i)
        {
            const auto& a = plan->steps[compute + i];
            const auto& b = *(tail + static_cast<std::ptrdiff_t>(i));
            if(a.kernel != b.kernel || a.abi != b.abi || a.grid != b.grid || a.block != b.block
               || a.buffers != b.buffers || a.values != b.values)
            {
                return std::nullopt;
            }
        }
        const auto computeEnd = plan->steps.begin() + static_cast<std::ptrdiff_t>(compute);
        out->steps.insert(tail, plan->steps.begin(), computeEnd);
    }
    return out;
}

// ---- the deterministic fallback order --------------------------------------------------

/// Deterministic order among the instances serving one problem, used only when nothing is
/// benchmarked, recorded or trained; higher is better. The adapter has no ranking of its
/// own, so this follows the dgrad pack's: the direct pipelines rank above implicit GEMM,
/// the shape-specialized partial-slot pipelines (depthwise, small-C, gather, grouped MFMA:
/// each serves only the narrow regime it was built to win) in [3, 3.5], the generic
/// atomic ones (direct_wgrad, _tiled) in [2, 2.5); implicit GEMM in [0, 1.01) by the
/// fraction of the launched tile area that is real dW times how well the grid (split-K
/// slices included) fills gfx942's NUM_CUS compute units, with wider vectors breaking ties.
inline double planScore(const AotInstance& instance, const Plan& plan)
{
    constexpr auto CU_COUNT = static_cast<double>(NUM_CUS);
    const auto& compute = plan.steps.front();
    const auto blocks = static_cast<double>(compute.grid[0]) * static_cast<double>(compute.grid[1])
                        * static_cast<double>(compute.grid[2]);
    const auto fill = blocks >= CU_COUNT ? 1.0 : blocks / CU_COUNT;
    if(instance.direct)
    {
        return (isFoldedVariant(instance.direct->variant) ? 3.0 : 2.0) + 0.49 * fill;
    }
    const auto& gemm = *instance.implicit;
    const auto& g = plan.geometry;
    const auto useful = static_cast<double>(g.kpg)
                        * static_cast<double>(plan.launched.y * plan.launched.x * g.cpg);
    const auto launched = static_cast<double>(compute.grid[0] * gemm.tileN)
                          * static_cast<double>(compute.grid[1] * gemm.tileM);
    const auto widths = static_cast<double>(gemm.vectorA + gemm.vectorB + gemm.vectorC) / 24.0;
    return (launched > 0.0 ? useful / launched : 0.0) * fill + 1e-3 * widths;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad
