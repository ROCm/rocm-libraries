// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "solution_selection.hpp"
#include "analytical_utils.hpp"
#include "kernel_type.hpp"
#include "mx_f6_incorrect_tile.hpp"
#include "utility.hpp"

#include "origami/origami.hpp"

#include <array>
#include <bit>
#include <map>

#include <sstream>

const int MAX_BITS_WORKGROUPTILE_M     = 8;
const int MAX_BITS_WORKGROUPTILE_N     = 8;
const int MAX_BITS_WORKGROUPTILE_K     = 7;
const int REQUIRED_MULTIPLE_M_N        = 16;
const int REQUIRED_MULTIPLE_K          = 32;
const int USE_WORKGROUP_MAPPING_K_SIZE = 4096;

/**
 **************************************************************************************************
 * This section defines the lists of macro-tile/matrix-instruction combinations so that they are
 * compile-time known.
 */

constexpr size_t possibleTileSizesCount = 35;

constexpr std::array<WorkGroupTileSize, possibleTileSizesCount> possibleTileSizes
    = {{{256, 256, 256}, {256, 256, 128}, {256, 192, 128}, {256, 128, 128}, {256, 64, 128},
        {256, 32, 128},  {256, 16, 128},  {192, 256, 128}, {192, 128, 128}, {192, 64, 128},
        {192, 32, 128},  {128, 256, 128}, {128, 192, 128}, {128, 128, 128}, {128, 64, 128},
        {128, 32, 128},  {64, 256, 128},  {64, 192, 128},  {64, 128, 128},  {64, 64, 128},
        {64, 32, 128},   {32, 256, 128},  {32, 192, 128},  {32, 128, 128},  {32, 64, 128},
        {32, 32, 128},   {32, 32, 64},    {16, 256, 128},  {64, 16, 128},   {16, 64, 128},
        {32, 16, 128},   {16, 32, 128},   {16, 16, 128},   {16, 16, 256},   {16, 64, 256}}};

constexpr size_t possibleSwizzleTileSizesCount = 37;

constexpr std::array<WorkGroupTileSize, possibleSwizzleTileSizesCount> possibleSwizzleTileSizes
    = {{{32,32,128}, {64, 32, 128}, {64, 64, 128}, {128, 32, 128},
        {32, 128, 128},  {32, 256, 128},  {32, 384, 128},  {32, 512, 128},  {32, 640, 128},
        {32, 768, 128},  {32, 896, 128},  {32, 1024, 128}, {64, 128, 128},  {64, 256, 128},
        {64, 384, 128},  {64, 512, 128},  {64, 640, 128},  {64, 768, 128},  {64, 896, 128},
        {64, 1024, 128}, {96, 128, 128},  {96, 256, 128},  {96, 384, 128},  {96, 512, 128},
        {96, 640, 128},  {128, 128, 128}, {128, 256, 128}, {128, 384, 128},
        {160, 128, 128}, {160, 256, 128}, {160, 384, 128}, {192, 128, 128}, {192, 256, 128},
        {224, 128, 128}, {224, 256, 128}, {256, 128, 128}, {256, 256, 128}}};

// Helper to generate tile list from a compile-time known tile array
// For each tile, generates 3 variants with different nontemporal settings:
// 1. Both A and B non-temporal disabled (cache_hints_a=0, cache_hints_b=0)
// 2. Only A non-temporal enabled (cache_hints_a=4, cache_hints_b=0)
// 3. Only B non-temporal enabled (cache_hints_a=0, cache_hints_b=4)
// Never generates configs where both are enabled simultaneously.
template <hipDataType typeA,
          hipDataType typeB,
          size_t              TileCount,
          const std::array<WorkGroupTileSize, TileCount>& TileArray>
std::vector<origami::config_t> generateTileListImpl(bool hasPreSwizzle, bool hasPreTile)
{
    // 3 variants per tile: (ntA=0,ntB=0), (ntA=1,ntB=0), (ntA=0,ntB=1)
    constexpr size_t numNonTemporalVariants = 3;
    std::vector<origami::config_t> tileList;
    tileList.reserve(TileCount * numNonTemporalVariants);

    for(size_t i = 0; i < TileCount; ++i)
    {
        const auto& wgt = TileArray[i];
        auto        MI  = pickMI(typeA, typeB, wgt);

        int wgtk = wgt.k;
        if constexpr(typeA == HIP_R_16F || typeA == HIP_R_16BF
                     || typeA == HIP_R_32F)
        {
            wgtk = 32;
        }

        if(hasPreSwizzle && hasPreTile)
        {
            wgtk = 256;
        }

        int unroll = preferredUnrolling(typeA, typeB, wgt, hasPreSwizzle, hasPreTile);

        // Generate 3 variants with different nontemporal settings
        // Variant 1: Both disabled
        origami::config_t config_both_off = {
            .mt = {static_cast<size_t>(wgt.m),
                   static_cast<size_t>(wgt.n),
                   static_cast<size_t>(wgtk * unroll)},
            .mi = {static_cast<size_t>(MI.m), static_cast<size_t>(MI.n), static_cast<size_t>(MI.k)},
            .occupancy     = 1,
            .cache_hints_a = 0,
            .cache_hints_b = 0,
            // Every tile is emitted with both NT variants, so availability is
            // known here. rank_configs reads the flags and does not rescan.
            .non_temporal_a_available = true,
            .non_temporal_b_available = true,
        };
        tileList.push_back(config_both_off);

        // Variant 2: Only A non-temporal enabled
        origami::config_t config_a_on = {
            .mt = {static_cast<size_t>(wgt.m),
                   static_cast<size_t>(wgt.n),
                   static_cast<size_t>(wgtk * unroll)},
            .mi = {static_cast<size_t>(MI.m), static_cast<size_t>(MI.n), static_cast<size_t>(MI.k)},
            .occupancy                = 1,
            .cache_hints_a            = 4,
            .cache_hints_b            = 0,
            .non_temporal_a_available = true,
            .non_temporal_b_available = true,
        };
        tileList.push_back(config_a_on);

        // Variant 3: Only B non-temporal enabled
        origami::config_t config_b_on = {
            .mt = {static_cast<size_t>(wgt.m),
                   static_cast<size_t>(wgt.n),
                   static_cast<size_t>(wgtk * unroll)},
            .mi = {static_cast<size_t>(MI.m), static_cast<size_t>(MI.n), static_cast<size_t>(MI.k)},
            .occupancy                = 1,
            .cache_hints_a            = 0,
            .cache_hints_b            = 4,
            .non_temporal_a_available = true,
            .non_temporal_b_available = true,
        };
        tileList.push_back(config_b_on);
    }

    return tileList;
}

// Standard tile list generator using possibleTileSizes
template <hipDataType typeA, hipDataType typeB>
std::vector<origami::config_t> generateTileList(bool hasPreSwizzle, bool hasPreTile)
{
    return generateTileListImpl<typeA, typeB, possibleTileSizesCount, possibleTileSizes>(
        hasPreSwizzle, hasPreTile);
}

// Swizzle tile list generator using possibleSwizzleTileSizes (FP4 only)
template <hipDataType typeA, hipDataType typeB>
std::vector<origami::config_t> generateSwizzleTileList(bool hasPreSwizzle, bool hasPreTile)
{
    return generateTileListImpl<typeA, typeB, possibleSwizzleTileSizesCount, possibleSwizzleTileSizes>(
        hasPreSwizzle, hasPreTile);
}

using TileListGeneratorFn = std::vector<origami::config_t> (*)(bool, bool);

template <hipDataType A, hipDataType B>
std::vector<origami::config_t> generateTileListWrapper(bool hasPreSwizzle, bool hasPreTile)
{
    return generateTileList<A, B>(hasPreSwizzle, hasPreTile);
}

#define INSTANTIATE_TILE_LIST(A, B) {{A, B}, &generateTileListWrapper<A, B>}

// The eight element formats a ranked kernel's A and B operands can have.
// getTileListForKernelType throws "Unsupported DataType combination" when a
// normalised operand is not one of these.
#define INSTANTIATE_TILE_LIST_FOR(A)                                                      \
    INSTANTIATE_TILE_LIST(A, HIP_R_16F), INSTANTIATE_TILE_LIST(A, HIP_R_32F),             \
        INSTANTIATE_TILE_LIST(A, HIP_R_16BF), INSTANTIATE_TILE_LIST(A, HIP_R_8F_E4M3),    \
        INSTANTIATE_TILE_LIST(A, HIP_R_8F_E5M2), INSTANTIATE_TILE_LIST(A, HIP_R_4F_E2M1), \
        INSTANTIATE_TILE_LIST(A, HIP_R_6F_E3M2), INSTANTIATE_TILE_LIST(A, HIP_R_6F_E2M3)

const std::map<std::pair<hipDataType, hipDataType>, TileListGeneratorFn> tileListGenerators
    = {INSTANTIATE_TILE_LIST_FOR(HIP_R_16F),
       INSTANTIATE_TILE_LIST_FOR(HIP_R_32F),
       INSTANTIATE_TILE_LIST_FOR(HIP_R_16BF),
       INSTANTIATE_TILE_LIST_FOR(HIP_R_8F_E4M3),
       INSTANTIATE_TILE_LIST_FOR(HIP_R_8F_E5M2),
       INSTANTIATE_TILE_LIST_FOR(HIP_R_4F_E2M1),
       INSTANTIATE_TILE_LIST_FOR(HIP_R_6F_E3M2),
       INSTANTIATE_TILE_LIST_FOR(HIP_R_6F_E2M3)};

// Pre-instantiated swizzle tile generator for FP4 x FP4 (compile-time optimized)
static const TileListGeneratorFn fp4SwizzleTileGenerator
    = &generateSwizzleTileList<HIP_R_4F_E2M1, HIP_R_4F_E2M1>;

std::vector<origami::config_t> getTileListForKernelType(const KernelType& kernelType)
{
    // Compute hasPreSwizzle and hasPreTile from ScaleType
    bool hasPreSwizzle = (kernelType.scaleTypeA.preSwizzleTile.size() == 3
                          && kernelType.scaleTypeB.preSwizzleTile.size() == 3);
    bool hasPreTile    = (kernelType.scaleTypeA.preTile.size() == 2
                       && kernelType.scaleTypeB.preTile.size() == 2);

    // Use swizzle tile sizes only for FP4 x FP4 with swizzleA enabled
    if(kernelType.swizzleA && kernelType.typeA == HIP_R_4F_E2M1
       && kernelType.typeB == HIP_R_4F_E2M1)
    {
        return fp4SwizzleTileGenerator(hasPreSwizzle, hasPreTile);
    }

    // Standard path: look up generator in map
    auto key = std::make_pair(kernelType.typeA, kernelType.typeB);
    auto it  = tileListGenerators.find(key);
    if(it != tileListGenerators.end())
    {
        return it->second(hasPreSwizzle, hasPreTile);
    }
    throw std::runtime_error("Unsupported DataType combination");
}

/**
 *
 **************************************************************************************************
 */

size_t maxNumberSolutions()
{
    return possibleTileSizes.size();
}

// The element format a kernel operand of this type is ranked as.
//
// Two decisions happen here, before the tile map is consulted:
//
//  - Fold the spellings that name one kernel operand class onto one of them.
//    HIP distinguishes 8-bit E4M3 in its finite-and-NaN-only encoding
//    (HIP_R_8F_E4M3_FNUZ) from the OCP encoding (HIP_R_8F_E4M3), and likewise
//    for E5M2, but a ranked kernel is the same kernel either way. The tile map
//    is keyed on the folded format, so the fold has to happen before the lookup.
//  - Answer HIPBLASLT_DATATYPE_INVALID for a format no ranked kernel handles.
//    getTileListForKernelType throws when it is asked for that value.
hipDataType normalizeOperandType(hipDataType type)
{
    switch(type)
    {
    case HIP_R_16F:
        return HIP_R_16F;
    case HIP_R_32F:
        return HIP_R_32F;
    case HIP_R_16BF:
        return HIP_R_16BF;
    case HIP_R_8F_E4M3_FNUZ:
    case HIP_R_8F_E4M3:
        return HIP_R_8F_E4M3;
    case HIP_R_8F_E5M2_FNUZ:
    case HIP_R_8F_E5M2:
        return HIP_R_8F_E5M2;
    case HIP_R_6F_E2M3:
        return HIP_R_6F_E2M3;
    case HIP_R_6F_E3M2:
        return HIP_R_6F_E3M2;
    case HIP_R_4F_E2M1:
        return HIP_R_4F_E2M1;
    default:
        return HIPBLASLT_DATATYPE_INVALID;
    }
}

// The element format a kernel accumulates in, for a requested compute type.
// HIPBLASLT_DATATYPE_INVALID for a compute type no ranked kernel offers; the
// caller refuses the problem rather than accumulating in something else.
hipDataType accumulationType(rocblaslt_compute_type type)
{
    switch(type)
    {
    case rocblaslt_compute_f16:
        return HIP_R_16F;
    case rocblaslt_compute_f32:
    case rocblaslt_compute_f32_fast_xf32:
    case rocblaslt_compute_f32_fast_f16:
    case rocblaslt_compute_f32_fast_bf16:
    case rocblaslt_compute_f32_fast_f8_fnuz:
    case rocblaslt_compute_f32_fast_bf8_fnuz:
    case rocblaslt_compute_f32_fast_f8bf8_fnuz:
    case rocblaslt_compute_f32_fast_bf8f8_fnuz:
    case rocblaslt_compute_f32_fast_f8:
    case rocblaslt_compute_f32_fast_bf8:
    case rocblaslt_compute_f32_fast_f8bf8:
    case rocblaslt_compute_f32_fast_bf8f8:
        return HIP_R_32F;
    case rocblaslt_compute_f64:
        return HIP_R_64F;
    case rocblaslt_compute_i32:
        return HIP_R_32I;
    default:
        return HIPBLASLT_DATATYPE_INVALID;
    }
}

namespace
{
hipDataType scaleDataType(RocblasltContractionProblem::ScalingFormat)
{
    return HIP_R_8F_UE8M0;
}
} // namespace

KernelType genKernelType(const RocblasltContractionProblem& prob)
{
    KernelType kernelType;

    kernelType.typeA    = normalizeOperandType(prob.a_type);
    kernelType.typeB    = normalizeOperandType(prob.b_type);
    kernelType.typeC    = normalizeOperandType(prob.c_type);
    kernelType.typeD    = normalizeOperandType(prob.d_type);
    kernelType.typeAcc  = accumulationType(prob.compute_type);
    kernelType.transA   = prob.trans_a == HIPBLAS_OP_T;
    kernelType.transB   = prob.trans_b == HIPBLAS_OP_T;
    kernelType.swizzleA = prob.swizzleA;
    kernelType.swizzleB = prob.swizzleB;

    if(isBlockScaling(prob.scaleAType))
    {
        kernelType.scaleTypeA.format         = prob.scaleAType;
        kernelType.scaleTypeA.blockRowSize   = blockSize(prob.scaleAType);
        kernelType.scaleTypeA.blockColSize   = 1;
        kernelType.scaleTypeA.type           = scaleDataType(prob.scaleAType);
        kernelType.scaleTypeA.preSwizzleTile = preSwizzleSizeForScale(prob.scaleAType);
        kernelType.scaleTypeA.preTile        = preTileSizeForScaleA(prob.scaleAType);
    }

    if(isBlockScaling(prob.scaleBType))
    {
        kernelType.scaleTypeB.format         = prob.scaleBType;
        kernelType.scaleTypeB.blockRowSize   = 1;
        kernelType.scaleTypeB.blockColSize   = blockSize(prob.scaleBType);
        kernelType.scaleTypeB.type           = scaleDataType(prob.scaleBType);
        kernelType.scaleTypeB.preSwizzleTile = preSwizzleSizeForScale(prob.scaleBType);
        kernelType.scaleTypeB.preTile        = preTileSizeForScaleB(prob.scaleBType);
    }

    return kernelType;
}

std::vector<SolutionIndexParameters> chooseSolutionIndexParameters(
    const KernelType& kernelType, const RocblasltContractionProblem& prob, int requestedAlgoCount)
{
    std::vector<SolutionIndexParameters> params;
    std::vector<SolutionIndexParameters> deferredParams;
    std::vector<SolutionIndexParameters> lastParams;

    std::vector<origami::config_t> origami_config_list = getTileListForKernelType(kernelType);

    // Scalar widths, matching DataTypeInfo::Get().elementBits for the types this
    // ranker sees. Inlined so this file does not link the rocRoller library.
    auto elementBits = [](hipDataType type) -> size_t {
        switch(type)
        {
        case HIP_R_4F_E2M1:
            return 4;
        case HIP_R_6F_E2M3:
        case HIP_R_6F_E3M2:
            return 6;
        case HIP_R_8F_E4M3:
        case HIP_R_8F_E5M2:
            return 8;
        case HIP_R_16F:
        case HIP_R_16BF:
            return 16;
        case HIP_R_32F:
            return 32;
        case HIP_R_64F:
            return 64;
        default:
            return 0;
        }
    };
    size_t elementSizeA_bits = elementBits(kernelType.typeA);
    size_t elementSizeB_bits = elementBits(kernelType.typeB);

    const origami::hardware_t analytical_hardware = origami::hardware_t::get_hardware_for_device(0);

    origami::problem_t origami_problem = {
        .size        = {prob.m, prob.n, prob.k},
        .batch       = prob.batch_count,
        // 0 = use all CUs;
        .num_cus     = static_cast<size_t>(prob.sm_count_target),
        .a_transpose = (prob.trans_a == hipblasOperation_t::HIPBLAS_OP_T) ? origami::transpose_t::T
                                                                          : origami::transpose_t::N,
        .b_transpose = (prob.trans_b == hipblasOperation_t::HIPBLAS_OP_T) ? origami::transpose_t::T
                                                                          : origami::transpose_t::N,
        .a_dtype     = hipDataType_to_analytical_type(kernelType.typeA),
        .b_dtype     = hipDataType_to_analytical_type(kernelType.typeB),
        .mi_dtype    = hipDataType_to_analytical_type(
            elementSizeA_bits < elementSizeB_bits ? kernelType.typeB : kernelType.typeA),
        .a_mx_block_size = kernelType.scaleTypeA.blockRowSize * kernelType.scaleTypeA.blockColSize,
        .b_mx_block_size = kernelType.scaleTypeB.blockRowSize * kernelType.scaleTypeB.blockColSize,
    };

    int defaultWGM = std::ceil(std::sqrt(analytical_hardware.N_CU / analytical_hardware.NUM_XCD));
    for(auto& config : origami_config_list)
    {
        config.workgroup_mapping = defaultWGM;
    }

    auto prediction_result
        = origami::rank_configs(origami_problem, analytical_hardware, origami_config_list);


    for(auto const& result : prediction_result)
    {
        auto              mt_m = static_cast<int>(result.config.mt.m);
        auto              mt_n = static_cast<int>(result.config.mt.n);
        auto              mt_k = static_cast<int>(result.config.mt.k);
        WorkGroupTileSize wgt{mt_m, mt_n, mt_k};
        auto hasPreSwizzle = (kernelType.scaleTypeA.preSwizzleTile.size() == 3
                              && kernelType.scaleTypeB.preSwizzleTile.size() == 3);
        auto hasPreTile = (kernelType.scaleTypeA.preTile.size() == 2
                           && kernelType.scaleTypeB.preTile.size() == 2);
        int unrollAmount = preferredUnrolling(kernelType.typeA, kernelType.typeB, wgt, hasPreSwizzle, hasPreTile);
        wgt.k /= unrollAmount;

        // FP8 kernels run out of registers with larger tile sizes
        if((kernelType.typeA == HIP_R_8F_E4M3
            || kernelType.typeA == HIP_R_8F_E5M2
            || kernelType.typeB == HIP_R_8F_E4M3
            || kernelType.typeB == HIP_R_8F_E5M2)
            && (wgt.m == 192 || wgt.n == 192))
            continue;

        // 6bit datatypes only work with power of 2 tile sizes
        if((kernelType.typeA == HIP_R_6F_E2M3
            || kernelType.typeA == HIP_R_6F_E3M2
            || kernelType.typeB == HIP_R_6F_E2M3
            || kernelType.typeB == HIP_R_6F_E3M2)
            && (!std::has_single_bit(static_cast<unsigned int>(wgt.m))
                || !std::has_single_bit(static_cast<unsigned int>(wgt.n))))
            continue;

        // These tiles return a wrong D on gfx950, some of them a different
        // wrong D every run. Drop the tile so neither the generator nor the
        // checked-in walk can hand it out. Other tiles of the same types stay.
        if(rocRollerMxF6TileIsWrong(kernelType.typeA,
                                    kernelType.typeB,
                                    kernelType.transA,
                                    kernelType.transB,
                                    wgt.m,
                                    wgt.n,
                                    wgt.k))
            continue;

        // check if this size is valid for pre-swizzled data
        if (hasPreSwizzle)
        {
            if (kernelType.typeA != HIP_R_4F_E2M1 ||
                kernelType.typeB != HIP_R_4F_E2M1)
                continue;
            if (wgt.m % 32 != 0 || wgt.n % 32 != 0)
                continue;
        }

        // wgt.k has to be at least 256 when scale data is pre-swizzled
        if(kernelType.scaleTypeA.preSwizzleTile.size() == 3
            && kernelType.scaleTypeB.preSwizzleTile.size() == 3 && wgt.k < 256)
            continue;

        // {256, 256, 256} tile size is only supported for FP4 data types with preSwizzled and preTiled scale data
        bool isFP4 = (kernelType.typeA == HIP_R_4F_E2M1
                        && kernelType.typeB == HIP_R_4F_E2M1);

        bool is256Tile = (wgt.m == 256 && wgt.n == 256 && wgt.k == 256);

        // Only allow 256x256x256 for FP4 with preSwizzled and preTiled scale data
        if(is256Tile && !(isFP4))
            continue;

        bool useTailLoops = true;

        

        bool useWorkgroupMapping = true;
        if(prob.k < USE_WORKGROUP_MAPPING_K_SIZE)
        {
            useWorkgroupMapping = false;
        }

        // Enable StreamK when:
        // 1. Number of output tiles < number of CUs
        // 2. There are enough K iterations per tile (itersPerTile >= 16) to
        //    amortize StreamK overhead. Threshold is derived from origami's
        //    MinItersPerCU (8) applied to the smallest useful split factor (2).
        // 3. Data type is not f6 (unsupported) or large f8 (register pressure).
        // 4. Not the 256x256x256 FP4 pre-swizzled tile.
        bool useStreamK = false;
        size_t numTilesM    = prob.m / wgt.m;
        size_t numTilesN    = prob.n / wgt.n;
        size_t numTiles     = numTilesM * numTilesN * prob.batch_count;
        size_t itersPerTile = prob.k / wgt.k;
        auto   isF6         = (kernelType.typeA == HIP_R_6F_E2M3
                        || kernelType.typeA == HIP_R_6F_E3M2
                        || kernelType.typeB == HIP_R_6F_E2M3
                        || kernelType.typeB == HIP_R_6F_E3M2);
        auto isLargeF8 = ((kernelType.typeA == HIP_R_8F_E4M3
            || kernelType.typeA == HIP_R_8F_E5M2
            || kernelType.typeB == HIP_R_8F_E4M3
            || kernelType.typeB == HIP_R_8F_E5M2)
            && wgt.m + wgt.n > 256);
        int cu_multiplier = 1;
        if(kernelType.swizzleA)
            cu_multiplier = 4;
        // Honor the caller's CU budget (sm_count_target); <= 0 = use all CUs.
        size_t usableCUs = origami::resolve_num_cus(prob.sm_count_target, analytical_hardware.N_CU);
        if(numTiles * cu_multiplier < usableCUs && itersPerTile >= 16
            && !isF6 && !isLargeF8)
        {
            useStreamK = true;
        }

        // rocRoller's StreamK implementation is not USO compliant, so the tile runs
        // data-parallel instead: one workgroup sums all of K.
        if(prob.uniform_summation_order != 0)
            useStreamK = false;

        // Heuristics:
        // 64x256 performs poorly for StreamK
        if(useStreamK && wgt.m == 64 && wgt.n == 256)
            continue;

        // origami does not model the LDS transpose loads of the operands that are not
        // K-contiguous (A when transA = N, B when transB = T). Measured on gfx950, these tiles
        // rank first but run slower than candidates ranked after them, so they are tried last:
        // - 6-bit data cannot use StreamK, so tiles that leave more than half of the CUs idle;
        // - large 6- and 8-bit TT tiles that are wider than tall;
        // - large 8-bit NT tiles, and large 8-bit NN tiles that are taller than wide or that are
        //   not square and fit in a single wave (128x256 loses to 128x128 at M=1024).
        bool transposeLoadA = !kernelType.transA;
        bool transposeLoadB = kernelType.transB;
        bool sixBit         = elementSizeA_bits == 6 && elementSizeB_bits == 6;
        bool eightBit       = elementSizeA_bits == 8 && elementSizeB_bits == 8;
        bool deferTile      = false;
        if(transposeLoadA || transposeLoadB)
        {
            bool largeTile  = wgt.m + wgt.n > 256;
            bool singleWave = numTiles <= usableCUs;
            if(sixBit && numTiles * 2 < usableCUs)
                deferTile = true;
            else if((sixBit || eightBit) && largeTile)
            {
                if(transposeLoadA && transposeLoadB)
                    deferTile = eightBit;
                else if(transposeLoadA)
                    deferTile = eightBit && (wgt.m > wgt.n || (wgt.m != wgt.n && singleWave));
                else
                    deferTile = wgt.n > wgt.m;
            }
        }

        // Extract nontemporal hints from the config
        bool useNonTemporalA = (result.config.cache_hints_a != 0);
        bool useNonTemporalB = (result.config.cache_hints_b != 0);

        // Prefer assembly kernels for swizzleA
        if(kernelType.swizzleA && !useStreamK && ((wgt.m == 32 && wgt.n == 32) ||
                                                    (wgt.m == 64 && wgt.n == 32) ||
                                                    (wgt.m == 64 && wgt.n == 64) ||
                                                    (wgt.m == 128 && wgt.n == 32)))
            lastParams.push_back({wgt, useWorkgroupMapping, useStreamK, useTailLoops, useNonTemporalA, useNonTemporalB});
        else if(deferTile)
            deferredParams.push_back({wgt, useWorkgroupMapping, useStreamK, useTailLoops, useNonTemporalA, useNonTemporalB});
        else
            params.push_back({wgt, useWorkgroupMapping, useStreamK, useTailLoops, useNonTemporalA, useNonTemporalB});
    }

    params.insert(params.end(), deferredParams.begin(), deferredParams.end());
    // Append lastParams to params so that assembly kernel tile sizes are included as fallback options
    params.insert(params.end(), lastParams.begin(), lastParams.end());

    return params;
}

/**
 * Convert a solution index back into SolutionIndexParameters
 */
int parametersToIndex(const SolutionIndexParameters& params)
{
    int          result = params.workgroupTile.k / REQUIRED_MULTIPLE_K;
    unsigned int pos    = MAX_BITS_WORKGROUPTILE_K;
    result |= ((params.workgroupTile.n / REQUIRED_MULTIPLE_M_N) << pos);
    pos += MAX_BITS_WORKGROUPTILE_N;
    result |= ((params.workgroupTile.m / REQUIRED_MULTIPLE_M_N) << pos);
    pos += MAX_BITS_WORKGROUPTILE_M;
    result |= ((params.workgroupMapping ? 1 : 0) << pos);
    pos += 1;
    result |= ((params.streamK ? 1 : 0) << pos);
    pos += 1;
    result |= ((params.tailLoops ? 1 : 0) << pos);
    pos += 1;
    result |= ((params.nonTemporalA ? 1 : 0) << pos);
    pos += 1;
    result |= ((params.nonTemporalB ? 1 : 0) << pos);

    // Set top bit indicating it is a rocRoller index
    result |= (1 << 31);
    return result;
}

inline unsigned int mask(unsigned int numBits)
{
    return (1 << numBits) - 1;
}

/**
 * Convert a solution index back into SolutionIndexParameters
 */
SolutionIndexParameters indexToParameters(int index)
{
    SolutionIndexParameters result;
    unsigned int            pos = 0;

    result.workgroupTile.k
        = ((index >> pos) & mask(MAX_BITS_WORKGROUPTILE_K)) * REQUIRED_MULTIPLE_K;
    pos += MAX_BITS_WORKGROUPTILE_K;
    result.workgroupTile.n
        = ((index >> pos) & mask(MAX_BITS_WORKGROUPTILE_N)) * REQUIRED_MULTIPLE_M_N;
    pos += MAX_BITS_WORKGROUPTILE_N;
    result.workgroupTile.m
        = ((index >> pos) & mask(MAX_BITS_WORKGROUPTILE_M)) * REQUIRED_MULTIPLE_M_N;
    pos += MAX_BITS_WORKGROUPTILE_M;
    result.workgroupMapping = (index >> pos) & 1;
    pos += 1;
    result.streamK = (index >> pos) & 1;
    pos += 1;
    result.tailLoops = (index >> pos) & 1;
    pos += 1;
    result.nonTemporalA = (index >> pos) & 1;
    pos += 1;
    result.nonTemporalB = (index >> pos) & 1;

    return result;
}

/**
 * Whether an index could have come from parametersToIndex: the top bit is set and no bit
 * between the last field and the top bit is. Tensile indices are non-negative, so they fail.
 */
bool isRocRollerSolutionIndex(int index)
{
    // workgroupMapping, streamK, tailLoops, nonTemporalA, nonTemporalB
    constexpr unsigned int flagBits = 5;
    constexpr unsigned int fieldBits
        = MAX_BITS_WORKGROUPTILE_K + MAX_BITS_WORKGROUPTILE_N + MAX_BITS_WORKGROUPTILE_M + flagBits;
    constexpr unsigned int marker   = 1u << 31;
    constexpr unsigned int reserved = ~((1u << fieldBits) - 1) & ~marker;

    auto bits = static_cast<unsigned int>(index);
    return (bits & marker) != 0 && (bits & reserved) == 0;
}

std::string shortRocRollerKernelNameFromSolutionIndex(const SolutionIndexParameters& p)
{
    std::ostringstream o;
    o << "rr_" << p.workgroupTile.m << "x" << p.workgroupTile.n << "x" << p.workgroupTile.k;
    if(p.workgroupMapping)
        o << "_wgm";
    if(p.streamK)
        o << "_sk";
    if(p.nonTemporalA)
        o << "_ntA";
    if(p.nonTemporalB)
        o << "_ntB";
    return o.str();
}
