// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <Tensile/StreamK.hpp>
#include <Tensile/ContractionSolution.hpp>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/MagicDivision.hpp>
#include <Tensile/Utils.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <Tensile/RocRollerStreamKGrid.hpp>
#include <Tensile/RocRollerStreamKKernargs.hpp>
#include <Tensile/UtilsOrigami.hpp>

#include <origami/streamk.hpp>

#include <algorithm>
#include <iostream>
#include <vector>
#include <mutex>
#include <string>
#include <tuple>

namespace TensileLite
{
    StreamK::Static::Split StreamK::Static::computeParallelReductionSplit(size_t tiles,
                                                                          size_t itersPerTile,
                                                                          size_t grid,
                                                                          size_t kGranularity)
    {
        assert(tiles > 0);
        Split split;
        kGranularity = std::max(kGranularity, size_t{1});
        const size_t paddedIters
            = StreamK::paddedItersPerTile(std::max(itersPerTile, size_t{1}), kGranularity);
        const size_t skSplit = grid / tiles;
        split.args.skTiles   = static_cast<uint32_t>(skSplit);
        split.args.itersPerWG = static_cast<uint32_t>(
            kGranularity * (paddedIters / kGranularity / std::max(skSplit, size_t{1})));
        return split;
    }

    StreamK::Static::Split StreamK::Static::computeSplit(size_t tiles,
                                                         size_t itersPerTile,
                                                         size_t skGrid,
                                                         int    skFullTiles,
                                                         bool   forceDPOnly,
                                                         size_t kGranularity)
    {
        Split split;

        if(skGrid == 0)
            return split;

        // Two-tile algorithm: each workgroup runs an even number of Stream-K
        // iterations followed by an even number of data-parallel tiles. When
        // the grid divides the tile count no Stream-K tiles are needed at all
        // and every tile is data-parallel. Force-DP-only is a persistent
        // DP-only use of StreamK=3: skTiles of zero keeps every output tile in
        // the DP region.
        const bool bigEnough = tiles > skGrid;
        uint32_t   skTiles   = forceDPOnly ? 0u : static_cast<uint32_t>(skGrid);
        if(!forceDPOnly && tiles % skGrid != 0)
        {
            skTiles = bigEnough ? static_cast<uint32_t>(skGrid * skFullTiles + tiles % skGrid)
                                : static_cast<uint32_t>(tiles);
            // Cap Stream-K tiles at total number of tiles in case of large multiplier
            skTiles = std::min(skTiles, static_cast<uint32_t>(tiles));
        }

        split.args.skTiles = skTiles;
        // Rounded down to a whole number of K units. A kernel whose K unit spans
        // several iterations cannot start a workgroup partway through one, and
        // the device hands the leftover out a whole unit at a time, so both the
        // stride and the remainder have to be multiples of the unit. The flat
        // space counts padded tiles (StreamK::paddedItersPerTile), which is what puts
        // the tile starts the cuts fall between on unit boundaries as well.
        kGranularity             = std::max(kGranularity, size_t{1});
        const size_t paddedIters = StreamK::paddedItersPerTile(itersPerTile, kGranularity);
        const size_t skIters     = static_cast<size_t>(skTiles) * paddedIters;
        split.args.itersPerWG
            = static_cast<uint32_t>(kGranularity * (skIters / kGranularity / skGrid));
        // Global leftover under the historical first-E mapping. The device may
        // redistribute these extras within each tile when
        // InternalArgsSupport::perTileExtraIters is set and skGrid % skTiles == 0;
        // the packed value itself is unchanged.
        split.extraIters = static_cast<uint32_t>(
            skIters - static_cast<size_t>(split.args.itersPerWG) * skGrid);
        return split;
    }

    void StreamK::Static::calculateMagicDivision(KernelArguments& args,
                                                 size_t           itersPerTile,
                                                 size_t           kGranularity,
                                                 bool             uniformSummationOrderActive)
    {
        const size_t paddedIters = StreamK::paddedItersPerTile(
            std::max(itersPerTile, size_t{1}), std::max(kGranularity, size_t{1}));

        // MagicShiftItersPerTile wire format:
        //   31    = magicNumberAlg2's "add" indicator (abit)
        //   30    = Hybrid mode bit (set by the Hybrid dynamic packer only)
        //   29    = distribute extra K iterations within each tile
        //   28..6 = zero
        //   5..0  = shift amount
        // magicNumberAlg2 returns p - 32 with p <= 64, so the shift never exceeds 32
        // and bits 6..30 are clear here.
        args.magicNumber = magicNumberAlg2(static_cast<uint32_t>(paddedIters), &args.magicShift);
        assert((args.magicShift & Slot2Bits::ShiftReservedMask) == 0u);
        if(uniformSummationOrderActive)
            args.magicShift |= Slot2Bits::UniformSummationOrderBit;
    }

    StreamK::Static::KernelArguments
        StreamK::Static::calculateKernelArgs(size_t               numTiles,
                                             size_t               itersPerTile,
                                             size_t               grid,
                                             origami::reduction_t reduction,
                                             int                  skFullTiles,
                                             bool                 uniformSummationOrderActive,
                                             bool                 forceDPOnly,
                                             size_t               kGranularity)
    {
        // Clamp minimum iters per tile to 1 so the stream-k index calculation works
        // when K == 0; no iteration runs, but workgroups still map for beta*C.
        itersPerTile = std::max(itersPerTile, size_t{1});
        kGranularity = std::max(kGranularity, size_t{1});
        // The flat iteration space is measured in padded tiles.
        const size_t paddedIters = StreamK::paddedItersPerTile(itersPerTile, kGranularity);

        KernelArguments args;
        calculateMagicDivision(args, itersPerTile, kGranularity, uniformSummationOrderActive);
        args.grid       = static_cast<uint32_t>(grid);
        args.totalIters = static_cast<uint32_t>(numTiles * paddedIters);

        const Split split
            = (reduction == origami::reduction_t::parallel && numTiles > 0)
                  ? computeParallelReductionSplit(numTiles, itersPerTile, grid, kGranularity)
                  : computeSplit(
                      numTiles, itersPerTile, grid, skFullTiles, forceDPOnly, kGranularity);
        args.skTiles    = split.args.skTiles;
        args.itersPerWG = split.args.itersPerWG;
        return args;
    }

    bool StreamK::Static::isRowUniform(Split const& split,
                                       size_t       tiles,
                                       size_t       itersPerTile,
                                       size_t       skGrid,
                                       bool         perTileCapable,
                                       bool         uniformSummationOrder,
                                       size_t       kGranularity)
    {
        // Chunk lengths are cut from the padded flat space, so the divisibility
        // this checks is against the padded tile length, not the real one.
        const size_t paddedIters = StreamK::paddedItersPerTile(itersPerTile, kGranularity);
        // The kernel branches at runtime on the uniform-summation-order bit the
        // host packs into MagicShiftItersPerTile: with the bit clear it runs the
        // historical global first-E mapping even when it supports per-tile
        // extras. Model both terms, or host and device disagree about which tile
        // a workgroup owns.
        const bool perTileActive = perTileCapable && uniformSummationOrder;
        // A tile's fold signature is the ordered list of chunk lengths whose
        // partials are summed to produce it, and two tiles are bitwise equal
        // for identical inputs exactly when their signatures match. Every tile
        // in the launch must therefore share one signature. Ways that happens:
        //
        //  skTiles == 0        force-DP-only, so every tile is whole.
        //  skTiles == tiles && I % skItersPerWG == 0 && extraIters == 0
        //                      no data-parallel region. Includes GridEqualsTiles
        //                      (skItersPerWG == I) and all-partial equal chunks
        //                      (tiles | grid and (grid/tiles) | I).
        //                      Mixed GridDividesTiles (skTiles == grid < tiles,
        //                      skItersPerWG == I) is two-tile DP-first then SK.
        //                      gfx950 skips tree-partials workspace when
        //                      tiles % grid == 0, and the SK half of D is never
        //                      stored (uso-row-sweep C1: 992/1024 rows stay
        //                      poison). Refuse that split until the device path
        //                      writes every tile.
        //  per-tile extras: skTiles == tiles && grid % tiles == 0 with a kernel
        //                      that redistributes extras within each tile.
        //                      extraIters may be nonzero; fold signatures still
        //                      match because each tile gets the same intra-tile
        //                      remainder pattern.
        //
        // Without perTileActive, extraIters != 0 means chunks come in two
        // lengths under the global first-E mapping, so the chunk lattice has no
        // single period. skItersPerWG != 0 is not implied by the rest: tiles == 0
        // is reachable from the grouped-GEMM callers and would otherwise leave
        // I % skItersPerWG undefined.
        if(split.args.skTiles == 0)
            return true;

        if(split.args.itersPerWG != 0 && split.extraIters == 0 && split.args.skTiles == tiles
           && paddedIters % split.args.itersPerWG == 0)
            return true;

        if(perTileActive && split.args.skTiles == tiles && tiles != 0 && skGrid % tiles == 0
           && split.args.itersPerWG != 0)
            return true;

        return false;
    }

    StreamK::Static::IterRange StreamK::Static::workgroupIterRange(size_t w,
                                                                   size_t tiles,
                                                                   size_t itersPerTile,
                                                                   size_t skGrid,
                                                                   bool   perTileCapable,
                                                                   bool   uniformSummationOrder,
                                                                   size_t kGranularity)
    {
        IterRange range;
        if(skGrid == 0 || tiles == 0 || kGranularity == 0)
            return range;

        const size_t g           = kGranularity;
        const size_t paddedIters = StreamK::paddedItersPerTile(itersPerTile, g);
        const size_t totalIters  = tiles * paddedIters;
        // Both the stride and the leftover are whole K units: the device adds
        // g, not 1, to the long chunks, and E/g workgroups get one. The flat
        // space counts padded tiles, so a multiple of g in it is a unit
        // boundary inside whichever tile it lands in.
        const size_t W = g * (totalIters / g / skGrid);
        const size_t E = (totalIters - W * skGrid) / g;

        // The device takes the per-tile branch only when the kernel supports it
        // AND the packed uniform-summation-order bit is set. Mirror both terms,
        // or the host attributes iterations to the wrong workgroup and the fixup
        // reads the wrong partials.
        const bool perTileActive = perTileCapable && uniformSummationOrder;

        if(perTileActive && skGrid % tiles == 0)
        {
            const size_t F    = skGrid / tiles;
            const size_t q    = w / F;
            const size_t base = evenSplitBase(paddedIters, g, F);
            range             = evenSplitRange(paddedIters, g, F, base, w % F);
            range.start += q * paddedIters;
            range.end += q * paddedIters;
            return range;
        }

        // Historical global first-E mapping.
        if(w < E)
        {
            range.start = w * (W + g);
            range.end   = range.start + (W + g);
        }
        else
        {
            range.start = E * (W + g) + (w - E) * W;
            range.end   = range.start + W;
        }
        return range;
    }

    // The dynamic-queue StreamK kernels (SK4 and the SK4 sub-path of SK5)
    // bake a fixed power-of-two per-XCD queue count for fast index masking.
    // Codegen derives it from the arch's XCD count (StreamK.py
    // _wsQueueConstants / archCaps["NumXCD"], mirroring origami
    // get_default_num_xcds); the host reads the SAME origami value here so
    // codegen and the runtime guard stay in lockstep. Returns 0 when the
    // architecture cannot be determined (guard treats that as unsupported).
    size_t StreamK::Dynamic::bakedQueueCount(Hardware const& hardware)
    {
        auto const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
        if(hipAMDGPU == nullptr || hipAMDGPU->analyticalHardware == nullptr)
            return 0;
        try
        {
            return origami::hardware_t::get_default_num_xcds(
                hipAMDGPU->analyticalHardware->arch);
        }
        catch(std::exception const&)
        {
            // origami throws for architectures without a hardcoded default
            // XCD count; treat that as "cannot determine" (0 == unsupported)
            // rather than propagating the exception through solution
            // selection.
            return 0;
        }
    }

    // Per-XCD counter stride (bytes) for the dynamic-queue work-queue
    // region. Set equal to the hardware L2 cache-line size so each per-XCD
    // atomic counter occupies its own line (no false sharing). Sourced from
    // origami (hardware_t::get_default_cache_line_bytes) -- the SAME value
    // the codegen mirrors via rocisa archCaps["CacheLineBytes"]
    // (StreamK.py _wsQueueConstants). Host (origami) and codegen (archCaps)
    // strides are two mirrors of the one origami cache-line size, so the
    // flag region the host sizes matches the layout the kernel addresses.
    // Returns 0 when the architecture cannot be determined.
    size_t StreamK::Dynamic::perQueueStrideBytes(Hardware const& hardware)
    {
        auto const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
        if(hipAMDGPU == nullptr || hipAMDGPU->analyticalHardware == nullptr)
            return 0;
        return origami::hardware_t::get_default_cache_line_bytes(
            hipAMDGPU->analyticalHardware->arch);
    }

    // The dynamic-queue fetch / work stealing is only correct when the
    // device's runtime NUM_XCD is a power of two AND equals the baked
    // per-XCD queue count. Returns true (UNSUPPORTED) when the hardware is
    // unknown (not a HipAMDGPU, missing analytical hardware, or no baked
    // per-XCD queue count), when NUM_XCD is 0, not a power of two, or
    // NUM_XCD != baked (e.g. MI300A's 6 XCDs, or a 4-XCD partition of an
    // 8-XCD gfx942). Unknown hardware is treated as UNSUPPORTED: the
    // dynamic-queue solution is then excluded from selection and a
    // non-dynamic-queue solution serves the GEMM. That exclusion is what
    // keeps the flag-region clamp in getSKGrid honest -- it subtracts the
    // work-queue prefix from the grid bound, and on unknown hardware that
    // prefix comes back 0, so the clamp would silently fall through to the
    // full StreamKFlagElements bound and hand the launch grid past the
    // flags its kernel actually indexes. Kept isolated here so it stays
    // trivially unit-testable (see CuCount_test.cpp).
    bool StreamK::Dynamic::queueUnsupported(Hardware const& hardware)
    {
        auto const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
        if(hipAMDGPU == nullptr || hipAMDGPU->analyticalHardware == nullptr)
            return true;
        size_t baked  = bakedQueueCount(hardware);
        size_t numXCD = hipAMDGPU->analyticalHardware->NUM_XCD;
        return baked == 0 || numXCD == 0 || (numXCD & (numXCD - 1)) != 0
               || numXCD != baked;
    }

    // Emit a single, user-visible warning (not once-per-call spam) when a
    // StreamK dynamic-queue / work-stealing solution is excluded from
    // selection because the device's XCD count does not match the compiled
    // per-XCD queue count. This is what surfaces the reject to the user
    // instead of silently degrading to tree reduction.
    void StreamK::Dynamic::warnQueueUnsupportedOnce(Hardware const& hardware)
    {
        static std::once_flag warnedFlag;
        std::call_once(warnedFlag, [&]() {
            size_t      numXCD    = 0;
            auto const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
            if(hipAMDGPU != nullptr && hipAMDGPU->analyticalHardware != nullptr)
                numXCD = hipAMDGPU->analyticalHardware->NUM_XCD;
            size_t baked = bakedQueueCount(hardware);
            std::cerr << "hipBLASLt Warning: StreamK dynamic-queue (work-stealing) solutions "
                         "require the device's XCD count to be a power of two and to equal the "
                         "compiled per-XCD queue count; this device reports NUM_XCD="
                      << numXCD << " with a compiled per-XCD queue count of " << baked
                      << ", so those solutions are excluded from selection and a "
                         "non-work-stealing solution will be used instead.\n";
        });
    }

    // Workspace queries and launch preparation can resolve the same grid
    // repeatedly. Keep only the last notice per thread so distinct adjustments
    // remain visible without retaining an unbounded set of kernel names.
    void StreamK::warnClusterGridAdjustment(std::string const& kernelName,
                                            size_t             requested,
                                            size_t             aligned,
                                            size_t             clusterWidth)
    {
        static thread_local std::tuple<std::string, size_t, size_t, size_t> lastNotice;
        auto notice = std::tie(kernelName, requested, aligned, clusterWidth);
        if(lastNotice == notice)
            return;
        lastNotice = notice;
        std::cerr << "hipBLASLt Warning: rounding StreamK worker budget down from " << requested
                  << " to " << aligned << " for ClusterDim=[" << clusterWidth
                  << ",1] (kernel '" << kernelName << "').\n";
    }

    // One-shot notice when uniform-summation-order grid steering displaces a developer
    // override (persistentFixedGrid) or production CU knobs (persistentMaxCUs / persistentGridMultiplier).
    void StreamK::warnUniformityGridSnapOnce(size_t g0, size_t gStar)
    {
        static std::once_flag warnedFlag;
        std::call_once(warnedFlag, [g0, gStar]() {
            std::cerr << "hipBLASLt Warning: uniformSummationOrder steered the Stream-K grid "
                         "from "
                      << g0 << " to " << gStar
                      << " (never upward) so the launch stays row-uniform; "
                         "persistentFixedGrid / persistentMaxCUs / persistentGridMultiplier act as hints under "
                         "uniform summation order.\n";
        });
    }

    // One-shot notice when the queue grid raise overrides a grid or CU limit.
    void StreamK::Dynamic::warnGridRaiseOnce(size_t requested, size_t raised)
    {
        static std::once_flag warnedFlag;
        std::call_once(warnedFlag, [requested, raised]() {
            std::cerr << "hipBLASLt Warning: raised the dynamic Stream-K grid from "
                      << requested << " to " << raised
                      << " so every work queue has a workgroup; persistentFixedGrid / "
                         "persistentMaxCUs below the queue count act as hints for dynamic "
                         "Stream-K.\n";
        });
    }

    namespace
    {
        // One-shot notice that uniform summation order ignored the split overrides.
        void warnPartialSplitOverrideOnce(size_t skTiles, size_t totalTiles)
        {
            static std::once_flag warnedFlag;
            std::call_once(warnedFlag, [skTiles, totalTiles]() {
                std::cerr << "hipBLASLt Warning: uniformSummationOrder ignored "
                             "TENSILE_STREAMK_TILES / TENSILE_STREAMK_SPLIT, which split "
                          << skTiles << " of " << totalTiles
                          << " dynamic Stream-K tiles; only all or none of the tiles may "
                             "split under uniform summation order.\n";
            });
        }
    } // namespace

    StreamK::Dynamic::KernelArguments StreamK::Dynamic::computeSplit(SplitInputs const& in)
    {
        // The tile is measured padded to a whole number of K units and every
        // part is a whole number of them, so every part boundary lands on a unit
        // (see skKGranularity()); the device clamps the last part back to
        // ItersPerTile. A unit of one changes nothing.
        const size_t kGran = std::max(size_t{1}, in.kGranularity);
        const size_t itersPerTile
            = StreamK::paddedItersPerTile(std::max(size_t{1}, in.itersPerTile), kGran);

        // With uneven parts the tile's units are dealt out as evenly as they go
        // (see partIterRange()), so a tile has exactly `split` parts, at most one
        // per unit. Without, the split is rounded through SKItersPerWI the way
        // those kernels decode it, so the packed SKSplit is the number of parts
        // that exist.
        auto splitTiles = [&](size_t skTiles, size_t split) {
            KernelArguments d;
            split = std::max(size_t{1}, split);
            if(in.unevenParts)
            {
                d.split = static_cast<uint32_t>(std::min(split, itersPerTile / kGran));
                d.itersPerWI
                    = static_cast<uint32_t>(StreamK::evenSplitBase(itersPerTile, kGran, d.split));
            }
            else
            {
                d.itersPerWI = static_cast<uint32_t>(
                    kGran * CeilDivide(CeilDivide(itersPerTile, split), kGran));
                d.split = static_cast<uint32_t>(CeilDivide(itersPerTile, size_t{d.itersPerWI}));
            }
            d.tiles = static_cast<uint32_t>(skTiles);
            d.totalItems
                = static_cast<uint32_t>((in.totalTiles - skTiles) + skTiles * size_t{d.split});
            // Whole tiles never touch the flag region, so only a launch that
            // splits tiles keeps its grid within the flag slots. Arrival splits
            // use the flags; parallel splits don't but share the bound.
            size_t gridBound = in.residentGrid;
            if(skTiles > 0 && in.flagSlots > 0)
                gridBound = gridBound > 0 ? std::min(gridBound, in.flagSlots) : in.flagSlots;
            d.grid = static_cast<uint32_t>(gridBound > 0 ? std::min(size_t{d.totalItems}, gridBound)
                                                         : size_t{d.totalItems});
            return d;
        };
        // Whole tiles are packed with this split.
        constexpr size_t      defaultSplit = 2;
        const KernelArguments allWhole     = splitTiles(0, defaultSplit);

        // Parallel reduction needs every tile split into at least two parts.
        auto canReduceInParallel = [&](KernelArguments const& d) {
            return in.allowParallel && in.parallelSelected && d.tiles > 0
                   && d.tiles == in.totalTiles && d.split >= 2;
        };

        // The partials a split needs must fit the workspace; the arrival fixup's
        // must also fit the flag region.
        auto partialsFit = [&](KernelArguments const& d) {
            const size_t slots = d.partialSlots();
            return (d.parallel || slots <= in.flagSlots)
                   && slots * in.partialTileBytes <= in.workspaceBytes;
        };

        // Debug overrides replace the policy below; uniform summation order
        // ignores those that are not row-uniform. An applied override whose
        // partials do not fit keeps every tile whole.
        if(in.overrideTiles > -1 || in.overrideSplit > -1)
        {
            const size_t skTiles
                = std::min(in.totalTiles, size_t(in.overrideTiles > -1 ? in.overrideTiles : 0));
            KernelArguments d
                = splitTiles(skTiles, in.overrideSplit > -1 ? in.overrideSplit : defaultSplit);
            d.parallel            = canReduceInParallel(d);
            const bool rowUniform = isRowUniform(d, in.totalTiles);
            const bool overrideApplies
                = !in.uniformSummationOrder || d.tiles == 0
                  || (rowUniform && (in.allowSplit || d.parallel));
            if(overrideApplies)
                return (d.tiles == 0 || partialsFit(d)) ? d : allWhole;
            if(!rowUniform)
                warnPartialSplitOverrideOnce(d.tiles, in.totalTiles);
        }

        if(in.allowParallel && in.parallelSelected && in.totalTiles > 0)
        {
            // Static parallel packing cuts each tile into grid / tiles parts,
            // rounded down for a grid that is not a multiple of the tiles.
            KernelArguments d = splitTiles(in.totalTiles, in.parallelGrid / in.totalTiles);
            d.parallel        = canReduceInParallel(d);
            if(d.parallel && partialsFit(d))
                return d;
        }

        // Split as static StreamK does: staticGrid / totalTiles parts per tile.
        if(!in.allowSplit || in.totalTiles == 0 || in.staticGrid <= in.totalTiles
           || in.staticGrid % in.totalTiles != 0)
            return allWhole;
        const KernelArguments d = splitTiles(in.totalTiles, in.staticGrid / in.totalTiles);
        return (d.split >= 2 && partialsFit(d)) ? d : allWhole;
    }

    bool StreamK::Dynamic::isRowUniform(KernelArguments const& d, size_t totalTiles)
    {
        return d.tiles == 0 || d.tiles == totalTiles;
    }

    StreamK::Static::IterRange StreamK::Dynamic::partIterRange(KernelArguments const& d,
                                                               size_t                 itersPerTile,
                                                               size_t                 kGranularity,
                                                               size_t                 part)
    {
        // Mirrors StreamK.py's dynamicPartRange: the leftover is clamped at zero,
        // so an equal-parts split decodes as part * itersPerWI.
        const size_t      g      = std::max(size_t{1}, kGranularity);
        const size_t      ipt    = std::max(size_t{1}, itersPerTile);
        const size_t      padded = StreamK::paddedItersPerTile(ipt, g);
        Static::IterRange r      = evenSplitRange(padded, g, d.split, d.itersPerWI, part);
        r.end                    = std::min(r.end, ipt);
        return r;
    }

    size_t StreamK::Dynamic::residentGrid(AMDGPU const& gpu, int cuOccupancy)
    {
        const size_t occupancy = std::max(cuOccupancy, 1);
        size_t       grid      = gpu.computeUnitCount * occupancy;
        if(gpu.persistentMaxCUs > 0)
            grid = std::min(grid, static_cast<size_t>(gpu.persistentMaxCUs));
        return grid;
    }

    StreamK::Dynamic::KernelArguments
        StreamK::Dynamic::calculateKernelArgs(Hardware const&        hardware,
                                              KernelArguments const& decomposition,
                                              size_t                 grid)
    {
        KernelArguments args = decomposition;
        args.grid            = static_cast<uint32_t>(grid);
        assertGridCoversQueues(hardware, grid, args.totalItems);
        return args;
    }

    bool StreamK::usePerTileSplit(ContractionSolution const&      solution,
                                  ContractionProblemGemm const&   problem,
                                  PersistentLaunchSettings const& launch,
                                  size_t                          tiles,
                                  size_t                          itersPerTile)
    {
        if(!solution.internalArgsSupport.perTileExtraIters)
            return false;
        if(problem.getParams().uniformSummationOrder())
            return true;
        // With an integral number of workers per tile, distribute the
        // remainder within each tile. Global first-E distribution otherwise
        // makes workers straddle tile boundaries and creates extra fixups.
        // A single tile, exact K division and whole tiles need no change.
        if(!solution.sizeMapping.hasStaticAssignment()
           || (!solution.customKernel.name.empty() && !solution.customKernel.generated)
           || solution.sizeMapping.useSubtileImpl || solution.problemType.useGradient
           || solution.problemType.sparse || problem.groupedGemm()
           || launch.reduction != origami::reduction_t::tree
           || tiles <= 1 || launch.grid <= tiles || launch.grid % tiles != 0)
            return false;
        const size_t factor = launch.grid / tiles;
        return factor <= itersPerTile && itersPerTile % factor != 0
               && (!solution.usesStreamKSpatialCluster()
                   || launch.clusterSchedule.split.args.skTiles == tiles);
    }

    bool StreamK::isParallelReductionRowUniform(origami::reduction_t reduction,
                                                size_t               grid,
                                                int                  streamKAtomic,
                                                bool                 staticTwoTilePacking,
                                                size_t               tiles)
    {
        // Parallel Stream-K under static two-tile packing maps each workgroup
        // to TileIdx = StreamKIdx // F and PartialIdx = StreamKIdx % F, with
        // F = grid/tiles. Every tile sees the same PartialIdx set and the same
        // per-partial K ranges (extras go by PartialIdx), so identical A rows
        // produce identical D rows when F >= 2 and grid is an exact multiple
        // of tiles. Atomic fixup and non-static ABIs are out of scope.
        if(reduction != origami::reduction_t::parallel)
            return false;
        if(streamKAtomic != 0)
            return false;
        if(!staticTwoTilePacking)
            return false;
        if(grid == 0 || tiles == 0)
            return false;
        if(grid % tiles != 0)
            return false;
        if((grid / tiles) < 2)
            return false;
        return true;
    }

    bool StreamK::Dynamic::usesQueue(SizeMapping const& sizeMapping, bool effectiveDynamic)
    {
        return sizeMapping.hasDynamicAssignment()
               || (sizeMapping.hasHybridAssignment() && effectiveDynamic);
    }
    bool ContractionSolution::rocRollerStreamKHasDataParallelTiles(Problem const&  problem,
                                                                   Hardware const& hardware) const
    {
        if(!usesRocRollerStreamK() || problem.problemSizes().size() < 3)
            return false;
        return TensileLite::rocRollerStreamKHasDataParallelTiles(
            static_cast<int64_t>(problem.problemSizes()[0]),
            static_cast<int64_t>(problem.problemSizes()[1]),
            static_cast<int64_t>(problem.problemSizes()[problem.problemSizes().size() - 1]),
            customKernel.macrotile.x,
            customKernel.macrotile.y,
            customKernel.macrotile.z,
            rocRollerStreamKGrid(problem, hardware));
    }

    uint32_t ContractionSolution::rocRollerStreamKGrid(Problem const&  problem,
                                                       Hardware const& hardware) const
    {
        AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);
        if(pAMDGPU == nullptr)
            throw std::runtime_error("rocRoller Stream-K grid needs AMDGPU hardware");

        auto extents = [](size_t n, auto&& at) {
            std::vector<size_t> out;
            out.reserve(n);
            for(size_t i = 0; i < n; ++i)
                out.push_back(static_cast<size_t>(at(i)));
            return out;
        };

        RocRollerStreamKGridRequest req;
        req.freeA = extents(problem.freeIndicesA().size(),
                            [&](size_t i) { return problem.freeSizeA(i); });
        req.freeB = extents(problem.freeIndicesB().size(),
                            [&](size_t i) { return problem.freeSizeB(i); });
        req.bound = extents(problem.boundIndices().size(),
                            [&](size_t i) { return problem.boundSize(i); });
        req.batch = extents(problem.batchIndices().size(),
                            [&](size_t i) { return problem.batchSize(i); });
        req.smCountTarget          = problem.getParams().smCountTarget();
        req.computeUnitCount       = pAMDGPU->computeUnitCount;
        req.persistentMaxCUs       = pAMDGPU->persistentMaxCUs;
        req.tileM                  = static_cast<size_t>(customKernel.macrotile.x);
        req.tileN                  = static_cast<size_t>(customKernel.macrotile.y);
        req.tileK                  = static_cast<size_t>(customKernel.macrotile.z);
        req.occupancy              = static_cast<int>(customKernel.occupancy);
        req.workspaceSize          = problem.workspaceSize();
        req.workspaceSizePerElemC  = sizeMapping.workspaceSizePerElemC;

        // The kernargs below count tiles in M and N only. The grid folds batch
        // in, so the two agree only for a single batch. Selection also emits
        // BatchSizeEqual(1) for RR_GEMM_ kernels; this refuses a launch that
        // reaches here without that predicate.
        for(size_t extent : req.batch)
        {
            if(extent != 1)
                throw RocRollerStreamKBatchError(
                    "rocRoller Stream-K kernels launch a single batch; the grid "
                    "counts every batch and the kernargs do not");
        }

        hip::HipAMDGPU const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
        req.hasAnalyticalHardware
            = hipAMDGPU != nullptr && hipAMDGPU->analyticalHardware != nullptr;
        // rocRoller reads the element widths off its kernel's own A/B types;
        // for the kernel selected to serve this problem those are the problem's
        // types, which is all TensileLite has here.
        if(req.hasAnalyticalHardware)
        {
            auto elementBits = [](rocisa::DataType type) -> size_t {
                return static_cast<size_t>(rocisa::GetElementSize(type) * 8.0f + 0.5f);
            };
            req.aDtype       = datatypeToAnalyticalDatatype(problem.a().dataType());
            req.bDtype       = datatypeToAnalyticalDatatype(problem.b().dataType());
            req.aElementBits = elementBits(problem.a().dataType());
            req.bElementBits = elementBits(problem.b().dataType());
        }

        // occupancy 0, missing analytical hardware, and an empty M, N or batch
        // do not call origami. The grid is then the CU count capped by
        // smCountTarget, persistentMaxCUs and the flag region.
        RocRollerStreamKGridPlan plan = assembleRocRollerStreamKGrid(req, StreamKFlagElements);
        if(!plan.useOrigami)
            return plan.fallbackGrid;

        // chooseStreamKGridSize returns this answer unchanged. Each problem's
        // Stream-K flag slot is StreamKFlagElements ints (c_syncSkSlotElements),
        // and rocRoller writes a flag only from a workgroup that holds a partial
        // tile, which is tiles % grid != 0. A data-parallel grid (one workgroup
        // per tile, so the remainder is 0) writes no flags and may be wider than
        // the slot. A grid that does write flags and is wider than the slot is
        // clamped, the same line Tensile's own Stream-K path draws.
        uint32_t grid
            = TensileLite::rocRollerStreamKGrid(plan.inputs, *(hipAMDGPU->analyticalHardware));
        uint64_t tiles = 1;
        if(plan.inputs.tileM != 0 && plan.inputs.tileN != 0)
            tiles = ((plan.inputs.m + plan.inputs.tileM - 1) / plan.inputs.tileM)
                    * ((plan.inputs.n + plan.inputs.tileN - 1) / plan.inputs.tileN);
        if(grid > StreamKFlagElements && grid != 0 && tiles % grid != 0)
            grid = StreamKFlagElements;
        return grid;
    }


    uint32_t ContractionSolution::rocRollerStreamKCheckedGrid(Problem const&  problem,
                                                              Hardware const& hardware) const
    {
        if(problem.problemSizes().size() < 3)
            throw std::runtime_error(
                "rocRoller Stream-K launches need M, N and K problem sizes");
        uint32_t grid = rocRollerStreamKGrid(problem, hardware);
        if(TensileLite::rocRollerStreamKHasDataParallelTiles(
               static_cast<int64_t>(problem.problemSizes()[0]),
               static_cast<int64_t>(problem.problemSizes()[1]),
               static_cast<int64_t>(problem.problemSizes()[problem.problemSizes().size() - 1]),
               customKernel.macrotile.x,
               customKernel.macrotile.y,
               customKernel.macrotile.z,
               grid))
            throw RocRollerStreamKDataParallelError(concatenate(
                "rocRoller Stream-K kernel ",
                customKernel.name,
                " cannot run data-parallel tiles: grid ",
                grid,
                " is too small for problem ",
                problem.problemSizes()[0],
                "x",
                problem.problemSizes()[1],
                " with macrotile ",
                customKernel.macrotile.x,
                "x",
                customKernel.macrotile.y));
        return grid;
    }


}
