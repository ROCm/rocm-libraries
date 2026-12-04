// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// The rocRoller-off walk over rocRoller's ranked tiles, and the checks that
// decide whether a checked-in kernel may serve a problem. Templated on the
// solution, problem and hardware types so the tests can drive them GPU-free.

#include "rocroller_kernel_match.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <vector>

// Set by the client test that launches a checked-in rocRoller kernel. Default
// builds leave it unset, so a rocRoller build still refuses those kernels.
inline bool rocRollerCapturesForcedForTest()
{
    const char* value = std::getenv("HIPBLASLT_TEST_CHECKED_IN_ROCROLLER");
    return value && value[0] == '1' && value[1] == '\0';
}

// The checked-in rocRoller kernels require AMDGPU::rocRollerCaptures (their
// RocRollerCaptures hardware predicate). A build with rocRoller serves those
// problems through rocRoller itself, so only a build without it sets the flag,
// and every Tensile search and support check of a rocRoller build refuses them.
template <typename Gpu>
void allowRocRollerCaptures(Gpu& gpu)
{
#ifdef HIPBLASLT_USE_ROCROLLER
    // A rocRoller build serves these problems through the JIT. The client test
    // that has to launch the checked-in assembly sets the env for that call.
    gpu.rocRollerCaptures = rocRollerCapturesForcedForTest();
#else
    gpu.rocRollerCaptures = true;
#endif
}

// An index lookup does not check the device, so a build with rocRoller treats
// a checked-in rocRoller kernel's index as absent: its hardware predicate fails
// here and passes once the flag is set. No other solution has the term, so
// none other is ever refused.
template <typename Solution, typename Gpu>
bool refusedOnlyForRocRollerCaptures(Solution const& solution, Gpu const& gpu)
{
    if(gpu.rocRollerCaptures || (*solution.hardwarePredicate)(gpu))
        return false;
    Gpu allowed               = gpu;
    allowed.rocRollerCaptures = true;
    return (*solution.hardwarePredicate)(allowed);
}

// The kernel's own hardware and problem predicates accept the problem. These
// carry the operand types, transposes, MX scale block and scale layout.
template <typename Solution, typename Problem, typename Hardware>
bool rocRollerKernelAccepts(const Solution& solution,
                            const Problem&  problem,
                            const Hardware& hardware)
{
    if(solution.hardwarePredicate && !(*solution.hardwarePredicate)(hardware))
        return false;
    return !solution.problemPredicate || (*solution.problemPredicate)(problem);
}

template <typename Solution, typename Problem, typename Hardware>
bool rocRollerKernelFitsWorkspace(const Solution& solution,
                                  const Problem&  problem,
                                  const Hardware& hardware,
                                  size_t          maxWorkspaceBytes)
{
    return solution.requiredWorkspaceSize(problem, hardware) <= maxWorkspaceBytes;
}

// rocRoller's Stream-K loop cannot run data-parallel tiles, which its grid
// leaves once there are two or more tiles per workgroup. The launch throws at
// exactly these points (ContractionSolution::rocRollerStreamKHasDataParallelTiles).
template <typename Solution, typename Problem, typename Hardware>
bool rocRollerKernelLaunchHasDataParallelTiles(const Solution& solution,
                                               const Problem&  problem,
                                               const Hardware& hardware)
{
    return solution.rocRollerStreamKHasDataParallelTiles(problem, hardware);
}

// Why a kernel must not launch on a problem. The walk's refuses(i).
enum class RocRollerRefusal
{
    None,
    // The problem requests uniform summation order and the kernel refuses it.
    UniformSummationOrder,
    // rocRollerKernelLaunchHasDataParallelTiles.
    DataParallelTiles,
};

// Same predicate as isSolutionSupported and the launch.
template <typename Solution, typename Problem, typename Hardware>
RocRollerRefusal rocRollerKernelRefusal(const Solution& solution,
                                        const Problem&  problem,
                                        const Hardware& hardware)
{
    if(problem.getParams().uniformSummationOrder() != 0
       && !solution.uniformSummationOrderSupported(problem, hardware))
        return RocRollerRefusal::UniformSummationOrder;
    if(rocRollerKernelLaunchHasDataParallelTiles(solution, problem, hardware))
        return RocRollerRefusal::DataParallelTiles;
    return RocRollerRefusal::None;
}

enum class RocRollerWalkStop
{
    // Every ranked tile was visited.
    Exhausted,
    // The caller's algorithm count was reached.
    CountReached,
    // No checked-in kernel accepting the problem is the one rocRoller would
    // build for this tile.
    NoKernel,
    // More than one is, so which one rocRoller would run is unknown.
    Ambiguous,
    // The kernel exists but must not launch on this problem.
    KernelRefusesProblem,
};

struct RocRollerWalkResult
{
    // Indices into the kernel list, in rank order, each at most once.
    std::vector<size_t> picks;
    RocRollerWalkStop   stop = RocRollerWalkStop::Exhausted;
    // The ranked tile the walk stopped at. ranked.size() when exhausted.
    size_t stopTile = 0;
};

// Visits `ranked` in order, as getRocRollerBestSolutions does, and keeps the
// checked-in kernel for each tile rocRoller would build and run. `kernels` are
// the checked-in rocRoller kernels that accept the problem.
//
// A tile is passed over where rocRoller passes over it: the tile does not
// divide the problem, rocRoller fails to build it (tile.unbuildable), or the
// kernel needs more workspace than `fits` allows. A tile whose kernel was
// already kept is passed over too; it differs from the earlier one only in
// non-temporal hints. Any other tile without exactly one kernel ends the walk,
// so the result never holds a kernel rocRoller would not have picked at that
// rank.
//
// Where the two differ the walk is the more conservative: a tile rocRoller
// passes over because its own predicates reject the problem, or because it
// fails to build a configuration the record does not hold, ends the walk
// here. rocRoller also skips a tile that does not divide the problem only on
// a solution-cache miss, so a rocRoller process that already built that tile
// can still run it.
//
// refuses(i) is true when kernel i must not launch on the problem.
template <typename Fits, typename Refuses>
RocRollerWalkResult walkRocRollerTiles(const std::vector<RocRollerSelectedTile>& ranked,
                                       size_t                                    m,
                                       size_t                                    n,
                                       size_t                                    k,
                                       const std::vector<RocRollerKernelFields>& kernels,
                                       int                                       requestedAlgoCount,
                                       Fits                                      fits,
                                       Refuses                                   refuses)
{
    RocRollerWalkResult result;
    auto                stopAt = [&](RocRollerWalkStop why, size_t tile) {
        result.stop     = why;
        result.stopTile = tile;
        return result;
    };

    for(size_t t = 0; t < ranked.size(); ++t)
    {
        if(requestedAlgoCount >= 0
           && result.picks.size() >= static_cast<size_t>(requestedAlgoCount))
            return stopAt(RocRollerWalkStop::CountReached, t);

        const RocRollerSelectedTile& tile = ranked[t];
        if(tile.m > 0 && tile.n > 0 && tile.k > 0
           && (m % tile.m != 0 || n % tile.n != 0 || k % tile.k != 0))
            continue;
        if(tile.unbuildable)
            continue;

        size_t match   = kernels.size();
        int    matches = 0;
        for(size_t i = 0; i < kernels.size() && matches < 2; ++i)
        {
            if(rocRollerKernelMatchesTile(kernels[i], tile))
            {
                match = i;
                ++matches;
            }
        }
        if(matches == 0)
            return stopAt(RocRollerWalkStop::NoKernel, t);
        if(matches > 1)
            return stopAt(RocRollerWalkStop::Ambiguous, t);
        if(!fits(match))
            continue;
        if(refuses(match))
            return stopAt(RocRollerWalkStop::KernelRefusesProblem, t);
        if(std::find(result.picks.begin(), result.picks.end(), match) != result.picks.end())
            continue;
        result.picks.push_back(match);
    }
    // The count check above runs at the start of the next tile. A count that
    // fills on the last ranked tile has no next tile, and is still CountReached.
    if(requestedAlgoCount >= 0 && result.picks.size() >= static_cast<size_t>(requestedAlgoCount))
        return stopAt(RocRollerWalkStop::CountReached, ranked.size());
    return stopAt(RocRollerWalkStop::Exhausted, ranked.size());
}

// True when a kernel dropped only because its MX scale layout does not fit
// is the kernel rocRoller would build for this tile.
inline bool rocRollerLayoutRejectionCoversTile(const std::vector<RocRollerKernelFields>& rejected,
                                               const RocRollerSelectedTile&              tile)
{
    for(const auto& kernel : rejected)
        if(rocRollerKernelMatchesTile(kernel, tile))
            return true;
    return false;
}
