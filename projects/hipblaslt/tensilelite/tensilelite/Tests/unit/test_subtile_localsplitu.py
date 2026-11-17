# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LocalSplitU on the gfx950 subtile path: the geometry split and the gate.

The subtile path is being taught LocalSplitU in stages. Two pieces are in
place, and the rest is fenced off:

  * ``TileInfo`` splits only the *consumption* of K. With LocalSplitU=L a wave
    group MACs over ``[g*DepthU/L, (g+1)*DepthU/L)``, so the grids the MMA and
    the local read step over are 1/L -- but the tile the workgroup fetches is
    the whole DepthU, as it would be unsplit, because the groups are extra
    waves on one cooperative fetch rather than L separate fetches. The GR-facing
    grids therefore do not move.

  * ``SubtileLdsLayout`` leaves the regions at their unsplit size: the groups
    share one tile and read different K windows out of it. Sizing a region per
    group would have multiplied LDS by L and priced these solutions out of the
    device.

  * The MX scale tiles split with the data they scale, so MX block scaling and
    LocalSplitU now derive together. The one exception is dual-period MXFP8,
    where the scale epoch spans several data iterations and so does not line
    up with a group's data slice; validation rejects that, and the arithmetic
    below shows nothing can reach it anyway.

Guarding the geometry separately from the validation rules matters: the rules
move as the stages land, and these grid assertions are what say they are
standing on a correct split.
"""

import copy

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))

# MT64x128, MIWT 2x2, MIWG 2x4 -- small enough that DepthU=512 still fits LDS,
# which is what lets one DepthU be shared by the LSU=1 and LSU=2 arms below.
_MI_SMALL = [16, 16, 128, 1, 1, 2, 2, 2, 4]

# MT32x32, MIWT 2x2, MIWG 1x1. One wave per group, so the workgroup's waves are
# exactly its LocalSplitU groups -- the shape LocalSplitU is for, and small
# enough that even DepthU=1024 at a 4-way split stays inside LDS.
_MI_TINY = [16, 16, 128, 1, 1, 2, 2, 1, 1]


@pytest.fixture(scope="module")
def gfx950_iim():
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Capabilities import makeIsaInfoMap
    from tensilelite.Toolchain.Validators import validateToolchain

    cxx = validateToolchain("amdclang++")
    isa = gfxToIsa("gfx950")
    iim = makeIsaInfoMap([isa], cxx)
    if not iim[isa].asmCaps["SupportedISA"]:
        pytest.skip("amdclang++ in this environment does not support gfx950")
    return iim


@pytest.fixture(scope="module")
def assembler():
    from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
    from tensilelite.Toolchain.Validators import validateToolchain, ToolchainDefaults

    cxx = validateToolchain("amdclang++")
    bundler = validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER)
    return makeAssemblyToolchain(cxx, bundler, "default").assembler


@pytest.fixture(scope="module")
def _gp_gfx950(gfx950_iim):
    """Assign process-global parameters for gfx950; restore after module."""
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved_gp = copy.deepcopy(dict(globalParameters))
    saved_vp = copy.deepcopy(dict(validParameters))
    saved_ds = copy.deepcopy(dict(defaultSolution))
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, gfx950_iim)
    yield
    globalParameters.clear()
    globalParameters.update(saved_gp)
    validParameters.clear()
    validParameters.update(saved_vp)
    defaultSolution.clear()
    defaultSolution.update(saved_ds)


def _make_params(gfx950_iim, depth_u, lsu, data_type="F4", mi=None, pgr=1):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx950")
    mi = mi or _MI_SMALL
    problem_type = {
        "OperationType": "GEMM",
        "DataType": data_type,
        "DestDataType": "b",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": True,   # TN
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
        "StridedBatched": True,
        "MXBlockA": 32,
        "MXBlockB": 32,
    }
    work_group = [16, 16, lsu]
    params = {
        "ProblemType": problem_type,
        "ISA": isa,
        "MatrixInstruction": mi,
        "WorkGroup": work_group,
        "WavefrontSize": 64,
        "DepthU": depth_u,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": pgr,
        "PrefetchLocalRead": 0,
        "ScheduleIterAlg": 3,
        "StaggerU": 0,
        "GlobalSplitU": 1,
        "InnerUnroll": 1,
        "LdsPadA": -1,
        "LdsPadB": -1,
        "LdsBlockSizePerPadA": -1,
        "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0,
        "VectorWidthA": -1,
        "VectorWidthB": -1,
        "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1,
        "GlobalReadVectorWidthB": -1,
        "LocalReadVectorWidth": -1,
        "SourceSwap": False,
        "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
        "DirectToLds": 1,
        "StreamK": 0,
        "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": True,
        "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False,
        "WorkGroupMapping": 4,
    }
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, work_group, gfx950_iim))
    return params


def _solution(gfx950_iim, assembler, depth_u, lsu, **kwargs):
    params = _make_params(gfx950_iim, depth_u, lsu, **kwargs)
    return Solution(params, False, True, False, assembler, gfx950_iim)


def _tile_infos(solution):
    """TileInfo for A and B built straight off a solution state."""
    from tensilelite.Components.Subtile.Kernel import selectABGeometry, TileInfo

    return {tc: TileInfo(selectABGeometry(solution, tc), tc, None, solution)
            for tc in ("A", "B")}


# ---------------------------------------------------------------------------
# MX block scaling with LocalSplitU: accepted, now that the scale tiles split
# with the data they scale.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lsu", [2, 4])
def test_subtile_accepts_localsplitu_with_mx_scaling(
        _gp_gfx950, gfx950_iim, assembler, capsys, lsu):
    """MX + LocalSplitU derives, and buys its waves without buying LDS.

    The footprint comparison is the load-bearing assertion. Both arms cover the
    same DepthU, so they hold the same operand bytes and the split should be
    close to free; a layout that gave each group a whole region instead of a
    slice of one would still derive and still emit, and would show up only
    here, as a footprint multiplied by the group count. The two are not
    required to be equal because each group's slice is separately rounded up
    to the LDS bank stride.
    """
    # DepthU scales with LSU so the duUnit check
    # (DepthU % (numSubIterK * MatrixInstK * LocalSplitU)) is satisfied and
    # cannot be what decides either arm.
    depthU = 256 * lsu
    split = Solution(_make_params(gfx950_iim, depthU, lsu, mi=_MI_TINY),
                     False, True, True, assembler, gfx950_iim)
    assert split["Valid"], (
        "MX with LocalSplitU=%d was rejected:\n%s" % (lsu, capsys.readouterr().out))

    whole = _solution(gfx950_iim, assembler, depthU, 1, mi=_MI_TINY)
    assert whole["Valid"], "the LocalSplitU=1 control must derive"
    assert split["LdsNumBytes"] < whole["LdsNumBytes"] * lsu
    assert split["NumThreads"] == whole["NumThreads"] * lsu


def test_dual_period_mxfp8_cannot_reach_localsplitu(_gp_gfx950, gfx950_iim, assembler):
    """The one MX path that must not split is already out of reach.

    Dual-period MXFP8 decouples the scale epoch from the loop, so a group's
    scale slice would not line up with its data slice -- ``depthUIteration``
    rejects it for that. Nothing can get there, though: dual-period needs
    DepthU <= SCALE_SWIZZLE_K/2, and splitting needs DepthU >= one subtile K
    unit per group, and those do not overlap. This pins that arithmetic, so
    the reject stays understood as a guard rather than a live path.
    """
    from tensilelite.Components.StreamK import SCALE_SWIZZLE_K
    from tensilelite.SolutionStructs.Solution import subtileNumSubIterK

    sol = _solution(gfx950_iim, assembler, 512, 1, data_type="F8", mi=_MI_TINY, pgr=2)
    assert sol["Valid"] and not sol["_DualPeriodMXFP8"]

    # Largest DepthU that still gives a scale epoch spanning several data
    # iterations, against the smallest that a 2-way split can use.
    dualPeriodMax = SCALE_SWIZZLE_K // 2
    splitMin = subtileNumSubIterK(sol, True) * sol["MatrixInstK"] * 2
    assert splitMin > dualPeriodMax


def test_subtile_accepts_localsplitu_one(_gp_gfx950, gfx950_iim, assembler):
    """Control: the same geometry at LocalSplitU=1 is accepted."""
    assert _solution(gfx950_iim, assembler, 256, 1)["Valid"]


def test_multi_du_per_tensor_depth_is_too_small_to_split(
        _gp_gfx950, gfx950_iim, assembler):
    """Multi-DU drives the per-tensor K extent below what LocalSplitU can split.

    ``duUnit`` runs early, before ``MXScaleFormat`` is known, so it asks for the
    subtile K unit with a *provisional* dual-period answer. ``depthUIteration``
    later revises that answer and sets the per-tensor ``_DepthU{tc}`` the tile
    geometry is actually built from. This config slips through the gap: the
    provisional unit admits DepthU=256 at LocalSplitU=2, but ``_DepthUA`` is
    only 128, so a group would own 64 against an MFMA-K of 128. The K grid
    collapses to zero and ``TileInfo`` divides by it, raising ZeroDivisionError
    out of a validator that no caller is prepared to catch.

    Both arms call the real ``subtileNumSubIterK`` rather than transcribing the
    formula, so the test and the guard cannot drift. The guard itself sits
    behind the MX gate, which rejects first today; this pins the condition it
    exists to catch for when that gate lifts.
    """
    from tensilelite.SolutionStructs.Solution import subtileNumSubIterK

    mi = [16, 16, 128, 1, 1, 2, 4, 2, 4]  # MIWaveTile 2x4, MIWaveGroup 2x4
    sol = _solution(gfx950_iim, assembler, 256, 1, data_type="F8", mi=mi)
    assert sol["Valid"], "the LocalSplitU=1 multi-DU control must be valid"
    assert sol["_DepthUA"] < sol["DepthU"], (
        "this config is only interesting while it is multi-DU; got "
        "_DepthUA=%s against DepthU=%s" % (sol["_DepthUA"], sol["DepthU"]))
    assert not sol["_DualPeriodMXFP8"], (
        "the provisional dual-period answer has to differ from the resolved one "
        "for this config to reach the per-tensor guard at all")

    # What duUnit asked for, before depthUIteration revised dual-period: admits
    # the split.
    provisional = subtileNumSubIterK(sol, True) * sol["MatrixInstK"]
    assert sol["DepthU"] % (provisional * 2) == 0

    # What the geometry is actually built from: does not.
    resolved = subtileNumSubIterK(sol, sol["_DualPeriodMXFP8"]) * sol["MatrixInstK"]
    assert sol["_DepthUA"] % (resolved * 2) != 0


# ---------------------------------------------------------------------------
# The geometry split, asserted directly on TileInfo so it is checked even while
# the gate above keeps these solutions from reaching codegen.
# ---------------------------------------------------------------------------
def _tile_info_at(gfx950_iim, assembler, depth_u, lsu):
    """TileInfos for one derived solution, re-read at a given LocalSplitU.

    Both arms come from the *same* accepted LocalSplitU=1 solution, with only
    ``LocalSplitU`` overridden. That isolates the split: every other input to
    the geometry -- macro tile, MIWaveGroup, _DepthU*, wavefront size -- is
    identical by construction, so a difference between the arms can only be the
    split itself.

    Deriving the LSU=2 arm from its own solution is not an option while the gate
    is in place: a rejected solution stops before assigning MacroTileA.
    """
    params = _make_params(gfx950_iim, depth_u, 1)
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol["Valid"], "LocalSplitU=1 control solution must be valid"
    state = dict(sol)
    state["LocalSplitU"] = lsu
    return _tile_infos(state)


def test_only_the_consumed_k_grids_are_split(_gp_gfx950, gfx950_iim, assembler):
    """LocalSplitU=L gives each group 1/L of the K it multiplies -- and no less
    of the K the workgroup fetches.

    Both halves matter. If the fetch-side grids shrank too, the groups would
    each fetch their own slice and the workgroup would cover 1/L of the tile;
    if the MMA-side grids did not shrink, every group would redo the whole K
    and the epilogue would sum L copies of the same product.

    Compared against LSU=1 at the *same* DepthU, so the only difference between
    the two arms is the split itself.
    """
    one = _tile_info_at(gfx950_iim, assembler, 512, 1)
    two = _tile_info_at(gfx950_iim, assembler, 512, 2)

    for tc in ("A", "B"):
        # Consumed K halves...
        assert two[tc].localMMATileGrid[1] * 2 == one[tc].localMMATileGrid[1]
        assert two[tc].lrLocalSubtileGrid[1] * 2 == one[tc].lrLocalSubtileGrid[1]
        # ...fetched K does not...
        assert two[tc].depthU == one[tc].depthU
        assert two[tc].globalMMATileGrid[1] == one[tc].globalMMATileGrid[1]
        assert two[tc].globalSubtileGrid[1] == one[tc].globalSubtileGrid[1]
        assert two[tc].localSubtileGrid[1] == one[tc].localSubtileGrid[1]
        # ...and the free dim, which LocalSplitU does not partition, does not.
        assert two[tc].localMMATileGrid[0] == one[tc].localMMATileGrid[0]
        assert two[tc].globalMMATileGrid[0] == one[tc].globalMMATileGrid[0]


def test_lsu_groups_are_extra_waves_on_the_fetch(_gp_gfx950, gfx950_iim, assembler):
    """numWaves counts the groups, so the cooperative-spread planner sees them.

    This is what makes one fetch cover the whole tile: the planner treats the
    groups as other-axis waves and hands each a share of the strip. Leaving
    them out would have the group-0 waves fetch the whole tile alone while the
    rest idled.
    """
    one = _tile_info_at(gfx950_iim, assembler, 512, 1)
    two = _tile_info_at(gfx950_iim, assembler, 512, 2)

    for tc in ("A", "B"):
        assert two[tc].numWaves == one[tc].numWaves * 2


def test_global_pointer_advance_stays_whole_loop(_gp_gfx950, gfx950_iim, assembler):
    """The SRD advance is one whole DepthU, split or not.

    One loop iteration fetches the whole tile however many groups then consume
    it, so the advance must not shrink with LocalSplitU -- if it did, iteration
    n+1 would re-read K that iteration n already fetched.
    """
    one = _tile_info_at(gfx950_iim, assembler, 512, 1)
    two = _tile_info_at(gfx950_iim, assembler, 512, 2)

    for tc in ("A", "B"):
        assert one[tc].loopDepthUBytes == one[tc].depthUBytes
        assert two[tc].loopDepthUBytes == two[tc].depthUBytes
        assert two[tc].loopDepthUBytes == one[tc].loopDepthUBytes


def test_subiterk_bytes_are_unchanged_by_the_split(_gp_gfx950, gfx950_iim, assembler):
    """A K window is the same size in either arm.

    subIterKBytes divides the fetched K extent by the fetched window count, and
    LocalSplitU moves neither. It is the unit the LDS swizzle and the GR block
    size are built on, so a change here would silently relayout LDS rather than
    split the work.
    """
    one = _tile_info_at(gfx950_iim, assembler, 512, 1)
    two = _tile_info_at(gfx950_iim, assembler, 512, 2)

    for tc in ("A", "B"):
        assert two[tc].depthUBytes == one[tc].depthUBytes
        assert two[tc].localSubtileGrid[1] == one[tc].localSubtileGrid[1]
        assert two[tc].subIterKBytes == one[tc].subIterKBytes


def test_lds_footprint_does_not_grow_with_localsplitu(
        _gp_gfx950, gfx950_iim, assembler):
    """The groups share one region; only where they read in it differs.

    The region spans the loop's whole DepthU either way, so LocalSplitU is free
    in LDS -- which is the whole reason these solutions fit the device. The
    group stride is the slice a group reads, and L of them must tile the region
    exactly, or a group reads K that another group also read.
    """
    from tensilelite.Components.Subtile.SubtileLdsLayout import (
        subtileGroupStride, subtileRegionSize,
    )

    one = _tile_info_at(gfx950_iim, assembler, 512, 1)
    two = _tile_info_at(gfx950_iim, assembler, 512, 2)
    # gfx950: 64 banks x 4 bytes.
    lds_row_bank_size = 64 * 4
    macro_tiles = {"A": 64, "B": 128}

    for tc in ("A", "B"):
        region_one = subtileRegionSize(one[tc], macro_tiles[tc], lds_row_bank_size)
        region_two = subtileRegionSize(two[tc], macro_tiles[tc], lds_row_bank_size)
        assert region_two == region_one

        assert subtileGroupStride(one[tc]) == 0  # nothing to displace unsplit
        stride = subtileGroupStride(two[tc])
        assert 0 < stride <= region_two // 2
