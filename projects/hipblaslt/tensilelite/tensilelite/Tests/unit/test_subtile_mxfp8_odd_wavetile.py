# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Odd MIWaveTile for the mxfp8 subtile path (gfx950).

MX scales are host-pre-swizzled in 32-row groups, two 16-row MMA tiles per
group, and the scale local read packs 2 tiles in M x 2 in K per VGPR
(MXScaleLRGeometry.subtileShape = (2, 2)).  An even MIWaveTile keeps every wave
and workgroup on a group boundary, so the tile pair sharing a dword is fixed at
compile time.  With an odd MIWaveTile a wave or workgroup can start in the
second half of a group; mxfp8 reads the aligned group dwords and resolves that
runtime start parity with one of two schemes (SubtileScaleEmit.oddScaleScheme;
their structure is pinned in test_subtile_mxfp8_odd_scale_modes.py).

These tests pin the contract:
  * odd MIWaveTile mxfp8 solutions VALIDATE on the dual-period path (DU128,
    PGR2): 16-wide, 48/80-wide single-wave, multi-wave, and both dims odd.
  * single-data-DU odd tiles ALSO validate off that path (DU256, single-period
    scale emit); a tile whose data global read would start a wave mid-load
    stays rejected there.
  * a small even tile like [2,2] still does not take dual-period at DU128.
  * an even dimension keeps its pair-per-register scale reads.
"""

import pytest

from subtile_mxfp8_odd_test_helpers import (
    BOTH_PATHS as _BOTH_PATHS, DUAL_PERIOD as _DU128, emit as _emit, make_params as _make_params, solve as _solve)

pytestmark = pytest.mark.unit


# MIWaveTile [M, N] encoded at mi[5], mi[6]; MIWaveGroup at mi[7], mi[8].
# MacroTile = 16 * MIWaveTile * MIWaveGroup.
_SKINNY_M    = [16, 16, 128, 1, 1, 1, 4, 1, 4]  # MT16x256  16-wide M
_SKINNY_N    = [16, 16, 128, 1, 1, 4, 1, 4, 1]  # MT256x16  16-wide N
_ODD_M3      = [16, 16, 128, 1, 1, 3, 4, 1, 1]  # MT48x64   one wave, 3 tiles
_ODD_M5_1W   = [16, 16, 128, 1, 1, 5, 4, 1, 2]  # MT80x128  one wave in M, 5 tiles
_ODD_M5_2W   = [16, 16, 128, 1, 1, 5, 4, 2, 2]  # MT160x128 two waves in M, 5 tiles each
_ODD_N5_2W   = [16, 16, 128, 1, 1, 4, 5, 2, 2]  # MT128x160 two waves in N
_BOTH_ODD    = [16, 16, 128, 1, 1, 3, 3, 1, 1]  # MT48x48   both odd, one wave
_BOTH_ODD_2W = [16, 16, 128, 1, 1, 5, 5, 2, 2]  # MT160x160 both odd, 2x2 waves
_SKINNY_MWG  = [16, 16, 128, 1, 1, 1, 4, 2, 2]  # MT32x128  1 tile per wave, two waves in M
_EVEN_SMALL  = [16, 16, 128, 1, 1, 2, 2, 1, 1]  # MT32x32   (even, not partitionable)
_EVEN        = [16, 16, 128, 1, 1, 2, 4, 1, 4]  # MT32x256  (even control)
_SKINNY_SQ   = [16, 16, 128, 1, 1, 1, 1, 1, 1]  # MT16x16   (cannot partition -> not dual-period)
# A's global read covers two strips per load (8 waves) and M has two waves of 5
# strips: wave 1 would start on the second strip of a shared load.
_SHARED_GR   = [16, 16, 128, 1, 1, 5, 4, 2, 4]  # MT160x256

_ODD_SUPPORTED = [_SKINNY_M, _SKINNY_N, _ODD_M3, _ODD_M5_1W, _ODD_M5_2W, _ODD_N5_2W,
                  _BOTH_ODD, _BOTH_ODD_2W, _SKINNY_MWG]


# ---------------------------------------------------------------------------
# Gate: odd MIWaveTile mxfp8 validates and takes the dual-period path.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mi", _ODD_SUPPORTED)
def test_odd_miwavetile_mxfp8_validates(gp_gfx950, gfx950_iim, assembler, mi):
    sol = _solve(gfx950_iim, assembler, mi, **_DU128)
    assert sol.get("Valid") is True, f"odd MIWaveTile mxfp8 rejected: mi={mi}"
    assert sol.get("_DualPeriodMXFP8") is True, f"expected dual-period: mi={mi}"


# ---------------------------------------------------------------------------
# A small even non-partitionable tile falls off dual-period to the DU256
# non-dual-period solution (and must not take dual-period at DU128).
# ---------------------------------------------------------------------------
def test_even_non_partitionable_avoids_dual_period(gp_gfx950, gfx950_iim, assembler):
    sol128 = _solve(gfx950_iim, assembler, _EVEN_SMALL, **_DU128)
    assert sol128.get("_DualPeriodMXFP8") is False
    assert sol128.get("Valid") is False
    sol256 = _solve(gfx950_iim, assembler, _EVEN_SMALL, depth_u=256, PrefetchGlobalRead=2)
    assert sol256.get("Valid") is True and sol256.get("_DualPeriodMXFP8") is False


# ---------------------------------------------------------------------------
# Odd MIWaveTile mxfp8 is also supported off the dual-period path (DU256,
# single-period scale emit) for tiles that resolve to a single data-DU round:
# the scale scheme of the odd dimension is emitted the same way, so they
# validate and run on DU256 instead of being rejected.  (Multi-data-DU tiles at DU256 are a
# separate, pre-existing PGR2 restriction, not an odd-tile limit.)
# ---------------------------------------------------------------------------
_DU256_VALID = [_ODD_M3, _ODD_M5_1W, _BOTH_ODD, _SKINNY_MWG, _SKINNY_SQ]


@pytest.mark.parametrize("mi", _DU256_VALID)
def test_odd_valid_off_dual_period(gp_gfx950, gfx950_iim, assembler, mi):
    sol = _solve(gfx950_iim, assembler, mi, depth_u=256, PrefetchGlobalRead=2)
    assert sol.get("Valid") is True, f"odd MIWaveTile should validate at DU256: mi={mi}"
    assert sol.get("_DualPeriodMXFP8") is False, f"DU256 is the single-period path: mi={mi}"


# ---------------------------------------------------------------------------
# Unsupported configs must be REJECTED (not emitted as a wrong kernel):
#  - 16x16: cannot partition, so it is not dual-period at DU128,
#  - a wave that would start on the second strip of a shared data global read
#    (wrong results on GPU, also with unit scales) -- rejected on both paths.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mi", [_SKINNY_SQ, _SHARED_GR])
def test_unsupported_odd_rejected(gp_gfx950, gfx950_iim, assembler, mi):
    sol = _solve(gfx950_iim, assembler, mi, **_DU128)
    assert sol.get("Valid") is False, f"unsupported config must be rejected: mi={mi}"


@pytest.mark.parametrize("mi", [_EVEN_SMALL, _SKINNY_SQ, [16, 16, 128, 1, 1, 1, 2, 1, 1], [16, 16, 128, 1, 1, 2, 1, 1, 1]])
def test_tile_that_cannot_partition_names_the_reason_at_depthu_128(gp_gfx950, gfx950_iim, assembler, capsys, mi):
    """Not "DepthU has to be a multiple of 256": the tile has no dimension to split, which the dual-period path needs."""
    from tensilelite.SolutionStructs.Solution import Solution
    sol = Solution(_make_params(gfx950_iim, mi, 128, PrefetchGlobalRead=2), True, True, False, assembler, gfx950_iim)
    assert sol.get("Valid") is False
    out = capsys.readouterr().out
    assert ("mxfp8 at DepthU=128 needs a dimension of at least 3 MFMA tiles per wave to partition (dual-period path), "
            "got MIWaveTile=[%d, %d]; use a DepthU multiple of 256" % (mi[5], mi[6])) in out
    # a DepthU that no path takes keeps the plain reason
    sol = Solution(_make_params(gfx950_iim, mi, 192, PrefetchGlobalRead=2), True, True, False, assembler, gfx950_iim)
    assert sol.get("Valid") is False
    out = capsys.readouterr().out
    assert "support only DepthU multiple of 2 * MatrixInstK * LocalSplitU" in out and "needs a dimension" not in out


@pytest.mark.parametrize("pgr", [0, 1])
@pytest.mark.parametrize("mi", [_ODD_M5_1W, _BOTH_ODD, _BOTH_ODD_2W, _EVEN])
def test_depthu_128_is_the_dual_period_path_only(gp_gfx950, gfx950_iim, assembler, capsys, mi, pgr):
    """The dual-period path is PrefetchGlobalRead 2.  With another prefetch depth a DepthU of 128 is half the unit the
    single-period scale read needs, for an odd tile as for an even one: rejected with that reason, not as a tile that cannot partition."""
    from tensilelite.SolutionStructs.Solution import Solution
    params = _make_params(gfx950_iim, mi, 128, PrefetchGlobalRead=pgr, PrefetchLocalRead=1)
    sol = Solution(params, True, True, False, assembler, gfx950_iim)
    assert sol.get("Valid") is False and sol.get("_DualPeriodMXFP8") is False
    out = capsys.readouterr().out
    assert "support only DepthU multiple of 2 * MatrixInstK * LocalSplitU" in out and "needs a dimension" not in out


def _solve_problem_type(gfx950_iim, assembler, mi, depth_u, problemType, **over):
    """A Solution of the template with other problem-type entries (the MI parameters follow the problem type)."""
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
    params = _make_params(gfx950_iim, mi, depth_u, **over)
    params["ProblemType"] = dict(params["ProblemType"], **problemType)
    params.update(matrixInstructionToMIParameters(mi, params["ISA"], params["WavefrontSize"], params["ProblemType"],
                                                  params["WorkGroup"], gfx950_iim))
    return Solution(params, True, True, False, assembler, gfx950_iim)


# ---------------------------------------------------------------------------
# What reaches the dual-period derivation, and with it the "at least two
# partitions" count: gfx950 mxfp8 TN with scales on both operands, and a
# dimension of at least 3 tiles.  Everything else at DepthU 128 / PGR2 is
# rejected before it, with its own reason.
# ---------------------------------------------------------------------------
_ONE_SIDED = "MX scales on one tensor only (MXBlockA=%d, MXBlockB=%d) are implemented only for gfx1250"
_NO_TLU1 = "No TLU=1 subtile geometry for dtype F8"


@pytest.mark.parametrize("problemType,reason", [
    ({"MXBlockB": 0}, _ONE_SIDED % (32, 0)),
    ({"MXBlockA": 0}, _ONE_SIDED % (0, 32)),
    ({"TransposeA": False}, _NO_TLU1),                          # NN
    ({"TransposeA": False, "TransposeB": True}, _NO_TLU1),      # NT
    ({"TransposeB": True}, _NO_TLU1),                           # TT
])
@pytest.mark.parametrize("mi", [_EVEN_SMALL, _ODD_M3, _EVEN, [16, 16, 128, 1, 1, 2, 4, 1, 1], [16, 16, 128, 1, 1, 4, 2, 1, 1]])
def test_only_mxfp8_tn_with_scales_on_both_operands_is_dual_period(gp_gfx950, gfx950_iim, assembler, capsys,
                                                                   mi, problemType, reason):
    sol = _solve_problem_type(gfx950_iim, assembler, mi, 128, problemType, PrefetchGlobalRead=2)
    assert sol.get("Valid") is False and not sol.get("_DualPeriodMXFP8")
    out = capsys.readouterr().out
    assert reason in out
    assert "dual-period MXFP8 requires at least two normalized partitions" not in out


@pytest.mark.parametrize("waveTile", [[1, 3], [3, 1], [2, 3], [3, 2], [2, 4], [4, 2]])
def test_smallest_tiles_with_a_dimension_to_split_are_dual_period_and_generate(gp_gfx950, gfx950_iim, assembler, capsys, waveTile):
    """One dimension of 3 tiles (odd) or 4 (even) is enough, next to one that cannot be cut: the solution
    validates, passes the partition count and its main loop schedules."""
    mi = [16, 16, 128, 1, 1] + waveTile + [1, 1]
    sol = _solve(gfx950_iim, assembler, mi, **_DU128)
    assert sol.get("Valid") is True and sol.get("_DualPeriodMXFP8") is True, capsys.readouterr().out[-400:]
    _emit(gfx950_iim, assembler, mi, **_DU128)


def _solve_data_type(gfx950_iim, assembler, mi, depth_u, dataType, **over):
    """A Solution of the template with another input data type."""
    return _solve_problem_type(gfx950_iim, assembler, mi, depth_u, {"DataType": dataType}, **over)


_SHARED_GR_REASON = "mxfp8 odd MIWaveTile on tensor A: loadRatioGR="


@pytest.mark.parametrize("mi,depth_u,over", [
    (_SHARED_GR, 128, dict(PrefetchGlobalRead=2)),               # 5 strips per wave against a two-strip load
    (_SHARED_GR, 256, dict(PrefetchGlobalRead=1)),
    ([16, 16, 128, 1, 1, 1, 4, 2, 4], 128, dict(PrefetchGlobalRead=2)),   # one tile per wave: the second wave is the second strip
    ([16, 16, 128, 1, 1, 3, 2, 2, 8], 256, dict(PrefetchGlobalRead=1)),   # 3 strips against a four-strip load
])
def test_shared_gr_rule_rejects_an_odd_strip_count(gp_gfx950, gfx950_iim, assembler, capsys, mi, depth_u, over):
    """The shared-global-read rule: an odd MIWaveTile on several waves whose loads cover more than one strip."""
    sol = _solve_data_type(gfx950_iim, assembler, mi, depth_u, "F8", **over)
    assert sol.get("Valid") is False
    assert _SHARED_GR_REASON in capsys.readouterr().out


@pytest.mark.parametrize("dataType", ["F8", "F4"])
@pytest.mark.parametrize("mi", [
    [16, 16, 128, 1, 1, 2, 2, 2, 8],   # 2 strips per wave against a four-strip load (16 waves)
    [16, 16, 128, 1, 1, 6, 2, 2, 8],   # 6 strips
    [16, 16, 128, 1, 1, 2, 6, 8, 2],   # the same on N / B
    [16, 16, 128, 1, 1, 2, 2, 8, 8],   # an eight-strip load
    [16, 16, 128, 1, 1, 2, 4, 2, 4],   # controls: a strip count the load ratio divides
    [16, 16, 128, 1, 1, 4, 2, 2, 8],
])
def test_shared_gr_rule_is_for_odd_miwavetile_only(gp_gfx950, gfx950_iim, assembler, capsys, mi, dataType):
    """An even strip count that the load ratio does not divide is not the rule's case (MXFP8 and MXFP4): such tiles validate, as without the rule, unless they overflow the LDS."""
    sol = _solve_data_type(gfx950_iim, assembler, mi, 256, dataType, PrefetchGlobalRead=1)
    out = capsys.readouterr().out
    assert "odd MIWaveTile on tensor" not in out
    # The exact LDS count (not the shared-GR rule) rejects the largest of these tiles.
    assert sol.get("Valid") is True or "bytes of LDS" in out, out[-400:]


@pytest.mark.parametrize("dataTypes,mxBlocks,admitted", [
    (("F8", "F8"), (32, 32), (True, True)),       # mxfp8: both scale dimensions
    (("F8", "F8"), (32, 0), (True, False)),       # one-sided MX: not the side without scales
    (("F8", "F8"), (0, 32), (False, True)),
    (("F4", "F4"), (32, 32), (False, False)),     # fp4 stays even
    (("F4", "F8"), (32, 32), (False, False)),     # and so does a mixed problem
    (("F8", "F4"), (32, 32), (False, False)),
])
def test_odd_miwavetile_is_admitted_on_mxfp8_scale_dimensions_only(dataTypes, mxBlocks, admitted):
    """The even rule is relaxed where the odd scale schemes apply (and where oddScaleSchemeRefusal is asked), nowhere else."""
    from tensilelite.Common.DataType import DataType
    from tensilelite.Components.Subtile.SubtileScaleEmit import isOddScaleDim
    from tensilelite.SolutionStructs.Solution import mxOddWaveTileAdmitted
    state = {"UseSubtileImpl": True, "MIWaveTile": [3, 3],
             "ProblemType": {"DataTypeA": DataType(dataTypes[0]), "DataTypeB": DataType(dataTypes[1]),
                             "MXBlockA": mxBlocks[0], "MXBlockB": mxBlocks[1]}}
    assert tuple(mxOddWaveTileAdmitted(state, d) for d in (0, 1)) == admitted
    # an admitted odd dimension is one the scheme predicate is asked about
    assert all(isOddScaleDim(state, d) for d in (0, 1) if admitted[d])


def test_shared_gr_rejected_off_dual_period(gp_gfx950, gfx950_iim, assembler):
    # The data-GR shared-strip limit is independent of the scale path, so the
    # shared-GR tile stays rejected at DU256 as well.
    sol = _solve(gfx950_iim, assembler, _SHARED_GR, depth_u=256, PrefetchGlobalRead=2)
    assert sol.get("Valid") is False, "shared data-GR odd tile must stay rejected at DU256"


# ---------------------------------------------------------------------------
# Codegen: the kernels generate (the structure of the scale schemes is
# checked in test_subtile_mxfp8_odd_scale_modes.py).
# ---------------------------------------------------------------------------
@_BOTH_PATHS
@pytest.mark.parametrize("mi", _ODD_SUPPORTED)
def test_odd_mxfp8_emits(gp_gfx950, gfx950_iim, assembler, mi, path):
    _emit(gfx950_iim, assembler, mi, **path)


@_BOTH_PATHS
def test_even_tile_has_no_start_parity(gp_gfx950, gfx950_iim, assembler, path):
    """An even kernel starts every wave and workgroup on a swizzle-group boundary: no parity register, no byte fix-up."""
    import re
    src = _emit(gfx950_iim, assembler, _EVEN, **path)
    assert "sgprScaleStartParity" not in src
    assert not re.search(r"^v_perm_b32 ", src, re.M)



# ---------------------------------------------------------------------------
# Large odd tile counts on the single-period path.  From 11 tiles up the data
# tiles are partitioned; an odd count gives unequal partitions.  Two things
# must hold: the boundary sits on a multiple of the global-read width (13 by 7
# -> [6, 7]; a boundary at 7 lets partition 1's last two-strip load overwrite
# tile 7 before partition 2 reads it), and the register assignment still
# repeats within the unroll limit (it is retried with idle-register padding).
# ---------------------------------------------------------------------------
_ODD_M13 = [16, 16, 128, 1, 1, 13, 4, 1, 4]  # MT208x256
_ODD_M15 = [16, 16, 128, 1, 1, 15, 4, 1, 4]  # MT240x256
_ODD_N13 = [16, 16, 128, 1, 1, 4, 13, 4, 1]  # MT256x208
_ODD_N15 = [16, 16, 128, 1, 1, 4, 15, 4, 1]  # MT256x240


@pytest.mark.parametrize("mi", [_ODD_M13, _ODD_M15, _ODD_N13, _ODD_N15])
def test_large_odd_tile_count_emits_single_period(gp_gfx950, gfx950_iim, assembler, mi):
    _emit(gfx950_iim, assembler, mi, depth_u=256, PrefetchGlobalRead=1, PrefetchLocalRead=1)
