# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DirectToVgprA gate on the subtile path: the accepted subset and one reason per refused feature."""

import pytest

from subtile_mxfp8_odd_test_helpers import make_params
from tensilelite.Common.DataType import DataType
from tensilelite.SolutionStructs.Solution import Solution, subtileDirectToVgprRefusal

pytestmark = pytest.mark.unit

# MT64x32: 2x2 MFMA tiles per wave, two waves along M.
_M1_MI = [16, 16, 128, 1, 1, 2, 2, 2, 1]

_DTVB = "UseSubtileImpl=1 DirectToVgprB is not supported"
_GFX950 = "UseSubtileImpl=1 DirectToVgprA is implemented for gfx950 only"
_MXFP8 = "UseSubtileImpl=1 DirectToVgprA requires MXFP8"
_TN = "UseSubtileImpl=1 DirectToVgprA requires a TN layout"
_SWIZZLE = "UseSubtileImpl=1 DirectToVgprA requires SwizzleTensorA"
_MI = "UseSubtileImpl=1 DirectToVgprA requires the 16x16x128 matrix instruction"
_DEPTHU = "UseSubtileImpl=1 DirectToVgprA requires DepthU 256, 512 or 1024"
_MULTI_DU = "UseSubtileImpl=1 DirectToVgprA requires a single DepthU per K iteration"
_PGR = "UseSubtileImpl=1 DirectToVgprA requires PrefetchGlobalRead 1, 2 or 3"
_PLR = "UseSubtileImpl=1 DirectToVgprA requires PrefetchLocalRead 1, 2 or 3"
_DUAL_PERIOD = "UseSubtileImpl=1 DirectToVgprA is not supported with the dual-period MXFP8 schedule"
_PAP = "UseSubtileImpl=1 DirectToVgprA is not supported with PrefetchAcrossPersistent"
_POW2_WAVES = "UseSubtileImpl=1 DirectToVgprA requires a power-of-two number of waves along M"
_DYNAMIC_SK = "UseSubtileImpl=1 DirectToVgprA supports only the static-grid StreamK (StreamK 3)"
_LSU = "UseSubtileImpl=1 DirectToVgprA is not supported with LocalSplitU>1"
_GSU = "UseSubtileImpl=1 DirectToVgprA is not supported with GlobalSplitU!=1"
_ASEM = "UseSubtileImpl=1 DirectToVgprA requires AssertSummationElementMultiple to be a multiple of 128"


def _state(dataType="F8", **overrides):
    dt = DataType(dataType)
    state = {
        "ProblemType": {"SwizzleTensorA": True, "MXBlockA": 32, "MXBlockB": 32, "DataTypeA": dt, "DataTypeB": dt,
                        "TransposeA": True, "TransposeB": False},
        "ISA": (9, 5, 0), "DirectToVgprB": False, "MatrixInstM": 16, "MatrixInstN": 16, "MatrixInstK": 128,
        "DepthU": 256, "PrefetchGlobalRead": 1, "PrefetchLocalRead": 1, "PrefetchAcrossPersistent": 0,
        "MIWaveGroup": [2, 1], "MIWaveTile": [2, 2], "StreamK": 0, "LocalSplitU": 1, "GlobalSplitU": 1,
        "AssertSummationElementMultiple": 256,
    }
    state.update(overrides)
    return state


def _refusal(dualPeriod=False, multiDU=False, **overrides):
    return subtileDirectToVgprRefusal(_state(**overrides), dualPeriod, multiDU)


def _problemType(**overrides):
    problemType = _state()["ProblemType"]
    problemType.update(overrides)
    return problemType


# Each case violates exactly one condition of the accepted configuration.
_REFUSALS = {
    "dtvb": (dict(DirectToVgprB=True), _DTVB),
    "isa": (dict(ISA=(9, 4, 2)), _GFX950),
    "fp4": (dict(dataType="F4"), _MXFP8),
    "no-mx": (dict(ProblemType=_problemType(MXBlockB=0)), _MXFP8),
    "nn": (dict(ProblemType=_problemType(TransposeA=False)), _TN),
    "nt-b": (dict(ProblemType=_problemType(TransposeB=True)), _TN),
    "no-swizzle": (dict(ProblemType=_problemType(SwizzleTensorA=False)), _SWIZZLE),
    "mi-32x32": (dict(MatrixInstM=32, MatrixInstN=32, MatrixInstK=64), _MI),
    "depthu-64": (dict(DepthU=64), _DEPTHU),
    "depthu-128": (dict(DepthU=128), _DEPTHU),
    "depthu-768": (dict(DepthU=768), _DEPTHU),
    "depthu-2048": (dict(DepthU=2048), _DEPTHU),
    "multi-du": (dict(multiDU=True), _MULTI_DU),
    "pgr-0": (dict(PrefetchGlobalRead=0), _PGR),
    "pgr-4": (dict(PrefetchGlobalRead=4), _PGR),
    "plr-0": (dict(PrefetchLocalRead=0), _PLR),
    "plr-4": (dict(PrefetchLocalRead=4), _PLR),
    "dual-period": (dict(dualPeriod=True), _DUAL_PERIOD),
    "pap": (dict(PrefetchAcrossPersistent=1), _PAP),
    "pap-derived": (dict(_PrefetchAcrossPersistentEnabled=True), _PAP),
    "waves-m-3": (dict(MIWaveGroup=[3, 1]), _POW2_WAVES),
    "waves-m-3-with-n-waves": (dict(MIWaveGroup=[3, 2]), _POW2_WAVES),
    "streamk-dynamic": (dict(StreamK=4), _DYNAMIC_SK),
    "streamk-hybrid": (dict(StreamK=5), _DYNAMIC_SK),
    "local-split-u": (dict(LocalSplitU=2), _LSU),
    "gsu-2": (dict(GlobalSplitU=2), _GSU),
    "gsu-0": (dict(GlobalSplitU=0), _GSU),
    "streamk-dynamic-tps": (dict(TileProcessingStrategy="StreamK", WorkAssignment="DynamicWorkQueue"), _DYNAMIC_SK),
    "asem-64": (dict(AssertSummationElementMultiple=64), _ASEM),
    "asem-192": (dict(AssertSummationElementMultiple=192), _ASEM),
    "asem-1": (dict(AssertSummationElementMultiple=1), _ASEM),
}


@pytest.mark.parametrize("name", list(_REFUSALS))
def test_each_unsupported_feature_has_its_own_reason(name):
    overrides, reason = _REFUSALS[name]
    assert _refusal(**overrides).startswith(reason)


def test_accepted_configuration():
    assert _refusal() is None


@pytest.mark.parametrize("depthU", [256, 512, 1024])
def test_depthu_256_512_and_1024_are_accepted(depthU):
    assert _refusal(DepthU=depthU) is None


def test_depthu_128_is_only_the_dual_period_schedule_which_is_refused():
    # Non-dual-period MXFP8 needs DepthU % 256 == 0, so 128 is reachable only as the dual-period schedule.
    assert _refusal(DepthU=128).startswith(_DEPTHU)
    assert _refusal(DepthU=128, dualPeriod=True).startswith(_DUAL_PERIOD)


@pytest.mark.parametrize("waveM", [1, 2, 4])
@pytest.mark.parametrize("tileM", [1, 2, 3, 4, 5])
def test_any_tile_count_and_power_of_two_waves_are_accepted(waveM, tileM):
    assert _refusal(MIWaveGroup=[waveM, 1], MIWaveTile=[tileM, 2]) is None


# Waves along N at the same M position load the same A rows, so any N wave count is accepted.
@pytest.mark.parametrize("waveM", [1, 2, 4])
@pytest.mark.parametrize("waveN", [2, 3, 4])
def test_waves_along_n_are_accepted(waveM, waveN):
    assert _refusal(MIWaveGroup=[waveM, waveN]) is None


@pytest.mark.parametrize("tiles", [[1, 2], [2, 2], [3, 2], [5, 2], [7, 2], [2, 3], [2, 5]])
def test_the_dual_period_schedule_is_refused_whatever_the_tile_count(tiles):
    assert _refusal(dualPeriod=True, MIWaveTile=tiles).startswith(_DUAL_PERIOD)


def test_e5m2_is_accepted():
    assert _refusal(dataType="B8") is None


@pytest.mark.parametrize("asem", [128, 256, 512])
def test_asem_that_is_a_multiple_of_the_matrix_instruction_k_is_accepted(asem):
    # A multiple of 128 that is not one of DepthU leaves a K tail of one or more whole 128-K windows.
    assert _refusal(AssertSummationElementMultiple=asem) is None


@pytest.mark.parametrize("overrides", [
    dict(StreamK=3),
    dict(StreamK=3, GlobalSplitU=0),
    dict(TileProcessingStrategy="StreamK", WorkAssignment="StaticGrid", GlobalSplitU=0),
    dict(TileProcessingStrategy="DataParallel", WorkAssignment="StaticGrid", GlobalSplitU=0),
    dict(StaggerU=4),
], ids=["streamk-3", "streamk-3-gsu-0", "tps-streamk-static", "tps-data-parallel", "stagger-u"])
def test_static_grid_persistent_kernels_and_stagger_u_are_accepted(overrides):
    assert _refusal(**overrides) is None


def test_reasons_are_reported_in_a_fixed_order():
    # Each step fixes the leading fault; the next reason in the order must surface.
    args = dict(DirectToVgprB=True, ISA=(9, 4, 2), ProblemType=_problemType(MXBlockB=0, TransposeA=False),
                MatrixInstK=64, DepthU=128, PrefetchGlobalRead=0, PrefetchLocalRead=0,
                PrefetchAcrossPersistent=1, MIWaveGroup=[3, 2], MIWaveTile=[3, 2], StreamK=0, LocalSplitU=2,
                GlobalSplitU=2, AssertSummationElementMultiple=64, dualPeriod=True, multiDU=True)
    fixes = [
        (_DTVB, dict(DirectToVgprB=False)),
        (_GFX950, dict(ISA=(9, 5, 0))),
        (_MXFP8, dict(ProblemType=_problemType(TransposeA=False))),
        (_TN, dict(ProblemType=_problemType())),
        (_MI, dict(MatrixInstK=128)),
        (_DUAL_PERIOD, dict(dualPeriod=False)),
        (_DEPTHU, dict(DepthU=256)),
        (_MULTI_DU, dict(multiDU=False)),
        (_PGR, dict(PrefetchGlobalRead=1)),
        (_PLR, dict(PrefetchLocalRead=1)),
        (_PAP, dict(PrefetchAcrossPersistent=0)),
        (_POW2_WAVES, dict(MIWaveGroup=[2, 2])),
        (_LSU, dict(LocalSplitU=1)),
        # A persistent kernel resolves GlobalSplitU to 0 itself, so it skips the GlobalSplitU reason.
        (_GSU, dict(GlobalSplitU=1, StreamK=4)),
        (_DYNAMIC_SK, dict(StreamK=3)),
        (_ASEM, dict(AssertSummationElementMultiple=128)),
    ]
    for reason, fix in fixes:
        assert _refusal(**args).startswith(reason)
        args.update(fix)
    assert _refusal(**args) is None


def dtvaParams(gfx950_iim, scale2D=False, **over):
    """Parameters of the accepted configuration: MT64x32x256 pre-shuffled MXFP8, PGR 1, PLR 1, no K tail by default."""
    over = dict(dict(PrefetchGlobalRead=1, PrefetchLocalRead=1, AssertSummationElementMultiple=256,
                     DirectToVgprA=True, GlobalReadVectorWidthA=16, LocalReadVectorWidth=32), **over)
    params = make_params(gfx950_iim, over.pop("mi", _M1_MI), over.pop("depthU", 256), **over)
    params["ProblemType"]["SwizzleTensorA"] = True
    if "TileProcessingStrategy" in params:
        # The legacy StreamK key would conflict with the explicit strategy.
        del params["StreamK"]
    if scale2D:
        params["ProblemType"]["MXBlockA"] = [32, 32]
    return params


def _solve(gfx950_iim, assembler, capsys, scale2D=False, **over):
    params = dtvaParams(gfx950_iim, scale2D, **over)
    capsys.readouterr()
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    return sol, capsys.readouterr().out


@pytest.mark.parametrize("scale2D", [False, True], ids=["scale-1001", "scale-1020"])
def test_accepted_configuration_is_valid(gp_gfx950, gfx950_iim, assembler, capsys, scale2D):
    sol, out = _solve(gfx950_iim, assembler, capsys, scale2D)
    assert sol["Valid"], out
    assert (sol["MacroTile0"], sol["MacroTile1"]) == (64, 32)
    assert sol["DirectToVgprA"] is True
    assert sol["DirectToVgprMXSA"] is False
    assert not sol["DirectToLdsA"]
    assert sol["DirectToLdsB"] and sol["DirectToLdsMXSA"] and sol["DirectToLdsMXSB"]
    assert sol["DirectToLds"]


@pytest.mark.parametrize("scale2D", [False, True], ids=["scale-1001", "scale-1020"])
@pytest.mark.parametrize("mi, macroTile", [
    ([16, 16, 128, 1, 1, 2, 2, 4, 1], (128, 32)),
    ([16, 16, 128, 1, 1, 2, 4, 4, 1], (128, 64)),
], ids=["MT128x32", "MT128x64"])
def test_larger_tiles_along_m_are_valid(gp_gfx950, gfx950_iim, assembler, capsys, scale2D, mi, macroTile):
    sol, out = _solve(gfx950_iim, assembler, capsys, scale2D, mi=mi)
    assert sol["Valid"], out
    assert (sol["MacroTile0"], sol["MacroTile1"]) == macroTile
    assert sol["DirectToVgprA"] is True


@pytest.mark.parametrize("scale2D", [False, True], ids=["scale-1001", "scale-1020"])
@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_every_prefetch_depth_picks_the_same_direct_to_lds_tensors(gp_gfx950, gfx950_iim, assembler, capsys, pgr, scale2D):
    sol, out = _solve(gfx950_iim, assembler, capsys, scale2D, PrefetchGlobalRead=pgr)
    assert sol["Valid"], out
    assert not sol["DirectToLdsA"]
    assert sol["DirectToLdsB"] and sol["DirectToLdsMXSA"] and sol["DirectToLdsMXSB"]
    # The common SGPR swap (DirectToLds == 1) needs two buffers and a DirectToLds A, so DirectToVgprA kernels never take it.
    assert sol["DirectToLds"] == 3


def test_pgr3_adds_a_third_lds_buffer_of_b_and_the_scales_only(gp_gfx950, gfx950_iim, assembler, capsys):
    two, out = _solve(gfx950_iim, assembler, capsys, PrefetchGlobalRead=2)
    three, out = _solve(gfx950_iim, assembler, capsys, PrefetchGlobalRead=3)
    assert three["Valid"], out
    assert (two["NumLdsBlk"], three["NumLdsBlk"]) == (2, 3)
    # A has no LDS region at any depth, so a buffer holds B and the scales only and has the same size.
    assert three["LdsNumBytes"] * 2 == two["LdsNumBytes"] * 3


# Refusals of the gate that a full solution reaches (the rest is pinned by the cases above).
_SOLUTION_REFUSALS = {
    "dtvb": (dict(DirectToVgprB=True), _DTVB),
    "plr-0": (dict(PrefetchLocalRead=0), _PLR),
    "dual-period": (dict(depthU=128, PrefetchGlobalRead=2, mi=[16, 16, 128, 1, 1, 3, 2, 2, 1]), _DUAL_PERIOD),
    "dual-period-odd-n": (dict(depthU=128, PrefetchGlobalRead=2, mi=[16, 16, 128, 1, 1, 2, 3, 1, 1]), _DUAL_PERIOD),
}


@pytest.mark.parametrize("name", list(_SOLUTION_REFUSALS))
def test_solution_refuses_with_the_reason(gp_gfx950, gfx950_iim, assembler, capsys, name):
    over, reason = _SOLUTION_REFUSALS[name]
    sol, out = _solve(gfx950_iim, assembler, capsys, **over)
    assert sol["Valid"] is False
    assert reason in out


@pytest.mark.parametrize("scale2D", [False, True], ids=["scale-1001", "scale-1020"])
@pytest.mark.parametrize("depthU, pgr", [(512, 1), (512, 2), (1024, 1)])
def test_deeper_depthu_solution_is_valid(gp_gfx950, gfx950_iim, assembler, capsys, scale2D, depthU, pgr):
    sol, out = _solve(gfx950_iim, assembler, capsys, scale2D, depthU=depthU, PrefetchGlobalRead=pgr,
                      AssertSummationElementMultiple=128)
    assert sol["Valid"], out
    assert sol["DepthU"] == depthU
    assert sol["DirectToVgprA"] is True
    assert not sol["DirectToLdsA"]


@pytest.mark.parametrize("scale2D", [False, True], ids=["scale-1001", "scale-1020"])
@pytest.mark.parametrize("mi, macroTile", [
    ([16, 16, 128, 1, 1, 1, 2, 1, 1], (16, 32)),
    ([16, 16, 128, 1, 1, 3, 2, 1, 1], (48, 32)),
    ([16, 16, 128, 1, 1, 3, 2, 2, 1], (96, 32)),
    ([16, 16, 128, 1, 1, 5, 1, 1, 1], (80, 16)),
], ids=["MIWT1x2", "MIWT3x2-1wave", "MIWT3x2-2waves", "MIWT5x1"])
@pytest.mark.parametrize("pgr", [1, 3])
def test_odd_and_single_tiles_along_m_are_valid(gp_gfx950, gfx950_iim, assembler, capsys, scale2D, mi, macroTile, pgr):
    sol, out = _solve(gfx950_iim, assembler, capsys, scale2D, mi=mi, PrefetchGlobalRead=pgr)
    assert sol["Valid"], out
    assert (sol["MacroTile0"], sol["MacroTile1"]) == macroTile
    assert sol["DirectToVgprA"] is True


@pytest.mark.parametrize("scale2D", [False, True], ids=["scale-1001", "scale-1020"])
@pytest.mark.parametrize("mi, macroTile", [
    ([16, 16, 128, 1, 1, 2, 2, 1, 2], (32, 64)),
    ([16, 16, 128, 1, 1, 2, 2, 2, 2], (64, 64)),
    ([16, 16, 128, 1, 1, 2, 2, 4, 2], (128, 64)),
    ([16, 16, 128, 1, 1, 3, 1, 2, 2], (96, 32)),
    ([16, 16, 128, 1, 1, 1, 1, 1, 4], (16, 64)),
], ids=["WG1x2", "WG2x2", "WG4x2", "WG2x2-modtile", "WG1x4"])
def test_waves_along_n_are_valid(gp_gfx950, gfx950_iim, assembler, capsys, scale2D, mi, macroTile):
    sol, out = _solve(gfx950_iim, assembler, capsys, scale2D, mi=mi)
    assert sol["Valid"], out
    assert (sol["MacroTile0"], sol["MacroTile1"]) == macroTile
    assert sol["DirectToVgprA"] is True


def test_direct_to_vgpr_a_skips_the_lds_global_read_checks_of_a(gp_gfx950, gfx950_iim, assembler, capsys):
    # MT16x64 on 1x4 waves: the cooperative LDS global read of A hits the subtile GR K-partition bug, the direct one has none.
    mi = [16, 16, 128, 1, 1, 1, 1, 1, 4]
    sol, out = _solve(gfx950_iim, assembler, capsys, mi=mi)
    assert sol["Valid"], out
    sta, out = _solve(gfx950_iim, assembler, capsys, mi=mi, DirectToVgprA=False)
    assert sta["Valid"] is False
    assert "K-partition bug on tensor A" in out


@pytest.mark.parametrize("asem", [128, 256])
def test_k_tail_solution_is_valid(gp_gfx950, gfx950_iim, assembler, capsys, asem):
    sol, out = _solve(gfx950_iim, assembler, capsys, AssertSummationElementMultiple=asem)
    assert sol["Valid"], out
    assert sol["AssertSummationElementMultiple"] == asem
    assert sol["DirectToVgprA"] is True


def test_solution_with_an_assert_below_the_matrix_instruction_k_is_refused(gp_gfx950, gfx950_iim, assembler, capsys):
    sol, out = _solve(gfx950_iim, assembler, capsys, AssertSummationElementMultiple=64)
    assert sol["Valid"] is False
    assert _ASEM in out


@pytest.mark.parametrize("over", [
    dict(StreamK=3),
    dict(TileProcessingStrategy="StreamK", WorkAssignment="StaticGrid"),
    dict(TileProcessingStrategy="DataParallel", WorkAssignment="StaticGrid"),
], ids=["streamk-3", "tps-streamk", "tps-data-parallel"])
def test_static_grid_persistent_solution_is_valid(gp_gfx950, gfx950_iim, assembler, capsys, over):
    sol, out = _solve(gfx950_iim, assembler, capsys, **over)
    assert sol["Valid"], out
    assert sol["DirectToVgprA"] is True
    assert sol["GlobalSplitU"] == 0


@pytest.mark.parametrize("streamK", [4, 5])
def test_dynamic_and_hybrid_streamk_solutions_are_refused(gp_gfx950, gfx950_iim, assembler, capsys, streamK):
    sol, out = _solve(gfx950_iim, assembler, capsys, StreamK=streamK)
    assert sol["Valid"] is False
    assert _DYNAMIC_SK in out


def test_runtime_stagger_u_is_accepted(gp_gfx950, gfx950_iim, assembler, capsys):
    # The subtile loop has no stagger code (KernelWriter.staggerUCode is off for UseSubtileImpl), so the value is inert.
    sol, out = _solve(gfx950_iim, assembler, capsys, StaggerU=4)
    assert sol["Valid"], out
    assert sol["DirectToVgprA"] is True


def test_solution_without_swizzle_is_refused(gp_gfx950, gfx950_iim, assembler, capsys):
    params = dtvaParams(gfx950_iim)
    params["ProblemType"]["SwizzleTensorA"] = False
    capsys.readouterr()
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol["Valid"] is False
    assert _SWIZZLE in capsys.readouterr().out


def test_solution_without_direct_to_vgpr_a_is_unchanged(gp_gfx950, gfx950_iim, assembler, capsys):
    sol, out = _solve(gfx950_iim, assembler, capsys, DirectToVgprA=False)
    assert sol["Valid"], out
    assert sol["DirectToLdsA"] and sol["DirectToLdsB"] and sol["DirectToLds"] == 1
    assert sol["DirectToVgprMXSA"] is False


@pytest.mark.parametrize("pgr, accepted", [(0, False), (1, True), (2, True), (3, True), (4, False)])
def test_prefetch_global_read_truth_table(pgr, accepted):
    refusal = _refusal(PrefetchGlobalRead=pgr)
    assert (refusal is None) is accepted
    if not accepted:
        assert refusal.startswith(_PGR)


@pytest.mark.parametrize("plr, accepted", [(0, False), (1, True), (2, True), (3, True), (4, False)])
def test_prefetch_local_read_truth_table(plr, accepted):
    refusal = _refusal(PrefetchLocalRead=plr)
    assert (refusal is None) is accepted
    if not accepted:
        assert refusal.startswith(_PLR)


@pytest.mark.parametrize("scale2D", [False, True], ids=["scale-1001", "scale-1020"])
@pytest.mark.parametrize("depthU, plr", [(256, 2), (512, 2), (512, 3)])
def test_deeper_local_read_solution_is_valid(gp_gfx950, gfx950_iim, assembler, capsys, scale2D, depthU, plr):
    # A has no local reads, so the lookahead only deepens B and the scales.
    sol, out = _solve(gfx950_iim, assembler, capsys, scale2D, depthU=depthU, PrefetchLocalRead=plr,
                      PrefetchGlobalRead=2, AssertSummationElementMultiple=128)
    assert sol["Valid"], out
    assert sol["PrefetchLocalRead"] == plr
    assert sol["DirectToVgprA"] is True
    assert not sol["DirectToLdsA"]


_FUSED_STORE = "PostLoopStoreInNll resolved False (this kernel already has the fused store)"


@pytest.mark.parametrize("algorithm, pgr, fuses", [
    ("SingleBuffer", 1, False), ("SingleBuffer", 2, True), ("SingleBuffer", 3, False),
    ("AtomicDest", 1, False), ("AtomicDest", 2, True), ("AtomicDest", 3, False),
    # MultipleBuffer accumulates through a workspace, which the paired store cannot do.
    ("MultipleBuffer", 1, False), ("MultipleBuffer", 2, False), ("MultipleBuffer", 3, False),
])
def test_direct_to_vgpr_a_fuses_the_store_where_the_other_subtile_kernels_do(
        gp_gfx950, gfx950_iim, assembler, capsys, pgr, algorithm, fuses):
    # The fused store is structurally off at PGR 3, and held off MX fp8 at PGR 1; DirectToVgprA adds no hold.
    kwargs = dict(PrefetchGlobalRead=pgr, GlobalSplitUAlgorithm=algorithm, AssertFree0ElementMultiple=16)
    sol, out = _solve(gfx950_iim, assembler, capsys, **kwargs)
    assert sol["Valid"], out
    assert sol["PostLoopStoreInNll"] is fuses
    plain, out = _solve(gfx950_iim, assembler, capsys, DirectToVgprA=False, **kwargs)
    assert plain["Valid"], out
    assert plain["PostLoopStoreInNll"] is fuses


@pytest.mark.parametrize("scale2D", [False, True], ids=["scale-1001", "scale-1020"])
@pytest.mark.parametrize("hasTail", [False, True], ids=["no-tail", "tail"])
def test_the_fused_store_is_kept_with_and_without_a_k_tail(gp_gfx950, gfx950_iim, assembler, capsys, scale2D, hasTail):
    sol, out = _solve(gfx950_iim, assembler, capsys, scale2D, PrefetchGlobalRead=2,
                      GlobalSplitUAlgorithm="SingleBuffer", AssertFree0ElementMultiple=16,
                      AssertSummationElementMultiple=128 if hasTail else 256)
    assert sol["Valid"], out
    assert sol["PostLoopStoreInNll"] is True
    assert sol["NoTailLoop"] is not hasTail


def test_asking_for_no_fused_store_is_honored(gp_gfx950, gfx950_iim, assembler, capsys):
    sol, out = _solve(gfx950_iim, assembler, capsys, PrefetchGlobalRead=2, GlobalSplitUAlgorithm="SingleBuffer",
                      AssertFree0ElementMultiple=16, PostLoopStoreInNll=False)
    assert sol["Valid"], out
    assert sol["PostLoopStoreInNll"] is False


@pytest.mark.parametrize("plsin", [True, False], ids=["fused", "not-fused"])
def test_direct_store_epilogue_composes_with_direct_to_vgpr_a_as_it_does_without_it(
        gp_gfx950, gfx950_iim, assembler, capsys, plsin):
    # PostLoopStoreInNll is resolved before DirectStoreEpilogue is judged, so a fused kernel refuses the direct
    # store for that reason and an unfused one is judged on the same limits as a kernel that loads A through LDS.
    kwargs = dict(PrefetchGlobalRead=2, GlobalSplitUAlgorithm="SingleBuffer", AssertFree0ElementMultiple=16,
                  PostLoopStoreInNll=plsin)
    dtva, out = _solve(gfx950_iim, assembler, capsys, **kwargs)
    assert dtva["Valid"], out
    plain, out = _solve(gfx950_iim, assembler, capsys, DirectToVgprA=False, **kwargs)
    assert plain["Valid"], out
    assert dtva["PostLoopStoreInNll"] is plain["PostLoopStoreInNll"] is plsin
    unmet = Solution.directStoreEpilogueUnmet(dtva)
    assert unmet == Solution.directStoreEpilogueUnmet(plain)
    assert (_FUSED_STORE in unmet) is plsin


@pytest.mark.parametrize("algorithm", ["SingleBuffer", "AtomicDest"])
def test_other_subtile_kernels_still_fuse_the_store_at_pgr2(gp_gfx950, gfx950_iim, assembler, capsys, algorithm):
    sol, out = _solve(gfx950_iim, assembler, capsys, DirectToVgprA=False, PrefetchGlobalRead=2,
                      GlobalSplitUAlgorithm=algorithm, AssertFree0ElementMultiple=16)
    assert sol["Valid"], out
    assert sol["PostLoopStoreInNll"] is True
