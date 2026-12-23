# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Solution-validation guards for ``ProblemType["FusedA2A"]``.

The fused GEMM + all-to-all store path is only correct inside a narrow window,
so ``Solution.assignDerivedParameters`` rejects every configuration outside it
(gfx94x/gfx95x/gfx1250 ISA, A2AGemm on gfx1250 with TDM loads, bf16 D, ``StreamK=0``, ``MacroTile0/1`` in {128, 256},
``GlobalSplitU=1``). The end-to-end proof of the path itself needs four GPUs and
cannot run in CI; these tests are the CPU-only unit coverage of the guard block,
in the same shape as ``test_halfplr_streamk_rejects``.

Each negative test flips exactly one knob off a known-good base and asserts the
*specific* diagnostic, so a config that happened to be rejected earlier for an
unrelated reason fails rather than passing vacuously. The positive test pins the
accept path (and the ``SupportUserGSU`` clear that follows it), without which the
guards below would be vacuously satisfied.

The base is the gfx950 fused config (``Tests/common/comm/gfx950/fused_a2a.yaml``)
retargeted to gfx942: bf16 TN GEMM, ``MatrixInstruction`` [16, 16, 32, 1, 1, 4, 4,
2, 2] (MT 128x128, the other tile size the guard admits), DepthU 32, PGR 2,
PLR 0, SIA 3, StreamK 0. gfx942 is used rather than gfx950 because it is the ISA
the coverage lane's container targets, and (9, 4) is on the supported side of the
ISA guard. The yaml's MT 256x256 + DepthU 64 + DirectToLds combination is
gfx950-only (gfx942 rejects b128 DirectToLds, and the 256x256 tile overruns the
64 KiB LDS budget), so the base is shrunk to the smaller admitted tile; the guard
under test does not distinguish them.
"""

import copy

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


# Snapshot the pristine process-global defaultSolution at import time; sibling
# unit tests mutate it in place, which breaks Solution construction in an
# order-dependent way. Same guard as test_halfplr_streamk_rejects.
_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))

_ARCH = "gfx942"

# MT 128x128: MIWaveTile [4, 4] x MatrixInstM/N 16 x MIWaveGroup [2, 2].
_MI_MT128 = [16, 16, 32, 1, 1, 4, 4, 2, 2]
# MIWaveTile0 = 2 -> MacroTile0 = 2 * 16 * 2 = 64, outside {128, 256}.
_MI_MT64 = [16, 16, 32, 1, 1, 2, 4, 2, 2]
# MIWaveTile1 = 2 -> MacroTile1 = 64.
_MI_MT1_64 = [16, 16, 32, 1, 1, 4, 2, 2, 2]


# ---------------------------------------------------------------------------
# Module-scoped toolchain fixtures (real gfx942 caps + assembler).
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def _gp_gfx942(gfx942_iim):
    """Assign process-global parameters for gfx942; restore after module."""
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved_gp = copy.deepcopy(dict(globalParameters))
    saved_vp = copy.deepcopy(dict(validParameters))
    saved_ds = copy.deepcopy(dict(defaultSolution))
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, gfx942_iim)
    yield
    globalParameters.clear()
    globalParameters.update(saved_gp)
    validParameters.clear()
    validParameters.update(saved_vp)
    defaultSolution.clear()
    defaultSolution.update(saved_ds)


# ---------------------------------------------------------------------------
# Base solution: the fused_a2a.yaml fork permutation, retargeted to gfx942.
# ---------------------------------------------------------------------------
def _make_params(iim, arch=_ARCH, mi=None, mode="GemmA2A", **overrides):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa(arch)
    if mi is None:
        mi = list(_MI_MT128)

    pt = overrides.pop("ProblemType", {})
    problem_type = {
        "OperationType": "GEMM",
        "DataType": "b",
        "DestDataType": "b",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": True,
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
        "FusedA2A": mode,
    }
    problem_type.update(pt)

    params = {
        "ProblemType": problem_type,
        # Seeded, not omitted: an omitted key aliases the process-global
        # defaultInternalSupportParams, which earlier StreamK solutions mutate.
        "InternalSupportParams": {"SupportUserGSU": True},
        "ISA": isa,
        "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1],   # only [2] is consumed; [0]/[1] are derived.
        "WavefrontSize": 64,
        "DepthU": 32,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 0,
        "ScheduleIterAlg": 3,
        "StaggerU": 0,
        "TileProcessingStrategy": "None",
        "GlobalSplitU": 1,
        "WorkGroupMapping": 1,
        "MIArchVgpr": False,
        "UseSubtileImpl": False,
    }
    params.update(overrides)

    mi_params = matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], iim
    )
    params.update(mi_params)
    # matrixInstructionToMIParameters writes result["ISA"], so an ISA override has
    # to be re-applied after the merge or it is silently clobbered.
    if "ISA" in overrides:
        params["ISA"] = overrides["ISA"]
    return params


def _derive(iim, assembler, capsys, **overrides):
    """Construct a Solution with reject printing on; return (sol, stdout)."""
    params = _make_params(iim, **overrides)
    sol = Solution(params, False, True, False, assembler, iim)
    return sol, capsys.readouterr().out


# ---------------------------------------------------------------------------
# Positive: the fused config is accepted, and clears SupportUserGSU.
# ---------------------------------------------------------------------------
def test_fused_a2a_base_is_accepted(_gp_gfx942, gfx942_iim, assembler, capsys):
    """FusedA2A=GemmA2A on gfx942, bf16 D, StreamK=0, MT 128x128, GSU=1 is valid.

    Without this the negative tests below could all pass on a base that was
    rejected for an unrelated reason.
    """
    sol, out = _derive(gfx942_iim, assembler, capsys)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert (sol["MacroTile0"], sol["MacroTile1"]) == (128, 128)
    # The last-work-group DRAIN election counts work-groups, so a caller must not
    # be able to change GSU at runtime.
    assert sol["InternalSupportParams"]["SupportUserGSU"] is False


def test_fused_a2a_off_leaves_user_gsu_alone(_gp_gfx942, gfx942_iim, assembler, capsys):
    """Control: with the flag off the guard block does not run at all, so the
    same solution keeps the default SupportUserGSU. This is what makes the
    ``FusedA2A=Disabled`` default a no-op for every shipping solution."""
    sol, out = _derive(
        gfx942_iim, assembler, capsys, ProblemType={"FusedA2A": "Disabled"}
    )
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["InternalSupportParams"]["SupportUserGSU"] is True


# ---------------------------------------------------------------------------
# Guard 1: an ISA outside gfx94x/gfx95x/gfx1250 -> rejected.
# ---------------------------------------------------------------------------
def test_fused_a2a_rejects_unsupported_isa(_gp_gfx942, gfx90a_iim, assembler, capsys):
    # gfx90a is a real MFMA target that is neither gfx94x nor gfx95x, so it
    # reaches the guard rather than tripping an earlier MatrixInstruction check.
    sol, out = _derive(gfx90a_iim, assembler, capsys, arch="gfx90a",
                       mi=[16, 16, 16, 1, 1, 4, 4, 2, 2])
    assert sol.get("Valid") is False
    assert "FusedA2A=GemmA2A requires a gfx94x/gfx95x/gfx1250 ISA" in out


# The MT 128x128 fork of Tests/common/comm/gfx1250/gemm_a2a.yaml.
_GFX1250 = {"arch": "gfx1250", "WavefrontSize": 32, "DepthU": 64, "PrefetchLocalRead": 1,
            "ScheduleIterAlg": 4, "TDMInst": 3, "ExpandPointerSwap": False, "1LDSBuffer": 0}


def test_fused_a2a_gfx1250_is_accepted(_gp_gfx942, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **_GFX1250)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert (sol["MacroTile0"], sol["MacroTile1"]) == (128, 128)


@pytest.mark.parametrize("name, value", [("UseSubtileImpl", True), ("CompactLoopStore", True),
                                         ("StoreRemapVectorWidth", 8)])
def test_fused_a2a_gfx1250_rejects_unsupported_stores(_gp_gfx942, gfx1250_iim, assembler, capsys,
                                                      name, value):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **{**_GFX1250, name: value})
    assert sol.get("Valid") is False
    assert "FusedA2A=GemmA2A on gfx1250 does not support %s" % name in out


def test_fused_a2a_gfx1250_resolves_auto_store_remap_to_zero(_gp_gfx942, gfx1250_iim, assembler,
                                                             capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **{**_GFX1250, "StoreRemapVectorWidth": -1})
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["StoreRemapVectorWidth"] == 0


def test_a2a_gemm_gfx1250_is_accepted(_gp_gfx942, gfx1250_iim, assembler, capsys):
    sol, out = _derive(gfx1250_iim, assembler, capsys, mode="A2AGemm", **_GFX1250)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["InternalSupportParams"]["SupportUserGSU"] is False


@pytest.mark.parametrize("pgr", [0, 1, 2])
def test_a2a_gemm_gfx1250_accepts_pgr_with_default_eps(_gp_gfx942, gfx1250_iim, assembler, capsys,
                                                       pgr):
    params = {k: v for k, v in _GFX1250.items() if k != "ExpandPointerSwap"}
    sol, out = _derive(gfx1250_iim, assembler, capsys, mode="A2AGemm", PrefetchGlobalRead=pgr,
                       **params)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert not sol["ExpandPointerSwap"]


@pytest.mark.parametrize("overrides", [
    {"ClusterDim": [2, 1]},
    {"ClusterDim": [2, 4], "PrefetchGlobalRead": 2},
    {"ClusterAIDMapping": -2},
])
def test_a2a_gemm_gfx1250_accepts_cluster(_gp_gfx942, gfx1250_iim, assembler, capsys, overrides):
    sol, out = _derive(gfx1250_iim, assembler, capsys, mode="A2AGemm",
                       **{**_GFX1250, **overrides})
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["ClusterDim"] == overrides.get("ClusterDim", [1, 1])


@pytest.mark.parametrize("gl2", [0, 1, 2])
@pytest.mark.parametrize("saddr", [True, False])
def test_a2a_gemm_gfx1250_prefetch_gl2_forces_saddr(_gp_gfx942, gfx1250_iim, assembler, capsys,
                                                    gl2, saddr):
    sol, out = _derive(gfx1250_iim, assembler, capsys, mode="A2AGemm", PrefetchGL2=gl2,
                       PrefetchGL2SAddr=saddr, **_GFX1250)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["PrefetchGL2"] == gl2
    assert sol["PrefetchGL2SAddr"] is (gl2 != 0)


@pytest.mark.parametrize("cluster", [None, [4, 1], [2, 2]])
def test_a2a_gemm_gfx1250_accepts_halfplr(_gp_gfx942, gfx1250_iim, assembler, capsys, cluster):
    overrides = {"HalfPLR": 2, "PrefetchGlobalRead": 2}
    if cluster:
        overrides["ClusterDim"] = cluster
    sol, out = _derive(gfx1250_iim, assembler, capsys, mode="A2AGemm",
                       **{**_GFX1250, **overrides})
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["HalfPLR"] == 2
    assert sol["SuppressNoLoadLoop"] is True


@pytest.mark.parametrize("overrides, msg", [
    ({"A2ASubRounds": 2}, "A2ASubRounds > 1 is not implemented on gfx1250"),
    ({"TDMInst": 0}, "FusedA2A=A2AGemm on gfx1250 requires TDMInst"),
    ({"UseSubtileImpl": True}, "UseSubtileImpl with FusedA2A=A2AGemm is not implemented on gfx1250"),
    ({"HalfPLR": 2, "PrefetchGlobalRead": 1},
     "HalfPLR with FusedA2A=A2AGemm requires PrefetchGlobalRead=2 on gfx1250"),
    ({"TDMSplit": True}, "TDMSplit with FusedA2A=A2AGemm is not implemented on gfx1250"),
    ({"ClusterDim": [2, 2], "ClusterAIDMapping": -2},
     "ClusterAIDMapping with ClusterDim and FusedA2A=A2AGemm is not implemented on gfx1250"),
    ({"ScheduleIterAlg": 2},
     "ScheduleIterAlg 2 and UnrollLoopSwapGlobalReadOrder with FusedA2A=A2AGemm"),
    ({"UnrollLoopSwapGlobalReadOrder": 1},
     "ScheduleIterAlg 2 and UnrollLoopSwapGlobalReadOrder with FusedA2A=A2AGemm"),
])
def test_a2a_gemm_gfx1250_rejects(_gp_gfx942, gfx1250_iim, assembler, capsys, overrides, msg):
    sol, out = _derive(gfx1250_iim, assembler, capsys, mode="A2AGemm",
                       **{**_GFX1250, **overrides})
    assert sol.get("Valid") is False
    assert msg in out


# ---------------------------------------------------------------------------
# Guard 2: non-bf16 D -> rejected (the SDMA descriptor arithmetic folds a
# sizeof(bf16) shift).
# ---------------------------------------------------------------------------
def test_fused_a2a_rejects_non_bf16_d(_gp_gfx942, gfx942_iim, assembler, capsys):
    sol, out = _derive(
        gfx942_iim, assembler, capsys, ProblemType={"DestDataType": "s"}
    )
    assert sol.get("Valid") is False
    assert "FusedA2A=GemmA2A requires a bf16 D" in out


# ---------------------------------------------------------------------------
# Guard 3: StreamK processing -> rejected (the fused path requires
# nonpersistent processing).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("assignment", ["StaticGrid", "DynamicWorkQueue", "Hybrid"])
def test_fused_a2a_rejects_streamk(_gp_gfx942, gfx942_iim, assembler, capsys, assignment):
    sol, out = _derive(gfx942_iim, assembler, capsys,
                       TileProcessingStrategy="StreamK", WorkAssignment=assignment)
    assert sol.get("Valid") is False
    assert "FusedA2A=GemmA2A requires TileProcessingStrategy=None" in out


# ---------------------------------------------------------------------------
# Guard 4: MacroTile0/1 outside {128, 256} -> rejected.
# ---------------------------------------------------------------------------
def test_fused_a2a_rejects_unsupported_macrotile(
    _gp_gfx942, gfx942_iim, assembler, capsys
):
    sol, out = _derive(gfx942_iim, assembler, capsys, mi=list(_MI_MT64))
    assert sol.get("Valid") is False
    assert "FusedA2A=GemmA2A requires MacroTile0/1 in {128, 256}" in out


# ---------------------------------------------------------------------------
# Guard 5: GlobalSplitU != 1 -> rejected (any other GSU multiplies the arriving
# work-group count, so the DRAIN election can fire early). GSU=-1 resolves at
# runtime and is rejected for the same reason.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("gsu", [-1, 2])
def test_fused_a2a_rejects_non_unit_gsu(_gp_gfx942, gfx942_iim, assembler, capsys, gsu):
    sol, out = _derive(gfx942_iim, assembler, capsys, GlobalSplitU=gsu)
    assert sol.get("Valid") is False
    assert "FusedA2A=GemmA2A requires GlobalSplitU=1" in out


# ---------------------------------------------------------------------------
# FusedA2A=A2AGemm.
# ---------------------------------------------------------------------------
_A2A_GEMM_GUARDS = [
    ({}, "a gfx94x/gfx95x/gfx1250 ISA", "gfx90a"),
    ({"GlobalSplitU": -1}, "GlobalSplitU=1", "gfx942"),
    ({"GlobalSplitU": 2}, "GlobalSplitU=1", "gfx942"),
    ({"TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid"},
     "TileProcessingStrategy=None", "gfx942"),
    ({"DirectToVgprA": True}, "DirectToVgprA=DirectToVgprB=0", "gfx942"),
    ({"DirectToVgprB": True}, "DirectToVgprA=DirectToVgprB=0", "gfx942"),
    ({"UseSubtileImpl": True, "DepthU": 64, "ProblemType": {"SwizzleTensorA": True}},
     "SwizzleTensorA=SwizzleTensorB=False", "gfx950"),
    ({"UseSubtileImpl": True, "DepthU": 64, "ProblemType": {"SwizzleTensorB": True}},
     "SwizzleTensorA=SwizzleTensorB=False", "gfx950"),
    ({"BufferLoad": False}, "BufferLoad=1", "gfx942"),
    ({"ProblemType": {"DataTypeA": "b", "DataTypeB": "h"}}, "a bf16 B", "gfx942"),
    ({"mi": list(_MI_MT64)}, "MacroTile0/1 in {128, 256}", "gfx942"),
    ({"mi": list(_MI_MT1_64)}, "MacroTile0/1 in {128, 256}", "gfx942"),
    ({"WorkGroupMapping": -1}, "WorkGroupMapping >= 0", "gfx942"),
    ({"WorkGroupMappingXCC": 2}, "WorkGroupMappingXCC=1", "gfx942"),
    ({"SpaceFillingAlgo": [0]}, "SpaceFillingAlgo=[]", "gfx942"),
    ({"AssertSummationElementMultiple": 16},
     "AssertSummationElementMultiple 1 or DepthU (32), got 16", "gfx942"),
    ({"AssertSummationElementMultiple": 64},
     "AssertSummationElementMultiple 1 or DepthU (32), got 64", "gfx942"),
    ({"DirectToLds": 1, "DepthU": 96},
     "NumThreads (256) to be a multiple of DepthU / GlobalReadVectorWidthB (12)", "gfx950"),
]


def _derive_a2a_gemm(request, assembler, capsys, arch="gfx942", **overrides):
    iim = request.getfixturevalue(f"{arch}_iim")
    return _derive(iim, assembler, capsys, arch=arch, mode="A2AGemm",
                   PrefetchLocalRead=1, **overrides)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_a2a_gemm_base_is_accepted(_gp_gfx942, request, assembler, capsys, arch):
    sol, out = _derive_a2a_gemm(request, assembler, capsys, arch=arch)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    # The shard loop and the block/grid tallies are sized for GSU=1, so a caller
    # must not be able to change GSU at runtime.
    assert sol["InternalSupportParams"]["SupportUserGSU"] is False


def test_a2a_gemm_subtile_is_accepted(_gp_gfx942, request, assembler, capsys):
    sol, out = _derive_a2a_gemm(request, assembler, capsys, arch="gfx950",
                                UseSubtileImpl=True, DepthU=64)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["UseSubtileImpl"] is True
    assert sol["Use64bShadowLimit"] is False
    assert sol["NoTailLoop"] is True


@pytest.mark.parametrize("overrides, msg, arch", _A2A_GEMM_GUARDS)
def test_a2a_gemm_rejects(_gp_gfx942, request, assembler, capsys, overrides, msg, arch):
    sol, out = _derive_a2a_gemm(request, assembler, capsys, arch=arch, **overrides)
    assert sol.get("Valid") is False
    assert "FusedA2A=A2AGemm requires " + msg in out


@pytest.mark.parametrize("asem", [1, 32])
def test_a2a_gemm_asem_set_to_depth_u(_gp_gfx942, request, assembler, capsys, asem):
    sol, out = _derive_a2a_gemm(request, assembler, capsys,
                                AssertSummationElementMultiple=asem)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["AssertSummationElementMultiple"] == sol["DepthU"] == 32
    assert sol["NoTailLoop"] is True


def test_a2a_sub_rounds_accepted_with_a2a_gemm(_gp_gfx942, request, assembler, capsys):
    sol, out = _derive_a2a_gemm(request, assembler, capsys, arch="gfx950",
                                A2ASubRounds=2, DepthU=64)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"


def test_a2a_sub_rounds_reject_depth_u_below_128_bytes(_gp_gfx942, request, assembler, capsys):
    sol, out = _derive_a2a_gemm(request, assembler, capsys, A2ASubRounds=2)
    assert sol.get("Valid") is False
    assert "A2ASubRounds > 1 requires DepthU*bpeB % 128 == 0" in out


def test_a2a_sub_rounds_rejected_without_a2a_gemm(_gp_gfx942, request, assembler, capsys):
    sol, out = _derive_a2a_gemm(
        request, assembler, capsys, ProblemType={"FusedA2A": "Disabled"}, A2ASubRounds=2
    )
    assert sol.get("Valid") is False
    assert "A2ASubRounds > 1 requires FusedA2A=A2AGemm" in out


def test_a2a_peer_groups_rejected_without_a2a_gemm(_gp_gfx942, request, assembler, capsys):
    sol, out = _derive_a2a_gemm(
        request, assembler, capsys, ProblemType={"FusedA2A": "Disabled"}, A2APeerGroups=1
    )
    assert sol.get("Valid") is False
    assert "A2APeerGroups > 0 requires FusedA2A=A2AGemm" in out
