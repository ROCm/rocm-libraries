# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PlainLaunch: a persistent gfx950 MXFP8 subtile kernel for plain one-batch strided launches.

The host launches such a kernel with direct kernel arguments (ArgType 0), one batch and no grouped
arguments, so the generator drops the ArgType decode and routing, the grouped gemm entry, the batch
map and the batch stride term of the SRDs. Covers the validity limits, the kernel name, the BatchSizeEqual
predicate (also for solutions loaded already derived), and the emitted code with the parameter on and off.

CPU-only. No GPU and no hardware access.
"""
import copy
import re

import pytest

from subtile_mxfp8_odd_test_helpers import emit_solution, make_params
from test_direct_store_epilogue import _namedKernel
from test_SubtileWorkGroupMapping import _kernel as _mapKernel

import tensilelite.Contractions as C
from tensilelite.Activation import ActivationType
from tensilelite.SolutionStructs.Naming import getKernelNameMin
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_WG_ONE_WAVE = [16, 4, 1]
_MI_MT16 = [16, 16, 128, 1, 1, 1, 1, 1, 1]
_PERSISTENT = dict(TileProcessingStrategy="DataParallel", WorkAssignment="StaticGrid")


def _params(gfx950_iim, scale2D=False, problem=None, persistent=True, **over):
    over = dict(dict(DirectStoreEpilogue=True), **(_PERSISTENT if persistent else {}), **over)
    params = make_params(gfx950_iim, _MI_MT16, 512, 1, PrefetchLocalRead=1, WorkGroup=_WG_ONE_WAVE, **over)
    params.pop("StreamK", None)
    params["ProblemType"]["SwizzleTensorA"] = True
    if scale2D:
        params["ProblemType"]["MXBlockA"] = [32, 32]
    params["ProblemType"].update(problem or {})
    return params


def _solve(gfx950_iim, assembler, capsys, scale2D=False, problem=None, **over):
    params = _params(gfx950_iim, scale2D, problem, **over)
    capsys.readouterr()
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    return sol, capsys.readouterr().out


# ---------------------------------------------------------------------------
# Validity.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scale2D", [False, True], ids=["scale-1001", "scale-1020"])
def test_the_plain_subtile_kernel_is_valid(gp_gfx950, gfx950_iim, assembler, capsys, scale2D):
    sol, out = _solve(gfx950_iim, assembler, capsys, scale2D, PlainLaunch=True)
    assert sol["Valid"], out
    assert sol["PlainLaunch"] is True
    assert (sol["ProblemType"]["MXBlockFreeA"] == 32) == scale2D


# Each case violates one limit that DirectStoreEpilogue does not already enforce (a non-persistent
# kernel is one of the DirectStoreEpilogue limits, so only the state-level check below reaches it).
_REJECTED = {
    "bias": (dict(), dict(UseBias=1, BiasDataTypeList=["b"]), "UseBias=0"),
    "scale-alpha-vec": (dict(), dict(UseScaleAlphaVec=1), "UseScaleAlphaVec=0"),
    "scale-ab": (dict(), dict(UseScaleAB="Scalar"), "UseScaleAB empty"),
    "activation": (dict(), dict(Activation=True, ActivationType="hipblaslt_all"), "ActivationType none"),
}


@pytest.mark.parametrize("name", list(_REJECTED))
def test_solution_is_rejected_with_the_reason(gp_gfx950, gfx950_iim, assembler, capsys, name):
    over, problem, reason = _REJECTED[name]
    sol, out = _solve(gfx950_iim, assembler, capsys, problem=problem, PlainLaunch=True, **over)
    assert sol["Valid"] is False
    assert "reject: PlainLaunch needs" in out
    assert reason in out


def test_without_the_direct_store_epilogue_the_solution_is_rejected(gp_gfx950, gfx950_iim, assembler, capsys):
    sol, out = _solve(gfx950_iim, assembler, capsys, PlainLaunch=True, DirectStoreEpilogue=False)
    assert sol["Valid"] is False
    assert "PlainLaunch needs DirectStoreEpilogue=True" in out


def _state(**over):
    problem = {"GroupedGemm": False, "StridedBatched": True, "UseBias": 0, "UseScaleAlphaVec": 0,
               "UseScaleAB": "", "ActivationType": ActivationType("none")}
    problem.update(over.pop("ProblemType", {}))
    state = _mapKernel(DirectStoreEpilogue=True, ProblemType=problem)
    state.update(over)
    return state


def test_the_baseline_state_meets_every_limit():
    assert Solution.plainLaunchUnmet(_state()) == []


def test_a_state_without_the_tile_map_keys_is_read_with_the_off_defaults():
    state = _state()
    for key in ("ClusterDim", "SpaceFillingAlgo", "ReuseAcrossPersistent"):
        del state[key]
    assert Solution.plainLaunchUnmet(state) == []


# The omitted epilogue limits (direct store, bias, scale-alpha-vec, scale A/B, activation) are already
# reported by the Solution-level rejection test and the direct-store test.
@pytest.mark.parametrize("over, needle", [
    (dict(UseSubtileImpl=False), "UseSubtileImpl"),
    (dict(TileProcessingStrategy="None", WorkAssignment="StaticGrid"), "persistent DataParallel"),
    (dict(SpaceFillingAlgo=[[1, 2]]), "tile map is fused with WGM"),
    (dict(ReuseAcrossPersistent=1), "tile map is fused with WGM"),
    (dict(ClusterDim=[2, 1]), "tile map is fused with WGM"),
    (dict(GlobalSplitU=1), "GlobalSplitU=0"),
    (dict(ProblemType={"GroupedGemm": True}), "GroupedGemm=False"),
    (dict(ProblemType={"StridedBatched": False}), "StridedBatched=True"),
    (dict(ProblemType={"UseE": True}), "UseE=False"),
    (dict(ProblemType={"Gradient": True}), "Gradient=False"),
    (dict(ProblemType={"UseScaleCD": True}), "UseScaleCD=False"),
    (dict(ProblemType={"OutputAmaxD": True}), "OutputAmaxD=False"),
    (dict(ProblemType={"OutputPeerD": True}), "OutputPeerD=False"),
])
def test_each_limit_is_reported(over, needle):
    unmet = Solution.plainLaunchUnmet(_state(**over))
    assert any(needle in item for item in unmet), unmet


def test_assign_publishes_the_single_batch_when_on():
    state = _state(PlainLaunch=True)
    assert Solution.assignPlainLaunch(state, False)
    assert state["BatchSizeEqual"] == 1


def test_assign_rejects_with_an_actionable_message(capsys):
    state = _state(PlainLaunch=True, GlobalSplitU=1)
    assert not Solution.assignPlainLaunch(state, True)
    assert "GlobalSplitU=0; set PlainLaunch=False" in capsys.readouterr().out
    assert "BatchSizeEqual" not in state


# ---------------------------------------------------------------------------
# The single-batch predicate that reaches the library.
# ---------------------------------------------------------------------------
def _predicates(sol):
    problemType = C.ProblemType.FromOriginalState(sol["ProblemType"])
    return [(p.tag, p.index, p.value) for p in C.ProblemPredicate.CompoundPredicates(sol, problemType)]


def test_the_predicate_requires_one_batch(gp_gfx950, gfx950_iim, assembler, capsys):
    on, out = _solve(gfx950_iim, assembler, capsys, PlainLaunch=True)
    assert on["Valid"], out
    off, out = _solve(gfx950_iim, assembler, capsys)
    assert off["Valid"], out
    assert ("BatchSizeEqual", 0, 1) in _predicates(on)
    assert not [p for p in _predicates(off) if p[0] == "BatchSizeEqual"]


def test_a_solution_loaded_already_derived_publishes_the_predicate(gp_gfx950, gfx950_iim, assembler, capsys):
    sol, out = _solve(gfx950_iim, assembler, capsys, PlainLaunch=True)
    assert sol["Valid"], out
    state = copy.deepcopy(sol._state)
    del state["BatchSizeEqual"]
    assert state["AssignedDerivedParameters"]
    Solution.assignDerivedParameters(state, False, True, False, gfx950_iim, assembler.rocm_version)
    assert state["Valid"], capsys.readouterr().out
    assert state["BatchSizeEqual"] == 1


def test_a_solution_loaded_already_derived_is_held_to_the_limits(gp_gfx950, gfx950_iim, assembler, capsys):
    sol, out = _solve(gfx950_iim, assembler, capsys)
    assert sol["Valid"], out
    state = copy.deepcopy(sol._state)
    state["PlainLaunch"] = True
    state["ProblemType"]["UseBias"] = 1
    capsys.readouterr()
    Solution.assignDerivedParameters(state, True, True, False, gfx950_iim, assembler.rocm_version)
    assert state["Valid"] is False
    assert "reject: PlainLaunch needs UseBias=0" in capsys.readouterr().out
    assert "BatchSizeEqual" not in state


# ---------------------------------------------------------------------------
# Naming.
# ---------------------------------------------------------------------------
def test_name_marks_only_the_enabled_kernel():
    on = getKernelNameMin(_namedKernel(DirectStoreEpilogue=True, PlainLaunch=True), False)
    off = getKernelNameMin(_namedKernel(DirectStoreEpilogue=True, PlainLaunch=False), False)
    assert on != off
    assert "PL1" in on
    assert "PL1" not in off
    absent = _namedKernel(DirectStoreEpilogue=True)
    absent.pop("PlainLaunch", None)
    assert getKernelNameMin(absent, False) == off


# ---------------------------------------------------------------------------
# Emitted code.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sources(gp_gfx950, gfx950_iim, assembler):
    def emit(scale2D, **over):
        sol = Solution(_params(gfx950_iim, scale2D, **over), False, True, False, assembler, gfx950_iim)
        assert sol["Valid"]
        src = emit_solution(assembler, sol)
        assert ("MXAE8B32x32" in src) == scale2D
        return src

    return {
        "off-1001": emit(False),
        "on-1001": emit(False, PlainLaunch=True),
        "off-1020": emit(True),
        "on-1020": emit(True, PlainLaunch=True),
    }


_SCALES = ["1001", "1020"]


def _count(src, pattern):
    return len(re.findall(pattern, src, re.M))


def test_the_preload_entry_keeps_the_arg_type_decode_when_off(sources):
    src = sources["off-1001"]
    assert _count(src, r"// Get arg type") == 2
    assert _count(src, r"// Get nums of gemm") == 2
    assert _count(src, r"// Is kernel argType == 3") == 2
    assert _count(src, r"// Is kernel args") == 2


def test_the_preload_entry_drops_the_arg_type_decode_when_on(sources):
    src = sources["on-1001"]
    # Only the legacy entry (kernel offset 0) decodes the argument type.
    assert _count(src, r"// Get arg type") == 1
    assert _count(src, r"// Get nums of gemm") == 1
    assert _count(src, r"// Is kernel argType == 3") == 1
    assert _count(src, r"// Is kernel args") == 1
    assert _count(src, r"^s_mov_b32 s\d+, 0 +// ArgType 0 \(PlainLaunch\)") == 1
    entry = src[src.index("label_Preload_Offset_Start:"):src.index("label_Preload_LoadArgsEnd:")]
    assert "sgprArgType" not in entry
    assert "s_cbranch_scc0 label_Preload_HBMArgs" not in entry


def test_the_grouped_gemm_entry_is_unreachable_when_on(sources):
    off, on = sources["off-1001"], sources["on-1001"]
    assert "grouped gemm args (out of line)" in off
    assert "grouped gemm args (out of line)" not in on
    assert _count(off, r"^s_cbranch_scc1 label_ArgType3_Routed_To_ArgType0") == 2
    assert _count(on, r"^s_cbranch_scc1 label_ArgType3_Routed_To_ArgType0") == 0
    # The out-of-line search block is still emitted; nothing branches to it.
    assert "label_MultiGemm:" in on
    assert _count(on, r"label_MultiGemm\b") == 1


def test_the_persistent_batch_map_is_one_move_when_on(sources):
    off, on = sources["off-1001"], sources["on-1001"]
    assert "Tiles per batch" in off
    assert "label_PersistentBatch0" in off
    assert "TileID // tilesPerBatch" in off
    for needle in ("Tiles per batch", "PersistentBatch0", "TileID // tilesPerBatch"):
        assert needle not in on, needle
    # The map is exactly the in-batch index move then the batch 0 move; losing the first one leaves
    # WorkGroup1 unset and only the hardware run notices.
    move = r"^s_mov_b32 s\[sgprWorkGroup1\], s\d+ +// In-batch tile index\n"
    assert _count(on, move + r"s_mov_b32 s\[sgprWorkGroup2\], 0 +// Batch 0\n") == 1
    assert _count(off, move) == 1
    assert _count(on, r"^s_mov_b32 s\[sgprWorkGroup2\], 0 +// Batch 0") == _count(
        off, r"^s_mov_b32 s\[sgprWorkGroup2\], 0 +// Batch 0")


@pytest.mark.parametrize("scale", _SCALES)
def test_the_srds_have_no_batch_stride_term_when_on(sources, scale):
    off, on = sources["off-" + scale], sources["on-" + scale]
    assert _count(on, r"// Stride\*WG") == 0
    assert _count(on, r"s\[sgprStride\w+K\], s\[sgprWorkGroup2\]") == 0
    assert _count(off, r"s\[sgprStride\w+K\], s\[sgprWorkGroup2\]") > 0
    # The D SRD keeps its ArgType 3 arm, so the A, B and scale SRD arms are what disappears.
    arm = r"^s_cmp_eq_u32 s\d+, 3 +// ArgType == 3 for General Batched GEMM"
    assert _count(off, arm) - _count(on, arm) == 4


# What the parameter must keep: it never removes the alpha short circuit, the tile range checks, the
# persistent loop bookkeeping, the early weight loads, the legacy entry or the direct store arm.
_KEPT = [
    (r"^v_cmp_eq_f32 vcc, s\[sgprAlpha\], 0\.0", "alpha == 0 short circuit"),
    (r"^s_cmp_lt_u32 s\[sgprNextTile\], s\[sgprTotalTiles\]", "tile in range check"),
    (r"^s_mul_i32 s\[sgprTotalTiles\]", "total tiles"),
    (r"^s_add_u32 s\[sgprNextTile\], s\[sgprNextTile\], s\[sgprPersistentGrid\]", "tile advance"),
    (r"sgprEarlyWeightPending", "early weight block"),
    (r"^label_Preload_Offset_Start:", "preload entry"),
    (r"^s_branch label_common_kernel_entry", "legacy entry"),
    (r"^label_GenericEpilogue:", "generic epilogue arm"),
    (r"DirectStoreEpilogue: lean D store", "direct store arm"),
]


def test_the_parameter_keeps_the_rest_of_the_kernel(sources):
    off, on = sources["off-1001"], sources["on-1001"]
    for pattern, what in _KEPT:
        assert _count(off, pattern) > 0, what
        assert _count(on, pattern) == _count(off, pattern), what


def test_the_range_check_still_guards_the_initial_tile(sources):
    # The host grid can exceed the tile count, so a work-group may own no tile.
    on = sources["on-1001"]
    check = on.index("s_cmp_lt_u32 s[sgprNextTile], s[sgprTotalTiles]")
    assert "label_KernelEnd" in on[check:check + 600]
