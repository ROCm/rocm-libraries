################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# SPDX-License-Identifier: MIT
################################################################################

"""Characterization tests for ``tensilelite.SolutionStructs.Naming`` — the kernel /
solution name builders. All pure string-building over a solution ``state`` dict;
snapshot the returned name strings.
"""

import pytest

from tensilelite.SolutionStructs.Problem import ProblemType
import tensilelite.SolutionStructs.Naming as N
from tensilelite.Common.Constants import MAX_FILENAME_LENGTH

pytestmark = pytest.mark.unit


# ===========================================================================
# getParameterNameAbbreviation — uppercase-letter abbreviation
# ===========================================================================

@pytest.mark.parametrize(
    "name",
    ["MacroTile", "GlobalSplitU", "WorkGroupMapping", "lowercase", "ABC", "ThreadTile0"],
    ids=["macrotile", "gsu", "wgm", "lowercase", "allcaps", "trailingdigit"],
)
def test_get_parameter_name_abbreviation(name, snapshot):
    assert N.getParameterNameAbbreviation(name) == snapshot


# ===========================================================================
# getPrimitiveParameterValueAbbreviation — one per type branch
# ===========================================================================

def test_primitive_abbrev_str(snapshot):
    assert N.getPrimitiveParameterValueAbbreviation("K", "SomeValue") == snapshot


def test_primitive_abbrev_bool(snapshot):
    assert {
        "true": N.getPrimitiveParameterValueAbbreviation("K", True),
        "false": N.getPrimitiveParameterValueAbbreviation("K", False),
    } == snapshot


def test_primitive_abbrev_int(snapshot):
    assert {
        "zero": N.getPrimitiveParameterValueAbbreviation("K", 0),
        "pos": N.getPrimitiveParameterValueAbbreviation("K", 42),
        "neg_one": N.getPrimitiveParameterValueAbbreviation("K", -1),
        "neg_other": N.getPrimitiveParameterValueAbbreviation("K", -5),
    } == snapshot


def test_primitive_abbrev_problem_type(snapshot):
    pt = ProblemType({"DataType": 0}, False)
    assert N.getPrimitiveParameterValueAbbreviation("ProblemType", pt) == snapshot


def test_primitive_abbrev_unhandled_type_returns_none(snapshot):
    # A value matching none of the handled types falls through to implicit None.
    assert N.getPrimitiveParameterValueAbbreviation("K", None) == snapshot


def test_primitive_abbrev_float(snapshot):
    assert {
        "whole": N.getPrimitiveParameterValueAbbreviation("K", 2.0),
        "fraction": N.getPrimitiveParameterValueAbbreviation("K", 1.5),
        "fraction_small": N.getPrimitiveParameterValueAbbreviation("K", 3.07),
    } == snapshot


# ===========================================================================
# getParameterValueAbbreviation — ISA, scalar, tuple, list, dict
# ===========================================================================

def test_value_abbrev_isa(snapshot):
    assert N.getParameterValueAbbreviation("ISA", (9, 4, 10)) == snapshot


def test_value_abbrev_scalar(snapshot):
    assert N.getParameterValueAbbreviation("GlobalSplitU", 4) == snapshot


def test_value_abbrev_tuple(snapshot):
    assert N.getParameterValueAbbreviation("K", (1, 2, 3)) == snapshot


def test_value_abbrev_list(snapshot):
    assert N.getParameterValueAbbreviation("MIWaveTile", [2, 4]) == snapshot


def test_value_abbrev_dict(snapshot):
    assert N.getParameterValueAbbreviation("K", {0: 1, 2: 3}) == snapshot


# ===========================================================================
# _getName via the public wrappers
# ===========================================================================

def test_solution_name_min(make_state, snapshot):
    assert N.getSolutionNameMin(make_state(), splitGSU=False) == snapshot


def test_solution_name_full(make_state, snapshot):
    assert N.getSolutionNameFull(make_state(), splitGSU=False) == snapshot


def test_legacy_local_dot_layout_preserves_full_name_and_key(make_state):
    baseline = make_state()
    legacy = make_state(LocalDotLayout=1)
    dot4 = make_state(LocalDotLayout=4)
    assert N.getSolutionNameFull(legacy, splitGSU=False) == N.getSolutionNameFull(
        baseline, splitGSU=False)
    assert N.getKeyNoInternalArgs(legacy, splitGSU=False) == N.getKeyNoInternalArgs(
        baseline, splitGSU=False)
    assert N.getSolutionNameFull(dot4, splitGSU=False) != N.getSolutionNameFull(
        baseline, splitGSU=False)


def test_kernel_name_min(make_state, snapshot):
    assert N.getKernelNameMin(make_state(), splitGSU=False) == snapshot


def test_name_custom_kernel_early_return(make_state, snapshot):
    # CustomKernelName short-circuits _getName.
    s = make_state(CustomKernelName="MyHandwrittenKernel")
    assert {
        "min": N.getSolutionNameMin(s, splitGSU=False),
        "full": N.getSolutionNameFull(s, splitGSU=False),
        "kernel": N.getKernelNameMin(s, splitGSU=False),
    } == snapshot


def test_generated_names_are_derived_from_live_state(make_state):
    # A generated CustomKernel stamp only records the symbol codegen emitted.
    # Names are derived from the live state, so the stamp (current, stale or
    # from before a parameter existed) never decides the name.
    plain = make_state()
    stale = make_state(CustomKernel={"name": "stale_symbol_CLS0", "generated": True})

    assert N.getKernelNameMin(stale, splitGSU=False) == N.getKernelNameMin(plain, splitGSU=False)
    assert N.getSolutionNameMin(stale, splitGSU=False) == N.getSolutionNameMin(plain, splitGSU=False)
    assert N.getSolutionNameFull(stale, splitGSU=False) == N.getSolutionNameFull(plain, splitGSU=False)

    # Solution names still carry the runtime dispatch tokens.
    tokens = set(N.getSolutionNameMin(stale, splitGSU=False).split("_"))
    for token in ("WGM1", "WGMXCCG0", "SU0", "SUM0", "SUS0", "GSUC0", "GSUWGMRR0"):
        assert token in tokens

    # Handwritten kernels have no parameter encoding; the stamp is the name.
    handwritten = make_state(CustomKernel={"name": "hand_ck"})
    assert N.getSolutionNameMin(handwritten, splitGSU=False) == "hand_ck"
    assert N.getKernelNameMin(handwritten, splitGSU=False) == "hand_ck"


def test_generated_kernel_name_tracks_compact_loop_store(make_state):
    # CompactLoopStore can change after the stamp is written (new default, or
    # the Solution.py overrides to False). The symbol follows the live field
    # and the stamp's name key is left alone for CustomKernel.FromOriginalState.
    stamp = {"name": "Cijk_stale_CLS0", "generated": True}
    off = make_state(CompactLoopStore=False, CustomKernel=dict(stamp))
    on = make_state(CompactLoopStore=True, CustomKernel=dict(stamp))

    name_off = N.getKernelNameMin(off, splitGSU=False)
    name_on = N.getKernelNameMin(on, splitGSU=False)
    assert name_off == N.getKernelNameMin(make_state(CompactLoopStore=False), splitGSU=False)
    assert name_on == N.getKernelNameMin(make_state(CompactLoopStore=True), splitGSU=False)
    assert name_off != name_on
    assert "CLS0" in name_off.split("_")
    assert "CLS1" in name_on.split("_")

    assert off["CustomKernel"] == stamp
    assert on["CustomKernel"] == stamp

    # A handwritten name is not a parameter encoding; it is never rewritten.
    hand = make_state(CompactLoopStore=True, CustomKernel={"name": "Cijk_hand_CLS0"})
    assert N.getKernelNameMin(hand, splitGSU=False) == "Cijk_hand_CLS0"


def test_compact_loop_store_token_is_in_sorted_position(make_state):
    # Parameters are named in sorted key order, so CLS sits between
    # ClusterLocalRead and ConvertAfterDS, whatever the stamp looked like.
    params = dict(
        BufferLoad=True,
        ClusterLocalRead=1,
        ConvertAfterDS=False,
        DirectToLdsA=False,
        ISA=(9, 5, 0),
        CompactLoopStore=True,
    )
    fresh = N.getKernelNameMin(make_state(**params), splitGSU=False)
    tokens = fresh.split("_")
    assert tokens[tokens.index("CLS1") - 1] == "CLR1"
    assert tokens[tokens.index("CLS1") + 1] == "CADS0"

    legacy = "_".join(t for t in tokens if t != "CLS1")
    stamped = make_state(**params, CustomKernel={"name": legacy, "generated": True})
    assert N.getKernelNameMin(stamped, splitGSU=False) == fresh


def test_name_with_thread_tile_no_matrix_inst(make_state, snapshot):
    # No MatrixInstM -> the ThreadTile branch instead of MatrixInstruction.
    s = make_state()
    for k in ("MatrixInstM", "MatrixInstN", "MatrixInstB", "MIWaveTile"):
        s.pop(k, None)
    s["ThreadTile"] = [4, 4]
    assert N.getSolutionNameFull(s, splitGSU=False) == snapshot


def test_name_with_custom_main_loop_schedule(make_state, snapshot):
    s = make_state(UseCustomMainLoopSchedule=True)
    assert N.getSolutionNameFull(s, splitGSU=False) == snapshot


def test_name_no_macrotile(make_state, snapshot):
    # Drop the MacroTile/DepthU triple -> that block is skipped.
    s = make_state()
    for k in ("MacroTile0", "MacroTile1", "DepthU"):
        s.pop(k, None)
    assert N.getSolutionNameFull(s, splitGSU=False) == snapshot


def test_name_with_dict_problem_type(make_state, snapshot):
    # state["ProblemType"] as a raw config dict (not a ProblemType) -> the else
    # branch that constructs ProblemType(pt) on the fly.
    s = make_state(ProblemType={"DataType": 0, "GroupedGemm": False})
    assert N.getSolutionNameFull(s, splitGSU=False) == snapshot


def test_name_gsu_zero_no_discard(make_state, snapshot):
    # ignoreInternalArgs=True, splitGSU=False, GSU==0 -> the `GSU>0` discard is
    # NOT taken (the 160->171 false branch).
    assert N.getKernelNameMin(make_state(GlobalSplitU=0), splitGSU=False) == snapshot


def test_name_space_filling_algo_nonempty(make_state, snapshot):
    # SpaceFillingAlgo present and non-empty -> the discard is skipped and it
    # appears in the name (the 194->197 false branch).
    assert N.getSolutionNameFull(make_state(SpaceFillingAlgo=[0, 1]), splitGSU=False) == snapshot


def test_kernel_name_min_split_gsu_unit(make_state, snapshot):
    # GSU==1 with splitGSU=True: the rewrite leaves GSU==1 (1 is not >1 and
    # not -1), so the subsequent `GSU > 0` discard works.
    assert N.getKernelNameMin(make_state(GlobalSplitU=1), splitGSU=True) == snapshot


@pytest.mark.parametrize("gsu", [4, -1], ids=["gsu4", "gsu_neg1"])
def test_kernel_name_min_split_gsu_multi_variant(make_state, gsu):
    state = make_state(GlobalSplitU=gsu)

    assert "GSUM" in N.getKernelNameMin(state, splitGSU=True).split("_")
    assert state["GlobalSplitU"] == gsu


def test_name_does_not_mutate_state(make_state):
    # _getName backs up and restores GlobalSplitU and ProblemType.GroupedGemm.
    s = make_state(GlobalSplitU=4)
    gg_before = s["ProblemType"]["GroupedGemm"]
    _ = N.getSolutionNameFull(s, splitGSU=True)
    assert s["GlobalSplitU"] == 4
    assert s["ProblemType"]["GroupedGemm"] == gg_before


# ===========================================================================
# getKeyNoInternalArgs
# ===========================================================================

@pytest.mark.parametrize(
    "splitGSU,gsu",
    [(True, 4), (True, 1), (False, 4), (False, 0)],
    ids=["split_gsu4", "split_gsu1", "nosplit_gsu4", "nosplit_gsu0"],
)
def test_key_no_internal_args(make_state, splitGSU, gsu, snapshot):
    s = make_state(GlobalSplitU=gsu)
    assert N.getKeyNoInternalArgs(s, splitGSU=splitGSU) == snapshot


def test_key_no_internal_args_with_codeobject_and_devices(make_state, snapshot):
    # codeObjectFile + DeviceNames are appended to the key.
    s = make_state(codeObjectFile="kernels.co", DeviceNames="gfx942")
    assert N.getKeyNoInternalArgs(s, splitGSU=False) == snapshot


def test_key_no_internal_args_restores_state(make_state):
    s = make_state(GlobalSplitU=4, WorkGroupMapping=8)
    gg_before = s["ProblemType"]["GroupedGemm"]
    _ = N.getKeyNoInternalArgs(s, splitGSU=True)
    assert s["GlobalSplitU"] == 4
    assert s["WorkGroupMapping"] == 8
    assert s["ProblemType"]["GroupedGemm"] == gg_before


# ===========================================================================
# shortenFileBase / getKernelFileBase
# ===========================================================================

def test_shorten_file_base_short(snapshot):
    # A short custom-kernel name is returned unchanged (<= MAX_FILENAME_LENGTH).
    kernel = {"CustomKernelName": "short_kernel"}
    assert N.shortenFileBase(False, kernel) == snapshot


def test_shorten_file_base_long(snapshot):
    # A name longer than MAX_FILENAME_LENGTH (64) is sha256/base64-shortened.
    kernel = {"CustomKernelName": "A" * 200}
    out = N.shortenFileBase(False, kernel)
    assert {"len_le_limit_plus_hash": len(out) <= 64 + 44, "value": out} == snapshot


def test_kernel_file_base_custom(snapshot):
    kernel = {"CustomKernelName": "ExplicitName"}
    assert N.getKernelFileBase(False, kernel) == snapshot


def test_kernel_file_base_generated(make_state, snapshot):
    # No CustomKernelName -> falls through to shortenFileBase(getKernelNameMin).
    assert N.getKernelFileBase(False, make_state()) == snapshot


class _StateWrapper:
    def __init__(self, state):
        self._state = state


def test_key_no_internal_args_accepts_solution_wrapper(make_state):
    state = make_state()
    assert N.getKeyNoInternalArgs(_StateWrapper(state), True) == N.getKeyNoInternalArgs(
        state, True
    )


def test_grouped_gemm_mask_depends_on_user_args_and_restores_state(make_state):
    grouped = make_state()
    grouped["ProblemType"]["GroupedGemm"] = True
    plain = make_state()
    plain["ProblemType"]["GroupedGemm"] = False

    grouped["ProblemType"]["SupportUserArgs"] = False
    plain["ProblemType"]["SupportUserArgs"] = False
    assert N.getKeyNoInternalArgs(grouped, True) == N.getKeyNoInternalArgs(plain, True)
    assert grouped["ProblemType"]["GroupedGemm"] is True

    grouped["ProblemType"]["SupportUserArgs"] = True
    plain["ProblemType"]["SupportUserArgs"] = True
    assert N.getKeyNoInternalArgs(grouped, True) != N.getKeyNoInternalArgs(plain, True)
    assert "_GG_" in N.getKeyNoInternalArgs(grouped, True)


def test_split_gsu_masks_dynamic_values_in_key(make_state):
    keys = {
        N.getKeyNoInternalArgs(make_state(GlobalSplitU=value), True)
        for value in (2, 10, -1)
    }
    assert len(keys) == 1


def test_key_restores_workgroup_mapping_without_pollution(make_state):
    state = make_state(WorkGroupMappingXCC=5)
    state_keys = set(state)
    problem_keys = set(state["ProblemType"])

    N.getKeyNoInternalArgs(state, True)

    assert state["WorkGroupMappingXCC"] == 5
    assert set(state) == state_keys
    assert set(state["ProblemType"]) == problem_keys


def test_solution_name_uses_thread_tile_without_matrix_instruction(make_state):
    state = make_state()
    for key in ("MatrixInstM", "MatrixInstN", "MatrixInstB", "MIWaveTile"):
        state.pop(key, None)
    state["ThreadTile"] = [4, 4]
    assert "TT4_4" in N.getSolutionNameMin(state, splitGSU=False)


def test_solution_name_formats_isa_patch_as_hex(make_state):
    name = N.getSolutionNameMin(make_state(ISA=(9, 4, 10)), splitGSU=False)
    assert "ISA94a" in name
    assert "ISA9410" not in name


def test_shorten_file_base_preserves_exact_length_boundary(monkeypatch):
    base = "x" * MAX_FILENAME_LENGTH
    monkeypatch.setattr(N, "getKernelNameMin", lambda kernel, split_gsu: base)
    assert N.shortenFileBase(False, {}) == base


def test_gl2_address_modes_named_only_when_nondefault(make_state):
    # PrefetchGL2Inc64Bit and PrefetchGL2SAddr are named only when they differ from
    # their False defaults, so default kernels keep their existing names.
    default_tokens = set(N.getSolutionNameFull(make_state(), splitGSU=False).split("_"))
    assert "PGLIB1" not in default_tokens
    assert "PGLSA1" not in default_tokens

    nondefault = make_state(PrefetchGL2Inc64Bit=True, PrefetchGL2SAddr=True)
    tokens = set(N.getSolutionNameFull(nondefault, splitGSU=False).split("_"))
    assert "PGLIB1" in tokens
    assert "PGLSA1" in tokens


def test_mxs_interleave_extra_vgpr_named_only_when_true(make_state):
    # MXScaleVgprInterleaveExtraVgpr=False is the default, so default kernels keep their names.
    default_name = N.getSolutionNameFull(make_state(), splitGSU=False)
    assert default_name == N.getSolutionNameFull(make_state(MXScaleVgprInterleaveExtraVgpr=False), splitGSU=False)
    assert "MXSVIEV1" not in set(default_name.split("_"))
    assert "MXSVIEV0" not in set(default_name.split("_"))

    extra = N.getSolutionNameFull(make_state(MXScaleVgprInterleaveExtraVgpr=True), splitGSU=False)
    assert "MXSVIEV1" in set(extra.split("_"))
    assert extra != default_name
    assert "MXSVIEV1" in N.getSolutionNameMin(make_state(MXScaleVgprInterleaveExtraVgpr=True), splitGSU=False).split("_")


def test_workgroup_mapping_xcc_key_folds_fixed_but_preserves_auto(make_state):
    fixed_five = N.getKeyNoInternalArgs(make_state(WorkGroupMappingXCC=5), True)
    fixed_eight = N.getKeyNoInternalArgs(make_state(WorkGroupMappingXCC=8), True)
    automatic = N.getKeyNoInternalArgs(make_state(WorkGroupMappingXCC=-1), True)

    assert fixed_five == fixed_eight
    assert automatic != fixed_eight
    assert "_WGMXCC1_" in fixed_eight
    assert "_WGMXCCn1_" in automatic


def test_loop_model_names_its_registers_knobs_and_factors(make_state):
    """UseLoopModel names what only exists on that path; every other kernel keeps its name."""
    off = N.getKernelNameMin(make_state(UseLoopModel=False, WmmaFactorM=2), True)
    on = N.getKernelNameMin(
        make_state(UseLoopModel=True, WmmaInnerOrder=1, WmmaOuterOrder=0,
                   WmmaFactorM=2, WmmaFactorN=1, WmmaFactorK=1,
                   VgprGroupA=2, VgprGroupB=2, VgprAllocA=3, VgprAllocB=3), True)
    for token in ("_ULM1_", "_WIO1_", "_WOO0_", "_VGA2_", "_VGB2_", "_VAA3_", "_VAB3_", "_WFM2_"):
        assert token in on, (token, on)
        assert token not in off, (token, off)
    # A factor of 1 adds no axis, so it is not named even under the loop model.
    assert "_WFN" not in on and "_WFK" not in on, on


@pytest.mark.parametrize("scalar, pair", [("PrefetchLocalRead", "PLR"),
                                          ("ClusterLocalRead", "CLR")],
                         ids=["plr", "clr"])
def test_a_differing_per_operand_pair_replaces_its_scalar(make_state, scalar, pair):
    """The pair says what the scalar cannot, so it stands in place of it, not beside it."""
    same = N.getKernelNameMin(make_state(**{scalar: 1, scalar + "A": 1, scalar + "B": 1}), True)
    differ = N.getKernelNameMin(make_state(**{scalar: 1, scalar + "A": 1, scalar + "B": 0}), True)

    assert "_%s1_" % pair in same and "_%sA" % pair not in same, same
    assert "_%sA1_%sB0_" % (pair, pair) in differ, differ
    assert "_%s1_" % pair not in differ, differ


def test_a_split_pair_the_bool_cannot_spell_is_named_per_operand(make_state):
    """TDMSplit is a bool: it spells an equal 0/1 pair and nothing else."""
    equal = N.getKernelNameMin(make_state(TDMSplit=False, TDMSplitA=0, TDMSplitB=0), True)
    differ = N.getKernelNameMin(make_state(TDMSplit=False, TDMSplitA=1, TDMSplitB=0), True)
    factor = N.getKernelNameMin(make_state(TDMSplit=False, TDMSplitA=2, TDMSplitB=2), True)

    assert "_TDMS0_" in equal and "_TDMSA" not in equal, equal
    assert "_TDMSA1_TDMSB0_" in differ and "_TDMS0_" not in differ, differ
    assert "_TDMSA2_TDMSB2_" in factor and "_TDMS0_" not in factor, factor
