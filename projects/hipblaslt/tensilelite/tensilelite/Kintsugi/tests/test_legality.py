# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pickle
from copy import deepcopy

import pytest

from ...Component import PartialMatch
from ...SolutionStructs.Naming import getKernelNameMin
from ...SolutionStructs.Solution import Solution
from ...SolutionStructs.Utilities import reject
from .. import (
    DerivationTrace,
    LegalityChecker,
    LegalityVerdict,
    UnsupportedIncumbent,
    load_logic,
    trace_derivation,
)
from ..legality import _signature


@pytest.mark.parametrize("gsu", [0, 1, 2])
def test_derivation_matches_plain_dict(incumbents, gsu, capsys):
    incumbent = incumbents[0]
    original = deepcopy(incumbent.getAttributes())
    original.update(
        SolutionIndex=-1,
        GlobalSplitU=gsu,
        AssignedDerivedParameters=False,
        AssignedProblemIndependentDerivedParameters=False,
    )

    def derive(state):
        result = Solution.assignDerivedParameters(
            state, False, True, False, incumbent.isaInfoMap, incumbent.assembler.rocm_version
        )
        return result, capsys.readouterr().out

    control = deepcopy(original)
    reference = derive(control)
    assert type(control) is dict and type(incumbent.getAttributes()) is dict
    assert control["Valid"] == (gsu != 0)
    for enabled in (False, True):
        observed = deepcopy(original)
        with trace_derivation(observed, enabled=enabled) as (state, trace):
            if not enabled:
                assert state is observed
            assert derive(state) == reference
        assert observed == control
        assert type(observed["ProblemType"].state) is dict
        assert type(observed["InternalSupportParams"]) is dict
        if not enabled:
            assert trace == DerivationTrace()
        elif not gsu:
            assert trace.reject_reasons == [reference[1].split("reject: ")[1].strip()]


def test_real_derivation_and_rejection_edges(incumbents):
    original = deepcopy(incumbents[0].getAttributes())
    checker = LegalityChecker(incumbents[0])
    removal = checker.evaluate("GlobalSplitU", 1)
    assert isinstance(removal, LegalityVerdict)
    assert removal.legal and not removal.reject_reasons
    assert removal.derived_changes == {"WorkspaceCheck": [[4, 0, 2], [4, 0, 1]]}
    assert ("GlobalSplitU", "WorkspaceCheck") in removal.trace.derivations
    assert "PrefetchGlobalReadA" in removal.trace.components["tensilelite.Components.DecouplePGR"]
    assert removal.active_signature != checker.active_signature

    with pytest.raises(ValueError, match="Invalid GlobalSplitU"):
        checker.evaluate("GlobalSplitU", 0)
    assert incumbents[0].getAttributes() == original


def test_component_consumption_and_short_circuit(incumbents):
    with trace_derivation(deepcopy(incumbents[0].getAttributes())) as (state, trace):
        assert not PartialMatch({"GlobalSplitU": 1, "DepthU": 64}, state)
    assert trace.components["tensilelite.Component"] == {"GlobalSplitU"}


def test_tracking_does_not_escape_pickling_or_exceptions(incumbents):
    state = deepcopy(incumbents[0].getAttributes())
    with pytest.raises(RuntimeError, match="interrupted"):
        with trace_derivation(state) as (tracked, _):
            tracked["WorkGroupMapping"] = 1
            restored = pickle.loads(pickle.dumps(tracked))
            raise RuntimeError("interrupted")
    assert restored == state and state["WorkGroupMapping"] == 1
    for plain in (restored, state):
        assert type(plain) is dict
        assert type(plain["ProblemType"].state) is dict
        assert type(plain["InternalSupportParams"]) is dict


def test_failed_tracker_setup_restores_problem(incumbents):
    state = deepcopy(incumbents[0].getAttributes())
    del state["InternalSupportParams"]
    with pytest.raises(KeyError, match="InternalSupportParams"):
        with trace_derivation(state):
            pytest.fail("unexpected successful setup")
    assert type(state["ProblemType"].state) is dict


def test_retried_depths_do_not_explain_terminal_rejection(incumbents, monkeypatch):
    incumbent = deepcopy(incumbents[0])
    incumbent["DepthU"] = -1
    checker = LegalityChecker(incumbent)
    assert checker.base["Valid"] and checker.trace.reject_reasons
    derive = Solution.depthUIteration

    def reject_after_retry(state, *args, **kwargs):
        derive(state, *args, **kwargs)
        if state["Valid"]:
            reject(state, False, "final check")

    monkeypatch.setattr(Solution, "depthUIteration", staticmethod(reject_after_retry))
    verdict = checker.evaluate("GlobalSplitU", 1)
    assert not verdict.legal and verdict.reject_reasons == ["final check"]
    assert len(verdict.trace.reject_reasons) > 1
    assert verdict.trace.reject_reasons[-1] == "final check"


def test_addition_wgm_and_invalid_requests(incumbents):
    checker = LegalityChecker(incumbents[1])
    assert checker.evaluate("GlobalSplitU", 2).derived_changes["WorkspaceCheck"][1][-1] == 2
    mapping = checker.evaluate("WorkGroupMapping", 1)
    assert mapping.legal and mapping.active_signature != checker.active_signature
    with pytest.raises(ValueError, match="not runtime-tunable"):
        checker.evaluate("DepthU", 16)
    with pytest.raises(ValueError, match="Invalid GlobalSplitU"):
        checker.evaluate("GlobalSplitU", True)


def test_signature_ignores_table_identity(incumbents):
    other = deepcopy(incumbents[0])
    other["SolutionIndex"] = 1234
    other["SolutionUID"] = "another"
    other["Unused"] = 99
    assert (
        LegalityChecker(other).active_signature == LegalityChecker(incumbents[0]).active_signature
    )


def test_signature_retains_unregistered_reads(incumbents):
    control = LegalityChecker(incumbents[0])
    assert {"MIWaveTile", "MacroTile0", "NumThreads"} <= control.trace.reads
    other = deepcopy(control.base)
    other["NumThreads"] *= 2
    assert _signature(other, control.trace) != control.active_signature


@pytest.mark.parametrize(
    "param, value",
    [
        ("GlobalSplitUWorkGroupMappingRoundRobin", True),
        ("GlobalSplitUCoalesced", True),
        ("LocalWritePerMfma", 0.5),
        ("StoreSyncOpt", 1),
        ("StaggerUMapping", 1),
        ("CUCount", 228),
        ("KernelNameMin", "different_symbol"),
    ],
)
def test_signature_includes_inputs_beyond_derivation(incumbents, param, value):
    solution = deepcopy(incumbents[0])
    solution["StaggerU"] = 16
    control = LegalityChecker(solution)
    solution[param] = value
    changed = LegalityChecker(solution)
    assert control.base[param] != changed.base[param] == value
    assert control.active_signature != changed.active_signature


def test_signature_never_groups_distinct_kernel_names(logic_file, logic_data):
    first, second = logic_data["Solutions"]
    logic_data["Solutions"][1] = dict(first, KernelNameMin=second["KernelNameMin"])
    left, right = map(LegalityChecker, load_logic(logic_file).solutions)
    assert left.base["KernelNameMin"] != right.base["KernelNameMin"]
    assert getKernelNameMin(left.base, False) == getKernelNameMin(right.base, False)
    assert left.active_signature != right.active_signature


def test_amax_rejection_depends_on_problem_and_split(incumbents):
    incumbent = deepcopy(incumbents[1])
    incumbent["ProblemType"]["OutputAmaxD"] = True
    verdict = LegalityChecker(incumbent).evaluate("GlobalSplitU", 2)
    assert not verdict.legal and not verdict.derived_changes
    reason = verdict.reject_reasons[0]
    assert "OutputAmaxD requires GlobalSplitU=1" in reason
    assert ("ProblemType.OutputAmaxD", reason) in verdict.trace.legality
    assert ("GlobalSplitU", reason) in verdict.trace.legality


def test_cannot_replay_unchecked_or_handwritten_incumbents(incumbents):
    incumbent = deepcopy(incumbents[0])
    incumbent["Valid"] = False
    with pytest.raises(UnsupportedIncumbent, match="invalid"):
        LegalityChecker(incumbent)
    incumbent["Valid"] = True
    incumbent["CustomKernel"] = {"name": "handwritten"}
    with pytest.raises(UnsupportedIncumbent, match="Handwritten"):
        LegalityChecker(incumbent)


def test_a_stale_valid_flag_does_not_certify_a_rejected_incumbent(incumbents):
    incumbent = deepcopy(incumbents[0])
    incumbent["PrefetchGlobalRead"] = 3
    with pytest.raises(UnsupportedIncumbent, match="Incumbent replay failed: .*bytes of LDS"):
        LegalityChecker(incumbent)
