# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Replay a single incumbent edit through the live solution generator."""

from copy import copy, deepcopy
from dataclasses import dataclass

from ..Common.GlobalParameters import defaultSolution
from ..Common.RequiredParameters import getRequiredParametersFull, getRequiredParametersMin
from ..Common.Utilities import state as serialize
from ..Common.ValidParameters import validParameters
from ..SolutionStructs.Naming import getKernelCompileKey
from ..SolutionStructs.Problem import ProblemType
from ..SolutionStructs.Solution import Solution
from .derivation_trace import DerivationTrace, trace_derivation
from .parameters import tunable_parameter
from .schema import digest


def _value(value):
    return serialize(value.getAttributes() if isinstance(value, ProblemType) else value)


def _signature(solution: Solution, trace: DerivationTrace) -> str:
    """Keep observed geometry and inputs consumed only later, during code generation."""
    parameters = trace.reads.union(
        getRequiredParametersFull(), getRequiredParametersMin(), defaultSolution
    )
    parameters.update(
        {
            "ProblemType",
            "InternalSupportParams",
            "CUCount",
            "DeviceNames",
            "CodeObjectVersion",
            "KernelNameMin",
        }
    )
    parameters.difference_update(
        {
            "SolutionIndex",
            "SolutionUID",
            "SolutionNameMin",
            "AssignedProblemIndependentDerivedParameters",
            "AssignedDerivedParameters",
        }
    )
    state = solution.getAttributes()
    return digest(
        {
            "parameters": {key: _value(state[key]) for key in parameters if key in state},
            "compile_key": (
                getKernelCompileKey(state, solution.splitGSU) if state["Valid"] else None
            ),
        }
    )


def _replay(
    solution: Solution, edit: dict, *, reads: bool = True
) -> tuple[Solution, DerivationTrace]:
    """Derive a copy of the solution with these stored values, as library creation would."""
    clone = copy(solution)
    clone._state = deepcopy(solution.getAttributes())
    clone._name = None
    clone._state.update(edit)
    clone["AssignedProblemIndependentDerivedParameters"] = False
    clone["AssignedDerivedParameters"] = False
    with trace_derivation(clone.getAttributes(), reads=reads) as (state, trace):
        Solution.assignDerivedParameters(
            state, clone.splitGSU, False, False, clone.isaInfoMap, clone.assembler.rocm_version
        )
    return clone, trace


@dataclass
class LegalityVerdict:
    """Generator result for one independent edit, including its observable effects."""

    legal: bool
    reject_reasons: list[str]
    derived_changes: dict[str, list]
    active_signature: str
    trace: DerivationTrace


class UnsupportedIncumbent(ValueError):
    """A control that cannot establish legality for a same-kernel edit."""


def bypass_reason(state, role: str = "incumbent") -> str | None:
    """Why deriving this state does not establish its legality, if it does not.

    ``state`` is a solution or the stored fields of one. ``NoReject`` turns every
    ``reject()`` into a pass, and a handwritten kernel is never derived at all.
    """
    if state.get("NoReject"):
        return f"NoReject suppresses the {role}'s legality checks"
    custom = state.get("CustomKernel") or {}
    handwritten = isinstance(custom, dict) and custom.get("name") and not custom.get("generated")
    if handwritten or state.get("CustomKernelName"):
        return "Handwritten kernels bypass assignDerivedParameters"
    return None


def require_checked(solution: Solution, role: str = "incumbent") -> None:
    """Refuse a solution whose legality TensileLite does not establish by deriving it.

    ``role`` names the solution in the reason. It is the ``incumbent`` a verdict is relative
    to, or the ``candidate`` a request derived. Both must pass.
    """
    if not solution["Valid"]:
        raise UnsupportedIncumbent(f"TensileLite marked the {role} invalid")
    if reason := bypass_reason(solution, role):
        raise UnsupportedIncumbent(reason)


class LegalityChecker:
    """Replay the control once, then each edit independently from the same incumbent."""

    def __init__(self, solution: Solution):
        require_checked(solution)
        self.solution = solution
        self.base, self.trace = _replay(solution, {})
        if not self.base["Valid"]:
            reasons = self.trace.terminal_reject_reasons
            raise UnsupportedIncumbent(f"Incumbent replay failed: {reasons}")
        self.active_signature = _signature(self.base, self.trace)

    def evaluate(self, param: str, to: int) -> LegalityVerdict:
        """Report generator legality, not runtime support or a measured win."""
        parameter = tunable_parameter(param)
        if not parameter.accepts(to) or to not in validParameters.get(param, ()):
            raise ValueError(f"Invalid {param} value: {to!r}")
        candidate, trace = _replay(self.solution, {param: to})
        reasons = []
        if not candidate["Valid"]:
            reasons = trace.terminal_reject_reasons or ["TensileLite invalidated the solution"]
        elif candidate[param] != to:
            reasons = [f"TensileLite normalized {param} to {candidate[param]}"]

        changes = {}
        if not reasons:
            keys = set(self.base) | set(candidate)
            for key in sorted(keys - {param}):
                before, after = self.base.get(key), candidate.get(key)
                if before != after or (key in self.base) != (key in candidate):
                    changes[key] = [_value(before), _value(after)]
        return LegalityVerdict(not reasons, reasons, changes, _signature(candidate, trace), trace)
