# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Observe explicit state reads during a single TensileLite derivation."""

import copy
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import FrameType
from typing import Iterator

from ..SolutionStructs.Utilities import reject


@dataclass
class DerivationTrace:
    """An edge connects named reads since the previous write to the next write or reject."""

    reads: set[str] = field(default_factory=set)
    derivations: set[tuple[str, str]] = field(default_factory=set)
    legality: set[tuple[str, str]] = field(default_factory=set)
    components: dict[str, set[str]] = field(default_factory=dict)
    reject_reasons: list[str] = field(default_factory=list)
    # The file and line of each rejection, which is a call to reject() or a direct write
    # of Valid = False. One entry per reason, in the same order.
    reject_sites: list[tuple[str, int]] = field(default_factory=list)
    # Rejections that print whatever their caller was told. Library creation stops at the first.
    loud_reject_reasons: list[str] = field(default_factory=list)
    _pending: set[str] = field(default_factory=set, repr=False)
    _attempt_start: int = field(default=0, repr=False)

    @property
    def terminal_reject_reasons(self) -> list[str]:
        """Exclude refused attempts that the generator retried by resetting Valid."""
        return self.reject_reasons[self._attempt_start :]

    @property
    def terminal_reject_sites(self) -> list[tuple[str, int]]:
        """The call sites of ``terminal_reject_reasons``, in the same order."""
        return self.reject_sites[self._attempt_start :]

    def read(self, key: str, caller: FrameType) -> None:
        self.reads.add(key)
        self._pending.add(key)
        module = caller.f_globals["__name__"]
        if ".Components." in module or module.endswith(".Component"):
            self.components.setdefault(module, set()).add(key)

    def write(self, key: str, caller: FrameType, value=None) -> None:
        if key == "Valid" and value is True:
            self._attempt_start = len(self.reject_reasons)
        if caller.f_code is reject.__code__:
            reason = " ".join(map(str, caller.f_locals["args"]))
            flag = caller.f_locals.get("printSolutionRejectionReason")
            if not reason and isinstance(flag, str):
                reason = flag  # some callers pass their reason where the print flag goes
            if flag:
                self.loud_reject_reasons.append(reason)
            self.reject_reasons.append(reason)
            site = caller.f_back
            self.reject_sites.append((site.f_code.co_filename, site.f_lineno) if site else ("", 0))
            self.legality.update((source, reason) for source in self._pending)
        elif key == "Valid" and value is False:
            # A direct write of Valid = False refuses without a message, and its site names
            # the rule. The reason is empty, as for a reject() call that gave none.
            self.reject_reasons.append("")
            self.reject_sites.append((caller.f_code.co_filename, caller.f_lineno))
            self.legality.update((source, "") for source in self._pending)
        else:
            self.derivations.update((source, key) for source in self._pending)
        self._pending.clear()


class _WrittenState(dict):
    """Report named writes only during an explicit derivation trace.

    Copies within a replay share its trace. Pickling yields a plain dictionary,
    so observers never follow the solution to a worker process.
    """

    def __init__(self, state, trace, prefix=""):
        super().__init__(state)
        self.trace, self.prefix = trace, prefix

    def __setitem__(self, key, value):
        self.trace.write(self.prefix + key, sys._getframe(1), value)
        super().__setitem__(key, value)

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def pop(self, key, *default):
        if key in self:
            self.trace.write(self.prefix + key, sys._getframe(1))
        return super().pop(key, *default)

    def __deepcopy__(self, memo):
        return type(self)(copy.deepcopy(dict(self), memo), self.trace, self.prefix)

    def __reduce__(self):
        return dict, (dict(self),)


class _TrackedState(_WrittenState):
    """Also report named reads, which connect each write and rejection to its inputs."""

    def __getitem__(self, key):
        self.trace.read(self.prefix + key, sys._getframe(1))
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.trace.read(self.prefix + key, sys._getframe(1))
        return super().get(key, default)

    def __contains__(self, key):
        self.trace.read(self.prefix + key, sys._getframe(1))
        return super().__contains__(key)


@contextmanager
def trace_derivation(
    state: dict, *, enabled: bool = True, reads: bool = True
) -> Iterator[tuple[dict, DerivationTrace]]:
    """Yield the derivation input and its trace, never installing a process-wide hook.

    Without ``reads`` the trace keeps only the rejection reasons, which costs far less
    when thousands of edits are replayed.
    """
    trace = DerivationTrace()
    if not enabled:
        yield state, trace
        return

    observe = _TrackedState if reads else _WrittenState
    problem = state["ProblemType"]
    tracked = observe(state, trace)
    try:
        tracked["InternalSupportParams"] = observe(
            state["InternalSupportParams"], trace, "InternalSupportParams."
        )
        problem.state = observe(problem.state, trace, "ProblemType.")
        yield tracked, trace
    finally:
        state.clear()
        state.update(tracked)
        for current in (problem, state.get("ProblemType")):
            if isinstance(getattr(current, "state", None), _WrittenState):
                current.state = dict(current.state)
        if isinstance(state.get("InternalSupportParams"), _WrittenState):
            state["InternalSupportParams"] = dict(state["InternalSupportParams"])
