# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Reads per state copy during one derivation, the measurement behind the ``consumed`` question.

The derivation trace unions reads across every copy of the state a derivation makes. Those
are a pristine copy kept for a retry, the trial and the baseline of a layout choice, and
each attempt of a depth search. A read of a copy that is thrown away did not decide the
kernel. This module tags every read of a traced state with the copy it was made on and
follows which copy the returned state came from, so the two sets can be compared.

A copy inherits the reads its parent had when it was made. ``clear`` forgets them, and
``update`` from another tagged copy takes that copy's reads. An ``update`` from a plain
mapping brings values whose reads nobody saw, so the returned copy is then not identified.
The exception is a ``dict`` of scalars in which every value is the object this very copy
returned for the same key. The generator writes such a ``dict`` when it saves some inputs
before a retry and restores them.

The ledger follows copies, not values. It does not see an item assignment, and it cannot
tell a saved scalar from the same shared object, such as a small integer, that another
source supplied. Nothing here changes what the derivation computes; ``derive_per_copy``
checks that.
"""

from __future__ import annotations

import contextlib
import copy
import io
from dataclasses import dataclass, field

from ..derivation_trace import DerivationTrace, _TrackedState


@dataclass
class CopyLedger:
    """Every tagged copy of one derivation, with its parent, its reads and its content's sources."""

    parents: dict[int, int | None] = field(default_factory=dict)
    reads: dict[int, set[str]] = field(default_factory=dict)
    # Copies a copy's content was replaced or merged from since its last ``clear``.
    sources: dict[int, list[int]] = field(default_factory=dict)
    # Copies that took values from a mapping nobody traced.
    untagged: set[int] = field(default_factory=set)
    # Per copy and key, the scalars its own reads returned since its last ``clear``.
    held: dict[int, dict[str, list]] = field(default_factory=dict)
    clears: dict[int, int] = field(default_factory=dict)
    plain_copies: int = 0

    def new(self, parent: int | None) -> int:
        number = len(self.parents)
        self.parents[number] = parent
        self.reads[number] = set(self.reads[parent]) if parent is not None else set()
        self.held[number] = {}
        # A copy holds its parent's content, so it holds its provenance too. The provenance
        # is the values the parent took from an untraced mapping and the copies it merged from.
        self.sources[number] = list(self.sources[parent]) if parent is not None else []
        if parent is not None and parent in self.untagged:
            self.untagged.add(number)
        self.clears[number] = 0
        return number


# The types of a value that a restore may write back. A container can change after it is read.
_SCALARS = (bool, int, float, str, type(None))


class _CopyState(_TrackedState):
    """A traced state that also records each read against its own copy."""

    def __init__(self, state, trace, prefix="", ledger=None, parent=None):
        super().__init__(state, trace, prefix)
        self.ledger = ledger
        self.copy_id = ledger.new(parent)

    def _note(self, key):
        self.ledger.reads[self.copy_id].add(self.prefix + key)

    def _hold(self, key, value):
        if type(value) not in _SCALARS:
            return
        held = self.ledger.held[self.copy_id].setdefault(key, [])
        if not any(value is known for known in held):
            held.append(value)

    def _restores(self, other) -> bool:
        """Whether a ``dict`` only writes back scalars this copy returned for the same keys."""
        if type(other) is not dict:
            return False
        held = self.ledger.held[self.copy_id]
        return all(
            any(value is known for known in held.get(key, ())) for key, value in other.items()
        )

    def __getitem__(self, key):
        self._note(key)
        value = super().__getitem__(key)
        self._hold(key, value)
        return value

    def get(self, key, default=None):
        self._note(key)
        value = super().get(key, default)
        if dict.__contains__(self, key):
            self._hold(key, value)
        return value

    def __contains__(self, key):
        self._note(key)
        return super().__contains__(key)

    def clear(self):
        self.ledger.reads[self.copy_id] = set()
        self.ledger.sources[self.copy_id] = []
        self.ledger.held[self.copy_id] = {}
        self.ledger.untagged.discard(self.copy_id)
        self.ledger.clears[self.copy_id] += 1
        super().clear()

    def update(self, *others, **values):
        for other in [*others, values]:
            if isinstance(other, _CopyState):
                self.ledger.reads[self.copy_id] |= self.ledger.reads[other.copy_id]
                self.ledger.sources[self.copy_id].append(other.copy_id)
            elif other and not self._restores(other):
                self.ledger.untagged.add(self.copy_id)
        super().update(*others, **values)

    def copy(self):
        self.ledger.plain_copies += 1
        return super().copy()

    def __deepcopy__(self, memo):
        state = copy.deepcopy(dict(self), memo)
        return type(self)(state, self.trace, self.prefix, self.ledger, self.copy_id)

    def __reduce__(self):
        return dict, (dict(self),)


@dataclass
class CopyReads:
    """What one per-copy derivation found."""

    valid: bool
    identified: bool
    copies: int
    returned: set[str]
    union: set[str]
    plain_copies: int
    state: dict

    @property
    def differs(self) -> bool:
        return self.returned != self.union


def _identified(ledger: CopyLedger, number: int, seen: set[int]) -> bool:
    """Whether every value of a copy came from tagged copies whose own content is known."""
    if number in seen:
        return True
    seen.add(number)
    if number in ledger.untagged:
        return False
    return all(_identified(ledger, source, seen) for source in ledger.sources[number])


@contextlib.contextmanager
def trace_copies(state: dict):
    """Yield the derivation input, its union trace and its per-copy ledger."""
    trace, ledger = DerivationTrace(), CopyLedger()
    problem = state["ProblemType"]
    tracked = _CopyState(state, trace, "", ledger)
    try:
        tracked["InternalSupportParams"] = _CopyState(
            state["InternalSupportParams"], trace, "InternalSupportParams.", ledger
        )
        problem.state = _CopyState(problem.state, trace, "ProblemType.", ledger)
        yield tracked, trace, ledger
    finally:
        state.clear()
        state.update(tracked)
        for current in (problem, state.get("ProblemType")):
            if isinstance(getattr(current, "state", None), _CopyState):
                current.state = dict(current.state)
        if isinstance(state.get("InternalSupportParams"), _CopyState):
            state["InternalSupportParams"] = dict(state["InternalSupportParams"])


def _plain_state(solution) -> dict:
    from ...Common.Utilities import state as serialize
    from ..legality import _value

    return {key: serialize(_value(value)) for key, value in solution.getAttributes().items()}


def derive_per_copy(solution, edit: dict | None = None) -> CopyReads:
    """Derive one stored solution with per-copy read tags, as ``legality._replay`` derives it.

    The returned copy's reads are those of the top-level state at the end, with the
    reads of the problem type and support parameters it then holds.
    """
    from ...SolutionStructs.Solution import Solution

    clone = copy.copy(solution)
    clone._state = copy.deepcopy(solution.getAttributes())
    clone._name = None
    clone._state.update(edit or {})
    clone["AssignedProblemIndependentDerivedParameters"] = False
    clone["AssignedDerivedParameters"] = False
    with contextlib.redirect_stdout(io.StringIO()):
        with trace_copies(clone.getAttributes()) as (state, trace, ledger):
            Solution.assignDerivedParameters(
                state, clone.splitGSU, False, False, clone.isaInfoMap, clone.assembler.rocm_version
            )
            final = [state]
            for nested in (state.get("InternalSupportParams"), state["ProblemType"].state):
                if isinstance(nested, _CopyState):
                    final.append(nested)
            returned = set().union(*(ledger.reads[part.copy_id] for part in final))
            seen: set[int] = set()
            identified = all(_identified(ledger, part.copy_id, seen) for part in final)
    return CopyReads(
        valid=bool(clone["Valid"]),
        identified=identified,
        copies=len(ledger.parents),
        returned=returned,
        union=set(trace.reads),
        plain_copies=ledger.plain_copies,
        state=_plain_state(clone),
    )


def plain_state(solution, edit: dict | None = None) -> dict:
    """The same derivation without any tracing, for the equality check."""
    from ...SolutionStructs.Solution import Solution

    with contextlib.redirect_stdout(io.StringIO()):
        clone = copy.copy(solution)
        clone._state = copy.deepcopy(solution.getAttributes())
        clone._name = None
        clone._state.update(edit or {})
        clone["AssignedProblemIndependentDerivedParameters"] = False
        clone["AssignedDerivedParameters"] = False
        Solution.assignDerivedParameters(
            clone.getAttributes(),
            clone.splitGSU,
            False,
            False,
            clone.isaInfoMap,
            clone.assembler.rocm_version,
        )
    return _plain_state(clone)


# Reading a container itself is how the derivation reaches its fields, not a field.
_CONTAINERS = ("InternalSupportParams", "ProblemType")


def _fields(index, keys) -> set[str]:
    """The catalog fields of state keys. A scratch key no field holds is not a field read."""
    found = set()
    for key in keys:
        if key in _CONTAINERS:
            continue
        container, _, name = key.rpartition(".")
        field = index.of(name, container or None)
        if field in index.fields:
            found.add(field)
    return found


def consumed_records(document: dict, logic_file) -> list[dict]:
    """One ``reads`` record per accepted kernel, saying what its returned state copy consumed.

    The logic file must be the one a witness section of ``document`` was activated
    from, with the same bytes and as many solutions as the section has slots. The records
    name that section.

    ``hint`` is always ``"returned-copy"``. ``consumed``
    and ``read`` list the fields the returned copy read, ``union`` every copy's reads,
    for diagnostics, and ``discarded`` the fields only a thrown-away copy read. A kernel
    whose returned copy cannot be identified says so, and none of its reads is called
    consumed or read. The witnesses themselves are not changed.
    """
    from pathlib import Path

    from .activate import _load
    from .catalog import FieldIndex
    from .evidence import digest, record, witness_subject
    from .schema import SpaceError, slot_states

    path = Path(logic_file)
    source = digest(path.read_bytes())
    places = [
        place
        for place, section in enumerate(document["witnesses"])
        if section.get("source", {}).get("logic_sha256") == source
    ]
    if not places:
        raise SpaceError(
            f"{path.name} (sha256 {source[:12]}) is not a logic file this document was"
            " activated from: its reads cannot be attached"
        )
    place = places[0]
    section = document["witnesses"][place]
    _, _, logic, _, _ = _load(path.resolve())
    if len(logic.solutions) != section["slots"]:
        raise SpaceError(
            f"{path.name} loads {len(logic.solutions)} solutions, but its witness section has"
            f" {section['slots']} slots"
        )
    index = FieldIndex(document["catalog"])
    made = []
    for slot, state in enumerate(slot_states(section)):
        if state != "accepted":
            continue
        found = derive_per_copy(logic.solutions[slot])
        returned = sorted(_fields(index, found.returned))
        union = sorted(_fields(index, found.union))
        payload = {
            "copy": "returned" if found.identified else "unidentified",
            "consumed": returned if found.identified else [],
            "read": returned if found.identified else [],
            "union": union,
            "discarded": [name for name in union if name not in returned],
            "copies": found.copies,
            "identified": found.identified,
            "hint": "returned-copy",
        }
        made.append(
            record(
                witness_subject(section["ids"][slot], slot, place),
                "reads",
                payload,
                producer={"name": "derivation-copies"},
                source_digest=source,
            )
        )
    return made


__all__ = [
    "CopyReads",
    "consumed_records",
    "derive_per_copy",
    "plain_state",
    "trace_copies",
]
