# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Evaluate structural edits of incumbent kernels with the live solution generator.

A structural parameter is stored solution state that no launch can override. Editing
one means patching the logic file and rebuilding the library, which derives the
patched solution again. Each candidate value is loaded the way library creation loads
a patched logic file, through LibraryIO and from the fields the file stores. Verdicts,
re-derived state and patches therefore come from TensileLite, not from a model of it.
"""

from __future__ import annotations

import contextlib
import io
import json
from collections import defaultdict
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import dataclass, field
from functools import cache, cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import yaml

from .. import LibraryIO
from ..Common.GlobalParameters import defaultInternalSupportParams, defaultSolution
from ..Common.ValidParameters import newMIValidParameters, validParameters, validParametersForArch
from ..ExecutionPolicy import normalize_execution_policy
from ..SolutionStructs.Naming import getKernelCompileKey, getKernelNameMin, getSolutionNameMin
from ..SolutionStructs.Solution import Solution
from ..SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
from .derivation_trace import trace_derivation
from .legality import UnsupportedIncumbent, _value, bypass_reason, require_checked
from .logic_loader import _load_with_metadata
from .parameters import tunable_parameters
from .planner import _problem_state, _source
from .schema import SOLUTION_SCHEME, STRUCTURE_SCHEMA, digest
from .space.rules import raised_by_rule
from .space.schema import RAISED

SCHEMA = STRUCTURE_SCHEMA
ID_SCHEME = SOLUTION_SCHEME
TABLE = Path(__file__).with_name("structural_parameters.json")
TABLE_SCHEMA = "kintsugi.structural-parameters/1"
NEIGHBORS = ("adjacent", "registry", "scale", "wave_tile", "wave_group", "none")
ADJACENT = 1
# The wave tile and wave group are stored together with the workgroup they imply.
GEOMETRY = ("MIWaveTile", "MIWaveGroup")
NAMES = ("SolutionNameMin", "KernelNameMin")
# State the Solution constructor sets itself, whatever the logic file stores.
CONSTRUCTED = ("ProblemType", "ISA", "CodeObjectVersion", "CUCount", "DeviceNames")
UNEXPLAINED = "TensileLite invalidated the solution"
# How a request is refused that derives, but whose patch the logic file cannot hold.
UNSETTLED = "The fields this edit stores do not load as derived"
# The matrix-instruction family is the instruction, the geometry it converts to and the keys
# the conversion writes. The generator decides them together, so a release never frees one.
MI_FAMILY = frozenset(newMIValidParameters)
# A verdict is obtained from one solution loaded alone, never from its whole file.
SCOPE = "isolated"
# Part of the error text with which reject() fails a library build when a rejection prints.
LOUD = "Any rejection of a LibraryLogic is not expected"
# Identity and bookkeeping of a stored solution, never part of an edit.
IDENTITY = frozenset(
    {
        "SolutionIndex",
        "SolutionUID",
        "ProblemType",
        "AssignedDerivedParameters",
        "AssignedProblemIndependentDerivedParameters",
        "Valid",
        "Kernel",
        *NAMES,
    }
)


@dataclass(frozen=True)
class StructuralParameter:
    """One stored parameter whose neighbouring values Kintsugi replays.

    ``neighbors`` names how candidate values are chosen. ``registry`` takes every
    other value TensileLite accepts, ``adjacent`` the nearest registered value on
    each side, ``scale`` half, three quarters, one and a half times and twice the
    stored value, ``wave_tile`` and ``wave_group`` one step along M or N, and
    ``none`` proposes nothing but keeps the parameter editable.
    """

    name: str
    label: str
    group: str
    description: str
    neighbors: str


@dataclass(frozen=True)
class StructuralTable:
    parameters: Mapping[str, StructuralParameter]
    groups: tuple[tuple[str, str], ...]
    quantities: tuple[Mapping[str, str], ...]


def _texts(entry: object, names: tuple[str, ...], kind: str) -> list[str]:
    if not isinstance(entry, dict):
        raise ValueError(f"Each {kind} must be a JSON object")
    values = [entry.get(name) for name in names]
    if not all(isinstance(value, str) and value for value in values):
        raise ValueError(f"A {kind} needs non-empty {', '.join(names)}")
    return values


@cache
def structural_table(table: Path = TABLE) -> StructuralTable:
    """Load and validate the table. A structural parameter is never also runtime-tunable."""
    document = json.loads(Path(table).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != TABLE_SCHEMA:
        raise ValueError(f"{table} is not a {TABLE_SCHEMA} document")
    groups = tuple(
        tuple(_texts(entry, ("name", "label"), "group")) for entry in document.get("groups") or []
    )
    quantities = tuple(
        MappingProxyType(
            dict(
                zip(
                    ("key", "label", "unit", "description"),
                    _texts(entry, ("key", "label", "unit", "description"), "quantity"),
                )
            )
        )
        for entry in document.get("quantities") or []
    )
    parameters = {}
    for entry in document.get("parameters") or []:
        fields = _texts(
            entry, ("name", "label", "group", "description", "neighbors"), "structural parameter"
        )
        parameter = StructuralParameter(*fields)
        if parameter.group not in dict(groups):
            raise ValueError(f"{parameter.name}: unknown group {parameter.group!r}")
        if parameter.neighbors not in NEIGHBORS:
            raise ValueError(f"{parameter.name}: unknown neighbors {parameter.neighbors!r}")
        if parameter.name in tunable_parameters():
            raise ValueError(f"{parameter.name} is runtime-tunable, not structural")
        if parameter.name in parameters:
            raise ValueError(f"{table}: duplicate name {parameter.name}")
        parameters[parameter.name] = parameter
    labels = [parameter.label for parameter in parameters.values()]
    if not parameters or len(set(labels)) != len(labels):
        raise ValueError(f"{table} needs parameters with unique labels")
    if len({entry["key"] for entry in quantities}) != len(quantities):
        raise ValueError(f"{table}: duplicate quantity")
    return StructuralTable(MappingProxyType(parameters), groups, quantities)


def structural_parameters() -> Mapping[str, StructuralParameter]:
    """The structural parameters by TensileLite name, in table order."""
    return structural_table().parameters


def structural_parameter(name: str) -> StructuralParameter:
    parameters = structural_parameters()
    if name in tunable_parameters():
        raise ValueError(
            f"{name} is runtime-tunable, not structural: a launch overrides it, so a run tests it"
        )
    if name not in parameters:
        raise ValueError(
            f"{name!r} is not a structural parameter; supported: {', '.join(parameters)}"
        )
    return parameters[name]


# Values ------------------------------------------------------------------------------


def is_pair(value: object) -> bool:
    """Whether a value is two positive integers, as a wave tile or wave group is stored."""
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(type(item) is int and item > 0 for item in value)
    )


_pair = is_pair  # deprecated alias


def registered_values(name: str, arch: str | None = None) -> list | None:
    """The values TensileLite registers for a parameter, or None when it lists none.

    ``arch`` selects the registry of that architecture, which is wider than the base
    table where an architecture resolves a parameter through a solver.
    """
    table = validParametersForArch(arch) if arch else validParameters
    values = table.get(name)
    return list(values) if isinstance(values, (list, tuple)) else None


_registry = registered_values  # deprecated alias


def same(first: object, second: object) -> bool:
    """Typed equality, all the way down. True is not 1 and 1 is not 1.0.

    A list and a tuple with the same items are one value, as a logic file stores them.
    """
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(map(same, first, second))
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        return first.keys() == second.keys() and all(
            same(value, second[key]) for key, value in first.items()
        )
    return type(first) is type(second) and first == second


_same = same  # deprecated alias


def check_value(name: str, value: object, arch: str | None = None) -> None:
    """Raise ValueError unless TensileLite's registry accepts this value for the parameter."""
    parameter = structural_parameter(name)
    if name in GEOMETRY:
        if not is_pair(value):
            raise ValueError(f"{name} expects two positive integers, for example [2, 4]")
        return
    registry = registered_values(parameter.name, arch)
    if registry is None or not any(same(value, known) for known in registry):
        raise ValueError(f"{value!r} is not a registered {name} value")


def _steps(size: int) -> list[int]:
    return [size // 2 if size % 2 == 0 else 0, size - 1, size + 1, size * 2]


def neighbors(parameter: StructuralParameter, stored: object, arch: str | None = None) -> list:
    """Candidate values next to the stored one, in a fixed order and without repeats.

    ``arch`` selects the registry the neighbours are taken from.
    """
    policy = parameter.neighbors
    found: list = []

    def add(value):
        if not any(same(value, known) for known in (stored, *found)):
            found.append(value)

    if policy == "none":
        return found
    if policy == "wave_tile":
        for axis in (0, 1):
            for target in _steps(stored[axis]):
                if target >= 1:
                    add([target if place == axis else size for place, size in enumerate(stored)])
        return found
    if policy == "wave_group":
        first, second = stored
        half = [size // 2 if size % 2 == 0 else 0 for size in stored]
        for value in (
            [half[0], second],
            [first * 2, second],
            [first, half[1]],
            [first, second * 2],
            [second, first],
            [half[0], second * 2],
            [first * 2, half[1]],
        ):
            if min(value) >= 1:
                add(value)
        return found
    registry = registered_values(parameter.name, arch) or []
    if policy == "registry" or type(stored) is bool:
        for value in registry:
            add(value)
        return found
    numbers = sorted(value for value in registry if type(value) is int)
    if policy == "scale":
        for value in (stored // 2, stored * 3 // 4, stored * 3 // 2, stored * 2):
            if value in numbers:
                add(value)
        return found
    for value in [value for value in numbers if value < stored][-ADJACENT:]:
        add(value)
    for value in [value for value in numbers if value > stored][:ADJACENT]:
        add(value)
    return found


_neighbors = neighbors  # deprecated alias


# Replay ------------------------------------------------------------------------------


def _convert(solution: Solution, tile: list, group: list) -> dict:
    """Let TensileLite turn a wave tile and wave group into the workgroup it stores."""
    state = solution.getAttributes()
    instruction = [*state["MIBlock"][:5], *tile, *group]
    return matrixInstructionToMIParameters(
        instruction,
        state["ISA"],
        state["WavefrontSize"],
        state["ProblemType"],
        state["WorkGroup"],
        solution.isaInfoMap,
        state.get("SourceSwap", False),
    )


def _geometry_reason(solution: Solution) -> str | None:
    """Why the wave geometry of this kernel cannot be edited, if it cannot."""
    state = solution.getAttributes()
    if not state.get("EnableMatrixInstruction") or len(state.get("MIBlock") or ()) != 6:
        return "Not a matrix-instruction kernel"
    if not all(is_pair(state.get(name)) for name in GEOMETRY):
        return "No stored wave tile and wave group"
    try:
        converted = _convert(solution, state["MIWaveTile"], state["MIWaveGroup"])
    except (ArithmeticError, KeyError, IndexError, TypeError, ValueError) as error:
        return f"TensileLite cannot convert the stored wave geometry: {error}"
    for name in (*GEOMETRY, "WorkGroup"):
        if list(converted[name]) != list(state[name]):
            return f"TensileLite derives a different {name} from the stored wave geometry"
    return None


def state_changes(solution: Solution, edits: Mapping[str, object]) -> dict:
    """The stored keys an edit sets. Wave geometry also sets the workgroup that follows it.

    A key the edit pins itself is stored exactly as pinned, never as the conversion
    rewrote it. The conversion only fills the keys the request left open, and the
    generator then decides whether the pins it was given hold together.
    """
    changes = dict(edits)
    if any(name in changes for name in GEOMETRY):
        state = solution.getAttributes()
        tile = list(changes.get("MIWaveTile", state["MIWaveTile"]))
        group = list(changes.get("MIWaveGroup", state["MIWaveGroup"]))
        converted = _convert(solution, tile, group)
        changes.update(
            {name: list(converted[name]) for name in (*GEOMETRY, "WorkGroup") if name not in edits}
        )
    return changes


_state_changes = state_changes  # deprecated alias


def _differs(first: Solution, second: Solution) -> bool:
    """Whether two solutions hold different state, compared typed, so True is not 1."""
    keys = (set(first) | set(second)) - IDENTITY
    return any(
        (key in first) != (key in second)
        or not same(_value(first.get(key)), _value(second.get(key)))
        for key in keys
    )


class Library:
    """Load one stored solution exactly as library creation does, through LibraryIO.

    The solution is loaded alone, in a copy of its logic file that holds no other
    solution, so each candidate costs one derivation instead of one per kernel.
    """

    def __init__(self, path: Path, solutions: list, loader: Mapping | None = None):
        """``loader`` is the input a parse of the file already read, as ``Activation``
        keeps it. It holds the header, problem type, table and first row, with the stored
        entries. Without it the file is read again."""
        if loader is None:
            document = LibraryIO.read(str(path), customizedLoader=True)
            if isinstance(document, list):
                document = LibraryIO.parseLibraryLogicList(document, str(path))
            replaced = ("Solutions", "ProblemType", "ExactLogic", "Library")
            loader = {
                "header": {key: value for key, value in document.items() if key not in replaced},
                "problem": document["ProblemType"],
                "table": document.get("Library"),
                "exact": document.get("ExactLogic"),
                "entries": document["Solutions"],
            }
        self.path = str(path)
        self.header = loader["header"]
        self.arch = self.header.get("ArchitectureName")
        # What the loader's type-mismatch collector held after the latest load.
        self.mismatches: dict = {}
        self.entries = loader["entries"]
        self.problem = loader["problem"]
        self.table = loader["table"]
        exact = loader["exact"]
        # One row that selects the only solution; its sizes do not enter the derivation.
        self.rows = [[list(exact[0][0]), [0, *exact[0][1][1:]]]] if exact else exact
        if not solutions:
            raise ValueError("The logic file stores no solution")
        self.tools = solutions[0]  # the assembler and ISA table every solution of a file shares

    def load(self, entry: Mapping) -> Solution:
        data = dict(self.header)
        data["ProblemType"] = deepcopy(self.problem)
        data["Solutions"] = [deepcopy(dict(entry))]
        data["ExactLogic"] = deepcopy(self.rows)
        if self.table is not None:
            data["Library"] = dict(self.table, table=deepcopy(self.rows) if self.rows else [0, 1])
        with contextlib.redirect_stdout(io.StringIO()):
            logic = LibraryIO.parseLibraryLogicData(
                data,
                self.path,
                self.tools.assembler,
                splitGSU=self.tools.splitGSU,
                printSolutionRejectionReason=False,
                printIndexAssignmentInfo=False,
                isaInfoMap=self.tools.isaInfoMap,
                lazyLibraryLoading=False,
            )
        self.mismatches = dict(getattr(logic, "typeMismatches", None) or {})
        if len(logic.solutions) != 1:
            raise ValueError("LibraryIO skipped the solution")
        return logic.solutions[0]


_Library = Library  # deprecated alias


def constructed(entry: Mapping, defaults: Mapping, base: Solution) -> dict:
    """The state the Solution constructor holds for a stored entry before it derives anything.

    LibraryIO and the constructor fill and normalize the entry with the helpers used
    here. Values the constructor sets itself are those of the incumbent, ``base``.
    """
    config = LibraryIO.fillSolutionDefaults(deepcopy(dict(entry)), dict(defaults))
    config.setdefault("CustomKernelName", defaultSolution.get("CustomKernelName", ""))
    config = normalize_execution_policy(config, config.get("_ExplicitExecutionPolicyKeys"))
    config.pop("_ExplicitExecutionPolicyKeys", None)
    state = {key: deepcopy(config.get(key, default)) for key, default in defaultSolution.items()}
    support = config.get("InternalSupportParams") or {}
    state["InternalSupportParams"] = {
        key: deepcopy(support.get(key, default))
        for key, default in defaultInternalSupportParams.items()
    }
    for key, value in config.items():
        state.setdefault(key, deepcopy(value))
    owned = base.getAttributes()
    state.update({key: deepcopy(owned[key]) for key in CONSTRUCTED if key in owned})
    state["Valid"] = True
    return state


_constructed = constructed  # deprecated alias


def raised(error: BaseException) -> str:
    """Report a failure TensileLite raised as ``RAISED``, its type and its message."""
    return f"{RAISED}{type(error).__name__}: {error}"


_raised = raised  # deprecated alias


class _Reasons(list):
    """Rejection reasons that also know where in the generator each one was made.

    It is a plain list of text everywhere a verdict is read; ``sites`` holds the file
    and line of each rejection, for the queries that name the rule behind a refusal.
    """

    def __init__(self, reasons, sites=()):
        super().__init__(reasons)
        self.sites = [tuple(site) for site in sites]


def explain_refusal(
    entry: Mapping, defaults: Mapping, base: Solution, loaded, failure, crashed: bool = False
) -> tuple:
    """The refused solution and the generator's own reasons, or nothing it can vouch for.

    LibraryIO derives without saying why it refuses. Deriving the same input again
    under a trace does. ``loaded`` is the refused solution, or None when the loader
    raised ``failure`` instead. The probe's reasons count when it

    - made a rejection that always prints, where the loader stops with its
      "rejection of a LibraryLogic" error,
    - refuses a solution on which the loader then failed, in the same way if the
      failure was in the derivation itself, or
    - refuses and ends in the very state the loader reached.

    ``crashed`` admits only the first two. A loader failure counts as the refusal only if
    the derivation itself rejected and then failed in exactly the same way.
    """
    probe, trace, crash = copy(base), None, None
    probe._name = None
    try:
        probe._state = constructed(entry, defaults, base)
        # A rejection that always prints raises for a solution that has an index, before
        # the trace can record it. The index is only a label, so the probe leaves it out.
        probe._state.pop("SolutionIndex", None)
        probe["AssignedProblemIndependentDerivedParameters"] = False
        probe["AssignedDerivedParameters"] = False
        with trace_derivation(probe.getAttributes(), reads=False) as (state, trace):
            Solution.assignDerivedParameters(
                state, probe.splitGSU, False, False, probe.isaInfoMap, probe.assembler.rocm_version
            )
    except (Exception, SystemExit) as error:
        crash = raised(error)
    if trace is None:
        return None, []
    reasons = [reason or UNEXPLAINED for reason in trace.terminal_reject_reasons]
    # Where each terminal reason was rejected, for whoever asks which rule refused.
    reasons = _Reasons(reasons, trace.terminal_reject_sites)
    if loaded is None and LOUD in failure:
        loud = [reason or UNEXPLAINED for reason in trace.loud_reject_reasons[:1]]
        sites = [
            site
            for reason, site in zip(trace.reject_reasons, trace.reject_sites)
            if reason in trace.loud_reject_reasons[:1]
        ][:1]
        return (probe, _Reasons(loud, sites)) if loud else (None, [])
    if loaded is None:
        agrees = crash == failure if crash or crashed else not probe["Valid"]
        return (probe, reasons) if agrees and reasons else (None, [])
    if crash or probe["Valid"] or _differs(probe, loaded):
        return None, []
    return probe, reasons


_explain = explain_refusal  # deprecated alias


def _lds(solution: Solution | None) -> dict | None:
    """LDS bytes against the device limit, from the state the derivation left behind."""
    if solution is None:
        return None
    used, limit = solution.get("LdsNumBytes"), solution.get("MaxLDS")
    if type(used) is not int or type(limit) is not int or limit <= 0:
        return None
    return {"used": used, "limit": limit}


def _quantities(solution: Solution) -> dict:
    """The named quantities of one derived kernel."""
    return {
        entry["key"]: _value(solution.get(entry["key"])) for entry in structural_table().quantities
    }


def _serialized(solution: Solution) -> dict:
    """Solution state in the plain values a logic file stores."""
    return {
        key: _value(value) for key, value in solution.getAttributes().items() if key not in IDENTITY
    }


def _kernel(solution: Solution) -> Solution:
    """The kernel view TensileLite names, without marking the solution itself."""
    return deepcopy(solution).getKernels()[0]


class Uncertified(Exception):
    """A candidate whose derivation cannot certify it, whatever state it ended in."""


_Uncertified = Uncertified  # deprecated alias


class _Unchecked(Uncertified):
    """A candidate the generator derived without the checks that establish legality."""


class _Indeterminate(Uncertified):
    """A load that failed in a way no rule of the generator decided, such as a missing tool,
    an unexpected exception or a conversion that could not be carried out. It answers nothing."""

    def __init__(self, cause: str):
        super().__init__(cause)
        self.cause = cause


class _Mismatched(Uncertified):
    """A candidate with a value of the wrong type, which library creation refuses.

    ``reasons`` holds one sentence per mismatch the loader collected. They are kept, so
    the refusal says which value had which type.
    """

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = list(reasons)


def _mismatch_reasons(mismatches: Mapping) -> list[str]:
    """One reason per type mismatch the loader collected, in a fixed order."""
    return [
        f"TensileLite expects {expected} for {name}, not {actual} "
        f"{', '.join(sorted(entry['values']))}"
        for (name, actual, expected), entry in sorted(mismatches.items())
    ]


@dataclass
class Answer:
    """The two answers of one request, and what each was derived from.

    ``fixed`` is the verdict of the request exactly as pinned, every other stored input
    held. ``released`` is the verdict of another request, the same pins with the
    companion values left to the generator. It is set only when the fixed request was
    refused and the generator then accepted a closure, and it is legal only if that
    closure also reloads from the fields its patch stores. ``solutions`` holds the
    derived solution behind each accepted or normalized answer, and ``requests`` the
    stored values each answer asked for, wave geometry converted to the workgroup.
    """

    fixed: dict
    released: dict | None = None
    solutions: dict = field(default_factory=dict)
    requests: dict = field(default_factory=dict)

    def final(self) -> dict:
        """The one verdict of ``evaluate``, which is the released answer where there is one."""
        return self.released if self.released is not None else self.fixed


class Incumbent:
    """One stored solution, loaded alone, ready to evaluate edits of the fields it stores."""

    def __init__(
        self, library: Library, solution: Solution, slot: int, stored: Mapping, defaults: Mapping
    ):
        require_checked(solution)
        self.library = library
        self.entry = library.entries[slot]
        self.stored = stored
        self.defaults = defaults
        try:
            base = library.load(self.entry)
        except (Exception, SystemExit) as error:
            raise UnsupportedIncumbent(
                f"TensileLite cannot load the solution on its own: {error}"
            ) from error
        if library.mismatches:
            raise UnsupportedIncumbent(
                "Library creation refuses the incumbent's types: "
                + "; ".join(_mismatch_reasons(library.mismatches))
            )
        if not base["Valid"] or _differs(base, solution):
            raise UnsupportedIncumbent(
                "The solution loads differently on its own than in its logic file"
            )
        self.base = base
        self.state = _serialized(base)
        self.quantities = _quantities(base)
        self.key = getKernelCompileKey(base.getAttributes(), base.splitGSU)
        self.geometry_reason = _geometry_reason(base)
        kernel = _kernel(base)
        current = {
            "SolutionNameMin": getSolutionNameMin(kernel, base.splitGSU),
            "KernelNameMin": getKernelNameMin(kernel, base.splitGSU),
        }
        # Library creation names every solution again. Stored names are rewritten only when
        # they already follow the generator's naming, so a patch never mixes two schemes.
        self.rename = all(stored.get(name) == current[name] for name in NAMES)

    @cached_property
    def companions(self) -> dict:
        """The companion values, searched for the first time a request needs them.

        The matrix-instruction family is never released. The generator decides the
        instruction and its geometry together, so freeing one key would answer a request
        nobody made.
        """
        return self._companions(MI_FAMILY)

    def _attempt(self, changes: Mapping[str, object], kept, removed=(), explain=True) -> tuple:
        """Load the incumbent with these stored values. ``kept`` names those that must survive.

        ``explain`` asks the generator why a refused load was refused. A caller that only
        needs to know whether the load was refused, such as a retry whose reasons are
        never reported, leaves it off and is given the loader's own failure instead.
        """
        entry = {**self.entry, **deepcopy(dict(changes))}
        for key in removed:
            entry.pop(key, None)
        # A request that switches the generator's checks off cannot be certified by them.
        if reason := bypass_reason({**self.defaults, **entry}, "candidate"):
            raise _Unchecked(reason)
        attributed = None
        try:
            candidate, failure = self.library.load(entry), UNEXPLAINED
            refusal = failure
        except (Exception, SystemExit) as error:
            candidate, failure = None, raised(error)
            refusal = f"{type(error).__name__}: {error}"
            # A raise of the rule inventory is a refusal the generator made on purpose.
            if site := raised_by_rule(error):
                attributed = _Reasons([refusal], [site])
        if candidate is not None:
            # The checks that establish the incumbent's legality establish the candidate's.
            if candidate["Valid"]:
                try:
                    require_checked(candidate, "candidate")
                except UnsupportedIncumbent as unchecked:
                    raise _Unchecked(str(unchecked)) from unchecked
            elif reason := bypass_reason(candidate, "candidate"):
                raise _Unchecked(reason)
        # Library creation is fatal on a type mismatch, so the load that collected one
        # certifies nothing, even where the derivation left the solution valid.
        if candidate is not None and self.library.mismatches:
            raise _Mismatched(_mismatch_reasons(self.library.mismatches))
        if candidate is None and attributed is None and LOUD not in failure:
            # The loader raised and no rule raised it. Only the generator's own derivation,
            # failing the same way after it rejected, makes that a refusal; anything else,
            # such as a missing tool, decided nothing.
            refused, reasons = explain_refusal(entry, self.defaults, self.base, None, failure)
            if not reasons:
                raise _Indeterminate(failure)
            return refused, reasons
        if candidate is None or not candidate["Valid"]:
            if explain:
                refused, reasons = explain_refusal(
                    entry, self.defaults, self.base, candidate, failure
                )
                if reasons:
                    return refused, reasons
            # Here the loader either refused the solution or stopped at a rejection that
            # always prints. Both are the generator's own refusal.
            return candidate, attributed or [refusal]
        # A pin is kept only if the generator holds the very value asked for. True is
        # not 1, so a request the generator read as another type was replaced.
        reasons = [
            f"TensileLite normalized {key} to {_value(candidate.get(key))}"
            for key in kept
            if not same(_value(candidate.get(key)), _value(changes[key]))
        ]
        return candidate, reasons

    def _same(self, first: Solution, second: Solution, written=()) -> bool:
        """Whether two derivations give one kernel.

        They must agree on the kernel's compile key, on the named quantities and on
        every field the logic file stores or a patch writes. State that only records
        how a value was given, such as whether it was automatic, is not compared.
        """
        stored = (set(self.stored) | set(self.defaults) | set(written)) - IDENTITY
        keys = [
            getKernelCompileKey(solution.getAttributes(), solution.splitGSU)
            for solution in (first, second)
        ]
        return (
            keys[0] == keys[1]
            and same(_quantities(first), _quantities(second))
            and all(same(_value(first.get(key)), _value(second.get(key))) for key in stored)
        )

    def _companions(self, decisions=MI_FAMILY) -> dict:
        """Stored values the generator also picks when it is left to choose.

        Releasing all of them to TensileLite's automatic value derives the incumbent again,
        so they are safe to derive once more when an edit conflicts with a stored value.
        A value the file does not store is already the generator's to choose.
        ``decisions`` are parameters that are never released.
        """
        stored = {**self.defaults, **self.entry}
        eligible = {}
        for key, default in defaultSolution.items():
            registry = registered_values(key, self.library.arch)
            if type(default) is not int or default != -1 or registry is None or -1 not in registry:
                continue
            if key in decisions or type(stored.get(key)) is not int or stored[key] == -1:
                continue
            eligible[key] = stored[key]
        found = self._viable(eligible)
        if found is not None or not eligible:
            return found or {}
        # Released together they fail, for example where the generator cannot choose one
        # of them automatically for this kernel. Grow a set one value at a time instead,
        # keeping each value whose release still derives the incumbent again.
        found = {}
        for key, value in eligible.items():
            grown = self._viable({**found, key: value})
            if grown is not None and found.items() <= grown.items():
                found = grown
        return found

    def _viable(self, released: Mapping) -> dict | None:
        """The part of ``released`` the generator chooses as stored, or None if it fails.

        The values are released to the generator's automatic choice together. A value it
        chooses otherwise is an explicit choice of the file. It is kept and the rest is
        asked again. The set is viable when what remains derives the incumbent again.
        """
        released = dict(released)
        while released:
            try:
                candidate, reasons = self._attempt(dict.fromkeys(released, -1), (), explain=False)
            except Uncertified:
                return None
            if candidate is None or reasons:
                return None
            chosen = [key for key, value in released.items() if not same(candidate.get(key), value)]
            if not chosen:
                return released if self._same(self.base, candidate) else None
            for key in chosen:  # an explicit choice is kept, and the rest is asked again
                del released[key]
        return released

    def _changes(self, candidate: Solution, requested) -> tuple[dict, list]:
        """Stored fields a legal edit rewrites, and stored fields the edited kernel lacks."""
        after = _serialized(candidate)
        changes, removed = {}, []
        for key in sorted(set(self.state) | set(after)):
            if key in self.state and key in after and same(self.state[key], after[key]):
                continue  # the edit does not reach this field
            known = key in self.stored or key in self.defaults
            if not known and key not in requested:
                continue  # the build derives state this logic file never stored
            if key not in after:
                if key in self.stored:
                    removed.append(key)
                continue
            if key in self.stored:
                before = self.stored[key]
            else:
                before = self.defaults[key] if key in self.defaults else self.state.get(key)
            if not known or not same(before, after[key]):  # True is not 1
                changes[key] = [before, after[key]]
        if self.rename:
            kernel = _kernel(candidate)
            names = {
                "SolutionNameMin": getSolutionNameMin(kernel, candidate.splitGSU),
                "KernelNameMin": getKernelNameMin(kernel, candidate.splitGSU),
            }
            for name in NAMES:
                if names[name] != self.stored[name]:
                    changes[name] = [self.stored[name], names[name]]
        return dict(sorted(changes.items())), removed

    def evaluate(self, edits: Mapping[str, object]) -> dict:
        """Load the incumbent with parameter edits and report what the generator derives.

        A refused edit is tried once more with the companion values released. If the
        generator then accepts it, the edit is legal together with the values it chose.
        A candidate that bypasses the generator's checks is never legal. Its verdict is
        ``indeterminate`` and says why. Neither is one with a value of the wrong type,
        which library creation refuses, nor one on which the generator failed without
        a rule to name. That verdict is ``indeterminate`` too. Every verdict names its
        ``scope`` and its ``mode``. The mode is ``fixed`` when every other stored input is
        held, and ``released`` when the request is refused that way and accepted with
        companion values re-derived. Every edit is a pin, a value equal to the stored one
        included, so a pinned companion is never released. ``answer`` keeps both answers.
        """
        return self.answer(edits).final()

    def answer(self, edits: Mapping[str, object], *, release: bool = True) -> Answer:
        """The fixed answer of one request and, where it was refused, the released one.

        ``release=False`` asks only the fixed request. Nothing raised while answering is
        a refusal. An exception the generator did not attribute to a rule ends the
        request as ``indeterminate``, with what was raised.
        """
        try:
            return self._answer(edits, release)
        except _Indeterminate as failed:
            verdict = self._verdict(None, [failed.cause], indeterminate=failed.cause)
            return Answer(verdict, requests={"fixed": dict(edits)})
        except _Unchecked as unchecked:
            verdict = self._verdict(None, [str(unchecked)])
            verdict["indeterminate"] = str(unchecked)
            return Answer(verdict, requests={"fixed": dict(edits)})
        except _Mismatched as mismatched:
            verdict = self._verdict(None, mismatched.reasons)
            verdict["type_mismatches"] = mismatched.reasons
            return Answer(verdict, requests={"fixed": dict(edits)})
        except (Exception, SystemExit) as error:
            cause = raised(error)
            verdict = self._verdict(None, [cause], indeterminate=cause)
            return Answer(verdict, requests={"fixed": dict(edits)})

    def _answer(self, edits: Mapping[str, object], release: bool) -> Answer:
        # A request that switches the checks off is unchecked before anything else is
        # asked of it, the conversion of its wave geometry included.
        if reason := bypass_reason({**self.defaults, **self.entry, **edits}, "candidate"):
            raise _Unchecked(reason)
        try:
            changes = state_changes(self.base, edits)
        except (Exception, SystemExit) as error:
            # A conversion that raises was not decided by a rule unless one raised it.
            message = f"TensileLite cannot convert the wave geometry: {raised(error)}"
            if site := raised_by_rule(error):
                verdict = self._verdict(None, _Reasons([message], [site]))
            else:
                verdict = self._verdict(None, [message], indeterminate=message)
            return Answer(verdict, requests={"fixed": dict(edits)})
        requests = {"fixed": changes}
        candidate, reasons = self._attempt(changes, changes)
        if candidate is None or not reasons:
            verdict, result = self._settled(candidate, reasons, changes)
            return Answer(verdict, solutions={"fixed": result}, requests=requests)
        if candidate["Valid"]:
            # The request asked for a value the generator replaces, such as an automatic one.
            # The logic file cannot store it, so it is not a value next to the stored one.
            verdict = self._verdict(candidate, reasons)
            verdict["replaced"] = True
            return Answer(verdict, solutions={"fixed": candidate}, requests=requests)
        fixed = self._verdict(candidate, reasons)
        if not release:
            return Answer(fixed, requests=requests)
        try:
            released = self._release(changes, reasons)
        except _Indeterminate as failed:
            # Nothing decided the released request. The answer says so and does not drop it.
            verdict = self._verdict(None, [failed.cause], indeterminate=failed.cause)
            verdict["mode"] = "released"
            released = verdict, None, {}
        except Uncertified:
            released = None
        if released is None:
            return Answer(fixed, requests=requests)
        verdict, result, pinned = released
        return Answer(
            fixed,
            verdict,
            solutions={"released": result},
            requests={**requests, "released": pinned},
        )

    def _release(self, changes: Mapping, reasons: list) -> tuple | None:
        """Ask a refused request again with the companions left to the generator.

        Nothing comes back unless the generator accepted the closure it chose, pinned.
        The verdict then says whether the fields that closure's patch stores reload.
        """
        released = {key: -1 for key in self.companions if key not in changes}
        if not released:
            return None
        retried, refused = self._attempt({**changes, **released}, changes, explain=False)
        if retried is None or refused:
            return None
        closure = {
            key: retried[key] for key in released if not same(retried[key], self.companions[key])
        }
        pinned = {**changes, **closure}
        final, refused = self._attempt(pinned, pinned, explain=False)
        if not closure or final is None or refused:
            return None
        pairs = {key: [self.companions[key], value] for key, value in closure.items()}
        verdict, result = self._settled(final, [], pinned, dict(sorted(pairs.items())), reasons)
        if verdict["legal"]:
            verdict["mode"] = "released"
        return verdict, result, pinned

    def operations(self, verdict: Mapping) -> list[tuple]:
        """The patch of a legal verdict as TensileLite's writer stores it.

        ``("set", key, value)`` or ``("remove", key, None)`` per stored key. A value equal
        to the file's default is not stored, so the key is removed where the entry holds it.
        """
        found = []
        for key, (_, after) in verdict["changes"].items():
            if key in self.defaults and same(self.defaults[key], after):  # True is not 1
                if key in self.entry:
                    found.append(("remove", key, None))
            else:
                found.append(("set", key, after))
        named = {key for _, key, _ in found}
        found += [
            ("remove", key, None)
            for key in verdict["removed"]
            if key in self.entry and key not in named
        ]
        return found

    def _settled(self, candidate, reasons, requested=(), closure=None, pinned=None) -> tuple:
        """A verdict whose patch has been loaded too, and the solution that patch derives.

        A patch stores the fields of the file and of the request that the edit changes. It
        removes a value equal to the file's default. Library creation must derive the same
        kernel from the entry the patch leaves, or the edit is refused, because the logic
        file could not hold it.
        """
        verdict = self._verdict(candidate, reasons, requested, closure, pinned)
        if not verdict["legal"]:
            return verdict, None
        after = {key: pair[1] for key, pair in verdict["changes"].items()}
        if not verdict["removed"] and all(
            key in requested and same(_value(requested[key]), value) for key, value in after.items()
        ):
            return verdict, candidate  # the patch stores nothing but the request, which loaded
        # Load the very entry the patch leaves, with what is set and what is removed or left to
        # the file's default.
        operations = self.operations(verdict)
        written = {key: value for op, key, value in operations if op == "set"}
        dropped = [key for op, key, _ in operations if op == "remove"]
        again, refused = self._attempt(written, (), dropped)
        if again is not None and not refused and self._same(candidate, again, after):
            return verdict, again
        why = "; ".join(refused) or "TensileLite derives another kernel from them"
        verdict = self._verdict(None, [f"{UNSETTLED}: {why}"])
        return verdict, None

    def _verdict(
        self, candidate, reasons, requested=(), closure=None, pinned=None, indeterminate=None
    ) -> dict:
        """One answer. ``indeterminate`` is the cause when nothing decided the request."""
        legal = candidate is not None and not reasons and indeterminate is None
        verdict = {
            "scope": SCOPE,
            "mode": "fixed",
            "indeterminate": indeterminate,
            "legal": legal,
            "reject_reasons": reasons,
            "type_mismatches": [],
            "closure": closure or {},
            "pinned_reject_reasons": pinned or [],
            "kernel_changed": None,
            "lds": _lds(candidate),
            "quantities": {},
            "changes": {},
            "removed": [],
            "unchanged": False,
            "replaced": False,
        }
        if legal:
            key = getKernelCompileKey(candidate.getAttributes(), candidate.splitGSU)
            verdict["kernel_changed"] = key != self.key
            verdict["quantities"] = {
                name: value
                for name, value in _quantities(candidate).items()
                if value != self.quantities[name]
            }
            verdict["changes"], verdict["removed"] = self._changes(candidate, requested)
            verdict["unchanged"] = not verdict["changes"] and not verdict["removed"]
        elif verdict["lds"] and verdict["lds"]["used"] <= verdict["lds"]["limit"]:
            verdict["lds"] = None  # the derivation stopped before the LDS outgrew the device
        return verdict


_Incumbent = Incumbent  # deprecated alias


# Logic files ---------------------------------------------------------------------------


def stored_solutions(path: Path) -> tuple[list, dict, str]:
    """Solutions as the file stores them, the file's defaults and its layout."""
    data = Path(path).read_bytes()
    if hasattr(yaml, "CSafeLoader"):
        document = yaml.load(data, Loader=yaml.CSafeLoader)
    else:
        document = yaml.safe_load(data)
    if isinstance(document, dict):
        entries, defaults, layout = (
            document.get("Solutions"),
            document.get("DefaultSolution"),
            "dict",
        )
    elif isinstance(document, list) and len(document) > 5:
        entries = document[5]
        defaults = document[12] if len(document) > 12 else None
        layout = "list"
    else:
        raise ValueError(f"{path}: expected TensileLite library logic")
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError(f"{path}: expected a Solutions list of mappings")
    return entries, defaults if isinstance(defaults, dict) else {}, layout


def _candidate_id(logic_sha256: str, slot: int, name: str, before, after) -> str:
    """Identify a structural edit of one stored solution, independently of its evidence."""
    return digest(
        {
            "logic_sha256": logic_sha256,
            "solution_index": slot,
            "param": name,
            "from": before,
            "to": after,
        }
    )


def _legacy(verdict: dict) -> dict:
    """A verdict in the fields ``kintsugi.structure/1`` has. An unchecked candidate is not legal."""
    del verdict["scope"], verdict["mode"], verdict["indeterminate"], verdict["type_mismatches"]
    return verdict


def _plan_parameter(incumbent, parameter, slot, logic_sha256) -> dict:
    """Replay the neighbours of one stored value. A reason says why none were tried."""
    name = parameter.name
    state = incumbent.base.getAttributes()
    entry = {"name": name, "stored": None, "reason": None, "candidates": []}
    if name not in state:
        entry["reason"] = "The kernel stores no value"
        return entry
    stored = entry["stored"] = _value(state[name])
    if name in GEOMETRY:
        entry["reason"] = incumbent.geometry_reason
    elif registered_values(name, incumbent.library.arch) is None:
        entry["reason"] = "TensileLite registers no values"
    elif type(stored) not in (int, bool):
        entry["reason"] = "The stored value is neither an integer nor a flag"
    if entry["reason"]:
        return entry
    for value in neighbors(parameter, stored, incumbent.library.arch):
        verdict = _legacy(incumbent.evaluate({name: value}))
        if verdict.pop("unchanged") | verdict.pop("replaced"):
            continue  # the stored kernel again or a replaced value is not an edit
        entry["candidates"].append(
            {"id": _candidate_id(logic_sha256, slot, name, stored, value), "to": value, **verdict}
        )
    return entry


def plan_structure(logic_file: str | Path) -> dict:
    """Replay the neighbouring values of every structural parameter of each exact row's kernel."""
    table = structural_table()
    path = Path(logic_file).resolve()
    source = _source(path)
    logic, library_type, compute_units = _load_with_metadata(path)
    entries, defaults, layout = stored_solutions(path)
    if len(entries) != len(logic.solutions):
        raise ValueError("The logic file stores a different number of solutions than it loads")
    source.update(library_type=library_type, logic_format=layout, structure_id_scheme=ID_SCHEME)
    library = Library(path, logic.solutions)

    rows = defaultdict(list)
    problems = []
    for ordinal, (sizes, selection) in enumerate(logic.exactLogic or []):
        rows[selection[0]].append(ordinal)
        problems.append(
            {
                "exact_index": ordinal,
                "solution_index": selection[0],
                "problem": dict(zip(("m", "n", "batch", "k"), sizes[:4], strict=True)),
            }
        )

    solutions = []
    for slot in sorted(rows):
        solution = logic.solutions[slot]
        record = {
            "solution_index": slot,
            "solution_id": str(solution.get("SolutionUID") or f"{source['logic_sha256']}:{slot}"),
            "rows": rows[slot],
            "reason": None,
            "quantities": {},
            "lds": None,
            "companions": {},
            "names_follow_generator": False,
            "parameters": [],
        }
        solutions.append(record)
        try:
            incumbent = Incumbent(library, solution, slot, entries[slot], defaults)
        except UnsupportedIncumbent as error:
            record["reason"] = str(error)
            continue
        record["quantities"] = incumbent.quantities
        record["lds"] = _lds(incumbent.base)
        record["companions"] = dict(sorted(incumbent.companions.items()))
        record["names_follow_generator"] = incumbent.rename
        record["parameters"] = [
            _plan_parameter(incumbent, parameter, slot, source["logic_sha256"])
            for parameter in table.parameters.values()
        ]

    return {
        "schema": SCHEMA,
        "arch": logic.architecture,
        "compute_units": compute_units,
        "problem_type": _problem_state(logic.problemType.getAttributes()),
        "source": source,
        "rows": problems,
        "groups": [{"name": name, "label": label} for name, label in table.groups],
        "quantities": [dict(entry) for entry in table.quantities],
        "parameters": [
            {
                "name": parameter.name,
                "label": parameter.label,
                "group": parameter.group,
                "description": parameter.description,
                "neighbors": parameter.neighbors,
                "values": (
                    None
                    if parameter.name in GEOMETRY
                    else registered_values(parameter.name, logic.architecture)
                ),
            }
            for parameter in table.parameters.values()
        ],
        "solutions": solutions,
    }


def evaluate_edit(logic_file: str | Path, solution_index: int, edits: Mapping[str, object]) -> dict:
    """Replay chosen values of one stored solution, as a patch of the logic file would derive.

    Several parameters are replayed together as one edit. The verdict has the fields of a
    planned candidate plus the source it was checked against.
    """
    if not isinstance(edits, Mapping) or not edits:
        raise ValueError("Expected at least one NAME=VALUE edit")
    for name in edits:
        structural_parameter(name)
    path = Path(logic_file).resolve()
    source = _source(path)
    logic, library_type, _ = _load_with_metadata(path)
    for name, value in edits.items():
        check_value(name, value, logic.architecture)
    entries, defaults, layout = stored_solutions(path)
    source.update(library_type=library_type, logic_format=layout, structure_id_scheme=ID_SCHEME)
    if type(solution_index) is not int or not 0 <= solution_index < len(logic.solutions):
        raise ValueError(f"The logic file has no solution {solution_index}")
    if len(entries) != len(logic.solutions):
        raise ValueError("The logic file stores a different number of solutions than it loads")
    solution = logic.solutions[solution_index]
    try:
        library = Library(path, logic.solutions)
        incumbent = Incumbent(library, solution, solution_index, entries[solution_index], defaults)
    except UnsupportedIncumbent as error:
        raise ValueError(f"Solution {solution_index} cannot be replayed: {error}") from error
    state = solution.getAttributes()
    stored = {}
    for name in edits:
        if name not in state:
            raise ValueError(f"Solution {solution_index} stores no {name}")
        if name in GEOMETRY and incumbent.geometry_reason:
            raise ValueError(f"{name}: {incumbent.geometry_reason}")
        stored[name] = _value(state[name])
        if _value(edits[name]) == stored[name]:
            raise ValueError(f"{name} is already {stored[name]!r}")
    verdict = _legacy(incumbent.evaluate(edits))
    del verdict["replaced"]
    if verdict.pop("unchanged"):
        raise ValueError("TensileLite derives the stored kernel again for these values")
    return {
        "schema": "kintsugi.structural-edit/1",
        "arch": logic.architecture,
        "source": source,
        "solution_index": solution_index,
        "solution_id": str(
            solution.get("SolutionUID") or f"{source['logic_sha256']}:{solution_index}"
        ),
        "rows": [
            ordinal
            for ordinal, (_, selection) in enumerate(logic.exactLogic or [])
            if selection[0] == solution_index
        ],
        "edits": {name: [stored[name], _value(value)] for name, value in edits.items()},
        **verdict,
    }


def check_patched(data: bytes, solution_index: int, expected: Mapping[str, object]) -> None:
    """Load patched logic as library creation would and confirm the solution keeps the edit."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "patched.yaml"
        path.write_bytes(data)
        try:
            logic, _, _ = _load_with_metadata(path)
        except ValueError:
            raise
        except Exception as error:  # a rejection that prints stops the loader with a bare one
            raise ValueError(f"TensileLite cannot load the patched logic: {error}") from error
    solution = logic.solutions[solution_index]
    if not solution["Valid"]:
        raise ValueError("TensileLite invalidates the patched solution")
    for name, value in expected.items():
        derived = _value(solution.get(name))
        if derived != _value(value):
            raise ValueError(f"TensileLite derives {name} = {derived!r}, not {value!r}")
