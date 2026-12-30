# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Origami forecasts for ordered comparisons of witnesses, with five explicit statuses.

The scorer is fed the effective values of both witnesses, which are what the generator
derived for each, never a stored entry with an edit laid over it. Every forecast ends
``ok`` (a number, zero included), ``blind`` (the model reads no field the comparison
changes), ``unsupported`` (with its reason), ``error`` or ``not_asked``. Only ``ok`` is a
number.

``blind`` is the scorer's own answer. Which fields the model reads (``model_reads``) is
measured by perturbing one field at a time and asking the scorer, after a control
comparison of the kernel with itself shows the scorer answers at all; an answer that is
neither a number nor ``blind`` says nothing about reads and leaves the field unknown.
From the reads, an eligible comparison can be called blind without asking. That shortcut
is used only when it agrees with the scorer on every sampled comparison, and is switched
off if any sampled comparison disagrees.

The scorer is the native ``_origami_edit_delta`` module beside ``origami-score``, loaded
from exactly that directory. Without it nothing is scored. Every forecast is
``not_asked``, and the pure-Python mirror of its inputs (``MODEL_INPUTS``) can only say
which fields it would read.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from tensilelite.Kintsugi.space import evidence as records
from tensilelite.Kintsugi.space.schema import decode_column, require, untyped

from ..native import (
    ACCUMULATION,
    MODULE,
    extension,
    extension_file,
    is_type_field,
    module_directory,
)

PRODUCER = "origami"
BACKEND = "origami-analytical"
# Namespaces whose fields the scorer reads from the kernel, and from the problem type.
KERNEL_NAMESPACES = ("solution", "mi", "derived", "artifact", "record", "carried")
TYPE_NAMESPACES = ("problem",)
# Fields that identify a kernel and do not configure it. They are held equal in both inputs.
IDENTITY = ("SolutionIndex",)
LAUNCH = {"launch/GlobalSplitU": "GlobalSplitU", "launch/WorkGroupMapping": "WorkGroupMapping"}
# TensileLite's data type codes for the names a witness stores; the scorer reads codes.
DATA_TYPES = {
    "Float": 0,
    "Double": 1,
    "ComplexFloat": 2,
    "ComplexDouble": 3,
    "Half": 4,
    "Int8x4": 5,
    "Int32": 6,
    "BFloat16": 7,
    "Int8": 8,
    "Int64": 9,
    "XFloat32": 10,
    "Float8_fnuz": 11,
    "BFloat8_fnuz": 12,
    "Float8BFloat8_fnuz": 13,
    "BFloat8Float8_fnuz": 14,
    "Float8": 15,
    "BFloat8": 16,
    "Float8BFloat8": 17,
    "BFloat8Float8": 18,
    "Float6": 19,
    "BFloat6": 20,
    "Float4": 21,
    "E8": 22,
    "E5M3": 23,
    "Int4": 24,
    "ComplexHalf": 25,
    "ComplexBFloat16": 26,
}

# What the scorer's ``make_config`` and ``make_problem`` read, as (input, key, required).
# A test parses the binding's own source and fails when this list differs from it.
MODEL_INPUTS = (
    ("solution", "SolutionIndex", True),
    ("solution", "MacroTile0", True),
    ("solution", "MacroTile1", True),
    ("solution", "DepthU", True),
    ("solution", "MatrixInstruction", True),
    ("solution", "StreamK", False),
    ("solution", "CUOccupancy", False),
    ("solution", "WorkGroupMapping", True),
    ("solution", "_WorkspaceSizePerElemC", False),
    ("solution", "UseCustomMainLoopSchedule", False),
    ("solution", "UseSubtileImpl", False),
    ("solution", "NonTemporalA", False),
    ("solution", "NonTemporalB", False),
    ("solution", "NonTemporalD", False),
    ("solution", "GlobalReadVectorWidthA", True),
    ("solution", "GlobalReadVectorWidthB", True),
    ("solution", "StoreVectorWidth", True),
    ("solution", "VectorWidthA", True),
    ("solution", "VectorWidthB", True),
    ("solution", "GlobalSplitU", True),
    ("solution", "_GlobalAccumulation", True),
    ("solution", "GlobalSplitUCoalesced", False),
    ("solution", "GlobalSplitUWorkGroupMappingRoundRobin", False),
    ("solution", "WorkGroupMappingXCC", False),
    ("solution", "WorkGroupMappingXCCGroup", False),
    ("solution", "LocalSplitU", False),
    ("solution", "WavefrontSize", True),
    ("solution", "NumThreads", True),
    ("solution", "MIWaveGroup", True),
    ("solution", "PrefetchGlobalRead", True),
    ("solution", "BufferLoad", False),
    ("solution", "BufferStore", False),
    ("solution", "MathClocksUnrolledLoop", False),
    ("solution", "DirectToVgprA", False),
    ("solution", "DirectToVgprB", False),
    ("solution", "DirectToLdsA", False),
    ("solution", "DirectToLdsB", False),
    ("solution", "NumLoadsCoalescedA", False),
    ("solution", "NumLoadsCoalescedB", False),
    ("solution", "1LDSBuffer", False),
    ("solution", "SourceSwap", False),
    ("solution", "UnrollMajorLDSA", False),
    ("solution", "UnrollMajorLDSB", False),
    ("solution", "enableLDSTrA", False),
    ("solution", "enableLDSTrB", False),
    ("solution", "CUCount", True),
    ("type", "TransposeA", False),
    ("type", "TransposeB", False),
    ("type", "DataType", True),
    ("type", "MacDataTypeA", False),
    ("type", "DataTypeA", False),
    ("type", "DataTypeB", False),
    ("type", "MacDataTypeB", False),
    ("type", "DestDataType", False),
    ("type", "F32XdlMathOp", False),
    ("type", "MXBlockA", False),
    ("type", "MXBlockB", False),
    ("type", "MXBlockFreeA", False),
    ("type", "MXBlockFreeB", False),
    ("type", "SwizzleTensorA", False),
    ("type", "SwizzleTensorB", False),
)
# origami-score scores only a dense, unclustered grid kernel and checks these first. The
# generator names a Stream-K or data-parallel kernel by its strategy, and the scorer's binding
# reads only the legacy ``StreamK`` selector, so the last check keeps such a kernel from
# being scored as a grid kernel.
GRID_CHECKS = (
    ("type", "OperationType", "GEMM"),
    ("type", "FusedA2A", "Disabled"),
    ("type", "Sparse", 0),
    ("type", "GroupedGemm", False),
    ("solution", "WaveSplitK", False),
    ("solution", "SpaceFillingAlgo", []),
    ("solution", "ClusterDim", [1, 1]),
    ("solution", "TileProcessingStrategy", "None"),
)
# How the scorer's own words map to a status and a reason, most specific first. The texts
# are those of ``edit_delta.cpp`` and its binding; a test reads them from the source.
INVALID_INPUT = "invalid-input"
ANSWERS = (
    ("reads no field", "blind", None),
    ("does not read GlobalSplitU", "unsupported", "split-not-read"),
    ("does not read WorkGroupMapping", "unsupported", "mapping-not-read"),
    ("same launch", "unsupported", "launch-changed"),
    ("only a GSU or WGM edit", "unsupported", "launch-changed"),
    ("unsupported parameter", "unsupported", "launch-changed"),
    ("CU count does not match", "unsupported", "cu-mismatch"),
    ("unsupported hardware profile", "unsupported", "no-hardware-profile"),
    ("unsupported Formocast architecture", "unsupported", "no-hardware-profile"),
    ("requires the full device", "unsupported", "cu-mismatch"),
    ("dense unclustered grid", "unsupported", "grid-limits"),
    ("unclustered TensileLite grid kernel", "unsupported", "grid-limits"),
    ("workgroup limit", "unsupported", "grid-limits"),
    ("Stream-K reduction", "unsupported", "grid-limits"),
    ("XCC to divide the XCC group", "unsupported", "grid-limits"),
    ("GlobalSplitU > 1 only with", "unsupported", "grid-limits"),
    ("expected TensileLite kernels", "unsupported", "grid-limits"),
    ("unsupported data type", "unsupported", INVALID_INPUT),
    ("unsupported matrix instruction", "unsupported", INVALID_INPUT),
    ("empty or complete MatrixInstruction", "unsupported", INVALID_INPUT),
    ("expected whole wavefronts", "unsupported", INVALID_INPUT),
    ("invalid", "unsupported", INVALID_INPUT),
)


def normalize(status: str | None, detail: str | None) -> tuple[str, str | None]:
    """The forecast status and unsupported reason of one scorer answer.

    Shared by fresh scoring and by imported legacy predictions, so the same words of the
    scorer always end in the same status. ``ok`` and ``error`` stand. Any other answer,
    legacy ones included, is read from its words. It is ``blind`` when the scorer says it
    reads no changed field, otherwise ``unsupported`` with the most specific reason the
    words name, and the generic ``scorer`` only when they name none.
    """
    if status == "ok":
        return "ok", None
    if status == "error":
        return "error", None
    text = detail or ""
    for words, found, reason in ANSWERS:
        if words in text:
            return found, reason
    return "unsupported", "scorer"


def _status(answer: Mapping) -> tuple[str, str | None]:
    return normalize(answer.get("status"), answer.get("detail"))


_QUALIFIED = r"(?:\b\w+\s*::\s*)*"


def _body(source: str, function: str) -> str | None:
    """The body of one C++ function definition, braces matched, string literals skipped."""
    header = re.compile(
        rf"{_QUALIFIED}\b{function}\s*\([^)]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{{", re.S
    )
    match = header.search(source)
    if match is None:
        return None
    depth, place, end = 1, match.end(), len(source)
    while place < end and depth:
        char = source[place]
        if char == '"':
            place += 1
            while place < end and source[place] != '"':
                place += 2 if source[place] == "\\" else 1
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        place += 1
    return source[match.end() : place - 1]


def manifest(source: str) -> set[tuple[str, str]]:
    """The keys a binding's ``make_config`` and ``make_problem`` read, from its C++ source.

    ``solution["X"]`` and ``field(solution, "X"...)`` read the kernel; ``type[...]``,
    ``field(type, ...)`` and ``mx_block(type, ...)`` the problem type. The
    ``check_compute_units`` helper reads ``CUCount``. Whitespace and namespace qualifiers
    (``ns::field( solution , "X")``) do not hide a read.
    """
    found = set()
    for function in ("make_problem", "make_config", "check_compute_units"):
        body = _body(source, function)
        require(body is not None, f"the binding has no {function}")
        for name in ("solution", "type"):
            subscript = rf'\b{name}\s*\[\s*"([^"]+)"\s*\]'
            call = rf'{_QUALIFIED}\b(?:field|mx_block)\s*\(\s*{name}\s*,\s*"([^"]+)"'
            for pattern in (subscript, call):
                for key in re.findall(pattern, body):
                    found.add((name, key))
    return found


# The native scorer -------------------------------------------------------------------


# What a scorer module must provide to be used.
INTERFACE = ("score", "score_kernels")


def _module_file(place: Path) -> Path | None:
    """The scorer module in one directory, as an extension, a package or a source file."""
    if not place.is_dir():
        return None
    found = extension_file(place, (".so", ".pyd"))
    if found is not None:
        return found
    if (place / MODULE / "__init__.py").is_file():
        return place / MODULE / "__init__.py"
    if (place / f"{MODULE}.py").is_file():
        return place / f"{MODULE}.py"
    return None


def _load(path: Path):
    """The module at exactly ``path``, never another one of the same name."""
    path = path.resolve()
    loaded = sys.modules.get(MODULE)
    origin = getattr(loaded, "__file__", None)
    if path.suffix in (".so", ".pyd"):
        loaded = extension(path, MODULE)  # the copy the zero-shot scorer uses too
    elif loaded is None or origin is None or Path(origin).resolve() != path:
        package = [str(path.parent)] if path.name == "__init__.py" else None
        spec = importlib.util.spec_from_file_location(
            MODULE, path, submodule_search_locations=package
        )
        if spec is None or spec.loader is None:
            raise ValueError(f"{path} is not a loadable scorer module")
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
    origin = getattr(loaded, "__file__", None)
    if origin is None or Path(origin).resolve() != path:
        raise ValueError(f"the scorer loaded from {origin}, not {path}")
    for name in INTERFACE:
        if not callable(getattr(loaded, name, None)):
            raise ValueError(f"the scorer at {path} has no {name}(): it is another version")
    return loaded


def locate(directory: str | os.PathLike | None = None):
    """The native scorer from ``directory``, else from beside origami-score, or None.

    The module is loaded from the file found there and nowhere else; ``sys.path`` is not
    changed. A module that is found but lacks ``score`` or ``score_kernels`` is an error,
    not a missing scorer.
    """
    places = []
    if directory:
        places.append(Path(directory))
    executable = os.environ.get("KINTSUGI_SCORER") or shutil.which("origami-score")
    if executable and Path(executable).is_file():
        places.append(module_directory(executable))
    for place in places:
        found = _module_file(place)
        if found is not None:
            return _load(found)
    return None


# Inputs ------------------------------------------------------------------------------


class Effective:
    """The effective values one witness section binds, decoded once per column."""

    def __init__(self, document: Mapping, section: int = 0):
        self.document = document
        self.index = section
        self.section = document["witnesses"][section]
        self.slots = self.section["slots"]
        self._columns = {
            name: decode_column(column["e"], self.slots)
            for name, column in self.section["columns"].items()
        }

    def values(self, slot: int) -> dict:
        """Field identifier to the plain value this slot binds."""
        found = {}
        for name, indexes in self._columns.items():
            bound = indexes[slot]
            if bound >= 0:
                found[name] = untyped(self.section["columns"][name]["values"][bound])
        return found

    def witness(self, slot: int) -> str:
        return self.section["ids"][slot]


def _plain(value):
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def inputs(values: Mapping[str, object], cu_count=None) -> tuple[dict, dict, list[str]]:
    """The scorer's kernel and problem-type inputs from a witness's effective values.

    Returns the two inputs and the identifiers of the fields they were built from. A
    field of another namespace with the same name is never read. Data types and the
    reduction are converted to codes, as origami-score converts a logic file's.
    """
    solution, kind, used = {}, {}, []
    for name, value in values.items():
        namespace, _, key = name.partition("/")
        if namespace in KERNEL_NAMESPACES and "." not in key:
            target = solution
        elif namespace in TYPE_NAMESPACES:
            target = kind
        else:
            continue
        if key in target:
            continue  # the first namespace in a witness wins; the catalog names keys once
        target[key] = _plain(value)
        used.append(name)
    if "_GlobalAccumulation" in solution:
        solution["_GlobalAccumulation"] = ACCUMULATION.get(solution["_GlobalAccumulation"])
    # Every type field goes to the scorer as an id; a name the table lacks becomes -1, which
    # the scorer refuses by the field's name.
    for key, value in kind.items():
        if not is_type_field(key):
            continue
        if isinstance(value, str):
            kind[key] = DATA_TYPES.get(value, -1)
        elif isinstance(value, (list, tuple)):
            kind[key] = [DATA_TYPES.get(v, -1) if isinstance(v, str) else v for v in value]
    if solution.get("CUCount") is None:
        solution["CUCount"] = cu_count
    return solution, kind, sorted(used)


# Read only to check the base kernel's device, never compared between two kernels.
CHECKS = ("CUCount",)


def projection(solution: Mapping, kind: Mapping) -> tuple:
    """What the mirror of ``make_config`` and ``make_problem`` reads from two inputs.

    Like the scorer, it reads an occupancy that is not an integer of at least 1 as 1, and
    it leaves out the identity and the device check, which the scorer never compares
    between two kernels.
    """
    sources = {"solution": solution, "type": kind}
    read = []
    for source, key, _ in MODEL_INPUTS:
        if key in IDENTITY or key in CHECKS:
            continue
        value = sources[source].get(key)
        if key == "CUOccupancy" and (type(value) is not int or value < 1):
            value = 1
        read.append((source, key, repr(value)))
    return tuple(read)


def _missing(solution: Mapping, kind: Mapping) -> list[str]:
    sources = {"solution": solution, "type": kind}
    return [
        key for source, key, required in MODEL_INPUTS if required and key not in sources[source]
    ]


def _grid(solution: Mapping, kind: Mapping) -> str | None:
    sources = {"solution": solution, "type": kind}
    for source, key, expected in GRID_CHECKS:
        value = sources[source].get(key, expected)
        if value != expected and not (key == "Sparse" and not value):
            return f"{key} is {value!r}"
    return None


# Comparisons -------------------------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    """An ordered comparison of one or two kernels of one section on one exact row."""

    base: int
    trial: int
    row: int | None = None
    launch: tuple = ()  # launch values of the trial only, as (field, value) pairs
    section: int = 0

    def __post_init__(self):
        if isinstance(self.launch, Mapping):
            object.__setattr__(self, "launch", tuple(sorted(self.launch.items())))

    @property
    def overrides(self) -> dict:
        return dict(self.launch)


def _invocations(table: Effective, pair: Pair, keys: list, rows: list, arch: str):
    row = pair.row
    key = keys[row] if row is not None else None
    base = records.invocation(
        table.witness(pair.base), pair.base, row, key, {}, device=arch, section=pair.section
    )
    trial = records.invocation(
        table.witness(pair.trial),
        pair.trial,
        row,
        key,
        pair.overrides,
        device=arch,
        section=pair.section,
    )
    return records.comparison(base, trial)


def changed_fields(table: Effective, pair: Pair) -> list[str]:
    """Fields whose effective value differs between the two kernels, and launch changes."""
    first, second = table.values(pair.base), table.values(pair.trial)
    names = set(first) | set(second)
    changed = [name for name in names if first.get(name) != second.get(name)]
    return sorted([*changed, *pair.overrides])


@dataclass
class Scorer:
    """The native scorer (None when absent), and how many times it was asked."""

    native: object | None
    backend: str = BACKEND
    calls: int = 0

    def answer(self, arch, kind, solution, trial, shape, launch) -> dict:
        """The scorer's raw answer for two kernels, or for one kernel and a launch change."""
        self.calls += 1
        if launch:
            ((name, value),) = launch.items()
            change = {"param": LAUNCH[name], "to": value, "problem": shape}
            return self.native.score(self.backend, arch, kind, solution, change)
        return self.native.score_kernels(self.backend, arch, kind, solution, trial, shape)


def _shape(table: Effective, row: int | None, keys: list) -> dict | None:
    if row is None:
        return None
    require(type(row) is int and 0 <= row < len(keys), f"no exact row {row} in this file")
    key = keys[row]
    if len(key) < 4 or table.section["rows"]["state"] != "accepted":
        return None
    return dict(zip(("m", "n", "batch", "k"), key[:4]))


def _check_pair(document: Mapping, pair: Pair) -> None:
    """Require that a comparison names a section, two slots and, optionally, an exact row
    the section holds."""
    sections = document["witnesses"]
    require(
        type(pair.section) is int and 0 <= pair.section < len(sections),
        f"no witness section {pair.section}",
    )
    part = sections[pair.section]
    for slot in (pair.base, pair.trial):
        require(type(slot) is int and 0 <= slot < part["slots"], f"no slot {slot} in this file")
    if pair.row is not None:
        try:
            slots, _ = records.slot_row_keys(part)
        except ValueError:
            slots = []
        require(
            type(pair.row) is int and 0 <= pair.row < len(slots),
            f"no exact row {pair.row} in {part['source']['logic_file']}",
        )


def first_row(document: Mapping, slot: int, section: int = 0) -> int | None:
    """The first exact row that selects ``slot``, or None when no row does or rows are unknown."""
    try:
        slots, _ = records.slot_row_keys(document["witnesses"][section])
    except ValueError:
        return None
    return next((row for row, owner in enumerate(slots) if owner == slot), None)


@dataclass
class _Ready:
    """A comparison that passed every check made before asking the scorer."""

    arch: str
    kind: dict
    solution: dict
    trial: dict
    shape: dict
    launch: dict
    common: dict


def profiles(native) -> frozenset | None:
    """The architectures ``native`` has a hardware profile for, or None if it does not say.

    The scorer builds a profile from a device record; its reference records say which
    architectures it can score without one being passed.
    """
    listed = getattr(native, "reference_devices", None)
    if not callable(listed):
        return None
    return frozenset(str(record["arch"]) for record in listed())


def _prepare(
    table: Effective, pair: Pair, backend: str, keys: list, reads, known=None
) -> dict | _Ready:
    """Either the forecast a comparison ends in without asking, or what to ask.

    The checks are deterministic. A comparison ends in ``unsupported`` for a launch and
    kernel change together, more than one or an unmodelled launch change, a profile the
    scorer lacks (``known``, from ``profiles``; None leaves that to the scorer's own
    answer), problem types that differ, a row that gives no problem size, an input either
    kernel does not bind, or a kernel outside the grid model.
    """
    arch = table.section["context"]["arch"]
    units = table.section["context"].get("cu_count")
    solution, kind, _ = inputs(table.values(pair.base), units)
    trial, trial_kind, _ = inputs(table.values(pair.trial), units)
    changed = changed_fields(table, pair)
    common = dict(model=backend, changed=changed)
    if reads is not None:
        common["reads"] = sorted(set(changed) & reads)
    kernel_changed = any(not name.startswith("launch/") for name in changed)
    launch = pair.overrides
    if launch and kernel_changed:
        return records.forecast("unsupported", reason="launch-changed", **common)
    if len(launch) > 1 or any(name not in LAUNCH for name in launch):
        return records.forecast("unsupported", reason="launch-changed", **common)
    if known is not None and arch not in known:
        return records.forecast("unsupported", reason="no-hardware-profile", **common)
    if trial_kind != kind:
        return records.forecast(
            "unsupported", reason="scorer", detail="The problem types differ.", **common
        )
    shape = _shape(table, pair.row, keys)
    missing = _missing(solution, kind) + _missing(trial, trial_kind)
    if shape is None or missing:
        detail = "No exact row gives the problem size." if shape is None else None
        detail = detail or "Not bound: " + ", ".join(sorted(set(missing)))
        return records.forecast("unsupported", reason="missing-input", detail=detail, **common)
    if limit := _grid(solution, kind) or _grid(trial, kind):
        return records.forecast("unsupported", reason="grid-limits", detail=limit, **common)
    for key in IDENTITY:
        trial[key] = solution.get(key)
    return _Ready(arch, kind, solution, trial, shape, launch, common)


def eligibility(
    table: Effective,
    pair: Pair,
    *,
    keys: list,
    reads: set[str] | None = None,
    backend: str = BACKEND,
    known: frozenset | None = None,
) -> dict | None:
    """The forecast a comparison ends in before any scorer is asked, or None if it may be asked."""
    found = _prepare(table, pair, backend, keys, reads, known)
    return None if isinstance(found, _Ready) else found


def score_pair(
    table: Effective,
    pair: Pair,
    scorer: Scorer,
    *,
    keys: list,
    rows: list,
    reads: set[str] | None = None,
) -> dict:
    """One forecast payload for one comparison, asked of the scorer unless it cannot be."""
    if scorer.native is None:
        changed = changed_fields(table, pair)
        common = dict(model=scorer.backend, changed=changed)
        if reads is not None:
            common["reads"] = sorted(set(changed) & reads)
        return records.forecast(
            "not_asked", detail="No Origami scorer is available here.", **common
        )
    ready = _prepare(table, pair, scorer.backend, keys, reads, profiles(scorer.native))
    if not isinstance(ready, _Ready):
        return ready
    common = ready.common
    try:
        answer = scorer.answer(
            ready.arch, ready.kind, ready.solution, ready.trial, ready.shape, ready.launch
        )
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError, OverflowError) as error:
        status, reason = normalize("unsupported", str(error))
        if status == "unsupported" and reason == "scorer":
            return records.forecast("error", detail=f"{type(error).__name__}: {error}", **common)
        return records.forecast(status, reason=reason, detail=str(error), **common)
    status, reason = _status(answer)
    if status == "ok":
        return records.forecast(
            "ok",
            base_us=answer["base_us"],
            trial_us=answer["edit_us"],
            detail=answer.get("detail") or None,
            **common,
        )
    return records.forecast(status, reason=reason, detail=answer.get("detail") or None, **common)


# Which fields the model reads ----------------------------------------------------------


def _perturbed(value):
    """Another value of the same kind, for asking whether a field is read."""
    if type(value) is bool:
        return not value
    if type(value) is int:
        return value + 1 if value != -1 else 1
    if type(value) is float:
        return value + 1.0
    if isinstance(value, str):
        if value in DATA_TYPES:
            return "Float" if value != "Float" else "Half"
        if value in ACCUMULATION:
            return "SingleBuffer" if value != "SingleBuffer" else "MultipleBuffer"
        return value + "_"
    if isinstance(value, (list, tuple)):
        items = list(value)
        if items and type(items[0]) is int:
            return [items[0] * 2 or 1, *items[1:]]
        return [*items, 1]
    if value is None:
        return 1
    return None


_FAILURES = (ValueError, KeyError, TypeError, IndexError, RuntimeError, OverflowError)


def native_control(
    native,
    values: Mapping[str, object],
    shape: Mapping,
    arch: str,
    *,
    backend=BACKEND,
    cu_count=None,
) -> str | None:
    """None when the scorer answers a kernel compared with itself as blind; else why not.

    Only a scorer that answers this control can tell a read field from an unread one. A
    scorer that refuses the profile, the CU count or the kernel refuses every perturbation
    too, and that refusal says nothing about what it reads.
    """
    solution, kind, _ = inputs(values, cu_count)
    try:
        answer = native.score_kernels(backend, arch, kind, solution, dict(solution), shape)
    except _FAILURES as error:
        return f"{type(error).__name__}: {error}"
    status, reason = _status(answer)
    if status == "blind":
        return None
    detail = answer.get("detail") or ""
    return f"{status}" + (f" ({reason})" if reason else "") + (f": {detail}" if detail else "")


def model_reads(
    values: Mapping[str, object],
    shape: Mapping,
    arch: str,
    *,
    native=None,
    backend: str = BACKEND,
    cu_count=None,
) -> dict:
    """Perturb each field one at a time and record whether the model reads it.

    Each field maps to True (read), False (not read) or None (unknown). With the native
    scorer, a control comparison of the kernel with itself must first come back blind,
    or ``ValueError`` names why the scorer cannot answer. A perturbation is then read when
    the scorer returns a number, unread when it answers blind, and unknown for any other
    answer or a failure, because a rejected value is not proof of a read. Without the
    scorer, the mirror of ``make_config`` answers, and a field is read when its perturbation
    changes what the mirror projects. A change of problem type moves the problem, not the
    kernel, and is always answered by the mirror.
    """
    solution, kind, used = inputs(values, cu_count)
    base_projection = projection(solution, kind)
    if native is not None:
        control = native_control(native, values, shape, arch, backend=backend, cu_count=cu_count)
        if control is not None:
            raise ValueError(f"the scorer's control comparison failed: {control}")
    reads: dict = {}
    for name in used:
        if name.partition("/")[2] in IDENTITY:
            reads[name] = False  # held equal in both inputs, so the model never sees it change
            continue
        changed = _perturbed(values[name])
        if changed is None:
            reads[name] = False
            continue
        trial_solution, trial_kind, _ = inputs({**values, name: changed}, cu_count)
        if native is None or trial_kind != kind:
            reads[name] = projection(trial_solution, trial_kind) != base_projection
            continue
        try:
            answer = native.score_kernels(backend, arch, kind, solution, trial_solution, shape)
        except _FAILURES:
            reads[name] = None
            continue
        status = _status(answer)[0]
        reads[name] = True if status == "ok" else False if status == "blind" else None
    return dict(sorted(reads.items()))


def unknown_keys(source: str, catalog: Mapping) -> list[str]:
    """Keys the binding reads that no catalog field holds. Each one is a failure."""
    names = {field["name"] for field in catalog["fields"]}
    return sorted(key for _, key in manifest(source) if key not in names)


# A batch of comparisons ----------------------------------------------------------------


def _verify_sample(items: list, size: int) -> list:
    if len(items) <= size:
        return list(items)
    return [items[index * len(items) // size] for index in range(size)]


def score(
    document: Mapping,
    pairs: Iterable[Pair],
    *,
    native=None,
    backend: str = BACKEND,
    reads: Mapping[str, bool | None] | None = None,
    reads_section: int = 0,
    sample: int = 16,
    source_digest: str | None = None,
    ask: Callable | None = None,
) -> tuple[list[dict], dict]:
    """Forecast records for comparisons, and how ``blind`` was decided.

    Without ``native`` every forecast is ``not_asked``. With it, every comparison first
    passes the checks that need no scorer; one that fails them ends in its ``unsupported``
    forecast and is never called blind. With ``reads``, measured on section
    ``reads_section``, an eligible comparison of that section that changes no read field
    may be called blind without asking. Up to ``sample`` such comparisons, evenly spaced,
    and as many of the others are asked anyway; the shortcut is used only when at least
    one of them was asked and the scorer agrees on all asked comparisons. ``sample``
    below one turns it off.
    """
    scorer = Scorer(native, backend)
    pairs = list(pairs)
    for pair in pairs:
        _check_pair(document, pair)
    tables: dict = {}
    keys_of: dict = {}
    made = []
    read_set = {name for name, read in (reads or {}).items() if read} if reads else None

    def table_of(section):
        if section not in tables:
            tables[section] = Effective(document, section)
            keys_of[section] = records.slot_row_keys(document["witnesses"][section])
        return tables[section]

    ineligible = {}
    for pair in pairs:
        table = table_of(pair.section)
        found = eligibility(
            table,
            pair,
            keys=keys_of[pair.section][1],
            reads=read_set,
            backend=backend,
            known=profiles(native),
        )
        if found is not None:
            ineligible[pair] = found

    def precomputed(pair):
        # ``model_reads`` is about kernel fields of the section it was measured on, so a
        # launch change, another section or an ineligible comparison is always asked.
        if read_set is None or native is None or sample < 1 or pair.launch:
            return False
        if pair.section != reads_section or pair in ineligible:
            return False
        return not set(changed_fields(table_of(pair.section), pair)) & read_set

    shortcut = [pair for pair in pairs if precomputed(pair)]
    others = [pair for pair in pairs if pair not in shortcut]
    size = max(sample, 0)
    checked = _verify_sample(shortcut, size) + _verify_sample(others, size)
    disagreements = []
    answers = {}
    for pair in checked:
        table = table_of(pair.section)
        slots, keys = keys_of[pair.section]
        answer = score_pair(table, pair, scorer, keys=keys, rows=slots, reads=read_set)
        answers[pair] = answer
        if native is not None and (pair in shortcut) != (answer["status"] == "blind"):
            disagreements.append(pair)
    verified = any(pair in answers for pair in shortcut)
    enabled = read_set is not None and native is not None and verified and not disagreements
    for pair in pairs:
        table = table_of(pair.section)
        slots, keys = keys_of[pair.section]
        if pair in answers:
            payload = answers[pair]
        elif enabled and pair in shortcut:
            payload = records.forecast(
                "blind",
                model=backend,
                changed=changed_fields(table, pair),
                reads=[],
                precomputed=True,
            )
        else:
            payload = score_pair(table, pair, scorer, keys=keys, rows=slots, reads=read_set)
        subject = _invocations(table, pair, keys, slots, table.section["context"]["arch"])
        made.append(
            records.record(
                subject,
                "forecast",
                payload,
                producer={"name": PRODUCER, "backend": backend},
                source_digest=source_digest,
                scope=_scope(table),
            )
        )
    decision = {
        "precompute": enabled,
        "sampled": len(checked),
        "shortcut": len(shortcut),
        "disagreements": [[pair.base, pair.trial, pair.row] for pair in disagreements],
        "scorer_calls": scorer.calls,
        "native": native is not None,
    }
    return made, decision


def _scope(table: Effective) -> dict:
    section = table.section
    return {
        "profile": section["profile"],
        "context": section["context"]["id"],
        "device": section["context"]["arch"],
        "build": None,
    }


def reads_record(
    document: Mapping, reads: Mapping[str, bool | None], *, producer: str, source=None
):
    """The ``model-reads`` record of a catalog, which says per field whether the model reads it.

    A field maps to true, false or null; ``unknown`` lists the null ones, which the scorer
    neither read nor called unread.
    """
    found = {name: (None if read is None else bool(read)) for name, read in sorted(reads.items())}
    return records.record(
        {"kind": "catalog", "catalog": document["catalog"]["id"]},
        "model-reads",
        {
            "model": BACKEND,
            "producer": producer,
            "reads": found,
            "unknown": sorted(name for name, read in found.items() if read is None),
        },
        producer={"name": PRODUCER, "backend": BACKEND},
        source_digest=source,
    )


def pairs_for(document: Mapping, slot: int, *, section: int = 0, limit: int = 64) -> list[Pair]:
    """Compare one kernel with up to ``limit`` other kernels on its first exact row."""
    part = document["witnesses"][section]
    slots, _ = records.slot_row_keys(part)
    rows = [row for row, owner in enumerate(slots) if owner == slot]
    row = rows[0] if rows else None
    others = [other for other in range(part["slots"]) if other != slot][:limit]
    return [Pair(slot, other, row, section=section) for other in others]


__all__ = [
    "ANSWERS",
    "BACKEND",
    "INTERFACE",
    "DATA_TYPES",
    "MODEL_INPUTS",
    "Pair",
    "changed_fields",
    "eligibility",
    "first_row",
    "inputs",
    "locate",
    "manifest",
    "model_reads",
    "native_control",
    "normalize",
    "pairs_for",
    "projection",
    "reads_record",
    "score",
    "score_pair",
    "unknown_keys",
]
