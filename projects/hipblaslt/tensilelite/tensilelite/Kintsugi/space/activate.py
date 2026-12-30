# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Fill the witnesses of a logic file with what each stored kernel requested and derived.

The file is loaded once, the way library creation loads it, by its own ISA. Every slot
becomes one row of a columnar table, whether or not an exact row selects it. A row
holds, per field, the value the file asked for, where that request came from and the
value the generator ended with. Nothing is planned, scored or measured here.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import multiprocessing
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from subprocess import SubprocessError

from yaml import YAMLError

from ... import LibraryIO
from ...Common.Architectures import gfxToIsa
from ...Common.GlobalParameters import (
    defaultInternalSupportParams,
    defaultSolution,
    globalParameters,
)
from ...Common.Utilities import state as serialize
from ...SolutionStructs.Problem import _defaultProblemType
from ...SolutionStructs.Solution import validateParameterTypes
from ..legality import bypass_reason
from ..logic_loader import _parse_logic, row_order_reason
from ..schema import ROW_SCHEME, SOLUTION_SCHEME
from .catalog import (
    CONTAINERS,
    FieldIndex,
    build_catalog,
    capability_facts,
    file_field,
    generator_fingerprint,
)
from .schema import (
    ORIGINS,
    REQUEST_STATES,
    SAFE_INTEGER,
    SCHEMA,
    content_hash,
    encode_column,
    identity,
    pack_integers,
    require,
    typed,
    value_key,
    witness_ids,
)

PROFILE = "logic-load"
# A stored slot is derived inside its whole file, so its certificate has full scope.
SCOPE = "full"
ALIASES = (ROW_SCHEME, SOLUTION_SCHEME)
STORED, FILE_DEFAULT, GENERATOR_DEFAULT, DERIVED = range(len(ORIGINS))
INVALID = "TensileLite marked the stored solution invalid"
# A companion file the loader reads beside a logic file, the table of a MeshBased library.
COMPANIONS = (".csv.xz",)


def _plain(value: object) -> object:
    """A state value as plain data. A version keeps its type; objects give their state."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return _plain(serialize(value))


def _converts(asked: object, held: object) -> bool:
    """Whether the generator's own type turns a request into the value it holds."""
    if isinstance(held, tuple) and isinstance(asked, (list, tuple)):
        return tuple(asked) == tuple(held)  # a version the file writes as a list
    if not hasattr(held, "state"):
        return False
    try:
        return type(held)(asked) == held
    except (TypeError, ValueError, KeyError, IndexError, RuntimeError):
        return False


def _sort_key(encoded: object) -> tuple:
    """Order a column's values with numbers by size, then integer lists, then the rest by text."""
    if type(encoded) in (int, bool):
        return (0, int(encoded), "")
    if isinstance(encoded, dict) and set(encoded) == {"f"}:
        return (0, float(encoded["f"]), "")
    if isinstance(encoded, list) and all(type(item) is int for item in encoded):
        return (1, 0, tuple(encoded))
    return (2, 0, value_key(encoded))


class _Column:
    """The values one field takes across the slots of a file, as indexes into a value table."""

    def __init__(self, slots: int):
        self.values: list = []
        self.keys: dict = {}
        self.fast: dict = {}
        self.effective = [-1] * slots
        self.requested = [-1] * slots
        self.origin = [-1] * slots
        # Pairs of (requested, effective) values the generator reads as one value.
        self.same: set = set()

    def intern(self, value: object) -> int:
        simple = value is None or type(value) in (bool, int, str)
        if simple and (index := self.fast.get((type(value), value))) is not None:
            return index
        encoded = typed(value)
        key = value_key(encoded)
        index = self.keys.get(key)
        if index is None:
            index = self.keys[key] = len(self.values)
            self.values.append(encoded)
        if simple:
            self.fast[(type(value), value)] = index
        return index

    def record(self, domain: list | None) -> dict:
        """The column with its values in domain order, or ``_sort_key`` order without a domain."""
        if domain is not None:
            place = {value_key(value): index for index, value in enumerate(domain)}
            rank = lambda value: (place.get(value_key(value), len(place)), _sort_key(value))
        else:
            rank = _sort_key
        order = sorted(range(len(self.values)), key=lambda index: rank(self.values[index]))
        moved = {old: new for new, old in enumerate(order)}
        moved[-1] = -1
        column = {
            "values": [self.values[index] for index in order],
            "e": encode_column([moved[index] for index in self.effective]),
            "o": encode_column(self.origin),
        }
        if self.requested != self.effective:
            column["r"] = encode_column([moved[index] for index in self.requested])
        if self.same:
            column["same"] = sorted([moved[asked], moved[held]] for asked, held in self.same)
        if domain is not None:
            column["d"] = [place.get(value_key(value), -1) for value in column["values"]]
        return column


def _kept(stored: dict) -> dict:
    """The keys a file itself stores, per container. The carried keys come from these.

    They are computed once per file and kept with what the file stores, so every witness
    of the file, stored or asked for, reads the same inventory.
    """
    kept = stored.get("kept")
    if kept is not None:
        return kept
    kept = {None: set(stored["defaults"]), "ProblemType": set(stored["problem"])}
    kept["InternalSupportParams"] = set()
    for entry in stored["entries"]:
        kept[None].update(entry)
        if isinstance(entry.get("InternalSupportParams"), dict):
            kept["InternalSupportParams"].update(entry["InternalSupportParams"])
    stored["kept"] = kept
    return kept


class _Table:
    """The columns of a witness section, filled one slot at a time.

    A slot records, per field, the value it asked for, where that request came from and
    the value the generator ended with. ``kept`` names, per container, the keys the
    source itself stores. One of them that the generator's sources never name is carried
    through, not derived.
    """

    def __init__(self, index: FieldIndex, slots: int, kept: dict):
        self.index, self.slots, self.kept = index, slots, kept
        self.columns: dict[str, _Column] = {}
        self.names: dict[tuple, str] = {}

    def name(self, key: str, container: str | None = None) -> str:
        """The field that holds a state key, without adding a column for it."""
        name = self.names.get((container, key))
        if name is None:
            name = self.index.of(key, container)
            if name not in self.index.fields and key in self.kept[container]:
                name = "carried/" + name.partition("/")[2]
            self.names[(container, key)] = name
        return name

    def column(self, key: str, container: str | None = None) -> _Column:
        name = self.name(key, container)
        found = self.columns.get(name)
        if found is None:
            found = self.columns[name] = _Column(self.slots)
        return found

    def bind(self, slot: int, state: dict) -> None:
        """Record every effective value of one derived state."""
        for key, value in state.items():
            if key not in CONTAINERS:
                target = self.column(key)
                target.effective[slot] = target.intern(_plain(value))
        for key, value in state["ProblemType"].getAttributes().items():
            target = self.column(key, "ProblemType")
            target.effective[slot] = target.intern(_plain(value))
        for key, value in (state.get("InternalSupportParams") or {}).items():
            target = self.column(key, "InternalSupportParams")
            target.effective[slot] = target.intern(_plain(value))

    def request(self, key, container, slot, layers, held=None) -> None:
        """Record the value a slot asked for, taken from the first layer that names the key.

        The request is kept exactly as written. ``held`` is the object the generator
        holds for it; a request that converts to that object is the same value.
        """
        for origin, layer in layers:
            if key in layer:
                target = self.column(key, container)
                asked = target.requested[slot] = target.intern(_plain(layer[key]))
                target.origin[slot] = origin
                effective = target.effective[slot]
                if held is not None and asked != effective and effective >= 0:
                    if (asked, effective) not in target.same and _converts(layer[key], held):
                        target.same.add((asked, effective))
                return

    def bind_slot(self, slot: int, entry: dict, stored: dict, solution) -> None:
        """Record what one slot of a logic file requested and what the generator derived."""
        defaults = stored["defaults"]
        file_support = defaults.get("InternalSupportParams")
        file_support = file_support if isinstance(file_support, dict) else {}
        state = solution.getAttributes()
        self.bind(slot, state)
        problem = state["ProblemType"].getAttributes()

        layers = ((STORED, entry), (FILE_DEFAULT, defaults), (GENERATOR_DEFAULT, defaultSolution))
        for key in {*entry, *defaults, *defaultSolution, *state}:
            if key not in CONTAINERS:
                self.request(key, None, slot, layers, state.get(key))
        # The loader builds every solution from the file's problem type. A ProblemType
        # an entry stores for itself is replaced, so it is never where a value came from.
        layers = ((STORED, stored["problem"]), (GENERATOR_DEFAULT, _defaultProblemType))
        for key in {*stored["problem"], *_defaultProblemType}:
            self.request(key, "ProblemType", slot, layers, problem.get(key))
        asked = entry.get("InternalSupportParams")
        layers = (
            (STORED, asked if isinstance(asked, dict) else {}),
            (FILE_DEFAULT, file_support),
            (GENERATOR_DEFAULT, defaultInternalSupportParams),
        )
        for key in {*layers[0][1], *file_support, *defaultInternalSupportParams}:
            self.request(key, "InternalSupportParams", slot, layers)

    def derive(self) -> None:
        """A field nothing requested is derived, and its request is the value it ended with."""
        for found in self.columns.values():
            for slot in range(self.slots):
                if found.origin[slot] < 0 and found.effective[slot] >= 0:
                    found.origin[slot] = DERIVED
                    found.requested[slot] = found.effective[slot]

    def finish(self, catalog: dict, named: Iterable[str] = ()) -> tuple[list, list, dict]:
        """The fields the source adds, the unclassified ones, and every column in order.

        ``named`` are further fields the section refers to without a column.
        """
        self.derive()
        columns = self.columns
        extra = []
        for namespace in ("carried", "unclassified"):
            added = sorted(name for name in {*columns, *named} if name.startswith(namespace + "/"))
            extra += [file_field(name, place) for place, name in enumerate(added)]
        unknown = [field["id"] for field in extra if field["namespace"] == "unclassified"]
        fields = {field["id"]: field for field in [*catalog["fields"], *extra]}
        table = {}
        for name in sorted(columns, key=lambda name: fields[name]["at"]):
            domain = fields[name]["domain"]
            listed = domain["values"] if domain["kind"] == "enum" else None
            table[name] = columns[name].record(listed)
        return extra, unknown, table


_KEYS: dict = {}


def _key(value: object) -> bytes:
    """The typed-value key of a state value, as a witness identifier hashes it."""
    simple = value is None or type(value) in (bool, int, str)
    if simple and (found := _KEYS.get((type(value), value))) is not None:
        return found
    key = value_key(typed(_plain(value))).encode("utf-8")
    if simple and len(_KEYS) < 1 << 16:
        _KEYS[(type(value), value)] = key
    return key


def bindings(
    index: FieldIndex, stored: dict, entry: dict, solution, only: set | None = None
) -> dict:
    """The origin, requested value key and effective value key of each field of one slot.

    This is what ``_Table.bind`` records for one slot, without building columns. It uses
    the same layers, the same carried fields and the same derived origins. ``only`` limits it
    to some ``(container, key)`` pairs, for a slot that differs from a known one in a
    few keys. A field absent from both facets is left out.
    """
    kept = _kept(stored)
    names: dict = {}
    found: dict = {}

    def name_of(key, container=None) -> str:
        name = names.get((container, key))
        if name is None:
            name = index.of(key, container)
            if name not in index.fields and key in kept[container]:
                name = "carried/" + name.partition("/")[2]
            names[(container, key)] = name
        return name

    def wanted(container, key) -> bool:
        return only is None or (container, key) in only

    def bound(key, container, value) -> None:
        if wanted(container, key):
            found.setdefault(name_of(key, container), [-1, None, None])[2] = _key(value)

    def asked(key, container, layers) -> None:
        if not wanted(container, key):
            return
        for origin, layer in layers:
            if key in layer:
                triple = found.setdefault(name_of(key, container), [-1, None, None])
                triple[0], triple[1] = origin, _key(layer[key])
                return

    defaults = stored["defaults"]
    file_support = defaults.get("InternalSupportParams")
    file_support = file_support if isinstance(file_support, dict) else {}
    state = solution.getAttributes()
    for key, value in state.items():
        if key not in CONTAINERS:
            bound(key, None, value)
    problem = state["ProblemType"].getAttributes()
    for key, value in problem.items():
        bound(key, "ProblemType", value)
    for key, value in (state.get("InternalSupportParams") or {}).items():
        bound(key, "InternalSupportParams", value)
    layers = ((STORED, entry), (FILE_DEFAULT, defaults), (GENERATOR_DEFAULT, defaultSolution))
    for key in {*entry, *defaults, *defaultSolution, *state}:
        if key not in CONTAINERS:
            asked(key, None, layers)
    layers = ((STORED, stored["problem"]), (GENERATOR_DEFAULT, _defaultProblemType))
    for key in {*stored["problem"], *_defaultProblemType}:
        asked(key, "ProblemType", layers)
    support = entry.get("InternalSupportParams")
    layers = (
        (STORED, support if isinstance(support, dict) else {}),
        (FILE_DEFAULT, file_support),
        (GENERATOR_DEFAULT, defaultInternalSupportParams),
    )
    for key in {*layers[0][1], *file_support, *defaultInternalSupportParams}:
        asked(key, "InternalSupportParams", layers)
    for triple in found.values():
        if triple[0] < 0 and triple[2] is not None:
            triple[0], triple[1] = DERIVED, triple[2]
    if only is not None:
        # Every touched pair names its field, bound or not, so the caller can drop it.
        for container, key in only:
            found.setdefault(name_of(key, container), None)
    return found


def bindings_id(context_id: str, found: dict) -> str:
    """The witness identifier of one slot's ``bindings``, as ``witness_ids`` computes it."""
    digest = hashlib.sha256(context_id.encode("ascii"))
    for name in sorted(found):
        triple = found[name]
        if triple is None or name.startswith("record/"):
            continue
        origin, asked, bound = triple
        if asked is None and bound is None:
            continue
        digest.update(
            b"\0"
            + name.encode("utf-8")
            + b"\0"
            + bytes([origin + 1])
            + (asked if asked is not None else b"\1")
            + b"\0"
            + (bound if bound is not None else b"\1")
        )
    return digest.hexdigest()[:32]


def witness_of(context_id: str, index: FieldIndex, stored: dict, entry: dict, solution) -> str:
    """The identifier of one derived solution, as a witness section would give it.

    ``entry`` is the stored request and ``solution`` what the generator derived from it,
    in the file ``stored`` describes. The identifier is computed by the same columns
    and the same hash as every stored slot's, so a query result that equals a stored
    kernel has that kernel's identifier.
    """
    table = _Table(index, 1, _kept(stored))
    table.bind_slot(0, entry, stored, solution)
    table.derive()
    section = {
        "context": {"id": context_id},
        "slots": 1,
        "columns": {name: column.record(None) for name, column in table.columns.items()},
    }
    return witness_ids(section)[0]


def _read(path: Path) -> tuple[dict, dict]:
    """Parse the file once. Return the loader's input and a copy of what the file stores.

    A stored value is what the generator's own reader delivers to the entry point. That
    reader ignores YAML quoting, so a file's ``'4'`` is requested as the number 4.
    """
    data = LibraryIO.read(str(path), customizedLoader=True)
    layout = "list" if isinstance(data, list) else "dict"
    defaults = None
    if layout == "list":
        defaults = data[12] if len(data) > 12 else None
        data = LibraryIO.parseLibraryLogicList(data, str(path))
    else:
        require(isinstance(data, dict), "expected TensileLite library logic")
        defaults = data.get("DefaultSolution")
    entries = data.get("Solutions")
    require(
        isinstance(entries, list) and all(isinstance(entry, dict) for entry in entries),
        "expected a Solutions list of mappings",
    )
    stored = {
        "layout": layout,
        # Copied before the generator fills and normalizes them in place.
        "entries": deepcopy(entries),
        "defaults": deepcopy(defaults) if isinstance(defaults, dict) else {},
        "problem": (
            deepcopy(data.get("ProblemType")) if isinstance(data.get("ProblemType"), dict) else {}
        ),
        "index_order": deepcopy(data.get("IndexOrder")),
        "loader": _loader_input(data),
    }
    return data, stored


# Keys ``_loader_input`` leaves out of the header. It keeps each apart, without the
# solutions and with only the first exact row, since a solution loaded alone needs one.
_REPLACED = ("Solutions", "ProblemType", "ExactLogic", "Library")


def _loader_input(data: dict) -> dict:
    """Copy what the loader needs to load one solution alone, before the generator parses it.

    That is the file's header, problem type, library table without its rows, and first
    exact row. Nothing here grows with the number of solutions or rows.
    """
    table = data.get("Library")
    exact = data.get("ExactLogic")
    return {
        "header": deepcopy({key: value for key, value in data.items() if key not in _REPLACED}),
        "problem": deepcopy(data.get("ProblemType")),
        "table": (
            deepcopy({key: value for key, value in table.items() if key != "table"})
            if isinstance(table, dict)
            else deepcopy(table)
        ),
        "exact": deepcopy(exact[:1]) if isinstance(exact, list) else deepcopy(exact),
    }


def _packed(numbers) -> str:
    return base64.b64encode(pack_integers(numbers)).decode("ascii")


def _rows(data: dict) -> dict:
    """The exact rows in file order, as packed columns. The row ordinal is its identity.

    Every component of every raw key is kept. Rows of one file may differ in length.
    The index has a column per position of the longest key, ``width`` says how many
    components each row has, and a shorter row holds zero beyond its width. A size no
    reader can represent exactly is refused here instead of being rounded later.
    """
    exact = data.get("ExactLogic") or []
    reason = row_order_reason(data)
    widths = [len(row[0]) for row in exact]
    for ordinal, row in enumerate(exact):
        if any(abs(size) > SAFE_INTEGER for size in row[0]):
            raise ValueError(f"ExactLogic[{ordinal}] holds a size beyond 2**53 - 1")
    widest = max(widths, default=0)
    index = {
        "count": len(exact),
        "index_order": data.get("IndexOrder"),
        "state": "indeterminate" if reason else "accepted",
        "encoding": "zigzag-delta-varint-base64",
        "sizes": [
            _packed(row[0][place] if place < len(row[0]) else 0 for row in exact)
            for place in range(widest)
        ],
        "width": widest if len(set(widths)) <= 1 else _packed(widths),
        "slot": _packed(row[1][0] for row in exact),
    }
    if reason:
        index["cause"] = f"The row reader does not support this IndexOrder. {reason}"
    return index


def _source(path: Path, payload: bytes, layout: str, library_type: str) -> dict:
    """The source of a section, which is the logic file and every companion beside it.

    The loader reads the table of a MeshBased library from a companion file, so that
    file decides the row index as much as the logic file does. ``sha256`` covers both.
    """
    companions = []
    for suffix in COMPANIONS:
        beside = Path(str(path) + suffix)
        if beside.is_file():
            content = beside.read_bytes()
            companions.append(
                {
                    "file": beside.name,
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "bytes": len(content),
                }
            )
    logic_sha256 = hashlib.sha256(payload).hexdigest()
    return {
        "logic_file": path.name,
        "logic_sha256": logic_sha256,
        "bytes": len(payload),
        "layout": layout,
        "library_type": library_type,
        "companions": companions,
        "sha256": content_hash({"logic_sha256": logic_sha256, "companions": companions}),
        "aliases": list(ALIASES),
    }


def _mismatch(record: tuple) -> str:
    name, actual, expected = record[0]
    return f"{name} is {actual} {record[1]}, where TensileLite expects {expected}"


def _mismatches(logic, stored: dict) -> tuple[dict, list]:
    """Type mismatches per slot, and those of the whole file.

    Library creation refuses a file with any, because a value of the wrong type is serialized
    as another type than the runtime reads. The loader only counts them for the file, so
    each slot is checked here with the generator's own validator, as the constructor
    does, the request first and then the derived state. A mismatch no slot explains comes
    from the problem type every slot shares.
    """
    collected = set(getattr(logic, "typeMismatches", None) or {})
    by_slot, explained = {}, set()
    defaults = stored["defaults"]
    for slot, solution in enumerate(logic.solutions):
        request = {**defaults, **stored["entries"][slot]}
        records = validateParameterTypes(request) or validateParameterTypes(
            solution.getAttributes()
        )
        if records:
            by_slot[slot] = [_mismatch(record) for record in records]
            explained.update(record[0] for record in records)
    shared = [
        f"{name} is {actual}, where TensileLite expects {expected}"
        for name, actual, expected in sorted(collected - explained)
    ]
    return by_slot, shared


def _context(logic, units, facts: dict, problem: dict) -> dict:
    arch = logic.architecture
    context = {
        "profile": PROFILE,
        "arch": arch,
        "isa": typed(gfxToIsa(arch)),
        "cu_count": units,
        "capabilities": content_hash(facts),
        "problem_type": content_hash(typed(problem)),
        "flags": {
            "splitGSU": False,
            "lazyLibraryLoading": False,
            "CodeObjectVersion": typed(globalParameters["CodeObjectVersion"]),
        },
        "generator": generator_fingerprint(),
    }
    return {"id": identity("context", context), **context, "target": facts}


def _load(path: Path):
    """Load a logic file as library creation does; raise ValueError for invalid input."""
    if path.suffix not in (".yaml", ".json"):
        raise ValueError("Expected a YAML or JSON logic file")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            data, stored = _read(path)
            logic, library_type, units = _parse_logic(data, str(path), sizes=False)
    except SystemExit as error:
        raise ValueError(f"TensileLite rejected logic file {path}") from error
    except (YAMLError, KeyError, IndexError, TypeError, OSError, SubprocessError) as error:
        raise ValueError(f"Invalid logic in {path}: {error}") from error
    return data, stored, logic, library_type, units


@dataclass
class Activation:
    """A logic file loaded once, with its document and what the oracle needs to ask from it.

    ``logic`` is the loaded library, ``stored`` what the file stores (copied before the
    generator normalized it) and ``index`` the map from state keys to fields.
    """

    document: dict
    logic: object
    stored: dict
    index: FieldIndex
    path: Path
    # What the oracle reads once per file and shares between the kernels it asks.
    shared: dict = field(default_factory=dict)


def activate(logic_file: str | Path) -> dict:
    """A ``kintsugi.space/1`` document with the catalog and every witness of one logic file."""
    return activation(logic_file).document


def activation(logic_file: str | Path) -> Activation:
    """Load a logic file once and fill its witnesses; keep the loaded library beside them."""
    path = Path(logic_file).resolve()
    payload = path.read_bytes()
    data, stored, logic, library_type, units = _load(path)
    solutions = logic.solutions
    slots = len(solutions)
    arch = logic.architecture
    facts = {}
    if solutions:
        facts = capability_facts(solutions[0].isaInfoMap[gfxToIsa(arch)])
    catalog = build_catalog(arch, capabilities=facts)
    index = FieldIndex(catalog)
    problem_state = _plain(logic.problemType.getAttributes())
    context = _context(logic, units, facts, problem_state)

    table = _Table(index, slots, _kept(stored))
    states, unchecked, refused, mismatched = [], {}, {}, {}
    by_slot, shared = _mismatches(logic, stored)
    defaults = stored["defaults"]
    for slot, solution in enumerate(solutions):
        entry = stored["entries"][slot]
        state = solution.getAttributes()
        wrong = [*by_slot.get(slot, []), *shared]
        if wrong:
            mismatched[str(slot)] = wrong
        # A slot that bypasses the checks is unchecked whatever else is true of it. Its
        # Valid flag and its types were never established by a derivation.
        if reason := bypass_reason(state) or bypass_reason({**defaults, **entry}):
            states.append("indeterminate")
            unchecked[str(slot)] = reason
        elif not state.get("Valid"):
            states.append("refused")
            refused[str(slot)] = INVALID
        elif wrong:
            states.append("refused")
            refused[str(slot)] = "Library creation refuses a type mismatch: " + "; ".join(wrong)
        else:
            states.append("accepted")
        table.bind_slot(slot, entry, stored, solution)

    extra, unknown, columns = table.finish(catalog)

    section = {
        "profile": PROFILE,
        "scope": SCOPE,
        "context": context,
        "source": _source(path, payload, stored["layout"], library_type),
        "attestation": {
            "derives": {"profile": PROFILE, "scope": SCOPE},
            "type_mismatches": len(getattr(logic, "typeMismatches", None) or {}),
        },
        "slots": slots,
        "states": encode_column([REQUEST_STATES.index(state) for state in states]),
        "unchecked": unchecked,
        "refused": refused,
        "mismatched": mismatched,
        "fields": extra,
        "unclassified": unknown,
        "columns": columns,
        "rows": _rows(data),
    }
    # A witness is its context, its request with presence, and its effective state.
    # Bookkeeping such as the slot's index or UID is an occurrence, not part of it.
    section["ids"] = witness_ids(section)
    document = {
        "schema": SCHEMA,
        "catalog": catalog,
        "witnesses": [section],
        "queries": [],
        "evidence": [],
    }
    return Activation(document, logic, stored, index, path)


def activate_files(logic_files: list) -> list[dict]:
    """One document per logic file. Several files are each loaded by a fresh process.

    The generator keeps global state between loads, so two files never share a process.
    One file is loaded here, in the caller's process.
    """
    paths = [str(Path(path).resolve()) for path in logic_files]
    if len(paths) < 2:
        return [activate(path) for path in paths]
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as workers:
        return workers.map(activate, paths, chunksize=1)
