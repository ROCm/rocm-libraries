# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Moves, slices and "why absent", the questions the oracle answers from one base witness.

A query starts from one accepted witness of a logic file and asks the isolated oracle
complete requests, the base kernel with some stored values pinned to others. Every
request ends in one state. A request accepted with every other input held is a move in
mode ``fixed``. A request refused that way and accepted once the generator chose its
companions again is refused, and its acceptance is kept beside it as a move in mode
``released``. That is the answer to another request, so it never replaces the first.

- ``moves`` asks the default star of the base, or every other registered value of one
  enumerated field or of all of them, bypass fields and non-neutral diagnostic values
  excepted.
- ``slice_query`` asks every combination of one to three axes, each combination as one
  fully pinned request, and says whether the slice is closed. Only inside a closed slice
  may a value be called refuted.
- ``why`` asks one request and names the generator's message and the rules behind it.

Answers are cached per context, base witness and full request. The request is the file's
header, problem type, defaults and stored entry, and the typed pins. Nothing here writes a
logic file.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
from collections import Counter, OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from itertools import product
from pathlib import Path

from ...Common.Types import SemanticVersion
from ..legality import UnsupportedIncumbent
from ..structure import GEOMETRY, MI_FAMILY, SCOPE, _Incumbent, _Library, _pair, _same
from .activate import (
    ORIGINS,
    PROFILE,
    Activation,
    _plain,
    activation,
    bindings,
    bindings_id,
    witness_of,
)
from .catalog import CONTAINERS
from .probe import default_probes, values_in_use
from .rules import rule_inventory, rules_at
from .schema import (
    QUERY_KINDS,
    REQUEST_STATES,
    SCHEMA,
    SpaceError,
    SupportIndex,
    classify,
    content_hash,
    decode_column,
    identity,
    section_fields,
    slot_states,
    typed,
    untyped,
    value_key,
    witness_rows,
)

KINDS = QUERY_KINDS
# A slice has one to three axes and at most this many cells.
MAX_AXES = 3
MAX_CELLS = 4096
# Move classes, as the full-file parity check stratifies them.
CLASSES = ("scalar", "tuple", "large", "released")
# How released moves are drawn. On 50 kernels sampled across seven library types of the
# shipped logic the median star has no released move and the largest has 17. On 799 kernels
# the median is 0 and the largest 38. Above a median of 2 or a star of 10, released moves
# are drawn behind a toggle that asks for consent first, instead of bundled with the rest.
RELEASED_DISPLAY = {"kernels": 50, "median": 0, "max": 17, "display": "toggle"}
# Answers cached per context, base witness and full request, oldest first.
CACHE_SIZE = 1 << 16
_CACHE: OrderedDict = OrderedDict()
_STATS = Counter()
# Strata ``(library type, layout, class)`` in which a full-file reload disagreed with an
# isolated answer. Their isolated answers are indeterminate and hidden until they are
# asked again in full scope.
_QUARANTINE: dict = {}
# How a value of a field relates to its registered domain.
IN, RETYPED, OUTSIDE, OPEN = "registered", "retyped", "outside", "open"
UNCERTIFIED_TYPE = (
    "TensileLite accepted a value whose type differs from every registered value; library "
    "creation's type check does not reach it, so the answer is not certified"
)
NOT_ISOLATED = (
    "The kernel loaded alone differs from the witness its whole file derived: no isolated "
    "answer from it is certified"
)


def cache_clear() -> None:
    _CACHE.clear()
    _STATS.clear()


def cache_stats() -> dict:
    return {"hits": _STATS["hits"], "misses": _STATS["misses"], "size": len(_CACHE)}


def quarantine(strata) -> None:
    """Hide the isolated answers of the given parity strata.

    A stratum is a ``(library type, layout, class)`` tuple or its ``type|layout|class``
    key; anything else raises ValueError.
    """
    for stratum in strata:
        key = tuple(stratum.split("|")) if isinstance(stratum, str) else tuple(stratum)
        if len(key) != 3 or key[2] not in CLASSES:
            raise ValueError(f"{stratum!r} is not a parity stratum")
        _QUARANTINE[key] = "|".join(key)


def quarantine_clear() -> None:
    _QUARANTINE.clear()


def quarantined() -> list[str]:
    return sorted(_QUARANTINE.values())


def quarantine_report(path: str | Path) -> list[str]:
    """Quarantine the strata a parity report found a disagreement in; return them."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("disagreements"), list):
        raise ValueError(f"{path} is not a parity report")
    strata = sorted({item["stratum"] for item in report["disagreements"]})
    strata = sorted(set(strata) | set(report.get("quarantine") or []))
    quarantine(strata)
    return strata


def canonical(value: object) -> object:
    """Typed content of loader input, whatever the reader produced.

    Map keys keep their types (``1`` is not ``"1"``, ``True`` is not ``1``) and keys of
    mixed types are ordered by their typed text, so no two inputs share an encoding and no
    input fails to have one. An object with no typed encoding is named by its type and
    representation.
    """
    if isinstance(value, Mapping):
        pairs = [[canonical(key), canonical(item)] for key, item in value.items()]
        return {"m": sorted(pairs, key=lambda pair: value_key(pair[0]))}
    if isinstance(value, (list, tuple)) and not hasattr(value, "_fields"):
        return [canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return {"s": sorted((canonical(item) for item in value), key=value_key)}
    try:
        return typed(value)
    except SpaceError:
        return {"o": [type(value).__qualname__, repr(value)]}


def _digest(document: object) -> str:
    """A typed content hash of loader input. See ``canonical``."""
    return content_hash(canonical(document))


def decoded(encoded: object) -> object:
    """The generator value a typed encoding stands for. A version comes back a version."""
    if isinstance(encoded, list):
        return [decoded(item) for item in encoded]
    if isinstance(encoded, dict) and len(encoded) == 1:
        ((tag, body),) = encoded.items()
        if tag == "v" and isinstance(body, list) and len(body) == len(SemanticVersion._fields):
            return SemanticVersion(*(decoded(item) for item in body))
        if tag == "m" and isinstance(body, list):
            return {_hashable(decoded(key)): decoded(item) for key, item in body}
    return untyped(encoded)


def _hashable(value: object) -> object:
    return tuple(_hashable(item) for item in value) if isinstance(value, list) else value


def _loose(encoded: object) -> object:
    """A typed value with its scalar types forgotten. A flag is a number and a version a list."""
    if type(encoded) is bool:
        return int(encoded)
    if isinstance(encoded, list):
        return [_loose(item) for item in encoded]
    if isinstance(encoded, dict) and len(encoded) == 1:
        ((tag, body),) = encoded.items()
        if tag == "v":
            return [_loose(item) for item in body]
        if tag in ("m", "s"):
            return {tag: [_loose(item) for item in body]}
    return encoded


def parse_value(text: str) -> object:
    """A request value as JSON. ``true`` is a flag, ``1`` a number and ``[2, 8]`` a pair.

    Text that is not JSON is a string, and no value is converted. A registered value
    written with another type is asked as typed. It is refused if the generator refuses it
    and indeterminate if it accepts or normalizes it. A value outside the domain is unprobed.
    """
    try:
        return json.loads(text)
    except ValueError:
        return text


def _versions(domain: list | None) -> bool:
    """Whether the registered values of a field are versions, which a file writes as lists."""
    return bool(domain) and all(isinstance(value, dict) and set(value) == {"v"} for value in domain)


class Oracle:
    """One accepted stored kernel and the isolated oracle that answers requests from it.

    ``act`` is the activated logic file and ``slot`` the kernel. A slot that is not
    accepted is a declaration with no moves, and constructing an oracle of it raises
    ValueError. A kernel that loads alone differently than in its file answers every
    request inside its registered domain ``indeterminate``.
    """

    def __init__(self, act: Activation, slot: int):
        document = act.document
        section = document["witnesses"][0]
        if type(slot) is not int or not 0 <= slot < section["slots"]:
            raise ValueError(f"the logic file has no slot {slot}")
        state = slot_states(section)[slot]
        if state != "accepted":
            cause = section["unchecked"].get(str(slot)) or section["refused"].get(str(slot))
            raise ValueError(f"slot {slot} is {state}, a declaration with no moves: {cause}")
        self.activation = act
        self.document = document
        self.section = section
        self.catalog = document["catalog"]
        self.fields = section_fields(document, section)
        self.context = section["context"]["id"]
        self.slot = slot
        self.base = section["ids"][slot]
        source = section["source"]
        self.library_type, self.layout = source["library_type"], source["layout"]
        stored = act.stored
        shared = act.shared
        if not shared:
            if len(stored["entries"]) != len(act.logic.solutions):
                raise ValueError(
                    "The logic file stores a different number of solutions than it loads"
                )
            # Reuse the loader input the activation parsed, so the file is read once.
            loader = dict(stored["loader"], entries=stored["entries"])
            shared["library"] = _Library(act.path, act.logic.solutions, loader)
            shared["domains"] = {}
        library = shared["library"]
        self._domains = shared["domains"]
        entries, defaults = stored["entries"], stored["defaults"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.incumbent = _Incumbent(
                    library, act.logic.solutions[slot], slot, entries[slot], defaults
                )
        except UnsupportedIncumbent as error:
            raise ValueError(f"slot {slot} cannot be asked alone: {error}") from error
        self.entry = entries[slot]
        # The isolated load must derive the witness the whole file derived.
        self.bindings = bindings(act.index, stored, self.entry, self.incumbent.base)
        self.isolated = bindings_id(self.context, self.bindings) == self.base
        problem = library.problem
        self.input = _digest(
            {
                "header": library.header,
                "problem": problem,
                "defaults": defaults,
                "entry": self.entry,
            }
        )
        self._rows = None
        self._effective = None
        self.stored_ids = {}
        for place, witness in enumerate(section["ids"]):
            self.stored_ids.setdefault(witness, []).append(place)

    @property
    def rows(self) -> list[dict]:
        """Every stored slot of the file as a complete witness row."""
        if self._rows is None:
            self._rows = witness_rows(self.section, self.fields)
        return self._rows

    @property
    def effective(self) -> dict:
        """The value key each field of the base witness binds, read from the columns."""
        if self._effective is None:
            slots, found = self.section["slots"], {}
            for name, column in self.section["columns"].items():
                bound = decode_column(column["e"], slots)[self.slot]
                if bound >= 0:
                    found[name] = value_key(column["values"][bound])
            self._effective = found
        return self._effective

    @classmethod
    def open(cls, logic_file: str | Path, slot: int) -> "Oracle":
        return cls(activation(logic_file), slot)

    # Requests ------------------------------------------------------------------------

    def field_of(self, name: str) -> str:
        """The field a stored key or a field identifier names. Only stored inputs can be asked."""
        if "/" in name:
            key = name.partition("/")[2]
            field = name
        else:
            key, field = name, self.activation.index.of(name)
        if field not in self.fields or self.fields[field]["namespace"] not in ("solution", "mi"):
            raise ValueError(f"{name!r} is not a stored solution parameter that can be requested")
        if self.activation.index.of(key) != field:
            raise ValueError(f"{name!r} names {self.activation.index.of(key)}, not {field}")
        return field

    def value_of(self, field: str, value: object) -> object:
        """A requested value in the generator's own type, where a file cannot tell them apart.

        A logic file writes a version as a list, and the loader reads such a list as the
        version. For a field whose registered values are versions, a list of numbers is
        that version. Every other value is kept exactly as given.
        """
        if (
            _versions(_domain(self.fields[field]))
            and isinstance(value, (list, tuple))
            and not hasattr(value, "_fields")
            and len(value) == len(SemanticVersion._fields)
            and all(type(item) is int for item in value)
        ):
            return SemanticVersion(*value)
        return value

    def request(self, pins: dict) -> dict:
        """Stored keys and values from ``{field or key: value}``, checked to name stored inputs."""
        request = {}
        for name, value in pins.items():
            field = self.field_of(name)
            key = field.partition("/")[2]
            if key in request:
                raise ValueError(f"{key} is pinned twice")
            request[key] = self.value_of(field, value)
        if not request:
            raise ValueError("a request pins at least one value")
        return request

    def _domain_keys(self, field: str) -> tuple[set, set] | None:
        found = self._domains.get(field)
        if found is None:
            values = _domain(self.fields[field])
            if values is None:
                found = self._domains[field] = (None, None)
            else:
                found = self._domains[field] = (
                    {value_key(value) for value in values},
                    {value_key(_loose(value)) for value in values},
                )
        return found

    def membership(self, field: str, value: object) -> str:
        """Whether a value is registered for its field, registered with another type,
        outside the domain, or of a field whose domain is open.

        Values are compared typed. ``True`` is not ``1`` and ``[64, true, 1]`` is not
        ``[64, 1, 1]``. Wave geometry is open but holds two positive integers.
        """
        exact, loose = self._domain_keys(field)
        encoded = typed(_plain(value))
        if exact is None:
            if self.fields[field]["name"] in GEOMETRY:
                if _pair(value):
                    return IN
                return RETYPED if _pair(_loose(encoded)) else OUTSIDE
            return OPEN
        if value_key(encoded) in exact:
            return IN
        return RETYPED if value_key(_loose(encoded)) in loose else OUTSIDE

    def domain_of(self, request: dict) -> dict:
        """The fields of a request whose values are outside their domain, or retyped."""
        index = self.activation.index
        found = {"outside": [], "retyped": []}
        for key in sorted(request, key=index.of):
            state = self.membership(index.of(key), request[key])
            if state == OUTSIDE:
                found["outside"].append(index.of(key))
            elif state == RETYPED:
                found["retyped"].append(index.of(key))
        return found

    def probe_label(self, request: dict) -> str | None:
        """``bypass`` if a pin can switch the generator's checks off, else ``diagnostic`` if
        a pin is a diagnostic field. Such requests are labelled wherever they are asked."""
        facets = [self.fields[self.activation.index.of(key)]["facets"] for key in request]
        if "NoReject" in request or any("bypass" in found for found in facets):
            return "bypass"
        if any("diagnostic" in found for found in facets):
            return "diagnostic"
        return None

    def strata(self, request: dict) -> list[str]:
        """The parity strata of the fixed answer of a request, one per pinned field."""
        index = self.activation.index
        return [
            "|".join(
                (self.library_type, self.layout, move_class(self.fields[index.of(key)], "fixed"))
            )
            for key in request
        ]

    def key(self, request: dict, release: bool) -> str:
        """A request's cache key, from context, base, loader input, typed pins and ``release``."""
        pins = [[key, typed(_plain(value))] for key, value in request.items()]
        return identity(
            "request",
            {
                "context": self.context,
                "base": self.base,
                "input": self.input,
                "pins": sorted(pins, key=lambda pair: pair[0]),
                "release": release,
            },
        )

    def ask(self, request: dict, *, release: bool = True) -> dict:
        """The record of one complete request, with its state, reasons and both answers.

        A value outside its registered domain is never asked, and the request is ``unprobed``.
        A registered value of another type is asked, and is never accepted on its own word.
        Answers come from the cache when present; a quarantined stratum's are hidden.
        """
        domain = self.domain_of(request)
        if domain["outside"]:
            return self._label(self._unprobed(request, domain["outside"]), request)
        if not self.isolated:
            return self._label(self._failed(request, NOT_ISOLATED), request)
        cache = self.key(request, release)
        found = _CACHE.get(cache)
        if found is not None:
            _CACHE.move_to_end(cache)
            _STATS["hits"] += 1
            record = json.loads(found)
        else:
            _STATS["misses"] += 1
            record = self._ask(request, release)
            _CACHE[cache] = json.dumps(record, sort_keys=True)
            if len(_CACHE) > CACHE_SIZE:
                _CACHE.popitem(last=False)
        if domain["retyped"]:
            record = _uncertified(record)
        record = self._quarantined(record, request)
        return self._label(self._joined(record), request)

    def _label(self, record: dict, request: dict) -> dict:
        record["probe"] = self.probe_label(request)
        return record

    def _quarantined(self, record: dict, request: dict) -> dict:
        """Hide the answers of a stratum in which a full reload disagreed."""
        if not _QUARANTINE:
            return record
        fixed = [key for key in self.strata(request) if tuple(key.split("|")) in _QUARANTINE]
        released = (self.library_type, self.layout, "released") in _QUARANTINE
        if fixed:
            cause = f"Full-file parity disagreed in stratum {fixed[0]}: hidden until rerun in full"
            return dict(self._failed(request, cause), released=None)
        if released and record["released"] is not None:
            cause = (
                f"Full-file parity disagreed in stratum "
                f"{self.library_type}|{self.layout}|released: hidden until rerun in full"
            )
            record["released"] = {
                "state": "indeterminate",
                "closure": {},
                "result": None,
                "reasons": [cause],
                "cause": cause,
            }
            if record["move"] and record["move"]["mode"] == "released":
                record["move"] = None
        return record

    def _joined(self, record: dict) -> dict:
        """The answer joined to this file, with the other slots that already store its result.

        The answer depends on the context and the request alone, and is what the cache
        keeps; another file with the same kernel shares it but stores other kernels.
        """
        move = record["move"]
        if move is not None:
            move["stored"] = [
                place for place in self.stored_ids.get(move["result"], []) if place != self.slot
            ]
        return record

    def _result(self, entry: dict, solution) -> tuple[str, dict]:
        """The witness identifier of a derived solution and the entry that requested it,
        with the typed bindings in which it differs from the base witness.

        Only the keys where the result differs from the base, in what it asked for or
        in what it derived, are bound again; every other field keeps the base's binding.
        The differences are the result witness itself, given relative to the base. The
        base witness's row with them applied hashes to the identifier.
        """
        act = self.activation
        touched = bindings(act.index, act.stored, entry, solution, _touched(self, entry, solution))
        found = dict(self.bindings)
        found.update(touched)
        delta = {}
        for name, triple in sorted(touched.items()):
            if name.startswith("record/") or _bound(triple) == _bound(self.bindings.get(name)):
                continue
            delta[name] = _binding(triple)
        return bindings_id(self.context, found), delta

    def result_of(self, entry: dict, solution) -> str:
        """The witness identifier ``_result`` computes, every field bound from scratch."""
        act = self.activation
        return witness_of(self.context, act.index, act.stored, entry, solution)

    def operations(self, verdict: dict) -> list[dict]:
        """The patch of a legal verdict, one typed ``set`` or ``remove`` per stored key.

        It is what TensileLite's writer stores. A value equal to the file's default is
        removed from the entry, never written. The witness, the exported patch and the
        full-file parity check all use these very operations.
        """
        return [
            {"op": op, "key": key, **({"value": typed(_plain(value))} if op == "set" else {})}
            for op, key, value in self.incumbent.operations(verdict)
        ]

    def apply(self, operations: list[dict]) -> dict:
        """The stored entry a list of exported operations leaves."""
        entry = deepcopy(self.entry)
        for operation in operations:
            if operation["op"] == "set":
                entry[operation["key"]] = decoded(operation["value"])
            elif operation["op"] == "remove":
                entry.pop(operation["key"], None)
            else:
                raise ValueError(f"unknown patch operation {operation['op']!r}")
        return entry

    def _patched(self, verdict: dict) -> dict:
        """The stored entry a patch of this verdict leaves, as a full reload would read it."""
        return self.apply(self.operations(verdict))

    def _ask(self, request: dict, release: bool) -> dict:
        try:
            with contextlib.redirect_stdout(io.StringIO()):  # the generator prints rejections
                answer = self.incumbent.answer(request, release=release)
        except (Exception, SystemExit) as error:  # never a refusal
            return self._failed(request, f"{type(error).__name__}: {error}")
        fixed = answer.fixed
        record = {
            "request": self._fields(request),
            "state": classify(fixed),
            "reasons": [str(reason) for reason in fixed["reject_reasons"]],
            "cause": fixed["indeterminate"],
            "type_mismatches": list(fixed.get("type_mismatches") or []),
            "rules": self._rules(fixed["reject_reasons"]),
            "lds": fixed["lds"],
            "result": None,
            "effective": {},
            "move": None,
            "released": None,
        }
        solution = answer.solutions.get("fixed")
        if record["state"] == "accepted":
            operations = self.operations(fixed)
            record["result"], delta = self._result(self.apply(operations), solution)
            record["move"] = self._move(
                record["request"], fixed, record["result"], "fixed", operations, delta
            )
        elif record["state"] == "normalized":
            asked = {**self.entry, **deepcopy(answer.requests["fixed"])}
            record["result"], record["delta"] = self._result(asked, solution)
            record["effective"] = {
                self.activation.index.of(key): typed(_plain(solution.get(key)))
                for key in sorted(answer.requests["fixed"])
            }
        released = answer.released
        if released is not None:
            state = classify(released)
            entry = {"state": state, "closure": {}, "result": None, "reasons": []}
            entry["closure"] = {
                self.activation.index.of(key): [typed(_plain(before)), typed(_plain(after))]
                for key, (before, after) in released["closure"].items()
            }
            entry["reasons"] = [str(reason) for reason in released["reject_reasons"]]
            if released["indeterminate"]:
                entry["cause"] = released["indeterminate"]
            if state == "accepted":
                operations = self.operations(released)
                entry["result"], delta = self._result(
                    self.apply(operations), answer.solutions["released"]
                )
                record["move"] = self._move(
                    record["request"], released, entry["result"], "released", operations, delta
                )
            record["released"] = entry
        return record

    def _unprobed(self, request: dict, outside: list) -> dict:
        record = self._failed(request, "outside the registered domain: absent from this context")
        record.update(
            state="unprobed",
            reasons=[
                f"{field} registers no such value for {self.catalog['arch']}" for field in outside
            ],
            cause="outside the registered domain: absent from this context, not refused",
        )
        return record

    def _failed(self, request: dict, cause: str) -> dict:
        return {
            "request": self._fields(request),
            "state": "indeterminate",
            "reasons": [cause],
            "cause": cause,
            "type_mismatches": [],
            "rules": [],
            "lds": None,
            "result": None,
            "effective": {},
            "move": None,
            "released": None,
        }

    def _fields(self, request: dict) -> dict:
        index = self.activation.index
        return {
            index.of(key): typed(_plain(value))
            for key, value in sorted(request.items(), key=lambda item: index.of(item[0]))
        }

    def _pairs(self, pairs: Mapping) -> tuple[dict, list]:
        """Stored ``key: [before, after]`` pairs as fields. A support map is split into the
        support fields it holds; a support key absent from the later map is removed."""
        index = self.activation.index
        found, removed = {}, []
        for key, (before, after) in pairs.items():
            if key not in CONTAINERS:
                found[index.of(key)] = [typed(_plain(before)), typed(_plain(after))]
                continue
            before = before if isinstance(before, Mapping) else {}
            after = after if isinstance(after, Mapping) else {}
            for name in sorted(set(before) | set(after)):
                field = index.of(name, key)
                if name not in after:
                    removed.append(field)
                elif name not in before or not _same(before[name], after[name]):
                    found[field] = [
                        typed(_plain(before.get(name))) if name in before else None,
                        typed(_plain(after[name])),
                    ]
        return found, removed

    def _move(
        self,
        request: dict,
        verdict: dict,
        result: str,
        mode: str,
        operations: list[dict],
        delta: dict,
    ) -> dict:
        """A move, with the base witness, the result witness and the query that produced it."""
        index = self.activation.index
        changes, dropped = self._pairs(verdict["changes"])
        closure, _ = self._pairs(verdict["closure"])
        removed = []
        for key in verdict["removed"]:
            if key in CONTAINERS:
                held = self.entry.get(key)
                removed += [index.of(name, key) for name in sorted(held or {})]
            else:
                removed.append(index.of(key))
        move = {
            "base": self.base,
            "result": result,
            "request": request,
            "mode": mode,
            "scope": SCOPE,
            "closure": closure,
            "changes": changes,
            "removed": sorted(set(removed) | set(dropped)),
            "quantities": {
                name: typed(_plain(value)) for name, value in verdict["quantities"].items()
            },
            "kernel_changed": verdict["kernel_changed"],
            "patch": operations,
            # The result witness relative to the base, as every binding it differs in.
            "delta": delta,
            # A result equal to another stored kernel of the file, which the isolated load
            # cannot see. These are the slots that already hold it, joined per file by ``_joined``.
            "stored": [],
        }
        move["id"] = identity(
            "move", {key: move[key] for key in ("base", "result", "request", "mode")}
        )
        return move

    def _rules(self, reasons) -> list[dict]:
        """The inventory's rule behind each reason, from where the generator rejected."""
        sites = getattr(reasons, "sites", [])
        return [
            {"reason": str(reason), "rules": rule_at(site)} for reason, site in zip(reasons, sites)
        ]


def _bound(triple) -> tuple | None:
    """A binding with absence made explicit, None for a field no facet binds."""
    if triple is None or (triple[1] is None and triple[2] is None):
        return None
    return tuple(triple)


def _binding(triple) -> dict | None:
    """One field of a result witness, typed, with its origin, requested and effective values."""
    if _bound(triple) is None:
        return None
    origin, asked, bound = triple
    found = {"origin": ORIGINS[origin]}
    if asked is not None:
        found["requested"] = json.loads(asked)
    if bound is not None:
        found["effective"] = json.loads(bound)
    return found


def _uncertified(record: dict) -> dict:
    """A record of a retyped request. Nothing it accepted is certified."""
    record = dict(record)
    if record["state"] in ("accepted", "normalized"):
        record.update(
            state="indeterminate",
            cause=UNCERTIFIED_TYPE,
            reasons=[UNCERTIFIED_TYPE],
            result=None,
            effective={},
        )
        record.pop("delta", None)
    released = record["released"]
    if released and released["state"] == "accepted":
        record["released"] = dict(
            released, state="indeterminate", result=None, reasons=[UNCERTIFIED_TYPE]
        )
        record["released"]["cause"] = UNCERTIFIED_TYPE
    record["move"] = None
    return record


def _equal(first: object, second: object) -> bool:
    if first is second:
        return True
    if type(first) is type(second) and type(first) in (bool, int, str, float, type(None)):
        return first == second
    return _same(_plain(first), _plain(second))


def _differing(first: dict, second: dict) -> set:
    return {
        key
        for key in set(first) | set(second)
        if (key in first) != (key in second) or not _equal(first[key], second[key])
    }


def _touched(oracle: Oracle, entry: dict, solution) -> set:
    """The ``(container, key)`` pairs a result requests or derives differently from the base."""
    before, after = oracle.incumbent.base.getAttributes(), solution.getAttributes()
    plain = lambda state: {key: value for key, value in state.items() if key not in CONTAINERS}
    touched = {(None, key) for key in _differing(plain(before), plain(after))}
    asked = {key: value for key, value in entry.items() if key != "InternalSupportParams"}
    held = {key: value for key, value in oracle.entry.items() if key != "InternalSupportParams"}
    touched |= {(None, key) for key in _differing(held, asked)}
    problems = [state["ProblemType"].getAttributes() for state in (before, after)]
    touched |= {("ProblemType", key) for key in _differing(*problems)}
    supports = [state.get("InternalSupportParams") or {} for state in (before, after)]
    requests = [
        (
            part.get("InternalSupportParams")
            if isinstance(part.get("InternalSupportParams"), dict)
            else {}
        )
        for part in (oracle.entry, entry)
    ]
    touched |= {("InternalSupportParams", key) for key in _differing(*supports)}
    touched |= {("InternalSupportParams", key) for key in _differing(*requests)}
    return touched


# Rules ------------------------------------------------------------------------------


def rule_at(site) -> list[str]:
    """The rule recorded at one call site, the inventory rule whose syntax spans that line."""
    filename, line = site
    return rules_at(filename, line)


# Coverage ---------------------------------------------------------------------------


def _domain(field: dict) -> list | None:
    """The registered values of an enumerated field, or None where the domain is open."""
    domain = field["domain"]
    if domain["kind"] in ("enum", "large") and isinstance(domain.get("values"), list):
        return domain["values"]
    return None


def move_class(field: dict, mode: str) -> str:
    """A move's stratum, one of released, a tuple or MI geometry, a large domain, or a scalar."""
    if mode == "released":
        return "released"
    domain = field["domain"]
    values = domain.get("values") or []
    if field["namespace"] == "mi" or field["name"] in GEOMETRY or field["name"] in MI_FAMILY:
        return "tuple"
    if any(isinstance(value, list) for value in values):
        return "tuple"
    return "large" if domain["kind"] == "large" else "scalar"


def coverage(oracle: Oracle, records: list[dict], fields: list[str] | None = None) -> dict:
    """How many registered values of each field ended in each state.

    ``fields`` are the fields the policy swept; every one of them is reported, one with
    no alternative to ask included, as is every field a single-pin request named. The
    kernel's own value is accepted, because the base witness binds it. A value never asked is
    unprobed. For an enumerated field the five counts sum to the domain size, and
    ``outside`` counts asked values the domain does not register; an open field reports
    only what was asked.
    """
    asked: dict = {name: {} for name in fields or []}
    for record in records:
        if len(record["request"]) != 1:
            continue
        ((field, value),) = record["request"].items()
        asked.setdefault(field, {})[value_key(value)] = record
    effective = oracle.effective
    result = {}
    for field in sorted(asked):
        values = _domain(oracle.fields[field])
        counts = dict.fromkeys(REQUEST_STATES, 0)
        released = 0
        keys = [value_key(value) for value in values] if values is not None else list(asked[field])
        for key in keys:
            record = asked[field].get(key)
            if record is None:
                counts["accepted" if effective.get(field) == key else "unprobed"] += 1
                continue
            counts[record["state"]] += 1
            released += bool(record["released"] and record["released"]["state"] == "accepted")
        entry = {"domain": len(values) if values is not None else None, **counts}
        entry["released"] = released
        if values is None:
            entry["outside"] = 0
        else:
            entry["outside"] = len(set(asked[field]) - set(keys))
        result[field] = entry
    return result


def _summary(records: list[dict]) -> dict:
    counts = Counter(record["state"] for record in records)
    return {state: counts.get(state, 0) for state in REQUEST_STATES}


def _base(oracle: Oracle) -> dict:
    return {
        "witness": oracle.base,
        "slot": oracle.slot,
        "isolated": oracle.isolated,
    }


def _header(oracle: Oracle, kind: str) -> dict:
    source = oracle.section["source"]
    return {
        "schema": SCHEMA,
        "kind": kind,
        "profile": PROFILE,
        "scope": SCOPE,
        "context": oracle.context,
        "catalog": oracle.catalog["id"],
        "source": {key: source[key] for key in ("logic_file", "logic_sha256", "library_type")},
        "base": _base(oracle),
    }


def query_id(record: Mapping) -> str:
    """The identifier of a query record, from what it asked."""
    kind = record["kind"]
    if kind == "moves":
        query = {"policy": record["policy"], "field": record["field"]}
    elif kind == "slice":
        query = {"axes": record["axes"], "pins": record["pins"]}
    else:
        query = {"request": record["request"]}
    return identity("query", {"context": record["context"], "base": record["base"], **query})


def _finish(record: dict) -> dict:
    record["id"] = query_id(record)
    for move in record.get("moves", []):
        move["query"] = record["id"]
    for cell in record.get("cells", []):
        if cell["move"]:
            cell["move"]["query"] = record["id"]
    if record.get("move"):
        record["move"]["query"] = record["id"]
    return record


# Moves ------------------------------------------------------------------------------


def in_use(oracle: Oracle) -> dict:
    """The values the file's accepted witnesses bind per stored key of a large domain, as
    the generator holds them. Read once per file."""
    shared = oracle.activation.shared
    if "in_use" not in shared:
        shared["in_use"] = values_in_use(oracle.catalog, oracle.section, decoded)
    return shared["in_use"]


def _swept(oracle: Oracle, field: str | None, complete: bool) -> list[str]:
    """The fields a star sweeps, those its policy can ask, whether or not it asks any."""
    state = oracle.incumbent.base.getAttributes()
    chosen = oracle.field_of(field) if field is not None else None
    found = []
    for entry in oracle.catalog["fields"]:
        name = entry["id"]
        if chosen is not None and name != chosen:
            continue
        if entry["namespace"] not in ("solution", "mi"):
            continue
        if chosen is None and "bypass" in entry["facets"]:
            continue
        enumerated = _domain(entry) is not None
        if complete:
            if enumerated:
                found.append(name)
        elif entry["name"] in state and (enumerated or entry["name"] in GEOMETRY):
            found.append(name)
    return found


def probes(oracle: Oracle, *, field: str | None = None, complete: bool = False) -> list[tuple]:
    """The ``(key, value)`` requests of a star.

    The default star is ``default_probes``, given the values the file's witnesses use.
    ``complete`` asks every registered value other than the kernel's own of every
    enumerated field instead, whether or not the kernel binds the field. It skips bypass
    fields, and of a diagnostic field asks only the neutral (default) value. Naming a
    ``field`` asks only that field; with ``complete`` every other registered value of it,
    the bypass and active diagnostic values included, which the record labels. Values keep
    the generator's types, so a version is asked as a version.
    """
    base = oracle.incumbent
    if not complete:
        found = default_probes(oracle.catalog, base, in_use=in_use(oracle))
        if field is not None:
            key = oracle.field_of(field).partition("/")[2]
            found = [probe for probe in found if probe[0] == key]
        return found
    state = base.base.getAttributes()
    found = []
    for name in _swept(oracle, field, complete):
        entry = oracle.fields[name]
        key = entry["name"]
        current = value_key(typed(_plain(state[key]))) if key in state else None
        for value in _domain(entry):
            if value_key(value) == current:
                continue
            if field is None and "diagnostic" in entry["facets"]:
                if "default" not in entry or value_key(value) != value_key(entry["default"]):
                    continue
            found.append((key, decoded(value)))
    return found


def moves(oracle: Oracle, *, field: str | None = None, complete: bool = False) -> dict:
    """The star of one kernel, with every request of ``probes``, its state, and the moves.

    A move is accepted, in mode ``fixed`` or in mode ``released`` beside a request that
    is itself refused. Refused, normalized and indeterminate requests are request
    records, never moves.
    """
    records = [
        oracle.ask({key: value}) for key, value in probes(oracle, field=field, complete=complete)
    ]
    found = [record["move"] for record in records if record["move"]]
    for move in found:
        ((name, _),) = move["request"].items()
        move["class"] = move_class(oracle.fields[name], move["mode"])
    record = _header(oracle, "moves")
    record.update(
        policy="complete" if complete else "default",
        field=oracle.field_of(field) if field is not None else None,
        requests=records,
        moves=found,
        counts=_summary(records),
        released=sum(1 for move in found if move["mode"] == "released"),
        coverage=coverage(oracle, records, _swept(oracle, field, complete)),
        display={"released": RELEASED_DISPLAY["display"]},
        quarantine=quarantined(),
    )
    return _finish(record)


# Slices -----------------------------------------------------------------------------


def slice_query(oracle: Oracle, axes: dict, pins: dict | None = None) -> dict:
    """An exact table over one to three axes, every cell asked as one fully pinned request.

    ``axes`` maps a field to its values; ``None`` takes the field's registered domain,
    which must then be enumerated. ``pins`` are further values every cell holds. A value
    equal to the kernel's own is pinned like any other. A cell with a value outside its
    registered domain, an axis's or a pin's, is ``unprobed`` and never asked. The slice is
    ``closed`` when every axis covers its whole domain and every cell is decided. Only
    then is a refused cell refuted.
    """
    if not 1 <= len(axes) <= MAX_AXES:
        raise ValueError(f"a slice has one to {MAX_AXES} axes, not {len(axes)}")
    fixed = oracle.request(pins) if pins else {}
    names, columns, described = [], [], []
    for name, values in axes.items():
        field = oracle.field_of(name)
        key = field.partition("/")[2]
        if key in names or key in fixed:
            raise ValueError(f"{key} is both an axis and a pin, or two axes")
        domain = _domain(oracle.fields[field])
        if values is None:
            if domain is None:
                raise ValueError(f"{field} has an open domain: name its values")
            values = [decoded(value) for value in domain]
        if not values:
            raise ValueError(f"{field}: an axis has at least one value")
        values = [oracle.value_of(field, value) for value in values]
        keys = [value_key(typed(_plain(value))) for value in values]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{field}: an axis names each value once")
        full = domain is not None and set(keys) == {value_key(value) for value in domain}
        names.append(key)
        columns.append(list(values))
        described.append(
            {
                "field": field,
                "values": [typed(_plain(value)) for value in values],
                "domain": "full" if full else ("partial" if domain is not None else "open"),
                "domain_sha256": content_hash(domain) if domain is not None else None,
            }
        )
    size = 1
    for values in columns:
        size *= len(values)
    if size > MAX_CELLS:
        raise ValueError(f"the slice has {size} cells; at most {MAX_CELLS} are asked")
    cells = []
    for combination in product(*columns):
        record = oracle.ask({**fixed, **dict(zip(names, combination))})
        cells.append(
            {
                "values": [typed(_plain(value)) for value in combination],
                "state": record["state"],
                "released": record["released"],
                "result": record["result"],
                "reasons": record["reasons"],
                "cause": record["cause"],
                "probe": record["probe"],
                "move": record["move"],
            }
        )
    counts = Counter(cell["state"] for cell in cells)
    record = _header(oracle, "slice")
    record.update(
        axes=described,
        pins=oracle._fields(fixed) if fixed else {},
        held=oracle.base,
        policy="every combination, every axis pinned",
        cells=cells,
        counts={state: counts.get(state, 0) for state in REQUEST_STATES},
        tested=len(cells),
        indeterminate=counts.get("indeterminate", 0),
        closed=slice_closed(described, counts),
        quarantine=quarantined(),
    )
    return _finish(record)


def slice_closed(axes: list, counts: Mapping) -> bool:
    """A slice is closed over whole domains with every cell decided. None is undecided and
    none is left unasked because a value is outside its domain."""
    return (
        all(axis["domain"] == "full" for axis in axes)
        and not counts.get("indeterminate", 0)
        and not counts.get("unprobed", 0)
    )


# Why --------------------------------------------------------------------------------


def why(oracle: Oracle, pins: dict) -> dict:
    """One request, with its state, the generator's message and the rules behind a refusal.

    A value outside its field's registered domain is not in this context at all. It is
    ``unprobed`` and is not asked. A registered value of another type is asked; the
    generator refuses it, or its acceptance is not certified. ``support`` counts the
    stored witnesses of the file that bind every requested value, whatever their other
    values.
    """
    request = oracle.request(pins)
    domain = oracle.domain_of(request)
    if domain["outside"]:  # not asked, and not even the cache is consulted
        answer = oracle._label(oracle._unprobed(request, domain["outside"]), request)
    else:
        answer = oracle.ask(request)
    index = SupportIndex(oracle.rows)
    pins_list = [(field, "effective", value) for field, value in answer["request"].items()]
    supporting = index.support(pins_list, profile=PROFILE, context=oracle.context)
    inventory = {rule["id"]: rule for rule in rule_inventory()}
    for entry in answer["rules"]:
        entry["rules"] = [
            {
                key: inventory[rule][key]
                for key in ("id", "kind", "module", "function", "line", "message", "fields")
            }
            for rule in entry["rules"]
        ]
    record = _header(oracle, "why")
    record.update(
        answer,
        domain=domain,
        support={
            "witnesses": len({row["id"] for row in supporting}),
            "slots": sorted(row["slot"] for row in supporting)[:12],
        },
        quarantine=quarantined(),
    )
    return _finish(record)


# Entry points -----------------------------------------------------------------------


def settings(assignments: list[str]) -> dict:
    """``NAME=VALUE`` texts as pins. The value is JSON; text that is not JSON is a string."""
    pins = {}
    for assignment in assignments:
        name, sep, text = assignment.partition("=")
        if not sep or not name:
            raise ValueError(f"expected NAME=VALUE, not {assignment!r}")
        if name in pins:
            raise ValueError(f"{name} is set twice")
        pins[name] = parse_value(text)
    return pins


def axis_values(texts: list[str]) -> dict:
    """``NAME=V1,V2`` or ``NAME=[...]`` texts as the values of slice axes. Each axis once."""
    found = {}
    for text in texts:
        name, sep, values = text.partition("=")
        if not sep or not name:
            raise ValueError(f"expected NAME=VALUES, not {text!r}")
        if name in found:
            raise ValueError(f"--values names {name} twice")
        parsed = parse_value(values)
        if values.lstrip().startswith("["):
            if not isinstance(parsed, list):
                raise ValueError(f"{name}: expected a JSON list of values")
        else:
            parsed = [parse_value(part) for part in re.split(r",(?![^\[]*\])", values)]
        found[name] = parsed
    return found


def slice_axes(oracle: Oracle, fields: list[str], values: list[str]) -> dict:
    """The axes of a slice from ``--fields`` and ``--values``, every name canonicalized.

    An axis named twice, under one name or under two names of the same field, is an
    error, as is a ``--values`` for a field that is not an axis or given twice.
    """
    if not 1 <= len(fields) <= MAX_AXES:
        raise ValueError(f"a slice has one to {MAX_AXES} axes, not {len(fields)}")
    axes, named = {}, {}
    for name in fields:
        field = oracle.field_of(name)
        if field in axes:
            raise ValueError(f"--fields names {field} twice")
        axes[field] = None
        named[name] = field
    for name, chosen in axis_values(values).items():
        field = oracle.field_of(name)
        if field not in axes:
            raise ValueError(f"--values names fields that are not --fields axes: {name}")
        if axes[field] is not None:
            raise ValueError(f"--values names {field} twice")
        axes[field] = chosen
    return axes


def run(
    command: str,
    logic_file,
    slot: int,
    *,
    field: str | None = None,
    complete: bool = False,
    fields: list[str] | None = None,
    values: list[str] | None = None,
    assignments: list[str] | None = None,
    parity_report: str | Path | None = None,
) -> dict:
    """One CLI query, ``moves``, ``slice`` or ``why`` of one kernel of one logic file.

    ``parity_report`` is a full-file parity report. The strata it found a disagreement in
    are hidden, their answers indeterminate.
    """
    if command not in KINDS:
        raise ValueError(f"unknown query {command!r}")
    pins = settings(assignments or [])
    if parity_report is not None:
        quarantine_report(parity_report)
    with contextlib.redirect_stdout(io.StringIO()):
        oracle = Oracle.open(logic_file, slot)
        if command == "moves":
            if pins:
                raise ValueError("moves takes no --set; ask it with why")
            return moves(oracle, field=field, complete=complete)
        if command == "slice":
            if not fields:
                raise ValueError("slice needs one to three --fields")
            return slice_query(oracle, slice_axes(oracle, fields, values or []), pins)
        if not pins:
            raise ValueError("why needs at least one --set NAME=VALUE")
        return why(oracle, pins)


__all__ = [
    "CLASSES",
    "canonical",
    "decoded",
    "in_use",
    "quarantine",
    "quarantine_clear",
    "quarantine_report",
    "quarantined",
    "query_id",
    "slice_axes",
    "slice_closed",
    "RELEASED_DISPLAY",
    "KINDS",
    "MAX_AXES",
    "MAX_CELLS",
    "Oracle",
    "cache_clear",
    "cache_stats",
    "coverage",
    "move_class",
    "moves",
    "probes",
    "rule_at",
    "run",
    "slice_query",
    "why",
]
