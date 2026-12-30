# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The evidence section of ``kintsugi.space/1``. Evidence describes witnesses and never adds one.

An evidence record is ``{id, subject, scope, kind, payload, producer, source_digest}``.
Its required ``id`` is a hash of the rest of its content (``record_id``). Its subject is
what it is about, which is one of the following.

- A ``witness`` is one stored, accepted kernel. Its records hold the reads its derivation
  consumed.
- A ``request`` is an accepted base witness and the pins asked of it. Its records hold a
  refusal.
- A ``move`` is an accepted base witness, a request and its mode. Its records hold what the
  generator accepted, how it can be realized and the recipe that applies it.
- An ``invocation`` is a witness launched on one exact row with resolved launch values, on
  one device and build. Its records hold an absolute time and runtime acceptance.
- A ``comparison`` is an ordered pair of invocations on the same row, key and device. Its
  records hold a forecast or a measured change, ``delta_pct = 100 * (trial - base) / base``.
  Negative is faster, and deltas are never summed.
- The ``catalog`` is the subject of a record that lists the fields a model reads.
- ``unbound`` names no subject. Its record keeps a historical fact that matched no witness,
  so that nothing is lost, and the fact never becomes a witness.

The module also reads the ``queries`` section the way the page joins it, as every request a
query asked, with its fixed and released answers kept apart. Nothing here imports the
generator, so an installed reader validates evidence with the standard library alone.
Evidence attaches to a document without changing a byte of its catalog, witnesses or
queries, and a document with no evidence still builds and lights.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping

from .schema import (
    QUERY_KINDS,
    REQUEST_STATES,
    SpaceError,
    compact,
    content_hash,
    decode_column,
    identity,
    require,
    row_index,
    row_key,
    section_fields,
    slot_states,
    typed,
    value_key,
)

KINDS = (
    "alias",
    "forecast",
    "measurement",
    "model-reads",
    "move",
    "reads",
    "refusal",
    "runtime",
    "unbound",
)
SUBJECTS = ("witness", "request", "move", "invocation", "comparison", "catalog", "unbound")
# The subject each kind of record may have.
SUBJECT_OF = {
    "alias": ("request", "move", "comparison"),
    "forecast": ("comparison",),
    "measurement": ("comparison",),
    "model-reads": ("catalog",),
    "move": ("move",),
    "reads": ("witness",),
    "refusal": ("request",),
    "runtime": ("invocation",),
    "unbound": ("unbound",),
}
RECORD_KEYS = ("id", "subject", "scope", "kind", "payload", "producer", "source_digest")
# A forecast ends in exactly one of these. Only ``ok`` carries a number.
STATUSES = ("ok", "blind", "unsupported", "error", "not_asked")
BLIND = "model cannot see this change"
NOT_ASKED = "not asked"
TIE = "tie"
# Why a model was not able to answer, with a stable code per reason.
UNSUPPORTED = {
    "launch-changed": "The comparison changes the kernel and its launch; the model scores one at a time.",
    "split-not-read": "The stock backend does not read GlobalSplitU.",
    "mapping-not-read": "The stock backend does not read WorkGroupMapping here.",
    "no-hardware-profile": "The model has no hardware profile for this architecture.",
    "cu-mismatch": "The file's CU count is not the one the hardware profile models.",
    "grid-limits": "The model scores only a dense, unclustered grid kernel.",
    "missing-input": "An input the model reads is not bound by both witnesses.",
    "invalid-input": "The model rejects an input value of one of the kernels.",
    "scorer": "The scorer could not score this comparison.",
}
NUMBERS = ("base_us", "trial_us", "delta_pct")
MODES = ("fixed", "released", "launch")
MOVE_STATES = ("accepted", "normalized")
REALIZATIONS = ("launch_override", "rebuild_library", "rebuild_kernel")
# The launch values a runtime override accepts.
LAUNCH_RANGE = (1, 255)
# A refusal's rules come from its recorded call site, which names the rule, or from a
# message that matches a template, which is only a hint.
RULE_SOURCES = ("call-site", "message")
# A move of a query is fixed or released.
QUERY_MODES = ("fixed", "released")
COPIES = ("returned", "unidentified")


# Identities ---------------------------------------------------------------------------


def _without_id(record: Mapping) -> dict:
    return {key: value for key, value in record.items() if key != "id"}


def record_id(record: Mapping) -> str:
    """The identifier of an evidence record, a hash of its content without ``id``."""
    return identity("evidence", _without_id(record))


def subject_id(subject: Mapping) -> str:
    """The identity of a subject, from its kind and content and never from where it is stored."""
    return identity(subject["kind"], {key: value for key, value in subject.items() if key != "id"})


def witness_subject(witness: str, slot: int, section: int = 0) -> dict:
    return {"kind": "witness", "witness": witness, "section": section, "slot": slot}


def invocation(
    witness: str | None,
    slot: int,
    row: int | None,
    key: list | None,
    launch: Mapping,
    *,
    device: str | None = None,
    build: str | None = None,
    section: int = 0,
    move: str | None = None,
) -> dict:
    """A witness launched on one exact row with resolved launch values.

    ``row`` and ``key`` are the exact row and its complete raw key. ``launch`` holds the
    resolved launch values, the stored ones included, so two launches never share an
    identity merely because one of them left its values implicit. ``device`` names the
    device that ran it (or the hardware profile that modelled it) and ``build`` the
    library build; None says that scope is unknown, never that it does not matter.
    ``move`` names the move whose result is launched when that result is not a stored
    witness yet. The invocation is then of that move's result, and ``witness`` is None.
    """
    subject = {
        "kind": "invocation",
        "witness": witness,
        "move": move,
        "section": section,
        "slot": slot,
        "row": row,
        "key": list(key) if key is not None else None,
        "launch": {name: typed(value) for name, value in sorted(launch.items())},
        "device": device,
        "build": build,
    }
    subject["id"] = subject_id(subject)
    return subject


def comparison(base: Mapping, trial: Mapping) -> dict:
    """An ordered pair of invocations on the same row, key and device."""
    require(base["kind"] == trial["kind"] == "invocation", "a comparison joins two invocations")
    require(base["row"] == trial["row"], "a comparison holds one row")
    require(base["key"] == trial["key"], "a comparison holds one row")
    require(base["device"] == trial["device"], "a comparison holds one device")
    require(base["id"] != trial["id"], "a comparison joins two different invocations")
    subject = {"kind": "comparison", "base": dict(base), "trial": dict(trial)}
    subject["id"] = identity("comparison", {"base": base["id"], "trial": trial["id"]})
    return subject


def request(witness: str, slot: int, pins: Mapping, *, row=None, section: int = 0) -> dict:
    """A base witness and the pins asked of it, on one exact row when the request has one."""
    subject = {
        "kind": "request",
        "base": witness,
        "section": section,
        "slot": slot,
        "row": row,
        "pins": {name: typed(value) for name, value in sorted(pins.items())},
    }
    subject["id"] = subject_id(subject)
    return subject


def move(
    witness: str,
    slot: int,
    pins: Mapping,
    mode: str,
    *,
    result: str | None = None,
    section: int = 0,
    row: int | None = None,
) -> dict:
    """A base witness, the request that moved it and the mode the generator answered in.

    ``result`` is the witness the move reaches when that witness is stored, or the base
    itself for a launch move. Otherwise it is None, because a record never mints a witness. A
    launch move is a change of one exact row's launch, so it names that ``row``; a
    compile-time move is kernel-wide and names none.
    """
    require(mode in MODES, f"unknown move mode {mode!r}")
    subject = {
        "kind": "move",
        "base": witness,
        "section": section,
        "slot": slot,
        "row": row,
        "pins": {name: typed(value) for name, value in sorted(pins.items())},
        "mode": mode,
        "result": result,
    }
    subject["id"] = subject_id(subject)
    return subject


def record(
    subject: Mapping,
    kind: str,
    payload: Mapping,
    *,
    producer: Mapping,
    source_digest: str | None,
    scope: Mapping | None = None,
) -> dict:
    """One evidence record with its identifier."""
    made = {
        "subject": dict(subject),
        "scope": dict(scope or {}),
        "kind": kind,
        "payload": dict(payload),
        "producer": dict(producer),
        "source_digest": source_digest,
    }
    made["id"] = record_id(made)
    return made


# Forecasts ----------------------------------------------------------------------------


def forecast(
    status: str,
    *,
    model: str,
    base_us=None,
    trial_us=None,
    detail: str | None = None,
    reason: str | None = None,
    reads: Iterable[str] = (),
    changed: Iterable[str] = (),
    precomputed: bool = False,
) -> dict:
    """The payload of one forecast. Only ``ok`` carries times and a change.

    An ``ok`` forecast needs positive finite times; an ``unsupported`` one a reason from
    ``UNSUPPORTED``. A ``blind`` one without ``detail`` gets ``BLIND``. Raises SpaceError.
    """
    require(status in STATUSES, f"unknown forecast status {status!r}")
    payload = {
        "model": model,
        "status": status,
        "base_us": None,
        "trial_us": None,
        "delta_pct": None,
        "detail": detail,
        "reason": reason,
        "reads": sorted(set(reads)),
        "changed": sorted(set(changed)),
        "precomputed": precomputed,
    }
    if status == "ok":
        require(finite(base_us) and base_us > 0, "an ok forecast has a positive base time")
        require(finite(trial_us) and trial_us > 0, "an ok forecast has a positive trial time")
        payload.update(
            base_us=typed(float(base_us)),
            trial_us=typed(float(trial_us)),
            delta_pct=typed(100 * (float(trial_us) - float(base_us)) / float(base_us)),
        )
    elif status == "unsupported":
        require(reason in UNSUPPORTED, f"an unsupported forecast names its reason, not {reason!r}")
    elif status == "blind":
        payload["detail"] = detail or BLIND
    return payload


def finite(value) -> bool:
    """Whether a value is a finite int or float; a bool is neither."""
    return type(value) in (int, float) and math.isfinite(value)


_finite = finite  # deprecated alias


def _plain(value):
    """A number stored as a typed float, or the number itself."""
    if isinstance(value, dict) and set(value) == {"f"} and isinstance(value["f"], str):
        try:
            return float(value["f"])
        except ValueError:
            return None
    return value


def forecast_text(payload: Mapping) -> str:
    """How a forecast reads. Only ``ok`` is a number, and an ``ok`` of exactly zero is a tie."""
    status = payload["status"]
    if status == "ok":
        delta = _plain(payload["delta_pct"])
        return TIE if delta == 0 else f"{delta:+.2f}%"
    if status == "blind":
        return BLIND
    if status == "unsupported":
        return payload.get("detail") or UNSUPPORTED[payload["reason"]]
    if status == "error":
        return "error: " + (payload.get("detail") or "the scorer failed")
    return NOT_ASKED


# Realization --------------------------------------------------------------------------


def tunable(field: Mapping | None, value) -> bool:
    """Whether a runtime override can set this launch field to this value.

    Only a launch field with a value range is tunable, and only for an integer inside both
    that range (and its step) and ``LAUNCH_RANGE``. The sizes of a row and the quantities
    derived from them are launch facts, not settings.
    """
    if not field or "launch" not in field.get("facets", ()):
        return False
    if {"row", "quantity"} & set(field.get("facets", ())):
        return False
    descriptor = (field.get("domain") or {}).get("descriptor") or {}
    bounds = descriptor.get("range")
    if type(value) is not int or not isinstance(bounds, list) or len(bounds) != 3:
        return False
    low, high, step = bounds
    low, high = max(low, LAUNCH_RANGE[0]), min(high, LAUNCH_RANGE[1])
    return low <= value <= high and (not step or (value - low) % step == 0)


def realization(
    pins: Mapping,
    fields: Mapping[str, Mapping],
    *,
    kernel_changed: bool | None,
    blocked: str | None = None,
    supported: bool = True,
) -> list[str]:
    """How a move can be applied, cheapest first. Which options exist follows from the move.

    A launch override needs at least one pin, every pin ``tunable``, the kernel's support
    flag set, no blocking flag and a compile key not known to change. A known-unchanged
    compile key adds a library rebuild, a changed one a kernel rebuild; an unknown
    (``kernel_changed`` None) adds neither.
    """
    options = []
    launch = all(tunable(fields.get(name), value) for name, value in pins.items())
    if pins and launch and supported and not blocked and kernel_changed is not True:
        options.append("launch_override")
    if kernel_changed is False:
        options.append("rebuild_library")
    elif kernel_changed is True:
        options.append("rebuild_kernel")
    return options


# Rules --------------------------------------------------------------------------------
# A refusal's text against the inventory's message templates. Only a recorded call site
# names the one rule that refused; a matching template is a hint.

_SPECIFIER = re.compile(r"%[-#0 +]*(?:\d+|\*)?(?:\.\d+)?[sdiufgexXrc]|\{\}")
_ARGUMENT_NAMES = re.compile(r"(?:\s+[A-Za-z_]\w*)+$")


def _fragments(message: str) -> list[str]:
    """The constant text of a template, in order.

    The inventory keeps every string constant of a call, so the keys of values formatted
    into the text (``state["MaxLDS"]``) trail its last specifier. They are not text.
    """
    pieces = _SPECIFIER.split(message)
    if len(pieces) > 1:
        pieces[-1] = _ARGUMENT_NAMES.sub("", " " + pieces[-1])
    pieces = [piece.strip(" ,;:") for piece in pieces]
    return [piece for piece in pieces if len(piece) >= 4]


def rules_for_message(reason: str, rules: Iterable[Mapping]) -> list[str]:
    """Inventory entries whose message template matches a refusal's text.

    A template matches when its constant fragments appear in the text in order. A
    template with no fragment of four characters or more explains nothing. This is a
    hint. Only a recorded call site names the one rule that refused.
    """
    found = []
    for rule in rules:
        pieces = _fragments(rule["message"])
        if not pieces:
            continue
        place = 0
        for piece in pieces:
            place = reason.find(piece, place)
            if place < 0:
                break
            place += len(piece)
        else:
            found.append(rule["id"])
    return found


def recorded_rules(entries) -> list[str]:
    """The rule identifiers an oracle answer recorded per reason, in order, once each.

    A ``moves`` query keeps identifiers; a ``why`` query keeps the inventory entries.
    """
    found = []
    for entry in entries or []:
        for rule in entry.get("rules") or [] if isinstance(entry, dict) else []:
            name = rule.get("id") if isinstance(rule, dict) else rule
            if isinstance(name, str) and name not in found:
                found.append(name)
    return found


# Queries ------------------------------------------------------------------------------


def query_section(document: Mapping, query: Mapping) -> int | None:
    """The witness section whose context, logic file and base witness a query names."""
    base = query.get("base") or {}
    source = query.get("source") or {}
    for place, section in enumerate(document["witnesses"]):
        if section["context"].get("id") != query.get("context"):
            continue
        digest = source.get("logic_sha256")
        if digest is not None and section["source"].get("logic_sha256") != digest:
            continue
        slot = base.get("slot")
        if type(slot) is int and 0 <= slot < section["slots"]:
            if section["ids"][slot] == base.get("witness"):
                return place
    return None


_query_section = query_section  # deprecated alias


def _answers(entry: Mapping) -> list[Mapping]:
    """A request record's moves, at most one, fixed or released."""
    move_ = entry.get("move")
    return [move_] if isinstance(move_, dict) else []


def _check_request(entry, where: str, base: str, query_id) -> None:
    require(isinstance(entry, dict), f"{where}: a request record is a mapping")
    pins = entry.get("request")
    require(isinstance(pins, dict) and pins, f"{where}: no request")
    state = entry.get("state")
    require(state in REQUEST_STATES, f"{where}: unknown state {state!r}")
    released = entry.get("released")
    if released is not None:
        require(isinstance(released, dict), f"{where}: a released answer is a mapping")
        require(state == "refused", f"{where}: only a refused request is released")
        require(released.get("state") in REQUEST_STATES, f"{where}: unknown released state")
        require(released.get("closure"), f"{where}: a released answer names its closure")
    reasons = entry.get("reasons", [])
    require(
        isinstance(reasons, list) and all(isinstance(text, str) for text in reasons),
        f"{where}: reasons are text",
    )
    found = _answers(entry)
    accepted = state == "accepted" or (released is not None and released["state"] == "accepted")
    require(bool(found) == accepted, f"{where}: a move is exactly an accepted answer")
    for answer in found:
        mode = answer.get("mode")
        require(mode in QUERY_MODES, f"{where}: a move is fixed or released")
        require(answer.get("base") == base, f"{where}: a move starts at the base witness")
        require(answer.get("request") == pins, f"{where}: the move answers another request")
        require(isinstance(answer.get("result"), str), f"{where}: a move ends at a witness")
        if mode == "fixed":
            require(state == "accepted", f"{where}: a fixed move of a request not accepted")
            require(answer["result"] == entry.get("result"), f"{where}: the move ends elsewhere")
        else:
            require(
                released is not None and released["state"] == "accepted",
                f"{where}: a released move without an accepted released answer",
            )
            require(answer["result"] == released.get("result"), f"{where}: the move ends elsewhere")
        if query_id is not None and "query" in answer:
            require(answer["query"] == query_id, f"{where}: the move names another query")
        for name in ("changes", "closure", "quantities"):
            require(isinstance(answer.get(name, {}), dict), f"{where}: invalid move {name}")
        require(isinstance(answer.get("patch", []), list), f"{where}: invalid move patch")


def check_queries(document: Mapping) -> None:
    """Check that each query the page reads is asked of an accepted stored witness here.

    A move is an accepted answer, fixed or released; a refused, normalized or undecided
    request is a request record and never a move. This checks what the page joins on; the
    oracle's own validator checks the rest of a query (counts, coverage, slices).
    """
    for place, query in enumerate(document["queries"]):
        where = f"query {place}"
        require(isinstance(query, dict), f"{where}: a query is a mapping")
        kind = query.get("kind")
        require(kind in QUERY_KINDS, f"{where}: unknown query kind {kind!r}")
        require(isinstance(query.get("id"), str) and query["id"], f"{where}: no identifier")
        require(query.get("catalog") == document["catalog"]["id"], f"{where}: another catalog")
        section = query_section(document, query)
        require(section is not None, f"{where}: its base is no stored witness of this file")
        slot = query["base"]["slot"]
        state = slot_states(document["witnesses"][section])[slot]
        require(state == "accepted", f"{where}: a {state} slot is a declaration with no moves")
        base = query["base"]["witness"]
        if kind == "moves":
            requests = query.get("requests")
            moves = query.get("moves")
            require(isinstance(requests, list) and isinstance(moves, list), f"{where}: a star")
            found = []
            for number, entry in enumerate(requests):
                _check_request(entry, f"{where}, request {number}", base, query["id"])
                found += _answers(entry)
            require(moves == found, f"{where}: the moves are exactly the accepted answers")
        elif kind == "why":
            _check_request(query, where, base, query["id"])
        else:
            require(isinstance(query.get("axes"), list), f"{where}: a slice has axes")
            require(isinstance(query.get("cells"), list), f"{where}: a slice has cells")
            for cell in query["cells"]:
                require(cell.get("state") in REQUEST_STATES, f"{where}: unknown cell state")


def query_requests(document: Mapping, section: int | None = None) -> list[dict]:
    """Every request the queries asked, with its fixed and released answers kept apart.

    Each entry names its query, the section and slot of its base witness, the typed
    request, its state, the generator's reasons and recorded rules, the released answer
    (if the generator chose companions again) and the move. That is a fixed move only for
    an accepted request, and a released move only beside a refused one. Slice cells are
    requests too, with no move. The page draws exactly these, and nothing is composed.
    """
    found = []
    for query in document["queries"]:
        place = query_section(document, query)
        if place is None or (section is not None and place != section):
            continue
        base = query["base"]
        common = {
            "query": query["id"],
            "kind": query["kind"],
            "section": place,
            "slot": base["slot"],
            "base": base["witness"],
        }
        if query["kind"] == "slice":
            fields = [axis["field"] for axis in query["axes"]]
            pins = dict(query.get("pins") or {})
            for cell in query["cells"]:
                found.append(
                    dict(
                        common,
                        request={**pins, **dict(zip(fields, cell["values"]))},
                        state=cell["state"],
                        reasons=list(cell.get("reasons") or []),
                        rules=[],
                        cause=None,
                        released=(
                            {"state": cell["released"], "closure": {}, "result": None}
                            if cell.get("released")
                            else None
                        ),
                        result=cell.get("result"),
                        effective={},
                        move=None,
                    )
                )
            continue
        entries = query["requests"] if query["kind"] == "moves" else [query]
        for entry in entries:
            found.append(
                dict(
                    common,
                    request=entry["request"],
                    state=entry["state"],
                    reasons=list(entry.get("reasons") or []),
                    rules=recorded_rules(entry.get("rules")),
                    cause=entry.get("cause"),
                    released=entry.get("released"),
                    result=entry.get("result"),
                    effective=entry.get("effective") or {},
                    move=entry.get("move"),
                    probe=entry.get("probe"),
                )
            )
    return found


# Validation ---------------------------------------------------------------------------


class _Sections:
    """Identifiers, states and rows of each witness section, to check records against."""

    def __init__(self, document: Mapping):
        self.document = document
        self.parts = document["witnesses"]
        self.states = [slot_states(part) for part in self.parts]
        self.fields = [section_fields(document, part) for part in self.parts]
        self._rows: dict = {}

    def rows(self, section: int):
        if section not in self._rows:
            try:
                self._rows[section] = row_index(self.parts[section])
            except SpaceError:
                self._rows[section] = None
        return self._rows[section]

    def valid(self, section) -> bool:
        return type(section) is int and 0 <= section < len(self.parts)

    def accepted(self, section, slot, witness) -> bool:
        """A stored witness at its slot that the generator accepted, never a declaration."""
        if not self.valid(section) or type(slot) is not int:
            return False
        ids = self.parts[section]["ids"]
        return (
            0 <= slot < len(ids)
            and ids[slot] == witness
            and self.states[section][slot] == ("accepted")
        )

    def row(self, section, row, key=None, *, slot=None) -> None:
        """An exact row of the section, with its complete raw key, selecting ``slot`` if named."""
        index = self.rows(section)
        require(index is not None, "the section has no readable row index")
        require(type(row) is int and 0 <= row < len(index["slot"]), "not an exact row")
        if slot is not None:
            require(index["slot"][row] == slot, f"exact row {row} does not select slot {slot}")
        if key is not None:
            require(key == row_key(index, row), "the row key is not the key of that exact row")

    def check_fields(self, section, names, what: str) -> None:
        known = self.fields[section]
        for name in names:
            require(isinstance(name, str) and name in known, f"{what} names no field {name!r}")


def _check_invocation(subject, sections: _Sections, moves: Mapping) -> None:
    require(subject.get("id") == subject_id(subject), "an invocation's identifier is its content")
    section, slot, row = subject.get("section"), subject.get("slot"), subject.get("row")
    require(sections.valid(section), "an invocation names a witness section")
    if subject.get("witness") is None:
        found = moves.get(subject.get("move"))
        require(found is not None, "an invocation of a move's result names a certified move")
        require(
            found["section"] == section and found["slot"] == slot,
            "an invocation of a move's result is launched where the move starts",
        )
    else:
        require(subject.get("move") is None, "an invocation names a witness or a move, not both")
        require(
            sections.accepted(section, slot, subject["witness"]),
            "an invocation names an accepted stored witness at its slot",
        )
    if row is None:
        require(subject.get("key") is None, "an invocation without a row has no row key")
    else:
        # The row is a problem size, so a comparison may launch another kernel on it.
        require(isinstance(subject.get("key"), list), "an invocation's row has its key")
        try:
            sections.row(section, row, subject["key"])
        except SpaceError as error:
            raise SpaceError(f"an invocation's row is an exact row: {error}") from None
    launch = subject.get("launch")
    require(isinstance(launch, dict), "an invocation's launch is a mapping")
    sections.check_fields(section, launch, "an invocation's launch")
    for name in ("device", "build"):
        value = subject.get(name)
        require(value is None or (isinstance(value, str) and value), f"invalid invocation {name}")


def _check_subject(subject, sections: _Sections, moves: Mapping, catalog: str) -> None:
    kind = subject.get("kind")
    require(kind in SUBJECTS, f"unknown evidence subject {kind!r}")
    if kind == "unbound":
        require(set(subject) == {"kind"}, "an unbound fact names no subject")
        return
    if kind == "catalog":
        require(subject.get("catalog") == catalog, "a catalog record names this catalog")
        return
    if kind == "witness":
        require(
            sections.accepted(subject.get("section"), subject.get("slot"), subject.get("witness")),
            "a witness record names an accepted stored witness at its slot",
        )
        return
    if kind == "invocation":
        _check_invocation(subject, sections, moves)
        return
    if kind == "comparison":
        base, trial = subject.get("base"), subject.get("trial")
        for part in (base, trial):
            require(isinstance(part, dict), "a comparison joins two invocations")
            require(part.get("kind") == "invocation", "a comparison joins two invocations")
            _check_invocation(part, sections, moves)
        require(base["section"] == trial["section"], "a comparison holds one witness section")
        require(base["row"] == trial["row"] and base["key"] == trial["key"], "one row")
        require(base["device"] == trial["device"], "a comparison holds one device")
        require(base["id"] != trial["id"], "a comparison joins two different invocations")
        expected = identity("comparison", {"base": base["id"], "trial": trial["id"]})
        require(subject.get("id") == expected, "a comparison's identifier is its pair")
        return
    require(subject.get("id") == subject_id(subject), f"a {kind}'s identifier is its content")
    section = subject.get("section")
    require(
        sections.accepted(section, subject.get("slot"), subject.get("base")),
        f"a {kind} starts at an accepted stored witness",
    )
    pins = subject.get("pins")
    require(isinstance(pins, dict) and pins, f"a {kind} pins something")
    sections.check_fields(section, pins, f"a {kind}")
    row = subject.get("row")
    if row is not None:
        try:
            sections.row(section, row, slot=subject["slot"])
        except SpaceError as error:
            raise SpaceError(f"a {kind}'s row: {error}") from None
    if kind == "move":
        mode = subject.get("mode")
        require(mode in MODES, "unknown move mode")
        result = subject.get("result")
        ids = sections.parts[section]["ids"]
        require(result is None or result in ids, "a move never mints a witness")
        if mode == "launch":
            require(result == subject["base"], "a launch move keeps its kernel")
            require(row is not None, "a launch move changes one exact row's launch")
            require(
                all(name.startswith("launch/") for name in pins), "a launch move pins launch values"
            )
        else:
            require(row is None, "a compile-time move is kernel-wide: it names no row")


def _strings(value) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _number(value, *, positive: bool = True) -> float | None:
    """A typed or plain finite number, or None if it is not one."""
    plain = _plain(value)
    if not finite(plain):
        return None
    return plain if plain > 0 or not positive else None


def _times(payload: Mapping, what: str) -> bool:
    """Whether a payload carries times; if it does, they are positive and agree."""
    present = [payload.get(name) is not None for name in NUMBERS]
    if not any(present):
        return False
    require(all(present), f"{what} carries all its numbers or none")
    base, trial = _number(payload["base_us"]), _number(payload["trial_us"])
    require(base is not None and trial is not None, f"{what} has positive times")
    delta = _number(payload["delta_pct"], positive=False)
    expected = 100 * (trial - base) / base
    require(
        delta is not None and math.isclose(delta, expected, rel_tol=1e-9, abs_tol=1e-9),
        f"{what}'s change follows from its times",
    )
    return True


def _check_recipe(recipe) -> None:
    if recipe is None:
        return
    require(isinstance(recipe, dict), "a recipe is a mapping")
    require(_strings(recipe.get("arguments", [])), "a recipe's arguments are text")
    require(isinstance(recipe.get("operations", []), list), "a recipe's operations are a list")
    require(_strings(recipe.get("realization", [])), "a recipe's realization is text")
    commands = recipe.get("commands", [])
    require(isinstance(commands, list), "a recipe's commands are a list")
    for command in commands:
        require(
            isinstance(command, dict)
            and isinstance(command.get("title"), str)
            and _strings(command.get("argv"))
            and isinstance(command.get("shell"), str)
            and type(command.get("requires_gpu")) is bool,
            "a recipe command has a title, argv, shell text and its GPU need",
        )


def _check_payload(kind: str, payload: Mapping, subject: Mapping, sections: _Sections) -> None:
    if kind == "forecast":
        status = payload.get("status")
        require(status in STATUSES, f"unknown forecast status {status!r}")
        require(isinstance(payload.get("model"), str) and payload["model"], "a forecast's model")
        if status == "ok":
            require(_times(payload, "an ok forecast"), "an ok forecast has times")
        else:
            require(
                all(payload.get(name) is None for name in NUMBERS),
                f"a {status} forecast carries no number",
            )
        if status == "unsupported":
            require(payload.get("reason") in UNSUPPORTED, "an unsupported forecast says why")
        for name in ("reads", "changed"):
            require(_strings(payload.get(name, [])), f"a forecast's {name} are field names")
        require(type(payload.get("precomputed", False)) is bool, "invalid precomputed flag")
    elif kind == "measurement":
        require(isinstance(payload.get("measurement"), dict), "a measurement keeps its record")
        preview = payload.get("preview")
        require(type(preview) is bool, "a measurement says whether it is a preview")
        timed = _times(payload, "a measurement")
        decision = payload.get("decision")
        require(decision is None or isinstance(decision, str), "invalid measurement decision")
        base, trial = subject["base"], subject["trial"]
        kernel = trial.get("witness") != base.get("witness") or trial.get("witness") is None
        if timed and kernel and not preview:
            # A measured structural comparison needs its build and a paired baseline.
            require(
                base.get("build") is not None and trial.get("build") == base.get("build"),
                "a measured structural comparison names one build for both kernels",
            )
            require(base.get("witness") is not None, "a measured comparison has a stored baseline")
    elif kind == "model-reads":
        require(isinstance(payload.get("model"), str) and payload["model"], "a model names itself")
        reads = payload.get("reads")
        require(isinstance(reads, dict), "model reads are a mapping of fields")
        known = {field["id"] for field in sections.document["catalog"]["fields"]}
        for name, read in reads.items():
            require(name in known, f"model reads name no catalog field {name!r}")
            require(read is None or type(read) is bool, "a model read is true, false or unknown")
    elif kind == "move":
        require(payload.get("state") in MOVE_STATES, "a move is accepted or normalized")
        require(_strings(payload.get("realization", [])), "a move's realization is text")
        require(
            all(option in REALIZATIONS for option in payload.get("realization", [])),
            "unknown realization",
        )
        _check_recipe(payload.get("recipe"))
        for name in ("changes", "closure", "quantities"):
            require(isinstance(payload.get(name, {}), dict), f"a move's {name} are a mapping")
        if payload.get("recipe") is not None:
            require(payload.get("realization"), "a recipe needs a realization that applies it")
    elif kind == "refusal":
        reasons = payload.get("reasons")
        require(_strings(reasons) and reasons, "a refusal keeps the generator's reasons")
        rules = payload.get("rules", [])
        require(_strings(rules), "a refusal's recorded rules are identifiers")
        require(payload.get("recipe") is None, "a refused request applies nothing")
    elif kind == "reads":
        require(payload.get("copy") in COPIES, "reads name the copy they come from")
        require(type(payload.get("identified")) is bool, "reads say whether the copy is known")
        require(type(payload.get("copies")) is int and payload["copies"] >= 0, "a copy count")
        section = subject["section"]
        for name in ("consumed", "read", "union", "discarded"):
            require(_strings(payload.get(name)), f"reads list the {name} fields")
            sections.check_fields(section, payload[name], f"reads {name}")
        if not payload["identified"]:
            require(not payload["consumed"], "an unidentified copy consumes nothing")
    elif kind == "runtime":
        accepted = payload.get("accepted")
        require(accepted is None or type(accepted) is bool, "runtime acceptance is a fact or None")
        median = payload.get("median_us")
        require(median is None or _number(median) is not None, "a runtime median is positive")
        require(payload.get("preview") is not True, "a preview is never a runtime measurement")
    elif kind == "alias":
        require(
            isinstance(payload.get("scheme"), str)
            and payload["scheme"]
            and isinstance(payload.get("id"), str)
            and payload["id"],
            "an alias names its scheme and id",
        )
    elif kind == "unbound":
        require(
            isinstance(payload.get("reason"), str) and payload["reason"],
            "an unbound fact says why",
        )
        require(isinstance(payload.get("fact"), dict), "an unbound fact keeps the fact")


def validate_evidence(document: Mapping) -> None:
    """Raise SpaceError unless every record is well formed, unique, sorted by identifier
    and about something the document holds.

    A record that names a witness names an accepted stored one at its slot, in a section
    that holds it, with known fields and exact rows. A move's result is a stored witness
    or nothing. An invocation of a move's result names an actual move record. A
    comparison holds one row and one device. Only an ``ok`` forecast carries a number.
    The queries the page joins on are checked as well.
    """
    records = document["evidence"]
    require(isinstance(records, list), "evidence is a list")
    check_queries(document)
    sections = _Sections(document)
    catalog = document["catalog"]["id"]
    moves = {
        item["subject"]["id"]: item["subject"]
        for item in records
        if isinstance(item, dict)
        and item.get("kind") == "move"
        and isinstance(item.get("subject"), dict)
        and item["subject"].get("kind") == "move"
        and isinstance(item["subject"].get("id"), str)
    }
    seen = []
    for item in records:
        require(isinstance(item, dict) and set(item) == set(RECORD_KEYS), "invalid evidence record")
        require(item["id"] == record_id(item), "an evidence identifier is its content")
        kind = item["kind"]
        require(kind in KINDS, f"unknown evidence kind {kind!r}")
        subject = item["subject"]
        require(isinstance(subject, dict), "an evidence record has a subject")
        require(subject.get("kind") in SUBJECT_OF[kind], f"a {kind} record is not about that")
        require(isinstance(item["scope"], dict), "an evidence scope is a mapping")
        try:
            _check_subject(subject, sections, moves, catalog)
            require(isinstance(item["payload"], dict), "an evidence payload is a mapping")
            _check_payload(kind, item["payload"], subject, sections)
        except (KeyError, TypeError, AttributeError, IndexError) as error:
            raise SpaceError(f"a malformed {kind} record: {error!r}") from None
        producer = item["producer"]
        require(isinstance(producer, dict) and producer.get("name"), "a record names its producer")
        digest = item["source_digest"]
        require(digest is None or isinstance(digest, str), "a source digest is text")
        seen.append(item["id"])
    require(seen == sorted(set(seen)), "evidence is sorted by identifier, once each")


# Attaching ----------------------------------------------------------------------------


def frozen(document: Mapping) -> dict:
    """The bytes evidence may never change, those of catalog, witnesses and queries."""
    return {name: compact(document[name]) for name in ("catalog", "witnesses", "queries")}


def attach(document: Mapping, records: Iterable[Mapping]) -> dict:
    """A new document with these records added to its evidence; nothing else changes.

    The sections other than ``evidence`` are the very same objects, so their bytes are
    unchanged by construction. A record already present is kept once.
    """
    merged = {item["id"]: item for item in document["evidence"]}
    for item in records:
        require(isinstance(item, dict) and "id" in item, "an evidence record has an identifier")
        require(item["id"] == record_id(item), "an evidence identifier is its content")
        merged.setdefault(item["id"], dict(item))
    result = dict(document)
    result["evidence"] = [merged[key] for key in sorted(merged)]
    validate_evidence(result)
    return result


def strip_evidence(document: Mapping) -> dict:
    """The same document with no evidence, which is the space without any report."""
    return dict(document, evidence=[])


# Joins --------------------------------------------------------------------------------


def _request_key(base, pins, mode=None, result=None) -> tuple:
    typed_pins = {
        name: value if isinstance(value, (dict, list)) else typed(value)
        for name, value in pins.items()
    }
    return (base, value_key(typed_pins), mode, result)


def joins(document: Mapping) -> dict:
    """What each record attaches to, by witness slot, invocation, comparison, move or request.

    ``queries`` maps a move record to the query move with the same base witness, typed
    pins and mode, and the same result when both name one; and a refusal to the query
    request with the same base and pins that the oracle refused too. A fixed record never
    joins a released answer, because they answer different requests. Returns ``slots``,
    ``subjects``, ``aliases`` and ``queries`` maps; an alias naming two subjects raises
    SpaceError.
    """
    by_slot: dict = {}
    by_subject: dict = {}
    by_alias: dict = {}
    matched: dict = {}
    certified: dict = {}
    refused: dict = {}
    for entry in query_requests(document):
        answer = entry["move"]
        if answer is not None:
            certified.setdefault(_request_key(entry["base"], answer["request"], answer["mode"]), [])
            certified[_request_key(entry["base"], answer["request"], answer["mode"])].append(answer)
        if entry["state"] == "refused":
            refused[_request_key(entry["base"], entry["request"])] = entry
    for item in document["evidence"]:
        subject = item["subject"]
        kind = subject["kind"]
        if kind in ("witness", "request", "move", "invocation"):
            slots = [(subject["section"], subject["slot"])]
        elif kind == "comparison":
            slots = [(subject["base"]["section"], subject["base"]["slot"])]
        else:
            slots = []
        for slot in slots:
            by_slot.setdefault(slot, []).append(item["id"])
        if "id" in subject:
            by_subject.setdefault(subject["id"], []).append(item["id"])
        if item["kind"] == "move":
            answers = certified.get(
                _request_key(subject["base"], subject["pins"], subject["mode"]), []
            )
            for answer in answers:
                if subject["result"] is None or subject["result"] == answer["result"]:
                    matched[item["id"]] = answer
                    break
        elif item["kind"] == "refusal":
            found = refused.get(_request_key(subject["base"], subject["pins"]))
            if found is not None:
                matched[item["id"]] = found
        if item["kind"] == "alias":
            key = (item["payload"]["scheme"], item["payload"]["id"])
            known = by_alias.get(key)
            require(known is None or known == subject, f"alias {key} names two subjects")
            by_alias[key] = subject
    return {"slots": by_slot, "subjects": by_subject, "aliases": by_alias, "queries": matched}


def summary(document: Mapping) -> dict:
    """Counts of the evidence of one document, by kind and by forecast status."""
    kinds: dict = {}
    statuses: dict = {}
    for item in document["evidence"]:
        kinds[item["kind"]] = kinds.get(item["kind"], 0) + 1
        if item["kind"] == "forecast":
            status = item["payload"]["status"]
            statuses[status] = statuses.get(status, 0) + 1
    return {"records": len(document["evidence"]), "kinds": kinds, "forecasts": statuses}


def digest(data: bytes) -> str:
    """The source digest of a producer's input."""
    import hashlib

    return hashlib.sha256(data).hexdigest()


def slot_row_keys(section: Mapping) -> tuple[list[int], list[list[int]]]:
    """The slot and the complete raw key of every exact row of a witness section."""
    index = row_index(section)
    return index["slot"], [row_key(index, row) for row in range(len(index["slot"]))]


def effective(section: Mapping, slot: int) -> dict:
    """The effective value of every field one slot binds, as typed JSON."""
    values = {}
    for name, column in section["columns"].items():
        bound = decode_column(column["e"], section["slots"])[slot]
        if bound >= 0:
            values[name] = column["values"][bound]
    return values


__all__ = [
    "BLIND",
    "KINDS",
    "RULE_SOURCES",
    "STATUSES",
    "TIE",
    "UNSUPPORTED",
    "attach",
    "check_queries",
    "comparison",
    "content_hash",
    "digest",
    "effective",
    "finite",
    "forecast",
    "forecast_text",
    "frozen",
    "invocation",
    "joins",
    "move",
    "query_requests",
    "query_section",
    "realization",
    "record",
    "recorded_rules",
    "request",
    "rules_for_message",
    "slot_row_keys",
    "strip_evidence",
    "summary",
    "tunable",
    "validate_evidence",
    "witness_subject",
]
