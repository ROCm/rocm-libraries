# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The ``kintsugi.space/1`` contract of typed values, identities, support and request states.

Nothing here imports the generator. A witness is one complete assignment that a named
generator entry point accepted, and it is the only object that asserts legality. This
module says how its values are written, how it is identified, which witnesses satisfy a
set of pins and which strokes one witness draws. No function here infers a relation
between two values from anything but one whole witness.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence

SCHEMA = "kintsugi.space/1"
SECTIONS = ("catalog", "witnesses", "queries", "evidence")
PROFILES = ("logic-load", "benchmark-config")
CONFIG = PROFILES[1]
# Where a value of a tuning config's region comes from. The config names it, or the
# benchmark step supplies it (its default common parameters and the ISA it builds for).
# A field the config names for some permutations and the step supplies for others is mixed.
REGION_ORIGINS = ("stored", "file-default", "mixed")
# The choices of one entry per group a region is counted over. Each is visited one at a
# time, and a config with more is refused because counting it would take minutes.
MAX_COMBINATIONS = 1 << 16
SCOPES = ("isolated", "full")
REQUEST_STATES = ("accepted", "refused", "normalized", "indeterminate", "unprobed")
NAMESPACES = (
    "solution",
    "mi",
    "problem",
    "support",
    "target",
    "derived",
    "artifact",
    "launch",
    "record",
    "carried",
    "unclassified",
)
# Where the value a witness requested came from. A field nothing requested is derived.
ORIGINS = ("stored", "file-default", "generator-default", "derived")
# The origin a lit capability fact names. It comes from the context, not a request.
CONTEXT_ORIGIN = "context"
# Namespaces whose defaulted fields every slot requests and every accepted slot binds.
REQUEST_NAMESPACES = ("solution", "mi", "problem", "support")
FACETS = ("effective", "requested")
# Keys of a graph of nodes and edges. A space document is not a graph and uses none of them.
FORBIDDEN = frozenset(
    {"edges", "nodes", "outcome", "outcomes", "guard", "guards", "edit", "edits", "candidates"}
)
SAFE_INTEGER = 2**53 - 1
# One character per slot for a column with few distinct values; code 0 means absent.
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
# Polylines drawn for a set of witnesses before the set is shown as counts only.
DISTINCT_STROKES = 12


class SpaceError(ValueError):
    """A document that breaks the ``kintsugi.space/1`` contract."""


def require(condition: object, message: str) -> None:
    """Raise SpaceError with ``message`` unless ``condition`` holds."""
    if not condition:
        raise SpaceError(message)


# Typed values -------------------------------------------------------------------------


def typed(value: object) -> object:
    """Write a generator value as JSON that keeps its type in Python and in JavaScript.

    ``True`` stays a boolean and ``1`` an integer. A float is tagged, since a browser
    reads ``1.0`` as ``1``. An integer a browser would round is written as text. A
    version is tagged, a sequence is a list whatever Python type held it, and a mapping
    keeps typed keys in a fixed order. Absence is not a value, so a column records it.
    """
    if value is None or type(value) in (bool, str):
        return value
    if type(value) is int:
        return value if abs(value) <= SAFE_INTEGER else {"i": str(value)}
    if type(value) is float:
        require(value == value and abs(value) != float("inf"), "non-finite value")
        return {"f": repr(value)}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return {"v": [typed(item) for item in value]}
    if isinstance(value, (list, tuple)):
        return [typed(item) for item in value]
    if isinstance(value, Mapping):
        pairs = [[typed(key), typed(item)] for key, item in value.items()]
        return {"m": sorted(pairs, key=lambda pair: value_key(pair[0]))}
    if isinstance(value, (set, frozenset)):
        return {"s": sorted((typed(item) for item in value), key=value_key)}
    if isinstance(value, int):  # an integer enumeration
        return typed(int(value))
    raise SpaceError(f"{type(value).__name__} has no typed encoding")


def untyped(encoded: object) -> object:
    """The plain value a typed encoding stands for. Versions and sets come back as tuples."""
    if isinstance(encoded, list):
        return [untyped(item) for item in encoded]
    if isinstance(encoded, dict):
        require(len(encoded) == 1, "a typed value has one tag")
        ((tag, body),) = encoded.items()
        if tag == "i":
            return int(body)
        if tag == "f":
            return float(body)
        if tag in ("v", "s"):
            return tuple(untyped(item) for item in body)
        if tag == "m":
            return {_hashable(untyped(key)): untyped(item) for key, item in body}
        raise SpaceError(f"unknown value tag {tag!r}")
    return encoded


def _hashable(value: object) -> object:
    return tuple(_hashable(item) for item in value) if isinstance(value, list) else value


def value_key(encoded: object) -> str:
    """The identity of a typed value, which is its compact JSON text."""
    return json.dumps(
        encoded, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def compact(document: object) -> str:
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def identity(kind: str, payload: Mapping) -> str:
    """A 128-bit identifier of typed content. ``kind`` keeps identifiers of two kinds apart."""
    text = compact({"kind": kind, "of": payload})
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def content_hash(document: object) -> str:
    return hashlib.sha256(compact(document).encode("utf-8")).hexdigest()


# Columns ------------------------------------------------------------------------------


def encode_column(indexes: Sequence[int]) -> object:
    """Store one index per slot as a constant, a short text or a list. ``-1`` means absent."""
    if not indexes:
        return ""
    distinct = set(indexes)
    if len(distinct) == 1:
        return indexes[0]
    if max(distinct) < len(ALPHABET) - 1:
        return "".join(ALPHABET[index + 1] for index in indexes)
    return list(indexes)


_CODES = {character: code - 1 for code, character in enumerate(ALPHABET)}


def decode_column(column: object, slots: int) -> list[int]:
    """Expand a column written by ``encode_column`` to one index per slot; ``-1`` is absent."""
    if type(column) is int:
        return [column] * slots
    if isinstance(column, str):
        require(len(column) == slots, "a text column has one character per slot")
        require(all(character in _CODES for character in column), "invalid text column")
        return [_CODES[character] for character in column]
    require(isinstance(column, list) and len(column) == slots, "a column has one index per slot")
    require(all(type(index) is int for index in column), "a column holds integer indexes")
    return list(column)


def _zigzag(number: int) -> int:
    return 2 * number if number >= 0 else -2 * number - 1


def pack_integers(numbers: Iterable[int]) -> bytes:
    """Delta-code integers in order as little-endian base-128 varints."""
    packed, before = bytearray(), 0
    for number in numbers:
        code = _zigzag(number - before)
        before = number
        while code >= 128:
            packed.append(code & 127 | 128)
            code >>= 7
        packed.append(code)
    return bytes(packed)


def unpack_integers(data: bytes) -> list[int]:
    """Invert ``pack_integers``. Raise SpaceError on a truncated final varint."""
    numbers, before, code, shift = [], 0, 0, 0
    for byte in data:
        code |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            before += code >> 1 if code % 2 == 0 else -(code + 1) // 2
            numbers.append(before)
            code = shift = 0
    require(shift == 0, "truncated integer column")
    return numbers


def check_typed(encoded: object, where: str) -> None:
    """Raise SpaceError unless ``encoded`` is a value ``typed`` can write."""
    if encoded is None or type(encoded) in (bool, str):
        return
    if type(encoded) is int:
        require(abs(encoded) <= SAFE_INTEGER, f"{where}: an integer beyond the safe range")
        return
    if isinstance(encoded, list):
        for item in encoded:
            check_typed(item, where)
        return
    require(isinstance(encoded, dict) and len(encoded) == 1, f"{where}: invalid typed value")
    ((tag, body),) = encoded.items()
    if tag in ("i", "f"):
        require(isinstance(body, str), f"{where}: a tagged number is text")
        try:
            number = int(body) if tag == "i" else float(body)
        except ValueError as error:
            raise SpaceError(f"{where}: invalid tagged number {body!r}") from error
        require(tag == "i" or math.isfinite(number), f"{where}: non-finite value")
    elif tag in ("v", "s"):
        require(isinstance(body, list), f"{where}: a tagged sequence is a list")
        for item in body:
            check_typed(item, where)
    elif tag == "m":
        require(isinstance(body, list), f"{where}: a mapping is a list of pairs")
        for pair in body:
            require(isinstance(pair, list) and len(pair) == 2, f"{where}: invalid mapping pair")
            check_typed(pair[0], where)
            check_typed(pair[1], where)
    else:
        raise SpaceError(f"{where}: unknown value tag {tag!r}")


# Regions ------------------------------------------------------------------------------
#
# A size group of a tuning config is its fork axes (the parameters with several values,
# in the generator's order), its groups (lists of entries whose values are set together)
# and its constants. These functions read that description the way
# ``constructLazyForkPermutations`` enumerates it, with no knowledge of the values. The
# generator's activation calls them on its own parameters, and a reader on a document's
# fields. Neither lists every permutation.


def combinations(groups: Sequence[Sequence[Mapping]]) -> Iterator[tuple[list[int], dict]]:
    """Every choice of one entry per group, in the generator's order, with what it sets.

    Entries merge in group order, and a later group's value replaces an earlier one's,
    as the generator merges them. The choices are produced one at a time.
    """
    for entries in itertools.product(*(range(len(group)) for group in groups)):
        together: dict = {}
        for group, entry in zip(groups, entries):
            together.update(group[entry])
        yield list(entries), together


def overridden(groups: Sequence[Sequence[Mapping]], entries: Sequence[int]) -> list[list]:
    """``[group, name]`` for each value a chosen entry sets that a later chosen entry replaces."""
    found = []
    for place, entry in enumerate(entries):
        later = set()
        for after in range(place + 1, len(groups)):
            later.update(groups[after][entries[after]])
        found += [[place, name] for name in groups[place][entry] if name in later]
    return found


def _combination_limit(groups: Sequence[Sequence[Mapping]]) -> None:
    count = math.prod(len(group) for group in groups)
    require(
        count <= MAX_COMBINATIONS,
        f"the groups have {count} combinations of entries; at most {MAX_COMBINATIONS} are counted",
    )


def _free(axes: Sequence[tuple[str, Sequence]], together: Mapping) -> tuple[list, int]:
    free = [(name, values) for name, values in axes if name not in together]
    return free, math.prod(len(values) for _, values in free)


def region_requests(
    axes: Sequence[tuple[str, Sequence]], groups: Sequence[Sequence[Mapping]], ordinals
) -> dict:
    """The fork permutation at each ordinal and the group entries it takes.

    A permutation maps the fork axes, then the group values the axes do not name, to the
    value it requests. That is the mapping the generator yields at that position, keys in
    its order. Returns ``{ordinal: (entries, request)}``. One pass over the combinations
    serves every ordinal. An ordinal beyond the last permutation raises SpaceError.
    """
    _combination_limit(groups)
    wanted = sorted(set(ordinals))
    found: dict = {}
    start, place = 0, 0
    for entries, together in combinations(groups):
        if place == len(wanted):
            break
        free, many = _free(axes, together)
        sizes = dict((name, len(values)) for name, values in free)
        while place < len(wanted) and wanted[place] < start + many:
            left = wanted[place] - start
            chosen = {}
            for name, values in axes:
                if name in together:
                    chosen[name] = together[name]
                else:
                    left, index = divmod(left, sizes[name])
                    chosen[name] = values[index]
            for name, value in together.items():
                chosen.setdefault(name, value)
            found[wanted[place]] = (entries, chosen)
            place += 1
        start += many
    require(place == len(wanted), f"the size group has no permutation {wanted[place:][:1]}")
    return found


def region_counts(
    axes: Sequence[tuple[str, Sequence]],
    groups: Sequence[Sequence[Mapping]],
    constants: Mapping[str, tuple[object, str]],
) -> dict:
    """What every permutation of a size group requests, counted without listing them.

    ``axes`` and ``groups`` hold typed values and the config names them; ``constants``
    maps a field to its typed value and origin, and a group entry that sets the field
    replaces it. Returns the permutation count, how many permutations take each group
    entry, the axes some permutation leaves free, and per field its origin, the count of
    every value and how many permutations request no value for it.
    """
    _combination_limit(groups)
    total = 0
    taken = [[0] * len(group) for group in groups]
    covered: dict = {}
    fields: dict = {}
    free: set = set()

    def add(name: str, value: object, many: int, origin: str) -> None:
        field = fields.setdefault(name, {"origins": set(), "counts": {}})
        field["origins"].add(origin)
        field["counts"].setdefault(value_key(value), [value, 0])[1] += many

    for entries, together in combinations(groups):
        loose, many = _free(axes, together)
        if not many:
            continue
        total += many
        require(total <= SAFE_INTEGER, "the size group has more permutations than can be counted")
        for group, entry in enumerate(entries):
            taken[group][entry] += many
        for name, values in loose:
            free.add(name)
            for value in values:
                add(name, value, many // len(values), "stored")
        for name, value in together.items():
            add(name, value, many, "stored")
            covered[name] = covered.get(name, 0) + many
    for name, (value, origin) in constants.items():
        if total - covered.get(name, 0):
            add(name, value, total - covered.get(name, 0), origin)
    for field in fields.values():
        origins = field.pop("origins")
        field["origin"] = origins.pop() if len(origins) == 1 else "mixed"
        field["absent"] = total - sum(count for _, count in field["counts"].values())
    return {"permutations": total, "taken": taken, "free": sorted(free), "fields": fields}


# Witnesses ----------------------------------------------------------------------------


def witness_rows(section: Mapping, fields: Mapping[str, Mapping] | None = None) -> list[dict]:
    """Every slot of a witness section as one complete row, expanded from its columns.

    A row names its profile, context, state and the typed-value key each field binds, per
    facet, and whether it is an unchecked declaration. The capability facts of the
    context are bound by every row that binds a value, and by no row whose derivation
    returned nothing. ``fields``, the section's fields, adds the facts the generator
    assumes without a probe. ``support`` and ``strokes`` read these rows and nothing else.
    """
    unchecked = section.get("unchecked", {})
    slots = section["slots"]
    rows = [
        {
            "id": section["ids"][slot],
            "slot": slot,
            "profile": section["profile"],
            "context": section["context"]["id"],
            "state": state,
            "unchecked": str(slot) in unchecked,
            "effective": {},
            "requested": {},
            "origin": {},
        }
        for slot, state in enumerate(slot_states(section))
    ]
    for name, column in section["columns"].items():
        keys = [value_key(value) for value in column["values"]]
        effective = decode_column(column["e"], slots)
        requested = decode_column(column["r"], slots) if "r" in column else effective
        origins = decode_column(column["o"], slots)
        for slot, row in enumerate(rows):
            if effective[slot] >= 0:
                row["effective"][name] = keys[effective[slot]]
            if requested[slot] >= 0 and origins[slot] != ORIGINS.index("derived"):
                row["requested"][name] = keys[requested[slot]]
            if origins[slot] >= 0:
                row["origin"][name] = ORIGINS[origins[slot]]
    probed = section["context"].get("target") or {}
    facts = {f"target/{name}": value_key(value) for name, value in probed.items()}
    for name, field in (fields or {}).items():
        if field.get("namespace") == "target" and "assumed" in field and name not in facts:
            facts[name] = value_key(field["assumed"])
    origins = dict.fromkeys(facts, CONTEXT_ORIGIN)
    for row in rows:
        if not row["effective"]:
            continue  # nothing was derived, so nothing ran against the target
        row["effective"].update(facts)
        row["origin"].update(origins)
    return rows


def slot_states(section: Mapping) -> list[str]:
    return [REQUEST_STATES[code] for code in decode_column(section["states"], section["slots"])]


def witness_ids(section: Mapping) -> list[str]:
    """The identifier of every slot, computed from the section's own columns.

    A witness is its context, its request with presence and its effective state. The
    bookkeeping of ``record/*`` is an occurrence, not part of it, so two slots that
    differ only there are one witness. A section whose columns were changed or removed
    does not give the identifiers it carries.
    """
    slots = section["slots"]
    digests = [hashlib.sha256(section["context"]["id"].encode("ascii")) for _ in range(slots)]
    for name in sorted(section["columns"]):
        if name.startswith("record/"):
            continue
        column = section["columns"][name]
        keys = [value_key(value).encode("utf-8") for value in column["values"]]
        effective = decode_column(column["e"], slots)
        requested = decode_column(column["r"], slots) if "r" in column else effective
        origins = decode_column(column["o"], slots)
        prefix = b"\0" + name.encode("utf-8") + b"\0"
        chunks: dict = {}
        for digest, bound, asked, origin in zip(digests, effective, requested, origins):
            if bound < 0 and asked < 0:
                continue
            chunk = chunks.get((bound, asked, origin))
            if chunk is None:
                chunk = chunks[(bound, asked, origin)] = (
                    prefix
                    + bytes([origin + 1])
                    + (keys[asked] if asked >= 0 else b"\1")
                    + b"\0"
                    + (keys[bound] if bound >= 0 else b"\1")
                )
            digest.update(chunk)
    return [digest.hexdigest()[:32] for digest in digests]


def slot_bindings(section: Mapping, slot: int) -> dict:
    """``(origin, requested key, effective key)`` per field of one slot, as ``witness_ids``
    hashes them. A key is None where the facet is absent; an absent field is left out."""
    slots = section["slots"]
    found = {}
    for name, column in section["columns"].items():
        bound = decode_column(column["e"], slots)[slot]
        asked = decode_column(column["r"], slots)[slot] if "r" in column else bound
        origin = decode_column(column["o"], slots)[slot]
        if bound < 0 and asked < 0:
            continue
        values = column["values"]
        found[name] = (
            origin,
            value_key(values[asked]) if asked >= 0 else None,
            value_key(values[bound]) if bound >= 0 else None,
        )
    return found


def bindings_digest(context_id: str, found: Mapping) -> str:
    """The witness identifier of ``(origin, requested key, effective key)`` per field.

    It is ``witness_ids`` for one slot, with the same fields in the same order, hashed the
    same way. ``record/*`` bookkeeping is left out.
    """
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
            + (asked.encode("utf-8") if asked is not None else b"\1")
            + b"\0"
            + (bound.encode("utf-8") if bound is not None else b"\1")
        )
    return digest.hexdigest()[:32]


def delta_triples(delta: Mapping) -> dict:
    """A query result's binding differences as ``bindings_digest`` triples.

    ``delta`` maps a field to None where the result does not bind it, or to its
    ``origin`` with the typed ``requested`` and ``effective`` values it binds; a facet
    the result does not bind is left out.
    """
    found = {}
    for name, entry in delta.items():
        if entry is None:
            found[name] = None
            continue
        require(isinstance(entry, Mapping), f"{name}: a binding is a mapping")
        require(entry.get("origin") in ORIGINS, f"{name}: unknown origin")
        found[name] = (
            ORIGINS.index(entry["origin"]),
            value_key(entry["requested"]) if "requested" in entry else None,
            value_key(entry["effective"]) if "effective" in entry else None,
        )
    return found


def support(
    rows: Iterable[Mapping], pins: Iterable[Sequence], *, profile: str, context: str
) -> list[Mapping]:
    """The accepted witnesses of one profile and context that bind every pin.

    A pin is ``(field, facet, typed value)``. This scans complete rows. A witness
    supports the pins only if that one witness binds all of them, so a combination whose
    parts come from different witnesses has no support. Witnesses of another profile or
    context never count, whatever values they share.
    """
    require(profile in PROFILES, f"unknown profile {profile!r}")
    wanted = []
    for name, facet, value in pins:
        require(facet in FACETS, f"unknown facet {facet!r}")
        wanted.append((name, facet, value_key(value)))
    return [
        row
        for row in rows
        if row["profile"] == profile
        and row["context"] == context
        and row["state"] == "accepted"
        and all(row[facet].get(name) == key for name, facet, key in wanted)
    ]


class SupportIndex:
    """Postings of complete witness rows, which give for each pin the rows that bind it.

    ``support`` intersects the postings of every pin, so it answers what the reference
    ``support`` scan answers without reading every row, the same rows in row order.
    A posting is the set of rows that bind one value, never a relation between two
    values, so an intersection can only name rows that bind every pin themselves.
    """

    def __init__(self, rows: Iterable[Mapping]):
        self.rows = list(rows)
        self.postings: dict = {}
        self.scopes: dict = {}
        for place, row in enumerate(self.rows):
            if row["state"] != "accepted":
                continue
            self.scopes.setdefault((row["profile"], row["context"]), set()).add(place)
            for facet in FACETS:
                for name, key in row[facet].items():
                    self.postings.setdefault((name, facet, key), set()).add(place)

    def support(self, pins: Iterable[Sequence], *, profile: str, context: str) -> list[Mapping]:
        require(profile in PROFILES, f"unknown profile {profile!r}")
        found = set(self.scopes.get((profile, context), set()))
        for name, facet, value in pins:
            require(facet in FACETS, f"unknown facet {facet!r}")
            found &= self.postings.get((name, facet, value_key(value)), set())
            if not found:
                break
        return [self.rows[place] for place in sorted(found)]


def strokes(rows: Iterable[Mapping], selected: Sequence[str], order: Sequence[str]) -> list[dict]:
    """The line segments of the selected witnesses, one polyline per occurrence.

    A selection is a witness identifier or a ``(witness identifier, slot)`` pair. Equal
    payloads are one witness stored in several slots, and the slots differ in their
    bookkeeping. A pair draws that one occurrence, and an identifier alone draws every
    occurrence of the witness. ``order`` is the drawing order of the fields. A segment
    joins two cells that one occurrence binds. It carries its witness, and its slot when
    the row names one; each end holds only the field, the value and the witness. Only
    accepted witnesses and unchecked declarations draw; a refused or raised request is
    never a line. Nothing is drawn because two cells are lit. A selection that names no
    stored witness draws nothing, and a selection of more than ``DISTINCT_STROKES``
    witnesses returns no segments, to be shown as counts.
    """
    chosen = []
    for item in selected:
        entry = (item, None) if isinstance(item, str) else tuple(item)
        require(len(entry) == 2, "a selection is a witness or a (witness, slot) pair")
        if entry not in chosen:
            chosen.append(entry)
    if len({witness for witness, _ in chosen}) > DISTINCT_STROKES:
        return []
    by_id: dict = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    segments = []
    for witness, slot in chosen:
        for row in by_id.get(witness, []):
            if slot is not None and row.get("slot") != slot:
                continue
            # An accepted witness draws, and so does an unchecked declaration. A request
            # that raised derived nothing and has no line, whatever it carries.
            if row["state"] != "accepted" and not row.get("unchecked"):
                continue
            cells = [(name, row["effective"][name]) for name in order if name in row["effective"]]
            end_of = lambda cell: {"field": cell[0], "value": cell[1], "witness": witness}
            for start, end in zip(cells, cells[1:]):
                segment = {"witness": witness, "from": end_of(start), "to": end_of(end)}
                if "slot" in row:
                    segment["slot"] = row["slot"]
                segments.append(segment)
    return segments


def _unpacked(text: object) -> list[int]:
    require(isinstance(text, str), "a packed column is base64 text")
    try:
        return unpack_integers(base64.b64decode(text, validate=True))
    except ValueError as error:  # binascii.Error is a ValueError
        raise SpaceError(f"invalid packed column: {error}") from error


def row_index(section: Mapping) -> dict:
    """The exact rows of a section, unpacked and checked.

    ``sizes`` has one list per key position and ``width`` the number of key components
    each row really has. A row shorter than the widest is padded with zeros beyond its
    width, so no component of a longer row is lost. ``slot`` is the kernel each row
    selects.
    """
    rows = section["rows"]
    count = rows.get("count")
    require(type(count) is int and count >= 0, "invalid row count")
    require(isinstance(rows.get("sizes"), list), "the row index has size columns")
    sizes = [_unpacked(column) for column in rows["sizes"]]
    slots = _unpacked(rows.get("slot"))
    require(len(slots) == count, "the row index has one slot per row")
    require(all(len(column) == count for column in sizes), "ragged row index")
    width = rows.get("width", len(sizes))
    widths = [width] * count if type(width) is int else _unpacked(width)
    require(len(widths) == count, "the row index has one width per row")
    require(all(0 <= size <= len(sizes) for size in widths), "a row is wider than its index")
    require(not count or max(widths) == len(sizes), "the row index has an unused size column")
    kernels = section["slots"]
    require(all(0 <= slot < kernels for slot in slots), "a row selects a slot the file lacks")
    for place, column in enumerate(sizes):
        require(
            all(abs(size) <= SAFE_INTEGER for size in column),
            "a row size is beyond the integers a reader can represent",
        )
        require(
            all(size == 0 for size, held in zip(column, widths) if place >= held),
            "a row has a size beyond its width",
        )
    return {
        "sizes": sizes,
        "width": widths,
        "slot": slots,
        "state": rows["state"],
        "cause": rows.get("cause"),
    }


def row_key(index: Mapping, row: int) -> list[int]:
    """The complete raw key of one exact row, every component the file stores for it."""
    return [column[row] for column in index["sizes"][: index["width"][row]]]


def section_fields(document: Mapping, section: Mapping) -> dict:
    """The fields a section's columns refer to, the catalog's and the file's own."""
    fields = {field["id"]: field for field in document["catalog"]["fields"]}
    fields.update({field["id"]: field for field in section.get("fields", [])})
    return fields


LAUNCH_SIZES = ("launch/M", "launch/N", "launch/Batch", "launch/K")


def light(document: Mapping, slot: int, row: int | None = None, section: int = 0) -> dict:
    """What selecting one kernel lights, which is every value its witness binds, one per field.

    Each field gives the effective value, the requested value, where the request came
    from and whether the two differ. A row adds the launch sizes and never changes the
    kernel. An unchecked kernel is a declaration. It is lit and has no moves.
    """
    part = document["witnesses"][section]
    require(type(slot) is int and 0 <= slot < part["slots"], f"the logic file has no slot {slot}")
    fields = section_fields(document, part)
    state = slot_states(part)[slot]
    cells = []
    for name in sorted(part["columns"], key=lambda name: (fields[name]["at"], name)):
        column = part["columns"][name]
        effective = decode_column(column["e"], part["slots"])[slot]
        requested = decode_column(column["r"], part["slots"])[slot] if "r" in column else effective
        origin = decode_column(column["o"], part["slots"])[slot]
        if effective < 0 and requested < 0:
            continue
        cell = {"field": name, "lane": fields[name]["lane"], "origin": ORIGINS[origin]}
        if effective >= 0:
            cell["effective"] = column["values"][effective]
        if requested >= 0 and ORIGINS[origin] != "derived":
            cell["requested"] = column["values"][requested]
            same = [requested, effective] in column.get("same", [])
            cell["differs"] = requested != effective and not same
        cells.append(cell)
    # The capability facts of the context are the same for every kernel of the section and
    # lit only for a kernel that binds something. A request that raised derived nothing.
    facts = part["context"].get("target") or {}
    binds = any("effective" in cell for cell in cells)
    for name, field in fields.items():
        if not binds or field.get("namespace") != "target":
            continue
        cell = {"field": name, "lane": field["lane"], "origin": CONTEXT_ORIGIN}
        if field["name"] in facts:
            cell["effective"] = facts[field["name"]]
        elif "assumed" in field:  # read with a default and absent from the probed map
            cell.update(effective=field["assumed"], assumed=True)
        else:
            continue
        cells.append(cell)
    cells.sort(key=lambda cell: (fields[cell["field"]]["at"], cell["field"]))
    index = row_index(part)
    ordinals = [ordinal for ordinal, owner in enumerate(index["slot"]) if owner == slot]
    unchecked = part.get("unchecked", {}).get(str(slot))
    record = {
        "schema": SCHEMA,
        "kind": "light",
        "catalog": document["catalog"]["id"],
        "source": part["source"],
        "witness": {
            "id": part["ids"][slot],
            "slot": slot,
            "profile": part["profile"],
            "scope": part["scope"],
            "context": part["context"]["id"],
            "state": state,
            "unchecked": unchecked,
            "refused": part.get("refused", {}).get(str(slot)),
            "movable": state == "accepted",
            "moves": [],
            "rows": len(ordinals),
        },
        "row": None,
        "fields": cells,
    }
    if "indeterminate" in part:
        record["witness"]["indeterminate"] = part["indeterminate"].get(str(slot))
    if part["profile"] == CONFIG:
        record["witness"].update(_taken(part, slot))
    if row is not None:
        require(type(row) is int and 0 <= row < len(index["slot"]), f"no exact row {row}")
        require(index["slot"][row] == slot, f"exact row {row} selects slot {index['slot'][row]}")
        sizes = row_key(index, row)
        record["row"] = {"ordinal": row, "state": index["state"], "sizes": sizes}
        if index["state"] == "accepted" and len(sizes) >= len(LAUNCH_SIZES):
            record["row"]["launch"] = dict(zip(LAUNCH_SIZES, sizes))
        elif index["state"] == "accepted":
            record["row"]["cause"] = "The row has fewer sizes than M, N, batch and K."
        else:
            record["row"]["cause"] = index["cause"]
    return record


def _taken(part: Mapping, slot: int) -> dict:
    """The permutation a config slot derives and the group entries it takes.

    Only those two values are read from the slot's record; nothing else in it can stand
    for the witness. ``overridden`` names each value of a taken entry that a later
    group's entry replaced, as the generator merges them.
    """
    record = part["permutations"][slot]
    groups = [[entry["values"] for entry in group["entries"]] for group in part["region"]["groups"]]
    return {
        "permutation": record["permutation"],
        "groups": list(record["groups"]),
        "overridden": overridden(groups, record["groups"]),
    }


def region(document: Mapping, section: int = 0) -> dict:
    """What an unexpanded tuning config lights, a set of values per field with counts.

    A count is how many permutations of the config request the value, and ``absent``
    how many request none. A region is a set, not a path. It has no witness identifier
    and draws no stroke, and the entries of each ``Groups`` list stay joint, each with
    the permutations that use it. A size group that does not fork has no permutation.
    """
    part = document["witnesses"][section]
    require(part["profile"] == CONFIG, "only a benchmark-config section has a region")
    fields = section_fields(document, part)
    held = part["region"]
    cells = [
        {
            "field": name,
            "lane": fields[name]["lane"],
            "origin": entry["origin"],
            "values": [
                {"value": value, "count": count}
                for value, count in zip(entry["values"], entry["counts"])
            ],
            "absent": entry["absent"],
        }
        for name, entry in sorted(held["fields"].items(), key=lambda item: fields[item[0]]["at"])
    ]
    states = slot_states(part)
    return {
        "schema": SCHEMA,
        "kind": "region",
        "catalog": document["catalog"]["id"],
        "source": part["source"],
        "profile": part["profile"],
        "context": part["context"]["id"],
        "permutations": held["permutations"],
        "forks": held["forks"],
        "free": held["free"],
        "axes": held["axes"],
        "groups": held["groups"],
        "custom_kernels": held["custom_kernels"],
        "fields": cells,
        "witnesses": [
            {"id": part["ids"][slot], "state": states[slot], **_taken(part, slot)}
            for slot in range(part["slots"])
        ],
    }


# Request states -----------------------------------------------------------------------

RAISED = "TensileLite raised "


def classify(verdict: Mapping | None = None, *, error: BaseException | None = None) -> str:
    """The one state a request ends in, from the oracle's raw verdict or its failure.

    A request that was never evaluated is ``unprobed``; one the generator replaced is
    ``normalized``. An exception is not a refusal. It is ``indeterminate``, like a
    verdict whose candidate bypassed the generator's checks or failed with an error the
    generator did not attribute to a rule.
    """
    if error is not None:
        return "indeterminate"
    if verdict is None:
        return "unprobed"
    if verdict.get("indeterminate"):
        return "indeterminate"
    if verdict.get("replaced"):
        return "normalized"
    if verdict.get("legal"):
        return "accepted"
    # The oracle records a failure that decided nothing as ``indeterminate``. A reason that
    # still reports an unattributed raise decided nothing either. A refusal that a rule
    # raised on purpose names its message without that prefix.
    reasons = verdict.get("reject_reasons") or []
    if not reasons or any(str(reason).startswith(RAISED) for reason in reasons):
        return "indeterminate"
    return "refused"


# Document invariants ------------------------------------------------------------------


def _scan(node: object, path: str) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            require(key not in FORBIDDEN, f"{path}: {key!r} is not part of the space")
            _scan(value, f"{path}.{key}")
    elif isinstance(node, list):
        for item in node:
            _scan(item, path)


def _causes(section: Mapping, name: str, states: Sequence[str], state: str) -> None:
    """A map of slot to cause names exactly the slots in ``state``, each with its cause."""
    causes = section.get(name, {})
    require(isinstance(causes, dict), f"{name} maps a slot to its cause")
    slots = {str(slot) for slot, held in enumerate(states) if held == state}
    require(set(causes) == slots, f"{name} names exactly the {state} slots")
    require(all(causes.values()), f"every slot in {name} says why")


def validate_section(section: Mapping, fields: Mapping[str, Mapping]) -> None:
    """Check one witness section against its catalog's fields.

    A witness is a complete assignment. Every slot requests, and every accepted slot
    binds, each field that has a default; the identifiers are those its columns give;
    the attestation agrees with the slot states; and the row index decodes to rows that
    select slots of this section.
    """
    require(section.get("profile") in PROFILES, "a witness section names its profile")
    require(section.get("scope") in SCOPES, "a witness section names its scope")
    context = section.get("context")
    require(isinstance(context, dict) and context.get("id"), "a witness section has a context")
    require(context.get("profile") == section["profile"], "the context names the same profile")
    target = context.get("target", {})
    require(isinstance(target, dict), "the context's capability facts are a mapping")
    for value in target.values():
        check_typed(value, "context target")
    require(
        context.get("capabilities") == content_hash(target),
        "the context's capability hash is not that of its facts",
    )
    require(
        context["id"]
        == identity(
            "context", {key: value for key, value in context.items() if key not in ("id", "target")}
        ),
        "the context identifier is not that of its fields",
    )
    _validate_source(section)
    slots = section.get("slots")
    require(type(slots) is int and slots >= 0, "invalid slot count")
    codes = decode_column(section.get("states"), slots)
    require(all(0 <= code < len(REQUEST_STATES) for code in codes), "unknown slot state")
    states = [REQUEST_STATES[code] for code in codes]
    require(
        all(state in ("accepted", "refused", "indeterminate") for state in states),
        "a stored slot is accepted, refused or indeterminate",
    )
    ids = section.get("ids")
    require(isinstance(ids, list) and len(ids) == slots, "one witness identifier per slot")
    if section["profile"] == CONFIG:
        # A tuning config's permutation is indeterminate because it bypasses the checks
        # or because nothing decided it. The two maps name those slots between them.
        unchecked, raised = section.get("unchecked", {}), section.get("indeterminate", {})
        require(
            isinstance(unchecked, dict) and isinstance(raised, dict),
            "unchecked and indeterminate map a slot to its cause",
        )
        require(not set(unchecked) & set(raised), "a slot has one indeterminate cause")
        _causes({"causes": {**unchecked, **raised}}, "causes", states, "indeterminate")
    else:
        _causes(section, "unchecked", states, "indeterminate")
    _causes(section, "refused", states, "refused")

    attestation = section.get("attestation")
    require(isinstance(attestation, dict), "a witness section has an attestation")
    require(
        attestation.get("derives") == {"profile": section["profile"], "scope": section["scope"]},
        "the attestation names the section's profile and scope",
    )
    mismatches = attestation.get("type_mismatches")
    require(type(mismatches) is int and mismatches >= 0, "invalid type-mismatch count")
    mismatched = section.get("mismatched", {})
    require(isinstance(mismatched, dict), "mismatched maps a slot to its type mismatches")
    require(bool(mismatches) == bool(mismatched), "the type-mismatch count names its slots")
    for slot, found in mismatched.items():
        require(slot.isdigit() and int(slot) < slots and found, "invalid type-mismatch record")
        require(states[int(slot)] != "accepted", "a slot with a type mismatch is never accepted")

    columns = section.get("columns")
    require(isinstance(columns, dict), "a witness section has columns")
    derived = ORIGINS.index("derived")
    decoded = {}
    for name, column in columns.items():
        require(name in fields, f"{name} has no field in the catalog")
        require(isinstance(column, dict), f"{name}: expected a column")
        values = column.get("values")
        require(isinstance(values, list), f"{name}: expected a value list")
        for value in values:
            check_typed(value, name)
        keys = [value_key(value) for value in values]
        require(len(set(keys)) == len(keys), f"{name}: a value is one node")
        require("e" in column and "o" in column, f"{name}: a column has values and origins")
        effective = decode_column(column["e"], slots)
        requested = decode_column(column["r"], slots) if "r" in column else effective
        origins = decode_column(column["o"], slots)
        constant = all(type(column.get(part, 0)) is int for part in ("e", "r", "o"))
        for slot in range(min(slots, 1) if constant else slots):
            bound, asked, origin = effective[slot], requested[slot], origins[slot]
            require(
                -1 <= bound < len(values) and -1 <= asked < len(values),
                f"{name}: value index out of range",
            )
            require(-1 <= origin < len(ORIGINS), f"{name}: unknown origin")
            require(
                (origin < 0) == (bound < 0 and asked < 0),
                f"{name}: a bound value has an origin and an absent one has none",
            )
            require(origin != derived or asked == bound, f"{name}: a derived value has no request")
        for pair in column.get("same", []):
            require(
                isinstance(pair, list)
                and len(pair) == 2
                and all(type(index) is int and 0 <= index < len(values) for index in pair),
                f"{name}: invalid pair of equal values",
            )
        if "d" in column:
            require(len(column["d"]) == len(values), f"{name}: one domain place per value")
        decoded[name] = (effective, requested, origins)

    for name, field in fields.items():
        if not slots or "default" not in field:
            continue
        if name.partition("/")[0] not in REQUEST_NAMESPACES:
            continue
        require(name in decoded, f"{name}: every witness requests a field that has a default")
        effective, requested, _ = decoded[name]
        for slot, state in enumerate(states):
            require(requested[slot] >= 0, f"{name}: slot {slot} has no request")
            require(
                state != "accepted" or effective[slot] >= 0,
                f"{name}: accepted slot {slot} binds no effective value",
            )
    require(ids == witness_ids(section), "the witness identifiers do not match the columns")

    rows = section.get("rows")
    require(isinstance(rows, dict), "a witness section has a row index")
    require(rows.get("state") in ("accepted", "indeterminate"), "invalid row index state")
    require(rows["state"] == "accepted" or rows.get("cause"), "an unread row index says why")
    row_index(section)
    if section["profile"] == CONFIG:
        _validate_region(section, fields, decoded)
    else:
        require("region" not in section, "only a benchmark-config section has a region")


# The keys a reader shows of each profile's source, beyond its content hash.
SOURCE_KEYS = {
    "logic-load": {"logic_file": str, "logic_sha256": str, "library_type": str, "layout": str},
    CONFIG: {
        "config_file": str,
        "config_sha256": str,
        "problem": int,
        "group": int,
        "problem_type": str,
    },
}


def _validate_source(section: Mapping) -> None:
    source = section.get("source")
    require(isinstance(source, dict), "a witness section names its source")
    for key, kind in SOURCE_KEYS[section["profile"]].items():
        require(
            type(source.get(key)) is kind,
            f"the source of a {section['profile']} section names {key}",
        )


def _count(value: object, name: str) -> int:
    require(type(value) is int and 0 <= value <= SAFE_INTEGER, f"{name}: invalid count")
    return value


def _region_parts(held: Mapping, fields: Mapping[str, Mapping]) -> tuple[list, list, dict]:
    """The fork axes, groups and constants of a region, each checked for shape."""
    axes = held.get("axes")
    require(isinstance(axes, list), "region: axes is a list")
    parts = []
    for axis in axes:
        require(
            isinstance(axis, dict)
            and set(axis) == {"field", "values"}
            and axis["field"] in fields
            and isinstance(axis["values"], list)
            and axis["values"],
            "region: an axis is a catalog field with its values",
        )
        for value in axis["values"]:
            check_typed(value, f"region: axis {axis['field']}")
        parts.append((axis["field"], axis["values"]))
    require(len({name for name, _ in parts}) == len(parts), "region: an axis is named once")
    groups = held.get("groups")
    require(isinstance(groups, list), "region: groups is a list")
    entries = []
    for place, group in enumerate(groups):
        listed = group.get("entries") if isinstance(group, dict) else None
        require(isinstance(listed, list) and listed, f"region: group {place} has entries")
        for entry in listed:
            require(
                isinstance(entry, dict)
                and isinstance(entry.get("values"), dict)
                and all(name in fields for name in entry["values"]),
                f"region: an entry of group {place} binds catalog fields",
            )
            _count(entry.get("permutations"), "group entry")
            for value in entry["values"].values():
                check_typed(value, f"region: group {place}")
        entries.append([entry["values"] for entry in listed])
    constants = held.get("constants")
    require(isinstance(constants, dict), "region: constants maps a field to its value")
    fixed = {}
    for name, constant in constants.items():
        require(
            name in fields
            and isinstance(constant, dict)
            and set(constant) == {"value", "origin"}
            and constant["origin"] in REGION_ORIGINS[:2],
            f"region: invalid constant {name}",
        )
        check_typed(constant["value"], f"region: constant {name}")
        fixed[name] = (constant["value"], constant["origin"])
    return parts, entries, fixed


def _validate_region(section: Mapping, fields: Mapping[str, Mapping], decoded: Mapping) -> None:
    """Check the region of a tuning config and the permutations its witnesses come from.

    The region keeps the fork axes, groups and constants of its size group, and every
    count is counted again from them. Those are the permutations, each group entry's, and
    each field's values and absences. A witness names one permutation of the region, once,
    with the group entries that permutation takes, and requests exactly the values that
    permutation requests, so no combination outside a group's entries is a witness.
    """
    held = section.get("region")
    require(isinstance(held, dict), "a benchmark-config section has a region")
    total = _count(held.get("permutations"), "region")
    require(type(held.get("forks")) is bool, "region: forks says whether the step forks")
    axes, groups, constants = _region_parts(held, fields)
    _count(held.get("custom_kernels"), "region custom kernels")
    if held["forks"]:
        counted = region_counts(axes, groups, constants)
    else:
        require(not axes and not constants, "region: a step that does not fork has no axes")
        counted = {
            "permutations": 0,
            "taken": [[0] * len(group) for group in groups],
            "free": [],
            "fields": {},
        }
    require(total == counted["permutations"], "region: the permutations are not those counted")
    for place, group in enumerate(held["groups"]):
        require(
            [entry["permutations"] for entry in group["entries"]] == counted["taken"][place],
            f"region: the entries of group {place} are not taken as counted",
        )
    require(held.get("free") == counted["free"], "region: the free fields are not those counted")
    listed = held.get("fields")
    require(isinstance(listed, dict), "region: a region maps a field to its values")
    require(set(listed) == set(counted["fields"]), "region: the fields are not those counted")
    for name, entry in listed.items():
        require(isinstance(entry, dict), f"region: {name} is a mapping")
        values, counts = entry.get("values"), entry.get("counts")
        require(
            isinstance(values, list) and isinstance(counts, list) and len(values) == len(counts),
            f"region: {name} has one count per value",
        )
        for value in values:
            check_typed(value, f"region: {name}")
        keys = [value_key(value) for value in values]
        require(len(set(keys)) == len(keys), f"region: {name}: a value is one node")
        expected = counted["fields"][name]
        require(
            dict(zip(keys, (_count(count, name) for count in counts)))
            == {key: count for key, (_, count) in expected["counts"].items()},
            f"region: the counts of {name} are not those counted",
        )
        require(entry.get("absent") == expected["absent"], f"region: {name}: absent miscounted")
        require(entry.get("origin") == expected["origin"], f"region: {name}: wrong origin")

    slots = section["slots"]
    chosen = section.get("permutations")
    require(isinstance(chosen, list) and len(chosen) == slots, "one permutation per slot")
    ordinals = []
    for slot, record in enumerate(chosen):
        require(
            isinstance(record, dict)
            and set(record) == {"permutation", "groups"}
            and type(record["permutation"]) is int
            and 0 <= record["permutation"] < total,
            f"slot {slot} names no permutation of the region",
        )
        ordinals.append(record["permutation"])
    require(len(set(ordinals)) == len(ordinals), "a permutation is one slot")
    requests = region_requests(axes, groups, ordinals) if ordinals else {}
    for slot, record in enumerate(chosen):
        entries, fork = requests[record["permutation"]]
        require(record["groups"] == entries, f"slot {slot} names entries its permutation lacks")
        expected = {name: value for name, (value, _) in constants.items()}
        origins = {name: origin for name, (_, origin) in constants.items()}
        expected.update(fork)
        origins.update(dict.fromkeys(fork, "stored"))
        for name, value in expected.items():
            require(name in decoded, f"slot {slot}: {name} is not requested")
            _, requested, origin = decoded[name]
            column = section["columns"][name]
            require(
                requested[slot] >= 0
                and value_key(column["values"][requested[slot]]) == value_key(value)
                and ORIGINS[origin[slot]] == origins[name],
                f"slot {slot}: {name} is not the value its permutation requests",
            )


QUERY_KINDS = ("moves", "slice", "why")
MODES = ("fixed", "released")
MOVE_KEYS = ("base", "result", "request", "mode", "scope", "closure", "changes", "patch", "id")


def _same_typed(first: object, second: object) -> bool:
    """Equality of typed encodings. ``true`` is not ``1``, as JSON text tells them apart."""
    return value_key(first) == value_key(second)


def _forbidden(node: object, where: str) -> None:
    """Refuse graph vocabulary anywhere in a query, such as edges, nodes, outcomes or guards."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            require(key not in FORBIDDEN, f"{where}: {key!r} is not part of the space")
            _forbidden(value, where)
    elif isinstance(node, list):
        for item in node:
            _forbidden(item, where)


def _move(move: Mapping, record: Mapping, where: str) -> None:
    """Check one move, an accepted answer from the query's base in the query's scope."""
    require(isinstance(move, Mapping), f"{where}: a move is a mapping")
    for key in MOVE_KEYS:
        require(key in move, f"{where}: a move has its {key}")
    require(move["mode"] in MODES, f"{where}: a move is fixed or released")
    require(move["base"] == record["base"]["witness"], f"{where}: a move starts at the base")
    require(
        isinstance(move["result"], str) and move["result"], f"{where}: a move ends at a witness"
    )
    require(move["scope"] == record["scope"], f"{where}: a move has its query's scope")
    require(move.get("query") == record["id"], f"{where}: a move names the query that made it")
    require(isinstance(move["patch"], list), f"{where}: a move exports its patch")
    for operation in move["patch"]:
        require(
            isinstance(operation, Mapping)
            and operation.get("op") in ("set", "remove")
            and isinstance(operation.get("key"), str)
            and (("value" in operation) == (operation["op"] == "set")),
            f"{where}: a patch holds set and remove operations",
        )
    keys = [operation["key"] for operation in move["patch"]]
    require(len(set(keys)) == len(keys), f"{where}: a patch names each key once")
    if move["mode"] == "released":
        require(move["closure"], f"{where}: a released move names its closure")
    expected = identity("move", {key: move[key] for key in ("base", "result", "request", "mode")})
    require(move["id"] == expected, f"{where}: a move's identifier is not its content")
    require(isinstance(move.get("delta", {}), Mapping), f"{where}: a move's delta is a mapping")


def _request_record(record: Mapping, query: Mapping, where: str) -> None:
    require(isinstance(record, Mapping), f"{where}: a request record is a mapping")
    require(isinstance(record.get("request"), dict) and record["request"], f"{where}: no request")
    require(record.get("state") in REQUEST_STATES, f"{where}: unknown state")
    state = record["state"]
    if state in ("accepted", "normalized"):
        require(isinstance(record.get("result"), str), f"{where}: an accepted request has a result")
    elif state in ("refused", "unprobed"):
        require(record.get("result") is None, f"{where}: a {state} request derives no witness")
    if state in ("refused", "indeterminate", "unprobed"):
        require(record.get("reasons"), f"{where}: a {state} request says why")
    if state == "indeterminate":
        require(record.get("cause"), f"{where}: an indeterminate request names its cause")
    released = record.get("released")
    if released is not None:
        require(isinstance(released, Mapping), f"{where}: a released answer is a mapping")
        require(state == "refused", f"{where}: only a refused request is released")
        require(released.get("state") in REQUEST_STATES, f"{where}: unknown released state")
        if released["state"] == "accepted":
            require(released.get("closure"), f"{where}: a released answer names its closure")
            require(isinstance(released.get("result"), str), f"{where}: released result")
        else:
            require(released.get("result") is None, f"{where}: an unaccepted release derives none")
    move = record.get("move")
    if move is None:
        accepted = state == "accepted" or (released is not None and released["state"] == "accepted")
        require(not accepted, f"{where}: an accepted request has its move")
        return
    _move(move, query, where)
    # A move is an accepted answer. Nothing refused, normalized or undecided is one.
    if move["mode"] == "fixed":
        require(state == "accepted", f"{where}: a fixed move of a request not accepted")
        require(move["result"] == record["result"], f"{where}: the move ends at another witness")
    else:
        require(
            released is not None and released["state"] == "accepted",
            f"{where}: a released move without an accepted released answer",
        )
        require(move["result"] == released["result"], f"{where}: the move ends elsewhere")
        require(_same_typed(move["closure"], released["closure"]), f"{where}: another closure")
    require(
        _same_typed(move["request"], record["request"]),
        f"{where}: the move answers another request",
    )


def _counts(states: Iterable[str]) -> dict:
    found = dict.fromkeys(REQUEST_STATES, 0)
    for state in states:
        found[state] += 1
    return found


def _slice(record: Mapping) -> None:
    axes = record.get("axes")
    require(isinstance(axes, list) and 1 <= len(axes) <= 3, "a slice has one to three axes")
    fields, columns = [], []
    for axis in axes:
        require(isinstance(axis, Mapping) and axis.get("values"), "an axis has values")
        require(axis.get("domain") in ("full", "partial", "open"), "an axis names its domain")
        keys = [value_key(value) for value in axis["values"]]
        require(len(set(keys)) == len(keys), "an axis names each value once")
        fields.append(axis.get("field"))
        columns.append(keys)
    require(len(set(fields)) == len(fields), "a slice names each axis once")
    pins = record.get("pins")
    require(isinstance(pins, Mapping), "a slice lists its pins")
    require(not set(pins) & set(fields), "a field is an axis or a pin, not both")
    size = 1
    for keys in columns:
        size *= len(keys)
    cells = record.get("cells")
    require(isinstance(cells, list) and len(cells) == size, "one cell per combination")
    seen = set()
    for place, cell in enumerate(cells):
        where = f"cell {place}"
        require(isinstance(cell, Mapping), f"{where}: a cell is a mapping")
        values = cell.get("values")
        require(
            isinstance(values, list) and len(values) == len(axes), f"{where}: one value per axis"
        )
        combination = tuple(value_key(value) for value in values)
        require(
            all(key in keys for key, keys in zip(combination, columns)),
            f"{where}: a value its axis does not hold",
        )
        require(combination not in seen, f"{where}: a combination asked twice")
        seen.add(combination)
        request = {**pins, **dict(zip(fields, values))}
        _request_record(dict(cell, request=request), record, where)
    counts = _counts(cell["state"] for cell in cells)
    require(record.get("counts") == counts, "the slice counts are not its cells'")
    require(record.get("tested") == len(cells), "a slice tests every cell")
    require(record.get("indeterminate") == counts["indeterminate"], "undecided cells")
    closed = (
        all(axis["domain"] == "full" for axis in axes)
        and not counts["indeterminate"]
        and not counts["unprobed"]
    )
    require(
        record.get("closed") is closed,
        "a slice is closed only over whole domains with every cell decided",
    )


def _star(record: Mapping) -> None:
    requests = record.get("requests")
    require(isinstance(requests, list), "a star lists its requests")
    moves = record.get("moves")
    require(isinstance(moves, list), "a star lists its moves")
    found, seen = [], set()
    for place, entry in enumerate(requests):
        _request_record(entry, record, f"request {place}")
        require(entry["state"] != "unprobed", f"request {place}: an asked request was asked")
        asked = value_key(entry["request"])
        require(asked not in seen, f"request {place}: a request asked twice")
        seen.add(asked)
        if entry.get("move"):
            found.append(entry["move"])
    require(moves == found, "the moves are exactly the accepted answers of the requests")
    require(record.get("counts") == _counts(entry["state"] for entry in requests), "star counts")
    require(
        record.get("released") == sum(1 for move in moves if move["mode"] == "released"),
        "the released count is the released moves",
    )
    coverage = record.get("coverage")
    require(isinstance(coverage, Mapping), "a star reports its coverage")
    for field, entry in coverage.items():
        total = sum(entry[state] for state in REQUEST_STATES)
        if entry.get("domain") is not None:
            require(total == entry["domain"], f"{field}: the states do not sum to the domain")
    for entry in requests:
        if len(entry["request"]) == 1:
            require(set(entry["request"]) <= set(coverage), "a swept field has its coverage")


def validate_query(record: Mapping) -> None:
    """Check that the moves of one query record are accepted answers and its counts add up.

    A move goes from the base witness to the witness its request derived, in mode
    ``fixed`` or ``released``, in the scope of its query, and its identifier is its
    content; a refused request is a request record and never a move. Requests are
    compared typed, so ``true`` is not ``1``. Per field of a star with a known domain, the
    five request states sum to its size. A slice holds every combination of its axes
    exactly once, its counts are its cells', and it is closed only over whole domains
    with every cell decided. A malformed record raises ``SpaceError``, never another
    error.
    """
    try:
        _query(record)
    except SpaceError:
        raise
    except (KeyError, TypeError, AttributeError, IndexError, ValueError) as error:
        raise SpaceError(f"a malformed query record: {type(error).__name__}: {error}") from error


def _query(record: Mapping) -> None:
    require(isinstance(record, dict), "a query is a mapping")
    _forbidden(record, "a query")
    require(record.get("schema") == SCHEMA, "a query names its schema")
    require(record.get("kind") in QUERY_KINDS, f"unknown query kind {record.get('kind')!r}")
    require(record.get("profile") in PROFILES, "a query names its profile")
    require(record.get("scope") == "isolated", "a query is answered in isolated scope")
    require(isinstance(record.get("context"), str) and record["context"], "a query has a context")
    base = record.get("base")
    require(isinstance(base, dict) and base.get("witness"), "a query starts from a witness")
    require(isinstance(record.get("id"), str) and record["id"], "a query has an identifier")
    kind = record["kind"]
    if kind == "moves":
        query = {"policy": record["policy"], "field": record["field"]}
    elif kind == "slice":
        query = {"axes": record["axes"], "pins": record["pins"]}
    else:
        query = {"request": record["request"]}
    expected = identity("query", {"context": record["context"], "base": base, **query})
    require(record["id"] == expected, "a query's identifier is not what it asked")
    if kind == "moves":
        _star(record)
    elif kind == "slice":
        _slice(record)
    else:
        _request_record(record, record, "why")


def _results(document: Mapping) -> None:
    """Every move of a query whose base slot the document holds ends at the witness its
    delta reconstructs from that slot's bindings."""
    sections = {section["context"]["id"]: section for section in document["witnesses"]}
    for record in document["queries"]:
        section = sections.get(record["context"])
        if section is None:
            continue
        slot = record["base"].get("slot")
        require(
            type(slot) is int
            and 0 <= slot < section["slots"]
            and section["ids"][slot] == record["base"]["witness"],
            "a query's base is not the witness of its slot",
        )
        moves = list(record.get("moves") or [])
        moves += [cell["move"] for cell in record.get("cells") or [] if cell.get("move")]
        if record.get("move"):
            moves.append(record["move"])
        if not moves:
            continue
        held = slot_bindings(section, slot)
        for move in moves:
            require("delta" in move, "a move carries the bindings of its result")
            found = dict(held)
            found.update(delta_triples(move["delta"]))
            require(
                bindings_digest(section["context"]["id"], found) == move["result"],
                "a move's delta does not reconstruct its result witness",
            )


def validate(document: Mapping) -> None:
    """Raise SpaceError unless the document keeps the invariants of the schema."""
    require(isinstance(document, dict) and document.get("schema") == SCHEMA, f"not a {SCHEMA}")
    require(set(document) == {"schema", *SECTIONS}, f"expected the sections {SECTIONS}")
    _scan(document, "space")
    catalog = document["catalog"]
    require(isinstance(catalog, dict) and catalog.get("id"), "the catalog has an identifier")
    fields = {}
    lanes = {lane["id"] for lane in catalog["lanes"]}
    for field in catalog["fields"]:
        namespace, _, name = field["id"].partition("/")
        require(namespace in NAMESPACES and name, f"invalid field {field['id']!r}")
        require(field["id"] not in fields, f"duplicate field {field['id']}")
        require(field["lane"] in lanes, f"{field['id']} has no lane")
        fields[field["id"]] = field
    require(isinstance(document["witnesses"], list), "witnesses is a list of sections")
    for section in document["witnesses"]:
        local = dict(fields)
        for field in section.get("fields", []):
            namespace = field["id"].partition("/")[0]
            require(namespace in ("carried", "unclassified"), "a file adds only carried fields")
            require(field["id"] not in local and field["lane"] in lanes, "invalid file field")
            local[field["id"]] = field
        validate_section(section, local)
    for name in ("queries", "evidence"):
        require(isinstance(document[name], list), f"{name} is a list")
    for record in document["queries"]:
        validate_query(record)
    try:
        _results(document)
    except SpaceError:
        raise
    except (KeyError, TypeError, AttributeError, IndexError, ValueError) as error:
        raise SpaceError(f"a malformed query record: {type(error).__name__}: {error}") from error
