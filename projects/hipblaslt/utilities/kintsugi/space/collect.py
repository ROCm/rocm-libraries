# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Attach saved queries, files, derivation reads and Origami forecasts to activated documents.

A query (``moves``, ``slice`` or ``why`` of the oracle) joins the document whose witness
section holds its base witness; one that matches none is an error, never dropped. Each
saved file is validated by its own checks, then goes to the document whose witnesses
hold its logic file, or for a receipt to the document whose aliases name its edit. A file
that matches none is attached to the first document as unbound facts, so nothing is
dropped and nothing becomes a witness. Evidence changes only the ``evidence`` section of
a document; a query is added to ``queries`` and changes no existing query.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from tensilelite.Kintsugi.schema import STRUCTURE_SCHEMA
from tensilelite.Kintsugi.space import evidence as records
from tensilelite.Kintsugi.space.schema import SpaceError

from ..schema import SchemaError, decode, require
from . import imports, origami

SCHEMAS = {
    "report": "kintsugi.report/1",
    "structure": STRUCTURE_SCHEMA,
    "receipt": "kintsugi.receipt/1",
    "query": "kintsugi.space/1",
}


@dataclass
class Requests:
    """What ``attach_all`` attaches; the paths are read there.

    ``reads`` adds derivation reads. ``score`` forecasts on the first document with the
    scorer found from directory ``origami``. It forecasts the ``compare`` pairs
    ``(base, trial, row)``, or else kernel ``slot`` against others. Each scoring decision
    is appended to ``decisions``.
    """

    reports: Sequence[Path] = ()
    structures: Sequence[Path] = ()
    receipts: Sequence[Path] = ()
    queries: Sequence[Path] = ()
    reads: bool = False
    score: bool = False
    origami: str | None = None
    compare: Sequence[tuple] = ()
    slot: int = 0
    decisions: list = field(default_factory=list)


def _load(path: Path, kind: str) -> list[tuple[dict, str]]:
    """Every object of one saved file, each with its source digest.

    A report file may hold one report or an array of them, as the report reader accepts;
    a query file one query record or an array of them. A single object gets the digest
    of the file's bytes; an array item the digest of its own canonical encoding.
    """
    data = Path(path).read_bytes()
    loaded = decode(data)
    many = kind in ("report", "query") and isinstance(loaded, list)
    found = loaded if many else [loaded]
    require(found, f"{path}: expected at least one {kind}")
    source = records.digest(data)
    result = []
    for item in found:
        require(isinstance(item, dict), f"{path}: expected a JSON object")
        schema = item.get("schema")
        if kind == "structure" and schema is None and "solutions" in item:
            schema = SCHEMAS["structure"]  # a plan saved before it carried its schema
        require(schema == SCHEMAS[kind], f"{path}: expected {SCHEMAS[kind]}, not {schema!r}")
        if kind == "query":
            require(item.get("kind") in records.QUERY_KINDS, f"{path}: expected a query record")
        result.append((item, source if not many else records.digest(_bytes(item))))
    return result


def _bytes(item) -> bytes:
    from ..schema import encode

    return encode(item)


def _home(documents: list, logic_sha256: str | None) -> int:
    for place, document in enumerate(documents):
        for section in document["witnesses"]:
            if section["source"].get("logic_sha256") == logic_sha256:
                return place
    return 0


def attach_queries(documents: list, queries: Sequence[Mapping]) -> list:
    """The documents with each query added to the one whose witnesses it was asked of.

    A query already present is kept once. A query of no loaded witness is an error.
    """
    result = list(documents)
    for query in queries:
        home = None
        for place, document in enumerate(result):
            if records.query_section(document, query) is not None:
                home = place
                break
        base = (query.get("base") or {}).get("witness")
        require(home is not None, f"no loaded logic file holds the base witness {base} of a query")
        document = result[home]
        if any(known.get("id") == query.get("id") for known in document["queries"]):
            continue
        added = dict(document, queries=[*document["queries"], dict(query)])
        try:
            records.check_queries(added)
        except SpaceError as error:
            raise SchemaError(f"query {query.get('id')}: {error}") from error
        result[home] = added
    return result


def parse_compare(text: str) -> tuple:
    """Parse ``BASE:TRIAL`` or ``BASE:TRIAL:ROW``, two slots of the first file and an exact row."""
    parts = text.split(":")
    require(len(parts) in (2, 3) and all(part.isdigit() for part in parts), "BASE:TRIAL[:ROW]")
    numbers = [int(part) for part in parts]
    require(numbers[0] != numbers[1], f"--compare {text}: compare two different kernels")
    return (numbers[0], numbers[1], numbers[2] if len(numbers) == 3 else None)


def comparisons(document: Mapping, compare: Sequence[tuple]) -> list:
    """The pairs ``--compare`` names. Without a row, the base kernel's first exact row."""
    section = document["witnesses"][0]
    name = section["source"]["logic_file"]
    pairs = []
    for base, trial, row in compare:
        for slot in (base, trial):
            require(0 <= slot < section["slots"], f"--compare: {name} has no slot {slot}")
        if row is None:
            row = origami.first_row(document, base)
            require(row is not None, f"--compare {base}:{trial}: no exact row selects slot {base}")
        else:
            try:
                count = len(records.slot_row_keys(section)[0])
            except SpaceError as error:
                raise SchemaError(f"--compare: {name}: {error}") from error
            require(row < count, f"--compare: {name} has no exact row {row}")
        pairs.append(origami.Pair(base, trial, row))
    return pairs


def _score(document: dict, wanted: Requests) -> tuple[list, dict]:
    """Model-reads and forecast records for ``document``, and the scoring decision.

    The reads come from the native scorer when its control passes, else from the mirror;
    a failed control is noted in the decision.
    """
    try:
        native = origami.locate(wanted.origami)
    except ValueError as error:
        raise SchemaError(f"--origami: {error}") from error
    section = document["witnesses"][0]
    if wanted.compare:
        pairs = comparisons(document, wanted.compare)
    else:
        pairs = origami.pairs_for(document, wanted.slot, limit=16)
    table = origami.Effective(document)
    _, keys = records.slot_row_keys(section)
    row = origami.first_row(document, wanted.slot)
    shape = origami._shape(table, row, keys) if row is not None else None
    made = []
    reads = None
    note = None
    if shape is not None and wanted.slot < section["slots"]:
        values = table.values(wanted.slot)
        arch, units = section["context"]["arch"], section["context"].get("cu_count")
        how = "native"
        try:
            reads = origami.model_reads(values, shape, arch, native=native, cu_count=units)
        except ValueError as error:  # the scorer's control failed, so its answers say nothing
            note = str(error)
            reads = None
        if native is None or reads is None:
            how = "mirror"
            reads = origami.model_reads(values, shape, arch, cu_count=units)
        made.append(origami.reads_record(document, reads, producer=how))
    forecasts, decision = origami.score(document, pairs, native=native, reads=reads)
    if note:
        decision["model_reads"] = f"mirror: {note}"
    return made + forecasts, decision


def attach_all(documents: list, logic: Sequence[Path], wanted: Requests) -> list:
    """The documents with every requested query and kind of evidence attached."""
    loaded = {
        kind: [item for path in paths for item in _load(path, kind)]
        for kind, paths in (
            ("query", wanted.queries),
            ("report", wanted.reports),
            ("structure", wanted.structures),
            ("receipt", wanted.receipts),
        )
    }
    result = attach_queries(documents, [query for query, _ in loaded["query"]])
    found: list[list] = [[] for _ in result]
    for report, source in loaded["report"]:
        home = _home(result, report["source"]["logic_sha256"])
        result[home] = records.attach(
            result[home], imports.import_report(result[home], report, source=source)
        )
    for plan, source in loaded["structure"]:
        home = _home(result, plan["source"]["logic_sha256"])
        result[home] = records.attach(
            result[home], imports.import_structure(result[home], plan, source=source)
        )
    reports = [report for report, _ in loaded["report"]]
    for receipt, source in loaded["receipt"]:
        imports.check_receipt(receipt)
        home = 0
        for place, document in enumerate(result):
            if imports.resolve(document, imports.ROW_SCHEME, receipt.get("edit_id")) is not None:
                home = place
        result[home] = records.attach(
            result[home],
            imports.import_receipt(result[home], receipt, source=source, reports=reports),
        )
    if wanted.reads:
        from tensilelite.Kintsugi.space.copies import consumed_records

        for place, path in enumerate(logic):
            found[place] += consumed_records(result[place], path)
    if wanted.score and result:
        made, decision = _score(result[0], wanted)
        found[0] += made
        wanted.decisions.append(decision)
    return [records.attach(document, extra) for document, extra in zip(result, found)]


def counts(documents: Sequence[Mapping]) -> list[dict]:
    """The evidence summary of each document."""
    return [records.summary(document) for document in documents]


__all__ = ["Requests", "attach_all", "attach_queries", "comparisons", "counts", "parse_compare"]
