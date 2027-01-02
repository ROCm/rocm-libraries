# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Saved Kintsugi reports, structure plans and runtime receipts as space evidence.

Every input is validated by the checks that already guard it (``validate_report`` and
the measurement replay, ``structure.validate``, the receipt envelope and its benchmark
replay) before a single record is made. Then every fact becomes one evidence record,
kept whole.

- A legal runtime edit of a report is a launch move of its stored kernel on its exact
  row, and a refused one is a refusal of its request. Every prediction is a forecast and
  every measurement a measurement on the comparison of the row's resolved launch with
  the edited one. Fixture timings stay labelled previews.
- A structural candidate accepted with every other input held is a fixed move. One
  refused that way and accepted once the planner released companions is both a refusal
  of the fixed request and a released move with its closure. A refused one is a refusal
  with the planner's reasons. Its forecasts are kept per exact row.
- A receipt's measurement joins the comparison its legacy edit identifier names, after
  its record replays against that edit.

A report fact binds a witness only if the complete row identity agrees. That identity is
the logic file and its companions, the architecture, the slot, the exact row and its
problem size, and a row index that is not indeterminate. Legacy identifiers stay as
``alias`` records. ``resolve`` goes from a legacy identifier to the subject it names, and
``legacy_id`` goes from a subject back to the identifier its scheme computes. A fact that
matches no stored witness is kept as an ``unbound`` record and is never turned into a
witness.
"""

from __future__ import annotations

import hashlib
import json
import shlex
from collections.abc import Iterable, Mapping

from tensilelite.Kintsugi.schema import ROW_SCHEME, SOLUTION_SCHEME
from tensilelite.Kintsugi.space import evidence as records
from tensilelite.Kintsugi.space.schema import (
    require,
    row_index,
    row_key,
    slot_states,
    typed,
    untyped,
)

from .. import bench_runner, cache_export
from .. import structure as plans
from ..graph import PROGRAM, PYTHONPATH
from ..graph_structure import rebuild_command, value_text
from ..queue import candidate_plan, validate_report
from ..receipts import Receipt, ReceiptError
from ..schema import SchemaError, edit_id, encode, is_hex, sha256
from ..structure import candidate_id
from . import origami

SCHEMES = (ROW_SCHEME, SOLUTION_SCHEME)
REPORT = "kintsugi-report"
STRUCTURE = "kintsugi-structure"
RECEIPT = "kintsugi-receipt"
RECEIPT_SCHEMA = "kintsugi.receipt/1"
# Namespaces a structural parameter is looked up in, in this order.
STRUCTURAL_NAMESPACES = ("solution", "mi", "derived")
# The components of a row key, in the order the row index stores them.
KEY_DIMENSIONS = ("m", "n", "batch", "k")
PREVIEW = "Fixture timings: a preview, never a measurement."


def _digest(fact) -> str:
    text = json.dumps(fact, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _unbound(fact: Mapping, reason: str, *, producer: str, source: str | None, origin) -> dict:
    payload = {"reason": reason, "fact": dict(fact), "origin": dict(origin)}
    return records.record(
        {"kind": "unbound"},
        "unbound",
        payload,
        producer={"name": producer},
        source_digest=source,
    )


class _Index:
    """Where each logic file's witnesses are, and what one slot and row bind."""

    def __init__(self, document: Mapping):
        self.document = document
        self.fields = {field["id"]: field for field in document["catalog"]["fields"]}
        self.sections: dict = {}
        self._rows: dict = {}
        for place, section in enumerate(document["witnesses"]):
            digest = section.get("source", {}).get("logic_sha256")
            self.sections.setdefault(digest, []).append(place)

    def section(self, logic_sha256: str, arch: str | None = None) -> int | None:
        for place in self.sections.get(logic_sha256, []):
            context = self.document["witnesses"][place]["context"]
            if arch is None or context.get("arch") == arch:
                return place
        return None

    def rows(self, section: int):
        if section not in self._rows:
            part = self.document["witnesses"][section]
            try:
                index = row_index(part)
            except ValueError:
                index = None
            self._rows[section] = index
        return self._rows[section]

    def find(self, logic_sha256, arch, slot, row=None, *, problem=None, units=None):
        """Return ``(section, witness, key, why)``, the stored witness or why there is none.

        The identity of the fact must agree. That is the logic file with no companion the
        fact cannot name, the architecture, and an accepted slot. The CU count is compared only
        when both ``units`` and the witnesses know it. Only with a ``row`` must the row be
        an exact row of a decided row index that selects the slot, with the ``problem``
        size when one is given; without one (a kernel-wide fact) no row is checked.
        """
        section = self.section(logic_sha256, arch)
        if section is None:
            return None, None, None, "no witness section holds this logic file"
        part = self.document["witnesses"][section]
        if part["source"].get("companions"):
            return section, None, None, "the witnesses read companion files the fact does not name"
        known = part["context"].get("cu_count")
        if units is not None and known is not None and units != known:
            return section, None, None, f"the fact models {units} CUs, the witnesses {known}"
        if type(slot) is not int or not 0 <= slot < part["slots"]:
            return section, None, None, f"the logic file has no slot {slot}"
        state = slot_states(part)[slot]
        if state != "accepted":
            return section, None, None, f"slot {slot} is {state}: a declaration, not a witness"
        key = None
        if row is not None:
            index = self.rows(section)
            if index is None or index["state"] != "accepted":
                return section, None, None, "the row index of the logic file is indeterminate"
            if type(row) is not int or not 0 <= row < len(index["slot"]):
                return section, None, None, f"the logic file has no exact row {row}"
            if index["slot"][row] != slot:
                return section, None, None, f"exact row {row} does not select slot {slot}"
            key = row_key(index, row)
            if problem is not None:
                size = dict(zip(KEY_DIMENSIONS, key))
                if any(size.get(name) != problem.get(name) for name in KEY_DIMENSIONS):
                    shown = "x".join(str(problem.get(name)) for name in KEY_DIMENSIONS)
                    return section, None, None, f"exact row {row} is not the problem {shown}"
        return section, part["ids"][slot], key, None

    def field(self, section: int, name: str, namespaces: Iterable[str]) -> str | None:
        """The first catalog field ``namespace/name`` the section binds, or None.

        A ``launch`` field need not be a column of the section; any other must be.
        """
        columns = self.document["witnesses"][section]["columns"]
        for namespace in namespaces:
            identifier = f"{namespace}/{name}"
            if identifier in self.fields and (namespace == "launch" or identifier in columns):
                return identifier
        return None


# Recipes ------------------------------------------------------------------------------


def _shell(arguments: list[str]) -> str:
    path = ":".join(PYTHONPATH)
    return f'PYTHONPATH="{path}${{PYTHONPATH:+:$PYTHONPATH}}" ' + shlex.join(
        [*PROGRAM, *map(str, arguments)]
    )


def _command(title: str, arguments: list, *, gpu: bool) -> dict:
    arguments = [str(argument) for argument in arguments]
    return {
        "title": title,
        "argv": [*PROGRAM, *arguments],
        "shell": _shell(arguments),
        "requires_gpu": gpu,
    }


def launch_recipe(logic_file: str, row: int, name: str, value, realization: list) -> dict | None:
    """How to test a launch override, as a run that queues exactly this row's change.

    Only a move a runtime override can realize has one. Without ``launch_override`` the
    measurement queue would refuse the command.
    """
    if "launch_override" not in realization:
        return None
    arguments = ["run", "--logic", logic_file, "--target", f"{name}={value}"]
    arguments += ["--edit", f"{row}:{name}"]
    preview = _command(
        f"Preview {name}={value} on exact row {row} without a GPU",
        [*arguments, "--dry-run"],
        gpu=False,
    )
    measure = _command(f"Measure {name}={value} on exact row {row}", arguments, gpu=True)
    return {
        "arguments": [f"--target {name}={value}", f"--edit {row}:{name}"],
        "operations": [{"op": "launch", "key": name, "value": value, "row": row}],
        "commands": [preview, measure],
        "realization": list(realization),
    }


def patch_recipe(
    logic_file: str,
    arch: str,
    slot: int,
    values: Mapping,
    realization: list,
    *,
    removed: Iterable[str] = (),
) -> dict | None:
    """How to apply a compile-time move, as the patch, the checked apply and the build.

    ``operations`` are the stored-entry changes the move makes; ``arguments`` are the
    ``patch`` command's own arguments. The patch command writes a unified diff, the next
    command applies it to the logic file after checking that it applies, and only then
    is the library rebuilt, so following the commands never rebuilds the unpatched source.
    """
    if not realization:
        return None
    operations = [{"op": "set", "key": name, "value": value} for name, value in values.items()]
    operations += [{"op": "remove", "key": name} for name in removed]
    lines = [f"--solution {slot}"]
    arguments = ["patch", "--logic", logic_file, "--solution", slot]
    for name, value in sorted(values.items()):
        lines.append(f"--set {name}={value_text(value)}")
        arguments += ["--set", f"{name}={value_text(value)}"]
    stem = logic_file.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    diff = f"{stem}.patch"
    commands = [
        _command(
            "Write the checked patch as a unified diff", [*arguments, "--diff", diff], gpu=False
        )
    ]
    commands.append(
        {
            "title": "Apply the patch to the logic file, from the repository root",
            "argv": ["git", "apply", diff],
            "shell": f"git apply --check {shlex.quote(diff)} && git apply {shlex.quote(diff)}",
            "requires_gpu": False,
        }
    )
    rebuild = rebuild_command(logic_file, arch)
    if rebuild is not None:
        commands.append(
            {
                "title": "Rebuild the device library of the patched logic file",
                "argv": rebuild["argv"],
                "shell": rebuild["shell"],
                "requires_gpu": False,
            }
        )
    return {
        "arguments": lines,
        "operations": operations,
        "commands": commands,
        "realization": list(realization),
    }


# Legacy identifiers --------------------------------------------------------------------


def legacy_id(document: Mapping, subject: Mapping, scheme: str, **known) -> str:
    """The legacy identifier a scheme computes for a move or request of one stored kernel.

    ``logic-row-v1`` also needs the exact row and the stored value (``row``, ``before``);
    ``logic-solution-v1`` needs the stored value. Both read the logic file's digest from
    the section the subject names, and the parameter and value from its one pin.
    """
    require(subject["kind"] in ("move", "request"), "only a move or a request has one")
    require(len(subject["pins"]) == 1, "a legacy identifier names one parameter")
    ((field, value),) = subject["pins"].items()
    name = field.partition("/")[2]
    after = untyped(value)
    digest = document["witnesses"][subject["section"]]["source"]["logic_sha256"]
    if scheme == ROW_SCHEME:
        change = {
            "exact_index": known["row"],
            "solution_index": subject["slot"],
            "param": name,
            "from": known["before"],
            "to": after,
        }
        return edit_id(change, {"edit_id_scheme": ROW_SCHEME, "logic_sha256": digest})
    require(scheme == SOLUTION_SCHEME, f"unknown legacy identifier scheme {scheme!r}")
    return candidate_id(digest, subject["slot"], name, known["before"], after)


def resolve(document: Mapping, scheme: str, legacy: str) -> dict | None:
    """The subject a legacy identifier names in this document, or None."""
    return records.joins(document)["aliases"].get((scheme, legacy))


def aliases(document: Mapping) -> dict:
    """Every legacy identifier of the document, with its subject and what computed it."""
    found = {}
    for item in document["evidence"]:
        if item["kind"] == "alias":
            payload = item["payload"]
            key = (payload["scheme"], payload["id"])
            known = found.get(key)
            require(known is None or known[0] == item["subject"], f"alias {key} names two subjects")
            found[key] = (item["subject"], payload)
    return found


def _alias(subject, scheme, legacy, *, producer, source, scope, **known) -> dict:
    payload = {"scheme": scheme, "id": legacy, **known}
    return records.record(
        subject, "alias", payload, producer={"name": producer}, source_digest=source, scope=scope
    )


# Reports ------------------------------------------------------------------------------


def check_report(report: Mapping) -> None:
    """Check a saved report before anything reads it.

    Covers its checksum, its queue, the canonical identity of every edit, and a replay of
    every measurement.
    """
    validate_report(report)
    if report["exported"]:
        cache_export.verified_rows(report)
    elif report["measurements"]:
        cache_export.checked_measurements(report)


def _change(candidate: Mapping) -> dict:
    """A report candidate in a form the space stores, with the edit kept whole as ``change``."""
    fact = {key: value for key, value in candidate.items() if key != "edit"}
    fact["change"] = candidate["edit"]
    return fact


def _candidate(fact: Mapping) -> dict:
    """The inverse of ``_change``."""
    restored = {key: value for key, value in fact.items() if key not in ("change", "order")}
    restored["edit"] = fact["change"]
    return restored


def _legacy_forecast(prediction: Mapping, order: int, candidate: str, changed: list) -> dict:
    """One saved prediction as a forecast payload, with the row it came from kept whole.

    Its status and reason are read by the same rule as a forecast scored here.
    """
    backend = prediction.get("backend") or "unknown"
    detail = prediction.get("detail")
    base, trial = prediction.get("base_us"), prediction.get("edit_us")
    status, reason = origami.normalize(prediction.get("status"), detail)
    if status == "ok":
        if records.finite(base) and records.finite(trial) and base > 0 < trial:
            payload = records.forecast(
                "ok", model=backend, base_us=base, trial_us=trial, detail=detail
            )
        else:
            payload = records.forecast(
                "error", model=backend, detail="the saved times are not usable"
            )
    elif status == "unsupported":
        payload = records.forecast(status, model=backend, reason=reason, detail=detail)
    else:
        payload = records.forecast(status, model=backend, detail=detail)
    payload["changed"] = sorted(changed)
    payload["legacy"] = dict(prediction)
    payload["order"] = order
    payload["candidate"] = candidate
    return payload


def _device(arch: str, device) -> str | None:
    """The device that ran a measurement, as its architecture and its identity on the host."""
    if isinstance(device, dict) and isinstance(device.get("id"), str) and device["id"]:
        return f"{arch}:{device['id']}"
    return None


def _measured_scope(report: Mapping, measurement: Mapping, arch: str) -> tuple:
    """``(device, build, preview)`` of one saved measurement."""
    if measurement.get("verifier") != "bench":
        return None, None, True  # a fixture preview ran on no device and no build
    environment = report.get("environment") or {}
    gcn = environment.get("gcn_arch_name") or arch
    return _device(gcn, measurement.get("device")), environment.get("hipblaslt_build"), False


def _measured(measurement: Mapping, *, preview: bool) -> dict:
    """A measurement payload with the saved record whole and its medians as numbers."""
    payload = {"measurement": dict(measurement), "base_us": None, "trial_us": None}
    payload["delta_pct"] = None
    base = measurement.get("baseline_median_us")
    trial = measurement.get("edited_median_us")
    if records.finite(base) and records.finite(trial) and base > 0 and trial > 0:
        payload.update(
            base_us=typed(float(base)),
            trial_us=typed(float(trial)),
            delta_pct=typed(100 * (float(trial) - float(base)) / float(base)),
        )
    payload["decision"] = measurement.get("decision")
    payload["verifier"] = measurement.get("verifier")
    payload["preview"] = preview
    if preview:
        payload["detail"] = PREVIEW
    return payload


def _runtime(pair, measurement, *, producer, source, scope) -> list[dict]:
    """What a benchmark run observed about each launch, timed or not.

    A skipped edit was refused at run time before it was timed; an error decided
    nothing about acceptance; a timed edit ran both launches. A fixture preview is no
    run and makes no runtime record.
    """
    if measurement.get("verifier") != "bench":
        return []
    decision, detail = measurement.get("decision"), measurement.get("detail")
    made = []
    for part, median in (("base", "baseline_median_us"), ("trial", "edited_median_us")):
        value = measurement.get(median)
        timed = records.finite(value) and value > 0
        if decision == "skipped":
            accepted = True if part == "base" and timed else (False if part == "trial" else None)
        elif decision == "error":
            accepted = None
        else:
            accepted = True
        if accepted is None and not timed and decision != "error":
            continue
        payload = {
            "accepted": accepted,
            "median_us": typed(float(value)) if timed else None,
            "decision": decision,
            "detail": detail if accepted is not True else None,
            "verifier": measurement.get("verifier"),
            "measured_with": measurement.get("edit_id"),
        }
        made.append(
            records.record(
                pair[part],
                "runtime",
                payload,
                producer={"name": producer},
                source_digest=source,
                scope=scope,
            )
        )
    return made


def _launch_pair(section, witness, slot, row, key, field, before, after, *, device, build):
    """The row's resolved launch against the edited one, on one device and build.

    For a kernel stored with an automatic split, ``before`` is the split Origami's grid
    selection chooses. The launch that a measurement timed used the runtime's own.
    """
    common = dict(device=device, build=build, section=section)
    base = records.invocation(witness, slot, row, key, {field: before}, **common)
    trial = records.invocation(witness, slot, row, key, {field: after}, **common)
    return records.comparison(base, trial)


def import_report(document: Mapping, report: Mapping, *, source: str | None = None) -> list[dict]:
    """The evidence records of one saved report, unbound facts included.

    The report is validated first; a report that fails its own checks imports nothing.
    """
    check_report(report)
    index = _Index(document)
    digest_ = report["report_sha256"]
    origin = {"schema": report.get("schema"), "report_sha256": digest_}
    source = source or _digest(report)
    logic = report["source"]
    digest, arch = logic["logic_sha256"], report["arch"]
    scope = {"report": digest_, "device": arch, "build": None}
    made: list[dict] = []
    bound = {}

    def keep(item):
        if item is not None:
            made.append(item)

    for order, candidate in enumerate(report["candidates"]):
        edit = candidate["edit"]
        fact = dict(_change(candidate), order=order)
        slot, row, after = edit["solution_index"], edit["exact_index"], edit["to"]
        section, witness, key, why = index.find(
            digest, arch, slot, row, problem=edit["problem"], units=report["compute_units"]
        )
        field = None
        if witness is not None:
            field = index.field(section, edit["param"], ("launch",))
            why = None if field else f"the catalog has no launch field {edit['param']}"
        if why:
            keep(_unbound(fact, why, producer=REPORT, source=source, origin=origin))
            continue
        pins = {field: after}
        if edit["legal"]:
            subject = records.move(
                witness, slot, pins, "launch", result=witness, section=section, row=row
            )
            realization = records.realization(
                pins,
                index.fields,
                kernel_changed=None,
                supported=bool(edit["runtime_expressible"]),
            )
            payload = dict(
                fact,
                state="accepted",
                changes=edit["derived_changes"],
                realization=realization,
                recipe=launch_recipe(logic["logic_file"], row, edit["param"], after, realization),
            )
            kind = "move"
        else:
            subject = records.request(witness, slot, pins, row=row, section=section)
            payload = dict(fact, reasons=list(edit["reject_reasons"]))
            kind = "refusal"
        keep(
            records.record(
                subject, kind, payload, producer={"name": REPORT}, source_digest=source, scope=scope
            )
        )
        keep(
            _alias(
                subject,
                ROW_SCHEME,
                edit["id"],
                producer=REPORT,
                source=source,
                scope=scope,
                row=row,
                before=edit["from"],
            )
        )
        place = (section, witness, slot, row, key, field, edit["from"], after)
        bound[edit["id"]] = place
        # A forecast models the architecture's hardware profile, not a device.
        pair = _launch_pair(*place, device=arch, build=None)
        for number, prediction in enumerate(candidate["predictions"]):
            payload = _legacy_forecast(prediction, number, edit["id"], [field])
            keep(
                records.record(
                    pair,
                    "forecast",
                    payload,
                    producer={"name": REPORT},
                    source_digest=source,
                    scope=scope,
                )
            )

    for order, measurement in enumerate(report["measurements"]):
        place = bound.get(measurement.get("edit_id"))
        if place is None:
            fact = {"measurement": dict(measurement), "order": order}
            why = "the measured edit is not bound to a stored witness"
            keep(_unbound(fact, why, producer=REPORT, source=source, origin=origin))
            continue
        device, build, preview = _measured_scope(report, measurement, arch)
        pair = _launch_pair(*place, device=device, build=build)
        measured_scope = dict(scope, device=device, build=build)
        payload = dict(_measured(measurement, preview=preview), order=order)
        keep(
            records.record(
                pair,
                "measurement",
                payload,
                producer={"name": REPORT},
                source_digest=source,
                scope=measured_scope,
            )
        )
        made += _runtime(pair, measurement, producer=REPORT, source=source, scope=measured_scope)

    for order, row in enumerate(report["unresolved"]):
        # A row the planner could not plan, with why per parameter. It is a blocker of the
        # file, bound to no request because no edit of it was made.
        fact = {"unresolved": dict(row), "order": order}
        why = "the planner left this exact row unresolved: no edit of it was made"
        keep(_unbound(fact, why, producer=REPORT, source=source, origin=origin))
    return made


def _report_of(item: Mapping):
    if item["kind"] == "unbound":
        return item["payload"]["origin"].get("report_sha256")
    return item["scope"].get("report")


def report_facts(document: Mapping, report_sha256: str | None = None) -> dict:
    """The candidates, measurements and unresolved rows of one imported report, rebuilt
    from evidence alone.

    This is the inverse of ``import_report``. Bound and unbound facts both come back, in
    their saved order, so an import can be checked to have lost nothing. With several
    reports imported, name the one to rebuild by its ``report_sha256``.
    """
    reports = {
        _report_of(item) for item in document["evidence"] if item["producer"]["name"] == REPORT
    }
    if report_sha256 is None:
        require(len(reports) <= 1, "several reports are imported: name one by its report_sha256")
        report_sha256 = next(iter(reports), None)
    found_candidates: dict = {}
    predictions: dict = {}
    measurements: dict = {}
    unresolved: dict = {}
    for item in document["evidence"]:
        if item["producer"]["name"] != REPORT or _report_of(item) != report_sha256:
            continue
        payload = item["payload"]
        kind = item["kind"]
        if kind in ("move", "refusal"):
            fact = {name: payload[name] for name in payload if name not in _ADDED[kind]}
            found_candidates[payload["order"]] = _candidate(fact)
        elif kind == "forecast":
            predictions.setdefault(payload["candidate"], {})[payload["order"]] = payload["legacy"]
        elif kind == "measurement":
            measurements[payload["order"]] = payload["measurement"]
        elif kind == "unbound" and "change" in payload["fact"]:
            fact = payload["fact"]
            found_candidates[fact["order"]] = _candidate(fact)
        elif kind == "unbound" and "measurement" in payload["fact"]:
            measurements[payload["fact"]["order"]] = payload["fact"]["measurement"]
        elif kind == "unbound" and "unresolved" in payload["fact"]:
            unresolved[payload["fact"]["order"]] = payload["fact"]["unresolved"]
    for candidate in found_candidates.values():
        saved = predictions.get(candidate["edit"]["id"])
        if saved is not None:
            restored = [saved[place] for place in sorted(saved)]
            require(restored == candidate["predictions"], "a forecast differs from its saved row")
    return {
        "candidates": [found_candidates[order] for order in sorted(found_candidates)],
        "measurements": [measurements[order] for order in sorted(measurements)],
        "unresolved": [unresolved[order] for order in sorted(unresolved)],
    }


_ADDED = {
    "move": ("state", "changes", "realization", "recipe"),
    "refusal": ("reasons",),
}


# Structure plans ----------------------------------------------------------------------


def import_structure(
    document: Mapping, structure: Mapping, *, source: str | None = None
) -> list[dict]:
    """The evidence records of one structure plan, after ``structure.validate`` passes.

    Each candidate gives a fixed move, a refusal, or a refusal of the fixed request beside
    the released move the planner found. Each legal candidate and exact row gives its
    forecasts, or a record that none was asked with the plan's note.
    """
    plans.validate(structure)
    index = _Index(document)
    logic = structure["source"]
    digest, arch = logic["logic_sha256"], structure["arch"]
    source = source or _digest(structure)
    origin = {"schema": structure.get("schema"), "logic_sha256": digest}
    scope = {"structure": source, "device": arch, "build": None}
    predicted = plans.forecasts(structure)
    scored = structure.get("predictions") is not None
    note = structure.get("prediction_note") or "The plan asked no scorer."
    made = []
    for solution in structure["solutions"]:
        slot = solution["solution_index"]
        for parameter in solution["parameters"]:
            name, before = parameter["name"], parameter["stored"]
            for order, candidate in enumerate(parameter["candidates"]):
                fact = {
                    "solution_index": slot,
                    "param": name,
                    "stored": before,
                    "order": order,
                    "structural": dict(candidate),
                }
                section, witness, _, why = index.find(
                    digest, arch, slot, units=structure["compute_units"]
                )
                field = None
                if witness is not None:
                    field = index.field(section, name, STRUCTURAL_NAMESPACES)
                    why = None if field else f"no field of the logic file holds {name}"
                if why:
                    made.append(
                        _unbound(fact, why, producer=STRUCTURE, source=source, origin=origin)
                    )
                    continue
                pins = {field: candidate["to"]}
                found, subject = _structural(
                    index, section, witness, slot, pins, fact, logic, arch, source, scope
                )
                made += found
                if candidate["legal"]:
                    entries = predicted.get(candidate["id"]) if scored else None
                    made += _structural_forecasts(
                        index, section, witness, slot, subject, solution, candidate, entries, note,
                        field, source=source, scope=scope, arch=arch,
                    )  # fmt: skip
    return made


def _structural(index, section, witness, slot, pins, fact, logic, arch, source, scope):
    """The records of one candidate, and the subject its legacy identifier names."""
    candidate = fact["structural"]
    name = fact["param"]
    producer = {"name": STRUCTURE}
    made = []
    if not candidate["legal"]:
        subject = records.request(witness, slot, pins, section=section)
        payload = dict(
            fact,
            reasons=list(candidate["reject_reasons"]),
            pinned_reasons=list(candidate["pinned_reject_reasons"]),
        )
        made.append(
            records.record(
                subject, "refusal", payload, producer=producer, source_digest=source, scope=scope
            )
        )
    else:
        released = bool(candidate["pinned_reject_reasons"])
        if released:
            # Refused with every other input held. That refusal is kept as its own record,
            # beside the move the planner found by releasing companions.
            fixed = records.request(witness, slot, pins, section=section)
            payload = dict(fact, reasons=list(candidate["pinned_reject_reasons"]), fixed=True)
            made.append(
                records.record(
                    fixed, "refusal", payload, producer=producer, source_digest=source, scope=scope
                )
            )
        mode = "released" if released else "fixed"
        subject = records.move(witness, slot, pins, mode, section=section)
        realization = records.realization(
            pins, index.fields, kernel_changed=candidate["kernel_changed"]
        )
        reached = candidate["changes"].get(name, [None, candidate["to"]])[1]
        values = {key: pair[1] for key, pair in candidate["changes"].items()}
        payload = dict(
            fact,
            state="accepted" if reached == candidate["to"] else "normalized",
            changes=candidate["changes"],
            closure=candidate["closure"],
            quantities=candidate["quantities"],
            removed=candidate["removed"],
            kernel_changed=candidate["kernel_changed"],
            realization=realization,
            recipe=patch_recipe(
                logic["logic_file"],
                arch,
                slot,
                values,
                realization,
                removed=candidate["removed"],
            ),
        )
        made.append(
            records.record(
                subject, "move", payload, producer=producer, source_digest=source, scope=scope
            )
        )
    made.append(
        _alias(
            subject,
            SOLUTION_SCHEME,
            candidate["id"],
            producer=STRUCTURE,
            source=source,
            scope=scope,
            before=fact["stored"],
        )
    )
    return made, subject


def _structural_forecasts(
    index, section, witness, slot, subject, solution, candidate, entries, note, field, *,
    source, scope, arch,
):  # fmt: skip
    """The forecasts of one legal candidate, per exact row of its kernel, each kept whole."""
    made = []
    rows = index.rows(section)
    for number, row in enumerate(solution["rows"]):
        if rows is None or not 0 <= row < len(rows["slot"]) or rows["slot"][row] != slot:
            continue
        key = row_key(rows, row)
        common = dict(device=arch, build=None, section=section)
        base = records.invocation(witness, slot, row, key, {}, **common)
        trial = records.invocation(None, slot, row, key, {}, move=subject["id"], **common)
        pair = records.comparison(base, trial)
        changed = sorted({field, *candidate["changes"]} - {None})
        entry = entries[number] if entries is not None else None
        backends = entry["backends"] if entry is not None else []
        if entry is None:
            payloads = [records.forecast("not_asked", model=origami.BACKEND, detail=note)]
        elif not backends:
            payloads = [
                records.forecast("not_asked", model=origami.BACKEND, detail=entry["detail"])
            ]
        else:
            payloads = [
                _legacy_forecast(prediction, place, candidate["id"], changed)
                for place, prediction in enumerate(backends)
            ]
        for payload in payloads:
            payload.update(candidate=candidate["id"], row=row)
            made.append(
                records.record(
                    pair,
                    "forecast",
                    payload,
                    producer={"name": STRUCTURE},
                    source_digest=source,
                    scope=scope,
                )
            )
    return made


# Receipts -----------------------------------------------------------------------------


def check_receipt(receipt: Mapping) -> None:
    """Check the envelope of a saved receipt, its schema, checksum, identifiers, state and record.

    A finished receipt's record must be a benchmark measurement of the very edit its
    envelope names, so a record of another edit never attaches its timing here.
    """
    require(isinstance(receipt, dict), "expected a receipt object")
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    require(receipt.get("receipt_sha256") == sha256(encode(body)), "invalid receipt checksum")
    require(receipt.get("schema") == RECEIPT_SCHEMA, "unsupported receipt schema")
    edit = receipt.get("edit_id")
    require(is_hex(edit) and is_hex(receipt.get("inputs_sha256")), "invalid receipt identifiers")
    attempts = receipt.get("attempts")
    require(type(attempts) is int and attempts > 0, "invalid attempt count")
    status = receipt.get("status")
    if status == "complete":
        try:
            Receipt(None, edit, receipt["inputs_sha256"])._check_record(receipt.get("record"))
        except ReceiptError as error:
            raise SchemaError(f"receipt: {error}") from None
    else:
        require(status == "in_progress" and receipt.get("record") is None, "invalid receipt state")


def import_receipt(
    document: Mapping,
    receipt: Mapping,
    *,
    source: str | None = None,
    reports: Iterable[Mapping] = (),
) -> list[dict]:
    """A runtime receipt's measurement on the comparison its legacy identifier names.

    A receipt names its edit by ``logic-row-v1`` only, so it binds through an alias an
    imported report left, and its record must replay against that report's edit. Without
    one, or before the measurement finished, it is unbound.
    """
    check_receipt(receipt)
    source = source or _digest(receipt)
    origin = {"schema": receipt.get("schema"), "receipt_sha256": receipt.get("receipt_sha256")}
    fact = dict(receipt)
    measurement = receipt["record"]
    if receipt["status"] != "complete":
        why = "the receipt holds no finished measurement"
        return [_unbound(fact, why, producer=RECEIPT, source=source, origin=origin)]
    known = aliases(document).get((ROW_SCHEME, receipt["edit_id"]))
    planned = None
    for report in reports:
        for candidate in report["candidates"]:
            if candidate["edit"]["id"] == receipt["edit_id"]:
                planned = (candidate["edit"], candidate_plan(report))
    if known is None or planned is None:
        why = "no imported report names this edit"
        return [_unbound(fact, why, producer=RECEIPT, source=source, origin=origin)]
    edit, plan = planned
    bench_runner.validate_record(measurement, edit, plan)
    subject, alias = known
    section, slot, row = subject["section"], subject["slot"], alias["row"]
    part = document["witnesses"][section]
    key = row_key(row_index(part), row)
    ((field, value),) = subject["pins"].items()
    device = _device(part["context"]["arch"], measurement.get("device"))
    pair = _launch_pair(
        section,
        part["ids"][slot],
        slot,
        row,
        key,
        field,
        alias["before"],
        untyped(value),
        device=device,
        build=None,
    )
    scope = {"receipt": receipt.get("receipt_sha256"), "device": device, "build": None}
    payload = dict(_measured(measurement, preview=False), order=0)
    payload["receipt"] = {name: value for name, value in receipt.items() if name != "record"}
    made = [
        records.record(
            pair,
            "measurement",
            payload,
            producer={"name": RECEIPT},
            source_digest=source,
            scope=scope,
        )
    ]
    return made + _runtime(pair, measurement, producer=RECEIPT, source=source, scope=scope)


# Everything ---------------------------------------------------------------------------


def unbound(document: Mapping) -> list[dict]:
    """The facts that matched no stored witness, for the inspector's list."""
    return [item for item in document["evidence"] if item["kind"] == "unbound"]


def import_all(
    document: Mapping,
    *,
    reports: Iterable[tuple[Mapping, str]] = (),
    structures: Iterable[tuple[Mapping, str]] = (),
    receipts: Iterable[tuple[Mapping, str]] = (),
) -> dict:
    """A new document with every saved file attached; its other sections are untouched.

    Each input comes with the digest of its bytes. Receipts are joined last, through the
    aliases the reports leave.
    """
    reports = list(reports)
    attached = document
    for report, source in reports:
        attached = records.attach(attached, import_report(attached, report, source=source))
    for structure, source in structures:
        attached = records.attach(attached, import_structure(attached, structure, source=source))
    for receipt, source in receipts:
        made = import_receipt(
            attached, receipt, source=source, reports=[report for report, _ in reports]
        )
        attached = records.attach(attached, made)
    return attached


__all__ = [
    "RECEIPT",
    "REPORT",
    "ROW_SCHEME",
    "SCHEMES",
    "SOLUTION_SCHEME",
    "STRUCTURE",
    "aliases",
    "check_receipt",
    "check_report",
    "import_all",
    "import_receipt",
    "import_report",
    "import_structure",
    "launch_recipe",
    "legacy_id",
    "patch_recipe",
    "report_facts",
    "resolve",
    "unbound",
]
