# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Order measurements independently of the sign or availability of predictions."""

from collections import defaultdict

from tensilelite.Kintsugi.parameters import tunable_parameter

from .schema import document, fields, report_digest, require, validate_candidates
from .scoring import validate_predictions


def _priority(edit):
    """Measure removals first, starting with the smallest incumbent setting."""
    shape = edit["problem"]
    order = {"removal": 0, "change": 1, "addition": 2}
    setting = edit["from"] if edit["direction"] == "removal" else 0
    return order[edit["direction"]], setting, shape["m"] * shape["n"], edit["id"]


def selector(edit):
    """Name an edit by its exact row and parameter, which a plan proposes at most once."""
    return f"{edit['exact_index']}:{edit['param']}"


def _exclusion(edit, include_additions, selection=None):
    if not edit["legal"] or edit["reject_reasons"]:
        return "illegal"
    parameter = tunable_parameter(edit["param"])
    if not edit["runtime_expressible"] or not parameter.accepts(edit["to"]):
        return "not a runtime bench edit"
    if selection is not None:
        return None if selector(edit) in selection else "not selected"
    if edit["direction"] == "addition" and not include_additions:
        return "addition excluded by default"
    return None


def _forecast(predictions):
    """Prefer simulation. A zero from the analytical projection is not a forecast."""
    available = {
        row["backend"]: row["predicted_delta_pct"] for row in predictions if row["status"] == "ok"
    }
    if "formocast" in available:
        return "formocast", available["formocast"]
    if available.get("origami-analytical"):
        return "origami-analytical", available["origami-analytical"]
    return None, None


def _order(edits, predictions, include_additions=False, selection=None):
    """Annotate every edit, including those that will not be measured."""
    by_edit = defaultdict(list)
    for row in predictions:
        by_edit[row["edit_id"]].append(
            {key: value for key, value in row.items() if key != "edit_id"}
        )

    candidates, queue = [], []
    for edit in edits:
        identifier = edit["id"]
        forecasts = sorted(by_edit[identifier], key=lambda row: row["backend"])
        backend, delta = _forecast(forecasts)
        reason = _exclusion(edit, include_additions, selection)
        if reason is None:
            queue.append(edit)
        candidates.append(
            dict(
                edit=edit,
                predictions=forecasts,
                expected_delta_pct=delta,
                expected_backend=backend,
                excluded=reason,
            )
        )
    return candidates, [edit["id"] for edit in sorted(queue, key=_priority)]


def check_selection(selection, edits):
    """A selection names measurable edits only, so a typo cannot silently empty the queue."""
    require(
        isinstance(selection, list)
        and selection
        and all(isinstance(name, str) for name in selection)
        and selection == sorted(set(selection)),
        "expected a sorted list of unique ROW:NAME edit selectors",
    )
    planned = {selector(edit): edit for edit in edits}
    for name in selection:
        require(name in planned, f"no planned edit matches {name}")
        reason = _exclusion(planned[name], True)
        require(reason is None, f"edit {name} cannot be measured: {reason}")


def prioritize(plan, predictions, *, include_additions=False, limit=None, selection=None):
    """Build the first cumulative report. Only the queue is limited, never the candidate list.

    A selection replaces the default queue with the named edits, additions included.
    """
    validate_candidates(plan)
    validate_predictions(predictions, plan)
    require(type(include_additions) is bool, "invalid include_additions")
    require(limit is None or (type(limit) is int and limit > 0), "invalid limit")
    if selection is not None:
        check_selection(selection, plan["edits"])
    candidates, queue = _order(
        plan["edits"], predictions["predictions"], include_additions, selection
    )
    chosen = {} if selection is None else {"selection": selection}
    return dict(
        **chosen,
        schema="kintsugi.report/1",
        arch=plan["arch"],
        compute_units=plan["compute_units"],
        problem_type=plan["problem_type"],
        source=plan["source"],
        unresolved=plan["unresolved"],
        equivalence=plan["equivalence"],
        plan_sha256=predictions["plan_sha256"],
        prediction_provenance=predictions["provenance"],
        backends=predictions["backends"],
        include_additions=include_additions,
        limit=limit,
        candidates=candidates,
        queue=queue[:limit],
        measurements=[],
        environment=None,
        exported=[],
        exit_code=0,
    )


def candidate_plan(report):
    """Recover the planner input to the scorer and benchmark from a cumulative report."""
    return dict(
        schema="kintsugi.candidates/1",
        arch=report["arch"],
        compute_units=report["compute_units"],
        problem_type=report["problem_type"],
        source=report["source"],
        unresolved=report["unresolved"],
        equivalence=report["equivalence"],
        edits=[candidate["edit"] for candidate in report["candidates"]],
    )


def validate_report(report):
    """Reconstruct both inputs and check the queue before measuring or exporting a saved run."""
    document(
        report,
        "report",
        "arch compute_units problem_type source unresolved equivalence plan_sha256 prediction_provenance "
        "backends include_additions limit candidates queue measurements environment exported exit_code report_sha256",
    )
    require(report["report_sha256"] == report_digest(report), "report checksum mismatch")
    code = report["exit_code"]
    require(type(code) is int and code in (0, 2, 3, 4, 5), "invalid report exit code")
    for name in ("candidates", "queue", "measurements", "exported"):
        require(isinstance(report[name], list), f"expected {name} array")
    if not report["measurements"]:
        require(report["environment"] is None, "unexpected environment before measurement")
    if report["exported"]:
        require(
            report["measurements"] and report.get("verifier") == "bench",
            "only measured benchmark results can have exported rows",
        )
    rows = []
    for candidate in report["candidates"]:
        fields(candidate, "edit predictions")
        fields(candidate["edit"], "id")
        require(isinstance(candidate["predictions"], list), "invalid candidate predictions")
        for row in candidate["predictions"]:
            fields(row, "backend")
            rows.append(dict(row, edit_id=candidate["edit"]["id"]))
    plan = candidate_plan(report)
    predictions = dict(
        schema="kintsugi.predictions/1",
        plan_sha256=report["plan_sha256"],
        provenance=report["prediction_provenance"],
        backends=report["backends"],
        predictions=rows,
    )
    expected = prioritize(
        plan,
        predictions,
        include_additions=report["include_additions"],
        limit=report["limit"],
        selection=report.get("selection"),
    )
    require(report["candidates"] == expected["candidates"], "inconsistent candidates")
    require(report["queue"] == expected["queue"], "inconsistent measurement queue")
    return plan


def queued_edits(report):
    edits = {row["edit"]["id"]: row["edit"] for row in report["candidates"]}
    return [edits[identifier] for identifier in report["queue"]]
