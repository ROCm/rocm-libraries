# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Plan, check and score the structural edits of a logic file.

A structural edit changes stored kernel state. It needs a patched logic file and a
rebuilt library, so it is never queued, measured or exported by a run. The TensileLite
planner replays each candidate through the solution generator; this module checks that
document, asks the scorer for one forecast per exact row and joins the two for the graph.
"""

import contextlib
import io
from statistics import median

from tensilelite.Kintsugi.parameters import tunable_parameters
from tensilelite.Kintsugi.schema import SOLUTION_SCHEME, STRUCTURE_SCHEMA

from .schema import _validate_source, document, edit_id, encode, fields, require, sha256

SCHEMA = STRUCTURE_SCHEMA
EDITS = "kintsugi.structure-edits/1"
ID_SCHEME = SOLUTION_SCHEME
# A forecast of exactly no change means the model does not read the parameter.
INSENSITIVE = "The model predicts no change at all: it does not respond to this parameter here."


class GeneratorUnavailable(ValueError):
    """The TensileLite generator is not installed here, so nothing can be replayed."""


def plan(logic_file):
    """Replay every structural candidate of a logic file on the CPU and check the result."""
    try:
        # Thousands of replays print the generator's warnings; only a failure matters here.
        with contextlib.redirect_stdout(io.StringIO()):
            from tensilelite.Kintsugi import plan_structure

            structure = plan_structure(logic_file)
    except ImportError as error:
        raise GeneratorUnavailable(
            f"Structural analysis requires the TensileLite generator: {error}"
        ) from error
    except (Exception, SystemExit) as error:
        raise ValueError(f"{logic_file}: {error}") from error
    validate(structure)
    return structure


def candidate_id(logic_sha256, slot, name, before, after):
    """Identify one value of one parameter of one stored solution."""
    identity = {"solution_index": slot, "param": name, "from": before, "to": after}
    return sha256(encode(dict(identity, logic_sha256=logic_sha256)))


def _pairs(changes, what):
    require(
        isinstance(changes, dict)
        and all(isinstance(pair, list) and len(pair) == 2 for pair in changes.values()),
        f"invalid {what}",
    )


def _validate_candidate(candidate, slot, name, stored, source):
    fields(
        candidate,
        "id to legal reject_reasons closure pinned_reject_reasons kernel_changed lds quantities "
        "changes removed",
    )
    expected = candidate_id(source["logic_sha256"], slot, name, stored, candidate["to"])
    require(candidate["id"] == expected, "structural candidate ID does not match its edit")
    require(type(candidate["legal"]) is bool, "invalid structural legality")
    for key in ("reject_reasons", "pinned_reject_reasons", "removed"):
        require(
            isinstance(candidate[key], list)
            and all(isinstance(item, str) and item for item in candidate[key]),
            f"invalid structural {key}",
        )
    _pairs(candidate["changes"], "structural changes")
    _pairs(candidate["closure"], "structural closure")
    require(isinstance(candidate["quantities"], dict), "invalid structural quantities")
    usage = candidate["lds"]
    if usage is not None:
        fields(usage, "used limit")
        require(
            all(type(usage[key]) is int and usage[key] >= 0 for key in ("used", "limit")),
            "invalid LDS usage",
        )
    if candidate["legal"]:
        require(not candidate["reject_reasons"], "a legal structural edit has no reject reason")
        require(type(candidate["kernel_changed"]) is bool, "invalid kernel_changed")
        require(name in candidate["changes"], "a legal structural edit changes its parameter")
        require(
            set(candidate["closure"]) <= set(candidate["changes"]),
            "closure values are part of the changes",
        )
    else:
        require(candidate["reject_reasons"], "a refused structural edit needs a reason")
        require(
            not candidate["changes"] and not candidate["removed"] and not candidate["closure"],
            "a refused structural edit changes nothing",
        )


def validate(structure):
    """Check a structure plan, including that no structural parameter is runtime-tunable."""
    document(
        structure,
        "structure",
        "arch compute_units problem_type source rows groups quantities parameters solutions",
    )
    require(isinstance(structure["arch"], str) and structure["arch"], "missing architecture")
    require(isinstance(structure["problem_type"], dict), "invalid problem_type")
    units = structure["compute_units"]
    require(units is None or (type(units) is int and units > 0), "invalid compute_units")
    source = structure["source"]
    _validate_source(source)
    fields(source, "logic_format structure_id_scheme")
    require(source["logic_format"] in ("dict", "list"), "unknown logic layout")
    require(source["structure_id_scheme"] == ID_SCHEME, "unknown structural ID scheme")
    for name in ("rows", "groups", "quantities", "parameters", "solutions"):
        require(isinstance(structure[name], list), f"expected {name} array")

    groups = set()
    for group in structure["groups"]:
        fields(group, "name label")
        groups.add(group["name"])
    for quantity in structure["quantities"]:
        fields(quantity, "key label unit description")
    names = []
    for parameter in structure["parameters"]:
        fields(parameter, "name label group description neighbors values")
        require(parameter["group"] in groups, "unknown structural parameter group")
        require(
            parameter["name"] not in tunable_parameters(),
            f"{parameter['name']} is runtime-tunable, not structural",
        )
        names.append(parameter["name"])
    require(len(set(names)) == len(names), "duplicate structural parameter")

    rows = {}
    for row in structure["rows"]:
        fields(row, "exact_index solution_index problem")
        fields(row["problem"], "m n k batch")
        require(row["exact_index"] == len(rows), "exact rows must be listed in file order")
        rows[row["exact_index"]] = row["solution_index"]
    seen, identifiers = set(), set()
    for solution in structure["solutions"]:
        fields(
            solution,
            "solution_index solution_id rows reason quantities lds companions parameters",
        )
        slot = solution["solution_index"]
        require(type(slot) is int and slot >= 0 and slot not in seen, "invalid solution_index")
        seen.add(slot)
        require(
            isinstance(solution["rows"], list)
            and solution["rows"]
            and all(rows.get(row) == slot for row in solution["rows"]),
            "a solution lists rows that do not select it",
        )
        require(solution["reason"] is None or isinstance(solution["reason"], str), "invalid reason")
        listed = []
        for parameter in solution["parameters"]:
            fields(parameter, "name stored reason candidates")
            require(parameter["name"] in names, "unknown structural parameter")
            listed.append(parameter["name"])
            for candidate in parameter["candidates"]:
                _validate_candidate(candidate, slot, parameter["name"], parameter["stored"], source)
                require(candidate["id"] not in identifiers, "duplicate structural candidate")
                identifiers.add(candidate["id"])
        require(len(set(listed)) == len(listed), "a solution lists a parameter twice")
    require(set(rows.values()) <= seen, "an exact row selects a solution that is not planned")
    note = structure.get("prediction_note")
    require(note is None or isinstance(note, str), "invalid prediction_note")
    if structure.get("predictions") is not None:
        _validate_predictions(structure)


def candidates(structure):
    """Every candidate with the solution and parameter it belongs to."""
    for solution in structure["solutions"]:
        for parameter in solution["parameters"]:
            for candidate in parameter["candidates"]:
                yield solution, parameter, candidate


def scoring_plan(structure, compute_units=None):
    """One scorer request per legal candidate and exact row, as the forecast depends on the size.

    ``state`` holds the stored fields the edit rewrites, which the scorer lays over
    the solution it reads from the same logic file.
    """
    problems = {row["exact_index"]: row["problem"] for row in structure["rows"]}
    edits = []
    for solution, parameter, candidate in candidates(structure):
        if not candidate["legal"]:
            continue
        for row in solution["rows"]:
            edit = {
                "tier": "compile_time",
                "exact_index": row,
                "solution_index": solution["solution_index"],
                "solution_id": solution["solution_id"],
                "problem": problems[row],
                "param": parameter["name"],
                "from": parameter["stored"],
                "to": candidate["to"],
                "legal": True,
                "reject_reasons": [],
                "state": {key: pair[1] for key, pair in candidate["changes"].items()},
                "removed": candidate["removed"],
            }
            edits.append(dict(edit, id=edit_id(edit, structure["source"])))
    return {
        "schema": EDITS,
        "arch": structure["arch"],
        "compute_units": structure["compute_units"] if compute_units is None else compute_units,
        "problem_type": structure["problem_type"],
        "source": structure["source"],
        "edits": edits,
    }


def _validate_predictions(structure):
    from .scoring import validate_predictions

    predictions = structure["predictions"]
    fields(predictions, "compute_units")
    validate_predictions(predictions, scoring_plan(structure, predictions["compute_units"]))


def score(structure, scorer, compute_units=None):
    """Attach the scorer's forecasts. A scorer that does not know structural edits has none."""
    predictions = scorer.predict(scoring_plan(structure, compute_units))
    structure["predictions"] = dict(
        predictions,
        compute_units=structure["compute_units"] if compute_units is None else compute_units,
    )
    return structure


def _choose(rows):
    """Prefer the simulation, as the queue does, but never read no change as a forecast."""
    available = {
        row["backend"]: row["predicted_delta_pct"]
        for row in rows
        if row["status"] == "ok" and row["predicted_delta_pct"]
    }
    for backend in ("formocast", *sorted(available)):
        if backend in available:
            return backend, available[backend]
    return None, None


def forecasts(structure):
    """Forecasts by candidate ID, with one entry per exact row and why a row has none."""
    predictions = structure.get("predictions")
    if predictions is None:
        return {}
    by_edit = {}
    for row in predictions["predictions"]:
        by_edit.setdefault(row["edit_id"], []).append(
            {key: value for key, value in row.items() if key != "edit_id"}
        )
    problems = {row["exact_index"]: row["problem"] for row in structure["rows"]}
    result = {}
    for solution, parameter, candidate in candidates(structure):
        if not candidate["legal"]:
            continue
        entries = []
        for row in solution["rows"]:
            edit = {
                "exact_index": row,
                "solution_index": solution["solution_index"],
                "param": parameter["name"],
                "from": parameter["stored"],
                "to": candidate["to"],
            }
            rows = sorted(
                by_edit.get(edit_id(edit, structure["source"]), []),
                key=lambda item: item["backend"],
            )
            backend, delta = _choose(rows)
            detail = None
            if backend is None:
                silent = [item for item in rows if item["status"] == "ok"]
                reasons = [item["detail"] for item in rows if item["status"] != "ok"]
                detail = INSENSITIVE if silent else "; ".join(dict.fromkeys(filter(None, reasons)))
            entries.append(
                {
                    "exact_index": row,
                    "problem": problems[row],
                    "expected_backend": backend,
                    "expected_delta_pct": delta,
                    "detail": detail or None,
                    "backends": rows,
                }
            )
        result[candidate["id"]] = entries
    return result


def summarize(entries):
    """One forecast for a kernel-wide edit, the median over its rows, with the range."""
    deltas = [entry["expected_delta_pct"] for entry in entries if entry["expected_backend"]]
    backends = sorted({entry["expected_backend"] for entry in entries if entry["expected_backend"]})
    details = list(dict.fromkeys(entry["detail"] for entry in entries if entry["detail"]))
    return {
        "expected_delta_pct": median(deltas) if deltas else None,
        "expected_range_pct": [min(deltas), max(deltas)] if deltas else None,
        "expected_backend": backends[0] if len(backends) == 1 else None,
        "backends": backends,
        "rows_scored": len(deltas),
        "rows": len(entries),
        "detail": None if deltas else (details[0] if details else None),
    }


def summary(structure):
    """Counts for the terminal."""
    total = legal = closure = same = 0
    for _, _, candidate in candidates(structure):
        total += 1
        legal += candidate["legal"]
        closure += bool(candidate["closure"])
        same += candidate["kernel_changed"] is False
    scored = sum(
        1
        for entries in forecasts(structure).values()
        if any(entry["expected_backend"] for entry in entries)
    )
    return (
        f"{len(structure['solutions'])} kernels, {len(structure['parameters'])} structural "
        f"parameters, {total} candidate values: {legal} legal ({closure} with re-derived "
        f"companions, {same} leave the kernel binary unchanged), {total - legal} refused; "
        f"{scored} with a forecast"
    )
