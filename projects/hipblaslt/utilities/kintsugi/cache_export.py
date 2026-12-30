# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Replay measurements and copy each winner's full cache key from hipBLASLt."""

from tensilelite.Kintsugi.parameters import tunable_parameters
from tensilelite.SolutionIdGen import decode_solution_uid

from . import bench_runner, decision, launch
from .queue import candidate_plan, queued_edits
from .schema import (
    SchemaError,
    atomic_write,
    document,
    encode,
    fields,
    finite,
    require,
    sha256,
    validate_environment,
)

IDENTITY = ["solution_index", "kernel_name", "solution_name", "required_workspace"]
METRICS = (
    "baseline_median_us",
    "edited_median_us",
    "noise_floor_pct",
    "dispersion_log",
    "bitwise_ok",
)


def _cell(name, value):
    if name == "bitwise_ok":
        require(value is None or value is True, "a bitwise failure cannot be exported")
        return "null" if value is None else "1"
    return "" if value is None else str(value)


def row_checksum(row):
    """Match TuningCacheStore's FNV-1a-64 over sorted, NUL-terminated name/value pairs."""
    checksum = 0xCBF29CE484222325
    for name in sorted(row.keys() - {"overlay_checksum"}):
        for byte in f"{name}\0{_cell(name, row[name])}\0".encode("utf-8"):
            checksum = ((checksum ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{checksum:016x}"


def _valid_cell(value):
    return (
        isinstance(value, str)
        and value == value.strip()
        and not any(char in value for char in ",\0\r\n")
    )


def _probe(record, environment):
    """Copy the validated key in order, not the probe's search settings."""
    incumbent = record["incumbent"]
    columns, values = incumbent["columns"], incumbent["values"]
    require(all(map(_valid_cell, columns + values)), "invalid incumbent cache row")
    row = dict(zip(columns, values, strict=True))
    stop = columns.index("solution_index")
    require(columns[stop : stop + len(IDENTITY)] == IDENTITY, "invalid incumbent identity columns")
    key = {name: row[name] for name in columns[2:stop]}
    fields(key, "gcnArchName CUs")
    require(environment["hipblaslt_build"] == row["git_version"], "hipBLASLt build mismatch")
    require(key["gcnArchName"] == environment["gcn_arch_name"], "device architecture mismatch")
    require(key["CUs"] == str(environment["compute_units"]), "device CU count mismatch")
    return row, key


def _check_measurement(record, edit, report, plan):
    """The runner replays bound measurements; only previews have no commands to check."""
    document(
        record,
        "measurement",
        "edit_id verifier decision detail noise_floor_pct max_spread_pct timing_status repeats bitwise_ok",
    )
    require(record["edit_id"] == edit["id"], "measurement does not match the queue")
    require(record["verifier"] == report["verifier"], "unexpected measurement verifier")
    relaunches = record.get("relaunches", 0)
    require(type(relaunches) is int and relaunches >= 0, "invalid relaunch count")
    require(not relaunches or record["verifier"] == "bench", "fixture previews cannot relaunch")
    require(
        record["bitwise_ok"] is None or type(record["bitwise_ok"]) is bool, "invalid bitwise result"
    )
    floor = report["noise_floor_pct"]
    require(
        finite(record["noise_floor_pct"]) and record["noise_floor_pct"] == floor,
        "measurement noise floor changed",
    )
    if record["decision"] in ("error", "skipped"):
        decision.check_timing_status(record)
        require(
            isinstance(record["detail"], str) and record["detail"], "missing measurement detail"
        )
        require(
            record.get("incumbent") is None or isinstance(record["incumbent"], dict),
            "invalid incumbent",
        )
        return
    if record["verifier"] == "bench":
        environment = report["environment"]
        require(
            environment is not None and record.get("device") in environment["devices"],
            "measurement device mismatch",
        )
        bench_runner.validate_record(record, edit, plan)
        return

    fields(record, "pairs_us baseline_median_us edited_median_us ln_ratio sd_log dispersion_log")
    expected = decision.replay(record)
    require(
        encode({name: record[name] for name in expected}) == encode(expected),
        "preview does not match the recorded timing pairs",
    )


def checked_measurements(report):
    """Replay every decision before rendering or publishing any rows."""
    fields(report, "verifier noise_floor_pct")
    require(report["verifier"] in ("fixture", "bench"), "unknown measurement verifier")
    floor = report["noise_floor_pct"]
    require(finite(floor) and 0 < floor < 100, "invalid measurement noise floor")
    environment = report["environment"]
    if environment is not None:
        require(report["verifier"] == "bench", "fixture previews have no benchmark environment")
        validate_environment(environment)
    edits = queued_edits(report)
    records = report["measurements"]
    require(isinstance(records, list) and len(records) == len(edits), "incomplete measurements")
    plan = candidate_plan(report)
    measurements = list(zip(edits, records))
    for edit, record in measurements:
        _check_measurement(record, edit, report, plan)
    return measurements


def _overlay_row(edit, record, probe, key):
    """Use the loaded identity, not the logic file's local solution index or names."""
    require(record["verifier"] == "bench" and record["decision"] == "win", "not a measured win")
    try:
        uid = decode_solution_uid(record["incumbent"]["solution_uid"])
    except (TypeError, ValueError) as error:
        raise SchemaError(str(error)) from error
    require(uid > 0, "missing incumbent UID")
    parameters = tunable_parameters()
    parameter = parameters[edit["param"]]
    require(parameter.accepts(edit["to"]), "invalid runtime override")
    overrides = {item.cache_column: None for item in parameters.values()}
    overrides[parameter.cache_column] = edit["to"]
    overlay = {
        "overlay_schema": 1,
        "solution_uid": uid,
        **overrides,
        "measurement_sha256": sha256(encode(record)),
        "verifier": record["verifier"],
        **{name: record[name] for name in METRICS},
    }
    require(not key.keys() & (overlay.keys() | {"overlay_checksum", "us"}), "reserved key column")
    row = {
        "schema_version": 1,
        "git_version": probe["git_version"],
        **key,
        **{name: probe[name] for name in IDENTITY},
        "us": record["edited_median_us"],
        **overlay,
    }
    row["overlay_checksum"] = row_checksum(row)
    return row


def verified_rows(report):
    """Rebuild the first win per key. A previous export may have used just a subset. A win
    the runtime would never apply is refused (``launch.check_overlay_compute``)."""
    winners = {}
    for edit, record in checked_measurements(report):
        if record["verifier"] != "bench" or record["decision"] != "win":
            continue
        launch.check_overlay_compute(report["problem_type"])
        probe, key = _probe(record, report["environment"])
        identity = tuple(sorted(key.items()))
        if identity not in winners:
            winners[identity] = _overlay_row(edit, record, probe, key)

    if report["exported"]:
        available = {encode(row) for row in winners.values()}
        for row in report["exported"]:
            saved = encode(row)
            require(saved in available, "duplicate or unverified exported row")
            available.remove(saved)
    return winners


def prepare_export(reports):
    """Keep the first win in report and queue order. Never combine independent edits."""
    winners = [verified_rows(report) for report in reports]
    seen = set()
    for report, rows in zip(reports, winners):
        report["exported"] = [row for key, row in rows.items() if key not in seen]
        seen.update(rows)
    return 0 if seen else 3


def write_overlay(path, reports):
    """Publish a new overlay only after saving the requested reports."""
    rows = [row for report in reports for row in report["exported"]]
    if rows:
        atomic_write(path, cache_bytes(rows), overwrite=False)


def cache_bytes(rows):
    """Write a header before each value line, preserving the probe column order."""
    lines = []
    for row in rows:
        require(row["verifier"] == "bench", "fixture timings cannot be exported")
        require(row["overlay_checksum"] == row_checksum(row), "changed cache row")
        cells = [_cell(name, value) for name, value in row.items()]
        require(all(_valid_cell(cell) for cell in cells), "invalid cache cell")
        lines.extend(("    " + ",".join(row), ",".join(cells)))
    return "".join(line + "\n" for line in lines).encode("utf-8")
