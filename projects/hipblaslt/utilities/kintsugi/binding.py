# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Bind an edit to hipBLASLt's own cache row with a one-candidate tuning probe.

Time the installed solution only when its identity matches the planned incumbent.
"""

import csv
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tensilelite.Kintsugi.parameters import tunable_parameter, tunable_parameters
from tensilelite.SolutionIdGen import decode_solution_uid

from . import decision, launch
from .schema import encode, require

PROBE_ENV = {
    "HIPBLASLT_TUNING_MODE": "tune",
    "HIPBLASLT_TUNING_ALL_KERNELS": "0",
    "HIPBLASLT_TUNING_MAX_CANDIDATES": "1",
    "HIPBLASLT_TUNING_COLD_ITERS": "0",
    "HIPBLASLT_TUNING_HOT_ITERS": "1",
    "HIPBLASLT_TUNING_ROTATING_MB": "0",
    "HIPBLASLT_TUNING_FLUSH_ICACHE": "0",
}


def _cache_row(path):
    """Preserve the probe's own header order and values, including unknown columns."""
    require(path.is_file(), "hipBLASLt did not write an incumbent cache row")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream, strict=True))
    stamp = None
    if rows and len(rows[0]) == 1 and rows[0][0].startswith("Git Version:"):
        stamp = rows.pop(0)[0].partition(":")[2].strip()
    require(len(rows) == 2, "expected exactly one incumbent cache row and header")
    columns, values = rows
    require(columns, "missing incumbent cache header")
    columns[0] = columns[0].lstrip()
    row = probe_row(columns, values)
    require(stamp in (None, row["git_version"]), "inconsistent build stamp")
    return row


def probe_row(columns, values):
    require(
        isinstance(columns, list)
        and isinstance(values, list)
        and len(columns) == len(values)
        and all(isinstance(value, str) for value in columns + values),
        "incomplete incumbent cache row",
    )
    require(
        columns[:2] == ["schema_version", "git_version"]
        and all(columns)
        and len(set(columns)) == len(columns),
        "ambiguous cache header",
    )
    row = dict(zip(columns, values))
    require(row["git_version"].strip(), "missing build stamp")
    require(
        row["schema_version"] == "2"
        and row["complete"] == "1"
        and row["tuning_mode"] == "tune"
        and row["search_all_kernels"] == "0"
        and row["search_max_candidates"] == "1",
        "expected a complete one-candidate tune probe",
    )
    return row


def _check_overrides(result, overrides):
    expected = {
        entry.bench_option.removeprefix("--"): overrides.get(entry.name, 0)
        for entry in tunable_parameters().values()
    }
    requested = {name: [value] for name, value in expected.items()}
    require(encode(result["requested"]) == encode(requested), "requested tuning mismatch")
    if result["status"] == "ok":
        require(encode(result["applied"]) == encode(expected), "applied tuning mismatch")


def _incumbent(row, probe, problem, workspace):
    solution = probe["solution"]
    device = probe["device"]
    require(
        type(device["CUs"]) is int
        and device["CUs"] > 0
        and row["gcnArchName"]
        and row["gcnArchName"] == device["gcnArchName"]
        and str(device["CUs"]) == row["CUs"],
        "cache and probe disagree on the device",
    )
    require(
        row["kernel_name"]
        and row["kernel_name"] == solution["kernel_name"]
        and solution["kernel_names"] == [row["kernel_name"]],
        "cache and probe disagree on the kernel",
    )
    expected = dict(problem, c_equal_d=1, workspace=workspace)
    observed = {name: probe["problem"][name] for name in expected}
    require(encode(observed) == encode(expected), "probe problem mismatch")
    _check_overrides(probe, {})
    incumbent = {
        "columns": list(row),
        "values": list(row.values()),
        "solution_uid": solution["uid"],
        "solution_index": solution["index"],
        "solution_name": solution["name"],
        "kernel_names": solution["kernel_names"],
    }
    check_incumbent(incumbent, row, problem, workspace)
    return incumbent


def check_incumbent(incumbent, row, problem, workspace):
    require(row["gcnArchName"].strip(), "missing device architecture")
    require(decode_solution_uid(incumbent["solution_uid"]) != 0, "probe has no solution UID")
    index = incumbent["solution_index"]
    require(
        type(index) is int and 0 <= index < 2**31 and str(index) == row["solution_index"],
        "cache and probe disagree on the solution index",
    )
    name = incumbent["solution_name"]
    require(
        isinstance(name, str) and name.strip() and row["solution_name"] in ("", name),
        "cache and probe disagree on the solution name",
    )
    _check_kernels(incumbent["kernel_names"], row["kernel_name"])
    require(row["CUs"].isdecimal() and int(row["CUs"]) > 0, "missing device CU count")
    required = row["required_workspace"]
    require(
        required.isdecimal() and int(required) <= workspace,
        "insufficient workspace for incumbent",
    )
    require(
        all(
            row[field] == str(value)
            for field, value in problem.items()
            if field not in ("alpha", "beta")
        ),
        "cache problem mismatch",
    )


def _check_kernels(names, main):
    require(
        isinstance(names, list)
        and main in names
        and all(isinstance(name, str) and name.strip() for name in names),
        "kernel launch mismatch",
    )


def _check_request(result, probe, overrides):
    for name in ("device", "problem"):
        require(
            encode(result[name]) == encode(probe[name]),
            f"bench {name} changed after binding",
        )
    _check_overrides(result, overrides)


def _elapsed(result, probe, launches):
    solution = result["solution"]
    for name in ("index", "uid", "name", "kernel_name"):
        require(
            encode(solution[name]) == encode(probe["solution"][name]),
            f"solution {name} mismatch",
        )
    names = solution["kernel_names"]
    _check_kernels(names, solution["kernel_name"])
    require(
        launches is None or names == launches,
        "kernel launch sequence changed between repeats",
    )
    timing = result["timing"]
    require(
        all(type(timing[field]) is int for field in ("iters", "cold_iters", "use_gpu_timer"))
        and timing["iters"] > 0
        and timing["cold_iters"] >= 0
        and timing["use_gpu_timer"] == 1
        and isinstance(timing.get("status"), str)
        and timing["status"].strip(),
        "missing or invalid adaptive GPU timing",
    )
    elapsed = timing["us"]
    require(
        type(elapsed) in (int, float) and 0 < elapsed < math.inf,
        "invalid per-call time",
    )
    problem = result["problem"]
    if problem["activation_type"] == "none":
        operations = 2 * math.prod(problem[key] for key in ("m", "n", "k", "batch_count"))
        require(
            math.isclose(timing["gflops"], operations / (elapsed * 1000), rel_tol=0.01),
            "inconsistent throughput",
        )
    return elapsed


def mismatch_reason(plan, edit, row, uid):
    """A selected solution can be valid for this device but not for this edit."""
    if uid != edit["solution_id"]:
        return f"planned UID {edit['solution_id']}, selected UID {uid}"
    if row["gcnArchName"].partition(":")[0] != plan["arch"].partition(":")[0]:
        return f"planned architecture {plan['arch']}, device {row['gcnArchName']}"
    if "AutoGSU" in edit["derived_changes"] and plan["compute_units"] != int(row["CUs"]):
        return f"AutoGSU used {plan['compute_units']} CUs, device has {row['CUs']}"
    return None


def parameter_for(edit):
    require(
        edit["legal"] and edit["runtime_expressible"] and not edit["reject_reasons"],
        "not a legal runtime edit",
    )
    parameter = tunable_parameter(edit["param"])
    require(
        parameter.accepts(edit["to"]) and edit["from"] != edit["to"],
        f"invalid {parameter.name} edit",
    )
    return parameter


def check_probe_only(record, edit, plan, options):
    """Errors may precede binding; skips require a real, mismatched incumbent."""
    skipped = record["decision"] == "skipped"
    commands = record["commands"]
    if not skipped and commands == {}:
        return
    problem = launch.problem(plan["problem_type"], edit["problem"])
    probe = launch.probe_command(launch.common_args(problem, options.workspace), options.extra)
    require(commands == {"probe": probe}, "probe commands do not match the edit")
    if skipped:
        incumbent = record["incumbent"]
        row = probe_row(incumbent["columns"], incumbent["values"])
        check_incumbent(incumbent, row, problem, options.workspace)
        reason = mismatch_reason(plan, edit, row, incumbent["solution_uid"])
        require(reason and reason == record["detail"], "inconsistent skip reason")


def _measure(record, edit, plan, executable, args, options, directory):
    parameter = parameter_for(edit)
    problem = launch.problem(plan["problem_type"], edit["problem"])
    common = launch.common_args(problem, options.workspace)
    commands = record["commands"]
    commands["probe"] = launch.probe_command(common, options.extra)
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("HIPBLASLT_TUNING_")
    }
    env["HIP_VISIBLE_DEVICES"] = record["device"]["id"]
    cache = directory / "incumbent.csv"
    probe_env = dict(env, **PROBE_ENV, HIPBLASLT_TUNING_CACHE_PATH=str(cache))
    with launch.invoke(executable, record, probe_env, directory, "probe", args) as probe:
        name = probe["device"]["name"]
        require(name is None or isinstance(name, str), "invalid probe device name")
        if name:
            record["device"]["name"] = name
        row = _cache_row(cache)
        record["incumbent"] = _incumbent(row, probe, problem, options.workspace)
    incumbent = record["incumbent"]
    mismatch = mismatch_reason(plan, edit, row, incumbent["solution_uid"])
    if mismatch:
        return dict(record, decision="skipped", detail=mismatch)

    commands.update(
        launch.timed_commands(common, incumbent["solution_index"], parameter, edit["to"], options)
    )
    pairs, launches = [], {}
    for _ in range(args.repeats):
        pair = {}
        for stage in ("baseline", "edited"):
            overrides = {parameter.name: edit["to"]} if stage == "edited" else {}
            with launch.invoke(executable, record, env, directory, stage, args) as result:
                _check_request(result, probe, overrides)
                if result["status"] == "rejected":
                    reason = f"{result['hipblas_status']}: {result['message']}"
                    return dict(record, decision="skipped", detail=reason)
                pair[stage] = _elapsed(result, probe, launches.get(stage))
                status = result["timing"]["status"]
                outcome = status if status in ("converged", "stable") else "noisy"
                record["timing_status"][outcome] += 1
                launches[stage] = result["solution"]["kernel_names"]
        pairs.append(pair)
    incumbent["kernel_names"] = launches["baseline"]
    measured = dict(record, pairs_us=pairs)
    return dict(measured, **decision.replay(measured))


def attempt(record, edit, plan, executable, args, options):
    try:
        with TemporaryDirectory() as directory:
            return _measure(record, edit, plan, executable, args, options, Path(directory))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        return dict(record, detail=str(error))
