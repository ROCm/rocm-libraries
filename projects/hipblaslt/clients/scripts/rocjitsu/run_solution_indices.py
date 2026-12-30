#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Run hipblaslt-test's solution-index cases under rocjitsu, surviving crashes.

hipblaslt-test builds, filters and checks each case itself; gtest reports
the outcomes. When a case crashes or hangs, gtest writes no report, so this
records the cases that finished, marks the running one, and resumes with
the indices that never started.

Some solutions run only on a particular CU count or PCI chip ID, so a run
uses several emulated devices, most general first: each later device runs
only the indices that every earlier one skipped because the solution's
hardware predicate rejected it. --target picks the devices hipBLASLt's
libraries need from rocjitsu's installed configs; --config names config
files instead.

Every requested index gets one outcome in results.json. An unexpected process
exit or an unaccounted-for index fails the sweep. --known-failures can excuse
a reported test failure for a specific device, kernel and reason until its
review date. --max-multiply-adds records larger cases as EXCLUDED.

With --no-race, cases still check their numerical results but not the race log,
so neither races nor the one dispatch of the intended kernel are checked. Each
entry's race_log_checked field records which kind of sweep produced it.
Otherwise the race plugin keeps the options a --config file gives it, with
--race-options (a JSON object, for example '{"lds_waw": true}') on top.

Example, the third of eight shards of every gfx950 index::

    run_solution_indices.py --rocjitsu bin/rocjitsu --client bin/hipblaslt-test \\
        --library lib/hipblaslt/library/gfx950 --target gfx950 \\
        --shard 2/8 --workers 8 --out results/gfx950-2
"""

import argparse
import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from copy import deepcopy
from datetime import date
from pathlib import Path

# The emulated devices each target's libraries need, from rocjitsu's stock
# config for the target: PCI chip ID and CU count, or XCD count, most general
# first.
TARGET_DEVICES = {
    "gfx942": (
        "gfx942_cdna3.json",
        [{"cus": cus} for cus in (304, 152, 20, 228, 38, 64, 80)],
    ),
    "gfx950": (
        "gfx950_mi350x.json",
        [{"pci": 0x75A3}, {"pci": 0x75A8}, {"pci": 0x75A3, "cus": 128}],
    ),
    # The runtime sizes clusters by the CUs of a shader engine, so smaller
    # gfx1250 devices drop whole XCDs; a lower CU count alone stops kernels
    # with large clusters from launching.
    "gfx1250": ("gfx1250_mi455x.json", [{}, {"xcds": 6}, {"xcds": 3}]),
}

SUITE = "Library/SolutionIndexTest"
CASE = r"(idx[0-9]+|Setup)"
TEST = rf"{SUITE}\.matmul/{CASE}"
RUN = re.compile(rf"^\[ RUN      \] {TEST}$", re.M)
END = re.compile(
    rf"^\[ +(OK|FAILED|SKIPPED) +\] {TEST}(?=$|, where | \([0-9]+ ms\)$)", re.M
)
# Keep the per-case progress markers and let every selected case run.
GTEST_FLAGS = [
    f"--gtest_filter={SUITE}.*",
    "--gtest_color=no",
    "--gtest_repeat=1",
    "--gtest_brief=0",
    "--gtest_fail_fast=0",
    "--gtest_break_on_failure=0",
    "--gtest_throw_on_failure=0",
]
MAX_INDEX = 2**31 - 1
# The case's parameter, "solution index N, kernel K" with an optional
# " (reason)", in the gtest report and on the first line of its log output.
KERNEL = re.compile(r"^solution index [0-9]+, kernel (\S+?)(?: \(|$)", re.M)


def keep_xcds(config, xcds):
    """Keep the first xcds of the config's XCDs, each with all of its CUs."""
    topology = config["topology"]
    nodes = [
        node
        for node in topology["root"]["children"]
        if re.fullmatch(r"xcd\[0:[0-9]+\]", node["name"])
    ]
    if len(nodes) != 1:
        raise ValueError("the config's topology has no single xcd[0:N] node")
    total = int(nodes[0]["name"][6:-1])
    if not 0 < xcds <= total:
        raise ValueError(f"cannot keep {xcds} of {total} XCDs")
    nodes[0]["name"] = f"xcd[0:{xcds}]"
    for link in topology["links"]:
        if link["pattern"].startswith("xcd[i]"):
            for bounds in link.get("for_ranges", []):
                if bounds["var_name"] == "i" and bounds["end"] == total:
                    bounds["end"] = xcds
    gpu = config["vm"]["gpu"]["device"]
    gpu["simd_count"] = gpu["simd_count"] // total * xcds


def target_configs(args):
    """Build the stock configurations for the requested target's devices."""
    name, devices = TARGET_DEVICES[args.target]
    configs = (
        Path(args.configs)
        if args.configs
        else Path(args.rocjitsu).parent.parent / "share/rocjitsu/configs"
    )
    base = json.loads((configs / name).read_text())
    for device in devices:
        config = deepcopy(base)
        # One emulator thread per process; parallelism comes from --workers.
        config.update(num_threads=1, cpu_dispatch_threads=1, async_helper_threads=0)
        config.update(cpu_thread_budget=1, max_ticks=0)
        gpu = config["vm"]["gpu"]["device"]
        if "pci" in device:
            gpu["device_id"] = device["pci"]
        if "cus" in device:
            gpu["simd_count"] = device["cus"] * gpu["simd_per_cu"]
        if "xcds" in device:
            keep_xcds(config, device["xcds"])
        cus = gpu["simd_count"] // gpu["simd_per_cu"]
        gpu["marketing_name"] = (
            f"{args.target} emulated PCI {gpu['device_id']:#x}, {cus} CUs"
        )
        yield config


def device_configs(args, out):
    """Return the configuration paths shared by discovery and execution."""
    if args.config and args.race:
        return args.config
    configs = (
        (json.loads(Path(path).read_text()) for path in args.config)
        if args.config
        else target_configs(args)
    )
    paths = []
    for number, config in enumerate(configs):
        if not args.race and isinstance(config.get("plugins"), dict):
            config["plugins"].pop("race", None)
        path = out / f"device-{number}.json"
        path.write_text(json.dumps(config))
        paths.append(str(path))
    return paths


def client_environment(args):
    env = dict(os.environ, HIPBLASLT_TENSILE_LIBPATH=args.library, OMP_NUM_THREADS="1")
    for name in (
        "HIPBLASLT_SOLUTION_INDEX_LIST",
        "HIPBLASLT_SOLUTION_INDEX_RANGE",
        "HIPBLASLT_SOLUTION_INDEX_MAX_MULTIPLY_ADDS",
        "RJ_SINK_DIR",
        "GTEST_TOTAL_SHARDS",
        "GTEST_SHARD_INDEX",
        "GTEST_SHARD_STATUS_FILE",
    ):
        env.pop(name, None)
    return env


def run_command(command, env, log_path, timeout, *, watch_cases=False):
    """Log subprocess output while enforcing a startup and per-case deadline."""
    with (
        log_path.open("wb") as log,
        subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process,
        selectors.DefaultSelector() as selector,
    ):
        try:
            selector.register(process.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + timeout
            partial = b""
            active = None
            while time.monotonic() < deadline and selector.select(
                deadline - time.monotonic()
            ):
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    return process.wait(timeout=max(0, deadline - time.monotonic()))
                log.write(chunk)
                if watch_cases:
                    lines = (partial + chunk).split(b"\n")
                    partial = lines.pop()
                    for line in lines:
                        line = line.decode(errors="replace").rstrip("\r")
                        if active is None and (match := RUN.fullmatch(line)):
                            active = match[1]
                            deadline = time.monotonic() + timeout
                        elif (match := END.match(line)) and match[2] == active:
                            active = None
                            deadline = time.monotonic() + timeout
        except subprocess.TimeoutExpired:
            pass
        finally:
            # Also stop descendants that can keep the stdout pipe open after
            # the emulator dies.
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    return "timeout"


def library_indices(args, config_path, out):
    """Every solution index of the library, from the test's case list."""
    env = client_environment(args)
    env["HIPBLASLT_SOLUTION_INDEX_RANGE"] = f"0:{MAX_INDEX + 1}"
    report = out / "inventory.json"
    command = [args.rocjitsu, "--config", config_path, "--", args.client]
    command += [*GTEST_FLAGS, "--gtest_list_tests", f"--gtest_output=json:{report}"]
    log = out / "discovery.log"
    status = run_command(command, env, log, args.discovery_timeout)
    if status != 0:
        raise SystemExit(f"solution-index discovery ended ({status}); see {log}")
    try:
        cases = read_cases(report, inventory=True)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(
            f"invalid solution-index inventory: {error}; see {log}"
        ) from error
    if "Setup" in cases:
        detail = cases["Setup"].get("value_param", "")
        raise SystemExit(f"solution-index discovery failed: {detail}; see {log}")
    return sorted(int(case[3:]) for case in cases)


def indices_from(args, config_path, out):
    if args.range:
        indices = range(*args.range)
    else:
        if args.indices:
            indices = [int(token) for token in Path(args.indices).read_text().split()]
        else:
            indices = library_indices(args, config_path, out)
        if any(not 0 <= index <= MAX_INDEX for index in indices):
            raise SystemExit(f"solution indices must be within 0 and {MAX_INDEX}")
        if len(set(indices)) != len(indices):
            raise SystemExit("duplicate solution index")
    if args.shard:
        # Interleaved, so each shard gets a share of every logic file.
        shard, shards = args.shard
        indices = indices[shard::shards]
    return list(indices)


def read_cases(path, *, inventory=False):
    suites = json.loads(path.read_text())["testsuites"]
    if inventory:
        # GoogleTest's listing includes empty suites filtered out of the run.
        suites = [suite for suite in suites if suite["testsuite"]]
    if len(suites) != 1 or suites[0]["name"] != SUITE:
        raise ValueError("expected one solution-index suite")
    cases = {}
    for test in suites[0]["testsuite"]:
        name = re.fullmatch(rf"matmul/{CASE}", test["name"])
        if not name:
            raise ValueError(f"unexpected test in report: {test['name']}")
        if name[1] in cases:
            raise ValueError(f"duplicate result for {name[1]}")
        cases[name[1]] = test
    return cases


def read_report(path, indices):
    """Read a complete gtest report, including a possible setup failure."""
    outcomes = {}
    for case, test in read_cases(path).items():
        if test["status"] != "RUN":
            raise ValueError(f"test did not run: {case}")
        param = test.get("value_param", "")
        failures = [entry["failure"] for entry in test.get("failures", [])]
        if test["result"] == "SKIPPED":
            result = {"outcome": "SKIPPED", "detail": param}
        elif test["result"] != "COMPLETED":
            raise ValueError("unexpected test result in report")
        elif failures:
            result = {
                "outcome": "FAILED",
                "detail": "\n".join(failures),
                "failure_reasons": sorted(
                    {failure_reason(detail) for detail in failures}
                ),
            }
        else:
            result = {"outcome": "PASSED", "detail": ""}
        if match := KERNEL.search(param):
            result["kernel"] = match[1]
        outcomes[case] = result
    if list(outcomes) == ["Setup"] and outcomes["Setup"]["outcome"] == "FAILED":
        setup = {"outcome": "FAILED", "detail": f"setup: {outcomes['Setup']['detail']}"}
        return dict.fromkeys(indices, setup)
    if outcomes.keys() != {f"idx{i}" for i in indices}:
        raise ValueError("report does not contain exactly the requested indices")
    return {int(case[3:]): result for case, result in outcomes.items()}


def recover_from_log(text, indices, status):
    """Keep completed cases and mark the case interrupted by a process exit."""
    outcomes = {}
    valid = True
    expected = {f"idx{i}": i for i in indices}
    for block in re.split(r"(?m)^(?=\[ RUN      \] )", text):
        run = RUN.search(block)
        if not run:
            continue
        index = expected.get(run[1])
        if index is None or index in outcomes:
            valid = False
            continue
        end = END.search(block)
        if end and end[2] == run[1]:
            outcome = {"OK": "PASSED"}.get(end[1], end[1])
            detail = "" if outcome == "PASSED" else block
        else:
            outcome = "TIMEOUT" if status == "timeout" else "CRASHED"
            detail = f"process ended ({status}) in this case"
        outcomes[index] = {"outcome": outcome, "detail": detail}
        if match := KERNEL.search(block):
            outcomes[index]["kernel"] = match[1]
    return outcomes, valid


def run_once(args, config_path, out, indices):
    """Run one fresh attempt, recovering observed outcomes if it was interrupted."""
    out.mkdir()
    (out / "indices.txt").write_text("".join(f"{i}\n" for i in indices))
    config = json.loads(Path(config_path).read_text())
    env = client_environment(args)
    env["HIPBLASLT_SOLUTION_INDEX_LIST"] = str(out / "indices.txt")
    if args.max_multiply_adds is not None:
        env["HIPBLASLT_SOLUTION_INDEX_MAX_MULTIPLY_ADDS"] = str(args.max_multiply_adds)
    if args.race:
        # The cases read the race plugin's log to check races and dispatches,
        # so no other plugin runs; the race plugin keeps its options.
        plugins = config.get("plugins")
        race = plugins.get("race") if isinstance(plugins, dict) else None
        config["plugins"] = {"race": {**(race or {}), **args.race_options}}
        config["sinks"] = {"types": ["file"], "dir": str(out)}
        env["RJ_SINK_DIR"] = str(out)
    (out / "config.json").write_text(json.dumps(config))
    command = [
        args.rocjitsu,
        "--config",
        str(out / "config.json"),
        "--",
        args.client,
        "--host_side_fill_kernel",
        *GTEST_FLAGS,
        f"--gtest_output=json:{out / 'results.json'}",
    ]
    log = out / "stdout.log"
    try:
        status = run_command(command, env, log, args.timeout, watch_cases=True)
    except OSError as error:
        return {}, f"cannot run the emulator: {error}", False
    try:
        outcomes = read_report(out / "results.json", indices)
    except (OSError, KeyError, TypeError, ValueError) as error:
        outcomes, valid = recover_from_log(
            log.read_text(errors="replace"), indices, status
        )
        interrupted = any(
            r["outcome"] in ("CRASHED", "TIMEOUT") for r in outcomes.values()
        )
        if valid and interrupted:
            return outcomes, None, True
        retry = valid and bool(outcomes) and status not in (0, 1)
        return outcomes, f"unusable report after process exit {status}: {error}", retry

    expected_status = int(any(r["outcome"] == "FAILED" for r in outcomes.values()))
    if status != expected_status:
        return (
            outcomes,
            f"process exit {status} disagrees with test report (expected {expected_status})",
            False,
        )
    return outcomes, None, False


def failure_reason(detail):
    for needle, label in (
        ("setup: ", "setup"),
        ("absent from the library", "absent"),
        ("reported races", "race"),
        ("NO solution found", "no solution"),
        ("expected one dispatch", "kernel not dispatched once"),
        ("Special value mismatch", "numerical"),
        (".passed())", "numerical"),
    ):
        if needle in detail:
            return label
    return "other"


def reason(result):
    """A short label for why a case did not pass, for summaries."""
    detail, outcome = result["detail"], result["outcome"]
    if outcome == "SKIPPED":
        return "no device" if "hardware predicate" in detail else "unsupported"
    if outcome == "FAILED":
        return failure_reason(detail)
    return outcome.lower()


def run_device(args, config_path, out, indices):
    """Run indices on one emulated device, resuming after crashes and hangs."""
    out.mkdir(parents=True)
    remaining, results, attempt = list(indices), {}, 0
    errors = []
    while remaining:
        directory = out / f"attempt-{attempt}"
        outcomes, error, retry = run_once(args, config_path, directory, remaining)
        if error:
            errors.append(f"{directory}: {error}")
            if retry or len(outcomes) == len(remaining):
                # Keep the observed test verdicts without certifying a failed process.
                outcomes = {
                    index: dict(
                        result,
                        outcome="PROCESS_ERROR",
                        reported_outcome=result["outcome"],
                        detail=error,
                    )
                    for index, result in outcomes.items()
                }
        results.update(outcomes)
        remaining = [i for i in remaining if i not in results]
        if error and not retry:
            for index in remaining:
                results[index] = {
                    "outcome": "MISSING" if outcomes else "NOT_RUN",
                    "detail": error,
                }
            break
        attempt += 1
    return results, errors


def run_workers(args, config_path, out, indices):
    """Run consecutive batches of indices on one device, --workers at a time.

    A process keeps every code object it loads, so its memory grows with the
    number of distinct kernels it runs. Each batch gets a fresh process, and
    consecutive indices mostly share code objects.
    """
    size = args.batch_size
    batches = [indices[start : start + size] for start in range(0, len(indices), size)]
    results = {}
    errors = []
    with ThreadPoolExecutor(args.workers) as pool:
        runs = [
            pool.submit(run_device, args, config_path, out / f"batch-{number}", batch)
            for number, batch in enumerate(batches)
        ]
        for run in runs:
            outcomes, batch_errors = run.result()
            results.update(outcomes)
            errors.extend(batch_errors)
    return results, errors


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive duration")
    return value


def json_object(text):
    try:
        value = json.loads(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid JSON: {error}") from error
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return value


def index_range(text):
    begin, end = map(int, text.split(":"))
    if not 0 <= begin < end <= MAX_INDEX + 1:
        raise argparse.ArgumentTypeError(
            f"expected 0 <= BEGIN < END <= {MAX_INDEX + 1}"
        )
    return begin, end


def shard_range(text):
    shard, count = map(int, text.split("/"))
    if not 0 <= shard < count:
        raise argparse.ArgumentTypeError("expected 0 <= I < N for --shard=I/N")
    return shard, count


def read_known_failures(path):
    if path is None:
        return {}
    entries = json.loads(Path(path).read_text())
    if not isinstance(entries, list):
        raise ValueError("known failures must be a JSON array")
    known = {}
    for entry in entries:
        key = tuple(
            entry[field]
            for field in ("gfx_target_version", "pci_id", "cus", "kernel", "reason")
        )
        if any(type(value) is not int or value <= 0 for value in key[:3]):
            raise ValueError(
                "gfx_target_version, pci_id and cus must be positive integers"
            )
        if not isinstance(key[3], str) or not key[3].strip():
            raise ValueError("kernel must be a nonempty string")
        if key[4] not in (
            "race",
            "numerical",
            "no solution",
            "kernel not dispatched once",
        ):
            raise ValueError(f"unsupported failure reason: {key[4]}")
        tracker = entry["tracker"]
        if not isinstance(tracker, str) or not tracker.strip():
            raise ValueError("known failures require a tracker")
        review_by = date.fromisoformat(entry["review_by"])
        if key in known:
            raise ValueError(f"duplicate known failure for {key}")
        known[key] = {"tracker": tracker, "review_by": review_by.isoformat()}
    today = date.today().isoformat()
    return {key: entry for key, entry in known.items() if entry["review_by"] >= today}


def device_identity(config_path):
    gpu = json.loads(Path(config_path).read_text())["vm"]["gpu"]["device"]
    return (
        gpu["gfx_target_version"],
        gpu["device_id"],
        gpu["simd_count"] // gpu["simd_per_cu"],
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("rocjitsu", "client", "library", "out"):
        parser.add_argument(f"--{name}", required=True)
    devices = parser.add_mutually_exclusive_group(required=True)
    devices.add_argument(
        "--target",
        choices=sorted(TARGET_DEVICES),
        help="Emulate the devices this target's libraries need",
    )
    devices.add_argument(
        "--config",
        action="append",
        help="rocjitsu config of one emulated device; repeat, most general first",
    )
    parser.add_argument(
        "--configs", help="rocjitsu's config directory (default: next to --rocjitsu)"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--range", type=index_range, help="Half-open BEGIN:END (default: every index)"
    )
    group.add_argument("--indices", help="File with one index per line")
    parser.add_argument(
        "--shard",
        type=shard_range,
        help="I/N: run every N-th index starting at I (0-based)",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Concurrent emulator processes"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Consecutive indices per emulator process",
    )
    parser.add_argument(
        "--known-failures",
        help=(
            "JSON array of entries with gfx_target_version, pci_id (decimal), cus, "
            "kernel, reason, tracker and review_by (YYYY-MM-DD)"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=positive_float,
        default=120,
        help="Seconds allowed for startup and per case",
    )
    parser.add_argument(
        "--discovery-timeout",
        type=positive_float,
        default=300,
        help="Seconds allowed to list the library's solution indices",
    )
    parser.add_argument(
        "--max-multiply-adds",
        type=int,
        help="Exclude cases whose GEMMs need more multiply-adds (M*N*K summed over batches)",
    )
    parser.add_argument(
        "--no-race",
        dest="race",
        action="store_false",
        help="Run without the race plugin, for targets it does not support",
    )
    parser.add_argument(
        "--race-options",
        type=json_object,
        default={},
        help="JSON object of race plugin options, over those of --config files",
    )
    args = parser.parse_args()
    if args.batch_size <= 0 or args.workers <= 0:
        parser.error("--batch-size and --workers must be positive")
    if args.race_options and not args.race:
        parser.error("--race-options needs the race plugin")
    if args.max_multiply_adds is not None and not 0 <= args.max_multiply_adds < 2**64:
        parser.error("--max-multiply-adds must be an unsigned 64-bit integer")

    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / "results.json"
    summary_path.unlink(missing_ok=True)
    out = Path(tempfile.mkdtemp(dir=root, prefix="run-"))
    try:
        known = read_known_failures(args.known_failures)
        configs = device_configs(args, out)
        devices = [device_identity(path) for path in configs] if known else []
        selected = indices_from(args, configs[0], out)
    except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError) as error:
        parser.error(str(error))
    if not selected:
        raise SystemExit("no solution index selected")
    results, errors, pending = {}, [], selected
    for number, config_path in enumerate(configs):
        if not pending:
            break
        outcomes, batch_errors = run_workers(
            args, config_path, out / f"device-{number}", pending
        )
        errors.extend(batch_errors)
        for index, result in outcomes.items():
            result["device"] = number
        rejected = {
            i
            for i, r in outcomes.items()
            if r["outcome"] == "SKIPPED" and "hardware predicate" in r["detail"]
        }
        results.update(outcomes)
        pending = [i for i in pending if i in rejected]
    if results.keys() != set(selected):
        errors.append("final report does not contain exactly the selected indices")
    counts, reasons, new = {}, {}, 0
    for result in results.values():
        result["race_log_checked"] = args.race
        if (
            args.max_multiply_adds is not None
            and result["outcome"] == "SKIPPED"
            and "multiply-add limit:" in result["detail"]
        ):
            result["outcome"] = "EXCLUDED"
        counts[result["outcome"]] = counts.get(result["outcome"], 0) + 1
        if result["outcome"] not in ("PASSED", "EXCLUDED"):
            result["reason"] = reason(result)
            reasons[result["reason"]] = reasons.get(result["reason"], 0) + 1
            exception = None
            if known and result.get("failure_reasons") == [result["reason"]]:
                key = (
                    *devices[result["device"]],
                    result.get("kernel"),
                    result["reason"],
                )
                exception = known.get(key)
            result["known"] = exception is not None
            if exception:
                result["known_failure"] = exception
            new += not result["known"]
    report = out / "results.json"
    report.write_text(json.dumps(results, indent=1, sort_keys=True))
    report.replace(summary_path)
    summary = f"{len(results)} cases: {counts}"
    if not args.race:
        summary += " without race or dispatch checks"
    if reasons:
        summary += f"; not passed: {reasons}; not in the known failures: {new}"
    print(summary)
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(new or errors))


if __name__ == "__main__":
    raise SystemExit(main())
