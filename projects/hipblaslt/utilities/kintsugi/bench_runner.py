# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Schedule benchmark edits and return one measurement per queue entry.

Replay completed receipts and check saved launches before export without using a GPU.
"""

import argparse
import shutil
from functools import partial
from pathlib import Path

from . import binding, decision, launch
from .advisor.zeroshot import methodology
from .schema import SchemaError, decode, edit_id, encode, require, sha256


class _Control(argparse.Action):
    """Apply the launch policy at parse time, before reserving a GPU or reading a report."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        try:
            launch.options(namespace)
        except SchemaError as error:
            raise argparse.ArgumentError(None, str(error)) from None
        except ValueError as error:
            raise argparse.ArgumentError(self, str(error)) from None


def add_arguments(parser):
    """Options shared by the benchmark and run commands."""
    group = parser.add_argument_group("measurement")
    control = partial(group.add_argument, action=_Control)
    group.add_argument("--bench", default="hipblaslt-bench", help="path to hipblaslt-bench")
    control("--bench-args", default="", help="extra problem options for every launch")
    group.add_argument(
        "--fixture",
        type=Path,
        help="replay recorded timings instead of launching hipblaslt-bench; previews can never be exported",
    )
    group.add_argument("--receipts", type=Path, help="resume measurements from this directory")
    group.add_argument(
        "--retry-interrupted",
        action="store_true",
        help="restart interrupted edits from the probe",
    )
    group.add_argument(
        "--retry-errors", action="store_true", help="restart failed edits from the probe"
    )
    group.add_argument(
        "--devices",
        help="visible GPU indices, comma-separated (default: all idle GPUs)",
    )
    control("--max-workers", type=int, help="maximum number of GPU workers")
    control("--repeats", type=int, default=5, help="timing pairs per edit (default: 5, minimum: 2)")
    control(
        "--noise-floor-pct",
        type=float,
        default=1.0,
        help="minimum median change in percent (default: 1)",
    )
    control(
        "--max-spread-pct",
        type=float,
        default=decision.DEFAULT_MAX_SPREAD_PCT,
        help="maximum sample standard deviation of either log timing series in percent (default: 5)",
    )
    workspace = methodology.default_parameter("workspace", "workspace_bytes")
    control(
        "--workspace",
        type=int,
        default=workspace,
        help=f"workspace bytes (default: {workspace}, the evaluation methodology's)",
    )
    control("--timeout", type=float, default=60, help="seconds per bench process (default: 60)")
    control(
        "--launch-retries",
        type=int,
        default=2,
        help="retries per launch killed by a signal before writing a result (default: 2)",
    )


def _record(edit, args, verifier):
    return dict(
        schema="kintsugi.measurement/1",
        edit_id=edit["id"],
        verifier=verifier,
        decision="error",
        detail=None,
        noise_floor_pct=args.noise_floor_pct,
        max_spread_pct=args.max_spread_pct,
        timing_status=dict(converged=0, stable=0, noisy=0),
        repeats=args.repeats,
        relaunches=0,
        bitwise_ok=None,
    )


def validate_record(record, edit, plan):
    """Rebuild the exact launch sequence for export without accessing the GPU."""
    try:
        require(
            record["schema"] == "kintsugi.measurement/1" and record["verifier"] == "bench",
            "expected a benchmark measurement",
        )
        require(
            record["edit_id"] == edit["id"] == edit_id(edit, plan["source"]),
            "noncanonical edit ID",
        )
        parameter = binding.parameter_for(edit)
        problem = launch.problem(plan["problem_type"], edit["problem"])
        commands = record["commands"]
        options = launch.saved_options(commands, problem)
        incumbent = record["incumbent"]
        row = binding.probe_row(incumbent["columns"], incumbent["values"])
        binding.check_incumbent(incumbent, row, problem, options.workspace)
        mismatch = binding.mismatch_reason(plan, edit, row, incumbent["solution_uid"])
        require(mismatch is None, mismatch)

        common = launch.common_args(problem, options.workspace)
        expected = launch.timed_commands(
            common, incumbent["solution_index"], parameter, edit["to"], options
        )
        expected["probe"] = launch.probe_command(common, options.extra)
        require(commands == expected, "commands do not match the bound edit")
        if record["decision"] in ("skipped", "error"):
            decision.check_timing_status(record)
        else:
            fields = decision.replay(record)
            require(
                encode({key: record[key] for key in fields}) == encode(fields),
                "decision does not match timing pairs and status",
            )
    except SchemaError:
        raise
    except (LookupError, ValueError, TypeError, AttributeError, OverflowError) as error:
        raise SchemaError(f"malformed benchmark record: {error}") from None


def _fixtures(args, edits):
    fixture = decode(args.fixture.read_bytes())
    require(
        isinstance(fixture, dict)
        and fixture.get("schema") == "kintsugi.fixture/1"
        and isinstance(fixture.get("cases"), dict),
        "expected a kintsugi.fixture/1 document",
    )
    results = []
    for edit in edits:
        record = _record(edit, args, "fixture")
        case = fixture["cases"].get(edit["id"], fixture.get("default"))
        try:
            require(isinstance(case, dict), "no fixture timings for this edit")
            pairs = case["pairs_us"]
            bitwise_ok = case.get("bitwise_ok")
            fields = decision.decide(
                pairs, args.noise_floor_pct, bitwise_ok, max_spread_pct=args.max_spread_pct
            )
            record.update(fields, pairs_us=pairs, bitwise_ok=bitwise_ok, repeats=len(pairs))
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            record["detail"] = str(error)
        results.append(record)
    return results


def _environment(records, binary_hash):
    """List all devices, but use timed launches for the shared export identity.

    A skipped probe can belong to a different GPU. A pre-launch error can
    carry a discovery name different from HIP's name for the same GPU.
    Conflicting timed values remain unset for the exporter.
    """
    devices = {}
    timed = []
    for record in records:
        device = record["device"]
        if record["decision"] in ("win", "loss", "unresolved"):
            timed.append(record)
            devices[device["id"]] = device
        else:
            devices.setdefault(device["id"], device)
    rows = [
        dict(zip(incumbent["columns"], incumbent["values"]))
        for record in timed or records
        if (incumbent := record.get("incumbent"))
    ]

    def shared(name):
        values = {row[name] for row in rows}
        return values.pop() if len(values) == 1 else None

    units = shared("CUs")
    return dict(
        bench_sha256=binary_hash,
        hipblaslt_build=shared("git_version"),
        gcn_arch_name=shared("gcnArchName"),
        compute_units=int(units) if units else None,
        devices=list(devices.values()),
    )


def _check_receipt(record, edit, plan, args, options):
    """Check the payload under the edit lock, before any shared report state uses it."""
    device = record["device"]
    require(
        isinstance(device, dict)
        and isinstance(device.get("id"), str)
        and device["id"].isdecimal()
        and (device["name"] is None or isinstance(device["name"], str)),
        "invalid device",
    )
    require(
        type(record["repeats"]) is int
        and record["repeats"] == args.repeats
        and type(record["noise_floor_pct"]) in (int, float)
        and record["noise_floor_pct"] == args.noise_floor_pct
        and type(record["max_spread_pct"]) in (int, float)
        and record["max_spread_pct"] == args.max_spread_pct,
        "measurement controls changed",
    )
    require(record["bitwise_ok"] is None, "unexpected cross-edit bitwise result")
    require(
        type(record["relaunches"]) is int and record["relaunches"] >= 0,
        "invalid number of relaunches",
    )
    if record["decision"] in ("skipped", "error"):
        detail = record["detail"]
        require(isinstance(detail, str) and detail.strip(), "missing measurement detail")
        require(
            not {
                "pairs_us",
                "baseline_median_us",
                "edited_median_us",
                "ln_ratio",
                "sd_log",
                "dispersion_log",
            }.intersection(record),
            "unexpected timings on an untimed edit",
        )
        if record["incumbent"] is None or (
            record["decision"] == "skipped" and "edited" not in record["commands"]
        ):
            decision.check_timing_status(record)
            binding.check_probe_only(record, edit, plan, options)
            return

    validate_record(record, edit, plan)
    problem = launch.problem(plan["problem_type"], edit["problem"])
    require(
        launch.saved_options(record["commands"], problem) == options,
        "launch controls changed",
    )


def run(args, edits, *, plan):
    """Measure queued edits in order. Only setup failures abort the whole run.

    A plan whose wins the runtime would never apply as overlay rows is refused before any
    measurement (``launch.check_overlay_compute``).
    """
    options = launch.options(args)
    launch.check_overlay_compute(plan["problem_type"])
    if args.fixture:
        return _fixtures(args, edits), None

    from . import scheduler
    from .receipts import ReceiptError, Receipts

    resolved = shutil.which(args.bench)
    if not resolved:
        raise FileNotFoundError(f"bench executable not found: {args.bench}")
    executable = Path(resolved).resolve(strict=True)
    binary_hash = sha256(executable.read_bytes())
    inputs = launch.inputs_hash(plan, binary_hash, args, options)
    devices = scheduler.detect_devices(args.devices)
    receipts = Receipts(args.receipts)

    def measure(edit, device):
        record = _record(edit, args, "bench")
        record.update(device=dict(id=device.id, name=device.name), commands={}, incumbent=None)
        try:
            require(edit["id"] == edit_id(edit, plan["source"]), "noncanonical edit ID")
            with receipts.claim(
                edit["id"], inputs, retry_interrupted=args.retry_interrupted
            ) as receipt:
                if receipt.status == "complete":
                    try:
                        _check_receipt(receipt.record, edit, plan, args, options)
                    except (
                        LookupError,
                        ValueError,
                        TypeError,
                        AttributeError,
                        OverflowError,
                    ) as error:
                        return dict(record, detail=f"invalid completed receipt: {error}")
                    if not args.retry_errors or receipt.record["decision"] != "error":
                        return receipt.record
                if receipt.status == "interrupted" and not args.retry_interrupted:
                    return dict(
                        record,
                        detail="interrupted edit; use --retry-interrupted to restart",
                    )
                receipt.begin(retry_errors=args.retry_errors)
                result = binding.attempt(record, edit, plan, executable, args, options)
                receipt.finish(result)
                return result
        except (ReceiptError, OSError, ValueError) as error:
            return dict(record, detail=str(error))

    results = scheduler.run_tasks(edits, measure, devices, max_workers=args.max_workers)
    return results, _environment(results, binary_hash)
