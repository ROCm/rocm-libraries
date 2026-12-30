# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Command line for planning, predicting and measuring edits to incumbent kernels."""

import argparse
import contextlib
import subprocess
import sys
from collections import Counter
from pathlib import Path

from tensilelite.Kintsugi.parameters import tunable_parameter

from . import bench_runner, cache_export, scoring, structure
from .graph import SCHEMA as GRAPH_SCHEMA
from .graph import summary_lines
from .queue import check_selection, prioritize, queued_edits, validate_report
from .schema import (
    SchemaError,
    atomic_write,
    decode,
    encode,
    report_digest,
    require,
    sha256,
    validate_candidates,
)


class MeasurementUnavailable(RuntimeError):
    """The benchmark could not start. A failure of an individual edit is not this error."""


class Parser(argparse.ArgumentParser):
    """Raise ValueError on a usage error, so main() reports it as invalid input (exit code 2)."""

    def error(self, message):
        raise ValueError(message)


def _positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _seconds(text):
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("expected a positive, finite number of seconds")
    return value


# Exit codes of ``space parity`` beyond success and invalid input (2).
PARITY_DISAGREES, PARITY_INCOMPLETE = 1, 3


def _targets(requests):
    targets = {}
    for request in requests:
        name, _, text = request.partition("=")
        if not name or not text:
            raise ValueError("--target expects NAME=VALUE")
        parameter = tunable_parameter(name)
        if name in targets:
            raise ValueError(f"duplicate --target for {name}")
        value = int(text)
        if not parameter.accepts(value):
            raise ValueError(f"{name} must be in {parameter.minimum}..{parameter.maximum}")
        targets[name] = value
    return targets


def _selection(requests, plan):
    """Return the sorted ``--edit`` selection, or None when none is given.

    Rejects a malformed, duplicate or unknown edit, so a typo cannot leave the queue empty.
    """
    if not requests:
        return None
    for request in requests:
        row, _, name = request.partition(":")
        if not row.isdecimal() or not name:
            raise ValueError("--edit expects ROW:NAME, for example 12:GlobalSplitU")
    if len(set(requests)) != len(requests):
        raise ValueError("duplicate --edit")
    selection = sorted(requests)
    try:
        check_selection(selection, plan["edits"])
    except SchemaError as error:
        raise ValueError(f"--edit: {error}") from None
    return selection


def _planning_options(parser):
    parser.add_argument("--logic", type=Path, required=True, help="logic YAML to plan")
    parser.add_argument(
        "--compute-units",
        type=_positive,
        metavar="N",
        help="CU count for automatic splits when the logic file has no CUCount",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="request one value per parameter (repeatable)",
    )


def _measurement_options(parser):
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="preview timings without running the bench or writing an overlay",
    )
    bench_runner.add_arguments(parser)


def arguments(argv):
    parser = Parser(
        prog="hipblaslt-kintsugi", description="Measure runtime edits without changing kernels."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, description):
        return commands.add_parser(
            name, help=description, description=description, allow_abbrev=False
        )

    candidates = command("candidates", "Plan edits for one TensileLite logic file.")
    structural = command(
        "structure", "Replay and forecast the values next to each structural parameter."
    )
    patch = command("patch", "Check a structural edit and write it as a logic patch.")
    predict = command("predict", "Predict the latency change for each edit.")
    priority = command("prioritize", "Build the measurement queue.")
    benchmark = command("benchmark", "Measure the queue or preview fixture timings.")
    export = command("export", "Replay measurements and export measured wins.")
    graph = command("graph", "Build the optimization graph of saved reports as JSON.")
    visualize = command("visualize", "Render the optimization graph as self-contained HTML.")
    run = command("run", "Plan, predict, prioritize, benchmark and export.")
    space = command("space", "Show the parameter space of a logic file: fields and witnesses.")
    # Listed for --help; main() hands "mcp" and its options to the server before parsing.
    command("mcp", "Serve the Kintsugi tools to an agent over the Model Context Protocol (stdio).")
    spaces = space.add_subparsers(dest="space_command", required=True)

    def space_command(name, description):
        return spaces.add_parser(
            name, help=description, description=description, allow_abbrev=False
        )

    space_catalog = space_command("catalog", "Print every field TensileLite knows, as JSON.")
    space_light = space_command(
        "light", "Print every value one stored kernel or one config permutation binds, as JSON."
    )
    space_region = space_command(
        "region", "Print the values an unexpanded tuning config requests, with counts, as JSON."
    )
    space_export = space_command(
        "export", "Write the offline page of logic files and a tuning config."
    )
    space_moves = space_command(
        "moves", "Ask the oracle the star of one kernel: its moves and every request's state."
    )
    space_slice = space_command(
        "slice", "Ask every combination of one to three fields, each as one pinned request."
    )
    space_why = space_command(
        "why", "Ask one request and print its state, the generator's message and its rules."
    )
    space_parity = space_command(
        "parity", "Replay sampled isolated answers by reloading whole logic files."
    )
    space_parity.add_argument(
        "--logic", type=Path, action="append", required=True, help="logic YAML (repeatable)"
    )
    space_parity.add_argument("--per-stratum", type=_positive, default=200, metavar="N")
    space_parity.add_argument("--per-type", type=_positive, default=2000, metavar="N")
    space_parity.add_argument(
        "--kernels", type=_positive, metavar="N", help="star at most N kernels per library type"
    )
    space_parity.add_argument(
        "--budget", type=_seconds, metavar="SECONDS", help="time limit per library type"
    )
    space_parity.add_argument("--seed", type=int, default=0, help="sampling seed")
    for stage in (space_moves, space_slice, space_why):
        stage.add_argument("--logic", type=Path, required=True, help="logic YAML to load")
        stage.add_argument(
            "--slot", type=int, required=True, metavar="N", help="solution slot in the logic file"
        )
    space_moves.add_argument("--field", metavar="P", help="ask only this field")
    space_moves.add_argument(
        "--complete",
        action="store_true",
        help="ask every other registered value of enumerated fields instead of the default "
        "probe set; without --field, skip bypass fields and non-neutral diagnostic values",
    )
    space_slice.add_argument(
        "--fields",
        required=True,
        metavar="P,Q",
        help="one to three comma-separated fields, the axes of the slice",
    )
    space_slice.add_argument(
        "--values",
        action="append",
        default=[],
        metavar="P=V1,V2",
        help="an axis's values as JSON, such as DepthU=32,64 (default: its registered domain)",
    )
    for stage in (space_moves, space_slice, space_why):
        stage.add_argument(
            "--parity-report",
            type=Path,
            metavar="FILE",
            help="hide the answers of every stratum this parity report found a disagreement in",
        )
    for stage in (space_slice, space_why):
        stage.add_argument(
            "--set",
            action="append",
            default=[],
            required=stage is space_why,
            metavar="P=VALUE",
            help="pin a value, written as JSON (true, 1, [2, 8]); repeatable",
        )
    space_evidence = space_command(
        "evidence", "Attach saved reports, plans, receipts and forecasts to the space, as JSON."
    )
    space_catalog.add_argument("--arch", required=True, help="architecture name, such as gfx942")
    space_light.add_argument("--logic", type=Path, help="logic YAML to load")
    space_light.add_argument(
        "--slot", type=int, metavar="N", help="solution slot in the logic file"
    )
    space_light.add_argument(
        "--row", type=int, metavar="R", help="exact row ordinal that selects the slot"
    )
    space_light.add_argument(
        "--permutation",
        type=int,
        action="append",
        metavar="N",
        help="permutation of the --config to light (exactly one)",
    )
    space_export.add_argument(
        "--logic", action="append", type=Path, default=[], help="logic YAML (repeatable)"
    )
    space_export.add_argument(
        "--permutation",
        type=int,
        action="append",
        default=[],
        metavar="N",
        help="permutation of the --config to derive as a witness (repeatable)",
    )
    for stage in (space_light, space_region, space_export):
        stage.add_argument(
            "--config", type=Path, required=stage is space_region, help="TensileLite tuning config"
        )
        stage.add_argument("--arch", help="architecture the --config is read for, such as gfx942")
        stage.add_argument(
            "--problem", type=int, metavar="N", help="index into BenchmarkProblems (default 0)"
        )
        stage.add_argument(
            "--group", type=int, metavar="N", help="size group of that problem (default 0)"
        )
    space_evidence.add_argument(
        "--logic", action="append", type=Path, required=True, help="logic YAML (repeatable)"
    )
    for stage in (space_export, space_evidence):
        _evidence_options(stage)
    space_export.add_argument("--output", type=Path, required=True, help="HTML file to write")
    space_export.add_argument(
        "--slot",
        type=int,
        metavar="N",
        help="kernel the page opens with, in the first section (a config's permutations come last)",
    )
    space_export.add_argument(
        "--no-rows",
        action="store_true",
        help="scoped export: leave the exact-row index out of the page",
    )
    space_export.add_argument(
        "--space-json", type=Path, help="also write the kintsugi.space/1 documents as JSON"
    )
    queries = (space_moves, space_slice, space_why, space_parity)
    for stage in (space_catalog, space_light, space_region, space_evidence, *queries):
        stage.add_argument("--output", type=Path, help="write the JSON document to this file")
    for stage in (space_catalog, space_light, space_region, space_export, space_evidence, *queries):
        stage.add_argument("--json", action="store_true", help="print the JSON document to stdout")

    for stage in (candidates, structural, predict, priority, benchmark, export, graph, run):
        stage.add_argument("--output", type=Path, help="write the JSON document to this file")
    for stage in (candidates, structural, patch, predict, priority, benchmark, export, graph, run):
        stage.add_argument("--json", action="store_true", help="print the JSON document to stdout")
    for stage in (candidates, run):
        _planning_options(stage)
    for stage in (structural, patch):
        stage.add_argument("--logic", type=Path, required=True, help="logic YAML to analyze")
    structural.add_argument(
        "--compute-units",
        type=_positive,
        metavar="N",
        help="CU count the forecast must model when the logic file has no CUCount",
    )
    structural.add_argument(
        "--no-forecast", action="store_true", help="replay only; do not ask the scorer"
    )
    patch.add_argument(
        "--solution", type=int, required=True, metavar="N", help="solution index in the logic file"
    )
    patch.add_argument(
        "--set",
        action="append",
        required=True,
        metavar="NAME=VALUE",
        help="structural parameter and its new value, as YAML (repeat to change several at once)",
    )
    target = patch.add_mutually_exclusive_group()
    target.add_argument("--output", type=Path, help="write the patched logic YAML to a new file")
    target.add_argument("--in-place", action="store_true", help="rewrite the logic file itself")
    patch.add_argument("--diff", type=Path, help="write the unified diff to this file")
    patch.add_argument(
        "--keep-uid",
        action="store_true",
        help="keep the solution's UID; by default the edited solution gets a new one",
    )
    for stage in (predict, priority):
        stage.add_argument("--candidates", type=Path, required=True, help="candidate plan JSON")
    for stage in (predict, structural, graph, visualize, run):
        scoring.add_arguments(stage)
    for stage in (priority, run):
        stage.add_argument("--include-additions", action="store_true", help="queue additions last")
        stage.add_argument(
            "--edit",
            action="append",
            default=[],
            metavar="ROW:NAME",
            help="queue only this exact row's edit of one parameter (repeatable)",
        )
    for stage in (priority, benchmark, run):
        stage.add_argument(
            "--limit", type=_positive, metavar="N", help="take the first N queued edits"
        )
    for stage in (export, graph, visualize):
        stage.add_argument(
            "--report", action="append", type=Path, required=True, help="report JSON (repeatable)"
        )
    for stage in (graph, visualize):
        stage.add_argument(
            "--logic",
            action="append",
            default=[],
            type=Path,
            help="logic YAML of a report: adds its stored kernel state and, by replaying its "
            "structural parameters, the compile-time tier (repeatable)",
        )
        stage.add_argument(
            "--structure",
            action="append",
            default=[],
            type=Path,
            help="saved structure plan of a --logic file, instead of replaying it (repeatable)",
        )
    for stage in (graph, visualize, run):
        stage.add_argument(
            "--no-structure",
            action="store_true",
            help="leave out the compile-time tier: no generator replay of structural parameters",
        )
    for stage in (visualize, run):
        stage.add_argument("--graph-json", type=Path, help="also write the graph as JSON")
    for stage in (export, run):
        stage.add_argument("--overlay", type=Path, help="write measured wins to a new cache CSV")
    priority.add_argument("--predictions", type=Path, required=True, help="predictions JSON")
    benchmark.add_argument("--report", required=True, type=Path, help="report from prioritize")
    run.add_argument("--html", type=Path, help="also write the optimization graph as HTML")
    visualize.add_argument("--output", type=Path, required=True, help="HTML file to write")
    for stage in (graph, visualize):
        stage.add_argument("--title", help="graph title")
    for stage in (benchmark, run):
        _measurement_options(stage)
    args = parser.parse_args(argv)
    if args.command in ("benchmark", "run") and args.dry_run and args.fixture is None:
        args.fixture = Path(__file__).parent / "fixtures" / "mock_timings.json"
    return args


def _read(path):
    try:
        return decode(path.read_bytes())
    except SchemaError as error:
        raise SchemaError(f"{path}: {error}") from error
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _plan(args):
    targets = _targets(args.target)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from tensilelite.Kintsugi import plan_candidates

            plan = plan_candidates(
                args.logic, compute_units=args.compute_units, targets=targets or None
            )
    except ImportError as error:
        raise ValueError(f"Planning requires the TensileLite Python package: {error}") from error
    except (Exception, SystemExit) as error:
        raise ValueError(f"{args.logic}: {error}") from error
    validate_candidates(plan)
    require(
        sha256(args.logic.read_bytes()) == plan["source"]["logic_sha256"], "logic hash mismatch"
    )
    return plan


def _benchmark(args, report, plan):
    require(not report["measurements"] and not report["exported"], "expected an unmeasured queue")
    if args.limit is not None:
        report["limit"] = min(args.limit, report["limit"] or args.limit)
        report["queue"] = report["queue"][: args.limit]
    queue = queued_edits(report)
    report["noise_floor_pct"] = args.noise_floor_pct
    report["verifier"] = "fixture" if args.fixture else "bench"
    if queue or args.fixture:
        try:
            report["measurements"], report["environment"] = bench_runner.run(args, queue, plan=plan)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            if args.fixture or isinstance(error, SchemaError):
                raise
            raise MeasurementUnavailable(str(error)) from error
    if args.command == "run" and not args.fixture:
        return cache_export.prepare_export([report])
    cache_export.checked_measurements(report)
    return 0


def _reports(paths, sources=None):
    """Read reports in order. ``sources`` receives the file each one came from."""
    reports = []
    for path in paths:
        data = _read(path)
        for report in data if isinstance(data, list) else [data]:
            validate_report(report)
            reports.append(report)
            if sources is not None:
                sources.append(path)
    require(reports, "expected a report")
    return reports


def _checked_reports(paths):
    """Replay saved measurements before drawing any conclusion from them."""
    sources = []
    reports = _reports(paths, sources)
    for report in reports:
        if report["exported"]:
            cache_export.verified_rows(report)
        elif report["measurements"]:
            cache_export.checked_measurements(report)
    return reports, sources


def _forecast(plan, args, logic, compute_units):
    """Ask the scorer about the structural edits. Without a scorer the plan says it was not asked."""
    scorer = scoring.OrigamiScorer(
        args.scorer, args.backend, scoring.checkout(Path(logic).resolve().parent)
    )
    try:
        structure.score(plan, scorer, compute_units)
    except SchemaError:
        raise
    except (OSError, ValueError) as error:
        plan["predictions"] = None
        plan["prediction_note"] = f"The scorer gave no forecast: {error}"
        print(f"hipblaslt-kintsugi: {plan['prediction_note']}", file=sys.stderr)


def _structures(args, reports):
    """One structure plan per logic file, either saved or replayed and forecast here."""
    if args.no_structure:
        require(
            not getattr(args, "structure", []), "--structure and --no-structure exclude each other"
        )
        return []
    plans = []
    for path in getattr(args, "structure", []):
        plan = _read(path)
        try:
            structure.validate(plan)
        except SchemaError as error:
            raise SchemaError(f"{path}: {error}") from error
        plans.append(plan)
    saved = {plan["source"]["logic_sha256"] for plan in plans}
    units = {report["source"]["logic_sha256"]: report["compute_units"] for report in reports}
    for logic in args.logic if isinstance(args.logic, list) else [args.logic]:
        digest = sha256(logic.read_bytes())
        if digest in saved or digest not in units:
            continue
        try:
            plan = structure.plan(logic)
        except structure.GeneratorUnavailable as error:
            # An installation without the generator still draws the runtime tier.
            print(
                f"hipblaslt-kintsugi: compile-time tier left out. {error}. "
                "Pass --structure FILE to add a saved plan.",
                file=sys.stderr,
            )
            continue
        _forecast(plan, args, logic, units[digest])
        plans.append(plan)
    return plans


def _graphs(reports, sources, logic_files, title=None, structures=()):
    from .graph import build_graphs

    graphs = build_graphs(
        reports,
        logic_files=logic_files,
        structures=structures,
        report_paths=sources,
        title=title,
    )
    return graphs[0] if len(graphs) == 1 else graphs


def _settings(requests):
    """NAME=VALUE pairs of a structural edit, with each value read as YAML."""
    from .logic_patch import parse

    edits = {}
    for request in requests:
        name, _, text = request.partition("=")
        if not name or not text:
            raise ValueError("--set expects NAME=VALUE, for example PrefetchLocalRead=2")
        if name in edits:
            raise ValueError(f"duplicate --set for {name}")
        edits[name] = parse(text.encode("utf-8"))
    return edits


def _patch(args):
    """Check a structural edit with the generator and write the patched logic and diff.

    Returns the verdict and the exit code, 0 for a legal edit and 3 for a refused one.
    """
    from .logic_patch import LogicText, new_uid, uid_operation, unified_diff

    edits = _settings(args.set)
    require(not (args.in_place and args.output), "--output and --in-place exclude each other")
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from tensilelite.Kintsugi import check_patched, evaluate_edit

            verdict = evaluate_edit(args.logic, args.solution, edits)
    except ImportError as error:
        raise ValueError(
            f"A structural edit requires the TensileLite generator: {error}"
        ) from error
    except (Exception, SystemExit) as error:
        raise ValueError(f"{args.logic}: {error}") from error
    verdict["patch"] = None
    if not verdict["legal"]:
        return dict(verdict, exit_code=3), 3

    data = args.logic.read_bytes()
    require(sha256(data) == verdict["source"]["logic_sha256"], "logic hash mismatch")
    logic = LogicText(data)
    slot = args.solution
    after = {key: pair[1] for key, pair in verdict["changes"].items()}
    extra, uid = [], None
    if not args.keep_uid and "SolutionUID" in logic.entries[slot]:
        uid = new_uid(logic)
        extra.append(uid_operation(logic, slot, uid))
    patched, operations = logic.patched(slot, after, verdict["removed"], extra)
    # Library creation must derive what the verdict promised, namely the requested values,
    # the companions it derives again and every quantity that changes with them.
    derived = {
        name: pair[1] for name, pair in [*verdict["edits"].items(), *verdict["closure"].items()]
    }
    derived.update(verdict["quantities"])
    try:
        with contextlib.redirect_stdout(sys.stderr):
            check_patched(patched, slot, derived)
    except (Exception, SystemExit) as error:
        raise SchemaError(f"TensileLite does not derive the patched logic: {error}") from error
    diff = unified_diff(
        verdict["source"]["logic_file"], logic.lines, operations, newline=logic.newline
    )
    verdict["patch"] = {
        "lines_changed": sum(count + len(added) for _, count, added in operations),
        "solution_uid": uid,
        "patched_sha256": sha256(patched),
        "diff": diff,
        "verified": "TensileLite loads the patched logic and derives these values and quantities",
    }
    if args.diff is not None:
        atomic_write(args.diff, diff.encode("utf-8"), overwrite=True)
    if args.in_place:
        atomic_write(args.logic, patched, overwrite=True)
    elif args.output is not None:
        atomic_write(args.output, patched, overwrite=True)
    return dict(verdict, exit_code=0), 0


def _patch_summary(verdict, args):
    """What the generator decided and, for a legal edit, what to do with the patch."""
    changes = ", ".join(
        f"{name} {before!r} -> {after!r}" for name, (before, after) in verdict["edits"].items()
    )
    where = f"solution {verdict['solution_index']} ({verdict['solution_id']})"
    if not verdict["legal"]:
        return [f"{where}: {changes} is refused: " + "; ".join(verdict["reject_reasons"])]
    patch = verdict["patch"]
    kernel = "a new kernel" if verdict["kernel_changed"] else "the same kernel binary"
    lines = [
        f"{where}: {changes} is legal; the rebuild produces {kernel}; "
        f"{len(verdict['changes'])} stored fields change"
    ]
    for key, (before, after) in verdict["closure"].items():
        lines.append(f"  with {key} {before!r} -> {after!r}, which TensileLite derives again")
    if patch["solution_uid"]:
        lines.append(
            f"  new SolutionUID {patch['solution_uid']}: the kernel is no longer the one any overlay measured"
        )
    if args.in_place:
        lines.append(f"  rewrote {args.logic}")
    elif args.output is not None:
        lines.append(f"  wrote {args.output}")
    if args.diff is not None:
        lines.append(
            f"  wrote {args.diff}; apply it from the repository root with: git apply {args.diff}"
        )
    return lines


def _render(graphs, html, graph_json):
    if graph_json is not None:
        atomic_write(graph_json, encode(graphs), overwrite=True)
    if html is not None:
        from .graph_html import render_html

        atomic_write(html, render_html(graphs).encode("utf-8"), overwrite=True)


def _check_options(args):
    names = ("output", "overlay", "html", "graph_json", "diff", "space_json")
    outputs = [getattr(args, name, None) for name in names]
    paths = [path.resolve() for path in outputs if path is not None]
    if len(paths) != len(set(paths)):
        raise ValueError("output, overlay, HTML, graph and diff destinations must be different")
    for name in (
        "logic",
        "config",
        "structure",
        "candidates",
        "predictions",
        "report",
        "fixture",
        "receipt",
        "query",
    ):
        source = getattr(args, name, None)
        for path in source if isinstance(source, list) else [source]:
            if path is not None and path.resolve() in paths:
                raise ValueError(f"cannot overwrite --{name.replace('_', '-')} input {path}")


def _evidence_options(stage):
    stage.add_argument(
        "--report",
        action="append",
        default=[],
        type=Path,
        help="saved report: its edits, refusals, forecasts and measurements (repeatable)",
    )
    stage.add_argument(
        "--structure",
        action="append",
        default=[],
        type=Path,
        help="saved structure plan: its compile-time moves and refusals (repeatable)",
    )
    stage.add_argument(
        "--receipt",
        action="append",
        default=[],
        type=Path,
        help="runtime receipt of an edit an attached report names (repeatable)",
    )
    stage.add_argument(
        "--query",
        action="append",
        default=[],
        type=Path,
        help="saved oracle query (space moves, slice or why) to include, as JSON (repeatable)",
    )
    stage.add_argument(
        "--reads",
        action="store_true",
        help="attach what each kernel's returned state copy read during its derivation",
    )
    stage.add_argument(
        "--score-origami",
        action="store_true",
        help="forecast comparisons of the first file's kernels with Origami",
    )
    stage.add_argument(
        "--origami",
        metavar="DIR",
        help="directory of the native Origami scorer module (default: beside origami-score)",
    )
    stage.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="BASE:TRIAL[:ROW]",
        help="ordered comparison of two slots of the first file to forecast (repeatable)",
    )


def _usage(condition, message):
    if not condition:
        raise ValueError(message)


def _space_sources(args):
    """Check that a space command names what it reads, and return its logic files and config."""
    logic = getattr(args, "logic", None)
    logic = logic if isinstance(logic, list) else [logic] if logic else []
    config = getattr(args, "config", None)
    if config is None:
        # A selector is present when given at all, whatever its value. 0 is a selector.
        for name in ("permutation", "arch", "problem", "group"):
            _usage(
                getattr(args, name, None) in (None, []),
                f"--{name} selects in a --config, and none is given",
            )
    if args.space_command == "light":
        _usage((args.logic is None) != (config is None), "give either --logic or --config")
        _usage(
            config is None or args.slot is None,
            "--slot selects a stored kernel; a config selects --permutation",
        )
        _usage(args.logic is None or args.slot is not None, "light --logic needs --slot")
        _usage(
            config is None or len(args.permutation or []) == 1,
            "light --config needs exactly one --permutation",
        )
        _usage(config is None or args.row is None, "a config permutation has no exact rows")
    if args.space_command == "export":
        _usage(logic or config is not None, "export needs --logic, --config or both")
    _usage(
        config is None or args.arch,
        "--config needs --arch: a tuning config is read for one architecture",
    )
    return logic, config


def _space_config(args, permutations):
    from tensilelite.Kintsugi.space.config import activate_config

    return activate_config(
        args.config,
        arch=args.arch,
        problem=0 if args.problem is None else args.problem,
        group=0 if args.group is None else args.group,
        permutations=permutations,
    )


def _space_file(section):
    """One section of an export, as the summary reports it."""
    source = section["source"]
    if section["profile"] == "benchmark-config":
        from tensilelite.Kintsugi.space.schema import slot_states

        states = slot_states(section)
        return {
            "config_file": source["config_file"],
            "config_sha256": source["config_sha256"],
            "problem": source["problem"],
            "group": source["group"],
            "permutations": section["region"]["permutations"],
            "attempted": section["slots"],
            "accepted": states.count("accepted"),
            "states": {state: states.count(state) for state in sorted(set(states))},
        }
    return {
        "logic_file": source["logic_file"],
        "logic_sha256": source["logic_sha256"],
        "kernels": section["slots"],
        "unchecked": len(section["unchecked"]),
        "rows": section["rows"]["count"],
        "row_state": section["rows"]["state"],
    }


def _space(args):
    """Run a ``space`` subcommand; return its JSON document and exit code.

    ``export`` writes the HTML page and returns a summary. Evidence attaches only when asked for.
    """
    if args.space_command != "catalog":
        logic, config = _space_sources(args)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from tensilelite.Kintsugi.space import schema as contract

            from . import space_html
            from .space import collect

            if args.space_command == "catalog":
                from tensilelite.Kintsugi.space.catalog import build_catalog

                return build_catalog(args.arch), 0
            if args.space_command in ("moves", "slice", "why"):
                from tensilelite.Kintsugi.space.query import run

                fields = getattr(args, "fields", None)
                names = [name.strip() for name in fields.split(",")] if fields else None
                if names is not None and (not all(names) or len(set(names)) != len(names)):
                    raise ValueError(f"--fields names a field twice or names none: {fields!r}")
                record = run(
                    args.space_command,
                    args.logic,
                    args.slot,
                    field=getattr(args, "field", None),
                    complete=getattr(args, "complete", False),
                    fields=names,
                    values=getattr(args, "values", None),
                    assignments=getattr(args, "set", None),
                    parity_report=args.parity_report,
                )
                return record, 0
            if args.space_command == "parity":
                from tensilelite.Kintsugi.space.parity import sweep

                report = sweep(
                    args.logic,
                    per_stratum=args.per_stratum,
                    per_type=args.per_type,
                    seed=args.seed,
                    kernels=args.kernels,
                    budget=args.budget,
                    progress=lambda text: print(text, file=sys.stderr, flush=True),
                )
                report["schema"] = "kintsugi.space-parity/1"
                gate = report["gate"]
                if gate["disagreements"]:
                    return report, PARITY_DISAGREES
                return report, 0 if gate["complete"] else PARITY_INCOMPLETE
            if args.space_command == "region":
                return contract.region(_space_config(args, [])), 0
            if args.space_command == "light" and config is not None:
                return contract.light(_space_config(args, args.permutation), 0), 0
            from tensilelite.Kintsugi.space.activate import activate_files

            documents = activate_files(logic) if logic else []
            if args.space_command == "light":
                return contract.light(documents[0], args.slot, args.row), 0
            documents, decisions = _space_evidence(documents, logic, args)
            if args.space_command == "evidence":
                return (documents[0] if len(documents) == 1 else documents), 0
            if config is not None:
                documents.append(_space_config(args, args.permutation))
    except ImportError as error:
        raise ValueError(
            f"The parameter space requires the TensileLite generator: {error}"
        ) from error
    except SchemaError:
        raise
    except (Exception, SystemExit) as error:
        source = getattr(args, "logic", None) or getattr(args, "config", None) or args.arch
        raise ValueError(f"{source}: {error}") from error
    page = space_html.render_space(documents, rows=not args.no_rows, select=args.slot)
    data = page.encode("utf-8")
    atomic_write(args.output, data, overwrite=True)
    if args.space_json is not None:
        atomic_write(args.space_json, encode(documents), overwrite=True)
    sections = [section for document in documents for section in document["witnesses"]]
    summary = {
        "schema": "kintsugi.space-export/1",
        "output": str(args.output),
        "bytes": len(data),
        "target_bytes": space_html.TARGET_BYTES,
        "cap_bytes": space_html.CAP_BYTES,
        "rows_embedded": not args.no_rows,
        "files": [_space_file(section) for section in sections],
    }
    if any(document["evidence"] for document in documents) or decisions:
        summary.update(evidence=collect.counts(documents), origami=decisions)
    return summary, 0


def _space_evidence(documents, logic, args):
    """Attach what the options ask for; without any option the documents are unchanged."""
    from .space import collect

    if (args.compare or args.origami) and not args.score_origami:
        raise ValueError("--compare and --origami take effect only with --score-origami")
    wanted = collect.Requests(
        queries=args.query,
        reports=args.report,
        structures=args.structure,
        receipts=args.receipt,
        reads=args.reads,
        score=args.score_origami,
        origami=args.origami,
        compare=[collect.parse_compare(text) for text in args.compare],
        slot=getattr(args, "slot", None) or 0,
    )
    plain = not (wanted.reports or wanted.structures or wanted.receipts or wanted.queries)
    if plain and not (wanted.reads or wanted.score):
        return documents, []
    if not logic:
        raise ValueError("evidence attaches to the kernels of logic files: give --logic")
    return collect.attach_all(documents, logic, wanted), wanted.decisions


def execute(args):
    """Run the parsed command; return its JSON payload (None for visualize) and exit code."""
    _check_options(args)
    if args.command == "space":
        return _space(args)
    if args.command in ("graph", "visualize"):
        reports, sources = _checked_reports(args.report)
        require(args.logic or not args.structure, "--structure needs the --logic file it plans")
        plans = _structures(args, reports)
        graphs = _graphs(reports, sources, args.logic, args.title, plans)
        if args.command == "graph":
            return graphs, 0
        _render(graphs, args.output, args.graph_json)
        return None, 0
    if args.command == "candidates":
        return _plan(args), 0
    if args.command == "structure":
        plan = structure.plan(args.logic)
        if not args.no_forecast:
            _forecast(plan, args, args.logic, args.compute_units)
        return plan, 0
    if args.command == "patch":
        return _patch(args)
    if args.command == "predict":
        plan = _read(args.candidates)
        validate_candidates(plan)
        return scoring.scorer(args).predict(plan), 0
    if args.command == "export":
        reports = _reports(args.report)
        code = cache_export.prepare_export(reports)
    elif args.command == "benchmark":
        report = _read(args.report)
        plan = validate_report(report)
        reports = [report]
        code = _benchmark(args, report, plan)
    else:
        plan = _plan(args) if args.command == "run" else _read(args.candidates)
        predictions = (
            scoring.scorer(args).predict(plan) if args.command == "run" else _read(args.predictions)
        )
        report = prioritize(
            plan,
            predictions,
            include_additions=args.include_additions,
            limit=args.limit,
            selection=_selection(args.edit, plan),
        )
        reports = [report]
        code = _benchmark(args, report, plan) if args.command == "run" else 0
    for report in reports:
        report["exit_code"] = code
        report["report_sha256"] = report_digest(report)
    return reports[0] if len(reports) == 1 else reports, code


def _count(number, noun, plural=None):
    label = noun if number == 1 else plural or noun + "s"
    return f"{number} {label}"


def _report_summary(report):
    records = report["measurements"]
    counts = Counter(record["decision"] for record in records)
    unstable = sum(1 for row in records if row["decision"] == "unresolved" and row["detail"])
    unresolved = f"{counts['unresolved']} unresolved"
    if unstable:
        unresolved += f" ({unstable} unstable)"
    relaunches = sum(record.get("relaunches", 0) for record in records)
    retries = f"; {_count(relaunches, 'relaunch', 'relaunches')}" if relaunches else ""
    stage = (
        _count(len(records), "fixture preview")
        if report.get("verifier") == "fixture"
        else f"measured {len(records)}"
    )
    return (
        f"{_count(len(report['candidates']), 'candidate')}, {len(report['queue'])} queued; {stage}: "
        f"{_count(counts['win'], 'win')}, {_count(counts['loss'], 'loss', 'losses')}, "
        f"{unresolved}, {counts['skipped']} skipped, "
        f"{_count(counts['error'], 'error')}; {_count(len(report['exported']), 'overlay row')}{retries}"
    )


def _parity_summary(report):
    """One line per library type, then whether the gate passed and every shortfall."""
    lines = []
    for library_type, entry in sorted(report["types"].items()):
        lines.append(
            f"{library_type}: {entry['checked']} reloads checked ({entry['refused']} refusals), "
            f"{entry['disagree']} disagreeing, {entry['indeterminate']} indeterminate, "
            f"{_count(entry['kernels'], 'kernel')} starred"
        )
    gate = report["gate"]
    verdict = "passed" if gate["passed"] else "complete" if gate["complete"] else "incomplete"
    lines.append(
        f"gate {verdict}: {gate['disagreements']} disagreements, "
        f"{_count(len(gate['shortfalls']), 'shortfall')}"
    )
    for item in gate["shortfalls"]:
        where = item.get("stratum") or item.get("type")
        lines.append(f"  {where}: {item['checked']} of {item['target']} ({item['reason']})")
    for stratum in report["quarantine"]:
        lines.append(f"  quarantined: {stratum}")
    return lines


def _space_summary(document):
    if document["schema"] == "kintsugi.space-parity/1":
        return _parity_summary(document)
    if document["schema"] == "kintsugi.space-export/1":
        lines = [f"wrote {document['output']} ({document['bytes'] / 1e6:.2f} MB)"]
        for entry in document["files"]:
            if "config_file" in entry:
                states = ", ".join(f"{count} {state}" for state, count in entry["states"].items())
                lines.append(
                    f"  {entry['config_file']} problem {entry['problem']} group {entry['group']}: "
                    f"region of {_count(entry['permutations'], 'permutation')}, "
                    f"{_count(entry['attempted'], 'permutation')} derived, "
                    f"{_count(entry['accepted'], 'accepted witness', 'accepted witnesses')}"
                    + (f" ({states})" if states else "")
                )
                continue
            lines.append(
                f"  {entry['logic_file']}: {_count(entry['kernels'], 'kernel')}, "
                f"{entry['unchecked']} unchecked, {_count(entry['rows'], 'row')} ({entry['row_state']})"
            )
        for counted in document.get("evidence", []):
            lines.append(f"  evidence: {_evidence_line(counted)}")
        return lines
    if document.get("kind") in ("moves", "slice", "why"):
        return _query_summary(document)
    if "witnesses" in document and "evidence" in document:
        from tensilelite.Kintsugi.space.evidence import summary

        sources = ", ".join(section["source"]["logic_file"] for section in document["witnesses"])
        return [f"{sources}: {_evidence_line(summary(document))}"]
    if document.get("kind") == "region":
        groups = document["groups"]
        return [
            f"{document['source']['config_file']}: region of "
            f"{_count(document['permutations'], 'permutation')} over "
            f"{_count(len(document['fields']), 'field')}, {len(document['free'])} free, "
            f"{_count(len(groups), 'group')} kept joint; a region has counts and no line"
        ]
    if document.get("kind") == "light":
        witness = document["witness"]
        differs = sum(1 for cell in document["fields"] if cell.get("differs"))
        state = "unchecked" if witness["unchecked"] else witness["state"]
        if witness["profile"] == "benchmark-config":
            cause = witness["refused"] or witness.get("indeterminate") or witness["unchecked"]
            fields = document["fields"]
            asked = sum(1 for cell in fields if "requested" in cell)
            bound = sum(1 for cell in fields if "effective" in cell and cell["origin"] != "context")
            return [
                f"permutation {witness['permutation']}: {state}, "
                f"{_count(asked, 'field')} requested, {_count(bound, 'effective binding')}"
                + (f"; {cause}" if cause else "")
            ]
        return [
            f"slot {witness['slot']}: {state}, {len(document['fields'])} fields bound, "
            f"{differs} requested values differ from the effective ones, "
            f"{_count(witness['rows'], 'row')}"
        ]
    lanes = sum(1 for lane in document["lanes"] if lane["fields"])
    return [
        f"{document['arch']}: {_count(len(document['fields']), 'field')} in {lanes} lanes, "
        f"{_count(len(document['rules']), 'rule')}"
    ]


def _states(counts):
    return ", ".join(f"{counts[state]} {state}" for state in counts if counts[state])


def _query_summary(document):
    """One line per query, then the refusals, rules and closures a reader acts on."""
    base = document["base"]
    where = f"slot {base['slot']}"
    if document["kind"] == "moves":
        fixed = sum(1 for move in document["moves"] if move["mode"] == "fixed")
        lines = [
            f"{where}: {_count(len(document['requests']), 'request')} ({_states(document['counts'])}); "
            f"{_count(fixed, 'move')} with every other input held, "
            f"{document['released']} more with companions released ({document['scope']})"
        ]
        for move in document["moves"]:
            if move["mode"] == "released":
                asked = ", ".join(f"{name} = {value}" for name, value in move["request"].items())
                closure = ", ".join(
                    f"{name} {pair[0]} -> {pair[1]}" for name, pair in move["closure"].items()
                )
                lines.append(f"  released: {asked} with {closure}")
        return lines
    if document["kind"] == "slice":
        axes = " x ".join(f"{axis['field']} ({len(axis['values'])})" for axis in document["axes"])
        closed = "closed" if document["closed"] else "open: a refused cell is not refuted"
        return [
            f"{where}: {axes}: {document['tested']} cells, {_states(document['counts'])}; {closed}"
        ]
    asked = ", ".join(f"{name} = {value}" for name, value in document["request"].items())
    lines = [f"{where}: {asked} is {document['state']} ({document['scope']})"]
    for reason in document["reasons"]:
        lines.append(f"  {reason}")
    for entry in document["rules"]:
        for rule in entry["rules"]:
            lines.append(f"  rule: {rule['module']}:{rule['line']} in {rule['function']}")
    released = document.get("released")
    if released and released["state"] == "accepted":
        closure = ", ".join(
            f"{name} {pair[0]} -> {pair[1]}" for name, pair in released["closure"].items()
        )
        lines.append(f"  accepted with companions released: {closure}")
    support = document["support"]["witnesses"]
    lines.append(
        f"  {_count(support, 'stored witness', 'stored witnesses')} of the file bind these values"
    )
    return lines


def _evidence_line(counted):
    kinds = ", ".join(f"{count} {kind}" for kind, count in sorted(counted["kinds"].items()))
    line = f"{_count(counted['records'], 'evidence record')}" + (f" ({kinds})" if kinds else "")
    if counted["forecasts"]:
        line += "; forecasts " + ", ".join(
            f"{count} {status}" for status, count in sorted(counted["forecasts"].items())
        )
    return line


def _summary(payload):
    for document in payload if isinstance(payload, list) else [payload]:
        if str(document.get("schema", "")).startswith("kintsugi.space"):
            print("\n".join(_space_summary(document)))
        elif document.get("schema") == GRAPH_SCHEMA:
            print("\n".join(summary_lines(document)))
        elif document.get("schema") == structure.SCHEMA:
            print(structure.summary(document))
        elif "edits" in document:
            print(
                f"{_count(len(document['edits']), 'candidate')}, {len(document['unresolved'])} unresolved"
            )
        elif "predictions" in document:
            print(_count(len(document["predictions"]), "prediction"))
        else:
            print(_report_summary(document))
            for record in document["measurements"]:
                if record["decision"] == "error":
                    print(f"{record['edit_id']}: {record['detail']}", file=sys.stderr)


def main(argv=None):
    """Run the command line and return its exit code.

    Errors exit with 2 (invalid input), 4 (the benchmark could not start) or 5 (a schema check
    failed); ``--json`` then prints the error as a ``kintsugi.report/1`` document.
    """
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["mcp"]:
        from .mcp.server import main as serve

        return serve(argv[1:])
    try:
        args = arguments(argv)
        payload, code = execute(args)
        if payload is not None and args.command == "patch":
            if args.json:
                sys.stdout.buffer.write(encode(payload))
            else:
                silent = payload["legal"] and not (args.diff or args.output or args.in_place)
                if silent:  # no destination was given, so the diff is the output
                    sys.stdout.write(payload["patch"]["diff"])
                print(
                    "\n".join(_patch_summary(payload, args)),
                    file=sys.stderr if silent else sys.stdout,
                )
        elif payload is not None:
            data = encode(payload)
            if args.output and getattr(args, "space_command", None) != "export":
                atomic_write(args.output, data, overwrite=True)
            if code == 0 and getattr(args, "overlay", None):
                reports = payload if isinstance(payload, list) else [payload]
                cache_export.write_overlay(args.overlay, reports)
            if args.command == "run" and (args.html or args.graph_json):
                # Draw the graph last, so a saved report never depends on rendering it.
                graphs = _graphs(
                    [payload], [args.output], [args.logic], structures=_structures(args, [payload])
                )
                _render(graphs, args.html, args.graph_json)
            if args.json:
                sys.stdout.buffer.write(data)
            else:
                _summary(payload)
        return code
    except (ValueError, OSError, ImportError, RuntimeError, subprocess.SubprocessError) as error:
        if isinstance(error, SchemaError):
            code = 5
        elif isinstance(error, MeasurementUnavailable):
            code = 4
        else:
            code = 2
        if "--json" in argv:
            sys.stdout.buffer.write(
                encode(dict(schema="kintsugi.report/1", exit_code=code, error=str(error)))
            )
        else:
            print(f"hipblaslt-kintsugi: {error}", file=sys.stderr)
        return code
