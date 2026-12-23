# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``python -m benchmarks.common.conv_health``: collect, diff, changed, bless, alloc-check.

Run from ``rocke/library`` with ``PYTHONPATH=../platform/python:.``::

    collect [--arch A] [--direction D] [--filter S] [--ids FILE] [--ir-only] -o report.json
    diff BASE.json HEAD.json [--format md|json] [--fail-on regression]
    diff --base REF [--head REF] [--changed-only] [--format md|json] [--keep DIR]
         [--json FILE] [--touched FILE]
    changed --base REF [--head REF] [-o ids.txt]
    bless [--report R.json | selection] [--reason TEXT]
    alloc-check [--arch A] [--direction D] [--filter S] [--ids FILE] [-j N] [-o report.json]
    alloc-check --ll KERNEL.ll [--arch A] [--kernel NAME]
    alloc-check --validate [selection] [-j N] [--miscompiled FIXTURE.ll] [--record --reason TEXT]

``diff`` exits 1 when a finding named by ``--fail-on`` exists (default: the
regressions: build failed, compiler cannot build, new spill, spills grew,
scratch grew, occupancy down). ``--json FILE`` writes the findings as JSON
as well (beside the ``--format`` output); with ``--changed-only``,
``--touched FILE`` writes the ids ``changed`` would print (IR changed or
added), so one run gives a runner both the findings and the instances to
re-check. ``bless`` prints every budget it adds, raises,
lowers or drops, and writes nothing that adds or raises one without
``--reason``. ``alloc-check`` (:mod:`.allocation`) asks whether the loaded
compiler reloads from each scalar spill slot only what it stored there, per
kernel of each instance's launch plan: it exits 1 when a kernel is
miscompiled, 2 when it has no verdict to give (a kernel that is not
checkable, or a compiler the check is not validated on, which it says first)
and 0 otherwise.

A command that compiles (``collect`` and ``bless`` without a report, ``diff``
of two revisions) reads each code object with ``llvm-objdump`` and
``llvm-readelf``. Not on PATH, they are looked for where they predictably are
(beside the loaded COMGR, ``$ROCM_PATH``, ``/opt/rocm``) and used from there;
found nowhere, the command stops before any work and says so (exit status 2).
Progress lines (``conv_health: 200/3216``) go to stderr on a terminal, or
with ``--progress``.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from . import allocation as alloc_mod
from . import changed as changed_mod
from . import collect as collect_mod
from . import diff as diff_mod
from . import rules


def _collect_from_args(args, *, ir_only: bool) -> dict:
    return collect_mod.collect(
        arch=args.arch,
        direction=args.direction,
        substring=args.substring,
        ids=collect_mod.read_ids(args.ids) if args.ids else None,
        ir_only=ir_only,
        workers=args.jobs,
        timings=getattr(args, "timings", False),
        progress=collect_mod._progress,
    )


def _cmd_collect(args) -> int:
    report = _collect_from_args(args, ir_only=args.ir_only)
    collect_mod.write_report(report, args.output)
    c = report["counts"]
    print(
        f"conv_health: {c['instances']} instances: {c['ok']} ok, {c['failed']} failed, "
        f"{c['compiler_cannot_build']} the compiler cannot build",
        file=sys.stderr,
    )
    return 0


def _print_findings(base, head, findings, args, title: str = "") -> int:
    if args.format == "json":
        text = diff_mod.to_json(base, head, findings)
    else:
        text = diff_mod.to_markdown(base, head, findings, title=title)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if getattr(args, "json_output", None):
        Path(args.json_output).write_text(
            diff_mod.to_json(base, head, findings), encoding="utf-8"
        )
    bad = diff_mod.failing(findings, diff_mod.fail_set(args.fail_on))
    if bad:
        print(
            f"conv_health diff: {len(bad)} finding(s) named by --fail-on {args.fail_on}",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_diff(args) -> int:
    diff_mod.fail_set(args.fail_on)  # refuse a bad --fail-on before any work
    if args.touched and not args.changed_only:
        print("diff: --touched needs --changed-only", file=sys.stderr)
        return 2
    if args.base_ref is None:
        if len(args.reports) != 2:
            print("diff: give BASE.json HEAD.json, or --base REF", file=sys.stderr)
            return 2
        base = collect_mod.read_report(args.reports[0])
        head = collect_mod.read_report(args.reports[1])
        return _print_findings(base, head, diff_mod.compare(base, head), args)
    with tempfile.TemporaryDirectory(prefix="conv_health_") as tmp:
        work = Path(args.keep) if args.keep else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        base_ids = head_ids = None
        if args.changed_only:
            b_ir, h_ir = changed_mod.ir_reports(
                args.base_ref, args.head_ref, work=work, jobs=args.jobs
            )
            moved = changed_mod.compare_ir(b_ir, h_ir)
            print(
                f"conv_health: IR changed in {len(moved.changed)}, added {len(moved.added)}, "
                f"removed {len(moved.removed)}, unchanged {moved.unchanged}",
                file=sys.stderr,
            )
            base_ids = list(moved.changed + moved.removed)
            head_ids = list(moved.changed + moved.added)
            if args.touched:
                Path(args.touched).write_text(
                    "".join(f"{i}\n" for i in moved.touched), encoding="utf-8"
                )
        base, head = changed_mod.full_reports(
            args.base_ref,
            args.head_ref,
            work=work,
            base_ids=base_ids,
            head_ids=head_ids,
            jobs=args.jobs,
        )
        title = f"{args.base_ref} -> {args.head_ref or 'working tree'}"
        return _print_findings(base, head, diff_mod.compare(base, head), args, title)


def _cmd_changed(args) -> int:
    with tempfile.TemporaryDirectory(prefix="conv_health_") as tmp:
        work = Path(args.keep) if args.keep else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        b_ir, h_ir = changed_mod.ir_reports(
            args.base_ref, args.head_ref, work=work, jobs=args.jobs
        )
    moved = changed_mod.compare_ir(b_ir, h_ir)
    text = "".join(f"{i}\n" for i in moved.touched)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    print(
        f"conv_health changed: {len(moved.changed)} changed, {len(moved.added)} added, "
        f"{len(moved.removed)} removed, {moved.unchanged} unchanged",
        file=sys.stderr,
    )
    for i in moved.removed:
        print(f"removed: {i}", file=sys.stderr)
    return 0


def _cmd_bless(args) -> int:
    if args.report:
        report = collect_mod.read_report(args.report)
    else:
        report = _collect_from_args(args, ir_only=False)
    path = Path(args.budgets)
    doc = rules.load_budgets(path)
    key, changes, refused = rules.bless_changes(report, doc, any_build=args.any_build)
    for inst_id in refused:
        print(
            f"refused       {inst_id}: it does not build ({report['instances'][inst_id].get('error')})"
        )
    if not changes:
        print(f"bless: the budgets of {key} already match the report")
        return 1 if refused else 0
    print(f"bless: {len(changes)} change(s) to the budgets of {key} in {path.name}:")
    for ch in changes:
        print("  " + ch.describe())
    needs = [ch for ch in changes if ch.needs_reason]
    if needs and not args.reason:
        print(
            f"bless: refusing to add or raise {len(needs)} allowance(s) without a reason; "
            "nothing written. Re-run with --reason '<why>'."
        )
        return 2
    if args.dry_run:
        print("bless: --dry-run, nothing written")
        return 0
    rules.write_budgets(
        rules.apply_bless(report, doc, changes, args.reason, any_build=args.any_build),
        path,
    )
    print(f"bless: wrote {path}" + (f" (reason: {args.reason})" if needs else ""))
    return 1 if refused else 0


def _alloc_lines(report: dict) -> list[str]:
    """What ``alloc-check`` prints for a report: the instances that are not
    ok, then per arch how many kernels spill a scalar tuple at all (the
    others have nothing the compiler could lose), then the counts."""
    lines = []
    for inst_id, record in report["instances"].items():
        if record["status"] == alloc_mod.OK:
            continue
        lines.append(f"{record['status']:14s}{inst_id}: {record.get('why', '')}")
    c = report["counts"]
    spilled = report.get("tuple_kernels") or {}
    if spilled:
        lines.append(
            "conv_health alloc-check: kernels that spill a scalar tuple: "
            + ", ".join(
                f"{arch} {n}" if n else f"{arch} none (nothing to check there)"
                for arch, n in spilled.items()
            )
        )
    lines.append(
        f"conv_health alloc-check: {c['instances']} instances, {c['kernels']} kernels: "
        f"{c[alloc_mod.OK]} ok, {c[alloc_mod.MISCOMPILED]} miscompiled, "
        f"{c[alloc_mod.NOT_CHECKABLE]} not checkable"
    )
    return lines


def alloc_exit_code(statuses, validated: bool) -> int:
    """1 when a status is ``miscompiled``; else 2 when there is no verdict (a
    ``not_checkable`` status, or a compiler the check is not validated on);
    else 0."""
    statuses = set(statuses)
    if alloc_mod.MISCOMPILED in statuses:
        return 1
    if alloc_mod.NOT_CHECKABLE in statuses or not validated:
        return 2
    return 0


def _cmd_alloc_validate(args, compiler) -> int:
    path = Path(args.validated)
    recorded = alloc_mod.validated_for(compiler, alloc_mod.load_validated(path))
    narrowed = any((args.arch, args.direction, args.substring, args.ids))
    ids = None
    if narrowed:
        refs = collect_mod.select(
            collect_mod.all_instances(),
            arch=args.arch,
            direction=args.direction,
            substring=args.substring,
            ids=collect_mod.read_ids(args.ids) if args.ids else None,
        )
        ids = [r.id for r in refs]
    result = alloc_mod.validate(
        recorded,
        ids=ids,
        miscompiled=[str(f) for f in args.miscompiled],
        workers=args.jobs,
        progress=collect_mod._progress,
    )
    print(f"alloc-check --validate: compiler {result.key}")
    for line in result.lines:
        print("  " + line)
    if not result.passed:
        print(
            "alloc-check --validate: FAILED; the check is not valid for this compiler"
        )
        return 1
    if not args.record:
        state = (
            "is recorded"
            if recorded is not None
            else "is not recorded; add --record --reason"
        )
        print(f"alloc-check --validate: {result.outcome}; this compiler {state}")
        return 0
    if narrowed:
        print("alloc-check --validate: a record needs every instance; nothing written")
        return 2
    if not args.reason:
        print(
            "alloc-check --validate: refusing to record without --reason; nothing written"
        )
        return 2
    entry = alloc_mod.record_validation(result, args.reason, path)
    print(
        f"alloc-check --validate: recorded {result.key} in {path.name}: "
        f"{entry['outcome']}, {entry['probes']} probe kernels"
    )
    return 0


def _cmd_alloc_check(args) -> int:
    compiler = collect_mod.compiler_identity()
    if compiler is None:
        print(
            "alloc-check: no COMGR loads, so nothing can be compiled", file=sys.stderr
        )
        return 2
    if args.validate:
        return _cmd_alloc_validate(args, compiler)
    validated = alloc_mod.validated_for(compiler) is not None
    if not validated:
        print(f"alloc-check: {alloc_mod.not_validated_message(compiler)}")
        print("alloc-check: what follows is reported, and is not a verdict")
    if args.ll:
        record = alloc_mod.check_ir(
            Path(args.ll).read_text(encoding="utf-8"),
            args.isa or f"amdgcn-amd-amdhsa--{args.arch or 'gfx950'}",
            ["-O3"],
            args.kernel,
        )
        print(f"{record['status']:14s}{args.ll}: {record.get('why', '')}".rstrip(": "))
        for slot in record.get("lost", ()):
            print(
                f"  {slot['slot']} lanes {slot['lanes']}: {slot['reads']} read(s), "
                f"first {slot['first_read']}"
            )
        return alloc_exit_code([record["status"]], validated)
    report = alloc_mod.check_catalog(
        arch=args.arch,
        direction=args.direction,
        substring=args.substring,
        ids=collect_mod.read_ids(args.ids) if args.ids else None,
        workers=args.jobs,
        progress=collect_mod._progress,
    )
    if args.output:
        alloc_mod.write_report(report, args.output)
    for line in _alloc_lines(report):
        print(line)
    return alloc_exit_code(
        (r["status"] for r in report["instances"].values()), validated
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="conv_health", description=__doc__.split("\n\n")[0]
    )
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("collect", help="the health report of the selected instances")
    collect_mod.add_selection_arguments(c)
    c.add_argument("--ir-only", action="store_true", help="hash the IR, do not compile")
    c.add_argument(
        "--timings", action="store_true", help="record the tool's stage seconds"
    )
    c.add_argument("-o", "--output", type=Path)
    c.set_defaults(func=_cmd_collect)

    d = sub.add_parser("diff", help="named findings between two reports or revisions")
    d.add_argument("reports", nargs="*", type=Path)
    d.add_argument("--base", dest="base_ref")
    d.add_argument("--head", dest="head_ref", help="default: the working tree")
    d.add_argument(
        "--changed-only",
        action="store_true",
        help="compile only instances whose IR changed",
    )
    d.add_argument("--format", choices=("md", "json"), default="md")
    d.add_argument("--fail-on", default=diff_mod.REGRESSION)
    d.add_argument("--keep", type=Path, help="keep the reports in this folder")
    d.add_argument("-j", "--jobs", type=int)
    d.add_argument("-o", "--output", type=Path)
    d.add_argument(
        "--json",
        dest="json_output",
        type=Path,
        help="also write the findings as JSON here",
    )
    d.add_argument(
        "--touched",
        type=Path,
        help="with --changed-only: write the ids whose IR changed or were added",
    )
    d.set_defaults(func=_cmd_diff)

    g = sub.add_parser(
        "changed", help="ids of the instances whose IR differs between revisions"
    )
    g.add_argument("--base", dest="base_ref", required=True)
    g.add_argument("--head", dest="head_ref", help="default: the working tree")
    g.add_argument("--keep", type=Path, help="keep the reports in this folder")
    g.add_argument("-j", "--jobs", type=int)
    g.add_argument("-o", "--output", type=Path)
    g.set_defaults(func=_cmd_changed)

    b = sub.add_parser("bless", help="record the loaded compiler's measured budgets")
    collect_mod.add_selection_arguments(b)
    b.add_argument(
        "--report", type=Path, help="a full report to bless instead of collecting"
    )
    b.add_argument("--reason", help="why the added allowances are accepted")
    b.add_argument("--budgets", default=str(rules.BUDGETS_PATH), help=argparse.SUPPRESS)
    b.add_argument(
        "--any-build",
        action="store_true",
        help="file the budgets for every build of the compiler's LLVM major",
    )
    b.add_argument("--dry-run", action="store_true")
    b.set_defaults(func=_cmd_bless)

    a = sub.add_parser(
        "alloc-check",
        help="whether the compiler reloads from each scalar spill slot what it stored",
    )
    collect_mod.add_selection_arguments(a)
    a.add_argument(
        "--ll", type=Path, help="check this LLVM IR file instead of instances"
    )
    a.add_argument("--isa", help="the COMGR ISA name of --ll (default: from --arch)")
    a.add_argument(
        "--kernel", help="the function of --ll to judge (default: its only one)"
    )
    a.add_argument(
        "--validate",
        action="store_true",
        help="validate the check itself on the loaded compiler with the fixture",
    )
    a.add_argument(
        "--record", action="store_true", help="with --validate: record the compiler"
    )
    a.add_argument(
        "--miscompiled",
        action="append",
        default=[],
        type=Path,
        help="with --validate: an IR fixture of library/tests this compiler must "
        "be reported to miscompile (repeat)",
    )
    a.add_argument("--reason", help="with --record: the evidence the record cites")
    a.add_argument(
        "--validated", default=str(alloc_mod.VALIDATED_PATH), help=argparse.SUPPRESS
    )
    a.add_argument("-o", "--output", type=Path)
    a.set_defaults(func=_cmd_alloc_check)
    for command in (c, d, g, b, a):
        collect_mod.add_progress_argument(command)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.progress:
        os.environ[collect_mod.PROGRESS_ENV] = "1"
    # A command that compiles: collect and bless without a report, diff of
    # two revisions.
    compiles = (
        (args.command == "collect" and not args.ir_only)
        or (args.command == "bless" and not args.report)
        or (args.command == "diff" and args.base_ref is not None)
    )
    try:
        if compiles:
            # Fail fast, before any work, when its static records cannot be
            # made; a child collector inherits the PATH this finds.
            collect_mod.ensure_llvm_tools(lambda text: print(text, file=sys.stderr))
        return args.func(args)
    except collect_mod.MissingToolsError as error:
        print(error, file=sys.stderr)
        return 2
