# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Measured kernel health of one conv instance: counters, phases, and a diff.

Commands (from ``rocke/library``, ``PYTHONPATH=../platform/python:.``, on a
GPU of the instance's arch; ``rocprofv3`` on ``PATH``, and the trace decoder
library for ``phases``)::

    # hardware counters (layer B): K repeats, median and spread per diagnostic
    python -m benchmarks.common.conv_health.measured counters \\
        --instance gfx950/fwd/implicit_gemm/bf16/7789c3119e --repeats 5 -o OUT
    # phase breakdown from an instruction trace (layer C)
    python -m benchmarks.common.conv_health.measured phases --instance ID -o OUT
    # fold a saved trace again after changing a phase rule (no GPU)
    python -m benchmarks.common.conv_health.measured refold OUT
    # name what changed between two such directories
    python -m benchmarks.common.conv_health.measured diff BASE_OUT HEAD_OUT
    # both revisions in one session, alternating: base built from REF
    python -m benchmarks.common.conv_health.measured counters --instance ID \\
        --base origin/develop -o OUT
    # the static phase classification (no GPU): one instance, or a catalog
    python -m benchmarks.common.conv_health.measured classify --instance ID
    python -m benchmarks.common.conv_health.measured classify --catalog gfx950

Every command verifies the instance against the CPU reference first and
measures nothing if it fails. Everything measured is written to the output
directory (``counters.json``, ``phases.json``, the raw trace) and printed;
none of it belongs in the repository. ``diff`` prints markdown with ratios
and shares only, never absolute counts or times, so its output can go into a
pull request description.

The noise rule of ``diff``: a diagnostic changed when its change exceeds
``max(floor, k * spread)``, the spread being the larger peak-to-peak spread
of the two sides over their repeats (counters) or traced dispatches
(phases), ``k`` :data:`NOISE_K`. A rate or share is compared by its
difference (floor :data:`RATE_FLOOR` / :data:`SHARE_FLOOR` /
:data:`LOAD_WAIT_FLOOR`), a count by its ratio (floor :data:`COUNT_FLOOR`).
With fewer than two samples on a side there is no spread to judge by, and
the verdict is ``unknown``.

The floors come from A/A comparisons on gfx950 (two separate measurements
of one instance, an implicit-GEMM, a direct MFMA and a direct FMA kernel,
default repeats): each is the smallest that kept every comparison of a
calibration batch at "no change", rounded up, and a second batch confirmed
it. Within one measurement the repeats (counters) or traced dispatches
(phases) agree more closely than two measurements do for phase shares, so
those floors sit above the spread. The smallest change these settings
detect, when the two sides' repeats agree as they usually do
(:data:`DETECTS`): a rate about 0.2 points (VALU utilisation about 0.5
points), a count about 1-2 % (busy cycles about 5 %, its repeats spread
more), a phase share about 3 points, the load-wait share about 1 point. A
noisier pair of measurements raises its own bound through the spread.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmarks.common.conv_health import counters, launch, trace
from benchmarks.common.conv_health import phases as ph

CHANGED, WITHIN_NOISE, UNKNOWN = "changed", "within noise", "unknown"

#: How many spreads a change must exceed (the perf tool's own noise gate).
NOISE_K = 3.0
#: Smallest change of a rate (bank-conflict rate, hit rate...) that counts.
RATE_FLOOR = 0.002
#: Smallest relative change of a count (wait cycles, LDS instructions...).
COUNT_FLOOR = 0.01
#: Smallest change of a phase's share of traced (or stalled) cycles that
#: counts: two traces of one build differ by more than their dispatches do.
SHARE_FLOOR = 0.03
#: Smallest change of the load-wait share that counts.
LOAD_WAIT_FLOOR = 0.01
#: What the floors and the usual spread let ``diff`` detect (see above).
DETECTS = (
    "rates about 0.2 points (VALU utilisation about 0.5), counts about 1-2 % "
    "(busy cycles about 5 %), phase shares about 3 points, the load-wait "
    "share about 1 point"
)
#: Smallest share of all stall cycles a stall site needs to be "new".
SITE_FLOOR = 0.05

#: Report names of the counter diagnostics.
LABELS = {
    "lds_bank_conflict_rate": "bank-conflict rate",
    "l2_hit_rate": "L2 hit rate",
    "busy_fraction": "busy fraction",
    "valu_utilization": "VALU utilisation",
    "matrix_share": "matrix share",
    "wait_cycles": "wait cycles",
    "lds_insts": "LDS instructions",
    "busy_cycles": "busy cycles",
}


@dataclass(frozen=True)
class Finding:
    """One named comparison: ``name`` says what moved and which way
    (``"bank-conflict rate up"``); ``change`` is a difference (rates,
    shares) or a ratio minus one (counts); ``noise`` the bound it was judged
    against."""

    name: str
    verdict: str
    base: float | None
    head: float | None
    change: float | None
    noise: float | None
    kind: str  # "rate", "count", "share" or "site"


def _direction(delta: float) -> str:
    return "up" if delta > 0 else ("down" if delta < 0 else "unchanged")


def _judge(delta: float, noise: float, enough: bool) -> str:
    if not enough:
        return UNKNOWN
    return CHANGED if abs(delta) > noise else WITHIN_NOISE


def diff_counters(base: Mapping[str, Any], head: Mapping[str, Any]) -> list[Finding]:
    """Findings between two counters reports."""
    out = []
    bd, hd = base.get("diagnostics") or {}, head.get("diagnostics") or {}
    for name, _, kind in counters.DIAGNOSTICS:
        label = LABELS[name]
        b, h = bd.get(name), hd.get(name)
        if b is None or h is None:
            if b is not None or h is not None:
                out.append(
                    Finding(f"{label} missing", UNKNOWN, None, None, None, None, kind)
                )
            continue
        enough = b["n"] >= 2 and h["n"] >= 2
        if kind == "rate":
            delta = h["median"] - b["median"]
            noise = max(RATE_FLOOR, NOISE_K * max(b["spread"], h["spread"]))
            out.append(
                Finding(
                    f"{label} {_direction(delta)}",
                    _judge(delta, noise, enough),
                    b["median"],
                    h["median"],
                    delta,
                    noise,
                    kind,
                )
            )
        else:
            if not b["median"]:
                out.append(
                    Finding(f"{label} changed", UNKNOWN, None, None, None, None, kind)
                )
                continue
            delta = h["median"] / b["median"] - 1.0
            spreads = [s for s in (b["rel_spread"], h["rel_spread"]) if s is not None]
            noise = max(COUNT_FLOOR, NOISE_K * max(spreads, default=0.0))
            out.append(
                Finding(
                    f"{label} {_direction(delta)}",
                    _judge(delta, noise, enough and len(spreads) == 2),
                    None,
                    None,
                    delta,
                    noise,
                    kind,
                )
            )
    return out


def _share_finding(
    label: str, b: Mapping, h: Mapping, enough: bool, floor: float | None = None
) -> Finding:
    delta = h["median"] - b["median"]
    floor = SHARE_FLOOR if floor is None else floor
    noise = max(floor, NOISE_K * max(b["spread"], h["spread"]))
    return Finding(
        f"{label} {_direction(delta)}",
        _judge(delta, noise, enough),
        b["median"],
        h["median"],
        delta,
        noise,
        "share",
    )


def diff_phases(base: Mapping[str, Any], head: Mapping[str, Any]) -> list[Finding]:
    """Findings between two phases reports."""
    if "cycle_share" not in base or "cycle_share" not in head:
        return []
    enough = base["dispatches"] >= 2 and head["dispatches"] >= 2
    out = [
        _share_finding(
            f"{p} share", base["cycle_share"][p], head["cycle_share"][p], enough
        )
        for p in ph.PHASES
    ]
    out.append(
        _share_finding(
            "load-wait share",
            base["load_wait_share"],
            head["load_wait_share"],
            enough,
            LOAD_WAIT_FLOOR,
        )
    )
    out += [
        _share_finding(
            f"{p} stall share", base["stall_share"][p], head["stall_share"][p], enough
        )
        for p in ph.PHASES
    ]
    before = {s["key"]: s["stall_share"] for s in base["top_sites"]}
    after = {s["key"]: s["stall_share"] for s in head["top_sites"]}
    # Sites are matched by key; the source line is only shown.
    at = {
        s["key"]: f" (at {s.get('kernel_line') or s.get('source')})"
        for s in (*base["top_sites"], *head["top_sites"])
        if s.get("kernel_line") or s.get("source")
    }
    for key, share in after.items():
        if share >= SITE_FLOOR and key not in before:
            out.append(
                Finding(
                    f"new stall site: {key}{at.get(key, '')}",
                    CHANGED if enough else UNKNOWN,
                    None,
                    share,
                    share,
                    SITE_FLOOR,
                    "site",
                )
            )
    for key, share in before.items():
        if share >= SITE_FLOOR and key not in after:
            out.append(
                Finding(
                    f"stall site gone: {key}{at.get(key, '')}",
                    CHANGED if enough else UNKNOWN,
                    share,
                    None,
                    -share,
                    SITE_FLOOR,
                    "site",
                )
            )
    return out


def load_reports(directory: Path) -> dict[str, dict]:
    """``{"counters": ..., "phases": ...}`` of whichever reports ``directory`` holds."""
    out = {}
    for name in ("counters", "phases"):
        path = Path(directory) / f"{name}.json"
        if path.is_file():
            out[name] = json.loads(path.read_text())
    return out


def diff_dirs(base_dir: Path, head_dir: Path) -> list[Finding]:
    base, head = load_reports(base_dir), load_reports(head_dir)
    findings = []
    if "counters" in base and "counters" in head:
        findings += diff_counters(base["counters"], head["counters"])
    if "phases" in base and "phases" in head:
        findings += diff_phases(base["phases"], head["phases"])
    return findings


def shape_mismatch(base_dir: Path, head_dir: Path) -> tuple[str, str] | None:
    """The two launch shapes when the reports of ``base_dir`` and
    ``head_dir`` were measured on different shapes (each instance's default
    shape is its own, so two instances compared without ``--shape`` differ in
    the work done, not only in the knob), else None."""

    def shapes(directory: Path) -> set[str]:
        return {
            ",".join(f"{k}={v}" for k, v in r["launch"]["shape"].items())
            for r in load_reports(directory).values()
            if (r.get("launch") or {}).get("shape")
        }

    base, head = shapes(base_dir), shapes(head_dir)
    if base and head and base != head:
        return ";".join(sorted(base)), ";".join(sorted(head))
    return None


def _fmt(f: Finding) -> tuple[str, str, str]:
    """``(base -> head, change, noise)`` cells: shares and ratios only."""
    if f.kind == "count":
        ratio = "-" if f.change is None else f"x{1 + f.change:.3f}"
        noise = "-" if f.noise is None else f"+-{100 * f.noise:.0f}%"
        return "-", ratio, noise

    def v(x):
        return "-" if x is None else f"{x:.3f}"

    change = "-" if f.change is None else f"{f.change:+.3f}"
    noise = "-" if f.noise is None else f"+-{f.noise:.3f}"
    return f"{v(f.base)} -> {v(f.head)}", change, noise


def format_markdown(
    findings: Sequence[Finding], title: str = "Kernel health diff"
) -> str:
    """Markdown of the findings: changed first, then the rest."""
    lines = [f"### {title}", ""]
    changed = [f for f in findings if f.verdict == CHANGED]
    lines.append(
        "Changed: "
        + (", ".join(f"**{f.name}**" for f in changed) if changed else "none")
    )
    lines += [
        "",
        "| finding | verdict | base -> head | change | noise bound |",
        "|---|---|---|---|---|",
    ]
    order = {CHANGED: 0, UNKNOWN: 1, WITHIN_NOISE: 2}
    for f in sorted(findings, key=lambda f: order[f.verdict]):
        bh, change, noise = _fmt(f)
        lines.append(f"| {f.name} | {f.verdict} | {bh} | {change} | {noise} |")
    lines += [
        "",
        (
            "Rates and shares are compared by difference, counts by ratio "
            f"(head/base). A change counts when it exceeds max(floor, {NOISE_K:g} "
            "x the larger peak-to-peak spread of the two sides). With repeats "
            f"that agree, the smallest change it detects on gfx950: {DETECTS}; "
            "a smaller one reads as within noise."
        ),
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- base revision


def rocke_root() -> Path:
    return launch.library_root().parent


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


class BaseTree:
    """A temporary worktree of ``ref`` outside the repository, with this
    checkout's measurement tooling copied in (the kernels are the base's,
    the launcher and harness are the head's, so both sides are launched the
    same way). Removed on exit."""

    _TOOLING = (
        "library/benchmarks/common/conv_health",
        "library/builders/common/conv_instances.py",
    )

    def __init__(self, ref: str) -> None:
        self.ref = ref
        self.tmp: Path | None = None
        self.rocke: Path | None = None

    def __enter__(self) -> Path:
        root = rocke_root()
        top = Path(_git("rev-parse", "--show-toplevel", cwd=root))
        sub = root.resolve().relative_to(top.resolve())
        self.tmp = Path(tempfile.mkdtemp(prefix="rocke-health-base-"))
        _git("worktree", "add", "--detach", str(self.tmp / "wt"), self.ref, cwd=top)
        self.rocke = self.tmp / "wt" / sub
        for rel in self._TOOLING:
            src, dst = root / rel, self.rocke / rel
            if src.is_dir():
                shutil.copytree(
                    src,
                    dst,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
            else:
                shutil.copy2(src, dst)
        return self.rocke

    def __exit__(self, *exc) -> None:
        if self.tmp is None:
            return
        top = Path(_git("rev-parse", "--show-toplevel", cwd=rocke_root()))
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(self.tmp / "wt")],
            check=False,
            cwd=top,
            capture_output=True,
        )
        shutil.rmtree(self.tmp, ignore_errors=True)


# --------------------------------------------------------------------------- commands


def _write(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, default=str))


def cmd_counters(args) -> int:
    out = Path(args.output)

    def warn(msg: str) -> None:
        print(f"  [perf] {msg}", file=sys.stderr)

    if not args.base:
        report = counters.measure(
            args.instance,
            repeats=args.repeats,
            iters=args.iters,
            warmup=args.warmup,
            shape=args.shape,
            arch=args.arch,
            warn=warn,
        )
        _write(out / "counters.json", report)
        print(counters.format_report(report))
        return 0 if report["verify"].get("passed") else 1
    with BaseTree(args.base) as base_tree:
        head = counters.setup(
            args.instance, iters=args.iters, warmup=args.warmup, shape=args.shape
        )
        if not head["verify"].get("passed"):
            print(counters.format_report(head))
            return 1
        base = counters.setup(
            args.instance,
            iters=args.iters,
            warmup=args.warmup,
            shape=head["shape_arg"],
            tree=base_tree,
        )
        if not base["verify"].get("passed"):
            print(counters.format_report(base))
            return 1
        recs: dict[str, list] = {"base": [], "head": []}
        for _ in range(args.repeats):
            # Alternating, so drift over the session lands on both sides.
            recs["base"].append(
                counters.sample(base, arch=args.arch, tree=base_tree, warn=warn)
            )
            recs["head"].append(counters.sample(head, arch=args.arch, warn=warn))
    counters.finish(base, recs["base"])
    counters.finish(head, recs["head"])
    base["revision"], head["revision"] = args.base, "working tree"
    _write(out / "base" / "counters.json", base)
    _write(out / "head" / "counters.json", head)
    print(counters.format_report(base, scale=False))
    print(counters.format_report(head))
    return _print_diff(out / "base", out / "head", out / "diff.md")


def cmd_phases(args) -> int:
    out = Path(args.output)
    if not args.base:
        report = trace.measure(args.instance, out, shape=args.shape)
        _write(out / "phases.json", report)
        print(trace.format_report(report))
        return 0 if report["verify"].get("passed") else 1
    head_info = launch.describe_instance(args.instance, shape=args.shape)
    shape = args.shape or ",".join(f"{k}={v}" for k, v in head_info["shape"].items())
    with BaseTree(args.base) as base_tree:
        base = trace.measure(args.instance, out / "base", shape=shape, tree=base_tree)
    head = trace.measure(args.instance, out / "head", shape=shape)
    for side, report in (("base", base), ("head", head)):
        _write(out / side / "phases.json", report)
        print(trace.format_report(report))
    if not (base["verify"].get("passed") and head["verify"].get("passed")):
        return 1
    return _print_diff(out / "base", out / "head", out / "diff.md")


def _print_diff(base_dir: Path, head_dir: Path, md_path: Path | None) -> int:
    findings = diff_dirs(base_dir, head_dir)
    if not findings:
        print("no comparable reports (counters.json / phases.json) in both directories")
        return 2
    text = format_markdown(findings)
    shapes = shape_mismatch(base_dir, head_dir)
    if shapes:
        text = (
            f"**Not comparable: base and head were measured on different shapes "
            f"({shapes[0]} vs {shapes[1]}); measure both with the same --shape.**"
            "\n\n" + text
        )
    print(text)
    if md_path is not None:
        md_path.write_text(text + "\n")
        (md_path.with_suffix(".json")).write_text(
            json.dumps([asdict(f) for f in findings], indent=1)
        )
    return 0


def cmd_diff(args) -> int:
    return _print_diff(
        Path(args.base_dir), Path(args.head_dir), args.output and Path(args.output)
    )


def cmd_refold(args) -> int:
    """Fold an output directory's saved trace again (after a rule change),
    without capturing it again."""
    path = Path(args.directory) / "phases.json"
    report = json.loads(path.read_text())
    dispatches = [Path(d) for d in report.get("trace_dirs", [])]
    if not dispatches:
        print(f"{path} holds no trace")
        return 2
    report.update(trace.analyze(dispatches))
    _write(path, report)
    print(trace.format_report(report))
    return 0


def cmd_classify(args) -> int:
    """Static phase classification of one instance or a sample of a catalog."""
    from builders.common import conv_instances as ci

    if args.instance:
        insts = [ci.instance_by_id(args.instance)]
    else:
        seen: dict = {}
        insts = []
        for arch, direction in ci.catalogs():
            if arch != args.catalog:
                continue
            for inst in ci.catalog_instances(arch, direction):
                key = (direction, inst.algorithm)
                if args.dtype and inst.dtype != args.dtype:
                    continue
                seen[key] = seen.get(key, 0) + 1
                if seen[key] <= args.per_algorithm:
                    insts.append(inst)
    rows = []
    for inst in insts:
        try:
            text = disassemble_instance(inst)
        except Exception as e:  # noqa: BLE001 - reported per instance
            print(f"{inst.id}: {e}")
            continue
        pm = ph.classify(text)
        s = pm.summary()
        rows.append({"id": inst.id, **s})
        if args.instance:
            for c in pm.instructions:
                mark = " " if c.sure else "?"
                print(
                    f"{c.instr.addr:6x} {mark} {c.phase:13s} {c.region:9s} d{c.loop_depth} "
                    f"{c.instr.mnemonic} {c.instr.operands[:40]:40s} [{c.rule}]"
                )
        print(
            f"{inst.id:58s} n={s['instructions']:5d} loops={s['loops']:2d} "
            + " ".join(f"{p}={100 * s['shares'][p]:.0f}%" for p in ph.PHASES)
            + f" unsure={s['unsure']}"
        )
    if args.output:
        _write(Path(args.output), {"classified": rows})
    return 0


def disassemble_instance(inst) -> str:
    """``llvm-objdump -d`` text of the instance's own kernel, built on its
    smallest shape (the binary does not depend on the shape)."""
    from builders.common import conv_instances as ci

    objdump = shutil.which("llvm-objdump")
    if objdump is None:
        raise FileNotFoundError("llvm-objdump not found on PATH")
    compiled = ci.compile(ci.build(inst, ci.smallest_shape(inst)))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel.hsaco"
        path.write_bytes(compiled.code_objects[inst.identity])
        return subprocess.run(
            [objdump, "-d", f"--mcpu={inst.arch}", str(path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n", 2)[2],
    )
    sub = ap.add_subparsers(dest="command", required=True)

    def measured(name: str, help_: str):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--instance", required=True, help="harness id or label")
        p.add_argument(
            "--shape",
            default=None,
            help="KEY=VALUE,... (default: grown until the main loop dominates)",
        )
        p.add_argument("--arch", default="gfx950")
        p.add_argument(
            "--base",
            default=None,
            help="also measure the instance built from git revision REF",
        )
        p.add_argument("-o", "--output", required=True, help="output directory")
        return p

    p = measured("counters", "hardware counters (rocprofv3 --pmc via the perf harness)")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.set_defaults(func=cmd_counters)
    p = measured(
        "phases", "phase breakdown from an instruction trace (rocprofv3 --att)"
    )
    p.set_defaults(func=cmd_phases)
    p = sub.add_parser("refold", help="fold a saved trace again (after a rule change)")
    p.add_argument("directory", help="an output directory of the phases command")
    p.set_defaults(func=cmd_refold)
    p = sub.add_parser("diff", help="named findings between two output directories")
    p.add_argument("base_dir")
    p.add_argument("head_dir")
    p.add_argument("-o", "--output", default=None, help="write the markdown here too")
    p.set_defaults(func=cmd_diff)
    p = sub.add_parser("classify", help="static phase classification (no GPU)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--instance")
    g.add_argument("--catalog", help="arch: one sample per (direction, algorithm)")
    p.add_argument("--per-algorithm", type=int, default=1)
    p.add_argument("--dtype", default="bf16")
    p.add_argument("-o", "--output", default=None, help="write the summary JSON here")
    p.set_defaults(func=cmd_classify)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
