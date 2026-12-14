# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""One attention benchmark harness over attention spec files.

Runs every spec of one or more spec files (single specs or
``rocke_attention_specs/v1`` lists, e.g. from
:mod:`benchmarks.common.attention_spec_convert`), forward and backward, on the
device's arch, through :func:`dispatch.attention_spec.run.run`::

    rocke-attention-bench specs.json --list-only            # no GPU
    rocke-attention-bench specs.json --iters 20 --batches 5 --out rows.jsonl
    rocke-attention-bench specs.json --mode sweep --sweep-level full --gpus 8

Modes:

- ``prod``: each spec on the kernel production selects (``expert`` pins honoured).
- ``sweep``: each kernel configuration dispatch offers for the spec's request
  (``iter_dispatch_attention_all`` forward, ``dispatch_attention_bwd_all``
  backward), each run as the spec with that configuration pinned in ``expert``.

Each (spec, direction, configuration) runs in its own child process (a crash or
hang costs one row; ``--no-isolate`` runs in process), spread over ``--gpus``.
Timing is ``--batches`` batches of ``--iters`` launches after ``--warmup``: the
first batch is discarded and ``us`` is the median of the rest. ``--check``
compares against the float64 reference.

One JSON row per (spec, direction[, configuration]) goes to ``--out`` (JSONL)
as it finishes. The lane fields are named as in Solera's results schema 0.04:
``status`` (``ok`` / ``na`` / ``error``), ``us``, ``tflops``, ``spread_pct``,
``max_abs``, ``mean_err``, ``rms_err``; ``detail`` says why a row is ``na`` or
``error`` (``declined``, ``not_implemented``, ``mismatch``, ``exception``,
``timeout``, ``crash``). Baselines (``--baseline module:attr``, see
:mod:`benchmarks.common.attention_baselines`) add a lane each, with the rocKE
speedup over it. A geomean summary ends the run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import queue
import statistics
import subprocess
import sys
import traceback
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TextIO

import numpy as np

from dispatch.attention_spec.cli import load_specs
from dispatch.attention_spec.spec import (
    AttentionSpec,
    Expert,
    SpecError,
    load_spec,
    spec_identity,
)

__all__ = [
    "Job",
    "attention_flops",
    "bench_one",
    "geomean",
    "iter_jobs",
    "main",
    "sweep_pins",
]

ROW_SCHEMA = "rocke_attention_bench/v1"
DIRECTIONS = ("fwd", "bwd")
# Backward FLOPs as the usual 2.5x forward (five matmuls to two).
BWD_FLOP_RATIO = 2.5


# ----------------------------------------------------------------- the jobs


@dataclass(frozen=True)
class Job:
    """One (spec, direction) to run; ``pins`` is the sweep configuration."""

    name: str
    spec: AttentionSpec
    direction: str
    pins: Mapping[str, Any] | None = None
    offered: str | None = None  # the kernel the sweep offered for these pins

    def run_spec(self) -> AttentionSpec:
        if self.pins is None:
            return self.spec
        return dataclasses.replace(self.spec, expert=Expert(**self.pins))


def _matches(spec: AttentionSpec, ids: Sequence[str], labels: Mapping[str, str]):
    if ids and not any(i in str(spec.id) for i in ids):
        return False
    have = spec.labels or {}
    return all(str(have.get(k)) == v for k, v in labels.items())


def iter_jobs(
    files: Iterable[str],
    *,
    direction: str | None = None,
    ids: Sequence[str] = (),
    labels: Mapping[str, str] | None = None,
) -> list[Job]:
    """One job per (spec, direction) of ``files``, in file order. ``direction``
    ``fwd`` / ``bwd`` keeps that direction; ``None`` / ``both`` keeps all."""
    jobs = []
    for file in files:
        for name, spec in load_specs(file):
            if not _matches(spec, ids, labels or {}):
                continue
            for d in spec.directions:
                if direction in (None, "both", d):
                    jobs.append(Job(name, spec, d))
    return jobs


def sweep_pins(
    job: Job,
    *,
    arch: str | None,
    num_cus: int | None,
    sweep_level: str = "production",
    tuning_sample: int = 0,
    seed: int = 0,
    candidate_prefix: str = "",
) -> list[Job]:
    """``job`` once per kernel configuration dispatch offers for its request."""
    from dispatch.attention_spec.tailor import tailor

    request = tailor(job.spec, arch=arch, num_cus=num_cus)[job.direction].request
    out = []
    if job.direction == "fwd":
        from dispatch.attention import iter_dispatch_attention_all

        results = iter_dispatch_attention_all(
            request,
            candidate_prefix=candidate_prefix,
            tuning_sample=tuning_sample,
            seed=seed,
            sweep_level=sweep_level,
        )
        for result in results:
            spec = result.spec
            pins: dict[str, Any] = {
                "algorithm": result.candidate.algorithm,
                "spec_id": result.candidate.spec_id,
            }
            if getattr(spec, "tuning_id", ""):
                pins["tuning_id"] = spec.tuning_id
                pins["knobs"] = dict(getattr(spec, "knobs", ()) or ())
            out.append(dataclasses.replace(job, pins=pins, offered=_kernel(spec)))
    else:
        from dispatch.attention_bwd import dispatch_attention_bwd_all

        for result in dispatch_attention_bwd_all(request):
            name = result.candidate.name
            if candidate_prefix and not name.startswith(candidate_prefix):
                continue
            pins = {
                "algorithm": result.candidate.algorithm,
                "spec_id": result.candidate.spec_id,
            }
            out.append(dataclasses.replace(job, pins=pins, offered=name))
    return out


def _kernel(spec: Any) -> str:
    name = getattr(spec, "kernel_name", None)
    return str(name()) if callable(name) else type(spec).__name__


# ------------------------------------------------------------------ metrics


def _attended(sq: int, skv: int, mask) -> int:
    """Query-key pairs the mask leaves, for one sequence."""
    if mask.type == "none":
        return sq * skv
    rows = np.arange(sq, dtype=np.int64)
    diag = rows + (skv - sq if mask.align == "bottom_right" else 0)
    hi = np.minimum(diag, skv - 1)
    if mask.type == "sliding_window":
        if mask.right is not None:
            hi = np.minimum(diag + mask.right, skv - 1)
        else:
            hi = np.full_like(rows, skv - 1)
        lo = np.zeros_like(rows) if mask.left is None else diag - mask.left + 1
    else:
        lo = np.zeros_like(rows)
    lo = np.maximum(lo, 0)
    return int(np.clip(hi - lo + 1, 0, None).sum())


def attention_flops(spec: AttentionSpec, direction: str) -> float:
    """Matmul FLOPs of one ``direction`` launch: ``2 * Hq * (D_qk + D_v)`` per
    attended pair forward, :data:`BWD_FLOP_RATIO` times that backward."""
    if spec.varlen is not None:
        seqs = zip(spec.varlen.seq_lens_q, spec.varlen.seq_lens_kv)
    else:
        seqs = [(spec.seq_len.q, spec.seq_len.kv)] * spec.batch
    pairs = sum(_attended(sq, skv, spec.mask) for sq, skv in seqs)
    flops = 2.0 * spec.heads.q * (spec.head_dim.qk + spec.head_dim.v) * pairs
    return flops * (BWD_FLOP_RATIO if direction == "bwd" else 1.0)


def _spread_pct(samples: Sequence[float]) -> float | None:
    kept = list(samples[1:] if len(samples) > 1 else samples)
    if not kept:
        return None
    mid = statistics.median(kept)
    return (max(kept) - min(kept)) / mid * 100.0 if mid > 0 else None


def _worst(values: Mapping[str, float]) -> float | None:
    return max(values.values()) if values else None


def geomean(values: Iterable[float]) -> float | None:
    vals = [v for v in values if v is not None and v > 0 and math.isfinite(v)]
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


# ------------------------------------------------------------ one row, in process


@dataclass(frozen=True)
class Options:
    arch: str | None = None
    num_cus: int | None = None
    iters: int = 20
    warmup: int = 5
    batches: int = 3
    seed: int | None = None
    check: bool = False
    baselines: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self) | {"baselines": list(self.baselines)}


def _row_skeleton(job: Job, opts: Options) -> dict[str, Any]:
    from dispatch.attention_spec.target import resolve_target

    spec = job.spec
    try:
        arch, num_cus = resolve_target(spec, opts.arch, opts.num_cus)
    except SpecError:
        arch, num_cus = opts.arch, opts.num_cus
    row: dict[str, Any] = {
        "schema": ROW_SCHEMA,
        "name": job.name,
        "id": spec.id,
        "label": spec.label,
        "labels": dict(spec.labels or {}),
        "direction": job.direction,
        "spec_identity": spec_identity(spec, job.direction),
        "spec": spec.normalized(job.direction),
        "target": {"arch": arch, "num_cus": num_cus},
        "pins": dict(job.pins) if job.pins is not None else None,
        "offered": job.offered,
        "candidate": None,
        "kernel_name": None,
        "path": None,
        "tuning_id": None,
        "us": None,
        "tflops": None,
        "spread_pct": None,
        "max_abs": None,
        "mean_err": None,
        "rms_err": None,
        "status": "error",
        "detail": None,
        "reason": None,
        "baselines": {},
    }
    return row


def _lane(row_us, result, flops: float) -> dict[str, Any]:
    lane = {
        "status": result.status,
        "kernel_name": result.kernel_name,
        "us": result.us,
        "tflops": flops / result.us / 1e6 if result.us else None,
        "spread_pct": _spread_pct(result.samples_us),
        "max_abs": _worst(result.max_abs),
        "mean_err": _worst(result.mean_err),
        "rms_err": _worst(result.rms_err),
        "reason": result.reason,
    }
    lane["speedup"] = result.us / row_us if (result.us and row_us) else None
    return lane


def _baseline_lanes(job, row, opts, flops) -> dict[str, Any]:
    from benchmarks.common.attention_baselines import BaselineResult, load_baselines

    lanes = {}
    spec, arch = job.run_spec(), row["target"]["arch"]
    for baseline in load_baselines(opts.baselines):
        try:
            ok, why = baseline.supports(spec, job.direction, arch)
            if not ok:
                result = BaselineResult(status="na", reason=why)
            else:
                result = baseline.run(
                    spec, job.direction, arch=arch, iters=opts.iters,
                    warmup=opts.warmup, batches=opts.batches,
                    seed=opts.seed or 0, check=opts.check,
                )  # fmt: skip
        except Exception as exc:  # a baseline's failure is its lane's, not the row's
            result = BaselineResult(
                status="error", reason=f"{type(exc).__name__}: {exc}"
            )
        lanes[baseline.name] = _lane(row["us"], result, flops)
    return lanes


def bench_one(job: Job, opts: Options) -> dict[str, Any]:
    """Run ``job`` in this process; one row."""
    from dispatch.attention_spec.run import run

    row = _row_skeleton(job, opts)
    flops = attention_flops(job.spec, job.direction)
    try:
        results = run(
            job.run_spec(),
            arch=opts.arch,
            num_cus=opts.num_cus,
            check=opts.check,
            iters=opts.iters,
            warmup=opts.warmup,
            batches=opts.batches,
            seed=opts.seed,
            directions=[job.direction],
        )
    except SpecError as exc:
        row.update(status="na", detail="declined", reason=str(exc))
        return row
    except NotImplementedError as exc:
        row.update(status="na", detail="not_implemented", reason=str(exc))
        return row
    except Exception as exc:
        row.update(
            status="error",
            detail="exception",
            reason=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(limit=8),
        )
        return row
    res = results[job.direction]
    row.update(
        candidate=res.candidate,
        kernel_name=", ".join(res.kernels),
        path=res.path,
        tuning_id=res.tuning_id,
        us=res.us,
        samples_us=list(res.samples_us),
        tflops=flops / res.us / 1e6 if res.us else None,
        spread_pct=_spread_pct(res.samples_us),
        max_abs=_worst(res.max_abs),
        mean_err=_worst(res.mean_err),
        rms_err=_worst(res.rms_err),
        errors={"max_abs": dict(res.max_abs), "tolerance": res.tolerance},
        status="ok",
    )
    if res.passed is False:
        row.update(
            status="error",
            detail="mismatch",
            reason=f"max_abs {dict(res.max_abs)} > {res.tolerance}",
        )
    if opts.baselines:
        row["baselines"] = _baseline_lanes(job, row, opts, flops)
    return row


# ------------------------------------------------------------ isolation


def _child_payload(job: Job, opts: Options) -> str:
    return json.dumps(
        {
            "name": job.name,
            "spec": job.spec.to_json(),
            "direction": job.direction,
            "pins": job.pins,
            "offered": job.offered,
            "options": opts.to_json(),
        }
    )


def _child_main() -> int:
    payload = json.loads(sys.stdin.read())
    options = payload["options"]
    options["baselines"] = tuple(options["baselines"])
    job = Job(
        payload["name"],
        load_spec(payload["spec"]),
        payload["direction"],
        payload["pins"],
        payload["offered"],
    )
    row = bench_one(job, Options(**options))
    sys.stdout.write("\n" + json.dumps(row) + "\n")
    return 0


def _run_isolated(job: Job, opts: Options, gpu: str | None, timeout: float | None):
    row = None
    env = dict(os.environ)
    if gpu is not None:
        env["HIP_VISIBLE_DEVICES"] = gpu
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "benchmarks.common.attention_spec_bench", "--child"],
            input=_child_payload(job, opts),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        row = _row_skeleton(job, opts)
        row.update(detail="timeout", reason=f"no result within {timeout}s")
    else:
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("{"):
                try:
                    row = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
        if row is None:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            row = _row_skeleton(job, opts)
            row.update(
                detail="crash",
                reason=f"exit {proc.returncode}: "
                + (tail[-1] if tail else "no output"),
            )
    if gpu is not None:
        row["gpu"] = gpu
    return row


def _gpu_ids(spec: str | None) -> list[str]:
    spec = (spec or "").strip()
    if not spec:
        return []
    if spec.isdigit():
        return [str(i) for i in range(int(spec))]
    return [g.strip() for g in spec.split(",") if g.strip()]


def run_jobs(
    jobs: Sequence[Job],
    opts: Options,
    *,
    isolate: bool = True,
    gpus: Sequence[str] = (),
    timeout: float | None = None,
    sink: TextIO | None = None,
    echo: TextIO | None = None,
) -> list[dict[str, Any]]:
    """Run ``jobs``; rows in job order. Each row is written to ``sink`` (JSONL)
    and summarised on ``echo`` as it finishes."""

    def emit(row: dict[str, Any]) -> None:
        if sink is not None:
            sink.write(json.dumps(row) + "\n")
            sink.flush()
        if echo is not None:
            echo.write(_row_text(row) + "\n")
            echo.flush()

    if not isolate:
        rows = []
        for job in jobs:
            rows.append(bench_one(job, opts))
            emit(rows[-1])
        return rows
    free: queue.Queue = queue.Queue()
    for gpu in gpus or [None]:
        free.put(gpu)

    def task(job: Job) -> dict[str, Any]:
        gpu = free.get()
        try:
            row = _run_isolated(job, opts, gpu, timeout)
        finally:
            free.put(gpu)
        emit(row)
        return row

    with ThreadPoolExecutor(max_workers=max(1, len(gpus))) as pool:
        return list(pool.map(task, jobs))


# ---------------------------------------------------------------- reporting


def _fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def _row_text(row: Mapping[str, Any]) -> str:
    head = f"[{row['status']}] {row['name']} {row['direction']}"
    if row["status"] != "ok":
        return f"{head} {row.get('detail')}: {str(row.get('reason'))[:240]}"
    text = (
        f"{head} {row.get('candidate')} {_fmt(row.get('us'), '.2f')} us "
        f"{_fmt(row.get('tflops'), '.1f')} TFLOPS ±{_fmt(row.get('spread_pct'), '.1f')}%"
    )
    if row.get("max_abs") is not None:
        text += f" max_abs {row['max_abs']:.3g}"
    for name, lane in row.get("baselines", {}).items():
        text += (
            f" | {name} {_fmt(lane['us'], '.2f')} us x{_fmt(lane['speedup'], '.2f')}"
        )
    return text


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts per status and detail; geomean TFLOPS and per-baseline speedups
    over ``ok`` rows (in a sweep, the best configuration of each spec and
    direction)."""
    counts: dict[str, int] = {}
    for row in rows:
        key = (
            row["status"]
            if not row.get("detail")
            else f"{row['status']}/{row['detail']}"
        )
        counts[key] = counts.get(key, 0) + 1
    best: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        if row["status"] != "ok" or row.get("us") is None:
            continue
        key = (row["name"], row["direction"])
        if key not in best or row["us"] < best[key]["us"]:
            best[key] = row
    lanes = sorted({n for r in best.values() for n in r.get("baselines", {})})
    return {
        "counts": counts,
        "specs_timed": len(best),
        "geomean_tflops": geomean(r.get("tflops") for r in best.values()),
        "geomean_speedup": {
            lane: geomean(
                r["baselines"][lane]["speedup"]
                for r in best.values()
                if lane in r.get("baselines", {})
            )
            for lane in lanes
        },
    }


def _list_only(jobs: Sequence[Job], opts: Options, as_json: bool) -> int:
    from dispatch.attention_spec.explain import explain

    rows = []
    for job in jobs:
        try:
            info = explain(job.run_spec(), arch=opts.arch, num_cus=opts.num_cus)[
                job.direction
            ]
            row = {
                "name": job.name,
                "direction": job.direction,
                "supported": info["supported"],
                "candidate": (info.get("selected") or {}).get("candidate"),
                "kernel": (info.get("selected") or {}).get("kernel"),
                "reason": None if info["supported"] else info["reason"],
                "pins": job.pins,
                "offered": job.offered,
            }
        except SpecError as exc:
            row = {"name": job.name, "direction": job.direction,
                   "supported": False, "reason": str(exc)}  # fmt: skip
        rows.append(row)
        if not as_json:
            what = row.get("offered") or row.get("candidate") or "-"
            if row["supported"] and not row.get("offered") and row.get("kernel"):
                what += f" ({row['kernel']})"
            mark = "ok" if row["supported"] else "na"
            print(f"[{mark}] {job.name} {job.direction} {what}")
    if as_json:
        print(json.dumps(rows, indent=1))
    else:
        served = sum(r["supported"] for r in rows)
        print(f"{len(rows)} runs, {served} served")
    return 0


# ---------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rocke-attention-bench", description=__doc__.splitlines()[0]
    )
    p.add_argument("files", nargs="*", help="spec or spec-list files")
    p.add_argument("--mode", choices=("prod", "sweep"), default="prod")
    p.add_argument("--direction", choices=("fwd", "bwd", "both"), default="both")
    p.add_argument("--id", action="append", default=[], help="spec id substring")
    p.add_argument(
        "--label", action="append", default=[], help="keep specs with label KEY=VALUE"
    )
    p.add_argument("--limit", type=int, default=0, help="run at most N rows")
    p.add_argument("--arch", help="target arch (default: spec target, else device)")
    p.add_argument("--num-cus", type=int)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--batches", type=int, default=3)
    p.add_argument("--seed", type=int)
    p.add_argument("--check", action="store_true", help="compare to the reference")
    p.add_argument(
        "--baseline", action="append", default=[], help="baseline module:attr"
    )
    p.add_argument("--gpus", help="N or a comma list of device ids")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds per row")
    p.add_argument("--no-isolate", action="store_true", help="run in this process")
    p.add_argument("--out", help="JSONL rows (appended)")
    p.add_argument("--summary", help="write the summary JSON here")
    p.add_argument("--list-only", action="store_true", help="no GPU: list the runs")
    p.add_argument("--json", action="store_true", help="--list-only as JSON")
    p.add_argument("--sweep-level", default="production")
    p.add_argument("--tuning-sample", type=int, default=0)
    p.add_argument("--candidate-prefix", default="")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.child:
        return _child_main()
    if not args.files:
        _parser().error("give at least one spec file")
    labels = {}
    for item in args.label:
        key, sep, value = item.partition("=")
        if not sep:
            _parser().error(f"--label {item!r}: expected KEY=VALUE")
        labels[key] = value
    opts = Options(
        arch=args.arch,
        num_cus=args.num_cus,
        iters=args.iters,
        warmup=args.warmup,
        batches=args.batches,
        seed=args.seed,
        check=args.check,
        baselines=tuple(args.baseline),
    )
    try:
        jobs = iter_jobs(
            args.files, direction=args.direction, ids=args.id, labels=labels
        )
        if args.mode == "sweep":
            jobs = [
                pinned
                for job in jobs
                for pinned in sweep_pins(
                    job,
                    arch=args.arch,
                    num_cus=args.num_cus,
                    sweep_level=args.sweep_level,
                    tuning_sample=args.tuning_sample,
                    seed=args.seed or 0,
                    candidate_prefix=args.candidate_prefix,
                )
            ]
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.limit:
        jobs = jobs[: args.limit]
    if args.list_only:
        return _list_only(jobs, opts, args.json)
    if opts.baselines:
        from benchmarks.common.attention_baselines import load_baselines

        load_baselines(opts.baselines)  # fail fast on a bad path
    sink = open(args.out, "a", encoding="utf-8") if args.out else None
    try:
        rows = run_jobs(
            jobs,
            opts,
            isolate=not args.no_isolate,
            gpus=_gpu_ids(args.gpus),
            timeout=args.timeout or None,
            sink=sink,
            echo=sys.stdout,
        )
    finally:
        if sink is not None:
            sink.close()
    report = summary(rows)
    print(json.dumps(report, indent=1))
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    return 1 if any(r["status"] == "error" for r in rows) else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
