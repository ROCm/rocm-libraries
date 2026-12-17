# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""One attention benchmark harness over attention spec files.

Runs every spec of one or more spec files (single specs or
``rocke_attention_specs/v1`` lists, e.g. from
:mod:`benchmarks.common.attention_spec_convert`), forward and backward, on the
device's arch, through :func:`dispatch.attention_spec.run.run`::

    rocke-attention-bench specs.json --arch gfx950 --list-only   # no GPU
    rocke-attention-bench specs.json --iters 20 --batches 5 --out rows.jsonl
    rocke-attention-bench specs.json --mode sweep --sweep-level full --gpus 8

Modes:

- ``prod``: each spec on the kernel production selects (``expert`` pins honoured).
- ``sweep``: each kernel configuration dispatch offers for the spec's request
  (``iter_dispatch_attention_all`` forward, ``dispatch_attention_bwd_all``
  backward), each run as the spec with that configuration pinned in ``expert``.

Each (spec, direction, configuration) runs in its own child process (a crash or
hang costs one row; ``--no-isolate`` runs in process), spread over ``--gpus``.
Timing is ``--batches`` batches of ``--iters`` launches after ``--warmup``: when
``--batches > 1`` the first batch is discarded and ``us`` is the median of the
rest; ``--batches 1`` keeps that single batch. ``--check`` compares against the
float64 reference (on by default in ``--mode sweep``, off in ``--mode prod``).

One JSON row per (spec, direction[, configuration]) goes to ``--out`` (JSONL)
as it finishes. Lane fields: ``status`` (``ok`` / ``na`` / ``error``), ``us``,
``tflops``, ``spread_pct``, ``max_abs``, ``mean_err``, ``rms_err``, ``checked``,
``mode``, ``is_shipped``, ``flops_model``; ``detail`` says why a row is ``na``
or ``error`` (``declined``, ``not_implemented``, ``mismatch``, ``exception``,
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
from pathlib import Path
from typing import Any, TextIO

from benchmarks.common.attention_flops import attended_pairs
from dispatch.attention_spec.inputs import SpecOrRequest, load_input, load_inputs
from dispatch.attention_spec.request_input import (
    RequestDoc,
    request_identity,
    resolve_request_target,
)
from dispatch.attention_spec.spec import (
    AttentionSpec,
    Expert,
    SpecError,
    spec_identity,
)

__all__ = [
    "Job",
    "bench_one",
    "geomean",
    "iter_jobs",
    "main",
    "parse_gpu_ids",
    "read_unconverted",
    "spec_attention_flops",
    "sweep_pins",
]

ROW_SCHEMA = "rocke_attention_bench/v1"
DIRECTIONS = ("fwd", "bwd")
LIBRARY_ROOT = Path(__file__).resolve().parents[2]
PLATFORM_PYTHON = LIBRARY_ROOT.parent / "platform" / "python"
FWD_FLOPS_MODEL = "2*Hq*(Dqk+Dv)*pairs"
BWD_FLOPS_MODEL = "2*Hq*(3*Dqk+2*Dv)*pairs"

# ----------------------------------------------------------------- the jobs


def _pin_request_doc(
    doc: RequestDoc, direction: str, pins: Mapping[str, Any]
) -> RequestDoc:
    """Replace ``algorithm`` / ``spec_id`` / ``tuning_id`` / ``tuning_knobs`` on a Form B doc."""
    if direction == "fwd":
        assert doc.fwd is not None
        req = doc.fwd.request
        updates: dict[str, Any] = {}
        for key in ("algorithm", "spec_id", "tuning_id"):
            if pins.get(key) is not None:
                updates[key] = pins[key]
        if pins.get("knobs") is not None:
            updates["tuning_knobs"] = tuple(sorted(pins["knobs"].items()))
        new_req = dataclasses.replace(req, **updates) if updates else req
        return dataclasses.replace(
            doc, fwd=dataclasses.replace(doc.fwd, request=new_req)
        )
    assert doc.bwd is not None
    req = doc.bwd.request
    updates = {}
    for key in ("algorithm", "spec_id"):
        if pins.get(key) is not None:
            updates[key] = pins[key]
    new_req = dataclasses.replace(req, **updates) if updates else req
    return dataclasses.replace(doc, bwd=dataclasses.replace(doc.bwd, request=new_req))


@dataclass(frozen=True)
class Job:
    """One (spec-or-request, direction) to run; ``pins`` is the sweep configuration."""

    name: str
    spec: SpecOrRequest
    direction: str
    pins: Mapping[str, Any] | None = None
    offered: str | None = None  # the kernel the sweep offered for these pins
    is_shipped: bool | None = None
    declined_reason: str | None = None

    def run_spec(self) -> SpecOrRequest:
        if self.pins is None:
            return self.spec
        if isinstance(self.spec, RequestDoc):
            return _pin_request_doc(self.spec, self.direction, self.pins)
        return dataclasses.replace(self.spec, expert=Expert(**self.pins))


def _matches(spec: SpecOrRequest, ids: Sequence[str], labels: Mapping[str, str]):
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
    """One job per (spec-or-request, direction) of ``files``, in file order.
    ``direction`` ``fwd`` / ``bwd`` keeps that direction; ``None`` / ``both``
    keeps all."""
    jobs = []
    for file in files:
        for name, spec in load_inputs(file):
            if not _matches(spec, ids, labels or {}):
                continue
            for d in spec.directions:
                if direction in (None, "both", d):
                    jobs.append(Job(name, spec, d))
    return jobs


def read_unconverted(files: Iterable[str]) -> list[dict[str, str]]:
    """Collect ``meta.unconverted`` entries from any spec-list files."""
    out: list[dict[str, str]] = []
    for file in files:
        try:
            doc = json.loads(Path(file).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, Mapping):
            continue
        meta = doc.get("meta")
        if not isinstance(meta, Mapping):
            continue
        for entry in meta.get("unconverted") or ():
            if isinstance(entry, Mapping):
                out.append(
                    {
                        "file": Path(file).name,
                        "item": str(entry.get("item", "?")),
                        "reason": str(entry.get("reason", "")),
                    }
                )
    return out


def _shipped_signature(
    job: Job, *, arch: str | None, num_cus: int | None
) -> tuple[str | None, str | None, str | None] | None:
    """``(algorithm, spec_id, tuning_id)`` production dispatch selects for ``job``."""
    from dispatch.attention_spec.explain import explain

    try:
        info = explain(job.spec, arch=arch, num_cus=num_cus)[job.direction]
    except SpecError:
        return None
    if not info.get("supported"):
        return None
    sel = info.get("selected") or {}
    kid = info.get("kernel_id") or {}
    return (
        sel.get("algorithm"),
        sel.get("spec_id") or kid.get("spec_id"),
        kid.get("tuning_id") or None,
    )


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
    shipped = _shipped_signature(job, arch=arch, num_cus=num_cus)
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
            tid = getattr(spec, "tuning_id", "") or None
            if tid:
                pins["tuning_id"] = tid
                pins["knobs"] = dict(getattr(spec, "knobs", ()) or ())
            sig = (result.candidate.algorithm, result.candidate.spec_id, tid)
            out.append(
                dataclasses.replace(
                    job,
                    pins=pins,
                    offered=_kernel(spec),
                    is_shipped=(shipped is not None and sig == shipped),
                )
            )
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
            sig = (result.candidate.algorithm, result.candidate.spec_id, None)
            out.append(
                dataclasses.replace(
                    job,
                    pins=pins,
                    offered=name,
                    is_shipped=(shipped is not None and sig == shipped),
                )
            )
    return out


def _expand_sweep(
    jobs: Sequence[Job],
    *,
    arch: str | None,
    num_cus: int | None,
    sweep_level: str,
    tuning_sample: int,
    seed: int,
    candidate_prefix: str,
) -> list[Job]:
    expanded: list[Job] = []
    for job in jobs:
        offered = sweep_pins(
            job,
            arch=arch,
            num_cus=num_cus,
            sweep_level=sweep_level,
            tuning_sample=tuning_sample,
            seed=seed,
            candidate_prefix=candidate_prefix,
        )
        if offered:
            expanded.extend(offered)
        else:
            expanded.append(
                dataclasses.replace(job, declined_reason="no configuration offered")
            )
    return expanded


def _kernel(spec: Any) -> str:
    name = getattr(spec, "kernel_name", None)
    return str(name()) if callable(name) else type(spec).__name__


# ------------------------------------------------------------------ metrics


def _request_pairs_and_dims(
    doc: RequestDoc, direction: str
) -> tuple[int, int, int, int]:
    """``(pairs, hq, dqk, dv)`` for a Form B :class:`RequestDoc`."""
    from dispatch.attention_spec.run import request_reference_band
    from dispatch.attention_spec.tailor import Tailored

    if direction == "fwd":
        assert doc.fwd is not None
        entry = doc.fwd
        req = entry.request
        rt = entry.runtime
        if rt is not None and rt.seq_lens_q is not None and rt.seq_lens_kv is not None:
            seqs = list(zip(rt.seq_lens_q, rt.seq_lens_kv))
        else:
            seqs = [(req.seqlen_q, req.seqlen_k)] * req.batch
        t = Tailored("fwd", req, entry.scale, source="request", doc=doc, runtime=rt)
        band = request_reference_band(t)
        hq, dqk, dv = req.nhead_q, req.hdim_q, req.hdim_v
    else:
        assert doc.bwd is not None
        entry = doc.bwd
        req = entry.request
        p = req.problem
        rt = entry.runtime
        if rt is not None and rt.seq_lens_q is not None and rt.seq_lens_kv is not None:
            seqs = list(zip(rt.seq_lens_q, rt.seq_lens_kv))
        else:
            seqs = [(p.s_q, p.s_kv)] * p.b
        t = Tailored(
            "bwd", req, p.resolved_scale(), source="request", doc=doc, runtime=rt
        )
        band = request_reference_band(t)
        hq, dqk, dv = p.h_q, p.d_qk, p.d_v

    left_w = int(band["left_bound"])
    window = 0 if left_w < 0 else left_w + 1
    right = int(band["right_bound"])
    align = "top_left" if band["top_left"] else "bottom_right"
    pairs = sum(
        attended_pairs(
            sq,
            skv,
            causal=False,
            sliding_window=window,
            right_bound=right,
            align=align,
        )
        for sq, skv in seqs
    )
    return pairs, hq, dqk, dv


def _spec_pairs(spec: AttentionSpec) -> int:
    """Total attended query-key pairs across the batch via ``attended_pairs``."""
    mask = spec.mask
    if mask.type == "none":
        causal, window, right, align = False, 0, -1, "bottom_right"
    elif mask.type == "causal":
        causal, window, right, align = True, 0, 0, mask.align
    else:
        causal = False
        window = 0 if mask.left is None else int(mask.left)
        right = -1 if mask.right is None else int(mask.right)
        align = mask.align
    if spec.varlen is not None:
        seqs = zip(spec.varlen.seq_lens_q, spec.varlen.seq_lens_kv)
    else:
        seqs = [(spec.seq_len.q, spec.seq_len.kv)] * spec.batch
    return sum(
        attended_pairs(
            sq,
            skv,
            causal=causal,
            sliding_window=window,
            right_bound=right,
            align=align,
        )
        for sq, skv in seqs
    )


def spec_attention_flops(spec: SpecOrRequest, direction: str) -> float:
    """Matmul FLOPs of one ``direction`` launch.

    Forward counts the two matmuls (``Q@K^T`` + ``P@V``):
    ``2 * Hq * (D_qk + D_v) * pairs``.
    Backward counts the five matmuls (``Q@K^T``, ``dO@V^T``, ``dS@K``,
    ``dS^T@Q``, ``P^T@dO``): ``2 * Hq * (3 * D_qk + 2 * D_v) * pairs``
    (equals ``2.5x`` forward when ``D_qk == D_v``).
    """
    if isinstance(spec, RequestDoc):
        pairs, hq, dqk, dv = _request_pairs_and_dims(spec, direction)
    else:
        pairs = _spec_pairs(spec)
        hq, dqk, dv = spec.heads.q, spec.head_dim.qk, spec.head_dim.v
    if direction == "bwd":
        return 2.0 * hq * (3 * dqk + 2 * dv) * pairs
    return 2.0 * hq * (dqk + dv) * pairs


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
    mode: str = "prod"

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self) | {"baselines": list(self.baselines)}


def _effective_seed(spec: SpecOrRequest, opts: Options) -> int:
    if opts.seed is not None:
        return int(opts.seed)
    if spec.inputs is not None and spec.inputs.seed is not None:
        return int(spec.inputs.seed)
    return 0


def _row_pins(job: Job) -> dict[str, Any] | None:
    if job.pins is not None:
        return dict(job.pins)
    if isinstance(job.spec, RequestDoc):
        entry = job.spec.fwd if job.direction == "fwd" else job.spec.bwd
        assert entry is not None
        req = entry.request
        out: dict[str, Any] = {}
        for key in ("algorithm", "spec_id", "tuning_id"):
            val = getattr(req, key, "auto")
            if val and val != "auto":
                out[key] = val
        knobs = getattr(req, "tuning_knobs", ())
        if knobs:
            out["knobs"] = dict(knobs)
        return out or None
    if job.spec.expert is not None:
        return job.spec.expert.to_json()
    return None


def _row_skeleton(job: Job, opts: Options) -> dict[str, Any]:
    from dispatch.attention_spec.target import resolve_target

    spec = job.spec
    if isinstance(spec, RequestDoc):
        try:
            resolved = resolve_request_target(
                spec, arch=opts.arch, num_cus=opts.num_cus
            )
            entry = resolved.fwd if job.direction == "fwd" else resolved.bwd
            assert entry is not None
            arch = entry.request.arch
            num_cus = (
                (entry.request.num_cus or None)
                if job.direction == "fwd"
                else entry.request.problem.num_cus
            )
        except SpecError:
            arch, num_cus = opts.arch, opts.num_cus
        identity_fields = {
            "form": "request",
            "request_identity": request_identity(spec, job.direction),
            "request": spec.normalized(job.direction),
        }
    else:
        try:
            arch, num_cus = resolve_target(spec, opts.arch, opts.num_cus)
        except SpecError:
            arch, num_cus = opts.arch, opts.num_cus
        identity_fields = {
            "spec_identity": spec_identity(spec, job.direction),
            "spec": spec.normalized(job.direction),
        }
    row: dict[str, Any] = {
        "schema": ROW_SCHEMA,
        "name": job.name,
        "id": spec.id,
        "label": spec.label,
        "labels": dict(spec.labels or {}),
        "direction": job.direction,
        "mode": opts.mode,
        "checked": bool(opts.check),
        "is_shipped": job.is_shipped,
        "flops_model": BWD_FLOPS_MODEL if job.direction == "bwd" else FWD_FLOPS_MODEL,
        **identity_fields,
        "target": {"arch": arch, "num_cus": num_cus},
        "pins": _row_pins(job),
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


def _baseline_lanes(job, row, opts, flops, seed: int) -> dict[str, Any]:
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
                    seed=seed, check=opts.check,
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
    if job.declined_reason is not None:
        row.update(status="na", detail="declined", reason=job.declined_reason)
        return row
    flops = spec_attention_flops(job.spec, job.direction)
    seed = _effective_seed(job.spec, opts)
    try:
        results = run(
            job.run_spec(),
            arch=opts.arch,
            num_cus=opts.num_cus,
            check=opts.check,
            iters=opts.iters,
            warmup=opts.warmup,
            batches=opts.batches,
            seed=seed,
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
    tolerance = dict(res.tolerance)
    problems = list(res.problems)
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
        errors={
            "max_abs": dict(res.max_abs),
            "tolerance": tolerance,
            "problems": problems,
        },
        status="ok",
    )
    if res.passed is False:
        reason = (
            "; ".join(problems)
            if problems
            else f"max_abs {dict(res.max_abs)} > {tolerance}"
        )
        row.update(status="error", detail="mismatch", reason=reason)
    if opts.baselines:
        row["baselines"] = _baseline_lanes(job, row, opts, flops, seed)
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
            "is_shipped": job.is_shipped,
            "declined_reason": job.declined_reason,
            "options": opts.to_json(),
        }
    )


def _child_main() -> int:
    payload = json.loads(sys.stdin.read())
    options = payload["options"]
    options["baselines"] = tuple(options["baselines"])
    job = Job(
        payload["name"],
        load_input(payload["spec"]),
        payload["direction"],
        payload["pins"],
        payload["offered"],
        payload.get("is_shipped"),
        payload.get("declined_reason"),
    )
    row = bench_one(job, Options(**options))
    sys.stdout.write("\n" + json.dumps(row) + "\n")
    return 0


def _child_pythonpath() -> str:
    entries: list[str] = []
    tests_dir = str((LIBRARY_ROOT / "tests").resolve())
    for p in (str(PLATFORM_PYTHON), str(LIBRARY_ROOT), *sys.path):
        if not p:
            continue
        try:
            resolved = str(Path(p).resolve())
        except OSError:
            resolved = p
        if resolved == tests_dir or resolved in entries:
            continue
        entries.append(resolved)
    return os.pathsep.join(entries)


def _run_isolated(job: Job, opts: Options, gpu: str | None, timeout: float | None):
    row = None
    env = dict(os.environ)
    env["PYTHONPATH"] = _child_pythonpath()
    if gpu is not None:
        env["HIP_VISIBLE_DEVICES"] = gpu
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "benchmarks.common.attention_spec_bench", "--child"],
            input=_child_payload(job, opts),
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(LIBRARY_ROOT),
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


def parse_gpu_ids(spec: str | None) -> list[str]:
    spec = str(spec or "").strip()
    if not spec:
        return []
    if spec.isdigit():
        return [str(i) for i in range(int(spec))]
    return [g.strip() for g in spec.split(",") if g.strip()]


_gpu_ids = parse_gpu_ids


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


def summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    unconverted: Sequence[Mapping[str, str]] = (),
) -> dict[str, Any]:
    """Counts per status and detail; geomean TFLOPS and per-baseline speedups
    over ``ok`` rows (in a sweep, the best configuration of each spec and
    direction; checked rows take precedence over unchecked rows when any exist
    for a spec, and ``shipped_geomean_tflops`` / ``best_over_shipped`` compare
    against the shipped configuration when present)."""
    counts: dict[str, int] = {}
    for row in rows:
        key = (
            row["status"]
            if not row.get("detail")
            else f"{row['status']}/{row['detail']}"
        )
        counts[key] = counts.get(key, 0) + 1
    by_key: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        if row["status"] != "ok" or row.get("us") is None:
            continue
        by_key.setdefault((row["name"], row["direction"]), []).append(row)
    best: dict[tuple[str, str], Mapping[str, Any]] = {}
    shipped: dict[tuple[str, str], Mapping[str, Any]] = {}
    for key, group in by_key.items():
        checked = [r for r in group if r.get("checked") is True]
        pool = checked if checked else group
        best[key] = min(pool, key=lambda r: r["us"])
        shipped_rows = [r for r in pool if r.get("is_shipped") is True]
        if shipped_rows:
            shipped[key] = min(shipped_rows, key=lambda r: r["us"])
    lanes = sorted({n for r in best.values() for n in r.get("baselines", {})})
    best_g = geomean(r.get("tflops") for r in best.values())
    shipped_g = geomean(r.get("tflops") for r in shipped.values()) if shipped else None
    report: dict[str, Any] = {
        "counts": counts,
        "specs_timed": len(best),
        "geomean_tflops": best_g,
        "geomean_speedup": {
            lane: geomean(
                r["baselines"][lane]["speedup"]
                for r in best.values()
                if lane in r.get("baselines", {})
            )
            for lane in lanes
        },
    }
    if shipped_g is not None:
        report["shipped_geomean_tflops"] = shipped_g
        if best_g is not None and shipped_g > 0:
            report["best_over_shipped"] = best_g / shipped_g
    if unconverted:
        report["unconverted"] = list(unconverted)
    return report


def _list_only(
    jobs: Sequence[Job],
    opts: Options,
    as_json: bool,
    unconverted: Sequence[Mapping[str, str]] = (),
) -> int:
    from dispatch.attention_spec.explain import explain

    rows = []
    for job in jobs:
        if job.declined_reason is not None:
            row = {
                "name": job.name,
                "direction": job.direction,
                "supported": False,
                "candidate": None,
                "kernel": None,
                "reason": job.declined_reason,
                "pins": _row_pins(job),
                "offered": job.offered,
                "is_shipped": job.is_shipped,
            }
        else:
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
                    "pins": _row_pins(job),
                    "offered": job.offered,
                    "is_shipped": job.is_shipped,
                }
            except SpecError as exc:
                row = {
                    "name": job.name,
                    "direction": job.direction,
                    "supported": False,
                    "reason": str(exc),
                    "pins": _row_pins(job),
                    "offered": job.offered,
                    "is_shipped": job.is_shipped,
                }
        rows.append(row)
        if not as_json:
            what = row.get("offered") or row.get("candidate") or "-"
            if row["supported"] and not row.get("offered") and row.get("kernel"):
                what += f" ({row['kernel']})"
            mark = "ok" if row["supported"] else "na"
            suffix = (
                f": {row['reason']}"
                if (not row["supported"] and row.get("reason"))
                else ""
            )
            print(f"[{mark}] {job.name} {job.direction} {what}{suffix}")
    if as_json:
        print(json.dumps(rows, indent=1))
    else:
        served = sum(r["supported"] for r in rows)
        print(f"{len(rows)} runs, {served} served")
        if unconverted:
            print(f"{len(unconverted)} unconverted in meta.unconverted:")
            for entry in unconverted:
                print(f"  - {entry['item']}: {entry['reason']}")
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
    p.add_argument(
        "--check",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="compare to the reference (default: on in sweep, off in prod)",
    )
    p.add_argument(
        "--baseline", action="append", default=[], help="baseline module:attr"
    )
    p.add_argument("--gpus", help="N or a comma list of device ids (isolated only)")
    p.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="seconds per row (default 600; isolated only)",
    )
    p.add_argument("--no-isolate", action="store_true", help="run in this process")
    p.add_argument("--out", help="JSONL rows (appended)")
    p.add_argument("--summary", help="write the summary JSON here")
    p.add_argument("--list-only", action="store_true", help="no GPU: list the runs")
    p.add_argument("--json", action="store_true", help="--list-only as JSON")
    p.add_argument(
        "--allow-empty",
        action="store_true",
        help="exit 0 instead of failing when filters select zero jobs",
    )
    p.add_argument(
        "--sweep-level",
        default="production",
        help="forward-only sweep level (sweep mode only)",
    )
    p.add_argument(
        "--tuning-sample",
        type=int,
        default=0,
        help="forward-only tuning sample size (sweep mode only)",
    )
    p.add_argument(
        "--candidate-prefix",
        default="",
        help="candidate name prefix filter (sweep mode only)",
    )
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.child:
        return _child_main()
    if not args.files:
        parser.error("give at least one spec file")
    if args.no_isolate and (args.gpus is not None or args.timeout is not None):
        parser.error("--gpus and --timeout cannot be used with --no-isolate")
    if args.mode == "prod" and (
        args.sweep_level != "production"
        or args.tuning_sample != 0
        or args.candidate_prefix != ""
    ):
        parser.error(
            "--sweep-level, --tuning-sample and --candidate-prefix require --mode sweep"
        )
    if args.direction == "bwd" and (
        args.sweep_level != "production" or args.tuning_sample != 0
    ):
        parser.error("--sweep-level and --tuning-sample apply to forward sweeps only")
    labels = {}
    for item in args.label:
        key, sep, value = item.partition("=")
        if not sep:
            parser.error(f"--label {item!r}: expected KEY=VALUE")
        labels[key] = value
    check = (args.mode == "sweep") if args.check is None else bool(args.check)
    opts = Options(
        arch=args.arch,
        num_cus=args.num_cus,
        iters=args.iters,
        warmup=args.warmup,
        batches=args.batches,
        seed=args.seed,
        check=check,
        baselines=tuple(args.baseline),
        mode=args.mode,
    )
    unconverted = read_unconverted(args.files)
    try:
        jobs = iter_jobs(
            args.files, direction=args.direction, ids=args.id, labels=labels
        )
        if args.mode == "sweep":
            fwd_only_flags = args.sweep_level != "production" or args.tuning_sample != 0
            if fwd_only_flags and any(j.direction == "bwd" for j in jobs):
                if not any(j.direction == "fwd" for j in jobs):
                    parser.error(
                        "--sweep-level and --tuning-sample apply to forward sweeps only"
                    )
                print(
                    "warning: --sweep-level and --tuning-sample apply to forward "
                    "sweeps only; backward jobs use default sweep",
                    file=sys.stderr,
                )
            jobs = _expand_sweep(
                jobs,
                arch=args.arch,
                num_cus=args.num_cus,
                sweep_level=args.sweep_level,
                tuning_sample=args.tuning_sample,
                seed=args.seed or 0,
                candidate_prefix=args.candidate_prefix,
            )
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not jobs and not args.allow_empty:
        print("error: no jobs selected (pass --allow-empty to allow)", file=sys.stderr)
        return 2
    if args.limit:
        jobs = jobs[: args.limit]
    if args.list_only:
        return _list_only(jobs, opts, args.json, unconverted=unconverted)
    if opts.baselines:
        from benchmarks.common.attention_baselines import load_baselines

        load_baselines(opts.baselines)  # fail fast on a bad path
    timeout = 600.0 if args.timeout is None else (args.timeout or None)
    sink = open(args.out, "a", encoding="utf-8") if args.out else None
    try:
        rows = run_jobs(
            jobs,
            opts,
            isolate=not args.no_isolate,
            gpus=parse_gpu_ids(args.gpus),
            timeout=timeout,
            sink=sink,
            echo=sys.stdout,
        )
    finally:
        if sink is not None:
            sink.close()
    report = summary(rows, unconverted=unconverted)
    print(json.dumps(report, indent=1))
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    return 1 if any(r["status"] == "error" for r in rows) else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
