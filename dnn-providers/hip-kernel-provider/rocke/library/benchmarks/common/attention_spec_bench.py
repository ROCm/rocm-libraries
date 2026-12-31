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
    rocke-attention-bench specs.json --num-cus 64,128,256 --group-by suite --csv r.csv

Modes:

- ``prod``: each spec on the kernel production selects (``expert`` pins honoured).
- ``sweep``: each kernel configuration dispatch offers for the spec's request
  (``iter_dispatch_attention_all`` forward, ``dispatch_attention_bwd_all``
  backward), each run as the spec with that configuration pinned in ``expert``.

Each (spec, direction, configuration) runs in its own child process (a crash or
hang costs one row; ``--no-isolate`` runs in process), spread over ``--gpus``.
Its baselines run in a second child process, never beside the rocKE lane: a
torch baseline would make rocKE compile with torch's bundled COMGR
(:func:`bench_one`).
Timing is ``--batches`` batches of ``--iters`` launches after ``--warmup``: when
``--batches > 1`` the first batch is discarded and ``us`` is the median of the
rest; ``--batches 1`` keeps that single batch. ``--timing graph`` replays one
HIP graph of ``--iters`` launches per batch instead (the row records
``timing``). ``--check`` compares against the
float64 reference (on by default in ``--mode sweep``, off in ``--mode prod``).

One JSON row per (spec, direction[, configuration]) goes to ``--out`` (JSONL)
as it finishes. Lane fields: ``status`` (``ok`` / ``na`` / ``error``), ``us``,
``tflops``, ``spread_pct``, ``max_abs``, ``mean_err``, ``rms_err``, ``checked``,
``mode``, ``is_shipped``, ``flops_model``; ``detail`` says why a row is ``na``
or ``error`` (``declined``, ``not_implemented``, ``mismatch``, ``exception``,
``timeout``, ``crash``). Baselines (``--baseline module:attr``, see
:mod:`benchmarks.common.attention_baselines`; ``hip-kernel-provider/scripts/
attention_baselines`` has AITER, torch SDPA and FlyDSL ones) add a lane each on
the same inputs, with the rocKE speedup over it. A geomean summary ends the run.

Selection: ``--id`` / ``--label`` filter, ``--stride N`` keeps every Nth
selected spec, ``--limit N`` the first N rows. ``--set PATH=VALUE`` overrides a
field of every Form A spec (``--set dtype=fp16``, ``--set mask.type=causal``;
VALUE is JSON, else a string) and ``--knob K=V`` is ``--set expert.knobs.K=V``;
the result is validated as a spec. ``--num-cus`` takes a comma list: each spec
runs once per value, and the summary names each spec's fastest value
(``best_num_cus``). In a sweep, ``--sweep-limit N`` keeps the first N
configurations of each spec and direction and ``--tuning-id-prefix`` keeps the
tuned configurations whose ``tuning_id`` starts with it.

``--group-by KEY[,KEY]`` adds per-label-value geomeans and baseline win counts
to the summary; ``--csv`` writes one flat line per row. Exit status: 1 when a
row errored, 3 when no row was timed, else 0.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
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

from rocke import assets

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
    "apply_overrides",
    "bench_one",
    "geomean",
    "iter_jobs",
    "main",
    "parse_gpu_ids",
    "read_unconverted",
    "spec_attention_flops",
    "sweep_pins",
    "write_csv",
]

ROW_SCHEMA = "rocke_attention_bench/v1"
DIRECTIONS = ("fwd", "bwd")
EXIT_NOTHING_TIMED = 3
SWEEP_TUNING_SAMPLE = 256  # --tuning-sample in a sweep when not given
# This file's own library tree (benchmarks/common/ -> library/), which an
# installed test tree has too; assets.library_root() names the source tree.
LIBRARY_ROOT = Path(__file__).resolve().parents[2]
# hip-kernel-provider/scripts: the attention_baselines package (torch, AITER, FlyDSL).
BASELINES_PATH = assets.provider_scripts_dir()
PLATFORM_PYTHON = assets.package_parent()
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
    num_cus: int | None = None  # one value of a --num-cus list; None: the options'
    run_baselines: bool = True  # a sweep runs them on one configuration per spec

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


def apply_overrides(spec: SpecOrRequest, overrides: Mapping[str, Any]) -> SpecOrRequest:
    """``spec`` with each dotted ``PATH: value`` of ``overrides`` set in its JSON,
    re-validated; a Form B request is returned unchanged, and an invalid result
    is a :class:`SpecError`."""
    if not overrides:
        return spec
    if isinstance(spec, RequestDoc):  # a request has no spec JSON to edit
        return spec
    doc = spec.to_json()
    for path, value in overrides.items():
        *parents, leaf = path.split(".")
        node = doc
        for key in parents:
            child = node.get(key)
            if not isinstance(child, dict):
                child = node[key] = {}
            node = child
        node[leaf] = value
    from dispatch.attention_spec.spec import load_spec

    return load_spec(doc)


def iter_jobs(
    files: Iterable[str],
    *,
    direction: str | None = None,
    ids: Sequence[str] = (),
    labels: Mapping[str, str] | None = None,
    stride: int = 1,
    overrides: Mapping[str, Any] | None = None,
    num_cus: Sequence[int] = (),
) -> list[Job]:
    """One job per (spec-or-request, direction[, num_cus]) of ``files``, in file
    order. ``direction`` ``fwd`` / ``bwd`` keeps that direction; ``None`` /
    ``both`` keeps all. ``stride`` keeps every Nth selected spec; ``overrides``
    go through :func:`apply_overrides`; more than one ``num_cus`` value runs
    each job once per value."""
    if stride < 1:
        raise ValueError(f"stride: {stride!r}, want an int >= 1")
    per_cus: Sequence[int | None] = list(num_cus) if len(num_cus) > 1 else [None]
    jobs = []
    selected = 0
    for file in files:
        for name, spec in load_inputs(file):
            if not _matches(spec, ids, labels or {}):
                continue
            selected += 1
            if (selected - 1) % stride:
                continue
            spec = apply_overrides(spec, overrides or {})
            for d in spec.directions:
                if direction in (None, "both", d):
                    jobs.extend(Job(name, spec, d, num_cus=c) for c in per_cus)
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
        info = explain(
            job.spec, arch=arch, num_cus=num_cus, directions=(job.direction,)
        )[job.direction]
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
    tuning_id_prefix: str = "",
    limit: int = 0,
) -> list[Job]:
    """``job`` once per kernel configuration dispatch offers for its request;
    ``limit`` > 0 keeps the first ``limit``."""
    from dispatch.attention_spec.tailor import tailor

    if job.num_cus is not None:
        num_cus = job.num_cus

    request = tailor(job.spec, arch=arch, num_cus=num_cus, directions=(job.direction,))[
        job.direction
    ].request
    shipped = _shipped_signature(job, arch=arch, num_cus=num_cus)
    out = []
    if job.direction == "fwd":
        from dispatch.attention import iter_dispatch_attention_all

        results = iter_dispatch_attention_all(
            request,
            candidate_prefix=candidate_prefix,
            tuning_id_prefix=tuning_id_prefix,
            tuning_sample=tuning_sample,
            seed=seed,
            sweep_level=sweep_level,
        )
        for result in itertools.islice(results, limit or None):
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
            if limit and len(out) >= limit:
                break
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
    tuning_id_prefix: str = "",
    limit: int = 0,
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
            tuning_id_prefix=tuning_id_prefix,
            limit=limit,
        )
        if offered:
            expanded.append(offered[0])
            expanded.extend(
                dataclasses.replace(j, run_baselines=False) for j in offered[1:]
            )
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
    timing: str = "events"
    # The loaded baselines' names (lane keys), for the lanes of a baselines
    # process that timed out or crashed; else those lanes use ``baselines``.
    baseline_names: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self) | {
            "baselines": list(self.baselines),
            "baseline_names": list(self.baseline_names),
        }


def _job_options(job: Job, opts: Options) -> Options:
    """``opts`` with the job's own ``num_cus`` (one value of a ``--num-cus`` list)."""
    if job.num_cus is None:
        return opts
    return dataclasses.replace(opts, num_cus=job.num_cus)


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

    opts = _job_options(job, opts)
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
        "timing": opts.timing,
        "checked": bool(opts.check),
        "is_shipped": job.is_shipped,
        "flops_model": BWD_FLOPS_MODEL if job.direction == "bwd" else FWD_FLOPS_MODEL,
        **identity_fields,
        "target": {"arch": arch, "num_cus": num_cus},
        "num_cus_swept": job.num_cus is not None,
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


def _setup_baselines(opts: Options) -> list[tuple[Any, str | None]]:
    """``(baseline, setup error)`` for each baseline of ``opts``, after calling
    its optional ``setup()``. Runs first in the baselines' own process, before
    anything there touches a HIP runtime: a library with its own HIP runtime
    (torch's) must initialize first to see the device."""
    from benchmarks.common.attention_baselines import load_baselines

    out = []
    for baseline in load_baselines(opts.baselines):
        error = None
        setup = getattr(baseline, "setup", None)
        if callable(setup):
            try:
                setup()
            except Exception as exc:  # the lane reports it
                error = f"setup: {type(exc).__name__}: {exc}"
        out.append((baseline, error))
    return out


def _baseline_lanes(
    job,
    opts,
    arch: str | None,
    rocke_us: float | None,
    flops,
    seed: int,
    baselines: list[tuple[Any, str | None]],
) -> dict[str, Any]:
    """One lane per baseline, each run on the inputs the rocKE lane ran on
    (:func:`dispatch.attention_spec.run.baseline_inputs`, built once)."""
    from benchmarks.common.attention_baselines import BaselineResult
    from dispatch.attention_spec.run import baseline_inputs

    lanes = {}
    spec = job.spec
    shared: dict[str, Any] = {}

    def inputs():
        if "value" not in shared:
            shared["value"] = baseline_inputs(
                spec, job.direction, arch=arch, num_cus=opts.num_cus, seed=seed
            )
        return shared["value"]

    for baseline, setup_error in baselines:
        try:
            ok, why = baseline.supports(spec, job.direction, arch)
            if ok and setup_error is not None:
                result = BaselineResult(status="error", reason=setup_error)
            elif not ok:
                result = BaselineResult(status="na", reason=why)
            else:
                result = baseline.run(
                    spec, job.direction, arch=arch, iters=opts.iters,
                    warmup=opts.warmup, batches=opts.batches,
                    seed=seed, check=opts.check, inputs=inputs(),
                )  # fmt: skip
        except Exception as exc:  # a baseline's failure is its lane's, not the row's
            result = BaselineResult(
                status="error", reason=f"{type(exc).__name__}: {exc}"
            )
        lanes[baseline.name] = _lane(rocke_us, result, flops)
    return lanes


def bench_rocke(job: Job, opts: Options) -> dict[str, Any]:
    """The rocKE lane of ``job`` in this process: one row, ``baselines`` empty.
    Loads no baseline (see :func:`bench_one` for why)."""
    opts = _job_options(job, opts)
    row = _row_skeleton(job, opts)
    flops = spec_attention_flops(job.spec, job.direction)
    _rocke_lane(job, opts, row, flops, _effective_seed(job.spec, opts))
    return row


def bench_baselines(
    job: Job, opts: Options, *, arch: str | None, rocke_us: float | None
) -> dict[str, Any]:
    """The baseline lanes of ``job`` in this process, against a rocKE lane on
    ``arch`` that took ``rocke_us``. Each baseline's ``setup()`` runs first."""
    opts = _job_options(job, opts)
    baselines = _setup_baselines(opts)
    flops = spec_attention_flops(job.spec, job.direction)
    seed = _effective_seed(job.spec, opts)
    return _baseline_lanes(job, opts, arch, rocke_us, flops, seed, baselines)


def bench_one(job: Job, opts: Options) -> dict[str, Any]:
    """Run ``job``'s rocKE lane in this process, then its baselines in a child
    process of their own; one row. The baselines run whatever the rocKE lane's
    outcome (unless a sweep runs them on another configuration).

    The two never share a process. A torch baseline loads torch's bundled HIP
    runtime and COMGR, and rocKE then binds those
    (:mod:`rocke.runtime.runtime_coexistence`), so its kernels would compile
    with torch's compiler, which may be older than the installed one and
    refuse an option a kernel needs. And torch finds no device when another HIP
    runtime initialized first."""
    row = bench_rocke(job, opts)
    _add_baselines(job, opts, row, gpu=None, timeout=None)
    return row


def _add_baselines(
    job: Job, opts: Options, row: dict[str, Any], *, gpu, timeout
) -> None:
    if opts.baselines and job.run_baselines:
        row["baselines"] = _run_baselines(job, opts, row, gpu=gpu, timeout=timeout)


def _rocke_lane(job: Job, opts: Options, row: dict[str, Any], flops, seed) -> None:
    """Fill ``row`` with the rocKE run of ``job``."""
    from dispatch.attention_spec.run import run

    if job.declined_reason is not None:
        row.update(status="na", detail="declined", reason=job.declined_reason)
        return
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
            timing=opts.timing,
        )
    except SpecError as exc:
        row.update(status="na", detail="declined", reason=str(exc))
        return
    except NotImplementedError as exc:
        row.update(status="na", detail="not_implemented", reason=str(exc))
        return
    except Exception as exc:
        row.update(
            status="error",
            detail="exception",
            reason=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(limit=8),
        )
        return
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


# ------------------------------------------------------------ isolation


def _child_payload(job: Job, opts: Options, lane: str = "rocke", **extra) -> str:
    """The ``--child`` input: ``lane`` ``rocke`` runs :func:`bench_rocke`,
    ``baselines`` runs :func:`bench_baselines` with ``extra`` (``arch``,
    ``rocke_us``)."""
    return json.dumps(
        {
            "lane": lane,
            "name": job.name,
            "spec": job.spec.to_json(),
            "direction": job.direction,
            "pins": job.pins,
            "offered": job.offered,
            "is_shipped": job.is_shipped,
            "declined_reason": job.declined_reason,
            "num_cus": job.num_cus,
            "run_baselines": job.run_baselines,
            "options": opts.to_json(),
            **extra,
        }
    )


def _child_main() -> int:
    payload = json.loads(sys.stdin.read())
    if payload["lane"] == "load_baselines":
        from benchmarks.common.attention_baselines import load_baselines

        try:
            out = {"names": [b.name for b in load_baselines(payload["baselines"])]}
        except Exception as exc:  # noqa: BLE001  # reported by the parent
            out = {"error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write("\n" + json.dumps(out) + "\n")
        return 0
    options = payload["options"]
    options["baselines"] = tuple(options["baselines"])
    options["baseline_names"] = tuple(options["baseline_names"])
    job = Job(
        payload["name"],
        load_input(payload["spec"]),
        payload["direction"],
        payload["pins"],
        payload["offered"],
        payload.get("is_shipped"),
        payload.get("declined_reason"),
        payload.get("num_cus"),
        payload.get("run_baselines", True),
    )
    if payload["lane"] == "baselines":
        out = bench_baselines(
            job, Options(**options), arch=payload["arch"], rocke_us=payload["rocke_us"]
        )
    else:
        out = bench_rocke(job, Options(**options))
    sys.stdout.write("\n" + json.dumps(out) + "\n")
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


def _run_child(
    payload: str, gpu: str | None, timeout: float | None
) -> tuple[dict[str, Any] | None, tuple[str, str] | None]:
    """Run one ``--child`` process on ``payload``: ``(its JSON result, None)``,
    or ``(None, (detail, reason))`` on a ``timeout`` or ``crash``."""
    env = dict(os.environ)
    env["PYTHONPATH"] = _child_pythonpath()
    if gpu is not None:
        env["HIP_VISIBLE_DEVICES"] = gpu
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "benchmarks.common.attention_spec_bench", "--child"],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(LIBRARY_ROOT),
            env=env,
        )
    except subprocess.TimeoutExpired:
        return None, ("timeout", f"no result within {timeout}s")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line), None
            except json.JSONDecodeError:
                continue
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    return None, (
        "crash",
        f"exit {proc.returncode}: " + (tail[-1] if tail else "no output"),
    )


def _run_baselines(
    job: Job, opts: Options, row: dict[str, Any], *, gpu, timeout
) -> dict[str, Any]:
    """``row``'s baseline lanes, from a child process that runs nothing of
    rocKE's on the device (see :func:`bench_one`)."""
    payload = _child_payload(
        job, opts, "baselines", arch=row["target"]["arch"], rocke_us=row["us"]
    )
    lanes, failure = _run_child(payload, gpu, timeout)
    if lanes is not None:
        return lanes
    from benchmarks.common.attention_baselines import BaselineResult

    detail, reason = failure  # type: ignore[misc]
    result = BaselineResult(status="error", reason=f"baselines {detail}: {reason}")
    return {
        name: _lane(row["us"], result, 0.0)
        for name in (opts.baseline_names or opts.baselines)
    }


def _run_isolated(job: Job, opts: Options, gpu: str | None, timeout: float | None):
    """``job``'s row: its rocKE lane in one child process, then its baselines
    in another (:func:`bench_one`)."""
    row, failure = _run_child(_child_payload(job, opts), gpu, timeout)
    if row is None:
        detail, reason = failure  # type: ignore[misc]
        row = _row_skeleton(job, opts)
        row.update(detail=detail, reason=reason)
    _add_baselines(job, opts, row, gpu=gpu, timeout=timeout)
    if gpu is not None:
        row["gpu"] = gpu
    return row


def load_baselines_in_child(paths: Sequence[str]) -> list[str]:
    """The names of the baselines at ``paths``, loaded in a child process so
    that this one (which may run the rocKE lane) never imports a baseline's
    module; ``ValueError`` names a path that does not load."""
    payload = json.dumps({"lane": "load_baselines", "baselines": list(paths)})
    out, failure = _run_child(payload, None, None)
    if out is None:
        raise ValueError(f"--baseline: loading the baselines failed: {failure[1]}")  # type: ignore[index]
    if "error" in out:
        raise ValueError(f"--baseline: {out['error']}")
    return list(out["names"])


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
    if row.get("num_cus_swept"):
        head += f" cus={row['target']['num_cus']}"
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


def _rows_num_cus(row: Mapping[str, Any]) -> Any:
    return (row.get("target") or {}).get("num_cus")


def _lane_stats(best: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Geomean TFLOPS, and per baseline lane the geomean speedup and the rocKE
    wins (speedup > 1) / losses (< 1) over ``best``."""
    lanes = sorted({n for r in best for n in r.get("baselines", {})})
    out: dict[str, Any] = {
        "specs_timed": len(best),
        "geomean_tflops": geomean(r.get("tflops") for r in best),
        "geomean_speedup": {},
        "wins": {},
    }
    for lane in lanes:
        speedups = [
            r["baselines"][lane].get("speedup")
            for r in best
            if lane in r.get("baselines", {})
        ]
        timed = [x for x in speedups if x is not None]
        out["geomean_speedup"][lane] = geomean(timed)
        out["wins"][lane] = {
            "wins": sum(x > 1.0 for x in timed),
            "losses": sum(x < 1.0 for x in timed),
            "compared": len(timed),
        }
    return out


def _share_lanes(
    rows: Sequence[Mapping[str, Any]], best: dict[tuple[str, str], Mapping[str, Any]]
) -> None:
    """Give each best row the baseline lanes its spec's baselines ran in (a
    sweep runs them on one configuration), the speedup taken over its own time."""
    lanes_of: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        if row.get("baselines"):
            lanes_of.setdefault((row["name"], row["direction"]), row["baselines"])
    for key, row in best.items():
        lanes = lanes_of.get(key)
        if row.get("baselines") or not lanes:
            continue
        shared = {}
        for name, lane in lanes.items():
            us = lane.get("us")
            shared[name] = {
                **lane,
                "speedup": us / row["us"] if us and row["us"] else None,
            }
        best[key] = {**row, "baselines": shared}


def summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    unconverted: Sequence[Mapping[str, str]] = (),
    group_by: Sequence[str] = (),
) -> dict[str, Any]:
    """Counts per status and detail; geomean TFLOPS and per-baseline speedups
    and win counts over ``ok`` rows (in a sweep, the best configuration of each
    spec and direction; checked rows take precedence over unchecked rows when
    any exist for a spec, and ``shipped_geomean_tflops`` / ``best_over_shipped``
    compare against the shipped configuration when present). Rows of a
    ``--num-cus`` list count each spec once, at its fastest value
    (``best_num_cus``), with ``geomean_tflops_by_num_cus`` per value.
    ``group_by`` label keys add the same statistics per label value."""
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
    _share_lanes(rows, best)
    stats = _lane_stats(list(best.values()))
    best_g = stats["geomean_tflops"]
    shipped_g = geomean(r.get("tflops") for r in shipped.values()) if shipped else None
    report: dict[str, Any] = {"counts": counts, **stats}
    swept = [r for r in rows if r.get("num_cus_swept")]
    if swept:
        report["best_num_cus"] = {
            f"{name}/{direction}": _rows_num_cus(r)
            for (name, direction), r in best.items()
            if r.get("num_cus_swept")
        }
        by_cus: dict[Any, list[Mapping[str, Any]]] = {}
        for (name, direction), group in by_key.items():
            fastest: dict[Any, Mapping[str, Any]] = {}
            for r in group:
                cus = _rows_num_cus(r)
                if cus not in fastest or r["us"] < fastest[cus]["us"]:
                    fastest[cus] = r
            for cus, r in fastest.items():
                by_cus.setdefault(cus, []).append(r)
        report["geomean_tflops_by_num_cus"] = {
            str(cus): geomean(r.get("tflops") for r in group)
            for cus, group in sorted(by_cus.items(), key=lambda kv: str(kv[0]))
        }
    if group_by:
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for r in best.values():
            labels = r.get("labels") or {}
            key = ",".join(f"{k}={labels.get(k, '-')}" for k in group_by)
            groups.setdefault(key, []).append(r)
        report["groups"] = {key: _lane_stats(groups[key]) for key in sorted(groups)}
    if shipped_g is not None:
        report["shipped_geomean_tflops"] = shipped_g
        if best_g is not None and shipped_g > 0:
            report["best_over_shipped"] = best_g / shipped_g
    if unconverted:
        report["unconverted"] = list(unconverted)
    return report


CSV_FIELDS = (
    "name", "id", "label", "direction", "arch", "num_cus", "mode", "status",
    "detail", "candidate", "kernel_name", "tuning_id", "us", "tflops",
    "spread_pct", "max_abs", "checked", "is_shipped", "reason",
)  # fmt: skip


def write_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    """One line per row: :data:`CSV_FIELDS`, then ``label.KEY`` per label key
    and ``BASELINE.us`` / ``BASELINE.speedup`` per baseline lane seen."""
    label_keys = sorted({k for r in rows for k in (r.get("labels") or {})})
    lanes = sorted({n for r in rows for n in r.get("baselines") or {}})
    header = [
        *CSV_FIELDS,
        *(f"label.{k}" for k in label_keys),
        *(f"{lane}.{f}" for lane in lanes for f in ("status", "us", "speedup")),
    ]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(header)
        for r in rows:
            target = r.get("target") or {}
            line = [
                target.get(f) if f in ("arch", "num_cus") else r.get(f)
                for f in CSV_FIELDS
            ]
            line += [(r.get("labels") or {}).get(k) for k in label_keys]
            for lane in lanes:
                got = (r.get("baselines") or {}).get(lane) or {}
                line += [got.get("status"), got.get("us"), got.get("speedup")]
            out.writerow(["" if v is None else v for v in line])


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
                cus = job.num_cus if job.num_cus is not None else opts.num_cus
                info = explain(
                    job.run_spec(),
                    arch=opts.arch,
                    num_cus=cus,
                    directions=(job.direction,),
                )[job.direction]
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


def _int_list(value: str) -> list[int]:
    try:
        out = [int(v) for v in value.split(",") if v.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r}: want an int or a comma list")
    if not out or any(v < 1 for v in out):
        raise argparse.ArgumentTypeError(f"{value!r}: want positive ints")
    return out


def _json_or_str(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _overrides(parser, sets: Sequence[str], knobs: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for flag, items, prefix in (
        ("--set", sets, ""),
        ("--knob", knobs, "expert.knobs."),
    ):
        for item in items:
            path, sep, value = item.partition("=")
            if not sep or not path or any(not p for p in path.split(".")):
                parser.error(
                    f"{flag} {item!r}: expected {'PATH' if not prefix else 'K'}=VALUE"
                )
            out[prefix + path] = _json_or_str(value)
    return out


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
    p.add_argument("--stride", type=int, default=1, help="keep every Nth selected spec")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="override a Form A spec field (VALUE is JSON, else a string)",
    )
    p.add_argument(
        "--knob",
        action="append",
        default=[],
        metavar="K=V",
        help="pin an expert knob (--set expert.knobs.K=V; prod mode only)",
    )
    p.add_argument("--arch", help="target arch (default: spec target, else device)")
    p.add_argument(
        "--num-cus",
        type=_int_list,
        help="CU count, or a comma list to run each spec at every value",
    )
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--batches", type=int, default=3)
    p.add_argument(
        "--timing",
        choices=("events", "graph"),
        default="events",
        help="rocKE lane timing: per-launch device events (default), or one HIP "
        "graph of --iters launches replayed per batch (no host enqueue cost); "
        "baselines keep their own timing",
    )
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
    p.add_argument(
        "--baselines-path",
        default=str(BASELINES_PATH),
        help="directory put on the import path for --baseline "
        "(default: hip-kernel-provider/scripts, the attention_baselines package)",
    )
    p.add_argument("--gpus", help="N or a comma list of device ids (isolated only)")
    p.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="seconds per child process: a row's rocKE lane, and its baselines "
        "(default 600; isolated only)",
    )
    p.add_argument(
        "--no-isolate",
        action="store_true",
        help="run the rocKE lane in this process (baselines still run in a child)",
    )
    p.add_argument("--out", help="JSONL rows (appended)")
    p.add_argument("--summary", help="write the summary JSON here")
    p.add_argument("--csv", help="write one CSV line per row here")
    p.add_argument(
        "--group-by",
        type=lambda v: [k for k in v.split(",") if k],
        default=[],
        metavar="KEY[,KEY]",
        help="summary statistics per value of these spec labels",
    )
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
        default=None,
        help=f"forward-only tuning sample size for --sweep-level full "
        f"(sweep mode only; default {SWEEP_TUNING_SAMPLE})",
    )
    p.add_argument(
        "--candidate-prefix",
        default="",
        help="candidate name prefix filter (sweep mode only)",
    )
    p.add_argument(
        "--tuning-id-prefix",
        default="",
        help="forward-only tuning_id prefix filter (sweep mode only)",
    )
    p.add_argument(
        "--sweep-limit",
        type=int,
        default=0,
        help="at most N configurations per spec and direction (sweep mode only)",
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
    fwd_only = (
        args.sweep_level != "production"
        or args.tuning_sample is not None
        or args.tuning_id_prefix != ""
    )
    if args.mode == "prod" and (
        fwd_only or args.candidate_prefix != "" or args.sweep_limit != 0
    ):
        parser.error(
            "--sweep-level, --tuning-sample, --tuning-id-prefix, --candidate-prefix "
            "and --sweep-limit require --mode sweep"
        )
    if args.mode == "sweep" and args.knob:
        parser.error("--knob pins one configuration; a sweep pins its own")
    if args.direction == "bwd" and fwd_only:
        parser.error(
            "--sweep-level, --tuning-sample and --tuning-id-prefix apply to "
            "forward sweeps only"
        )
    if args.stride < 1 or args.sweep_limit < 0:
        parser.error("--stride must be >= 1 and --sweep-limit >= 0")
    overrides = _overrides(parser, args.set, args.knob)
    num_cus_list = args.num_cus or []
    labels = {}
    for item in args.label:
        key, sep, value = item.partition("=")
        if not sep:
            parser.error(f"--label {item!r}: expected KEY=VALUE")
        labels[key] = value
    check = (args.mode == "sweep") if args.check is None else bool(args.check)
    opts = Options(
        arch=args.arch,
        num_cus=num_cus_list[0] if len(num_cus_list) == 1 else None,
        iters=args.iters,
        warmup=args.warmup,
        batches=args.batches,
        seed=args.seed,
        check=check,
        baselines=tuple(args.baseline),
        mode=args.mode,
        timing=args.timing,
    )
    unconverted = read_unconverted(args.files)
    try:
        jobs = iter_jobs(
            args.files,
            direction=args.direction,
            ids=args.id,
            labels=labels,
            stride=args.stride,
            overrides=overrides,
            num_cus=num_cus_list,
        )
        if args.mode == "sweep":
            if fwd_only and any(j.direction == "bwd" for j in jobs):
                if not any(j.direction == "fwd" for j in jobs):
                    parser.error(
                        "--sweep-level, --tuning-sample and --tuning-id-prefix "
                        "apply to forward sweeps only"
                    )
                print(
                    "warning: --sweep-level, --tuning-sample and --tuning-id-prefix "
                    "apply to forward sweeps only; backward jobs use default sweep",
                    file=sys.stderr,
                )
            jobs = _expand_sweep(
                jobs,
                arch=args.arch,
                num_cus=opts.num_cus,
                sweep_level=args.sweep_level,
                tuning_sample=(
                    SWEEP_TUNING_SAMPLE
                    if args.tuning_sample is None
                    else args.tuning_sample
                ),
                seed=args.seed or 0,
                candidate_prefix=args.candidate_prefix,
                tuning_id_prefix=args.tuning_id_prefix,
                limit=args.sweep_limit,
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
        if args.baselines_path and args.baselines_path not in sys.path:
            sys.path.insert(0, args.baselines_path)  # children inherit sys.path
        try:  # fail fast on a bad path, without importing a baseline here
            names = load_baselines_in_child(opts.baselines)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        opts = dataclasses.replace(opts, baseline_names=tuple(names))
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
    report = summary(rows, unconverted=unconverted, group_by=args.group_by)
    print(json.dumps(report, indent=1))
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    if args.csv:
        write_csv(rows, args.csv)
    if any(r["status"] == "error" for r in rows):
        return 1
    # with --iters 0 (check only) a passing row has no time and still counts
    measured = any(
        r["status"] == "ok" and (args.iters <= 0 or r.get("us") is not None)
        for r in rows
    )
    if rows and not measured:
        return EXIT_NOTHING_TIMED
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
