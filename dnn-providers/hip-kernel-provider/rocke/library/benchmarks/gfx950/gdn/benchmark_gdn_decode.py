#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Correctness-gate and interleave all registered gfx950 GDN decode kernels."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

from dispatch.gdn import GdnDecodeRequest, dispatch_gdn_decode, dispatch_gdn_decode_all
from kernels.gfx950.gdn_decode import GdnDecodeSpec, gdn_decode_signature, is_valid_spec

ARCH = "gfx950"
DEFAULT_BATCHES = (1, 16, 64, 256)
SCHEMA = "rocke.gdn_decode.benchmark/v1"


def registered_results(req: GdnDecodeRequest):
    """Exact registry results consumed by correctness and timing."""
    return dispatch_gdn_decode_all(req)


def _json_dumps(value, **kwargs) -> str:
    return json.dumps(value, allow_nan=False, **kwargs)


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            stream.write(_json_dumps(row, sort_keys=True) + "\n")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tensor_hash(values) -> str:
    digest = hashlib.sha256()
    for name in sorted(values):
        tensor = values[name]
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _environment() -> dict:
    from rocke.runtime.hip_module import get_device_arch

    props = torch.cuda.get_device_properties(0)
    return {
        "schema": SCHEMA,
        "hostname": os.uname().nodename,
        "gpu_name": props.name,
        "gpu_arch": get_device_arch(),
        "gpu_total_memory": props.total_memory,
        "torch": torch.__version__,
        "torch_hip": torch.version.hip,
        "python": sys.version,
        "environment": {
            name: os.environ.get(name)
            for name in (
                "ROCR_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCKE_BACKEND",
                "ROCKE_CPP_STRICT",
                "ROCKE_LLVM_FLAVOR",
                "ROCKE_COMGR_LIB",
                "LD_LIBRARY_PATH",
            )
        },
    }


def _baseline_rows(path: Path) -> dict[int, dict]:
    doc = json.loads(path.read_text())
    if doc.get("schema") != "rocke.gdn_decode.prechange_baseline/v1":
        raise ValueError(f"unsupported baseline schema in {path}")
    if doc.get("source_revision") != "260616e02ab8fc3d89b5cbd9e363a7f04641af29":
        raise ValueError("baseline source revision is not approved target")
    if doc.get("arch") != ARCH or doc.get("abi_version") != "rocke-gdn-decode/v1":
        raise ValueError("baseline arch/ABI mismatch")
    code_dir = path.parent / doc["code_dir"]
    rows = {}
    for row in doc["rows"]:
        batch = int(row["batch"])
        if batch in rows:
            raise ValueError(f"duplicate baseline batch {batch}")
        spec = GdnDecodeSpec(**row["spec"])
        ok, why = is_valid_spec(spec, arch=ARCH)
        if not ok or spec.kernel_name() != row["kernel_name"]:
            raise ValueError(f"invalid baseline identity B={batch}: {why}")
        if list(gdn_decode_signature(spec)) != row["signature"]:
            raise ValueError(f"baseline signature mismatch B={batch}")
        for kind in ("llvm", "hsaco"):
            data = (code_dir / row[f"{kind}_file"]).read_bytes()
            if _sha(data) != row[f"{kind}_sha256"] or len(data) != row[f"{kind}_bytes"]:
                raise ValueError(f"baseline {kind} mismatch for B={batch}")
        rows[batch] = dict(row, _code_dir=str(code_dir))
    return rows


def _correctness(spec, launcher, pristine, batch, *, tol=1e-2):
    from builders.gfx950.gdn.gdn_decode import launch, prepare, ref_fp32

    ref_out, ref_state = ref_fp32(spec, pristine)
    before = pristine["state"].clone()
    values, cfg = prepare(spec, pristine, batch)
    launch(launcher, values, cfg)
    torch.cuda.synchronize()
    written = pristine["write_indices"].long()
    untouched = torch.ones(values["state"].shape[0], dtype=torch.bool, device="cuda")
    untouched[written] = False
    finite_out = bool(torch.isfinite(values["out"]).all().item())
    finite_state = bool(torch.isfinite(values["state"][written]).all().item())
    out_err = (values["out"].float() - ref_out).abs().max().item()
    state_err = (values["state"].float()[written] - ref_state).abs().max().item()
    untouched_equal = bool(torch.equal(values["state"][untouched], before[untouched]))
    passed = (
        finite_out
        and finite_state
        and out_err <= tol
        and state_err <= tol
        and untouched_equal
    )
    return passed, {
        "finite_out": finite_out,
        "finite_state": finite_state,
        "out_max_abs": out_err,
        "state_max_abs": state_err,
        "untouched_equal": untouched_equal,
        "tolerance": tol,
    }


def _compile_result(result):
    from rocke.helpers.compile import compile_kernel
    from rocke.runtime.launcher import KernelLauncher

    artifact = compile_kernel(result.build(), arch=ARCH)
    launcher = KernelLauncher(
        hsaco=artifact.hsaco,
        kernel_name=artifact.kernel_name,
        signature=result.signature,
    )
    return launcher, {
        "llvm_sha256": _sha(artifact.llvm_text.encode()),
        "hsaco_sha256": _sha(bytes(artifact.hsaco)),
        "kernel_name": artifact.kernel_name,
    }


def _load_baseline(row):
    from rocke.runtime.launcher import KernelLauncher

    spec = GdnDecodeSpec(**row["spec"])
    hsaco = (Path(row["_code_dir"]) / row["hsaco_file"]).read_bytes()
    return spec, KernelLauncher(
        hsaco=hsaco,
        kernel_name=row["kernel_name"],
        signature=row["signature"],
    )


def _capture_graph(spec, launcher, pristine, batch, launches):
    from builders.gfx950.gdn.gdn_decode import launch, prepare

    values, cfg = prepare(spec, pristine, batch)
    launch(launcher, values, cfg)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(launches):
            launch(launcher, values, cfg)
    return values, graph, pristine["state"].clone()


def _percentile(values, q):
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def _run_once(args, run_index: int, output: Path) -> int:
    from builders.gfx950.gdn.gdn_decode import make_inputs
    from benchmarks.gfx950.gdn.environment_guard import validate_environment

    environment = validate_environment()
    env = _environment()
    if env["gpu_arch"] != ARCH:
        raise RuntimeError(f"required {ARCH}, observed {env['gpu_arch']}")
    baseline = (
        {} if args.correctness_only else _baseline_rows(args.baseline_manifest)
    )
    identity_rows, correctness_rows, samples, eager_rows = [], [], [], []
    failures = []
    arms_by_batch = {}

    for batch in args.batches:
        req = GdnDecodeRequest(batch=batch, arch=ARCH)
        candidates = tuple(
            sorted(
                registered_results(req),
                key=lambda result: result.kernel_id.selection_key,
            )
        )
        if len(candidates) != 54 or len({r.kernel_id.selection_key for r in candidates}) != 54:
            raise RuntimeError(f"B={batch}: registry returned incomplete/non-unique {len(candidates)} candidates")
        auto = dispatch_gdn_decode(req)
        pristine = make_inputs(auto.spec, batch, seed=args.seed)
        input_hash = _tensor_hash(pristine)
        arms = []
        if baseline:
            if batch not in baseline:
                raise RuntimeError(f"baseline manifest missing B={batch}")
            row = baseline[batch]
            spec, launcher = _load_baseline(row)
            arms.append(("prechange_auto", row["spec_id"], spec, launcher, row))
        launcher_cache = {}
        for arm_name, result in [("postchange_auto", auto)] + [
            ("candidate", result) for result in candidates
        ]:
            key = result.kernel_id.compile_key
            if key not in launcher_cache:
                launcher_cache[key] = _compile_result(result)
            launcher, binary = launcher_cache[key]
            identity = {
                "candidate": result.candidate.name,
                "algorithm": result.candidate.algorithm,
                "spec_id": result.candidate.spec_id,
                "request_hash": result.kernel_id.request_hash,
                "spec_hash": result.kernel_id.spec_hash,
                "compile_key": key,
                "selection_key": result.kernel_id.selection_key,
                "spec": asdict(result.spec),
                **binary,
            }
            arms.append((arm_name, result.candidate.spec_id, result.spec, launcher, identity))
        prepared = []
        for arm_name, arm_id, spec, launcher, identity in arms:
            ok, detail = _correctness(spec, launcher, pristine, batch)
            row = {
                "schema": SCHEMA,
                "run": run_index,
                "batch": batch,
                "arm": arm_name,
                "arm_id": arm_id,
                "input_hash": input_hash,
                "passed": ok,
                **detail,
            }
            correctness_rows.append(row)
            identity_rows.append(
                {"batch": batch, "arm": arm_name, "arm_id": arm_id, **identity}
            )
            if not ok:
                failures.append(row)
                continue
            if not args.correctness_only:
                values, graph, reset_state = _capture_graph(
                    spec, launcher, pristine, batch, args.launches_per_graph
                )
                prepared.append(
                    (arm_name, arm_id, values, graph, reset_state)
                )
        if failures:
            continue
        if len([arm for arm in prepared if arm[0] == "candidate"]) not in (0, 54):
            raise RuntimeError(f"B={batch}: incomplete prepared candidate set")
        arms_by_batch[batch] = prepared

    if failures:
        output.mkdir(parents=True, exist_ok=True)
        _write_jsonl(output / "correctness.jsonl", correctness_rows)
        raise RuntimeError(f"{len(failures)} correctness arms failed; no timing emitted")

    if not args.correctness_only:
        for batch, arms in arms_by_batch.items():
            for _, _, _, graph, _ in arms:
                for _ in range(args.warmup_replays):
                    graph.replay()
            torch.cuda.synchronize()
            for round_index in range(args.rounds):
                direction = "forward" if round_index % 2 == 0 else "reverse"
                ordered = arms if direction == "forward" else tuple(reversed(arms))
                for order_index, (
                    arm_name,
                    arm_id,
                    values,
                    graph,
                    reset_state,
                ) in enumerate(ordered):
                    values["state"].copy_(reset_state)
                    values["out"].zero_()
                    torch.cuda.synchronize()
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    graph.replay()
                    end.record()
                    end.synchronize()
                    elapsed = start.elapsed_time(end) * 1e3
                    samples.append(
                        {
                            "schema": SCHEMA,
                            "run": run_index,
                            "batch": batch,
                            "round": round_index,
                            "direction": direction,
                            "order_index": order_index,
                            "arm": arm_name,
                            "arm_id": arm_id,
                            "graph_launches": args.launches_per_graph,
                            "elapsed_us": elapsed,
                            "per_launch_us": elapsed / args.launches_per_graph,
                        }
                    )

    output.mkdir(parents=True, exist_ok=True)
    (output / "environment.json").write_text(
        _json_dumps(environment, indent=2, sort_keys=True) + "\n"
    )
    _write_jsonl(output / "identities.jsonl", identity_rows)
    _write_jsonl(output / "correctness.jsonl", correctness_rows)
    _write_jsonl(output / "raw-device-samples.jsonl", samples)
    return 0


def _summarize(output_dir: Path, runs: int) -> None:
    all_samples = []
    for run in range(runs):
        path = output_dir / f"run-{run}" / "raw-device-samples.jsonl"
        all_samples.extend(json.loads(line) for line in path.read_text().splitlines())
    groups = {}
    for row in all_samples:
        groups.setdefault((row["batch"], row["arm"], row["arm_id"]), {}).setdefault(row["run"], []).append(row["per_launch_us"])
    rows = []
    by_batch_arm = {}
    for (batch, arm, arm_id), run_map in sorted(groups.items()):
        if any(len(values) != 12 for values in run_map.values()) or len(run_map) != runs:
            raise RuntimeError(f"incomplete samples for B={batch} {arm}/{arm_id}")
        run_medians = [statistics.median(run_map[run]) for run in sorted(run_map)]
        row = {
            "batch": batch,
            "arm": arm,
            "arm_id": arm_id,
            "run_medians_us": run_medians,
            "overall_median_us": statistics.median(run_medians),
            "samples": sum((run_map[run] for run in sorted(run_map)), []),
        }
        rows.append(row)
        if arm in ("prechange_auto", "postchange_auto"):
            by_batch_arm[(batch, arm)] = row
    verdicts = []
    for batch in sorted({row["batch"] for row in rows}):
        pre = by_batch_arm.get((batch, "prechange_auto"))
        post = by_batch_arm.get((batch, "postchange_auto"))
        if pre is None or post is None:
            continue
        run_range = (max(pre["run_medians_us"]) - min(pre["run_medians_us"])) / pre["overall_median_us"]
        within = []
        for run in range(runs):
            vals = groups[(batch, "prechange_auto", pre["arm_id"])][run]
            within.append((_percentile(vals, .75) - _percentile(vals, .25)) / statistics.median(vals))
        noise = max(run_range, max(within))
        threshold = max(.01, 2 * noise)
        regression = post["overall_median_us"] / pre["overall_median_us"] - 1
        verdicts.append({
            "batch": batch,
            "baseline_median_us": pre["overall_median_us"],
            "postchange_median_us": post["overall_median_us"],
            "run_to_run_range": run_range,
            "max_within_iqr": max(within),
            "noise_floor": noise,
            "practical_threshold": threshold,
            "regression": regression,
            "verdict": "BLOCKED_NOISY" if threshold > .05 else ("PASS" if regression <= threshold else "FAIL"),
        })
    (output_dir / "summary.json").write_text(json.dumps({"schema": SCHEMA, "rows": rows, "verdicts": verdicts}, indent=2, sort_keys=True) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", default="1,16,64,256")
    parser.add_argument("--seed", type=int, default=2294)
    parser.add_argument("--warmup-replays", type=int, default=10)
    parser.add_argument("--launches-per-graph", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--baseline-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--worker-run", type=int)
    args = parser.parse_args(argv)
    args.batches = tuple(int(value) for value in args.batches.split(",")) if isinstance(args.batches, str) else args.batches
    if args.rounds != 12 or args.runs != 5:
        parser.error("contract runs require exactly --rounds 12 --runs 5")
    if not args.correctness_only and args.baseline_manifest is None:
        parser.error("timing mode requires --baseline-manifest")
    global torch
    import torch
    if not torch.cuda.is_available():
        print("no HIP device visible", file=sys.stderr)
        return 2
    if args.worker_run is not None or args.correctness_only:
        return _run_once(args, args.worker_run or 0, args.output_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for run in range(args.runs):
        command = [sys.executable, __file__, "--batches", ",".join(map(str, args.batches)), "--seed", str(args.seed), "--warmup-replays", str(args.warmup_replays), "--launches-per-graph", str(args.launches_per_graph), "--rounds", str(args.rounds), "--runs", str(args.runs), "--output-dir", str(args.output_dir / f"run-{run}"), "--worker-run", str(run)]
        if args.baseline_manifest:
            command += ["--baseline-manifest", str(args.baseline_manifest)]
        subprocess.run(command, check=True)
    passed = _summarize(args.output_dir, args.runs, args.batches)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
