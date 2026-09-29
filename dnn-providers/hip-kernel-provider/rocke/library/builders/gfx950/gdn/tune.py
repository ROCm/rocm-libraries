#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Measure every legal GDN decode candidate exposed by the registry."""

from __future__ import annotations

import math
import argparse
import sys

import torch

from builders.gfx950.gdn.gdn_decode import (
    TOL,
    launch,
    launcher_for,
    make_inputs,
    prepare,
    ref_fp32,
)
from dispatch.gdn import GdnDecodeRequest, dispatch_gdn_decode, dispatch_gdn_decode_all

ARCH = "gfx950"
DEFAULT_BATCHES = (1, 16, 64, 256)


def device_us(values, cfg, launcher, reps: int = 32):
    """Per-launch device time from a replayed graph, or None if capture fails."""
    for _ in range(10):
        launch(launcher, values, cfg)
    torch.cuda.synchronize()
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(reps):
                launch(launcher, values, cfg)
    except Exception:
        torch.cuda.synchronize()
        return None
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(20):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end) * 1e3 / reps)
    return best


def sweep_batch(batch: int, results):
    """Return correct, timed registry candidates for one batch, fastest first."""
    base = results[0].spec
    inp = make_inputs(base, batch)
    ref_out, ref_state = ref_fp32(base, inp)
    written = inp["write_indices"].long()
    untouched = torch.ones(
        inp["state"].shape[0], dtype=torch.bool, device=inp["state"].device
    )
    untouched[written] = False

    rows = []
    for result in results:
        spec = result.spec
        tile = (spec.num_warps, spec.warp_threads_k, spec.blocks_per_v_dim)
        try:
            launcher = launcher_for(spec, arch=ARCH)
        except Exception as exc:
            print(f"  {result.candidate.spec_id} compile failed: {type(exc).__name__}", file=sys.stderr)
            continue
        values, cfg = prepare(spec, inp, batch)
        launch(launcher, values, cfg)
        torch.cuda.synchronize()
        err = max(
            (values["out"].float() - ref_out).abs().max().item(),
            (values["state"].float()[written] - ref_state).abs().max().item(),
        )
        if untouched.any():
            spill = (values["state"][untouched] != inp["state"][untouched]).any()
            if spill:
                err = float("inf")
        finite = bool(
            torch.isfinite(values["out"]).all()
            and torch.isfinite(values["state"][written]).all()
        )
        if not finite or not math.isfinite(err) or err > TOL:
            print(f"  {result.candidate.spec_id} INCORRECT err={err:.3e}", file=sys.stderr)
            continue
        micros = device_us(values, cfg, launcher)
        if micros is not None and math.isfinite(micros):
            rows.append((micros, tile, result.candidate.spec_id, err))
        else:
            print(
                f"  {result.candidate.spec_id} timing unavailable/non-finite",
                file=sys.stderr,
            )
    rows.sort()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batches",
        default=",".join(str(batch) for batch in DEFAULT_BATCHES),
        help="comma-separated decode batch sizes",
    )
    parser.add_argument("--top", type=int, default=8, help="rows to print per batch")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("no HIP device visible", file=sys.stderr)
        return 2

    for batch in (int(value) for value in args.batches.split(",")):
        request = GdnDecodeRequest(batch=batch, arch=ARCH)
        results = dispatch_gdn_decode_all(request)
        if len(results) != 54 or len({result.candidate.spec_id for result in results}) != 54:
            print(
                f"batch {batch}: expected 54 unique registry candidates, "
                f"got {len(results)}",
                file=sys.stderr,
            )
            return 1
        print(f"legal registry candidates for batch {batch}: {len(results)}")
        rows = sweep_batch(batch, results)
        if len(rows) != len(results):
            print(
                f"batch {batch}: only {len(rows)} of {len(results)} admitted "
                "registry candidates were correct and timeable",
                file=sys.stderr,
            )
            return 1
        auto = dispatch_gdn_decode(request)
        auto_id = auto.candidate.spec_id
        print(f"\n=== batch {batch}: top {args.top} of {len(rows)} ===")
        for micros, tile, spec_id, err in rows[: args.top]:
            mark = " <- production auto" if spec_id == auto_id else ""
            print(f"  {micros:9.3f}us  {spec_id} tile={tile} err={err:.2e}{mark}")

    print("\nProduction auto is static; measurements do not change dispatch selection.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
