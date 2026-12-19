#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GPU correctness test for D tensors with strides in the multi_d and batched
GEMM bridges: E = A @ B + D0 (+ D1), bf16, MultiDAdd.

Each case gives every D a (row stride, batch stride) as
gemm_utils.problem_d_strides maps a problem's ``d_tensors``: a bias (row stride
0), a full M x N tensor, a per-batch bias, a bias shared across the batch and
per-batch M x N slices of a larger slab. The kernel comes from the bridge's own
expand_sweep (compv3 + CShuffle; on gfx1250 also comp_tdm + TdmMultiDEpilogue
with the bias Ds in its row-broadcast mask) and is checked against an fp32
reference on the values the kernel reads (gemm_utils.d_tensor_max_rel).

Exits 77 (ctest "Skipped") without a GPU or hipcc.

Run:
  python3 tests/test_d_tensor_gpu_correctness.py
  python3 tests/test_d_tensor_gpu_correctness.py --gfx gfx942 -v
"""

import argparse
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import batched_gemm_utils as bgu  # noqa: E402
import gemm_utils as gu  # noqa: E402

log = logging.getLogger(__name__)

SKIP_EXIT = 77
TOL = 2e-2  # bf16 output rounding; a missing or misread D is off by ~0.3

# 128x128 tiles, padded; the warp tile lists cover every arch, expand_sweep keeps
# the legal ones.
_SWEEP = {
    "tile_config": {
        "tile_m": {"values": [128]},
        "tile_n": {"values": [128]},
        "tile_k": {"values": [64]},
        "warp_m": {"values": [2]},
        "warp_n": {"values": [2]},
        "warp_k": {"values": [1]},
        "warp_tile_m": {"values": [16, 32]},
        "warp_tile_n": {"values": [16, 32]},
        "warp_tile_k": {"values": [8, 16, 32]},
    },
    "trait_config": {
        "pipeline": {"values": ["compv3"]},
        "scheduler": {"values": ["intrawave"]},
        "epilogue": {"values": ["cshuffle"]},
        "pad_m": {"values": [True]},
        "pad_n": {"values": [True]},
        "pad_k": {"values": [True]},
        "persistent": {"values": [False]},
    },
}
# gfx1250 TDM kernels (unpadded, TDM clips the tails).
_TDM = {"pipeline": "comp_tdm", "epilogue": "tdm", "pad": False}


def _strides(kind, M, N):
    """(row stride, batch stride) of one D, as problem_d_strides returns it."""
    return {
        "bias": (0, 0),  # [N]
        "full": (N + 16, 0),  # [M, N] with a padded row stride
        "batch_bias": (0, N),  # [B, N]
        "shared_bias": (0, 0),  # one [N] for every batch
        "batch_full": (N, M * N),  # [B, M * N]
        "batch_slab": (N, 2 * M * N),  # first M * N of [B, 2 * M * N]
    }[kind]


# (batched, layout, batch, M, N, K, D kinds, gfx1250 TDM only)
CASES = [
    (False, "rcr", 1, 200, 320, 256, ("bias",), False),
    (False, "rcr", 1, 200, 320, 256, ("full",), False),
    (False, "rrr", 1, 256, 384, 192, ("bias", "full"), False),
    (True, "rrr", 3, 192, 256, 128, ("batch_bias",), False),
    (True, "rrr", 3, 192, 256, 128, ("shared_bias",), False),
    (True, "crr", 3, 160, 48, 256, ("batch_full", "batch_slab"), False),
    (False, "rcr", 1, 256, 384, 256, ("bias",), True),
    (True, "rrr", 3, 256, 256, 128, ("batch_bias",), True),
]


def _config(batched, layout, num_d, mask, tdm, arch, tmp):
    """The first config expand_sweep yields for the case."""
    sweep = json.loads(json.dumps(_SWEEP))
    traits = sweep["trait_config"]
    if tdm:
        traits["pipeline"]["values"] = [_TDM["pipeline"]]
        traits["epilogue"]["values"] = [_TDM["epilogue"]]
        for pad in ("pad_m", "pad_n", "pad_k"):
            traits[pad]["values"] = [_TDM["pad"]]
    d_block = {
        "elementwise_ops": {"values": ["MultiDAdd"]},
        "num_d_tensors": {"values": [num_d]},
        "d_row_broadcast_mask": {"values": [mask]},
    }
    sweep["batched_d_config" if batched else "multi_d_config"] = d_block
    path = Path(tmp) / f"sweep_{int(batched)}_{layout}_{num_d}_{mask}.json"
    path.write_text(json.dumps(sweep))
    if batched:
        configs = bgu.expand_sweep(
            str(path), arch, dtype="bf16", layout=layout, num_d_tensors=num_d
        )
    else:
        configs = gu.expand_sweep(
            str(path), arch, dtype="bf16", layout=layout + "r", variant="multi_d"
        )
    if not configs:
        raise RuntimeError("expand_sweep produced no config")
    return configs[0]


def _check(case, arch, tmp, libs):
    batched, layout, batch, M, N, K, kinds, tdm = case
    d_strides = [_strides(k, M, N) for k in kinds]
    # On TDM, the bias Ds go through the row-broadcast mask.
    mask = sum(1 << i for i, (rs, _) in enumerate(d_strides) if rs == 0) if tdm else 0
    cfg = _config(batched, layout, len(kinds), mask, tdm, arch, tmp)
    if cfg.name not in libs:
        setup = (
            bgu.setup_multiple_batched_gemm_dispatchers
            if batched
            else gu.setup_multiple_gemm_dispatchers
        )
        libs[cfg.name] = setup([cfg], verbose=log.isEnabledFor(logging.DEBUG))[0]
    so = libs[cfg.name]
    if so is None:
        return False, f"{cfg.name}: build failed"

    rng = np.random.default_rng(3)
    a_shape, b_shape = ((batch, M, K), (batch, K, N)) if batched else ((M, K), (K, N))
    A = rng.standard_normal(a_shape, np.float32) * 0.1
    B = rng.standard_normal(b_shape, np.float32) * 0.1
    Ds = gu.d_tensor_inputs(M, N, d_strides, batch)
    if batched:
        runner = bgu.GpuBatchedGemmRunner(so, arch)
        problem = bgu.BatchedGemmProblem(batch, M, N, K, d_strides=d_strides)
        result = runner.run(A, B, problem, Ds=Ds)
    else:
        runner = gu.GpuMultiDGemmRunner(so)
        problem = gu.MultiDGemmProblem(
            M, N, K, num_d=len(Ds), stride_ds=[rs for rs, _ in d_strides]
        )
        result = runner.run(A, B, Ds, problem)
    if result.status != 0:
        return False, f"{cfg.name}: status {result.status}"
    out = np.asarray(result.output, np.float32)
    if not np.all(np.isfinite(out)) or not np.any(out):
        return False, f"{cfg.name}: output is zero or not finite"
    rel = gu.d_tensor_max_rel(runner, A, B, Ds, d_strides, out)
    detail = f"{cfg.name} {'/'.join(kinds)} b{batch} {M}x{N}x{K}: max_rel={rel:.2e}"
    return rel <= TOL, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gfx", default=None, help="GPU arch (default: rocminfo)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    try:
        arch = args.gfx or bgu._get_arch()
    except Exception as exc:
        print(f"SKIP: no GPU detected ({exc})")
        return SKIP_EXIT
    if shutil.which("hipcc") is None and not Path("/opt/rocm/bin/hipcc").exists():
        print("SKIP: hipcc not found")
        return SKIP_EXIT
    # The multi_d .so links the dispatcher archive (batched does not).
    from dispatcher_build import ensure_dispatcher_static_lib

    try:
        ensure_dispatcher_static_lib()
    except RuntimeError as exc:
        print(f"FAIL: {exc}")
        return 1

    results, libs = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES:
            if case[-1] and not arch.startswith("gfx1250"):
                continue
            try:
                ok, detail = _check(case, arch, tmp, libs)
            except Exception as exc:
                ok, detail = False, f"{case}: {type(exc).__name__}: {exc}"
            results.append(ok)
            print(f"  [{'PASS' if ok else 'FAIL'}] {detail}", flush=True)
    print(f"\n{sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
