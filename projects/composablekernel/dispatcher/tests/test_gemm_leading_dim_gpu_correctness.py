#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
GPU correctness test for GEMM problems with leading dimensions (stride_A /
stride_B / stride_C) through the dispatcher bridge.

An operand's leading dimension is larger than its packed size when its rows are
padded (K=3536 stored 3584 apart) or when it is a view sliced out of a wider
buffer. Every case runs dispatcher_run_gemm_strided and compares C with an fp32
NumPy reference of the same A @ B:

  * an unpadded and a fully padded rcr kernel, fp16 and bf16, with A, B and C
    strided one at a time, together, and as a narrow view of a wide buffer;
  * the same kernels with the leading dimensions spelled out as the packed
    values, which must take the packed entry point and give the same result;
  * a weight-preshuffled kernel, which reads a repacked B: a strided B is
    reported as unsupported (-3) while strided A and C still run.

GpuGemmRunner fills the gaps of A and B with NaN bytes and the gaps of C with a
marker, so a kernel that ignores a leading dimension fails the comparison and a
write outside the M x N elements of C raises.

Returns 77 when the GPU or dispatcher build is unavailable.

Run:
  python3 test_gemm_leading_dim_gpu_correctness.py
  python3 test_gemm_leading_dim_gpu_correctness.py -v
  python3 test_gemm_leading_dim_gpu_correctness.py --gfx gfx942
"""

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codegen"))

from gemm_utils import (  # noqa: E402
    STATUS_UNSUPPORTED,
    GemmKernelConfig,
    GemmProblem,
    GpuGemmRunner,
    _resolve_arch,
    expand_sweep,
    setup_multiple_gemm_dispatchers,
)

log = logging.getLogger(__name__)

# max|out - ref| / max|ref|, the sweep driver's default --verify-tol.
TOLERANCE = 2e-2

PASS = "PASS"
FAIL = "FAIL"

# ctest SKIP_RETURN_CODE: main() returns this when the box cannot run the test
# at all, so the lane reports Skipped rather than a vacuous Passed or a Failed.
SKIP_EXIT = 77

# Mirrors gemm_utils._SUPPORTED_ARCHES; --gfx bypasses autodetection, so an
# unsupported arch is a clean skip here instead of a build failure.
_SUPPORTED_ARCHS = ("gfx90a", "gfx942", "gfx950", "gfx1250")

DTYPES = ("fp16", "bf16")
CONFIG_DIR = Path(__file__).resolve().parents[2] / "tile_engine/ops/gemm/configs"

# (M, N, K, stride_A, stride_B, stride_C); 0 leaves that operand packed. The
# kernels are rcr, so the packed leading dimensions are A: K, B: K, C: N.
# Extents are multiples of the 64x64x64 tile: the unpadded kernel runs them too.
TILE_CASES = [
    (192, 256, 320, 320, 320, 256),  # spelled out, but packed
    (192, 256, 320, 384, 0, 0),  # padded rows of A
    (192, 256, 320, 0, 352, 0),  # padded columns of B
    (192, 256, 320, 0, 0, 320),  # padded rows of C
    (192, 256, 320, 384, 352, 320),
    (128, 192, 448, 2176, 0, 1024),  # A and C are views of wider buffers
]
# Partial tiles in every dimension, padded-kernel only: rows of 3536 and 6816
# stored 3584 and 6848 apart. Padding lifts the tile-multiple rule, not the
# vector-width one: K (A and B) and N (C) stay multiples of the kernel's
# 8-element global vector width.
RAGGED_CASES = [
    (100, 200, 3536, 3584, 3584, 0),
    (50, 104, 6816, 6848, 0, 128),
]


def _has_gpu() -> bool:
    try:
        _resolve_arch(None)
        return True
    except Exception:
        return False


def _max_rel_err(C_gpu: np.ndarray, C_ref: np.ndarray) -> float:
    """Largest absolute error, relative to the largest reference magnitude."""
    g = C_gpu.astype(np.float32)
    r = C_ref.astype(np.float32)
    return float(np.max(np.abs(g - r)) / max(float(np.abs(r).max()), 1e-6))


def _standard_configs(gfx_arch: str, dtype: str) -> list[GemmKernelConfig]:
    """The first compv3 rcr kernel of the arch's CI sweep, unpadded and padded."""
    base_arch = gfx_arch.split(":")[0]
    arch_config = CONFIG_DIR / f"default_ci_config_{base_arch}.json"
    config_path = (
        arch_config if arch_config.exists() else CONFIG_DIR / "default_ci_config.json"
    )
    sweep = expand_sweep(str(config_path), arch=gfx_arch, dtype=dtype, layout="rcr")
    unpadded = next(
        cfg
        for cfg in sweep
        if cfg.pipeline == "compv3" and not (cfg.pad_m or cfg.pad_n or cfg.pad_k)
    )
    return [unpadded, replace(unpadded, pad_m=True, pad_n=True, pad_k=True)]


def _preshuffle_config(gfx_arch: str, dtype: str) -> GemmKernelConfig:
    """The rcr preshufflev2 kernel of test_preshuffle_gpu_correctness.py."""
    return GemmKernelConfig(
        dtype_a=dtype, dtype_b=dtype, dtype_c=dtype, dtype_acc="fp32",
        layout_a="row", layout_b="col", layout_c="row",
        tile_m=128, tile_n=128, tile_k=64,
        wave_m=2, wave_n=2, wave_k=1,
        warp_tile_m=16, warp_tile_n=16, warp_tile_k=32,
        pipeline="preshufflev2", scheduler="default", epilogue="cshuffle",
        pad_m=False, pad_n=False, pad_k=False, persistent=False,
        variant="preshuffle", permute_n=False,
        gfx_arch=gfx_arch,
    )  # fmt: skip


def _problem(case) -> GemmProblem:
    M, N, K, sa, sb, sc = case
    return GemmProblem(M=M, N=N, K=K, stride_A=sa, stride_B=sb, stride_C=sc)


def _run_case(runner, rng, case, label):
    """Run one case; returns (error or None, max_rel_err)."""
    problem = _problem(case)
    M, N, K = problem.M, problem.N, problem.K
    A = rng.uniform(-1.0, 1.0, (M, K)).astype(np.float32)
    B = rng.uniform(-1.0, 1.0, (K, N)).astype(np.float32)
    result = runner.run(A, B, problem)
    if result.status != 0:
        return f"{label}: status={result.status}", 0.0
    if result.output.shape != (M, N) or not np.isfinite(result.output).all():
        return f"{label}: invalid output shape or NaN/Inf", 0.0
    # The reference reads A and B rounded to the kernel's dtype, as the kernel does.
    error = _max_rel_err(result.output, runner.reference(A, B))
    if error > TOLERANCE:
        return f"{label}: max_rel_err={error:.4e} > {TOLERANCE:.1e}", error
    return None, error


def _run_leading_dims(gfx_arch: str, dtype: str) -> tuple[str, str]:
    unpadded, padded = _standard_configs(gfx_arch, dtype)
    preshuffle = _preshuffle_config(gfx_arch, dtype)
    configs = [unpadded, padded, preshuffle]
    paths = setup_multiple_gemm_dispatchers(configs, max_workers=4, verbose=False)
    if len(paths) != len(configs) or any(path is None for path in paths):
        return FAIL, f"leading_dim/{dtype}: kernel build failed"

    rng = np.random.default_rng(31)
    worst, count = 0.0, 0
    plans = [
        (unpadded, TILE_CASES),
        (padded, TILE_CASES + RAGGED_CASES),
        # Preshuffle: B stays packed. 128x128x64 tile, no padding.
        (preshuffle, [(256, 384, 256, 320, 0, 448), (128, 128, 192, 0, 0, 160)]),
    ]
    for (cfg, cases), path in zip(plans, paths):
        runner = GpuGemmRunner(path, arch=gfx_arch)
        if runner.kernel_name != cfg.name:
            return FAIL, f"registered {runner.kernel_name!r}, expected {cfg.name!r}"
        for case in cases:
            label = (
                f"{cfg.name}, MNK={'/'.join(map(str, case[:3]))}, strides={case[3:]}"
            )
            log.debug("running %s", label)
            error, max_rel = _run_case(runner, rng, case, label)
            if error:
                return FAIL, error
            worst = max(worst, max_rel)
            count += 1
        if cfg is preshuffle:
            M, N, K = 128, 128, 192
            result = runner.run(
                np.zeros((M, K), dtype=np.float32),
                np.zeros((K, N), dtype=np.float32),
                GemmProblem(M=M, N=N, K=K, stride_B=K + 64),
            )
            if result.status != STATUS_UNSUPPORTED:
                return FAIL, (
                    f"{cfg.name}: strided B returned status={result.status}, "
                    f"expected {STATUS_UNSUPPORTED} (unsupported)"
                )
            count += 1
        runner.lib.cleanup()
    return PASS, f"leading_dim/{dtype}: {count} cases, max_rel_err={worst:.4e}"


def test_gemm_leading_dim_gpu(gpu_arch, dispatcher_static_lib) -> None:
    """Build the prerequisite and verify the result whenever a GPU is available."""
    for dtype in DTYPES:
        status, detail = _run_leading_dims(gpu_arch, dtype)
        assert status == PASS, detail


def main() -> int:
    parser = argparse.ArgumentParser(
        description="GEMM leading-dimension GPU correctness test"
    )
    parser.add_argument("--gfx", default=None, help="GPU arch (default: auto-detect)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if not _has_gpu():
        print(
            "SKIP: no supported GPU detected (rocminfo); leading-dimension GPU test skipped"
        )
        return SKIP_EXIT

    gfx = args.gfx or _resolve_arch(None)
    if gfx.split(":")[0] not in _SUPPORTED_ARCHS:
        print(f"SKIP: GEMM needs one of {'/'.join(_SUPPORTED_ARCHS)}; got {gfx}")
        return SKIP_EXIT
    log.info("Running GEMM leading-dimension GPU correctness on %s", gfx)

    # Build the prerequisite the pytest entry point gets from the
    # dispatcher_static_lib fixture; ctest runs this script directly.
    from dispatcher_build import ensure_dispatcher_static_lib

    try:
        ensure_dispatcher_static_lib()
    except RuntimeError as exc:
        print(f"FAIL: could not build the dispatcher static lib: {exc}")
        return 1

    results = []
    for dtype in DTYPES:
        try:
            status, detail = _run_leading_dims(gfx, dtype)
        except FileNotFoundError as exc:
            print(f"SKIP: dispatcher not built ({exc})")
            return SKIP_EXIT
        except Exception as exc:
            status, detail = FAIL, f"leading_dim/{dtype}: exception: {exc}"
        results.append(status)
        print(f"[{status}] {detail}", flush=True)
    return 0 if all(status == PASS for status in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
