# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tile sweep benchmark for the parametric direct convolution kernels.

Three kernel families are covered:
  cpg == 1  (groups == C == K) — depthwise:   ``DirectDepthwiseSpec``, scalar fma.
  groups == 1                  — non-grouped: ``DirectNongroupedConvSpec``, LDS halo
                                 reuse + mfma_f32_32x32x16 / 16x16x32.
  cpg >= 4, cpg % 4 == 0       — grouped:     ``DirectConvSpec``, mfma_f32_16x16x16.

The variant is selected automatically from C / groups.

Run examples:
  python benchmark_direct_conv.py --N 8 --Hi 56 --Wi 56 --C 64 --K 64 --groups 64   # depthwise
  python benchmark_direct_conv.py --N 8 --Hi 56 --Wi 56 --C 64 --K 64 --groups 1    # non-grouped
  python benchmark_direct_conv.py --N 8 --Hi 56 --Wi 56 --C 1024 --K 1024 --groups 64 --verify

Kernel cache. Without cache flags every run builds its own kernels. The
kernels take N, H, W and groups as kernel arguments (the non-grouped one also C
and K), so they can instead be compiled once and reused for any matching shape:
  python benchmark_direct_conv.py --compile-all --cache-dir ./kernel_cache --jobs 0
  python benchmark_direct_conv.py --run-from-cache ./kernel_cache --N 8 --Hi 56 --Wi 56 \
      --C 1024 --K 1024 --groups 64 --verify
The capability list (filters, strides, paddings, channels per group) lives in
benchmarks/common/direct_kernel_sweep.py. ``--variants`` restricts a
``--run-from-cache`` run to some of its variants, e.g. only the single-kernel
grouped dgrad forms:
  python benchmark_direct_conv.py --run-from-cache ./kernel_cache --direction dgrad \
      --variants direct_grouped_dgrad_4c,direct_grouped_dgrad_fused ...
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import os
import struct
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import numpy as np
from rocke.numeric import storage
from rocke.numeric.compare import peak_relative_error
from rocke.runtime.host_buffers import as_u8_buffer

if TYPE_CHECKING:
    from rocke.runtime.hip_module import Runtime

os.environ.setdefault("ROCKE_CPP_QUIET_FALLBACK", "1")

from benchmarks.common import batched_timing, conv_fill
from benchmarks.common.case_results import (
    ResultsWriter,
    add_results_arg,
    add_skip_measured_arg,
    measured_keys,
    same_results_file,
)
from benchmarks.common.early_stop import EarlyStop, add_early_stop_arg, case_key
from benchmarks.common.module_cache import add_module_cache_arg
from benchmarks.common.tf32_verify import rank_verified, tf32_implies_verify
from builders.common.conv_reference import (
    conv_dgrad_reference,
    conv_fwd_reference,
    conv_wgrad_reference,
)
from kernels.common.conv_abi import conv_direct_output_dtype
from kernels.common.conv_args import ConvGeometry

# ---------------------------------------------------------------------------
# Swept parameter grids -- one source for this JIT sweep and the AOT cache
# ---------------------------------------------------------------------------

from kernels.conv.direct_aot_jobs import (
    BLOCK_GROUPS as _BLOCK_GROUPS,
    BLOCK_Q as _BLOCK_Q,
    DGRAD_BLOCK_H as _DGRAD_BLOCK_H,
    DGRAD_BLOCK_Q as _DGRAD_BLOCK_Q,
    DOUBLE_BUFFER as _DOUBLE_BUFFER,
    DW_BLOCK_W_DGRAD as _DW_BLOCK_W_DGRAD,
    DW_BLOCK_W_FWD as _DW_BLOCK_W_FWD,
    DW_BLOCK_WAVES as _DW_BLOCK_WAVES,
    DW_TILED_BLOCK_H as _DW_TILED_BLOCK_H,
    DW_TILED_BLOCK_W as _DW_TILED_BLOCK_W,
    DW_TILED_BLOCK_WAVES as _DW_TILED_BLOCK_WAVES,
    DW_TILED_UNROLL as _DW_TILED_UNROLL,
    DW_COL_BLOCK_H as _DW_COL_BLOCK_H,
    DW_COL_BLOCK_W as _DW_COL_BLOCK_W,
    GROUPED_FOLD_K32 as _GROUPED_FOLD_K32,
    dgrad_waves,
    direct_storage_dtype,
    tf32_narrow_reason,
)
from benchmarks.common.direct_kernel_sweep import _image_bytes, direct_verify_tol

# The non-grouped (groups == 1) geometry sweep lives next to the kernel, in
# ``kernels.common.conv_direct_nongrouped.nongrouped_specs``, because the useful
# tile widths depend on Wo.


# ---------------------------------------------------------------------------
# Result records
# ---------------------------------------------------------------------------


@dataclass
class Result:
    kernel_name: str
    block_q: int
    block_groups: int
    double_buffer: bool
    ms: float
    tflops: float
    gbps: float
    passed: "bool | None" = None


@dataclass
class NonGroupedResult:
    kernel_name: str
    label: str
    ms: float
    tflops: float
    gbps: float
    passed: "bool | None" = None


@dataclass
class DepthwiseResult:
    kernel_name: str
    variant: str
    block_w: int
    block_waves: int
    ms: float
    tflops: float
    gbps: float
    passed: "bool | None" = None
    # The config column for an entry _dw_config_label cannot describe (the
    # output-stationary kernel's tile).
    label: "str | None" = None
    # Output-row tile of the col variant; None for preload and spatial.
    block_h: "int | None" = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _uniform(
    rng: np.random.Generator, shape: tuple[int, ...], dtype: str
) -> np.ndarray:
    """U(-1, 1) draws of ``shape`` stored in the direct problem dtype ``dtype``'s
    storage (fp32 for tf32)."""
    return storage.encode(rng.uniform(-1.0, 1.0, shape), direct_storage_dtype(dtype))


def _host_like(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """A zeroed host array of ``shape`` in ``dtype``'s storage (fp32 for tf32,
    or for ``"fp32"`` itself: wgrad's dW)."""
    return np.zeros(shape, storage.host_dtype(direct_storage_dtype(dtype)))


def _values(stored: np.ndarray, dtype: str) -> np.ndarray:
    """The values a ``dtype``-stored host array holds."""
    return storage.decode(stored, direct_storage_dtype(dtype))


def _read_back(rt: Runtime, host_like: np.ndarray, dev: int, dtype: str) -> np.ndarray:
    """The values of device buffer ``dev``, laid out like ``host_like``."""
    out = np.empty_like(host_like)
    rt.memcpy_d2h(as_u8_buffer(out), dev, out.nbytes)
    return _values(out, dtype)


def _abi_dtype(dtype: str) -> str:
    """The dtype a direct kernel's launch signature is spelled in (storage)."""
    return direct_storage_dtype(dtype)


def _rank_verified(results: list, tflops, passed) -> list:
    """``results`` by TFLOPS, without the kernels that failed ``--verify``.

    The rule is :func:`tf32_verify.rank_verified`'s, shared with the
    implicit-GEMM driver. ``tflops`` / ``passed`` read a result.
    """
    return rank_verified(results, tflops, passed)[0]


# ---------------------------------------------------------------------------
# MIOpen driver command parser
# ---------------------------------------------------------------------------

_MIOPEN_DTYPE_MAP = {
    # fp32 tensors; ``-M 0`` (MIOpen's "TF32 if possible" math type) is "tf32".
    "conv": "fp32",
    "convfp32": "fp32",
    "convfp16": "fp16",
    "convbfp16": "bf16",
    "convint8": "int8",  # rejected — int8 not supported
}


def parse_miopen_cmd_direct(cmd: str, directions: "tuple[str, ...] | None" = None):
    """Parse a MIOpenDriver command string into a ``DirectConvProblem``.

    Supports 2-D NHWC forward (F=1), dgrad (F=2) and wgrad (F=4) convolutions.
    Raises ``ValueError`` for unsupported cases (int8, 3-D, NCHW).
    ``directions`` are the directions a run will actually launch (``--run-from-cache
    --directions`` overrides the ``-F`` one); the dilation and per-axis padding
    gates below apply to each of them. The default is the ``-F`` direction.
    Returns ``(problem, dtype, forw)`` where ``dtype`` is ``"fp16"``, ``"bf16"``,
    ``"fp32"`` or ``"tf32"`` and ``forw`` is the raw MIOpen ``-F`` value. The
    plain fp32 driver (``conv``/``convfp32``) is ``"fp32"``, or ``"tf32"`` with
    ``-M 0`` (MIOpen's "use TF32 if possible" math type); ``-M`` has no effect
    on the 16-bit drivers, which MIOpen never runs as TF32.

    Note: ``DirectConvProblem`` requires ``cpg == kpg`` and cpg must be either
    1 (depthwise) or a positive multiple of 4 (grouped).
    """
    import shlex

    tokens = shlex.split(cmd)

    driver_kw = None
    driver_idx = None
    for i, t in enumerate(tokens):
        # The driver keyword precedes every flag; stop at the first flag so a
        # flag *value* (e.g. the "conv" in "-m conv") is never taken for it.
        if t.startswith("-"):
            break
        key = t.split("/")[-1].lower()
        if key in _MIOPEN_DTYPE_MAP:
            driver_kw = key
            driver_idx = i
            break
    if driver_kw is None:
        raise ValueError(
            f"No MIOpenDriver keyword found in command "
            f"(expected one of: {list(_MIOPEN_DTYPE_MAP)})"
        )
    dtype = _MIOPEN_DTYPE_MAP[driver_kw]
    if driver_kw == "convint8":
        raise ValueError(
            "convint8 is not supported by this benchmark; "
            "use conv, convfp16 or convbfp16"
        )

    # No abbreviations: ``-i 10`` (iterations) would otherwise match
    # ``-in_layout``.
    sub = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    sub.add_argument("-n", "--n", dest="N", type=int, default=1)
    sub.add_argument("-c", "--c", dest="C", type=int, default=1)
    sub.add_argument("-H", "--H", dest="Hi", type=int, default=1)
    sub.add_argument("-W", "--W", dest="Wi", type=int, default=1)
    sub.add_argument("-k", "--k", dest="K", type=int, default=1)
    sub.add_argument("-y", "--y", dest="Y", type=int, default=1)
    sub.add_argument("-x", "--x", dest="X", type=int, default=1)
    sub.add_argument("-p", "--p", dest="pH", type=int, default=0)
    sub.add_argument("-q", "--q", dest="pW", type=int, default=0)
    sub.add_argument("-u", "--u", dest="sH", type=int, default=1)
    sub.add_argument("-v", "--v", dest="sW", type=int, default=1)
    sub.add_argument("-l", "--l", dest="dH", type=int, default=1)
    sub.add_argument("-j", "--j", dest="dW", type=int, default=1)
    sub.add_argument("-g", "--g", dest="groups", type=int, default=1)
    sub.add_argument("-F", "--F", dest="forw", type=int, default=1)
    sub.add_argument(
        "-I", "-in_layout", "--in_layout", dest="in_layout", type=str, default="NHWC"
    )
    # 0 = TF32 if possible, 1 = IEEE (MIOpenDriver's default).
    sub.add_argument("-M", "--math_type", dest="math_type", type=int, default=1)
    sub.add_argument("-m", "--m", dest="_mode", type=str, default="conv")
    sub.add_argument("-t", "--t", dest="_time", type=int, default=0)
    sub.add_argument("-V", "--V", dest="_verify", type=int, default=1)
    # Consumed so that ``-i 10`` is not read as an abbreviated ``-in_layout``.
    sub.add_argument("-i", "--iter", dest="_iter", type=int, default=10)
    sub.add_argument("-_", "--_", dest="_spatial_dim", type=int, default=2)

    miopen_args, _ = sub.parse_known_args(tokens[driver_idx + 1 :])

    if dtype == "fp32" and miopen_args.math_type == 0:
        dtype = "tf32"
    if miopen_args._spatial_dim != 2:
        raise ValueError(
            f"-_ {miopen_args._spatial_dim}: direct conv computes 2-D "
            f"convolutions only"
        )

    layout = miopen_args.in_layout.upper()
    if layout not in ("NHWC", "NWC"):
        raise ValueError(
            f"Layout {layout!r} is not supported; only NHWC/NWC inputs are accepted"
        )

    N = miopen_args.N
    C = miopen_args.C
    K = miopen_args.K
    groups = miopen_args.groups

    if C % groups != 0:
        raise ValueError(f"C={C} is not divisible by groups={groups}")
    if K % groups != 0:
        raise ValueError(f"K={K} is not divisible by groups={groups}")

    cpg = C // groups
    kpg = K // groups
    # For fprop the grouped direct kernels require cpg == kpg.
    # For dgrad and wgrad cpg and kpg may differ; the spec validators enforce the
    # kernel-specific constraints, so we skip the symmetric check here. So do
    # ungrouped forward problems (stems with C = 3 included): the non-grouped
    # and small-channel kernels take any channel counts their validators accept.
    if (
        miopen_args.forw not in (2, 4)
        and groups != 1
        and cpg != 1
        and cpg != kpg
        and (cpg % 4 != 0 or cpg < 4)
    ):
        raise ValueError(
            f"cpg={cpg} (C/groups) must be 1 (depthwise) or a positive multiple of 4"
        )

    dilated = miopen_args.dH != 1 or miopen_args.dW != 1
    # Dilated: direct_nongrouped, direct_fwd_wmma, direct_fwd_tapouter_wmma
    # (forward), direct_dgrad_wmma and the native-NCHW forward / dgrad / wgrad
    # compute one; this benchmark takes ungrouped problems.
    run_dirs = _run_directions(miopen_args.forw, directions)
    if dilated and (
        any(d not in ("fwd", "dgrad", "wgrad") for d in run_dirs)
        or (not directions and miopen_args.forw not in (1, 2, 4))
        or groups != 1
    ):
        raise ValueError(
            f"the direct conv benchmark runs a dilated convolution only forward / "
            f"dgrad / wgrad and ungrouped (got -l {miopen_args.dH} -j "
            f"{miopen_args.dW}, -F {miopen_args.forw}, -g {groups})"
        )

    # The direct kernels take one stride for both axes (a 1-D conv's row
    # stride aside, below); substituting the H value for W would run, and
    # report, another problem.
    sH = miopen_args.sH
    # A 1-D conv (H = 1, a 1 x R filter, no row padding) has one output row
    # whatever its row stride: its column stride is the problem's stride.
    one_d = miopen_args.Hi == 1 and miopen_args.Y == 1 and miopen_args.pH == 0
    if one_d and miopen_args.sH != miopen_args.sW and miopen_args.sH == 1:
        sH = miopen_args.sW
    elif miopen_args.sH != miopen_args.sW:
        raise ValueError(
            f"direct conv takes one stride for both axes "
            f"(got -u {miopen_args.sH} -v {miopen_args.sW})"
        )
    # Only the PER_AXIS_PAD_VARIANTS (kernels.conv.direct_variants) compute a
    # column padding of their own, on the shapes per_axis_pad_variants names;
    # the cache selection checks each variant. Every other problem keeps one
    # padding for both axes.
    from kernels.conv.direct_variants import per_axis_pad_variants

    pad_w_ok = bool(run_dirs) and all(
        per_axis_pad_variants(
            direction,
            groups=groups,
            cpg=cpg,
            kpg=kpg,
            stride=sH,
            KH=miopen_args.Y,
            PAD=miopen_args.pH,
            dil_h=miopen_args.dH,
            dil_w=miopen_args.dW,
            one_d=one_d,
        )
        for direction in run_dirs
    )
    if miopen_args.pH != miopen_args.pW and not pad_w_ok:
        raise ValueError(
            f"direct conv takes one padding for both axes "
            f"(got -p {miopen_args.pH} -q {miopen_args.pW})"
        )

    from kernels.common.conv_direct_grouped import DirectConvProblem

    problem = DirectConvProblem(
        N=N,
        H=miopen_args.Hi,
        W=miopen_args.Wi,
        groups=groups,
        cpg=cpg,
        kpg=kpg,
        KH=miopen_args.Y,
        KW=miopen_args.X,
        PAD=miopen_args.pH,
        pad_w=-1 if miopen_args.pW == miopen_args.pH else miopen_args.pW,
        stride=sH,
        dtype=dtype,
        dil_h=miopen_args.dH,
        dil_w=miopen_args.dW,
    )
    return problem, dtype, miopen_args.forw


def _dw_tiled_label(block_h, block_w, block_waves, unroll_rows) -> str:
    """An output-stationary depthwise entry's knobs."""
    ur = " ur" if unroll_rows else ""
    return f"tiled   bh={block_h:>4d} bw={block_w:>3d} bwv={block_waves}{ur}"


def _sample_combos(combos: list, frac: float, seed: int) -> list:
    import random

    n = max(1, round(len(combos) * frac))
    rng = random.Random(seed)
    return rng.sample(combos, min(n, len(combos)))


def _compile_one(args_tuple):
    kernel, arch = args_tuple
    from rocke import compile_kernel as _compile_kernel

    artifact = _compile_kernel(kernel, arch=arch)
    return kernel.name, artifact


def _compile_kernels_parallel(kernels, compile_kernel, arch: str, jobs: int) -> dict:
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    unique: dict = {}
    for k in kernels:
        if k.name not in unique:
            unique[k.name] = k

    if not unique:
        return {}

    if jobs == 1:
        return {name: compile_kernel(k, arch=arch) for name, k in unique.items()}

    max_workers = os.cpu_count() if jobs == 0 else jobs
    work = [(k, arch) for k in unique.values()]
    print(
        f"Compiling {len(unique)} unique kernels with {max_workers} workers ...",
        flush=True,
    )
    artifact_map: dict = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_compile_one, item): item[0].name for item in work}
        done = 0
        for fut in as_completed(futures):
            name, artifact = fut.result()
            artifact_map[name] = artifact
            done += 1
            if done % max(1, len(unique) // 10) == 0 or done == len(unique):
                print(f"  compiled {done}/{len(unique)}", flush=True)
    return artifact_map


def _verify_kernel(
    *,
    rt,
    launcher,
    values: dict,
    grid: tuple,
    block: tuple,
    out_dev,
    out_like: np.ndarray,
    out_dtype: str,
    ref_out: np.ndarray,
    kernel_name: str,
    dump_fail: "str | None",
    ref_floor: float = 1.0,
    tol: float = 5e-2,
) -> "tuple[bool, bool]":
    """Launch once and compare against ``ref_out``: max|out - ref| over
    max|ref| floored at ``ref_floor`` (:func:`conv_fill.ref_floor`), against
    the problem dtype's bound ``tol`` (:func:`direct_kernel_sweep.direct_verify_tol`).
    ``out_like`` is a host array of the output's shape stored as ``out_dtype``.
    """
    from rocke.runtime.launcher import LaunchConfig

    rt.memset(out_dev, 0, out_like.nbytes)
    launcher(values, config=LaunchConfig(grid=grid, block=block, fence=True))

    out = _read_back(rt, out_like, out_dev, out_dtype)
    rel_err = peak_relative_error(out, ref_out, floor=ref_floor)
    status = "PASS" if rel_err < tol else f"FAIL(rel_err={rel_err:.2e})"
    print(f"  verify {kernel_name}: {status}", flush=True)

    if rel_err >= tol and dump_fail:
        import pathlib

        dump_dir = pathlib.Path(dump_fail)
        dump_dir.mkdir(parents=True, exist_ok=True)
        diff = out - ref_out

        def _save(name, array):
            np.savetxt(
                dump_dir / f"{kernel_name}_{name}.txt",
                np.asarray(array).flatten(),
                fmt="%.6f",
            )

        _save("out", out)
        _save("ref", ref_out)
        _save("diff", diff)
        max_idx = int(np.abs(diff).argmax())
        unravel = np.unravel_index(max_idx, diff.shape)
        print(
            f"  [dump] saved to {dump_dir}/  "
            f"max_diff={rel_err:.4e} at index {unravel} (flat {max_idx})\n"
            f"  [dump] out={float(out.flatten()[max_idx]):.6f}  "
            f"ref={float(ref_out.flatten()[max_idx]):.6f}",
            flush=True,
        )
        return True, False

    return False, rel_err < tol


def _print_results(
    results: List[Result],
    top_n_arg: int,
    arch: str,
    p,
    show_verify: bool,
    dtype: str = "fp16",
):
    top_n = min(top_n_arg, len(results))
    width = 100 if show_verify else 88
    print(f"\n{'='*width}")
    print(f"Top {top_n} configurations for {arch} {dtype} {p.short()}")
    print(f"{'='*width}")
    hdr = (
        f"{'rank':>4}  {'TFLOPS':>7}  {'ms':>8}  {'GBps':>7}  {'verify':>6}  config"
        if show_verify
        else f"{'rank':>4}  {'TFLOPS':>7}  {'ms':>8}  {'GBps':>7}  config"
    )
    print(hdr)
    print("-" * width)
    for rank, r in enumerate(results[:top_n], 1):
        cfg = f"bq={r.block_q:3d} bg={r.block_groups:3d} db={r.double_buffer}"
        if show_verify:
            v = "PASS" if r.passed else "FAIL"
            print(
                f"{rank:>4}  {r.tflops:>7.1f}  {r.ms:>8.3f}  {r.gbps:>7.1f}"
                f"  {v:>6}  {cfg}"
            )
        else:
            print(
                f"{rank:>4}  {r.tflops:>7.1f}  {r.ms:>8.3f}  {r.gbps:>7.1f}" f"  {cfg}"
            )
    best = results[0]
    print(f"\nBest: {best.tflops:.1f} TFLOPS — {best.kernel_name}")


def _print_depthwise_results(
    results: "List[DepthwiseResult]",
    top_n_arg: int,
    arch: str,
    p,
    show_verify: bool,
    dtype: str = "fp16",
):
    top_n = min(top_n_arg, len(results))
    width = 96 if show_verify else 84
    print(f"\n{'='*width}")
    print(f"Top {top_n} depthwise configurations for {arch} {dtype} {p.short()}")
    print(f"{'='*width}")
    hdr = (
        f"{'rank':>4}  {'TFLOPS':>7}  {'ms':>8}  {'GBps':>7}  {'verify':>6}  config"
        if show_verify
        else f"{'rank':>4}  {'TFLOPS':>7}  {'ms':>8}  {'GBps':>7}  config"
    )
    print(hdr)
    print("-" * width)
    for rank, r in enumerate(results[:top_n], 1):
        cfg = r.label or (
            f"{r.variant:<7} bh={str(r.block_h):>4s} bw={str(r.block_w):>3s} "
            f"bwv={r.block_waves}"
        )
        if show_verify:
            v = "PASS" if r.passed else "FAIL"
            print(
                f"{rank:>4}  {r.tflops:>7.1f}  {r.ms:>8.3f}  {r.gbps:>7.1f}"
                f"  {v:>6}  {cfg}"
            )
        else:
            print(
                f"{rank:>4}  {r.tflops:>7.1f}  {r.ms:>8.3f}  {r.gbps:>7.1f}" f"  {cfg}"
            )
    best = results[0]
    print(f"\nBest: {best.tflops:.1f} TFLOPS — {best.kernel_name}")


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


def _run_depthwise_sweep(
    *,
    args,
    problem,
    dtype: str = "fp16",
    arch: str,
    compile_kernel,
    jobs: int,
    synchronize_and_release,
    time_launches,
    Runtime,
    KernelLauncher,
    LaunchConfig,
) -> "tuple[int, List[DepthwiseResult]]":
    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_direct_grouped import (
        DirectDepthwiseColSpec,
        DirectDepthwiseSpec,
        DirectDepthwiseSpatialSpec,
        DirectDepthwiseTiledSpec,
        direct_launch_geometry,
        build_direct_depthwise,
        build_direct_depthwise_col,
        build_direct_depthwise_spatial,
        build_direct_depthwise_tiled,
        depthwise_stream_register_reason,
        is_valid_depthwise_col_spec,
        is_valid_depthwise_spec,
        is_valid_depthwise_spatial_spec,
        is_valid_depthwise_tiled_spec,
    )
    from rocke.runtime.hip_module import HipError

    p = problem
    from rocke.core.arch import ArchTarget

    # Every depthwise variant is built at the target's wave size (64 on CDNA,
    # 32 on gfx1250), as the AOT cache does; the tiled and column-streamed
    # validators reject any other.
    _wave_size = ArchTarget.from_gfx(arch).wave_size
    # Use spatial kernel when groups fit in one wave (better thread utilisation;
    # groups == wave_size would leave zero W-positions per wave — not valid).
    _use_spatial = p.groups < _wave_size

    # All three variants take fp16 and bf16 -- preload and spatial off
    # problem.dtype, col off DirectDepthwiseColSpec.dtype -- so every dtype
    # sweeps the full bake-off rather than a subset of the variants.
    A_host, B_host = (
        storage.encode(operand, direct_storage_dtype(dtype))
        for operand in conv_fill.fwd_operands(
            (p.N, p.H, p.W, p.total_c),
            (p.total_k, p.KH, p.KW, 1),
            dtype,
            np.random.default_rng(42),
        )
    )
    D_host = _host_like((p.N, p.Ho, p.Wo, p.total_k), dtype)

    bytes_xfer = float(A_host.nbytes + B_host.nbytes + D_host.nbytes)
    flop = float(p.flops)
    # Direct conv is AOT: the whole shape travels as kernargs.
    sig = conv_direct_args_signature(_abi_dtype(dtype))
    _direct_args = ConvArgs.from_problem(p)

    # For the spatial layout block_w is derived from block_waves internally,
    # so sweeping block_w would produce duplicate kernels; use a dummy value.
    # Combos are (variant, block_h, block_w, block_waves, unroll_rows); block_h
    # is the col/tiled output-row tile and unroll_rows is tiled-only.
    _col_combos = [
        ("col", bh, bw, bwv, None)
        for bh, bw, bwv in itertools.product(
            _DW_COL_BLOCK_H, _DW_COL_BLOCK_W, _DW_BLOCK_WAVES
        )
    ]
    if _use_spatial:
        combos = [("spatial", None, None, bw, None) for bw in _DW_BLOCK_WAVES]
    else:
        combos = [
            ("preload", None, bw, bwv, None)
            for bw, bwv in itertools.product(_DW_BLOCK_W_FWD, _DW_BLOCK_WAVES)
        ] + _col_combos
    # The output-stationary kernel serves any group count.
    combos += [
        ("tiled", bh, bw, wv, ur)
        for bw, bh, wv, ur in itertools.product(
            _DW_TILED_BLOCK_W,
            _DW_TILED_BLOCK_H,
            _DW_TILED_BLOCK_WAVES,
            _DW_TILED_UNROLL,
        )
    ]

    if args.sample is not None:
        total = len(combos)
        combos = _sample_combos(combos, args.sample, args.seed)
        print(
            f"Sampling {len(combos)}/{total} depthwise combinations "
            f"({args.sample*100:.0f}%, seed={args.seed}).",
            flush=True,
        )

    print(
        f"Sweeping {len(combos)} depthwise combinations for {arch} {dtype} "
        f"{p.short()} ...",
        flush=True,
    )

    def _candidate(variant, block_h, block_w, block_waves, unroll_rows):
        """``(spec, ok, build)`` of one depthwise combo; a variant with no
        kernel for this dtype (fp32/tf32) may raise ``ValueError``."""
        if variant == "tiled":
            spec = DirectDepthwiseTiledSpec(
                problem=p,
                name="rocke_bench_direct_depthwise_tiled",
                wave_size=_wave_size,
                block_w=block_w,
                block_h=block_h,
                block_waves=block_waves,
                unroll_rows=unroll_rows,
            )
            ok, _ = is_valid_depthwise_tiled_spec(spec, arch=arch)
            build = build_direct_depthwise_tiled
        elif variant == "spatial":
            spec = DirectDepthwiseSpatialSpec(
                problem=p,
                name="rocke_bench_direct_depthwise_spatial",
                wave_size=_wave_size,
                block_waves=block_waves,
            )
            ok, _ = is_valid_depthwise_spatial_spec(spec, arch=arch)
            build = build_direct_depthwise_spatial
        elif variant == "col":
            spec = DirectDepthwiseColSpec(
                problem=p,
                name="rocke_bench_direct_depthwise_col",
                wave_size=_wave_size,
                block_h=block_h,
                block_w=block_w,
                block_waves=block_waves,
                dtype=dtype,
            )
            ok, _ = is_valid_depthwise_col_spec(spec, arch=arch)
            build = build_direct_depthwise_col
        else:
            spec = DirectDepthwiseSpec(
                problem=p,
                name="rocke_bench_direct_depthwise",
                wave_size=_wave_size,
                block_w=block_w,
                block_waves=block_waves,
            )
            ok, _ = is_valid_depthwise_spec(spec, arch=arch)
            build = build_direct_depthwise
        # A spilling row-streaming kernel takes minutes to build and is left to
        # the output-stationary kernel (as in the AOT grid).
        if ok and variant in ("preload", "spatial"):
            ok = depthwise_stream_register_reason(spec) is None
        return spec, ok, build

    n_skipped = 0
    pending = []
    for combo in combos:
        spec, ok, build = _candidate(*combo)
        if not ok:
            n_skipped += 1
            continue
        try:
            kernel = build(spec, arch=arch)
        except ValueError:
            n_skipped += 1
            continue
        pending.append((combo, spec, kernel))

    artifact_map = _compile_kernels_parallel(
        [k for _, _, k in pending], compile_kernel, arch, jobs
    )
    n_built = len(artifact_map)

    rt = Runtime()
    results: "List[DepthwiseResult]" = []

    A_dev = rt.alloc(A_host.nbytes)
    B_dev = rt.alloc(B_host.nbytes)
    D_dev = rt.alloc(D_host.nbytes)
    rt.memcpy_h2d(A_dev, as_u8_buffer(A_host), A_host.nbytes)
    rt.memcpy_h2d(B_dev, as_u8_buffer(B_host), B_host.nbytes)
    rt.memset(D_dev, 0, D_host.nbytes)

    ref_out = None
    if args.verify or args.dump_fail:
        ref_out = conv_fwd_reference(
            _values(A_host, dtype),
            _values(B_host, dtype),
            ConvGeometry.from_direct_problem(p),
        )
        print(f"Reference computed in float64 {tuple(ref_out.shape)}.", flush=True)

    _stop = EarlyStop.for_case(args, problem, dtype, "fwd")
    n_run = 0
    for combo, spec, kernel in pending:
        variant, block_h, block_w, block_waves, unroll_rows = combo
        tiled_label = None
        if variant == "tiled":
            tiled_label = _dw_tiled_label(block_h, block_w, block_waves, unroll_rows)
        artifact = artifact_map[kernel.name]

        try:
            launcher = KernelLauncher(
                hsaco=artifact.hsaco,
                kernel_name=artifact.kernel_name,
                signature=sig,
            )
        except HipError as e:
            n_skipped += 1
            print(
                f"[skip] kernel load failed for {artifact.kernel_name}: {e}",
                file=sys.stderr,
                flush=True,
            )
            continue

        grid, block = direct_launch_geometry(spec)
        stream = 0
        values = _direct_args.to_launch_values(
            int(A_dev),
            int(B_dev),
            int(D_dev),
            A_host.nbytes,
            B_host.nbytes,
            D_host.nbytes,
        )
        cfg = LaunchConfig(grid=grid, block=block, stream=stream)

        kernel_passed = None
        if args.verify or args.dump_fail:
            rt.memset(D_dev, 0, D_host.nbytes)
            stopped, kernel_passed = _verify_kernel(
                rt=rt,
                launcher=launcher,
                values=values,
                grid=grid,
                block=block,
                out_dev=D_dev,
                out_like=D_host,
                out_dtype=dtype,
                ref_out=ref_out,
                kernel_name=artifact.kernel_name,
                dump_fail=args.dump_fail,
                ref_floor=conv_fill.ref_floor(),
                tol=direct_verify_tol(dtype, arch),
            )
            if stopped:
                rt.free(A_dev)
                rt.free(B_dev)
                rt.free(D_dev)
                return 1, []
            rt.memset(D_dev, 0, D_host.nbytes)

        ms = _stop.measure(
            launcher.bind(values, config=cfg),
            warmup=args.warmup,
            iters=args.iters,
            stream=stream,
            passed=kernel_passed,
        )
        if ms is None:
            _stop.report(artifact.kernel_name)
            continue
        synchronize_and_release(stream)

        cur_tflops = (flop / ms) * 1e-9
        cur_gbps = (bytes_xfer / ms) * 1e-6
        n_run += 1

        results.append(
            DepthwiseResult(
                kernel_name=artifact.kernel_name,
                variant=variant,
                block_w=block_w,
                block_waves=block_waves,
                block_h=block_h,
                ms=ms,
                tflops=cur_tflops,
                gbps=cur_gbps,
                passed=kernel_passed,
                label=tiled_label,
            )
        )
        print(
            f"[{n_run:4d}] "
            + (
                tiled_label
                or f"{variant:<7} bh={str(block_h):>4s} bw={str(block_w):>3s} "
                f"bwv={block_waves}"
            )
            + f"  {cur_tflops:6.1f} TFLOPS  {ms:.3f} ms",
            flush=True,
        )

    rt.free(A_dev)
    rt.free(B_dev)
    rt.free(D_dev)

    print(f"\nSweep done: {n_built} compiled, {n_skipped} skipped.", flush=True)

    if not results:
        print("No valid depthwise configurations found.", file=sys.stderr)
        if _stop.summary():
            print(_stop.summary(), file=sys.stderr)
        return 1, []

    results = _rank_verified(results, lambda r: r.tflops, lambda r: r.passed)
    if not results:
        print("No depthwise configuration passed verify.", file=sys.stderr)
        return 1, []
    _print_depthwise_results(results, args.top, arch, p, args.verify, dtype=dtype)
    return 0, results


def _run_sweep(
    *,
    args,
    problem,
    dtype: str = "fp16",
    arch: str,
    compile_kernel,
    jobs: int,
    synchronize_and_release,
    time_launches,
    Runtime,
    KernelLauncher,
    LaunchConfig,
) -> "tuple[int, List[Result]]":
    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_direct_grouped import (
        DirectConvSpec,
        build_direct_conv,
        direct_launch_geometry,
        is_valid_spec,
    )
    from rocke.runtime.hip_module import HipError

    p = problem

    A_host, B_host = (
        storage.encode(operand, direct_storage_dtype(dtype))
        for operand in conv_fill.fwd_operands(
            (p.N, p.H, p.W, p.total_c),
            (p.total_k, p.KH, p.KW, p.cpg),
            dtype,
            np.random.default_rng(42),
        )
    )
    D_host = _host_like((p.N, p.Ho, p.Wo, p.total_k), dtype)

    bytes_xfer = float(A_host.nbytes + B_host.nbytes + D_host.nbytes)
    flop = float(p.flops)
    # Direct conv is AOT: the whole shape travels as kernargs.
    sig = conv_direct_args_signature(_abi_dtype(dtype))
    _direct_args = ConvArgs.from_problem(p)

    # fp32 storage (fp32/tf32) also sweeps the K-32 fold, as the AOT grid
    # does; the 16-bit sweep keeps the kernel's default (no fold).
    _folds = _GROUPED_FOLD_K32 if direct_storage_dtype(dtype) == "fp32" else (False,)
    combos = list(itertools.product(_BLOCK_Q, _BLOCK_GROUPS, _DOUBLE_BUFFER, _folds))

    if args.sample is not None:
        total = len(combos)
        combos = _sample_combos(combos, args.sample, args.seed)
        print(
            f"Sampling {len(combos)}/{total} combinations "
            f"({args.sample*100:.0f}%, seed={args.seed}).",
            flush=True,
        )

    print(
        f"Sweeping {len(combos)} combinations for {arch} {dtype} {p.short()} "
        f"(cpg={p.cpg}) ...",
        flush=True,
    )

    n_skipped = 0
    pending = []
    for combo in combos:
        block_q, block_groups, double_buffer, fold_k32 = combo
        if tf32_narrow_reason("direct_grouped", p, {"fold_k32": fold_k32}, arch):
            n_skipped += 1
            continue
        spec = DirectConvSpec(
            problem=p,
            name="rocke_bench_direct_conv",
            block_q=block_q,
            block_groups=block_groups,
            double_buffer=double_buffer,
            **({"fold_k32": True} if fold_k32 else {}),
        )
        ok, _ = is_valid_spec(spec, arch=arch)
        if not ok:
            n_skipped += 1
            continue
        try:
            kernel = build_direct_conv(spec, arch=arch)
        except ValueError:
            n_skipped += 1
            continue
        pending.append((combo, spec, kernel))

    artifact_map = _compile_kernels_parallel(
        [k for _, _, k in pending], compile_kernel, arch, jobs
    )
    n_built = len(artifact_map)

    rt = Runtime()
    results: List[Result] = []

    A_dev = rt.alloc(A_host.nbytes)
    B_dev = rt.alloc(B_host.nbytes)
    D_dev = rt.alloc(D_host.nbytes)
    rt.memcpy_h2d(A_dev, as_u8_buffer(A_host), A_host.nbytes)
    rt.memcpy_h2d(B_dev, as_u8_buffer(B_host), B_host.nbytes)
    rt.memset(D_dev, 0, D_host.nbytes)

    ref_out = None
    if args.verify or args.dump_fail:
        ref_out = conv_fwd_reference(
            _values(A_host, dtype),
            _values(B_host, dtype),
            ConvGeometry.from_direct_problem(p),
        )
        print(f"Reference computed in float64 {tuple(ref_out.shape)}.", flush=True)

    _stop = EarlyStop.for_case(args, problem, dtype, "fwd")
    n_run = 0
    for combo, spec, kernel in pending:
        block_q, block_groups, double_buffer, _ = combo
        artifact = artifact_map[kernel.name]

        try:
            launcher = KernelLauncher(
                hsaco=artifact.hsaco,
                kernel_name=artifact.kernel_name,
                signature=sig,
            )
        except HipError as e:
            n_skipped += 1
            print(
                f"[skip] kernel load failed for {artifact.kernel_name}: {e}",
                file=sys.stderr,
                flush=True,
            )
            continue

        grid, block = direct_launch_geometry(spec)
        stream = 0
        values = _direct_args.to_launch_values(
            int(A_dev),
            int(B_dev),
            int(D_dev),
            A_host.nbytes,
            B_host.nbytes,
            D_host.nbytes,
        )
        cfg = LaunchConfig(grid=grid, block=block, stream=stream)

        kernel_passed = None
        if args.verify or args.dump_fail:
            rt.memset(D_dev, 0, D_host.nbytes)
            stopped, kernel_passed = _verify_kernel(
                rt=rt,
                launcher=launcher,
                values=values,
                grid=grid,
                block=block,
                out_dev=D_dev,
                out_like=D_host,
                out_dtype=dtype,
                ref_out=ref_out,
                kernel_name=artifact.kernel_name,
                dump_fail=args.dump_fail,
                ref_floor=conv_fill.ref_floor(),
                tol=direct_verify_tol(dtype, arch),
            )
            if stopped:
                rt.free(A_dev)
                rt.free(B_dev)
                rt.free(D_dev)
                return 1, []
            rt.memset(D_dev, 0, D_host.nbytes)

        ms = _stop.measure(
            launcher.bind(values, config=cfg),
            warmup=args.warmup,
            iters=args.iters,
            stream=stream,
            passed=kernel_passed,
        )
        if ms is None:
            _stop.report(artifact.kernel_name)
            continue
        synchronize_and_release(stream)

        cur_tflops = (flop / ms) * 1e-9
        cur_gbps = (bytes_xfer / ms) * 1e-6
        n_run += 1

        results.append(
            Result(
                kernel_name=artifact.kernel_name,
                block_q=block_q,
                block_groups=block_groups,
                double_buffer=double_buffer,
                ms=ms,
                tflops=cur_tflops,
                gbps=cur_gbps,
                passed=kernel_passed,
            )
        )
        print(
            f"[{n_run:4d}] bq={block_q:3d} bg={block_groups:3d} "
            f"db={double_buffer}{' k32' if spec.fold_k32 else ''}  "
            f"{cur_tflops:6.1f} TFLOPS  {ms:.3f} ms",
            flush=True,
        )

    rt.free(A_dev)
    rt.free(B_dev)
    rt.free(D_dev)

    print(f"\nSweep done: {n_built} compiled, {n_skipped} skipped.", flush=True)

    if not results:
        print("No valid configurations found.", file=sys.stderr)
        if _stop.summary():
            print(_stop.summary(), file=sys.stderr)
        return 1, []

    results = _rank_verified(results, lambda r: r.tflops, lambda r: r.passed)
    if not results:
        print("No configuration passed verify.", file=sys.stderr)
        return 1, []
    _print_results(results, args.top, arch, p, args.verify, dtype=dtype)
    return 0, results


# ---------------------------------------------------------------------------
# Non-grouped (groups == 1) sweep
# ---------------------------------------------------------------------------


def _run_nongrouped_sweep(
    *,
    args,
    problem,
    dtype: str = "fp16",
    arch: str,
    compile_kernel,
    jobs: int,
    synchronize_and_release,
    time_launches,
    Runtime,
    KernelLauncher,
    LaunchConfig,
) -> "tuple[int, List[NonGroupedResult]]":
    """Sweep :class:`DirectNongroupedConvSpec` over tile / wave / swizzle geometry.

    The grouped ``DirectConvSpec`` draws its parallelism from the ``groups``
    axis and collapses to a single wave per output row when ``groups == 1``,
    so it is not a usable fallback here.
    """
    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_direct_nongrouped import (
        build_direct_conv_nongrouped,
        nongrouped_specs,
    )
    from rocke.runtime.hip_module import HipError

    p = problem

    A_host, B_host = (
        storage.encode(operand, direct_storage_dtype(dtype))
        for operand in conv_fill.fwd_operands(
            (p.N, p.H, p.W, p.total_c),
            (p.total_k, p.KH, p.KW, p.cpg),
            dtype,
            np.random.default_rng(42),
        )
    )
    D_host = _host_like((p.N, p.Ho, p.Wo, p.total_k), dtype)

    bytes_xfer = float(A_host.nbytes + B_host.nbytes + D_host.nbytes)
    flop = float(p.flops)
    # Direct conv is AOT: the whole shape travels as kernargs.
    sig = conv_direct_args_signature(_abi_dtype(dtype))

    specs = nongrouped_specs(p, arch=arch, name="rocke_bench_direct_conv_nongrouped")
    # TF32 on an emulated arch: drop narrow atoms a wide one covers.
    specs = [
        sp
        for sp in specs
        if not tf32_narrow_reason("direct_nongrouped", p, {"atom": sp.atom}, arch)
    ]
    if args.sample is not None:
        total = len(specs)
        specs = _sample_combos(specs, args.sample, args.seed)
        print(
            f"Sampling {len(specs)}/{total} combinations "
            f"({args.sample*100:.0f}%, seed={args.seed}).",
            flush=True,
        )

    print(
        f"Sweeping {len(specs)} non-grouped combinations for {arch} {dtype} "
        f"{p.short()} (C={p.cpg}, K={p.kpg}) ...",
        flush=True,
    )

    n_skipped = 0
    pending = []
    for spec in specs:
        try:
            kernel = build_direct_conv_nongrouped(spec, arch=arch)
        except ValueError:
            n_skipped += 1
            continue
        pending.append((spec, kernel))

    if not pending:
        print("No valid non-grouped configurations for this shape.", file=sys.stderr)
        return 1, []

    artifact_map = _compile_kernels_parallel(
        [k for _, k in pending], compile_kernel, arch, jobs
    )
    n_built = len(artifact_map)

    rt = Runtime()
    A_dev = rt.alloc(A_host.nbytes)
    B_dev = rt.alloc(B_host.nbytes)
    D_dev = rt.alloc(D_host.nbytes)
    rt.memcpy_h2d(A_dev, as_u8_buffer(A_host), A_host.nbytes)
    rt.memcpy_h2d(B_dev, as_u8_buffer(B_host), B_host.nbytes)
    rt.memset(D_dev, 0, D_host.nbytes)

    ref_out = None
    if args.verify or args.dump_fail:
        ref_out = conv_fwd_reference(
            _values(A_host, dtype),
            _values(B_host, dtype),
            ConvGeometry.from_direct_problem(p),
        )
        print(f"Reference computed in float64 {tuple(ref_out.shape)}.", flush=True)

    values = ConvArgs.from_problem(p).to_launch_values(
        int(A_dev),
        int(B_dev),
        int(D_dev),
        A_host.nbytes,
        B_host.nbytes,
        D_host.nbytes,
    )

    results: List[NonGroupedResult] = []
    _stop = EarlyStop(args.early_stop, args.early_stop_after, timing=args.timing)
    n_run = 0
    for spec, kernel in pending:
        artifact = artifact_map.get(kernel.name)
        if artifact is None:
            n_skipped += 1
            continue
        try:
            launcher = KernelLauncher(
                hsaco=artifact.hsaco,
                kernel_name=artifact.kernel_name,
                signature=sig,
            )
        except HipError as e:
            n_skipped += 1
            print(
                f"[skip] kernel load failed for {artifact.kernel_name}: {e}",
                file=sys.stderr,
                flush=True,
            )
            continue

        grid = spec.grid()
        block = (spec.threads_per_block, 1, 1)
        stream = 0
        cfg = LaunchConfig(grid=grid, block=block, stream=stream)

        kernel_passed = None
        if args.verify or args.dump_fail:
            rt.memset(D_dev, 0, D_host.nbytes)
            stopped, kernel_passed = _verify_kernel(
                rt=rt,
                launcher=launcher,
                values=values,
                grid=grid,
                block=block,
                out_dev=D_dev,
                out_like=D_host,
                out_dtype=dtype,
                ref_out=ref_out,
                kernel_name=artifact.kernel_name,
                dump_fail=args.dump_fail,
                ref_floor=conv_fill.ref_floor(),
                tol=direct_verify_tol(dtype, arch),
            )
            if stopped:
                rt.free(A_dev)
                rt.free(B_dev)
                rt.free(D_dev)
                return 1, []
            rt.memset(D_dev, 0, D_host.nbytes)

        ms = _stop.measure(
            lambda: launcher(values, config=cfg),
            warmup=args.warmup,
            iters=args.iters,
            stream=stream,
            passed=kernel_passed,
        )
        if ms is None:
            _stop.report(artifact.kernel_name)
            continue
        synchronize_and_release(stream)

        label = (
            f"th{spec.tile_h} tw{spec.tile_w} tk{spec.tile_k} ck{spec.ck} "
            f"w{spec.waves_m}x{spec.waves_n} a{spec.atom} "
            f"wgm{spec.swizzle_wgm} iglp{spec.iglp} we{spec.waves_per_eu}"
        )
        n_run += 1
        results.append(
            NonGroupedResult(
                kernel_name=artifact.kernel_name,
                label=label,
                ms=ms,
                tflops=(flop / ms) * 1e-9,
                gbps=(bytes_xfer / ms) * 1e-6,
                passed=kernel_passed,
            )
        )
        print(
            f"[{n_run:4d}] {label}  {results[-1].tflops:6.1f} TFLOPS  {ms:.3f} ms",
            flush=True,
        )

    rt.free(A_dev)
    rt.free(B_dev)
    rt.free(D_dev)
    print(f"\nSweep done: {n_built} compiled, {n_skipped} skipped.", flush=True)

    if not results:
        print("No valid configurations found.", file=sys.stderr)
        return 1, []

    results = _rank_verified(results, lambda r: r.tflops, lambda r: r.passed)
    if not results:
        print("No non-grouped configuration passed verify.", file=sys.stderr)
        return 1, []
    top_n = min(args.top, len(results))
    width = 110
    print(f"\n{'='*width}")
    print(f"Top {top_n} non-grouped configurations for {arch} {dtype} {p.short()}")
    print(f"{'='*width}")
    print(
        f"{'rank':>4}  {'TFLOPS':>7}  {'ms':>8}  {'GBps':>7}  "
        + (f"{'verify':>6}  " if args.verify else "")
        + "config"
    )
    print("-" * width)
    for rank, r in enumerate(results[:top_n], 1):
        v = f"{'PASS' if r.passed else 'FAIL':>6}  " if args.verify else ""
        print(
            f"{rank:>4}  {r.tflops:>7.1f}  {r.ms:>8.3f}  {r.gbps:>7.1f}  {v}{r.label}"
        )
    print(f"\nBest: {results[0].tflops:.1f} TFLOPS — {results[0].kernel_name}")
    return 0, results


# ---------------------------------------------------------------------------
# Wgrad sweep
# ---------------------------------------------------------------------------


def _run_wgrad_sweep(
    *,
    args,
    problem,
    dtype: str = "fp16",
    arch: str,
    compile_kernel,
    jobs: int,
    synchronize_and_release,
    time_launches,
    Runtime,
    KernelLauncher,
    LaunchConfig,
) -> "tuple[int, list]":
    """Benchmark the direct wgrad kernel."""
    from rocke.core.arch import ArchTarget
    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_direct_grouped import (
        DirectConvWgradSpec,
        build_direct_conv_wgrad,
        direct_launch_geometry,
        is_valid_wgrad_spec,
    )
    from rocke.runtime.hip_module import HipError

    p = problem
    # dY and X carry the problem dtype; dW is fp32 either way -- the
    # split-K reduction lands through fp32 global atomics.
    rng = np.random.default_rng(42)
    X_host = _uniform(rng, (p.N, p.H, p.W, p.total_c), dtype)
    dY_host = _uniform(rng, (p.N, p.Ho, p.Wo, p.total_k), dtype)
    dW_dtype = conv_direct_output_dtype(dtype, "wgrad")
    dW_host = _host_like((p.total_k, p.KH, p.KW, p.cpg), dW_dtype)

    bytes_xfer = float(X_host.nbytes + dY_host.nbytes + dW_host.nbytes)
    flop = float(p.flops)

    # Direct conv is AOT: the whole shape travels as kernargs; D is fp32 dW.
    sig_wg = conv_direct_args_signature(_abi_dtype(dtype), direction="wgrad")
    _direct_args = ConvArgs.from_problem(p, direction="wgrad")

    # (waves_k, waves_c, waves_q). waves_c > 1 is what lets one block cover the
    # whole C axis, which is the difference between reading dY once and reading
    # it once per C tile.
    n_c_tiles_1 = (p.cpg + 15) // 16
    _WAVES = [
        (1, 1, 1),
        (2, 1, 1),
        (4, 1, 1),
        (6, 1, 1),
        (8, 1, 1),
        (2, 1, 2),
        (4, 1, 2),
        (1, 2, 1),
        (2, 2, 1),
        (4, 2, 1),
        (1, n_c_tiles_1, 1),
        (2, n_c_tiles_1, 1),
        (4, n_c_tiles_1, 1),
    ]
    _WAVES = sorted({w for w in _WAVES if w[1] <= n_c_tiles_1})
    _HPB = [30, 60, 120]
    _MK = [32]
    # wave64 MFMA on gfx950, wave32 WMMA on gfx1250: the block-size cap and the
    # spec both follow the arch.
    _wave = ArchTarget.from_gfx(arch).wave_size
    combos = [
        (wk, wc, wq, hpb, mk)
        for wk, wc, wq in _WAVES
        for hpb in _HPB
        for mk in _MK
        if wk * wc <= 16 and wk * wc * wq * _wave <= 1024
    ]

    print(
        f"Sweeping wgrad configurations for {arch} {dtype}→fp32 {p.short()} ...",
        flush=True,
    )

    n_skipped = 0
    pending = []
    for waves_k, waves_c, waves_q, hpb, mk in combos:
        if tf32_narrow_reason("direct_wgrad", p, {"mfma_k": mk}, arch):
            n_skipped += 1
            continue
        spec = DirectConvWgradSpec(
            problem=p,
            name="rocke_bench_direct_wgrad",
            waves_k=waves_k,
            waves_c=waves_c,
            waves_q=waves_q,
            ho_per_block=hpb,
            mfma_k=mk,
            wave_size=_wave,
        )
        ok, _ = is_valid_wgrad_spec(spec, arch=arch)
        if not ok:
            n_skipped += 1
            continue
        try:
            kernel = build_direct_conv_wgrad(spec, arch=arch)
        except ValueError:
            n_skipped += 1
            continue
        pending.append(((waves_k, waves_c, waves_q, hpb, mk), spec, kernel))

    artifact_map = _compile_kernels_parallel(
        [k for _, _, k in pending], compile_kernel, arch, jobs
    )
    n_built = len(artifact_map)

    rt = Runtime()
    results = []

    X_dev = rt.alloc(X_host.nbytes)
    dY_dev = rt.alloc(dY_host.nbytes)
    dW_dev = rt.alloc(dW_host.nbytes)
    rt.memcpy_h2d(X_dev, as_u8_buffer(X_host), X_host.nbytes)
    rt.memcpy_h2d(dY_dev, as_u8_buffer(dY_host), dY_host.nbytes)
    rt.memset(dW_dev, 0, dW_host.nbytes)

    ref_out_wg = None
    if args.verify or args.dump_fail:
        ref_out_wg = conv_wgrad_reference(
            _values(X_host, dtype),
            _values(dY_host, dtype),
            ConvGeometry.from_direct_problem(p),
        )
        print(
            f"Reference wgrad computed in float64 {tuple(ref_out_wg.shape)}.",
            flush=True,
        )

    _stop = EarlyStop.for_case(args, problem, dtype, "wgrad")
    n_run = 0
    for combo, spec, kernel in pending:
        waves_k, waves_c, waves_q, hpb, mk = combo
        artifact = artifact_map[kernel.name]

        try:
            launcher = KernelLauncher(
                hsaco=artifact.hsaco,
                kernel_name=artifact.kernel_name,
                signature=sig_wg,
            )
        except HipError as e:
            n_skipped += 1
            print(f"[skip] {artifact.kernel_name}: {e}", file=sys.stderr, flush=True)
            continue

        # Delta register ring: each block owns one wo_tile (WO_BLOCK cols),
        # iterates H rows; S-strips are reused KH times via the register ring.
        grid, block_dim = direct_launch_geometry(spec)
        values = _direct_args.to_launch_values(
            int(dY_dev),
            int(X_dev),
            int(dW_dev),
            dY_host.nbytes,
            X_host.nbytes,
            dW_host.nbytes,
        )

        kernel_passed = None
        if (args.verify or args.dump_fail) and ref_out_wg is not None:
            # dW is fp32, accumulated into a zeroed buffer.
            rt.memset(dW_dev, 0, dW_host.nbytes)
            launcher(
                values, config=LaunchConfig(grid=grid, block=block_dim, fence=True)
            )
            dW_out = _read_back(rt, dW_host, dW_dev, dW_dtype)
            rel_err = peak_relative_error(dW_out, ref_out_wg, floor=1.0)
            tol = direct_verify_tol(dtype, arch)
            kernel_passed = rel_err < tol
            status = "PASS" if kernel_passed else f"FAIL(rel_err={rel_err:.2e})"
            print(f"  verify {artifact.kernel_name}: {status}", flush=True)
            rt.memset(dW_dev, 0, dW_host.nbytes)

        cfg_wg = LaunchConfig(grid=grid, block=block_dim)
        ms = _stop.measure(
            launcher.bind(values, config=cfg_wg),
            warmup=args.warmup,
            iters=args.iters,
            stream=0,
            passed=kernel_passed,
        )
        if ms is None:
            _stop.report(artifact.kernel_name)
            continue
        synchronize_and_release(0)
        tflops = flop / ms / 1e9
        gbps = bytes_xfer / ms / 1e6
        passed_str = (
            f"  {'PASS' if kernel_passed else 'FAIL'}"
            if kernel_passed is not None
            else ""
        )
        n_blocks = grid[0] * grid[1] * grid[2]
        results.append(
            {
                "wk": waves_k,
                "wc": waves_c,
                "wq": waves_q,
                "hpb": hpb,
                "mk": mk,
                "ms": ms,
                "tflops": tflops,
                "gbps": gbps,
                "passed": kernel_passed,
                "n_blocks": n_blocks,
                "kernel_name": artifact.kernel_name,
            }
        )
        n_run += 1
        print(
            f"[{n_run:4d}] wk={waves_k} wc={waves_c} wq={waves_q} hpb={hpb:2d} mk={mk:2d}"
            f"  blk={n_blocks:6d}  {tflops:6.1f} TFLOPS  {ms:.3f} ms{passed_str}",
            flush=True,
        )

    rt.free(X_dev)
    rt.free(dY_dev)
    rt.free(dW_dev)
    print(f"\nWgrad sweep done: {n_built} compiled, {n_skipped} skipped.", flush=True)

    if not results:
        print("No valid wgrad configurations found.", file=sys.stderr)
        if _stop.summary():
            print(_stop.summary(), file=sys.stderr)
        return 1, []

    results = _rank_verified(results, lambda r: r["tflops"], lambda r: r["passed"])
    if not results:
        print("No wgrad configuration passed verify.", file=sys.stderr)
        return 1, []
    best = results[0]
    passed_str = (
        f"  {'PASS' if best['passed'] else 'FAIL'}"
        if best["passed"] is not None
        else ""
    )
    print(
        f"\nBest wgrad: wk={best['wk']} wc={best['wc']} wq={best['wq']} hpb={best['hpb']} mk={best['mk']}  "
        f"blocks={best['n_blocks']}  {best['tflops']:.1f} TFLOPS  {best['ms']:.3f} ms{passed_str}",
        flush=True,
    )
    # The line benchmark_conv_compare.py reads ("Best: <tflops> TFLOPS — <name>"),
    # which the detailed line above does not match.
    print(
        f"Best: {best['tflops']:.1f} TFLOPS — {best['kernel_name']}  {best['ms']:.3f} ms",
        flush=True,
    )
    return 0, results


# ---------------------------------------------------------------------------
# MIOpen -F flag → direction string
# ---------------------------------------------------------------------------

# MIOpen -F bitmask: 1=fwd, 2=dgrad, 4=wgrad.
# When multiple bits are set the benchmark picks the highest-priority direction
# (wgrad > dgrad > fwd) so a single command maps to one sweep.
_FORW_TO_DIR = {
    1: "fwd",
    2: "dgrad",
    3: "dgrad",  # fwd+dgrad → dgrad
    4: "wgrad",
    5: "wgrad",  # fwd+wgrad → wgrad
    6: "wgrad",  # dgrad+wgrad → wgrad
    7: "wgrad",  # all → wgrad
}


# ---------------------------------------------------------------------------
# Dgrad sweep
# ---------------------------------------------------------------------------


def _run_dgrad_sweep(
    *,
    args,
    problem,
    dtype: str = "fp16",
    arch: str,
    compile_kernel,
    jobs: int,
    synchronize_and_release,
    time_launches,
    Runtime,
    KernelLauncher,
    LaunchConfig,
) -> "tuple[int, list]":
    """Benchmark the direct dgrad kernel.

    Dispatches to the depthwise dgrad kernel for cpg=1 (any stride) and to
    the MFMA grouped dgrad kernel for cpg>=4 (stride=1 only).
    """
    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_direct_grouped import (
        DirectConvDgradSpec,
        DirectReorganizeWeightsSpec,
        DirectTransposeWeightsDgradSpec,
        direct_launch_geometry,
        build_direct_conv_dgrad,
        is_valid_dgrad_spec,
    )
    from rocke.runtime.hip_module import HipError

    p = problem

    rng = np.random.default_rng(42)
    dY_host = _uniform(rng, (p.N, p.Ho, p.Wo, p.total_k), dtype)
    W_host = _uniform(rng, (p.total_k, p.KH, p.KW, p.cpg), dtype)
    dX_host = _host_like((p.N, p.H, p.W, p.total_c), dtype)

    bytes_xfer = float(dY_host.nbytes + W_host.nbytes + dX_host.nbytes)
    flop = float(p.flops)
    # Direct conv is AOT: the whole shape travels as kernargs.
    sig = conv_direct_args_signature(_abi_dtype(dtype), direction="dgrad")
    _direct_args = ConvArgs.from_problem(p, direction="dgrad")
    fprop_sig = conv_direct_args_signature(_abi_dtype(dtype))

    is_depthwise = p.cpg == 1

    if is_depthwise:
        # Depthwise dgrad: use ho-streaming kernel (better DRAM efficiency).
        from kernels.common.conv_direct_grouped import (
            DirectDepthwiseDgradStreamSpec,
            build_direct_depthwise_dgrad_streaming,
            is_valid_depthwise_dgrad_stream_spec,
        )

        combos_dw = list(itertools.product(_DW_BLOCK_W_DGRAD, _DW_BLOCK_WAVES))
        print(
            f"Sweeping {len(combos_dw)} depthwise dgrad combinations for {arch} {dtype} "
            f"{p.short()} (stride={p.stride}) ...",
            flush=True,
        )
        n_skipped = 0
        pending = []
        for block_w, block_waves in combos_dw:
            spec = DirectDepthwiseDgradStreamSpec(
                problem=p,
                name="rocke_bench_dw_dgrad",
                block_w=block_w,
                block_waves=block_waves,
            )
            ok, _ = is_valid_depthwise_dgrad_stream_spec(spec, arch=arch)
            if not ok:
                n_skipped += 1
                continue
            try:
                kernel = build_direct_depthwise_dgrad_streaming(spec, arch=arch)
            except ValueError:
                n_skipped += 1
                continue
            pending.append(((block_w, block_waves), spec, kernel))
    else:
        # Grouped dgrad: use the 2-kernel MFMA pipeline (transpose + fprop) for
        # stride=1, fall back to scalar FMA for stride > 1.
        # H-tiling (block_h) ensures enough blocks/CU even for groups=1.
        from kernels.common.conv_direct_grouped import (
            make_dgrad_fprop_spec,
            build_direct_transpose_weights_dgrad,
            DirectTransposeWeightsDgradSpec,
            build_direct_reorganize_weights,
            DirectReorganizeWeightsSpec,
            build_direct_mfma_dgrad,
            direct_dgrad_workspace_bytes,
            direct_dgrad_coalesced_workspace_bytes,
            is_valid_spec as is_valid_fprop_spec,
            build_direct_conv,
        )

        use_mfma = p.stride == 1

        if use_mfma:
            valid_bgs = [bg for bg in _BLOCK_GROUPS if p.groups % bg == 0]
            combos = list(itertools.product(_BLOCK_Q, valid_bgs))
            print(
                f"Sweeping {len(combos)} MFMA dgrad combinations for {arch} {dtype} {p.short()} "
                f"(cpg={p.cpg}, kpg={p.kpg}) ...",
                flush=True,
            )
            # Sweep (block_q, block_h, waves_q, waves_k, runtime_k_loop) combos.
            # runtime_k_loop=True: loads 1 K-atom at a time → ~55 VGPRs → 4 blks/CU.
            # waves_k>1 + preload: loads all K-atoms at once → ~200 VGPRs → 1 blk/CU.
            n_skipped = 0
            pending = []
            for block_q, block_groups in combos:
                for block_h in _DGRAD_BLOCK_H:
                    for waves_q, waves_k, use_rk, use_pg, use_k32 in dgrad_waves(dtype):
                        if block_q // waves_q < 16:
                            n_skipped += 1
                            continue
                        # fold_k32 requires kpg divisible by 32 AND N_K_ATOMS_32 divisible by waves_k.
                        # Without fold_k32 use ceil(kpg/16) atoms; still require divisibility by waves_k.
                        if use_k32:
                            if p.kpg % 32 != 0:
                                n_skipped += 1
                                continue
                            N_KA = p.kpg // 32
                        else:
                            N_KA = (p.kpg + 15) // 16
                        if N_KA == 0 or N_KA % waves_k != 0:
                            n_skipped += 1
                            continue
                        if tf32_narrow_reason(
                            "direct_grouped_dgrad_mfma",
                            p,
                            dict(
                                block_q=block_q,
                                waves_q=waves_q,
                                waves_k=waves_k,
                                runtime_k_loop=use_rk,
                                persistent_grid=use_pg,
                                fold_k32=use_k32,
                            ),
                            arch,
                        ):
                            n_skipped += 1
                            continue
                        from dataclasses import replace as dc_replace

                        fprop_spec = make_dgrad_fprop_spec(
                            p,
                            block_q=block_q,
                            block_groups=block_groups,
                            block_h=block_h,
                            waves_q=waves_q,
                            waves_k=waves_k,
                            runtime_k_loop=use_rk,
                            persistent_grid=use_pg,
                        )
                        if use_k32:
                            fprop_spec = dc_replace(fprop_spec, fold_k32=True)
                        ok, _ = is_valid_fprop_spec(fprop_spec, arch=arch)
                        if not ok:
                            n_skipped += 1
                            continue
                        try:
                            kt1 = build_direct_transpose_weights_dgrad(
                                DirectTransposeWeightsDgradSpec(problem=p), arch=arch
                            )
                            kt2 = build_direct_reorganize_weights(
                                DirectReorganizeWeightsSpec(
                                    problem=p, fold_k32=use_k32
                                ),
                                arch=arch,
                            )
                            kf = build_direct_conv(fprop_spec, arch=arch)
                            kt = (kt1, kt2)  # two-step transpose pipeline
                        except ValueError:
                            n_skipped += 1
                            continue
                        pending.append(
                            (
                                (
                                    block_q,
                                    block_groups,
                                    block_h,
                                    waves_q,
                                    waves_k,
                                    use_rk,
                                    use_pg,
                                    use_k32,
                                ),
                                fprop_spec,
                                (kt, kf),
                            )
                        )
        else:
            valid_bgs = [bg for bg in _BLOCK_GROUPS if p.groups % bg == 0]
            combos = list(itertools.product(_DGRAD_BLOCK_Q, valid_bgs))
            print(
                f"Sweeping {len(combos)} scalar-FMA dgrad combinations for {arch} {dtype} {p.short()} "
                f"(cpg={p.cpg}, kpg={p.kpg}, stride={p.stride}) ...",
                flush=True,
            )
            n_skipped = 0
            pending = []
            for block_q, block_groups in combos:
                spec = DirectConvDgradSpec(
                    problem=p,
                    name="rocke_bench_direct_dgrad",
                    block_q=block_q,
                    block_groups=block_groups,
                )
                ok, _ = is_valid_dgrad_spec(spec, arch=arch)
                if not ok:
                    n_skipped += 1
                    continue
                try:
                    kernel = build_direct_conv_dgrad(spec, arch=arch)
                except ValueError:
                    n_skipped += 1
                    continue
                pending.append(((block_q, block_groups), spec, kernel))

    # Compile all kernels (flatten tuples for MFMA pipeline).
    all_kernels = []
    for _, _, kernel_or_pair in pending:
        if isinstance(kernel_or_pair, tuple) and isinstance(kernel_or_pair[0], tuple):
            # (kt1, kt2), kf structure
            kt1, kt2 = kernel_or_pair[0]
            kf_k = kernel_or_pair[1]
            all_kernels.extend([kt1, kt2, kf_k])
        elif isinstance(kernel_or_pair, tuple):
            all_kernels.extend(kernel_or_pair)
        else:
            all_kernels.append(kernel_or_pair)
    artifact_map = _compile_kernels_parallel(all_kernels, compile_kernel, arch, jobs)
    n_built = len(artifact_map)

    rt = Runtime()
    results = []

    dY_dev = rt.alloc(dY_host.nbytes)
    W_dev = rt.alloc(W_host.nbytes)
    dX_dev = rt.alloc(dX_host.nbytes)
    rt.memcpy_h2d(dY_dev, as_u8_buffer(dY_host), dY_host.nbytes)
    rt.memcpy_h2d(W_dev, as_u8_buffer(W_host), W_host.nbytes)
    rt.memset(dX_dev, 0, dX_host.nbytes)

    _I32_MAX = (1 << 31) - 1
    _too_large = [
        (name, nb)
        for name, nb in [
            ("dY", dY_host.nbytes),
            ("W", W_host.nbytes),
            ("dX", dX_host.nbytes),
        ]
        if nb > _I32_MAX
    ]
    if _too_large:
        desc = ", ".join(f"{n}={nb}" for n, nb in _too_large)
        print(
            f"[skip] problem too large for i32 byte-offset params ({desc}); skipping.",
            flush=True,
        )
        return 0, []

    # Workspaces for 3-kernel MFMA pipeline:
    # wt_dev:  W_T (step 1, simple transposed weights)
    # wt_coa:  W_coa (step 2, reorganized coalesced weights)
    # The fprop kernel reads from wt_coa.
    wt_dev = None
    wt_coa = None
    if not is_depthwise and use_mfma:
        from kernels.common.conv_direct_grouped import (
            direct_dgrad_workspace_bytes,
            direct_dgrad_coalesced_workspace_bytes,
        )

        # Use the LARGEST possible workspace (max over the fold_k32 settings the
        # problem admits: fold_k32 needs kpg % 32 == 0).
        wt_dev = rt.alloc(direct_dgrad_workspace_bytes(p))
        _wt_coa_max = max(
            direct_dgrad_coalesced_workspace_bytes(p, fold_k32=k32)
            for k32 in (False, True)
            if not k32 or p.kpg % 32 == 0
        )
        wt_coa = rt.alloc(_wt_coa_max)

    ref_out = None
    if args.verify or args.dump_fail:
        ref_out = conv_dgrad_reference(
            _values(dY_host, dtype),
            _values(W_host, dtype),
            ConvGeometry.from_direct_problem(p),
        )
        print(
            f"Reference dgrad computed in float64 {tuple(ref_out.shape)}.", flush=True
        )

    _stop = EarlyStop.for_case(args, problem, dtype, "dgrad")
    n_run = 0
    for combo, spec, kernel_or_pair in pending:
        is_mfma_pair = isinstance(kernel_or_pair, tuple)

        if is_depthwise:
            block_w, block_waves = combo
            grid, block_dim = direct_launch_geometry(spec)
            label = f"bw={block_w:3d} waves={block_waves}"
            kernel = kernel_or_pair
        elif is_mfma_pair:
            # 3-kernel MFMA pipeline: transpose → reorganize → fprop.
            (kt1, kt2), kf = kernel_or_pair
            (
                block_q,
                block_groups,
                block_h,
                waves_q,
                waves_k,
                use_rk,
                use_pg,
                use_k32,
            ) = combo
            # Step 1: simple transpose W_orig → W_T (scalar per thread)
            t1_grid, _ = direct_launch_geometry(
                DirectTransposeWeightsDgradSpec(problem=p)
            )
            # Step 2: reorganize W_T → W_coa (vec4 per thread, coalesced stores)
            t2_grid, _ = direct_launch_geometry(
                DirectReorganizeWeightsSpec(problem=p, fold_k32=use_k32)
            )
            # Step 3: fprop with coalesced preloads (persistent grids included)
            f_grid, block_dim = direct_launch_geometry(spec)
            rk_tag = "+rk" if use_rk else ""
            pg_tag = "+pg" if use_pg else ""
            k32_tag = "+k32" if use_k32 else ""
            label = f"bq={block_q} bh={block_h} wq={waves_q} wk={waves_k}{rk_tag}{pg_tag}{k32_tag} MFMA"
            kernel = kf
            kt = (kt1, kt2)  # for artifact lookup below
        else:
            block_q, block_groups = combo
            grid, block_dim = direct_launch_geometry(spec)
            label = f"bq={block_q:3d} bg={block_groups:3d} scFMA"
            kernel = kernel_or_pair

        artifact = artifact_map.get(kernel.name)
        if artifact is None:
            n_skipped += 1
            continue

        # The MFMA pipeline's last step is a *forward* kernel run on the
        # transposed problem (dY -> dX), so it takes the forward ABI with that
        # problem's extents -- not the dgrad ABI of the original problem.
        # The two only coincide numerically when cpg == kpg.
        fprop_args = ConvArgs.from_problem(spec.problem) if is_mfma_pair else None
        try:
            launcher = KernelLauncher(
                hsaco=artifact.hsaco,
                kernel_name=artifact.kernel_name,
                signature=fprop_sig if is_mfma_pair else sig,
            )
        except HipError as e:
            n_skipped += 1
            print(f"[skip] {artifact.kernel_name}: {e}", file=sys.stderr, flush=True)
            continue

        # For 3-kernel MFMA pipeline: load transpose1 and reorganize launchers.
        t1_launcher = t2_launcher = None
        if is_mfma_pair:
            from kernels.common.conv_abi import (
                conv_direct_transform_signature as _transform_signature,
            )

            _wt_sig = _transform_signature(dtype)
            kt1_art = artifact_map.get(kt[0].name)
            kt2_art = artifact_map.get(kt[1].name)
            if kt1_art is None or kt2_art is None:
                n_skipped += 1
                continue
            try:
                t1_launcher = KernelLauncher(
                    hsaco=kt1_art.hsaco,
                    kernel_name=kt1_art.kernel_name,
                    signature=_wt_sig,
                )
                t2_launcher = KernelLauncher(
                    hsaco=kt2_art.hsaco,
                    kernel_name=kt2_art.kernel_name,
                    signature=_wt_sig,
                )
            except HipError as e:
                n_skipped += 1
                print(f"[skip] transpose {e}", file=sys.stderr, flush=True)
                continue

        if is_mfma_pair:
            wt1_nbytes = direct_dgrad_workspace_bytes(p)
            wt2_nbytes = direct_dgrad_coalesced_workspace_bytes(p, fold_k32=use_k32)
            t1_values = {
                "A": W_dev,
                "D": wt_dev,
                "A_bytes": W_host.nbytes,
                "D_bytes": wt1_nbytes,
            }
            t2_values = {
                "A": wt_dev,
                "D": wt_coa,
                "A_bytes": wt1_nbytes,
                "D_bytes": wt2_nbytes,
            }
            # wk>1 OR runtime_k_loop=True: coalesced preload reads W_coa.
            # wk=1 and not runtime_k_loop: runtime loops expect W_T (wt_dev).
            if waves_k > 1 or use_rk:
                f_values = fprop_args.to_launch_values(
                    int(dY_dev),
                    int(wt_coa),
                    int(dX_dev),
                    dY_host.nbytes,
                    wt2_nbytes,
                    dX_host.nbytes,
                )

                def run_mfma_dgrad():
                    t1_launcher(
                        t1_values, config=LaunchConfig(grid=t1_grid, block=(64, 1, 1))
                    )
                    t2_launcher(
                        t2_values, config=LaunchConfig(grid=t2_grid, block=(64, 1, 1))
                    )
                    launcher(
                        f_values, config=LaunchConfig(grid=f_grid, block=block_dim)
                    )

            else:
                f_values = fprop_args.to_launch_values(
                    int(dY_dev),
                    int(wt_dev),
                    int(dX_dev),
                    dY_host.nbytes,
                    wt1_nbytes,
                    dX_host.nbytes,
                )

                def run_mfma_dgrad():
                    t1_launcher(
                        t1_values, config=LaunchConfig(grid=t1_grid, block=(64, 1, 1))
                    )
                    launcher(
                        f_values, config=LaunchConfig(grid=f_grid, block=block_dim)
                    )

            values = None
        else:
            values = _direct_args.to_launch_values(
                int(dY_dev),
                int(W_dev),
                int(dX_dev),
                dY_host.nbytes,
                W_host.nbytes,
                dX_host.nbytes,
            )

        kernel_passed = None
        if args.verify or args.dump_fail:
            if is_mfma_pair:
                # Verify: run both kernels then compare dX to reference.
                rt.memset(dX_dev, 0, dX_host.nbytes)
                run_mfma_dgrad()
                synchronize_and_release(0)
                dX_out = _read_back(rt, dX_host, dX_dev, dtype)
                if ref_out is not None:
                    rel_err = peak_relative_error(dX_out, ref_out, floor=1.0)
                    tol = direct_verify_tol(dtype, arch)
                    kernel_passed = rel_err < tol
                    status = "PASS" if kernel_passed else f"FAIL(rel_err={rel_err:.2e})"
                    print(f"  verify {artifact.kernel_name}: {status}", flush=True)
                rt.memset(dX_dev, 0, dX_host.nbytes)
            else:
                stopped, kernel_passed = _verify_kernel(
                    rt=rt,
                    launcher=launcher,
                    values=values,
                    grid=grid,
                    block=block_dim,
                    out_dev=dX_dev,
                    out_like=dX_host,
                    out_dtype=dtype,
                    ref_out=ref_out,
                    kernel_name=artifact.kernel_name,
                    dump_fail=args.dump_fail,
                    tol=direct_verify_tol(dtype, arch),
                )
                if stopped:
                    rt.free(dY_dev)
                    rt.free(W_dev)
                    rt.free(dX_dev)
                    if wt_dev:
                        rt.free(wt_dev)
                    return 1, []
                rt.memset(dX_dev, 0, dX_host.nbytes)

        if is_mfma_pair:
            ms = _stop.measure(
                run_mfma_dgrad,
                warmup=args.warmup,
                iters=args.iters,
                stream=0,
                passed=kernel_passed,
            )
        else:
            cfg = LaunchConfig(grid=grid, block=block_dim)
            ms = _stop.measure(
                launcher.bind(values, config=cfg),
                warmup=args.warmup,
                iters=args.iters,
                stream=0,
                passed=kernel_passed,
            )
        if ms is None:
            _stop.report(label)
            continue
        synchronize_and_release(0)
        tflops = flop / ms / 1e9
        gbps = bytes_xfer / ms / 1e6
        passed_str = (
            f"  {'PASS' if kernel_passed else 'FAIL'}"
            if kernel_passed is not None
            else ""
        )
        results.append(
            {
                "label": label,
                "ms": ms,
                "tflops": tflops,
                "gbps": gbps,
                "passed": kernel_passed,
            }
        )
        n_run += 1
        print(
            f"[{n_run:4d}] {label}  {tflops:6.1f} TFLOPS  {ms:.3f} ms{passed_str}",
            flush=True,
        )

    rt.free(dY_dev)
    rt.free(W_dev)
    rt.free(dX_dev)
    if wt_dev:
        rt.free(wt_dev)
    if wt_coa:
        rt.free(wt_coa)
    print(f"\nDgrad sweep done: {n_built} compiled, {n_skipped} skipped.", flush=True)

    if not results:
        print("No valid dgrad configurations found.", file=sys.stderr)
        if _stop.summary():
            print(_stop.summary(), file=sys.stderr)
        return 1, []

    results = _rank_verified(results, lambda r: r["tflops"], lambda r: r["passed"])
    if not results:
        print("No dgrad configuration passed verify.", file=sys.stderr)
        return 1, []
    best = results[0]
    passed_str = (
        f"  {'PASS' if best['passed'] else 'FAIL'}"
        if best["passed"] is not None
        else ""
    )
    print(
        f"\nBest: {best['tflops']:.1f} TFLOPS — {best['label']}  {best['ms']:.3f} ms{passed_str}",
        flush=True,
    )
    return 0, results


# ---------------------------------------------------------------------------
# Cache modes: --compile-all and --run-from-cache
# ---------------------------------------------------------------------------


def _cache_directions(args) -> "tuple[str, ...] | None":
    if not args.directions:
        return None
    from benchmarks.common.direct_kernel_sweep import DIRECT_DIRECTIONS

    directions = tuple(d.strip() for d in args.directions.split(",") if d.strip())
    for d in directions:
        if d not in DIRECT_DIRECTIONS:
            raise ValueError(
                f"direct conv has no {d!r} kernel; use {', '.join(DIRECT_DIRECTIONS)}"
            )
    return directions


def _cache_variants(args) -> "frozenset[str]":
    """The cache variants ``--variants`` keeps (empty: every variant)."""
    if not getattr(args, "variants", None):
        return frozenset()
    from benchmarks.common.direct_kernel_sweep import DIRECT_CAPABILITIES

    variants = frozenset(v.strip() for v in args.variants.split(",") if v.strip())
    unknown = sorted(variants - set(DIRECT_CAPABILITIES))
    if unknown:
        raise ValueError(
            f"unknown direct variant(s) {', '.join(unknown)}; use "
            f"{', '.join(DIRECT_CAPABILITIES)}"
        )
    return variants


def _filter_variants(plans: list, rejected: list, variants: "frozenset[str]"):
    """``(plans, rejected)`` of the cache variants ``--variants`` keeps (all of
    them when ``variants`` is empty). Either list may come back empty."""
    if not variants:
        return plans, rejected
    return (
        [pl for pl in plans if pl.identity.algorithm in variants],
        [r for r in rejected if r[0].algorithm in variants],
    )


def _no_plan_reason(rejected: list, dtype: str, variants: "frozenset[str]") -> str:
    """Why a case has no runnable cached kernel, from its (filtered) rejections:
    the first rejection's reason, else what is missing from the cache."""
    if rejected:
        return rejected[0][1]
    if variants:
        return (
            f"no cached {dtype} kernel of --variants {', '.join(sorted(variants))} "
            "has these capabilities"
        )
    return (
        f"no cached {dtype} kernel has these capabilities; "
        f"build them with --compile-all --dtype {dtype}"
    )


def _measure_plans(
    *,
    args,
    plans,
    modules,
    rt,
    ptrs,
    sizes,
    inputs,
    out_name,
    out_like,
    out_dtype,
    ref_out,
    flop,
    bytes_xfer,
    stop,
    chunks,
    per_chunk,
    ref_floor: float = 1.0,
    tol,
    honest=None,
):
    """Time every plan of one case. Returns ``(results, rc)``.

    ``results`` holds one ``(TFLOPS, GB/s, ms, passed, label)`` row per plan
    that ran; ``rc`` is 1 when a plan failed verification against ``tol``
    (:func:`direct_kernel_sweep.direct_verify_tol`). A plan is bound
    here rather than by the caller because every plan of a case reads and
    writes the same buffers: ``ptrs`` / ``sizes`` are the case's, shared.

    ``--fast-rank`` swaps the per-plan protocol (warmup plus timed loop, each
    its own device drain) for :func:`_fast_rank_plans`. Everything else about
    the case -- the rows, the ranked table, the record file -- is unchanged.

    ``modules`` is the run's loaded-binary cache: a plan's binaries are
    shape-generic, so a step's module is loaded on the first case that uses
    it and every later case binds against the same one.

    ``ref_floor`` floors the reference peak of the verify error
    (:func:`conv_fill.ref_floor` of the case's direction). ``out_like`` is a
    host array shaped like the output, stored as ``out_dtype``.
    """
    from benchmarks.common.direct_kernel_sweep import launch_values
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import HipError
    from rocke.runtime.launcher import LaunchConfig

    results: list = []
    rc = 0
    n_plans = len(plans)
    width = len(str(n_plans))

    def plan_chunks(plan):
        # a one-launch plan (see _one_launch) covers the whole batch
        return [sum(chunks)] if len(per_chunk[plan.label]) == 1 else chunks

    def bind(plan):
        """The plan's launch, or ``None`` if a step cannot be loaded."""
        try:
            launches = [
                (
                    modules.launcher(
                        hsaco_path=st.hsaco_path,
                        kernel_name=st.kernel_name,
                        signature=st.signature,
                    ),
                    launch_values(
                        st,
                        *_chunk_buffers(
                            ptrs,
                            sizes,
                            inputs,
                            out_name,
                            plan_chunks(plan),
                            i,
                            clamp=_one_launch(plan, getattr(args, "one_launch", False)),
                        ),
                    ),
                    LaunchConfig(grid=st.grid, block=st.block, stream=0),
                )
                for i, chunk_plan in enumerate(per_chunk[plan.label])
                for st in chunk_plan.steps
            ]
        except HipError as e:
            print(f"  [skip] {plan.label}: {e}", flush=True)
            return None

        # Each step packed once: a timed loop that packs per launch times the
        # host, not a short kernel. A kernarg past its packed width (a byte
        # extent over 2^31 on an i32 field) skips the plan, not the sweep.
        try:
            bound = [
                launcher.bind(values, config=cfg) for launcher, values, cfg in launches
            ]
        except struct.error as e:
            print(f"  [skip] {plan.label}: kernarg does not fit ({e})", flush=True)
            return None

        if honest is not None:
            return _honest_wgrad_run(
                plan, per_chunk[plan.label], bound, rt, ptrs, sizes, honest
            )

        def run(bound=bound):
            for launch in bound:
                launch()

        return run

    def verify(plan, run) -> bool:
        """Peak-normalised rel-err of one plan against the case's reference."""
        nonlocal rc

        # WIP: --verify-poison <byte> fills the output first (a plan that
        # skips part of it then fails instead of passing on zeros)
        poison = getattr(args, "verify_poison", 0)
        rt.memset(ptrs[out_name], poison if out_name != "dw" else 0, out_like.nbytes)
        # Two-stage wgrad scratch accumulates too: zeroed again for the
        # verified launch, as the target is.
        for name in plan.zeroed:
            rt.memset(ptrs[name], 0, sizes[name])
        if honest is not None:
            # a plan that skips part of dW must not pass on the last one's
            rt.memset(ptrs["dw16"], 0, sizes["dw16"])
        run()
        synchronize_and_release(0)
        if honest is not None:
            # WIP: the 16-bit dW the honest call writes
            dw16_like = _host_like(out_like.shape, honest["dtype"])
            out = _read_back(rt, dw16_like, ptrs["dw16"], honest["dtype"])
        else:
            out = _read_back(rt, out_like, ptrs[out_name], out_dtype)
        rel_err = peak_relative_error(out, ref_out, floor=ref_floor)
        passed = rel_err < tol
        if not passed:
            rc = 1
            print(f"  verify {plan.label}: FAIL(rel_err={rel_err:.2e})", flush=True)
        return passed

    def row(ms, passed, label, idx) -> None:
        """Print one measured plan's status line, and rank it unless it failed.

        A plan that failed verification is still printed (its FAIL belongs in
        the log), but kept out of ``results`` -- the list the ranking and the
        recorded winner are built from -- so a fast wrong answer cannot become
        ``Best:``.
        """
        tflops = flop / ms / 1e9
        if passed is not False:
            results.append((tflops, bytes_xfer / ms / 1e6, ms, passed, label))
        # One line per measured launch, as the implicit-GEMM sweep prints, so a
        # long run shows its progress and partial results rather than only the
        # ranked table at the end.
        verdict = "" if passed is None else ("  PASS" if passed else "  FAIL")
        print(
            f"  [{idx:>{width}}/{n_plans}] "
            f"{tflops:7.1f} TFLOPS  {ms:8.3f} ms{verdict}  {label}",
            flush=True,
        )

    if args.fast_rank:
        _fast_rank_plans(
            args=args,
            plans=plans,
            bind=bind,
            verify=verify if ref_out is not None else None,
            stop=stop,
            row=row,
            width=width,
        )
        return results, rc

    for plan_idx, plan in enumerate(plans, 1):
        run = bind(plan)
        if run is None:
            continue

        passed = None if ref_out is None else verify(plan, run)

        try:
            ms = stop.measure(
                run,
                warmup=args.warmup,
                iters=args.iters,
                stream=0,
                passed=passed,
            )
        except (HipError, RuntimeError) as e:
            print(f"  [skip] {plan.label}: {e}", flush=True)
            # time_launches drained before raising, but it does not raise a
            # failed drain (the launch error is the one it reports). Drain
            # again so a failed drain ends the sweep here, before the shared
            # buffers are freed with launches possibly still using them.
            synchronize_and_release(0)
            continue
        if ms is None:
            stop.report(plan.label)
            continue
        synchronize_and_release(0)
        row(ms, passed, plan.label, plan_idx)

    return results, rc


def _fast_rank_plans(*, args, plans, bind, verify, stop, row, width) -> None:
    """Rank one case's plans with :mod:`benchmarks.common.batched_timing`.

    The probe times every plan with one device drain per chunk instead of
    three per plan, and keeps only the best ``--fast-rank-finalists``; those
    are timed again with the full ``--warmup``/``--iters``, so every reported
    number comes from the same protocol the per-plan path uses. A plan the
    probe ranked out is reported with its probe time and never measured again.

    Two consequences worth knowing, both of them the point of the flag:
    ``--verify`` checks the finalists rather than every plan (a plan that is
    30x off the best is not worth a reference comparison), and the ranked
    table holds at most ``--fast-rank-finalists`` rows.
    """
    from benchmarks.common import batched_timing

    n = len(plans)

    def _on_probe(r) -> None:
        if r.failed:
            return
        print(
            f"  [{r.index + 1:>{width}}/{n}] probe {r.probe_ms:8.3f} ms  "
            f"{plans[r.index].label}",
            flush=True,
        )

    def _on_finalist(i, run):
        return None if verify is None else verify(plans[i], run)

    ranked = batched_timing.rank(
        n,
        lambda i: bind(plans[i]),
        warmup=args.warmup,
        iters=args.iters,
        probe_warmup=args.fast_rank_warmup,
        probe_iters=args.fast_rank_iters,
        finalists=args.fast_rank_finalists,
        chunk=args.fast_rank_chunk,
        primer=args.fast_rank_primer,
        timing=args.timing,
        on_probe=_on_probe,
        on_finalist=_on_finalist,
    )
    n_probed = sum(1 for r in ranked if r.probe_ms is not None)
    n_final = sum(1 for r in ranked if r.is_finalist)
    print(
        f"  probe: {n_probed}/{n} timed, {n_final} finalist(s) measured in full "
        f"({args.timing} timing)",
        flush=True,
    )
    for r in ranked:
        if r.ms is None:
            continue
        stop.note(r.ms, passed=r.passed)
        row(r.ms, r.passed, plans[r.index].label, r.index + 1)


def _cache_dispatch(args, arch: str, cases: list) -> int:
    """Handle the two cache modes.

    ``--compile-all`` builds every kernel in the capability list of
    :mod:`benchmarks.common.direct_kernel_sweep` and never touches a GPU; the
    binaries take N, H, W and groups as kernargs, so the same cache serves
    every later shape with matching filter/stride/padding/channels.
    ``--run-from-cache`` runs the parsed cases on the cached kernels that fit.
    """
    from pathlib import Path

    from benchmarks.common.direct_kernel_sweep import compile_all_direct
    from benchmarks.common.kernel_cache import KernelCache
    from benchmarks.common.kernel_sweep import describe_cache
    from rocke.core.arch import ArchTarget

    try:
        directions = _cache_directions(args)
    except ValueError as e:
        print(f"error: --directions: {e}", file=sys.stderr)
        return 2
    if args.compile_all and args.variants:
        print("error: --variants only filters --run-from-cache", file=sys.stderr)
        return 2
    try:
        _cache_variants(args)
    except ValueError as e:
        print(f"error: --variants: {e}", file=sys.stderr)
        return 2

    if args.compile_all:
        directions = directions or args.compile_directions
        cache_dir = Path(args.cache_dir) if args.cache_dir else Path("./kernel_cache")
        rc = 0
        for dtype in args.compile_dtypes:
            rc = max(
                rc,
                compile_all_direct(
                    cache=KernelCache(cache_dir, arch),
                    arch=arch,
                    target=ArchTarget.from_gfx(arch),
                    directions=directions,
                    jobs=os.cpu_count() if args.jobs == 0 else max(1, args.jobs),
                    limit=args.limit,
                    dtype=dtype,
                ),
            )
        return rc

    cache = KernelCache(Path(args.run_from_cache), arch)
    # Only the direct kernels: the implicit-GEMM entries sharing the cache
    # are far more numerous and this run never launches them.
    rc = describe_cache(
        cache,
        directions=(
            "direct_fwd",
            "direct_dgrad",
            "direct_dgrad_helper",
            "direct_fwd_helper",
            "direct_wgrad",
            "direct_wgrad_helper",
        ),
    )
    if rc:
        return rc
    return _run_from_cache(args, arch, cases, cache, directions)


_TENSOR_LIMIT = 1 << 31
_I32_MAX = _TENSOR_LIMIT - 1


def _batch_chunks(p, direction: str) -> List[int]:
    """Images per launch: the fewest balanced batch chunks that keep every
    activation under 2 GiB (``[N]`` when one launch fits). An image is sized
    in its storage type: fp32 / tf32 images are twice fp16's.

    The chunks need not divide N; they differ by at most one image (N=31 that
    fits 15 images per launch runs as 11 + 10 + 10). wgrad reduces over N, so
    its chunks are not independent launches, but they can accumulate: every
    chunk adds into the one dW, zeroed once, which only a kernel that adds
    into dW can do (:func:`_accumulates_dw`).
    """
    per_image = max(_image_bytes(p))
    per_launch = (_TENSOR_LIMIT - 1) // per_image
    if p.N <= per_launch or per_launch < 1:
        return [p.N]
    n_steps = -(-p.N // per_launch)
    base, extra = divmod(p.N, n_steps)
    return [base + (i < extra) for i in range(n_steps)]


def _chunk_buffers(ptrs, sizes, inputs, out_name, chunks, i, clamp=False):
    """``(ptrs, sizes)`` with the activations narrowed to batch chunk ``i``
    of ``chunks`` (images per chunk, in batch order). ``clamp`` is set for a
    one-launch plan only: any other plan keeps its true byte sizes, so the
    kernarg packer still refuses an oversized buffer."""
    if len(chunks) == 1:
        if not clamp or all(v <= _I32_MAX for v in sizes.values()):
            return ptrs, sizes
        # a one-launch plan (see _one_launch) rebases its activations per
        # image / segment and never reads their byte sizes: the i32 kernargs
        # take a clamped value
        return ptrs, {k: min(v, _I32_MAX) for k, v in sizes.items()}
    ptrs, sizes = dict(ptrs), dict(sizes)
    n_total, n0 = sum(chunks), sum(chunks[:i])
    # wgrad's dW has no batch: every chunk adds into the whole of it.
    batched = [out_name] if out_name != "dw" else []
    for name in [n for n in inputs if n != "w"] + batched:
        per_image = sizes[name] // n_total
        ptrs[name] = ptrs[name] + n0 * per_image
        sizes[name] = chunks[i] * per_image
    return ptrs, sizes


def _chunk_plans(plan_fn, p, chunks, one_launch: bool = False):
    """Plans for a problem run as ``chunks`` (see :func:`_batch_chunks`).

    ``plan_fn(problem)`` returns ``(plans, rejected)`` for one launch's
    problem; each distinct chunk size is planned on its own batch, so a
    kernel's grid and re-validation see the images it really runs. Returns
    ``(plans, rejected, per_chunk)``: the kernels that serve every chunk size
    (as planned for the first chunk), the rejections, and per plan label the
    plan of each chunk in order.
    """
    by_size = {}
    for n in dict.fromkeys(chunks):
        by_size[n] = plan_fn(p if n == p.N else dataclasses.replace(p, N=n))
    # WIP (L64): the kernels that rebase their activations per image /
    # segment run the whole batch as one launch
    whole = []
    if len(chunks) > 1:
        whole = [pl for pl in plan_fn(p)[0] if _one_launch(pl, one_launch)]
    plans, rejected = by_size[chunks[0]]
    rejected = list(rejected)
    labels = {n: {pl.label: pl for pl in sized[0]} for n, sized in by_size.items()}
    for n, sized in by_size.items():
        rejected += [r for r in sized[1] if r not in rejected]
        missing = [pl for pl in plans if pl.label not in labels[n]]
        rejected += [
            (pl.identity, f"does not serve a batch chunk of {n} images")
            for pl in missing
        ]
        plans = [pl for pl in plans if pl.label in labels[n]]
    per_chunk = {pl.label: [labels[n][pl.label] for n in chunks] for pl in plans}
    if whole:
        one = {pl.label for pl in whole}
        plans = [pl for pl in plans if pl.label not in one] + whole
        for pl in whole:
            per_chunk[pl.label] = [pl]
    return plans, rejected, per_chunk


def _one_launch(plan, rr: bool = False) -> bool:
    """A plan whose kernels address the activations through a per-image (rr)
    or per-segment (tiled wgrad ``l64``) 64-bit rebased base: one launch
    serves a batch past the 2^31-byte buffer range. WIP (L64, python only):
    rr only with ``rr`` (``--one-launch``); the tiled wgrad l64 cells always."""
    ident = getattr(plan, "identity", None)
    if ident is None:
        return False
    algo = ident.algorithm
    knobs = ident.knobs or ""
    if algo == "direct_fwd_rr_mfma":
        return rr
    return algo == "direct_wgrad_tiled" and '"l64": true' in knobs


def _accumulates_dw(plan) -> bool:
    """A one-step wgrad plan with no scratch: its kernel adds its tiles into
    the zeroed fp32 dW (atomics), so its launches over batch chunks sum. A fold
    or reduce step, or a scratch slab, writes dW instead."""
    if '"one_split": true' in (plan.identity.knobs or ""):
        return False  # WIP: the one-split tiled wgrad stores its dW tile
    return len(plan.steps) == 1 and not plan.workspaces and not plan.zeroed


def _wgrad_honest(args, direction, dtype) -> bool:
    """WIP: time a 16-bit wgrad as the provider runs it (``--wgrad-honest``).

    The provider zeroes the fp32 target of an atomic kernel and casts the fp32
    dW into the 16-bit one on every call; both are part of the timed call.
    """
    return (
        getattr(args, "wgrad_honest", False)
        and direction == "wgrad"
        and dtype in ("fp16", "bf16")
    )


_HONEST_REDUCES: dict = {}


def _honest_reduce(spec, arch):
    """A launcher of the wgrad reduce ``spec`` (compiled once per run)."""
    from rocke import compile_kernel
    from rocke.runtime.launcher import KernelLauncher

    from kernels.common.conv_wgrad_workspace_reduce import (
        build_conv_wgrad_workspace_reduce,
        wgrad_reduce_signature,
    )

    key = (spec.dtype_d, spec.ws_replicas)
    if key not in _HONEST_REDUCES:
        art = compile_kernel(build_conv_wgrad_workspace_reduce(spec), arch=arch)
        _HONEST_REDUCES[key] = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=wgrad_reduce_signature(spec),
        )
    return _HONEST_REDUCES[key]


def _honest_wgrad_run(plan, chunk_plans, bound, rt, ptrs, sizes, honest):
    """WIP: ``plan``'s timed call with the provider's per-call steps.

    - two-stage (fp32 replicas in ``ws_wgrad``): zero the scratch, run, and
      fold the replicas straight into the 16-bit dW (the reduce casts);
    - folded (partials in ``ws``, the fold writes the fp32 dW whole): run,
      then cast the fp32 dW into the 16-bit one;
    - atomic (adds into the fp32 dW): zero it, run, cast.
    A one-split tiled kernel stores its dW tiles: run, cast.
    """
    import dataclasses

    from rocke.runtime.launcher import LaunchConfig

    from kernels.common.conv_wgrad_workspace_reduce import wgrad_reduce_grid
    from kernels.conv.direct_variants import direct_wgrad_reduce_spec

    p, dtype, arch = honest["p"], honest["dtype"], honest["arch"]
    steps = [st for cp in chunk_plans for st in cp.steps]
    zero, main, post = [], [], []
    two_stage = "ws_wgrad" in plan.workspaces
    folded = any(st.buffers[2] == "ws" for st in steps)
    stores = '"one_split": true' in (plan.identity.knobs or "")
    # WIP: a dw16 kernel or a 16-bit fold writes the 16-bit dW whole
    direct16 = any(st.buffers[2] == "dw16" for st in steps)
    if direct16:
        if '"pk16": true' in (plan.identity.knobs or ""):
            # packed 16-bit atomics into the 16-bit dW: zero it per call
            zero.append(("dw16", sizes["dw16"]))
    elif two_stage:
        zero.append(("ws_wgrad", plan.workspaces["ws_wgrad"]))
    elif not folded and not stores:
        zero.append(("dw", sizes["dw"]))
    for st, launch in zip(steps, bound):
        if two_stage and st.buffers == ("ws_wgrad", None, "dw"):
            sc = dict(st.scalars)
            reps = plan.workspaces["ws_wgrad"] // (
                4 * sc["wg_M"] * sc["wg_N"] * sc["groups"]
            )
            spec = dataclasses.replace(
                direct_wgrad_reduce_spec(plan.identity.algorithm, p, reps),
                dtype_d=dtype,
            )
            values = dict(
                ws_ptr=ptrs["ws_wgrad"],
                dw_ptr=ptrs["dw16"],
                ws_bytes=plan.workspaces["ws_wgrad"],
                dw_bytes=sizes["dw16"],
                **sc,
            )
            cfg = LaunchConfig(grid=st.grid, block=st.block, stream=0)
            main.append(_honest_reduce(spec, arch).bind(values, config=cfg))
        else:
            main.append(launch)
    if not two_stage and not direct16:
        spec = dataclasses.replace(
            direct_wgrad_reduce_spec("direct_wgrad", p, 1), dtype_d=dtype
        )
        values = dict(
            ws_ptr=ptrs["dw"],
            dw_ptr=ptrs["dw16"],
            wg_M=spec.wg_M,
            wg_N=spec.wg_N,
            ws_bytes=sizes["dw"],
            dw_bytes=sizes["dw16"],
            groups=spec.groups,
        )
        cfg = LaunchConfig(
            grid=wgrad_reduce_grid(spec), block=(spec.block_size, 1, 1), stream=0
        )
        post.append(_honest_reduce(spec, arch).bind(values, config=cfg))

    # WIP probe: --wgrad-honest-skip zero,cast drops a part (timing only;
    # verify fails without the cast)
    skip = honest.get("skip", ())
    if "zero" in skip:
        zero = []
    if "cast" in skip:
        post = []

    def run():
        for name, nbytes in zero:
            rt.memset_async(ptrs[name], 0, nbytes, 0)
        for launch in main:
            launch()
        for launch in post:
            launch()

    return run


def _wgrad_chunk_plans(plans, rejected, per_chunk, chunks):
    """``(plans, rejected)`` for a wgrad problem run as ``chunks``: past one
    chunk, only the plans whose every chunk accumulates into dW."""
    if len(chunks) == 1:
        return plans, rejected
    keep = [
        pl
        for pl in plans
        if len(per_chunk[pl.label]) == 1
        or all(map(_accumulates_dw, per_chunk[pl.label]))
    ]
    rejected = list(rejected) + [
        (
            pl.identity,
            f"a wgrad batch run as {len(chunks)} chunks needs a kernel that "
            f"accumulates into dW",
        )
        for pl in plans
        if pl not in keep
    ]
    return keep, rejected


def _run_from_cache(args, arch: str, cases: list, cache, directions) -> int:
    """Benchmark every cached kernel that can run each case. Nothing is compiled.

    Each case runs in its own direction (``--direction`` or the MIOpen ``-F``
    flag) unless ``--directions`` names the directions explicitly.
    """
    from benchmarks.common.direct_kernel_sweep import PlanOptions, direct_plans
    from benchmarks.common.module_cache import ModuleCache
    from rocke.runtime.hip_module import Runtime

    # The binaries are shape-generic, so their modules outlive a case.
    modules = ModuleCache(args.module_cache_bytes)
    # --skip-measured: cases a previous run of this sweep already recorded,
    # timed the way this run times them. Read before opening --results below:
    # when the two flags name the same file, the writer must not truncate it
    # out from under this read.
    done = measured_keys(args.skip_measured, "direct", args.timing)
    # One row per case, for the comparison driver and the shard runner to
    # merge. Does nothing without --results.
    results_out = ResultsWriter(
        args.results,
        "direct",
        args.timing,
        append=same_results_file(args.results, args.skip_measured),
        runners_up=args.runners_up,
        settings={"fill": conv_fill.describe()},
    )
    # The run's measurement settings, echoed where the log starts and on
    # every --results row.
    print(f"settings: {results_out.settings}", flush=True)
    n_skipped = 0

    from kernels.conv.direct_aot_jobs import DIRECT_DTYPES

    variants = _cache_variants(args)
    # --kernels-file: only the cached kernels named there (labels as the
    # results print them, with or without the direction prefix)
    kernel_map = conv_fill.load_kernels_file(getattr(args, "kernels_file", None))
    plan_options = PlanOptions(
        dgrad_via_fwd=not getattr(args, "no_dgrad_via_fwd", False),
        tiled_transpose=not getattr(args, "no_tiled_transpose", False),
        rr_wfmt_dg=not getattr(args, "no_rr_wfmt_dg", False),
        fold_1d=not getattr(args, "no_fold_1d", False),
        wgrad_exchange_hw=not getattr(args, "no_wgrad_exchange_hw", False),
        wgrad_fold_n=not getattr(args, "no_wgrad_fold_n", False),
        wgrad_fold16=getattr(args, "wgrad_honest", False),
    )
    overall_rc = 0
    for case_idx, (p, dtype, case_direction) in enumerate(cases, 1):
        if dtype not in DIRECT_DTYPES:
            print(
                f"Case {case_idx} {p.short()}: direct conv builds "
                f"{'/'.join(DIRECT_DTYPES)} (got {dtype})"
            )
            continue
        for direction in directions or (case_direction,):
            if case_key(p, dtype, direction) in done:
                # Counted, not printed: resuming a few thousand cases would
                # otherwise open with a few thousand lines of nothing.
                n_skipped += 1
                continue
            # A problem whose tensors pass the kernels' 2 GiB (i32 offset)
            # limit runs as balanced batch chunks, each launch on its slice.
            chunks = _batch_chunks(p, direction)
            plans, rejected, per_chunk = _chunk_plans(
                lambda q: _filter_variants(
                    *direct_plans(cache, q, direction, arch, options=plan_options),
                    variants,
                ),
                p,
                chunks,
                one_launch=getattr(args, "one_launch", False),
            )
            if direction == "wgrad":
                plans, rejected = _wgrad_chunk_plans(plans, rejected, per_chunk, chunks)
            if direction == "wgrad" and not _wgrad_honest(args, direction, dtype):
                # WIP: plans that write the 16-bit dW run in the honest mode only
                plans = [
                    pl
                    for pl in plans
                    if not any(
                        st.buffers[2] == "dw16"
                        for cp in per_chunk[pl.label]
                        for st in cp.steps
                    )
                ]
            if kernel_map is not None:
                keep = conv_fill.kernels_for(kernel_map, case_key(p, dtype, direction))
                plans = [pl for pl in plans if pl.identity.label() in keep]
            if not plans:
                why = _no_plan_reason(rejected, dtype, variants)
                print(
                    f"Case {case_idx} {p.short()} {direction}: no runnable kernel "
                    f"(KH={p.KH} PAD={p.PAD} stride={p.stride} cpg={p.cpg} kpg={p.kpg}: {why})",
                    flush=True,
                )
                continue
            print(
                f"\nCase {case_idx}: {p.short()} {direction} -- {len(plans)} cached kernels"
                + (f", {len(rejected)} rejected for this shape" if rejected else ""),
                flush=True,
            )

            rng = np.random.default_rng(42)
            x_shape = (p.N, p.H, p.W, p.total_c)
            y_shape = (p.N, p.Ho, p.Wo, p.total_k)
            w_shape = (p.total_k, p.KH, p.KW, p.cpg)
            geometry = ConvGeometry.from_direct_problem(p)
            # inputs: buffer name -> stored host array; out_like is shaped and
            # stored like what the plan writes.
            if direction == "wgrad":
                # dW is fp32: the kernel accumulates it through fp32 atomics.
                X_host = _uniform(rng, x_shape, dtype)
                dY_host = _uniform(rng, y_shape, dtype)
                inputs = {"dy": dY_host, "x": X_host}
                out_name = "dw"
                out_dtype = conv_direct_output_dtype(dtype, direction)
                out_like = _host_like(w_shape, out_dtype)
            else:
                out_dtype = dtype
                if direction == "fwd":
                    in_name, out_name = "x", "y"
                    In_host, W_host = (
                        storage.encode(operand, direct_storage_dtype(dtype))
                        for operand in conv_fill.fwd_operands(
                            x_shape, w_shape, dtype, rng
                        )
                    )
                    out_like = _host_like(y_shape, dtype)
                else:
                    in_name, out_name = "dy", "dx"
                    W_host = _uniform(rng, w_shape, dtype)
                    In_host = _uniform(rng, y_shape, dtype)
                    out_like = _host_like(x_shape, dtype)
                inputs = {in_name: In_host, "w": W_host}

            ref_out = None
            if args.verify:
                if direction == "wgrad":
                    ref_out = conv_wgrad_reference(
                        _values(X_host, dtype), _values(dY_host, dtype), geometry
                    )
                elif direction == "fwd":
                    ref_out = conv_fwd_reference(
                        _values(In_host, dtype), _values(W_host, dtype), geometry
                    )
                else:
                    ref_out = conv_dgrad_reference(
                        _values(In_host, dtype), _values(W_host, dtype), geometry
                    )

            rt = Runtime()
            ptrs = {name: rt.alloc(host.nbytes) for name, host in inputs.items()}
            ptrs[out_name] = rt.alloc(out_like.nbytes)
            sizes = {name: host.nbytes for name, host in inputs.items()}
            sizes[out_name] = out_like.nbytes
            for name, host in inputs.items():
                rt.memcpy_h2d(ptrs[name], as_u8_buffer(host), host.nbytes)
            if direction == "wgrad":
                # Zeroed once, as the JIT sweep does: the timed launches keep
                # accumulating into it, which costs the same as a zeroed target.
                rt.memset(ptrs[out_name], 0, out_like.nbytes)
            honest = None
            if _wgrad_honest(args, direction, dtype):
                ptrs["dw16"] = rt.alloc(2 * out_like.size)
                sizes["dw16"] = 2 * out_like.size
                honest = dict(
                    p=p,
                    dtype=dtype,
                    arch=arch,
                    skip=tuple(getattr(args, "wgrad_honest_skip", ())),
                )
            # Scratch buffers are sized for the largest plan and shared.
            for plan in plans:
                for chunk_plan in per_chunk[plan.label]:
                    for name, nbytes in chunk_plan.workspaces.items():
                        sizes[name] = max(sizes.get(name, 0), nbytes)
            for name in set(sizes) - set(ptrs):
                ptrs[name] = rt.alloc(sizes[name])
            # Two-stage wgrad scratch: zeroed like dW (once for timing, again
            # before each verified run).
            for name in {n for plan in plans for n in plan.zeroed}:
                rt.memset(ptrs[name], 0, sizes[name])

            flop = float(p.flops)
            bytes_xfer = float(
                sum(host.nbytes for host in inputs.values()) + out_like.nbytes
            )
            _stop = EarlyStop.for_case(args, p, dtype, direction)
            results, case_rc = _measure_plans(
                args=args,
                plans=plans,
                modules=modules,
                rt=rt,
                ptrs=ptrs,
                sizes=sizes,
                inputs=inputs,
                out_name=out_name,
                out_like=out_like,
                out_dtype=out_dtype,
                ref_out=ref_out,
                flop=flop,
                bytes_xfer=bytes_xfer,
                stop=_stop,
                chunks=chunks,
                per_chunk=per_chunk,
                ref_floor=conv_fill.ref_floor(direction),
                tol=direct_verify_tol(dtype, arch),
                honest=honest,
            )
            overall_rc = overall_rc or case_rc
            # Safe only here: _measure_plans has drained the device by the
            # time it returns, so no launch of this case can still be using a
            # module end_case unloads.
            modules.end_case()

            for ptr in ptrs.values():
                rt.free(ptr)
            if not results:
                print("  no cached kernel launched successfully", flush=True)
                if _stop.summary():
                    print(f"  {_stop.summary()}", flush=True)
                overall_rc = overall_rc or 1
                continue
            results = _rank_verified(results, lambda r: r[0], lambda r: r[3])
            if not results:
                print("  no cached kernel passed verify", flush=True)
                overall_rc = overall_rc or 1
                continue
            print(
                f"  {'rank':>4}  {'TFLOPS':>7}  {'ms':>8}  {'GBps':>7}  {'verify':>6}  kernel"
            )
            for rank, (tflops, gbps, ms, passed, label) in enumerate(
                results[: args.top], 1
            ):
                verdict = "-" if passed is None else ("PASS" if passed else "FAIL")
                print(
                    f"  {rank:>4}  {tflops:>7.1f}  {ms:>8.3f}  {gbps:>7.1f}  {verdict:>6}  {label}"
                )
            # The line benchmark_conv_compare.py reads, as the JIT sweep prints.
            tflops, gbps, ms, passed, label = results[0]
            print(f"\nBest: {tflops:.1f} TFLOPS — {label}  {ms:.3f} ms", flush=True)
            results_out.row(
                key=case_key(p, dtype, direction),
                case=case_idx,
                shape=p.short(),
                dtype=dtype,
                direction=direction,
                tflops=tflops,
                ms=ms,
                gbps=gbps,
                kernel=label,
                candidates=len(plans),
                passed=passed,
                # The tail of the ranking just printed, names only.
                runners_up=[r[-1] for r in results[1 : 1 + results_out.runners_up]],
            )
    results_out.close()
    if n_skipped:
        print(
            f"\n{n_skipped} case(s) skipped: already in {args.skip_measured}",
            flush=True,
        )
    if len(cases) > 1:
        print(f"\n{modules.summary()}", flush=True)
        if results_out.n_rows:
            print(f"{results_out.n_rows} row(s) written to {args.results}", flush=True)
    return overall_rc


# ---------------------------------------------------------------------------
# MIOpen -F flag → direction string
# ---------------------------------------------------------------------------


def _miopen_forw_to_direction(forw: int) -> "str | None":
    """Map MIOpen -F value to a direction string, or None if unsupported."""
    return _FORW_TO_DIR.get(forw & 7)


def _run_directions(forw: int, req_dirs) -> "tuple[str, ...]":
    """The directions a parsed MIOpen case runs: every explicitly requested
    ``--directions`` entry (``_run_from_cache`` launches each whatever ``-F``
    says), else the ``-F`` mapping, else none."""
    if req_dirs:
        return tuple(req_dirs)
    d = _miopen_forw_to_direction(forw)
    return () if d is None else (d,)


def _case_direction(forw: int, req_dirs) -> "str | None":
    """The direction a parsed MIOpen case is listed under: the first of
    ``_run_directions``, or None when ``-F`` maps to none."""
    dirs = _run_directions(forw, req_dirs)
    return dirs[0] if dirs else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Tile sweep benchmark for the parametric direct grouped convolution kernel. "
            "The kernel variant is selected automatically from C/groups (cpg)."
        )
    )
    parser.add_argument(
        "--arch",
        default="gfx950",
        help="gfx target (gfx942, gfx950, ...) (default: gfx950)",
    )
    parser.add_argument(
        "--direction",
        default=None,
        choices=["fwd", "dgrad", "wgrad"],
        help="convolution direction to benchmark: fwd (default), dgrad, wgrad. "
        "With --compile-all: build only this direction (default: all three).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="print top-N results ranked by TFLOPS (default: 10)",
    )
    parser.add_argument(
        "--warmup", type=int, default=3, help="warmup iterations (default: 3)"
    )
    add_early_stop_arg(parser)
    batched_timing.add_timing_arg(parser)
    parser.add_argument(
        "--iters", type=int, default=10, help="timed iterations (default: 10)"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help=(
            "parallel compile workers (default: 1, serial). "
            "Set to 0 to use os.cpu_count() workers."
        ),
    )
    parser.add_argument(
        "--sample",
        type=float,
        default=None,
        metavar="FRAC",
        help="randomly sample FRAC of candidate combinations (e.g. 0.1 for 10%%).",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="RNG seed used by --sample (default: 0)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify each kernel against a float64 numpy reference before timing",
    )
    wip = parser.add_argument_group(
        "WIP plan options (cached-kernel runs; python only)"
    )
    for flag, what in (
        ("--no-dgrad-via-fwd", "do not serve a stride-1 dgrad with forward kernels"),
        ("--no-tiled-transpose", "dgrad via forward: per-element filter transpose"),
        ("--no-rr-wfmt-dg", "rr dgrad via forward: transpose the filter first"),
        ("--no-fold-1d", "do not run a 1xS forward as the Sx1 one"),
        ("--no-wgrad-exchange-hw", "do not run a one-row 1xN wgrad as Nx1"),
        ("--no-wgrad-fold-n", "do not run a 1xN wgrad as one image of N*H rows"),
    ):
        wip.add_argument(flag, action="store_true", help=what)
    wip.add_argument(
        "--wgrad-honest",
        action="store_true",
        help="time a 16-bit wgrad as the provider runs it (zero the fp32 target, "
        "cast into the 16-bit dW); plans that write the 16-bit dW run only here",
    )
    wip.add_argument(
        "--wgrad-honest-skip",
        type=lambda v: tuple(x for x in v.split(",") if x),
        default=(),
        metavar="zero,cast",
        help="probe: drop the zeroing and/or the cast from --wgrad-honest "
        "(timing only; verify fails without the cast)",
    )
    wip.add_argument(
        "--one-launch",
        action="store_true",
        help="also run rr as one launch past the 2^31-byte range (L64)",
    )
    wip.add_argument(
        "--verify-poison",
        type=lambda v: int(v, 0),
        default=0,
        metavar="BYTE",
        help="--verify fills the output with BYTE first (default 0)",
    )
    parser.add_argument(
        "--dump-fail",
        default=None,
        metavar="PATH",
        dest="dump_fail",
        help="on the first verify FAIL, dump tensors to PATH/ and stop the sweep.",
    )

    rank_grp = parser.add_argument_group(
        "Fast ranking (AOT --run-from-cache only)",
        "Time every cached kernel in batches between two device drains, then "
        "spend the full --warmup/--iters only on the best few. Replaces "
        "--early-stop for the run; --early-stop-record still gets the case's "
        "best time.",
    )
    rank_grp.add_argument(
        "--fast-rank",
        action="store_true",
        dest="fast_rank",
        help="probe every cached kernel with a batched 1+N launch round and "
        "measure only the finalists in full. --verify then checks the "
        "finalists rather than every kernel.",
    )
    rank_grp.add_argument(
        "--fast-rank-finalists",
        type=int,
        default=batched_timing.DEFAULT_FINALISTS,
        dest="fast_rank_finalists",
        metavar="N",
        help=f"kernels carried from the probe into the full-fidelity round "
        f"(default: {batched_timing.DEFAULT_FINALISTS}). This also caps the "
        f"ranked table and bounds what stays bound at once.",
    )
    rank_grp.add_argument(
        "--fast-rank-chunk",
        type=int,
        default=batched_timing.DEFAULT_CHUNK,
        dest="fast_rank_chunk",
        metavar="N",
        help=f"kernels timed between two device drains "
        f"(default: {batched_timing.DEFAULT_CHUNK})",
    )
    rank_grp.add_argument(
        "--fast-rank-warmup",
        type=int,
        default=batched_timing.DEFAULT_PROBE_WARMUP,
        dest="fast_rank_warmup",
        metavar="N",
        help=f"probe warmup launches per kernel, covering its cold code object "
        f"and scratch (default: {batched_timing.DEFAULT_PROBE_WARMUP})",
    )
    rank_grp.add_argument(
        "--fast-rank-iters",
        type=int,
        default=batched_timing.DEFAULT_PROBE_ITERS,
        dest="fast_rank_iters",
        metavar="N",
        help=f"probe timed launches per kernel "
        f"(default: {batched_timing.DEFAULT_PROBE_ITERS})",
    )
    rank_grp.add_argument(
        "--fast-rank-primer",
        type=int,
        default=batched_timing.DEFAULT_PRIMER,
        dest="fast_rank_primer",
        metavar="N",
        help=f"launches issued before the first measured chunk of a case, to "
        f"bring the device's clocks up so the kernels probed first are not "
        f"measured at idle clocks (default: {batched_timing.DEFAULT_PRIMER})",
    )

    add_results_arg(
        parser.add_argument_group(
            "Per-case results (AOT --run-from-cache only)",
            "A machine-readable row per case, which benchmark_conv_compare.py "
            "merges with the implicit-GEMM sweep's and run_conv_shards.py "
            "concatenates across cards.",
        ),
        merged=False,
    )
    add_skip_measured_arg(parser)

    add_module_cache_arg(
        parser.add_argument_group(
            "Loaded binaries (AOT --run-from-cache only)",
            "A cached binary is shape-generic, so its HIP module is loaded "
            "once per run instead of once per case.",
        )
    )

    miopen_grp = parser.add_argument_group(
        "MIOpen input",
        "Load the conv problem from a MIOpenDriver command instead of explicit shape flags. "
        "When set, DirectConvProblem is derived from the command; --dtype / shape flags are ignored. "
        "Only forward (fwd) 2-D NHWC convolutions are supported. "
        "cpg must equal kpg and be 1 (depthwise) or a positive multiple of 4 (grouped).",
    )
    miopen_grp.add_argument(
        "--miopen-cmd",
        default=None,
        metavar="CMD",
        help="MIOpenDriver command string, e.g. "
        '"./MIOpenDriver convfp16 -n 8 -c 64 -H 56 -W 56 -k 64 -y 3 -x 3 '
        '-p 1 -q 1 -u 1 -v 1 -l 1 -j 1 -g 64 -F 1 -in_layout=NHWC"',
    )
    miopen_grp.add_argument(
        "--miopen-file",
        default=None,
        metavar="FILE",
        help="Path to a file containing one MIOpenDriver command per line; "
        "the benchmark is run once per line (blank lines and # comments ignored).",
    )

    conv = parser.add_argument_group(
        "DirectConvProblem", "convolution shape parameters"
    )
    conv.add_argument("--N", type=int, default=8, help="batch size")
    conv.add_argument("--Hi", type=int, default=56, help="input height")
    conv.add_argument("--Wi", type=int, default=56, help="input width")
    conv.add_argument("--C", type=int, default=64, help="input channels")
    conv.add_argument("--K", type=int, default=64, help="output channels / filters")
    conv.add_argument("--Y", type=int, default=3, help="filter height")
    conv.add_argument("--X", type=int, default=3, help="filter width")
    conv.add_argument("--sH", type=int, default=1, help="vertical stride")
    conv.add_argument("--sW", type=int, default=1, help="horizontal stride")
    conv.add_argument("--pH", type=int, default=1, help="vertical padding")
    conv.add_argument("--pW", type=int, default=1, help="horizontal padding")
    conv.add_argument("--dH", type=int, default=1, help="vertical dilation")
    conv.add_argument("--dW", type=int, default=1, help="horizontal dilation")
    conv.add_argument(
        "--groups",
        "-g",
        type=int,
        default=1,
        help="number of conv groups; C and K must each be divisible by groups (default: 1)",
    )
    conv.add_argument(
        "--dtype",
        choices=("fp16", "bf16", "fp32", "tf32"),
        default=None,
        help="I/O data type when using shape flags (default: fp16; cases from "
        "--miopen-cmd/--miopen-file carry their own dtype). fp32 and tf32 both "
        "store fp32 tensors; tf32 feeds the MFMA kernels TF32 operands (native "
        "XF32 on gfx942, BF16x3 on gfx950), fp32 the exact fp32 atoms. "
        "--compile-all builds the cache for fp16 and bf16 unless --dtype names one.",
    )

    cache_grp = parser.add_argument_group(
        "Kernel cache",
        "Direct conv kernels take N, H, W and groups as kernel arguments and bake "
        "the filter size, stride, padding and per-group channel counts. A cache "
        "holds one binary per supported combination of those (see "
        "benchmarks/common/direct_kernel_sweep.py) and serves any shape that "
        "matches one.",
    )
    cache_grp.add_argument(
        "--compile-all",
        action="store_true",
        dest="compile_all",
        help="compile every supported direct kernel for --arch across --directions "
        "and save the HSACOs to --cache-dir. No problem is needed and no GPU is "
        "used. Parallelised with --jobs.",
    )
    cache_grp.add_argument(
        "--run-from-cache",
        default=None,
        metavar="DIR",
        dest="run_from_cache",
        help="load pre-compiled HSACOs from DIR, keep the ones that can run the "
        "requested shape, and benchmark those. Nothing is compiled.",
    )
    cache_grp.add_argument(
        "--cache-dir",
        default=None,
        metavar="DIR",
        dest="cache_dir",
        help="directory for the HSACO cache written by --compile-all "
        "(default: ./kernel_cache).",
    )
    cache_grp.add_argument(
        "--directions",
        default=None,
        dest="directions",
        help="comma-separated directions (fwd, dgrad, wgrad) to build or run. "
        "--compile-all defaults to --direction if given, else all three; "
        "--run-from-cache defaults to each case's own direction.",
    )
    cache_grp.add_argument(
        "--variants",
        default=None,
        dest="variants",
        help="--run-from-cache only: comma-separated cache variants to run "
        "(the keys of DIRECT_CAPABILITIES in "
        "benchmarks/common/direct_kernel_sweep.py), e.g. "
        "direct_grouped_dgrad_4c,direct_grouped_dgrad_fused to time only the "
        "single-kernel grouped dgrad forms. Default: every cached kernel that "
        "fits the case.",
    )
    cache_grp.add_argument(
        "--limit",
        type=int,
        default=None,
        dest="limit",
        help="--compile-all only: stop after building this many kernels (smoke tests).",
    )

    conv_fill.add_argument(parser)
    parser.add_argument(
        "--kernels-file",
        default=None,
        help="--run-from-cache only: run just the cached kernels whose labels the file "
        "lists (a label without its fwd-/dgrad-/wgrad- prefix names every direction)",
    )
    args = parser.parse_args()
    conv_fill.set_mode(args.fill, args.fill_normal)
    if args.skip_measured and not args.run_from_cache:
        print(
            "error: --skip-measured resumes an AOT sweep; pass " "--run-from-cache DIR",
            file=sys.stderr,
        )
        return 2
    if args.results and not args.run_from_cache:
        # The JIT sweep has no cached kernels to name, and its per-case best is
        # a kernel it just built -- a different artifact. Saying so beats
        # accepting the flag and writing an empty file.
        print(
            "error: --results records an AOT sweep; pass --run-from-cache DIR",
            file=sys.stderr,
        )
        return 2
    if args.fast_rank and not args.run_from_cache:
        # The JIT sweep builds and loads its kernels one at a time, so
        # batching their launches would save nothing; saying so beats
        # accepting the flag and ignoring it.
        print(
            "error: --fast-rank ranks the kernels of an AOT cache; "
            "pass --run-from-cache DIR",
            file=sys.stderr,
        )
        return 2
    # --dtype unset: one fp16 run for shape flags, every dtype for --compile-all.
    from kernels.conv.direct_aot_jobs import DIRECT_COMPILE_DTYPES

    args.compile_dtypes = (
        (args.dtype,) if args.dtype is not None else DIRECT_COMPILE_DTYPES
    )
    if args.dtype is None:
        args.dtype = "fp16"
    # --direction likewise: fwd for shape flags, every cached direction for
    # --compile-all unless one is named.
    from benchmarks.common.direct_kernel_sweep import DIRECT_DIRECTIONS

    args.compile_directions = (
        (args.direction,) if args.direction is not None else DIRECT_DIRECTIONS
    )
    if args.direction is None:
        args.direction = "fwd"

    arch = args.arch

    # Compiling the cache needs no problem, so it runs before any shape flag
    # is looked at.
    if args.compile_all:
        return _cache_dispatch(args, arch, [])

    from kernels.common.conv_direct_grouped import DirectConvProblem

    # --run-from-cache --directions launches those directions whatever -F says.
    try:
        req_dirs = _cache_directions(args) if args.run_from_cache else None
    except ValueError as e:
        print(f"error: --directions: {e}", file=sys.stderr)
        return 2

    # Build list of (problem, dtype) cases.
    cases: list  # List[Tuple[DirectConvProblem, str]]
    if args.miopen_file is not None:
        path = args.miopen_file
        lines = open(path).readlines()
        cases = []
        for lineno, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                prob, dt, forw = parse_miopen_cmd_direct(line, req_dirs)
                direction = _case_direction(forw, req_dirs)
                if direction is None:
                    print(
                        f"[skip] {path}:{lineno}: -F={forw} maps to no supported direction",
                        file=sys.stderr,
                    )
                else:
                    cases.append((prob, dt, direction))
            except ValueError as e:
                print(f"[warn] {path}:{lineno}: skipping — {e}", file=sys.stderr)
        if not cases:
            print(f"error: {path}: no valid cases found", file=sys.stderr)
            return 2
    elif args.miopen_cmd is not None:
        try:
            prob, dt, forw = parse_miopen_cmd_direct(args.miopen_cmd, req_dirs)
        except ValueError as e:
            print(f"error: --miopen-cmd: {e}", file=sys.stderr)
            return 2
        direction = _case_direction(forw, req_dirs)
        if direction is None:
            print(
                f"error: --miopen-cmd: -F={forw} maps to no supported direction "
                f"(use 1=fwd, 2=dgrad, 4=wgrad)",
                file=sys.stderr,
            )
            return 2
        cases = [(prob, dt, direction)]
    else:
        if args.C % args.groups != 0:
            print(
                f"error: C={args.C} is not divisible by groups={args.groups}",
                file=sys.stderr,
            )
            return 2
        if args.K % args.groups != 0:
            print(
                f"error: K={args.K} is not divisible by groups={args.groups}",
                file=sys.stderr,
            )
            return 2

        cpg = args.C // args.groups
        kpg = args.K // args.groups

        # The grouped/depthwise fwd kernels require cpg == kpg; the non-grouped
        # (groups == 1) fwd kernel takes any C/K, and dgrad need not hold it.
        if args.direction == "fwd" and args.groups != 1 and cpg != kpg:
            print(
                f"error: cpg={cpg} != kpg={kpg}; forward direct grouped conv requires C/groups == K/groups",
                file=sys.stderr,
            )
            return 2

        if args.direction != "dgrad" and cpg != 1 and (cpg % 4 != 0 or cpg < 4):
            print(
                f"error: cpg={cpg} (C/groups={args.C}/{args.groups}) must be 1 (depthwise) "
                f"or a positive multiple of 4 (grouped)",
                file=sys.stderr,
            )
            return 2

        if (args.dH != 1 or args.dW != 1) and (
            args.direction not in ("fwd", "dgrad") or args.groups != 1
        ):
            print(
                f"error: the direct conv benchmark runs a dilated convolution only "
                f"forward / dgrad and ungrouped (got dH={args.dH}, dW={args.dW})",
                file=sys.stderr,
            )
            return 2

        if args.sH != args.sW or args.pH != args.pW:
            print(
                f"error: direct conv takes one stride and one padding for both "
                f"axes (got sH={args.sH} sW={args.sW} pH={args.pH} pW={args.pW})",
                file=sys.stderr,
            )
            return 2

        problem = DirectConvProblem(
            N=args.N,
            H=args.Hi,
            W=args.Wi,
            groups=args.groups,
            cpg=cpg,
            kpg=kpg,
            KH=args.Y,
            KW=args.X,
            PAD=args.pH,
            stride=args.sH,
            dtype=args.dtype,
            dil_h=args.dH,
            dil_w=args.dW,
        )
        cases = [(problem, args.dtype, args.direction)]

    # A TF32 case (--dtype tf32 or a MIOpenDriver ``-M 0`` command) only means
    # something over verified kernels: a fast kernel that silently computes at
    # lower precision would otherwise rank.
    tf32_implies_verify(
        args, any(c[1] == "tf32" for c in cases), "tf32 cases imply --verify"
    )

    if args.run_from_cache:
        return _cache_dispatch(args, arch, cases)

    # A per-axis padding runs only from the cache, on PER_AXIS_PAD_VARIANTS
    # (kernels.conv.direct_variants): the sweeps below build kernels with one
    # padding for both axes.
    for prob, _, direction in cases:
        if prob.PAD_W != prob.PAD:
            print(
                f"[skip] {prob.short()} dir={direction}: per-axis padding "
                f"(PAD={prob.PAD}x{prob.PAD_W}) runs only with --run-from-cache",
                file=sys.stderr,
            )
    cases = [c for c in cases if c[0].PAD_W == c[0].PAD]
    if not cases:
        print("error: no case left to sweep", file=sys.stderr)
        return 2

    from rocke import compile_kernel
    from rocke.runtime import synchronize_and_release, time_launches
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    _common = dict(
        args=args,
        arch=arch,
        compile_kernel=compile_kernel,
        jobs=args.jobs,
        synchronize_and_release=synchronize_and_release,
        time_launches=time_launches,
        Runtime=Runtime,
        KernelLauncher=KernelLauncher,
        LaunchConfig=LaunchConfig,
    )

    all_rc = 0
    for case_idx, (problem, dtype, direction) in enumerate(cases):
        if len(cases) > 1:
            print(f"\n{'#'*72}", flush=True)
            print(
                f"# Case {case_idx + 1}/{len(cases)}: {problem.short()} dtype={dtype} dir={direction}",
                flush=True,
            )
            print(f"{'#'*72}", flush=True)

        cpg = problem.cpg
        if dtype == "tf32" and cpg == 1 and direction in ("fwd", "dgrad"):
            # Depthwise has no channel reduction for an MMA: these kernels run
            # exact fp32 (kernel names carry "f32", not "tf32"), so a tf32
            # result here is an fp32 result -- no TF32 rounding, no TF32 speedup.
            print(
                "[info] depthwise tf32 runs the scalar-FMA kernels in exact fp32",
                flush=True,
            )
        if direction == "dgrad":
            rc, _ = _run_dgrad_sweep(problem=problem, dtype=dtype, **_common)
        elif direction == "wgrad":
            rc, _ = _run_wgrad_sweep(problem=problem, dtype=dtype, **_common)
        elif cpg == 1:
            rc, _ = _run_depthwise_sweep(problem=problem, dtype=dtype, **_common)
        elif problem.groups == 1:
            rc, _ = _run_nongrouped_sweep(problem=problem, dtype=dtype, **_common)
        else:
            rc, _ = _run_sweep(problem=problem, dtype=dtype, **_common)
        all_rc = all_rc or rc

    return all_rc


if __name__ == "__main__":
    raise SystemExit(main())
