# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Shared helpers of the native-NCHW wgrad benchmark: the shape grid, the
NCHW <-> NHWC transposes and the KYXC -> KCYX ``dW`` repack of the transpose
pipeline, the production NHWC wgrad sweep (single-stage and two-stage legs) the
native kernel is compared against, and the quick-time / verify / re-time tuning
loop every arm goes through.

Used by :mod:`benchmarks.common.benchmark_wgrad_direct_nchw_vs_transpose`.
Timing is the median of per-launch staged samples
(:func:`rocke.runtime.stall_gate.time_launches_staged`).
"""

from __future__ import annotations

import ctypes
import itertools
from dataclasses import dataclass
from statistics import median
from typing import Callable, List, Optional, Tuple

_TRANSPOSE_TILE = 64


_TRANSPOSE_VEC = 8


_TOL = 5e-2  # fp16; test_conv_wgrad_correctness.py


def _u8(a):
    """The bytes of the C-contiguous numpy array ``a``, for the runtime's
    memcpy."""
    return (ctypes.c_uint8 * a.nbytes).from_address(a.ctypes.data)


@dataclass(frozen=True)
class Shape:
    N: int
    C: int
    K: int
    H: int
    W: int
    stride: int
    KS: int = 3
    PAD: int = 1

    @property
    def Ho(self) -> int:
        return (self.H + 2 * self.PAD - self.KS) // self.stride + 1

    @property
    def Wo(self) -> int:
        return (self.W + 2 * self.PAD - self.KS) // self.stride + 1

    def label(self) -> str:
        return (
            f"N{self.N}C{self.C}K{self.K}H{self.H}W{self.W}"
            f"_{self.KS}x{self.KS}s{self.stride}p{self.PAD}"
        )

    def nhwc_problem(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        return ConvProblem(
            N=self.N,
            Hi=self.H,
            Wi=self.W,
            C=self.C,
            K=self.K,
            Y=self.KS,
            X=self.KS,
            sH=self.stride,
            sW=self.stride,
            pH=self.PAD,
            pW=self.PAD,
        )

    def nchw_problem(self):
        from kernels.common.conv_direct_grouped import DirectConvProblem

        return DirectConvProblem(
            N=self.N,
            H=self.H,
            W=self.W,
            groups=1,
            cpg=self.C,
            kpg=self.K,
            KH=self.KS,
            KW=self.KS,
            PAD=self.PAD,
            stride=self.stride,
            dtype="fp16",
        )


def full_grid() -> List[Shape]:
    return [
        Shape(N=N, C=C, K=C, H=HW, W=HW, stride=s)
        for N in (1, 8)
        for C in (64, 256)
        for HW in (64, 128)
        for s in (1, 2)
    ]


def nhwc_combos(shape: Shape, arch: str, args) -> Tuple[list, list]:
    """(single-stage combos, two-stage combos) of the production wgrad sweep."""
    from rocke.core.arch import ArchTarget
    from benchmarks.common.benchmark_implicit_gemm_conv import (
        _ASYNC_PIPELINE,
        _EPILOGUES,
        _PIPELINES,
        _SPLIT_K_BUILD,
        _TILE_K,
        _TILE_MN,
        _WARP_MN,
        _WARP_TILE_MN,
        WgradCombo,
        sample_combos as _sample_combos,
        _wgrad_exact_tile_combos,
    )

    target = ArchTarget.from_gfx(arch)
    legs = [(pp, False) for pp in _PIPELINES] + [(_ASYNC_PIPELINE, True)]
    sks = (1, _SPLIT_K_BUILD)
    grid = [
        WgradCombo(*g, pipe, epi, asy, sk)
        for g in itertools.product(
            _TILE_MN, _TILE_MN, _TILE_K, _WARP_MN, _WARP_MN, _WARP_TILE_MN
        )
        if g[3] * g[5] <= g[0] and g[4] * g[5] <= g[1]
        # A tile larger than the GEMM extent only adds a partial tile; the
        # validator would keep some of them, they never win, and they cost
        # timing budget.
        and g[0] <= max(64, shape.K) and g[1] <= max(64, 9 * shape.C)
        for epi in _EPILOGUES
        for pipe, asy in legs
        for sk in sks
    ]
    sampled = _sample_combos(grid, args.sample, args.seed) if args.sample < 1 else grid
    curated = [
        WgradCombo(tm, tn, tk, wm, wn, at, pipe, epi, False, sk)
        for tm, tn in ((64, 64), (64, 128), (128, 64), (128, 128))
        for tk in (32, 64)
        for wm, wn in ((2, 2), (1, 2), (2, 1))
        for at in (16, 32)
        for pipe in ("mem", "compv3")
        for epi in ("default", "cshuffle")
        for sk in sks
        if wm * at <= tm and wn * at <= tn
    ]
    exact = _wgrad_exact_tile_combos(
        wg_M=shape.K,
        wg_N=9 * shape.C,
        wave_size=target.wave_size,
        degrees_fn=lambda _p, _a: sks,
        legs=legs,
        cap=args.exact_tiles,
    )
    single = list(dict.fromkeys(sampled + curated + exact))
    two = list(
        dict.fromkeys(
            c._replace(ws_replicas=r)
            for c in single
            if c.split_k > 1 and not c.async_dma
            for r in ((4, 8, 16) if c in curated else (8,))
        )
    )
    return single, two


@dataclass(frozen=True)
class _Art:
    kernel_name: str
    hsaco: bytes


def _time_us(fn: Callable[[], None], warmup: int, iters: int) -> float:
    from rocke.runtime.stall_gate import time_launches_staged

    samples = time_launches_staged(fn, warmup=warmup, iters=iters)
    return median(samples) * 1e3 if samples else float("nan")


def _launcher(art, sig):
    from rocke.runtime.launcher import KernelLauncher

    return KernelLauncher(hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig)


def _try_launcher(art, sig):
    """:func:`_launcher`, or ``None`` (logged) when the code object does not load."""
    try:
        return _launcher(art, sig)
    except Exception as e:  # a candidate whose binary does not load is rejected
        print(f"  [load] {art.kernel_name}: {e}", flush=True)
        return None


def _fenced(cfg):
    from rocke.runtime.launcher import LaunchConfig

    return LaunchConfig(grid=cfg.grid, block=cfg.block, fence=True)


def _transpose(rt, arch, h, w, batch, src, dst):
    """Compile + bind a batched 2D transpose ``[batch, h, w] -> [batch, w, h]``."""
    from rocke import compile_kernel
    from rocke.instances.common.batched_transpose import (
        BatchedTranspose2DSpec,
        batched_transpose2d_grid,
        batched_transpose2d_signature,
        build_batched_transpose2d,
        is_valid_spec,
    )
    from rocke.runtime.launcher import LaunchConfig

    spec = BatchedTranspose2DSpec(
        tile_m=_TRANSPOSE_TILE, tile_n=_TRANSPOSE_TILE, vec=_TRANSPOSE_VEC, dtype="f16"
    )
    ok, why = is_valid_spec(spec, arch=arch)
    if not ok or h % _TRANSPOSE_TILE or w % _TRANSPOSE_TILE:
        raise ValueError(f"transpose [{h},{w}] not supported: {why}")
    art = compile_kernel(build_batched_transpose2d(spec, arch=arch), arch=arch)
    la = _launcher(art, batched_transpose2d_signature(spec))
    vals = {
        "X": int(src),
        "Y": int(dst),
        "H": h,
        "W": w,
        "batch_stride_x": h * w,
        "batch_stride_y": h * w,
    }
    cfg = LaunchConfig(
        grid=batched_transpose2d_grid(h, w, batch, spec), block=(spec.block_size, 1, 1)
    )
    return la, vals, cfg


def _repack(arch, K, taps, C, src, dst):
    """Compile + bind the dW repack KYXC -> KCYX (``[K, taps, C] -> [K, C, taps]``)."""
    from rocke import compile_kernel
    from rocke.instances.common.permute_nd import (
        PermuteSpec,
        build_permute,
        permute_grid,
        permute_signature,
    )
    from rocke.runtime.launcher import LaunchConfig

    spec = PermuteSpec(x_shape=(K, taps, C), perm=(0, 2, 1), dtype="f16")
    art = compile_kernel(build_permute(spec, arch=arch), arch=arch)
    la = _launcher(art, permute_signature(spec))
    vals = {"X": int(src), "Y": int(dst)}
    cfg = LaunchConfig(grid=permute_grid(spec), block=(spec.block_size, 1, 1))
    return la, vals, cfg


def _rel_err(out, ref) -> float:
    """``max|out - ref| / max(max|ref|, 1)``; ``inf`` on a non-finite output."""
    import numpy as np

    out = np.asarray(out, dtype=np.float64)
    if not np.isfinite(out).all():
        return float("inf")
    return float(np.abs(out - ref).max() / max(float(np.abs(ref).max()), 1.0))


@dataclass
class Cand:
    desc: str
    fn: Callable[[], None]
    out_dev: int  # where dW lands
    layout: str  # "kcyx" or "kyxc"
    quick_us: float = float("nan")
    rel: float = float("inf")
    us: float = float("nan")
    hsaco: bytes = b""


def _tune(cands: List[Cand], rt, shape, ref_kcyx, args, label: str) -> Optional[Cand]:
    """Quick-time every candidate, verify + re-time the fastest finalists."""
    import numpy as np

    from rocke.runtime import synchronize_and_release

    ref_kyxc = np.ascontiguousarray(ref_kcyx.transpose(0, 2, 3, 1))
    nbytes = shape.K * shape.C * shape.KS * shape.KS * 2
    for c in cands:
        try:
            c.quick_us = _time_us(c.fn, args.quick_warmup, args.quick_iters)
        except Exception as e:  # a launch failure is a rejected candidate
            print(f"  [{label}] {c.desc}: launch failed ({e})", flush=True)
            c.quick_us = float("nan")
    synchronize_and_release(0)
    ranked = sorted(
        (c for c in cands if c.quick_us == c.quick_us), key=lambda c: c.quick_us
    )
    best = None
    n_fail = 0
    for c in ranked[: args.finalists]:
        rt.memset(c.out_dev, 0xFF, nbytes)  # NaN pattern: unwritten output fails
        c.fn()
        synchronize_and_release(0)
        out = np.empty(
            (
                (shape.K, shape.C, shape.KS, shape.KS)
                if c.layout == "kcyx"
                else (shape.K, shape.KS, shape.KS, shape.C)
            ),
            dtype=np.float16,
        )
        rt.memcpy_d2h(_u8(out), c.out_dev, nbytes)
        c.rel = _rel_err(out, ref_kcyx if c.layout == "kcyx" else ref_kyxc)
        if c.rel >= _TOL:
            n_fail += 1
            print(f"  [{label}] FAIL verify {c.desc}: rel_err={c.rel:.3e}", flush=True)
            continue
        c.us = _time_us(c.fn, args.warmup, args.iters)
        if best is None or c.us < best.us:
            best = c
    print(
        f"  [{label}] {len(cands)} candidates timed, {min(len(ranked), args.finalists)} "
        f"finalists verified ({n_fail} failed); best: "
        + (f"{best.desc} rel_err={best.rel:.2e}" if best else "none"),
        flush=True,
    )
    return best


def nhwc_cands(
    single,
    two,
    rt,
    stream,
    shape,
    arch,
    dYt_dev,
    Xt_dev,
    dWk_dev,
    dY_nbytes,
    X_nbytes,
    dw_nb,
):
    """Production NHWC wgrad candidates (single-stage + two-stage legs).

    Returns ``(candidates, workspace buffer or None)``; the caller frees the
    workspace.
    """
    from rocke.runtime.launcher import LaunchConfig
    from benchmarks.common.benchmark_implicit_gemm_conv import (
        _grid_for_wgrad_spec,
        _split_k_degrees,
        _stage2_launch,
    )
    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_implicit_gemm_wgrad_two_stage import (
        _wgrad_stage1_signature,
        wgrad_stage1_launch_values,
        wgrad_two_stage_workspace_nbytes,
    )
    from kernels.common.conv_wgrad_workspace_reduce import (
        WgradReduceSpec,
        wgrad_reduce_signature,
    )

    p_nhwc = shape.nhwc_problem()
    ws_dev = None

    # ---- NHWC candidates (production sweep), on transposed data -------
    nh: List[Cand] = []
    sig = conv_args_signature("fp16", direction="wgrad", is_3d=False)
    for combo, spec, rsk, art in single:
        la = _try_launcher(art, sig)
        if la is None:
            continue
        degs = (
            _split_k_degrees(
                p_nhwc,
                arch=arch,
                dtype="fp16",
                tile_m=spec.tile_m,
                tile_n=spec.tile_n,
                tile_k=spec.tile_k,
                block_size=spec.block_size,
                group_merge=spec.group_merge,
                two_stage=False,
            )
            if rsk > 1
            else (1,)
        )
        for sk in degs:
            vals = ConvArgs.from_problem(
                p_nhwc,
                direction="wgrad",
                tile_m=spec.tile_m,
                tile_n=spec.tile_n,
                tile_k=spec.tile_k,
            ).to_launch_values(
                int(dYt_dev),
                int(Xt_dev),
                int(dWk_dev),
                dY_nbytes,
                X_nbytes,
                dw_nb,
                split_k=sk,
            )
            cfg = LaunchConfig(
                grid=_grid_for_wgrad_spec(spec, sk), block=(spec.block_size, 1, 1)
            )
            run = la.bind(vals, config=cfg)
            if sk > 1:

                def fn(_run=run):
                    rt.memset_async(dWk_dev, 0, dw_nb, stream)
                    _run()

            else:
                fn = run
            nh.append(
                Cand(f"{art.kernel_name} spk{sk}", fn, dWk_dev, "kyxc", hsaco=art.hsaco)
            )
    ws_need = max([wgrad_two_stage_workspace_nbytes(s) for _, s, _, _, _ in two] or [0])
    if ws_need:
        ws_dev = rt.alloc(ws_need)
    for combo, spec, rsk, s1, s2 in two:
        l1 = _try_launcher(s1, _wgrad_stage1_signature(spec))
        s2_spec = WgradReduceSpec(
            problem=spec.problem,
            dtype_d=spec.data.dtype_d,
            groups=spec.problem.groups,
            ws_replicas=spec.ws_replicas,
        )
        l2 = _try_launcher(s2, wgrad_reduce_signature(s2_spec))
        if l1 is None or l2 is None:
            continue
        ws_nb = wgrad_two_stage_workspace_nbytes(spec)
        degs = _split_k_degrees(
            p_nhwc,
            arch=arch,
            dtype="fp16",
            tile_m=spec.tile_m,
            tile_n=spec.tile_n,
            tile_k=spec.tile_k,
            block_size=spec.block_size,
            group_merge=spec.group_merge,
            two_stage=True,
            ws_replicas=spec.ws_replicas,
        )
        for sk in degs:
            v1 = wgrad_stage1_launch_values(
                spec,
                dY_ptr=int(dYt_dev),
                X_ptr=int(Xt_dev),
                dW_ptr=int(dWk_dev),
                dY_bytes=dY_nbytes,
                X_bytes=X_nbytes,
                dW_bytes=dw_nb,
                ws_ptr=int(ws_dev),
                ws_bytes=ws_nb,
                split_k=sk,
            )
            v2, c2 = _stage2_launch(
                s2_spec, ws_ptr=ws_dev, ws_bytes=ws_nb, dw_ptr=dWk_dev, dw_bytes=dw_nb
            )
            c1 = LaunchConfig(
                grid=_grid_for_wgrad_spec(spec, sk), block=(spec.block_size, 1, 1)
            )
            r1 = l1.bind(v1, config=c1)
            r2 = l2.bind(v2, config=c2)

            def fn(_r1=r1, _r2=r2, _nb=ws_nb):
                rt.memset_async(ws_dev, 0, _nb, stream)
                _r1()
                _r2()

            nh.append(
                Cand(f"{s1.kernel_name} spk{sk}", fn, dWk_dev, "kyxc", hsaco=s1.hsaco)
            )
    return nh, ws_dev
