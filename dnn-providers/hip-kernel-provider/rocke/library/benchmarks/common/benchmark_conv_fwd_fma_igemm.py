# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Benchmark the scalar-FMA implicit-GEMM forward conv (``conv_fwd_fma_igemm``).

One launch per kernel. The dispatcher (``dispatch.conv_fwd_fma_igemm``) decides
what runs: ``--variants default`` times the kernel production dispatch selects,
``--variants sweep`` one kernel per registered output-channel tile. The request
carries the compute units of device 0, which the launches run on. ``--tail``
adds the fused tail: a bias, a bias and an activation, or a bias, a residual
and an activation. The activation is a plain ReLU and the residual is added
before it.

Usage::

    python benchmark_conv_fwd_fma_igemm.py --dtype fp16 --tail bias_act --verify
    python benchmark_conv_fwd_fma_igemm.py --variants sweep \\
        --case "N=1 C=64 K=96 size=56x56 f=3x3 pad=1x1"

A case names ``N``, ``C``, ``K``, ``size`` and ``f``, and optionally ``stride``,
``pad``, ``dil`` and ``groups``. ``size`` gives the rank: ``1024``, ``56x56`` or
``8x28x28``. Without ``--case`` the built-in cases run.

Timing follows the measurement rules: ``--warmup 3 --iters 10``, ``--cooldown``
seconds before each repeat. Prints ``CONV_FWD_FMA_IGEMM_RESULT``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

os.environ.setdefault("ROCKE_CPP_QUIET_FALLBACK", "1")

from dispatch.conv_fwd_fma_igemm import (  # noqa: E402
    ConvFwdFmaIgemmRequest,
    conv_fwd_fma_igemm_kernargs,
    dispatch_conv_fwd_fma_igemm,
    dispatch_conv_fwd_fma_igemm_all,
)
from kernels.common.conv_fwd_fma_igemm import ACT_RELU  # noqa: E402

_CASES = (
    "N=1 C=64 K=64 size=56x56 f=3x3 pad=1x1",
    "N=1 C=256 K=512 size=28x28 f=1x1",
    "N=1 C=128 K=256 size=28x28 f=3x3 pad=1x1 stride=2x2",
    "N=1 C=128 K=128 size=28x28 f=3x3 pad=1x1 groups=4",
    "N=1 C=64 K=128 size=1024 f=5 pad=2",
    "N=1 C=32 K=64 size=8x28x28 f=3x3x3 pad=1x1x1",
)

_COUNTS = ("N", "C", "K", "groups")
# The per-axis fields of a case, each with the value of an axis the case does
# not give: an optional field left out, or the leading axes of a 1-D or 2-D case.
_AXIS_FILL = {"size": 1, "f": 1, "stride": 1, "pad": 0, "dil": 1}

_TAILS = {
    "none": dict(),
    "bias": dict(has_bias=True),
    "bias_act": dict(has_bias=True, has_act=True),
    "residual": dict(has_bias=True, has_act=True, has_residual=True),
}

# Peak relative error a verified launch is held to.
_TOLERANCE = {"fp32": 2e-5, "fp16": 2e-3, "bf16": 2e-2}

_FP32_MAX = float(np.finfo(np.float32).max)


def parse_case(text: str) -> dict:
    """A ``--case`` string as a dict: the counts as ints, and every per-axis
    field as a (depth, height, width) tuple whatever the rank of the case."""
    fields = {}
    for token in text.split():
        key, _, value = token.partition("=")
        if key in _COUNTS:
            fields[key] = int(value)
        elif key in _AXIS_FILL:
            fields[key] = tuple(int(extent) for extent in value.split("x"))
        else:
            raise ValueError(f"unknown field {key!r}")
    missing = [key for key in ("N", "C", "K", "size", "f") if key not in fields]
    if missing:
        raise ValueError(f"missing {missing}")
    rank = len(fields["size"])
    if not 1 <= rank <= 3:
        raise ValueError(f"size has {rank} axes, expected 1 to 3")
    case = {key: fields.get(key, 1) for key in _COUNTS}
    for key, fill in _AXIS_FILL.items():
        axes = fields.get(key, (fill,) * rank)
        if len(axes) != rank:
            raise ValueError(f"{key} has {len(axes)} axes, size has {rank}")
        case[key] = (fill,) * (3 - rank) + axes
    return case


def request_for(case: dict, args, arch: str, num_cus: int) -> ConvFwdFmaIgemmRequest:
    di, hi, wi = case["size"]
    z, y, x = case["f"]
    stride_d, stride_h, stride_w = case["stride"]
    pad_d, pad_h, pad_w = case["pad"]
    dilation_d, dilation_h, dilation_w = case["dil"]
    return ConvFwdFmaIgemmRequest(
        N=case["N"],
        C=case["C"],
        K=case["K"],
        Hi=hi,
        Wi=wi,
        Y=y,
        X=x,
        arch=arch,
        G=case["groups"],
        stride_h=stride_h,
        stride_w=stride_w,
        pad_h=pad_h,
        pad_w=pad_w,
        dilation_h=dilation_h,
        dilation_w=dilation_w,
        dtype=args.dtype,
        layout=args.layout,
        Di=di,
        Z=z,
        stride_d=stride_d,
        pad_d=pad_d,
        dilation_d=dilation_d,
        num_cus=num_cus,
        **_TAILS[args.tail],
    )


def plan(req: ConvFwdFmaIgemmRequest, variants: str) -> list:
    """The dispatch results to time: the one production dispatch selects, or
    with ``sweep`` one per distinct kernel among the registered candidates."""
    selected = dispatch_conv_fwd_fma_igemm(req)  # ValueError: why it cannot run
    if variants == "default":
        return [selected]
    by_spec = {}
    for result in dispatch_conv_fwd_fma_igemm_all(req):
        by_spec.setdefault(result.spec, result)
    return list(by_spec.values())


def reference(host: dict, case: dict, req: ConvFwdFmaIgemmRequest) -> np.ndarray:
    """What a launch on the stored ``host`` operands computes: [N, Do, Ho, Wo, K]."""
    from rocke.numeric import storage
    from rocke.numeric.conv import conv_fwd

    def values(name):
        return storage.decode(host[name], req.dtype)

    ref = conv_fwd(
        values("A"),
        values("B"),
        stride=case["stride"],
        padding=case["pad"],
        dilation=case["dil"],
        groups=req.G,
    )
    if req.has_bias:
        ref = ref + values("bias")
    if req.has_residual:
        ref = ref + values("residual")
    if req.has_act:
        ref = np.maximum(ref, 0.0)
    return ref


def run_case(text: str, args, arch: str, num_cus: int) -> list:
    from rocke import compile_kernel
    from rocke.numeric import storage
    from rocke.numeric.compare import peak_relative_error
    from rocke.runtime import time_launches
    from rocke.runtime.device_array import DeviceArray
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    case = parse_case(text)
    req = request_for(case, args, arch, num_cus)
    results = plan(req, args.variants)
    scalars = conv_fwd_fma_igemm_kernargs(req)
    dtype = req.dtype
    out_shape = (req.N, scalars["p_Do"], scalars["p_Ho"], scalars["p_Wo"], req.K)
    rng = np.random.default_rng(args.seed)

    def stored(shape):
        return storage.encode(rng.uniform(-1.0, 1.0, shape), dtype)

    # The reference layout: A [N, D, H, W, C], B [K, Z, Y, X, C / groups].
    host = dict(
        A=stored((req.N, *case["size"], req.C)),
        B=stored((req.K, *case["f"], req.C // req.G)),
    )
    if req.has_bias:
        host["bias"] = stored((req.K,))
    if req.has_residual:
        host["residual"] = stored(out_shape)
    ref = reference(host, case, req) if args.verify else None
    # Every element a NaN (all bits set): one the kernel does not write fails
    # the check.
    out_dtype = storage.host_dtype(dtype)
    host["D"] = np.full(out_shape, -1, dtype=f"i{out_dtype.itemsize}").view(out_dtype)

    channels_first = req.layout == "NCHW"
    if channels_first:
        # [N or K, *spatial, C] -> [N or K, C, *spatial]; the bias stays [K].
        host = {
            name: np.moveaxis(array, -1, 1) if array.ndim > 1 else array
            for name, array in host.items()
        }
    buffers = {name: DeviceArray(array, dtype) for name, array in host.items()}
    values = {name: buffer.data_ptr() for name, buffer in buffers.items()}
    values.update(scalars)
    if req.has_act:
        values.update(
            p_act=ACT_RELU, p_act_p0=0.0, p_act_p1=_FP32_MAX, p_act_p2=0.0, p_has_bias=1
        )
    if req.has_residual:
        values["p_residual_after_act"] = 0

    shape = ",".join(text.split())
    out = []
    try:
        for result in results:
            art = compile_kernel(result.build(), arch=arch)
            launcher = KernelLauncher(
                hsaco=art.hsaco,
                kernel_name=art.kernel_name,
                signature=result.signature,
            )
            err = None
            if args.verify:
                buffers["D"].write(host["D"])
                launcher(
                    values,
                    config=LaunchConfig(
                        grid=result.grid, block=result.block, fence=True
                    ),
                )
                y = buffers["D"].read()
                if channels_first:
                    y = np.moveaxis(y, 1, -1)
                err = peak_relative_error(storage.decode(y, dtype), ref)
                if not err < _TOLERANCE[dtype]:
                    print(f"  {art.kernel_name} FAIL err={err:.3e}", flush=True)
                    out.append(None)
                    continue
            launch = launcher.bind(
                values, config=LaunchConfig(grid=result.grid, block=result.block)
            )
            for rep in range(args.repeats):
                if args.cooldown > 0:
                    time.sleep(args.cooldown)
                us = time_launches(launch, warmup=args.warmup, iters=args.iters) * 1e3
                line = "\t".join(
                    [
                        "CONV_FWD_FMA_IGEMM_RESULT",
                        f"shape={shape}",
                        f"kernel={art.kernel_name}",
                        f"id={result.kernel_id.cache_key}",
                        f"rep={rep}",
                        f"us={us:.2f}",
                        f"verify={'NA' if err is None else 'PASS'}",
                        f"err={err if err is not None else float('nan'):.3e}",
                    ]
                )
                print(line, flush=True)
                out.append(line)
    finally:
        from rocke.runtime import synchronize_and_release

        synchronize_and_release(0)
    return out


def device_num_cus() -> int:
    """Compute units of device 0, which the launches run on (0 if the query
    fails). HIP reports the multiprocessors of these targets, two compute units
    each."""
    try:
        from rocke.runtime.hip_module import get_device_num_cus

        return 2 * (get_device_num_cus(0) or 0)
    except Exception:  # noqa: BLE001 -- the count only moves the fitted tile
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", action="append", help="repeatable; see the module doc")
    ap.add_argument("--dtype", choices=tuple(_TOLERANCE), default="fp32")
    ap.add_argument("--layout", choices=("NHWC", "NCHW"), default="NHWC")
    ap.add_argument("--tail", choices=tuple(_TAILS), default="none")
    ap.add_argument("--variants", choices=("default", "sweep"), default="default")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--cooldown", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arch", default=None)
    args = ap.parse_args(argv)

    from rocke.runtime.hip_module import get_device_arch

    arch = args.arch or get_device_arch(0)
    num_cus = device_num_cus()
    rc = 0
    for text in args.case or _CASES:
        try:
            res = run_case(text, args, arch, num_cus)
        except ValueError as e:
            # A requested case that cannot run is a failure under --verify (no
            # numeric check ran), a skip otherwise.
            tag = "fail" if args.verify else "skip"
            print(f"[{tag}] {text}: {e}", flush=True)
            if args.verify:
                rc = 1
            continue
        if any(line is None for line in res):
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
