# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Torch-free references and device plumbing for the native-NCHW conv tests.

* ``conv_fwd`` / ``conv_dgrad`` / ``conv_wgrad``: numpy NCHW convolution, its
  data gradient and its weight gradient (``X`` NCHW, ``W`` KCYX with
  ``C = groups * cpg``, ``dY`` NKHW) with per-axis stride / padding /
  dilation and groups (depthwise included). Each filter tap is one strided
  slice of the padded input, so the cost is ``KH * KW`` small contractions.
* Data: seeded uniform fp32, rounded to the device dtype (fp16 as
  ``np.float16``, bf16 as ``uint16`` bit patterns through ``rocke.numeric``).
* ``launch_direct``: one launch of a direct-ABI kernel on numpy device
  arrays, the numpy twin of the forward test's tensor launcher.
* ``tensor_like`` / ``import_parse_miopen_cmd_direct``: adapters that let
  the plan-time weight repacks (written against a ``permute`` /
  ``new_zeros`` / ``contiguous`` tensor API) and the MIOpen command parser
  run on numpy arrays.

Nothing here imports torch; rocke imports are deferred to the helpers that
launch, so the references import on a host with no GPU stack.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
import types

import numpy as np

__all__ = [
    "conv_dgrad",
    "conv_fwd",
    "conv_wgrad",
    "device_array",
    "from_device",
    "import_parse_miopen_cmd_direct",
    "launch_direct",
    "nan_fill",
    "out_hw",
    "rel_err",
    "seeded_uniform",
    "tensor_like",
    "u8",
]


def _pair(v):
    return (int(v), int(v)) if np.isscalar(v) else (int(v[0]), int(v[1]))


def out_hw(h, w, stride=1, pad=0, dilation=1, kh=3, kw=3):
    """``(Ho, Wo)`` of a convolution with per-axis stride / pad / dilation."""
    (sh, sw), (ph, pw), (dh, dw) = _pair(stride), _pair(pad), _pair(dilation)
    return (
        (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1,
        (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1,
    )


def _taps(h, w, kh, kw, stride, pad, dilation):
    """``(Ho, Wo, taps)``; a tap is ``(r, s, rows, cols)`` where the slices
    select, in the zero-padded input, the window tap ``(r, s)`` reads."""
    (sh, sw), (ph, pw), (dh, dw) = _pair(stride), _pair(pad), _pair(dilation)
    ho, wo = out_hw(h, w, stride, pad, dilation, kh, kw)
    taps = []
    for r in range(kh):
        r0 = r * dh
        rows = slice(r0, r0 + sh * (ho - 1) + 1, sh)
        for s in range(kw):
            s0 = s * dw
            cols = slice(s0, s0 + sw * (wo - 1) + 1, sw)
            taps.append((r, s, rows, cols))
    return ho, wo, taps


def _padded(x, pad, acc):
    ph, pw = _pair(pad)
    return np.pad(np.asarray(x, acc), ((0, 0), (0, 0), (ph, ph), (pw, pw)))


def conv_fwd(X, W, stride=1, pad=0, dilation=1, groups=1, acc=np.float64):
    """``Y[n, k, ho, wo]`` of an NCHW cross-correlation (no flip)."""
    n, c, h, w = X.shape
    k, cpg, kh, kw = W.shape
    assert c == groups * cpg and k % groups == 0, (X.shape, W.shape, groups)
    kpg = k // groups
    ho, wo, taps = _taps(h, w, kh, kw, stride, pad, dilation)
    xp = _padded(X, pad, acc)
    xp = xp.reshape(n, groups, cpg, *xp.shape[2:])
    wg = np.asarray(W, acc).reshape(groups, kpg, cpg, kh, kw)
    y = np.zeros((n, groups, kpg, ho, wo), acc)
    for r, s, rows, cols in taps:
        win = xp[:, :, :, rows, cols]
        y += np.einsum("ngchw,gkc->ngkhw", win, wg[..., r, s], optimize=True)
    return y.reshape(n, k, ho, wo)


def conv_dgrad(dY, W, x_shape, stride=1, pad=0, dilation=1, groups=1, acc=np.float64):
    """``dX`` (shape ``x_shape``) of the forward convolution: every tap adds
    its ``dY x W`` product into the window it read."""
    n, c, h, w = x_shape
    k, cpg, kh, kw = W.shape
    assert c == groups * cpg and k % groups == 0, (x_shape, W.shape, groups)
    kpg = k // groups
    ho, wo, taps = _taps(h, w, kh, kw, stride, pad, dilation)
    assert dY.shape == (n, k, ho, wo), (dY.shape, (n, k, ho, wo))
    ph, pw = _pair(pad)
    dxp = np.zeros((n, groups, cpg, h + 2 * ph, w + 2 * pw), acc)
    dyg = np.asarray(dY, acc).reshape(n, groups, kpg, ho, wo)
    wg = np.asarray(W, acc).reshape(groups, kpg, cpg, kh, kw)
    for r, s, rows, cols in taps:
        dxp[:, :, :, rows, cols] += np.einsum(
            "ngkhw,gkc->ngchw", dyg, wg[..., r, s], optimize=True
        )
    return dxp[:, :, :, ph : ph + h, pw : pw + w].reshape(n, c, h, w)


def conv_wgrad(X, dY, w_shape, stride=1, pad=0, dilation=1, groups=1, acc=np.float64):
    """``dW`` (shape ``w_shape``, KCYX) of the forward convolution."""
    n, c, h, w = X.shape
    k, cpg, kh, kw = w_shape
    assert c == groups * cpg and k % groups == 0, (X.shape, w_shape, groups)
    kpg = k // groups
    ho, wo, taps = _taps(h, w, kh, kw, stride, pad, dilation)
    assert dY.shape == (n, k, ho, wo), (dY.shape, (n, k, ho, wo))
    xp = _padded(X, pad, acc)
    xp = xp.reshape(n, groups, cpg, *xp.shape[2:])
    dyg = np.asarray(dY, acc).reshape(n, groups, kpg, ho, wo)
    dw = np.zeros((groups, kpg, cpg, kh, kw), acc)
    for r, s, rows, cols in taps:
        win = xp[:, :, :, rows, cols]
        dw[..., r, s] = np.einsum("ngchw,ngkhw->gkc", win, dyg, optimize=True)
    return dw.reshape(k, cpg, kh, kw)


# ---------------------------------------------------------------------------
# data and device dtypes
# ---------------------------------------------------------------------------


def seeded_uniform(shape, seed=0, lo=-1.0, hi=1.0):
    """fp32 uniform data from ``np.random.default_rng(seed)``."""
    return np.random.default_rng(seed).uniform(lo, hi, shape).astype(np.float32)


def device_array(x32, dtype):
    """``(device, f32)``: ``x32`` rounded to the device dtype (fp16 as
    ``np.float16``, bf16 as ``uint16`` bit patterns), and the fp32 values the
    device array holds -- the reference operands."""
    if dtype == "bf16":
        from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16

        bits = f32_to_bf16(x32)
        return bits, bf16_to_f32(bits)
    dev = np.asarray(x32, np.float32).astype(np.float16)
    return dev, dev.astype(np.float32)


def from_device(a, dtype):
    """fp32 values of a device-dtype array."""
    if dtype == "bf16":
        from rocke.numeric.bf16 import bf16_to_f32

        return bf16_to_f32(a)
    return np.asarray(a).astype(np.float32)


def nan_fill(shape, dtype):
    """A device-dtype array of quiet NaNs (an unwritten output is not 0)."""
    if dtype == "bf16":
        return np.full(shape, 0x7FC0, np.uint16)
    return np.full(shape, np.nan, np.float16)


def rel_err(out, ref):
    """``max|out - ref| / max(max|ref|, 1)``; inf when ``out`` has a
    non-finite element."""
    out = np.asarray(out, np.float64)
    if not np.isfinite(out).all():
        return float("inf")
    top = max(float(np.abs(ref).max()), 1.0)
    return float(np.abs(out - ref).max() / top)


def u8(a):
    """``a``'s bytes as a ctypes array, for the runtime copies."""
    return (ctypes.c_uint8 * a.nbytes).from_address(a.ctypes.data)


def launch_direct(artifact, p, block, grid, A, B, D):
    """Launch a direct-ABI kernel on host arrays ``A`` / ``B`` (device dtype)
    with the output initial contents ``D``; returns the output."""
    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    A, B, D = (np.ascontiguousarray(t) for t in (A, B, D))
    rt = Runtime()
    bufs = [rt.alloc(t.nbytes) for t in (A, B, D)]
    try:
        for buf, t in zip(bufs, (A, B, D)):
            rt.memcpy_h2d(buf, u8(t), t.nbytes)
        KernelLauncher(
            hsaco=artifact.hsaco,
            kernel_name=artifact.kernel_name,
            signature=conv_direct_args_signature(p.dtype),
        )(
            ConvArgs.from_problem(p).to_launch_values(
                int(bufs[0]), int(bufs[1]), int(bufs[2]), A.nbytes, B.nbytes, D.nbytes
            ),
            config=LaunchConfig(grid=grid, block=(block, 1, 1), fence=True),
        )
        out = np.empty_like(D)
        rt.memcpy_d2h(u8(out), bufs[2], D.nbytes)
    finally:
        for buf in bufs:
            rt.free(buf)
        synchronize_and_release(0)
    return out


# ---------------------------------------------------------------------------
# adapters
# ---------------------------------------------------------------------------


class _Tensor(np.ndarray):
    """An ndarray with the ``permute`` / ``contiguous`` / ``new_zeros`` of a
    tensor, which the plan-time weight repacks are written against."""

    def permute(self, *axes):
        return np.transpose(self, axes)

    def contiguous(self):
        return np.ascontiguousarray(self).view(_Tensor)

    def new_zeros(self, *shape):
        return np.zeros(shape, self.dtype).view(_Tensor)


def tensor_like(a):
    """``a`` as an array with the tensor-style methods of :class:`_Tensor`."""
    return np.asarray(a).view(_Tensor)


@contextlib.contextmanager
def _no_torch_reference():
    """``benchmark_direct_conv`` imports the conv reference module, which
    imports torch at module level, for references the MIOpen command parser
    never calls. Without torch, stand in an empty module for it while the
    benchmark module is imported."""
    name = "builders.common.conv_reference"
    if name in sys.modules or _has_torch():
        yield
        return
    stub = types.ModuleType(name)
    stub.conv_reference = stub.dgrad_reference = stub.wgrad_reference = None
    sys.modules[name] = stub
    try:
        yield
    finally:
        sys.modules.pop(name, None)


def _has_torch() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def import_parse_miopen_cmd_direct():
    """``benchmarks.common.benchmark_direct_conv.parse_miopen_cmd_direct``,
    importable on a host without torch."""
    with _no_torch_reference():
        from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    return parse_miopen_cmd_direct
