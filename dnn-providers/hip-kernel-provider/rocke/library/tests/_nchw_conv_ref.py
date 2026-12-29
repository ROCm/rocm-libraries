# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Torch-free data and device plumbing for the native-NCHW conv tests.

The numpy references live in :mod:`tests._direct_nchw_numeric` (``conv_fwd``
/ ``conv_dgrad`` / ``conv_wgrad`` over :mod:`rocke.numeric.conv`); this module
holds the rest:

* ``out_hw``: the output extents of a convolution with per-axis stride /
  padding / dilation.
* Data: seeded uniform fp32, rounded to the device dtype (fp16 as
  ``np.float16``, bf16 as ``uint16`` bit patterns through ``rocke.numeric``).
* ``launch_direct``: one launch of a direct-ABI kernel on numpy device
  arrays, the numpy twin of the forward test's tensor launcher.
* ``tensor_like``: an adapter that gives numpy arrays the ``permute`` /
  ``new_zeros`` / ``contiguous`` tensor API; ``import_parse_miopen_cmd_direct``:
  the MIOpen command parser.

Nothing here imports torch; rocke imports are deferred to the helpers that
launch, so the module imports on a host with no GPU stack.
"""

from __future__ import annotations

import ctypes

import numpy as np

__all__ = [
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


def import_parse_miopen_cmd_direct():
    """``benchmarks.common.benchmark_direct_conv.parse_miopen_cmd_direct``
    (its module imports no torch: the conv references are numpy)."""
    from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    return parse_miopen_cmd_direct
