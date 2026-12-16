# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""An additive bias in the fp32 layout the attention kernels read, made on the device.

The unified attention kernels read an fp32 bias with a unit key stride. A bias the
caller holds in another element type (fp16, bf16), or with a key extent of 1 that
broadcasts over the keys, is converted into a dense fp32 ``[B, H, Sq, Skv]``
workspace by :func:`build_bias_convert`'s kernel, one thread per workspace element:
element ``(b, h, q, k)`` reads the source at ``b*s_b + h*s_h + q*s_q + k*s_k``
(element strides, 0 on a broadcast axis) and stores it as fp32. It runs on the
launch stream, so a launch reads the bias as it is when the launch is queued.

:func:`convert_bias_to_f32` compiles the kernel once per (arch, source type) and
launches it. Host side it checks only what the kernel's i32 indexing needs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rocke.core.arch import known_arches
from rocke.core.ir import BF16, F16, F32, I32, IRBuilder, KernelDef, PtrType

__all__ = [
    "BIAS_CONVERT_BLOCK",
    "BiasConvertSpec",
    "build_bias_convert",
    "convert_bias_to_f32",
]

# Threads per workgroup; one workspace element per thread.
BIAS_CONVERT_BLOCK = 256

# Source element types the kernel reads (rocKE element type -> IR type).
_SOURCE_TYPES = {"fp16": F16, "bf16": BF16, "fp32": F32}
_ELEMENT_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4}

# Element indices are i32 in the kernel.
_I32_INDEX_LIMIT = 2**31

_STRIDES = ("s_b", "s_h", "s_q", "s_k")
_EXTENTS = ("n_h", "n_q", "n_k", "total")

_LAUNCHERS: dict[tuple[str, str], Any] = {}


def _source_type(dtype: str):
    if dtype not in _SOURCE_TYPES:
        raise ValueError(
            f"bias conversion failed - dtype={dtype!r}, expected one of "
            f"{tuple(_SOURCE_TYPES)}"
        )
    return _SOURCE_TYPES[dtype]


@dataclass(frozen=True)
class BiasConvertSpec:
    """The conversion kernel's one choice: the source bias element type."""

    dtype: str = "bf16"

    def __post_init__(self) -> None:
        _source_type(self.dtype)

    def kernel_name(self) -> str:
        return f"rocke_attn_bias_to_f32_{self.dtype}"


def build_bias_convert(spec: BiasConvertSpec, arch: str) -> KernelDef:
    """The kernel converting a ``spec.dtype`` bias into a dense fp32 workspace.
    The body is the same on every arch; ``arch`` must be one rocKE knows.

    Params: ``src`` (``spec.dtype``), ``dst`` (fp32), the source element strides
    ``s_b, s_h, s_q, s_k`` and the workspace extents ``n_h, n_q, n_k`` and
    element count ``total``, all i32."""
    if arch not in known_arches():
        raise ValueError(
            f"bias conversion failed - arch={arch!r}, expected one of {known_arches()}"
        )
    dtype = spec.dtype
    source = _source_type(dtype)
    b = IRBuilder(spec.kernel_name())
    src = b.param("src", PtrType(source, "global"), readonly=True)
    dst = b.param("dst", PtrType(F32, "global"), writeonly=True, align=4)
    s_b, s_h, s_q, s_k = (b.param(name, I32, ge=0) for name in _STRIDES)
    n_h, n_q, n_k, total = (b.param(name, I32, gt=0) for name in _EXTENTS)
    block = b.mul(b.block_id_x(), b.const_i32(BIAS_CONVERT_BLOCK))
    i = b.add(block, b.thread_id_x())
    with b.scf_if(b.cmp_lt(i, total)):
        k = b.mod(i, n_k)
        rest = b.div(i, n_k)
        q = b.mod(rest, n_q)
        rest = b.div(rest, n_q)
        h = b.mod(rest, n_h)
        batch = b.div(rest, n_h)
        src_bh = b.add(b.mul(batch, s_b), b.mul(h, s_h))
        src_qk = b.add(b.mul(q, s_q), b.mul(k, s_k))
        value = b.global_load(
            src, b.add(src_bh, src_qk), source, align=_ELEMENT_BYTES[dtype]
        )
        b.global_store(dst, i, b.cast_to_f32(value), align=4)
    b.ret()
    b.kernel.attrs["max_workgroup_size"] = BIAS_CONVERT_BLOCK
    return b.kernel


def _signature(dtype: str):
    from rocke.helpers.spec import SignatureBuilder

    sig = SignatureBuilder().ptr("src", _source_type(dtype).name).ptr("dst", "f32")
    for name in (*_STRIDES, *_EXTENTS):
        sig = sig.scalar(name, "i32")
    return sig.build()


def _launcher(arch: str, dtype: str):
    key = (arch, dtype)
    launcher = _LAUNCHERS.get(key)
    if launcher is None:
        from rocke.helpers.compile import compile_kernel
        from rocke.runtime import KernelLauncher

        art = compile_kernel(
            build_bias_convert(BiasConvertSpec(dtype), arch),
            arch=arch,
            backend="python",
            capture_ir_text=False,
        )
        launcher = KernelLauncher(
            hsaco=art.hsaco, kernel_name=art.kernel_name, signature=_signature(dtype)
        )
        _LAUNCHERS[key] = launcher
    return launcher


def convert_bias_to_f32(src: Any, dst: Any, *, stream: int = 0) -> None:
    """Queue on ``stream`` the conversion of ``src`` into ``dst``, with the kernel
    built for the arch of the device that holds them.

    ``dst`` is a dense fp32 ``[B, H, Sq, Skv]`` array; ``src`` has its rank and,
    on each axis, its extent or 1 (a broadcast axis), in fp16, bf16 or fp32, on
    the same device. Both are anything
    :func:`rocke.runtime.device_array.array_info` describes."""
    from rocke.runtime import LaunchConfig
    from rocke.runtime.device_array import array_info, dense_strides
    from rocke.runtime.hip_module import get_device_arch

    s, d = array_info(src), array_info(dst)
    if d.dtype != "fp32" or d.strides != dense_strides(d.shape) or len(d.shape) != 4:
        raise ValueError(
            f"bias conversion failed - dst {d.shape} {d.dtype} strides {d.strides}, "
            "expected a dense fp32 [B, H, Sq, Skv] array"
        )
    if len(s.shape) != 4 or any(e not in (1, n) for e, n in zip(s.shape, d.shape)):
        raise ValueError(
            f"bias conversion failed - src shape={s.shape}, expected each extent "
            f"1 or that of dst {d.shape}"
        )
    if s.device != d.device:
        raise ValueError(
            f"bias conversion failed - src on device {s.device}, dst on device "
            f"{d.device}, expected one device"
        )
    strides = tuple(0 if e == 1 else st for e, st in zip(s.shape, s.strides))
    reach = sum((n - 1) * st for n, st in zip(d.shape, strides))
    if d.numel >= _I32_INDEX_LIMIT or reach >= _I32_INDEX_LIMIT:
        raise NotImplementedError(
            f"bias conversion failed - workspace {d.numel} elements, source reach "
            f"{reach}, expected both below 2**31 (the kernel indexes in i32)"
        )
    if d.numel == 0:
        return
    arch = get_device_arch(d.device)
    if arch is None:
        raise RuntimeError(
            f"bias conversion failed - device={d.device}, expected a HIP device "
            "whose arch the runtime reports"
        )
    values = {"src": src, "dst": dst}
    values.update(zip(_STRIDES, strides))
    values.update(zip(_EXTENTS, (*d.shape[1:], d.numel)))
    grid = (-(-d.numel // BIAS_CONVERT_BLOCK), 1, 1)
    _launcher(arch, s.dtype)(
        values,
        config=LaunchConfig(grid=grid, block=(BIAS_CONVERT_BLOCK, 1, 1), stream=stream),
    )
