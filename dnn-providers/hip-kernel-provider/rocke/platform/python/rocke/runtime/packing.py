# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Kernel-argument packing for the AMDGPU kernarg ABI.

Torch-agnostic by construction: imports only ``ctypes`` + ``struct`` and
duck-types device pointers on ``.data_ptr()``, so the numpy / manifest
(hip-only) path and the torch-tensor path share one packer. Two forms:

- :func:`pack_args` -> a single ``bytes`` blob for the
  ``HIP_LAUNCH_PARAM_BUFFER_POINTER`` ("extra") launch path.
- :func:`pack_args_kernelparams` -> a list of individual ``ctypes``
  scalars for the ``kernelParams`` launch path (driver-copied at enqueue).

Both respect the ABI's natural-alignment rule (8-byte ptr/i64, 4-byte
i32/f32) so a mixed ``(ptr ptr ptr i32 i32 i32 ptr)`` signature packs its
trailing pointer at the correct offset.
"""

from __future__ import annotations

import ctypes
import struct
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Sequence

# The scalar kernel-argument types a packer takes, each with its ``struct``
# format character, its size and its alignment in bytes. A pointer
# (``ptr<...>``) packs as an 8-byte address.
SCALAR_ARG_FORMATS: Mapping[str, tuple[str, int, int]] = {
    "i32": ("i", 4, 4),
    "i64": ("q", 8, 8),
    "f32": ("f", 4, 4),
}


@dataclass(frozen=True)
class KernargSlot:
    """One kernel argument's place in the kernarg buffer: its ``name`` and
    ``type`` as the signature gives them, its byte ``offset`` (aligned to the
    argument's own alignment), its ``size`` in bytes and its ``struct`` format
    character ``fmt``."""

    name: str
    type: str
    offset: int
    size: int
    fmt: str


def kernarg_slots(signature: Sequence[Mapping[str, Any]]) -> tuple[KernargSlot, ...]:
    """Where each argument of ``signature`` sits in the kernarg buffer, by the
    AMDGPU kernarg ABI's natural-alignment rule: a pointer or ``i64`` at an
    8-byte boundary, an ``i32`` or ``f32`` at a 4-byte one. The one layout
    :func:`pack_args` and :func:`compile_packer` pack.

    Raises ``ValueError`` for an argument type that is neither a pointer
    (``ptr<...>``) nor one of :data:`SCALAR_ARG_FORMATS`."""
    slots = []
    offset = 0
    for arg in signature:
        name = str(arg["name"])
        ty = str(arg["type"])
        if ty.startswith("ptr<"):
            fmt_char, size, align = "Q", 8, 8
        elif ty in SCALAR_ARG_FORMATS:
            fmt_char, size, align = SCALAR_ARG_FORMATS[ty]
        else:
            raise ValueError(f"unsupported kernel arg type {ty!r} for {name}")
        offset += (-offset) % align
        slots.append(KernargSlot(name, ty, offset, size, fmt_char))
        offset += size
    return tuple(slots)


def _slots_format(slots: Sequence[KernargSlot]) -> str:
    """The little-endian ``struct`` format of ``slots``, with explicit padding
    bytes before each slot its alignment moved."""
    parts, end = ["<"], 0
    for slot in slots:
        if slot.offset > end:
            parts.append(f"{slot.offset - end}x")
        parts.append(slot.fmt)
        end = slot.offset + slot.size
    return "".join(parts)


def _as_i32_bits(v: int) -> int:
    """Reinterpret an i32 kernarg as the two's-complement bit pattern
    ``struct``'s ``'i'`` format packs.

    Some i32 kernargs (e.g. an AMDGPU buffer-descriptor NUM_RECORDS field,
    such as a conv kernel's ``A_bytes``/``D_bytes``) hold an unsigned byte
    count the kernel reads back as raw bits, not a signed scalar -- the same
    reasoning ``_magic_as_i32`` in ``kernels/common/conv_args.py`` applies to
    magic-number multipliers, and what the ``kernelParams`` path's
    ``ctypes.c_int32`` already does implicitly. A value that is a genuine
    negative i32 is already inside ``struct``'s signed range, so wrapping
    only changes values that could never have been a real negative number.
    """
    if v >= (1 << 31):
        if v >= (1 << 32):
            # struct.error, not ValueError: callers packing a tensor's byte count
            # (e.g. benchmark_grouped_conv._run_case) catch struct.error to skip
            # an over-sized case rather than aborting the whole sweep.
            raise struct.error(f"i32 kernarg value {v} does not fit in 32 bits")
        return v - (1 << 32)
    return v


def pack_args(
    signature: Sequence[Mapping[str, Any]], values: Mapping[str, Any]
) -> bytes:
    """Pack args from a manifest-style signature, respecting the AMDGPU
    kernarg ABI's natural-alignment rule.

    Each AMDGPU kernarg sits at an offset aligned to its own size:
    8-byte alignment for ``ptr`` / ``i64``, 4-byte alignment for
    ``i32`` / ``f32``. The flat ``struct.pack`` we used to use packed
    fields back-to-back with no inter-field padding, which is fine
    when the signature has only ptrs *or* only ints, but fails the
    instant a (ptr ptr ptr i32 i32 i32 ptr)-shaped signature shows
    up (e.g. a GEMM + bias-fused kernel) — the trailing pointer
    lands 4 bytes before its expected kernarg slot and the kernel
    reads garbage as the pointer, then segfaults on first access.

    Supported types: ``ptr<..., global>``, ``i32``, ``i64``, ``f32``.
    """
    slots = kernarg_slots(signature)
    packed: List[Any] = []
    for slot in slots:
        if slot.name not in values:
            raise KeyError(f"missing kernel arg {slot.name!r}")
        packed.append(_coercer(slot.type)(values[slot.name]))
    return struct.pack(_slots_format(slots), *packed)


def _i32_bits(v: Any) -> int:
    return _as_i32_bits(int(v))


def _coercer(ty: str) -> Callable[[Any], Any]:
    """What turns a value into the ``struct`` value of a kernel argument of
    type ``ty`` (a type :func:`kernarg_slots` took)."""
    if ty.startswith("ptr<"):
        return device_pointer
    if ty == "f32":
        return float
    if ty == "i32":
        return _i32_bits
    return int


def compile_packer(signature: Sequence[Mapping[str, Any]]):
    """Precompile a hot-path kernarg packer for a fixed ``signature``.

    Returns ``packer(values) -> bytes`` that is **byte-identical** to
    :func:`pack_args` for the same signature, but hoists the invariant
    work (type dispatch, alignment padding, format-string build, and
    ``struct`` format compile) out of the per-call path, leaving only
    the per-call work that genuinely varies: reading each value and
    coercing it by kind. ``struct`` already caches recently used
    formats, so the saving is the layout reconstruction around that
    compile rather than the compile itself. The signature is immutable
    per kernel, so a launcher can build this once at construction and
    reuse it; the effect is proportionally largest where per-launch
    host work is smallest.
    """
    slots = kernarg_slots(signature)
    # The only per-call work is reading values[name] and coercing it.
    plan = [(slot.name, _coercer(slot.type)) for slot in slots]
    packer_struct = struct.Struct(_slots_format(slots))

    def packer(values: Mapping[str, Any]) -> bytes:
        out: List[Any] = []
        for name, coerce in plan:
            if name not in values:
                raise KeyError(f"missing kernel arg {name!r}")
            out.append(coerce(values[name]))
        return packer_struct.pack(*out)

    return packer


def pack_args_kernelparams(
    signature: Sequence[Mapping[str, Any]], values: Mapping[str, Any]
) -> List[Any]:
    """Pack args as a list of individual ``ctypes`` scalars for the
    ``kernelParams`` path of ``hipModuleLaunchKernel``.

    Returning one ``ctypes`` object per kernel argument lets the launcher
    build a ``void* params[]`` array whose entries point to each scalar.
    The CUDA/HIP semantics for ``kernelParams`` guarantee that the
    driver copies each parameter into driver-owned memory at enqueue
    time -- in contrast to the ``extra`` /
    ``HIP_LAUNCH_PARAM_BUFFER_POINTER`` path, whose copy semantics are
    underspecified and have been observed to read the host buffer
    *after* ``hipModuleLaunchKernel`` returns. The ``extra`` race
    produced the parity-harness "max_abs jumps to 2.5 / 512 on the
    second CK call" symptom (investigated in out-of-tree
    unified-attention notes).

    This is the same approach Triton's AMD driver uses (see
    ``triton/backends/amd/driver.py:392-402``: ``void *params[] = { ... };
    hipModuleLaunchKernel(..., params, 0);``).
    """
    out: List[Any] = []
    for arg in signature:
        name = str(arg["name"])
        ty = str(arg["type"])
        if name not in values:
            raise KeyError(f"missing kernel arg {name!r}")
        v = values[name]
        if ty.startswith("ptr<"):
            out.append(ctypes.c_uint64(device_pointer(v)))
        elif ty == "i32":
            out.append(ctypes.c_int32(int(v)))
        elif ty == "i64":
            out.append(ctypes.c_int64(int(v)))
        elif ty == "f32":
            out.append(ctypes.c_float(float(v)))
        else:
            raise ValueError(f"unsupported kernel arg type {ty!r} for {name}")
    return out


def device_pointer(v: Any) -> int:
    """The device address ``v`` stands for: an int, a torch tensor's
    ``data_ptr()``, a ``DeviceMem``'s ``ptr()``, or 0 for None."""
    if isinstance(v, int):
        return v
    if hasattr(v, "data_ptr"):
        return int(v.data_ptr())
    # DeviceMem (RAII over hipMalloc, runtime.launcher) exposes its raw device
    # pointer via a ptr() method. Accepting it here lets the torch-free numpy /
    # manifest path pass a DeviceMem straight into a launcher's values dict, so
    # the async path's retain_for_stream() keeps the RAII buffer alive until the
    # stream drains -- closing the workspace-lifetime race by construction.
    ptr = getattr(v, "ptr", None)
    if callable(ptr):
        return int(ptr())
    if v is None:
        return 0
    raise TypeError(f"cannot convert {type(v).__name__} to device pointer")
