# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""HIP Virtual Memory Management (VMM) guard-page buffers for OOB fault detection.

``libamdhip64.so`` is strictly lazy-loaded so importing this module on CPU or
under ``--fake always-decline`` never touches HIP shared libraries.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
from typing import Any
import weakref

import torch

_HIP_LIB = None

_HIP_MEM_LOCATION_TYPE_DEVICE = 1
_HIP_MEM_ALLOCATION_TYPE_PINNED = 1
_HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE = 3
_HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM = 0

_TORCH_TYPESTR = {
    torch.float16: "<f2",
    torch.bfloat16: "<u2",
    torch.float32: "<f4",
    torch.float64: "<f8",
    torch.int32: "<i4",
    torch.int64: "<i8",
    torch.uint8: "|u1",
    torch.int8: "|i1",
    torch.bool: "|b1",
}


class _HipMemLocation(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("id", ctypes.c_int),
    ]


class _HipMemAccessDesc(ctypes.Structure):
    _fields_ = [
        ("location", _HipMemLocation),
        ("flags", ctypes.c_int),
    ]


class _HipMemAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
    ]


class _HipMemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _HipMemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _HipMemAllocFlags),
    ]


def _find_loaded_libhip() -> str:
    """Return the path of an already-mapped ``libamdhip64.so`` from ``/proc/self/maps``."""
    found: list[str] = []
    seen: set[str] = set()
    try:
        with open("/proc/self/maps", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split(maxsplit=5)
                if len(parts) < 6:
                    continue
                path = parts[5].strip()
                if not path.startswith("/") or path.endswith("(deleted)"):
                    continue
                basename = path.rsplit("/", 1)[-1]
                if re.fullmatch(r"libamdhip64\.so(?:\.\d+)*", basename):
                    resolved = os.path.realpath(path)
                    if resolved not in seen:
                        seen.add(resolved)
                        found.append(resolved)
    except OSError:
        pass
    if not found:
        return "libamdhip64.so"
    if len(found) == 1:
        return found[0]
    torch_root = str(Path(torch.__file__).resolve().parent.parent) + os.sep
    under_torch = [p for p in found if p.startswith(torch_root)]
    if len(under_torch) == 1:
        return under_torch[0]
    raise RuntimeError(f"multiple libamdhip64.so libraries mapped: {found}")


def _load_hip():
    """Lazy-load ``libamdhip64.so`` and configure VMM ctypes prototypes."""
    global _HIP_LIB
    if _HIP_LIB is not None:
        return _HIP_LIB
    torch.cuda.init()
    lib = ctypes.CDLL(_find_loaded_libhip())

    lib.hipGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.hipGetDevice.restype = ctypes.c_int

    lib.hipMemGetAllocationGranularity.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_HipMemAllocationProp),
        ctypes.c_int,
    ]
    lib.hipMemGetAllocationGranularity.restype = ctypes.c_int

    lib.hipMemAddressReserve.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_ulonglong,
    ]
    lib.hipMemAddressReserve.restype = ctypes.c_int

    lib.hipMemCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.POINTER(_HipMemAllocationProp),
        ctypes.c_ulonglong,
    ]
    lib.hipMemCreate.restype = ctypes.c_int

    lib.hipMemMap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_ulonglong,
    ]
    lib.hipMemMap.restype = ctypes.c_int

    lib.hipMemSetAccess.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_HipMemAccessDesc),
        ctypes.c_size_t,
    ]
    lib.hipMemSetAccess.restype = ctypes.c_int

    lib.hipMemUnmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.hipMemUnmap.restype = ctypes.c_int

    lib.hipMemRelease.argtypes = [ctypes.c_void_p]
    lib.hipMemRelease.restype = ctypes.c_int

    lib.hipMemAddressFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.hipMemAddressFree.restype = ctypes.c_int

    _HIP_LIB = lib
    return lib


def _check_hip(rc: int, op: str) -> None:
    if rc == 2:
        raise RuntimeError(
            f"HIP VMM call {op} failed with hipErrorOutOfMemory (hipError_t=2)"
        )
    if rc != 0:
        raise RuntimeError(f"HIP VMM call {op} failed with hipError_t={rc}")


class _CudaArrayView:
    """Minimal ``__cuda_array_interface__`` holder keeping the backing buffer alive."""

    def __init__(
        self,
        ptr: int,
        shape: tuple[int, ...],
        typestr: str,
        strides: tuple[int, ...] | None,
        owner: Any,
    ):
        self._owner = owner
        self.__cuda_array_interface__ = {
            "shape": tuple(shape),
            "typestr": typestr,
            "data": (int(ptr), False),
            "version": 3,
            "strides": strides,
        }


def _keep_owner_alive(_owner: Any) -> None:
    """Finalizer no-op retaining a strong reference to ``owner`` until storage GC."""
    return None


def _tensor_view(
    ptr: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    strides_bytes: tuple[int, ...] | None,
    device: torch.device,
    owner: Any,
) -> torch.Tensor:
    typestr = _TORCH_TYPESTR[dtype]
    holder = _CudaArrayView(ptr, shape, typestr, strides_bytes, owner)
    view = torch.as_tensor(holder, device=device)
    if dtype == torch.bfloat16:
        view = view.view(torch.bfloat16)
    view._guarded_buffer = owner  # keep RAII owner alive with tensor
    weakref.finalize(view.untyped_storage(), _keep_owner_alive, owner)
    return view


class GuardedBuffer:
    """HIP VMM allocation whose last mapped byte is followed by 4 unmapped guard pages."""

    def __init__(
        self,
        nbytes: int,
        *,
        guard_pages: int = 4,
        device: torch.device | None = None,
    ):
        self._lib = _load_hip()
        self._base_ptr = ctypes.c_void_p()
        self._handle = ctypes.c_void_p()
        self._mapped_size = 0
        self._total_size = 0
        self._mapped = False
        self._released = False
        self._device: int | None = None

        if device is not None and device.index is not None:
            dev_id = int(device.index)
        else:
            dev = ctypes.c_int()
            _check_hip(self._lib.hipGetDevice(ctypes.byref(dev)), "hipGetDevice")
            dev_id = dev.value
        self._device = dev_id

        prop = _HipMemAllocationProp()
        prop.type = _HIP_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = 0
        prop.location = _HipMemLocation(_HIP_MEM_LOCATION_TYPE_DEVICE, dev_id)
        prop.win32HandleMetaData = None
        prop.allocFlags = _HipMemAllocFlags(0, 0, 0)

        granularity = ctypes.c_size_t()
        _check_hip(
            self._lib.hipMemGetAllocationGranularity(
                ctypes.byref(granularity),
                ctypes.byref(prop),
                _HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM,
            ),
            "hipMemGetAllocationGranularity",
        )
        gran = max(int(granularity.value), 1)
        req = max(int(nbytes), 1)
        self._mapped_size = ((req + gran - 1) // gran) * gran
        self._total_size = self._mapped_size + guard_pages * gran

        _check_hip(
            self._lib.hipMemAddressReserve(
                ctypes.byref(self._base_ptr),
                self._total_size,
                ctypes.c_size_t(0),
                None,
                0,
            ),
            "hipMemAddressReserve",
        )
        try:
            _check_hip(
                self._lib.hipMemCreate(
                    ctypes.byref(self._handle),
                    self._mapped_size,
                    ctypes.byref(prop),
                    0,
                ),
                "hipMemCreate",
            )
            _check_hip(
                self._lib.hipMemMap(
                    self._base_ptr,
                    self._mapped_size,
                    0,
                    self._handle,
                    0,
                ),
                "hipMemMap",
            )
            self._mapped = True
            access = _HipMemAccessDesc(
                _HipMemLocation(_HIP_MEM_LOCATION_TYPE_DEVICE, dev_id),
                _HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE,
            )
            _check_hip(
                self._lib.hipMemSetAccess(
                    self._base_ptr,
                    self._mapped_size,
                    ctypes.byref(access),
                    1,
                ),
                "hipMemSetAccess",
            )
        except Exception:
            self.close()
            raise

    @property
    def base_ptr(self) -> int:
        return int(self._base_ptr.value or 0)

    @property
    def mapped_size(self) -> int:
        return self._mapped_size

    @property
    def mapped_end(self) -> int:
        return self.base_ptr + self._mapped_size

    def close(self) -> None:
        if self._released:
            return
        self._released = True
        if self._mapped and self._base_ptr.value:
            try:
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize(self._device)
            except Exception:
                pass
            self._lib.hipMemUnmap(self._base_ptr, self._mapped_size)
            self._mapped = False
        if self._handle.value:
            self._lib.hipMemRelease(self._handle)
            self._handle = ctypes.c_void_p()
        if self._base_ptr.value and self._total_size:
            self._lib.hipMemAddressFree(self._base_ptr, self._total_size)
            self._base_ptr = ctypes.c_void_p()

    def __enter__(self) -> GuardedBuffer:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def guarded_copy(tensor: torch.Tensor, *, align: int = 16) -> torch.Tensor:
    """Copy ``tensor`` into a ``GuardedBuffer`` with its last byte flush against the unmapped guard."""
    if align < 1 or (align & (align - 1)) != 0:
        raise ValueError(f"align must be a positive power of two, got {align}")
    if not tensor.is_cuda:
        raise ValueError("guarded_copy requires a CUDA/HIP tensor")
    if tensor.numel() == 0:
        raise ValueError("guarded_copy requires a non-empty tensor")
    elem = tensor.element_size()
    if tensor.is_contiguous():
        span_bytes = tensor.numel() * elem
        strides_bytes = None
    else:
        max_offset = sum((s - 1) * st for s, st in zip(tensor.shape, tensor.stride()))
        span_bytes = (max_offset + 1) * elem
        strides_bytes = tuple(st * elem for st in tensor.stride())
    alloc_bytes = span_bytes if span_bytes % align == 0 else span_bytes + (align - 1)
    buf = GuardedBuffer(alloc_bytes, device=tensor.device)
    raw_ptr = buf.mapped_end - span_bytes
    data_ptr = raw_ptr & ~(align - 1) if align > 1 else raw_ptr
    view = _tensor_view(
        data_ptr,
        tuple(tensor.shape),
        tensor.dtype,
        strides_bytes,
        tensor.device,
        buf,
    )
    view.copy_(tensor)
    return view


def trigger_oob_read_canary() -> None:
    """Allocate a ``GuardedBuffer`` and read 512 fp16 elements past its mapped end on GPU."""
    base = torch.zeros(4096, dtype=torch.float16, device="cuda")
    guarded = guarded_copy(base)
    buf = guarded._guarded_buffer
    oob_view = _tensor_view(
        guarded.data_ptr(),
        (guarded.numel() + 512,),
        torch.float16,
        None,
        base.device,
        buf,
    )
    _ = oob_view.sum().item()
    torch.cuda.synchronize()


def fake_guarded_copy(tensor: torch.Tensor) -> torch.Tensor:
    """CPU/fake-mode stand-in that clones ``tensor`` without loading ``libamdhip64.so``."""
    return tensor.clone()
