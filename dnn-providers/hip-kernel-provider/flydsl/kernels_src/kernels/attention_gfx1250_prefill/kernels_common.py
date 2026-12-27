# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Vendored from ROCm/aiter @ 88f8a553860199ee1194e6d92a5fb547417ab861
# Source: aiter/ops/flydsl/kernels/kernels_common.py (LOG2E, create_llvm_ptr)
# Source: aiter/ops/flydsl/kernels/tensor_shim.py (_to_raw)
# Local modifications: retain only device pointer helpers; fixed gfx1250 AOT LDS service.

"""Small compiler-side services; no device discovery or framework runtime."""

import flydsl.expr as fx
from flydsl._mlir import ir

LOG2E = 1.4426950408889634
FX_ADDRESS_SPACE = {1: fx.AddressSpace.Global, 3: fx.AddressSpace.Shared}


def get_lds_capacity_bytes(arch="gfx1250"):
    if arch != "gfx1250":
        raise ValueError(f"gfx1250 attention cannot target {arch!r}")
    return 320 * 1024


def create_llvm_ptr(value, address_space=1):
    """Raw LLVM pointer for atomics and intrinsic APIs."""
    space = FX_ADDRESS_SPACE.get(address_space, address_space)
    pt = fx.PointerType.get(fx.Int32.ir_type, address_space=space, alignment=4)
    ptr = fx.to_llvm_ptr(fx.inttoptr(pt, value))
    return ptr._value if hasattr(ptr, "_value") else ptr


def _to_raw(v):
    """Convert ArithValue / Numeric (Int32, Boolean, ...) to raw ir.Value."""
    if isinstance(v, ir.Value):
        return v
    if hasattr(v, "ir_value"):
        return _to_raw(v.ir_value())
    return ir.Value._CAPICreate(v._CAPIPtr)
