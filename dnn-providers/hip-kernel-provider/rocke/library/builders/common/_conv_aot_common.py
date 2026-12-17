# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What the conv AOT adapters (``convolution_backward_data``,
``convolution_backward_filter``) share: the launch bounds every plan is held
to, the digest a plan is compared with its C++ port by, the launch-value
extraction and the packaged-LLVM-flavor guard. The C++ mirror is
the provider's ``packs/ConvAotGeometryCommon.hpp``."""

from __future__ import annotations

from collections.abc import Iterable

# The launch bounds live with the wgrad ABI rules in kernels.common, so the
# dispatcher (which cannot import builders) applies the same ones; they are
# re-exported here for the adapters.
from kernels.common.conv_wgrad_abi import (  # noqa: F401
    INT32_MAX,
    MAX_BLOCK_THREADS,
    MAX_DISPATCH_ITEMS,
    MAX_GRID_DIM,
    grid_reason,
)
from kernels.conv.kernel_identity import current_llvm_flavor

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_U64 = (1 << 64) - 1


def fits_i32(values: Iterable[int]) -> bool:
    """Whether every value is a signed 32-bit integer."""
    return all(-INT32_MAX - 1 <= v <= INT32_MAX for v in values)


def fnv1a64(values: Iterable[int]) -> int:
    """FNV-1a 64 over ``values``, each as 8 little-endian bytes (two's
    complement): a plan's digest, bit for bit the C++ ``planDigest``."""
    h = _FNV_OFFSET
    for value in values:
        for byte in (value & _U64).to_bytes(8, "little"):
            h = ((h ^ byte) * _FNV_PRIME) & _U64
    return h


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def launch_values(
    conv_args,
    bytes_: tuple[int, int, int],
    *,
    omit: Iterable[str] = (),
    two_stage: bool = False,
    **extra,
) -> tuple:
    """``ConvArgs.to_launch_values`` past the operands and their sizes, as
    ``(name, value)`` pairs in ABI order, without the ``omit`` names (a plan
    that binds an argument as a buffer, e.g. dgrad's ``sub_gemm_buf`` or a
    two-stage wgrad's ``ws_ptr``). ``two_stage`` orders them by the two-stage
    wgrad ABI (``arg_names(two_stage=True)``)."""
    values = conv_args.to_launch_values(0, 0, 0, *bytes_, **extra)
    omitted = frozenset(omit)
    arg_names = (
        conv_args.arg_names(two_stage=True) if two_stage else conv_args.arg_names()
    )
    names = [name for name, _ in arg_names]
    return tuple((name, values[name]) for name in names[6:] if name not in omitted)


def flavor_rank(flavor: str) -> int:
    return int(flavor.removeprefix("llvm"))


def require_packaged_flavor(engine: str, packaged: str) -> None:
    """Refuse to package ``engine``'s ``packaged``-flavor kernels under an
    older LLVM than the catalog's.

    The catalog's instances are the kernels the rocKE sweep measured, lowered
    for ``packaged`` and compiled by a COMGR of that LLVM or newer. A pack step
    that resolves an older COMGR -- the ROCm the build found, rather than the
    one the sweep ran -- gets that LLVM's code generation: the same
    configuration, but compiled to more registers and slower code, shipped
    without a word. Point ``HIPKERNELPROVIDER_ROCKE_COMGR_LIB`` at a COMGR of
    that LLVM or newer (and ``HIPKERNELPROVIDER_ROCKE_LLVM_FLAVOR`` at the
    flavor to lower exactly as the sweep did; that pin is build-wide)."""
    flavor = current_llvm_flavor()
    if flavor_rank(flavor) < flavor_rank(packaged):
        raise ValueError(
            f"{engine} packages {packaged} kernels, but this process lowers to "
            f"{flavor} (an older COMGR): set HIPKERNELPROVIDER_ROCKE_COMGR_LIB "
            f"to a COMGR of LLVM {flavor_rank(packaged)} or newer"
        )
