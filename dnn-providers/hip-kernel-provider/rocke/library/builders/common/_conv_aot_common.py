# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What the conv AOT adapters (``convolution_backward_data``,
``convolution_backward_filter``) share: the launch bounds every plan is held
to, the digest a plan is compared with its C++ port by, the launch-value
extraction and the packaged-LLVM-flavor guard. The C++ mirror is
the provider's ``packs/ConvAotGeometryCommon.hpp``."""

from __future__ import annotations

from collections.abc import Iterable


INT32_MAX = (1 << 31) - 1
#: Grid y and z (and every axis of the direct compute grids).
MAX_GRID_DIM = 65535
#: A dispatch's x extent in work-items is 32-bit.
MAX_DISPATCH_ITEMS = (1 << 32) - 1
MAX_BLOCK_THREADS = 1024

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_U64 = (1 << 64) - 1


def fits_i32(values: Iterable[int]) -> bool:
    """Whether every value is a signed 32-bit integer."""
    return all(-INT32_MAX - 1 <= v <= INT32_MAX for v in values)


def grid_reason(grid, block: int, x_cap: int) -> str:
    """Why a ``grid`` of ``block``-thread workgroups cannot launch, or ``""``."""
    if not 1 <= block <= MAX_BLOCK_THREADS:
        return f"block of {block} threads exceeds {MAX_BLOCK_THREADS}"
    if min(grid) < 1:
        return f"empty grid {grid}"
    if grid[0] > x_cap:
        return f"grid x = {grid[0]} exceeds {x_cap}"
    # The launch's x extent in work-items (blocks times threads) is a 32-bit
    # quantity: a wide grid stays under the block-count cap and still
    # overflows it.
    if grid[0] * block > MAX_DISPATCH_ITEMS:
        return f"grid x = {grid[0]} blocks of {block} threads exceed 2^32 work-items"
    for axis, extent in zip("yz", grid[1:]):
        if extent > MAX_GRID_DIM:
            return f"grid {axis} = {extent} exceeds {MAX_GRID_DIM}"
    return ""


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
    conv_args, bytes_: tuple[int, int, int], *, omit: Iterable[str] = (), **extra
) -> tuple:
    """``ConvArgs.to_launch_values`` past the operands and their sizes, as
    ``(name, value)`` pairs in ABI order, without the ``omit`` names (a plan
    that binds an argument as a buffer, e.g. dgrad's ``sub_gemm_buf``)."""
    values = conv_args.to_launch_values(0, 0, 0, *bytes_, **extra)
    omitted = frozenset(omit)
    names = [name for name, _ in conv_args.arg_names()]
    return tuple((name, values[name]) for name in names[6:] if name not in omitted)


def flavor_rank(flavor: str) -> int:
    return int(flavor.removeprefix("llvm"))


def current_llvm_flavor() -> str:
    """The LLVM flavor this process's COMGR resolves to
    (:func:`rocke.core.lower_llvm._resolve_llvm_flavor`).

    The one place a *library* caller reaches that private name: a second
    caller importing it straight from ``rocke.core.lower_llvm`` would be a
    second toolchain pin (``rocke.tests.toolchain_pins``, library code only)
    for the same debt this module already carries."""
    from rocke.core.lower_llvm import _resolve_llvm_flavor

    return _resolve_llvm_flavor()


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
