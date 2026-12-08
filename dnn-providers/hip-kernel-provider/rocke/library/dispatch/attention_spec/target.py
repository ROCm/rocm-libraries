# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Resolve the device a spec runs on: its arch and CU count.

An argument wins over ``spec.target``, which wins over the device. The arch
is canonical (``GFX950:sramecc+`` -> ``gfx950``). With no arch anywhere,
tailoring is an error rather than a guess.

The forward request never carries ``num_cus = 0`` ("resolve at dispatch"):
:func:`forward_num_cus` fills in the count the arch's own dispatcher would
resolve, so the request, ``explain`` and the kernel all name the same number
and routing is exactly what an unset count gives today.
"""

from __future__ import annotations

from .spec import AttentionSpec, SpecError, Target

__all__ = ["detected_arch", "forward_num_cus", "is_rdna", "resolve_target"]


def detected_arch() -> str | None:
    """Device 0's canonical arch, or ``None`` without a usable GPU."""
    try:
        from rocke.runtime.hip_module import get_device_arch

        arch = get_device_arch()
    except Exception:  # noqa: BLE001  # no HIP runtime is "no device"
        return None
    return Target(arch=arch).arch if arch else None


def is_rdna(arch: str) -> bool:
    """Whether ``arch`` is served by the RDNA WMMA candidates (gfx11 / gfx12,
    except gfx1250, which the band arches cover)."""
    from dispatch.attention.common import _BAND_ARCHES
    from rocke.core.arch.target import generic_arch_from_target_id

    if arch in _BAND_ARCHES:
        return False
    return generic_arch_from_target_id(arch) in ("gfx11-generic", "gfx12-generic")


def resolve_target(
    spec: AttentionSpec, arch: str | None = None, num_cus: int | None = None
) -> tuple[str, int | None]:
    """``(arch, num_cus)``: each from the argument, else ``spec.target``, else
    the device (the arch only; ``num_cus`` stays ``None`` when not given)."""
    target = spec.target or Target()
    if arch is not None or num_cus is not None:
        target = Target(
            arch=arch if arch is not None else target.arch,
            num_cus=num_cus if num_cus is not None else target.num_cus,
        )
    resolved = target.arch or detected_arch()
    if resolved is None:
        raise SpecError(
            "target.arch",
            "required to tailor without a device (give target.arch or pass arch=)",
        )
    return resolved, target.num_cus


def forward_num_cus(request) -> int:
    """The CU count dispatch resolves for ``request`` (an ``AttentionRequest``
    with ``num_cus = 0``): the RDNA candidates' own resolver (WGPs x 2 on the
    device, else the reference part), the shared one elsewhere (the live count on
    a matching gfx942 / gfx950, else the documented placeholder)."""
    if is_rdna(request.arch):
        from dispatch.attention.gfx1151 import _resolve_num_cus
    else:
        from dispatch.attention.common import _resolve_num_cus
    return int(_resolve_num_cus(request))
