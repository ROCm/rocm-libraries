# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Make the `DeviceProfile` that the dispatcher passes to a tiling builder.

The builders never query the device (`rocke.tiling.device`). This module does it for them: the CU
count comes from the HIP runtime, and the XCD count follows from it, because every compute die of
one architecture has the same number of CUs.
"""

from __future__ import annotations

from typing import Optional

from ..runtime.hip_module import get_device_num_cus
from ..tiling.device import DeviceProfile

# CUs on one compute die (XCD). Only architectures with several dies are listed; any other
# architecture has one die. 8 dies x 38 CUs = 304 CUs on a gfx942 part; 8 x 32 = 256 on a gfx950 part.
CUS_PER_XCD = {"gfx942": 38, "gfx950": 32}


def device_profile(
    arch: str,
    *,
    device: int = 0,
    cu_count: Optional[int] = None,
    xcd_count: Optional[int] = None,
) -> DeviceProfile:
    """Return the `DeviceProfile` of HIP device `device`, which has architecture `arch`.

    - **cu_count**: use this value and do not query the device.
    - **xcd_count**: use this value and do not derive it from `cu_count`.

    Raises `RuntimeError` when the CU count cannot be queried, and `ValueError` when `cu_count` is
    not a multiple of the CUs per die of `arch`. A device in a partitioned mode has fewer dies, and
    the derivation handles it: 38 CUs on a gfx942 device is one die.
    """
    if cu_count is None:
        cu_count = get_device_num_cus(device)
        if cu_count is None:
            raise RuntimeError(
                f"cannot query the CU count of HIP device {device}; pass cu_count="
            )
    if xcd_count is None:
        per_die = CUS_PER_XCD.get(arch)
        if per_die is None:
            xcd_count = 1
        elif cu_count % per_die:
            raise ValueError(
                f"{arch} has {per_die} CUs per die, but the device reports {cu_count} CUs; "
                f"pass xcd_count="
            )
        else:
            xcd_count = cu_count // per_die
    return DeviceProfile(cu_count=cu_count, xcd_count=xcd_count)
