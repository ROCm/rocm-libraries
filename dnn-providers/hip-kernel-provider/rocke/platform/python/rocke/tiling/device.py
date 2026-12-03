# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Facts about one physical device, as a value the builder receives.

`ArchTarget` holds the facts of an instruction set: two devices with the same gfx name share them.
A device adds two more numbers: how many compute units it has and how many compute dies (XCDs) they
sit on. Tile order and tile-count tuning read them. A builder never queries the device. The caller
(the dispatcher) makes a `DeviceProfile` and passes it in. The fields have no default value.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceProfile:
    """Compute units and compute dies of one device.

    `xcd_count` is 1 for a device that has one die. `cu_count` must be a multiple of `xcd_count`.
    """

    cu_count: int
    xcd_count: int

    def __post_init__(self) -> None:
        for name in ("cu_count", "xcd_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"DeviceProfile.{name} must be a positive integer, got {value!r}"
                )
        if self.cu_count % self.xcd_count:
            raise ValueError(
                f"DeviceProfile: cu_count {self.cu_count} is not a multiple of xcd_count {self.xcd_count}"
            )

    @property
    def cus_per_xcd(self) -> int:
        return self.cu_count // self.xcd_count
