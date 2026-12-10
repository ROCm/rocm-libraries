# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Math instruction atoms (AICK-3607, F11): `Exp2`, the choice of the base-2 exponential instruction.

| `mode`    | Builder op  | Instruction                                | Valid argument               |
|-----------|-------------|--------------------------------------------|------------------------------|
| `"fast"`  | `exp2_fast` | one `v_exp_f32`, no range reduction         | no overflow: small arguments |
| `"exact"` | `exp2`      | `llvm.exp2.f32`, with the range guard       | any                          |

The caller proves the argument bound of `"fast"`. `OnlineSoftmax` documents its proof.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["Exp2"]

_MODES = ("fast", "exact")


@dataclass(frozen=True)
class Exp2:
    """`2^x` with the instruction of `mode` (`"fast"` or `"exact"`)."""

    mode: str = "fast"

    def __post_init__(self) -> None:
        if self.mode not in _MODES:
            raise ValueError(f"mode must be 'fast' or 'exact', got {self.mode!r}")

    def __call__(self, b: Any, x: Any) -> Any:
        return b.exp2_fast(x) if self.mode == "fast" else b.exp2(x)
