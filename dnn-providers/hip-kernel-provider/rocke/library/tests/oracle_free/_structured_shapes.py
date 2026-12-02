# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shapes and V exposures of the structured-logit check.

Everything here is independent of the kernel's arithmetic: the logical shape of
a launch, the scope the check's predictions are derived for, and the V profiles
that expose probability columns. There is no attention implementation in this
module.

What does not depend on the logits has one home in this directory,
``_analytical.py``, and is read from there: the FP16/BF16 formats, the exact
encoding and decoding of raw bits, the exact rounding of a rational target, the
container of raw output bits with its exposure names and coverage check, and
the masked case with its fields, their checks and the legal key interval of a
query row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._analytical import (
    UniformCase,
    UniformObservation,
    _basis_offset,
    _validate_observation,
)

# The container of raw output bits, its exposure-name parser and its coverage
# check, under the names this check uses. Nothing in them depends on the logits.
Observation = UniformObservation
basis_offset = _basis_offset
validate_observation = _validate_observation

BASIS_OFFSETS = (0, 64, 128, 192)


@dataclass(frozen=True)
class DenseShape(UniformCase):
    """Logical dense-attention shape, dtype and mask of one launch.

    The fields, their checks, the mask rule, the head scales and the case
    identifier are those of the directory's masked case. This check adds one
    requirement: query head ``h`` reads KV head ``h``, because the check gives
    every head its own logit, so it needs as many KV heads as query heads."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.nhead_q != self.nhead_k:
            raise ValueError(
                "nhead_q must equal nhead_k: each head carries its own logit"
            )

    def require_scope(self) -> None:
        """Refuse a shape outside the two quick shapes: the check's predictions
        are derived for those and for no other."""
        if self.batch != 1:
            raise ValueError("structured-logit cases require batch 1")
        if self.nhead_q != 4 or self.nhead_k != 4:
            raise ValueError("structured-logit cases require Hq=Hkv=4")
        if self.head_dim != 64:
            raise ValueError("structured-logit cases require D64")
        if self.seqlen_q != 256:
            raise ValueError("structured-logit cases require query length 256")
        if self.seqlen_k != 256:
            raise ValueError("structured-logit cases require key length 256")
        if self.mask == "window" and self.window != 64:
            raise ValueError("structured-logit cases require window 64")


# The two shapes of the quick matrix: top-left causal in FP16 and a sliding
# window of 64 keys in BF16.
QUICK_SHAPES = (
    DenseShape(1, 256, 256, 4, 4, 64, "fp16", "causal"),
    DenseShape(1, 256, 256, 4, 4, 64, "bf16", "window", 64),
)


@dataclass(frozen=True)
class SpecFingerprint:
    """Proof-relevant fields of the dispatch-resolved dense subject."""

    path: str
    persistent: bool
    runtime_shape: bool
    head_dim: int
    block_m: int
    block_n: int
    use_exp2_fast: bool
    use_sinks: bool
    emit_lse: bool


def exposure_values(shape: DenseShape, exposure: str) -> np.ndarray:
    """V ``[B, Sk, Hkv, D]`` of one exposure, scaled ``2**h`` per head.

    ``basis@o`` sets ``V[k, h, d]`` for ``k = o + d`` only, so each output
    dimension exposes one probability column. ``folded`` sets it for
    ``d = k mod D``, so each dimension exposes the sum of one residue class."""
    scales = np.ldexp(np.float32(1.0), np.arange(shape.nhead_k)).astype(np.float32)
    v = np.zeros(shape.key_shape, dtype=np.float32)
    if exposure == "folded":
        for key in range(shape.seqlen_k):
            v[:, key, :, key % shape.head_dim] = scales
        return v
    offset = basis_offset(exposure)
    for dim in range(shape.head_dim):
        key = offset + dim
        if key < shape.seqlen_k:
            v[:, key, :, dim] = scales
    return v
