# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``tailor(spec)``: one tailored request per direction the spec runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .spec import AttentionSpec
from .tailor_bwd import tailor_bwd
from .tailor_fwd import fwd_declines, tailor_fwd

__all__ = ["Tailored", "tailor"]


@dataclass(frozen=True)
class Tailored:
    """One direction of a spec, ready to dispatch.

    ``request``: the ``AttentionRequest`` (fwd) or ``AttentionBwdRequest``
    (bwd). ``scale``: the softmax scale, a launch argument rather than a request
    field. ``declines``: ``field: reason`` for spec features the request cannot
    carry; a non-empty tuple means no kernel runs the spec as written.
    """

    direction: str
    request: Any
    scale: float
    spec: AttentionSpec
    declines: tuple[str, ...] = ()

    @property
    def arch(self) -> str:
        return self.request.arch

    @property
    def num_cus(self) -> int | None:
        """The CU count the request carries; ``None`` when unset (dispatch
        resolves it)."""
        req = self.request
        return (req.num_cus or None) if self.direction == "fwd" else req.problem.num_cus


def tailor(
    spec: AttentionSpec, *, arch: str | None = None, num_cus: int | None = None
) -> dict[str, Tailored]:
    """``{"fwd": Tailored, "bwd": Tailored}`` with the directions ``spec``
    runs. ``arch`` / ``num_cus`` override ``spec.target``."""
    out: dict[str, Tailored] = {}
    for direction in spec.directions:
        if direction == "fwd":
            req = tailor_fwd(spec, arch=arch, num_cus=num_cus)
            declines = fwd_declines(spec)
        else:
            req = tailor_bwd(spec, arch=arch, num_cus=num_cus)
            declines = ()
        out[direction] = Tailored(direction, req, spec.softmax_scale, spec, declines)
    return out
