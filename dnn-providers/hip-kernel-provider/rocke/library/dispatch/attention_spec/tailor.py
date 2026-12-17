# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``tailor(spec_or_doc)``: one :class:`Tailored` request per direction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .request_input import (
    RequestDoc,
    RequestRuntime,
    request_identity,
    resolve_request_target,
)
from .spec import AttentionSpec, spec_identity
from .tailor_bwd import tailor_bwd
from .tailor_fwd import fwd_declines, tailor_fwd

__all__ = ["Tailored", "tailor"]


@dataclass(frozen=True)
class Tailored:
    """One direction of a spec (Form A) or request document (Form B), ready to dispatch.

    ``request``: the ``AttentionRequest`` (fwd) or ``AttentionBwdRequest``
    (bwd). ``scale``: the softmax scale, a launch argument rather than a request
    field. ``source``: ``"spec"`` (Form A) or ``"request"`` (Form B).
    ``declines``: ``field: reason`` for Form A spec features the request cannot
    carry (always empty for Form B). ``filled``: target fields filled from the
    device or arguments on a Form B request.
    """

    direction: str
    request: Any
    scale: float
    spec: AttentionSpec | None = None
    declines: tuple[str, ...] = ()
    source: str = "spec"
    doc: RequestDoc | None = None
    runtime: RequestRuntime | None = None
    filled: tuple[str, ...] = ()

    @property
    def arch(self) -> str:
        return self.request.arch

    @property
    def num_cus(self) -> int | None:
        """The CU count the request carries; ``None`` when unset (dispatch
        resolves it)."""
        req = self.request
        return (req.num_cus or None) if self.direction == "fwd" else req.problem.num_cus

    @property
    def identity(self) -> str:
        """Canonical SHA-256 identity of this direction (Form A or Form B)."""
        if self.source == "request":
            assert self.doc is not None
            return request_identity(self.doc, self.direction)
        assert self.spec is not None
        return spec_identity(self.spec, self.direction)


def tailor(
    spec: AttentionSpec | RequestDoc,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
) -> dict[str, Tailored]:
    """``{"fwd": Tailored, "bwd": Tailored}`` with the directions ``spec`` runs.

    For Form A (:class:`AttentionSpec`), ``arch`` / ``num_cus`` override
    ``spec.target``. For Form B (:class:`RequestDoc`), requests are returned as
    given with only unset target fields filled (recorded on ``Tailored.filled``).
    """
    if isinstance(spec, RequestDoc):
        resolved = resolve_request_target(spec, arch=arch, num_cus=num_cus)
        out: dict[str, Tailored] = {}
        if resolved.fwd is not None:
            entry = resolved.fwd
            out["fwd"] = Tailored(
                direction="fwd",
                request=entry.request,
                scale=entry.scale,
                spec=None,
                declines=(),
                source="request",
                doc=resolved,
                runtime=entry.runtime,
                filled=entry.filled,
            )
        if resolved.bwd is not None:
            entry = resolved.bwd
            out["bwd"] = Tailored(
                direction="bwd",
                request=entry.request,
                scale=entry.request.problem.resolved_scale(),
                spec=None,
                declines=(),
                source="request",
                doc=resolved,
                runtime=entry.runtime,
                filled=entry.filled,
            )
        return out

    out = {}
    for direction in spec.directions:
        if direction == "fwd":
            req = tailor_fwd(spec, arch=arch, num_cus=num_cus)
            declines = fwd_declines(spec)
        else:
            req = tailor_bwd(spec, arch=arch, num_cus=num_cus)
            declines = ()
        out[direction] = Tailored(
            direction=direction,
            request=req,
            scale=spec.softmax_scale,
            spec=spec,
            declines=declines,
            source="spec",
        )
    return out
