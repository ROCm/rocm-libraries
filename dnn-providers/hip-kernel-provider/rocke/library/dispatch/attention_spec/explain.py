# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Ask whether rocKE runs a spec, and which kernel it picks, without a GPU.

``supports_bwd`` / ``explain_bwd`` tailor the spec's backward problem
(:func:`.tailor_bwd.tailor_bwd`) and run the backward dispatcher on it
(:func:`dispatch.attention_bwd.registry.dispatch_attention_bwd`). Dispatch only
plans launches, so it needs the target's arch (``target.arch`` or ``arch=``)
but no device.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from .spec import AttentionSpec, SpecError
from .tailor_bwd import tailor_bwd

__all__ = ["explain_bwd", "explain_hipdnn_bwd", "supports_bwd"]


def _bwd_arches() -> tuple[str, ...]:
    from dispatch.attention_bwd.registry import ATTENTION_BWD_REGISTRY

    return tuple(
        sorted({a for c in ATTENTION_BWD_REGISTRY.candidates() for a in c.capability.arches})  # type: ignore[union-attr]
    )


def explain_bwd(
    spec: AttentionSpec,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    unsupported: Sequence[str] = (),
) -> dict[str, Any]:
    """How the backward dispatcher treats ``spec``, as a JSON-ready dict.

    Keys: ``direction`` (``"bwd"``), ``target`` (``arch``, ``num_cus``),
    ``request`` (the tailored request, normalized), ``supported``, ``reason``
    (``"ok"`` or the decline, led by the backward predicate's reason code),
    ``candidates`` (every candidate declared for the arch with its verdict), and
    when supported ``selected``: the candidate, its algorithm, the plan's route
    and route tag, the kernel id and the dispatcher's explanation lines.

    ``unsupported`` is the ``key: reason`` list a translation into the spec
    returned (:func:`.from_hipdnn.spec_from_hipdnn_bwd`): fields of the source
    the spec could not hold. A non-empty list is a decline, reported as
    ``unsupported`` and in ``reason``; the candidates are still listed. For a
    hipDNN node, :func:`explain_hipdnn_bwd` does the translation and passes
    the list on, so it cannot be forgotten.

    A spec the request cannot carry raises :class:`SpecError`; a spec the
    kernels decline is reported, not raised.
    """
    from dispatch.attention_bwd.registry import (
        ATTENTION_BWD_REGISTRY,
        dispatch_attention_bwd,
    )

    req = tailor_bwd(spec, arch=arch, num_cus=num_cus)
    out: dict[str, Any] = {
        "direction": "bwd",
        "target": {"arch": req.arch, "num_cus": req.problem.num_cus},
        "request": req.normalized(),
    }
    declared = ATTENTION_BWD_REGISTRY.for_arch(req.arch)
    out["candidates"] = [
        {"name": c.name, "admits": ok, "reason": why}
        for c in declared
        for ok, why in (c.admits(req),)
    ]
    if unsupported:
        out.update(
            supported=False,
            unsupported=list(unsupported),
            reason="not representable as a spec: " + "; ".join(unsupported),
        )
        return out
    if not declared:
        out.update(
            supported=False,
            reason=(
                f"target.arch: {req.arch} has no backward kernel (backward targets: "
                f"{', '.join(_bwd_arches())})"
            ),
        )
        return out
    try:
        result = dispatch_attention_bwd(req)
    except ValueError as ex:
        out.update(supported=False, reason=str(ex))
        return out
    plan = result.spec
    out.update(
        supported=True,
        reason="ok",
        selected={
            "candidate": result.candidate.name,
            "algorithm": result.candidate.algorithm,
            "route": plan.route,
            "route_tag": plan.route_tag,
            "perf_status": plan.perf_status,
            "kernel_id": dataclasses.asdict(result.kernel_id),
            "explanation": list(result.explanation),
        },
    )
    return out


def supports_bwd(
    spec: AttentionSpec,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    unsupported: Sequence[str] = (),
) -> tuple[bool, str]:
    """``(True, "ok")`` when a backward kernel serves ``spec``, else
    ``(False, reason)``. A spec the request cannot carry is a decline too,
    reported as ``field: reason``."""
    try:
        info = explain_bwd(spec, arch=arch, num_cus=num_cus, unsupported=unsupported)
    except SpecError as ex:
        return False, str(ex)
    return info["supported"], info["reason"]


def explain_hipdnn_bwd(
    graph_json: Mapping[str, Any], arch: str, *, num_cus: int | None = None
) -> dict[str, Any]:
    """:func:`explain_bwd` of a hipDNN graph's ``SdpaBackwardAttributes`` node.

    Translates the node (:func:`.from_hipdnn.spec_from_hipdnn_bwd_graph`) and
    passes its ``unsupported`` list on, so a node field the spec cannot hold is
    a decline rather than a silently different problem. The result also carries
    the translated ``spec`` (its JSON form).
    """
    from .from_hipdnn import spec_from_hipdnn_bwd_graph

    spec, unsupported = spec_from_hipdnn_bwd_graph(graph_json, arch)
    info = explain_bwd(spec, num_cus=num_cus, unsupported=unsupported)
    info["spec"] = spec.to_json()
    return info
