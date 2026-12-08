# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Ask whether rocKE runs a spec, and which kernel it picks, without a GPU.

``explain(spec)`` / ``supports(spec)`` cover every direction the spec runs;
``explain_fwd`` / ``explain_bwd`` (and ``supports_*``) one each. Each tailors
the direction's request (:mod:`.tailor_fwd`, :mod:`.tailor_bwd`) and runs that
direction's dispatcher on it (``dispatch_attention`` /
``dispatch_attention_bwd``). Dispatch only plans, so it needs the target's
arch (``target.arch``, ``arch=``, or the device) but no GPU.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from typing import Any

from .spec import AttentionSpec, SpecError
from .tailor_bwd import tailor_bwd
from .tailor_fwd import fwd_declines, tailor_fwd


def _plain(value: Any) -> Any:
    """``value`` as plain JSON (lists, not tuples), so an explain dict compares
    equal to itself after a JSON round trip."""
    return json.loads(json.dumps(value, default=str))


__all__ = [
    "explain",
    "explain_bwd",
    "explain_fwd",
    "explain_hipdnn_bwd",
    "explain_hipdnn_fwd",
    "supports",
    "supports_bwd",
    "supports_fwd",
]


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
        "request": _plain(req.normalized()),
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
            "kernel_id": _plain(dataclasses.asdict(result.kernel_id)),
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


def explain_hipdnn_fwd(
    graph_json: Mapping[str, Any], arch: str, *, num_cus: int | None = None
) -> dict[str, Any]:
    """:func:`explain_fwd` of a hipDNN graph's ``SdpaAttributes`` node, with the
    translation's ``unsupported`` list passed on (see :func:`explain_hipdnn_bwd`)."""
    from .from_hipdnn import spec_from_hipdnn_graph

    spec, unsupported = spec_from_hipdnn_graph(graph_json, arch)
    info = explain_fwd(spec, num_cus=num_cus, unsupported=unsupported)
    info["spec"] = spec.to_json()
    return info


def _fwd_arches() -> tuple[str, ...]:
    from dispatch.attention import ATTENTION_REGISTRY

    return tuple(
        sorted(
            {
                a
                for c in ATTENTION_REGISTRY.candidates()
                if c.capability
                for a in c.capability.arches
            }
        )
    )


def _kernel_name(request, spec, path: str) -> str:
    """The launched kernel's name: the unified route's instance name (see
    :func:`dispatch.attention.common.unified_kernel_name`), else the selected
    spec's own ``kernel_name()`` or ``name``."""
    from dispatch.attention.common import attention_problem, unified_kernel_name

    if path in ("2d", "3d") and not getattr(spec, "kernel_name_override", ""):
        return unified_kernel_name(attention_problem(request), path, request.arch)
    name = getattr(spec, "kernel_name", None)
    if callable(name):
        try:
            return str(name())
        except TypeError:
            pass
    return str(getattr(spec, "name", type(spec).__name__))


def explain_fwd(
    spec: AttentionSpec,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    unsupported: Sequence[str] = (),
) -> dict[str, Any]:
    """How the forward dispatcher treats ``spec``, as a JSON-ready dict.

    The keys of :func:`explain_bwd`, plus ``declines`` (spec features no
    forward request carries, e.g. ``dropout``). ``selected`` holds the
    candidate, algorithm, ``spec_id``, the unified ``path`` (``"2d"`` / ``"3d"``,
    ``""`` for a standalone kernel), the launched kernel's name, the kernel id
    and the dispatcher's explanation lines. ``unsupported`` is the list a
    translation into the spec returned (:func:`.from_hipdnn.spec_from_hipdnn`).
    """
    from dispatch.attention import ATTENTION_REGISTRY, dispatch_attention

    req = tailor_fwd(spec, arch=arch, num_cus=num_cus)
    declines = list(fwd_declines(spec))
    out: dict[str, Any] = {
        "direction": "fwd",
        "target": {"arch": req.arch, "num_cus": req.num_cus},
        "request": _plain(req.normalized()),
        "declines": declines,
    }
    declared = ATTENTION_REGISTRY.for_arch(req.arch)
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
    if declines:
        out.update(supported=False, reason="; ".join(declines))
        return out
    if not declared:
        out.update(
            supported=False,
            reason=(
                f"target.arch: {req.arch} has no forward kernel (forward targets: "
                f"{', '.join(_fwd_arches())})"
            ),
        )
        return out
    try:
        result = dispatch_attention(req)
    except ValueError as ex:
        out.update(supported=False, reason=str(ex))
        return out
    path = str(getattr(result.spec, "path", "") or "")
    out.update(
        supported=True,
        reason="ok",
        selected={
            "candidate": result.candidate.name,
            "algorithm": result.candidate.algorithm,
            "spec_id": result.candidate.spec_id,
            "path": path,
            "kernel": _kernel_name(result.request, result.spec, path),
            "kernel_id": _plain(dataclasses.asdict(result.kernel_id)),
            "explanation": list(result.explanation),
        },
    )
    return out


def supports_fwd(
    spec: AttentionSpec,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    unsupported: Sequence[str] = (),
) -> tuple[bool, str]:
    """``(True, "ok")`` when a forward kernel serves ``spec``, else
    ``(False, reason)``."""
    try:
        info = explain_fwd(spec, arch=arch, num_cus=num_cus, unsupported=unsupported)
    except SpecError as ex:
        return False, str(ex)
    return info["supported"], info["reason"]


_EXPLAIN = {"fwd": explain_fwd, "bwd": explain_bwd}


def explain(
    spec: AttentionSpec,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    unsupported: Sequence[str] = (),
) -> dict[str, dict[str, Any]]:
    """``{"fwd": ..., "bwd": ...}``: :func:`explain_fwd` / :func:`explain_bwd`
    of each direction ``spec`` runs."""
    return {
        d: _EXPLAIN[d](spec, arch=arch, num_cus=num_cus, unsupported=unsupported)
        for d in spec.directions
    }


def supports(
    spec: AttentionSpec,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    unsupported: Sequence[str] = (),
) -> tuple[bool, str]:
    """``(True, "ok")`` when a kernel serves every direction ``spec`` runs, else
    ``(False, "<direction>: <reason>")`` for the first that is declined."""
    for d in spec.directions:
        check = supports_fwd if d == "fwd" else supports_bwd
        ok, why = check(spec, arch=arch, num_cus=num_cus, unsupported=unsupported)
        if not ok:
            return False, f"{d}: {why}"
    return True, "ok"
