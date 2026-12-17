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
from .target import is_rdna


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
    "kernel_name",
    "supports",
    "supports_bwd",
    "supports_fwd",
]


def _arches(registry) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                a
                for c in registry.candidates()
                if c.capability
                for a in c.capability.arches
            }
        )
    )


def _explain(
    direction: str,
    req,
    num_cus: int | None,
    *,
    registry,
    dispatch,
    unsupported: Sequence[str],
    declines: Sequence[str] = (),
    check=None,
    selected,
) -> dict[str, Any]:
    """The explain dict both directions share.

    ``registry`` / ``dispatch``: the direction's registry and dispatcher.
    ``declines``: spec features the request cannot carry (forward only, also
    listed under ``declines``). ``check(result)``: a decline reason for a
    dispatched result, or ``None``. ``selected(result)``: the ``selected``
    entry.
    """
    out: dict[str, Any] = {
        "direction": direction,
        "target": {"arch": req.arch, "num_cus": num_cus},
        "request": _plain(req.normalized()),
    }
    if direction == "fwd":
        out["declines"] = list(declines)
    declared = registry.for_arch(req.arch)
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
    word = "forward" if direction == "fwd" else "backward"
    if not declared:
        out.update(
            supported=False,
            reason=(
                f"target.arch: {req.arch} has no {word} kernel ({word} targets: "
                f"{', '.join(_arches(registry))})"
            ),
        )
        return out
    try:
        result = dispatch(req)
    except ValueError as ex:
        out.update(supported=False, reason=str(ex))
        return out
    refusal = check(result) if check is not None else None
    if refusal is not None:
        out.update(supported=False, reason=refusal)
        return out
    out.update(supported=True, reason="ok", selected=selected(result))
    return out


def _bwd_selected(result) -> dict[str, Any]:
    plan = result.spec
    return {
        "candidate": result.candidate.name,
        "algorithm": result.candidate.algorithm,
        "route": plan.route,
        "route_tag": plan.route_tag,
        "perf_status": plan.perf_status,
        "kernel_id": _plain(dataclasses.asdict(result.kernel_id)),
        "explanation": list(result.explanation),
    }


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
    return _explain(
        "bwd",
        req,
        req.problem.num_cus,
        registry=ATTENTION_BWD_REGISTRY,
        dispatch=dispatch_attention_bwd,
        unsupported=unsupported,
        selected=_bwd_selected,
    )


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


def _explain_hipdnn(direction: str, graph_json, arch: str, num_cus) -> dict[str, Any]:
    from .from_hipdnn import spec_from_hipdnn_bwd_graph, spec_from_hipdnn_graph

    translate = (
        spec_from_hipdnn_graph if direction == "fwd" else spec_from_hipdnn_bwd_graph
    )
    spec, unsupported = translate(graph_json, arch)
    info = _EXPLAIN[direction](spec, num_cus=num_cus, unsupported=unsupported)
    info["spec"] = spec.to_json()
    return info


def explain_hipdnn_bwd(
    graph_json: Mapping[str, Any], arch: str, *, num_cus: int | None = None
) -> dict[str, Any]:
    """:func:`explain_bwd` of a hipDNN graph's ``SdpaBackwardAttributes`` node.

    Translates the node (:func:`.from_hipdnn.spec_from_hipdnn_bwd_graph`) and
    passes its ``unsupported`` list on, so a node field the spec cannot hold is
    a decline rather than a silently different problem. The result also carries
    the translated ``spec`` (its JSON form).
    """
    return _explain_hipdnn("bwd", graph_json, arch, num_cus)


def explain_hipdnn_fwd(
    graph_json: Mapping[str, Any], arch: str, *, num_cus: int | None = None
) -> dict[str, Any]:
    """:func:`explain_fwd` of a hipDNN graph's ``SdpaAttributes`` node, with the
    translation's ``unsupported`` list passed on (see :func:`explain_hipdnn_bwd`).

    ``selected`` is what rocKE's Python ``dispatch_attention`` picks for the
    node. On the band arches that is the route ``dispatch.sdpa`` binds;
    ``dispatch.sdpa`` registers no RDNA candidate. A hipDNN graph run through
    the shipped engines takes the C++ ingestor packs instead, which on the
    RDNA arches run a prebuilt catalog object rather than the kernel the
    Python route builds, so a supported result there carries a ``notes``
    entry saying ``selected.kernel`` is not the shipped engine's kernel."""
    info = _explain_hipdnn("fwd", graph_json, arch, num_cus)
    if info.get("supported") and is_rdna(info["target"]["arch"]):
        info["notes"] = [RDNA_HIPDNN_KERNEL_NOTE]
    return info


RDNA_HIPDNN_KERNEL_NOTE = (
    "selected.kernel is the kernel rocKE's Python route builds for this "
    "problem; hipDNN's shipped RDNA engines run the prebuilt catalog object of "
    "the tightest head-width bucket pair, of the graph's causal or "
    "non-causal class, instead"
)


def _asked_band(spec: AttentionSpec):
    """The band ``spec.mask`` names, in ``AttentionBand`` terms (``left = L``
    keeps L keys in both)."""
    from dispatch.attention.common import Alignment, AttentionBand

    mask = spec.mask
    align = Alignment.TOP_LEFT if mask.align == "top_left" else Alignment.BOTTOM_RIGHT
    if mask.type == "none":
        return AttentionBand(None, None, Alignment.BOTTOM_RIGHT)
    if mask.type == "causal":
        return AttentionBand(None, 0, align)
    return AttentionBand(mask.left, mask.right, align)


def _computed_band(result):
    """The band the selected kernel computes: the RDNA kernels' runtime mask
    arguments, a dense kernel's spec, else the unified problem's band
    (``dispatch.sdpa.bind_shared.computed_band``, which also covers the arches
    whose unified kernels are bottom-right causal only)."""
    from dispatch.attention.common import Alignment, AttentionBand
    from dispatch.sdpa.bind_shared import computed_band
    from rocke.numeric.sdpa_reference import window_to_hipdnn_left

    req = result.request
    if is_rdna(req.arch):
        from dispatch.attention.gfx1151 import mask_arguments

        bottom_right, left, right = mask_arguments(req)
        return AttentionBand(
            window_to_hipdnn_left(left),
            None if right < 0 else right,
            Alignment.BOTTOM_RIGHT if bottom_right else Alignment.TOP_LEFT,
        )
    if getattr(result.spec, "path", "") == "dense":
        from dispatch.sdpa.bind_dense import dense_spec_band

        return dense_spec_band(result.spec.kernel_spec)
    return computed_band(req)


def _band_refusal(spec: AttentionSpec, result) -> str | None:
    """Why the selected kernel would keep other keys than ``spec.mask`` names
    (the check rocKE's Python ``dispatch.sdpa`` gates make with
    ``keeps_asked_keys``), or None."""
    from dispatch.sdpa.bind_shared import band_text, keeps_band_keys

    asked, band = _asked_band(spec), _computed_band(result)
    if keeps_band_keys(
        asked,
        band,
        spec.max_seq_q,
        spec.max_seq_kv,
        fixed_lengths=spec.fixed_lengths,
    ):
        return None
    return (
        f"mask: {result.candidate.name} on {result.request.arch} computes "
        f"{band_text(band)} for the spec's {band_text(asked)}"
    )


def kernel_name(result, path: str) -> str:
    """The kernel a forward dispatch result launches on ``path`` (what
    ``explain`` reports as ``selected.kernel`` and ``run`` as ``kernels``).

    The generic unified route (``attention_unified_2d`` / ``_3d``) has no
    launcher of its own: its callers run ``run_unified_attention_torch`` with
    ``backend="auto"``, so the name follows that route's own choice, FP8 and
    split-KV fallbacks included (:func:`dispatch.attention.common.unified_kernel_name`
    with ``"auto"``). Another unified-route spec runs on its own ``path``. A
    pinned tuning spec, and every other candidate's spec, names its own kernel.
    """
    from dispatch.attention import UNIFIED_2D_ALGORITHM, UNIFIED_3D_ALGORITHM
    from dispatch.attention.common import (
        AttentionSpec as UnifiedRouteSpec,
        attention_problem,
        unified_kernel_name,
    )

    spec, request = result.spec, result.request
    if (
        type(spec) is UnifiedRouteSpec
        and path in ("2d", "3d")
        and not spec.kernel_name_override
    ):
        generic = result.candidate.algorithm in (
            UNIFIED_2D_ALGORITHM,
            UNIFIED_3D_ALGORITHM,
        )
        return unified_kernel_name(
            attention_problem(request), "auto" if generic else path, request.arch
        )
    name = getattr(spec, "kernel_name", None)
    if callable(name):
        try:
            return str(name())
        except TypeError:
            pass
    return str(getattr(spec, "name", type(spec).__name__))


def _fwd_selected(result) -> dict[str, Any]:
    path = str(getattr(result.spec, "path", "") or "")
    return {
        "candidate": result.candidate.name,
        "algorithm": result.candidate.algorithm,
        "spec_id": result.candidate.spec_id,
        "path": path,
        "kernel": kernel_name(result, path),
        "kernel_id": _plain(dataclasses.asdict(result.kernel_id)),
        "explanation": list(result.explanation),
    }


def explain_fwd(
    spec: AttentionSpec,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    unsupported: Sequence[str] = (),
) -> dict[str, Any]:
    """How the forward dispatcher treats ``spec``, as a JSON-ready dict.

    The keys of :func:`explain_bwd`, plus ``declines`` (spec features no
    forward kernel implements, e.g. ``dropout``). ``selected`` holds the
    candidate, algorithm, ``spec_id``, the dispatcher's unified ``path``
    (``"2d"`` / ``"3d"``, ``""`` for a standalone kernel), the ``kernel`` the
    launch runs (for the generic unified route, the one
    ``run_unified_attention_torch``'s ``auto`` route picks, which may differ
    from ``path``: e.g. FP8 K/V prefill without a tiled 2D kernel runs
    split-KV), the kernel id and the dispatcher's explanation lines.

    A dispatched kernel that would keep other keys than the spec's mask (e.g.
    the arches whose unified kernels are bottom-right causal only) is a
    ``mask:`` decline. ``unsupported`` is the list a translation into the spec
    returned (:func:`.from_hipdnn.spec_from_hipdnn`).
    """
    from dispatch.attention import ATTENTION_REGISTRY, dispatch_attention

    req = tailor_fwd(spec, arch=arch, num_cus=num_cus)
    return _explain(
        "fwd",
        req,
        req.num_cus or None,  # unset: dispatch resolves it, as for bwd
        registry=ATTENTION_REGISTRY,
        dispatch=dispatch_attention,
        unsupported=unsupported,
        declines=fwd_declines(spec),
        check=lambda result: _band_refusal(spec, result),
        selected=_fwd_selected,
    )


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
