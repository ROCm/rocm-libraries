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
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .request_input import RequestDoc, RequestRuntime, resolve_request_target
from .spec import AttentionSpec, SpecError
from .tailor import wanted_directions
from .tailor_bwd import tailor_bwd
from .tailor_fwd import fwd_declines, tailor_fwd
from .target import is_rdna


def _plain(value: Any) -> Any:
    """``value`` as plain JSON (lists, not tuples), so an explain dict compares
    equal to itself after a JSON round trip."""
    return json.loads(json.dumps(value, default=str))


__all__ = [
    "asked_band_for_request",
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
    form: str = "spec",
    filled: Sequence[str] = (),
) -> dict[str, Any]:
    """The explain dict both directions share.

    ``registry`` / ``dispatch``: the direction's registry and dispatcher.
    ``declines``: spec features the request cannot carry (forward Form A only,
    also listed under ``declines``). ``check(result)``: a decline reason for a
    dispatched result, or ``None``. ``selected(result)``: the ``selected``
    entry.
    """
    out: dict[str, Any] = {
        "direction": direction,
        "target": {"arch": req.arch, "num_cus": num_cus},
        "request": _plain(req.normalized()),
    }
    if form == "request":
        out["form"] = "request"
        out["filled"] = list(filled)
    elif direction == "fwd":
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
    spec: AttentionSpec | RequestDoc,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    unsupported: Sequence[str] = (),
) -> dict[str, Any]:
    """How the backward dispatcher treats ``spec`` (Form A or Form B), as a JSON-ready dict."""
    from dispatch.attention_bwd.registry import (
        ATTENTION_BWD_REGISTRY,
        dispatch_attention_bwd,
    )

    if isinstance(spec, RequestDoc):
        if spec.bwd is None:
            raise SpecError("bwd", "the request document has no backward entry")
        resolved = resolve_request_target(spec, arch=arch, num_cus=num_cus)
        entry = resolved.bwd
        assert entry is not None
        req = entry.request
        return _explain(
            "bwd",
            req,
            req.problem.num_cus,
            registry=ATTENTION_BWD_REGISTRY,
            dispatch=dispatch_attention_bwd,
            unsupported=unsupported,
            selected=_bwd_selected,
            form="request",
            filled=entry.filled,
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
    spec: AttentionSpec | RequestDoc,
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
    dispatch_spec = spec
    conversion_note = None
    if (
        direction == "fwd"
        and not is_rdna(spec.target.arch)
        and spec.bias is not None
        and spec.bias.dtype in ("fp16", "bf16")
    ):
        # The hipDNN SDPA binding owns this conversion (_BiasPlan); direct
        # Form A callers instead supply the exact bias dtype their spec names.
        dispatch_spec = dataclasses.replace(
            spec, bias=dataclasses.replace(spec.bias, dtype="fp32")
        )
        conversion_note = (
            f"bias: hipDNN's SDPA binding converts {spec.bias.dtype} to fp32 before "
            "launch; request.attn_bias_dtype describes the converted buffer"
        )
    info = _EXPLAIN[direction](dispatch_spec, num_cus=num_cus, unsupported=unsupported)
    if conversion_note is not None:
        info["notes"] = [conversion_note]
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
    On band arches the request reflects the binding's fp16 / bf16 bias-to-fp32
    conversion, recorded in ``notes``; ``spec`` retains the graph's bias dtype.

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


def asked_band_for_request(req):
    """The mathematical band a Form B forward ``AttentionRequest`` asks for,
    without arch-specific kernel-gap rewrites (so e.g. ``NO_MASK`` on gfx942
    stays full attention and triggers the ``mask:`` refusal when unified
    kernels compute bottom-right causal)."""
    from dispatch.attention import AttentionMaskType
    from dispatch.attention.common import Alignment, AttentionBand
    from rocke.numeric.sdpa_reference import window_to_hipdnn_left

    mask_type = AttentionMaskType(req.mask_type)
    causal_kind = mask_type in (
        AttentionMaskType.TOP_LEFT_CAUSAL,
        AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
    )
    explicit_window = (
        req.window_left is not None
        or (req.window_right is not None and int(req.window_right) >= 0)
        or bool(req.window_bottom_right)
    )
    if explicit_window:
        # The window_* fields are the RDNA kernels' own API, so their defaults
        # are the ones ``dispatch.attention.gfx1151._window_bounds`` /
        # ``mask_arguments`` define: an unset ``window_right`` is 0 for a
        # causal kind or under a left bound, and a causal kind sets the
        # alignment (the request checks keep right_bound / diagonal_alignment
        # unset beside these fields).
        if req.window_left is not None:
            left = window_to_hipdnn_left(int(req.window_left))
        elif int(req.sliding_window) > 0:
            left = int(req.sliding_window)
        else:
            left = None
        if req.window_right is not None:
            right = None if int(req.window_right) < 0 else int(req.window_right)
        elif causal_kind or left is not None:
            right = 0
        else:
            right = None
        if causal_kind:
            align = (
                Alignment.BOTTOM_RIGHT
                if mask_type == AttentionMaskType.BOTTOM_RIGHT_CAUSAL
                else Alignment.TOP_LEFT
            )
        else:
            align = (
                Alignment.BOTTOM_RIGHT
                if bool(req.window_bottom_right)
                else Alignment.TOP_LEFT
            )
        if left is None and right is None:
            return AttentionBand(None, None, Alignment.BOTTOM_RIGHT)
        return AttentionBand(left, right, align)
    left = int(req.sliding_window) if int(req.sliding_window) > 0 else None
    if mask_type == AttentionMaskType.TOP_LEFT_CAUSAL:
        return AttentionBand(left, 0, Alignment.TOP_LEFT)
    if mask_type == AttentionMaskType.BOTTOM_RIGHT_CAUSAL:
        return AttentionBand(left, 0, Alignment.BOTTOM_RIGHT)
    right = None if int(req.right_bound) < 0 else int(req.right_bound)
    align = (
        Alignment.TOP_LEFT
        if req.diagonal_alignment is None
        else Alignment(int(req.diagonal_alignment))
    )
    if left is None and right is None:
        return AttentionBand(None, None, Alignment.BOTTOM_RIGHT)
    return AttentionBand(left, right, align)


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


def _request_band_refusal(req, runtime: RequestRuntime | None, result) -> str | None:
    """Same band check as :func:`_band_refusal`, using a Form B request's own band."""
    from dispatch.sdpa.bind_shared import band_text, keeps_band_keys

    asked, band = asked_band_for_request(req), _computed_band(result)
    fixed_lengths = req.layout not in ("ragged", "paged") and not (
        runtime is not None and runtime.layout in ("ragged", "paged", "paged_varlen")
    )
    if keeps_band_keys(
        asked,
        band,
        req.seqlen_q,
        req.seqlen_k,
        fixed_lengths=fixed_lengths,
    ):
        return None
    return (
        f"mask: {result.candidate.name} on {result.request.arch} computes "
        f"{band_text(band)} for the request's {band_text(asked)}"
    )


def kernel_name(result, path: str, total_q: int | None = None) -> str:
    """The kernel a forward dispatch result launches on ``path`` (what
    ``explain`` reports as ``selected.kernel`` and ``run`` as ``kernels``).

    ``total_q``: the real number of query tokens (``sum(seq_lens_q)`` for a
    ragged / paged request), the count the unified route's launch uses to pick
    its path. ``None`` keeps the request's ``batch * seqlen_q``.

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
        problem = attention_problem(request)
        if total_q is not None:
            problem = dataclasses.replace(problem, total_q=int(total_q))
        return unified_kernel_name(problem, "auto" if generic else path, request.arch)
    name = getattr(spec, "kernel_name", None)
    if callable(name):
        try:
            return str(name())
        except TypeError:
            pass
    return str(getattr(spec, "name", type(spec).__name__))


def _fwd_selected(result, total_q: int | None = None) -> dict[str, Any]:
    path = str(getattr(result.spec, "path", "") or "")
    return {
        "candidate": result.candidate.name,
        "algorithm": result.candidate.algorithm,
        "spec_id": result.candidate.spec_id,
        "path": path,
        "kernel": kernel_name(result, path, total_q),
        "kernel_id": _plain(dataclasses.asdict(result.kernel_id)),
        "explanation": list(result.explanation),
    }


def explain_fwd(
    spec: AttentionSpec | RequestDoc,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    unsupported: Sequence[str] = (),
) -> dict[str, Any]:
    """How the forward dispatcher treats ``spec`` (Form A or Form B), as a JSON-ready dict."""
    from dispatch.attention import ATTENTION_REGISTRY, dispatch_attention

    if isinstance(spec, RequestDoc):
        if spec.fwd is None:
            raise SpecError("fwd", "the request document has no forward entry")
        resolved = resolve_request_target(spec, arch=arch, num_cus=num_cus)
        entry = resolved.fwd
        assert entry is not None
        req = entry.request
        rt = entry.runtime
        total_q = sum(rt.seq_lens_q) if rt is not None and rt.seq_lens_q else None
        return _explain(
            "fwd",
            req,
            req.num_cus or None,
            registry=ATTENTION_REGISTRY,
            dispatch=dispatch_attention,
            unsupported=unsupported,
            check=lambda result: _request_band_refusal(req, entry.runtime, result),
            selected=lambda result: _fwd_selected(result, total_q),
            form="request",
            filled=entry.filled,
        )
    req = tailor_fwd(spec, arch=arch, num_cus=num_cus)
    spec_total_q = sum(spec.varlen.seq_lens_q) if spec.varlen is not None else None
    return _explain(
        "fwd",
        req,
        req.num_cus or None,  # unset: dispatch resolves it, as for bwd
        registry=ATTENTION_REGISTRY,
        dispatch=dispatch_attention,
        unsupported=unsupported,
        declines=fwd_declines(spec),
        check=lambda result: _band_refusal(spec, result),
        selected=lambda result: _fwd_selected(result, spec_total_q),
    )


def supports_fwd(
    spec: AttentionSpec | RequestDoc,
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
    spec: AttentionSpec | RequestDoc,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    unsupported: Sequence[str] = (),
    directions: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """``{"fwd": ..., "bwd": ...}``: :func:`explain_fwd` / :func:`explain_bwd`
    of the selected directions (all by default). Selection preserves the
    original spec, so forward still emits LSE when its owner has backward."""
    return {
        d: _EXPLAIN[d](spec, arch=arch, num_cus=num_cus, unsupported=unsupported)
        for d in wanted_directions(spec, directions)
    }


def supports(
    spec: AttentionSpec | RequestDoc,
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
