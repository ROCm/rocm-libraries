# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Non-paged input admission for the existing tiled split-KV decode kernels.

Two request forms reach these kernels: ``kv_layout='strided'`` with Q/O
``[B,Hq,D]`` and K/V logical ``[B,Hkv,S,D]`` views, and single-row
``layout='dense'`` (contiguous BSHD or BHSD tensors, the dense ABI), whose K/V
are valid strided views of the same cache.
"""

from __future__ import annotations

import math

from kernels.common.attention_unified import (
    UnifiedAttentionProblem,
    _explicit_path_supported,
    _strided_3d_specs_from_problem,
    tiled_3d_signatures,
    _validate_strided_3d_spec,
)
from rocke.dispatch.core import Capability, KernelCandidate, ShapeRange, TorchBinding

from .common import (
    AttentionMaskType,
    AttentionTuningSpec,
    FAMILY,
    _parse_attention_mask_type,
    attention_problem,
    _request_errors,
    _selector_matches,
)


# Top-left causal is a band this decode kernel does not compute yet (AICK-4754).
_TOP_LEFT_REFUSAL = (
    "NOT_YET_IMPLEMENTED: strided decode computes only the causal bottom-right band "
    "(AICK-4754)"
)


def _dense_layout(req) -> bool:
    layout = req.layout.strip().lower() if isinstance(req.layout, str) else ""
    return layout == "dense"


def _dense_as_strided(request, tensors):
    """Dense-ABI decode arrays as the strided runner's views and metadata.

    Q/O ``[B,1,Hq,D]`` (or ``[B,Hq,1,D]``) become ``[B,Hq,D]`` views, K/V
    become logical ``[B,Hkv,S,D]`` views of the caller's storage, and every
    sequence takes one query row and ``seqlen_k`` keys. The views and the
    metadata arrays are of the caller's kind (torch tensors or ``DeviceArray``).
    """
    import numpy as np
    from rocke.runtime.device_array import array_info, device_values, strided_view

    from .bindings import _dense_axis_order, _shape

    required = {"q", "k", "v", "out"}
    if missing := required - tensors.keys():
        raise ValueError("missing attention tensors: " + ", ".join(sorted(missing)))
    if unknown := tensors.keys() - required - {"problem"}:
        raise ValueError(
            "unsupported dense decode tensors: " + ", ".join(sorted(unknown))
        )
    q, k, v, out = (tensors[name] for name in ("q", "k", "v", "out"))
    _, _, order = _dense_axis_order(request, q)
    if _shape(out, "out") != _shape(q, "q"):
        raise ValueError("dense decode out must have the shape of q")
    batch, heads, dim = int(request.batch), int(request.nhead_q), int(request.hdim_q)
    kv_shape = (int(request.seqlen_k), int(request.nhead_k), dim)
    if order == "bhsd":
        kv_shape = (kv_shape[1], kv_shape[0], dim)
    for name, tensor in (("k", k), ("v", v)):
        if _shape(tensor, name) != (batch, *kv_shape):
            raise ValueError(
                f"{name} must have {order.upper()} shape {(batch, *kv_shape)}, "
                f"got {_shape(tensor, name)}"
            )
    for name, tensor in (("q", q), ("out", out)):
        if not array_info(tensor).is_contiguous():
            raise ValueError(f"dense decode {name} must be contiguous")

    def bhsd_view(tensor):
        if order == "bhsd":
            return tensor
        info = array_info(tensor)
        b, s, h, d = info.shape
        sb, ss, sh, sd = info.strides
        return strided_view(tensor, (b, h, s, d), (sb, sh, ss, sd))

    rows = (batch, heads, dim)
    adapted = {
        "q": strided_view(q, rows, (heads * dim, dim, 1)),
        "out": strided_view(out, rows, (heads * dim, dim, 1)),
        "k": bhsd_view(k),
        "v": bhsd_view(v),
        "cu_seqlens_q": device_values(np.arange(batch + 1, dtype=np.int32), like=q),
        "seqused_k": device_values(
            np.full(batch, int(request.seqlen_k), np.int32), like=q
        ),
    }
    if "problem" in tensors:
        adapted["problem"] = tensors["problem"]
    return adapted


def make_candidate() -> KernelCandidate:
    def support(req):
        errors = _request_errors(req)
        if errors:
            return False, "; ".join(errors)
        if req.kv_layout != "strided" and not _dense_layout(req):
            return False, "requires non-paged strided KV or layout='dense' input"
        if (
            _parse_attention_mask_type(req.mask_type)
            == AttentionMaskType.TOP_LEFT_CAUSAL
        ):
            return False, _TOP_LEFT_REFUSAL
        if req.tuning_id not in ("auto", "strided"):
            return False, "unknown strided decode tuning_id"
        if req.tuning_knobs:
            return False, "strided decode does not accept tuning_knobs"
        ok, why = _selector_matches(req, candidate)
        if not ok:
            return ok, why
        # Head size and GQA ratio are the kernel's call: defer to the same gate
        # the strided runner applies, so dispatch admits what the kernel admits.
        problem = attention_problem(req)
        # The strided spec bakes the bottom-right causal band only (it takes no
        # ``causal_top_left`` / ``right_bound``), so a top-left diagonal reached
        # through NO_MASK / SLIDING_WINDOW + right_bound=0 is refused as well.
        if problem.causal_top_left or problem.right_bound != 0:
            return False, _TOP_LEFT_REFUSAL
        ok, why = _explicit_path_supported(problem, None, "3d", req.arch.lower())
        if not ok:
            return False, why
        try:
            _strided_3d_specs_from_problem(problem, arch=req.arch.lower())
        except ValueError as exc:
            return False, str(exc)
        return True, "supported"

    def select(req):
        ok, why = candidate.admits(req)
        if not ok:
            raise ValueError(why)
        spec, reduce = _strided_3d_specs_from_problem(
            attention_problem(req), arch=req.arch.lower()
        )
        return AttentionTuningSpec(
            path="3d",
            arch=req.arch.lower(),
            builder_kind="tiled_3d",
            compile_backend="llvm",
            candidate_name=candidate.name,
            tuning_id="strided",
            kernel_spec=spec,
            reduce_spec=reduce,
        )

    def bind(request, spec, tensors, *, softmax_scale=None, stream=0):
        from kernels.common.attention_unified import (
            Attention3DExecution,
            run_unified_attention_torch,
        )
        from .bindings import validate_tuning_attention_contract

        ok, why = candidate.admits(request)
        if not ok:
            raise ValueError(why)
        if _dense_layout(request):
            tensors = _dense_as_strided(request, tensors)
        problem = tensors.get("problem")
        if problem is None:
            problem = attention_problem(request)
        if not isinstance(problem, UnifiedAttentionProblem):
            raise TypeError(
                "tensors['problem'] must be a UnifiedAttentionProblem, got "
                f"{type(problem).__name__}"
            )
        validate_tuning_attention_contract(request, problem, spec)
        if problem.sliding_window != request.sliding_window:
            raise ValueError("request sliding_window disagrees with problem")
        if (
            problem.softcap
            or problem.use_sinks
            or problem.use_alibi
            or problem.use_qq_bias
        ):
            raise ValueError(
                "strided decode binding does not support softcap, sinks or bias"
            )
        _validate_strided_3d_spec(problem, spec)
        required = {"q", "k", "v", "out", "cu_seqlens_q", "seqused_k"}
        if missing := required - tensors.keys():
            raise ValueError("missing attention tensors: " + ", ".join(sorted(missing)))
        if unknown := tensors.keys() - required - {"problem", "block_table"}:
            raise ValueError(
                "unsupported strided decode tensors: " + ", ".join(sorted(unknown))
            )
        if tensors.get("block_table") is not None:
            raise ValueError("strided decode does not take a block table")
        if softmax_scale is None:
            softmax_scale = 1 / math.sqrt(problem.head_size)

        execution = Attention3DExecution()

        def launch(*, softmax_scale=softmax_scale, stream=stream):
            return run_unified_attention_torch(
                problem=problem,
                q=tensors["q"],
                k=tensors["k"],
                v=tensors["v"],
                out=tensors["out"],
                cu_seqlens_q=tensors["cu_seqlens_q"],
                seqused_k=tensors["seqused_k"],
                block_table=None,
                softmax_scale=float(softmax_scale),
                softcap=0.0,
                stream=int(stream),
                backend="3d",
                kv_layout="strided",
                tuning_spec=spec,
                execution=execution,
            )

        # TorchBinding's platform ABI stays unchanged. Explicit lifecycle is
        # exposed on the callable for long-lived library bindings.
        launch.close = execution.close
        launch.execution = execution
        return TorchBinding(
            launch=launch, grid=spec.launch_grid(problem), block=spec.launch_block()
        )

    candidate = KernelCandidate(
        name="attention_strided_decode",
        family=FAMILY,
        algorithm="strided_decode",
        spec_id="strided_decode",
        # v2: the head counts and the sliding window became kernargs.
        abi_version="rocke-attention-strided-kv/v2",
        priority=20,
        capability=Capability(
            arches=("gfx942", "gfx950"),
            dtypes=("fp16", "bf16"),
            shapes=(
                ShapeRange("seqlen_q", allowed=(1,)),
                ShapeRange("kv_block_size", allowed=(16, 32, 64)),
            ),
            supports_features=frozenset(
                {
                    "strided_kv",
                    "layout_dense",
                    "layout_bhsd",
                    "causal",
                    "causal_bottom_right",
                    "sliding_window",
                }
            ),
        ),
        _supports=support,
        select_spec=select,
        sweep_space=lambda req: (select(req),) if candidate.admits(req)[0] else (),
        build=lambda spec, arch: spec.build(arch),
        signature=lambda spec: tiled_3d_signatures(
            spec.arch, spec.kernel_spec.dtype, strided_kv=True
        )[0],
        grid=lambda spec, req: spec.launch_grid(attention_problem(req)),
        block=lambda spec: spec.launch_block(),
        bind_torch=bind,
    )
    return candidate


def register(route, execution) -> None:
    candidate = make_candidate()
    route.register(candidate)
    execution.register(candidate)
