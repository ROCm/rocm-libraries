# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Graph-only reconstruction of the vendored backward and varlen pytest items."""

from math import sqrt
from pathlib import Path

import torch

from hipdnn_sdpa import EngineDeclined
from hipdnn_sdpa._graph import build
from hipdnn_sdpa._problem import backward_problem, forward_problem

__all__ = ["build_cases"]


def _pair(value):
    return (value, value) if isinstance(value, int) else value


def _scale(value, qk_width):
    if value == "l1":
        return 1.0 / qk_width
    if value == "l2":
        return 1.0 / sqrt(qk_width)
    return float(value)


def _graphs(
    q,
    k,
    v,
    o,
    stats,
    *,
    scale,
    causal,
    dropout_p=0.0,
    backward=None,
    bias=None,
    dbias=None,
    varlen=None,
):
    """Translate exactly as the shim does, including declines before a graph exists.

    Backward is described independently of forward: a forward engine decline can
    still feed a reference result to an applicable backward engine.
    """
    from aotriton_flash import _dense_mask_and_bias, _dropout, _mask

    # Seed and offset values do not shape the graph. Use the same one-element
    # UINT64 operands the shim views as INT64 and passes to the SDPA adapter.
    philox = (
        torch.empty((1,), dtype=torch.uint64, device="meta") if dropout_p > 0 else None
    )
    dropout = _dropout(dropout_p, philox, philox, 0)
    cases = []
    for direction in (("fwd", "bwd") if backward is not None else ("fwd",)):
        try:
            if varlen is None:
                mask, graph_bias = _dense_mask_and_bias(causal, direction, q, k, bias)
            else:
                mask, graph_bias = _mask(causal, direction), bias
            if direction == "fwd":
                problem = forward_problem(
                    q, k, v, o, stats, scale, graph_bias, mask, dropout, varlen
                )
            else:
                do, dq, dk, dv = backward
                problem = backward_problem(
                    q,
                    k,
                    v,
                    o,
                    do,
                    stats,
                    dq,
                    dk,
                    dv,
                    scale,
                    dbias,
                    graph_bias,
                    mask,
                    dropout,
                    varlen,
                )
        except EngineDeclined as exc:
            cases.append((direction, None, "adapter-declined", exc.reason))
        else:
            graph, _ = build(problem)
            cases.append((direction, graph, "", ""))
    return cases


def _dense(
    batch,
    heads,
    width,
    sq,
    sk,
    dtype,
    causal,
    sm_scale,
    mode,
    *,
    matrix=False,
    dbias=False,
    flip=False,
    dropout_p=0.0,
    backward=False,
    core_layout=False,
    dout_like_o=False,
):
    from _common_test import BHSD, StorageLayout, alloc_with_layout, cdiv
    from aotriton_flash import _dense_stats
    from attn_torch_function import AttentionExtraArgs, _alloc_like, _alloc_output
    from hipdnn_aotriton_plugin import bwd_shapes, output_layouts, storage_layout_for

    outer = bwd_shapes(batch, heads, sq, sk)
    qk, vo = _pair(width)
    prime = core_layout and (qk % 8 != 0 or vo % 8 != 0)
    if isinstance(flip, StorageLayout):
        layout = flip  # Explicit round-robin layouts win in every mode.
    elif core_layout and mode != "aotriton":
        layout = storage_layout_for(mode, flip, outer)
    else:
        transpose = flip if isinstance(flip, tuple) else (1, 2) if flip else None
        layout = StorageLayout.from_storage_flip(transpose) if transpose else None

    def alloc(role, extent, pad=False):
        perm = BHSD if layout is None else layout[role]
        pitch = 8 * cdiv(extent, 8) if pad else extent
        return alloc_with_layout(
            outer[role] + (pitch,), perm, dtype=dtype, device="meta"
        )[..., :extent]

    q, k, v = alloc("q", qk, prime), alloc("k", qk, prime), alloc("v", vo, prime)
    bias = alloc("b", sk, core_layout) if matrix else None
    if isinstance(flip, StorageLayout) or (core_layout and mode != "aotriton"):
        outputs = layout.outputs()
    elif mode != "aotriton":
        outputs = output_layouts(mode, q, k, v, bias)
    else:
        outputs = None
    ext = AttentionExtraArgs(output_layouts=outputs)
    o = _alloc_output(
        "o",
        outer["o"] + (vo,),
        dtype=dtype,
        device="meta",
        attn_extra_args=ext,
        narrow_to=vo if prime else None,
        like=None,
    )
    stats = _dense_stats(
        torch.empty((batch * q.shape[1], sq), dtype=torch.float32, device="meta"), q
    )
    args = None
    db = None
    if backward:
        # Generic core backward allocates dO itself, including 8-wide slack.
        # Analytic symmetry uses *_like(O), while common mistakes allocates BHSD dO.
        do = torch.empty_like(o) if dout_like_o else alloc("dout", vo, prime)
        dq = _alloc_like(q, "dq", ext, qk if prime else None)
        dk = _alloc_like(k, "dk", ext, qk if prime else None)
        dv = _alloc_like(v, "dv", ext, vo if prime else None)
        args = (do, dq, dk, dv)
        db = _alloc_like(bias, "db", ext, sk) if dbias else None
    return _graphs(
        q,
        k,
        v,
        o,
        stats,
        scale=_scale(sm_scale, qk),
        causal=causal,
        dropout_p=dropout_p,
        backward=args,
        bias=bias,
        dbias=db,
    )


_CORE_BWD = {
    "test_fast",
    "test_prime_hdim",
    "test_memory_layouts",
    "test_nonpositive_sm_scale",
    "test_principal_diagonal",
    "test_principal_diagonal_fa_windows",
}


def _backward_cases(name, params, mode):
    from _common_test import fa_window_to_aotriton, pd_causal
    from aotriton_flash import CausalType

    if name in _CORE_BWD or name == "test_sm_scale_magnitude":
        batch, heads, width = (params[k] for k in ("BATCH", "N_HEADS", "D_HEAD"))
        sq, sk, dtype = (params[k] for k in ("seqlen_q", "seqlen_k", "dtype"))
        if name == "test_principal_diagonal":
            causal = pd_causal(params["window"], params["principal_diagonal"])
        elif name == "test_principal_diagonal_fa_windows":
            window = fa_window_to_aotriton(*params["fa_window"], sq)
            assert window is not None
            causal = pd_causal(window, 1)
        else:
            causal = params["causal"]
        bias_kind = params.get("bias_type")
        if bias_kind not in (None, "matrix", "matrix,nograd"):
            raise ValueError(f"unmodeled bias type {bias_kind!r}")
        core = name in _CORE_BWD
        return _dense(
            batch,
            heads,
            width,
            sq,
            sk,
            dtype,
            causal,
            params.get("sm_scale", "l1"),
            mode,
            matrix=bias_kind is not None,
            dbias=bias_kind == "matrix",
            flip=params.get("storage_flip", False),
            dropout_p=params.get("dropout_p", 0.0),
            core_layout=core,
            backward=core,
        )
    if name == "test_large_bf16_nan_values":
        return _dense(1, 1, params["D_HEAD"], 1, 1, torch.bfloat16, False, 0.125, mode)
    if name == "test_logsumexp_scaling":
        return _dense(1, 1, 16, 16, 16, params["dtype"], False, "l2", mode)
    if name == "test_matrix_bias_fwd_bwd_symmetry":
        return _dense(
            1,
            1,
            16,
            1,
            1,
            params["dtype"],
            False,
            "l2",
            mode,
            matrix=True,
            backward=True,
            dout_like_o=True,
        )
    if name == "test_nonpositive_scale_symmetry":
        return _dense(
            1,
            1,
            16,
            params["seqlen_q"],
            params["seqlen_k"],
            params["dtype"],
            False,
            params["sm_scale"],
            mode,
            matrix=True,
            dbias=True,
            backward=True,
            dout_like_o=True,
        )
    if name == "test_bottom_right_fully_masked_rows":
        # Its four repetitions differ only in data, not graph metadata.
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        batch = max(1, (props.multi_processor_count * 4) // 16)
        return _dense(
            batch, 16, 64, 320, 64, torch.float16, CausalType.BOTTOM_RIGHT, "l2", mode
        )
    if name == "test_common_mistakes":
        from _core_test_common_mistakes import _common_mistakes_case

        sq, sk, _, causal, sm_scale = _common_mistakes_case(params["case"])
        return _dense(
            2, 3, 128, sq, sk, params["dtype"], causal, sm_scale, mode, backward=True
        )
    raise ValueError(f"unmodeled test_backward.py case {name!r}")


def build_cases(item, mode):
    """Return (direction, graph, classification, reason) rows for a pytest item.

    Unexpected items or construction errors propagate to the audit's error
    handler; lack of a recipe must never count as engine support or no operation.
    """
    from aotriton_layout import LAYOUT_MODES

    if mode not in LAYOUT_MODES:
        raise ValueError(f"unknown layout mode {mode!r}")
    filename = Path(item.path).name
    name = item.originalname
    callspec = getattr(item, "callspec", None)
    params = {} if callspec is None else callspec.params
    if filename == "test_backward.py":
        return _backward_cases(name, params, mode)
    if filename == "test_varlen.py":
        from applicability_varlen import build_varlen_cases

        return build_varlen_cases(item.module, name, params)
    raise ValueError(f"unmodeled backward test file {filename!r}")
