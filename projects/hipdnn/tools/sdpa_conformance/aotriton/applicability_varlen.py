# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Varlen allocation recipes for the graph-only backward audit."""

import numpy as np
import torch

from applicability_bwd import _graphs, _pair, _scale


def _varlen_graphs(
    suite,
    heads,
    width,
    seqlens_q,
    seqlens_k,
    causal,
    sm_scale,
    dtype,
    kind,
    *,
    lse_layouts=("HT",),
    dropout_p=0.0,
    backward=True,
    analytic=False,
):
    from aotriton_flash import _packed_operand, _packed_qkv, _varlen, _varlen_stats

    def i32(values):
        # The shim reads the slot maximum from these small CPU position tables.
        return torch.as_tensor(values, dtype=torch.int32, device="cpu")

    def cumulative(lengths):
        return i32(np.r_[0, np.cumsum(lengths)])

    lens_q, lens_k = seqlens_q, seqlens_k
    pos_q, pos_k = None, None
    if kind in suite.SLOTTED_TYPES:
        lens_q, pads_q = seqlens_q
        lens_k, pads_k = seqlens_k
        pos_q, pos_k = cumulative(lens_q + pads_q), cumulative(lens_k + pads_k)
    info_q, info_k = cumulative(lens_q), cumulative(lens_k)
    if kind == "seqused":
        assert not np.any(pads_q), "seqused requires compact Q"
        info_k, pos_q = i32(lens_k), None

    padded = kind == "padded"
    max_sq, max_sk = int(max(lens_q)), int(max(lens_k))
    qk, vo = _pair(width)
    if analytic:
        # The analytic fixture creates contiguous BHSD even in packed modes.
        tokens = max_sq if padded else int(np.sum(seqlens_q))
        batch = len(lens_q) if padded else 1
        q = torch.empty((batch, heads, tokens, qk), dtype=dtype, device="meta")
        k, v = torch.empty_like(q), torch.empty_like(q)
    else:
        rng_tensor = suite.VARLEN_FACTORY[kind]._rng_varlen_tensor
        q = rng_tensor(heads, seqlens_q, qk, dtype, "meta")
        k = rng_tensor(heads, seqlens_k, qk, dtype, "meta")
        v = rng_tensor(heads, seqlens_k, vo, dtype, "meta")
    varlen = _varlen(kind, info_q, info_k, max_sq, max_sk, pos_q, pos_k, q, k)

    # The vendor allocates O BHSD. Match the runtime shim's layout adaptation,
    # including the packed Stats view.
    batch, _, tokens, _ = q.shape
    o = torch.empty((batch, heads, tokens, vo), dtype=dtype, device="meta")
    grads = tuple(torch.empty_like(t) for t in (o, q, k, v)) if backward else None
    q, k, v = _packed_qkv(q, k, v, varlen)
    o = _packed_operand(o, varlen.pos_q)
    if grads is not None:
        grads = tuple(
            _packed_operand(t, positions)
            for t, positions in zip(
                grads, (varlen.pos_q, varlen.pos_q, varlen.pos_kv, varlen.pos_kv)
            )
        )
    cases = []
    for lse_layout in lse_layouts:
        if lse_layout == "HT":
            lse_shape = (batch * heads, tokens)
        elif lse_layout == "TH":
            lse_shape = (batch * tokens, heads)
        else:
            raise ValueError(f"unmodeled LSE layout {lse_layout!r}")
        stats = _varlen_stats(
            torch.empty(lse_shape, dtype=torch.float32, device="meta"),
            q,
            padded,
            lse_layout,
        )
        stats = _packed_operand(stats, varlen.pos_q)
        cases.extend(
            _graphs(
                q,
                k,
                v,
                o,
                stats,
                scale=_scale(sm_scale, qk),
                causal=causal,
                dropout_p=dropout_p,
                backward=grads,
                varlen=varlen,
            )
        )
    return cases


def _random_lengths(suite, seed, count, kind, causal, *, seqused=False):
    # Use a local RandomState, matching the suite's np.random.seed + choice
    # exactly without changing the worker's global NumPy RNG state.
    rng = np.random.RandomState(seed)
    q = rng.choice(suite.POSSIBLE_SEQLEN, count)
    if seqused and causal is True:
        k = np.maximum(1, q // 2)
    else:
        k = q if causal is True else rng.choice(suite.POSSIBLE_SEQLEN, count)
    if seqused:
        pads_k = 1 + rng.choice(suite.POSSIBLE_PADLEN, count)
        return np.array([q, np.zeros_like(pads_k)]), np.array([k, pads_k])
    if kind in suite.SLOTTED_TYPES:
        pads_q = rng.choice(suite.POSSIBLE_PADLEN, count)
        pads_k = pads_q if causal is True else rng.choice(suite.POSSIBLE_PADLEN, count)
        return np.array([q, pads_q]), np.array([k, pads_k])
    return q, k


def build_varlen_cases(suite, name, params):
    from _common_test import fa_window_to_aotriton, pd_causal

    if name == "test_op_bwd":
        kind, causal = params["varlen_type"], params["causal"]
        q, k = _random_lengths(suite, 8139, params["n_seqlen"], kind, causal)
        return _varlen_graphs(
            suite,
            params["N_HEADS"],
            params["D_HEAD"],
            q,
            k,
            causal,
            params["sm_scale"],
            params["dtype"],
            kind,
            lse_layouts=(params["lse_layout"],),
            dropout_p=params["dropout_p"],
        )
    if name == "test_seqused_k":
        causal = params["causal"]
        q, k = _random_lengths(
            suite, 4177, params["n_seqlen"], "seqused", causal, seqused=True
        )
        return _varlen_graphs(
            suite, 3, 64, q, k, causal, "l1", torch.float16, "seqused"
        )
    if name in {
        "test_varlen_principal_diagonal",
        "test_varlen_principal_diagonal_fa_windows",
        "test_varlen_principal_diagonal_chunked_prefill",
    }:
        kind = params["varlen_type"]
        q, k = suite.PD_VARLEN_SEQLENS_Q, suite.PD_VARLEN_SEQLENS_K
        if name == "test_varlen_principal_diagonal":
            causal = pd_causal(params["window"], params["principal_diagonal"])
        elif name == "test_varlen_principal_diagonal_fa_windows":
            window = fa_window_to_aotriton(*params["fa_window"], int(max(q)))
            assert window is not None
            causal = pd_causal(window, 1)
        else:
            q = np.array([16, 16, 1, 1, 32, 5])
            k = np.array([100, 48, 57, 200, 32, 5])
            causal = pd_causal(params["window"], 1)
        q, k = suite._pd_varlen_lengths(kind, q, k)
        return _varlen_graphs(
            suite,
            params["N_HEADS"],
            params["D_HEAD"],
            q,
            k,
            causal,
            "l1",
            params.get("dtype", torch.float16),
            kind,
        )
    if name == "test_principal_diagonal_fa_translation":
        return [("fwd", None, "no-hipdnn", "CPU-only mask translation assertion")]
    if name == "test_nonpositive_sm_scale_varlen":
        q, k = np.array([17, 1, 67, 128, 31]), np.array([31, 17, 64, 129, 2])
        return _varlen_graphs(
            suite, 3, 64, q, k, False, params["sm_scale"], torch.float16, "padded"
        )
    if name == "test_lse_layout_th_is_ht_transposed":
        kind = params["varlen_type"]
        q, k = _random_lengths(suite, 9137, 4, kind, False)
        return _varlen_graphs(
            suite,
            3,
            64,
            q,
            k,
            False,
            "l1",
            torch.float16,
            kind,
            lse_layouts=("HT", "TH"),
            backward=False,
        )
    if name == "test_logsumexp_layout":
        kind = params["varlen_type"]
        q = np.array(suite.LAYOUT_SEQLENS)
        if kind in suite.SLOTTED_TYPES:
            q = np.array([q, suite.LAYOUT_PADLENS])
        return _varlen_graphs(
            suite,
            len(suite.HEAD_SCALES),
            64,
            q,
            q,
            False,
            "l2",
            torch.float16,
            kind,
            lse_layouts=(params["lse_layout"],),
            backward=False,
            analytic=True,
        )
    raise ValueError(f"unmodeled test_varlen.py case {name!r}")
