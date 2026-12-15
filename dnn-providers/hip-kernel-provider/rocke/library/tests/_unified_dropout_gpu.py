# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GPU checks of dropout the per-arch unified tiled 2D numeric tests share, on a
paged cache with ragged sequences.

Each case names the body it covers and fails if dispatch moves it to another.

* The mask bit for bit (:func:`check_mask`): with V = identity (every
  ``kv_len <= head_size``) the output element ``O[t, h, j]`` is non-zero iff
  key ``j`` of that row is visible and kept.
* O against the FP64 ``sdpa_reference`` with the oracle mask and
  ``1 / (1 - p)``, and LSE bit for bit against the dropout-off launch of the
  same kernel: LSE stays pre-dropout (:func:`check_output_and_lse`).
* The explicit mask (``dropout_mask``, :func:`check_explicit_mask`): O against
  the reference with the same mask and scale, LSE bit for bit against the
  mask-off launch. Cases vary the mask's values, broadcast and row stride, the
  band and the scale's form; the cases themselves live in the per-arch files.
* An additive bias with either form (:func:`check_bias_with_dropout`): the bias
  is added before the softmax and dropout drops P after it.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import NamedTuple

import numpy as np
from kernels.common import attention_unified as au
from kernels.common._attention_dropout import DROPOUT_MASK_DTYPE
from rocke.numeric import storage
from rocke.numeric.compare import tolerance_excess
from rocke.numeric.philox_dropout import dropout_scale
from rocke.numeric.sdpa_reference import sdpa_reference
from rocke.runtime.device_array import DeviceArray, host_values

from ._attention_paged_reference import encode_half
from ._attention_unified_support import paged_cache, random_half
from ._attention_tolerance import LSE_TOLERANCE, attention_tolerance
from ._dense_dropout_gpu import (
    assert_mask_bit_exact,
    dropout_args,
    explicit_mask,
    keep_mask,
    scale_arg,
)
from ._dense_numeric_gpu import assert_close, filled

HQ, HKV, BLOCK = 8, 2, 16


class Case(NamedTuple):
    name: str
    q_lens: tuple
    kv_lens: tuple
    causal: bool
    dtype: str
    head_size: int
    body: str
    p: float
    form: str
    compile_backend: str | None = None


class MaskCase(NamedTuple):
    """An explicit-mask case. ``kind`` is :func:`explicit_mask`'s (0/1 or real
    values); ``broadcast`` gives the mask a sequence and/or head extent of 1
    (stride 0); ``row_pad`` elements of padding follow each mask row (query
    stride ``max_seqlen_k + row_pad``); ``scale_form`` passes the scale by value
    or in device memory. The band is the problem's (``right_bound`` 0 = causal,
    ``sliding_window`` 0 = none), bottom-right; every query row must see a key
    (the LSE comparison takes no ``-inf``)."""

    name: str
    q_lens: tuple
    kv_lens: tuple
    dtype: str
    head_size: int
    body: str
    kind: str
    scale_form: str
    broadcast: tuple = (False, False)
    right_bound: int = -1
    sliding_window: int = 0
    row_pad: int = 0
    compile_backend: str | None = None


#: The explicit mask's scale: not 1, so a kernel that drops it fails.
MASK_SCALE = 1.25


def _band(case) -> dict:
    """The problem's band fields of a case."""
    if isinstance(case, MaskCase):
        return dict(right_bound=case.right_bound, sliding_window=case.sliding_window)
    return dict(right_bound=0 if case.causal else -1)


class _Inputs(NamedTuple):
    problem: au.UnifiedAttentionProblem
    q: np.ndarray  # [T, Hq, D], rounded to the dtype
    k: np.ndarray  # packed [Tk, Hkv, D]
    v: np.ndarray
    arrays: dict


def _inputs(case, *, identity: bool, seed: int = 0, **flags) -> _Inputs:
    """The launch inputs of ``case``; ``flags`` turn dropout or the mask on."""
    rng = np.random.default_rng(seed)
    d, cap = case.head_size, max(case.kv_lens)
    # Half-scale Q and K keep every kept probability well above zero.
    q = random_half(rng, (sum(case.q_lens), HQ, d), case.dtype) * 0.5
    k = random_half(rng, (len(case.kv_lens), HKV, cap, d), case.dtype) * 0.5
    if identity:
        v = np.zeros_like(k)
        v[..., :cap, :] = np.eye(cap, d)[None, None]
    else:
        v = random_half(rng, k.shape, case.dtype)
    # No NaN pages past a sequence's end: the last 32-key tile still reads the
    # block-table entry past the last 16-key page (unbounded page id).
    k_pages, table = paged_cache(k, BLOCK, case.dtype)
    v_pages, _ = paged_cache(v, BLOCK, case.dtype)
    problem = au.UnifiedAttentionProblem(
        total_q=q.shape[0],
        num_seqs=len(case.q_lens),
        num_query_heads=HQ,
        num_kv_heads=HKV,
        head_size=d,
        block_size=BLOCK,
        max_seqlen_q=max(case.q_lens),
        max_seqlen_k=cap,
        dtype=case.dtype,
        num_kv_blocks=k_pages.shape[0],
        emit_lse=True,
        compile_backend=case.compile_backend,
        **_band(case),
        **flags,
    )
    arrays = {
        "q": DeviceArray(encode_half(q, case.dtype), case.dtype),
        "k": k_pages,
        "v": v_pages,
        "cu_seqlens_q": DeviceArray(
            np.array([0, *itertools.accumulate(case.q_lens)], np.int32)
        ),
        "seqused_k": DeviceArray(np.array(case.kv_lens, np.int32)),
        "block_table": DeviceArray(table),
    }
    packed = [
        np.concatenate(
            [x[s, :, :n].transpose(1, 0, 2) for s, n in enumerate(case.kv_lens)]
        )
        for x in (k, v)
    ]
    return _Inputs(problem, q, *packed, arrays)


def _run(inputs: _Inputs, problem, case, **dropout) -> tuple:
    out = filled(inputs.q.shape, case.dtype)
    lse = filled((problem.total_q, HQ, 1), "fp32")
    au.run_unified_attention_torch(
        problem=problem,
        **inputs.arrays,
        out=out,
        softmax_scale=case.head_size**-0.5,
        softcap=0.0,
        lse=lse,
        **dropout,
    )
    return out, lse


def _keep(case: Case, problem):
    return keep_mask(
        problem.num_seqs, HQ, problem.max_seqlen_q, problem.max_seqlen_k, case.p
    )


def body_of(spec) -> str:
    """The tiled 2D body of ``spec``, in the names the cases use."""
    if spec.use_mfma_32x32 or getattr(spec, "use_mfma_32x32x8", False):
        return "t32ring" if getattr(spec, "use_k_sliced_ring", False) else "t32"
    if spec.use_register_pv:
        return "regpv_d256" if spec.head_size == 256 else "regpv"
    return "plds"


def _check_body(case, problem, arch: str) -> None:
    got = body_of(au._tiled_spec_from_problem(problem, arch))
    assert got == case.body, f"{case.name} dispatches to {got}"


def check_mask(case: Case, arch: str) -> None:
    inputs = _inputs(case, identity=True, dropout=True)
    _check_body(case, inputs.problem, arch)
    out, _ = _run(inputs, inputs.problem, case, **dropout_args(case.form, case.p))
    keep = _keep(case, inputs.problem)
    expected = np.zeros(inputs.q.shape, bool)
    starts = itertools.accumulate((0, *case.q_lens))
    for s, (start, ql, kl) in enumerate(zip(starts, case.q_lens, case.kv_lens)):
        # keep[s, h, i, j] -> O[start + i, h, j]; keys past kv_len give 0, and
        # bottom-right causal hides key j from query i when j > i + kl - ql.
        rows = keep[s, :, :ql, :kl].copy()
        if case.causal:
            i, j = np.ogrid[:ql, :kl]
            rows &= (j <= i + (kl - ql))[None]
        expected[start : start + ql, :, :kl] = rows.transpose(1, 0, 2)
    assert case.head_size >= max(case.kv_lens)
    assert_mask_bit_exact(out, expected, case.name)


def _check_o_and_lse(
    case, inputs, dropout, off_flag, ref_kwargs, *, finite_lse=False
) -> None:
    """O against ``sdpa_reference(**ref_kwargs)``, LSE against its LSE and equal
    bit for bit to the launch with ``off_flag`` off."""
    problem = inputs.problem
    out, lse = _run(inputs, problem, case, **dropout)
    # Auto routing sends the long dropout-off rows to split-KV, whose LSE differs
    # by a few ulp; on the same tiled 2D kernel LSE must not change at all.
    off = dataclasses.replace(problem, **{off_flag: False})
    _, lse_off = _run(inputs, off, case, backend="tiled")
    offsets = [list(itertools.accumulate((0, *n))) for n in (case.q_lens, case.kv_lens)]
    ref, ref_lse = sdpa_reference(
        inputs.q,
        inputs.k,
        inputs.v,
        q_offsets=offsets[0],
        kv_offsets=offsets[1],
        **ref_kwargs,
    )
    assert_close(out, ref, attention_tolerance(case.dtype), case.name)
    if finite_lse:
        # A keyless row's LSE is -inf, which assert_close takes for a mismatch.
        assert np.isfinite(ref_lse).all(), f"{case.name}: a query row sees no key"
    got, off_lse = (host_values(x).reshape(-1, HQ) for x in (lse, lse_off))
    assert_close(got, ref_lse, LSE_TOLERANCE, f"{case.name}: LSE")
    np.testing.assert_array_equal(got, off_lse)


def check_output_and_lse(case: Case, arch: str) -> None:
    inputs = _inputs(case, identity=False, seed=1, dropout=True)
    _check_body(case, inputs.problem, arch)
    _check_o_and_lse(
        case,
        inputs,
        dropout_args(case.form, case.p),
        "dropout",
        dict(
            causal_bottom_right=case.causal,
            dropout_mask=_keep(case, inputs.problem),
            dropout_scale=dropout_scale(case.p),
        ),
    )


def _mask_inputs(case: MaskCase, problem) -> tuple:
    """The device mask of ``case`` and the values it stores, ``[seqs|1, Hq|1,
    max_seqlen_q, max_seqlen_k]``."""
    rng = np.random.default_rng(3)
    sq, sk = problem.max_seqlen_q, problem.max_seqlen_k
    lead = (
        1 if case.broadcast[0] else problem.num_seqs,
        1 if case.broadcast[1] else HQ,
        sq,
    )
    encoded = storage.encode(
        explicit_mask(rng, (*lead, sk + case.row_pad), case.kind), DROPOUT_MASK_DTYPE
    )
    # A narrower shape views each row's first max_seqlen_k elements.
    mask = DeviceArray(encoded, DROPOUT_MASK_DTYPE, shape=(*lead, sk))
    stored = storage.decode(encoded, DROPOUT_MASK_DTYPE).astype(np.float64)
    return mask, stored[..., :sk]


def check_explicit_mask(case: MaskCase, arch: str) -> None:
    inputs = _inputs(case, identity=False, seed=2, dropout_mask=True)
    _check_body(case, inputs.problem, arch)
    mask, stored = _mask_inputs(case, inputs.problem)
    scale = scale_arg(MASK_SCALE, case.scale_form)
    _check_o_and_lse(
        case,
        inputs,
        dict(dropout_mask=mask, dropout_scale=scale),
        "dropout_mask",
        # The problem's window W keeps W keys up to the diagonal: the reference's
        # left bound W - 1.
        dict(
            left_bound=case.sliding_window - 1 if case.sliding_window else -1,
            right_bound=case.right_bound,
            top_left=False,
            dropout_mask=stored,
            dropout_scale=MASK_SCALE,
        ),
        finite_lse=True,
    )


def check_bias_with_dropout(case: Case, arch: str, *, explicit: bool, bcast_head: bool):
    """O against the reference with an fp32 bias (one head row shared by every
    head when ``bcast_head``) and dropout (the Philox mask of ``case``, or with
    ``explicit`` a real-valued mask tensor), LSE against the reference's and equal
    bit for bit to the bias launch without dropout. Both the bias and the dropout
    must move O past the tolerance, so a kernel that dropped either would fail."""
    flag = "dropout_mask" if explicit else "dropout"
    inputs = _inputs(
        case, identity=False, seed=4, use_additive_bias=True, **{flag: True}
    )
    problem = inputs.problem
    _check_body(case, problem, arch)
    sq, sk = problem.max_seqlen_q, problem.max_seqlen_k
    heads = 1 if bcast_head else HQ
    bias = (
        2 * np.random.default_rng(5).standard_normal((problem.num_seqs, heads, sq, sk))
    ).astype(np.float32)
    bias_args = dict(
        additive_bias=DeviceArray(bias),
        additive_bias_batch_stride=heads * sq * sk,
        additive_bias_head_stride=0 if bcast_head else sq * sk,
        additive_bias_sq_stride=sk,
    )
    if explicit:
        mask_case = MaskCase(
            case.name,
            case.q_lens,
            case.kv_lens,
            case.dtype,
            case.head_size,
            case.body,
            "real",
            case.form,
        )
        mask, stored = _mask_inputs(mask_case, problem)
        dropout = dict(
            dropout_mask=mask, dropout_scale=scale_arg(MASK_SCALE, case.form)
        )
        ref_drop = dict(dropout_mask=stored, dropout_scale=MASK_SCALE)
    else:
        dropout = dropout_args(case.form, case.p)
        ref_drop = dict(
            dropout_mask=_keep(case, problem), dropout_scale=dropout_scale(case.p)
        )
    out, lse = _run(inputs, problem, case, **bias_args, **dropout)
    off = dataclasses.replace(problem, **{flag: False})
    _, lse_off = _run(inputs, off, case, backend="tiled", **bias_args)
    offsets = [list(itertools.accumulate((0, *n))) for n in (case.q_lens, case.kv_lens)]

    def reference(with_bias=True, with_dropout=True):
        return sdpa_reference(
            inputs.q,
            inputs.k,
            inputs.v,
            q_offsets=offsets[0],
            kv_offsets=offsets[1],
            causal_bottom_right=case.causal,
            bias=bias.astype(np.float64) if with_bias else None,
            **(ref_drop if with_dropout else {}),
        )

    ref, ref_lse = reference()
    tol = attention_tolerance(case.dtype)
    assert_close(out, ref, tol, case.name)
    got, off_lse = (host_values(x).reshape(-1, HQ) for x in (lse, lse_off))
    assert_close(got, ref_lse, LSE_TOLERANCE, f"{case.name}: LSE")
    np.testing.assert_array_equal(got, off_lse)
    for what, other in (
        ("bias", reference(with_bias=False)[0]),
        ("dropout", reference(with_dropout=False)[0]),
    ):
        moved = tolerance_excess(host_values(out), other, tol)
        assert moved > 5, f"{case.name}: the {what} moved O only {moved:.3g} bounds"
