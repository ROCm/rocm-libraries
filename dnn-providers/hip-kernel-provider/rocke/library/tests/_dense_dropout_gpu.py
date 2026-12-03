# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GPU checks of dropout the per-arch dense numeric tests share.

* The mask bit for bit: with V = identity (Skv == D) the output element
  ``O[b, i, h, j]`` is non-zero iff key ``j`` of row ``(b, h, i)`` is visible and
  kept (:func:`assert_mask_bit_exact`).
* O against ``dense_reference`` with the oracle mask and ``1 / (1 - p)``, and LSE
  equal bit for bit to the dropout-off launch: LSE stays pre-dropout
  (:func:`check_output_and_lse`).
* Paged against contiguous, bit for bit (:func:`check_paged`).
* The explicit mask (``dropout_mask=True``): O against the reference with the
  same mask and scale, LSE equal to the mask-off launch
  (:func:`check_explicit_mask`); paged through :func:`check_paged`.

Each takes the arch's ``run_attention_dense_torch`` and a shipped spec with
``dropout=True`` (or ``dropout_mask=True``).
"""

from __future__ import annotations

import dataclasses

import numpy as np
from rocke.numeric.compare import Tolerance
from kernels.common._attention_dropout import DROPOUT_MASK_DTYPE
from rocke.numeric.philox_dropout import dropout_scale, philox_keep_mask
from rocke.runtime.device_array import DeviceArray, host_values
from rocke.tests.ieee_compare import same_bits

from ._dense_numeric_gpu import (
    assert_close,
    dense_reference,
    filled,
    guarded,
    operand,
    upload,
    values,
)

# High seed bits set, and an offset whose low word wraps inside every problem
# below: both halves of the 64-bit seed and counter reach the kernel.
SEED = 0xDEADBEEF_F00DCAFE
OFFSET = (1 << 32) - 37

#: How seed and offset reach the kernel: by value, from device memory, or one each.
FORMS = ("value", "device", "mixed")


def _device_i64(value: int) -> DeviceArray:
    signed = value - (1 << 64) if value >= 1 << 63 else value
    return DeviceArray(np.array([signed], dtype=np.int64), "i64")


def dropout_args(form: str, p: float, *, seed=SEED, offset=OFFSET) -> dict:
    """The ``run_attention_dense_torch`` dropout keywords in ``form``."""
    by_device = {
        "value": (False, False),
        "device": (True, True),
        "mixed": (True, False),
    }
    seed_dev, offset_dev = by_device[form]
    return {
        "dropout_seed": _device_i64(seed) if seed_dev else seed,
        "dropout_offset": _device_i64(offset) if offset_dev else offset,
        "dropout_p": p,
    }


def explicit_mask(rng, shape, kind: str) -> np.ndarray:
    """A host mask of ``shape``: ``"binary"`` 0/1 (keep rate 0.7) or ``"real"``
    values in [0, 2), which the kernel must multiply in, not test for zero."""
    if kind == "binary":
        host = (rng.random(shape) < 0.7).astype(np.float64)
    else:
        host = rng.uniform(0.0, 2.0, shape)
    return host


def scale_arg(scale: float, scale_form: str):
    """The explicit-mask scale by value or as a one-element device array."""
    if scale_form == "device":
        return DeviceArray(np.array([scale], dtype=np.float32), "fp32")
    return scale


def mask_args(host_mask, scale: float, scale_form: str) -> dict:
    """The ``run_attention_dense_torch`` explicit-mask keywords; the scale by
    value or from device memory (``scale_form``)."""
    return {
        "dropout_mask": upload(host_mask, DROPOUT_MASK_DTYPE),
        "dropout_scale": scale_arg(scale, scale_form),
    }


def keep_mask(batch, num_heads, max_sq, max_sk, p, *, seed=SEED, offset=OFFSET):
    """The oracle's keep mask ``[B, Hq, max_sq, max_sk]`` (bool)."""
    return philox_keep_mask(batch, num_heads, max_sq, max_sk, p, seed, offset)


def scores_inputs(rng, q_shape, k_shape, dtype):
    """Q and K at half scale: every ``exp(S - m)`` of a visible key stays well
    inside the dtype's range, so a kept probability never rounds to zero."""
    return operand(rng, q_shape, dtype, scale=0.5), operand(
        rng, k_shape, dtype, scale=0.5
    )


def identity_v(lead: tuple, num_kv_heads: int, d: int, dtype: str, kv_lens=None):
    """V whose key ``j`` of each sequence is the unit row ``e_j``.

    ``lead`` is ``(B,)`` for ``[B, Skv = d, Hkv, d]``; for packed
    ``[T, Hkv, d]`` pass ``kv_lens`` (each at most ``d``) instead.
    """
    eye = np.eye(d)
    if kv_lens is None:
        host = np.broadcast_to(eye[None, :, None, :], (lead[0], d, num_kv_heads, d))
    else:
        host = np.concatenate(
            [np.broadcast_to(eye[:n, None, :], (n, num_kv_heads, d)) for n in kv_lens]
        )
    return upload(np.ascontiguousarray(host), dtype)


def assert_mask_bit_exact(out, expected, what: str) -> None:
    """``out != 0`` equals ``expected`` (same layout as ``out``)."""
    got = values(out) != 0
    bad = np.argwhere(got != expected)
    assert bad.size == 0, (
        f"{what}: {len(bad)} of {expected.size} mask bits differ, first at {tuple(bad[0])}"
        f" (kernel {'keeps' if got[tuple(bad[0])] else 'drops'})"
    )


def dense_identity_expectation(keep, causal: bool):
    """Expected ``O != 0`` ``[B, Sq, Hq, D]`` of a V = identity launch (Skv == D)."""
    sq, sk = keep.shape[2:]
    visible = np.tril(np.ones((sq, sk), bool)) if causal else np.ones((sq, sk), bool)
    return (keep & visible).transpose(0, 2, 1, 3)


def check_mask(run_dense, spec, *, form: str, p: float = 0.5) -> None:
    """Mask bit for bit on a V = identity launch of ``spec`` (``seqlen_kv == head_size``)."""
    b, sq, hq, hkv, d = (
        spec.batch,
        spec.seqlen_q,
        spec.num_query_heads,
        spec.num_kv_heads,
        spec.head_size,
    )
    assert spec.seqlen_kv == d, "V = identity needs seqlen_kv == head_size"
    rng = np.random.default_rng(0)
    q, k = scores_inputs(rng, (b, sq, hq, d), (b, d, hkv, d), spec.dtype)
    v = identity_v((b,), hkv, d, spec.dtype)
    out = filled(q.shape, spec.dtype)
    run_dense(spec=spec, q=q, k=k, v=v, out=out, scale=d**-0.5, **dropout_args(form, p))
    expected = dense_identity_expectation(keep_mask(b, hq, sq, d, p), spec.causal)
    assert_mask_bit_exact(out, expected, spec.kernel_name())


def _kept_tolerance(tol: Tolerance, p: float) -> Tolerance:
    """The kept probabilities are scaled by ``1 / (1 - p)``, so the output's
    absolute rounding grows with them."""
    return _scaled_tolerance(tol, 1.0 / (1.0 - p))


def _check_o_and_lse(run_dense, spec, *, seed, drop_for, off_flag, tol, label):
    """O against the reference, LSE equal to the launch with ``off_flag`` off.

    ``drop_for(rng)`` runs after the operands are drawn and returns the dropout
    keywords of the launch, the reference's mask and scale, and the largest
    factor P is multiplied by (the absolute tolerance grows with it).
    """
    b, sq, sk, hq, hkv, d = (
        spec.batch,
        spec.seqlen_q,
        spec.seqlen_kv,
        spec.num_query_heads,
        spec.num_kv_heads,
        spec.head_size,
    )
    rng = np.random.default_rng(seed)
    q, k = scores_inputs(rng, (b, sq, hq, d), (b, sk, hkv, d), spec.dtype)
    v = operand(rng, (b, sk, hkv, d), spec.dtype)
    drop, ref_mask, ref_scale, factor = drop_for(rng)
    scale = d**-0.5
    lse, lse_off = (guarded((b, hq, sq, 1), "fp32", 12345.0) for _ in range(2))
    out = filled(q.shape, spec.dtype)
    common = dict(q=q, k=k, v=v, scale=scale)
    run_dense(spec=spec, out=out, lse=lse, **common, **drop)
    off = dataclasses.replace(spec, **{off_flag: False})
    run_dense(spec=off, out=filled(q.shape, spec.dtype), lse=lse_off, **common)
    ref, _ = dense_reference(
        q, k, v, scale, causal=spec.causal, dropout=(ref_mask, ref_scale)
    )
    assert_close(out, ref, _scaled_tolerance(tol, factor), spec.kernel_name())
    assert same_bits(
        host_values(lse), host_values(lse_off)
    ), f"{spec.kernel_name()}: LSE differs from the {label} launch"


def check_output_and_lse(
    run_dense, spec, *, form: str, p: float, tol: Tolerance
) -> None:
    """O against the reference with the oracle mask; LSE equal to dropout off.

    ``spec`` has ``emit_lse``; ``tol`` is the dropout-off tolerance, its absolute part
    scaled here by ``1 / (1 - p)`` as the kept probabilities are.
    """

    def drop_for(_rng):
        keep = keep_mask(
            spec.batch, spec.num_query_heads, spec.seqlen_q, spec.seqlen_kv, p
        )
        return dropout_args(form, p), keep, dropout_scale(p), 1.0 / (1.0 - p)

    _check_o_and_lse(
        run_dense,
        spec,
        seed=1,
        drop_for=drop_for,
        off_flag="dropout",
        tol=tol,
        label="dropout-off",
    )


def _scaled_tolerance(tol: Tolerance, factor: float) -> Tolerance:
    """Output rounding grows with the largest factor P is multiplied by."""
    return dataclasses.replace(tol, atol=tol.atol * max(factor, 1.0))


def check_explicit_mask(
    run_dense,
    spec,
    *,
    kind: str,
    scale_form: str,
    tol: Tolerance,
    broadcast: tuple[bool, bool] = (False, False),
    drop_scale: float = 1.25,
) -> None:
    """O against the reference with the mask, LSE equal to the mask-off launch.

    ``spec`` has ``dropout_mask`` and ``emit_lse``; ``broadcast`` gives the mask
    a batch and/or head extent of 1. ``tol`` is the dropout-off tolerance, its
    absolute part scaled here by the largest mask value times the scale.
    """

    def drop_for(rng):
        b, hq = spec.batch, spec.num_query_heads
        shape = (
            1 if broadcast[0] else b,
            1 if broadcast[1] else hq,
            spec.seqlen_q,
            spec.seqlen_kv,
        )
        drop = mask_args(explicit_mask(rng, shape, kind), drop_scale, scale_form)
        # The reference reads the mask as stored (the dtype's rounding).
        stored = values(drop["dropout_mask"])
        full = np.broadcast_to(stored, (b, hq, spec.seqlen_q, spec.seqlen_kv))
        return drop, full, drop_scale, float(stored.max()) * drop_scale

    _check_o_and_lse(
        run_dense,
        spec,
        seed=4,
        drop_for=drop_for,
        off_flag="dropout_mask",
        tol=tol,
        label="mask-off",
    )


def check_paged(
    run_dense,
    paged_spec,
    contiguous_spec,
    *,
    form: str,
    p: float,
    tol: Tolerance,
    explicit: bool = False,
):
    """A paged launch equals its contiguous twin bit for bit (logical key positions
    feed the counter, or index the mask with ``explicit``), and the twin matches
    the reference. With ``explicit`` the specs have ``dropout_mask``: a real
    mask, scale ``1 / (1 - p)`` passed in ``form`` (``"value"`` or ``"device"``)."""
    from ._dense_numeric_gpu import paged_cache, same_values

    sq, sk, hq, hkv, d = (
        paged_spec.seqlen_q,
        paged_spec.seqlen_kv,
        paged_spec.num_query_heads,
        paged_spec.num_kv_heads,
        paged_spec.head_size,
    )
    rng = np.random.default_rng(2)
    q, k = scores_inputs(rng, (1, sq, hq, d), (1, sk, hkv, d), paged_spec.dtype)
    v = operand(rng, (1, sk, hkv, d), paged_spec.dtype)
    k_cache, v_cache, block_tables, kv_lens = paged_cache(
        rng, k, v, paged_spec.block_size
    )
    paged_spec = dataclasses.replace(paged_spec, num_kv_blocks=k_cache.shape[0])
    scale = d**-0.5
    if explicit:
        host = explicit_mask(rng, (1, hq, sq, sk), "real")
        drop = mask_args(host, dropout_scale(p), form)
        mask = values(drop["dropout_mask"])
        drop_factor = float(mask.max())
    else:
        drop = dropout_args(form, p)
        mask = keep_mask(1, hq, sq, sk, p)
        drop_factor = 1.0
    out = filled(q.shape, q.dtype)
    run_dense(spec=contiguous_spec, q=q, k=k, v=v, out=out, scale=scale, **drop)
    paged_out = filled(q.shape, q.dtype)
    run_dense(
        spec=paged_spec,
        q=q,
        k=k_cache,
        v=v_cache,
        out=paged_out,
        scale=scale,
        block_tables=block_tables,
        kv_lens=kv_lens,
        **drop,
    )
    assert same_values(
        paged_out, out
    ), f"{paged_spec.kernel_name()}: paged != contiguous"
    ref, _ = dense_reference(
        q, k, v, scale, causal=True, dropout=(mask, dropout_scale(p))
    )
    tol = _scaled_tolerance(_kept_tolerance(tol, p), drop_factor)
    assert_close(out, ref, tol, contiguous_spec.kernel_name())
