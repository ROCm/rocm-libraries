# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric lane for ALiBi in the gfx942 / gfx950 dense kernels.

Drives ``run_attention_dense_torch`` of the arch the GPU reports, on ``DeviceArray``
operands (no torch), and checks O and LSE against ``rocke.numeric.sdpa_reference``
with the ALiBi term as an explicit bias (hipDNN semantics: ``slope * (k - q)``).

    HIP_VISIBLE_DEVICES=0 python -m pytest -m gpu tests/test_attention_dense_alibi_numeric.py

Set ``ROCKE_REQUIRE_GFX942=1`` or ``ROCKE_REQUIRE_GFX950=1`` to fail instead of skip
without that arch.
"""

from __future__ import annotations

import numpy as np
import pytest
from rocke.numeric.sdpa_reference import alibi_bias, alibi_slopes, sdpa_reference
from rocke.tests.gpu import current_device_arch_in

from ._attention_tolerance import LSE_TOLERANCE, OUTPUT_ATOL, attention_tolerance
from ._dense_numeric_gpu import assert_close, filled, fp8_kv, operand, upload, values

# Each distinct kernel compiles once per process (the runner's cache), so the tests
# that pass the same kernel-selecting parameters share a CI shard.
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.rocke_shard_group(
        "dtype", "head_size", "heads", "causal", "persistent", "mode"
    ),
]


def _arch():
    return current_device_arch_in(("gfx942", "gfx950"), subject="the dense ALiBi lane")


def _kernel_module(arch):
    if arch == "gfx942":
        from kernels.gfx942 import attention_dense as mod

        return mod, mod.Gfx942AttentionDenseSpec
    from kernels.gfx950 import attention_dense as mod

    return mod, mod.Gfx950AttentionDenseSpec


def _run_case(
    *,
    dtype="fp16",
    head_size=128,
    heads=(8, 8),
    batch=1,
    sq=512,
    skv=512,
    causal=True,
    bottom_right=False,
    window=0,
    right_bound=0,
    external=False,
    slopes=None,
    lse=True,
    seed=0,
    use_fp8_kv=False,
    sinks=False,
    **spec_over,
):
    """Run one case; return (out, lse, ref_out, ref_lse) as float64 numpy, with
    out [B, Sq, Hq, D] and lse [B, Hq, Sq]. ``use_fp8_kv`` stores K/V as fp8 with
    per-tensor scales; the reference attends over the same dequantized K/V, so
    only kernel error is measured."""
    arch = _arch()
    mod, spec_cls = _kernel_module(arch)
    hq, hkv = heads
    if use_fp8_kv:
        spec_over["kv_storage_dtype"] = "fp8e4m3"
    if right_bound:
        spec_over["right_bound"] = right_bound
    if lse:
        spec_over["emit_lse"] = True
    if sinks:
        spec_over["use_sinks"] = True
    spec = spec_cls(
        batch=batch,
        seqlen_q=sq,
        seqlen_kv=skv,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=head_size,
        dtype=dtype,
        causal=causal,
        causal_bottom_right=bottom_right,
        sliding_window=window,
        use_alibi=True,
        **spec_over,
    )
    ok, why = mod.supports_attention_dense(spec, arch=arch)
    if not ok:
        pytest.skip(f"{arch} does not support this case: {why}")
    rng = np.random.default_rng(seed)
    q = operand(rng, (batch, sq, hq, head_size), dtype)
    k = operand(rng, (batch, skv, hkv, head_size), dtype)
    v = operand(rng, (batch, skv, hkv, head_size), dtype)
    k_run, v_run, k_ref, v_ref, fp8_kwargs = k, v, values(k), values(v), {}
    if use_fp8_kv:
        # The target sets how the bytes decode: FNUZ on gfx942, OCP on gfx950.
        encoding = "fnuz" if arch == "gfx942" else "ocp"
        k_run, k_scale, k_ref = fp8_kv(k_ref, dtype, encoding=encoding)
        v_run, v_scale, v_ref = fp8_kv(v_ref, dtype, encoding=encoding)
        fp8_kwargs = {"k_scale": k_scale, "v_scale": v_scale}
    sink_t = operand(rng, (hq,), dtype) if sinks else None
    out = filled(q.shape, dtype)
    lse_t = filled((batch, hq, sq, 1), "fp32") if lse else None
    if external:
        slopes_np = np.asarray(slopes, dtype=np.float64)
        slopes_t = upload(slopes_np, "fp32")
    else:
        slopes_np = alibi_slopes(hq)
        slopes_t = None
    scale = head_size**-0.5
    mod.run_attention_dense_torch(
        spec=spec,
        q=q,
        k=k_run,
        v=v_run,
        out=out,
        scale=scale,
        arch=arch,
        lse=lse_t,
        alibi_slopes=slopes_t,
        sinks=sink_t,
        **fp8_kwargs,
    )
    ref_o, ref_lse = sdpa_reference(
        values(q).transpose(0, 2, 1, 3),
        k_ref.transpose(0, 2, 1, 3),
        v_ref.transpose(0, 2, 1, 3),
        scale=scale,
        bias=alibi_bias(np.float32(slopes_np), sq, skv),
        left_bound=window - 1 if window else None,
        right_bound=right_bound if causal else None,
        top_left=not bottom_right,
        # Score units, no positional term (SEM-022).
        sinks=None if sink_t is None else values(sink_t),
    )
    lse_np = values(lse_t)[..., 0] if lse else None
    return values(out), lse_np, ref_o.transpose(0, 2, 1, 3), ref_lse


def _assert_output(out, ref, dtype):
    assert_close(out, ref, attention_tolerance(dtype))
    assert np.abs(out - ref).max() < OUTPUT_ATOL[dtype]


def _check(case, dtype, *, lse=True):
    out, lse_v, ref_o, ref_lse = case
    _assert_output(out, ref_o, dtype)
    if lse:
        assert_close(lse_v, ref_lse, LSE_TOLERANCE)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("heads", [(8, 8), (12, 4)], ids=["mha", "gqa"])
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
def test_builtin_slopes(dtype, head_size, heads, causal):
    _check(
        _run_case(dtype=dtype, head_size=head_size, heads=heads, causal=causal),
        dtype,
    )


@pytest.mark.parametrize("hq", [6, 40])
def test_non_power_of_two_heads(hq):
    _check(_run_case(heads=(hq, hq // 2), causal=False), "fp16")


def test_external_slopes():
    rng = np.random.default_rng(3)
    slopes = rng.uniform(0.01, 0.5, size=8)
    _check(_run_case(external=True, slopes=slopes), "fp16")


@pytest.mark.parametrize(
    "sq,skv", [(512, 1024), (1024, 512)], ids=["sq_lt_skv", "sq_gt_skv"]
)
def test_top_left_cross_length(sq, skv):
    # sq > skv: the rows past the last key see every key; the causal anchor is not clamped
    # to the last key (each row anchors at its own diagonal), see _attention_alibi.
    _check(_run_case(sq=sq, skv=skv, heads=(8, 2)), "bf16")


def test_bottom_right():
    # No LSE: off the top-left diagonal it is undefined (see _attention_alibi).
    case = _run_case(sq=256, skv=512, bottom_right=True, heads=(12, 4), lse=False)
    _check(case, "bf16", lse=False)


def test_batch():
    _check(_run_case(batch=2, heads=(8, 2), causal=False), "fp16")


def test_sliding_window():
    _check(_run_case(sq=1024, skv=1024, window=128), "fp16")


def _check_keyless(case, first, dtype, lse=True):
    """Rows from ``first`` on see no key: exactly 0 (LSE -inf); the rows before
    them match the reference."""
    out, lse_v, ref_o, ref_lse = case
    assert not np.any(out[:, first:]), f"rows >= {first} see no key but are not 0"
    _assert_output(out[:, :first], ref_o[:, :first], dtype)
    if lse:
        assert np.isneginf(lse_v[:, :, first:]).all()
        assert_close(lse_v[:, :, :first], ref_lse[:, :, :first], LSE_TOLERANCE)


@pytest.mark.parametrize(
    "window,lse,persistent",
    [
        pytest.param(w, lse, p, id=f"{w}-{'lse' if lse else 'no_lse'}-{pid}")
        for w in (128, 64)
        for lse in (False, True)
        for p, pid in ((False, "grid"), (True, "persistent"))
        if not (w == 128 and lse)
    ],
)
def test_sliding_window_keyless_rows(window, lse, persistent):
    # Sq > Skv + W - 1: rows from Skv + W - 1 on see no key and must be exactly 0
    # (LSE -inf), with the ALiBi term on the rows before them. W 64 puts the first
    # keyless row mid-block.
    sq, skv = 1024, 256
    case = _run_case(
        sq=sq, skv=skv, window=window, heads=(8, 2), lse=lse, persistent=persistent
    )
    _check_keyless(case, skv + window - 1, "fp16", lse)


def test_band_right_bound():
    if _arch() == "gfx942":
        pytest.skip("gfx942 dense has no right_bound")
    _check(_run_case(sq=512, skv=512, window=128, right_bound=64), "fp16")


def test_kv_segments():
    _check(_run_case(sq=256, skv=2048, lse=False, kv_segments=4), "fp16", lse=False)


def test_long_noncausal_precision():
    # The steepest slope at 4 heads is 2**-2, so the far key's term is about -2048.
    _check(_run_case(sq=256, skv=8192, heads=(4, 4), causal=False), "fp16")


@pytest.mark.parametrize("mode", ["pre_qk", "post_qk"])
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
@pytest.mark.parametrize("persistent", [False, True], ids=["grid", "persistent"])
def test_modes(mode, head_size, causal, persistent):
    # Every mode on every body, not only each family's default
    # (pre_qk_invariant: test_pre_qk_invariant, on more shapes).
    case = _run_case(
        dtype="bf16",
        head_size=head_size,
        heads=(8, 2),
        causal=causal,
        persistent=persistent,
        alibi_mode=mode,
    )
    _check(case, "bf16")


# Under top-left causal a row never reaches the far keys, so the long shapes
# (the far keys' precision) run full-attention only.
_LONG = [dict(sq=1024, skv=4096), dict(sq=256, skv=8192)]


@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize(
    "causal,shape",
    [
        pytest.param(c, sh, id=f"{'causal' if c else 'full'}-{sh}")
        for c in (True, False)
        for sh in [dict(), *_LONG, dict(sq=1024, skv=512)]
        if not (c and sh in _LONG)
    ],
)
@pytest.mark.parametrize("persistent", [False, True], ids=["grid", "persistent"])
def test_pre_qk_invariant(head_size, causal, shape, persistent):
    # The long rows check that the split into a column seed and a wave offset
    # keeps the far keys' precision; Sq > Skv puts whole sub-blocks past every
    # row's anchor (unclamped offsets).
    case = _run_case(
        dtype="bf16",
        head_size=head_size,
        heads=(8, 2),
        causal=causal,
        persistent=persistent,
        alibi_mode="pre_qk_invariant",
        **shape,
    )
    _check(case, "bf16")


@pytest.mark.parametrize("mode", ["pre_qk", "post_qk", "pre_qk_invariant"])
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("persistent", [False, True], ids=["grid", "persistent"])
def test_modes_window_keyless(mode, head_size, persistent):
    # A window unfolds the scale on the gfx950 persistent body, so the modes
    # take other paths there; Sq > Skv + W - 1 adds rows without keys, where the
    # sentinel must absorb pre_qk_invariant's positive offsets.
    sq, skv, window = 1024, 256, 128
    case = _run_case(
        dtype="bf16",
        head_size=head_size,
        heads=(8, 2),
        sq=sq,
        skv=skv,
        window=window,
        persistent=persistent,
        alibi_mode=mode,
    )
    _check_keyless(case, skv + window - 1, "bf16")


@pytest.mark.parametrize(
    "over",
    [
        {},
        dict(window=128),
        dict(persistent=True),
        dict(sq=512, skv=384),
        dict(head_size=64),
    ],
    ids=["causal", "window", "persistent", "sq_gt_skv", "d64"],
)
def test_sinks(over):
    # Top-left causal anchors each row at its query, so the sink competes with
    # the exact slope * (k - q) scores (other masks are refused). sq_gt_skv keeps
    # the nearest key's term above ln(fp32's smallest normal), about -87: past
    # it every key weight is an fp32 subnormal, which the kernel flushes, and the
    # bf16 bound assumes bf16's finer subnormal step.
    kw = dict(dtype="bf16", heads=(8, 2), sinks=True)
    kw.update(over)
    _check(_run_case(**kw), "bf16")


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
@pytest.mark.parametrize("head_size", [64, 128])
def test_fp8_kv(dtype, causal, head_size):
    # fp8 K/V dequantizes in the loader; the ALiBi bias still rides the QK MFMA.
    kw = {}
    if _arch() == "gfx942":
        # The fp8 loader cannot fill the transposed V tile gfx942 defaults to at D128.
        kw["use_cfvst"] = False
    _check(
        _run_case(
            dtype=dtype,
            heads=(12, 4),
            head_size=head_size,
            causal=causal,
            use_fp8_kv=True,
            **kw,
        ),
        dtype,
    )


@pytest.mark.parametrize("mode", ["pre_qk", "post_qk", "pre_qk_invariant"])
@pytest.mark.parametrize("lse", [True, False], ids=["lse", "nolse"])
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
def test_wide_dma(mode, lse, causal):
    # Dispatch serves ALiBi on the wide-DMA body, whose K/V staging differs
    # from the narrow persistent body's.
    current_device_arch_in(("gfx950",), subject="wide LDS DMA")
    case = _run_case(
        dtype="bf16",
        heads=(8, 2),
        sq=256,
        skv=512,
        causal=causal,
        lse=lse,
        persistent=True,
        wide_lds_dma=True,
        alibi_mode=mode,
    )
    _check(case, "bf16", lse=lse)
