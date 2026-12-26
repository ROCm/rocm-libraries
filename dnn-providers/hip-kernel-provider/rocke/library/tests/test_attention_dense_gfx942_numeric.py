# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric lane for the gfx942 dense flash-attn kernel.

Drives the PUBLIC entry point ``run_attention_dense_torch`` end-to-end on a real
gfx942 GPU with device arrays (no torch) and checks every element against the float64
``rocke.numeric.sdpa_reference`` oracle (sinks, bands and LSE included), computed
from exactly the values stored on the device, for both the default and the
persistent grid. This is the committed, CI-collectable form of the acceptance
criterion's "functional GPU-numeric bench, both variants, vs an fp32 SDPA oracle".

Specs come from the gfx942 DISPATCH factory, never hand-rolled (see :func:`_spec`),
so every row compiles the binary that actually ships rather than one that differs
from it by an untracked tuning default.

Every test is marked ``gpu`` and gated on the current device's arch
(``rocke.tests.gpu.current_device_arch_in``), so it is a graceful skip on a CPU CI
box and only executes on a gfx942 runner. Select it with ``run_all.py --gpu`` (or
``pytest -m gpu``); the default CPU lane excludes it via ``-m "not gpu"``. Run
standalone:

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_attention_dense_gfx942_numeric.py
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from kernels.gfx942.attention_dense import (
    _as_gfx942_spec,
    run_attention_dense_torch,
    supports_attention_dense,
)
from rocke.numeric import storage
from rocke.numeric.compare import max_abs_error, within_tolerance
from rocke.runtime.device_array import DeviceArray, host_values
from rocke.tests.gpu import current_device_arch_in
from rocke.tests.host_arrays import HostArray
from rocke.tests.ieee_compare import same_bits

from ._attention_tolerance import LSE_TOLERANCE, attention_tolerance
from ._dense_numeric_gpu import (
    Alias,
    assert_close,
    check_one_single_sequence_kernel_serves_two_caches,
    check_paged_matches_dense,
    dense_reference,
    filled,
    first_tile_max,
    fp8_kv,
    guard_intact,
    guarded,
    operand,
    run_dispatched_paged,
    same_values,
    upload,
    values,
    window64_analytic_lse,
)
from ._dense_paged_varlen_inputs import (
    PagedI64Numeric,
    PagedVarlenNumeric,
    check_i64_matches_i32,
    check_paged_varlen,
    single_sequence_paged_spec,
)


@pytest.fixture
def _gfx942_gpu():
    """Skip unless the current GPU is gfx942 (the ISA target, so every gfx942 board
    qualifies whatever its marketing name)."""
    current_device_arch_in(("gfx942",), subject="the gfx942 dense kernel")


requires_gfx942_gpu = pytest.mark.usefixtures("_gfx942_gpu")

# (dtype, head_size, num_query_heads, num_kv_heads, persistent, causal) -- a compact
# cohort spanning both dtypes, D64/D128, GQA + MHA, causal + non-causal, and both grid
# variants. Sq is fixed at 512 (a 256 multiple so the persistent grid-stride has >1
# q-block of work). The last two rows cover the fp16-D128 swizzle default grid on the
# paths dispatch actually ships but the base rows miss: MHA, and non-causal.
_COHORT = [
    ("fp16", 128, 16, 4, False, True),  # flagship default (causal)
    ("fp16", 128, 16, 4, True, True),  # flagship persistent
    ("bf16", 128, 16, 4, True, True),  # bf16 D128 persistent (the VGPR-starved config)
    # bf16 D128 default: the plain-exp2 arm -- the one config default_use_exp2_fast
    # turns off, and it does so on the grid, at every seqlen.
    ("bf16", 128, 16, 4, False, True),
    ("fp16", 64, 16, 16, False, True),  # D64 MHA default
    ("bf16", 64, 16, 4, True, True),  # D64 bf16 persistent (the wpe=4 config)
    ("fp16", 128, 16, 16, False, True),  # fp16 D128 MHA default -- swizzle path, MHA
    ("fp16", 128, 16, 4, False, False),  # fp16 D128 non-causal default -- swizzle path
]

# (dtype, head_size, num_query_heads, num_kv_heads, persistent, sliding_window, scale)
# -- STANDALONE sliding-window (no sinks; SWA-sink is _SWA_SINK_COHORT below). All
# rows are causal (sliding_window > 0 requires causal). Window is a multiple of the
# shipped block_n (64): 128, 256. Covers both dtypes, D64/D128, and BOTH grid
# variants -- the persistent rows exercise the per-work-item start_tile prune that the
# default grid does not. ``scale`` None is the default 1/sqrt(D); the two scale-1.0
# rows run the window mask on fp32 scores scaled after the QK MFMA, one per grid.
_SWA_COHORT = [
    ("bf16", 128, 16, 4, False, 128, None),
    ("bf16", 128, 16, 4, True, 128, None),
    ("fp16", 128, 16, 4, False, 256, None),
    ("fp16", 128, 16, 4, True, 256, None),
    ("bf16", 64, 16, 4, False, 128, None),
    ("bf16", 64, 16, 4, True, 128, None),
    ("bf16", 128, 16, 4, False, 128, 1.0),
    ("bf16", 64, 16, 4, True, 128, 1.0),
    # W well past block_m: non-empty mask-free middle phase of the band loop.
    ("bf16", 128, 16, 4, False, 512, None),
    ("fp16", 128, 16, 4, True, 512, None),
]

# (dtype, head_size, num_query_heads, num_kv_heads, persistent, causal): full-sink
# cohort. Both dtypes, D64/D128, GQA + MHA, both grids, and non-causal on both grids.
_SINK_COHORT = [
    ("fp16", 128, 16, 4, False, True),
    ("fp16", 128, 16, 4, True, True),
    ("bf16", 128, 16, 4, False, True),
    ("bf16", 128, 16, 4, True, True),
    ("fp16", 64, 16, 16, False, True),
    ("bf16", 64, 16, 4, True, True),
    ("fp16", 128, 16, 4, False, False),
    ("bf16", 128, 16, 4, False, False),
    ("bf16", 128, 16, 4, True, False),
]

# SWA-sink: the standalone SWA rows with sinks on, scale column included.
_SWA_SINK_COHORT = _SWA_COHORT

# (head_size, dtype, persistent, scale) for test_dense_non_default_scale: every D128
# combination, plus bf16 D64 at the larger scale on both grids. D64 has its own K
# layout and, for bf16, its own waves-per-eu; the scaling line is shared.
_NON_DEFAULT_SCALE_ROWS = [
    (128, dtype, persistent, scale)
    for scale in (0.5, 1.0)
    for dtype in ("bf16", "fp16")
    for persistent in (False, True)
] + [(64, "bf16", False, 1.0), (64, "bf16", True, 1.0)]


def _spec(
    dtype,
    d,
    hq,
    hkv,
    persistent,
    *,
    causal=True,
    batch=1,
    sq=512,
    sk=None,
    sliding_window=0,
    use_sinks=False,
    persist_decode="auto",
    bottom_right=False,
    kv_block_size=0,
    block_m=None,
    use_fp8=False,
    emit_lse=False,
):
    """The SHIPPED gfx942 dense spec for a cohort row, built through the dispatch
    candidate (``gfx942_dense`` via ``dispatch.attention``) rather than hand-rolled.

    Hand-rolling the spec silently pins every tuned lever to the shared (gfx950)
    dataclass default, so the lane would assert on configs that do not ship. The
    concrete one this cohort hit: ``waves_per_eu``. Dispatch resolves it from the
    kernel's own policy (``_tuned_waves_per_eu``), which returns 4 for bf16/D64 --
    the row ``_COHORT`` above labels "the wpe=4 config" -- while the dataclass default
    is 2. That is not a cosmetic difference: ``waves_per_eu`` is emitted as the
    ``amdgpu-waves-per-eu`` attribute, changes register allocation, and is tagged into
    ``gfx942_kernel_name`` as ``wpe{N}``, so wpe2 and wpe4 are DIFFERENT binaries.
    ``num_persistent`` was likewise hard-coded to 304 beside a dispatch constant that
    already resolves to 304 -- left at the candidate default here so dispatch
    supplies the gfx942 CU count itself and the two cannot drift apart.

    Deriving the spec from the factory (the pattern
    ``test_attention_dense_gfx942_golden.py::mk_dispatch`` uses for its D64 cases)
    also means a future gfx942 tuning change is picked up here with no edit.

    Only the ``persistent`` knob is set rather than left at the default: the cohort
    asserts BOTH grid variants at one fixed Sq, where the default picks one. Every
    other lever -- block_n, the D64 K row-group pad, ragged -- is whatever the
    shipped path folds in. ``persist_decode`` stays "auto" unless a test pins one
    order to hold it fixed across shapes "auto" would resolve differently; a pinned
    order is set on the spec, since the knob refuses one that restates "auto".

    Pinning the persistent grid also pins ``kv_segments=1``: the KV-segment split
    runs on the default grid only, and dispatch picks one (dropping persistent) for
    short bottom-right chunks, so the persistent pin alone would ask for a
    combination dispatch never produces.

    ``block_m`` pins the query-tile height knob; ``None`` leaves the tile (and with it
    ``block_n``) to dispatch, which picks it from the shape and the window.

    With ``kv_block_size`` and one top-left sequence it is the single-sequence paged
    body, which dispatch does not build (``dense_paged_fields``): the dispatched
    spec with ``varlen`` off.
    """
    # Imported lazily, mirroring the golden sibling: keeps module import (and hence
    # CPU collection of this gpu-marked file) independent of the dispatch package.
    from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

    knobs = (
        {"persistent": True, "kv_segments": 1} if persistent else {"persistent": False}
    )
    single_paged = bool(kv_block_size) and batch == 1 and not bottom_right
    if single_paged:
        knobs = {"persistent": False}  # the varlen spec refuses the persistent knob
    if block_m is not None:
        knobs["block_m"] = block_m
    spec = tuning_spec_with_knobs(
        AttentionRequest(
            batch=batch,
            nhead_q=hq,
            nhead_k=hkv,
            seqlen_q=sq,
            seqlen_k=sq if sk is None else sk,
            hdim_q=d,
            hdim_v=d,
            arch="gfx942",
            mask_type=(2 if bottom_right else 1) if causal else 0,
            dtype=dtype,
            sliding_window=sliding_window,
            use_sinks=use_sinks,
            use_fp8=use_fp8,
            # Declared on the REQUEST, not patched on afterwards: dispatch
            # resolves kv_segments back to 1 when the LSE output is asked for
            # (the epilogue is not split across segments), so a spec that
            # takes emit_lse by dataclasses.replace keeps whatever segment
            # count the non-LSE request resolved and is a body that does not
            # ship.
            emit_lse=emit_lse,
            # gfx942 decodes FNUZ, and the factory gates the declared
            # encoding, so an fp8 request must say so.
            fp8_fnuz=use_fp8,
            **(
                {"layout": "paged", "kv_block_size": kv_block_size}
                if kv_block_size
                else {}
            ),
        ),
        "gfx942_dense",
        knobs,
    ).kernel_spec
    if single_paged:
        spec = single_sequence_paged_spec(
            spec, persistent=persistent, **({"kv_segments": 1} if persistent else {})
        )
    if persist_decode == "auto":
        return spec
    return dataclasses.replace(spec, persist_decode=persist_decode)


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype,d,hq,hkv,persistent,causal", _COHORT)
def test_dense_numeric_vs_fp32_sdpa(dtype, d, hq, hkv, persistent, causal):
    B, S = 1, 512
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(0)

    # run_attention_dense_torch ABI: q/out [B,S,Hq,D], k/v [B,S,Hkv,D], dense.
    q = operand(rng, (B, S, hq, d), dtype)
    k = operand(rng, (B, S, hkv, d), dtype)
    v = operand(rng, (B, S, hkv, d), dtype)
    out = filled((B, S, hq, d), dtype)

    spec = _spec(dtype, d, hq, hkv, persistent, causal=causal, batch=B, sq=S)
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)

    ref, _ = dense_reference(q, k, v, scale, causal=causal)

    assert_close(
        out,
        ref,
        attention_tolerance(dtype),
        f"{dtype} D{d} GQA{hq}/{hkv} {'causal' if causal else 'full'} "
        f"{'persist' if persistent else 'default'}",
    )


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("causal,sliding_window", [(True, 0), (True, 128), (False, 0)])
@pytest.mark.parametrize("d,hq,hkv", [(64, 16, 4), (64, 16, 16), (128, 16, 4)])
def test_fp8_kv_dequant_numeric_vs_fp32_sdpa(dtype, d, hq, hkv, causal, sliding_window):
    """fp8 KV-dequant dense on gfx942: FNUZ K/V in, dequantised in the loader.

    The bytes are quantised on the FNUZ grid, not the OCP one the gfx950 lane
    uses: the dequant lowers to identical IR on both targets but gfx942 decodes
    the byte with the FNUZ exponent bias, so OCP-quantised bytes come out wrong
    by a factor of two. This assertion is what confirms that choice on silicon
    rather than from the ISA docs.

    Both head sizes run, because what fp8 actually refuses is the conflict-free
    transposed V path (the sync-dequant loader fills the natural [token, dim]
    V_lds, not V^T), and whether that path is on is a tile choice rather than a
    head size. The D128 tile dispatch ships here leaves it off.

    The reference attends over the SAME dequantised K/V, so the residual is
    kernel compute error and not quantisation loss, which is why the budget is
    the ordinary ``attention_tolerance`` of the compute dtype.
    """
    # B=2, not 1: the loader's K/V base carries a bt*seqlen_kv*stride_k term that
    # is identically zero at B=1, so a wrong per-batch offset would pass.
    B, S = 2, 512
    scale = 1.0 / math.sqrt(d)
    q, (k_fp8, k_scale, k_deq), (v_fp8, v_scale, v_deq) = _fp8_inputs(
        B, S, S, hq, hkv, d, dtype
    )
    assert k_scale != v_scale, "K and V must carry different scales"

    # Through the dispatch factory with use_fp8=True, so this runs the binary
    # routing actually ships rather than one hand-patched to carry the knob.
    spec = _spec(
        dtype, d, hq, hkv, False, causal=causal, batch=B, sq=S,
        sliding_window=sliding_window, use_fp8=True,
    )  # fmt: skip
    assert spec.kv_storage_dtype == "fp8e4m3"
    ok, why = supports_attention_dense(_as_gfx942_spec(spec), arch="gfx942")
    assert ok, f"fp8 D{d} {dtype} refused: {why}"

    out = filled((B, S, hq, d), dtype)
    run_attention_dense_torch(
        spec=spec, q=q, k=k_fp8, v=v_fp8, out=out, scale=scale,
        k_scale=k_scale, v_scale=v_scale,
    )  # fmt: skip

    ref, _ = dense_reference(
        q, k_deq, v_deq, scale, causal=causal, window=sliding_window
    )
    assert_close(
        out,
        ref,
        attention_tolerance(dtype),
        f"fp8 {dtype} D{d} GQA{hq}/{hkv} causal={causal} swa={sliding_window}",
    )


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("d", [64, 128])
def test_fp8_kv_chunked_prefill_numeric_vs_fp32_sdpa(dtype, d):
    """fp8 KV under a bottom-right band, which dispatch splits over KV segments.

    Dispatch routes this by default for a chunked-prefill request, so it needs
    its own case: the band shifts the diagonal and the segment split runs a
    combine epilogue after the fp8 loader, neither of which the plain causal
    rows exercise.

    Both head sizes run, because they are different kernels under fp8 and not
    two sizes of one: D64 carries the K group pad (``kpad8``) and D128 does
    not, so the loader's column term and the K_lds row width differ, and the
    two take different ``waves_per_eu`` caps. A D64-only lane leaves the D128
    segment-combine epilogue unrun on silicon.
    """
    # B=2 for the same reason as the dequant lane: the batch term of the
    # loader's K/V base is dead at B=1.
    hq, hkv, B, SQ, SK = 16, 4, 2, 512, 4096
    scale = 1.0 / math.sqrt(d)
    q, (k_fp8, k_scale, k_deq), (v_fp8, v_scale, v_deq) = _fp8_inputs(
        B, SQ, SK, hq, hkv, d, dtype
    )

    spec = _spec(
        dtype, d, hq, hkv, False, batch=B, sq=SQ, sk=SK,
        bottom_right=True, use_fp8=True,
    )  # fmt: skip
    assert spec.kv_storage_dtype == "fp8e4m3" and spec.causal_bottom_right
    # The split is the point of the case. If the factory ever resolves one
    # segment for this shape the lane still passes, against a body with no
    # combine epilogue in it, so the segment count is asserted rather than
    # assumed.
    assert spec.kv_segments > 1, (
        f"chunked-prefill lane resolved {spec.kv_segments} KV segments at D{d}, "
        "so it is not exercising the segment-combine epilogue"
    )
    out = filled((B, SQ, hq, d), dtype)
    run_attention_dense_torch(
        spec=spec, q=q, k=k_fp8, v=v_fp8, out=out, scale=scale,
        k_scale=k_scale, v_scale=v_scale,
    )  # fmt: skip

    ref, _ = dense_reference(q, k_deq, v_deq, scale, causal=True, bottom_right=True)
    assert_close(
        out,
        ref,
        attention_tolerance(dtype),
        f"fp8 bottom-right {dtype} segs={spec.kv_segments}",
    )


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("d", [64, 128])
# The three diagonals dispatch ships an fp8 LSE body for. "topleft" is the
# original row. "btmright" is the moving diagonal, which is a DIFFERENT body
# (goldens fp8_d64_btmright_lse_sq512 / fp8_d128_btmright_lse_sq512, kernel
# names ..._causal_br_..._dsplit_lse) and had no numeric lane at all: the
# harness emitted it and a golden hash pinned its bytes, which says nothing
# about its numbers. It needs SQ != SK to move the diagonal at all, so it
# takes SK=4096 against SQ=512. "swa128" pins the window bound in the LSE
# epilogue, where a wrong bound shifts the normaliser without touching O.
@pytest.mark.parametrize(
    "mask,sq,sk,window,bottom_right",
    [
        ("topleft", 512, 512, 0, False),
        ("btmright", 512, 4096, 0, True),
        ("swa128", 512, 512, 128, False),
    ],
)
def test_fp8_kv_lse_matches_reference_and_leaves_o_unchanged(
    dtype, d, mask, sq, sk, window, bottom_right
):
    """fp8 KV with the LSE output, which dispatch routes for an fp8 request.

    Two claims: the LSE values match an fp32 logsumexp over the dequantised
    scores, and enabling the output does not perturb O. The second is what
    catches an epilogue that writes LSE over something O still needs.

    At both head sizes, for the reason the chunked-prefill lane above gives:
    under fp8 the two are different bodies, and the LSE epilogue sits after a
    loader whose placement arithmetic differs between them. Across the three
    diagonals for the reason in the parametrize comment: the bottom-right body
    is a separate lowering that only a golden hash covered.
    """
    # B=2, like the other two fp8 lanes: at B=1 the batch term of the loader's
    # K/V base multiplies by zero, so a wrong batch stride is invisible, and
    # the LSE output is indexed per batch as well.
    hq, hkv, B = 16, 4, 2
    scale = 1.0 / math.sqrt(d)
    q, (k_fp8, k_scale, k_deq), (v_fp8, v_scale, v_deq) = _fp8_inputs(
        B, sq, sk, hq, hkv, d, dtype
    )

    # emit_lse goes through the REQUEST so dispatch resolves the rest of the
    # spec around it (notably kv_segments back to 1), which is the body that
    # actually ships for an fp8 LSE request.
    spec = _as_gfx942_spec(
        _spec(
            dtype, d, hq, hkv, False, batch=B, sq=sq, sk=sk,
            sliding_window=window, bottom_right=bottom_right, use_fp8=True,
            emit_lse=True,
        )  # fmt: skip
    )
    assert spec.kv_storage_dtype == "fp8e4m3" and spec.emit_lse
    assert spec.kv_segments == 1, (
        f"fp8 LSE resolved {spec.kv_segments} KV segments, but the LSE "
        "epilogue is not split across segments"
    )
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, f"fp8 LSE D{d} {dtype} {mask} refused: {why}"

    out = filled((B, sq, hq, d), dtype)
    lse = filled((B, hq, sq, 1), "fp32")
    run_attention_dense_torch(
        spec=spec, q=q, k=k_fp8, v=v_fp8, out=out, lse=lse, scale=scale,
        k_scale=k_scale, v_scale=v_scale,
    )  # fmt: skip
    off = filled((B, sq, hq, d), dtype)
    run_attention_dense_torch(
        spec=dataclasses.replace(spec, emit_lse=False),
        q=q, k=k_fp8, v=v_fp8, out=off, scale=scale,
        k_scale=k_scale, v_scale=v_scale,
    )  # fmt: skip

    assert same_values(off, out), f"emit_lse changed the O output under fp8 KV ({mask})"

    # The float64 reference over the SAME dequantised K/V returns the causal
    # logsumexp in the kernel's [B, Hq, Sq, 1] layout, so the LSE check needs
    # no second hand-rolled softmax. It takes the same diagonal the spec did,
    # so a kernel and a reference cannot agree by both ignoring the mask.
    _, ref_lse = dense_reference(
        q, k_deq, v_deq, scale, causal=True, window=window,
        bottom_right=bottom_right,
    )  # fmt: skip
    assert_close(lse, ref_lse, LSE_TOLERANCE, f"fp8 LSE {dtype} D{d} {mask}")


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_fp8_kv_non_fp8_array_is_refused_on_gfx942(dtype):
    """An fp8 spec handed non-fp8 K/V must raise, not read the bytes as codes.

    The refusal that can be made per array is this one. The OCP-vs-FNUZ choice
    cannot: rocKE names the 8-bit storage ``"fp8e4m3"`` and not the exponent
    bias, so a device array of OCP-quantised bytes is indistinguishable from
    FNUZ-quantised ones. That encoding is gated a layer up, on the request, by
    ``validate_explicit_fp8_encoding``, and pinned on the CPU lane in
    ``tests/dispatch/attention/test_review_followups.py``.
    """
    d, hq, hkv, B, S = 64, 16, 4, 1, 512
    rng = np.random.default_rng(0)
    q = operand(rng, (B, S, hq, d), dtype)
    kv = operand(rng, (B, S, hkv, d), dtype)
    out = filled((B, S, hq, d), dtype)
    spec = _spec(dtype, d, hq, hkv, False, use_fp8=True)
    with pytest.raises(ValueError, match="FNUZ"):
        run_attention_dense_torch(
            spec=spec, q=q, k=kv, v=kv, out=out,
            scale=1.0 / math.sqrt(d), k_scale=1.0, v_scale=1.0,
        )  # fmt: skip


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("d,dtype,persistent,scale", _NON_DEFAULT_SCALE_ROWS)
def test_dense_non_default_scale(d, dtype, persistent, scale):
    """Softmax scales well above the default 1/sqrt(D).

    The score error a lossy scale step introduces grows with ``scale``, so the
    default-scale cohort above cannot see it. The kernel must apply the scale to
    the fp32 scores: rounding ``Q * scale * log2(e)`` back to bf16/fp16 before the
    QK MFMA put bf16 past even the earlier, looser max-abs bound on both grids
    (D128 at both scales and D64 at 1.0). The sliding-window paths are covered by the scale-1.0 rows of ``_SWA_COHORT``.
    Not covered: scales other than 0.5 and 1.0.
    """
    hq, hkv = 16, 4
    tol = attention_tolerance(dtype)
    B, S = 1, 512
    rng = np.random.default_rng(0)

    q = operand(rng, (B, S, hq, d), dtype)
    k = operand(rng, (B, S, hkv, d), dtype)
    v = operand(rng, (B, S, hkv, d), dtype)
    out = filled((B, S, hq, d), dtype)

    spec = _spec(dtype, d, hq, hkv, persistent, batch=B, sq=S)
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)

    assert_close(
        out,
        dense_reference(q, k, v, scale)[0],
        tol,
        f"{dtype} D{d} GQA16/4 scale={scale:g} "
        f"{'persist' if persistent else 'default'}",
    )


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("persistent", [False, True])
def test_dense_fp16_d128_large_equal_scores(persistent):
    """Every score in a row is equal and large (raw 128 * 427**2 = 23338112, at
    scale 16), so the softmax is uniform and the output is the causal running
    mean of V. Scaling the fp32 scores keeps the row max's exp2 argument exactly
    0 at any magnitude; it must stay finite and correct.

    A regression guard, not a reproducer: the pre-fix gfx942 kernel also passes
    it. It fails a kernel that takes the row max on unscaled scores and folds the
    scale into the exp2 argument (fp16 P overflows there), which is the form the
    gfx950 ordinary grid uses. Only fp16, D128 and this one magnitude are covered.
    """
    d, hq, hkv, scale = 128, 16, 4, 16.0
    B, S = 1, 512
    rng = np.random.default_rng(0)

    q = filled((B, S, hq, d), "fp16", 427.0)
    k = filled((B, S, hkv, d), "fp16", 427.0)
    v = operand(rng, (B, S, hkv, d), "fp16")
    out = filled((B, S, hq, d), "fp16")

    spec = _spec("fp16", d, hq, hkv, persistent, batch=B, sq=S)
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)

    assert np.isfinite(values(out)).all(), "non-finite output"
    assert_close(
        out,
        dense_reference(q, k, v, scale)[0],
        attention_tolerance("fp16"),
        f"fp16 D128 equal scores scale=16 {'persist' if persistent else 'default'}",
    )


# (dtype, head_size, num_query_heads, num_kv_heads, persistent, causal_diag_split,
# seqlen_q, seqlen_kv): bottom-right causal, seqlen_q < seqlen_kv (chunked prefill).
# The diagonal offset seqlen_kv - seqlen_q is a runtime value: block-aligned (512,
# 3584) and not (64, 576), both grids, with and without the unmasked-body split.
_BOTTOM_RIGHT_COHORT = [
    ("bf16", 128, 16, 4, False, False, 512, 1024),
    ("bf16", 128, 16, 4, False, True, 512, 1088),
    ("bf16", 128, 16, 4, True, False, 512, 576),
    ("bf16", 128, 16, 4, True, True, 256, 3840),
    ("fp16", 128, 16, 4, False, True, 512, 1024),
    ("fp16", 128, 16, 4, True, True, 512, 1088),
    ("bf16", 64, 16, 4, False, True, 512, 576),
    ("bf16", 64, 16, 4, True, False, 256, 1024),
]


def _fp8_inputs(B, SQ, SK, hq, hkv, d, dtype, seed=0):
    """Q and FNUZ-quantised K/V for an fp8 case, chosen so an assertion can fail.

    FNUZ, not OCP: gfx942 decodes the fp8 byte with the FNUZ exponent bias, so
    bytes quantised on the OCP grid are wrong by a factor of two. Both come
    back as ``"fp8e4m3"`` device arrays, which is the 8-bit storage name rocKE
    has -- the grid they were quantised on is this helper's choice, not
    something the array records.

    Unscaled standard normals for Q and K sharpen the softmax enough that
    max|O| lands well above the tolerance, so a zero output, a dropped V tile
    or a swapped scale all fail. It still averages roughly a hundred keys per
    row (measured effective count, not a few), which is why the claim here is
    about the magnitude rather than the spread. Scaling the inputs down
    collapses that margin: with ``* 0.3`` inputs max|O| falls to about 0.019
    on a bottom-right SQ=512/SK=4096 shape, which an absolute tolerance of
    6e-2 would not separate from an all-zero output. Both that input scale
    and that absolute bound are gone, so do not look for them in the file.

    V is scaled up so its per-tensor fp8 scale differs from K's. Sharing one
    distribution made k_scale == v_scale, which left a swapped pair invisible.

    Returns ``(q, (codes, scale, dequantised), ...)`` for K then V, where the
    dequantised values are the K/V the kernel actually attends over, so a
    reference built on them isolates kernel error from quantisation loss.
    """
    rng = np.random.default_rng(seed)
    q = operand(rng, (B, SQ, hq, d), dtype)
    k = storage.round_to(rng.standard_normal((B, SK, hkv, d)), dtype)
    v = storage.round_to(rng.standard_normal((B, SK, hkv, d)) * 4, dtype)
    return q, fp8_kv(k, dtype, encoding="fnuz"), fp8_kv(v, dtype, encoding="fnuz")


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype,d,hq,hkv,persistent,diag_split,sq,sk", _BOTTOM_RIGHT_COHORT
)
def test_dense_bottom_right_numeric_vs_fp32_sdpa(
    dtype, d, hq, hkv, persistent, diag_split, sq, sk
):
    tol = attention_tolerance(dtype)
    B = 1
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(0)
    q = operand(rng, (B, sq, hq, d), dtype)
    k = operand(rng, (B, sk, hkv, d), dtype)
    v = operand(rng, (B, sk, hkv, d), dtype)
    out = filled((B, sq, hq, d), dtype)

    spec = _spec(dtype, d, hq, hkv, persistent, sq=sq, sk=sk, bottom_right=True)
    assert spec.causal_bottom_right
    spec = dataclasses.replace(spec, causal_diag_split=diag_split)
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)

    ref, _ = dense_reference(q, k, v, scale, bottom_right=True)
    assert_close(
        out,
        ref,
        tol,
        f"{dtype} D{d} GQA{hq}/{hkv} bottom-right sq={sq} sk={sk} "
        f"{'persist' if persistent else 'default'} split={diag_split}",
    )


# (dtype, head_size, num_query_heads, num_kv_heads, mask, causal_diag_split,
# kv_segments, seqlen_q, seqlen_kv): the KV-segment split on the default grid. mask
# is "br" (bottom-right causal), "tl" (top-left causal, where early query blocks
# leave trailing segments empty) or "full".
_KV_SEGMENT_COHORT = [
    ("bf16", 128, 16, 4, "br", True, 4, 512, 4096),
    ("bf16", 128, 16, 4, "br", False, 3, 256, 1088),
    ("fp16", 128, 16, 4, "br", True, 8, 512, 2048),
    ("bf16", 64, 16, 4, "br", True, 4, 512, 2048),
    ("bf16", 128, 16, 4, "tl", True, 4, 1024, 1024),
    ("fp16", 128, 16, 16, "full", False, 2, 1024, 1024),
]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype,d,hq,hkv,mask,diag_split,segments,sq,sk", _KV_SEGMENT_COHORT
)
def test_dense_kv_segments_numeric_vs_fp32_sdpa(
    dtype, d, hq, hkv, mask, diag_split, segments, sq, sk
):
    tol = attention_tolerance(dtype)
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(0)
    q = operand(rng, (1, sq, hq, d), dtype)
    k = operand(rng, (1, sk, hkv, d), dtype)
    v = operand(rng, (1, sk, hkv, d), dtype)
    out = filled((1, sq, hq, d), dtype)

    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        False,
        causal=mask != "full",
        sq=sq,
        sk=sk,
        bottom_right=mask == "br",
    )
    spec = dataclasses.replace(
        spec,
        causal_diag_split=diag_split,
        kv_segments=segments,
        block_m=128,
    )
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)

    ref, _ = dense_reference(
        q, k, v, scale, causal=mask != "full", bottom_right=mask == "br"
    )
    assert_close(
        out,
        ref,
        tol,
        f"{dtype} D{d} {mask} split={diag_split} segments={segments} sq={sq} "
        f"sk={sk}",
    )


@requires_gfx942_gpu
@pytest.mark.gpu
def test_one_bottom_right_binary_serves_every_chunk_length():
    """The diagonal offset is read from the shape params, so one compiled binary
    must serve chunks with different seqlen_kv - seqlen_q, each correctly."""
    from kernels.common.attention_dense_spec import attention_dense_cache_key

    dtype, d, hq, hkv = "bf16", 128, 16, 4
    tol = attention_tolerance(dtype)
    scale = 1.0 / math.sqrt(d)
    shapes = ((512, 1024), (256, 4096), (512, 576))
    specs = [
        _as_gfx942_spec(_spec(dtype, d, hq, hkv, False, sq=a, sk=c, bottom_right=True))
        for a, c in shapes
    ]
    keys = {attention_dense_cache_key(s, arch="gfx942") for s in specs}
    assert len(keys) == 1, f"chunk lengths {shapes} did not share a cache key"
    launchers = []
    for (sq, sk), spec in zip(shapes, specs):
        rng = np.random.default_rng(0)
        q = operand(rng, (1, sq, hq, d), dtype)
        k = operand(rng, (1, sk, hkv, d), dtype)
        v = operand(rng, (1, sk, hkv, d), dtype)
        out = filled((1, sq, hq, d), dtype)
        run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
        launchers.append(_launcher_for(spec))
        ref, _ = dense_reference(q, k, v, scale, bottom_right=True)
        assert_close(out, ref, tol, f"sq={sq} sk={sk}")
    assert launchers[0] is not None
    assert all(x is launchers[0] for x in launchers)


def _launcher_for(spec):
    """The cached ``KernelLauncher`` for ``spec``, or None if none is compiled.

    ``run_attention_dense_torch`` owns ``_DENSE_LAUNCHER_CACHE`` internally and
    exposes no accessor, so this reads the module-level dict through the very key
    function the production path uses -- a test-local reimplementation of the key
    would assert against itself rather than against the shipped one.
    """
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from kernels.gfx942.attention_dense import _DENSE_LAUNCHER_CACHE

    return _DENSE_LAUNCHER_CACHE.get(attention_dense_cache_key(spec, arch="gfx942"))


@requires_gfx942_gpu
@pytest.mark.gpu
def test_one_binary_serves_every_shape():
    """One compiled artifact, two shapes, correct numerics at both.

    The cohort above runs many shapes, but it stopped discriminating the moment
    batch/seqlen_q/seqlen_kv became runtime kernel params: it passes identically
    whether N shapes are served by N binaries or by one. The property that
    actually needs a guard now is *artifact reuse*.

    ``is`` on the launcher covers the whole path rather than just the key
    function. A key regression would land the two shapes in different cache
    slots; a lookup regression would overwrite the one slot with a freshly
    compiled launcher. Both yield a different object, and neither is visible to a
    numeric assertion -- recompiling per shape is *correct*, merely wasteful, so
    what regresses is the AOT instance count and first-call latency, which no
    accuracy check can see.

    Paired with the numeric check at both shapes so the test cannot pass by
    reusing one binary that happens to be wrong for the second shape.

    fp16 is the flagship default config; bf16 D128 would serve equally well now
    that no dtype forks the body on shape, but this is the path dispatch ships
    most of.
    """
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from kernels.gfx942.attention_dense import _DENSE_LAUNCHER_CACHE

    dtype, d, hq, hkv = "fp16", 128, 16, 4  # flagship default, non-persistent
    tol = attention_tolerance(dtype)
    scale = 1.0 / math.sqrt(d)

    shapes = ((1, 512), (4, 1024))
    specs = [
        _as_gfx942_spec(_spec(dtype, d, hq, hkv, False, batch=b, sq=s))
        for b, s in shapes
    ]

    # Preconditions: genuinely different shapes, on the runtime path, and sharing
    # one key -- otherwise the reuse assertion below is vacuous.
    assert specs[0].runtime_shape, "cohort row is not on the runtime-shape path"
    assert (specs[0].batch, specs[0].seqlen_q) != (specs[1].batch, specs[1].seqlen_q)
    keys = [attention_dense_cache_key(s, arch="gfx942") for s in specs]
    assert keys[0] == keys[1], f"shapes {shapes} did not share a cache key"

    # Own the cache state: evicting first makes the "exactly one new entry"
    # assertion independent of which tests ran before this one.
    _DENSE_LAUNCHER_CACHE.pop(keys[0], None)
    before = set(_DENSE_LAUNCHER_CACHE)

    launchers = []
    for (B, S), spec in zip(shapes, specs):
        rng = np.random.default_rng(0)
        q = operand(rng, (B, S, hq, d), dtype)
        k = operand(rng, (B, S, hkv, d), dtype)
        v = operand(rng, (B, S, hkv, d), dtype)
        out = filled((B, S, hq, d), dtype)

        run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
        launchers.append(_launcher_for(spec))

        ref, _ = dense_reference(q, k, v, scale)
        assert_close(out, ref, tol, f"B={B} S={S}")

    assert launchers[0] is not None, (
        "no launcher cached after a successful run; _DENSE_LAUNCHER_CACHE is no "
        "longer keyed by attention_dense_cache_key and this test is blind"
    )
    assert launchers[0] is launchers[1], (
        f"shapes {shapes} share a cache key but were served by DIFFERENT launcher "
        "objects -- the runtime-shape kernel recompiled per shape, so the AOT "
        "instance count still scales with the shape space"
    )
    assert set(_DENSE_LAUNCHER_CACHE) - before == {keys[0]}, (
        "two shapes on the runtime path added more than one cache entry: "
        f"{sorted(set(_DENSE_LAUNCHER_CACHE) - before)}"
    )


@requires_gfx942_gpu
@pytest.mark.gpu
def test_one_binary_serves_every_head_config():
    """One compiled artifact, four head configs, correct numerics at each.

    The head-count twin of :func:`test_one_binary_serves_every_shape`: on the
    runtime-shape path ``num_query_heads`` / ``num_kv_heads`` are kernel params,
    so the GQA ratio and the token strides are computed at run time. A body that
    still baked one of them would compute wrong strides for every config but the
    first one compiled -- caught here by the numeric check, while the ``is`` /
    single-entry assertions catch a key or lookup regression that recompiles per
    head config. Covers GQA 16, non-pow2 GQA 5 and 7, and MHA.
    """
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from kernels.gfx942.attention_dense import _DENSE_LAUNCHER_CACHE

    dtype, d, B, S = "fp16", 128, 1, 512  # flagship default, non-persistent
    tol = attention_tolerance(dtype)
    scale = 1.0 / math.sqrt(d)

    heads = ((128, 8), (40, 8), (28, 4), (32, 32))
    specs = [
        _as_gfx942_spec(_spec(dtype, d, hq, hkv, False, batch=B, sq=S))
        for hq, hkv in heads
    ]

    # Preconditions: all on the runtime path and sharing one key -- otherwise the
    # reuse assertion below is vacuous.
    assert all(s.runtime_shape for s in specs), "a head config left the runtime path"
    keys = [attention_dense_cache_key(s, arch="gfx942") for s in specs]
    assert len(set(keys)) == 1, f"head configs {heads} did not share a cache key"

    _DENSE_LAUNCHER_CACHE.pop(keys[0], None)
    before = set(_DENSE_LAUNCHER_CACHE)

    launchers = []
    for (hq, hkv), spec in zip(heads, specs):
        rng = np.random.default_rng(0)
        q = operand(rng, (B, S, hq, d), dtype)
        k = operand(rng, (B, S, hkv, d), dtype)
        v = operand(rng, (B, S, hkv, d), dtype)
        out = filled((B, S, hq, d), dtype)

        run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
        launchers.append(_launcher_for(spec))

        ref, _ = dense_reference(q, k, v, scale)
        assert_close(out, ref, tol, f"Hq={hq} Hkv={hkv}")

    assert launchers[0] is not None, (
        "no launcher cached after a successful run; _DENSE_LAUNCHER_CACHE is no "
        "longer keyed by attention_dense_cache_key and this test is blind"
    )
    assert all(lau is launchers[0] for lau in launchers), (
        f"head configs {heads} share a cache key but were served by DIFFERENT "
        "launcher objects -- the runtime-heads kernel recompiled per head config"
    )
    assert set(_DENSE_LAUNCHER_CACHE) - before == {keys[0]}, (
        "four head configs on the runtime path added more than one cache entry: "
        f"{sorted(set(_DENSE_LAUNCHER_CACHE) - before)}"
    )


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype,d,hq,hkv,persistent,sliding_window,scale", _SWA_COHORT)
def test_dense_swa_numeric_vs_fp32_sdpa(
    dtype, d, hq, hkv, persistent, sliding_window, scale
):
    """Sliding-window (SWA) numeric parity, standalone (no sinks), both grids.

    The band is the one the kernel applies (``cmp_le(ktok, q)`` +
    ``cmp_gt(ktok, q - SW)``): keep key k for query q iff ``q - W < k <= q``, the
    reference's ``window=W``. The diagonal k==q is always kept (W>0), so no row is
    fully masked."""
    tol = attention_tolerance(dtype)
    B, S = 1, 512
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    rng = np.random.default_rng(0)

    q = operand(rng, (B, S, hq, d), dtype)
    k = operand(rng, (B, S, hkv, d), dtype)
    v = operand(rng, (B, S, hkv, d), dtype)
    out = filled((B, S, hq, d), dtype)

    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        persistent,
        causal=True,
        batch=B,
        sq=S,
        sliding_window=sliding_window,
    )
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)

    ref, _ = dense_reference(q, k, v, scale, window=sliding_window)

    assert_close(
        out,
        ref,
        tol,
        f"{dtype} D{d} GQA{hq}/{hkv} swa{sliding_window} scale={scale:g} "
        f"{'persist' if persistent else 'default'}",
    )


_SINK_OFFSET = {"above_qk_max": 1.0, "below_qk_max": -1.0, "dominates_qk": 8.0}


def _check_sinks(
    dtype,
    d,
    hq,
    hkv,
    persistent,
    causal,
    sliding_window,
    magnitude,
    *,
    sq=512,
    sk=None,
    scale=None,
):
    """Run the shipped sink spec and compare against the sink reference.

    The sink is set relative to each head's max over the first (block_m x block_n)
    tile. One logit above: the seeded m0 stays the running max through tile 0, so
    alpha is 1 and the tile's p values carry the scaling. One below: tile 0 raises
    the max and the seeded l0 = 1 must be rescaled by alpha on the first tile. Both
    halves of the seed are exercised, which IR goldens cannot do. Eight above
    (``dominates_qk``): the sink takes nearly all of every row's softmax, so the
    non-vacuity check holds even with no causal mask."""
    B, Sq, Skv = 1, sq, sq if sk is None else sk
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    rng = np.random.default_rng(0)

    q = operand(rng, (B, Sq, hq, d), dtype)
    k = operand(rng, (B, Skv, hkv, d), dtype)
    v = operand(rng, (B, Skv, hkv, d), dtype)
    out = filled((B, Sq, hq, d), dtype)

    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        persistent,
        causal=causal,
        batch=B,
        sq=Sq,
        sk=Skv,
        sliding_window=sliding_window,
        use_sinks=True,
    )

    tile_max = first_tile_max(
        q, k, scale, spec.block_m, spec.block_n, causal=causal
    )  # [Hq]
    sinks = upload(tile_max + _SINK_OFFSET[magnitude], dtype)

    run_attention_dense_torch(
        spec=spec, q=q, k=k, v=v, out=out, scale=scale, sinks=sinks
    )

    ref, _ = dense_reference(
        q, k, v, scale, causal=causal, window=sliding_window, sinks=sinks
    )
    # Each row is a weighted mean of V rows whose weights add up to the share
    # of the softmax the sink leaves; the bound follows each row's size, so a
    # sink that takes nearly all of a row does not leave room for a zero output.
    tol = attention_tolerance(dtype)
    label = (
        f"{dtype} D{d} GQA{hq}/{hkv} {'causal' if causal else 'full'} "
        f"sq{Sq} sk{Skv} swa{sliding_window} scale={scale:g} "
        f"{'persist' if persistent else 'default'} {magnitude}"
    )
    # A NaN or infinite element fails the check too.
    assert_close(out, ref, tol, label)

    # Rows whose window holds no key (qi >= Skv + W - 1) see no key: the default grid runs a
    # zero-trip KV loop for them, the persistent grid one fully masked tile. With sinks they
    # softmax over the sink alone, so the output is exactly 0.
    empty_rows = 0
    if causal and sliding_window > 0 and Sq >= Skv + sliding_window:
        first_empty = Skv + sliding_window - 1
        tail = values(out)[:, first_empty:]
        empty_rows = tail.shape[1]
        assert (
            not tail.any()
        ), f"{label}: rows >= {first_empty} have no visible key but are not all 0"

    if causal or magnitude == "dominates_qk":
        # Non-vacuity: under causal, query row 0 sees only key 0, so the sink takes a
        # large share of its softmax; with dominates_qk it takes nearly all of every
        # row. Either way the sink reference must move outside tol, so a kernel
        # that ignored the sink would fail the parity assert above. Not asserted for
        # non-causal at +/-1: with 512 visible keys the sink's share can sit under
        # tol. Empty-window rows are 0 with or without a sink; they are checked above.
        ref_nosink, _ = dense_reference(
            q, k, v, scale, causal=causal, window=sliding_window
        )
        assert not within_tolerance(
            values(ref_nosink), values(ref), tol
        ), f"{label}: sinks moved the reference only within tol"

    return empty_rows


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("sink_magnitude", ["above_qk_max", "below_qk_max"])
@pytest.mark.parametrize("dtype,d,hq,hkv,persistent,causal", _SINK_COHORT)
def test_dense_sinks_numeric_vs_fp32_reference(
    dtype, d, hq, hkv, persistent, causal, sink_magnitude
):
    """Full-sink numeric parity (no sliding window), both grids."""
    _check_sinks(dtype, d, hq, hkv, persistent, causal, 0, sink_magnitude)


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype,d,hq,hkv,persistent,causal", [r for r in _SINK_COHORT if not r[-1]]
)
def test_dense_sinks_non_causal_sink_dominates(dtype, d, hq, hkv, persistent, causal):
    """Non-causal sink parity with a non-vacuity check: the sink sits eight logits
    above the QK max, so it takes nearly all of every row and a kernel that dropped
    it would miss the reference by far more than tol."""
    _check_sinks(dtype, d, hq, hkv, persistent, causal, 0, "dominates_qk")


# (dtype, head_size, num_query_heads, num_kv_heads, persistent, sq, sk,
# sliding_window): SWA-sink with Sq > Skv so the trailing query blocks' windows
# start past seqlen_kv. Those blocks have a zero-trip KV loop on the default grid;
# the sink seeds l = 1, so their rows are 0 (without sinks the epilogue masks them,
# see _SWA_KEYLESS_COHORT). The first empty row is Skv + W - 1 = 383; which blocks
# straddle it or lie fully past it follows from the dispatch tile.
_SWA_SINK_EMPTY_WINDOW_COHORT = [
    ("bf16", 128, 16, 4, False, 1024, 256, 128),
    ("bf16", 128, 16, 4, True, 1024, 256, 128),
    ("fp16", 128, 16, 4, False, 1024, 256, 128),
    ("fp16", 128, 16, 4, True, 1024, 256, 128),
    ("bf16", 64, 16, 4, False, 1024, 256, 128),
    ("bf16", 64, 16, 4, True, 1024, 256, 128),
]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("sink_magnitude", ["above_qk_max", "below_qk_max"])
@pytest.mark.parametrize(
    "dtype,d,hq,hkv,persistent,sq,sk,sliding_window", _SWA_SINK_EMPTY_WINDOW_COHORT
)
def test_dense_swa_sinks_empty_window_outputs_zero(
    dtype, d, hq, hkv, persistent, sq, sk, sliding_window, sink_magnitude
):
    """Empty-window rows output exactly 0 (softmax over the sink alone) and every
    other row keeps parity, on both grids."""
    empty_rows = _check_sinks(
        dtype,
        d,
        hq,
        hkv,
        persistent,
        True,
        sliding_window,
        sink_magnitude,
        sq=sq,
        sk=sk,
    )
    assert empty_rows > 0, "cohort row does not reach an empty window"


# (dtype, head_size, num_query_heads, num_kv_heads, persistent, sq, sk,
# sliding_window, block_m): sliding window WITHOUT sinks and WITHOUT LSE, with
# Sq > Skv so the trailing query rows see no key. The first keyless row is
# Skv + W - 1 (383 for Skv 256, W 128). ``block_m`` None leaves the tile to dispatch;
# 256 pins the wider 256-row tile, so both window loop shapes run. Which query blocks
# straddle the first keyless row, or lie fully past the KV extent (a zero-trip KV loop
# on the default grid), follows from the tile and Sq. The packaged catalog's window
# sizes are 128, 512, 1024 and 2048; the rows below cover those, 256, and 64 (whose
# first keyless row, Skv + 63, falls mid-block instead of at a multiple of 128).
_SWA_KEYLESS_COHORT = [
    ("bf16", 128, 16, 4, False, 512, 256, 128, None),
    ("bf16", 128, 16, 4, True, 512, 256, 128, None),
    ("bf16", 128, 16, 4, False, 1024, 256, 128, None),
    ("bf16", 128, 16, 4, True, 1024, 256, 128, None),
    ("fp16", 64, 16, 4, False, 1024, 256, 128, None),
    ("fp16", 64, 16, 4, True, 1024, 256, 128, None),
    ("bf16", 64, 16, 4, False, 1024, 256, 128, None),
    ("fp16", 128, 16, 4, True, 1024, 256, 128, None),
    ("fp16", 128, 16, 4, False, 1024, 256, 256, None),
    ("bf16", 128, 16, 4, True, 1024, 256, 256, None),
    ("bf16", 128, 16, 4, False, 2048, 512, 512, None),
    ("bf16", 128, 16, 4, True, 2048, 512, 512, None),
    ("bf16", 128, 16, 4, False, 4096, 1024, 1024, None),
    ("bf16", 128, 16, 4, True, 4096, 1024, 1024, None),
    ("bf16", 128, 16, 4, False, 6144, 2048, 2048, None),
    ("bf16", 128, 16, 4, True, 6144, 2048, 2048, None),
    ("bf16", 128, 16, 4, False, 512, 256, 64, None),
    ("bf16", 128, 16, 4, True, 512, 256, 64, None),
    ("fp16", 64, 16, 4, False, 512, 256, 64, None),
    ("fp16", 64, 16, 4, True, 512, 256, 64, None),
    ("bf16", 128, 16, 4, False, 512, 256, 128, 256),
    ("bf16", 128, 16, 4, True, 512, 256, 128, 256),
    ("bf16", 128, 16, 4, False, 1024, 256, 128, 256),
    ("bf16", 128, 16, 4, True, 1024, 256, 128, 256),
]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype,d,hq,hkv,persistent,sq,sk,sliding_window,block_m", _SWA_KEYLESS_COHORT
)
def test_dense_swa_keyless_rows_output_zero_without_lse(
    dtype, d, hq, hkv, persistent, sq, sk, sliding_window, block_m
):
    """A row with no visible key outputs exactly 0 whether or not the LSE side output
    is requested. Without the guard, such a row is the mean of V (every score equals
    the mask sentinel) or NaN (zero-trip KV loop: 0 * rcp(0)). Rows that do see keys
    keep parity, and the LSE-off output is bit-identical to LSE-on."""
    tol = attention_tolerance(dtype)
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(0)
    q = operand(rng, (1, sq, hq, d), dtype)
    k = operand(rng, (1, sk, hkv, d), dtype)
    v = operand(rng, (1, sk, hkv, d), dtype)

    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        persistent,
        sq=sq,
        sk=sk,
        sliding_window=sliding_window,
        block_m=block_m,
    )
    assert not spec.emit_lse and not spec.use_sinks
    if block_m is not None:
        assert spec.block_m == block_m, "the block_m pin did not change what is built"
    out = filled(q.shape, q.dtype)
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)

    ref, _ = dense_reference(q, k, v, scale, causal=True, window=sliding_window)
    label = (
        f"{dtype} D{d} sq{sq} sk{sk} swa{sliding_window} bm{block_m or 'auto'} "
        f"{'persist' if persistent else 'default'}"
    )
    first_keyless = sk + sliding_window - 1
    tail = values(out)[:, first_keyless:]
    assert tail.shape[1] > 0, f"{label}: cohort row has no keyless rows"
    assert (
        not tail.any()
    ), f"{label}: rows >= {first_keyless} see no key but are not all 0"
    # A NaN or infinite element fails the check too.
    assert_close(out, ref, tol, label)

    on_spec = _lse_spec(
        dtype,
        d,
        hq,
        hkv,
        persistent,
        sq=sq,
        sk=sk,
        sliding_window=sliding_window,
        block_m=block_m,
    )
    on_out, _lse, off_out = _run_lse_and_off(on_spec, q, k, v, scale)
    assert same_values(off_out, on_out), f"{label}: emit_lse changed the O output"


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("persistent", [False, True], ids=["default", "persistent"])
def test_one_sliding_window_binary_serves_keyless_and_keyed_shapes(persistent):
    """One runtime-shape binary serves shapes with and without keyless rows, at batch 1
    and 2, on both grids. The row predicate reads the runtime seqlen_kv, so a shape with
    keyless rows must not change what a keyed shape writes (or the reverse) through the
    same launcher."""
    from kernels.common.attention_dense_spec import attention_dense_cache_key

    dtype, d, hq, hkv, window = "bf16", 128, 16, 4, 128
    tol = attention_tolerance(dtype)
    scale = 1.0 / math.sqrt(d)
    base = _as_gfx942_spec(
        _spec(dtype, d, hq, hkv, persistent, sq=1024, sliding_window=window)
    )
    # (batch, sq, sk): keyed, keyless, keyless at batch 2, keyless with a longer KV,
    # keyed again.
    shapes = (
        (1, 1024, 1024),
        (1, 1024, 256),
        (2, 512, 256),
        (2, 2048, 512),
        (1, 1024, 1024),
    )
    specs = [
        dataclasses.replace(base, batch=b, seqlen_q=sq, seqlen_kv=sk)
        for b, sq, sk in shapes
    ]
    assert all(s.runtime_shape for s in specs), "a window config left the runtime path"
    keys = {attention_dense_cache_key(s, arch="gfx942") for s in specs}
    assert len(keys) == 1, f"shapes {shapes} did not share a cache key"

    launchers = []
    for (b, sq, sk), spec in zip(shapes, specs):
        rng = np.random.default_rng(0)
        q = operand(rng, (b, sq, hq, d), dtype)
        k = operand(rng, (b, sk, hkv, d), dtype)
        v = operand(rng, (b, sk, hkv, d), dtype)
        out = filled(q.shape, q.dtype)
        run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
        launchers.append(_launcher_for(spec))

        label = f"B{b} sq{sq} sk{sk}"
        ref, _ = dense_reference(q, k, v, scale, causal=True, window=window)
        assert_close(out, ref, tol, label)
        first_keyless = sk + window - 1
        if first_keyless < sq:
            tail = values(out)[:, first_keyless:]
            assert not tail.any(), f"{label}: keyless rows != 0"
    assert launchers[0] is not None, (
        "no launcher cached after a successful run; _DENSE_LAUNCHER_CACHE is no "
        "longer keyed by attention_dense_cache_key and this test is blind"
    )
    assert all(
        lch is launchers[0] for lch in launchers
    ), "shapes did not share a binary"


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("sink_magnitude", ["above_qk_max", "below_qk_max"])
@pytest.mark.parametrize(
    "dtype,d,hq,hkv,persistent,sliding_window,scale", _SWA_SINK_COHORT
)
def test_dense_swa_sinks_numeric_vs_fp32_reference(
    dtype, d, hq, hkv, persistent, sliding_window, scale, sink_magnitude
):
    """SWA-sink numeric parity: the window prune and the sink seed together, on the
    same rows as the standalone SWA cohort. Always causal (SWA requires it)."""
    _check_sinks(
        dtype,
        d,
        hq,
        hkv,
        persistent,
        True,
        sliding_window,
        sink_magnitude,
        scale=scale,
    )


# One binary over every shape and head config: rough gfx942 CI seconds, so the
# CI shards and their workers place it by cost (rocke.tests.ctest_shard).
@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.rocke_shard_cost(5)
def test_one_sliding_window_binary_serves_every_shape_and_head_config():
    """The sliding-window twin of :func:`test_one_binary_serves_every_head_config`.

    Non-persistent SWA is on the runtime-shape path: the window stays baked, while
    batch, both seqlens and both head counts are kernel params. Varying all of them
    at once under one window must reuse one launcher, and the band must still be
    right at every config -- a prune or mask that kept a baked shape term would pass
    the first config compiled and fail the rest.
    """
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from kernels.gfx942.attention_dense import _DENSE_LAUNCHER_CACHE

    dtype, d, window = "bf16", 128, 128
    tol = attention_tolerance(dtype)
    scale = 1.0 / math.sqrt(d)

    # (batch, seqlen, Hq, Hkv): GQA 16, non-pow2 GQA 5 and 7, MHA.
    configs = ((1, 512, 128, 8), (2, 1024, 40, 8), (1, 2048, 28, 4), (4, 512, 32, 32))
    specs = [
        _as_gfx942_spec(
            _spec(dtype, d, hq, hkv, False, batch=b, sq=s, sliding_window=window)
        )
        for b, s, hq, hkv in configs
    ]

    assert all(s.runtime_shape for s in specs), "an SWA config left the runtime path"
    keys = [attention_dense_cache_key(s, arch="gfx942") for s in specs]
    assert len(set(keys)) == 1, f"SWA configs {configs} did not share a cache key"

    _DENSE_LAUNCHER_CACHE.pop(keys[0], None)
    before = set(_DENSE_LAUNCHER_CACHE)

    launchers = []
    for (B, S, hq, hkv), spec in zip(configs, specs):
        rng = np.random.default_rng(0)
        q = operand(rng, (B, S, hq, d), dtype)
        k = operand(rng, (B, S, hkv, d), dtype)
        v = operand(rng, (B, S, hkv, d), dtype)
        out = filled((B, S, hq, d), dtype)

        run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
        launchers.append(_launcher_for(spec))

        ref, _ = dense_reference(q, k, v, scale, window=window)
        assert_close(
            out,
            ref,
            tol,
            f"swa{window} B={B} S={S} Hq={hq} Hkv={hkv}",
        )

    assert launchers[0] is not None, (
        "no launcher cached after a successful run; _DENSE_LAUNCHER_CACHE is no "
        "longer keyed by attention_dense_cache_key and this test is blind"
    )
    assert all(lau is launchers[0] for lau in launchers), (
        f"SWA configs {configs} share a cache key but were served by DIFFERENT "
        "launcher objects -- the runtime-shape SWA kernel recompiled per config"
    )
    assert set(_DENSE_LAUNCHER_CACHE) - before == {keys[0]}, (
        "four SWA configs on the runtime path added more than one cache entry: "
        f"{sorted(set(_DENSE_LAUNCHER_CACHE) - before)}"
    )


# (batch, seqlen, Hq, Hkv) served by ONE persistent binary. W = NQB*Hq*B is the
# grid-stride work-item count (NQB = seqlen // 256); NP is the shipped 304:
#   W=40   < NP, NQB=1 (most CTAs idle; the interleave flip degenerates to qb=0)
#   W=320  in (NP, 2*NP), W % NP = 16
#   W=672  > 2*NP, W % NP = 64, odd B (non-pow2 batch magic)
#   W=384  MHA (gqa=1), W % NP = 80
#   W=608  == 2*NP exactly -- the tail-free control
#   W=120  odd Hq, even NQB=4: an interleave flip keyed on rem = qb0*Hq + hq
#          (instead of hq) maps qb0 {0,1,2,3} -> {0,2,2,0}, skipping tiles
# Non-pow2 GQA 5 and 7 put a real magic on the gqa divide.
_PERSIST_CONFIGS = (
    (1, 256, 40, 8),
    (2, 1024, 40, 8),
    (3, 2048, 28, 4),
    (2, 1536, 32, 32),
    (19, 512, 16, 4),
    (2, 1024, 15, 5),
)

# hq_minor_swz needs Hq divisible by the XCD count and an even NQB under causal
# masking, so it gets its own set, straddling NP the same way:
#   W=80 < NP; W=320 and W=608 (pair fold, even NQB); MHA W=384; W=1536, W % NP = 16
_SWZ_CONFIGS = (
    (1, 512, 40, 8),
    (2, 1024, 40, 8),
    (2, 1536, 32, 32),
    (19, 512, 16, 4),
    (3, 2048, 64, 8),
)

# (dtype, persist_decode, interleave, sliding_window, configs). Every decode order
# pinned explicitly: "auto" resolves per shape, which would split the set across
# keys. interleave only changes the qb_major body, so it rides that order alone. A
# window of 1024 is at least as long as the keys for some configs and shorter for
# others, so one binary balances causal work for some launches and not for others.
# The rows that share a dtype, a window and a config set launch the same inputs, so
# they share their float64 references (the reference memo of _dense_numeric_gpu)
# when they run in one process: the test keys its CI shards by those three
# parameters (rocke_shard_group), so the rows of one set run in one shard and one
# worker and compute the references once. Each row declares rough gfx942 CI
# seconds, the hq_minor_swz rows more for their larger set, so the CI shards and
# their workers share the sets (rocke.tests.ctest_shard).
_PERSIST_ROW_COST = pytest.mark.rocke_shard_cost(5)
_PERSIST_ONE_BINARY = [
    pytest.param(
        "fp16",
        "hkv_major",
        False,
        0,
        _PERSIST_CONFIGS,
        id="hkv_major",
        marks=_PERSIST_ROW_COST,
    ),
    pytest.param(
        "fp16",
        "qb_major",
        False,
        0,
        _PERSIST_CONFIGS,
        id="qb_major",
        marks=_PERSIST_ROW_COST,
    ),
    pytest.param(
        "fp16",
        "qb_major",
        True,
        0,
        _PERSIST_CONFIGS,
        id="qb_major-interleave",
        marks=_PERSIST_ROW_COST,
    ),
    pytest.param(
        "fp16",
        "bt_hkv_minor",
        False,
        0,
        _PERSIST_CONFIGS,
        id="bt_hkv_minor",
        marks=_PERSIST_ROW_COST,
    ),
    pytest.param(
        "fp16",
        "hq_minor_swz",
        False,
        0,
        _SWZ_CONFIGS,
        id="hq_minor_swz",
        marks=pytest.mark.rocke_shard_cost(14),
    ),
    pytest.param(
        "bf16",
        "hkv_major",
        False,
        128,
        _PERSIST_CONFIGS,
        id="hkv_major-swa128",
        marks=_PERSIST_ROW_COST,
    ),
    pytest.param(
        "bf16",
        "qb_major",
        False,
        128,
        _PERSIST_CONFIGS,
        id="qb_major-swa128",
        marks=_PERSIST_ROW_COST,
    ),
    *(
        pytest.param(
            "bf16",
            name,
            False,
            1024,
            _SWZ_CONFIGS if name == "hq_minor_swz" else _PERSIST_CONFIGS,
            id=f"{name}-swa1024",
            marks=(
                pytest.mark.rocke_shard_cost(12)
                if name == "hq_minor_swz"
                else _PERSIST_ROW_COST
            ),
        )
        for name in ("qb_major", "hkv_major", "bt_hkv_minor", "hq_minor_swz")
    ),
]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.rocke_shard_group("dtype", "window", "configs")
@pytest.mark.parametrize(
    "dtype,persist_decode,interleave,window,configs", _PERSIST_ONE_BINARY
)
def test_one_persistent_binary_serves_every_shape_and_head_config(
    dtype, persist_decode, interleave, window, configs
):
    """The persistent-grid twin of the one-binary tests above.

    The persistent grid takes batch, both seqlens and both head counts as kernel
    params too; only D, dtype, mask, window, ``num_persistent`` and the decode order
    stay baked. Its work-item count W is derived in the prologue and the grid-stride
    decode divides by runtime B / Hq / gqa / NQB through host-computed fast-division
    magics. A decode that kept a baked shape term, or a magic computed for the wrong
    divisor, would map work items to the wrong (qb, hq, bt) for every config but the
    first compiled -- duplicated or skipped tiles that only the numeric check sees.
    The configs straddle NP (W < NP, NP < W < 2*NP, W > 2*NP, W % NP != 0) so the
    grid-stride bound is exercised with idle CTAs, ragged tails and multiple trips.
    """
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from kernels.gfx942.attention_dense import _DENSE_LAUNCHER_CACHE

    d = 128
    tol = attention_tolerance(dtype)
    scale = 1.0 / math.sqrt(d)

    specs = [
        dataclasses.replace(
            _as_gfx942_spec(
                _spec(
                    dtype,
                    d,
                    hq,
                    hkv,
                    True,
                    batch=b,
                    sq=s,
                    sliding_window=window,
                    persist_decode=persist_decode,
                )
            ),
            interleave=interleave,
            # One query tile for every config: the default picks a 128-row tile
            # for under-filled shapes, which is a different binary.
            block_m=256,
        )
        for b, s, hq, hkv in configs
    ]

    # Preconditions: persistent, on the runtime path, the pinned order, one key --
    # and the configs really straddle NP, or the grid-stride claims are vacuous.
    assert all(
        s.persistent and s.runtime_shape for s in specs
    ), "a config left the persistent runtime-shape path"
    assert {s.resolved_persist_decode for s in specs} == {persist_decode}
    assert all(s.fastdiv_divisors for s in specs), "persistent decode has no fastdiv"
    np_ = specs[0].num_persistent
    work = [(s.seqlen_q // s.block_m) * s.num_query_heads * s.batch for s in specs]
    assert min(work) < np_ and max(work) > 2 * np_, (work, np_)
    assert any(w % np_ for w in work), (work, np_)
    keys = [attention_dense_cache_key(s, arch="gfx942") for s in specs]
    assert (
        len(set(keys)) == 1
    ), f"persistent configs {configs} did not share a cache key"

    _DENSE_LAUNCHER_CACHE.pop(keys[0], None)
    before = set(_DENSE_LAUNCHER_CACHE)

    launchers = []
    for (B, S, hq, hkv), spec in zip(configs, specs):
        rng = np.random.default_rng(0)
        q = operand(rng, (B, S, hq, d), dtype)
        k = operand(rng, (B, S, hkv, d), dtype)
        v = operand(rng, (B, S, hkv, d), dtype)
        # NaN-filled so a work item the decode skips cannot pass as stale zeros.
        out = filled((B, S, hq, d), dtype)

        run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
        launchers.append(_launcher_for(spec))

        ref, _ = dense_reference(q, k, v, scale, window=window)
        assert_close(
            out,
            ref,
            tol,
            f"persist {persist_decode}{'+intl' if interleave else ''} "
            f"swa{window} B={B} S={S} Hq={hq} Hkv={hkv}",
        )

    assert launchers[0] is not None, (
        "no launcher cached after a successful run; _DENSE_LAUNCHER_CACHE is no "
        "longer keyed by attention_dense_cache_key and this test is blind"
    )
    assert all(lau is launchers[0] for lau in launchers), (
        f"persistent configs {configs} share a cache key but were served "
        "by DIFFERENT launcher objects -- the persistent kernel recompiled per config"
    )
    assert set(_DENSE_LAUNCHER_CACHE) - before == {keys[0]}, (
        "persistent configs on the runtime path added more than one cache entry: "
        f"{sorted(set(_DENSE_LAUNCHER_CACHE) - before)}"
    )


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("block_n", [32])
def test_dense_fp16_d128_numeric_correct_at_non_shipped_tile_width(block_n):
    """fp16-D128 stays numerically correct at a tile width dispatch never emits
    (``_DENSE_BLOCK_N = 64`` is a hard constant; block_n=32 is the small-tile double-K
    sweep direction). This does NOT prove the swizzle is engaged -- store and read
    apply the same permutation, so an off build is bit-identical here; the IR guard
    ``test_cfvst_swizzle_is_emitted_in_ir_with_matching_store_read_mask`` (CPU lane)
    covers that. This is the on-silicon correctness guard for the tile-width axis."""
    d, hq, hkv, tol = 128, 16, 4, attention_tolerance("fp16")
    B, S, scale = 1, 512, 1.0 / math.sqrt(128)
    rng = np.random.default_rng(0)
    q = operand(rng, (B, S, hq, d), "fp16")
    k = operand(rng, (B, S, hkv, d), "fp16")
    v = operand(rng, (B, S, hkv, d), "fp16")
    out = filled((B, S, hq, d), "fp16")
    spec = dataclasses.replace(
        _spec("fp16", d, hq, hkv, False, batch=B, sq=S), block_n=block_n
    )
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
    ref, _ = dense_reference(q, k, v, scale)
    assert_close(out, ref, tol, f"fp16 D128 block_n={block_n}")


# bf16 D128 is the config this PR flips to exp2_fast, on BOTH grids. The oracle
# test above (an element-wise bound vs fp32 SDPA) is far too loose to tell the two exp2 arms
# apart, so it cannot back the "results unchanged" claim. This does: a forced-off
# vs forced-on A/B on one identical spec must agree for every reachable softmax
# argument (both softmax args are always <= 0, exactly exp2_fast's precondition).
_EXP2_AB_COHORT = [
    ("bf16", 128, 16, 4, False),  # default grid (newly enabled here)
    ("bf16", 128, 16, 4, True),  # persistent grid
]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype,d,hq,hkv,persistent", _EXP2_AB_COHORT)
def test_exp2_fast_matches_plain_exp2(dtype, d, hq, hkv, persistent):
    B, S = 1, 512
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(0)

    q = operand(rng, (B, S, hq, d), dtype)
    k = operand(rng, (B, S, hkv, d), dtype)
    v = operand(rng, (B, S, hkv, d), dtype)
    spec = _spec(dtype, d, hq, hkv, persistent, batch=B, sq=S)

    # Forced-off vs forced-on compile to distinct binaries (gfx942_kernel_name
    # tags the non-policy arm `e2f0`), so this really exercises both code paths.
    outs = {}
    for use_fast in (False, True):
        out = filled((B, S, hq, d), dtype)
        # The dispatch factory hands back the SHARED spec; promote it to the gfx942
        # subclass (at shipped defaults for every other private knob) so only
        # use_exp2_fast moves between the two arms.
        run_attention_dense_torch(
            spec=dataclasses.replace(_as_gfx942_spec(spec), use_exp2_fast=use_fast),
            q=q,
            k=k,
            v=v,
            out=out,
            scale=scale,
        )
        outs[use_fast] = out

    max_abs = max_abs_error(values(outs[False]), values(outs[True]))
    assert same_values(outs[False], outs[True]), (
        f"{dtype} D{d} {'persist' if persistent else 'default'}: exp2_fast "
        f"diverged from plain exp2 (max_abs={max_abs:.3e})"
    )


# Performance-only codegen knobs. None of them changes arithmetic (PV order keeps
# each output tile's key-step order, a width only splits the same stores, the
# diagonal split skips selects whose condition is always true), so every override
# must be BIT-identical to the shipped default. Sq=512 gives a second query block,
# whose below-diagonal tiles are what the split leaves unmasked.
_KNOB_AB_COHORT = [
    ("fp16", 128, False, dict(causal_diag_split=True)),
    ("fp16", 128, True, dict(causal_diag_split=True)),
    ("bf16", 64, False, dict(causal_diag_split=True)),
    ("fp16", 128, False, dict(pv_loop_order="k_major")),
    ("bf16", 128, True, dict(pv_loop_order="k_major")),
    ("bf16", 128, False, dict(o_store_width=1)),
    ("bf16", 64, True, dict(o_store_width=2)),
    ("fp16", 128, False, dict(pv_priority=2, pv_sched_fence_mask=0)),
    ("fp16", 128, False, dict(iglp=True, iglp_mode=1)),
    # xcd_local is a pure work remap (which CTA decodes which item), so the
    # persistent default body on it must not move one output bit.
    ("bf16", 128, True, dict(persist_decode="xcd_local")),
    ("fp16", 128, True, dict(persist_decode="xcd_local")),
]


def _lse_spec(dtype, d, hq, hkv, persistent, **kwargs):
    """The shipped dispatch spec for the row, with the LSE output enabled."""
    return dataclasses.replace(
        _as_gfx942_spec(_spec(dtype, d, hq, hkv, persistent, **kwargs)), emit_lse=True
    )


def _run_lse_and_off(spec, q, k, v, scale):
    """Launch ``spec`` with LSE and its LSE-off twin on the same inputs."""
    out = filled(q.shape, q.dtype)
    lse = filled((spec.batch, spec.num_query_heads, spec.seqlen_q, 1), "fp32")
    returned = run_attention_dense_torch(
        spec=spec, q=q, k=k, v=v, out=out, lse=lse, scale=scale
    )
    off_out = filled(q.shape, q.dtype)
    run_attention_dense_torch(
        spec=dataclasses.replace(spec, emit_lse=False),
        q=q,
        k=k,
        v=v,
        out=off_out,
        scale=scale,
    )
    assert returned is out
    return out, lse, off_out


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype,d,persistent,overrides", _KNOB_AB_COHORT)
def test_codegen_knob_is_bit_identical_to_default(dtype, d, persistent, overrides):
    hq, hkv = 16, 4
    B, S = 1, 512
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(0)

    q = operand(rng, (B, S, hq, d), dtype)
    k = operand(rng, (B, S, hkv, d), dtype)
    v = operand(rng, (B, S, hkv, d), dtype)
    base = _as_gfx942_spec(_spec(dtype, d, hq, hkv, persistent, batch=B, sq=S))

    outs = []
    for spec in (base, dataclasses.replace(base, **overrides)):
        out = filled((B, S, hq, d), dtype)
        run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
        outs.append(out)

    max_abs = max_abs_error(values(outs[0]), values(outs[1]))
    assert same_values(outs[0], outs[1]), (
        f"{dtype} D{d} {'persist' if persistent else 'default'} {overrides}: "
        f"diverged from the shipped default (max_abs={max_abs:.3e})"
    )


# (batch, S, Hq, Hkv) xcd_local layouts on the default body (qk_lookahead off), all
# with Hq and NP 304 divisible by the 8 XCDs: Hkv 8 and 16 at the measured Hq 32,
# Hq 48 (6 Q heads per XCD) with a GQA ratio that divides it (Hkv 16) and one
# that does not (Hkv 6, ratio 8), and Hq 64 at S 2048, whose 64 items per XCD
# exceed its 38 CTAs with a remainder (one full round and a partial one).
_XCD_LOCAL_BIT_LAYOUTS = [
    pytest.param(2, 1024, 32, 8, id="b2-s1024-hq32-hkv8"),
    pytest.param(3, 768, 32, 16, id="b3-s768-hq32-hkv16"),
    pytest.param(2, 512, 48, 16, id="b2-s512-hq48-hkv16"),
    pytest.param(2, 512, 48, 6, id="b2-s512-hq48-hkv6"),
    pytest.param(1, 2048, 64, 8, id="b1-s2048-hq64-hkv8"),
]


def _xcd_local_bit_specs(dtype, batch, sq, hq, hkv):
    """The persistent default body on bt_hkv_minor (the baseline order) and the same
    spec on xcd_local, at the dispatch-resolved NP."""
    base = _as_gfx942_spec(
        _spec(
            dtype,
            128,
            hq,
            hkv,
            True,
            batch=batch,
            sq=sq,
            persist_decode="bt_hkv_minor",
        )
    )
    return base, dataclasses.replace(base, persist_decode="xcd_local")


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("batch,sq,hq,hkv", _XCD_LOCAL_BIT_LAYOUTS)
def test_xcd_local_bit_layouts_are_legal(dtype, batch, sq, hq, hkv):
    """Host check for the GPU test below: both specs build and pass the gate, the
    xcd_local one on the default body at NP 304."""
    base, xcd = _xcd_local_bit_specs(dtype, batch, sq, hq, hkv)
    assert not xcd.qk_lookahead and xcd.num_persistent == 304
    for spec in (base, xcd):
        ok, why = supports_attention_dense(spec, arch="gfx942")
        assert ok, why


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("batch,sq,hq,hkv", _XCD_LOCAL_BIT_LAYOUTS)
def test_xcd_local_is_bit_identical_to_bt_hkv_minor(dtype, batch, sq, hq, hkv):
    """xcd_local only changes which CTA decodes which (qb, hq, bt) item, so on the
    default body its output must equal bt_hkv_minor's bit for bit (0 ULP). K and V
    sit between NaN guard rows and O between zero ones: neither decode may read
    past K/V or write outside O."""
    base, xcd = _xcd_local_bit_specs(dtype, batch, sq, hq, hkv)
    scale = 1.0 / math.sqrt(128)
    rng = np.random.default_rng(7)
    q = operand(rng, (batch, sq, hq, 128), dtype)
    k = _nan_guarded_operand(rng, (batch, sq, hkv, 128), dtype)
    v = _nan_guarded_operand(rng, (batch, sq, hkv, 128), dtype)
    outs = []
    for spec in (base, xcd):
        out = guarded((batch, sq, hq, 128), dtype, float("nan"), guard_fill=0.0)
        run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
        assert guard_intact(out, 0.0), f"{spec.persist_decode} wrote outside O"
        outs.append(out)
    assert guard_intact(k, float("nan")) and guard_intact(v, float("nan"))
    assert np.isfinite(values(outs[0])).all(), "bt_hkv_minor read a K/V guard row"
    assert np.isfinite(
        values(outs[1])
    ).all(), "xcd_local left an item unwritten or read a K/V guard row"
    max_abs = max_abs_error(values(outs[0]), values(outs[1]))
    assert same_bits(host_values(outs[0]), host_values(outs[1])), (
        f"{dtype} b{batch} S{sq} Hq{hq} Hkv{hkv}: xcd_local diverged from "
        f"bt_hkv_minor (max_abs={max_abs:.3e})"
    )


# Persistent grid size for independent CFVST, KDB and VPF tests. At the shipped
# NP (304) every
# shape below has fewer work items than workgroups, so no workgroup ever runs a
# second item and the LDS hand-off between items (the next item's prologue writing
# K slot 0 and V_lds after the previous item's epilogue) is never exercised.
_MULTI_ITEM_NP = 3


def _multi_item_persistent(spec):
    """``spec`` on a small persistent grid: more than two work items per workgroup
    and a ragged last round, the same preconditions as
    ``test_one_persistent_binary_serves_every_shape_and_head_config``."""
    spec = dataclasses.replace(spec, num_persistent=_MULTI_ITEM_NP)
    work = (spec.seqlen_q // spec.block_m) * spec.num_query_heads * spec.batch
    assert work > 2 * spec.num_persistent, (work, spec.num_persistent)
    assert work % spec.num_persistent, (work, spec.num_persistent)
    return spec


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize(
    "sq,skv",
    [
        (256, 64),  # n_up=1: zero-trip pipeline main loop
        (256, 192),  # n_up=3: the loop runs, then the last tile is in K slot 0
        (512, 512),  # Multiple KV tiles (even n_up: last tile in K slot 1)
    ],
)
def test_cfvst_pipeline_strict_numeric(dtype, persistent, sq, skv):
    B, Hq, Hkv, D = 1, 16, 4, 128
    tol = attention_tolerance(dtype)
    scale = 1.0 / math.sqrt(D)

    rng = np.random.default_rng(42)

    q = operand(rng, (B, sq, Hq, D), dtype)
    k = operand(rng, (B, skv, Hkv, D), dtype)
    v = operand(rng, k.shape, k.dtype)

    # Top-left causal, including non-square Sq/Skv.
    ref, _ = dense_reference(q, k, v, scale)

    base = _as_gfx942_spec(_spec(dtype, D, Hq, Hkv, persistent, batch=B, sq=sq))

    # BF16 CFVST alone can run on either grid; KDB/VPF require persistent.
    if dtype == "bf16":
        variants = [
            {"use_cfvst": False, "lds_num_buffers": 1, "v_reg_prefetch": False},
            {"use_cfvst": True, "lds_num_buffers": 1, "v_reg_prefetch": False},
        ]
        if persistent:
            variants.extend(
                [
                    {"use_cfvst": True, "lds_num_buffers": 2, "v_reg_prefetch": False},
                    {"use_cfvst": True, "lds_num_buffers": 1, "v_reg_prefetch": True},
                    {"use_cfvst": True, "lds_num_buffers": 2, "v_reg_prefetch": True},
                ]
            )
    else:
        variants = [{}]  # Preserve the existing FP16 path.

    for knobs in variants:
        spec = dataclasses.replace(base, seqlen_kv=skv, **knobs)
        if persistent:
            spec = _multi_item_persistent(spec)

        out = filled(q.shape, q.dtype)

        run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)

        assert np.isfinite(values(out)).all(), (
            f"Non-finite output: {dtype}, {knobs}, "
            f"persistent={persistent}, Sq={sq}, Skv={skv}"
        )

        assert_close(out, ref, tol, f"{dtype} {knobs} persistent={persistent}")


# Representative BF16 D128 CFVST numeric tests covering tile, scheduling,
# output-store, and persistent-grid configurations with independently enabled
# K double buffering and V register prefetch. Not an exhaustive sweep.
# Each row is (id, (Hq, Hkv), Skv, persistent, knobs).
_CFVST_KNOB_ROWS = [
    ("bn32", (16, 4), 512, False, {"block_n": 32}),
    ("bm128", (16, 4), 512, False, {"block_m": 128}),
    # block_m=64 -> n_up = 1..8 across query blocks, so odd n_up > 1 is covered.
    ("bm64", (16, 4), 512, False, {"block_m": 64}),
    ("iglp0", (16, 4), 512, False, {"iglp": True}),
    ("iglp1", (16, 4), 512, False, {"iglp": True, "iglp_mode": 1}),
    ("kmajor", (16, 4), 512, False, {"pv_loop_order": "k_major"}),
    ("ostore1", (16, 4), 512, False, {"o_store_width": 1}),
    ("ostore2", (16, 4), 512, False, {"o_store_width": 2}),
    ("pvprio", (16, 4), 512, False, {"pv_priority": 1}),
    ("pvfence", (16, 4), 512, False, {"pv_sched_fence_mask": 0}),
    ("persist_intl", (16, 4), 512, True, {"interleave": True}),
    ("persist_qbmaj", (16, 4), 512, True, {"persist_decode": "qb_major"}),
    ("persist_hkvmaj", (16, 4), 512, True, {"persist_decode": "hkv_major"}),
    ("skv_gt_sq", (16, 4), 1024, False, {}),
    ("mha", (16, 16), 512, False, {}),
    ("gqa8", (32, 4), 512, False, {}),
]


# KDB/VPF require BOTH persistent=True and block_n=64. Keep the CFVST-only
# coverage on either grid; never generate an illegal positive pipeline test.
_CFVST_PIPELINE_MODES = (
    (1, False, "cfvst_only"),
    (2, False, "kdb_only"),
    (1, True, "vpf_only"),
    (2, True, "kdb_vpf"),
)
_CFVST_KNOB_CASES = [
    pytest.param(*row[1:], nbuf, vpf, id=f"{row[0]}-{mode}")
    for row in _CFVST_KNOB_ROWS
    for nbuf, vpf, mode in _CFVST_PIPELINE_MODES
    if (nbuf == 1 and not vpf) or (row[3] and row[4].get("block_n", 64) == 64)
]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "heads,skv,persistent,knobs,lds_num_buffers,v_reg_prefetch",
    _CFVST_KNOB_CASES,
)
def test_cfvst_knob_matrix_numeric(
    heads, skv, persistent, knobs, lds_num_buffers, v_reg_prefetch
):
    hq, hkv = heads
    sq, d = 512, 128
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(5)
    q = operand(rng, (1, sq, hq, d), "bf16")
    k = operand(rng, (1, skv, hkv, d), "bf16")
    v = operand(rng, k.shape, k.dtype)
    ref, _ = dense_reference(q, k, v, scale)

    base = _as_gfx942_spec(_spec("bf16", d, hq, hkv, persistent, batch=1, sq=sq))
    spec = dataclasses.replace(
        base,
        seqlen_kv=skv,
        use_cfvst=True,
        lds_num_buffers=lds_num_buffers,
        v_reg_prefetch=v_reg_prefetch,
        **knobs,
    )
    if persistent:
        spec = _multi_item_persistent(spec)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, f"gate no longer accepts a row it used to open: {why}"
    out = filled(q.shape, q.dtype)
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
    assert_close(out, ref, attention_tolerance("bf16"))
    # KDB and VPF are performance-only changes. Compare their outputs
    # against the same CFVST kernel with both optimizations disabled.
    if lds_num_buffers == 2 or v_reg_prefetch:
        baseline_spec = dataclasses.replace(
            spec,
            lds_num_buffers=1,
            v_reg_prefetch=False,
        )

        baseline_out = filled(q.shape, q.dtype)

        run_attention_dense_torch(
            spec=baseline_spec,
            q=q,
            k=k,
            v=v,
            out=baseline_out,
            scale=scale,
        )

        assert same_bits(host_values(out), host_values(baseline_out)), (
            f"KDB/VPF changed BF16 output bits: "
            f"{knobs}, nbuf={lds_num_buffers}, "
            f"vpf={v_reg_prefetch}"
        )


@requires_gfx942_gpu
@pytest.mark.gpu
class TestDenseLseNumericGfx942:
    """Direct-runner LSE coverage on gfx942; no dispatcher or hipDNN feature implied.

    Every random-input row also requires O to be bitwise identical to the LSE-off
    kernel: LSE must not perturb O, keyless rows included (test_narrow_o_store runs
    that comparison on a keyless shape).
    """

    @pytest.mark.parametrize("dtype", ["fp16", "bf16"])
    @pytest.mark.parametrize("d", [64, 128])
    @pytest.mark.parametrize("heads", [(8, 8), (8, 2)], ids=["mha", "gqa"])
    @pytest.mark.parametrize(
        "persistent", [False, True], ids=["ordinary", "persistent"]
    )
    @pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
    def test_output_and_lse(self, dtype, d, heads, persistent, causal):
        hq, hkv = heads
        spec = _lse_spec(dtype, d, hq, hkv, persistent, causal=causal, batch=2)
        scale = 0.5
        rng = np.random.default_rng(11)
        q = operand(rng, (2, 512, hq, d), dtype)
        k = operand(rng, (2, 512, hkv, d), dtype)
        v = operand(rng, k.shape, k.dtype)
        out, lse, off_out = _run_lse_and_off(spec, q, k, v, scale)
        ref, lse_ref = dense_reference(q, k, v, scale, causal=causal)
        assert_close(out, ref, attention_tolerance(dtype))
        assert_close(lse, lse_ref, LSE_TOLERANCE)
        assert same_values(out, off_out)

    @pytest.mark.parametrize(
        "sq,skv", [(256, 64), (512, 512)], ids=["zero_trip", "multi_tile"]
    )
    @pytest.mark.parametrize(
        "persistent,lds_num_buffers,v_reg_prefetch",
        [
            (False, 1, False),
            (True, 1, False),
            (True, 2, False),
            (True, 1, True),
            (True, 2, True),
        ],
        ids=[
            "ordinary_cfvst",
            "persistent_cfvst",
            "persistent_kdb",
            "persistent_vpf",
            "persistent_kdb_vpf",
        ],
    )
    def test_cfvst_pipeline_lse_modes(
        self, persistent, sq, skv, lds_num_buffers, v_reg_prefetch
    ):
        """LSE uses the final tile's row max in all independent pipeline modes.

        A stale max shifts LSE by (m_new - m_old) * ln2; at n_up=1
        (zero_trip) the pipeline loop does not run at all. Both grids are
        exercised, including the persistent multi-work-item handoff.
        """
        spec = dataclasses.replace(
            _lse_spec("bf16", 128, 8, 2, persistent, batch=1, sq=512),
            seqlen_q=sq,
            seqlen_kv=skv,
            use_cfvst=True,
            lds_num_buffers=lds_num_buffers,
            v_reg_prefetch=v_reg_prefetch,
        )
        if persistent:
            spec = _multi_item_persistent(spec)
        scale = 1.0 / math.sqrt(128)
        rng = np.random.default_rng(7)
        q = operand(rng, (1, sq, 8, 128), "bf16")
        k = operand(rng, (1, skv, 2, 128), "bf16")
        v = operand(rng, k.shape, k.dtype)
        out, lse, off_out = _run_lse_and_off(spec, q, k, v, scale)
        ref, lse_ref = dense_reference(q, k, v, scale, causal=True)
        assert_close(out, ref, attention_tolerance("bf16"))
        assert_close(lse, lse_ref, LSE_TOLERANCE)
        assert same_values(out, off_out)

    @pytest.mark.parametrize("dtype", ["fp16", "bf16"])
    @pytest.mark.parametrize("d", [64, 128])
    @pytest.mark.parametrize(
        "persistent", [False, True], ids=["ordinary", "persistent"]
    )
    def test_sliding_window_lse(self, dtype, d, persistent):
        spec = _lse_spec(dtype, d, 8, 2, persistent, sliding_window=128)
        scale = 0.5
        rng = np.random.default_rng(13)
        q = operand(rng, (1, 512, 8, d), dtype)
        k = operand(rng, (1, 512, 2, d), dtype)
        v = operand(rng, k.shape, k.dtype)
        out, lse, off_out = _run_lse_and_off(spec, q, k, v, scale)
        ref, lse_ref = dense_reference(q, k, v, scale, causal=True, window=128)
        assert_close(out, ref, attention_tolerance(dtype))
        assert_close(lse, lse_ref, LSE_TOLERANCE)
        assert same_values(out, off_out)

    @pytest.mark.parametrize("width", [1, 2])
    @pytest.mark.parametrize(
        "persistent", [False, True], ids=["ordinary", "persistent"]
    )
    def test_narrow_o_store(self, width, persistent):
        """BF16 store widths 1/2: keyless rows are zero, keyed rows match the
        reference, and O is bitwise the LSE-off kernel's at the same width on the
        same keyless shape."""
        from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

        def lse_spec(seqlen_k):
            return dataclasses.replace(
                tuning_spec_with_knobs(
                    AttentionRequest(
                        batch=1,
                        nhead_q=4,
                        nhead_k=1,
                        seqlen_q=256,
                        seqlen_k=seqlen_k,
                        hdim_q=128,
                        hdim_v=128,
                        arch="gfx942",
                        mask_type=1,
                        dtype="bf16",
                        sliding_window=64,
                        emit_lse=True,
                    ),
                    "gfx942_dense",
                    {"persistent": bool(persistent), "o_store_width": width},
                ).kernel_spec,
                emit_lse=True,
            )

        spec = lse_spec(64)
        assert spec.o_store_width == width
        scale = 0.5
        rng = np.random.default_rng(17)
        q = operand(rng, (1, 256, 4, 128), "bf16")
        k = operand(rng, (1, 64, 1, 128), q.dtype)
        v = operand(rng, k.shape, k.dtype)
        out = filled(q.shape, q.dtype)
        lse = filled((1, 4, 256, 1), "fp32")
        run_attention_dense_torch(
            spec=spec, q=q, k=k, v=v, out=out, lse=lse, scale=scale
        )
        ref, lse_ref = dense_reference(q, k, v, scale, causal=True, window=64)
        # Rows 0..126 see at least one key; rows 127.. see none.
        o = values(out)
        assert_close(o[:, :127], ref[:, :127], attention_tolerance("bf16"))
        assert same_values(o[:, 127:], np.zeros_like(o[:, 127:]))
        lse_got = values(lse)
        finite = np.isfinite(lse_ref)
        assert_close(lse_got[finite], lse_ref[finite], LSE_TOLERANCE)
        assert np.array_equal(np.isneginf(lse_got), np.isneginf(lse_ref))

        # LSE off on the same keyless shape: the width-1/2 store must write O exactly
        # as the LSE-on kernel does, keyless rows included.
        on_out, _, off_out = _run_lse_and_off(spec, q, k, v, scale)
        assert same_values(on_out, out)
        assert same_values(off_out, out)

    @pytest.mark.parametrize("dtype", ["fp16", "bf16"])
    @pytest.mark.parametrize(
        "persistent", [False, True], ids=["ordinary", "persistent"]
    )
    @pytest.mark.parametrize("with_sink", [False, True], ids=["no-sink", "sink"])
    def test_empty_window_rows(self, dtype, persistent, with_sink):
        """Sq256/Skv64/window64: rows 63/126/127 see 64/1/0 keys (analytic LSE).

        With sinks a row with no key has the sink as its only mass, so its LSE is
        the sink logit rather than -inf."""
        from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

        spec = dataclasses.replace(
            tuning_spec_with_knobs(
                AttentionRequest(
                    batch=1,
                    nhead_q=4,
                    nhead_k=1,
                    seqlen_q=256,
                    seqlen_k=64,
                    hdim_q=128,
                    hdim_v=128,
                    arch="gfx942",
                    mask_type=1,
                    dtype=dtype,
                    sliding_window=64,
                    use_sinks=with_sink,
                    emit_lse=True,
                ),
                "gfx942_dense",
                {"persistent": bool(persistent)},
            ).kernel_spec,
            emit_lse=True,
        )
        q = filled((1, 256, 4, 128), dtype, 0.0)
        k = filled((1, 64, 1, 128), dtype, 0.0)
        v = filled(k.shape, dtype, 1.0)
        out = filled(q.shape, q.dtype)
        lse = filled((1, 4, 256, 1), "fp32")
        sinks = upload([-2.0, 0.0, 1.0, 2.0], dtype) if with_sink else None
        run_attention_dense_torch(
            spec=spec, q=q, k=k, v=v, out=out, lse=lse, scale=0.5, sinks=sinks
        )
        analytic_lse = window64_analytic_lse(4, sinks)
        ref, lse_ref = dense_reference(
            q, k, v, 0.5, causal=True, window=64, sinks=sinks
        )
        lse_got = values(lse)
        finite = np.isfinite(analytic_lse)
        assert max_abs_error(lse_got[finite], analytic_lse[finite]) < 1e-5
        assert max_abs_error(lse_ref[finite], analytic_lse[finite]) < 1e-5
        assert np.array_equal(np.isneginf(lse_got), np.isneginf(analytic_lse))
        assert_close(out, ref, attention_tolerance(dtype))
        o = values(out)
        assert same_values(o[:, 127:], np.zeros_like(o[:, 127:]))
        if with_sink:
            expected = np.broadcast_to(
                values(sinks)[None, :, None, None], (1, 4, 129, 1)
            )
            assert max_abs_error(lse_got[:, :, 127:], values(expected)) < 1e-5
        else:
            assert np.isneginf(lse_got[:, :, 127:]).all()

    @pytest.mark.parametrize(
        "failure",
        [
            "missing",
            "unexpected",
            "dtype",
            "shape",
            "layout",
            "device",
            "overlap_q",
            "overlap_k",
            "overlap_v",
            "overlap_out",
            "companion",
        ],
    )
    def test_lse_buffer_errors(self, failure):
        spec = _lse_spec("bf16", 128, 4, 1, False, batch=2, sq=256)
        q = DeviceArray.zeros((2, 256, 4, 128), "bf16")
        k = DeviceArray.zeros((2, 256, 1, 128), "bf16")
        v = DeviceArray.zeros(k.shape, "bf16")
        out = filled(q.shape, q.dtype)
        lse = DeviceArray.zeros((2, 4, 256, 1), "fp32")
        if failure == "missing":
            lse = None
        elif failure == "unexpected":
            spec = dataclasses.replace(spec, emit_lse=False)
        elif failure == "dtype":
            lse = DeviceArray.zeros(lse.shape, "bf16")
        elif failure == "shape":
            lse = DeviceArray.zeros(lse.shape[:-1], "fp32")
        elif failure == "layout":
            # The first column of a [2, 4, 256, 2] buffer: strided, not packed.
            lse = DeviceArray(np.zeros((2, 4, 256, 2), np.float32), shape=lse.shape)
        elif failure == "device":
            lse = HostArray(lse.shape, "fp32", device=None)
        elif failure in {"overlap_q", "overlap_k", "overlap_v", "overlap_out"}:
            array = {
                "overlap_q": q,
                "overlap_k": k,
                "overlap_v": v,
                "overlap_out": out,
            }[failure]
            # A second view of the real input/output allocation, not a copy.
            lse = Alias(array, lse.shape, "fp32")
        elif failure == "companion":
            k = HostArray(k.shape, "bf16", device=None)
        with pytest.raises(ValueError):
            run_attention_dense_torch(
                spec=spec, q=q, k=k, v=v, out=out, lse=lse, scale=0.5
            )

    def test_dispatched_lse(self):
        """Request -> dispatch -> bind -> launch fills a caller-owned LSE buffer."""
        from dispatch.attention import (
            AttentionRequest,
            attention_execution_candidates,
            dispatch_attention,
        )

        candidate = next(
            c for c in attention_execution_candidates() if c.spec_id == "gfx942_dense"
        )
        result = dispatch_attention(
            AttentionRequest(
                batch=2,
                nhead_q=8,
                nhead_k=2,
                seqlen_q=512,
                seqlen_k=512,
                hdim_q=128,
                hdim_v=128,
                arch="gfx942",
                mask_type=1,
                dtype="bf16",
                algorithm=candidate.algorithm,
                spec_id="gfx942_dense",
                emit_lse=True,
            )
        )
        scale = 0.5
        rng = np.random.default_rng(23)
        q = operand(rng, (2, 512, 8, 128), "bf16")
        k = operand(rng, (2, 512, 2, 128), q.dtype)
        v = operand(rng, k.shape, k.dtype)
        out = filled(q.shape, q.dtype)
        lse = filled((2, 8, 512, 1), "fp32")
        tensors = {"q": q, "k": k, "v": v, "out": out}
        with pytest.raises(ValueError):
            result.bind_torch(tensors, scale=scale).launch()
        result.bind_torch({**tensors, "lse": lse}, scale=scale).launch()
        ref, lse_ref = dense_reference(q, k, v, scale, causal=True)
        assert_close(out, ref, attention_tolerance("bf16"))
        assert_close(lse, lse_ref, LSE_TOLERANCE)

    @pytest.mark.parametrize(
        "persistent,decode",
        [
            (False, "qb_major"),
            (True, "qb_major"),
            (True, "hkv_major"),
        ],
        ids=["ordinary", "persistent_qb", "persistent_hkv"],
    )
    def test_lse_runtime_shape_reuse(self, persistent, decode):
        """One LSE binary serves different B/Sq/Hq/Hkv values and writes each row.

        This directly guards the runtime LSE index ``((b*Hq+h)*Sq+q)`` and the two
        persistent work-item decoders introduced by #12859.
        """
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx942.attention_dense import _DENSE_LAUNCHER_CACHE

        configs = [(1, 512, 8, 2), (2, 1024, 16, 4)]
        specs = [
            _lse_spec(
                "bf16",
                128,
                hq,
                hkv,
                persistent,
                batch=batch,
                sq=sq,
                persist_decode=decode,
            )
            for batch, sq, hq, hkv in configs
        ]
        assert all(s.runtime_shape for s in specs)
        off_specs = [dataclasses.replace(spec, emit_lse=False) for spec in specs]
        keys = {
            attention_dense_cache_key(spec, arch="gfx942") for spec in specs + off_specs
        }
        assert len(keys) == 2, "LSE-on/off should each reuse one runtime-shape binary"
        old_entries = {key: _DENSE_LAUNCHER_CACHE.pop(key, None) for key in keys}
        scale = 0.5
        launchers = []
        try:
            for index, spec in enumerate(specs):
                rng = np.random.default_rng(29 + index)
                q = operand(
                    rng, (spec.batch, spec.seqlen_q, spec.num_query_heads, 128), "bf16"
                )
                k = operand(
                    rng, (spec.batch, spec.seqlen_kv, spec.num_kv_heads, 128), q.dtype
                )
                v = operand(rng, k.shape, k.dtype)
                out, lse, off_out = _run_lse_and_off(spec, q, k, v, scale)
                ref, lse_ref = dense_reference(q, k, v, scale, causal=True)
                assert_close(out, ref, attention_tolerance("bf16"))
                assert_close(lse, lse_ref, LSE_TOLERANCE)
                assert same_values(out, off_out)
                launchers.append(_launcher_for(spec))
            assert launchers[0] is not None
            assert launchers[0] is launchers[1]
            assert _launcher_for(off_specs[-1]) is not launchers[0]
        finally:
            for key, entry in old_entries.items():
                _DENSE_LAUNCHER_CACHE.pop(key, None)
                if entry is not None:
                    _DENSE_LAUNCHER_CACHE[key] = entry


class TestDensePagedNumeric:
    """Paged K/V (block_tables indirection) on the default grid."""

    @requires_gfx942_gpu
    @pytest.mark.gpu
    def test_one_kernel_serves_two_cache_sizes(self):
        check_one_single_sequence_kernel_serves_two_caches(
            _spec, run_attention_dense_torch, _launcher_for
        )

    @requires_gfx942_gpu
    @pytest.mark.gpu
    @pytest.mark.parametrize("dtype", ["fp16", "bf16"])
    @pytest.mark.parametrize("block_size", [16, 32, 64])
    @pytest.mark.parametrize("sq,window", [(1024, 256), (2048, 1024), (1024, 0)])
    @pytest.mark.parametrize("d", [128, 64])
    def test_paged_matches_dense_bit_exact(self, dtype, block_size, sq, window, d):
        """A paged cache must give the same bits as the dense K/V it was scattered
        from, and match the float64 causal (sliding-window) reference.

        The pages land at randomly permuted physical ids in a cache twice the
        needed size, and every unused page is NaN, so a wrong page or in-page row
        reads a NaN page or the wrong keys rather than a near miss. block_size
        16/32/64 covers 4, 2 and 1 pages per 64-key tile. The dense run takes the
        paged spec's V path (cfvst at D128), for identical arithmetic.
        """
        self._check_paged(dtype, block_size, sq, sq, window, d)

    @requires_gfx942_gpu
    @pytest.mark.gpu
    @pytest.mark.parametrize(
        "d,sq,window,block_size,dtype",
        [
            pytest.param(128, 1024, 256, 16, "fp16", id="128-1024-256-16-fp16"),
            pytest.param(128, 1024, 256, 64, "bf16", id="128-1024-256-64-bf16"),
            pytest.param(128, 2048, 0, 16, "bf16", id="128-2048-0-16-bf16"),
            pytest.param(128, 2048, 0, 64, "fp16", id="128-2048-0-64-fp16"),
            pytest.param(64, 1024, 256, 16, "bf16", id="64-1024-256-16-bf16"),
            pytest.param(64, 1024, 256, 64, "fp16", id="64-1024-256-64-fp16"),
            pytest.param(64, 2048, 0, 16, "fp16", id="64-2048-0-16-fp16"),
            pytest.param(64, 2048, 0, 64, "bf16", id="64-2048-0-64-bf16"),
        ],
    )
    def test_paged_persistent_matches_dense_bit_exact(
        self, dtype, block_size, sq, window, d
    ):
        """Paged on the persistent body: the same bits as contiguous K/V there."""
        self._check_paged(dtype, block_size, sq, sq, window, d, persistent=True)

    @requires_gfx942_gpu
    @pytest.mark.gpu
    @pytest.mark.parametrize("dtype", ["fp16", "bf16"])
    def test_paged_dma_v_matches_dense_bit_exact(self, dtype):
        """D128 with cfvst off: V takes the async DMA copy and its page lookup."""
        self._check_paged(dtype, 16, 1024, 1024, 256, 128, use_cfvst=False)

    @requires_gfx942_gpu
    @pytest.mark.gpu
    @pytest.mark.parametrize(
        "sq,sk,window",
        [
            pytest.param(512, 2048, 0, id="top-left-512x2048"),
            pytest.param(2048, 512, 0, id="top-left-2048x512"),
            pytest.param(1024, 512, 128, id="swa-empty-rows-1024x512"),
        ],
    )
    def test_paged_cross_length_matches_dense(self, sq, sk, window):
        """Top-left causal with ``seqlen_q != seqlen_kv``, and rows whose window holds
        no key."""
        self._check_paged("fp16", 16, sq, sk, window, 128)

    @requires_gfx942_gpu
    @pytest.mark.gpu
    def test_dispatched_paged(self):
        """Request -> dispatch -> bind -> launch, with the block count taken from the
        cache at bind."""
        window = 1024
        _, q, k, v, out = run_dispatched_paged("gfx942", "gfx942_dense", window=window)
        assert np.isfinite(values(out)).all()
        scale = 1.0 / math.sqrt(q.shape[-1])
        ref, _ = dense_reference(q, k, v, scale, window=window)
        assert_close(out, ref, attention_tolerance("fp16"))

    @requires_gfx942_gpu
    @pytest.mark.gpu
    # Pairwise rows over the axes (the persistent body takes one length, so it
    # has no cross-length rows): paging is orthogonal to dtype and the LSE output.
    @pytest.mark.parametrize(
        "dtype,persistent,emit_lse,sq,sk,window,d",
        [
            pytest.param(
                "fp16", False, False, 1024, 1024, 256, 128, id="swa-d128-out-grid-fp16"
            ),
            pytest.param(
                "bf16", False, True, 1024, 1024, 256, 128, id="swa-d128-lse-grid-bf16"
            ),
            pytest.param(
                "fp16",
                True,
                False,
                1024,
                1024,
                256,
                128,
                id="swa-d128-out-persist-fp16",
            ),
            pytest.param(
                "bf16", True, True, 1024, 1024, 256, 128, id="swa-d128-lse-persist-bf16"
            ),
            pytest.param(
                "fp16", False, True, 2048, 2048, 0, 64, id="causal-d64-lse-grid-fp16"
            ),
            pytest.param(
                "bf16", False, False, 2048, 2048, 0, 64, id="causal-d64-out-grid-bf16"
            ),
            pytest.param(
                "fp16", True, True, 2048, 2048, 0, 64, id="causal-d64-lse-persist-fp16"
            ),
            pytest.param(
                "bf16", True, False, 2048, 2048, 0, 64, id="causal-d64-out-persist-bf16"
            ),
            pytest.param(
                "fp16",
                False,
                False,
                1024,
                512,
                128,
                128,
                id="swa-empty-rows-1024x512-out-grid-fp16",
            ),
            pytest.param(
                "bf16",
                False,
                True,
                1024,
                512,
                128,
                128,
                id="swa-empty-rows-1024x512-lse-grid-bf16",
            ),
            pytest.param(
                "fp16",
                False,
                True,
                1024,
                512,
                128,
                128,
                id="swa-empty-rows-1024x512-lse-grid-fp16",
            ),
        ],
    )
    def test_paged_sinks_matches_dense_bit_exact(
        self, dtype, persistent, emit_lse, sq, sk, window, d
    ):
        """Sinks with paged K/V: the same O (and LSE) bits as contiguous K/V with
        sinks, and the sink reference; rows whose window holds no key give O = 0
        and LSE = the sink logit."""
        self._check_paged(
            dtype,
            16,
            sq,
            sk,
            window,
            d,
            persistent=persistent,
            sinks=True,
            emit_lse=emit_lse,
        )

    @staticmethod
    def _check_paged(
        dtype,
        block_size,
        sq,
        sk,
        window,
        d,
        use_cfvst=None,
        persistent=False,
        sinks=False,
        emit_lse=False,
    ):
        def make_specs(num_kv_blocks):
            # The shipped paged spec (its tile can differ from the contiguous
            # one's), and its contiguous twin on the same tile and V path.
            shipped = _spec(
                dtype,
                d,
                16,
                4,
                False,
                sq=sq,
                sk=sk,
                sliding_window=window,
                kv_block_size=block_size,
            )
            paged_spec = dataclasses.replace(
                shipped, num_kv_blocks=num_kv_blocks, use_cfvst=use_cfvst
            )
            dense_spec = dataclasses.replace(
                paged_spec,
                paged=False,
                block_size=0,
                num_kv_blocks=0,
                use_cfvst=paged_spec.resolved_use_cfvst(),
            )
            if persistent:
                paged_spec = dataclasses.replace(paged_spec, persistent=True)
                dense_spec = dataclasses.replace(dense_spec, persistent=True)
            return paged_spec, dense_spec

        check_paged_matches_dense(
            make_specs,
            run_attention_dense_torch,
            dtype,
            block_size,
            sq,
            sk,
            window,
            d,
            sinks=sinks,
            emit_lse=emit_lse,
            label=f"{persistent=} {use_cfvst=}",
        )


# All following cases are within the BF16 D128 causal BN64 persistent gate.
# Unlike the unsplit pipeline, diagonal split has TWO processing loops; K/V
# publication and the running softmax state cross that loop boundary.
@pytest.mark.parametrize(
    "lds_num_buffers,v_reg_prefetch,lds_row_pad",
    [
        (1, False, 8),  # CFVST alone: no pipeline, split loops only.
        (2, False, 8),
        (1, True, 8),
        (2, True, 8),
        (2, True, 4),  # Measured full optimization (pad4 + dsplit).
    ],
    ids=["cfvst_only", "kdb", "vpf", "kdb_vpf", "winner_pad4"],
)
@pytest.mark.parametrize(
    "sq,skv",
    [(256, 64), (512, 192), (512, 512)],
    ids=["single_tile", "odd_k_tiles", "split_loop_boundary"],
)
@requires_gfx942_gpu
@pytest.mark.gpu
def test_cfvst_pipeline_diag_split_numeric(
    sq, skv, lds_num_buffers, v_reg_prefetch, lds_row_pad
):
    """Validate CFVST alone, each pipeline and the pad4/dsplit winner on GPU.

    NP=3 forces work-item LDS reuse and a ragged grid; the same Q/K/V inputs
    exercise split and unsplit code paths against a true FP32 causal oracle.
    """
    hq, hkv, d = 16, 4, 128
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(47)
    q = operand(rng, (1, sq, hq, d), "bf16")
    k = operand(rng, (1, skv, hkv, d), "bf16")
    v = operand(rng, k.shape, k.dtype)
    ref, _ = dense_reference(q, k, v, scale)  # top-left causal

    base = _as_gfx942_spec(_spec("bf16", d, hq, hkv, True, sq=sq))
    split = _multi_item_persistent(
        dataclasses.replace(
            base,
            seqlen_kv=skv,
            use_cfvst=True,
            lds_num_buffers=lds_num_buffers,
            v_reg_prefetch=v_reg_prefetch,
            lds_row_pad=lds_row_pad,
            causal_diag_split=True,
        )
    )
    ok, why = supports_attention_dense(split, arch="gfx942")
    assert ok, why
    unsplit = dataclasses.replace(split, causal_diag_split=False)
    out = filled(q.shape, q.dtype)
    control = filled(q.shape, q.dtype)
    for spec, output in ((split, out), (unsplit, control)):
        run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=output, scale=scale)
    assert np.isfinite(values(out)).all()
    assert_close(out, ref, attention_tolerance("bf16"))
    assert_close(control, ref, attention_tolerance("bf16"))
    assert same_bits(host_values(out), host_values(control)), (
        "causal_diag_split changed BF16 output bits in the pipeline: "
        f"Sq={sq} Skv={skv} KDB={lds_num_buffers == 2} "
        f"VPF={v_reg_prefetch} pad={lds_row_pad}"
    )


@pytest.mark.parametrize("sq,skv", [(256, 64), (512, 192), (512, 512)])
@requires_gfx942_gpu
@pytest.mark.gpu
def test_cfvst_pipeline_pad4_dsplit_lse_numeric(sq, skv):
    """The full split pipeline must compute LSE from the FINAL tile's row max."""
    hq, hkv, d = 16, 4, 128
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(53)
    q = operand(rng, (1, sq, hq, d), "bf16")
    k = operand(rng, (1, skv, hkv, d), "bf16")
    v = operand(rng, k.shape, k.dtype)
    spec = _multi_item_persistent(
        dataclasses.replace(
            _lse_spec("bf16", d, hq, hkv, True, sq=sq),
            seqlen_kv=skv,
            use_cfvst=True,
            lds_num_buffers=2,
            v_reg_prefetch=True,
            lds_row_pad=4,
            causal_diag_split=True,
        )
    )
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    out, lse, off_out = _run_lse_and_off(spec, q, k, v, scale)
    ref, lse_ref = dense_reference(q, k, v, scale, causal=True)
    assert_close(out, ref, attention_tolerance("bf16"))
    assert_close(lse, lse_ref, LSE_TOLERANCE)
    assert same_values(out, off_out)


@pytest.mark.parametrize("block_m", [64, 512])
@requires_gfx942_gpu
@pytest.mark.gpu
def test_cfvst_pipeline_extreme_legal_block_m_numeric(block_m):
    """Keep the BN64 pipeline valid at both ends of the implemented BM tuning axis."""
    hq, hkv, d, sq = 16, 4, 128, 512
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(59)
    q = operand(rng, (1, sq, hq, d), "bf16")
    k = operand(rng, (1, sq, hkv, d), "bf16")
    v = operand(rng, k.shape, k.dtype)
    spec = _multi_item_persistent(
        dataclasses.replace(
            _as_gfx942_spec(_spec("bf16", d, hq, hkv, True, sq=sq)),
            block_m=block_m,
            use_cfvst=True,
            lds_num_buffers=2,
            v_reg_prefetch=True,
        )
    )
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    out = filled(q.shape, q.dtype)
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
    assert_close(out, dense_reference(q, k, v, scale)[0], attention_tolerance("bf16"))


@requires_gfx942_gpu
@pytest.mark.gpu
def test_cfvst_kdb_vpf_pipeline_reuses_runtime_shape_binary():
    """Same combined pipeline launcher, different B/S/Hq/Hkv and distinct inputs."""
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from kernels.gfx942.attention_dense import _DENSE_LAUNCHER_CACHE

    shape_rows = [(1, 512, 16, 4), (2, 1024, 32, 8)]
    specs = []
    for batch, sq, hq, hkv in shape_rows:
        base = _as_gfx942_spec(
            _spec(
                "bf16",
                128,
                hq,
                hkv,
                True,
                batch=batch,
                sq=sq,
                persist_decode="qb_major",
            )
        )
        spec = dataclasses.replace(
            base,
            num_persistent=3,
            use_cfvst=True,
            lds_num_buffers=2,
            v_reg_prefetch=True,
        )
        assert supports_attention_dense(spec, arch="gfx942")[0]
        assert spec.runtime_shape
        specs.append(spec)
    keys = [attention_dense_cache_key(s, arch="gfx942") for s in specs]
    assert keys[0] == keys[1], "same runtime-shape kernel must have one cache key"
    old_entry = _DENSE_LAUNCHER_CACHE.pop(keys[0], None)
    try:
        launchers = []
        for i, spec in enumerate(specs):
            rng = np.random.default_rng(61 + i)
            shape = (spec.batch, spec.seqlen_q, spec.num_query_heads, 128)
            kv_shape = (spec.batch, spec.seqlen_kv, spec.num_kv_heads, 128)
            q = operand(rng, shape, "bf16")
            k = operand(rng, kv_shape, "bf16")
            v = operand(rng, k.shape, k.dtype)
            out = filled(q.shape, q.dtype)
            scale = 1.0 / math.sqrt(128)
            run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
            ref, _ = dense_reference(q, k, v, scale)
            assert_close(out, ref, attention_tolerance("bf16"))
            launchers.append(_launcher_for(spec))
        assert launchers[0] is not None
        assert launchers[0] is launchers[1], "pipeline recompiled across runtime shapes"
    finally:
        _DENSE_LAUNCHER_CACHE.pop(keys[0], None)
        if old_entry is not None:
            _DENSE_LAUNCHER_CACHE[keys[0]] = old_entry


def _paged_varlen_spec(
    lens, block_size, d, dtype, num_kv_blocks, window=0, hq=16, hkv=4
):
    """The shipped (varlen) spec of a paged request for ``lens``, on a cache of
    ``num_kv_blocks``."""
    from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

    longest = max(lens)
    spec = tuning_spec_with_knobs(
        AttentionRequest(
            batch=len(lens),
            nhead_q=hq,
            nhead_k=hkv,
            seqlen_q=longest,
            seqlen_k=longest,
            hdim_q=d,
            hdim_v=d,
            arch="gfx942",
            mask_type=1,
            dtype=dtype,
            sliding_window=window,
            layout="paged",
            kv_block_size=block_size,
        ),
        "gfx942_dense",
        {},
    ).kernel_spec
    return dataclasses.replace(spec, num_kv_blocks=num_kv_blocks)


@requires_gfx942_gpu
@pytest.mark.gpu
class TestDensePagedVarlenNumeric(PagedVarlenNumeric):
    """Packed sequences (``cu_seqlens_q``) over a paged K/V cache with per-sequence
    ``kv_lens``: Q and KV tails inside a sequence, empty sequences."""

    run = staticmethod(run_attention_dense_torch)
    varlen_spec = staticmethod(_paged_varlen_spec)
    # Whole query tiles too: the gfx942 single-sequence kernel has no ragged Q path.
    whole_tile_lens = (256, 768, 512)

    def check_window_spec(self, spec, dtype, window, d):
        if (dtype, window, d) != ("fp16", 256, 128):
            return
        # The geometry the paged_swa_fp16_bm128_bn32_wskip golden pins.
        assert (spec.block_m, spec.block_n) == (128, 32)
        assert spec.window_wave_skip

    @staticmethod
    def single_spec(n, num_kv_blocks, block_size, d):
        return single_sequence_paged_spec(
            _paged_varlen_spec([n], block_size, d, "fp16", num_kv_blocks)
        )

    @staticmethod
    def launcher_cache_and_key():
        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx942.attention_dense import _DENSE_LAUNCHER_CACHE

        return _DENSE_LAUNCHER_CACHE, lambda spec: attention_dense_cache_key(
            spec, arch="gfx942"
        )


class TestDensePagedVarlenBottomRightNumeric:
    """Paged varlen + ``causal_bottom_right``: each sequence's diagonal is shifted
    by its own ``kv_len - q_len`` at run time."""

    # A mid-tile shift first, shift 0 on a sequence spanning several query blocks,
    # an empty query over cached keys, a large shift on a 17-row query, a whole-tile
    # shift, and a mid-tile shift on several query blocks with a partial last one.
    _Q_LENS = (100, 300, 0, 17, 65, 300)
    _KV_LENS = (491, 300, 50, 1017, 129, 777)

    @classmethod
    def _make_spec(cls, diag_split=True):
        """The shipped spec of a bottom-right paged request (dispatch turns on
        ``causal_diag_split``); ``diag_split=False`` takes the all-masked loop."""
        from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

        def make_spec(
            lens, block_size, d, dtype, num_kv_blocks, window=0, hq=16, hkv=4
        ):
            spec = tuning_spec_with_knobs(
                AttentionRequest(
                    batch=len(lens),
                    nhead_q=hq,
                    nhead_k=hkv,
                    seqlen_q=max(cls._Q_LENS),
                    seqlen_k=max(lens),
                    hdim_q=d,
                    hdim_v=d,
                    arch="gfx942",
                    mask_type=2,
                    dtype=dtype,
                    sliding_window=window,
                    layout="paged",
                    kv_block_size=block_size,
                ),
                "gfx942_dense",
                {},
            ).kernel_spec
            assert spec.varlen and spec.causal_bottom_right and spec.causal_diag_split
            return dataclasses.replace(
                spec, num_kv_blocks=num_kv_blocks, causal_diag_split=diag_split
            )

        return make_spec

    @requires_gfx942_gpu
    @pytest.mark.gpu
    @pytest.mark.parametrize(
        "dtype,d,block_size,diag_split",
        [
            ("fp16", 128, 16, True),
            ("fp16", 64, 64, True),
            ("bf16", 128, 32, True),
            ("fp16", 128, 16, False),
        ],
    )
    def test_paged_varlen_matches_per_sequence_reference(
        self, dtype, d, block_size, diag_split
    ):
        """Over the poisoned paged cache: the diagonal start, KV bound and mask of
        later blocks, dead rows over a partial KV tile. A kernel that applied one
        shift to every sequence, or none, must not also match."""
        q_lens, kv_lens = self._Q_LENS, self._KV_LENS
        inputs, out, scale = check_paged_varlen(
            run_attention_dense_torch,
            self._make_spec(diag_split),
            kv_lens,
            block_size,
            d,
            dtype,
            0,
            q_lens=q_lens,
            bottom_right=True,
        )
        got = values(out)
        first_shift = kv_lens[0] - q_lens[0]
        # A top-left diagonal ``shift`` keys to the right: every sequence shifted
        # alike.
        controls = {
            name: inputs.reference(scale, right_bound=shift)[0]
            for name, shift in (("top-left", 0), ("first-sequence", first_shift))
        }
        for b, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
            if q_len == 0:
                continue
            rows = inputs.rows(b)
            name = f"{dtype} D{d} pgd{block_size} seq{b} {q_len}x{kv_len}"
            for control, shift in (("top-left", 0), ("first-sequence", first_shift)):
                if shift == kv_len - q_len:
                    continue
                gap = np.abs(controls[control][rows] - got[rows]).max()
                assert gap > 0.1, f"{name}: output also matches the {control} shift"

    @requires_gfx942_gpu
    @pytest.mark.gpu
    @pytest.mark.parametrize("dtype,d", [("fp16", 128), ("bf16", 64)])
    def test_paged_varlen_sinks_matches_per_sequence_reference(self, dtype, d):
        """Sinks with the per-sequence shift: each row's softmax also holds the sink."""
        check_paged_varlen(
            run_attention_dense_torch,
            self._make_spec(),
            self._KV_LENS,
            16,
            d,
            dtype,
            0,
            q_lens=self._Q_LENS,
            bottom_right=True,
            sinks=True,
        )

    @requires_gfx942_gpu
    @pytest.mark.gpu
    @pytest.mark.parametrize("dtype,d", [("fp16", 128), ("bf16", 64)])
    def test_paged_varlen_forced_i64_matches_i32_bit_exact(self, dtype, d):
        """The per-sequence shift with i64 page bases reads the same pages as with
        i32 ones."""
        check_i64_matches_i32(
            run_attention_dense_torch,
            self._make_spec(),
            self._KV_LENS,
            16,
            d,
            dtype,
            0,
            q_lens=self._Q_LENS,
        )


@requires_gfx942_gpu
@pytest.mark.gpu
class TestDensePagedI64Numeric(PagedI64Numeric):
    run = staticmethod(run_attention_dense_torch)
    varlen_spec = staticmethod(_paged_varlen_spec)

    @staticmethod
    def paged_spec(dtype, d, sq, window, block_size, num_kv_blocks, **fields):
        return dataclasses.replace(
            _spec(
                dtype,
                d,
                16,
                4,
                False,
                sq=sq,
                sliding_window=window,
                kv_block_size=block_size,
            ),
            num_kv_blocks=num_kv_blocks,
            **fields,
        )

    @staticmethod
    def dense_spec(d, sq):
        return _spec("fp16", d, 16, 4, False, sq=sq)


# --------------------------------------------------------------------------- #
# QK lookahead (qk_lookahead) and the xcd_local persistent decode
# --------------------------------------------------------------------------- #
# (batch, S, Hkv): one query block (S 256), several with unmasked tiles, and
# work counts below and far above the 304 persistent CTAs (many grid-stride
# rounds). Hq 32: the measured layout.
_QKLA_SHAPES = [
    (1, 256, 8),
    (1, 1024, 8),
    (1, 2048, 16),
    (2, 1536, 16),
    (16, 1024, 8),
    (16, 512, 16),
]


def _qkla_request(batch, sq, hkv, spec_id, skv=None, hq=32):
    from dispatch.attention import AttentionRequest

    return AttentionRequest(
        batch=batch,
        nhead_q=hq,
        nhead_k=hkv,
        seqlen_q=sq,
        seqlen_k=sq if skv is None else skv,
        hdim_q=128,
        hdim_v=128,
        arch="gfx942",
        mask_type=1,
        dtype="bf16",
        spec_id=spec_id,
    )


# The QK-lookahead pipeline as a gfx942_dense knob pin: the flag, its prerequisites
# and the xcd_local decode it runs on.
_QKLA_KNOBS = dict(
    qk_lookahead=True,
    block_m=256,
    lds_num_buffers=2,
    v_reg_prefetch=True,
    causal_diag_split=True,
    lds_row_pad=0,
    persist_decode="xcd_local",
)


def _qkla_spec(batch, sq, hkv, skv=None, hq=32):
    """The QK-lookahead spec, through dispatch: ``_QKLA_KNOBS`` pinned on
    ``gfx942_dense``."""
    from dispatch.attention import tuning_spec_with_knobs

    spec = tuning_spec_with_knobs(
        _qkla_request(batch, sq, hkv, "gfx942_dense", skv, hq),
        "gfx942_dense",
        _QKLA_KNOBS,
    ).kernel_spec
    assert spec.qk_lookahead
    return spec


def _run_bf16(spec, batch, sq, hkv, *, skv=None, scale=None, seed=0, hq=32):
    """Run ``spec`` on random bf16 inputs. The output starts as NaN, so a tile the
    kernel never writes fails the comparison, between zero guard rows, which must
    survive the launch (a store outside O, e.g. from the O-through-LDS epilogue)."""
    skv = sq if skv is None else skv
    rng = np.random.default_rng(seed)
    q = operand(rng, (batch, sq, hq, 128), "bf16")
    k = operand(rng, (batch, skv, hkv, 128), "bf16")
    v = operand(rng, (batch, skv, hkv, 128), "bf16")
    out = guarded((batch, sq, hq, 128), "bf16", float("nan"), guard_fill=0.0)
    scale = 1.0 / math.sqrt(128) if scale is None else scale
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
    assert guard_intact(out, 0.0), "the launch wrote outside the output"
    return q, k, v, out, scale


def _assert_close_to_sdpa(
    spec, batch, sq, hkv, label, *, skv=None, scale=None, seed=0, hq=32
):
    """``spec`` against the float64 reference with the top-left causal mask (Skv
    may differ from Sq)."""
    skv = sq if skv is None else skv
    q, k, v, out, scale = _run_bf16(
        spec, batch, sq, hkv, skv=skv, scale=scale, seed=seed, hq=hq
    )
    assert_close(
        out,
        dense_reference(q, k, v, scale, causal=True)[0],
        attention_tolerance("bf16"),
        f"{label} b{batch} Sq{sq} Skv{skv} Hq{hq} Hkv{hkv} ({spec.kernel_name()})",
    )


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("batch,sq,hkv", _QKLA_SHAPES)
def test_qk_lookahead_xcd_local_numeric_vs_fp32_sdpa(batch, sq, hkv):
    """The QK-lookahead spec (on xcd_local, the only decode it runs on) against
    fp32 SDPA."""
    spec = _qkla_spec(batch, sq, hkv)
    assert spec.persist_decode == "xcd_local"
    _assert_close_to_sdpa(spec, batch, sq, hkv, "qk_lookahead/xcd_local")


# Free knobs the qk_lookahead gate accepts and that change its IR.
_QKLA_FREE_KNOBS = [
    pytest.param({"use_exp2_fast": False}, id="plain_exp2"),
    pytest.param({"pv_loop_order": "k_major"}, id="kmajor"),
]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("knobs", _QKLA_FREE_KNOBS)
@pytest.mark.parametrize("batch,sq,hkv", [(1, 1024, 8), (16, 1024, 8)])
def test_qk_lookahead_free_knobs_numeric_vs_fp32_sdpa(batch, sq, hkv, knobs):
    """Every knob the qk_lookahead gate leaves free and that changes its IR is
    checked against fp32 SDPA."""
    spec = dataclasses.replace(_qkla_spec(batch, sq, hkv), **knobs)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, f"gate no longer accepts a row it used to open: {why}"
    _assert_close_to_sdpa(spec, batch, sq, hkv, f"qk_lookahead {knobs}")


# qk_lookahead on persistent decodes other than xcd_local: the kernel accepts it on
# each (dispatch offers only xcd_local), so the body is checked on them too. Hq 32,
# Hkv 8, NP 304; B 2 (one round) and B 16 (2048 items: several grid-stride rounds,
# ragged last round).
_QKLA_OTHER_DECODES = ["qb_major", "hkv_major", "bt_hkv_minor"]
_QKLA_OTHER_DECODE_SHAPES = [
    pytest.param(2, 1024, id="b2-s1024"),
    pytest.param(16, 1024, id="b16-s1024"),
]


def _qkla_on_decode(batch, sq, decode):
    """The dispatch QK-lookahead spec with its decode replaced by ``decode`` (a
    kernel the gate accepts but dispatch does not offer)."""
    return dataclasses.replace(_qkla_spec(batch, sq, 8), persist_decode=decode)


@pytest.mark.parametrize("batch,sq", _QKLA_OTHER_DECODE_SHAPES)
@pytest.mark.parametrize("decode", _QKLA_OTHER_DECODES)
def test_qk_lookahead_other_decode_specs_are_legal(decode, batch, sq):
    """Host check for the GPU test below: the spec keeps qk_lookahead on the
    persistent grid at NP 304 on ``decode``, and the gate accepts it."""
    spec = _qkla_on_decode(batch, sq, decode)
    assert spec.qk_lookahead and spec.persistent and spec.num_persistent == 304
    assert spec.resolved_persist_decode == decode
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("batch,sq", _QKLA_OTHER_DECODE_SHAPES)
@pytest.mark.parametrize("decode", _QKLA_OTHER_DECODES)
def test_qk_lookahead_other_decode_numeric_vs_fp32_sdpa(decode, batch, sq):
    """qk_lookahead on ``decode`` against fp32 SDPA, at the tolerance of the
    xcd_local rows."""
    spec = _qkla_on_decode(batch, sq, decode)
    _assert_close_to_sdpa(spec, batch, sq, 8, f"qk_lookahead/{decode}")


def test_qk_lookahead_shapes_cover_multiple_grid_stride_rounds():
    """Anti-vacuity: at least one numeric shape gives each of the 304 CTAs more
    than two work items with a ragged last round, so the hand-off between items
    on one CTA runs."""
    np_ = 304
    works = [-(-sq // 256) * 32 * batch for batch, sq, _ in _QKLA_SHAPES]
    assert any(w > 2 * np_ and w % np_ for w in works), works


# (Sq, Skv) with Skv != Sq, top-left causal. Skv 64 and 192 give an odd number of
# K tiles, so the last tile lands in the other K/V slot.
_QKLA_CROSS_LENGTHS = [(256, 64), (256, 192), (512, 192), (512, 1024), (1024, 512)]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("sq,skv", _QKLA_CROSS_LENGTHS)
def test_qk_lookahead_cross_length_numeric_vs_fp32_sdpa(sq, skv):
    spec = _qkla_spec(4, sq, 8, skv)
    assert spec.seqlen_q == sq and spec.seqlen_kv == skv
    _assert_close_to_sdpa(spec, 4, sq, 8, "qk_lookahead cross-length", skv=skv)


def _nan_guarded_operand(rng, shape, dtype):
    """Standard normals stored as ``dtype`` in a :func:`guarded` array whose guard
    rows (a whole batch before and after it) hold NaN, so the last batch ends where
    the trailing NaN guard starts: a read past the tensor poisons the output."""
    from rocke.numeric import storage

    array = guarded(shape, dtype, 0.0, guard_fill=float("nan"))
    buffer = array.read()
    lead = (buffer.shape[0] - shape[0]) // 2
    buffer[lead : lead + shape[0]] = storage.encode(
        rng.standard_normal(tuple(shape)), dtype
    )
    array.write(buffer)
    return array


# (Sq, Skv) for the NaN-guarded K/V tail: one K tile (Skv 64: K(j+1) and K(j+2)
# both clamp to it) and three (Skv 192: the last two steps clamp K(j+2)), on one
# and two query blocks.
_QKLA_KV_TAIL_LENGTHS = [
    pytest.param(256, 64, id="sq256-skv64"),
    pytest.param(256, 192, id="sq256-skv192"),
    pytest.param(512, 192, id="sq512-skv192"),
]


@pytest.mark.parametrize("sq,skv", _QKLA_KV_TAIL_LENGTHS)
def test_qk_lookahead_kv_tail_specs_are_legal(sq, skv):
    """Host check for the GPU test below: the qk_lookahead spec at each length is
    the xcd_local pipeline the gate accepts."""
    spec = _qkla_spec(3, sq, 8, skv)
    assert spec.persist_decode == "xcd_local" and spec.seqlen_kv == skv
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("sq,skv", _QKLA_KV_TAIL_LENGTHS)
def test_qk_lookahead_reads_no_kv_past_the_tensors(sq, skv):
    """K and V sit between NaN guard rows, the last batch's rows ending at the
    trailing guard. The clamped K lookahead (the K(j+2) DMA of the last tiles) and
    the swizzled K / V^T addressing must read only the tensors: the output stays
    finite and within the bf16 tolerance of the float64 reference, and the guards
    are unchanged."""
    # No qk_lookahead on-vs-off bit comparison: the lookahead body keeps per-half
    # row sums and adds the halves once after the KV loop (the default body adds
    # them every tile), so its rounding differs and bit equality does not apply.
    batch, hq, hkv = 3, 32, 8
    spec = _qkla_spec(batch, sq, hkv, skv)
    rng = np.random.default_rng(11)
    q = operand(rng, (batch, sq, hq, 128), "bf16")
    k = _nan_guarded_operand(rng, (batch, skv, hkv, 128), "bf16")
    v = _nan_guarded_operand(rng, (batch, skv, hkv, 128), "bf16")
    out = guarded((batch, sq, hq, 128), "bf16", float("nan"), guard_fill=0.0)
    scale = 1.0 / math.sqrt(128)
    run_attention_dense_torch(spec=spec, q=q, k=k, v=v, out=out, scale=scale)
    assert guard_intact(out, 0.0), "the launch wrote outside the output"
    assert guard_intact(k, float("nan")) and guard_intact(v, float("nan"))
    assert np.isfinite(values(out)).all(), "a K/V guard row reached the output"
    assert_close(
        out,
        dense_reference(q, k, v, scale, causal=True)[0],
        attention_tolerance("bf16"),
        f"qk_lookahead K/V tail b{batch} Sq{sq} Skv{skv} ({spec.kernel_name()})",
    )


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_qk_lookahead_non_default_scale(scale):
    """Softmax scales well above 1/sqrt(D), at the bound
    test_dense_non_default_scale uses."""
    spec = _qkla_spec(16, 1024, 8)
    _assert_close_to_sdpa(spec, 16, 1024, 8, f"qk_lookahead scale={scale}", scale=scale)


@requires_gfx942_gpu
@pytest.mark.gpu
def test_qk_lookahead_reuses_runtime_shape_binary():
    """One qk_lookahead launcher serves different B/S/Hkv with distinct inputs."""
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from kernels.gfx942.attention_dense import _DENSE_LAUNCHER_CACHE

    # (batch, S, Hq, Hkv): the head counts change between launches too.
    shape_rows = [
        (1, 512, 32, 8),
        (2, 1024, 32, 16),
        (2, 1024, 8, 1),
        (1, 768, 64, 4),
    ]
    specs = [_qkla_spec(batch, sq, hkv, hq=hq) for batch, sq, hq, hkv in shape_rows]
    assert all(s.runtime_shape for s in specs)
    keys = [attention_dense_cache_key(s, arch="gfx942") for s in specs]
    assert len(set(keys)) == 1, "same runtime-shape kernel must have one cache key"
    old_entry = _DENSE_LAUNCHER_CACHE.pop(keys[0], None)
    try:
        launchers = []
        for i, (spec, (batch, sq, hq, hkv)) in enumerate(zip(specs, shape_rows)):
            _assert_close_to_sdpa(
                spec, batch, sq, hkv, "qk_lookahead reuse", seed=61 + i, hq=hq
            )
            launchers.append(_launcher_for(spec))
        assert launchers[0] is not None
        assert all(
            lau is launchers[0] for lau in launchers
        ), "qk_lookahead recompiled across shapes"
    finally:
        _DENSE_LAUNCHER_CACHE.pop(keys[0], None)
        if old_entry is not None:
            _DENSE_LAUNCHER_CACHE[keys[0]] = old_entry


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("batch,sq,hkv", [(1, 2048, 8), (16, 1024, 16)])
def test_xcd_local_default_body_numeric_vs_fp32_sdpa(batch, sq, hkv):
    """xcd_local is a plain persist_decode value, so it also runs the default
    body (no qk_lookahead)."""
    spec = dataclasses.replace(
        _spec("bf16", 128, 32, hkv, True, batch=batch, sq=sq),
        persist_decode="xcd_local",
    )
    assert not spec.qk_lookahead and spec.num_persistent == 304
    _assert_close_to_sdpa(spec, batch, sq, hkv, "xcd_local/default body")


# (batch, S, Hq, Hkv) beyond Hq 32. xcd_local gives each of the 8 XCDs Hq / 8 Q
# heads, so these cover a GQA ratio below, equal to and above Hq / 8 (a kv head
# spread over several XCDs), MQA, Hq 64 and an odd query-block count (S 768).
_QKLA_HEAD_LAYOUTS = [
    (1, 1024, 8, 8),
    (2, 1024, 8, 1),
    (4, 1536, 16, 4),
    (1, 768, 64, 8),
    (16, 512, 64, 4),
]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("batch,sq,hq,hkv", _QKLA_HEAD_LAYOUTS)
def test_qk_lookahead_head_layouts_numeric_vs_fp32_sdpa(batch, sq, hq, hkv):
    spec = _qkla_spec(batch, sq, hkv, hq=hq)
    assert spec.persist_decode == "xcd_local" and spec.runtime_shape
    _assert_close_to_sdpa(spec, batch, sq, hkv, "qk_lookahead/head layout", hq=hq)


# (batch, S, Hq, Hkv) one xcd_local binary serves, straddling the 304 CTAs the
# way the other decodes' sets do. W = NQB * Hq * B:
#   W=40   < NP, NQB 1, GQA 5 (a non-power-of-2 magic), 5 heads per XCD
#   W=320  in (NP, 2*NP)
#   W=384  MHA
#   W=608  == 2*NP, odd B, GQA 4 above Hq / 8 = 2
#   W=1536 > 2*NP, W % NP = 16, Hq 64
#   W=24   odd NQB 3, MQA, one head per XCD
_XCD_LOCAL_CONFIGS = (
    (1, 256, 40, 8),
    (2, 1024, 40, 8),
    (2, 1536, 32, 32),
    (19, 512, 16, 4),
    (3, 2048, 64, 8),
    (1, 768, 8, 1),
)


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype,window",
    [pytest.param("fp16", 0, id="fp16"), pytest.param("bf16", 1024, id="swa1024")],
)
def test_xcd_local_one_persistent_binary_serves_every_head_layout(dtype, window):
    """The one-binary check the other persistent decodes run, on xcd_local: one
    binary, runtime B / S / Hq / Hkv, every layout against fp32 SDPA."""
    test_one_persistent_binary_serves_every_shape_and_head_config(
        dtype, "xcd_local", False, window, _XCD_LOCAL_CONFIGS
    )


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype,causal", [("bf16", True), ("fp16", True), ("bf16", False)]
)
def test_dispatched_packed_single_sequence(dtype, causal):
    """One packed sequence (``layout='ragged'``, ``batch=1``) dispatches to the dense
    kernel, writes the bits the contiguous layout writes, and matches fp32 SDPA.

    The packed tensors are ``[S, H, D]`` with an int32 ``[0, S]`` ``cu_seqlens``
    pair; the binding views them as the one ``[1, S, H, D]`` row, so ``out`` is
    written in place and equals the contiguous launch's.
    """
    from dispatch.attention import AttentionRequest, dispatch_attention

    sq, hq, hkv, d = 2048, 32, 8, 128

    def request(layout):
        return AttentionRequest(
            batch=1,
            nhead_q=hq,
            nhead_k=hkv,
            seqlen_q=sq,
            seqlen_k=sq,
            hdim_q=d,
            hdim_v=d,
            arch="gfx942",
            mask_type=1 if causal else 0,
            dtype=dtype,
            layout=layout,
        )

    packed = dispatch_attention(request("ragged"))
    contiguous = dispatch_attention(request("dense"))
    assert packed.candidate.name == contiguous.candidate.name
    assert packed.spec.path == "dense"

    rng = np.random.default_rng(7)
    scale = 1.0 / math.sqrt(d)
    q = operand(rng, (sq, hq, d), dtype)
    k = operand(rng, (sq, hkv, d), dtype)
    v = operand(rng, (sq, hkv, d), dtype)
    cu = DeviceArray(np.array([0, sq], dtype=np.int32), "int32")

    def rows(array):
        return array.view((1, *array.shape))

    out = filled((sq, hq, d), dtype)
    packed.bind_torch(
        {"q": q, "k": k, "v": v, "out": out, "cu_seqlens_q": cu, "cu_seqlens_k": cu},
        scale=scale,
    ).launch()
    out_rows = filled((1, sq, hq, d), dtype)
    contiguous.bind_torch(
        {"q": rows(q), "k": rows(k), "v": rows(v), "out": out_rows}, scale=scale
    ).launch()

    assert same_bits(host_values(out), host_values(out_rows)[0])
    ref = dense_reference(rows(q), rows(k), rows(v), scale, causal=causal)[0]
    assert_close(out, ref[0], attention_tolerance(dtype))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
