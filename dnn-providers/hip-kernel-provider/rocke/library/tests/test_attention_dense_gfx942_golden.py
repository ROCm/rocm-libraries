# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Golden LLVM-IR byte-stability test for the gfx942 dense flash-attn kernel.

Hashes the Python-lowered LLVM IR (SHA256) of representative gfx942 ``attention_dense``
specs and compares against a checked-in per-flavor golden fixture, catching any
unintended codegen drift across the P1-P4 lever set. Pure text lowering -- no GPU / no
comgr required.

Fixture schema ``attention_dense_gfx942.ir_golden_sha256/v2``: each case records either
its own ``sha256`` or a ``differential_config`` index into the emitter gate's
``parity/golden/llvm_gfx_all.json`` digests, which owns that hash. Lowered byte counts
are no longer recorded or asserted; the SHA-256 alone pins the text.

Every flavor in ``LLVM_FLAVORS`` is checked from any host, through the shared
``rocke.core.ir_golden`` comparator, so a newly added flavor fails here until the
fixture is re-blessed.

Covers the acceptance matrix: D64/D128 x bf16/fp16 x default/persistent x GQA, causal
and full, plus sliding-window (W128/W256, both grids, D64/D128) and sinks (alone and
combined), and the ragged on-chip padding path at self- and cross-length. Every case is
in the gfx942 supported set; varlen is rejected on gfx942, so unlike the gfx950
sibling it is absent here. The opt-in bf16 D128
K-double-buffer (``lds_num_buffers=2``) and V-register-prefetch
(``v_reg_prefetch=True``) knobs are pinned individually and together on supported
persistent grids (including LSE); no shipped default reaches the new pipeline paths.
The ``bias_*`` cases pin the additive-bias bodies (both grids, LSE, sinks, windows, the
diagonal split, D64, the bias geometry the dispatch factory builds, and both load
widths: each pinned explicitly where the policy picks the other); every other case is a
bias-off kernel, so they also pin that the bias code emits nothing with the bias off.
The opt-in ``qk_lookahead`` body is pinned on the gfx942-only ``xcd_local`` decode (the
one dispatch offers it on), with its plain-exp2 and k_major variants, and ``xcd_local``
is also pinned on the default body.

Both D64 K-LDS layouts are pinned so drift on either is caught:
  * ``default_d64_*``  -- specs built DIRECTLY with ``lds_k_group_pad=0``: the UNPADDED
    layout, i.e. the A/B baseline the pad's ~2x is measured against.
  * ``dispatch_d64_*`` -- specs built through the gfx942 dispatch factory
    (``attention_tuning_spec(req, "gfx942_dense")``), which inherits the shared default pad -> this GUARDS the padded
    IR the shipped D64 path actually emits. Building via the dispatch spec (rather than
    hard-coding the pad) means these cases auto-track any future D64 tuning change, so
    re-blessing stays a one-command operation across the kernel's evolution.

The C++ mirror (``platform/cpp/instances/gfx942/attention_dense_spec.cpp`` and
``library/cpp/instances/gfx942/attention_dense*.cpp``) is held byte-identical to this
Python builder without pybind by the paired emitters
``library/tests/parity/attention_dense_gfx942_emit.{py,c}``, driven in CI by
``rocke_library_gfx942_dense_builder_pytest`` (``test_attention_dense_gfx942_builder.py``),
which covers every IR body of this golden plus the broader lever space across all four
LLVM flavors and canonical IR. Where the optional ``rocke_library_engine`` binding is
built, ``test_attention_ir_cpp_parity.py`` and ``test_attention_dense_gfx942_binding.py``
also compare every ``_case_specs`` entry directly through the pybind module. This golden
remains the Python dispatch-tracking regression pin.

COLLECTION: this is a CPU lane (pure text lowering). CI runs it in the installed attention
CPU lane (``rocke_library_attention_cpu_pytest``, listed in ``library/tests/ctest_lists.cmake``).
By hand it is collected by the library runner ``library/tests/run_all.py`` (default,
non-``gpu`` lane) -- NOT by ``platform/tests/run_all.py``, which cannot reach the library
tree (the one-way library -> platform dependency rule). Run it and re-bless manually:

    cd rocke/library
    python tests/run_all.py --only dense_gfx942          # runs this + the build lane
    PYTHONPATH=../platform/python:. python tests/test_attention_dense_gfx942_golden.py --write

Re-bless ONLY the gfx942 fixture; this test never reads or writes the gfx950 golden.
"""

import functools
import hashlib
import json
import sys
from pathlib import Path

_GOLDEN = (
    Path(__file__).resolve().parent / "golden" / "attention_dense_gfx942_ir_sha256.json"
)
# This golden's name in the golden index, printed in its re-record command.
_GOLDEN_NAME = "attention_dense_gfx942"
_ARCH = "gfx942"

# Pin the ``library/`` root ahead of everything on sys.path. When this file is run
# directly (``python tests/...golden.py --write``) Python puts ``tests/`` on sys.path[0],
# where ``tests/dispatch/`` would otherwise shadow the real ``library/dispatch`` package
# that the dispatch-built (kpad-ON) golden cases import. Harmless under pytest.
_LIB_ROOT = str(Path(__file__).resolve().parent.parent)
if sys.path and sys.path[0] != _LIB_ROOT:
    sys.path.insert(0, _LIB_ROOT)


def _case_specs():
    """cid -> the spec the case builds. Small Sq keeps the IR compact
    while covering CFVST on the default grid and KDB/VPF on persistent decodes.

    Two families of builders:
      * ``mk`` builds an ``AttentionDenseSpec`` DIRECTLY. The D64 cases pass
        ``lds_k_group_pad=0`` explicitly, pinning the UNPADDED K layout -- keep them:
        that layout is the A/B baseline, and nothing else in the fixture covers it now
        that the shared field defaults the pad ON.
      * ``mk_dispatch`` routes a request through the gfx942 dispatch factory
        (``attention_tuning_spec(req, "gfx942_dense")``), so the emitted spec carries whatever the SHIPPED path folds in
        (for D64: the inherited K row-group pad + the bf16 ``waves_per_eu`` bump). These
        GUARD the IR that actually ships. Because they re-derive the spec from the
        dispatch policy rather than hard-coding the levers, a future D64 tuning change is
        captured automatically on the next re-bless -- no per-lever edits here."""
    from kernels.gfx942.attention_dense import (
        AttentionDenseSpec,
        Gfx942AttentionDenseSpec,
    )
    from dispatch.attention import AttentionRequest, attention_tuning_spec

    base = dict(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=16,
        num_kv_heads=4,
        head_size=128,
        causal=True,
        dtype="bf16",
        block_n=64,
    )

    def mk(**over):
        d = dict(base)
        d.update(over)
        gfx942_only = (
            d.get("emit_lse", False)
            or d.get("window_wave_skip", False)
            or any(k in d for k in ("lds_num_buffers", "v_reg_prefetch"))
        )
        spec_type = Gfx942AttentionDenseSpec if gfx942_only else AttentionDenseSpec
        return spec_type(**d)

    def mk_gfx942(**over):
        d = dict(base)
        d.update(over)
        return Gfx942AttentionDenseSpec(**d)

    def mk_dispatch(**over):
        """Build via the gfx942 dispatch spec so the case tracks the SHIPPED config
        (incl. the inherited D64 K row-group pad and the ``waves_per_eu`` bump). Small
        Sq keeps the auto persistent decision on the default grid, matching the ``mk``
        D64 cases so the ONLY delta vs. the unpadded golden is the shipped pad."""
        req = AttentionRequest(
            batch=base["batch"],
            nhead_q=base["num_query_heads"],
            nhead_k=base["num_kv_heads"],
            seqlen_q=base["seqlen_q"],
            seqlen_k=base["seqlen_kv"],
            hdim_q=over.get("head_size", base["head_size"]),
            hdim_v=over.get("head_size", base["head_size"]),
            arch=_ARCH,
            mask_type=1 if over.get("causal", base["causal"]) else 0,
            dtype=over.get("dtype", base["dtype"]),
            sliding_window=over.get("sliding_window", 0),
            use_sinks=over.get("use_sinks", False),
            emit_lse=over.get("emit_lse", False),
            use_attn_bias=over.get("use_attn_bias", False),
        )
        return attention_tuning_spec(req, "gfx942_dense").kernel_spec

    return {
        # --- default grid: dtype x head_size x causal/full x GQA/MHA x block_n ---
        "attention_dense_gfx942/default_d128_bf16_causal": mk(),
        "attention_dense_gfx942/default_d128_fp16_causal": mk(dtype="fp16"),
        # UNPADDED D64 (lds_k_group_pad=0): the A/B baseline layout. Explicit, because
        # the shared field defaults the pad ON -- without it nothing pins this codegen.
        "attention_dense_gfx942/default_d64_bf16_causal": mk(
            head_size=64, lds_k_group_pad=0
        ),
        "attention_dense_gfx942/default_d64_fp16_causal": mk(
            head_size=64, dtype="fp16", lds_k_group_pad=0
        ),
        # --- SHIPPED D64 path: dispatch inherits the shared K row-group pad (both
        #     dtypes) + the bf16 waves_per_eu bump. These guard the padded IR that
        #     actually ships; the unpadded default_d64_* cases above pin the other. ---
        "attention_dense_gfx942/dispatch_d64_bf16_causal": mk_dispatch(head_size=64),
        "attention_dense_gfx942/dispatch_d64_fp16_causal": mk_dispatch(
            head_size=64, dtype="fp16"
        ),
        "attention_dense_gfx942/default_d128_fp16_full": mk(dtype="fp16", causal=False),
        "attention_dense_gfx942/default_d128_bf16_mha": mk(
            num_query_heads=16, num_kv_heads=16
        ),
        "attention_dense_gfx942/default_d128_fp16_gqa16_8": mk(
            dtype="fp16", num_kv_heads=8
        ),
        # bn128 at D64: exercises the block_n=128 tiling; D64 keeps K_lds+V_lds
        # (2*128*64*2 = 32 KB) within the gfx942 64 KB budget (bn128 at D128 is 68 KB
        # -> correctly rejected, so it is not a golden case).
        "attention_dense_gfx942/default_d64_bf16_bn128": mk(head_size=64, block_n=128),
        # --- persistent (grid-stride) grid + both decodes ---
        "attention_dense_gfx942/persist_d128_bf16_qbmaj": mk(
            persistent=True, num_persistent=304, persist_decode="qb_major"
        ),
        "attention_dense_gfx942/persist_d128_fp16_hkvmaj": mk(
            dtype="fp16",
            persistent=True,
            num_persistent=304,
            persist_decode="hkv_major",
        ),
        "attention_dense_gfx942/persist_d128_bf16_intl": mk(
            persistent=True, num_persistent=304, interleave=True
        ),
        # D64 persistent locks the 2-rows/instr packed DMA loader on the persistent
        # builder (the default_d64 cases only exercise the default grid).
        "attention_dense_gfx942/persist_d64_fp16_qbmaj": mk(
            head_size=64,
            dtype="fp16",
            persistent=True,
            num_persistent=304,
            persist_decode="qb_major",
        ),
        "attention_dense_gfx942/persist_d64_bf16_hkvmaj": mk(
            head_size=64,
            persistent=True,
            num_persistent=304,
            persist_decode="hkv_major",
        ),
        # --- sliding-window (SWA): start_tile KV-loop prune + in-tile lower mask.
        #     W % block_n == 0 (128, 256 = 2, 4 tiles at block_n=64). Default and
        #     persistent grids both pruned per work item; dispatch case guards the
        #     gfx942_dense sliding_window threading end to end. ---
        "attention_dense_gfx942/swa_d128_bf16_w128": mk(sliding_window=128),
        "attention_dense_gfx942/swa_d128_fp16_w256": mk(
            dtype="fp16", sliding_window=256
        ),
        "attention_dense_gfx942/persist_swa_d128_bf16_w128": mk(
            sliding_window=128,
            persistent=True,
            num_persistent=304,
            persist_decode="qb_major",
        ),
        "attention_dense_gfx942/dispatch_swa_d128_bf16_w128": mk_dispatch(
            sliding_window=128
        ),
        # Window spanning the query block (W >= block_m): three-phase band loop
        # (window-bound / mask-free / causal-bound) on the persistent grid, and the
        # narrow-band dispatch geometry for D64 bf16 (64-row blocks).
        "attention_dense_gfx942/persist_swa_d128_bf16_w256": mk(
            sliding_window=256,
            persistent=True,
            num_persistent=304,
            persist_decode="qb_major",
        ),
        "attention_dense_gfx942/dispatch_swa_sink_d64_bf16_w128": mk_dispatch(
            head_size=64, sliding_window=128, use_sinks=True
        ),
        # Wave-uniform skip of fully masked (wave, tile) pairs on the persistent grid
        # (the dispatch D128 case above covers the one-CTA-per-block grid).
        "attention_dense_gfx942/persist_swa_wskip_d128_fp16_w128": mk(
            dtype="fp16",
            sliding_window=128,
            block_m=128,
            block_n=32,
            persistent=True,
            num_persistent=304,
            persist_decode="qb_major",
            window_wave_skip=True,
        ),
        # D64 SWA: structurally distinct builder arm (packed 2-rows/DMA + K row-group
        # pad + wpe=4 tune). Numeric coverage is in _SWA_COHORT
        "attention_dense_gfx942/swa_d64_bf16_w128": mk(
            head_size=64, sliding_window=128
        ),
        # --- sinks: m/l seeded from sink_ptr[hq] once per work item, before the KV
        #     loop. Default and persistent grids (both decodes), full and causal,
        #     both head sizes, SWA-sink, and a dispatch case that guards the
        #     gfx942_dense.tuned_base_spec use_sinks threading end to end. ---
        "attention_dense_gfx942/sink_d128_bf16_causal": mk(use_sinks=True),
        "attention_dense_gfx942/sink_d128_fp16_full": mk(
            dtype="fp16", causal=False, use_sinks=True
        ),
        "attention_dense_gfx942/sink_d64_fp16_causal": mk(
            head_size=64, dtype="fp16", lds_k_group_pad=0, use_sinks=True
        ),
        "attention_dense_gfx942/persist_sink_d128_bf16_qbmaj": mk(
            persistent=True,
            num_persistent=304,
            persist_decode="qb_major",
            use_sinks=True,
        ),
        "attention_dense_gfx942/persist_sink_d128_fp16_hkvmaj": mk(
            dtype="fp16",
            persistent=True,
            num_persistent=304,
            persist_decode="hkv_major",
            use_sinks=True,
        ),
        "attention_dense_gfx942/swa_sink_d128_bf16_w128": mk(
            sliding_window=128, use_sinks=True
        ),
        "attention_dense_gfx942/persist_swa_sink_d128_bf16_w128": mk(
            sliding_window=128,
            persistent=True,
            num_persistent=304,
            persist_decode="qb_major",
            use_sinks=True,
        ),
        "attention_dense_gfx942/dispatch_sink_d64_bf16_causal": mk_dispatch(
            head_size=64, use_sinks=True
        ),
        # --- optional LSE output: ordinary epilogue, the persistent epilogue with
        #     keyless rows (window shorter than the distance to the last key), and the
        #     dispatcher path (AttentionRequest.emit_lse -> spec). ---
        "attention_dense_gfx942/lse_d128_bf16_causal": mk(emit_lse=True),
        "attention_dense_gfx942/lse_persist_empty_window_d128_bf16": mk(
            emit_lse=True,
            persistent=True,
            num_persistent=304,
            seqlen_q=256,
            seqlen_kv=64,
            sliding_window=64,
        ),
        "attention_dense_gfx942/dispatch_lse_d128_bf16_causal": mk_dispatch(
            emit_lse=True
        ),
        # --- sinks + LSE: a keyless row keeps the sink seed (m = sink * LOG2E,
        #     l = 1), so its LSE is the sink logit rather than -inf. Same geometry
        #     as the LSE empty-window case. ---
        # --- bottom-right causal (runtime diagonal offset) on both grids, the
        #     diagonal split, the KV-segment split, and the dispatcher path. ---
        "attention_dense_gfx942/br_d128_bf16": mk(
            seqlen_kv=1024, causal_bottom_right=True
        ),
        "attention_dense_gfx942/br_persist_d128_bf16": mk(
            seqlen_kv=1024,
            causal_bottom_right=True,
            persistent=True,
            num_persistent=304,
        ),
        "attention_dense_gfx942/br_dsplit_d64_bf16": mk_gfx942(
            head_size=64,
            seqlen_kv=1024,
            causal_bottom_right=True,
            causal_diag_split=True,
        ),
        "attention_dense_gfx942/br_dsplit_kvs4_d128_bf16": mk_gfx942(
            seqlen_kv=2048,
            causal_bottom_right=True,
            causal_diag_split=True,
            kv_segments=4,
            block_m=128,
        ),
        # Bottom-right at seqlen_q > seqlen_kv, baked: the first 203 rows see no key.
        "attention_dense_gfx942/br_keyless_ragged_400x197_d128_bf16": mk_gfx942(
            seqlen_q=400, seqlen_kv=197, ragged=True, causal_bottom_right=True
        ),
        "attention_dense_gfx942/br_keyless_ragged_400x197_d128_bf16_lse": mk_gfx942(
            seqlen_q=400,
            seqlen_kv=197,
            ragged=True,
            causal_bottom_right=True,
            emit_lse=True,
        ),
        # --- ragged (lengths that are not tile multiples): on-chip padding, the
        #     bounds-checked Q load, key-pad mask and guarded store. Self-length
        #     causal and cross-length full attention, as on gfx950. ---
        "attention_dense_gfx942/ragged_causal_sq500": mk(
            seqlen_q=500, seqlen_kv=500, ragged=True
        ),
        # Non-causal cross-length ragged is a gfx942-spec admission.
        "attention_dense_gfx942/ragged_full_cross_197x400": mk_gfx942(
            seqlen_q=197, seqlen_kv=400, ragged=True, causal=False
        ),
        "attention_dense_gfx942/lse_sink_persist_empty_window_d128_bf16": mk(
            emit_lse=True,
            use_sinks=True,
            persistent=True,
            num_persistent=304,
            seqlen_q=256,
            seqlen_kv=64,
            sliding_window=64,
        ),
        # --- Opt-in K double buffering and V register prefetch on the BF16 D128
        #     CFVST body (on by default), persistent grid only. Pin both persistent
        #     decodes and LSE; V LDS stays single-buffered. ---
        "attention_dense_gfx942/persist_bthkvmin_kdb_d128_bf16_causal": mk(
            lds_num_buffers=2,
            persistent=True,
            num_persistent=304,
            persist_decode="bt_hkv_minor",
        ),
        "attention_dense_gfx942/persist_bthkvmin_vpf_d128_bf16_causal": mk(
            v_reg_prefetch=True,
            persistent=True,
            num_persistent=304,
            persist_decode="bt_hkv_minor",
        ),
        "attention_dense_gfx942/persist_bthkvmin_kdbvpf_d128_bf16_causal": mk(
            lds_num_buffers=2,
            v_reg_prefetch=True,
            persistent=True,
            num_persistent=304,
            persist_decode="bt_hkv_minor",
        ),
        "attention_dense_gfx942/persist_kdb_d128_bf16_qbmaj": mk(
            lds_num_buffers=2,
            persistent=True,
            num_persistent=304,
            persist_decode="qb_major",
        ),
        "attention_dense_gfx942/persist_vpf_d128_bf16_qbmaj": mk(
            v_reg_prefetch=True,
            persistent=True,
            num_persistent=304,
            persist_decode="qb_major",
        ),
        "attention_dense_gfx942/persist_kdbvpf_d128_bf16_qbmaj": mk(
            lds_num_buffers=2,
            v_reg_prefetch=True,
            persistent=True,
            num_persistent=304,
            persist_decode="qb_major",
        ),
        # The last KV tile is folded in after the loop; the LSE epilogue must
        # use the final row max independently for both pipeline levers.
        "attention_dense_gfx942/lse_persist_bthkvmin_kdb_d128_bf16": mk(
            emit_lse=True,
            lds_num_buffers=2,
            persistent=True,
            num_persistent=304,
            persist_decode="bt_hkv_minor",
        ),
        "attention_dense_gfx942/lse_persist_bthkvmin_vpf_d128_bf16": mk(
            emit_lse=True,
            v_reg_prefetch=True,
            persistent=True,
            num_persistent=304,
            persist_decode="bt_hkv_minor",
        ),
        "attention_dense_gfx942/lse_persist_bthkvmin_kdbvpf_d128_bf16": mk(
            emit_lse=True,
            lds_num_buffers=2,
            v_reg_prefetch=True,
            persistent=True,
            num_persistent=304,
            persist_decode="bt_hkv_minor",
        ),
        # The measured final optimization: KDB + VPF + K pad4 + diagonal split.
        "attention_dense_gfx942/persist_bthkvmin_kdbvpf_pad4_dsplit": mk(
            lds_num_buffers=2,
            v_reg_prefetch=True,
            lds_row_pad=4,
            causal_diag_split=True,
            persistent=True,
            num_persistent=304,
            persist_decode="bt_hkv_minor",
        ),
        # Diagonal split with each pipeline lever alone: each flag-on path has its
        # own pin.
        "attention_dense_gfx942/persist_bthkvmin_kdb_dsplit_d128_bf16": mk(
            lds_num_buffers=2,
            causal_diag_split=True,
            persistent=True,
            num_persistent=304,
            persist_decode="bt_hkv_minor",
        ),
        "attention_dense_gfx942/persist_bthkvmin_vpf_dsplit_d128_bf16": mk(
            v_reg_prefetch=True,
            causal_diag_split=True,
            persistent=True,
            num_persistent=304,
            persist_decode="bt_hkv_minor",
        ),
        # --- additive bias (the same set as the platform harness's gfx942 bias rows,
        #     here at the library base shape): one bias add per tile ahead of the mask on
        #     both grids, the epilogue's live-row test with and without LSE and with
        #     sinks, the window loop prunes, the diagonal split, D64, the geometry the
        #     dispatch factory builds for a bias, and both load widths. The policy
        #     (``_use_bias_x4``) picks the 4-wide loads for every bias body, so the
        #     ``use_bias_x4=False`` rows keep the scalar body pinned.
        #     The cases above pin that none of it emits IR with the bias off. ---
        "attention_dense_gfx942/bias_d128_bf16_causal": mk_gfx942(
            use_additive_bias=True
        ),
        "attention_dense_gfx942/bias_persist_d128_bf16_causal": mk_gfx942(
            use_additive_bias=True, persistent=True, num_persistent=304
        ),
        "attention_dense_gfx942/bias_persist_hkvmaj_d128_fp16_causal": mk_gfx942(
            use_additive_bias=True,
            dtype="fp16",
            persistent=True,
            num_persistent=304,
            persist_decode="hkv_major",
        ),
        # A window without LSE or sinks: the O store masks the rows the window leaves
        # without a key, and the bias's live-row test joins that mask.
        "attention_dense_gfx942/bias_swa_d128_bf16_w128": mk_gfx942(
            use_additive_bias=True, sliding_window=128
        ),
        "attention_dense_gfx942/bias_persist_swa_d128_bf16_w128": mk_gfx942(
            use_additive_bias=True,
            sliding_window=128,
            persistent=True,
            num_persistent=304,
        ),
        "attention_dense_gfx942/bias_lse_swa_d128_bf16_w128": mk_gfx942(
            use_additive_bias=True, emit_lse=True, sliding_window=128
        ),
        "attention_dense_gfx942/bias_persist_lse_swa_d128_bf16_w128": mk_gfx942(
            use_additive_bias=True,
            emit_lse=True,
            sliding_window=128,
            persistent=True,
            num_persistent=304,
        ),
        "attention_dense_gfx942/bias_swa_wskip_d128_fp16_w128": mk_gfx942(
            use_additive_bias=True,
            dtype="fp16",
            sliding_window=128,
            block_m=128,
            block_n=32,
            window_wave_skip=True,
        ),
        "attention_dense_gfx942/bias_br_dsplit_d128_bf16": mk_gfx942(
            use_additive_bias=True,
            seqlen_kv=1024,
            causal_bottom_right=True,
            causal_diag_split=True,
        ),
        "attention_dense_gfx942/bias_d64_fp16_full": mk_gfx942(
            use_additive_bias=True, head_size=64, dtype="fp16", causal=False
        ),
        "attention_dense_gfx942/bias_sink_lse_d128_bf16_causal": mk_gfx942(
            use_additive_bias=True, use_sinks=True, emit_lse=True
        ),
        "attention_dense_gfx942/bias_x4_d128_bf16_causal": mk_gfx942(
            use_additive_bias=True, use_bias_x4=True
        ),
        "attention_dense_gfx942/bias_x4_persist_lse_d64_bf16_causal": mk_gfx942(
            use_additive_bias=True,
            use_bias_x4=True,
            emit_lse=True,
            head_size=64,
            persistent=True,
            num_persistent=304,
        ),
        "attention_dense_gfx942/bias_d64_bf16_causal": mk_gfx942(
            use_additive_bias=True, head_size=64
        ),
        "attention_dense_gfx942/bias_scalar_d64_bf16_causal": mk_gfx942(
            use_additive_bias=True, use_bias_x4=False, head_size=64
        ),
        "attention_dense_gfx942/bias_scalar_persist_lse_d64_bf16_causal": mk_gfx942(
            use_additive_bias=True,
            use_bias_x4=False,
            emit_lse=True,
            head_size=64,
            persistent=True,
            num_persistent=304,
        ),
        "attention_dense_gfx942/bias_scalar_d128_bf16_causal": mk_gfx942(
            use_additive_bias=True, use_bias_x4=False
        ),
        "attention_dense_gfx942/bias_scalar_persist_d128_bf16_causal": mk_gfx942(
            use_additive_bias=True,
            use_bias_x4=False,
            persistent=True,
            num_persistent=304,
        ),
        # fp16 D128, 256-row tile, no mask: the one-time scalar group, now 4-wide.
        "attention_dense_gfx942/bias_d128_fp16_full": mk_gfx942(
            use_additive_bias=True, dtype="fp16", causal=False
        ),
        # --- the bias geometry (128-row blocks on the one-CTA-per-block grid, 32-key
        #     tile at D128 and 64-key tile at D64, the decode order following the
        #     mask), spelled out so the body stays pinned whatever dispatch does ---
        "attention_dense_gfx942/bias_geom_d128_bf16_causal": mk_gfx942(
            use_additive_bias=True,
            block_m=128,
            block_n=32,
            nonpersist_decode="bt_hkv_minor",
        ),
        "attention_dense_gfx942/bias_geom_lse_d128_bf16_causal": mk_gfx942(
            use_additive_bias=True,
            emit_lse=True,
            block_m=128,
            block_n=32,
            nonpersist_decode="bt_hkv_minor",
        ),
        "attention_dense_gfx942/bias_geom_d128_fp16_full": mk_gfx942(
            use_additive_bias=True,
            dtype="fp16",
            causal=False,
            block_m=128,
            block_n=32,
            nonpersist_decode="qb_minor",
        ),
        "attention_dense_gfx942/bias_geom_d64_bf16_full": mk_gfx942(
            use_additive_bias=True,
            head_size=64,
            causal=False,
            block_m=128,
            nonpersist_decode="qb_minor",
        ),
        "attention_dense_gfx942/bias_geom_lse_d64_bf16_causal": mk_gfx942(
            use_additive_bias=True,
            head_size=64,
            emit_lse=True,
            block_m=128,
            nonpersist_decode="bt_hkv_minor",
        ),
        # --- the same through the dispatch factory: these track the SHIPPED bias
        #     geometry (and, for bf16 D64, its waves-per-eu) ---
        "attention_dense_gfx942/dispatch_bias_d128_bf16_causal": mk_dispatch(
            use_attn_bias=True
        ),
        "attention_dense_gfx942/dispatch_bias_lse_d128_fp16_full": mk_dispatch(
            use_attn_bias=True, dtype="fp16", causal=False, emit_lse=True
        ),
        "attention_dense_gfx942/dispatch_bias_d64_bf16_full": mk_dispatch(
            use_attn_bias=True, head_size=64, causal=False
        ),
        "attention_dense_gfx942/dispatch_bias_lse_d64_bf16_causal": mk_dispatch(
            use_attn_bias=True, head_size=64, emit_lse=True
        ),
        # fp16 D64 under a causal band keeps the default geometry (the one measured
        # cell the bias geometry is not built for). At this small shape the default
        # also takes 128-row blocks, so the body equals the bias geometry's here; the
        # choice itself is pinned by test_attention_dense_bias_gfx942.py.
        "attention_dense_gfx942/dispatch_bias_d64_fp16_causal": mk_dispatch(
            use_attn_bias=True, head_size=64, dtype="fp16"
        ),
        # --- Opt-in QK lookahead (qk_lookahead) on the gfx942-only xcd_local decode
        #     (NP 304, Hq 32, Hkv 8; the head counts are runtime, so another Hkv
        #     lowers to the same IR), its plain-exp2 and k_major PV variants, and
        #     xcd_local on the default body. ---
        "attention_dense_gfx942/persist_xcdlocal_qkla_d128_bf16_hkv8": mk_gfx942(
            **_QKLA, num_query_heads=32, num_kv_heads=8
        ),
        "attention_dense_gfx942/persist_xcdlocal_qkla_d128_bf16_plainexp2": mk_gfx942(
            **_QKLA, num_query_heads=32, num_kv_heads=8, use_exp2_fast=False
        ),
        "attention_dense_gfx942/persist_xcdlocal_qkla_d128_bf16_kmajor": mk_gfx942(
            **_QKLA, num_query_heads=32, num_kv_heads=8, pv_loop_order="k_major"
        ),
        "attention_dense_gfx942/persist_xcdlocal_d128_bf16_causal": mk_gfx942(
            persistent=True,
            num_persistent=304,
            persist_decode="xcd_local",
            num_query_heads=32,
            num_kv_heads=8,
        ),
    }


# The qk_lookahead scope on the golden base, on its xcd_local decode.
_QKLA = dict(
    qk_lookahead=True,
    block_m=256,
    lds_num_buffers=2,
    v_reg_prefetch=True,
    causal_diag_split=True,
    lds_row_pad=0,
    persistent=True,
    num_persistent=304,
    persist_decode="xcd_local",
)


def _build_case(spec):
    from kernels.gfx942.attention_dense import build_attention_dense

    return build_attention_dense(spec, arch=_ARCH)


def _cases():
    """cid -> zero-arg builder returning a KernelDef, one per :func:`_case_specs`
    entry. The C++/Python builder parity gate in ``test_attention_ir_cpp_parity.py``
    reads the specs themselves, so every non-``qk_lookahead`` case here is also built
    by the C++ builder."""
    return {
        cid: functools.partial(_build_case, spec) for cid, spec in _case_specs().items()
    }


def _sha_for(build, flavor):
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    llvm = _lower_kernel_to_llvm_python(build(), arch=_ARCH, llvm_flavor=flavor)
    return hashlib.sha256(llvm.encode("utf-8")).hexdigest()


def _run(flavor):
    """One flavor's golden sub-document. A build error propagates with its
    traceback, in the test and under ``--write`` alike, so a fixture can never be
    blessed with a case that fails to lower."""
    return {
        "cases": {
            cid: {"sha256": _sha_for(build, flavor)} for cid, build in _cases().items()
        }
    }


def _differential_store():
    """The installed emitter gate owns digests shared with this dispatch golden."""
    from rocke.assets import platform_instances_dir

    directory = str(platform_instances_dir() / "differential")
    sys.path.insert(0, directory)
    try:
        from golden_store import GoldenStore, LL
    finally:
        sys.path.pop(0)
    return (
        GoldenStore.load(Path(__file__).parent / "parity/golden/llvm_gfx_all.json"),
        LL,
    )


def _emitter_hashes(store_and_ll, flavor):
    store, ll = store_and_ll
    return store.section(ll, flavor)["attention_dense_gfx942"]


def _resolve_cases(value, hashes):
    """Resolve recorded emitter indices, never infer a new index from live output."""
    cases = {}
    for cid, entry in value["cases"].items():
        if "differential_config" in entry:
            index = str(entry["differential_config"])
            assert index in hashes, f"{cid}: missing emitter config {index}"
            cases[cid] = {"sha256": hashes[index]}
        else:
            cases[cid] = entry
    return {"cases": cases}


def _build_doc():
    from rocke.core.ir_golden import GOLDEN_ALIASES, GOLDEN_PROFILE_FLAVORS

    store = _differential_store()
    flavors = {}
    for flavor in GOLDEN_PROFILE_FLAVORS:
        hashes = _emitter_hashes(store, flavor)
        by_hash = {}
        for index in sorted(hashes, key=int):
            by_hash.setdefault(hashes[index], int(index))
        cases = {}
        for cid, entry in _run(flavor)["cases"].items():
            digest = entry["sha256"]
            cases[cid] = (
                {"differential_config": by_hash[digest]}
                if digest in by_hash
                else {"sha256": digest}
            )
        flavors[flavor] = {"cases": cases}
    return {
        "schema": "attention_dense_gfx942.ir_golden_sha256/v2",
        "aliases": GOLDEN_ALIASES,
        "flavors": flavors,
    }


def test_attention_dense_gfx942_ir_matches_golden():
    from rocke.core.golden_file import rerecord_hint
    from rocke.core.ir_golden import (
        GOLDEN_FLAVORS,
        check_golden_flavors,
        compare,
        load_golden,
    )

    assert _GOLDEN.exists(), "gfx942 golden fixture missing; generate with --write"
    drift = check_golden_flavors(_GOLDEN)
    document = load_golden(_GOLDEN)
    store = _differential_store()
    for flavor in GOLDEN_FLAVORS:
        expected = _resolve_cases(
            document["flavors"][flavor], _emitter_hashes(store, flavor)
        )
        drift.extend(f"[{flavor}] {error}" for error in compare(expected, _run(flavor)))
    assert not drift, (
        "gfx942 attention_dense IR drift vs golden:\n  "
        + "\n  ".join(drift)
        + "\n"
        + rerecord_hint(_GOLDEN_NAME)
    )


def test_golden_fixture_structure_resolves_every_case():
    """The fixture is well-formed without lowering anything: it holds exactly the
    emission-profile documents and aliases, and for every lane (aliased ones
    through their source profile) the case ids equal :func:`_case_specs`, each
    resolving to a 64-hex SHA-256 -- recorded directly or through an emitter index."""
    import re

    from rocke.core.ir_golden import (
        GOLDEN_FLAVORS,
        check_golden_flavors,
        compare,
        golden_subdocument,
        load_golden,
    )

    assert check_golden_flavors(_GOLDEN) == []
    document = load_golden(_GOLDEN)
    store = _differential_store()
    ids = {cid: {} for cid in _case_specs()}
    required = {
        "attention_dense_gfx942/persist_bthkvmin_kdb_d128_bf16_causal",
        "attention_dense_gfx942/persist_bthkvmin_vpf_d128_bf16_causal",
        "attention_dense_gfx942/persist_bthkvmin_kdbvpf_d128_bf16_causal",
        "attention_dense_gfx942/persist_kdb_d128_bf16_qbmaj",
        "attention_dense_gfx942/persist_vpf_d128_bf16_qbmaj",
        "attention_dense_gfx942/persist_kdbvpf_d128_bf16_qbmaj",
        "attention_dense_gfx942/lse_persist_bthkvmin_kdb_d128_bf16",
        "attention_dense_gfx942/lse_persist_bthkvmin_vpf_d128_bf16",
        "attention_dense_gfx942/lse_persist_bthkvmin_kdbvpf_d128_bf16",
        "attention_dense_gfx942/persist_bthkvmin_kdbvpf_pad4_dsplit",
        "attention_dense_gfx942/persist_bthkvmin_kdb_dsplit_d128_bf16",
        "attention_dense_gfx942/persist_bthkvmin_vpf_dsplit_d128_bf16",
        "attention_dense_gfx942/persist_xcdlocal_qkla_d128_bf16_hkv8",
        "attention_dense_gfx942/persist_xcdlocal_qkla_d128_bf16_plainexp2",
        "attention_dense_gfx942/persist_xcdlocal_qkla_d128_bf16_kmajor",
        "attention_dense_gfx942/persist_xcdlocal_d128_bf16_causal",
    }
    assert required <= set(ids), sorted(required - set(ids))
    for flavor in GOLDEN_FLAVORS:
        sub = golden_subdocument(document, flavor)
        assert sub is not None, f"{flavor}: no profile document or alias"
        resolved = _resolve_cases(sub, _emitter_hashes(store, flavor))["cases"]
        assert compare({"cases": {cid: {} for cid in resolved}}, {"cases": ids}) == []
        bad = [
            cid
            for cid, entry in resolved.items()
            if not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256")))
        ]
        assert not bad, f"{flavor}: no 64-hex sha256 for {bad}"


def test_independent_pipeline_diag_split_changes_lowered_ir():
    """CPU codegen proof for each split-mode pipeline branch.

    Split-only KDB/VPF lowerings are compared with their unsplit twins after
    normalizing the symbol, so the split must change the pipeline body itself;
    each split mode is also pinned by its own golden SHA-256 entry.
    """
    from kernels.gfx942.attention_dense import (
        Gfx942AttentionDenseSpec,
        build_attention_dense,
        supports_attention_dense,
    )
    from rocke.core.lower_llvm import (
        _lower_kernel_to_llvm_python,
        _resolve_llvm_flavor,
    )

    base = dict(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=16,
        num_kv_heads=4,
        head_size=128,
        dtype="bf16",
        causal=True,
        block_n=64,
        persistent=True,
        num_persistent=304,
        persist_decode="bt_hkv_minor",
    )
    fingerprints = {}
    for nbuf, vpf, label in (
        (2, False, "kdb"),
        (1, True, "vpf"),
        (2, True, "kdb_vpf"),
    ):
        fingerprints[label] = {}
        for split in (False, True):
            spec = Gfx942AttentionDenseSpec(
                **base,
                lds_num_buffers=nbuf,
                v_reg_prefetch=vpf,
                causal_diag_split=split,
            )
            ok, why = supports_attention_dense(spec, arch=_ARCH)
            assert ok, f"{label} split={split}: {why}"
            kd = build_attention_dense(spec, arch=_ARCH)
            llvm = _lower_kernel_to_llvm_python(
                kd, arch=_ARCH, llvm_flavor=_resolve_llvm_flavor()
            )
            # Exclude symbol renaming: require a genuine change to the IR body.
            normalized = llvm.replace(kd.name, "KERNEL")
            fingerprints[label][split] = hashlib.sha256(
                normalized.encode("utf-8")
            ).hexdigest()
        assert (
            fingerprints[label][True] != fingerprints[label][False]
        ), f"{label} split and unsplit unexpectedly emit identical IR"
    assert (
        len({fingerprints[mode][True] for mode in fingerprints}) == 3
    ), "independent split-mode pipeline IRs unexpectedly aliased"


if __name__ == "__main__":
    if "--write" in sys.argv:
        from rocke.core.golden_file import write_golden_json

        write_golden_json(_GOLDEN, _build_doc())
        print(f"wrote {_GOLDEN}")
    else:
        test_attention_dense_gfx942_ir_matches_golden()
